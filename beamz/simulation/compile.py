"""Lower discretized simulation requests into immutable execution programs."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, replace
from dataclasses import fields as dataclass_fields
from types import MappingProxyType, SimpleNamespace
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

import beamz.simulation.kernels as ops
from beamz._cache_tokens import HashToken, cache_token
from beamz._region_array import (
    RegionArray,
    broadcast_base,
    constant_array,
    tiles,
    uniform_value,
)
from beamz.design.discretization import MaterialGrid
from beamz.devices._boundary_compile import BoundaryData, lower_boundaries
from beamz.devices._immutable import immutable_snapshot
from beamz.devices.boundaries import bloch_storage_phases, bloch_wavevector
from beamz.devices.monitors.compiler import compile_monitor_specs
from beamz.devices.sources.compiler import compile_source_specs
from beamz.lattice import (
    _FIELD_COMPONENTS,
    build_material_coefficients,
    component_shapes,
    sample_voxel_grid_at_component_2d,
    sample_voxel_grid_at_e_component_3d_centered,
    yee_curl_terms,
)
from beamz.simulation.model import (
    BoundaryPlan,
    CompiledGrid,
    CompiledProgram,
    CpmlPlan,
    DerivativeMetricPlan,
    DomainSpec,
    MetallicPlan,
    RunConfig,
    RunSpec,
    ShardingPlan,
    SimulationRequest,
    UpdateCoefficients,
)
from beamz.simulation.preparation_trace import preparation_phase, trace_preparation
from beamz.simulation.region_materials import (
    build_region_materials,
    electric_coefficients,
    magnetic_coefficients,
    mapped_material,
)

from .backend import _FIELD_PADDING, _CudaOptions, _resolve_run
from .observe import MONITOR_FIELDS, empty_monitor_values
from .sharding import (
    build_sharding_plan,
    lower_compiled_arrays,
    lower_derivative_metrics,
    normalize_sharding_config,
    sharding_cache_token,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class CompiledProgramKey(RunSpec):
    domain: DomainSpec
    materials: MaterialGrid
    sources: tuple[HashToken, ...]
    monitors: tuple[HashToken, ...]
    boundaries: tuple[HashToken, ...]
    cuda_tuning_policy: tuple = ()

    @classmethod
    def from_request(cls, request: SimulationRequest, tuning=()) -> CompiledProgramKey:
        return cls(
            **{
                field.name: getattr(request.run, field.name)
                for field in dataclass_fields(RunSpec)
            },
            domain=request.domain,
            materials=request.materials,
            sources=tuple(map(cache_token, request.sources)),
            monitors=tuple(map(cache_token, request.monitors)),
            boundaries=tuple(map(cache_token, request.boundaries)),
            cuda_tuning_policy=tuning,
        )


def _preparation_key(key: CompiledProgramKey):
    """Horizon, observation plans and CUDA schedules share constitutive storage."""
    return (
        key.domain,
        key.materials,
        key.boundaries,
        key.dt,
        key.sharding,
        key.backend != "jax",
        key.cuda_flags & _FIELD_PADDING,
    )


_MAX_COMPILED_PROGRAMS = 4
_PROGRAM_CACHE: OrderedDict[CompiledProgramKey, CompiledProgram] = OrderedDict()


def _resolved_setup_device_context(resolved_device):
    """Place setup work on CPU only when explicitly requested."""
    if str(resolved_device).strip().lower() != "cpu":
        return nullcontext(None)
    try:
        devices = jax.devices("cpu")
        return jax.default_device(devices[0]) if devices else nullcontext(None)
    except Exception:
        return nullcontext(None)


def clear_program_cache() -> None:
    """Drop cached immutable compiled plans."""
    _PROGRAM_CACHE.clear()


def _elide_zero_conductivity_grid(value):
    """Return a scalar zero when a conductivity-like grid is identically zero."""

    # Zero padding/disabled state explicitly so non-physical cells cannot inject
    # energy.
    if isinstance(value, RegionArray):
        for tile in tiles(value.shape, value.dtype):
            if np.any(value[tile] != 0):
                return value
        return jnp.asarray(0, dtype=value.dtype)
    arr_np = broadcast_base(np.asarray(value))
    if arr_np.size and not np.any(arr_np):
        return jnp.asarray(0.0, dtype=getattr(value, "dtype", jnp.float32))
    return value


def _elide_uniform_grid(value, *, compact=False):
    """Represent an exactly uniform CUDA coefficient with one scalar value."""

    first = uniform_value(value)
    if first is None:
        return (
            broadcast_base(value)
            if compact and isinstance(value, np.ndarray)
            else value
        )
    return jnp.asarray(first, dtype=value.dtype)


def _permeable_h_coefficients(
    sigma: Any = "",
    mu: Any = "",
    dt: float = 0.0,
    precompute: Any = ops.precompute_h_update_coefficients,
) -> tuple[Any, Any]:
    mu = _elide_uniform_grid(mu)
    if mu.ndim == 0 and float(np.asarray(mu)) == 1:
        return precompute(sigma, dt)
    if (
        isinstance(mu, RegionArray)
        or isinstance(sigma, RegionArray)
        or isinstance(mu, np.ndarray)
        and 0 in mu.strides
    ):
        shape = mu.shape if mu.ndim else sigma.shape
        base = np.asarray(ops.precompute_h_update_coefficients(np.float32(0), dt)[1])
        alpha = mapped_material(
            shape,
            lambda a, b: (a / b) * np.float32(dt) / np.float32(2 * ops.MU_0),
            sigma,
            mu,
        )
        return (
            mapped_material(
                shape, lambda a: (np.float32(1) - a) / (np.float32(1) + a), alpha
            ),
            mapped_material(
                shape, lambda a, b: (base / b) / (np.float32(1) + a), alpha, mu
            ),
        )
    decay, source = precompute(sigma / mu, dt)
    return decay, source / mu


_CUDA_CODEBOOK_CHUNK_CELLS = 1 << 20


def _pack_cuda_coefficient_ids(value, *, max_values: int = 256):
    """Pack four low-cardinality FP32 coefficient IDs into each int32 word.

    The CUDA streamed kernel recognizes the resulting one-dimensional S32 array
    and uses the returned exact FP32 table for lookup.  Keeping this transform at
    compile time avoids carrying three dense material coefficient grids through
    DRAM on every electric update.
    """

    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 3 or array.size == 0:
        return None
    # Discover the small sorted table without full-volume int64 inverse/sort
    # arrays. A second bounded pass writes directly into the final packed buffer.
    # This is setup-only chunking; the time-stepping executable is unchanged.
    flat = array.ravel()
    chunk = _CUDA_CODEBOOK_CHUNK_CELLS  # A multiple of four packed IDs.
    table = np.empty(0, dtype=np.float32)
    for start in range(0, flat.size, chunk):
        table = np.union1d(table, np.unique(flat[start : start + chunk]))
        if table.size > min(max_values, 256):
            return None
    packed = np.empty((flat.size + 3) // 4, dtype=np.uint32)
    for start in range(0, flat.size, chunk):
        block = flat[start : start + chunk]
        ids = np.zeros((block.size + 3) & ~3, dtype=np.uint32)
        ids[: block.size] = np.searchsorted(table, block)
        packed[start // 4 : (start + block.size + 3) // 4] = (
            ids[0::4]
            | (ids[1::4] << np.uint32(8))
            | (ids[2::4] << np.uint32(16))
            | (ids[3::4] << np.uint32(24))
        )
    return jnp.asarray(table, dtype=jnp.float32), jnp.asarray(packed.view(np.int32))


def _pack_below_byte_bound(sources):
    from .cuda.storage.material_blocks import pack_material_blocks

    # A byte encoding needs at least one four-byte table entry plus one
    # byte per sample, rounded to int32 words. If blocks beat even this
    # lower bound, their selection is already certain: avoid constructing
    # and then discarding three domain-sized byte-ID buffers.
    byte_lower_bound = sum(4 + 4 * ((value.size + 3) // 4) for value in sources)
    return pack_material_blocks(sources, max_bytes=0.75 * byte_lower_bound)


def _pack_cuda_lossless_e_coefficients(decays, sources, *, blocks=False):
    """Return table/ID material buffers for a lossless low-cardinality E update."""

    decay_arrays = tuple(np.asarray(value) for value in decays)
    if not all(
        value.ndim == 0 and np.float32(value) == np.float32(1.0)
        for value in decay_arrays
    ):
        return None
    if blocks:
        tiled = _pack_below_byte_bound(sources)
        if tiled is not None:
            return tiled
    packed = tuple(_pack_cuda_coefficient_ids(value) for value in sources)
    values = tuple(value for value in packed if value is not None)
    if blocks:
        from .cuda.storage.material_blocks import pack_material_blocks

        baseline_bytes = (
            sum(a.nbytes + b.nbytes for a, b in values)
            if len(values) == len(packed)
            else sum(value.nbytes for value in sources)
        )
        tiled = pack_material_blocks(sources, max_bytes=0.75 * baseline_bytes)
        if tiled is not None:
            return tiled
    if any(value is None for value in packed):
        return None
    return tuple(value[0] for value in values), tuple(value[1] for value in values)


def _compile_derivative_metrics(
    material_grid, periodic_axes: frozenset[int] = frozenset()
) -> DerivativeMetricPlan:
    """Precompute O(nx + ny + nz) staggered inverse-distance metrics."""
    kind = material_grid.metric_kind
    empty = jnp.zeros((0,), dtype=jnp.float32)
    if kind == "isotropic_uniform":
        return DerivativeMetricPlan(*(empty for _ in range(6)))

    assert material_grid.grid is not None
    active_axes = ("x", "y", "z") if len(material_grid.shape) == 3 else ("x", "y")
    forward = {}
    backward = {}
    storage_axes = ("z", "y", "x") if len(material_grid.shape) == 3 else ("y", "x")
    periodic_names = {storage_axes[index] for index in periodic_axes}
    for axis in active_axes:
        widths = material_grid.grid.cell_widths(axis)
        if kind == "axis_uniform":
            forward[axis] = backward[axis] = jnp.asarray(
                1.0 / float(widths[0]), dtype=jnp.float32
            )
            continue
        inverse_forward = 1.0 / widths
        inverse_backward = np.empty(widths.size + 1, dtype=np.float64)
        inverse_backward[0] = 1.0 / widths[0]
        inverse_backward[-1] = 1.0 / widths[-1]
        if widths.size > 1:
            inverse_backward[1:-1] = 2.0 / (widths[:-1] + widths[1:])
        if axis in periodic_names:
            seam_inverse = 2.0 / (widths[-1] + widths[0])
            inverse_backward[0] = seam_inverse
            inverse_backward[-1] = seam_inverse
        forward[axis] = jnp.asarray(inverse_forward, dtype=jnp.float32)
        backward[axis] = jnp.asarray(inverse_backward, dtype=jnp.float32)
    return DerivativeMetricPlan(
        *(forward.get(axis, empty) for axis in ("x", "y", "z")),
        *(backward.get(axis, empty) for axis in ("x", "y", "z")),
    )


@trace_preparation("cpml_plan")
def _compile_cpml_plan(
    fields, *, dt, is_3d, metallic_edges, polarization_2d: str = "tm"
) -> CpmlPlan:
    """Compile every active derivative into the same packed coefficient record."""
    data = getattr(fields, "pml_data", None)
    if data and not is_3d:
        data = data.get(f"{polarization_2d}_xy_cpml")
    edges = frozenset(metallic_edges)
    if not getattr(fields, "has_cpml", False) or not data:
        return CpmlPlan(False, edges, (), ())

    def terms_for(phase: Literal["H", "E"]):
        return tuple(
            ops.compile_cpml_term(
                component=term.target,
                axis=term.axis,
                sign=term.sign,
                sigma=data[f"{term.profile}_sigma"],
                kappa=data[f"{term.profile}_kappa"],
                alpha=data[f"{term.profile}_alpha"],
                dt=dt,
                full_shape=getattr(fields, term.target).shape,
            )
            for term in yee_curl_terms(phase, is_3d, polarization_2d)
        )

    return CpmlPlan(True, edges, terms_for("H"), terms_for("E"))


def _wavevector(request: SimulationRequest) -> tuple[float, ...]:
    return bloch_wavevector(
        request.boundaries, is_3d=request.domain.is_3d, plane_2d=request.domain.plane_2d
    )


@trace_preparation("sources_monitors_and_layout")
def _prepare_compilation(
    request: SimulationRequest,
    logical_fields: CompiledGrid,
    sharding: ShardingPlan,
    vector: tuple[float, ...],
) -> tuple[RunConfig, tuple, tuple]:
    """Compile the horizon-dependent parts against the existing material layout."""
    from beamz.devices.sources.specs import PlaneWaveSource

    resolution = float(request.materials.resolution)
    dt, num_steps = float(request.run.dt), int(request.run.num_steps)
    layout = sharding.layout
    cfg = normalize_sharding_config(request.compiler_sharding)
    effective_sharding = (
        replace(
            cfg, enabled=True, axis=layout.axis_name, num_devices=layout.num_devices
        )
        if layout.enabled
        else replace(cfg, enabled=False)
    )
    for source in request.sources:
        if isinstance(source, PlaneWaveSource) and not np.allclose(
            source.transverse_wavevector, vector, rtol=1e-10, atol=1e-10
        ):
            raise ValueError(
                "PlaneWaveSource transverse_wavevector must match the Bloch boundaries."
            )
    source_specs = compile_source_specs(
        request.sources,
        logical_fields,
        dt,
        resolution,
        num_steps,
        request.run.t0,
        request.run.total_steps,
        request.domain,
        grid=logical_fields.geometry,
    )
    monitor_specs = compile_monitor_specs(
        request.monitors,
        logical_fields,
        layout.padded_shapes,
        request.domain.plane_2d,
        host=request._native_preparation,
    )
    config = RunConfig(
        resolution=resolution,
        dt=dt,
        num_steps=num_steps,
        plane_2d=request.domain.plane_2d,
        is_3d=bool(request.domain.is_3d),
        t0=float(request.run.t0),
        metric_kind=request.materials.metric_kind,
        polarization_2d=request.domain.polarization_2d,
        loop_kind=_loop_kind(request.run.loop_kind),
        source_single_slab_dense=bool(request.run.source_single_slab_dense),
        backend=str(request.run.backend),
        sharding=effective_sharding,
        cuda_flags=int(request.run.cuda_flags),
        cuda_graph_cache_capacity=int(request.run.cuda_graph_cache_capacity),
        cuda_storage_axes=request.run.cuda_storage_axes,
        cuda_memory_policy=request.run.cuda_memory_policy,
        _cuda_memory_budget_bytes=request.run._cuda_memory_budget_bytes,
        cuda_schedule=request.run.cuda_schedule,
        cuda_expected_runs=request.run.cuda_expected_runs,
    )
    return config, source_specs, monitor_specs


@trace_preparation("yee_materials")
def _compile_grid(
    request: SimulationRequest,
    boundary_data: BoundaryData,
    *,
    shapes,
    complex_fields: bool,
    region_setup=False,
) -> CompiledGrid:
    """Lower cell materials and boundary data into one frozen logical Yee lattice."""
    material_grid = request.materials
    assert material_grid.grid is not None
    # Devices already use solver-local coordinates. Translate imported grids once.
    x, y, z = material_grid.grid.origin
    local_geometry = material_grid.grid.translated((-x, -y, -z))
    profiles = boundary_data.profiles
    field_dtype = jnp.complex64 if complex_fields else jnp.float32
    components = {
        component: (
            constant_array(shape, 0, dtype=field_dtype)
            if region_setup or request.run.backend in {"cuda_streamed", "cuda_mstep"}
            else jnp.zeros(shape, dtype=field_dtype)
        )
        for component, shape in shapes.items()
    }
    array = np.asarray if region_setup else jnp.asarray
    values = {
        "material_grid": material_grid,
        "geometry": local_geometry,
        "component_shapes": MappingProxyType(dict(shapes)),
        "resolution": material_grid.resolution,
        "plane_2d": "xy" if not request.domain.is_3d else request.domain.plane_2d,
        "polarization_2d": request.domain.polarization_2d,
        "permittivity": array(boundary_data.permittivity),
        "conductivity": array(boundary_data.conductivity),
        "permeability": array(boundary_data.permeability),
        "metallic_masks": MappingProxyType(dict(boundary_data.masks)),
        "boundaries": tuple(request.boundaries),
        "has_pml": profiles is not None,
        "has_cpml": bool(
            profiles is not None
            and str(profiles.get("formulation", "sponge")).lower() == "cpml"
        ),
        "pml_data": immutable_snapshot(profiles),
        **components,
    }
    assembly = SimpleNamespace(**values)
    direct = (
        dict(boundary_data.yee_materials)
        if material_grid.uses_direct_yee_materials
        else {}
    )
    materials = (
        build_region_materials(assembly)
        if region_setup
        else build_material_coefficients(assembly, yee_materials=direct)
    )
    arrays = dict(materials.items())
    if direct:
        from beamz._plane_array import plane_owner

        for source, direct_value in direct.items():
            value = (
                direct_value
                if isinstance(direct_value, RegionArray)
                else array(direct_value)
            )
            if (
                region_setup
                and value.ndim
                and not isinstance(value, RegionArray)
                and plane_owner(value) is None
            ):
                value = RegionArray(value.shape, value.dtype, value.__getitem__)
            if source.startswith("sig_") and assembly.has_pml and not assembly.has_cpml:
                component = "E" + source[-1]
                if assembly.conductivity.ndim == 0:
                    centered = assembly.conductivity
                elif assembly.permittivity.ndim == 3:
                    centered = sample_voxel_grid_at_e_component_3d_centered(
                        assembly.conductivity,
                        component,
                    )
                else:
                    centered = sample_voxel_grid_at_component_2d(
                        assembly.conductivity,
                        component,
                        "xy",
                        assembly.polarization_2d,
                    )
                value = value + arrays[source] - centered
            arrays[source] = value
    if boundary_data.periodic_axes:
        from beamz.simulation.dispersion import periodic_support_average

        # Native periodic rasters already have equal complete supports. This
        # also joins clipped coefficients from the legacy static voxel path.
        for axis in "xyz":
            for prefix in ("eps_", "sig_"):
                key = prefix + axis
                arrays[key] = jnp.asarray(
                    periodic_support_average(
                        arrays[key],
                        material_grid.shape,
                        boundary_data.periodic_axes,
                        material_grid.grid,
                    )
                )
    if direct or boundary_data.periodic_axes:
        for axis in "xyz":
            arrays["eps_e" + axis] = arrays["eps_" + axis]
        materials = type(materials)(**arrays)
    return CompiledGrid(**values, materials=materials, **arrays)


def _compile_boundary(
    fields, cpml, boundary_data, *, is_3d: bool, plane_2d="xy"
) -> BoundaryPlan:
    """Assemble canonical CPML and metallic values on the logical lattice."""
    masks = fields.metallic_masks
    return BoundaryPlan(
        metallic_edges_2d=(frozenset() if is_3d else boundary_data.metallic_edges),
        periodic_axes=boundary_data.periodic_axes,
        periodic_phases=bloch_storage_phases(
            fields.boundaries, fields.geometry, is_3d=is_3d, plane_2d=plane_2d
        ),
        cpml=cpml,
        metallic=MetallicPlan(
            masks["Ex"],
            masks["Ey"],
            masks["Ez"],
            masks["Hx"],
            masks["Hy"],
            masks["Hz"],
        ),
        material_shape=tuple(int(value) for value in fields.material_grid.shape),
        logical_component_shapes=fields.component_shapes,
    )


def _minimum_material(values: Any = "") -> float:
    from beamz._plane_array import material_planes

    array = broadcast_base(np.asarray(values))
    physical = material_planes(array, unique=True)
    if physical is not None:
        return min(float(np.min(plane)) for plane in physical)
    return float(np.min(array))


def _check_magnetic_cfl(request: Any = "") -> None:
    """Bound the newly admitted fast magnetic media before allocating a grid."""
    materials = request.materials
    h_axes, e_axes = (
        ("xyz", "xyz")
        if request.domain.is_3d
        else ("xy", "z")
        if request.domain.polarization_2d == "tm"
        else ("z", "xy")
    )
    mu = min(
        _minimum_material(
            materials.yee_materials.get("mu_h" + a, materials.permeability)
        )
        for a in h_axes
    )
    if mu >= 1 and not (
        request.run.backend == "jax" and materials.uses_magnetic_tensors
    ):
        return
    epsilon = min(
        _minimum_material(
            materials.yee_materials.get("eps_" + a, materials.permittivity)
        )
        for a in e_axes
    )
    # Coupled electric supports need the smallest eigenvalue, not their diagonal
    # mean. Only fast magnetic media pay this bounded, conservative preflight.
    for tensor in materials.yee_tensors.values():
        if tensor.shape[0] != 6:
            continue
        for part in tiles(tensor.shape[1:], tensor.dtype, budget=1 << 18):
            block = tensor[(slice(None), *part)]
            matrix = np.zeros((*block.shape[1:], 3, 3), dtype=np.float64)
            for axis in range(3):
                matrix[..., axis, axis] = block[axis]
            for index, (a, b) in enumerate(((0, 1), (0, 2), (1, 2)), 3):
                matrix[..., a, b] = matrix[..., b, a] = block[index]
            epsilon = min(epsilon, float(np.min(np.linalg.eigvalsh(matrix))))
    bound = materials.grid.cfl_time_step(
        1.0, active_axes=("x", "y", "z") if request.domain.is_3d else ("x", "y")
    ) * np.sqrt(max(0.0, epsilon * mu))
    if request.run.dt > bound * (1 + 1e-6) or not np.isfinite(bound) or bound <= 0:
        raise ValueError(
            f"Magnetic material timestep exceeds the conservative material CFL bound {bound:.9g} s; reduce the time step."
        )


def _magnetic_kernel_permeability(materials, fields):
    if materials.requires_magnetic_tensor_update:
        return (np.float32(1),) * 3
    return fields.mu_hx, fields.mu_hy, fields.mu_hz


def _validate_media(
    request: SimulationRequest, *, bloch: bool, full_tensor: bool
) -> None:
    materials = request.materials
    single_jax = request.run.backend == "jax" and not request.run.sharding[0]
    if bloch and not single_jax:
        raise ValueError(
            "Nonzero Bloch wavevectors require single-device JAX execution."
        )
    tensor_media = materials.tensor_dispersion or materials.uses_magnetic_tensors
    if not (bloch or full_tensor or tensor_media or materials.dispersion):
        return

    from beamz.devices.monitors.monitors import ModeMonitor
    from beamz.devices.sources.specs import ModeSource

    sources = [source for source in request.sources if isinstance(source, ModeSource)]
    monitors = [
        monitor for monitor in request.monitors if isinstance(monitor, ModeMonitor)
    ]
    tensor_supported = (
        request.run.backend in {"jax", "cuda_streamed"} and not request.run.sharding[0]
    )
    if sources or monitors:
        if bloch:
            raise ValueError(
                "Bloch mode sources/monitors are not supported; use field monitors."
            )
        if full_tensor and not tensor_supported:
            raise ValueError(
                "Tensor modal workflows require single-device JAX or streamed CUDA execution"
            )
    if tensor_media:
        from .anisotropic import validate_mode_ports

        validate_mode_ports(materials, sources, monitors)
        if not tensor_supported and (
            materials.tensor_dispersion or materials.requires_magnetic_tensor_update
        ):
            raise ValueError(
                "Tensor permeability and tensor-pole media require single-device "
                "JAX or streamed CUDA execution."
            )
    if materials.dispersion:
        if sources or monitors:
            raise ValueError(
                "Dispersive mode sources and mode monitors are not yet supported; use plane-wave excitation and field/flux monitors."
            )
        if not single_jax:
            raise ValueError("Dispersive media require single-device JAX execution.")
        if full_tensor:
            raise ValueError(
                "Dispersive media cannot yet be combined with full-tensor permittivity."
            )
        material_geometry = materials.grid
        if material_geometry is None:
            raise ValueError("Dispersive media require physical grid metrics.")
        cfl_dt = material_geometry.cfl_time_step(
            1.0, active_axes=("x", "y", "z") if request.domain.is_3d else ("x", "y")
        )
        if request.run.dt > cfl_dt * (1 + 1e-6):
            raise ValueError(
                "Dispersive timestep exceeds the vacuum CFL stability bound."
            )


def _electric_pairs(
    fields: CompiledGrid, config: RunConfig, *, region_setup, native, full_tensor
):
    """Prepare one stagger at a time, then enforce a common CUDA encoding."""
    compact = config.is_3d and not native
    pack = compact and not config.sharding.enabled and not full_tensor
    blocks = (
        pack
        and config.backend == "cuda_streamed"
        and config.cuda_storage_axes == (0, 1, 2)
    )

    def component(shape, sigma, epsilon, region):
        pair = (
            electric_coefficients(shape, sigma, epsilon, config.dt)
            if region_setup
            else ops.precompute_e_update_coefficients(
                shape, sigma, epsilon, config.dt, region
            )
        )
        if not compact:
            return pair
        decay, source = map(_elide_uniform_grid, pair)
        if (
            blocks
            and decay.ndim == 0
            and float(np.asarray(decay)) == 1
            and source.ndim == 3
        ):
            packed = _pack_below_byte_bound((source,))
            if packed is not None:
                return packed[0][0], packed[1][0]
        return decay, source

    pairs = [
        component(fields.Ex.shape, fields.sig_x, fields.eps_x, fields.region_x),
        component(fields.Ey.shape, fields.sig_y, fields.eps_y, fields.region_y),
        component(fields.Ez.shape, fields.sig_z, fields.eps_z, fields.region_z),
    ]
    if not pack:
        return pairs
    blocked = [source.dtype == jnp.int32 and source.ndim == 2 for _, source in pairs]
    if all(blocked):
        return pairs
    if any(blocked):
        from .cuda.storage.material_blocks import unpack_material_blocks

        for index, axis in enumerate("xyz"):
            if blocked[index]:
                shape = fields.component_shapes["E" + axis]
                source = unpack_material_blocks(*pairs[index], shape)
                pairs[index] = jnp.asarray(1, jnp.float32), jnp.asarray(source)
    decays, sources = zip(*pairs, strict=True)
    packed = _pack_cuda_lossless_e_coefficients(decays, sources, blocks=blocks)
    return pairs if packed is None else list(zip(*packed, strict=True))


def _compile_coefficients(
    request: SimulationRequest,
    fields: CompiledGrid,
    config: RunConfig,
    *,
    region_setup,
    full_tensor,
    coefficient_tensors,
    periodic_axes,
):
    """Build the named Yee inputs consumed by the selected update kernel."""
    dt = config.dt
    native = request._native_preparation
    cuda = config.backend in {"cuda_streamed", "cuda_mstep"}
    use_material_grids = config.is_3d and not cuda
    empty = jnp.zeros((0, 0, 0), dtype=jnp.float32)
    compute_h = (
        not use_material_grids
        or uniform_value(request.materials.permeability) != 1
        or any(
            uniform_value(value) != 1
            for name, value in request.materials.yee_materials.items()
            if name.startswith("mu_h")
        )
    )
    precompute_h = (
        magnetic_coefficients
        if region_setup and not native
        else ops.precompute_h_update_coefficients
    )

    data: dict[str, Any] = {}
    permeability = _magnetic_kernel_permeability(request.materials, fields)
    for axis, mu in zip("xyz", permeability, strict=True):
        sigma = getattr(fields, "sigma_m_h" + axis)
        decay = source = empty
        if compute_h:
            decay, source = _permeable_h_coefficients(sigma, mu, dt, precompute_h)
            if config.is_3d:
                decay = _elide_uniform_grid(decay, compact=native)
                source = _elide_uniform_grid(source, compact=native)
        data["h_decay_" + axis] = decay
        data["h_source_" + axis] = source
        data["h_sigma_m_" + axis] = (
            _elide_zero_conductivity_grid(sigma) if use_material_grids else empty
        )

    pairs = (
        ((empty, empty),) * 3
        if use_material_grids
        else _electric_pairs(
            fields,
            config,
            region_setup=region_setup,
            native=native,
            full_tensor=full_tensor,
        )
    )
    empty_inverse = jnp.zeros((0,), dtype=jnp.float32)
    data["e_inverse_offdiagonal"] = empty_inverse
    keep_loss = use_material_grids or (full_tensor and not cuda)
    for axis, (decay, source) in zip("xyz", pairs, strict=True):
        data["e_decay_" + axis] = decay
        data["e_source_" + axis] = source
        data["e_conductivity_" + axis] = (
            _elide_zero_conductivity_grid(getattr(fields, "sig_" + axis))
            if keep_loss
            else empty
        )
        data["e_permittivity_" + axis] = (
            getattr(fields, "eps_" + axis) if use_material_grids else empty
        )
        data["e_inverse_diagonal_" + axis] = empty_inverse

    electric_inverse = None
    if full_tensor:
        lossy = any(
            np.any(np.asarray(value) != 0.0)
            for value in (fields.sig_x, fields.sig_y, fields.sig_z)
        )
        if lossy and request.run.backend != "jax":
            raise ValueError(
                "Full-tensor permittivity with conductive or sponge-PML loss "
                "requires backend='jax'; native CUDA updates are lossless."
            )
        from .anisotropic import _seam_phases, electric_losses, lossy_tensor_inverse
        from .ccpr import electric_kernel_tensors

        # CCPR poles fold their implicit E' coupling into the kernel tensors,
        # on top of any vacuum box owned by the static tensor plan.
        support_tensors = (
            electric_kernel_tensors(
                fields,
                dt,
                _seam_phases(fields, periodic_axes),
                base=coefficient_tensors,
            )
            or coefficient_tensors
        )
        components = tuple(
            "E" + axis for axis in "xyz" if "eps_" + axis in support_tensors
        )
        # Conductive loss enters as the semi-implicit (eps + sigma dt / 2 eps0)^-1.
        diagonal, cross = lossy_tensor_inverse(
            {c: support_tensors["eps_" + c[-1].lower()] for c in components},
            support_tensors["eps_node"],
            electric_losses(fields, components, dt) if lossy else {},
            "Node",
        )
        if support_tensors is request.materials.yee_tensors:
            electric_inverse = diagonal, cross
        for name, value in diagonal.items():
            data["e_inverse_diagonal_" + name[-1]] = jnp.asarray(value)
        data["e_inverse_offdiagonal"] = jnp.asarray(cross)
    return UpdateCoefficients(**data), electric_inverse


@trace_preparation("compile_plan")
def compile_simulation(request: SimulationRequest) -> CompiledProgram:
    """Build an immutable executable plan from a simulation request."""
    _check_magnetic_cfl(request)
    vector = _wavevector(request)
    full_tensor = request.materials.uses_full_permittivity
    _validate_media(request, bloch=any(vector), full_tensor=full_tensor)
    # Resolve the actual mesh using shape metadata before any volume allocation.
    shapes = component_shapes(request.materials.shape, request.domain.polarization_2d)
    metadata = SimpleNamespace(
        permittivity=SimpleNamespace(shape=request.materials.shape),
        **{name: SimpleNamespace(shape=shape) for name, shape in shapes.items()},
    )
    sharding = build_sharding_plan(
        metadata,
        normalize_sharding_config(request.compiler_sharding),
        is_3d=request.domain.is_3d,
        aligned_components=True,
    )
    region_setup = (
        (sharding.layout.enabled or request._native_preparation)
        and not jax.config.read("jax_enable_x64")
        and request.domain.is_3d
        and not full_tensor
        and all(getattr(b, "formulation", "cpml") == "cpml" for b in request.boundaries)
    )
    # 1. Lower all boundaries once, then collocate materials on the resulting lattice.
    with preparation_phase("boundaries"):
        boundary_data = lower_boundaries(
            request.materials,
            shapes,
            request.boundaries,
            request.domain.size,
            request.run.dt,
            polarization_2d=request.domain.polarization_2d,
            region_setup=region_setup,
            plane_2d=request.domain.plane_2d,
        )
    logical_grid = _compile_grid(
        request,
        boundary_data,
        shapes=shapes,
        complex_fields=any(vector),
        region_setup=region_setup,
    )
    config, sources, monitors = _prepare_compilation(
        request, logical_grid, sharding, vector
    )
    fields = logical_grid
    coefficient_tensors = request.materials.yee_tensors
    if request.materials.tensor_dispersion:
        from .anisotropic import vacuum_coefficient_grid

        # Full static tensors (non-symmetric or off-diagonal-conductive media)
        # are applied box-locally after a vacuum E update; the plan itself is
        # compiled from ``logical_grid``.
        fields, coefficient_tensors = vacuum_coefficient_grid(
            logical_grid, boundary_data.periodic_axes
        )
    sharding_layout = sharding.layout
    update_coefficients, electric_inverse = _compile_coefficients(
        request,
        fields,
        config,
        region_setup=region_setup,
        full_tensor=full_tensor,
        coefficient_tensors=coefficient_tensors,
        periodic_axes=boundary_data.periodic_axes,
    )
    e_inverse_offdiagonal = update_coefficients.e_inverse_offdiagonal
    cpml = _compile_cpml_plan(
        fields,
        dt=config.dt,
        is_3d=bool(request.domain.is_3d),
        metallic_edges=boundary_data.metallic_edges,
        polarization_2d=request.domain.polarization_2d,
    )
    boundary = _compile_boundary(
        fields,
        cpml,
        boundary_data,
        is_3d=bool(request.domain.is_3d),
        plane_2d=request.domain.plane_2d,
    )
    update_coefficients, boundary = lower_compiled_arrays(
        update_coefficients, boundary, sharding_layout
    )
    if (
        config.backend in {"jax", "cuda_streamed"}
        and not sharding_layout.enabled
        and e_inverse_offdiagonal.size
        # Periodic seams average across the domain; keep full-span coefficients.
        and not boundary_data.periodic_axes
    ):
        from .tensor_regions import compact_tensor_region

        update_coefficients = update_coefficients._replace(
            e_inverse_offdiagonal=compact_tensor_region(e_inverse_offdiagonal)
        )
        if config.backend == "cuda_streamed":
            from .cuda.storage.material_blocks import pack_material_blocks

            inverse = tuple(
                _elide_uniform_grid(
                    getattr(update_coefficients, f"e_inverse_diagonal_{c}")
                )
                for c in "xyz"
            )
            packed_inverse = pack_material_blocks(
                inverse, max_bytes=0.75 * sum(v.nbytes for v in inverse)
            )
            changes = {
                f"e_inverse_diagonal_{c}": value
                for c, value in zip(
                    "xyz",
                    inverse if packed_inverse is None else packed_inverse[0],
                    strict=True,
                )
            }
            if packed_inverse is not None:
                changes.update(
                    {
                        f"e_source_{c}": value
                        for c, value in zip("xyz", packed_inverse[1], strict=True)
                    }
                )
            update_coefficients = update_coefficients._replace(**changes)
    if (
        config.backend == "jax"
        and request.domain.is_3d
        and not sharding_layout.enabled
        and not request.materials.dispersion
        and not request.materials.dispersion_interfaces
    ):
        from .material_blocks import compact_material

        update_coefficients = update_coefficients._replace(
            **{
                prefix + c: compact_material(getattr(update_coefficients, prefix + c))
                for prefix in ("e_permittivity_", "e_inverse_diagonal_")
                for c in "xyz"
            }
        )
    metrics = lower_derivative_metrics(
        _compile_derivative_metrics(request.materials, boundary_data.periodic_axes),
        sharding_layout,
    )
    if config.backend != "jax" and sharding_layout.enabled:
        from .cuda.runtime.sharding import validate_sharded_config

        validate_sharded_config(config, boundary, sharding)
    from beamz.simulation.dispersion import compile_dispersion

    dispersion = compile_dispersion(
        logical_grid,
        config.dt,
        boundary_data.periodic_axes,
        complex_fields=any(vector),
        electric_inverse=electric_inverse,
    )
    program = CompiledProgram(
        grid=logical_grid,
        config=config,
        coefficients=update_coefficients,
        dispersion=dispersion,
        metrics=metrics,
        boundary=boundary,
        sources=sources,
        monitors=monitors,
        sharding=sharding,
    )

    if region_setup and not request._native_preparation:
        # Recipes retain only immutable inputs; the program owns one final runtime
        # representation. Continuation must never regenerate or transfer it.
        from .sharding import place_tree

        with preparation_phase("coefficient_generation_and_placement"):
            program = replace(
                program, coefficients=place_tree(program, program.coefficients)
            )
    return program


def _loop_kind(value):
    value = str(value).strip().lower()
    if value in {"fori", "fori_loop", "fori-loop"}:
        return "fori_loop"
    if value != "scan":
        raise ValueError("Invalid BEAMZ_COMPILED_LOOP_KIND (use: scan, fori_loop).")
    return value


@trace_preparation("public_compile")
def compile_program(
    simulation,
    *,
    num_steps: int | None = None,
    sharding=None,
    backend: str | None = "auto",
    progress: bool = False,
    schedule: str | None = None,
    expected_runs: int = 1,
    setup_context_factory=None,
    compile_factory=None,
    backend_resolver=None,
    native_preparation: bool = False,
    native_options: _CudaOptions | None = None,
) -> CompiledProgram:
    """Compile or reuse the immutable program for one execution horizon."""
    steps = int(simulation.num_steps if num_steps is None else num_steps)
    if steps <= 0:
        raise ValueError("num_steps must be > 0")

    request = simulation.to_request(
        num_steps=steps,
        loop_kind=_loop_kind(os.getenv("BEAMZ_COMPILED_LOOP_KIND", "scan")),
        source_single_slab_dense=os.getenv("BEAMZ_SOURCE_SINGLE_SLAB_DENSE", "")
        .strip()
        .lower()
        in {"1", "true", "yes", "on"},
        backend=backend,
        schedule=schedule,
        expected_runs=expected_runs,
        sharding=sharding_cache_token(sharding),
        compiler_sharding=sharding,
        progress=progress,
    )
    run, overrides = _resolve_run(request, backend_resolver, native_options)
    request = replace(request, run=run, _native_preparation=native_preparation)
    setup_context_factory = setup_context_factory or _resolved_setup_device_context
    compile_factory = compile_factory or compile_simulation
    if native_preparation:
        with setup_context_factory("cpu"):
            return compile_factory(request)

    tuning = None
    if run.backend != "jax" and native_options is None:
        from .cuda.mstep.tuning import tuning_policy_from_env

        policy = tuning_policy_from_env()
        if run.backend == "cuda_streamed" and policy[0] == "calibrate":
            tuning = policy
    signature = CompiledProgramKey.from_request(request, tuning or overrides)
    if cached := _PROGRAM_CACHE.get(signature):
        _PROGRAM_CACHE.move_to_end(signature)
        return cached

    cuda_budget = run._cuda_memory_budget_bytes
    with setup_context_factory(
        "cpu" if cuda_budget or native_options else simulation.setup_device_resolved
    ):
        reusable = None
        if compile_factory is compile_simulation:
            preparation_key = _preparation_key(signature)
            reusable = next(
                (
                    old_program
                    for old_key, old_program in reversed(_PROGRAM_CACHE.items())
                    if _preparation_key(old_key) == preparation_key
                ),
                None,
            )
        if reusable is None:
            program = compile_factory(request)
        else:
            # Reuse existing ownership; changing a continuation segment's length
            # must not allocate a second near-capacity coefficient bank.
            with preparation_phase("reuse_material_preparation"):
                config, sources, monitors = _prepare_compilation(
                    request, reusable.grid, reusable.sharding, _wavevector(request)
                )
                program = replace(
                    reusable, config=config, sources=sources, monitors=monitors
                )

    if tuning is not None:
        from .cuda.mstep.tuning import select_program

        program = select_program(program, signature, tuning)
    if cuda_budget:
        from .memory import _cuda_working_set

        _cuda_working_set(program, donate_state=True, enforce=True)
    _PROGRAM_CACHE[signature] = program
    if len(_PROGRAM_CACHE) > _MAX_COMPILED_PROGRAMS:
        _PROGRAM_CACHE.popitem(last=False)
    return program


_FIELD_GROUPS = {
    "yee_fields": _FIELD_COMPONENTS,
    "material_center_grids": (
        "permittivity",
        "conductivity",
        "permeability",
        "total_conductivity",
    ),
    "component_material_grids": tuple(
        prefix + axis for prefix in ("eps_", "sig_", "sigma_m_h") for axis in "xyz"
    ),
    "field_masks": (
        "tm_ez_mask",
        "tm_hx_mask",
        "tm_hy_mask",
        *(c.lower() + "_metal_mask" for c in _FIELD_COMPONENTS),
    ),
}

_REFERENCED_COEFFICIENTS = {
    prefix + axis
    for prefix in (
        "h_sigma_m_",
        "e_conductivity_",
        "e_permittivity_",
        "e_inverse_diagonal_",
    )
    for axis in "xyz"
} | {"e_inverse_offdiagonal"}


def _add_memory_arrays(entries, name, value, category, residency="persistent"):
    """Flatten array tuples into stable allocation-report entries."""
    from .material_blocks import MaterialBlocks
    from .tensor_regions import TensorRegion

    if isinstance(value, MaterialBlocks):
        for part in ("values", "headers"):
            _add_memory_arrays(
                entries, name + "." + part, getattr(value, part), category, residency
            )
        return
    if isinstance(value, TensorRegion):
        _add_memory_arrays(entries, name + ".values", value.values, category, residency)
        return
    try:
        shape, dtype = tuple(int(v) for v in value.shape), np.dtype(value.dtype)
    except Exception:
        if isinstance(value, tuple):
            for index, item in enumerate(value):
                _add_memory_arrays(
                    entries, f"{name}[{index}]", item, category, residency
                )
        return
    entries.append(
        {
            "name": str(name),
            "category": str(category),
            "residency": str(residency),
            "shape": list(shape),
            "dtype": str(dtype),
            "bytes": int(np.prod(shape, dtype=np.int64) * dtype.itemsize),
        }
    )


def _memory_summary(entries):
    categories, residencies = {}, {}
    for entry in entries:
        size = int(entry["bytes"])
        category, residency = entry["category"], entry["residency"]
        categories[category] = categories.get(category, 0) + size
        residencies[residency] = residencies.get(residency, 0) + size
    total = sum(int(entry["bytes"]) for entry in entries)
    return {
        "total_bytes": total,
        "total_gib": total / 1024**3,
        "totals_by_category": categories,
        "totals_by_residency": residencies,
        "entries": entries,
    }


def _compiled_memory_entries(program):
    from .material_blocks import MaterialBlocks

    owned, referenced = [], []
    for name, value in program.coefficients._asdict().items():
        if name in _REFERENCED_COEFFICIENTS and not isinstance(value, MaterialBlocks):
            _add_memory_arrays(
                referenced, name, value, "compiled_referenced_inputs", "reference"
            )
        else:
            _add_memory_arrays(owned, name, value, "compiled_update_coefficients")

    def add_fields(
        item: Any, prefix: str, names: tuple[str, ...], category: str
    ) -> None:
        for name in names:
            _add_memory_arrays(owned, f"{prefix}.{name}", getattr(item, name), category)

    dispersion = getattr(program, "dispersion", None)
    if dispersion is not None:
        category = "dispersion_coefficients"
        interface_fields = (
            "indices",
            "fractions",
            "weight",
            "epsilon",
            "a",
            "b",
            "response",
            "harmonic_inf",
            "harmonic_step",
            "delta",
        )
        for items, prefix, state, names in (
            (dispersion.regions, "dispersion", "polarization", ("a", "b", "weights")),
            (
                dispersion.interfaces,
                "interface",
                "interface_polarization",
                interface_fields,
            ),
        ):
            for index, item in enumerate(items):
                add_fields(item, f"{prefix}[{index}]", names, category)
                shape = SimpleNamespace(shape=item.shape, dtype=np.complex64)
                _add_memory_arrays(
                    owned, f"{state}[{index}]", shape, "polarization_state", "runtime"
                )
        for component, *arrays in dispersion.coefficients:
            for name, value in zip(
                ("ratio", "inverse", "response"), arrays, strict=True
            ):
                _add_memory_arrays(
                    owned, f"dispersion.{component}.{name}", value, category
                )

    cpml, metallic = program.boundary.cpml, program.boundary.metallic
    for phase, terms in (("h", cpml.h_terms), ("e", cpml.e_terms)):
        for index, term in enumerate(terms):
            add_fields(
                term,
                f"cpml_{phase}[{index}]",
                ("a", "b", "inv_kappa"),
                "compiled_static_terms",
            )
    for field in dataclass_fields(metallic):
        name = field.name.replace("_mask", "_metal_mask")
        _add_memory_arrays(
            owned, name, getattr(metallic, field.name), "compiled_static_terms"
        )
    for index, source in enumerate(program.sources):
        add_fields(source, f"sources[{index}]", ("coeff", "waveform"), "sources")
    for index, monitor in enumerate(program.monitors):
        names = tuple(field.name for field in dataclass_fields(monitor))
        add_fields(monitor, f"monitors[{index}]", names, "monitors")
    return owned, referenced


def _compiled_memory_report(program):
    owned, referenced = _compiled_memory_entries(program)
    runtime = empty_monitor_values(program)
    for name in MONITOR_FIELDS:
        _add_memory_arrays(
            owned, f"monitor_state.{name}", runtime[name], "monitor_state", "runtime"
        )

    layout, config = program.sharding.layout, program.config
    report = _memory_summary(owned)
    report["referenced_inputs"] = _memory_summary(referenced)
    report["config"] = {
        "num_steps": int(config.num_steps),
        "is_3d": bool(config.is_3d),
        "loop_kind": config.loop_kind,
        "use_cpml_3d": bool(config.is_3d and program.boundary.cpml.enabled),
        "sharding": {
            "enabled": bool(layout.enabled),
            "axis": layout.axis_name,
            "num_devices": int(layout.num_devices),
            "backend": layout.backend,
            "logical_shapes": {k: list(v) for k, v in layout.logical_shapes.items()},
            "padded_shapes": {k: list(v) for k, v in layout.padded_shapes.items()},
        },
    }
    if layout.enabled:
        report["per_device_total_bytes"] = int(
            np.ceil(report["total_bytes"] / layout.num_devices)
        )
        report["per_device_total_gib"] = report["per_device_total_bytes"] / 1024**3
    return report


def simulation_memory_estimate(
    simulation,
    *,
    include_compiled: bool = True,
    num_steps: int | None = None,
    sharding=None,
) -> dict:
    """Return deterministic array storage derived from a compiled program."""
    program = simulation.compile(num_steps=num_steps, sharding=sharding)
    fields, entries = program.grid, []
    for category, names in _FIELD_GROUPS.items():
        for name in names:
            if hasattr(fields, name):
                _add_memory_arrays(
                    entries, f"fields.{name}", getattr(fields, name), category
                )
    pml_data = getattr(fields, "pml_data", None)
    if isinstance(pml_data, Mapping):
        for name, value in pml_data.items():
            _add_memory_arrays(entries, f"pml_data.{name}", value, "pml_data")

    report = _memory_summary(entries)
    report.update(
        grid_shape_zyx=[int(v) for v in fields.permittivity.shape],
        is_3d=bool(simulation.is_3d),
    )
    if include_compiled:
        compiled = _compiled_memory_report(program)
        report["compiled"] = compiled
        report["total_with_compiled_bytes"] = (
            report["total_bytes"] + compiled["total_bytes"]
        )
        report["total_with_compiled_gib"] = (
            report["total_with_compiled_bytes"] / 1024**3
        )
    return report
