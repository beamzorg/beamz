"""Assemble grid, boundary, device and metric data for a compiled plan."""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from dataclasses import replace
from types import MappingProxyType, SimpleNamespace
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np

import beamz.simulation.compile.physics.kernels as ops
from beamz import _region_array
from beamz.devices._boundary_compile import BoundaryData
from beamz.devices._immutable import immutable_snapshot
from beamz.devices.boundaries import bloch_storage_phases, bloch_wavevector
from beamz.devices.monitors.compiler import compile_monitor_specs
from beamz.devices.sources.compiler import compile_source_specs
from beamz.lattice import (
    _ACTIVE_2D,
    _FIELD_COMPONENTS,
    _assemble_materials,
    _inverse_distances,
    yee_curl_terms,
)
from beamz.simulation.compile.arrays import region_materials
from beamz.simulation.compile.resources.preparation_trace import trace_preparation
from beamz.simulation.execute.sharding.placement import normalize_sharding_config
from beamz.simulation.model import (
    BoundaryPlan,
    CompiledGrid,
    CpmlPlan,
    DerivativeMetricPlan,
    MetallicPlan,
    RunConfig,
    RunSpec,
    ShardingPlan,
    SimulationRequest,
)


def _run_fields(run):
    return {field.name: getattr(run, field.name) for field in dataclass_fields(RunSpec)}


def _loop_kind(value):
    value = str(value).strip().lower()
    if value in {"fori", "fori_loop", "fori-loop"}:
        return "fori_loop"
    if value != "scan":
        raise ValueError("Invalid BEAMZ_COMPILED_LOOP_KIND (use: scan, fori_loop).")
    return value


def _compile_derivative_metrics(
    material_grid, periodic_axes: frozenset[int] = frozenset()
) -> DerivativeMetricPlan:
    """Precompute O(nx + ny + nz) staggered inverse-distance metrics."""
    kind = material_grid.metric_kind
    empty = jnp.zeros((0,), dtype=jnp.float32)
    forward, backward = [empty] * 3, [empty] * 3
    if kind != "isotropic_uniform":
        assert material_grid.grid is not None
        ndim = len(material_grid.shape)
        for i, axis in enumerate("xyz"[:ndim]):
            widths = material_grid.grid.cell_widths(axis)
            if kind == "axis_uniform":
                metric = jnp.asarray(1.0 / float(widths[0]), dtype=jnp.float32)
                forward[i] = backward[i] = metric
                continue
            periodic = ndim - i - 1 in periodic_axes
            for reverse, metrics in ((False, forward), (True, backward)):
                values = _inverse_distances(widths, backward=reverse, periodic=periodic)
                metrics[i] = jnp.asarray(values, dtype=jnp.float32)
    return DerivativeMetricPlan(*forward, *backward)


@trace_preparation("cpml_plan")
def _compile_cpml_plan(
    fields: CompiledGrid, config: RunConfig, edges: frozenset[str]
) -> CpmlPlan:
    """Compile every active derivative into the same packed coefficient record."""
    data = fields.pml_data
    if data and not config.is_3d:
        data = data.get(f"{config.polarization_2d}_xy_cpml")
    if not fields.has_cpml or not data:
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
                dt=config.dt,
                full_shape=fields.component_shapes[term.target],
            )
            for term in yee_curl_terms(phase, config.is_3d, config.polarization_2d)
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

    run, domain = request.run, request.domain
    resolution = float(request.materials.resolution)
    dt, num_steps = float(run.dt), int(run.num_steps)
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
        run.t0,
        run.total_steps,
        domain,
        grid=logical_fields.geometry,
    )
    monitor_specs = compile_monitor_specs(
        request.monitors,
        logical_fields,
        layout.padded_shapes,
        domain.plane_2d,
        host=request._native_preparation,
    )
    settings = _run_fields(run)
    del settings["total_steps"]
    settings.update(
        dt=dt,
        num_steps=num_steps,
        t0=float(run.t0),
        loop_kind=_loop_kind(run.loop_kind),
        sharding=effective_sharding,
        backend=str(run.backend),
        source_single_slab_dense=bool(run.source_single_slab_dense),
        cuda_flags=int(run.cuda_flags),
        cuda_graph_cache_capacity=int(run.cuda_graph_cache_capacity),
    )
    config = RunConfig(
        resolution=resolution,
        plane_2d=domain.plane_2d,
        is_3d=bool(domain.is_3d),
        metric_kind=request.materials.metric_kind,
        polarization_2d=domain.polarization_2d,
        **settings,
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
            _region_array.constant_array(shape, 0, dtype=field_dtype)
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
    direct = {}
    if material_grid.uses_direct_yee_materials:
        from beamz._plane_array import plane_owner

        for name, raw in boundary_data.yee_materials.items():
            value = raw if isinstance(raw, _region_array.RegionArray) else array(raw)
            if (
                region_setup
                and value.ndim
                and not isinstance(value, _region_array.RegionArray)
                and plane_owner(value) is None
            ):
                value = _region_array.RegionArray(
                    value.shape, value.dtype, value.__getitem__
                )
            direct[name] = value

    def seam(value: Any) -> Any:
        from beamz.simulation.compile.physics.dispersion import periodic_support_average

        return jnp.asarray(
            periodic_support_average(
                value,
                material_grid.shape,
                boundary_data.periodic_axes,
                material_grid.grid,
            )
        )

    materials = _assemble_materials(
        SimpleNamespace(**values),
        direct,
        regional=region_materials.sample_material if region_setup else None,
        seam=seam if boundary_data.periodic_axes else None,
    )
    return CompiledGrid(**values, materials=materials, **dict(materials.items()))


def _compile_boundary(
    fields: CompiledGrid, config: RunConfig, boundary: BoundaryData
) -> BoundaryPlan:
    """Assemble canonical CPML and metallic values on the logical lattice."""
    edges = boundary.metallic_edges
    return BoundaryPlan(
        metallic_edges_2d=frozenset() if config.is_3d else edges,
        periodic_axes=boundary.periodic_axes,
        periodic_phases=bloch_storage_phases(
            fields.boundaries,
            fields.geometry,
            is_3d=config.is_3d,
            plane_2d=config.plane_2d,
        ),
        cpml=_compile_cpml_plan(fields, config, edges),
        metallic=MetallicPlan(*(fields.metallic_masks[c] for c in _FIELD_COMPONENTS)),
        material_shape=tuple(int(value) for value in fields.material_grid.shape),
        logical_component_shapes=fields.component_shapes,
    )


def _minimum_material(values: Any = "") -> float:
    from beamz._plane_array import material_planes

    array = _region_array.broadcast_base(np.asarray(values))
    physical = material_planes(array, unique=True)
    if physical is not None:
        return min(float(np.min(plane)) for plane in physical)
    return float(np.min(array))


def _check_magnetic_cfl(request: Any = "") -> None:
    """Bound the newly admitted fast magnetic media before allocating a grid."""
    from beamz.design.anisotropic import packed_to_matrix

    materials = request.materials
    domain = request.domain
    active = _FIELD_COMPONENTS if domain.is_3d else _ACTIVE_2D[domain.polarization_2d]

    def minimum(phase, prefix, fallback):
        return min(
            _minimum_material(materials.yee_materials.get(prefix + name[-1], fallback))
            for name in active
            if name.startswith(phase)
        )

    mu = minimum("H", "mu_h", materials.permeability)
    if mu >= 1 and not (
        request.run.backend == "jax" and materials.uses_magnetic_tensors
    ):
        return
    epsilon = minimum("E", "eps_", materials.permittivity)
    # Coupled electric supports need the smallest eigenvalue, not their diagonal
    # mean. Only fast magnetic media pay this bounded, conservative preflight.
    for tensor in materials.yee_tensors.values():
        if tensor.shape[0] != 6:
            continue
        for part in _region_array.tiles(tensor.shape[1:], tensor.dtype, budget=1 << 18):
            block = np.asarray(tensor[(slice(None), *part)], dtype=np.float64)
            matrix = packed_to_matrix(np.moveaxis(block, 0, -1))
            epsilon = min(epsilon, float(np.min(np.linalg.eigvalsh(matrix))))
    bound = _vacuum_cfl(request) * np.sqrt(max(0.0, epsilon * mu))
    if request.run.dt > bound * (1 + 1e-6) or not np.isfinite(bound) or bound <= 0:
        raise ValueError(
            f"Magnetic material timestep exceeds the conservative material CFL bound {bound:.9g} s; reduce the time step."
        )


def _vacuum_cfl(request):
    axes = tuple("xyz" if request.domain.is_3d else "xy")
    return request.materials.grid.cfl_time_step(1.0, active_axes=axes)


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
        from beamz.simulation.compile.physics.anisotropic import validate_mode_ports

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
        if materials.grid is None:
            raise ValueError("Dispersive media require physical grid metrics.")
        if request.run.dt > _vacuum_cfl(request) * (1 + 1e-6):
            raise ValueError(
                "Dispersive timestep exceeds the vacuum CFL stability bound."
            )
