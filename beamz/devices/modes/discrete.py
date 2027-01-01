"""BEAMZ-facing discrete mode contract.

This module is intentionally small and data-oriented. BeamZ owns geometry and
Yee-grid placement; the native mode package solves and converts fields into
component planes that the simulation can inject without another interpretation
layer.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, field, replace
from dataclasses import fields as dataclass_fields
from typing import Any, Literal, TypedDict, cast

import numpy as np

from beamz._cache_tokens import cache_token
from beamz.const import LIGHT_SPEED
from beamz.design.grid import RectilinearGrid
from beamz.devices._immutable import _convert, immutable_snapshot, readonly_array
from beamz.devices._placement import snap_rectilinear_edge_interval
from beamz.lattice import _FIELD_COMPONENTS as _COMPONENTS
from beamz.lattice import component_axis_offsets_3d

from . import _sampling
from ._cache import _SolveCache
from ._sampling import _axis_edges, _center_nodes
from ._symmetry import (
    _symmetry_report,
    material_symmetric,
    mirror_closed,
    project_mode_symmetry,
)
from ._yee import (
    refine_x_mode_at_fixed_beta,
    transverse_grid_metrics,
    validate_x_mode_refinement,
)
from .constitutive import _tensor_shape, require_uniform_normal_spacing
from .fields import (
    SIGNED_AXES,
    AxisName,
    ComponentIndex,
    DirectionName,
    _axis_coordinate,
    _axis_index,
    _direction_sign,
    _dominant_phase,
    _modal_power,
    _normalize_profiles,
    _numeric_wave_number,
    _phase_delay,
    _unit_amplitude,
)
from .fields import solver_axes as _solver_axes_for_axis
from .policy import (
    candidate_counts,
    ranked_candidates,
    requested_modes,
    validate_selection,
)
from .policy import (
    candidate_rank as candidate_rank,
)
from .result import Result
from .solver import solve_grid

PolarizationName = Literal["te", "tm"]

_LOGGER = logging.getLogger(__name__)

DISCRETE_MODE_CONTRACT = "beamz.devices.modes.DiscreteMode/v1"
_AXIS_INDEX: dict[AxisName, Literal[0, 1, 2]] = {"x": 0, "y": 1, "z": 2}


_COMPONENT_MEDIA = ("component_permittivity", "component_permeability")
_PACKED_MEDIA = ("yee_tensors", "magnetic_tensors")
_PLANE_MEDIA = (
    "diagonal_permittivity",
    "diagonal_permeability",
    "offdiagonal_permittivity",
    "offdiagonal_permeability",
)


class _ModeCandidate(TypedDict):
    neff: complex
    fields: dict[str, np.ndarray]


@dataclass(frozen=True)
class ModePlaneSpec:
    """Exact mode-plane metadata passed to the BeamZ-native solver.

    ``scalar_permittivity`` uses ``transverse_axes`` order, not the solver's
    internal local-axis order. For example, an x-normal BeamZ plane is usually
    stored as ``("z", "y")``.
    """

    scalar_permittivity: np.ndarray
    frequency: float
    resolution: float
    dt: float | None
    axis: AxisName
    direction: DirectionName
    transverse_axes: tuple[AxisName, AxisName]
    grid_shape: tuple[int, int, int]
    center: tuple[float, float, float]
    width: float
    height: float
    plane_index: int
    offset_index: int
    mode_index: int = 0
    polarization: PolarizationName | None = None
    target_neff: float | None = None
    num_modes: int | None = None
    solver_direction: DirectionName | None = None
    aperture_pad_cells: int = 2
    aperture_window_alpha: float = 0.0
    component_permittivity: Mapping[str, np.ndarray] = field(default_factory=dict)
    component_permeability: Mapping[str, np.ndarray] = field(default_factory=dict)
    diagonal_permittivity: Mapping[str, np.ndarray] = field(default_factory=dict)
    diagonal_permeability: Mapping[str, np.ndarray] = field(default_factory=dict)
    yee_tensors: Mapping[str, np.ndarray] = field(default_factory=dict)
    offdiagonal_permittivity: Mapping[str, np.ndarray] = field(default_factory=dict)
    # Packed permeability on H supports (mu_hx, mu_hy, mu_hz) and cell centers
    # (mu_cell) for full-tensor ports in magnetic media; empty means mu=1.
    magnetic_tensors: Mapping[str, np.ndarray] = field(default_factory=dict)
    offdiagonal_permeability: Mapping[str, np.ndarray] = field(default_factory=dict)
    # Guarded by joint field, power, energy, and discrete-Maxwell validation.
    yee_refinement: bool = True
    grid: RectilinearGrid | None = None
    force_symmetry: bool = False
    min_aperture_fraction: float | None = None
    # In transverse_axes order. An internal crop can include its upper Yee node.
    interior_high: tuple[bool, bool] = field(default=(False, False), kw_only=True)
    interior_low: tuple[bool, bool] = field(default=(False, False), kw_only=True)

    def _normalize_geometry(self, shape) -> None:
        axis = str(self.axis).lower()
        if axis not in _AXIS_INDEX:
            raise ValueError("axis must be one of 'x', 'y', or 'z'")
        object.__setattr__(self, "axis", axis)

        for name in ("direction", "solver_direction"):
            raw = getattr(self, name)
            if name == "solver_direction" and raw is None:
                raw = self.direction
            direction = str(raw).lower()
            if direction not in SIGNED_AXES:
                raise ValueError(
                    f"{name} must be one of '+x', '-x', '+y', '-y', '+z', '-z'"
                )
            if direction[1] != axis:
                raise ValueError(f"{name} axis must match axis")
            object.__setattr__(self, name, direction)

        transverse_axes = tuple(str(value).lower() for value in self.transverse_axes)
        expected_axes = _solver_axes_for_axis(self.axis)
        if set(transverse_axes) != set(expected_axes) or len(transverse_axes) != 2:
            raise ValueError(
                f"transverse_axes must be a permutation of {expected_axes!r}"
            )
        object.__setattr__(self, "transverse_axes", transverse_axes)
        for name in ("interior_high", "interior_low"):
            flags = tuple(getattr(self, name))
            if len(flags) != 2 or not all(
                isinstance(v, (bool, np.bool_)) for v in flags
            ):
                raise ValueError(f"{name} must contain two boolean edge flags")
            object.__setattr__(self, name, flags)

        grid_shape = tuple(int(v) for v in self.grid_shape)
        if len(grid_shape) != 3 or any(v <= 1 for v in grid_shape):
            raise ValueError("grid_shape must contain three dimensions larger than one")
        object.__setattr__(self, "grid_shape", grid_shape)
        if self.grid is not None:
            if not isinstance(self.grid, RectilinearGrid):
                raise TypeError("grid must be a RectilinearGrid or None")
            if self.grid.shape_zyx != grid_shape:
                raise ValueError(
                    f"grid shape {self.grid.shape_zyx} does not match {grid_shape}"
                )
            if shape != tuple(grid_shape["zyx".index(a)] for a in transverse_axes):
                raise ValueError(
                    "scalar_permittivity shape must match the grid's transverse cells"
                )

    def __post_init__(self) -> None:
        validate_selection(self)
        eps = readonly_array(self.scalar_permittivity, dtype=np.complex128)
        if eps.ndim != 2:
            raise ValueError("scalar_permittivity must be a 2D transverse plane")
        object.__setattr__(self, "scalar_permittivity", eps)
        self._normalize_geometry(eps.shape)
        for name in _COMPONENT_MEDIA + _PACKED_MEDIA + _PLANE_MEDIA:
            value = getattr(self, name)
            if name.startswith("diagonal_"):
                unknown = set(value) - {"xx", "yy", "zz"}
                if unknown:
                    raise ValueError(
                        f"{name} has unknown components: {', '.join(sorted(unknown))}"
                    )
                for component, array in value.items():
                    if np.asarray(array).shape != eps.shape:
                        raise ValueError(
                            f"{name}[{component!r}] must have shape {eps.shape}"
                        )
            object.__setattr__(self, name, immutable_snapshot(value))

        if self.yee_tensors:
            self._validate_full_tensor_supports(self.axis)

        for name in ("frequency", "resolution", "dt"):
            if name == "dt" and self.dt is None:
                continue
            value = float(getattr(self, name))
            if not 0 < value < np.inf:
                suffix = " when provided" if name == "dt" else ""
                raise ValueError(f"{name} must be finite and positive{suffix}")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "center", tuple(map(float, self.center)))
        _convert(self, float, "width", "height", "aperture_window_alpha")
        _convert(self, int, "plane_index", "offset_index", "mode_index")
        if self.num_modes is not None:
            _convert(self, int, "num_modes")
        _convert(self, int, "aperture_pad_cells")
        _convert(self, bool, "yee_refinement")

        if self.polarization is not None:
            pol = str(self.polarization).lower()
            if pol not in {"te", "tm"}:
                raise ValueError("polarization must be 'te', 'tm', or None")
            object.__setattr__(self, "polarization", pol)

    def _at_index(self, index: int) -> ModePlaneSpec:
        """Select a member without copying or revalidating immutable materials."""
        if self.mode_index == index:
            return self
        member = copy(self)
        object.__setattr__(member, "mode_index", int(index))
        return member

    def _validate_full_tensor_supports(self, axis) -> None:
        """Check the packed constitutive supports of a full-tensor port."""

        required = {"eps_x", "eps_y", "eps_z", "eps_node"}
        if set(self.yee_tensors) != required:
            raise ValueError(
                "Full-tensor modes require all electric-support and shared-node tensors"
            )
        if self.dt is None or not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError(
                "Full-tensor modes require a positive propagation timestep"
            )
        require_uniform_normal_spacing(self.grid, axis)
        if self.polarization is not None or self.force_symmetry:
            raise ValueError(
                "Full-tensor modes require polarization=None and force_symmetry=False"
            )
        if not self.component_permeability:
            raise ValueError(
                "Full-tensor modes require Yee-sampled permeability components"
            )
        if self.magnetic_tensors:
            if set(self.magnetic_tensors) != {"mu_hx", "mu_hy", "mu_hz", "mu_cell"}:
                raise ValueError(
                    "Full-tensor magnetic modes require all H-support and cell tensors"
                )
        elif any(
            not np.all(np.asarray(v) == 1) for v in self.component_permeability.values()
        ):
            raise ValueError(
                "Full-tensor modes in magnetic media require packed magnetic tensors"
            )
        normal = "zyx".index(axis) + 1
        for name, values in {**self.yee_tensors, **self.magnetic_tensors}.items():
            expected = _tensor_shape(name, self.grid_shape)
            if np.asarray(values).shape != (6, *expected):
                raise ValueError(
                    f"{name} must cover the complete packed Yee support {(6, *expected)}"
                )

            if not np.isfinite(values).all() or np.any(np.imag(values)):
                raise ValueError(
                    "Full-tensor modes require finite real constitutive tensors"
                )
            if not np.allclose(
                values, np.take(values, [0], axis=normal), rtol=1e-6, atol=1e-12
            ):
                raise ValueError(
                    "Full-tensor modes require longitudinally invariant constitutive support"
                )
            xx, yy, zz, xy, xz, yz = np.real(values)
            determinant = (
                xx * yy * zz + 2 * xy * xz * yz - xx * yz**2 - yy * xz**2 - zz * xy**2
            )
            if (
                np.any(xx <= 0)
                or np.any(xx * yy - xy**2 <= 0)
                or np.any(determinant <= 0)
            ):
                raise ValueError(
                    "Full-tensor modes require positive-definite constitutive tensors"
                )


@dataclass(frozen=True)
class DiscreteMode:
    """Mode solved and shaped directly for BEAMZ component lattices."""

    neff: complex
    profiles: dict[str, np.ndarray]
    backward_profiles: dict[str, np.ndarray]
    component_indices: dict[str, ComponentIndex]
    axis: AxisName
    direction: DirectionName
    transverse_axes: tuple[AxisName, AxisName]
    phase_reference_component: str
    phase_reference_coord: float
    phase_plane_coord: float
    k_num_axis: float
    power_scale: float
    diagnostics: dict[str, object]
    integration_weights: dict[str, np.ndarray] = field(default_factory=dict)

    def component(self, name: str) -> np.ndarray:
        """Return one component profile."""
        try:
            return self.profiles[name]
        except KeyError as exc:
            raise ValueError(f"Unknown component {name!r}") from exc


@dataclass(frozen=True)
class _SolverMode:
    """Selected collocated eigenmode before any launch preparation."""

    neff: complex
    fields: dict[str, np.ndarray]
    transverse_axes: tuple[AxisName, AxisName]
    grid_edges: tuple[np.ndarray, ...]
    diagnostics: dict[str, object]


def solve_solver_mode(spec: ModePlaneSpec, *, basis_cache=None) -> _SolverMode:
    basis = _shared_mode_basis(spec, basis_cache=basis_cache)
    selected, fields, _, diagnostics = _prepare_solver_fields(spec, basis)
    return _SolverMode(
        neff=complex(selected["neff"]),
        fields=fields,
        transverse_axes=spec.transverse_axes,
        grid_edges=tuple(_axis_edges(spec, axis) for axis in spec.transverse_axes),
        diagnostics={
            **diagnostics,
            "contract": "solver_preview",
            "field_representation": "solver",
            "processing_stage": "solver_fields_colocated_before_launch_preparation",
            "full_tensor_operator": bool(
                spec.offdiagonal_permittivity or spec.offdiagonal_permeability
            ),
        },
    )


def solve_beamz_mode(spec: ModePlaneSpec) -> DiscreteMode:
    """Solve and return a BEAMZ-shaped discrete mode."""
    return _solve_beamz_mode(spec)


# Only analysis opts into reuse; keys retain content tokens, not simulations.
_CANDIDATE_CACHE: _SolveCache[Result] = _SolveCache(
    max_entries=32, max_bytes=64 * 1024 * 1024
)
_MODE_CACHE: _SolveCache[DiscreteMode] = _SolveCache(
    max_entries=128, max_bytes=64 * 1024 * 1024
)


def _solve_cached_beamz_mode(spec: ModePlaneSpec) -> DiscreteMode:
    """Cache by all spec inputs, including materials, grid and solver settings."""
    if not isinstance(spec, ModePlaneSpec):
        raise TypeError("spec must be a ModePlaneSpec")
    return _MODE_CACHE.get_or_compute(
        (solve_grid, cache_token(spec)),
        lambda: _solve_beamz_mode(spec, candidate_cache=_CANDIDATE_CACHE),
    )


def _solve_candidate_pool(cache: _SolveCache[Result] | None, **kwargs) -> Result:
    if cache is None:
        return solve_grid(**kwargs)
    return cache.get_or_compute(
        (solve_grid, cache_token(kwargs)), lambda: solve_grid(**kwargs)
    )


def _solve_beamz_mode(
    spec: ModePlaneSpec,
    *,
    candidate_cache: _SolveCache[Result] | None = None,
    basis_cache: dict | None = None,
) -> DiscreteMode:
    if not isinstance(spec, ModePlaneSpec):
        raise TypeError("spec must be a ModePlaneSpec")

    # Use the same discrete Maxwell/refinement contract for x/y ports.
    # The legacy y conversion skipped Yee refinement, biasing transmission
    # when input and output ports used different axes on the same uniform grid.
    caches: dict[str, Any] = dict(
        candidate_cache=candidate_cache, basis_cache=basis_cache
    )
    if (
        (spec.axis == "y" or (spec.axis == "z" and spec.yee_tensors))
        and spec.component_permittivity
        and (
            spec.yee_tensors
            or spec.grid is None
            or spec.grid.metric_kind == "isotropic_uniform"
        )
    ):
        return _solve_mode_in_x_frame(spec, **caches)
    return _prepare_discrete_mode(spec, _shared_mode_basis(spec, **caches))


def _shared_mode_basis(spec, *, candidate_cache=None, basis_cache=None):
    if basis_cache is None:
        return _resolve_mode_basis(spec, candidate_cache=candidate_cache)
    # All indices of a single preview frequency share the final candidate pool.
    family = {
        f.name: getattr(spec, f.name)
        for f in dataclass_fields(spec)
        if f.name != "mode_index"
    }
    key = solve_grid, requested_modes(spec), cache_token(family)
    if key not in basis_cache:
        basis_cache[key] = _resolve_mode_basis(spec, candidate_cache=candidate_cache)
    return basis_cache[key]


@dataclass(frozen=True)
class _ResolvedModeBasis:
    # Solver arrays can be released once the collocated candidates are available.
    solver_info: dict[str, Any]
    candidates: tuple[_ModeCandidate, ...]
    fractions: tuple[float, ...]
    candidate_count: int
    qualifying_count: int | None


def _resolve_mode_basis(
    spec: ModePlaneSpec, *, candidate_cache=None
) -> _ResolvedModeBasis:
    """Resolve the shared requested family before assigning any output indices."""
    solver_axes = _solver_axes_for_axis(spec.axis)
    # Preserve the uniform solver's micrometre step before multiplying by index.
    solver_edges = [
        tuple(map(float, _axis_edges(spec, axis, unit=1e-6))) for axis in solver_axes
    ]
    requested = requested_modes(spec)
    # A single eigenpair cannot be reordered by polarization.
    mode_count = (
        2 * requested + 5
        if spec.polarization is not None or spec.num_modes is None
        else requested
    )

    tensors = _sampling.solver_materials(
        spec.axis,
        spec.transverse_axes,
        {
            "xx": spec.scalar_permittivity,
            **spec.diagonal_permittivity,
            **spec.offdiagonal_permittivity,
        },
        {**spec.diagonal_permeability, **spec.offdiagonal_permeability},
        spec=spec,
    )

    # A dense substrate spectrum can exhaust the initial pool. Expand the
    # search only for heterogeneous cross sections with a confinement target.
    search = (
        spec.min_aperture_fraction is not None
        and np.ptp(np.real(spec.scalar_permittivity)) > 1e-12
    )
    for count in candidate_counts(mode_count, spec.scalar_permittivity.size, search):
        result = _solve_candidate_pool(
            candidate_cache,
            **tensors,
            x_edges=solver_edges[0],
            y_edges=solver_edges[1],
            freqs=[spec.frequency],
            direction=str(spec.solver_direction)[0],
            num_modes=count,
            target_neff=spec.target_neff,
            normal_axis=_AXIS_INDEX[spec.axis],
        )

        candidates, fractions, qualifying = _sort_modes(
            _candidate_modes(result, spec), spec
        )
        if not search or qualifying >= requested:
            break
    return _ResolvedModeBasis(
        result.solver_info or {},
        candidates,
        fractions,
        count,
        qualifying if search else None,
    )


def _prepare_solver_fields(spec: ModePlaneSpec, basis: _ResolvedModeBasis):
    """Select, phase-align and validate symmetry without launch processing."""
    candidates = basis.candidates
    if basis.qualifying_count is not None and spec.mode_index >= basis.qualifying_count:
        raise ValueError(
            "No requested mode meets min_aperture_fraction in the candidate pool; enlarge the aperture, adjust target_neff or num_modes, or explicitly disable aperture preference with min_aperture_fraction=None"
        )
    if spec.mode_index >= len(candidates):
        raise ValueError(
            f"Requested mode_index={spec.mode_index}, but only {len(candidates)} modes are available"
        )
    selected = candidates[spec.mode_index]
    fields = selected["fields"]
    phase_component = _select_phase_reference_component(
        spec.axis, spec.polarization, fields
    )
    rotation = np.exp(-1j * _dominant_phase(fields[phase_component]))
    aligned = {name: value * rotation for name, value in fields.items()}

    if spec.force_symmetry:
        axes = spec.transverse_axes
        edges = tuple(_axis_edges(spec, axis) for axis in axes)
        centers = tuple(_center_nodes(edge, 0) for edge in edges)
        midpoints = tuple(spec.center[_AXIS_INDEX[axis]] for axis in axes)
        materials = {**spec.component_permittivity, **spec.component_permeability}
        rejected = []
        for dimension, axis in enumerate(axes):
            storage = "zyx".index(axis)
            for name, values in materials.items():
                support = centers if component_axis_offsets_3d(name)[axis] else edges
                coords = support[dimension]
                if (
                    values.ndim != 3
                    or values.shape[storage] != len(coords)
                    or not mirror_closed(coords, midpoints[dimension])
                    or not material_symmetric(values, storage)
                ):
                    rejected.append(axis)
                    break
        aligned, symmetry_diagnostics = project_mode_symmetry(
            aligned,
            requested=True,
            edges=edges,
            axes=axes,
            center=midpoints,
            materials=[
                spec.scalar_permittivity,
                *spec.diagonal_permittivity.values(),
                *spec.diagonal_permeability.values(),
            ],
            supports=dict.fromkeys(aligned, centers),
            rejected_axes=rejected,
        )
    else:
        symmetry_diagnostics = _symmetry_report(False, (), {})
    edge_fraction = _mode_edge_fraction(aligned)
    if edge_fraction > 0.01:
        _LOGGER.warning(
            "Mode %s at %g Hz does not decay at the solve boundaries "
            "(edge electric intensity fraction %.3g). Enlarge the "
            "source/monitor aperture or set ModeSpec.solver_padding_cells explicitly.",
            spec.mode_index,
            spec.frequency,
            edge_fraction,
        )
    return (
        selected,
        aligned,
        phase_component,
        {
            **symmetry_diagnostics,
            "mode_index": spec.mode_index,
            "candidate_count": basis.candidate_count,
            "selected_neff": complex(selected["neff"]),
            "aperture_fraction": basis.fractions[spec.mode_index],
            "solver_info": basis.solver_info,
            "edge_intensity_fraction": edge_fraction,
            "fields_decay_at_boundary": edge_fraction <= 0.01,
        },
    )


def _prepare_discrete_mode(
    spec: ModePlaneSpec, basis: _ResolvedModeBasis
) -> DiscreteMode:
    """Prepare one member without modifying the shared candidate fields."""
    selected, aligned, phase_component, solver_diagnostics = _prepare_solver_fields(
        spec, basis
    )
    solver_axes = _solver_axes_for_axis(spec.axis)
    profiles, indices, integration_weights, initial_power = _build_profiles(
        aligned, spec
    )
    sign = _direction_sign(spec.direction)
    neff = complex(selected["neff"])

    def coordinate(component, index):
        return _axis_coordinate(component, index, spec.axis, spec.resolution, spec.grid)

    phase_ref_coord = coordinate(
        phase_component, _axis_index(indices.get(phase_component), spec.axis)
    )
    omega = 2.0 * np.pi * spec.frequency
    normal_spacing = (
        float(spec.grid.cell_widths(spec.axis)[spec.plane_index])
        if spec.grid is not None
        else spec.resolution
    )
    k_num = _numeric_wave_number(omega, spec.dt, normal_spacing, neff)
    boundary_neff = _boundary_refractive_index(spec.scalar_permittivity)
    eligible = (
        spec.axis == "x"
        and bool(spec.component_permittivity)
        and neff.real > boundary_neff
    )
    requested = spec.yee_refinement
    attempted = requested and eligible and not spec.yee_tensors
    accepted = False
    rejection_reason = ""
    yee_validation: dict[str, Any] = {}
    residual = ratio = initial_ratio = np.nan
    wave: dict[str, Any] = dict(omega=omega, dt=spec.dt, direction_sign=sign)
    tensor_diagnostics = {}
    if spec.yee_tensors:
        if neff.real <= boundary_neff:
            raise ValueError(
                "Full-tensor ports currently require a confined guided mode; homogeneous/radiation ports are unsupported"
            )
        from ._tensor_yee import refine_tensor_mode

        profiles, k_num, tensor_diagnostics = refine_tensor_mode(
            profiles,
            indices,
            spec.yee_tensors,
            **wave,
            spacing=normal_spacing,
            beta=k_num,
            grid=spec.grid
            if spec.grid is not None and spec.grid.metric_kind != "isotropic_uniform"
            else None,
            magnetic_tensors=spec.magnetic_tensors or None,
        )
        neff = complex(k_num * LIGHT_SPEED / omega)
    elif attempted:
        inputs: dict[str, Any] = dict(
            **wave,
            component_permittivity=spec.component_permittivity,
            component_permeability=spec.component_permeability,
            resolution=normal_spacing,
            transverse_metrics=None
            if spec.grid is None
            else transverse_grid_metrics(indices, spec.grid)[0],
        )
        try:
            candidate, residual, ratio, candidate_k_num, initial_ratio = (
                refine_x_mode_at_fixed_beta(profiles, indices, k_num=k_num, **inputs)
            )
            accepted, yee_validation = validate_x_mode_refinement(
                profiles,
                candidate,
                indices,
                k_num=candidate_k_num,
                **inputs,
                integration_weights=integration_weights,
            )
            rejection_reason = str(yee_validation.get("rejection_reason", ""))
            if accepted:
                profiles, k_num = candidate, float(candidate_k_num)
        except Exception as exc:
            rejection_reason = f"{type(exc).__name__}: {exc}"
        if (
            accepted
            and all(spec.interior_high)
            and all(spec.interior_low)
            and inputs["transverse_metrics"] is None
            and not spec.aperture_window_alpha
            and solver_diagnostics["fields_decay_at_boundary"]
        ):
            from ._cladding import continue_mode

            continued = continue_mode(profiles, indices, k_num=k_num, **inputs)
            if continued is not None:
                fields, beta, exterior, decay, margin = continued
                valid, checks = validate_x_mode_refinement(
                    # Keep the finite branch as an independent identity check.
                    profiles,
                    fields,
                    indices,
                    k_num=beta,
                    **inputs,
                    exterior_curl_h=exterior,
                    integration_weights=integration_weights,
                    minimum_electric_overlap=0.999,
                    minimum_magnetic_overlap=0.999,
                    maximum_maxwell_residual=1e-9,
                )
                if valid:
                    profiles, k_num = fields, float(beta)
                    residual = checks["ampere_residual"]
                    ratio = checks["frequency_ratio"]
                    yee_validation = {
                        **checks,
                        "finite_section": yee_validation,
                        "cladding_decay_per_cell": decay,
                        "cladding_margin_cells": margin,
                    }
    if requested and not eligible:
        rejection_reason = "mode is not eligible for x-normal guided-mode refinement"
    profiles, power_scale, signed_power = _normalize_profiles_by_phase_referenced_flux(
        profiles,
        indices,
        axis=spec.axis,
        d_area=integration_weights,
        direction_sign=sign,
        omega=omega,
        k_num=k_num,
        ref_coord=phase_ref_coord,
        resolution=spec.resolution,
        grid=spec.grid,
    )
    profiles = _runtime_oriented_profiles(profiles, spec.axis, sign)
    if signed_power < 0.0:
        profiles = _backward_mode_from_forward(profiles)
        signed_power = -signed_power
    backward_profiles = _backward_mode_from_forward(profiles, bool(spec.yee_tensors))

    diagnostics = {
        **solver_diagnostics,
        **tensor_diagnostics,
        "full_tensor_operator": bool(spec.yee_tensors),
        "canonical_axis_rotation": bool(spec.yee_tensors),
        "contract": DISCRETE_MODE_CONTRACT,
        "field_representation": "launch",
        "processing_stage": "prepared_launch_fields",
        "normal_axis": spec.axis,
        "transverse_axes": spec.transverse_axes,
        "solver_axes": solver_axes,
        "solver_direction": spec.solver_direction,
        "selected_neff": neff,
        "min_aperture_fraction": spec.min_aperture_fraction,
        "phase_reference": "dominant_h_real_positive",
        "time_convention": (
            "exp(+i omega t); E at integer steps, H at half steps"
            if spec.yee_tensors
            else "exp(-i omega t); E at integer steps, H at half steps"
        ),
        "aperture_window_alpha": spec.aperture_window_alpha,
        "yee_refinement": accepted,
        "yee_refinement_requested": requested,
        "yee_refinement_eligible": eligible,
        "yee_refinement_attempted": attempted,
        "yee_refinement_accepted": accepted,
        "yee_refinement_rejection_reason": rejection_reason,
        "yee_refinement_validation": yee_validation,
        "boundary_neff": float(boundary_neff),
        "yee_residual": float(residual),
        "yee_frequency_ratio": float(ratio),
        "yee_initial_frequency_ratio": float(initial_ratio),
        "power_before_phase_reference": float(initial_power),
        "power_after_phase_reference": float(signed_power),
    }
    return DiscreteMode(
        neff=neff,
        profiles=profiles,
        backward_profiles=backward_profiles,
        component_indices=indices,
        axis=spec.axis,
        direction=spec.direction,
        transverse_axes=spec.transverse_axes,
        phase_reference_component=phase_component,
        phase_reference_coord=float(phase_ref_coord),
        phase_plane_coord=coordinate("E" + solver_axes[0], spec.plane_index),
        k_num_axis=float(k_num),
        power_scale=float(power_scale),
        diagnostics=diagnostics,
        integration_weights=integration_weights,
    )


def _solve_mode_in_x_frame(
    spec: ModePlaneSpec,
    *,
    candidate_cache: _SolveCache[Result] | None = None,
    basis_cache: dict | None = None,
) -> DiscreteMode:
    """Solve a y/z port in an x-normal frame, then transform it back.

    Electric fields are polar vectors; magnetic fields are axial vectors. The
    x/y exchange is a reflection; the z/x/y cycle is a proper rotation.
    Staggered component indices and their material arrays rotate together.
    """
    # Each entry gives the old axis represented by a new (x, y, z) axis.
    axes = spec.axis + "".join(_solver_axes_for_axis(spec.axis))
    to_x, restore = str.maketrans(axes, "xyz"), str.maketrans("xyz", axes)
    order = tuple("zyx".index(a) for a in reversed(axes))
    pairs = _sampling.tensor_pairs(axes)
    packed = [_sampling.TENSOR_ENTRIES.index(pair) for pair in pairs.values()]
    spatial = (0, *(i + 1 for i in order))

    # Component arrays rotate in space. Packed tensors also permute both
    # constitutive indices. Plane data already uses the given transverse order.
    materials = {}
    for key in _COMPONENT_MEDIA:
        materials[key] = {
            name.translate(to_x): np.transpose(values, order)
            if np.ndim(values) == 3
            else values
            for name, values in getattr(spec, key).items()
            if name in _COMPONENTS
        }
    for key in _PACKED_MEDIA:
        materials[key] = {
            name.translate(to_x): np.asarray(v)[packed].transpose(spatial)
            for name, v in getattr(spec, key).items()
        }
    for key in _PLANE_MEDIA:
        source = getattr(spec, key)
        materials[key] = {p: source[q] for p, q in pairs.items() if q in source}

    direction = spec.direction[0] + "x"
    grid = spec.grid
    if grid is not None:
        grid = RectilinearGrid(*(grid.axis_edges("xyz".index(a)) for a in axes))
    canonical = replace(
        spec,
        axis="x",
        direction=direction,
        solver_direction=direction,
        transverse_axes=tuple(a.translate(to_x) for a in spec.transverse_axes),
        grid_shape=tuple(spec.grid_shape[i] for i in order),
        center=tuple(spec.center["xyz".index(a)] for a in axes),
        grid=grid,
        **materials,
    )
    mode = _solve_beamz_mode(
        canonical, candidate_cache=candidate_cache, basis_cache=basis_cache
    )

    # In the dominant-H-positive gauge the reflection changes only the E sign.
    def profiles(values: dict) -> dict:
        return {
            name.translate(restore): (-1 if spec.axis == "y" and name[0] == "E" else 1)
            * v
            for name, v in values.items()
        }

    storage = np.argsort(order)
    indices = {
        k.translate(restore): tuple(idx[i] for i in storage)
        for k, idx in mode.component_indices.items()
    }
    weights = {k.translate(restore): v for k, v in mode.integration_weights.items()}
    diagnostics = dict(mode.diagnostics)
    symmetry = cast(tuple[str, ...], diagnostics["force_symmetry_axes"])
    skipped = cast(Mapping[str, str], diagnostics["force_symmetry_skipped"])
    diagnostics.update(
        normal_axis=spec.axis,
        transverse_axes=spec.transverse_axes,
        solver_axes=_solver_axes_for_axis(spec.axis),
        solver_direction=spec.direction,
        canonical_axis_rotation=True,
        force_symmetry_axes=tuple(a.translate(restore) for a in symmetry),
        force_symmetry_skipped={
            a.translate(restore): reason for a, reason in skipped.items()
        },
    )
    return replace(
        mode,
        axis=spec.axis,
        direction=spec.direction,
        transverse_axes=spec.transverse_axes,
        phase_reference_component=mode.phase_reference_component.translate(restore),
        profiles=profiles(mode.profiles),
        backward_profiles=profiles(mode.backward_profiles),
        component_indices=indices,
        integration_weights=weights,
        diagnostics=diagnostics,
    )


def _mode_edge_fraction(fields) -> float:
    """Discrete electric intensity at the four solve edges.

    This is a sampling diagnostic, not a modal power or confinement fraction.
    Corners belong to both adjacent edges. Inspect untapered solver fields.
    """
    intensity = np.abs(np.asarray(fields["Ex"])) ** 2
    for name in ("Ey", "Ez"):
        intensity = intensity + np.abs(np.asarray(fields[name])) ** 2
    total = float(np.sum(intensity))
    if total <= 0.0 or not np.isfinite(total):
        return 0.0
    edge = sum(
        float(np.sum(values))
        for values in (intensity[0], intensity[-1], intensity[:, 0], intensity[:, -1])
    )
    return edge / total


def _boundary_refractive_index(permittivity: np.ndarray) -> float:
    """Return the largest refractive index touching the mode-plane boundary."""
    eps = np.asarray(permittivity, dtype=np.complex128)
    if eps.ndim != 2 or min(eps.shape) == 0:
        return 0.0
    boundary = np.concatenate((eps[0], eps[-1], eps[1:-1, 0], eps[1:-1, -1]))
    return float(np.sqrt(max(float(np.max(np.real(boundary))), 0.0)))


def _candidate_modes(result, spec: ModePlaneSpec) -> list[_ModeCandidate]:
    # Candidate ranking only needs samples. Avoid constructing a second set
    # of coordinate arrays and indexes for every field in the pool.
    axes = spec.transverse_axes
    planes = _sampling._mode_planes(result, spec.axis, axes)
    for name, data in result.field_components.items():
        values = np.asarray(planes[name], dtype=complex)
        if data.attrs.get("grid_sampling") != "cell_centres":
            values = _sampling._center_component(
                values, name, axes, pec_dims=("mode_index", *axes)
            )
        planes[name] = values
    return [
        _ModeCandidate(
            neff=complex(neff), fields={name: data[i] for name, data in planes.items()}
        )
        for i, neff in enumerate(result.n_complex.values[0])
    ]


def _sort_modes(
    candidates: list[_ModeCandidate], spec: ModePlaneSpec
) -> tuple[tuple[_ModeCandidate, ...], tuple[float, ...], int]:
    # The aperture is fixed for the candidate pool. Only the intensity varies.
    axes = spec.transverse_axes
    edges = [_axis_edges(spec, a) for a in axes]
    area = np.multiply.outer(*(np.diff(e) for e in edges))
    masks = [
        abs(_center_nodes(edge, 0) - spec.center[_AXIS_INDEX[a]]) <= extent / 2
        for a, edge, extent in zip(axes, edges, (spec.height, spec.width), strict=True)
    ]
    inside = np.logical_and.outer(*masks)
    first, second = ("E" + axis for axis in _solver_axes_for_axis(spec.axis))
    fields = (
        (mode["neff"], mode["fields"][first], mode["fields"][second])
        for mode in candidates
    )
    order, fractions, qualifying = ranked_candidates(
        fields, spec.polarization, area, inside, spec.min_aperture_fraction
    )
    return tuple(candidates[index] for index in order), fractions, qualifying


def _select_phase_reference_component(
    axis: AxisName, polarization: PolarizationName | None, fields: dict[str, np.ndarray]
) -> str:
    tangential = tuple("H" + a for a in _solver_axes_for_axis(axis))
    strengths = [np.max(np.abs(fields[name])) for name in tangential]
    if polarization is not None:
        preferred = 1 if polarization == "te" else 0
        if strengths[preferred] >= 1e-9:
            return tangential[preferred]
    return tangential[int(np.argmax(strengths))]


def _build_profiles(
    fields: dict[str, np.ndarray], spec: ModePlaneSpec
) -> tuple[
    dict[str, np.ndarray], dict[str, ComponentIndex], dict[str, np.ndarray], float
]:
    # The crop, injection indices and flux quadrature share the same Yee support.
    axes = _solver_axes_for_axis(spec.axis)
    column, row = axes
    bounds, measures = {}, {}
    pad = max(0, spec.aperture_pad_cells)
    for axis, extent in zip(axes, (spec.width, spec.height), strict=True):
        edges = _axis_edges(spec, axis)
        widths = np.diff(edges)
        measures[axis, 0.5] = widths
        measures[axis, 0.0] = _sampling.dual_widths(widths)
        center = spec.center[_AXIS_INDEX[axis]]
        interval = snap_rectilinear_edge_interval(
            center - extent / 2, center + extent / 2, edges
        )
        start = max(0, interval.start - pad)
        capacity = widths.size + int(
            spec.interior_high[spec.transverse_axes.index(axis)]
        )
        # A half-open interval of N cells spans N+1 nodes, even when the
        # requested aperture is smaller than the material solve window.
        stop = min(capacity, interval.stop + pad + 1)
        if stop - start < 2:
            nearest = int(np.argmin(abs(_center_nodes(edges, 0) - center)))
            start = max(0, nearest - 1)
            stop = min(widths.size, start + 2)
        bounds[axis] = start, stop

    sign = _direction_sign(spec.direction)
    indices: dict[str, ComponentIndex] = {}
    profiles, weights = {}, {}
    for name in _COMPONENTS:
        values = _sampling.launch_samples(
            fields[name], name, spec, interior_high=spec.interior_high
        )
        offsets = component_axis_offsets_3d(name)
        slices = []
        for axis, size in zip((row, column), values.shape, strict=True):
            start, stop = bounds[axis]
            if offsets[axis] == 0.5 and stop - start > 1:
                stop -= 1
            slices.append(slice(start, min(stop, size)))
        weights[name] = np.outer(
            measures[row, offsets[row]][slices[0]],
            measures[column, offsets[column]][slices[1]],
        )
        orientation = -sign if spec.direction == "-y" and name[0] == "E" else sign
        cropped = orientation * values[tuple(slices)]
        if spec.aperture_window_alpha > 0:
            cropped *= np.outer(
                *(_tukey(n, spec.aperture_window_alpha) for n in cropped.shape)
            )
        profiles[name] = cropped

        index: list[slice | int] = list(slices)
        half = offsets[spec.axis] == 0.5
        plane = spec.offset_index if half else spec.plane_index
        if spec.axis == "z":
            # The z convention selects a plane by family and clips to each support.
            plane = spec.plane_index if name[0] == "E" else spec.offset_index
            plane = int(np.clip(plane, 0, spec.grid_shape[0] - 1 - int(half)))
        index.insert("zyx".index(spec.axis), plane)
        indices[name] = index[0], index[1], index[2]

    power = _normalize_profiles(profiles, spec.axis, weights, sign)
    return profiles, indices, weights, power


def _tukey(count: int, alpha: float) -> np.ndarray:
    if count <= 2 or alpha <= 0.0:
        return np.ones(max(0, count), dtype=np.float64)
    n = np.arange(count, dtype=np.float64)
    width = max(float(alpha) * (count - 1) / 2.0, np.finfo(float).eps)
    left = 0.5 * (1.0 + np.cos(np.pi * (n / width - 1.0)))
    right = 0.5 * (1.0 + np.cos(np.pi * ((n - (count - 1 - width)) / width)))
    return np.where(n < width, left, np.where(n > (count - 1) - width, right, 1.0))


def _normalize_profiles_by_phase_referenced_flux(
    profiles: dict[str, np.ndarray],
    indices: dict[str, ComponentIndex],
    *,
    axis: AxisName,
    d_area,
    direction_sign: float,
    omega: float,
    k_num: float,
    ref_coord: float,
    resolution: float,
    grid=None,
) -> tuple[dict[str, np.ndarray], float, float]:
    referenced = {}
    for component, value in profiles.items():
        axis_idx = _axis_index(indices.get(component), axis)
        coord = _axis_coordinate(component, axis_idx, axis, resolution, grid)
        delay = _phase_delay(omega, k_num, coord - ref_coord)
        referenced[component] = np.asarray(value, dtype=np.complex128) * np.exp(
            -1j * omega * delay
        )
    flux = _modal_power(referenced, axis, d_area, direction_sign)
    scale = _unit_amplitude(flux)
    if scale != 1.0:
        profiles = {
            name: np.asarray(value, complex) * scale for name, value in profiles.items()
        }
    return profiles, scale, flux * scale**2


def _runtime_oriented_profiles(
    profiles: Mapping[str, np.ndarray],
    axis: AxisName,
    direction_sign: float,
    *,
    canonical_rotation: bool = False,
) -> dict[str, np.ndarray]:
    out = {
        key: np.asarray(value, dtype=np.complex128) for key, value in profiles.items()
    }
    if axis == "y" and not canonical_rotation:
        for name in ("Ex", "Hz") if direction_sign > 0 else ("Ez", "Hx"):
            if name in out:
                out[name] = -out[name]
    return out


def _backward_mode_from_forward(
    profiles: dict[str, np.ndarray],
    conjugate: bool = False,
) -> dict[str, np.ndarray]:
    return {
        key: (-1 if key.startswith("H") else 1) * (value.conj() if conjugate else value)
        for key, value in profiles.items()
    }
