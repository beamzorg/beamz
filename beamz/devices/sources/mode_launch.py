"""Pure mode-launch planning for ModeSource compilation."""

from __future__ import annotations

import logging
import weakref
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, cast

import numpy as np

from beamz import lattice
from beamz._region_array import any_nonzero
from beamz.const import EPS_0, LIGHT_SPEED, MU_0
from beamz.design.grid import Axis, RectilinearGrid
from beamz.devices._immutable import readonly_array
from beamz.devices._placement import SnappedRegion, _snap_launch
from beamz.devices._placement import snap_mode_source_region as snap_mode_source_region
from beamz.devices._placement import (
    snap_mode_source_region_grid as snap_mode_source_region_grid,
)
from beamz.devices.modes import line
from beamz.devices.modes._aperture import cladding_for
from beamz.devices.modes._sampling import _center_nodes, dual_widths
from beamz.devices.modes.discrete import (
    DiscreteMode,
    _runtime_oriented_profiles,
    _solve_beamz_mode,
    solve_beamz_mode,
    solve_solver_mode,
)
from beamz.devices.modes.fields import (
    _direction_sign,
    _dominant_phase,
    _modal_power,
    _numeric_wave_number,
    _unit_amplitude,
)
from beamz.devices.modes.plane import (
    _prepare_mode_plane_3d,
    solve_mode_plane_3d,
    solve_modes,
    solve_solver_plane_3d,
)
from beamz.devices.modes.policy import requested_modes

from . import planar_tfsf
from .solve import _require_cell_mode_materials, _source_line_solver
from .specs import FieldProfile3D, ModeSource

logger = logging.getLogger(__name__)


def _to_real_profile(profile, imag_ratio_warn=1e-2, eps=1e-30):
    """Project a launch profile to real-valued injection coefficients."""
    arr = np.asarray(profile, dtype=np.complex128)
    real = np.real(arr)
    real_peak = np.abs(real).max(initial=0.0)
    imag_peak = np.abs(arr.imag).max(initial=0.0)
    if real_peak > eps and imag_peak / real_peak > imag_ratio_warn:
        logger.debug(
            "Mode profile has non-negligible imaginary content before real projection: "
            "imag/real peak ratio=%.3e",
            imag_peak / real_peak,
        )
    return real


def _power_scale(power) -> float:
    value = float(power)
    if not 0 <= value < np.inf:
        raise ValueError(
            f"ModeSource power must be a non-negative finite value, got {power!r}."
        )
    return float(np.sqrt(value))


def _scale_profiles_for_power(profiles, power):
    """Scale unit-power modal profiles to the requested launched power."""
    scale = _power_scale(power)
    if scale == 1.0:
        return profiles
    for key, value in profiles.items():
        if value is not None:
            profiles[key] = np.asarray(value) * scale
    return profiles


@dataclass(frozen=True)
class ModePlanEntry:
    component: str
    timing: str
    index: tuple[Any, ...]
    profile: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "profile", readonly_array(self.profile))


@dataclass(frozen=True)
class Mode2DLaunchPlan:
    entries: tuple[ModePlanEntry, ...]
    normal_spacing: float | None = None


@dataclass(frozen=True)
class Mode3DLaunchPlan:
    residuals: tuple[planar_tfsf.ModeSource3DResidual, ...]
    field_profile: FieldProfile3D | None = None
    launch_power_ratio: float | None = None
    launch_amplitude_scale: float = 1.0
    unscaled_launched_power: float | None = None

    @property
    def launched_power(self) -> float | None:
        """Return the compiler-estimated net power after launch scaling."""
        power = self.unscaled_launched_power
        if power is None or not np.isfinite(float(power)):
            return None
        return float(power) * float(self.launch_amplitude_scale) ** 2


ModeLaunchPlan = Mode2DLaunchPlan | Mode3DLaunchPlan


def unit_launch_profiles(mode: DiscreteMode) -> dict[str, np.ndarray]:
    """Orient the unit-power Yee profiles used by source injection."""
    return _runtime_oriented_profiles(
        mode.profiles,
        mode.axis,
        _direction_sign(mode.direction),
        canonical_rotation=bool(mode.diagnostics.get("canonical_axis_rotation")),
    )


def _normalize_2d_launch_pair(
    h: np.ndarray, e: np.ndarray, measure, sign: float, power: float
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize on the shared line support before and after real projection."""
    weights = np.asarray(measure, dtype=float) * sign

    def unit(h: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        electric, magnetic = np.asarray(e, dtype=complex), np.asarray(h, dtype=complex)
        p = abs(float(0.5 * np.real(np.sum(weights * electric * np.conj(magnetic)))))
        scale = _unit_amplitude(p, minimum=1e-30)
        return (h, e) if scale == 1 else (h * scale, e * scale)

    h, e = unit(h, e)
    h, e = unit(_to_real_profile(h), _to_real_profile(e))
    scale = _power_scale(power)
    return (h, e) if scale == 1 else (h * scale, e * scale)


def snap_source_plane(
    center: tuple[float, ...],
    spans: tuple[float, ...],
    direction: str,
    shape: tuple[int, ...],
    resolution: float,
    grid: RectilinearGrid | None,
) -> SnappedRegion:
    """Snap the source and companion Yee planes for preview or injection."""
    return _snap_launch(
        center=center,
        width=spans[0],
        height=spans[1] if len(shape) == 3 else None,
        axis=direction[1],
        direction_sign=_direction_sign(direction),
        is_3d=len(shape) == 3,
        grid=grid,
        grid_shape=shape,
        resolution=resolution,
    )


def _plan_2d_mode_source(
    source: ModeSource, fields, resolution: float, dt: float | None, grid=None
) -> Mode2DLaunchPlan:
    polarization = str(getattr(fields, "polarization_2d", "tm"))
    requested = source.mode_spec.polarization
    if requested is not None and requested != polarization:
        raise ValueError(
            f"ModeSource polarization {requested!r} does not match the "
            f"Simulation polarization {polarization!r}."
        )
    materials = getattr(fields, "material_grid", None)
    _require_cell_mode_materials(materials, operation="2D ModeSource", port=source)
    axis = source.axis
    ny, nx = np.shape(fields.permittivity)
    normal_cells, transverse_cells = (nx, ny) if axis == "x" else (ny, nx)
    if axis == "z":
        raise ValueError(
            "direction '+z'/'-z' requires a 3D permittivity grid; received 2D data"
        )
    metric_grid = line.metric_grid(grid)
    context, solve = _source_line_solver(
        source, fields, grid, resolution, solve_modes, polarization
    )
    snapped = context.snapped
    if snapped is None or snapped.companion_index is None:
        raise ValueError("A mode source launch needs a companion Yee plane.")
    neffs, e_modes, h_modes = solve(frequency=source.frequency)
    i = source.mode_spec.mode_index
    edges = (
        np.asarray(grid.axis_edges(context.transverse_axis))
        if grid is not None
        else np.arange(transverse_cells + 1) * resolution
    )
    # Sample only the two tangential fields on their injection support.
    neff, electric, magnetic = neffs[i], e_modes[i], h_modes[i]
    transverse = context.transverse_axis
    tm = polarization == "tm"
    e_axis, h_axis = ("z", transverse) if tm else (transverse, "z")
    flux_sign = -1.0 if (axis == "x") == tm else 1.0
    dir_sign = _direction_sign(source.direction)
    centers = _center_nodes(context.edges, 0)
    targets = edges if tm else _center_nodes(edges, 0)

    def sample(values: np.ndarray, component: str) -> np.ndarray:
        return np.interp(targets, centers, values["xyz".index(component)])

    h_raw = sample(magnetic, h_axis)
    rotation = np.exp(-1j * _dominant_phase(h_raw))
    h_profile = h_raw * rotation
    e_profile = sample(electric, e_axis) * rotation
    projection = np.vdot(h_profile, e_profile)
    norm = np.vdot(h_profile, h_profile).real
    if tm and norm > 1e-12:
        z_target = np.sqrt(MU_0 / EPS_0) / max(np.real(neff), 1e-6)
        if context.mu is not None:
            transverse_mu = sample(context.mu, h_axis)
            # A TM mode has E = (omega mu0 mu_t / beta) H_t pointwise, so its
            # H-weighted impedance carries the transverse permeability.
            z_target *= np.average(transverse_mu, weights=np.abs(h_profile) ** 2)
        # Both profiles were interpolated to the same transverse points.
        impedance = abs(projection / norm)
        if 1e-12 < impedance < np.inf:
            e_profile *= abs(z_target) / impedance

    # The legacy line-mode adapter does not use the same physical flux sign for
    # both axes. Orient the pair by its Poynting flux, rather than that adapter.
    if flux_sign * dir_sign * projection.real < 0:
        e_profile = -e_profile
    interval = snapped.axis_interval(transverse)
    assert interval is not None
    cells = interval.as_slice()
    support = slice(cells.start, min(cells.stop + tm, targets.size))
    center_idx = snapped.plane_index
    measure, normal_spacing = resolution, None
    if metric_grid is not None:
        normal_spacing = float(metric_grid.cell_widths(cast(Axis, axis))[center_idx])
        measure = np.asarray(metric_grid.cell_widths(transverse))[cells]
        if tm:
            measure = dual_widths(measure)
    h_crop, e_crop = _normalize_2d_launch_pair(
        h_profile[support], e_profile[support], measure, flux_sign, source.power
    )
    # The snapped source plane is an H cell centre. Place E on the immediately
    # adjacent node on the launched side. H updates first using E(t); E then
    # needs H(t + dt/2) half a cell behind it. Include both phases in its drive.
    h_index = min(normal_cells - 2, center_idx)
    e_index = h_index + 1 if dir_sign > 0 else h_index
    omega = 2 * np.pi * source.frequency
    spacing = float(normal_spacing or resolution)
    k = _numeric_wave_number(omega, dt, spacing, neff)
    electric_phase = np.exp(0.5j * (omega * (dt or 0.0) + k * spacing))
    sign = dir_sign * flux_sign

    def plane(index: int) -> tuple:
        return (support, index) if axis == "x" else (index, support)

    entries = (
        ModePlanEntry("H" + h_axis, "h", plane(h_index), sign * e_crop),
        ModePlanEntry(
            "E" + e_axis, "e", plane(e_index), sign * h_crop * electric_phase
        ),
    )
    return Mode2DLaunchPlan(entries, normal_spacing)


def source_plane_solver(
    fields,
    *,
    spec,
    snapped,
    direction,
    grid,
    solver_only=False,
    basis_cache=None,
    **geometry,
):
    """Bind the material supports and solve policy for one source-plane frequency."""
    materials = getattr(fields, "material_grid", fields)
    axis = snapped.normal_axis
    solve_plane = solve_solver_plane_3d if solver_only else solve_mode_plane_3d
    solver = solve_beamz_mode
    if solver_only or basis_cache is not None:
        candidate = solve_solver_mode if solver_only else _solve_beamz_mode
        solver = partial(candidate, basis_cache=basis_cache)
    volumes = np.asarray(fields.permittivity), np.asarray(fields.permeability)
    options: dict[str, Any] = dict(
        solver=solver,
        material_tensors=getattr(materials, "tensors", None),
        yee_tensors=getattr(materials, "yee_tensors", None),
        magnetic_tensors=getattr(materials, "magnetic_tensors", None),
        yee_materials=(
            getattr(materials, "yee_materials", None)
            if materials.uses_direct_yee_materials
            else None
        ),
        axis=axis,
        direction=direction,
        solver_direction="+y" if not solver_only and axis == "y" else direction,
        plane_index=snapped.plane_index,
        offset_index=snapped.companion_index,
        snapped_region=snapped,
        polarization=spec.polarization,
        target_neff=spec.target_neff,
        force_symmetry=spec.force_symmetry,
        min_aperture_fraction=spec.min_aperture_fraction,
        solver_padding_cells=spec.solver_padding_cells,
        grid=grid if solver_only else planar_tfsf._metric_grid(grid),
        **geometry,
    )
    if basis_cache is not None:
        return _prepare_mode_plane_3d(*volumes, **options)
    return partial(solve_plane, *volumes, **options)


def _source_plane_request(port, shape, resolution, grid):
    """Snap and bind the same physical aperture for preview and injection."""
    spans, direction = port.transverse_size, port.signed_direction
    snapped = snap_source_plane(port.center, spans, direction, shape, resolution, grid)
    return snapped, partial(
        source_plane_solver,
        spec=port.mode_spec,
        snapped=snapped,
        direction=direction,
        resolution=resolution,
        grid_shape=shape,
        center=port.center,
        width=spans[0],
        height=spans[1],
        grid=grid,
    )


def _plan_3d_mode_source(
    source: ModeSource, fields, resolution: float, dt: float | None, grid=None
) -> Mode3DLaunchPlan:
    snapped, request = _source_plane_request(
        source, np.shape(fields.permittivity), resolution, grid
    )
    if snapped.companion_index is None:
        raise ValueError("A mode source launch needs a companion Yee plane.")
    omega = 2.0 * np.pi * source.frequency
    spec = source.mode_spec
    solve_plane = request(
        fields, dt=dt, frequency=source.frequency, num_modes=requested_modes(spec)
    )
    mode = cast(DiscreteMode, solve_plane(mode_index=spec.mode_index))
    profiles = _scale_profiles_for_power(unit_launch_profiles(mode), source.power)
    # ``DiscreteMode.k_num_axis`` is stored as a positive magnitude.  The
    # incident-field phase, however, must carry the requested propagation sign;
    # otherwise a ``direction='-'`` source masks the field onto the negative
    # side while constructing a positive-axis travelling phasor.
    sign = _direction_sign(source.direction)
    wave_number = float(mode.k_num_axis)
    if dt is None:
        wave_number = float(mode.neff.real) * omega / LIGHT_SPEED
    elif not np.isfinite(wave_number):
        wave_number = _numeric_wave_number(omega, dt, resolution, mode.neff)
    field_profile = FieldProfile3D(
        components=profiles,
        indices={
            name: index
            for name, index in mode.component_indices.items()
            if name in profiles
        },
        axis=mode.axis,
        direction_sign=sign,
        omega=float(omega),
        k_axis=sign * abs(wave_number),
        phase_ref_coord=mode.phase_reference_coord,
        phase_plane_coord=mode.phase_plane_coord,
        grid=planar_tfsf._metric_grid(grid),
        power_weights=mode.integration_weights,
    )
    masked_state = {}
    residuals, context = planar_tfsf._incident_residuals(
        field_profile,
        fields,
        resolution=float(resolution),
        max_shift=12,
        dt=float(dt or 0.0),
        masked_state=masked_state,
    )
    cladding = cladding_for(mode, resolution)
    if cladding is not None:
        residuals = _match_aperture_currents(residuals, field_profile, cladding)
    ratio, power = _launch_power_diagnostics_3d(
        source,
        field_profile,
        residuals,
        fields,
        resolution=resolution,
        dt=dt,
        context=context,
        masked_state=masked_state,
    )
    return Mode3DLaunchPlan(
        residuals, field_profile, ratio, _launch_amplitude_scale(ratio), power
    )


def _match_aperture_currents(residuals, profile, cladding):
    """Correct the equivalent currents before calibration, leaving the mode intact."""
    # Spread the constrained fit over more of the clear strip if needed.
    # Keep one fit across all sheets, then fall back to the original
    # regularized fits if neither strip satisfies the current limit.
    strips = [cladding]
    if cladding.margin > cladding.width:
        strips.append(replace(cladding, width=cladding.margin))
    for strip in strips:
        matched = _fit_aperture_currents(residuals, profile, strip, 0.01, "angular")
        if matched is not None:
            return matched
    for penalty in (0.01, 0.1):
        matched = _fit_aperture_currents(residuals, profile, cladding, penalty, None)
        if matched is not None:
            return matched
    return residuals


def _fit_aperture_currents(residuals, profile, cladding, penalty, match):
    normal = "zyx".index(profile.axis)
    corrected = []
    for item in residuals:
        # A curl of the truncated incident wave can leave a one-cell fringe
        # outside the support of the corresponding tangential component.
        # Use the actual staggered extent, separately for each sheet.
        bounds = list(profile.indices[item.component])
        bounds[normal] = item.index[normal]
        if item.residual.shape[normal] != 1 or any(
            b.start < s.start or b.stop > s.stop
            for b, s in zip(bounds, item.index, strict=True)
        ):
            return residuals
        local = tuple(
            slice(b.start - s.start, b.stop - s.start)
            for b, s in zip(bounds, item.index, strict=True)
        )
        sheet = item.residual[local].squeeze(axis=normal)
        if min(sheet.shape) < 2 * cladding.width:
            return residuals
        extra = cladding.correction(sheet, flux=False, penalty=penalty, match=match)
        # Count both the added current and any removed curl fringe.
        energy = np.linalg.norm(item.residual) ** 2
        removed = max(0.0, energy - np.linalg.norm(sheet) ** 2)
        if removed + np.linalg.norm(extra) ** 2 > 0.05**2 * energy:
            return None
        corrected.append(
            replace(
                item,
                index=tuple(bounds),
                residual=np.expand_dims(sheet + extra, normal),
            )
        )
    return tuple(corrected)


def _launch_amplitude_scale(launch_power_ratio: float | None, *, fallback=1.0) -> float:
    ratio = float(launch_power_ratio or 0.0)
    return float(1.0 / np.sqrt(ratio)) if 1e-24 < ratio < np.inf else fallback


def _launch_power_diagnostics_3d(
    source: ModeSource,
    field_profile: FieldProfile3D,
    residuals: tuple[planar_tfsf.ModeSource3DResidual, ...],
    fields,
    *,
    resolution: float,
    dt: float | None,
    context: tuple | None,
    masked_state: dict[str, np.ndarray],
) -> tuple[float | None, float | None]:
    requested_power = float(source.power)
    if not 1e-30 < requested_power < np.inf:
        return None, None
    launched_power = None
    if dt is not None and float(dt) > 0.0 and residuals:
        try:
            # Reuse the solver's material crop and masked half-steps.
            profile = field_profile
            if context is not None:
                profile, local_fields, slices = context
                local = []
                for item in residuals:
                    c = item.component
                    index = planar_tfsf.shift_3d_component_index_to_local(
                        item.index, slices[c], getattr(fields, c).shape
                    )
                    local.append(replace(item, index=index))
                residuals = tuple(local)
                if getattr(local_fields, "geometry", None) is None:
                    origin = lattice._YeeWindow(slices["Ex"]).origin[::-1]
                    source = source.shifted(
                        tuple(-offset * resolution for offset in origin)
                    )
                fields = local_fields
            profiles = planar_tfsf.deembed_3d_phasor_profiles(
                profile,
                masked_state,
                fields,
                resolution=resolution,
                t_e=dt,
                t_h=0.5 * dt,
                residuals=residuals,
            )
            measured = replace(profile, components=profiles)
            launched_power = _yee_plane_power_3d(
                source, measured, fields, resolution=resolution
            )
        except Exception:
            launched_power = None
    if launched_power is None:
        weights = field_profile.power_weights
        if not weights:
            return None, None
        launched_power = _modal_power(
            field_profile.components,
            axis=field_profile.axis,
            measure=weights,
            direction_sign=float(field_profile.direction_sign),
        )
    ratio = float(launched_power / requested_power)
    return (
        ratio if 1e-24 < ratio < np.inf else None,
        launched_power if 1e-24 < launched_power < np.inf else None,
    )


def _yee_plane_power_3d(
    source: ModeSource, field_profile: FieldProfile3D, fields, *, resolution: float
) -> float:
    """Calibrate launch power with the production monitor's Yee quadrature.

    The source and measured modal basis use the same discrete Poynting flux,
    including normal interpolation. Keep the measured-flux source contract.
    """
    component_shapes = {
        component: tuple(getattr(fields, component).shape)
        for component in lattice._FIELD_COMPONENTS
    }
    grid_shape = lattice.common_grid_shape_3d(fields)
    metric_grid = planar_tfsf._metric_grid(getattr(fields, "geometry", None))
    region = snap_source_plane(
        source.center,
        source.transverse_size,
        source.signed_direction,
        grid_shape,
        resolution,
        metric_grid,
    )
    quadrature = lattice.compile_yee_plane_quadrature_3d(
        center=source.center,
        size=source.size,
        normal_axis=source.axis,
        region=region,
        resolution=float(resolution),
        grid_shape=grid_shape,
        component_shapes=component_shapes,
        grid=metric_grid,
    )
    state = planar_tfsf.build_incident_3d_phasor_state(
        field_profile,
        fields,
        resolution=float(resolution),
        t_e=0.0,
        t_h=0.0,
        masked=False,
        max_shift=12,
    )
    power = lattice.yee_flux(
        quadrature.sample(state),
        quadrature.normal_axis,
        normal_sign=float(field_profile.direction_sign),
        measure=(
            quadrature.integration_weights
            if quadrature.integration_weights.size
            else quadrature.sample_area
        ),
        phasor=True,
        xp=np,
    )
    return float(np.asarray(power))


# Launch plans depend on the source, the logical grid, its resolution and dt, not on
# the number of steps compiled. A continuation segment of a different length (such as
# AutoTermination's final partial chunk) recompiles the program, so reuse the plan
# instead of solving the mode and planning the TF/SF update again beside the live
# fields. Entries are keyed by grid identity and dropped when the grid is collected.
_LAUNCH_PLANS: dict[tuple, tuple[weakref.ref, object, ModeLaunchPlan]] = {}


def plan_mode_source_launch(
    source: ModeSource, fields, *, resolution: float, dt: float | None, grid=None
) -> ModeLaunchPlan:
    try:
        key = (id(fields), id(grid), source, float(resolution), dt)
        hash(key)
        reference = weakref.ref(fields, lambda _, key=key: _LAUNCH_PLANS.pop(key, None))
    except TypeError:
        reference = None
    else:
        cached = _LAUNCH_PLANS.get(key)
        if cached is not None and cached[0]() is fields and cached[1] is grid:
            return cached[2]

    ndim = np.ndim(fields.permittivity)
    if ndim not in (2, 3):
        raise ValueError("ModeSource expects a 2D or 3D permittivity grid.")
    if any_nonzero(fields.conductivity):
        raise ValueError(
            "ModeSource does not yet support conductive material profiles; the "
            "mode solve would not match lossy FDTD propagation."
        )
    solve = _plan_3d_mode_source if ndim == 3 else _plan_2d_mode_source
    geometry = getattr(fields, "geometry", None) if grid is None else grid
    plan = solve(source, fields, float(resolution), dt, grid=geometry)
    if reference is not None:
        _LAUNCH_PLANS[key] = (reference, grid, plan)
    return plan


__all__ = [
    "Mode2DLaunchPlan",
    "Mode3DLaunchPlan",
    "ModeLaunchPlan",
    "ModePlanEntry",
    "plan_mode_source_launch",
]
