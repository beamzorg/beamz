from collections.abc import Mapping
from copy import copy as _copy
from dataclasses import replace

import numpy as np

from beamz.analysis.data import AnalysisData
from beamz.analysis.modal_projection import colocation
from beamz.analysis.modal_projection.diagnostics import (
    _modal_projection_reconstruction_diagnostics_from_matrix,
)
from beamz.analysis.modal_projection.geometry import (
    _modal_projection_plane_delay_s,
    _modal_projection_spatial_phase,
    _mode_components_for_port,
    _monitor_analysis_plane_3d,
)
from beamz.devices import _placement
from beamz.devices.modes.spatial import line
from beamz.devices.modes.spatial.discrete import DISCRETE_MODE_CONTRACT
from beamz.devices.modes.spatial.discrete import (
    _solve_cached_beamz_mode as solve_beamz_mode,
)
from beamz.devices.modes.spatial.fields import (
    _TANGENTIAL_COMPONENTS,
    _modal_overlap,
)
from beamz.devices.modes.spatial.plane import (
    _plane_options,
    solve_mode_plane_3d,
    solve_modes,
)
from beamz.devices.modes.specs import ModeSpec
from beamz.devices.monitors.monitors import ModeMonitor
from beamz.devices.ports import Port
from beamz.lattice import yee_plane_area_weights


def _monitor_ports(
    monitor: ModeMonitor, name: str, mode: ModeSpec, polarization_2d: str | None = None
) -> tuple[Port, ...]:
    """One positive-axis analysis port per recorded mode, in solver order."""
    if polarization_2d and not mode.polarization:
        mode = replace(mode, polarization=polarization_2d)
    return tuple(
        Port(
            center=monitor.center,
            size=monitor.size,
            name=f"{name}_m{i}",
            monitor_name=name,
            direction="+",
            mode_spec=replace(mode, mode_index=i),
        )
        for i in range(mode.num_modes)
    )


def _material_region(sim: AnalysisData):
    if not isinstance(sim, AnalysisData):
        raise TypeError("Modal projection requires AnalysisData.")
    return sim.materials


def _monitor_line(
    sim: AnalysisData, monitor, axis: str, mode_spec
) -> line.ModeLineContext:
    from beamz.devices.modes.support.constitutive import require_diagonal_support

    materials = _material_region(sim)
    if materials is None:
        raise RuntimeError(
            "Detached modal analysis requires a monitor material region or "
            "store_full_materials=True."
        )
    require_diagonal_support(
        materials.yee_tensors or materials.material_tensors,
        operation="2D modal extraction",
    )
    if materials.permittivity.ndim != 2:
        raise NotImplementedError("Modal extraction supports 2D or 3D only.")
    return line.prepare_mode_line(
        permittivity=materials.permittivity,
        center=monitor.center,
        size=monitor.size,
        axis=axis,
        spec=mode_spec,
        resolution=sim.resolution,
        grid=sim.coordinates.grid,
        origin=materials.origin,
        full_shape=materials.full_shape,
        permeability=line.cell_permeability(materials),
    )


def _build_discrete_port_projection_3d(
    sim,
    *,
    spec,
    monitor,
    frequency,
    parts,
    direction_sign,
    analysis_coords0,
    analysis_coords1,
    family=None,
):
    if not isinstance(monitor, ModeMonitor):
        raise TypeError("3D modal projection requires a canonical ModeMonitor.")
    materials = _material_region(sim)
    if materials is None:
        raise RuntimeError(
            "3D modal projection requires monitor-local materials or "
            "store_full_materials=True."
        )
    full_shape = materials.full_shape
    if materials.permittivity.ndim != 3:
        raise ValueError("The discrete 3D modal contract requires 3D materials.")

    axis = parts["axis"]
    axis_index = "zyx".index(axis)
    grid = sim.coordinates.grid
    metric_grid = (
        grid if grid is not None and grid.metric_kind != "isotropic_uniform" else None
    )
    snapped_region = _placement._monitor_plane(
        monitor, metric_grid, sim.resolution, full_shape, axis
    )
    plane_index = snapped_region.plane_index
    if metric_grid is None:
        plane_index = int(np.clip(plane_index, 0, full_shape[axis_index] - 1))
    if direction_sign > 0.0:
        offset_index = max(0, plane_index - 1)
    else:
        offset_index = min(max(full_shape[axis_index] - 2, 0), plane_index + 1)

    mode_spec = monitor.mode_spec
    num_modes = max(int(mode_spec.num_modes or 0), int(spec.mode_index) + 1)
    if family and num_modes != mode_spec.num_modes:
        # A higher index can require a different candidate count.
        family.pop("solve", None)
        family = None
    center, size = monitor.center, monitor.size_spec
    width, height = (value for a, value in zip("xyz", size, strict=True) if a != axis)

    discrete_mode = solve_mode_plane_3d(
        materials.permittivity,
        materials.permeability,
        material_tensors=materials.material_tensors,
        **_plane_options(materials, mode_spec, snapped_region),
        frequency=frequency,
        resolution=sim.resolution,
        dt=sim.dt,
        axis=axis,
        grid_shape=full_shape,
        center=center,
        width=width,
        height=height,
        plane_index=plane_index,
        offset_index=offset_index,
        direction=spec.projection_direction,
        mode_index=spec.mode_index,
        polarization=spec.polarization,
        num_modes=num_modes,
        material_origin_zyx=materials.origin,
        solver=solve_beamz_mode,
        grid=metric_grid,
        _family=family,
    )
    if family and family["last"] is spec:
        # Release the material window before allocating the final measured basis.
        family.clear()
    proj_components = tuple(parts.get("projection_components_3d", ()))
    if not proj_components:
        raise ValueError(f"Port axis {axis!r} has no 3D projection components.")
    # Match the flux monitor's cell-center aperture quadrature.
    d_area = width * height / max(analysis_coords0.size * analysis_coords1.size, 1)
    if metric_grid is not None:
        integration_weights = yee_plane_area_weights(
            center=center, size=size, normal_axis=axis, region=snapped_region, grid=grid
        )
    else:
        integration_weights = float(d_area)

    plus, minus = colocation._discrete_mode_samples(
        sim,
        discrete_mode,
        proj_components,
        (analysis_coords0, analysis_coords1),
        metric_grid,
        axis=axis,
        plane_position=center["xyz".index(axis)],
        direction_sign=float(direction_sign),
        measure=integration_weights,
        grid_shape=full_shape,
        resolution=sim.resolution,
        grid=grid,
    )
    if axis == "z" and discrete_mode.diagnostics.get("canonical_axis_rotation", False):
        # The canonical x-frame solver carries +z in its forward profiles.
        plus, minus = minus, plus
    overlap_matrix = _overlap_matrix(
        (plus, minus), axis, integration_weights, direction_sign
    )
    mode_neff = float(np.real(np.asarray(discrete_mode.neff)))
    if not np.isfinite(mode_neff) or mode_neff <= 0.0:
        raise RuntimeError(
            f"Discrete mode returned invalid effective index {mode_neff!r}."
        )
    return {
        "e_component": parts["e_component"],
        "h_component": parts["h_component"],
        "components": tuple(proj_components),
        "condition_number": float(np.linalg.cond(overlap_matrix)),
        "mode_neff": mode_neff,
        "mode_components": plus,
        "mode_components_bwd": minus,
        "overlap_matrix": overlap_matrix,
        "axis": axis,
        "direction_sign": float(direction_sign),
        "d_area": float(d_area),
        "integration_weights": integration_weights,
        "discrete_contract": DISCRETE_MODE_CONTRACT,
        "modal_plane_delay_s": 0.0,
        "analysis_coords0": np.asarray(analysis_coords0, dtype=np.float64),
        "analysis_coords1": np.asarray(analysis_coords1, dtype=np.float64),
    }


def _build_port_projection_2d(sim, *, spec, monitor, frequency, parts):
    mode_spec = replace(
        getattr(monitor, "mode_spec", spec.mode_spec), mode_index=spec.mode_index
    )
    context = _monitor_line(sim, monitor, parts["axis"], mode_spec)
    neffs, e_fields, h_fields = line.solve_mode_line(
        context,
        spec=mode_spec,
        frequency=frequency,
        resolution=float(sim.resolution),
        direction=spec.projection_direction,
        polarization=spec.polarization,
        solver=solve_modes,
    )
    mode_index = int(spec.mode_index)

    # Material eigenmodes live on cell centres. Sample those modes at the
    # acquisition points without changing the aperture or solver padding.
    centers = 0.5 * (context.edges[:-1] + context.edges[1:])
    if line.metric_grid(sim.coordinates.grid) is not None:
        # Metric monitors acquire one sample per cell in the unpadded aperture.
        targets = centers[context.aperture]
        weights = context._aperture_widths()
        valid = True
    else:
        points = monitor.get_grid_points_2d(sim.resolution, sim.resolution)
        transverse = "xy".index(context.transverse_axis)
        indices = np.asarray([p[transverse] for p in points], dtype=int)
        targets = (
            indices + (0.5 if spec.polarization == "te" else 0.0)
        ) * sim.resolution
        count = sim.materials.full_shape[1 - transverse]
        upper = count if spec.polarization == "tm" else count - 1
        valid = (indices >= 0) & (indices <= upper)
        weights = np.asarray(sim.resolution, dtype=float)

    def profile(fields: np.ndarray, index: int) -> np.ndarray:
        values = np.asarray(fields[mode_index][index], dtype=complex).squeeze()
        if values.ndim > 1:
            values = values[:, 0]
        return np.interp(targets, centers, values) * valid

    e_profile = profile(e_fields, parts["e_mode_index"])
    h_profile = profile(h_fields, parts["h_mode_index"])
    power = 0.5 * np.real(
        np.sum(
            weights * parts["signed_flux_sign"] * e_profile * np.conjugate(h_profile)
        )
    )
    # The line-mode adapter retains legacy launch signs, including a magnetic
    # sign reversal for y-normal planes. A port's '+' basis must instead carry
    # positive physical flux along its normal, independent of that convention.
    if power < 0:
        h_profile = -h_profile
    normalization = np.sqrt(max(abs(power), 1e-30))
    e_forward = e_profile / normalization
    h_forward = h_profile / normalization
    mode_neff = float(np.real(np.asarray(neffs[mode_index])))
    plane_delay = _modal_projection_plane_delay_s(sim, spec, frequency, mode_neff)
    # Fit the two waves on the acquired Yee supports. Their E-to-H spatial
    # phases have opposite signs; a single phase applied to measured E assumes
    # a forward-only field and invents reflection for a backward wave.
    phase = _modal_projection_spatial_phase(
        parts["e_component"], frequency, plane_delay
    )[0]
    mode_matrix = np.block(
        [[e_forward / phase, h_forward], [e_forward * phase, -h_forward]]
    ).T
    # Lorentz overlaps pair measured E with modal H, and measured H with modal
    # E. These reject power-orthogonal fields; a Euclidean fit dominated by E's
    # SI scale can mix radiation into the extracted TE mode and break reciprocity.
    overlap = np.zeros((2, mode_matrix.shape[0]), dtype=np.complex128)
    count = e_forward.size
    overlap[0, :count] = np.conjugate(h_forward)
    overlap[1, count:] = np.conjugate(e_forward)
    basis = mode_matrix
    scale = None
    if weights.ndim:
        scale = np.tile(np.broadcast_to(np.sqrt(weights), e_forward.shape), 2)
        overlap *= scale
        basis = scale[:, None] * mode_matrix
    projection = {
        "e_component": parts["e_component"],
        "h_component": parts["h_component"],
        "components": parts["projection_components"],
        "mode_matrix": mode_matrix,
        "condition_number": float(np.linalg.cond(mode_matrix)),
        "pinv": np.linalg.pinv(overlap @ basis) @ overlap,
        "mode_neff": mode_neff,
    }
    if scale is not None:
        projection["projection_weights"] = scale
    # Spatial phase is already in each basis column, including its direction.
    projection["modal_plane_delay_s"] = 0.0
    return projection


def _build_port_projection(sim, spec, monitor, frequency, cache, family=None):
    key = (
        spec.name,
        monitor.name,
        float(frequency),
        getattr(monitor, "mode_spec", spec.mode_spec),
    )
    cached = cache.get(key)
    if cached is not None:
        return cached

    # Members share the monitor, frequency, axis and polarization. Prepare
    # their inputs lazily so an entirely cached group does no material work.
    inputs: dict | None = family.get("inputs") if family else None
    if inputs is None:
        materials = getattr(sim, "materials", None)
        if materials is not None and materials.dispersion_folding is not None:
            sim = _copy(sim)
            object.__setattr__(sim, "materials", materials.at_frequency(frequency))
        parts = _mode_components_for_port(spec)
        inputs = dict(sim=sim, monitor=monitor, frequency=frequency, parts=parts)
        if sim.is_3d:
            a, b = _monitor_analysis_plane_3d(sim, monitor, parts["axis"])
            inputs.update(direction_sign=1.0, analysis_coords0=a, analysis_coords1=b)
        if family is not None:
            family["inputs"] = inputs

    if sim.is_3d:
        projection = _build_discrete_port_projection_3d(
            spec=spec, family=family, **inputs
        )
    else:
        projection = _build_port_projection_2d(spec=spec, **inputs)
    cache[key] = projection
    return projection


def _overlap_matrix(
    basis, axis: str, measure, direction_sign: float = 1.0
) -> np.ndarray:
    return np.asarray(
        [
            [_modal_overlap(a, b, axis, measure, direction_sign) for b in basis]
            for a in basis
        ],
        dtype=np.complex128,
    )


def _coupled_system(projections):
    """Build the measured basis and its linear Lorentz overlap operator once."""
    first = projections[0]
    components = tuple(first.get("components", ()))
    axis = str(first.get("axis", "")).lower()
    if not components or axis not in _TANGENTIAL_COMPONENTS:
        raise ValueError("3D modal group projection is missing components or axis.")
    for projection in projections[1:]:
        if tuple(projection.get("components", ())) != components:
            raise ValueError("Grouped 3D modal projections must share components.")
        if str(projection.get("axis", "")).lower() != axis:
            raise ValueError("Grouped 3D modal projections must share an axis.")

    modes = [
        projection[key]
        for projection in projections
        for key in ("mode_components", "mode_components_bwd")
    ]
    lengths = [np.size(modes[0][name]) for name in components]
    bounds = np.cumsum([0, *lengths]).tolist()
    spans = dict(zip(components, map(slice, bounds[:-1], bounds[1:]), strict=True))
    basis = np.empty((bounds[-1], len(modes)), dtype=np.complex128)
    for name, span in spans.items():
        for column, mode in enumerate(modes):
            basis[span, column] = np.ravel(mode[name])

    measure = first.get("integration_weights", first.get("d_area", 1.0))
    scale = 0.25 * float(first.get("direction_sign", 1.0))
    e1, e2, h1, h2 = _TANGENTIAL_COMPONENTS[axis]
    rows = np.zeros_like(basis.T)
    for electric, magnetic, sign in ((e1, h1, 1), (e2, h2, -1)):
        if electric not in spans or magnetic not in spans:
            continue
        pair = spans[electric], spans[magnetic]
        count = min(span.stop - span.start for span in pair)
        area = measure[electric] if isinstance(measure, Mapping) else measure
        weights = sign * scale * np.ravel(area)[:count]
        for span, partner in (pair, pair[::-1]):
            rows[:, span.start : span.start + count] = (
                weights * basis[partner][:count].T.conj()
            )
    system = rows @ basis
    if not np.isfinite(system).all():
        raise ValueError("Invalid 3D modal overlap system.")
    return system, rows, basis, spans, float(np.linalg.cond(system))


def _solve_overlap(system: np.ndarray, rhs: np.ndarray, condition: float) -> np.ndarray:
    if condition < 1e8:
        return np.linalg.solve(system, rhs)
    return np.linalg.pinv(system) @ rhs


def _modal_coefficient_rows_3d(projections):
    """Linear rows for the ordinary coupled forward/backward overlap system.

    Rows multiply concatenated, colocated tangential E/H samples. Keeping this
    reduction explicit lets optimization differentiate the same modal measurement.
    """
    system, rows, _, _, condition = _coupled_system(projections)
    return _solve_overlap(system, rows, condition)


def _project_modal_coefficients_3d_group(field_components, projections, coupled=None):
    """Project one 3D monitor field onto a coupled forward/backward mode set."""
    projections = tuple(projections)
    if not projections:
        return [], np.nan, np.nan, {}
    system, rows, basis, spans, condition = coupled or _coupled_system(projections)
    field = np.concatenate(
        [np.ravel(field_components[name]) for name in spans], dtype=np.complex128
    )
    rhs = rows @ field
    if not np.isfinite(rhs).all() or not np.isfinite(condition):
        raise ValueError("Invalid grouped 3D modal overlap system.")
    coeff = _solve_overlap(system, rhs, condition)
    diagnostics = _modal_projection_reconstruction_diagnostics_from_matrix(
        field,
        basis,
        coeff,
        component_slices=[
            (name, span.start, span.stop) for name, span in spans.items()
        ],
    )
    diagnostics["projected_signed_power"] = float(np.vdot(coeff, system @ coeff).real)
    pairs = list(zip(coeff[::2], coeff[1::2], strict=True))
    return pairs, diagnostics["residual"], condition, diagnostics
