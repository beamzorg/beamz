from dataclasses import replace

import numpy as np

from beamz.analysis.data import AnalysisData
from beamz.analysis.modal_projection.colocation import (
    _discrete_mode_samples,
    _sample_modal_basis_normal_3d,
)
from beamz.analysis.modal_projection.diagnostics import (
    _modal_projection_reconstruction_diagnostics_from_matrix,
)
from beamz.analysis.modal_projection.geometry import (
    _clamp_monitor_grid_index,
    _modal_projection_plane_delay_s,
    _mode_components_for_port,
    _monitor_analysis_plane_3d,
)
from beamz.devices._placement import (
    line_region_points,
    plane_region_slices,
    snap_plane_region_grid,
)
from beamz.devices.modes.discrete import DISCRETE_MODE_CONTRACT
from beamz.devices.modes.discrete import (
    _solve_cached_beamz_mode as solve_beamz_mode,
)
from beamz.devices.modes.fields import (
    _TANGENTIAL_COMPONENTS,
    _modal_overlap,
    _normalize_profiles,
)
from beamz.devices.modes.line import (
    ModeLineContext,
    cell_permeability,
    prepare_mode_line,
    solve_mode_line,
)
from beamz.devices.modes.plane import solve_mode_plane_3d, solve_modes
from beamz.devices.modes.specs import ModeSpec
from beamz.devices.monitors.monitors import ModeMonitor
from beamz.lattice import yee_plane_area_weights


def _material_region(sim: AnalysisData):
    if not isinstance(sim, AnalysisData):
        raise TypeError("Modal projection requires AnalysisData.")
    return sim.materials


def _monitor_profile_slice(sim, monitor, axis, mode_spec=None):
    materials = _material_region(sim)
    if materials is None:
        raise RuntimeError(
            "Detached modal analysis requires a monitor material region or "
            "store_full_materials=True."
        )
    perm, origin, full_shape = (
        materials.permittivity,
        materials.origin,
        materials.full_shape,
    )
    if perm.ndim == 3:
        indices = monitor.get_grid_slice_3d(*([sim.resolution] * 3), full_shape)
        local = []
        for idx, limit, offset in zip(indices, full_shape, origin, strict=True):
            part = _clamp_monitor_grid_index(idx, limit)
            local.append(
                slice(part.start - offset, part.stop - offset)
                if isinstance(part, slice)
                else part - offset
            )
        eps = np.atleast_2d(np.asarray(perm[tuple(local)], dtype=np.complex128))
        dx = float(sim.resolution)
        return eps, np.arange(eps.size, dtype=int), dx * dx
    if perm.ndim != 2:
        raise NotImplementedError("Modal extraction supports 2D or 3D only.")
    grid = sim.coordinates.grid
    # Older internal callers passed an integer halo here. The shared ModeSpec
    # now owns padding, including for a Port backed by a plain FieldMonitor.
    if not isinstance(mode_spec, ModeSpec):
        mode_spec = getattr(monitor, "mode_spec", ModeSpec())
    context = prepare_mode_line(
        permittivity=perm,
        center=monitor.center,
        size=monitor.size,
        axis=axis,
        spec=mode_spec,
        resolution=sim.resolution,
        grid=grid,
        origin=origin,
        full_shape=full_shape,
        permeability=cell_permeability(materials),
    )
    # Acquisition samples retain their own Yee support; they do not redefine
    # the cell-material eigenproblem or add an independent solve halo.
    assert context.snapped is not None
    metric_grid = (
        grid is not None and grid.metric_kind_for(("x", "y")) != "isotropic_uniform"
    )
    points = (
        line_region_points(context.snapped)
        if metric_grid
        else monitor.get_grid_points_2d(sim.resolution, sim.resolution)
    )
    sample_idx = np.asarray([p[1 if axis == "x" else 0] for p in points], dtype=int)
    local_idx = sample_idx - context.crop.start
    weights = (
        float(sim.resolution)
        if grid is None or not metric_grid
        else np.asarray(grid.cell_widths(context.transverse_axis))[sample_idx]
    )
    return context.eps, local_idx, weights, context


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
    if metric_grid is not None:
        snapped_region = snap_plane_region_grid(
            center=monitor.center,
            size=monitor.size,
            plane_normal=axis,
            grid=metric_grid,
        )
        plane_index = int(snapped_region.plane_index)
    else:
        dx = float(sim.resolution)
        snapped_region = monitor.get_snapped_region(
            dx=dx, dy=dx, dz=dx, field_shape=full_shape
        )
        assert snapped_region is not None
        normal = plane_region_slices(snapped_region)[axis_index]
        count = full_shape[axis_index]
        if isinstance(normal, slice):
            start = int(normal.start or 0)
            stop = count if normal.stop is None else int(normal.stop)
            normal = (start + max(start + 1, stop) - 1) // 2
        plane_index = int(np.clip(int(normal), 0, count - 1))
    if direction_sign > 0.0:
        offset_index = max(0, plane_index - 1)
    else:
        offset_index = min(max(full_shape[axis_index] - 2, 0), plane_index + 1)

    mode_spec = monitor.mode_spec
    num_modes = max(int(mode_spec.num_modes or 0), int(spec.mode_index) + 1)
    center = tuple(map(float, monitor.center))
    size = tuple(map(float, monitor.size_spec))
    width, height = (value for a, value in zip("xyz", size, strict=True) if a != axis)

    # The scalar raster alone cannot reproduce smoothed or anisotropic Yee
    # coefficients. Use the same retained constitutive data as the source solve.
    discrete_mode = solve_mode_plane_3d(
        materials.permittivity,
        materials.permeability,
        material_tensors=materials.material_tensors,
        yee_materials=materials.yee_materials,
        yee_tensors=materials.yee_tensors,
        magnetic_tensors=materials.magnetic_tensors,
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
        polarization=None
        if spec.polarization is None
        else str(spec.polarization).lower(),
        target_neff=mode_spec.target_neff,
        force_symmetry=mode_spec.force_symmetry,
        min_aperture_fraction=mode_spec.min_aperture_fraction,
        solver_padding_cells=mode_spec.solver_padding_cells,
        num_modes=num_modes,
        snapped_region=snapped_region,
        material_origin_zyx=materials.origin,
        solver=solve_beamz_mode,
        grid=metric_grid,
    )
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

    def measured(profiles: dict, direction: int) -> dict:
        fields = _discrete_mode_samples(
            sim,
            discrete_mode,
            profiles,
            axis,
            proj_components,
            (analysis_coords0, analysis_coords1),
        )
        if discrete_mode.diagnostics.get("full_tensor_operator", False):
            # Launch and DFT both use exp(+i omega t), so the measured phasor
            # is the conjugate of the launch phasor.
            fields = {k: np.conjugate(v) for k, v in fields.items()}
        _normalize_profiles(
            fields,
            axis=axis,
            measure=integration_weights,
            direction_sign=float(direction_sign),
            max_scale=1e6,
        )
        # Keep the directional interpolation response and the source's flux watt.
        return _sample_modal_basis_normal_3d(
            fields,
            axis=axis,
            plane_position=center["xyz".index(axis)],
            wave_number=discrete_mode.k_num_axis,
            direction=direction,
            direction_sign=float(direction_sign),
            measure=integration_weights,
            grid_shape=full_shape,
            resolution=sim.resolution,
            grid=grid,
        )

    plus = measured(discrete_mode.backward_profiles, -1)
    minus = measured(discrete_mode.profiles, 1)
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
    projection = {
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
        "analysis_coords0": np.asarray(analysis_coords0, dtype=np.float64),
        "analysis_coords1": np.asarray(analysis_coords1, dtype=np.float64),
    }
    projection["modal_plane_delay_s"] = _modal_projection_plane_delay_s(
        sim,
        spec,
        frequency,
        projection["mode_neff"],
    )
    return projection


def _build_port_projection_2d(
    sim,
    *,
    spec,
    monitor,
    frequency,
    parts,
    mode_pad_cells,
):
    from beamz.devices.modes.constitutive import require_diagonal_support

    if getattr(sim, "materials", None) is not None:
        require_diagonal_support(
            sim.materials.yee_tensors or sim.materials.material_tensors,
            operation="2D modal extraction",
        )
    mode_spec = replace(
        getattr(monitor, "mode_spec", spec.mode_spec), mode_index=spec.mode_index
    )
    profile_slice = _monitor_profile_slice(sim, monitor, parts["axis"], mode_spec)
    eps_profile, local_idx, dl, *prepared = profile_slice
    if prepared:
        context = prepared[0]
    else:
        context = ModeLineContext(
            np.asarray(eps_profile),
            slice(0, len(eps_profile)),
            slice(int(np.min(local_idx)), int(np.max(local_idx)) + 1),
            np.arange(len(eps_profile) + 1) * sim.resolution,
            None,
            "y" if parts["axis"] == "x" else "x",
        )
    neffs, e_fields, h_fields = solve_mode_line(
        context,
        spec=mode_spec,
        frequency=frequency,
        resolution=float(sim.resolution),
        direction=spec.projection_direction,
        polarization=spec.polarization,
        solver=solve_modes,
        use_grid_edges=bool(prepared),
    )
    mode_index = int(spec.mode_index)

    def profile(fields: np.ndarray, index: int) -> np.ndarray:
        values = np.asarray(fields[mode_index][index], dtype=complex).squeeze()
        return values[:, 0] if values.ndim > 1 else values

    profiles = (
        profile(e_fields, parts["e_mode_index"]),
        profile(h_fields, parts["h_mode_index"]),
    )
    if prepared:
        edges = context.edges
        centers = 0.5 * (edges[:-1] + edges[1:])
        grid = sim.coordinates.grid
        indices = np.asarray(local_idx) + context.crop.start
        # Both polarizations use cell centres on rectilinear grids. Uniform
        # acquisition uses staggered Yee samples with a polarization-specific end.
        if grid is not None and grid.metric_kind_for(("x", "y")) != "isotropic_uniform":
            targets = np.asarray(grid.centers(context.transverse_axis))[indices]
            valid = True
        else:
            targets = (
                indices + (0.5 if spec.polarization == "te" else 0.0)
            ) * sim.resolution
            count = sim.materials.full_shape[0 if parts["axis"] == "x" else 1]
            upper = count if spec.polarization == "tm" else count - 1
            valid = (indices >= 0) & (indices <= upper)
        e_profile, h_profile = (
            np.interp(targets, centers, p) * valid for p in profiles
        )
    else:
        e_profile, h_profile = (p[local_idx] for p in profiles)

    measure = np.asarray(dl, dtype=float)
    weights = measure if measure.ndim == 0 else measure.reshape(-1)[: e_profile.size]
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
    phase = np.exp(1j * 2.0 * np.pi * float(frequency) * plane_delay)
    mode_matrix = np.column_stack(
        [
            np.concatenate([e_forward / phase, h_forward]),
            np.concatenate([e_forward * phase, -h_forward]),
        ]
    )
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
        "components": (parts["e_component"], parts["h_component"]),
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


def _build_port_projection(
    sim,
    spec,
    monitor,
    frequency,
    cache,
    mode_pad_cells=None,
):
    key = (
        spec.name,
        monitor.name,
        float(frequency),
        getattr(monitor, "mode_spec", spec.mode_spec),
    )
    cached = cache.get(key)
    if cached is not None:
        return cached

    materials = getattr(sim, "materials", None)
    if materials is not None and materials.dispersion_folding is not None:
        # Tensor-pole media: the mode at this frequency sees eps_inf + Re chi(f).
        sim = replace(sim, materials=materials.at_frequency(frequency))
    parts = _mode_components_for_port(spec)
    if sim.is_3d:
        analysis_coords0, analysis_coords1 = _monitor_analysis_plane_3d(
            sim, monitor, parts["axis"]
        )
        projection = _build_discrete_port_projection_3d(
            sim,
            spec=spec,
            monitor=monitor,
            frequency=frequency,
            parts=parts,
            direction_sign=1.0,
            analysis_coords0=analysis_coords0,
            analysis_coords1=analysis_coords1,
        )
    else:
        projection = _build_port_projection_2d(
            sim,
            spec=spec,
            monitor=monitor,
            frequency=frequency,
            parts=parts,
            mode_pad_cells=mode_pad_cells,
        )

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


def _mode_basis(projections, components) -> list[dict]:
    basis = []
    for p in projections:
        for key in ("mode_components", "mode_components_bwd"):
            values = p.get(key, {})
            basis.append(
                {
                    k: np.asarray(values.get(k, ()), dtype=np.complex128).ravel()
                    for k in components
                }
            )
    return basis


def _basis_matrix(basis, components) -> np.ndarray:
    return np.column_stack(
        [np.concatenate([mode[c] for c in components]) for mode in basis]
    )


def _overlap_rows(basis, axis: str, measure, direction_sign: float = 1.0) -> dict:
    """Linear overlap weights for each tangential component of every mode."""
    e1, e2, h1, h2 = _TANGENTIAL_COMPONENTS[axis]
    rows = {}
    for e, h, sign in ((e1, h1, 1), (e2, h2, -1)):
        weights = np.asarray(
            measure[e] if isinstance(measure, dict) else measure
        ).reshape(-1)
        scale = 0.25 * direction_sign * sign * weights
        for c, partner in ((e, h), (h, e)):
            rows[c] = np.stack([scale * np.conj(mode[partner]) for mode in basis])
    return rows


def _solve_overlap(system: np.ndarray, rhs: np.ndarray, condition: float) -> np.ndarray:
    if condition < 1e8:
        return np.linalg.solve(system, rhs)
    return np.linalg.pinv(system) @ rhs


def _modal_coefficient_rows_3d(projections):
    """Linear rows for the ordinary coupled forward/backward overlap system.

    Rows multiply concatenated, colocated tangential E/H samples. Keeping this
    reduction explicit lets optimization differentiate the same modal measurement.
    """
    first = projections[0]
    components = first["components"]
    basis = _mode_basis(projections, components)
    measure = first.get("integration_weights", first["d_area"])
    rows = _overlap_rows(basis, first["axis"], measure, first["direction_sign"])
    rhs = np.concatenate([rows[c] for c in components], axis=1)
    system = rhs @ _basis_matrix(basis, components)
    if not np.isfinite(system).all():
        raise ValueError("Invalid 3D modal overlap system.")
    return _solve_overlap(system, rhs, float(np.linalg.cond(system)))


def _project_modal_coefficients_3d_group(field_components, projections):
    """Project one 3D monitor field onto a coupled forward/backward mode set."""
    projections = tuple(projections)
    if not projections:
        return [], np.nan, np.nan, {}

    first = projections[0]
    components = tuple(first.get("components", ()))
    axis = str(first.get("axis", "")).lower()
    d_area = first.get("integration_weights", first.get("d_area", 1.0))
    direction_sign = float(first.get("direction_sign", 1.0))
    if len(components) == 0 or axis not in {"x", "y", "z"}:
        raise ValueError("3D modal group projection is missing components or axis.")

    for proj in projections:
        if tuple(proj.get("components", ())) != components:
            raise ValueError("Grouped 3D modal projections must share components.")
        if str(proj.get("axis", "")).lower() != axis:
            raise ValueError("Grouped 3D modal projections must share an axis.")
    basis = _mode_basis(projections, components)
    rhs = np.asarray(
        [
            _modal_overlap(field_components, mode, axis, d_area, direction_sign)
            for mode in basis
        ],
        dtype=np.complex128,
    )
    overlap = _overlap_matrix(basis, axis, d_area, direction_sign)
    system = overlap.T
    cond = float(np.linalg.cond(system))
    if (
        not np.all(np.isfinite(system))
        or not np.all(np.isfinite(rhs))
        or not np.isfinite(cond)
    ):
        raise ValueError("Invalid grouped 3D modal overlap system.")
    coeff = _solve_overlap(system, rhs, cond)

    field_parts = [
        np.asarray(field_components[name], dtype=np.complex128).reshape(-1)
        for name in components
    ]
    component_slices = []
    offset = 0
    for name, part in zip(components, field_parts, strict=True):
        next_offset = offset + int(part.size)
        component_slices.append((name, offset, next_offset))
        offset = next_offset
    field_vec = np.concatenate(field_parts)
    mode_matrix = _basis_matrix(basis, components)
    diagnostics = _modal_projection_reconstruction_diagnostics_from_matrix(
        field_vec,
        mode_matrix,
        coeff,
        component_slices=component_slices,
    )
    diagnostics["projected_signed_power"] = float(
        np.real(np.dot(coeff, overlap @ np.conjugate(coeff)))
    )
    residual = diagnostics["residual"]
    return (
        [
            (np.complex128(coeff[2 * idx]), np.complex128(coeff[2 * idx + 1]))
            for idx in range(len(projections))
        ],
        residual,
        cond,
        diagnostics,
    )
