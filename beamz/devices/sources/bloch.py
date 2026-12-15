"""Normal and oblique TF/SF sheets on physical Yee supports."""

import numpy as np

from beamz.const import EPS_0, LIGHT_SPEED, MU_0
from beamz.lattice import _CYCLIC, _edge_samples, component_axis_offsets_3d
from beamz.lattice import component_material_at as component_material_at


def lower_bloch_plane_wave(source, ctx):
    """Lower a full-aperture sheet on the physical Yee grid."""
    # Import plan records lazily to keep the singledispatch compiler acyclic.
    from .compiler import (
        _BEAM_BASIS,
        CompiledInjectionPlan,
        _in_plane,
        _parse_direction,
        _validate_plane_wave_background,
    )

    oblique = any(source.transverse_wavevector)
    grid = ctx.grid
    if ctx.fields.permittivity.ndim != 3:
        if oblique:
            raise ValueError("Oblique PlaneWaveSource currently requires a 3D grid.")
        raise ValueError("Rectilinear PlaneWaveSource requires a 3D grid.")
    pulse = source.source_time
    frequency = getattr(pulse, "freq0", None)
    width = getattr(pulse, "fwidth", None)
    if oblique and (
        not hasattr(pulse, "sample")
        or frequency is None
        or width is None
        or width > 0.1 * frequency
    ):
        raise ValueError(
            "Oblique PlaneWaveSource requires a narrowband quadrature pulse (fwidth <= 0.1 * freq0)."
        )
    normal_axis, sign = _parse_direction(source.direction)
    normal, t1, t2 = _BEAM_BASIS[normal_axis]
    normal_id = "xyz".index(normal_axis)
    transverse = sorted(_CYCLIC[normal_id])
    widths = []
    for i in transverse:
        edges = grid.axis_edges("xyz"[i])
        widths.append(edges[-1] - edges[0])
        if (
            source.center[i] - source.size[i] / 2 > edges[0] + 1e-12
            or source.center[i] + source.size[i] / 2 < edges[-1] - 1e-12
        ):
            label = (
                "Oblique PlaneWaveSource must span"
                if oblique
                else "Rectilinear PlaneWaveSource must cover"
            )
            raise ValueError(f"{label} the full transverse domain.")
    if oblique:
        omega = 2 * np.pi * pulse.freq0
        magnitude = omega * source.background_index / LIGHT_SPEED
        wavevector = np.array(source.transverse_wavevector)
        tangential = np.linalg.norm(wavevector)
        if tangential >= magnitude:
            raise ValueError(
                "Oblique PlaneWaveSource requires a propagating wavevector below n * omega / c."
            )
        wavevector[normal_id] = sign * np.sqrt(magnitude**2 - tangential**2)
        khat = wavevector / magnitude
        s = np.cross(normal, khat)
        s /= np.linalg.norm(s)
        ehat = _in_plane(source.pol_angle, s, np.cross(s, khat))
        hhat = np.cross(khat, ehat)
        # Surface equivalence currents use only tangential incident E/H components.
        currents_e = -sign * np.cross(normal, hhat)
        cosine = abs(khat[normal_id])
    else:
        currents_e = ehat = _in_plane(source.pol_angle, t1, t2)
        cosine = 1.0
    currents_h = sign * np.cross(normal, ehat)
    edges = grid.axis_edges(normal_axis)
    k = grid.coord_to_edge_index(normal_axis, source.center[normal_id])
    if not 1 <= k < len(edges) - 1:
        name = "Plane-wave injection sheet" if oblique else "PlaneWaveSource"
        raise ValueError(f"{name} must be inside the grid, away from its walls.")
    hi = k - 1 if sign > 0 else k
    impedance = np.sqrt(MU_0 / EPS_0) / source.background_index
    area = np.prod(widths)
    amplitude = np.sqrt(2 * source.power * impedance / (area * cosine))
    # Incident E is on the reference edge. Only H at the adjacent cell
    # centre needs a propagation delay, in addition to its half time step.
    distance = 0.5 * (edges[hi] + edges[hi + 1]) - edges[k]
    delay = (
        wavevector[normal_id] * distance / omega
        if oblique
        else sign * distance * source.background_index / LIGHT_SPEED
    )
    h_spacing = edges[hi + 1] - edges[hi]
    e_spacing = 0.5 * (edges[k + 1] - edges[k - 1])
    entries = []
    support = [slice(None)] * 3
    power = float(source.power)
    for kind, current, plane, spacing, offset in (
        ("H", currents_h, hi, h_spacing, 0.0),
        ("E", currents_e, k, e_spacing, 0.5 * ctx.dt - delay),
    ):
        waveform = ctx.waveform(
            pulse, offset, analytic=oblique, dtype=None if oblique else np.float32
        )
        support[2 - normal_id] = slice(plane, plane + 1)
        index = tuple(support)
        for i, factor in enumerate(current):
            if abs(factor) < 1e-14:
                continue
            component = kind + "xyz"[i]
            target_shape = getattr(ctx.fields, component)[index].shape
            material = _validate_plane_wave_background(source, ctx, component, index)
            coefficient = (
                amplitude * ctx.dt / (MU_0 * spacing)
                if kind == "H"
                else amplitude * ctx.dt / (impedance * EPS_0 * material * spacing)
            )
            value = factor * coefficient
            if oblique:
                # E currents sample incident H, and H currents sample incident E.
                # Their transverse offsets coincide for each tangential component.
                phase = np.zeros(target_shape)
                offsets = component_axis_offsets_3d(component)
                for ti in transverse:
                    axis = "xyz"[ti]
                    coordinates = _edge_samples(grid, axis, offsets[axis])
                    points = np.moveaxis(coordinates[:, None, None], 0, 2 - ti)
                    phase += wavevector[ti] * (points - source.center[ti])
                value = value * np.exp(1j * phase)
            values = np.broadcast_to(value, target_shape)
            entries.append(
                ctx.entry(component, kind.lower(), index, values, waveform, power=power)
            )
    return CompiledInjectionPlan(tuple(entries))
