"""Normal and oblique TF/SF sheets on physical Yee supports."""

import jax.numpy as jnp
import numpy as np

from beamz.const import EPS_0, LIGHT_SPEED, MU_0
from beamz.lattice import component_axis_offsets_3d, component_material_at


def lower_bloch_plane_wave(source, ctx):
    """Lower a full-aperture sheet on the physical Yee grid."""
    # Import plan records lazily to keep the singledispatch compiler acyclic.
    from .compiler import (
        _TRANSVERSE_AXES,
        CompiledInjectionPlan,
        TemporalWaveform,
        _injection_entry,
        _parse_direction,
        _unit_vector,
        _validate_plane_wave_background,
    )
    from .time import sample_source_waveforms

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
    normal_id = "xyz".index(normal_axis)
    array_axis = 2 - normal_id
    transverse = [i for i in range(3) if i != normal_id]
    for i in transverse:
        edges = grid.axis_edges("xyz"[i])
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
        wavevector = np.asarray(source.transverse_wavevector)
        tangential = np.linalg.norm(wavevector)
        if tangential >= magnitude:
            raise ValueError(
                "Oblique PlaneWaveSource requires a propagating wavevector below n * omega / c."
            )
        wavevector = wavevector.copy()
        wavevector[normal_id] = sign * np.sqrt(magnitude**2 - tangential**2)
        khat = wavevector / magnitude
        normal = np.eye(3)[normal_id]
        s = np.cross(normal, khat)
        s /= np.linalg.norm(s)
        p = np.cross(s, khat)
        ehat = np.cos(source.pol_angle) * s + np.sin(source.pol_angle) * p
        hhat = np.cross(khat, ehat)
        # Surface equivalence currents use only tangential incident E/H components.
        currents_e = -sign * np.cross(normal, hhat)
        currents_h = sign * np.cross(normal, ehat)
        cosine = abs(khat[normal_id])
    else:
        t1, t2 = _TRANSVERSE_AXES[normal_axis]
        currents_e = np.cos(source.pol_angle) * _unit_vector(t1) + np.sin(
            source.pol_angle
        ) * _unit_vector(t2)
        currents_h = np.cross(sign * _unit_vector(normal_axis), currents_e)
        cosine = 1.0
    edges = np.asarray(grid.axis_edges("xyz"[normal_id]))
    k = int(np.argmin(abs(edges - source.center[normal_id])))
    if not 1 <= k < len(edges) - 1:
        name = "Plane-wave injection sheet" if oblique else "PlaneWaveSource"
        raise ValueError(f"{name} must be inside the grid, away from its walls.")
    hi = k - 1 if sign > 0 else k
    h_coordinate = 0.5 * (edges[hi] + edges[hi + 1])
    impedance = np.sqrt(MU_0 / EPS_0) / source.background_index
    area = np.prod([np.ptp(grid.axis_edges("xyz"[i])) for i in transverse])
    amplitude = np.sqrt(2 * source.power * impedance / (area * cosine))
    entries = []
    for kind, current, plane, spacing, incident_coordinate, offset in (
        ("H", currents_h, hi, edges[hi + 1] - edges[hi], edges[k], 0.0),
        (
            "E",
            currents_e,
            k,
            0.5 * (edges[k + 1] - edges[k - 1]),
            h_coordinate,
            0.5 * ctx.dt,
        ),
    ):
        distance = incident_coordinate - edges[k]
        delay = (
            wavevector[normal_id] * distance / omega
            if oblique
            else sign * distance * source.background_index / LIGHT_SPEED
        )
        signal, quadrature = sample_source_waveforms(
            pulse,
            t0=ctx.t0,
            dt=ctx.dt,
            num_steps=ctx.num_steps,
            total_steps=ctx.total_steps,
            offset_fn=lambda t, dt, shift=offset - delay: t + shift,
        )
        waveform = (
            TemporalWaveform(signal, quadrature)
            if oblique
            else TemporalWaveform(jnp.asarray(signal, dtype=jnp.float32))
        )
        for i, factor in enumerate(current):
            if abs(factor) < 1e-14:
                continue
            component = kind + "xyz"[i]
            target = getattr(ctx.fields, component)
            index = [slice(None)] * 3
            index[array_axis] = slice(plane, plane + 1)
            index = tuple(index)
            material = np.asarray(component_material_at(ctx.fields, component, index))
            _validate_plane_wave_background(source, ctx, component, index)
            coefficient = (
                amplitude * ctx.dt / (MU_0 * spacing)
                if kind == "H"
                else amplitude * ctx.dt / (impedance * EPS_0 * material * spacing)
            )
            if oblique:
                # E currents sample incident H, and H currents sample incident E.
                # Their transverse offsets coincide for each tangential component.
                phase = np.zeros(target[index].shape)
                offsets = component_axis_offsets_3d(component)
                for ti in transverse:
                    axis = "xyz"[ti]
                    coordinates = (
                        grid.centers(axis)
                        if offsets[axis] == 0.5
                        else grid.axis_edges(axis)
                    )
                    shape = [1] * 3
                    shape[2 - ti] = len(coordinates)
                    phase += source.transverse_wavevector[ti] * (
                        coordinates.reshape(shape) - source.center[ti]
                    )
                values = factor * coefficient * np.exp(1j * phase)
            else:
                values = np.broadcast_to(factor * coefficient, target[index].shape)
            entries.append(
                _injection_entry(
                    component,
                    kind.lower(),
                    index,
                    values,
                    waveform,
                    tuple(target.shape),
                    float(source.power),
                )
            )
    return CompiledInjectionPlan(tuple(entries))
