"""Projected electric and magnetic LDOS from the work of a Yee point source."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from beamz._helpers import positive_float
from beamz.const import LIGHT_SPEED
from beamz.devices._immutable import finite_tuple, readonly_1d_array, readonly_array
from beamz.devices.boundaries import PML, Periodic, edges_for_dimension
from beamz.devices.monitors import FieldRecorder
from beamz.devices.sources.specs import CustomSource
from beamz.lattice import component_axis_offsets_3d, component_shape_3d


@dataclass(frozen=True, slots=True, eq=False)
class ProjectedLDOS:
    """Single-orientation mode density per Hz per m³ and enhancement over the host."""

    frequencies: np.ndarray
    component: str
    position: tuple[float, ...]
    density: np.ndarray
    purcell_factor: np.ndarray


def _site(grid, component, local):
    dx = grid.uniform_spacing
    offsets = component_axis_offsets_3d(component)
    stagger = np.array([offsets[a] for a in "xyz"])
    indices = np.floor(local / dx - stagger + 0.5).astype(int)
    return indices, (indices + stagger) * dx


def dipole_simulation(simulation, *, position, component, signal):
    """Copy a uniform 3D simulation with a single dipole and colocated recorder.

    Replace all sources and monitors. Snap the public position (metres) to
    the nearest Yee site of Ex, Ey, Ez, Hx, Hy or Hz. Supply one real field
    increment per timestep, preferably a zero-mean pulse. Its scale cancels.
    The site must be in a locally homogeneous lossless nondispersive host.
    """
    grid = simulation.grid
    if not simulation.is_3d or not grid.is_uniform:
        raise ValueError("A dipole requires a uniform isotropic 3D grid.")
    position = finite_tuple(position, name="position")
    if len(position) != 3:
        raise ValueError("Dipole position requires three coordinates.")
    local = np.asarray(position) + simulation.coordinate_offset
    extent = np.asarray(grid.extent)
    if np.any(local <= 0) or np.any(local >= extent):
        raise ValueError("Dipole position must be inside the domain.")
    indices, point = _site(grid, component, local)
    distance: dict[str, float] = dict(
        zip(
            ("left", "bottom", "front", "right", "top", "back"),
            np.r_[point, extent - point],
            strict=True,
        )
    )
    if min(distance.values()) <= 0:
        raise ValueError("Dipole snapped to a domain wall.")
    for boundary in simulation.boundaries:
        if isinstance(boundary, Periodic):
            raise ValueError(
                "Periodic dipole arrays require integration over Bloch wavevectors."
            )
        thickness = boundary.thickness
        if thickness is None:
            thickness = PML.DEFAULT_CELLS * grid.uniform_spacing
        if any(
            distance[edge] <= thickness
            for edge in edges_for_dimension(boundary.edges, True)
        ):
            raise ValueError("Dipole must be outside absorbing layers.")
    waveform = np.asarray(signal)
    if np.iscomplexobj(waveform) or waveform.shape != simulation.time.shape:
        raise ValueError("Supply one real dipole field increment per timestep.")
    waveform = waveform.astype(np.float32)
    if not np.isfinite(waveform).all() or not waveform.any():
        raise ValueError("Dipole signal must be finite and nonzero.")
    source = CustomSource(
        component=component,
        timing=component[0].lower(),
        index=tuple(slice(int(i), int(i) + 1) for i in indices[::-1]),
        coeff=np.ones((1, 1, 1), dtype=np.float32),
        waveform=waveform,
        target_shape=component_shape_3d(component, grid.shape_zyx),
    )
    recorder = FieldRecorder(
        (component,),
        interval=1,
        name="dipole",
        center=tuple(point - simulation.coordinate_offset),
        size=(0.0, 0.0, 0.0),
    )
    return simulation.updated_copy(
        sources=[source], monitors=[recorder], normalize_source=None
    )


def _density(results, freqs):
    meta = results.metadata
    grid = meta.grid
    if (
        not meta.is_3d
        or grid is None
        or not grid.is_uniform
        or len(results.sources) != 1
        or not isinstance(results.sources[0], CustomSource)
        or "dipole" not in results.monitors
        or any(k is not None for k in meta.periodic_wavevector)
    ):
        raise ValueError("Expected results from dipole_simulation.")
    source = results.sources[0]
    component = source.component
    data = results["dipole"]
    center = np.asarray(data.monitor.center)
    indices, point = _site(grid, component, center)
    if (
        source.index != tuple(slice(int(i), int(i) + 1) for i in indices[::-1])
        or not np.allclose(center, point, rtol=0, atol=grid.uniform_spacing * 1e-6)
        or source.timing != component[0].lower()
        or not np.array_equal(source.coeff, np.ones((1, 1, 1)))
        or component not in data.fields
        or data.monitor.size != (0.0, 0.0, 0.0)
    ):
        raise ValueError("Expected a colocated point injection and recorder.")
    trace = data.fields[component].ravel()
    drive = np.asarray(source.waveform)
    if (
        drive.shape != meta.time.shape
        or trace.shape != drive.shape
        or not np.array_equal(data.field_steps, np.arange(1, len(drive) + 1))
    ):
        raise ValueError("LDOS requires a complete recording at every timestep.")
    if not np.isfinite(trace).all() or np.any(freqs >= 0.5 / meta.dt):
        raise ValueError("Require finite fields and frequencies below Nyquist.")
    # Each update adds a field increment proportional to -J dt/epsilon
    # (or -M dt/mu). The observed field follows that current by half a step.
    # Re(field / increment) cancels the drive spectrum and the local
    # constitutive factor in energy-normalized, single-axis LDOS.
    t = np.arange(len(trace)) * meta.dt
    density = np.empty(len(freqs))
    floor = 1e-6 * np.sum(abs(drive))
    for i, f in enumerate(freqs):
        phase = np.exp(2j * np.pi * f * t)
        spectrum = phase @ drive
        if abs(spectrum) <= floor:
            raise ValueError(f"Insufficient dipole excitation at {f:g} Hz.")
        response = (phase @ trace) * np.exp(1j * np.pi * f * meta.dt) / spectrum
        density[i] = 4 * meta.dt * response.real / grid.uniform_spacing**3
    return density, component, tuple(center - meta.coordinate_offset)


def projected_ldos(
    results, frequencies, *, background_index=1.0, reference=None
) -> ProjectedLDOS:
    """Compute orientation-resolved LDOS and total Purcell factor for a 3D dipole.

    The analytic reference is 8π n³ f²/(3 c³) for a homogeneous nondispersive
    nonmagnetic host of index n. Optionally calibrate against an open homogeneous
    simulation with the same host, spacing, timestep and dipole orientation.
    Allow the response to decay before the recording ends. The result includes
    absorption in surrounding structures and is not a radiative efficiency.
    """
    n = positive_float(background_index, name="background_index")
    freqs = readonly_1d_array(frequencies, dtype=float)
    if (
        freqs.ndim != 1
        or not freqs.size
        or not np.all(np.isfinite(freqs) & (freqs > 0))
    ):
        raise ValueError("Expected finite positive frequencies in Hz.")
    raw, component, position = _density(results, freqs)
    host = 8 * np.pi / 3 * (n / LIGHT_SPEED) ** 3 * freqs**2
    baseline = host
    if reference is not None:
        baseline, orientation, _ = _density(reference, freqs)
        if (
            component != orientation
            or not np.isclose(reference.metadata.dt, results.metadata.dt, atol=0)
            or not np.isclose(
                reference.metadata.grid.uniform_spacing,
                results.metadata.grid.uniform_spacing,
                atol=0,
            )
        ):
            raise ValueError("Reference orientation, spacing and timestep must match.")
        if np.any(baseline <= 0):
            raise ValueError(
                "Reference LDOS must be positive. Check the pulse and decay window."
            )
    ratio = raw / baseline
    return ProjectedLDOS(
        freqs, component, position, readonly_array(host * ratio), readonly_array(ratio)
    )
