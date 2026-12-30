"""Shared mode-source, CPML and DFT workload for CUDA benchmarks and hardware tests."""

import numpy as np

import beamz as bz
from beamz.design import MaterialGrid


def build_simulation(
    shape,
    steps,
    *,
    pml=12,
    monitors=2,
    frequencies=3,
    material="binary",
    source="mode",
    monitor_type="field",
    boundary="all",
    resolution_nm=80.0,
    presteps=0,
    transverse_offset_cells=0,
    transverse_anchor="center",
    monitor_offset_cells=None,
    continuous_wave=False,
):
    """Build the same CUDA workload for CLI measurements and hardware contracts."""
    nz, ny, nx = shape
    dx = float(resolution_nm) * 1e-9
    size = np.array((nx, ny, nz)) * dx
    dt = 0.95 * dx / (bz.LIGHT_SPEED * np.sqrt(3))
    total_steps = steps + presteps
    times = np.arange(total_steps) * dt
    eps = np.full((nz, ny, nx), 1.44**2, dtype=np.float32)
    transverse_offset = int(transverse_offset_cells)
    center_z = nz // 2 + transverse_offset
    center_y = ny // 2 + transverse_offset
    physical_y = size[1] / 2 + transverse_offset * dx
    physical_z = size[2] / 2 + transverse_offset * dx
    if transverse_anchor == "low":
        # Keep the entire mode aperture inside CPML while finding nonuniform
        # material near the start of region-wise coefficient preparation.
        center_z, center_y = (min(n // 2 + 1, pml + 12) for n in (nz, ny))
        physical_y, physical_z = center_y * dx, center_z * dx
    aperture_y, aperture_z = size[1] - 2 * pml * dx, size[2] - 2 * pml * dx
    if transverse_anchor == "low":
        aperture_y = 2 * (min(physical_y, size[1] - physical_y) - pml * dx)
        aperture_z = 2 * (min(physical_z, size[2] - physical_z) - pml * dx)
    half_z = max(1, round(160e-9 / dx))
    half_y = max(1, round(240e-9 / dx))
    eps[
        center_z - half_z : center_z + half_z,
        center_y - half_y : center_y + half_y,
        :,
    ] = 3.48**2
    if material == "smooth":
        eps += np.linspace(0, 0.01, nx, dtype=np.float32)[None, None, :]
    if material == "scalar":
        eps.fill(1.44**2)
    sigma = np.float32(0)
    if material == "lossy":
        sigma = np.where(eps > 3, np.float32(100), np.float32(0))
        # Loss starts downstream of the launch cross-section.
        sigma[:, :, : nx // 2] = 0
    if material == "dense_conductive":
        sigma = np.broadcast_to(
            np.linspace(0, 100, nx, dtype=np.float32), eps.shape
        ).copy()
    grid = MaterialGrid(
        permittivity=eps,
        conductivity=sigma,
        permeability=np.float32(1),
        resolution=dx,
        shape=eps.shape,
    )
    freq = bz.LIGHT_SPEED / 1.55e-6
    indices = np.arange(total_steps)
    refinement = 80e-9 / dx
    signal = np.exp(-(((indices - 24 * refinement) / (8 * refinement)) ** 2)) * np.sin(
        2 * np.pi * freq * times
    )
    if continuous_wave:
        # Smoothly excite a sustained optical carrier over four periods.
        ramp = np.sin(0.5 * np.pi * np.minimum(times * freq / 4, 1.0)) ** 2
        signal = ramp * np.sin(2 * np.pi * freq * times)
    sources = [
        bz.ModeSource(
            center=(0.3 * size[0], physical_y, physical_z),
            size=(
                0,
                min(1.6e-6, aperture_y),
                min(0.8e-6, aperture_z),
            ),
            source_time=bz.SampledSignal(signal.astype(np.float32), dt=dt, freq0=freq),
            direction="+",
            mode_spec=bz.ModeSpec(polarization="te"),
        )
    ]
    if source == "gaussian":
        sources = [
            bz.GaussianSource(
                position=(0.3 * size[0], physical_y, physical_z),
                width=3 * dx,
                signal=signal.astype(np.float32),
            )
        ]
    planes = [
        bz.FieldMonitor(
            center=((0.65 + i * 0.1) * size[0], physical_y, physical_z),
            size=(0, size[1] - 2 * pml * dx, size[2] - 2 * pml * dx),
            freqs=np.linspace(freq * 0.97, freq * 1.03, frequencies),
            fields=("Ey", "Ez", "Hy", "Hz"),
            name=f"plane_{i}",
        )
        for i in range(monitors)
    ]
    if monitor_type == "mode":
        offset = monitor_offset_cells
        planes = [
            bz.ModeMonitor(
                center=(
                    (0.65 + i * 0.1) * size[0]
                    if offset is None
                    else 0.3 * size[0] + (i + 1) * offset * dx,
                    physical_y,
                    physical_z,
                ),
                size=(
                    0,
                    min(1.6e-6, aperture_y),
                    min(0.8e-6, aperture_z),
                ),
                freqs=np.linspace(freq * 0.97, freq * 1.03, frequencies),
                mode_spec=bz.ModeSpec(polarization="te"),
                name=f"mode_{i}",
            )
            for i in range(monitors)
        ]
    if boundary in {"all", "sponge"}:
        boundaries = [
            bz.PML(
                edges="all",
                thickness=pml * dx,
                formulation="sponge" if boundary == "sponge" else "cpml",
            )
        ]
    elif boundary == "ports":
        boundaries = [
            bz.PML(edges=["left", "right"], thickness=pml * dx, formulation="cpml"),
            bz.PEC(edges=["top", "bottom", "front", "back"]),
        ]
    elif boundary == "right":
        boundaries = [
            bz.PML(edges=["right"], thickness=pml * dx, formulation="cpml"),
            bz.PEC(edges=["left", "top", "bottom", "front", "back"]),
        ]
    else:
        boundaries = [bz.PEC(edges="all")]
    return bz.Simulation(
        material_grid=grid,
        size=tuple(size),
        sources=sources,
        monitors=planes,
        boundaries=boundaries,
        time=times,
    )
