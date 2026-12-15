"""Shared CUDA cases and comparisons for CPU contracts and hardware tests."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

import beamz as bz
from beamz.design import MaterialGrid
from beamz.design.raster import Grid, Material, Scene, rasterize
from beamz.simulation import backend as backend_runtime
from beamz.simulation import kernels
from beamz.simulation.execute import initial_program_state
from tests.performance.h100_workloads import H100Workload


def program_and_state(
    *, cpml: bool, source: bool = False, monitor: bool = False, shape=(8, 10, 12)
):
    workload = H100Workload(
        name="cuda_contract",
        shape_zyx=shape,
        timesteps=3,
        resolution=100e-9,
        pml_cells=2,
        heterogeneous=True,
        cpml=cpml,
        source=source,
        monitor=monitor,
    )
    simulation = workload.build()
    program = simulation.compile(backend="jax")
    # This CPU fixture emulates CUDA coefficients, which do not use JAX blocks.
    from beamz.simulation.material_blocks import MaterialBlocks, material_values

    program = replace(
        program,
        coefficients=jax.tree.map(
            material_values,
            program.coefficients,
            is_leaf=lambda value: isinstance(value, MaterialBlocks),
        ),
    )
    state = initial_program_state(
        program,
        t=float(simulation.time[0]),
        current_step=0,
        monitor_steps=3,
    )
    config = replace(
        program.config,
        backend="cuda_streamed",
        cuda_memory_policy="speed",
        cuda_flags=backend_runtime.CUDA_DEFAULT_FLAGS,
    )
    context = kernels.CompiledStepContext(
        config=config,
        boundary=program.boundary,
        source_batches={},
        metrics=program.metrics,
        resolution=config.resolution,
        dt=config.dt,
        dt_scalar=jnp.asarray(config.dt, dtype=jnp.float32),
        is_3d=True,
    )
    return program, state, context


def seed_state(sim):
    state = sim.initial_state()
    rng = np.random.default_rng(904)
    return state._replace(
        **{
            name: rng.normal(size=getattr(state, name).shape).astype(np.float32)
            * (1e-3 if name.startswith("e") else 1e-6)
            for name in ("ex", "ey", "ez", "hx", "hy", "hz")
        }
    )


def copy_state(state):
    return jax.tree_util.tree_map(lambda value: np.array(value, copy=True), state)


def nonuniform_simulation(*, metric_kind: str, cpml: bool):
    if metric_kind == "axis_uniform":
        grid = Grid.from_spacing((18, 14, 12), (80e-9, 100e-9, 120e-9))
    else:

        def graded_edges(count, base, growth):
            widths = base * np.linspace(1.0, growth, count, dtype=np.float64)
            return np.concatenate(([0.0], np.cumsum(widths)))

        grid = Grid(
            graded_edges(18, 72e-9, 1.22),
            graded_edges(14, 88e-9, 1.18),
            graded_edges(12, 104e-9, 1.15),
        )
    material_grid = MaterialGrid.from_raster_result(
        rasterize(Scene((Material(epsilon_r=2.25),)), grid), dimensions=3
    )
    boundaries = (
        [bz.PML(thickness=240e-9, formulation="cpml")]
        if cpml
        else [bz.PEC(edges="all")]
    )
    simulation = bz.Simulation(
        material_grid=material_grid,
        boundaries=boundaries,
        time=np.arange(16, dtype=np.float64) * 4e-17,
    )
    state = simulation.initial_state()
    rng = np.random.default_rng(20260812)
    return simulation, state._replace(
        **{
            name: rng.normal(size=np.asarray(getattr(state, name)).shape).astype(
                np.float32
            )
            * 1e-5
            for name in ("ex", "ey", "ez", "hx", "hy", "hz")
        }
    )


def assert_cuda_state_close(reference, actual, *, dynamic_atol_scale=1e-6):
    reference_leaves = jax.tree_util.tree_leaves(reference)
    actual_leaves = jax.tree_util.tree_leaves(actual)
    assert len(reference_leaves) == len(actual_leaves)
    for expected, observed in zip(reference_leaves, actual_leaves, strict=True):
        expected = np.asarray(expected)
        observed = np.asarray(observed)
        if np.issubdtype(expected.dtype, np.inexact):
            # CPML memories span roughly five orders of magnitude. Near-zero
            # elements can differ by a few float32 ULPs even when the complete
            # recurrence agrees to sub-ppm scale, so keep the strict relative
            # check and derive an absolute floor from the leaf's dynamic range.
            scale = float(np.max(np.abs(expected), initial=0.0))
            np.testing.assert_allclose(
                observed,
                expected,
                rtol=3e-5,
                atol=max(3e-6, dynamic_atol_scale * scale),
            )
        else:
            np.testing.assert_array_equal(observed, expected)


def feature_simulation(profile: str):
    shape = (16, 18, 24)
    resolution = 80e-9
    timesteps = 24
    dt = 0.9 * resolution / (bz.LIGHT_SPEED * np.sqrt(3.0))
    permittivity = np.ones(shape, dtype=np.float32)
    permittivity[5:11, 6:12, :] = np.float32(2.25)
    conductivity = np.float32(0.0)
    boundaries = [bz.PEC(edges="all")]
    if profile == "conductive":
        conductivity_grid = np.zeros(shape, dtype=np.float32)
        conductivity_grid[4:12, 5:13, :] = np.float32(2.5e3)
        conductivity = conductivity_grid
    elif profile == "sponge":
        boundaries = [
            bz.PML(edges="all", thickness=3 * resolution, formulation="sponge")
        ]
    elif profile == "mixed_faces":
        boundaries = [
            bz.PML(
                edges=("left", "right"),
                thickness=3 * resolution,
                formulation="sponge",
            ),
            bz.PEC(edges=("front", "back", "bottom", "top")),
        ]
    elif profile in {"asymmetric_cpml", "cpml_multiple_monitors"}:
        boundaries = [
            bz.PML(
                edges=("back", "top", "left")
                if profile == "asymmetric_cpml"
                else "all",
                thickness=3 * resolution,
                formulation="cpml",
            ),
        ]
        if profile == "asymmetric_cpml":
            boundaries.append(bz.PEC(edges=("front", "bottom", "right")))
    material_grid = MaterialGrid(
        permittivity=permittivity,
        conductivity=conductivity,
        permeability=np.float32(1.0),
        resolution=resolution,
        shape=shape,
    )
    time = np.arange(timesteps, dtype=np.float64) * dt
    size_xyz = (shape[2] * resolution, shape[1] * resolution, shape[0] * resolution)
    waveform = np.sin(np.linspace(0.0, 3.0 * np.pi, timesteps)).astype(np.float32)
    sources = []
    if profile in {
        "multiple_sources",
        "overlapping_sources",
        "multiple_monitors",
        "cpml_multiple_monitors",
        "scheduled_windowed_monitor",
    }:
        sources = [
            bz.GaussianSource(
                position=(fraction * size_xyz[0], 0.5 * size_xyz[1], 0.5 * size_xyz[2]),
                width=2.5 * resolution,
                signal=waveform if index == 0 else 0.6 * waveform,
            )
            for index, fraction in enumerate(
                (0.38, 0.38) if profile == "overlapping_sources" else (0.3, 0.45)
            )
        ]
    elif profile == "h_source":
        probe = bz.Simulation(material_grid=material_grid, time=time)
        target_shape = tuple(probe.initial_state().hz.shape)
        source_index = (
            slice(target_shape[0] // 2, target_shape[0] // 2 + 1),
            slice(3, target_shape[1] - 3),
            slice(4, target_shape[2] - 4),
        )
        source_shape = tuple(key.stop - key.start for key in source_index)
        sources = [
            bz.CustomSource(
                component="Hz",
                timing="h",
                index=source_index,
                coeff=np.full(source_shape, 1e-4, dtype=np.float32),
                waveform=waveform,
                target_shape=target_shape,
            )
        ]
    elif profile == "gaussian_beam":
        carrier = 200e12
        sources = [
            bz.GaussianBeamSource(
                center=(
                    0.5 * size_xyz[0],
                    0.5 * size_xyz[1],
                    0.75 * size_xyz[2],
                ),
                size=(8 * resolution, 8 * resolution, 0.0),
                source_time=bz.GaussianPulse(
                    freq0=carrier,
                    fwidth=carrier,
                    offset=0.5,
                    remove_dc_component=False,
                ),
                direction="-z",
                angle_theta=np.deg2rad(14.5),
                angle_phi=np.pi,
                pol_angle=np.pi / 2.0,
                waist_radius=2.5 * resolution,
                wavelength=bz.LIGHT_SPEED / carrier,
            )
        ]
    monitors = []
    if profile in {
        "multiple_monitors",
        "cpml_multiple_monitors",
        "scheduled_windowed_monitor",
    }:
        positions = (
            (0.65, 0.78)
            if profile in {"multiple_monitors", "cpml_multiple_monitors"}
            else (0.72,)
        )
        monitors = [
            bz.FieldMonitor(
                center=(fraction * size_xyz[0], 0.5 * size_xyz[1], 0.5 * size_xyz[2]),
                size=(0.0, 0.5 * size_xyz[1], 0.5 * size_xyz[2]),
                freqs=np.asarray((190e12, 195e12)),
                fields=("Ey", "Ez", "Hy", "Hz"),
                interval=3 if profile == "scheduled_windowed_monitor" else 1,
                name=f"plane_{index}",
            )
            for index, fraction in enumerate(positions)
        ]
    return bz.Simulation(
        material_grid=material_grid,
        boundaries=boundaries,
        sources=sources,
        monitors=monitors,
        time=time,
    )


def assert_sharded_state_close(expected, actual, *, tolerance=2e-6):
    for name in expected._fields:
        refs = jax.tree_util.tree_leaves(getattr(expected, name))
        values = jax.tree_util.tree_leaves(getattr(actual, name))
        assert len(refs) == len(values), name
        for ref, value in zip(refs, values, strict=True):
            ref, value = np.asarray(ref), np.asarray(value)
            assert ref.shape == value.shape, (name, ref.shape, value.shape)
            if ref.dtype.kind in "iu":
                np.testing.assert_array_equal(value, ref, err_msg=name)
            else:
                scale = float(np.max(np.abs(ref.astype(np.float32)), initial=0))
                np.testing.assert_allclose(
                    value.astype(np.float32),
                    ref.astype(np.float32),
                    rtol=3e-5,
                    atol=max(1e-12, tolerance * scale),
                    err_msg=name,
                )


def mode_simulation():
    resolution = 100e-9
    shape = (12, 12, 20)
    eps = np.ones(shape, dtype=np.float32)
    eps[4:8, 4:8, :] = 4.0
    grid = MaterialGrid(eps, np.float32(0), np.float32(1), resolution, shape)
    dt = 0.8 * resolution / (bz.LIGHT_SPEED * np.sqrt(3.0))
    freq = bz.LIGHT_SPEED / 1.55e-6
    time = np.arange(24) * dt
    source = bz.ModeSource(
        center=(0.6e-6, 0.6e-6, 0.6e-6),
        size=(0.0, 0.8e-6, 0.8e-6),
        source_time=bz.SampledSignal(
            np.sin(2 * np.pi * freq * time).astype(np.float32), dt=dt, freq0=freq
        ),
        direction="+",
        mode_spec=bz.ModeSpec(polarization="te"),
    )
    plane = dict(center=(1.3e-6, 0.6e-6, 0.6e-6), size=(0.0, 0.8e-6, 0.8e-6))
    monitors = [
        bz.ModeMonitor(
            **plane,
            freqs=np.asarray([freq]),
            name="mode",
            mode_spec=bz.ModeSpec(polarization="te"),
        ),
        bz.FluxMonitor(**plane, freqs=np.asarray([freq]), name="flux"),
        bz.FieldRecorder(
            **plane, components=("Ey", "Hz"), interval=3, name="recording"
        ),
    ]
    return bz.Simulation(
        material_grid=grid,
        sources=[source],
        monitors=monitors,
        boundaries=[bz.PML(thickness=2 * resolution, formulation="cpml")],
        time=time,
    )
