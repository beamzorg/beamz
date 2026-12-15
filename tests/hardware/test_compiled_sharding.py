from __future__ import annotations

import jax
import numpy as np
import pytest

from beamz import PEC, PML, Design, FieldRecorder, Material, Simulation
from beamz.simulation.execute import runtime_inputs
from beamz.simulation.model import ShardingConfig
from beamz.simulation.sharding import crop_state, prepare_state
from tests.cpu_devices import run_on_cpu_devices


def _awkward_3d_sim(boundary, component=None, steps=3):
    design = Design(
        width=13.0, height=15.0, depth=17.0, material=Material(permittivity=1.0)
    )
    monitors = []
    if component is not None:
        monitors.append(
            FieldRecorder(
                (component,),
                1,
                name="plane",
                center=(design.width / 2, design.height / 2, design.depth / 2),
                size=(design.width, design.height, 0.0),
            )
        )
    # A physical Courant number keeps CPML changes above the parity tolerance.
    dt = 1e-9 if boundary == "cpml" else 1e-18
    edge = (
        PEC(edges="all")
        if boundary == "pec"
        else PML(thickness=1.0, formulation=boundary)
    )
    return Simulation(
        design=design,
        sources=[],
        monitors=monitors,
        boundaries=[edge],
        time=np.arange(steps, dtype=float) * dt,
        resolution=1.0,
    )


def test_sharding_config_export_and_disabled_layout_is_shape_preserving():
    sim = _awkward_3d_sim("sponge", steps=2)
    program = sim.compile(num_steps=1, sharding=ShardingConfig(enabled=False))
    fields = sim.compile().grid

    assert not program.sharding.layout.enabled
    assert program.sharding.layout.logical_shapes["Ex"] == tuple(fields.Ex.shape)
    assert program.sharding.layout.padded_shapes["Ex"] == tuple(fields.Ex.shape)
    assert program.config.sharding == ShardingConfig(enabled=False)


def test_cpu_fake_device_sharding_supports_rectilinear_metrics():
    code = r"""
import numpy as np

import beamz as bz
from beamz.design import MaterialGrid
from beamz.simulation.model import ShardingConfig

grid = bz.RectilinearGrid(
    np.asarray([0.0, 0.4, 1.0, 1.8, 2.8, 4.0]),
    np.asarray([0.0, 0.3, 0.8, 1.5, 2.5]),
    np.asarray([0.0, 0.2, 0.7, 1.5]),
)
values = np.ones(grid.shape_zyx, dtype=np.float32)
materials = MaterialGrid(
    values,
    np.zeros_like(values),
    values,
    grid.minimum_spacing,
    values.shape,
    grid=grid,
)


def make_sim(formulation):
    return bz.Simulation(
        material_grid=materials,
        time=np.asarray([0.0, 1e-12, 2e-12]),
        normalize_source=None,
        boundaries=[bz.PML(thickness=0.2, formulation=formulation)],
    )


for formulation in ("sponge", "cpml"):
    reference = make_sim(formulation)
    sharded = make_sim(formulation)
    rng = np.random.default_rng(7)
    state = reference.initial_state()
    state = state._replace(
        **{
            name: rng.normal(size=np.asarray(getattr(state, name)).shape).astype(
                np.float32
            )
            * 1e-4
            for name in ("ex", "ey", "ez", "hx", "hy", "hz")
        }
    )
    reference_result = reference.advance(num_steps=2, state=state, progress=False)
    for axis in ("x", "y", "z"):
        cfg = ShardingConfig(enabled=True, axis=axis, num_devices=4, backend="cpu")
        sharded_result = sharded.advance(
            num_steps=2, state=state, progress=False, sharding=cfg
        )
        program = sharded.compile(num_steps=2, sharding=cfg)

        axis_index = {"z": 0, "y": 1, "x": 2}[axis]
        e_source = {"x": "Ey", "y": "Ex", "z": "Ex"}[axis]
        h_source = {"x": "Hy", "y": "Hx", "z": "Hx"}[axis]
        assert not program.boundary.cpml.metallic_edges
        assert getattr(program.metrics, f"e_to_h_{axis}").shape == (
            program.sharding.layout.padded_shapes[e_source][axis_index] - 1,
        )
        assert getattr(program.metrics, f"h_to_e_{axis}").shape == (
            program.sharding.layout.padded_shapes[h_source][axis_index] + 1,
        )
        for name in ("ex", "ey", "ez", "hx", "hy", "hz"):
            np.testing.assert_allclose(
                np.asarray(getattr(sharded_result.state, name)),
                np.asarray(getattr(reference_result.state, name)),
                rtol=2e-6,
                atol=2e-8,
            )
"""
    run_on_cpu_devices(4, code, timeout=90)


def seed_state(sim, seed):
    rng = np.random.default_rng(seed)
    state = sim.initial_state()
    updates = {}
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        arr = np.asarray(getattr(state, name.lower()))
        updates[name.lower()] = rng.normal(0.0, 1e-3, size=arr.shape).astype(np.float32)
    return state._replace(**updates)


def check_uniform_sharding(boundary, seed, axis="z"):
    """Run in a fresh process with two virtual CPU devices."""
    assert jax.local_device_count("cpu") >= 2
    cfg = ShardingConfig(enabled=True, axis=axis, num_devices=2, backend="cpu")
    reference = _awkward_3d_sim(boundary)
    sharded = _awkward_3d_sim(boundary)
    reference_state = seed_state(reference, seed)
    sharded_state = seed_state(sharded, seed)
    program = sharded.compile(num_steps=2, sharding=cfg)
    assert program.sharding.layout.enabled
    state = runtime_inputs(program, sharded_state, monitor_steps=2)
    if boundary == "cpml":
        assert program.boundary.cpml.enabled
        assert isinstance(state.cpml_psi_h_terms[0], np.ndarray)
        assert isinstance(state.cpml_psi_e_terms[0], np.ndarray)
        assert tuple(value.shape for value in state.cpml_psi_h_terms) == tuple(
            term.slab.shape for term in program.boundary.cpml.h_terms
        )
    else:
        prepared = prepare_state(
            program,
            state,
            replicated_fields=("powers", "timestamps", "counts", "t", "current_step"),
        )
        assert program.sharding.layout.padded_shapes["Ex"] == (18, 16, 13)
        assert prepared.ex.shape == (18, 16, 13)
        assert prepared.ex.addressable_shards[0].data.shape == (9, 16, 13)
        if boundary == "pec":
            cropped = crop_state(program, prepared)
            assert program.sharding.layout.logical_shapes["Ex"] == (18, 16, 13)
            assert cropped.ex.shape == (18, 16, 13)
        else:
            assert prepared.ex.sharding.mesh is program.sharding.mesh
            report = sharded.memory_estimate(
                include_compiled=True, num_steps=2, sharding=cfg
            )
            assert report["compiled"]["config"]["sharding"]["enabled"]
            assert report["compiled"]["per_device_total_bytes"] > 0

    reference_result = reference.advance(
        num_steps=2, progress=False, state=reference_state
    )
    sharded_result = sharded.advance(
        num_steps=2, progress=False, sharding=cfg, state=sharded_state
    )

    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        ref = np.asarray(getattr(reference_result.state, name.lower()))
        got = np.asarray(getattr(sharded_result.state, name.lower()))
        assert got.shape == ref.shape, (name, got.shape, ref.shape)
        np.testing.assert_allclose(got, ref, atol=2e-6, rtol=2e-6)

    if boundary != "sponge":
        return

    recording = sharded.updated_copy(
        monitors=(FieldRecorder(("Ex",), 1, name="volume"),)
    )
    fixed = recording.advance(state=sharded_state, sharding=cfg, backend="jax")
    events = []
    chunked = recording.advance(
        state=sharded_state,
        sharding=cfg,
        backend="jax",
        progress_callback=events.append,
    )
    assert [event.step for event in events] == [1, 2, 3]
    np.testing.assert_array_equal(
        chunked.state.recorded_fields[0], fixed.state.recorded_fields[0]
    )

    # Flattened monitor indices must use padded strides on transverse shard axes.
    for axis, component in (("x", "Ex"), ("y", "Ey")):
        reference = _awkward_3d_sim("sponge", component)
        sharded = _awkward_3d_sim("sponge", component)
        reference_result = reference.advance(
            num_steps=1, progress=False, state=seed_state(reference, 2468)
        )
        sharded_result = sharded.advance(
            num_steps=1,
            progress=False,
            sharding=ShardingConfig(
                enabled=True, axis=axis, num_devices=2, backend="cpu"
            ),
            state=seed_state(sharded, 2468),
        )
        np.testing.assert_allclose(
            sharded_result.results.monitor("plane").fields[component],
            reference_result.results.monitor("plane").fields[component],
            atol=2e-6,
            rtol=2e-6,
        )


def _run_uniform_case(boundary, seed, axis="z", *, timeout=90):
    run_on_cpu_devices(
        2,
        "from tests.hardware.test_compiled_sharding import check_uniform_sharding; "
        f"check_uniform_sharding({boundary!r}, {seed}, {axis!r})",
        timeout=timeout,
    )


def test_cpu_fake_device_sharding_matches_unsharded_compiled_run():
    _run_uniform_case("sponge", 1234)


def test_cpu_fake_device_sharding_matches_unsharded_pec_compiled_run():
    _run_uniform_case("pec", 5678)


@pytest.mark.parametrize("axis", ("x", "y", "z"))
def test_cpu_fake_device_sharded_cpml_uses_slab_auxiliaries(axis):
    _run_uniform_case("cpml", 9012, axis, timeout=120)
