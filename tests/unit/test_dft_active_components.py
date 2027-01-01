"""DFT specialization must preserve inactive arenas and weighted active samples."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import beamz as bz
from beamz.devices.monitors.compiler import CompiledMonitorSpec
from beamz.simulation.observe import _accumulate_dft


def test_compact_dft_layout_skips_interleaved_and_trailing_recorders():
    from beamz.simulation.cuda.engine import _runtime
    from beamz.simulation.observe import empty_monitor_values

    first = bz.FieldMonitor(
        center=(0, 0, 0),
        size=(0.5, 0.5, 0),
        freqs=np.array([1e9, 2e9]),
        fields=("Ez",),
        name="large",
    )
    plane = bz.FieldRecorder(
        ("Ez",), center=first.center, size=first.size, interval=3, name="plane"
    )
    second = first.updated_copy(
        name="small", fields=("Hy", "Ex"), freqs=(2e14,), size=(0.2, 0.2, 0)
    )
    program = bz.Simulation(
        domain=(1.0, 1.0, 1.0),
        resolution=0.05,
        time=np.arange(11) * 1e-11,
        monitors=(first, plane, second, bz.FieldRecorder(interval=5)),
    ).compile(backend="jax")
    compact = _runtime._Session._pack_monitor_components(program)
    for layout, widths in ((program, (6, 6)), (compact, (1, 2))):
        large, recorder, small, trailing = layout.monitors
        assert large.dft_point_count > small.dft_point_count > 0
        np.testing.assert_array_equal(
            large.dft_flat_idx[2], recorder.field_interp_flat_idx[0]
        )
        np.testing.assert_array_equal(
            large.dft_weights[2], recorder.field_interp_weights[0]
        )
        split = widths[0] * 2 * large.dft_point_count
        total = split + widths[1] * small.dft_point_count
        assert recorder.dft_value_offset == small.dft_value_offset == split
        assert trailing.dft_value_offset == total
        assert small.dft_weight_slice == slice(2, 3)
        values = empty_monitor_values(layout, virtual_dft=True, host_recorders=True)
        assert values["dft_vec_re"].shape == values["dft_vec_im"].shape == (total,)
        assert values["dft_weight_sum"].shape == (3,)
        assert [len(row) for row in values["recorded_steps"]] == [4, 3]
        view = small.dft_view(np.arange(total))
        assert view.shape == (widths[1], 1, small.dft_point_count)
        np.testing.assert_array_equal(view.ravel(), np.arange(split, total))
    assert compact.monitors[2].dft_packed_components == (0, 4)


def test_inactive_point_preserves_dft_clock_and_neighboring_offsets():
    inactive = bz.FieldMonitor(
        name="inactive",
        center=(0, 0, 0),
        size=(0, 0, 0),
        freqs=np.array([1e9]),
        fields=("Ex",),
    )
    active = inactive.updated_copy(name="active", fields=("Ez",), interval=2)
    sim = bz.Simulation(
        domain=(1.0, 1.0),
        resolution=0.1,
        time=np.arange(4) * 1e-11,
        monitors=(inactive, active),
    )
    first, second = sim.compile(backend="jax").monitors
    assert first.dft_point_count == second.dft_point_count == 1
    assert second.dft_value_offset == 6
    result = sim.run(backend="jax", performance=False)
    assert not result["inactive"].dft_fields
    np.testing.assert_array_equal(result["inactive"].dft_weight_sum, [4])
    np.testing.assert_array_equal(result["active"].dft_weight_sum, [2])


@pytest.mark.parametrize("active", [(2,), (0, 1, 3, 4), tuple(range(6))])
def test_dft_active_components_preserve_ragged_arena(active):
    nf, points, offset = 17, 3, 7
    indices = tuple(jnp.array([[0, 1], [2, 3], [1, 3]]) for _ in range(6))
    weights = tuple(jnp.full((points, 2), 0.5) for _ in range(6))
    mask = np.array([float(c in active) for c in range(6)], dtype=np.float32)
    frequencies = np.linspace(0, 1, nf, dtype=np.float32)
    monitor = CompiledMonitorSpec(
        name="masked",
        monitor_index=0,
        record_interval=1,
        accumulate_power=False,
        power_scale=1,
        freq_count=nf,
        freq_hz=jnp.asarray(frequencies),
        dft_enabled=True,
        dft_point_count=points,
        dft_value_offset=offset,
        dft_weight_offset=2,
        dft_component_mask=jnp.asarray(mask),
        dft_flat_idx=indices,
        dft_weights=weights,
    )
    fields = tuple(
        jnp.arange(4, dtype=jnp.float32).reshape(2, 2) + c
        if c in active
        else jnp.full((2, 2), jnp.nan)
        for c in range(6)
    )
    size = offset + 6 * nf * points + 5
    initial = (jnp.full(size, 3.0), jnp.full(size, -2.0), jnp.ones(nf + 5))
    result = jax.jit(
        lambda carry: _accumulate_dft(monitor, carry, fields, 0.125, 0.01)
    )(initial)
    expected = [np.asarray(value).copy() for value in initial]
    phase = np.exp(2j * np.pi * frequencies * 0.125)
    for c in active:
        samples = np.array([0.5, 2.5, 2.0]) + c
        delta = phase[:, None] * samples[None, :]
        region = slice(offset + c * nf * points, offset + (c + 1) * nf * points)
        expected[0][region] += delta.real.ravel()
        expected[1][region] += delta.imag.ravel()
    expected[2][2 : 2 + nf] += 1
    for actual, reference in zip(result, expected, strict=True):
        np.testing.assert_allclose(actual, reference, rtol=1e-6, atol=1e-6)


def test_shared_cuda_observations_require_identical_sampling_and_timing():
    from dataclasses import replace

    from beamz.devices.monitors.compiler import dft_sizes
    from beamz.simulation.cuda.engine._prepare import _share_monitor_samples
    from beamz.simulation.cuda.engine._runtime import _Session

    first = bz.FieldMonitor(
        center=(0, 0, 0),
        size=(0.5, 0.5, 0),
        freqs=(1e9, 2e9),
        fields=("Ez", "Hy"),
        name="plane",
    )
    subset = first.updated_copy(name="subset", fields=("Hy",))
    monitors = (
        first,
        subset.updated_copy(name="later", t_start=1e-11),
        subset.updated_copy(name="other", freqs=(1e9, 3e9)),
        subset.updated_copy(name="shifted"),
        bz.FieldRecorder(interval=5),
        subset,
    )
    sim = bz.Simulation(
        domain=(1.0, 1.0, 1.0),
        resolution=0.05,
        time=np.arange(11) * 1e-11,
        monitors=monitors,
    )
    compact = _Session._pack_monitor_components(sim.compile(backend="jax"))
    # Position metadata alone is insufficient to identify a Yee gather.
    specs = list(compact.monitors)
    weights = list(specs[3].dft_weights)
    weights[4] = np.asarray(weights[4]).copy()
    weights[4][0, 0] += 0.25
    specs[3] = replace(specs[3], dft_weights=tuple(weights))
    views, physical = _share_monitor_samples(
        replace(compact, monitors=tuple(specs)), sim.monitors
    )
    assert [m.name for m in physical.monitors] == [m.name for m in specs[:-1]]
    assert views.monitors[-1].dft_value_slice == views.monitors[0].dft_value_slice
    assert views.monitors[-1].dft_weight_slice == views.monitors[0].dft_weight_slice
    assert dft_sizes(views.monitors) == dft_sizes(physical.monitors)
    assert views.monitors[4].recorder_index == specs[4].recorder_index


def test_dft_compensation_respects_acquisition_and_memory_limits():
    from dataclasses import replace
    from types import SimpleNamespace

    from beamz.simulation.cuda.engine._plan import _Plan
    from beamz.simulation.cuda.engine._prepare import _dft_compensation_bytes

    module = SimpleNamespace(compiled_dft_compensation_limit=8)
    monitor = SimpleNamespace(
        dft_enabled=True, dft_point_count=64, freq_count=3, dft_record_interval=2
    )
    program = SimpleNamespace(monitors=[monitor])
    plan = _Plan(payload_bytes=65536, memory_budget_bytes=131072, reserve_bytes=0)

    def cost(*, policy=plan, steps=4096, size=1024, extension=module):
        return _dft_compensation_bytes(extension, program, policy, steps, size)

    assert cost() == 2048
    assert cost(size=1028) == 0
    assert cost(steps=1024) == 0
    assert cost(extension=None) == 0
    assert cost(policy=replace(plan, memory_policy="capacity")) == 0
    assert cost(policy=replace(plan, memory_budget_bytes=66560)) == 0
    monitor.freq_count = module.compiled_dft_compensation_limit
    assert cost() == 0
