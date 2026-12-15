"""DFT specialization must preserve inactive arenas and weighted active samples."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import beamz as bz
from beamz.devices.monitors.compiler import CompiledMonitorSpec
from beamz.simulation.observe import _accumulate_dft


def test_planar_dft_searches_each_yee_axis_once(monkeypatch):
    from types import SimpleNamespace

    from beamz import lattice
    from beamz.devices.monitors.compiler import compile_monitor_specs

    ny, nx = 7, 11
    grid = bz.RectilinearGrid(
        np.linspace(0, 1, nx + 1) ** 2, np.linspace(0, 1, ny + 1), [0, 1]
    )
    fields = SimpleNamespace(
        geometry=grid,
        resolution=0.1,
        polarization_2d="tm",
        plane_2d="xy",
        permittivity=np.ones((ny, nx)),
        **{k: np.empty(s) for k, s in lattice.component_shapes((ny, nx)).items()},
    )
    monitor = bz.FieldMonitor(center=(0.5, 0.5, 0), size=(1, 1, 0), freqs=[1e9])
    searches = []
    interpolate = lattice.linear_interpolation_plan

    def trace(source, target):
        searches.append(np.size(target))
        return interpolate(source, target)

    monkeypatch.setattr(lattice, "linear_interpolation_plan", trace)
    (spec,) = compile_monitor_specs((monitor,), fields, {}, "xy", host=True)
    assert sorted(searches) == [ny, ny, nx, nx]
    # Each Ez sample uses four corners, with x varying fastest within a row.
    y, x = np.indices((ny, nx))
    origin = (y * (nx + 1) + x).reshape(-1, 1)
    np.testing.assert_array_equal(spec.dft_flat_idx[2], origin + [0, 1, nx + 1, nx + 2])
    np.testing.assert_allclose(spec.dft_weights[2], 0.25)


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


@pytest.mark.parametrize("adaptive", [False, True])
def test_private_jax_run_shares_packed_layout_and_preserves_continuation(adaptive):
    from beamz.simulation.execute.schedule import _compile_segment

    monitor = bz.FieldMonitor(
        name="plane",
        center=(0, 0),
        size=(0, 1),
        freqs=np.array([1e9, 2e9]),
        fields=("Ez",),
    )
    simulation = bz.Simulation(
        size=(1, 1),
        resolution=0.1,
        time=np.arange(11) * 1e-11,
        sources=[bz.GaussianSource(position=(0, 0), width=0.2, signal=np.arange(11.0))],
        monitors=[
            monitor,
            bz.FieldRecorder(("Ez",), name="frames", interval=3),
            monitor.updated_copy(name="second", fields=("Hy", "Hx"), interval=2),
        ],
    )
    options = dict(backend="jax", progress=False, performance=False)
    reference = simulation.advance(num_steps=11, **options)
    assert isinstance(reference.state.dft_weight_sum, jax.Array)
    policy = bz.AutoTermination(chunk_steps=4, min_steps=20) if adaptive else None
    private = simulation.run(termination=policy, **options)
    program = simulation.compile(backend="jax")
    compact = _compile_segment(simulation, private=True, backend="jax")
    assert _compile_segment(simulation, private=True, backend="jax") is compact
    assert compact.monitors[0].dft_packed_components == (2,)
    assert compact.monitors[2].dft_packed_components == (3, 4)
    assert all(m.dft_packed_components is None for m in program.monitors)
    assert (
        reference.state.dft_vec_re.size == 4 * compact.monitors[-1].dft_value_slice.stop
    )
    for name, result in private.monitors.items():
        expected = reference.results[name]
        for component, values in expected.dft_fields.items():
            np.testing.assert_array_equal(result.dft_fields[component], values)
        np.testing.assert_array_equal(result.dft_weight_sum, expected.dft_weight_sum)
        np.testing.assert_array_equal(result.field_steps, expected.field_steps)
        for component, values in expected.fields.items():
            np.testing.assert_array_equal(result.fields[component], values)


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
