"""Verify the host side of the Metal ABI on machines without a GPU."""

import ctypes as ct
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from beamz.simulation.metal import driver
from tests.performance.cuda_workload import build_simulation


@pytest.fixture
def metal_library(monkeypatch):
    buffers = {}

    def allocate(pipeline, size, contents):
        memory = ct.create_string_buffer(size)
        handle = ct.addressof(memory)
        buffers[handle] = memory
        ct.cast(contents, ct.POINTER(ct.c_void_p))[0] = handle
        return handle

    library = SimpleNamespace(
        bz_working_set=lambda: 16 << 30,
        bz_compile=lambda source, error: 1,
        bz_release=lambda handle: buffers.pop(handle, None),
        bz_alloc=allocate,
        bz_replay=lambda pipeline, size: allocate(
            pipeline, size, ct.byref(ct.c_void_p())
        ),
        bz_recycle=lambda handle: buffers.pop(handle),
    )
    monkeypatch.setattr(driver, "driver", lambda: library)
    driver.compile_pipeline.cache_clear()
    yield library, buffers
    driver.compile_pipeline.cache_clear()


@pytest.mark.parametrize("schedule,depth", [("fused", 8), ("split", 16)])
def test_metal_buffer_layout_and_checkpoint(
    monkeypatch, metal_library, schedule, depth
):
    # Replace only the native library. Use real packing, dispatches and decoding.
    library, buffers = metal_library
    calls = []

    def submit(pipeline, handles, count, ops, nops, block, first, steps, error):
        assert block == depth and count == 13 + (schedule == "fused")
        words = np.ctypeslib.as_array((ct.c_uint32 * (9 * nops)).from_address(ops))
        commands = words.reshape(-1, 9)
        assert (4 in commands[:, 0]) == (schedule == "fused")
        pipelines = commands[commands[:, 8] == 0, 0]
        assert pipelines[np.isin(pipelines, (2, 3))].tolist() == [2, 2, 3]
        calls.append((first, steps))
        # Mark the first Yee site and complex DFT row in shared memory.
        fields = np.frombuffer(buffers[handles[0]], np.float32)
        fields.reshape(2, -1, 3)[:, 0, :] = np.arange(6).reshape(2, 3) + first
        np.frombuffer(buffers[handles[10]], np.float32)[:2] = [3, -4]
        np.frombuffer(buffers[handles[11]], np.float32)[:] += steps
        return 0

    library.bz_run = submit
    monkeypatch.setenv("BEAMZ_METAL_SCHEDULE", schedule)
    sim = build_simulation((79, 47, 95), 37, pml=8, monitor_type="mode")
    first = sim.advance(backend="metal", num_steps=17, performance=False).state
    histories = tuple(
        np.full_like(v, i + 1) for i, v in enumerate(first.cpml_psi_h_terms)
    )
    state = first._replace(cpml_psi_h_terms=histories)
    end = sim.advance(backend="metal", state=state, performance=False).state

    assert calls == [(0, 17), (17, 20)]
    np.testing.assert_array_equal([v[0, 0, 0] for v in first[:6]], np.arange(6))
    np.testing.assert_array_equal([v[0, 0, 0] for v in end[:6]], np.arange(6) + 17)
    for actual, expected in zip(end.cpml_psi_h_terms, histories, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert (end.dft_vec_re[0], end.dft_vec_im[0]) == (3, -4)
    np.testing.assert_array_equal(end.dft_weight_sum, np.full(6, 37))


@pytest.mark.parametrize("interval,fallback", [(0, False), (4, False), (4, True)])
def test_metal_material_vjp_uses_absolute_steps_and_shared_curls(
    metal_library, interval, fallback, monkeypatch
):
    from beamz.simulation.metal import adjoint

    if fallback:
        monkeypatch.setattr(adjoint, "buffer_callback", None)

    # A scalar update isolates the JAX/Metal boundary from the Maxwell stencil.
    # Ex += (step + 1) * dt / (eps0 * epsilon). Reverse must use the exact
    # saved curl at each step, including the one-step tail after two blocks.
    library, buffers = metal_library
    steps = 9
    monkeypatch.setenv("BEAMZ_METAL_SCHEDULE", "fused" if interval else "split")

    def submit(pipeline, handles, count, ops, nops, depth, first, n, error):
        def data(i):
            return np.frombuffer(buffers[handles[i]], np.float32)

        if count > 14:
            tape = data(14).reshape(interval or steps, -1)
            commands = (ct.c_uint32 * (9 * nops)).from_address(ops)
            kernels = np.ctypeslib.as_array(commands).reshape(-1, 9)[:, 0]
            if count > 15:
                # Only a seeded DFT needs injection before the H update.
                sequence = [7, 5, 6] if interval else [5, 6]
                assert kernels[kernels != 8].tolist() == sequence * depth
            elif interval:
                assert 3 not in kernels  # Replay never samples monitors.
                # Both the field and CPML restore must finish before replay.
                np.testing.assert_allclose(
                    data(0)[0], first * (first + 1) / 2 * data(3)[0], rtol=1e-6
                )
                assert data(1)[0] == first
        if count > 15:
            for t in range(steps - first - 1, steps - first - 1 - n, -1):
                data(15)[0] += data(0)[0] * tape[t % len(tape), 0]
        else:
            for t in range(first, first + n):
                data(0)[0] += (t + 1) * data(3)[0]
                data(1)[0] = t + 1
                if count > 14:
                    tape[t % len(tape), 0] = t + 1
        return 0

    library.bz_run = submit
    sim = build_simulation((23, 27, 35), steps, pml=4, monitor_type="mode")
    solver = sim.differentiable(backend="metal", checkpoint_interval=interval)

    def objective(eps):
        out = solver(eps)
        return out.ex[0, 0, 0] + (out.dft_vec_re[0] if interval else 0)

    evaluate = jax.jit(jax.value_and_grad(objective))
    # Exercise eager checkpoint replay as well as a compiled direct tape.
    with jax.disable_jit(interval != 0):
        value, grad = evaluate(jnp.float32(2))
    assert value > 0
    np.testing.assert_allclose(grad, -value / 2, rtol=1e-6)
    with pytest.raises(ValueError, match="conductivity"):
        solver(conductivity=0.1)
    with pytest.raises(ValueError, match="amplitudes"):
        solver(source_amplitudes=jnp.ones(1))


@pytest.mark.parametrize("component", ["Ex", "Ey", "Ez"])
def test_metal_plane_sampling_matches_yee_values_and_transpose(component):
    from beamz.lattice import sample_voxel_grid_at_component_3d
    from beamz.simulation.metal.adjoint import sample_permittivity

    rng = np.random.default_rng(42)
    cells = jnp.asarray(rng.uniform(1, 12, (7, 9, 13)), dtype=jnp.float32)
    expected, reference = jax.vjp(
        lambda x: sample_voxel_grid_at_component_3d(x, component), cells
    )
    actual, backward = jax.vjp(lambda x: sample_permittivity(x, component), cells)
    seed = rng.standard_normal(expected.shape, dtype=np.float32)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(backward(seed), reference(seed), atol=5e-7)


def test_balanced_replay_preserves_explicit_spacing(metal_library):
    sim = build_simulation((23, 27, 35), 129, pml=4, monitor_type="mode")
    for requested, stride in [(None, 48), (64, 64), (0, 0)]:
        solver = sim.differentiable(backend="metal", checkpoint_interval=requested)
        assert solver.execution_plan["checkpoint_interval"] == stride


def test_metal_topology_records_only_the_design_and_yee_halo(metal_library):
    from tests.topology_3d_case import make_3d_design, mode_power

    library, buffers = metal_library
    sizes = []

    def submit(pipeline, handles, count, ops, nops, depth, first, n, error):
        assert len(buffers[handles[3]]) < len(buffers[handles[0]]) // 2
        if count > 15:
            assert len(buffers[handles[15]]) == len(buffers[handles[3]])
        sizes.append(len(buffers[handles[14]]))
        return 0

    library.bz_run = submit
    design = make_3d_design(run_time=10e-15).updated_copy(
        backend="metal", checkpoint_interval=32
    )
    objective = design.make_objective_fn(mode_power)
    jax.block_until_ready(jax.grad(objective)(design.design_region.initial_parameters))
    # One forward and one reverse pass share the same 4 x 8 x 6 cell footprint.
    size = design.simulation.num_steps * 5 * 9 * 7 * 3 * 4
    assert sizes == [size, size]


def test_metal_memory_policy(monkeypatch, metal_library):
    from beamz.simulation.metal.planning import memory_budget, tape_plan

    assert memory_budget() == 12 << 30
    monkeypatch.setenv("BEAMZ_METAL_MEMORY_MB", "1")
    assert memory_budget() == 1 << 20
    monkeypatch.setenv("BEAMZ_METAL_MEMORY_MB", "0")
    with pytest.raises(ValueError, match="positive"):
        memory_budget()

    def choose(budget, automatic=True):
        return tape_plan(
            100, 100, 0, 100, 1, automatic=automatic, local=True, budget=budget
        )

    assert choose(300000)["material_tape"] == "electric_curl"
    plan = choose(50000)
    assert plan["material_tape"] == "replay"
    assert plan["estimated_peak_bytes"] <= 50000
    assert plan["checkpoint_bytes"] == ((100 - 1) // plan["checkpoint_interval"]) * 2400
    with pytest.raises(MemoryError, match="budget"):
        choose(20000)
    with pytest.raises(ValueError, match="32-bit"):
        tape_plan(
            2, 1 << 30, 0, 1 << 30, 0, automatic=False, local=False, budget=1 << 40
        )
    with pytest.raises(ValueError, match="checkpoint_interval"):
        tape_plan(
            100, 1 << 23, 0, 1 << 23, 0, automatic=False, local=False, budget=1 << 40
        )


def test_native_auto_selection(monkeypatch, metal_library):
    from beamz import Periodic
    from beamz.simulation import execute

    sim = build_simulation((47, 63, 79), 65, pml=8)
    monkeypatch.setattr(execute, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(execute, "platform", SimpleNamespace(machine=lambda: "arm64"))
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    monkeypatch.delenv("BEAMZ_METAL_AUTO", raising=False)
    with (
        jax.experimental.enable_x64(False)
        if hasattr(jax.experimental, "enable_x64")
        else jax.enable_x64(False)
    ):
        assert execute._prefer_metal(sim, 65, None)
        assert not execute._prefer_metal(sim, 2, None)
        assert not execute._prefer_metal(
            sim.updated_copy(boundaries=(Periodic(),)), 65, None
        )
        monkeypatch.setenv("BEAMZ_METAL_AUTO", "0")
        assert not execute._prefer_metal(sim, 65, None)


def test_metal_spectral_dispatch(metal_library):
    from tests.topology_3d_case import make_3d_design

    library, _ = metal_library
    calls = []

    def submit(pipeline, handles, count, ops, nops, depth, first, n, error):
        words = np.ctypeslib.as_array((ct.c_uint32 * (9 * nops)).from_address(ops))
        calls.append(set(words.reshape(-1, 9)[:, 0]))
        return 0

    library.bz_run = submit
    design = make_3d_design(backend="frequency", run_time=100e-15).updated_copy(
        backend="metal"
    )
    problem = design._problem
    adj = problem._spectral_adjoint
    density = design._density(design.design_region.initial_parameters)
    _, spectra, ratio = adj._forward(density, 1.0)
    assert ratio == 0 and design.execution_plan["checkpoint_bytes"] == 0
    assert design.execution_plan["dft_bytes"] == sum(s.nbytes for s in spectra)
    backward = adj._adjoint_run(
        problem._coefficients(density, 1.0),
        np.ones(adj.size, np.complex64),
        adj.frequencies,
    )
    assert backward[1] == 0 and backward[2] == design.simulation.num_steps
    assert calls[0] == {0, 1, 2, 3} and calls[-1] == {2, 3, 5, 6}


def test_metal_recorder_clock_and_windows(metal_library):
    import beamz as bz
    from tests.hardware.test_cuda_native_effects import _scene

    library, _ = metal_library
    calls = []

    def submit(pipeline, handles, count, ops, nops, depth, first, n, error):
        calls.append((first, n))
        return 0

    library.bz_run = submit
    sim = _scene(40)
    with pytest.raises(ValueError, match="finite"):
        sim.monitors[-1].updated_copy(window="hann")
    with pytest.raises(ValueError, match="t_start"):
        sim.monitors[-1].updated_copy(t_start=1.0, t_end=0.5)
    monitor = sim.monitors[-1].updated_copy(interval=2, window="hann", t_end=4e-15)
    sim = sim.updated_copy(monitors=(*sim.monitors[:-1], monitor))
    first = sim.advance(backend="metal", num_steps=18, performance=False).state
    np.testing.assert_array_equal(first.recorded_counts, [1, 2])
    last = sim.advance(backend="metal", state=first, performance=False).state
    np.testing.assert_array_equal(last.recorded_counts, [2, 4])
    assert calls == [(0, 9), (9, 8), (17, 1), (18, 9), (27, 7), (34, 2), (36, 4)]
    policy = bz.AutoTermination(chunk_steps=18, max_wall_time=1e-12)
    stopped = sim.run(backend="metal", termination=policy, performance=False)
    assert stopped.termination.steps == 18


def test_hybrid_dispatch(metal_library):
    from beamz import Periodic
    from tests.hardware.test_cuda_native_effects import _scene

    library, buffers = metal_library
    calls = []

    def submit(pipeline, handles, count, ops, nops, depth, first, n, error):
        assert nops == 6 and count == 3
        metadata = np.frombuffer(buffers[handles[2]], np.uint32).reshape(-1, 4)
        src = np.frombuffer(buffers[handles[0]], np.float32)
        dest = np.frombuffer(buffers[handles[1]], np.float32)
        commands = np.ctypeslib.as_array(
            (ct.c_uint32 * (9 * nops)).from_address(ops)
        ).reshape(-1, 9)
        for (_, size, *_), (base, stride, width, _) in zip(
            commands, metadata, strict=True
        ):
            i = np.arange(size)
            j = base + i + i // width * stride
            dest[base + i] = src[j + stride] - src[j]
        calls.append(n)
        return 0

    library.bz_run = submit
    sim = _scene(4).updated_copy(boundaries=(Periodic(),), monitors=())
    actual = sim.advance(backend="metal", performance=False)
    assert calls == [1] * 8
    assert actual.results.execution_plan["binding"] == "hybrid"
    expected = sim.advance(backend="jax", performance=False)
    np.testing.assert_allclose(actual.state.ez, expected.state.ez, atol=1e-9)
