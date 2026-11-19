"""Parity for native macOS forward and reverse execution."""

import sys

import numpy as np
import pytest

from beamz.simulation.execute import runtime_inputs
from beamz.simulation.metal import MetalStepper
from tests.performance.cuda_workload import build_simulation

pytestmark = [
    pytest.mark.hardware,
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal requires macOS"),
]


def compare(ref, actual, tolerance=1e-5):
    for a, b in zip(ref, actual, strict=True):
        np.testing.assert_equal(a.shape, b.shape)
        norm = np.linalg.norm(np.asarray(a))
        assert np.linalg.norm(np.asarray(a) - np.asarray(b)) <= tolerance * norm


@pytest.mark.parametrize(
    ("boundary", "material", "monitor"),
    [
        ("all", "binary", "mode"),
        ("ports", "smooth", "field"),
        ("pec", "binary", "mode"),
        ("right", "binary", "mode"),
    ],
)
def test_forward_and_resume(monkeypatch, boundary, material, monitor):
    monkeypatch.setenv("BEAMZ_METAL_SCHEDULE", "fused")
    sim = build_simulation(
        (37, 49, 71),
        193,
        pml=8,
        monitor_type=monitor,
        boundary=boundary,
        material=material,
    )
    ref = sim.advance(backend="jax", performance=False).state
    events = []
    first = sim.step(backend="metal")
    mid = sim.advance(
        backend="metal",
        state=first,
        num_steps=70,
        progress_callback=events.append,
        performance=False,
    ).state
    assert int(first.current_step) == 1
    assert events[-1].step == 71
    end = sim.advance(backend="metal", state=mid, performance=False).state
    assert int(end.current_step) == 193
    compare(ref[:6], end[:6])
    compare(ref.cpml_psi_h_terms, end.cpml_psi_h_terms, 1e-4)
    compare(ref.cpml_psi_e_terms, end.cpml_psi_e_terms, 1e-4)
    assert np.any(ref.dft_vec_re)
    compare(
        (ref.dft_vec_re, ref.dft_vec_im, ref.dft_weight_sum),
        (end.dft_vec_re, end.dft_vec_im, end.dft_weight_sum),
    )


@pytest.mark.parametrize(
    ("mode", "shape", "depth", "offset"),
    [
        ("split", (79, 47, 95), 16, None),
        ("split", (95, 63, 127), 8, 0),
        ("fused", (79, 47, 95), 8, None),
        ("fused", (95, 63, 127), 8, 0),
        ("auto", (103, 95, 127), 16, None),
    ],
)
def test_wavefront_matches_streamed_with_partial_tail(
    monkeypatch, mode, shape, depth, offset
):
    monkeypatch.setenv("BEAMZ_METAL_SCHEDULE", mode)
    sim = build_simulation(
        shape, 211, pml=8, monitor_type="mode", monitor_offset_cells=offset
    )
    p = sim.compile(backend="metal")
    state = runtime_inputs(p, None, monitor_steps=211)
    tiled = MetalStepper(p, state)
    assert tiled.session.depth == depth
    assert np.any(tiled.session.commands[:, 0] == 4) == (mode != "split")
    flat = MetalStepper(p, state)
    flat.session.prepare([], pre_e=True)
    assert flat.session.depth == 1
    a = tiled._advance(211)[0]
    b = flat._advance(211)[0]
    compare(a[:6], b[:6], 0)
    compare(a.cpml_psi_h_terms, b.cpml_psi_h_terms, 0)
    compare(a.cpml_psi_e_terms, b.cpml_psi_e_terms, 0)
    np.testing.assert_array_equal(a.dft_vec_re, b.dft_vec_re)
    np.testing.assert_array_equal(a.dft_vec_im, b.dft_vec_im)
    np.testing.assert_array_equal(a.dft_weight_sum, b.dft_weight_sum)
    result = sim.run(backend="metal", performance=False)
    assert np.any(np.asarray(result.mode("mode_1").amps))


@pytest.mark.parametrize("seed", ["fields", "cpml"])
def test_fused_resume_with_nonzero_state_on_uneven_grid(monkeypatch, seed):
    sim = build_simulation((50, 59, 82), 37, monitors=0, pml=8, material="smooth")
    p = sim.compile(backend="metal")
    initial = runtime_inputs(p, None, monitor_steps=37)
    rng = np.random.default_rng(42)
    if seed == "fields":
        state = initial._replace(
            **{
                name: rng.standard_normal(v.shape, dtype=np.float32)
                for name, v in zip(initial._fields[:6], initial[:6], strict=True)
            }
        )
    else:
        state = initial._replace(
            cpml_psi_h_terms=tuple(
                rng.standard_normal(v.shape, dtype=np.float32)
                for v in initial.cpml_psi_h_terms
            )
        )
    monkeypatch.setenv("BEAMZ_METAL_SCHEDULE", "split")
    ref = sim.advance(backend="metal", state=state).state
    monkeypatch.setenv("BEAMZ_METAL_SCHEDULE", "fused")
    partial = sim.advance(backend="metal", state=state, num_steps=19).state
    actual = sim.advance(backend="metal", state=partial).state
    for a, b in zip(
        ref[:6] + ref.cpml_psi_h_terms + ref.cpml_psi_e_terms,
        actual[:6] + actual.cpml_psi_h_terms + actual.cpml_psi_e_terms,
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)


def test_active_metal_session_survives_pipeline_cache_clear():
    from beamz.simulation.metal.driver import compile_pipeline

    sim = build_simulation((37, 49, 71), 67, pml=8, monitor_type="mode")
    events = []

    def clear_after_first_chunk(event):
        if not events:
            compile_pipeline.cache_clear()
        events.append(event.step)

    state = sim.advance(
        backend="metal", progress_callback=clear_after_first_chunk, performance=False
    ).state
    assert events[0] < events[-1] == 67
    assert compile_pipeline.cache_info().currsize == 0
    np.testing.assert_array_equal(state.dft_weight_sum, np.full(6, 67))


def test_lossy_forward():
    sim = build_simulation((37, 49, 71), 32, pml=8, material="lossy", source="gaussian")
    compare(
        sim.advance(backend="jax").state[:6],
        sim.advance(backend="metal").state[:6],
        3e-5,
    )
    with pytest.raises(ValueError, match="lossless"):
        sim.differentiable(backend="metal")


def test_unmonitored_continuation_across_backends():
    sim = build_simulation((39, 49, 79), 33, monitors=0, pml=8)
    expected = sim.advance(backend="jax", performance=False).state
    partial = sim.advance(backend="jax", num_steps=9, performance=False).state
    end = sim.advance(backend="metal", state=partial, performance=False).state
    compare(expected[:6], end[:6])
    assert end.dft_vec_re.size == 0


def test_cpml_curl_cancels_equal_scaled_differences():
    # An exactly curl-free interior must stay curl-free, including on grids
    # where XLA used to contract only one of the two derivative scales.
    sim = build_simulation((159, 47, 95), 32, monitor_type="mode")
    p = sim.compile(backend="jax")
    initial = runtime_inputs(p, None, monitor_steps=1)

    def stripes(field, axis):
        pattern = (np.arange(field.shape[axis]) % 2).astype(np.float32) * np.float32(
            0.3
        )
        dims = [1, 1, 1]
        dims[axis] = -1
        return np.broadcast_to(pattern.reshape(dims), field.shape).copy()

    ex = stripes(initial.ex, 0)
    ez = stripes(initial.ez, 2)
    rng = np.random.default_rng(42)
    psi = tuple(
        rng.standard_normal(v.shape, dtype=np.float32) * 1e7
        for v in initial.cpml_psi_h_terms
    )
    initial = initial._replace(ex=ex, ez=ez, cpml_psi_h_terms=psi)

    # Compute the two Hy derivatives and both slabs independently in NumPy.
    for backend in ("jax", "metal"):
        out = sim.advance(
            backend=backend, state=initial, num_steps=1, performance=False
        ).state
        # The source patch is near 0.3 * nx. Sample downstream, away from CPML.
        assert not np.any(np.asarray(out.hy)[16:-16:2, :, 48:76:2])
        for i, field, axis in ((2, ex, 0), (3, ez, 2)):
            term = p.boundary.cpml.h_terms[i]
            raw = np.diff(field, axis=axis) * (
                np.float32(1) / np.float32(p.config.resolution)
            )
            lo, hi = term.slab.low, term.slab.high
            end = raw.shape[axis]
            edges = np.take(raw, np.r_[0:lo, end - hi : end], axis=axis)
            expected = np.asarray(term.a) * edges + np.asarray(term.b) * psi[i]
            compare([expected], [out.cpml_psi_h_terms[i]], 1e-7)


def test_pulsed_waveguide_cpml_after_source_decays():
    sim = build_simulation((159, 47, 95), 1024, monitor_type="mode")
    ref = sim.advance(backend="jax", performance=False).state
    actual = sim.advance(backend="metal", performance=False).state
    compare(ref[:6], actual[:6])
    compare(ref.cpml_psi_h_terms, actual.cpml_psi_h_terms, 1e-4)
    compare(ref.cpml_psi_e_terms, actual.cpml_psi_e_terms, 1e-4)
    compare((ref.dft_vec_re, ref.dft_vec_im), (actual.dft_vec_re, actual.dft_vec_im))


@pytest.mark.parametrize("direction", ["+", "-"])
@pytest.mark.parametrize("aperture_um", [1.8, 2.2])
def test_metal_guided_cpml_projection(direction, aperture_um):
    from tests.validation.analytical.test_guided_cpml_projection import (
        check_guided_cpml_projection,
    )

    check_guided_cpml_projection(direction, aperture_um, backend="metal")


def test_metal_inverse_design_gradient(monkeypatch):
    import jax

    from tests.topology_3d_case import make_3d_design, mode_power

    monkeypatch.setenv("BEAMZ_METAL_SCHEDULE", "fused")
    design = make_3d_design(run_time=75e-15, axis="y")
    rho = design.design_region.initial_parameters
    reference = design.make_objective_fn(mode_power)
    objective = design.updated_copy(backend="metal").make_objective_fn(mode_power)
    expected, ref_grad = jax.jit(jax.value_and_grad(reference))(rho)
    value, grad = jax.jit(jax.value_and_grad(objective))(rho)
    assert value > 0 and np.linalg.norm(grad) > 1e-7
    np.testing.assert_allclose(value, expected, rtol=3e-5)
    compare((ref_grad,), (grad,), 3e-4)
    direction = grad / np.linalg.norm(grad)
    h = 0.005
    up, down = (objective(rho + sign * h * direction) for sign in (1, -1))
    assert up > value > down
    np.testing.assert_allclose((up - down) / (2 * h), np.linalg.norm(grad), rtol=0.01)


@pytest.mark.parametrize("windowed", [False, True])
def test_reverse_wavefront_with_partial_checkpoint(monkeypatch, windowed):
    import jax
    import jax.numpy as jnp

    sim = build_simulation(
        (79, 47, 95), 37, pml=8, monitor_type="mode", monitor_offset_cells=2
    )
    if windowed:
        sim = sim.updated_copy(
            monitors=tuple(
                m.updated_copy(interval=2, window="hann", t_end=float(sim.time[-1]))
                for m in sim.monitors
            )
        )
    eps = sim._material_grid().permittivity

    def gradient(backend):
        solver = sim.differentiable(backend=backend, checkpoint_interval=17)

        def power(x):
            # Keep the JAX reference's intermediate FP32 cotangents in range.
            fields = solver.monitor_fields(solver(x), "mode_1") * 1e-8
            return jnp.sum(jnp.abs(fields) ** 2)

        return jax.jit(jax.grad(power))(eps)

    reference = gradient("jax")
    assert np.linalg.norm(reference) > 0
    for mode in ("dense", "split", "auto"):
        monkeypatch.setenv("BEAMZ_METAL_SCHEDULE", mode)
        compare((reference,), (gradient("metal"),), 3e-5)


@pytest.mark.parametrize("cold_start", [False, True])
def test_repeated_replay_matches_dense_tape_with_changing_seeds(
    monkeypatch, cold_start
):
    import jax
    import jax.numpy as jnp

    # Exercise both blocked and linear replay tapes against the direct tape.
    shape = (35, 47, 79) if cold_start else (35, 43, 73)
    sim = build_simulation(
        shape, 41, pml=6, monitor_type="mode", transverse_offset_cells=2
    )
    eps = jnp.asarray(sim._material_grid().permittivity)

    def gradients(schedule, interval):
        monkeypatch.setenv("BEAMZ_METAL_SCHEDULE", schedule)
        solver = sim.differentiable(backend="metal", checkpoint_interval=interval)
        initial = solver.initial_state
        if not cold_start:
            initial = initial._replace(ey=jnp.ones_like(initial.ey))

        def outputs(x):
            out = solver(x, state=initial)
            if cold_start:
                # Both source and monitor bounds apply. Rebuild the bounds
                # for each active monitor while reusing the same checkpoints.
                return jnp.stack(
                    [solver.monitor_fields(out, m).real.sum() for m in (0, 1)]
                )
            # A distant terminal field needs replay beyond monitor reach.
            return jnp.stack((out.dft_vec_re.sum(), out.ey[4, 5, 4]))

        _, pullback = jax.vjp(jax.jit(outputs), eps)
        first, second = jnp.eye(2, dtype=jnp.float32)
        return [np.asarray(pullback(v)[0]) for v in (first, second, first)]

    dense = gradients("dense", 0)
    replay = gradients("fused", 13)
    for expected, actual in zip(dense, replay, strict=True):
        assert np.linalg.norm(expected) > 0
        np.testing.assert_array_equal(expected, actual)


def test_reverse_far_from_source_preserves_initial_state_dependence(monkeypatch):
    import jax
    import jax.numpy as jnp

    monkeypatch.setenv("BEAMZ_METAL_SCHEDULE", "fused")
    sim = build_simulation((23, 27, 71), 9, pml=4, monitor_type="mode")
    site = (11, 13, 61)

    def gradients(backend):
        solver = sim.differentiable(backend=backend, checkpoint_interval=4)
        seed = solver.initial_state

        def field(eps, ey):
            return solver(eps, state=seed._replace(ey=ey)).ey[site]

        def monitor(ey):
            return solver(2.1, state=seed._replace(ey=ey)).dft_vec_re.sum()

        # A zero initial field can have a nonzero derivative. A nonzero
        # initial field can also drive material gradients before launch arrives.
        ey = jnp.zeros_like(seed.ey)
        return (
            jax.grad(field, 1)(2.1, ey),
            jax.grad(field)(2.1, ey.at[site].set(1)),
            jax.grad(monitor)(ey.at[site].set(1)),
        )

    reference = gradients("jax")
    assert all(np.linalg.norm(v) > 0 for v in reference)
    compare(reference, gradients("metal"), 3e-5)


@pytest.mark.parametrize("boundary,interval", [("all", 4), ("ports", 3), ("pec", 0)])
def test_metal_discrete_transpose(boundary, interval):
    import jax

    sim = build_simulation(
        (23, 27, 35),
        9,
        pml=4,
        monitor_type="mode",
        monitor_offset_cells=0,
        boundary=boundary,
    )
    rng = np.random.default_rng(42)

    def random_like(v):
        return rng.standard_normal(v.shape, dtype=np.float32)

    def evaluate(backend):
        solver = sim.differentiable(backend=backend, checkpoint_interval=interval)
        seed = solver.initial_state

        def step(fields, epsilon):
            state = seed._replace(**dict(zip(seed._fields[:8], fields, strict=True)))
            out = solver(epsilon, state=state)
            return out[:8] + (out.dft_vec_re, out.dft_vec_im)

        @jax.jit
        def vjp(fields, epsilon, cotangent):
            y, backward = jax.vjp(step, fields, epsilon)
            return y, backward(cotangent)

        return vjp

    seed = sim.differentiable(backend="jax").initial_state
    fields = jax.tree.map(random_like, seed[:8])
    eps = 2.3 + 0.1 * random_like(sim._material_grid().permittivity)
    cotangent = jax.tree.map(random_like, seed[:8] + (seed.dft_vec_re, seed.dft_vec_im))
    args = fields, eps, cotangent
    compare(
        jax.tree.leaves(evaluate("jax")(*args)),
        jax.tree.leaves(evaluate("metal")(*args)),
        3e-5,
    )


def test_metal_spectral_adjoint():
    import jax

    from tests.topology_3d_case import make_3d_design, mode_power

    design = make_3d_design(backend="frequency")
    params = design.design_region.initial_parameters
    metal = design.updated_copy(backend="metal")

    def gradient(d):
        return jax.value_and_grad(d.make_objective_fn(mode_power))(params)

    compare(gradient(design), gradient(metal), 5e-5)
    assert metal.execution_plan["tape_bytes"] == 0
    assert metal.gradient_diagnostics["adjoint_solves"] == 1
    short = make_3d_design(backend="frequency", run_time=40e-15).updated_copy(
        backend="metal"
    )
    with pytest.raises(ValueError, match="not decayed"):
        gradient(short)


def test_metal_recorders_windows_resume_and_termination():
    import beamz as bz
    from tests.hardware.test_cuda_native_effects import _assert_same, _scene

    sim = _scene(67)
    window = sim.monitors[-1].updated_copy(
        window="hann", interval=2, t_start=2.2e-15, t_end=4.0e-15
    )
    sim = sim.updated_copy(monitors=(*sim.monitors[:-1], window))
    half = sim.advance(backend="metal", num_steps=28, performance=False).state
    resumed = sim.advance(backend="metal", state=half, performance=False).results
    _assert_same(resumed, sim.advance(backend="jax", performance=False).results)
    policy = bz.AutoTermination(chunk_steps=49, max_wall_time=1e-12)
    stopped = sim.run(backend="metal", termination=policy, performance=False)
    assert stopped.termination.steps == 49
    _assert_same(
        stopped, sim.advance(backend="jax", num_steps=49, performance=False).results
    )


@pytest.mark.parametrize(
    "kind", ["periodic", "bloch", "dispersion", "tensor", "graded"]
)
def test_metal_extended_physics(kind):
    import jax
    import jax.numpy as jnp

    import beamz as bz
    from beamz.design.raster import RasterOptions

    options = dict(
        size=(0.5e-6,) * 3, resolution=25e-9, time=np.arange(12) * 1e-17, boundaries=[]
    )
    if kind == "graded":
        override = bz.MeshOverride(
            center=(0, 0, 0), size=(0.2e-6,) * 3, dl=(17e-9, 22e-9, 24e-9)
        )
        options = dict(
            size=options["size"],
            grid_spec=bz.GridSpec.auto(
                wavelength=500e-9, dl_max=30e-9, overrides=(override,)
            ),
            run_time=1e-15,
            boundaries=[],
        )
    elif kind in ("periodic", "bloch"):
        options["boundaries"] = [
            bz.Periodic() if kind == "periodic" else bz.Bloch(wavevector=(1e6, 0, 0))
        ]
    else:
        if kind == "dispersion":
            medium = bz.PoleResidue.lorentz(
                1.0,
                strength=2.0,
                resonance=6e15,
                damping=8e14,
                frequency_range=(4e14, 8e14),
            )
        else:
            medium = bz.Material(
                permittivity=np.array([[3.0, 0.1, 0], [0.1, 3.0, 0], [0, 0, 2.0]])
            )
            options["raster_options"] = RasterOptions(smoothing="farjadpour_full")
        options.pop("size")
        options["design"] = bz.Design(
            width=0.5e-6, height=0.5e-6, depth=0.5e-6, background=medium
        )
    sim = bz.Simulation(**options)
    initial = sim.initial_state()
    # Excite all curl components. A lone Ez seed leaves Hz at roundoff
    # level in uniform periodic media, making its relative error undefined.
    rng = np.random.default_rng(42)
    seed = initial._replace(
        **{
            name: jnp.asarray(rng.standard_normal(v.shape), dtype=v.dtype)
            for name, v in zip(initial._fields[:3], initial[:3], strict=True)
        }
    )

    def solve(backend):
        result = sim.advance(state=seed, backend=backend, performance=False)
        return jax.tree.leaves((result.state[:8], result.state.polarization))

    compare(solve("jax"), solve("metal"), 1e-5)
