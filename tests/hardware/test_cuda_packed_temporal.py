"""Direct Yee, history, recorder and monitor equivalence across packed sweeps."""

import numpy as np
import pytest

import beamz as bz
from beamz.design import MaterialGrid
from beamz.lattice import component_shape_3d
from beamz.simulation.backend import _load_extension, cuda_backend_status


@pytest.fixture(autouse=True)
def packed_component(monkeypatch):
    status = cuda_backend_status()
    if not status.available:
        pytest.skip(status.reason)
    extension = _load_extension()
    if not getattr(extension, "compiled_packed_temporal", False):
        pytest.skip("packed temporal CUDA build required")
    device = extension.device_info()
    if device["major"] < 8 or device["shared_memory_per_block_optin"] < 88 * 1024:
        pytest.skip("device does not support the packed temporal sweep")
    for key in ("PACKED", "MIRROR", "SPARSE", "MONITOR_CONE"):
        monkeypatch.setenv("BEAMZ_CUDA_" + key, "1")


def _scene(
    shape, width, *, offset=0, irregular=False, upper=False, defect=False, reverse=False
):
    nz, ny, nx = shape
    h, steps = 30e-9, 147
    wave = np.sin(np.arange(steps) * 0.23).astype(np.float32)
    y = ny // 2
    source = (nz // 2, y + offset, nx // 3)
    drive = 1.0
    if reverse:
        source = (nz // 2, slice(y - 1, y + 2 + ny % 2), nx // 3)
        drive = [-1.0, 0.0, 1.0] if ny % 2 == 0 else [-1.0, 0.25, -0.25, 1.0]
    eps = np.ones(shape, np.float32)
    eps[5:-8, y - 5 : y + 5 + ny % 2, 23:35] = 2.25
    if defect:
        eps[17, y + 7, 37] = 3.125
    sources = [
        bz.CustomSource("Ez", "e", source, drive, wave, component_shape_3d("Ez", shape))
    ]
    if irregular:
        for component, phase in (("Ex", "pre_e"), ("Hy", "h"), ("Ez", "e")):
            indices = (np.array([8, 21, 21, 44]), y + 3, 32)
            sources.append(
                bz.CustomSource(
                    component,
                    phase,
                    indices,
                    [0.2, 0.3, -0.07, 0.8],
                    wave,
                    component_shape_3d(component, shape),
                )
            )
        # Non-coincident additive profiles straddling a temporal tile seam.
        for x in (23, 24):
            sources.append(
                bz.CustomSource(
                    "Ey",
                    "e",
                    (slice(11, 25), slice(y - 4, y + 4), x),
                    np.full((14, 8), 0.004, np.float32),
                    wave,
                    component_shape_3d("Ey", shape),
                )
            )
    center = (int(2 * nx / 3) * h, (y + (9 if upper else -8)) * h, (nz // 2 + 0.5) * h)
    return bz.Simulation(
        material_grid=MaterialGrid(eps, np.float32(0), np.float32(1), h, shape),
        time=np.arange(steps) * 3e-17,
        setup_device="cpu",
        normalize_source=None,
        sources=sources,
        monitors=(
            bz.FieldRecorder(
                ("Ez", "Hy"), interval=3, name="record", center=center, size=(0, 0, 0)
            ),
            bz.FieldMonitor(
                center=center,
                size=(0, 6 * h, 8 * h),
                freqs=[2.5e14, 3.5e14],
                fields=("Ez", "Hy"),
                name="port",
            ),
        ),
        boundaries=[bz.PML(edges="all", thickness=width * h, formulation="cpml")],
    )


def _equal(left, right):
    for name in (
        "hx",
        "hy",
        "hz",
        "ex",
        "ey",
        "ez",
        "dft_vec_re",
        "dft_vec_im",
        "dft_weight_sum",
        "current_step",
    ):
        np.testing.assert_array_equal(
            getattr(left, name), getattr(right, name), err_msg=name
        )
    for name in (
        "cpml_psi_h_terms",
        "cpml_psi_e_terms",
        "recorded_fields",
        "recorded_steps",
    ):
        for a, b in zip(getattr(left, name), getattr(right, name), strict=True):
            np.testing.assert_array_equal(a, b, err_msg=name)
    assert np.any(left.dft_vec_re)
    assert any(np.any(a) for a in left.cpml_psi_e_terms)


@pytest.mark.parametrize(
    "shape,width,options,mirror",
    [
        ((96, 80, 104), 8, {}, True),
        ((87, 100, 156), 8, dict(offset=3, defect=True), False),
        ((91, 92, 152), 4, dict(offset=5), False),
        ((69, 82, 85), 16, dict(offset=4), False),
        ((81, 74, 91), 12, dict(offset=1), False),
        ((89, 84, 98), 16, dict(upper=True), True),
        ((88, 82, 91), 12, dict(upper=True, reverse=True), True),
        ((82, 85, 90), 8, dict(upper=True, reverse=True), True),
        ((75, 96, 88), 7, dict(defect=True), False),
        ((91, 77, 95), 13, dict(irregular=True), False),
    ],
)
def test_sweep_matches_reference_including_tail_and_monitors(
    monkeypatch, shape, width, options, mirror
):
    sim = _scene(shape, width, **options)
    try:
        # Multiple disjoint sources can round differently in the ordinary
        # and temporal source kernels. Require exact agreement with the
        # existing temporal source arithmetic in that case.
        with monkeypatch.context() as reference:
            reference.setenv("BEAMZ_CUDA_PACKED", "0")
            backend = "cuda_mstep" if options.get("irregular") else "cuda_streamed"
            expected = sim.advance(backend=backend, performance=False)
            assert not expected.results.cuda_plan["packed_temporal"]
        actual = sim.advance(backend="cuda_mstep", performance=False)
        plan = actual.results.cuda_plan
        assert plan["packed_temporal"] and plan["mirror_y"] is mirror
        assert not plan["monitor_cone"]
        assert plan["ordinary_tail_steps"] == 3
        _equal(actual.state, expected.state)
    finally:
        sim.clear_compiled_cache()


@pytest.mark.parametrize("upper,offset", [(True, 0), (False, 7)])
def test_monitor_cone_matches_full_run_and_does_not_leak_into_advance(
    monkeypatch, upper, offset
):
    sim = _scene((90, 96, 123), 12, upper=upper, offset=offset)
    try:
        with monkeypatch.context() as reference:
            reference.setenv("BEAMZ_CUDA_SPARSE", "0")
            reference.setenv("BEAMZ_CUDA_MIRROR", "0")
            expected = sim.advance(backend="cuda_mstep", performance=False)

        calls = []
        result = sim.run(
            backend="cuda_mstep", performance=False, progress_callback=calls.append
        )
        assert result.cuda_plan["monitor_cone"] and len(calls) > 1
        assert result.cuda_plan["mirror_y"] is (offset == 0)
        for component in ("Ez", "Hy"):
            np.testing.assert_array_equal(
                result.monitor("record").fields[component],
                expected.results.monitor("record").fields[component],
            )
            np.testing.assert_array_equal(
                result.monitor("port").dft_fields[component],
                expected.results.monitor("port").dft_fields[component],
            )
        actual = sim.advance(backend="cuda_mstep", performance=False)
        assert not actual.results.cuda_plan["monitor_cone"]
        _equal(actual.state, expected.state)
    finally:
        sim.clear_compiled_cache()


def test_tight_budget_falls_back_and_releases_the_packed_allocation(monkeypatch):
    from beamz.simulation.cuda.engine._runtime import _SESSIONS

    sim = _scene((88, 96, 120), 12, offset=3)
    monkeypatch.setenv("BEAMZ_CUDA_MEMORY_POLICY", "auto")
    monkeypatch.setenv("BEAMZ_CUDA_MEMORY_BUDGET_BYTES", "0")
    try:
        reference = sim.advance(backend="cuda_streamed", performance=False)
        ordinary = reference.results.cuda_plan
        budget = ordinary["payload_bytes"] + ordinary["reserve_bytes"]
        fast = sim.advance(backend="cuda", performance=False)
        session = _SESSIONS[sim]
        assert session.plan.packed_temporal
        assert session.plan.payload_bytes > ordinary["payload_bytes"]
        assert session.native.metadata()["resident_bytes"] == session.plan.payload_bytes
        _equal(fast.state, reference.state)

        # A forced sweep may bypass cost heuristics but never the byte budget.
        monkeypatch.setenv("BEAMZ_CUDA_MEMORY_BUDGET_BYTES", str(budget))
        limited = sim.advance(backend="cuda", performance=False)
        assert session.native.metadata()["closed"]
        owner = _SESSIONS[sim]
        assert owner.plan.schedule == "ordinary"
        assert not owner.plan.packed_temporal
        assert owner.plan.payload_bytes + owner.plan.reserve_bytes <= budget
        assert owner.native.metadata()["resident_bytes"] == owner.plan.payload_bytes
        _equal(limited.state, reference.state)
    finally:
        sim.clear_compiled_cache()


@pytest.mark.parametrize("axis", [1, 2])
def test_drive_on_staggered_endpoint_keeps_boundary_state(monkeypatch, axis):
    shape = (76, 80, 104)
    base = _scene(shape, 8)
    index = [n // 2 for n in shape]
    index[axis] = shape[axis]
    wave = np.sin(np.arange(base.num_steps) * 0.19).astype(np.float32)
    endpoint = bz.CustomSource(
        "Ez", "e", tuple(index), 0.5, wave, component_shape_3d("Ez", shape)
    )
    sim = base.updated_copy(sources=[*base.sources, endpoint])
    try:
        with monkeypatch.context() as reference:
            reference.setenv("BEAMZ_CUDA_PACKED", "0")
            expected = sim.advance(backend="cuda_mstep", performance=False)
        actual = sim.advance(backend="cuda_mstep", performance=False)
        assert actual.results.cuda_plan["packed_temporal"]
        assert np.any(np.take(np.asarray(actual.state.ez), -1, axis=axis))
        _equal(actual.state, expected.state)
    finally:
        sim.clear_compiled_cache()


@pytest.mark.parametrize(
    "shape,width",
    [
        ((72, 80, 88), 12),
        ((53, 62, 57), 5),
        ((97, 90, 83), 17),
        ((90, 104, 120), 8),
    ],
)
def test_restore_disables_reductions_and_reset_reenables_them(
    monkeypatch, shape, width
):
    sim = _scene(shape, width)
    try:
        original = sim.advance(backend="cuda_mstep", num_steps=52, performance=False)
        assert original.results.cuda_plan["mirror_y"]
        rng = np.random.default_rng(42)
        state = original.state

        def noise(value):
            return rng.normal(0.0, 1e-5, size=value.shape).astype(np.float32)

        state = state._replace(
            **{
                name: noise(getattr(state, name))
                for name in ("hx", "hy", "hz", "ex", "ey", "ez")
            },
            cpml_psi_h_terms=tuple(map(noise, state.cpml_psi_h_terms)),
            cpml_psi_e_terms=tuple(map(noise, state.cpml_psi_e_terms)),
        )
        restored = sim.advance(backend="cuda_mstep", state=state, performance=False)
        assert not restored.results.cuda_plan["mirror_y"]
        assert not restored.results.cuda_plan["skip_empty"]
        repeated = sim.advance(backend="cuda_mstep", num_steps=52, performance=False)
        assert (
            repeated.results.cuda_plan["mirror_y"]
            and repeated.results.cuda_plan["skip_empty"]
        )
        _equal(original.state, repeated.state)
        expected = sim.advance(backend="cuda_streamed", state=state, performance=False)
        _equal(expected.state, restored.state)
        monkeypatch.setenv("BEAMZ_CUDA_MIRROR", "0")
        monkeypatch.setenv("BEAMZ_CUDA_SPARSE", "0")
        full = sim.advance(backend="cuda_mstep", num_steps=52, performance=False)
        assert (
            not full.results.cuda_plan["mirror_y"]
            and not full.results.cuda_plan["skip_empty"]
        )
        _equal(original.state, full.state)
    finally:
        sim.clear_compiled_cache()


@pytest.mark.parametrize("compatible", [True, False])
def test_reflection_requires_joint_parity_across_all_source_phases(
    monkeypatch, compatible
):
    shape = (87, 96, 128)
    base = _scene(shape, 15, upper=True)
    wave = np.cos(np.arange(base.num_steps) * 0.17).astype(np.float32)
    z, y, x = (n // 2 for n in shape)

    def drive(name, phase, row, value):
        return bz.CustomSource(
            name, phase, (z, row, x), value, wave, component_shape_3d(name, shape)
        )

    # Ex, Ez and Hy live on the mirror plane. The Ey samples on either
    # side need opposite signs to share the parity of all other sources.
    sim = base.updated_copy(
        sources=[
            drive("Ex", "pre_e", y, 0.01),
            drive("Hy", "h", y, 0.0001),
            drive("Ez", "e", y, 0.25),
            drive("Ez", "e", y, 0.5),
            drive("Ey", "e", slice(y - 1, y + 1), [-0.3 if compatible else 0.3, 0.3]),
        ]
    )
    try:
        with monkeypatch.context() as reference:
            reference.setenv("BEAMZ_CUDA_PACKED", "0")
            expected = sim.advance(backend="cuda_mstep", performance=False)
        actual = sim.advance(backend="cuda_mstep", performance=False)
        assert actual.results.cuda_plan["packed_temporal"]
        assert actual.results.cuda_plan["mirror_y"] is compatible
        _equal(actual.state, expected.state)
    finally:
        sim.clear_compiled_cache()


@pytest.mark.parametrize("with_sources", [False, True])
def test_record_only_run_does_not_change_checkpoint_or_repeated_run(
    monkeypatch, with_sources
):
    base = _scene((79, 87, 136), 11, upper=True, reverse=True)
    sim = base.updated_copy(
        monitors=base.monitors[:1], sources=base.sources if with_sources else ()
    )
    try:
        with monkeypatch.context() as reference:
            reference.setenv("BEAMZ_CUDA_SPARSE", "0")
            reference.setenv("BEAMZ_CUDA_MIRROR", "0")
            expected = sim.advance(backend="cuda_mstep", performance=False)
        for _ in range(2):
            result = sim.run(backend="cuda_mstep", performance=False)
            assert result.cuda_plan["skip_empty"]
            for name in ("Ez", "Hy"):
                samples = result.monitor("record").fields[name]
                np.testing.assert_array_equal(
                    samples, expected.results.monitor("record").fields[name]
                )
                if name == "Ez":
                    assert bool(np.any(samples)) == with_sources
        checkpoint = sim.advance(backend="cuda_mstep", performance=False)
        assert not checkpoint.results.cuda_plan["monitor_cone"]
        for name in ("hx", "hy", "hz", "ex", "ey", "ez"):
            np.testing.assert_array_equal(
                getattr(checkpoint.state, name), getattr(expected.state, name)
            )
    finally:
        sim.clear_compiled_cache()
