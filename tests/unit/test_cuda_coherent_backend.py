"""The production CUDA controller has one deterministic, observable plan."""

import runpy
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from beamz.lattice import CURL_TERMS
from beamz.simulation.cuda.engine._contracts import _CPML, _YEE
from beamz.simulation.cuda.engine._plan import _choose

_physics = runpy.run_path("cuda/compiler/physics.py")
_cell, _terms = _physics["_cell"], _physics["_terms"]


def packet(n=384):
    fields = [SimpleNamespace(nbytes=4 * n**3, shape=(n, n, n)) for _ in range(6)]
    inputs = fields + [np.empty((0,), np.float32) for _ in range(128)]
    inputs[6:12] = [np.asarray(1, np.float32) for _ in range(6)]
    inputs[40:43] = [np.empty((1, 0), np.int32) for _ in range(3)]
    return tuple(inputs)


def module(extra=1 << 30):
    return SimpleNamespace(
        compiled_program_sha256="physics",
        compiled_general_ordinary=True,
        moving_resource_plan=lambda inputs, **kw: {
            "extra_gpu_bytes": extra,
            "policy_tile_counts": [
                int(np.prod(inputs[0].shape)) // 3255,
                0,
                0,
                0,
                0,
                0,
            ],
            "max_frontier": 512,
            "macro_levels": 256,
            "tile_count": int(np.prod(inputs[0].shape)) // 3255,
        },
    )


@pytest.mark.parametrize(
    "interval,volume,expected",
    [(4, True, 0), (17, True, 64), (64, True, 64), (65, True, 0), (17, False, 0)],
)
def test_full_volume_rolling_requires_measured_cadence_and_fitting_storage(
    interval, volume, expected
):
    gpu = module()
    gpu.compiled_rolling_volume_windows = gpu.compiled_rolling_tiles = True
    resource = gpu.moving_resource_plan
    gpu.moving_resource_plan = lambda inputs, **kw: dict(
        resource(inputs, **kw),
        macro_slab_count=8,
        rolling_band_bytes={64: 128, 32: 64},
    )
    indices = np.empty((0 if volume else 1, 1), np.int32)
    recorder = (
        5,
        interval,
        1.0,
        indices,
        np.empty_like(indices, np.float32),
        np.empty((2, 1)),
    )
    inputs = packet(512)
    options = dict(
        steps=128,
        requested="temporal",
        attributes={"boundary_code": 12 << 8},
        recorders=(recorder,),
    )
    plan = _choose(inputs, gpu, device(), **options)
    assert plan.rolling_band == expected
    if expected:
        smaller = _choose(
            inputs,
            gpu,
            device(),
            budget=plan.payload_bytes + plan.reserve_bytes - 1,
            **options,
        )
        assert smaller.rolling_band == 32
        assert plan.estimated_first_solve_s < smaller.estimated_first_solve_s
        gpu.compiled_rolling_volume_windows = False
        assert _choose(inputs, gpu, device(), **options).rolling_band == 0


def device(name="NVIDIA GeForce RTX 3090"):
    return dict(name=name, major=8, minor=6, total_memory_bytes=24 << 30)


def test_direct_recording_charges_only_the_field_bank_and_keeps_staged_fallback():
    gpu = module()
    gpu.compiled_rolling_volume_windows = gpu.compiled_rolling_tiles = True
    base_resource, seen = gpu.moving_resource_plan, []

    def resource(inputs, **options):
        seen.append(options)
        return dict(
            base_resource(inputs, **options),
            macro_slab_count=8,
            rolling_band_bytes={64: 256 << 20, 32: 128 << 20},
        )

    gpu.moving_resource_plan = resource
    fields = packet(512)
    staging = fields[5].nbytes
    empty = np.empty((0, 0), np.int32)
    rec = (5, 17, -1.0, empty, empty, np.empty((2, 1), np.float32))
    options = dict(
        steps=128,
        attributes={"boundary_code": 12 << 8},
        extra_payload_bytes=staging,
        recorder_staging_bytes=staging,
    )
    direct = _choose(fields, gpu, device(), recorders=(rec,), **options)
    assert direct.direct_volume_recording and "recorders" not in seen[-1]
    staged = _choose(
        fields, gpu, device(), recorders=(rec[:1] + (23,) + rec[2:],), **options
    )
    assert not staged.direct_volume_recording and "recorders" in seen[-1]
    assert staged.payload_bytes - direct.payload_bytes == staging
    pair = dict(
        options, recorder_staging_bytes=2 * staging, extra_payload_bytes=2 * staging
    )
    slow = (2, 64, *rec[2:])
    common = _choose(fields, gpu, device(), recorders=((5, 32, *rec[2:]), slow), **pair)
    assert (
        common.direct_volume_recording and common.payload_bytes == direct.payload_bytes
    )
    separate = _choose(fields, gpu, device(), recorders=(rec, slow), **pair)
    assert not separate.direct_volume_recording
    budget = direct.payload_bytes + direct.reserve_bytes
    assert _choose(
        fields, gpu, device(), budget=budget, recorders=(rec,), **options
    ) == replace(direct, memory_budget_bytes=budget)
    with pytest.raises(MemoryError):
        _choose(
            fields,
            gpu,
            device(),
            budget=budget,
            requested="ordinary",
            recorders=(rec,),
            **options,
        )


def test_boundary_gathers_price_one_interpolated_frame_and_keep_staged_fallback():
    from beamz.simulation.cuda.engine._plan import _boundary_recorder_bytes

    gpu = SimpleNamespace(compiled_boundary_acquisition=True)
    idx = np.zeros((12, 4), np.int32)
    weights = np.ones_like(idx, dtype=np.float32)
    history = np.empty((5, len(idx)), np.float32)
    record = (5, 32, -1, idx, weights, history)
    shape = (512, 384, 512)
    assert _boundary_recorder_bytes((record, record), shape, gpu) == 2 * (
        idx.nbytes + weights.nbytes + history[0].nbytes
    )
    for cadence in (16, 33, 65):
        assert (
            _boundary_recorder_bytes(((5, cadence, *record[2:]),), shape, gpu) is None
        )
    assert _boundary_recorder_bytes((record,), shape, SimpleNamespace()) is None
    assert (
        _boundary_recorder_bytes(
            (record, (5, 64, 1, idx[:0], weights[:0], history)), shape, gpu
        )
        is None
    )
    assert (
        _boundary_recorder_bytes((record[:-1] + (history[:, ::-1],),), shape, gpu)
        is None
    )


def test_boundary_gather_keeps_ordinary_when_no_band_fits_its_actual_payload():
    gpu = module()
    gpu.compiled_rolling_tiles = gpu.compiled_rolling_volume_windows = True
    gpu.compiled_boundary_acquisition = True
    resource = gpu.moving_resource_plan
    gpu.moving_resource_plan = lambda inputs, **options: dict(
        resource(inputs, **options),
        macro_slab_count=8,
        policy_tile_counts=[10**7] * 6,
        rolling_band_bytes={32: 1 << 20, 64: 2 << 20},
    )
    indices = np.zeros((16, 4), np.int32)
    record = (
        5,
        32,
        1,
        indices,
        indices.astype(np.float32),
        np.empty((4, 16), np.float32),
    )
    plan = _choose(
        packet(512),
        gpu,
        device(),
        steps=128,
        recorders=(record,),
        extra_payload_bytes=4096,
        recorder_staging_bytes=4096,
        attributes={"boundary_code": 12 << 8},
    )
    assert plan.schedule == "ordinary" and plan.boundary_gather_bytes == 0


def test_single_frozen_plan_depends_on_workload_not_prior_runs():
    p = _choose(packet(), module(), device(), steps=4096)
    assert (p.schedule, p.depth, p.raw_slots) == ("temporal", 16, 4)
    with pytest.raises(FrozenInstanceError):
        p.depth = 4
    assert _choose(packet(), module(), device(), steps=4096) == p
    assert _choose(packet(136), module(), device(), steps=4096).schedule == "ordinary"
    assert _choose(packet(), module(), device(), steps=16).schedule == "ordinary"
    assert (
        _choose(packet(), module(), device("NVIDIA H100"), steps=4096).schedule
        == "ordinary"
    )


@pytest.mark.parametrize(
    ("size", "steps", "expected"),
    [
        (128, 49, 16),
        (128, 80, 8),
        (128, 96, 12),
        (128, 113, 8),
        (128, 119, 8),
        (128, 120, 16),
        (128, 128, 12),
        (128, 129, 16),
        (128, 145, 16),
        (256, 113, 8),
        (256, 128, 16),
        (384, 113, 16),
    ],
)
def test_short_temporal_run_pairs_macros_without_growing_storage(size, steps, expected):
    gpu = module()
    gpu.compiled_depths = (8, 12, 16)
    gpu.compiled_rolling_tiles = True
    price = gpu.moving_resource_plan
    short_bytes = 16 << 20

    def resource(inputs, *, depth, macro_slab_count, **options):
        return dict(
            price(inputs),
            extra_gpu_bytes=short_bytes if depth < 16 else 32 << 20,
            macro_slab_count=macro_slab_count,
            macro_level_stride=depth + 1,
        )

    gpu.moving_resource_plan = resource
    fields = packet(size)
    plan = _choose(fields, gpu, device(), steps=steps, requested="temporal")
    assert plan.schedule == "temporal" and plan.depth == expected
    assert plan.macro_level_stride == expected + 1
    if expected < 16:
        assert plan.macro_slab_count == steps // expected
        assert plan.macro_slab_count % 2 == 0
        gpu.compiled_depths = (16,)
        fallback = _choose(fields, gpu, device(), steps=steps, requested="temporal")
        assert fallback.depth == 16
        gpu.compiled_depths = (8, 12, 16)
    short_bytes = 48 << 20
    original = _choose(fields, gpu, device(), steps=steps, requested="temporal")
    assert original.depth == 16
    assert plan.payload_bytes + plan.reserve_bytes <= (
        original.payload_bytes + original.reserve_bytes
    )


def test_short_slab_probe_cannot_displace_a_valid_plan_on_allocation_failure():
    gpu = module()
    gpu.compiled_depths = (8, 16)
    gpu.compiled_rolling_tiles = True
    price = gpu.moving_resource_plan

    def resource(inputs, *, depth, macro_slab_count, **options):
        if depth == 8:
            raise MemoryError
        return dict(price(inputs), macro_slab_count=macro_slab_count)

    gpu.moving_resource_plan = resource
    plan = _choose(packet(128), gpu, device(), steps=113, requested="temporal")
    assert (plan.depth, plan.macro_slab_count) == (16, 6)


def test_budget_rejects_temporal_before_allocating_and_never_replaces_explicit_request():
    inputs = packet()
    ordinary = _choose(inputs, module(), device(), steps=4096, requested="ordinary")
    budget = ordinary.payload_bytes + ordinary.reserve_bytes
    assert (
        _choose(inputs, module(), device(), steps=4096, budget=budget).schedule
        == "ordinary"
    )
    with pytest.raises(MemoryError):
        _choose(
            inputs, module(), device(), steps=4096, budget=budget, requested="temporal"
        )
    with pytest.raises(MemoryError):
        _choose(inputs, module(), device(), steps=4096, budget=budget - 1)
    inputs = list(inputs)
    inputs[86] = np.ones(1, np.float32)
    assert _choose(tuple(inputs), module(), device(), steps=4096).schedule == "ordinary"
    with pytest.raises(ValueError, match="pre-electric"):
        _choose(tuple(inputs), module(), device(), steps=4096, requested="temporal")


def test_temporal_planner_accounts_for_recorders_and_scatter_in_a_yee_packet():
    inputs = list(packet()[: _YEE.input_count])
    for axis in "xyz":
        inputs[_YEE.inputs[f"e_source_{axis}"]] = np.empty((1, 0), np.int32)
    inputs[_YEE.inputs["source_pre_e_x_coefficients"]] = np.ones(1, np.float32)
    flags = module()
    flags.compiled_temporal_boundary_widths = flags.compiled_temporal_sources = True
    original = flags.moving_resource_plan
    recorder = (("recorder",),)
    scatter = (("scatter",),)
    received = []

    def estimate(args, **kwargs):
        received.append(kwargs)
        return original(args, **kwargs)

    flags.moving_resource_plan = estimate
    plan = _choose(
        tuple(inputs),
        flags,
        device(),
        steps=4096,
        requested="temporal",
        recorders=recorder,
        scatters=scatter,
        extra_payload_bytes=256,
    )
    assert plan.schedule == "temporal"
    assert received == [
        dict(depth=16, raw_slots=4, recorders=recorder, scatters=scatter)
    ]
    plain = _choose(tuple(inputs), flags, device(), steps=4096, requested="temporal")
    assert plan.payload_bytes == plain.payload_bytes + 256


def test_maintained_physics_cannot_drift_between_build_and_source_mirror():
    assert _physics["_CURL"] == CURL_TERMS
    assert Path("cuda/src/physics/cell.cuh").read_text() == _cell()
    assert Path("cuda/src/physics/curl_terms.inc").read_text() == _terms()


def test_tensor_temporal_planner_admits_the_wider_dependence_stencil():
    plugin = module()
    plugin.compiled_temporal_diagonal_materials = True
    requested = []
    estimate = plugin.moving_resource_plan

    def record(inputs, **kwargs):
        requested.append(kwargs)
        return estimate(inputs, **kwargs)

    plugin.moving_resource_plan = record
    plan = _choose(
        packet(), plugin, device(), steps=65, requested="temporal", tensor=True
    )
    assert plan.depth == 4
    assert requested == [{"depth": 4, "raw_slots": 4, "tensor": True}]
    automatic = _choose(packet(), plugin, device(), steps=16384, tensor=True)
    assert automatic.schedule == "ordinary"
    assert requested == [{"depth": 4, "raw_slots": 4, "tensor": True}]


def test_cuda_source_layout_and_runtime_are_self_contained():
    for root in (Path("beamz/simulation/cuda"), Path("cuda/src")):
        for directory in [
            root,
            *[
                p
                for p in root.rglob("*")
                if p.is_dir() and "__pycache__" not in p.parts
            ],
        ]:
            items = [
                p
                for p in directory.iterdir()
                if p.name != "__init__.py"
                and not p.name.startswith(".")
                and p.name != "__pycache__"
                and (
                    p.is_dir()
                    or p.suffix in (".py", ".cu", ".cc", ".h", ".cuh", ".inc")
                )
            ]
            assert len(items) <= 6, (directory, items)
    for source in Path("beamz/simulation/cuda/engine").glob("*.py"):
        assert (
            "from scripts" not in source.read_text()
            and "import scripts" not in source.read_text()
        )


def test_explicit_cuda_unavailability_does_not_silently_become_jax(monkeypatch):
    from beamz.simulation import backend
    from beamz.simulation.cuda.engine._runtime import _dispatch

    def unavailable():
        raise RuntimeError("no CUDA device")

    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.setattr(
        backend,
        "_load_extension",
        lambda: SimpleNamespace(
            coherent_backend_version=1,
            __abi_version__=backend.CUDA_ABI_VERSION,
            device_info=unavailable,
        ),
    )
    simulation = SimpleNamespace(is_3d=True)
    with pytest.raises(backend.CudaBackendUnavailable, match="no CUDA device"):
        _dispatch(simulation, backend="cuda")
    result, plan = _dispatch(simulation, backend="auto")
    assert result is None and plan.binding == "jax"


def test_auto_checks_physics_before_enforcing_cuda_options(monkeypatch):
    import beamz as bz
    from beamz.simulation import backend

    extension = SimpleNamespace(
        coherent_backend_version=1, __abi_version__=backend.CUDA_ABI_VERSION
    )
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.setenv("BEAMZ_CUDA_MEMORY_POLICY", "invalid")
    monkeypatch.setattr(backend, "_load_extension", lambda: extension)
    monkeypatch.setattr(backend, "resolve_backend", lambda _: "cuda_streamed")
    sim = bz.Simulation(
        domain=(0.4e-6,) * 3,
        resolution=0.1e-6,
        time=np.arange(3) * 1e-17,
        boundaries=[bz.PEC()],
        setup_device="cpu",
    )
    for requested in ("auto", "cuda"):
        with pytest.raises(ValueError, match="BEAMZ_CUDA_MEMORY_POLICY"):
            sim.run(backend=requested, performance=False)

    periodic = sim.updated_copy(boundaries=[bz.Periodic(axes=("x", "y", "z"))])
    assert periodic.run(backend="auto", performance=False).cuda_plan["binding"] == "jax"


def test_explicit_legacy_default_tile_keeps_the_interop_binding(monkeypatch):
    from beamz.simulation import backend
    from beamz.simulation.cuda.engine._runtime import _dispatch

    class Simulation:
        is_3d = True

    monkeypatch.setenv("BEAMZ_CUDA_CPML_SHELL_TILE", "64x4")
    monkeypatch.setattr(
        backend,
        "_load_extension",
        lambda: SimpleNamespace(
            coherent_backend_version=1, __abi_version__=backend.CUDA_ABI_VERSION
        ),
    )
    result, plan = _dispatch(Simulation(), backend="cuda_streamed")
    assert result is None and plan.binding == "ffi"
    assert plan.reason == "explicit legacy CUDA options"


def test_moved_module_imports_preserve_existing_object_identity():
    import importlib

    for old, new in {
        "capabilities": "runtime.capabilities",
        "sharding": "runtime.sharding",
        "tensor": "storage.tensor",
        "material_blocks": "storage.material_blocks",
        "schedule": "mstep.schedule",
        "mstep_config": "mstep.mstep_config",
        "tuning": "mstep.tuning",
    }.items():
        assert importlib.import_module(
            "beamz.simulation.cuda." + old
        ) is importlib.import_module("beamz.simulation.cuda." + new)


@pytest.mark.parametrize("steps,expected", [(32, "ordinary"), (20981, "temporal")])
def test_horizon_amortizes_temporal_work_on_a_rectangular_grid(steps, expected):
    inputs = list(packet(96))
    for i in range(6):
        inputs[i] = SimpleNamespace(nbytes=4 * 96 * 385 * 344, shape=(96, 385, 344))
    native = SimpleNamespace(
        compiled_program_sha256="physics",
        moving_resource_plan=lambda *a, **k: dict(
            extra_gpu_bytes=856808580,
            policy_tile_counts=[719, 3426, 801, 32, 32, 498],
            max_frontier=612,
            macro_levels=189,
            tile_count=5508,
        ),
    )
    plan = _choose(tuple(inputs), native, device(), steps=steps)
    assert plan.schedule == expected
    if expected == "temporal":
        assert plan.estimated_first_solve_s < plan.estimated_ordinary_s


@pytest.mark.parametrize(
    "shape, tiles, ranks, keys, short, long",
    [
        (
            (108, 344, 867),
            [4608, 8023, 0, 27, 45, 347],
            70,
            205806,
            (64, 124, 725),
            (512, 340, 725),
        ),
        (
            (128, 256, 256),
            [652, 2279, 336, 20, 0, 304],
            47,
            340144,
            (192, 179, 303),
            (512, 227, 303),
        ),
        (
            (96, 385, 344),
            [1220, 3554, 352, 12, 0, 370],
            54,
            366919,
            (128, 152, 395),
            (256, 264, 395),
        ),
        (
            (192, 384, 384),
            [4134, 4922, 924, 24, 0, 526],
            68,
            850416,
            (64, 149, 390),
            (192, 266, 599),
        ),
    ],
)
def test_rtx3090_measured_startup_crossover(shape, tiles, ranks, keys, short, long):
    inputs = list(packet())
    for field in range(6):
        inputs[field] = SimpleNamespace(shape=shape, nbytes=4 * np.prod(shape))
    native = module()

    def schedule(steps, levels, frontier):
        native.moving_resource_plan = lambda *args, **kwargs: dict(
            extra_gpu_bytes=600 << 20,
            policy_tile_counts=tiles,
            tile_count=sum(tiles),
            rank_count=ranks,
            macro_levels=levels,
            max_frontier=frontier,
            observation_keys=keys,
        )
        return _choose(tuple(inputs), native, device(), steps=steps).schedule

    assert schedule(*short) == "ordinary"
    assert schedule(*long) == "temporal"


@pytest.mark.parametrize("slots", [3, 2])
def test_memory_budget_admits_lower_overlap_without_changing_explicit_physics(slots):
    native = module()

    def resources(inputs, **kw):
        return {
            **module().moving_resource_plan(inputs, **kw),
            "extra_gpu_bytes": kw["raw_slots"] * (1 << 28),
        }

    native.moving_resource_plan = resources
    base = _choose(packet(), native, device(), steps=4096, requested="ordinary")
    plan = _choose(
        packet(),
        native,
        device(),
        steps=4096,
        budget=base.payload_bytes + base.reserve_bytes + slots * (1 << 28),
    )
    assert (plan.schedule, plan.raw_slots) == ("temporal", slots)


@pytest.mark.parametrize(
    "depths,expected",
    [((4, 8, 12, 16, 32), 12), ((8, 16), 8), ((4, 16), 4), ((16,), 0)],
)
def test_automatic_schedule_uses_the_longest_supported_block_that_fits(
    depths, expected
):
    native = module()
    native.compiled_depths = depths
    estimate = native.moving_resource_plan
    tried = []

    def resources(inputs, *, depth, raw_slots):
        tried.append((depth, raw_slots))
        return {
            **estimate(inputs),
            "extra_gpu_bytes": 2**depth + raw_slots,
            "observation_slots": 1,
        }

    native.moving_resource_plan = resources
    base = _choose(packet(), native, device(), steps=4096, requested="ordinary")
    plan = _choose(
        packet(),
        native,
        device(),
        steps=4096,
        budget=base.payload_bytes + base.reserve_bytes + 2**12 + 3,
    )
    assert tried[:3] == [(16, 4), (16, 3), (16, 2)]
    if expected:
        assert (plan.schedule, plan.depth, plan.observation_slots) == (
            "temporal",
            expected,
            1,
        )
        assert plan.raw_slots == (3 if expected == 12 else 4)
    else:
        assert plan.schedule == "ordinary"
        assert len(tried) == 3


def test_native_overlap_search_receives_the_remaining_device_budget_once():
    inputs, native = packet(), module()
    ordinary = _choose(inputs, native, device(), steps=4096, requested="ordinary")
    native.compiled_budgeted_overlap = True
    estimate = native.moving_resource_plan
    calls = []

    def bounded(values, **options):
        calls.append(options)
        return {
            **estimate(values),
            "extra_gpu_bytes": 1024,
            "raw_slots": 2,
            "observation_slots": 1,
        }

    native.moving_resource_plan = bounded
    plan = _choose(
        inputs,
        native,
        device(),
        steps=4096,
        budget=ordinary.payload_bytes + ordinary.reserve_bytes + 1024,
    )
    assert calls == [dict(depth=16, raw_slots=4, budget=1024, minimum_overlap=2)]
    assert (plan.depth, plan.raw_slots, plan.observation_slots) == (16, 2, 1)


@pytest.mark.parametrize(
    "requested,policy,enabled",
    [("auto", "auto", True), ("auto", "speed", False), ("temporal", "auto", False)],
)
def test_only_the_automatic_balanced_plan_can_trade_wave_spacing_for_observation_memory(
    requested, policy, enabled
):
    native = module()
    native.compiled_observation_spacing = True
    estimate = native.moving_resource_plan
    calls = []

    def resources(inputs, **options):
        calls.append(options)
        return {**estimate(inputs), "macro_level_stride": 13, "macro_slab_count": 16}

    native.moving_resource_plan = resources
    plan = _choose(
        packet(),
        native,
        {**device(), "multiprocessors": 82},
        steps=4096,
        requested=requested,
        memory_policy=policy,
    )
    assert plan.schedule == "temporal"
    assert plan.scheduling_sms == (82 if enabled else 0)
    assert calls[0].get("scheduling_sms", 0) == plan.scheduling_sms
    assert plan.macro_level_stride == 13


def test_driver_graph_reserve_can_reduce_overlap_before_field_allocation():
    inputs, native = packet(), module()
    native.compiled_budgeted_overlap = True
    ordinary = _choose(inputs, native, device(), steps=4096, requested="ordinary")
    estimate = native.moving_resource_plan
    calls = []

    def resources(values, *, raw_slots, **kwargs):
        calls.append(raw_slots)
        return {
            **estimate(values),
            "raw_slots": raw_slots,
            "extra_gpu_bytes": raw_slots * (128 << 20),
            "macro_levels": 1536,
        }

    native.moving_resource_plan = resources
    budget = ordinary.payload_bytes + (1110 << 20)
    result = _choose(inputs, native, device(), steps=4096, budget=budget)
    assert calls == [4, 3]
    assert result.raw_slots == 3
    assert result.reserve_bytes == 704 << 20
    assert result.payload_bytes + result.reserve_bytes <= budget


def test_explicit_temporal_can_shorten_depth_to_fit_memory_budget():
    native = module()
    native.compiled_depths = (4, 16)
    estimate = native.moving_resource_plan

    def resources(inputs, **options):
        return {
            **estimate(inputs, **options),
            "extra_gpu_bytes": 512 if options["depth"] == 16 else 256,
        }

    native.moving_resource_plan = resources
    base = _choose(packet(), native, device(), steps=4096, requested="ordinary")
    plan = _choose(
        packet(),
        native,
        device(),
        steps=4096,
        requested="temporal",
        budget=base.payload_bytes + base.reserve_bytes + 256,
    )
    assert (plan.schedule, plan.depth, plan.raw_slots) == ("temporal", 4, 4)


@pytest.mark.parametrize("steps,depth", [(513, 4), (9260, 12), (12347, 16)])
@pytest.mark.parametrize("progress", [False, True])
def test_progress_preserves_full_horizon_with_one_final_temporal_tail(
    monkeypatch, steps, depth, progress
):
    from beamz import _helpers
    from beamz.simulation import execute
    from beamz.simulation.cuda.engine._plan import _Plan
    from beamz.simulation.cuda.engine._runtime import _Session
    from beamz.simulation.results import SimulationResults

    calls = []
    native = SimpleNamespace(elapsed=0)

    def run(chunks, *args):
        calls.append(chunks)
        native.elapsed += sum(chunks)

    native.reset = lambda: setattr(native, "elapsed", 0)
    native.run_moving = run
    native.clocks = lambda: dict(
        current_step=native.elapsed, elapsed_steps=native.elapsed, time=1.0
    )
    downloads = []
    native.download_into = lambda output, destination: downloads.append(output)
    monkeypatch.setattr(_helpers, "_print_inline_progress", lambda *a, **k: None)
    monkeypatch.setattr(_helpers, "_finish_inline_progress", lambda: None)
    monkeypatch.setattr(execute, "_decode_monitor_results", lambda *a: {})
    monkeypatch.setattr(execute, "_compiled_source_launch_powers", lambda *a: ())
    monkeypatch.setattr(
        SimulationResults, "from_run", staticmethod(lambda *a, **k: SimpleNamespace())
    )
    owner = _Session.__new__(_Session)
    owner.native = native
    owner.plan = _Plan(
        schedule="temporal", depth=depth, raw_slots=6, macro_slab_count=16
    )
    owner.program = SimpleNamespace(grid=None)
    owner.packet = SimpleNamespace(
        _layout=_CPML,
        _buffer=lambda name: (
            np.asarray(0, np.int32)
            if name == "elapsed_steps"
            else np.empty((0,), np.float32)
        ),
    )
    owner.initial = SimpleNamespace(_replace=lambda **kw: None)
    owner._observation_report = lambda: {}
    owner._run(
        SimpleNamespace(sources=(), num_steps=steps),
        progress=progress,
        performance=False,
    )
    chunks = [n for call in calls for n in call]
    assert sum(chunks) == native.elapsed == steps
    assert all(n % (16 * depth) == 0 for n in chunks[:-1])
    assert all(len(call) == 1 for call in calls)
    assert (len(calls) == 1) if not progress else len(calls) <= 20
    assert len(downloads) == 3  # One terminal DFT snapshot, independent of progress.


def test_current_free_memory_limits_planning_before_allocation():
    native = module()
    ordinary = _choose(packet(), native, device(), steps=4096, requested="ordinary")
    busy = {
        **device(),
        "free_memory_bytes": ordinary.payload_bytes
        + ordinary.reserve_bytes
        + (64 << 20),
    }
    plan = _choose(packet(), native, busy, steps=4096)
    assert plan.schedule == "ordinary"
    with pytest.raises(MemoryError):
        _choose(packet(), native, busy, steps=4096, requested="temporal")


def test_capacity_policy_never_queries_temporal_resources():
    from beamz.simulation.backend import CudaBackendUnavailable

    native = module()
    native.moving_resource_plan = lambda *a, **k: pytest.fail(
        "capacity requested temporal resources"
    )
    plan = _choose(packet(), native, device(), steps=4096, memory_policy="capacity")
    assert plan.schedule == "ordinary" and plan.memory_policy == "capacity"
    assert "capacity" in plan.reason
    inputs = list(packet())
    inputs[6] = np.ones((3, 3, 3), np.float32)
    assert _choose(
        tuple(inputs), native, device(), steps=4096, memory_policy="capacity"
    ).ordinary_general
    with pytest.raises(CudaBackendUnavailable, match="capacity"):
        _choose(
            packet(),
            native,
            device(),
            steps=4096,
            requested="temporal",
            memory_policy="capacity",
        )


def test_capacity_temporal_conflict_rejects_before_native_preparation(monkeypatch):
    import beamz.simulation.cuda.engine._runtime as runtime
    from beamz.simulation.backend import CudaBackendUnavailable

    monkeypatch.setenv("BEAMZ_CUDA_MEMORY_POLICY", "capacity")
    monkeypatch.setattr(
        runtime,
        "_Session",
        lambda *a, **k: pytest.fail("conflicting native session prepared"),
    )
    with pytest.raises(CudaBackendUnavailable, match="capacity"):
        from beamz.simulation.execute import execute_simulation

        execute_simulation(
            SimpleNamespace(num_steps=32), "run", backend="cuda", schedule="mstep"
        )


def test_alias_budget_requires_explicit_module_capability_and_preserves_mutable_storage():
    inputs = list(packet())
    palette = np.arange(8192, dtype=np.float32)
    inputs[37:40] = [palette] * 3
    # Repeated mutable descriptors still represent separate storage obligations.
    inputs[1] = inputs[0]
    native = module()
    before = _choose(tuple(inputs), native, device(), steps=4096, requested="ordinary")
    native.compiled_immutable_aliases = True
    after = _choose(tuple(inputs), native, device(), steps=4096, requested="ordinary")
    assert before.payload_bytes - after.payload_bytes == 2 * palette.nbytes


@pytest.mark.parametrize("memory_budget", [0, 128 << 20, lambda: 128 << 20])
def test_small_budget_rejects_before_coefficient_preparation(
    monkeypatch, memory_budget
):
    import beamz.simulation.compile as compiler
    import beamz.simulation.cuda.engine._prepare as preparation
    from beamz.simulation.backend import CUDA_ABI_VERSION

    monkeypatch.setattr(compiler, "compile_program", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(preparation, "_validate", lambda *a, **k: None)
    monkeypatch.setattr(
        preparation,
        "_lower_coefficients",
        lambda *a, **k: pytest.fail(
            "GPU coefficients prepared before reserve admission"
        ),
    )
    native = SimpleNamespace(
        jax_independent=True,
        __abi_version__=CUDA_ABI_VERSION,
        compiled_electric_coefficient_math="cuda_fast_divide_f32",
    )
    with pytest.raises(MemoryError, match="preparation"):
        preparation._compile(
            SimpleNamespace(
                is_3d=True, grid=SimpleNamespace(metric_kind="isotropic_uniform")
            ),
            native,
            memory_budget=memory_budget,
        )


@pytest.mark.parametrize("budget,free", [(128 << 20, 24 << 30), (0, 128 << 20)])
def test_unsupported_scene_declines_before_native_reserve_guard(
    monkeypatch, budget, free
):
    import beamz.simulation.cuda.engine._runtime as runtime
    from beamz.simulation.cuda.engine._capabilities import _Unsupported

    def decline(*args, **kwargs):
        assert kwargs["memory_budget"] == min(budget or int((24 << 30) * 0.9), free)
        raise _Unsupported("capability before native reserve")

    monkeypatch.setattr(runtime, "_compile", decline)
    native = SimpleNamespace(
        compiled_coefficient_staging_bytes=32 << 20,
        device_info=lambda: {
            "uuid": "test-native-device",
            "total_memory_bytes": 24 << 30,
            "free_memory_bytes": free,
        },
    )
    monkeypatch.setenv("BEAMZ_CUDA_MEMORY_BUDGET_BYTES", str(budget))
    with pytest.raises(_Unsupported, match="capability before native reserve"):
        runtime._Session(SimpleNamespace(num_steps=33), native)


def test_context_setup_checks_current_free_memory_after_cpu_work():
    from beamz.simulation.backend import CudaBackendUnavailable
    from beamz.simulation.cuda.engine._runtime import _device_uuid, _preparation_budget

    calls = []

    def begin():
        calls.append("start")

        def finish():
            calls.append("ready")
            return {"total_memory_bytes": 24 << 30, "free_memory_bytes": free}

        return finish

    free = 12 << 30
    native = SimpleNamespace(
        device_identity=lambda: {"uuid": "gpu", "major": 8, "minor": 6},
        device_info=lambda: pytest.fail("queried free memory before context setup"),
        cuda_architectures="90",
        begin_device_setup=begin,
    )
    with pytest.raises(CudaBackendUnavailable, match="SM86"):
        _device_uuid(native)
    native.cuda_architectures = "86-real,90"
    assert _device_uuid(native) == "gpu"
    budget = _preparation_budget(native, 10 << 30)
    assert calls == ["start"]
    free = 8 << 30
    assert budget() == free
    assert calls == ["start", "ready"]

    def failed():
        raise RuntimeError("context unavailable")

    native.begin_device_setup = lambda: failed
    with pytest.raises(CudaBackendUnavailable, match="context unavailable"):
        _preparation_budget(native, 0)()


@pytest.mark.parametrize("failure", ["capability", "runtime", "physics"])
def test_native_preflight_declines_capability_without_swallowing_faults(
    monkeypatch, failure
):
    import beamz.simulation.compile as compiler
    from beamz.simulation.backend import CUDA_ABI_VERSION, CudaBackendUnavailable
    from beamz.simulation.cuda.engine._capabilities import _Unsupported
    from beamz.simulation.cuda.engine._prepare import _compile

    error = {
        "capability": CudaBackendUnavailable,
        "runtime": RuntimeError,
        "physics": ValueError,
    }[failure]

    def reject(*args, **kwargs):
        raise error("preflight witness")

    monkeypatch.setattr(compiler, "compile_program", reject)
    simulation = SimpleNamespace(
        is_3d=True, grid=SimpleNamespace(metric_kind="isotropic_uniform")
    )
    native = SimpleNamespace(jax_independent=True, __abi_version__=CUDA_ABI_VERSION)
    with pytest.raises(
        _Unsupported if failure == "capability" else error, match="preflight witness"
    ):
        _compile(simulation, native, steps=3)


@pytest.mark.parametrize(
    ("name", "capability", "depth", "slots"),
    [
        ("NVIDIA GeForce RTX 5090", (12, 0), 32, 4),
        ("NVIDIA H100 NVL", (9, 0), 16, 6),
        ("NVIDIA H100 80GB HBM3", (9, 0), 16, 6),
        ("NVIDIA A100-SXM4-80GB", (8, 0), 16, 6),
    ],
)
def test_temporal_profile_respects_device_identity_and_memory(
    name, capability, depth, slots
):
    info = {**device(name), "major": capability[0], "minor": capability[1]}
    runtime = module()
    runtime.compiled_depths = (4, 8, 12, 16, 32)
    inputs = packet()
    plan = _choose(inputs, runtime, info, steps=4096)
    assert (plan.schedule, plan.depth, plan.raw_slots) == ("temporal", depth, slots)
    assert _choose(inputs, runtime, info, steps=8).schedule == "ordinary"
    speed = _choose(inputs, runtime, info, steps=4096, memory_policy="speed")
    assert speed.raw_slots == {
        "NVIDIA H100 80GB HBM3": 12,
        "NVIDIA GeForce RTX 5090": 8,
    }.get(name, slots)
    assert (
        _choose(inputs, runtime, info, steps=4096, memory_policy="capacity").schedule
        == "ordinary"
    )
    assert (
        _choose(inputs, runtime, dict(info, minor=1), steps=4096).schedule == "ordinary"
    )


@pytest.mark.parametrize(
    "name,major,minor",
    [("NVIDIA GeForce RTX 3090", 8, 6), ("NVIDIA H100 80GB HBM3", 9, 0)],
)
@pytest.mark.parametrize("side", [1024, 1280])
def test_layered_sweep_prices_compression_and_guard(name, major, minor, side):
    native = module()
    native.compiled_temporal_diagonal_materials = True
    native.compiled_layered_material = native.compiled_layered_rolling = True
    shape = (100, side, side)
    cells = int(np.prod(shape))
    inputs = list(packet())
    for i in [*range(6), *range(37, 43)]:
        inputs[i] = SimpleNamespace(nbytes=cells * 4, shape=shape, dtype=np.float32)
    gpu = dict(device(name), major=major, minor=minor)
    savings = cells * 20
    native.layered_savings = lambda *a: savings
    speed_cap = 64 if major == 8 else 128
    preferred = 34 if major == 8 and side >= 1280 else speed_cap
    bytes_per_xy = {
        4: 128,
        8: 256,
        16: 512,
        21: 768,
        32: 1024,
        34: 1536,
        64: 2048,
        128: 3072,
    }
    widths = {band: size * side**2 for band, size in bytes_per_xy.items()}

    def resources(*a, **kw):
        choices = {w: size for w, size in widths.items() if w <= kw["rolling_band"]}
        return dict(layered_band_bytes=choices, observation_keys=100)

    native.moving_resource_plan = resources

    def choose(steps=1024, monitors=1, **options):
        return _choose(
            tuple(inputs),
            native,
            gpu,
            steps=steps,
            attributes={"boundary_code": 12 << 8, "monitor_count": monitors},
            **options,
        )

    assert choose(steps=128).schedule == "ordinary"
    assert choose(memory_policy="capacity").schedule == "ordinary"
    assert choose(requested="ordinary").schedule == "ordinary"
    assert choose(memory_policy="speed").rolling_band == speed_cap
    plan = choose()
    assert (plan.schedule, plan.depth) == ("temporal", 8)
    assert (plan.rolling_band, plan.observation_slots) == (preferred, 1)
    assert plan.layered_savings_bytes == savings
    resident = plan.payload_bytes - widths[preferred]
    for width, size in widths.items():
        limit = resident + size + plan.reserve_bytes
        constrained = choose(budget=limit)
        assert constrained.rolling_band == min(width, preferred)
        if width > preferred:
            continue
        assert constrained.payload_bytes + constrained.reserve_bytes == limit
        assert choose(budget=limit - 1).rolling_band < width
    native.compiled_layered_depth4 = True
    short = choose()
    assert short.depth == (4 if major == 8 else 8)
    assert choose(monitors=0).depth == 8
    assert choose(memory_policy="speed").depth == 8
    native.layered_savings = lambda *a: 0
    assert choose().schedule == "ordinary"


def test_rolling_reserve_accounts_for_pec_graph_replay_and_short_cpml():
    from beamz.simulation.cuda.engine._plan import _Plan, _rolling_graph_reserve

    base = _Plan()
    limit = 2 << 30

    def reserve(steps, code=63, keys=0):
        return _rolling_graph_reserve(
            base,
            limit,
            1024,
            steps,
            16,
            {"boundary_code": code},
            {"observation_keys": keys},
        )

    assert reserve(64) == base.reserve_bytes
    assert reserve(192, 12 << 8, 8192) == base.reserve_bytes
    assert reserve(192, 12 << 8, 8193) == limit
    assert reserve(256) == (320 << 20) + 33 * 64 * (128 << 10)
    assert reserve(257) == reserve(256, keys=1) == limit
    assert reserve(496) == limit


@pytest.mark.parametrize("layout_name", ["_YEE", "_CPML"])
def test_wide_rolling_respects_drive_support_and_budget(layout_name):
    from beamz.simulation.cuda.engine import _plan as planner

    layout = getattr(planner, layout_name)
    native = module()
    native.compiled_temporal_sources = native.compiled_temporal_boundary_widths = True
    native.compiled_temporal_diagonal_materials = True
    native.compiled_rolling_tiles = native.compiled_rolling_pec = True
    native.compiled_budgeted_overlap = native.compiled_rolling_cpml_bounds = True

    class Zero:
        shape = (100, 768, 768)
        nbytes = 0

    native.ZeroBuffer = Zero
    inputs = [np.empty(0, np.float32) for _ in range(layout.input_count)]
    inputs[:6] = [Zero() for _ in range(6)]
    for axis in "xyz":
        inputs[layout.inputs[f"e_decay_{axis}"]] = np.ones(1, np.float32)
    slots = layout.source_slots(planner.abi.SOURCE_GROUP_COEFFICIENTS_INPUT)
    inputs[next(iter(slots))] = np.ones(1, np.float32)
    attrs = {"boundary_code": 63}
    if layout is _CPML:
        attrs["boundary_code"] = 12 << 8
        for phase in ("h", "e"):
            for i in range(6):
                inputs[layout.inputs[f"{phase}_psi_{i}"]] = Zero()
        assert planner._compact_cpml_drive(inputs, native)
    else:
        assert planner._short_pec_point(inputs, native, attrs)
    seen = []

    def resources(inputs, **opts):
        seen.append(opts.get("rolling_band"))
        return dict(
            extra_gpu_bytes=500,
            rolling_band_bytes={8: 80, 24: 240, 32: 320},
            macro_slab_count=opts["macro_slab_count"],
            macro_levels=100,
            tile_count=10000,
            max_frontier=512,
            policy_tile_counts=[10000, 0, 0],
        )

    native.moving_resource_plan = resources
    plan = planner._schedule(
        tuple(inputs),
        native,
        dict(device(), major=8, minor=6),
        layout,
        1000,
        steps=512,
        budget=planner._RESERVE_BYTES + 1240,
        attributes=attrs,
    )
    assert seen[0] == (24 if layout is _CPML else 32)
    assert plan.rolling_band == 24
    assert plan.payload_bytes == 1240
    assert plan.estimated_first_solve_s < plan.estimated_ordinary_s


@pytest.mark.parametrize(
    "shape,steps,band",
    [
        ((48, 1024, 1024), 512, 0),
        ((100, 768, 1024), 511, 0),
        ((100, 768, 1024), 512, 32),
        ((128, 1024, 1024), 128, 32),
        ((256, 512, 512), 512, 64),
        ((256, 512, 512), 128, 0),
        ((256, 1024, 1024), 128, 64),
        ((1024, 512, 512), 128, 256),
    ],
)
def test_hopper_rolling_width_depends_on_work_and_aperture(shape, steps, band):
    from beamz.simulation.cuda.engine._plan import _rolling_band

    gpu = dict(device("NVIDIA H100 80GB HBM3"), major=9, minor=0)
    assert _rolling_band(shape, gpu, steps) == band


def test_shared_electric_headers_charge_largest_prefix_only():
    from beamz.simulation.cuda.engine._plan import _resident_packet_bytes

    native = module()
    args = list(packet(16))
    table = np.zeros((12, 4), dtype=np.int32)
    offset = _CPML.inputs["e_decay_x"] + 3
    args[offset : offset + 3] = table[:4], table, table[:7]
    dense = _resident_packet_bytes(args, native, _CPML)
    native.compiled_shared_material_headers = True
    assert _resident_packet_bytes(args, native, _CPML) == dense - 11 * 4 * 4
    args[offset] = table[:4].copy()
    assert _resident_packet_bytes(args, native, _CPML) == dense
