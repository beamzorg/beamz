from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from beamz.simulation import _cuda_abi as abi
from beamz.simulation import backend as backend_runtime
from beamz.simulation import kernels
from beamz.simulation.compile import _elide_uniform_grid
from beamz.simulation.cuda import runtime as cuda_runtime
from beamz.simulation.execute import (
    CUDA_GRAPH_MAX_STEPS,
    build_scan,
    initial_program_state,
)
from beamz.simulation.model import UpdateCoefficients
from tests.performance.h100_workloads import H100Workload


def _program_and_state(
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


def test_cuda_boundary_code_packs_only_uniform_two_sided_cpml():
    uniform = tuple(
        SimpleNamespace(slab=SimpleNamespace(low=4, high=4)) for _ in range(6)
    )
    asymmetric = (
        *uniform[:-1],
        SimpleNamespace(slab=SimpleNamespace(low=4, high=0)),
    )

    assert cuda_runtime._boundary_code(frozenset({"front"}), uniform) == (4 << 8) | 1
    assert cuda_runtime._boundary_code(frozenset({"front"}), asymmetric) == 1
    assert cuda_runtime._boundary_code(frozenset({"right"})) == 1 << 5


def test_cuda_program_boundary_code_requires_matching_h_and_e_cpml_slabs():
    _program, _state, context = _program_and_state(cpml=True)
    uniform_h = tuple(
        SimpleNamespace(slab=SimpleNamespace(low=4, high=4)) for _ in range(6)
    )
    staggered_e = (
        *uniform_h[:-1],
        SimpleNamespace(slab=SimpleNamespace(low=3, high=3)),
    )
    context = replace(
        context,
        boundary=SimpleNamespace(
            cpml=SimpleNamespace(
                enabled=True,
                metallic_edges=frozenset({"front"}),
                h_terms=uniform_h,
                e_terms=uniform_h,
            )
        ),
    )

    uniform_attributes = cuda_runtime._program_attributes(
        context,
        3,
        cuda_runtime.NativeSchedulePlan(
            abi.PROGRAM_LAYOUT_CPML_IN_PLACE,
            abi.NATIVE_SCHEDULE_CPML | abi.NATIVE_SCHEDULE_UNIFORM_CPML,
        ),
    )
    assert uniform_attributes["boundary_code"] == np.int32((4 << 8) | 1)

    context = replace(
        context,
        boundary=SimpleNamespace(
            cpml=SimpleNamespace(
                enabled=True,
                metallic_edges=frozenset({"front"}),
                h_terms=uniform_h,
                e_terms=staggered_e,
            )
        ),
    )
    attributes = cuda_runtime._program_attributes(
        context,
        3,
        cuda_runtime.NativeSchedulePlan(
            abi.PROGRAM_LAYOUT_CPML_IN_PLACE, abi.NATIVE_SCHEDULE_CPML
        ),
    )

    # Program launches pass one boundary code to both phases.  A H-only check
    # would select the descriptor-free uniform path for E and index its shorter
    # packed slab with the H thickness.
    assert attributes["boundary_code"] == np.int32(1)


def test_cuda_cpml_continuation_upcasts_legacy_auxiliary_state():
    program, state, _context = _program_and_state(cpml=True)
    cuda_program = replace(
        program, config=replace(program.config, backend="cuda_streamed")
    )
    seeded = state._replace(
        cpml_psi_h_terms=tuple(
            (value + 0.125).astype(jnp.bfloat16) for value in state.cpml_psi_h_terms
        ),
        cpml_psi_e_terms=tuple(
            (value - 0.25).astype(jnp.bfloat16) for value in state.cpml_psi_e_terms
        ),
    )
    converted = initial_program_state(
        cuda_program,
        t=float(cuda_program.config.dt),
        current_step=1,
        continuation=seeded,
        monitor_steps=3,
    )

    assert all(value.dtype == jnp.float32 for value in converted.cpml_psi_h_terms)
    assert all(value.dtype == jnp.float32 for value in converted.cpml_psi_e_terms)
    np.testing.assert_allclose(
        np.asarray(converted.cpml_psi_h_terms[0], dtype=np.float32), 0.125
    )
    np.testing.assert_allclose(
        np.asarray(converted.cpml_psi_e_terms[0], dtype=np.float32), -0.25
    )


def test_cuda_ffi_phase_packs_cpml_and_aliases_state(monkeypatch):
    program, state, context = _program_and_state(cpml=True)
    captured = []

    def fake_ffi_call(target, result_metadata, **options):
        def call(*arguments, **attributes):
            captured.append((target, result_metadata, options, arguments, attributes))
            nterms = int(attributes["nterms"])
            psi_start = 13 + 3 * nterms
            return (*arguments[:3], *arguments[psi_start : psi_start + nterms])

        return call

    monkeypatch.setattr(cuda_runtime.jax.ffi, "ffi_call", fake_ffi_call)

    next_state = cuda_runtime.update_h(state, context, program.coefficients)

    target, results, options, arguments, attributes = captured[0]
    assert target == "beamz_cuda_streamed"
    assert len(results) == 9
    assert len(arguments) == 40
    assert attributes == {
        "abi_version": np.int32(cuda_runtime.CUDA_ABI_VERSION),
        "cuda_flags": np.int32(context.config.cuda_flags),
        "phase": np.int32(0),
        "nterms": np.int32(6),
        "dt": np.float32(context.dt),
        "resolution": np.float32(context.resolution),
        # Low six bits encode PEC faces; high bits carry the uniform CPML width.
        "boundary_code": np.int32(2 << 8),
        "metric_kind": np.int32(0),
    }
    assert options["input_output_aliases"] == {
        0: 0,
        1: 1,
        2: 2,
        31: 3,
        32: 4,
        33: 5,
        34: 6,
        35: 7,
        36: 8,
    }
    assert next_state.cpml_psi_h_terms == state.cpml_psi_h_terms


def test_cuda_ffi_phase_supports_non_cpml_yee_update(monkeypatch):
    program, state, context = _program_and_state(cpml=False)
    captured = []

    def fake_ffi_call(target, result_metadata, **options):
        def call(*arguments, **attributes):
            captured.append((target, result_metadata, options, arguments, attributes))
            return arguments[:3]

        return call

    monkeypatch.setattr(cuda_runtime.jax.ffi, "ffi_call", fake_ffi_call)

    next_state = cuda_runtime.update_e(state, context, program.coefficients)

    _, results, options, arguments, attributes = captured[0]
    assert len(results) == 3
    assert len(arguments) == 16
    assert attributes["phase"] == 1
    assert attributes["nterms"] == 0
    assert options["input_output_aliases"] == {0: 0, 1: 1, 2: 2}
    assert next_state.cpml_psi_e_terms == ()


def test_cuda_multi_step_ffi_aliases_all_fields(monkeypatch):
    program, state, context = _program_and_state(cpml=False)
    coefficients = program.coefficients._replace(
        **{
            name: jnp.asarray(1.0, dtype=jnp.float32)
            for name in (
                "h_decay_x",
                "h_decay_y",
                "h_decay_z",
                "h_source_x",
                "h_source_y",
                "h_source_z",
                "e_decay_x",
                "e_decay_y",
                "e_decay_z",
                "e_source_x",
                "e_source_y",
                "e_source_z",
            )
        }
    )
    captured = []

    def fake_ffi_call(target, result_metadata, **options):
        def call(*arguments, **attributes):
            captured.append((target, result_metadata, options, arguments, attributes))
            return arguments[:12]

        return call

    monkeypatch.setattr(cuda_runtime.jax.ffi, "ffi_call", fake_ffi_call)

    next_state = cuda_runtime.run_steps(state, context, coefficients, 7)

    target, results, options, arguments, attributes = captured[0]
    assert target == abi.CUDA_PROGRAM_TARGET
    assert len(results) == 12
    assert len(arguments) == 30
    assert options["input_output_aliases"] == {index: index for index in range(12)}
    assert attributes == {
        "abi_version": np.int32(cuda_runtime.CUDA_ABI_VERSION),
        "cuda_flags": np.int32(context.config.cuda_flags),
        "graph_cache_capacity": np.int32(context.config.cuda_graph_cache_capacity),
        "nsteps": np.int32(7),
        "dt": np.float32(context.dt),
        "resolution": np.float32(context.resolution),
        "boundary_code": np.int32(63),
        "metric_kind": np.int32(0),
        "program_layout": np.int32(abi.PROGRAM_LAYOUT_YEE_TEMPORAL),
        "temporal_steps": np.int32(1),
        "logical_z": np.int32(0),
        "logical_y": np.int32(0),
        "logical_x": np.int32(0),
        "cpml_enabled": np.int32(0),
        "monitor_count": np.int32(0),
        "coincident_source_group_mask": np.int32(0),
        "disjoint_source_group_mask": np.int32(0),
        "schedule_flags": np.int32(
            abi.NATIVE_SCHEDULE_TEMPORAL | abi.NATIVE_SCHEDULE_GRAPH_CACHE
        ),
    }
    assert next_state.hx is state.hx
    assert next_state.ez is state.ez


def test_cuda_scan_replays_one_bounded_graph_and_advances_chunk_clocks(monkeypatch):
    program, state, _context = _program_and_state(cpml=False)
    requested_steps = 2 * CUDA_GRAPH_MAX_STEPS + 7
    program = replace(
        program,
        config=replace(
            program.config,
            backend="cuda_streamed",
            num_steps=requested_steps,
        ),
    )
    traced_step_counts = []

    def fake_run_steps(chunk_state, _context, _coefficients, nsteps):
        traced_step_counts.append(nsteps)
        return chunk_state._replace(ex=chunk_state.ex + np.float32(nsteps))

    monkeypatch.setattr(
        "beamz.simulation.cuda.run_steps",
        fake_run_steps,
    )

    next_state = build_scan(program)(state, program.coefficients)

    assert traced_step_counts == [CUDA_GRAPH_MAX_STEPS, 7]
    assert int(next_state.current_step) == requested_steps
    np.testing.assert_allclose(
        next_state.t,
        state.t + np.float32(program.config.dt * requested_steps),
    )
    np.testing.assert_allclose(next_state.ex, state.ex + np.float32(requested_steps))


def test_cuda_scan_routes_sources_to_grouped_graph(monkeypatch):
    program, state, _context = _program_and_state(cpml=True, source=True)
    program = replace(
        program,
        config=replace(program.config, backend="cuda_streamed"),
    )
    calls = []

    def fake_run_source_group_steps(
        chunk_state, _context, _coefficients, groups, nsteps
    ):
        calls.append((groups, nsteps))
        return chunk_state

    monkeypatch.setattr(
        "beamz.simulation.cuda.run_source_group_steps",
        fake_run_source_group_steps,
    )

    build_scan(program)(state, program.coefficients)

    assert len(calls) == 1
    assert sum(group is not None for group in calls[0][0]) == 1
    assert calls[0][1] == program.config.num_steps


@pytest.mark.parametrize("record_interval", [1, 2])
def test_cuda_scan_routes_monitors_to_general_program_graph(
    monkeypatch, record_interval
):
    program, state, _context = _program_and_state(cpml=True, source=True, monitor=True)
    program = replace(
        program,
        config=replace(program.config, backend="cuda_streamed"),
        monitors=(replace(program.monitors[0], dft_record_interval=record_interval),),
    )
    calls = []

    def fake_run_program_steps(
        chunk_state, _context, _coefficients, groups, monitors, nsteps, **clock
    ):
        calls.append((groups, monitors, nsteps))
        return chunk_state

    monkeypatch.setattr(
        "beamz.simulation.cuda.run_program_steps",
        fake_run_program_steps,
    )

    build_scan(program)(state, program.coefficients)

    assert len(calls) == 1
    assert calls[0][1] is not None
    assert calls[0][2] == program.config.num_steps


def test_cuda_cpml_multi_step_ffi_aliases_fields_and_psi(monkeypatch):
    program, state, context = _program_and_state(cpml=True)
    captured = []

    def fake_ffi_call(target, result_metadata, **options):
        def call(*arguments, **attributes):
            captured.append((target, result_metadata, options, arguments, attributes))
            return (*arguments[:6], *arguments[31:37], *arguments[62:68])

        return call

    monkeypatch.setattr(cuda_runtime.jax.ffi, "ffi_call", fake_ffi_call)

    next_state = cuda_runtime.run_steps(state, context, program.coefficients, 7)

    target, results, options, arguments, attributes = captured[0]
    assert target == abi.CUDA_PROGRAM_TARGET
    assert len(results) == 18
    assert len(arguments) == 74
    assert options["input_output_aliases"] == {
        **{index: index for index in range(6)},
        **{31 + index: 6 + index for index in range(6)},
        **{62 + index: 12 + index for index in range(6)},
    }
    assert attributes["nsteps"] == np.int32(7)
    assert attributes["program_layout"] == np.int32(abi.PROGRAM_LAYOUT_CPML_IN_PLACE)
    assert next_state.cpml_psi_h_terms == state.cpml_psi_h_terms
    assert next_state.cpml_psi_e_terms == state.cpml_psi_e_terms


def _capture_temporal_cpml(monkeypatch, program):
    coefficients = program.coefficients._replace(
        h_decay_x=jnp.asarray(1.0, dtype=jnp.float32),
        h_decay_y=jnp.asarray(1.0, dtype=jnp.float32),
        h_decay_z=jnp.asarray(1.0, dtype=jnp.float32),
        h_source_x=jnp.asarray(1.0, dtype=jnp.float32),
        h_source_y=jnp.asarray(1.0, dtype=jnp.float32),
        h_source_z=jnp.asarray(1.0, dtype=jnp.float32),
        e_source_x=jnp.zeros((1,), dtype=jnp.int32),
        e_source_y=jnp.zeros((1,), dtype=jnp.int32),
        e_source_z=jnp.zeros((1,), dtype=jnp.int32),
    )
    captured = []

    def fake_ffi_call(target, result_metadata, **options):
        def call(*arguments, **attributes):
            captured.append((target, result_metadata, options, arguments, attributes))
            return (
                *arguments[:6],
                *arguments[74:80],
                *arguments[31:37],
                *arguments[62:68],
                *arguments[80:92],
                *arguments[126:132],
            )

        return call

    monkeypatch.setattr(cuda_runtime.jax.ffi, "ffi_call", fake_ffi_call)
    return coefficients, captured


def test_cuda_cpml_multi_step_reuses_temporal_empty_source_graph(monkeypatch):
    program, state, context = _program_and_state(cpml=True)
    coefficients, captured = _capture_temporal_cpml(monkeypatch, program)

    next_state = cuda_runtime.run_steps(state, context, coefficients, 3)

    target, results, options, arguments, attributes = captured[0]
    assert target == abi.CUDA_PROGRAM_TARGET
    assert len(results) == 36
    assert len(arguments) == 120
    assert all(arguments[index].shape[0] == 0 for index in range(92, 119, 3))
    assert options["input_output_aliases"][74] == 6
    assert attributes["coincident_source_group_mask"] == np.int32(0)
    assert attributes["program_layout"] == np.int32(
        abi.PROGRAM_LAYOUT_SOURCE_TEMPORAL_CPML
    )
    assert next_state.hx is arguments[74]


def test_cuda_source_group_graph_packs_all_phases_and_aliases_state(monkeypatch):
    program, state, context = _program_and_state(cpml=True)
    captured = []

    def fake_ffi_call(target, result_metadata, **options):
        def call(*arguments, **attributes):
            captured.append((target, result_metadata, options, arguments, attributes))
            return (*arguments[:6], *arguments[31:37], *arguments[62:68])

        return call

    monkeypatch.setattr(cuda_runtime.jax.ffi, "ffi_call", fake_ffi_call)
    source_group = SimpleNamespace(
        coeffs=jnp.ones((2, 3, 4, 5), dtype=jnp.float32),
        waveforms=jnp.ones((2, 8), dtype=jnp.float32),
        starts=jnp.zeros((2, 3), dtype=jnp.int32),
        starts_tuple=((0, 0, 0), (0, 0, 0)),
    )
    groups = (source_group, None, None, None, None, None, None, None, None)

    next_state = cuda_runtime.run_source_group_steps(
        state, context, program.coefficients, groups, 3
    )

    target, results, options, arguments, attributes = captured[0]
    assert target == abi.CUDA_PROGRAM_TARGET
    assert len(results) == 18
    assert len(arguments) == 102
    assert arguments[74] is source_group.coeffs
    assert arguments[75] is source_group.waveforms
    assert arguments[76] is source_group.starts
    assert arguments[101] is state.current_step
    assert options["input_output_aliases"] == {
        **{index: index for index in range(6)},
        **{31 + index: 6 + index for index in range(6)},
        **{62 + index: 12 + index for index in range(6)},
    }
    assert attributes["nsteps"] == np.int32(3)
    assert attributes["cpml_enabled"] == np.int32(1)
    assert attributes["program_layout"] == np.int32(abi.PROGRAM_LAYOUT_SOURCE_IN_PLACE)
    assert attributes["coincident_source_group_mask"] == np.int32(1)
    assert next_state.cpml_psi_h_terms == state.cpml_psi_h_terms


def test_native_source_tail_clamping_keeps_the_last_bitwise_transition():
    samples = np.array([[1, 0, 0, 0, 0], [1, 1, 0, -0.0, -0.0]], np.float32)
    group = SimpleNamespace(coeffs=object(), waveforms=samples, starts=object())
    groups = (None,) * 8 + (group,)
    assert cuda_runtime._source_group_arguments(groups)[-2] is samples
    packed = cuda_runtime._source_group_arguments(groups, clamp_source_tails=True)
    assert packed[-3] is group.coeffs and packed[-1] is group.starts
    np.testing.assert_array_equal(
        packed[-2].view(np.uint32), samples[:, :4].view(np.uint32)
    )


def test_cuda_source_schedule_proves_only_nonoverlapping_batches_are_disjoint():
    disjoint = SimpleNamespace(
        coeffs=jnp.ones((2, 3, 4, 5), dtype=jnp.float32),
        starts_tuple=((0, 0, 0), (0, 0, 5)),
    )
    overlapping = SimpleNamespace(
        coeffs=jnp.ones((2, 3, 4, 5), dtype=jnp.float32),
        starts_tuple=((0, 0, 0), (0, 0, 4)),
    )

    dynamic = SimpleNamespace(coeffs=disjoint.coeffs, starts=disjoint.starts_tuple)
    coincident = SimpleNamespace(
        coeffs=disjoint.coeffs, starts_tuple=((0, 0, 0), (0, 0, 0))
    )
    groups = (overlapping, disjoint, dynamic, coincident) + (None,) * 5
    assert cuda_runtime._source_group_masks(groups) == (1 << 3, 1 << 1)


def test_cuda_schedule_plan_requires_all_combined_cpml_capabilities():
    program, state, context = _program_and_state(cpml=True)
    packed = program.coefficients._replace(
        h_decay_x=jnp.asarray(1.0, dtype=jnp.float32),
        h_decay_y=jnp.asarray(1.0, dtype=jnp.float32),
        h_decay_z=jnp.asarray(1.0, dtype=jnp.float32),
        h_source_x=jnp.asarray(1.0, dtype=jnp.float32),
        h_source_y=jnp.asarray(1.0, dtype=jnp.float32),
        h_source_z=jnp.asarray(1.0, dtype=jnp.float32),
        e_decay_x=jnp.ones((1,), dtype=jnp.float32),
        e_decay_y=jnp.ones((1,), dtype=jnp.float32),
        e_decay_z=jnp.ones((1,), dtype=jnp.float32),
        e_source_x=jnp.zeros((1,), dtype=jnp.int32),
        e_source_y=jnp.zeros((1,), dtype=jnp.int32),
        e_source_z=jnp.zeros((1,), dtype=jnp.int32),
    )

    plan = cuda_runtime._native_schedule_plan(
        state, context, packed, 3, kind="source", groups=(None,) * 9
    )

    assert plan.layout == abi.PROGRAM_LAYOUT_SOURCE_TEMPORAL_CPML
    assert plan.flags & abi.NATIVE_SCHEDULE_COMBINED_CPML_CORE
    assert plan.flags & abi.NATIVE_SCHEDULE_PACKED_MATERIAL
    assert plan.flags & abi.NATIVE_SCHEDULE_UNIFORM_CPML


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("dense_h", [False, True])
def test_cuda_cpml_core_schedule_does_not_require_material_codebooks(dense, dense_h):
    program, state, context = _program_and_state(cpml=True)
    values = {
        name: jnp.asarray(1.0, dtype=jnp.float32)
        for name in (
            "h_decay_x",
            "h_decay_y",
            "h_decay_z",
            "h_source_x",
            "h_source_y",
            "h_source_z",
            "e_decay_x",
            "e_decay_y",
            "e_decay_z",
        )
    }
    for axis, field in zip("xyz", (state.ex, state.ey, state.ez), strict=True):
        values[f"e_source_{axis}"] = (
            jnp.arange(field.size, dtype=jnp.float32).reshape(field.shape)
            if dense
            else jnp.asarray(1.0, dtype=jnp.float32)
        )
    if dense_h:
        for axis, field in zip("xyz", (state.hx, state.hy, state.hz), strict=True):
            values[f"h_decay_{axis}"] = jnp.full(field.shape, 0.99, dtype=jnp.float32)
            values[f"h_source_{axis}"] = jnp.ones(field.shape, dtype=jnp.float32)
    coefficients = program.coefficients._replace(**values)
    plan = cuda_runtime._native_schedule_plan(
        state,
        context,
        coefficients,
        8,
        kind="source",
        groups=(None,) * 9,
    )
    assert bool(plan.flags & abi.NATIVE_SCHEDULE_COMBINED_CPML_CORE) == (not dense_h)
    assert bool(plan.flags & abi.NATIVE_SCHEDULE_TEMPORAL) == (not dense_h)
    assert not plan.flags & abi.NATIVE_SCHEDULE_PACKED_MATERIAL


def test_cuda_source_group_graph_uses_temporal_cpml_field_banks(monkeypatch):
    program, state, context = _program_and_state(cpml=True)
    coefficients, captured = _capture_temporal_cpml(monkeypatch, program)

    next_state = cuda_runtime.run_source_group_steps(
        state, context, coefficients, (None,) * 9, 3
    )

    target, results, options, arguments, attributes = captured[0]
    assert target == abi.CUDA_PROGRAM_TARGET
    assert len(results) == 36
    assert len(arguments) == 120
    assert arguments[119] is state.current_step
    assert options["input_output_aliases"] == {
        **{index: index for index in range(6)},
        **{74 + index: 6 + index for index in range(6)},
        **{31 + index: 12 + index for index in range(6)},
        **{62 + index: 18 + index for index in range(6)},
        **{80 + index: 24 + index for index in range(12)},
    }
    assert attributes["cpml_enabled"] == np.int32(1)
    assert attributes["program_layout"] == np.int32(
        abi.PROGRAM_LAYOUT_SOURCE_TEMPORAL_CPML
    )
    assert attributes["nsteps"] == np.int32(3)
    assert next_state.hx is arguments[74]
    assert next_state.cpml_psi_h_terms == arguments[80:86]


def test_cuda_source_group_graph_requires_all_phase_component_slots():
    program, state, context = _program_and_state(cpml=False)

    with np.testing.assert_raises_regex(ValueError, "nine phase/component groups"):
        cuda_runtime.run_source_group_steps(
            state, context, program.coefficients, (None,) * 8, 3
        )


@pytest.mark.parametrize("batch_dft_phases", [False, True])
def test_cuda_program_graph_packs_monitor_batch_and_aliases_accumulators(
    monkeypatch, batch_dft_phases
):
    program, state, context = _program_and_state(cpml=True, source=True, monitor=True)
    captured = []

    def fake_ffi_call(target, result_metadata, **options):
        def call(*arguments, **attributes):
            captured.append((target, result_metadata, options, arguments, attributes))
            return (
                *arguments[:6],
                *arguments[31:37],
                *arguments[62:68],
                *arguments[108:111],
            )

        return call

    monkeypatch.setattr(cuda_runtime.jax.ffi, "ffi_call", fake_ffi_call)
    source_group = SimpleNamespace(
        coeffs=jnp.ones((1, 2, 3, 4), dtype=jnp.float32),
        waveforms=jnp.ones((1, 8), dtype=jnp.float32),
        starts=jnp.zeros((1, 3), dtype=jnp.int32),
        starts_tuple=((0, 0, 0),),
    )
    groups = (source_group, None, None, None, None, None, None, None, None)
    packed = cuda_runtime.pack_dft_monitors(program.monitors)

    next_state = cuda_runtime.run_program_steps(
        state,
        context,
        program.coefficients,
        groups,
        packed,
        3,
        batch_dft_phases=batch_dft_phases,
    )

    target, results, options, arguments, attributes = captured[0]
    assert target == abi.CUDA_PROGRAM_TARGET
    assert len(results) == 24
    assert len(arguments) == 117
    assert int(arguments[-1]) == 0
    assert packed[0].shape[:2] == (1, 6)
    assert options["input_output_aliases"][108] == 18
    assert options["input_output_aliases"][109] == 19
    assert options["input_output_aliases"][110] == 20
    assert options["input_output_aliases"][111] == 21
    assert options["input_output_aliases"][112] == 22
    assert options["input_output_aliases"][113] == 23
    expected_phase_shape = (3 if batch_dft_phases else 1, packed[2].shape[1])
    assert tuple(v.shape for v in results[-3:]) == (expected_phase_shape,) * 3
    assert attributes["monitor_count"] == np.int32(1)
    assert attributes["program_layout"] == np.int32(abi.PROGRAM_LAYOUT_MONITOR_IN_PLACE)
    assert attributes["coincident_source_group_mask"] == np.int32(1)
    np.testing.assert_array_equal(next_state.dft_vec_re, state.dft_vec_re)


def test_native_gathers_pack_active_monitor_rows_in_canonical_order():
    program, _, _ = _program_and_state(cpml=True, monitor=True)

    def monitor(points, components):
        index = np.arange(2 * points, dtype=np.int32).reshape(points, 2)
        weights = np.full(index.shape, 0.5, np.float32)
        return replace(
            program.monitors[0],
            dft_point_count=points,
            dft_component_mask=np.isin(np.arange(6), components),
            dft_flat_idx=(index,) * 6,
            dft_weights=(weights,) * 6,
        )

    specs = (monitor(15, (2,)), monitor(3, (0, 1, 4, 5)))
    indices, weights, *_ = cuda_runtime.pack_dft_monitors(specs, host=True, ragged=True)
    dense_indices, dense_weights, *_ = cuda_runtime.pack_dft_monitors(specs, host=True)
    rows = indices.ravel()[: 6 * len(specs)].reshape(-1, 6)
    assert indices.ndim == 2 and indices.nbytes * 2 < dense_indices.nbytes
    next_row = rows.size // indices.shape[1]
    for i, spec in enumerate(specs):
        for component, offset in enumerate(rows[i]):
            if spec.dft_component_mask[component] == 0:
                assert offset == -1
                continue
            assert offset == next_row
            next_row += spec.dft_point_count
            np.testing.assert_array_equal(
                indices[offset:next_row],
                dense_indices[i, component, : spec.dft_point_count],
            )
            np.testing.assert_array_equal(
                weights[offset:next_row],
                dense_weights[i, component, : spec.dft_point_count],
            )
    assert next_row == indices.shape[0]


def test_cuda_program_graph_uses_temporal_cpml_field_banks(monkeypatch):
    program, state, context = _program_and_state(cpml=True, source=True, monitor=True)
    coefficients, captured = _capture_temporal_cpml(monkeypatch, program)
    source_group = SimpleNamespace(
        coeffs=jnp.ones((1, 2, 3, 4), dtype=jnp.float32),
        waveforms=jnp.ones((1, 8), dtype=jnp.float32),
        starts=jnp.zeros((1, 3), dtype=jnp.int32),
        starts_tuple=((0, 0, 0),),
    )
    groups = (source_group, None, None, None, None, None, None, None, None)
    packed = cuda_runtime.pack_dft_monitors(program.monitors)

    next_state = cuda_runtime.run_program_steps(
        state, context, coefficients, groups, packed, 3
    )

    target, results, options, arguments, attributes = captured[0]
    assert target == abi.CUDA_PROGRAM_TARGET
    assert len(results) == 42
    assert len(arguments) == 135
    assert int(arguments[-1]) == 0
    assert arguments[133] is state.current_step
    assert options["input_output_aliases"] == {
        **{index: index for index in range(6)},
        **{74 + index: 6 + index for index in range(6)},
        **{31 + index: 12 + index for index in range(6)},
        **{62 + index: 18 + index for index in range(6)},
        **{80 + index: 24 + index for index in range(12)},
        126: 36,
        127: 37,
        128: 38,
        129: 39,
        130: 40,
        131: 41,
    }
    assert attributes["cpml_enabled"] == np.int32(1)
    assert attributes["monitor_count"] == np.int32(1)
    assert attributes["program_layout"] == np.int32(
        abi.PROGRAM_LAYOUT_MONITOR_TEMPORAL_CPML
    )
    assert next_state.hx is arguments[74]
    np.testing.assert_array_equal(next_state.dft_vec_re, state.dft_vec_re)


@pytest.mark.parametrize(
    ("steps", "field_start", "psi_start"),
    [(2, 36, 24), (3, 6, 12), (4, 0, 12), (5, 6, 24)],
)
def test_paired_cpml_restores_unpadded_fields_and_monitor_banks(
    monkeypatch, steps, field_start, psi_start
):
    program, state, context = _program_and_state(
        cpml=True, monitor=True, shape=(12, 14, 16)
    )
    flags = abi.CUDA_TEMPORAL_PAIR | abi.CUDA_CPML_PAIR | abi.CUDA_FIELD_PAD32
    context = replace(context, config=replace(context.config, cuda_flags=flags))
    coefficients = program.coefficients._replace(
        **{
            f"{phase}_{kind}_{axis}": jnp.float32(1)
            for phase in "he"
            for kind in ("decay", "source")
            for axis in "xyz"
        }
    )

    def capture(target, metadata, **options):
        def call(*arguments, **attributes):
            assert attributes["temporal_steps"] == 2
            assert attributes["logical_x"] == 16
            assert arguments[0].shape[-1] == 32
            assert len(metadata) == 49
            aliases = options["input_output_aliases"]
            assert [aliases[index] for index in range(92, 98)] == list(range(36, 42))
            return tuple(
                np.full(value.shape, index, value.dtype)
                for index, value in enumerate(metadata)
            )

        return call

    monkeypatch.setattr(jax.ffi, "ffi_call", capture)
    result = cuda_runtime.run_program_steps(
        state,
        context,
        coefficients,
        (None,) * abi.SOURCE_GROUP_COUNT,
        cuda_runtime.pack_dft_monitors(program.monitors),
        steps,
    )
    for index, original in enumerate(cuda_runtime._fields(state)):
        actual = cuda_runtime._fields(result)[index]
        assert actual.shape == original.shape
        np.testing.assert_array_equal(actual, field_start + index)
    for index, psi in enumerate((*result.cpml_psi_h_terms, *result.cpml_psi_e_terms)):
        np.testing.assert_array_equal(psi, psi_start + index)
    np.testing.assert_array_equal(result.dft_vec_re, 42)
    np.testing.assert_array_equal(result.dft_vec_im, 43)
    np.testing.assert_array_equal(result.dft_weight_sum, 44)


def test_cuda_backend_selects_hybrid_jax_orchestration_kernel():
    _program, _state, context = _program_and_state(cpml=True)

    selected = kernels.select_update_kernel(context)

    assert selected.kind == "cuda_streamed"
    assert selected.update_h is cuda_runtime.update_h
    assert selected.update_e is cuda_runtime.update_e


def test_uniform_cuda_coefficients_are_compacted_without_rounding():
    uniform = jnp.full((3, 4, 5), np.float32(1.25))
    varied = uniform.at[1, 2, 3].set(np.nextafter(np.float32(1.25), np.float32(2.0)))

    compact = _elide_uniform_grid(uniform)

    assert compact.shape == ()
    assert float(compact) == 1.25
    assert _elide_uniform_grid(varied).shape == varied.shape


def test_pair_publication_mask_staggered_arbitrary_gathers():
    """Every valid neighbor survives coordinate decoding for its Yee extent."""
    from types import SimpleNamespace

    shapes = [
        (19, 23, 37),
        (19, 22, 38),
        (18, 23, 38),
        (18, 22, 38),
        (18, 23, 37),
        (19, 22, 37),
    ]
    fields = [jnp.zeros(shape, dtype=jnp.float32) for shape in shapes]
    state = SimpleNamespace(
        **dict(zip(("ex", "ey", "ez", "hx", "hy", "hz"), fields, strict=True))
    )
    rng = np.random.default_rng(17)
    indices = np.empty((2, 6, 11, 4), dtype=np.int32)
    expected = np.zeros((19, 3, 3), dtype=np.int32)
    for c, shape in enumerate(shapes):
        values = rng.integers(0, np.prod(shape), size=(2, 11, 4), dtype=np.int32)
        values[:, 0, 0] = -1
        values[:, 0, 1] = np.prod(shape)
        indices[:, c] = values
        valid = values[(values >= 0) & (values < np.prod(shape))]
        z, y, x = np.unravel_index(valid, shape)
        expected[z, y // 8, x // 16] = 1
    actual = cuda_runtime._pair_publication_mask(state, (jnp.asarray(indices),))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("loop_kind", ["scan", "fori"])
def test_long_scan_observation_clock_uses_run_origin(monkeypatch, loop_kind):
    """A continuation's entry time is authoritative; optical phase must not drift."""
    program, state, _ = _program_and_state(cpml=False)
    steps = 14570
    dt = np.float32(6.863669437257166e-17)
    origin = np.float32(2.1e-13)
    program = replace(
        program,
        config=replace(
            program.config, num_steps=steps, dt=float(dt), loop_kind=loop_kind
        ),
    )
    state = state._replace(t=jnp.asarray(origin), current_step=jnp.int32(91))

    def identity(state, *_):
        return state

    monkeypatch.setattr(
        "beamz.simulation.execute.update_runtime.select_update_kernel",
        lambda _: SimpleNamespace(
            kind="identity", update_h=identity, update_e=identity
        ),
    )
    # Exercise forward_step's actual observation dispatch at every iteration.
    # Store the phase itself, so correcting only the returned clock cannot pass.
    omega = np.float32(2 * np.pi * 299792458.0 / 1.31e-6)

    def observe(_program, state, _step, t, *_args):
        return state._replace(ex=jnp.full_like(state.ex, jnp.sin(omega * t)))

    monkeypatch.setattr(
        "beamz.simulation.execute.monitor_runtime.update_monitors", observe
    )
    result = build_scan(program)(state, program.coefficients)
    expected_t = np.float32(origin + dt * np.float32(steps))
    np.testing.assert_allclose(result.t, expected_t, rtol=1e-7, atol=0)
    np.testing.assert_allclose(result.ex, np.sin(omega * expected_t), rtol=0, atol=3e-4)
    assert int(result.current_step) == 91 + steps


@pytest.mark.parametrize("cpml", [False, True])
def test_capacity_context_disables_temporal_workspace(cpml):
    from beamz.const import EPS_0, MU_0

    _, state, context = _program_and_state(cpml=cpml)
    coefficients = UpdateCoefficients(
        *(
            jnp.asarray(context.dt / (MU_0 if name.startswith("h_") else EPS_0))
            if "source" in name
            else jnp.asarray(1.0)
            for name in UpdateCoefficients._fields
        )
    )
    regular = cuda_runtime._native_schedule_plan(
        state, context, coefficients, 4, kind="steps"
    )
    capacity = cuda_runtime._native_schedule_plan(
        state, replace(context, low_memory=True), coefficients, 4, kind="steps"
    )
    assert regular.uses_temporal_fields
    assert not capacity.uses_temporal_fields


@pytest.mark.parametrize("backend", ["jax", "cuda_streamed"])
def test_scan_compiler_policy_covers_both_backends(monkeypatch, backend):
    program, _, _ = _program_and_state(cpml=True)
    program = replace(program, config=replace(program.config, backend=backend))
    calls = []

    def jit(function, *, donate_argnums=(), compiler_options=None):
        calls.append((donate_argnums, compiler_options))
        return function

    monkeypatch.setattr("jax.jit", jit)
    build_scan(program, donate_state=True)
    assert calls == [((0,), {"xla_gpu_autotune_level": 0})]


def test_scan_compiler_policy_preserves_older_jax(monkeypatch):
    program, _, _ = _program_and_state(cpml=True)
    program = replace(program, config=replace(program.config, backend="cuda_streamed"))
    calls = []

    def jit(function, *, donate_argnums=()):
        calls.append(donate_argnums)
        return function

    monkeypatch.setattr("jax.jit", jit)
    build_scan(program, donate_state=True)
    assert calls == [(0,)]


@pytest.mark.parametrize("steps", [1, 3])
def test_mstep_degenerate_runs_never_allocate_pair_workspace(monkeypatch, steps):
    from beamz.simulation.cuda import mstep

    program, state, context = _program_and_state(cpml=True)
    program = replace(
        program, config=replace(context.config, backend="cuda_mstep", num_steps=steps)
    )

    def unexpected(*args, **kwargs):
        raise AssertionError("degenerate runs must not build pair queues")

    monkeypatch.setattr(mstep, "build_mstep_plan", unexpected)
    if steps == 1:
        monkeypatch.setattr(mstep, "build_mstep_geometry", unexpected)
    calls = []

    def ordinary(state, ctx, coeffs, nsteps):
        calls.append((ctx.low_memory, nsteps))
        return state

    monkeypatch.setattr("beamz.simulation.cuda.run_steps", ordinary)
    scan = build_scan(program)
    scan(state, program.coefficients)
    assert calls == [(True, steps)]
    assert scan.cuda_schedule_decision["selected"] == "streamed"


@pytest.fixture
def scalar_coefficients():
    return UpdateCoefficients(*(jnp.float32(1) for _ in UpdateCoefficients._fields))


@pytest.mark.parametrize(
    "shape,policy,override,temporal,expected",
    [
        ((256, 256, 256), "auto", None, False, False),
        ((384, 384, 384), "auto", None, False, True),
        ((16, 16, 512), "auto", None, False, False),
        ((256, 256, 256), "speed", None, False, True),
        ((256, 256, 256), "auto", "1", False, True),
        ((384, 384, 384), "auto", "0", False, False),
        ((256, 256, 256), "auto", None, True, True),
    ],
)
def test_auto_cpml_bank_requires_usable_fusion(
    monkeypatch, shape, policy, override, temporal, expected, scalar_coefficients
):
    _, state, ctx = _program_and_state(cpml=True)
    if override is None:
        monkeypatch.delenv("BEAMZ_CUDA_CPML_CORE_FUSION", raising=False)
    else:
        monkeypatch.setenv("BEAMZ_CUDA_CPML_CORE_FUSION", override)
    fields = {
        name: jax.ShapeDtypeStruct(shape, np.float32)
        for name in ("ex", "ey", "ez", "hx", "hy", "hz")
    }
    state = state._replace(**fields)
    ctx = replace(
        ctx,
        config=replace(
            ctx.config,
            cuda_memory_policy=policy,
            cuda_flags=abi.CUDA_TEMPORAL_PAIR if temporal else 0,
        ),
    )
    plan = cuda_runtime._native_schedule_plan(
        state, ctx, scalar_coefficients, 4, kind="steps"
    )
    assert plan.uses_temporal_fields is expected


def test_cpml_bank_core_and_pair_use_distinct_extents(monkeypatch, scalar_coefficients):
    monkeypatch.delenv("BEAMZ_CUDA_CPML_CORE_FUSION", raising=False)
    _, state, ctx = _program_and_state(cpml=True)
    config = replace(ctx.config, cuda_memory_policy="auto", cuda_flags=0)
    large = jax.ShapeDtypeStruct((128, 256, 384), np.float32)
    state = state._replace(ex=large, ey=large, ez=large, hx=large, hy=large, hz=large)

    def choose(flags=0, **changes):
        context = replace(ctx, config=replace(config, cuda_flags=flags))
        return cuda_runtime._native_schedule_plan(
            state._replace(**changes), context, scalar_coefficients, 4, kind="steps"
        )

    core = choose(ey=jax.ShapeDtypeStruct((128, 256, 383), np.float32))
    assert core.flags & abi.NATIVE_SCHEDULE_COMBINED_CPML_CORE
    assert not core.uses_temporal_fields
    bank = choose(hz=jax.ShapeDtypeStruct((4, 256, 384), np.float32))
    assert bank.uses_temporal_fields
    assert not bank.flags & abi.NATIVE_SCHEDULE_COMBINED_CPML_CORE

    padded_pair = abi.CUDA_FIELD_PAD32 | abi.CUDA_TEMPORAL_PAIR
    pair = choose(padded_pair, hx=jax.ShapeDtypeStruct((9, 10, 7), np.float32))
    assert pair.logical_shape == (9, 10, 384)
    assert pair.temporal_steps == 2
    edge = choose(padded_pair, hy=jax.ShapeDtypeStruct((128, 256, 8), np.float32))
    assert edge.uses_temporal_fields and edge.temporal_steps == 1


@pytest.mark.parametrize("phase", ["h", "e"])
def test_dense_damping_uses_general_yee_schedule(phase, scalar_coefficients):
    _, _, ctx = _program_and_state(cpml=False)
    assert cuda_runtime._temporal_yee_supported(ctx, scalar_coefficients, 4)
    coefficients = scalar_coefficients._replace(
        **{f"{phase}_decay_x": jnp.ones((4, 5, 6), dtype=jnp.float32)}
    )
    assert not cuda_runtime._temporal_yee_supported(ctx, coefficients, 4)
