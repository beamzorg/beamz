"""Verify the host side of the Metal ABI on machines without a GPU."""

import ctypes as ct
from types import SimpleNamespace

import numpy as np
import pytest

from beamz.simulation.metal import driver
from tests.performance.cuda_workload import build_simulation


@pytest.mark.parametrize("schedule,depth", [("fused", 8), ("split", 16)])
def test_metal_buffer_layout_and_checkpoint(monkeypatch, schedule, depth):
    # Replace only the native library. Use real packing, dispatches and decoding.
    buffers, calls = {}, []

    def allocate(pipeline, size, contents):
        memory = ct.create_string_buffer(size)
        handle = ct.addressof(memory)
        buffers[handle] = memory
        ct.cast(contents, ct.POINTER(ct.c_void_p))[0] = handle
        return handle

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

    library = SimpleNamespace(
        bz_compile=lambda source, error: 1,
        bz_release=lambda handle: buffers.pop(handle, None),
        bz_alloc=allocate,
        bz_run=submit,
    )
    monkeypatch.setattr(driver, "driver", lambda: library)
    monkeypatch.setenv("BEAMZ_METAL_SCHEDULE", schedule)
    driver.compile_pipeline.cache_clear()
    try:
        sim = build_simulation((79, 47, 95), 37, pml=8, monitor_type="mode")
        first = sim.advance(backend="metal", num_steps=17, performance=False).state
        histories = tuple(
            np.full_like(v, i + 1) for i, v in enumerate(first.cpml_psi_h_terms)
        )
        state = first._replace(cpml_psi_h_terms=histories)
        end = sim.advance(backend="metal", state=state, performance=False).state
    finally:
        driver.compile_pipeline.cache_clear()

    assert calls == [(0, 17), (17, 20)]
    np.testing.assert_array_equal([v[0, 0, 0] for v in first[:6]], np.arange(6))
    np.testing.assert_array_equal([v[0, 0, 0] for v in end[:6]], np.arange(6) + 17)
    for actual, expected in zip(end.cpml_psi_h_terms, histories, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert (end.dft_vec_re[0], end.dft_vec_im[0]) == (3, -4)
    np.testing.assert_array_equal(end.dft_weight_sum, np.full(6, 37))
