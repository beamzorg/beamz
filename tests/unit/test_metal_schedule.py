"""Portable dependency checks for the Metal dispatch schedule."""

import sys

import numpy as np
import pytest

from beamz.simulation.backend import normalize_execution_request, resolve_backend
from beamz.simulation.metal.schedule import Dispatch, schedule


@pytest.mark.parametrize(
    ("shape", "planes"),
    [
        ((160, 48, 96), {74, 84}),
        ((96, 64, 128), {0, 6}),
        ((49, 65, 129), {38, 48}),
        ((64, 96, 256), {29, 35}),
        ((128, 64, 128), {1, 126}),
    ],
)
def test_every_yee_read_sees_the_correct_half_step(shape, planes):
    nz, ny, nx = shape
    ops = [Dispatch(i, nx, ny, nz, 32, 2, 1) for i in (0, 1, 3)]
    depth, commands = schedule(ops, shape, planes, False)
    electric = np.zeros(nz, int)
    magnetic = np.zeros(nz, int)
    observations = []
    for pipeline, _, _, size, _, _, _, offset, delta in commands.tolist():
        end = offset + size
        if pipeline == 0:
            assert np.all(electric[offset : end + 1] == delta)
            assert np.all(magnetic[offset:end] == delta)
            magnetic[offset:end] += 1
        elif pipeline == 1:
            assert np.all(magnetic[max(0, offset - 1) : end] == delta + 1)
            assert np.all(electric[offset:end] == delta)
            electric[offset:end] += 1
        else:
            assert np.all(electric[list(planes)] == delta + 1)
            assert np.all(magnetic[list(planes)] == delta + 1)
            observations.append(delta)
    assert observations == list(range(depth))
    assert np.all(electric == depth)
    assert np.all(magnetic == depth)


def test_metal_is_explicit_and_never_uses_cuda_schedules():
    assert normalize_execution_request("Metal", None, 1) == ("metal", "auto", 1)
    with pytest.raises(ValueError, match="CUDA schedules"):
        normalize_execution_request("metal", "mstep", 1)
    if sys.platform != "darwin":
        with pytest.raises(RuntimeError, match="macOS"):
            resolve_backend("metal")


def test_reject_unsupported_request_before_loading_metal():
    from beamz import Periodic
    from tests.performance.cuda_workload import build_simulation

    sim = build_simulation((39, 49, 79), 33, pml=8)
    sim = sim.updated_copy(boundaries=(Periodic(),))
    with pytest.raises(ValueError, match="without periodic"):
        sim.differentiable(backend="metal")


@pytest.mark.parametrize(
    "sites", [[], [(7, 9, 8), (9, 12, 14)], [(0, 3, 5), (18, 19, 13)]]
)
@pytest.mark.parametrize("steps,reverse", [(5, False), (3, True)])
@pytest.mark.parametrize("sites_x", [1, 2])
def test_fused_diagonals_preserve_yee_dependencies(sites, steps, reverse, sites_x):
    from beamz.simulation.metal.schedule import fused_schedule

    shape = (19, 20, 23)
    ops = [
        Dispatch(i, *shape[::-1], 4, 2, 1) for i in ((0, 2, 1, 3) if sites else (0, 1))
    ]
    depth, commands, tiles = fused_schedule(
        ops, shape, sites, depth=5, group=(4, 4, 4), sites_x=sites_x
    )
    h, e = np.zeros(shape, int), np.zeros(shape, int)
    events = []

    def advance(phase, t, lo, hi):
        if np.any(hi <= lo):
            return
        target, source = (h, e) if phase == 0 else (e, h)
        indices = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
        assert np.all(target[indices] == t)
        assert np.all(source[indices] == t + phase)
        for axis in range(3):
            edge = lo[axis] - 1 if phase else hi[axis]
            if 0 <= edge < shape[axis]:
                face = list(indices)
                face[axis] = edge
                assert np.all(source[tuple(face)] == t + phase)
        target[indices] += 1

    for pipeline, x, y, z, tx, ty, tz, offset, delta in commands.tolist():
        if delta >= steps:
            continue
        if pipeline == 4:
            groups = tiles[offset : offset + x // tx]
            for group in groups[::-1] if reverse else groups:
                start = group[:3][::-1].astype(int)
                for t in range(min(steps, depth)):
                    low = np.maximum(0, start - t)
                    high = np.minimum(shape, start + (tz, ty, tx * sites_x) - t)
                    advance(0, t, low, high)
                    advance(1, t, low, high)
        elif pipeline < 2:
            low = np.array(np.unravel_index(offset, shape))
            advance(pipeline, delta, low, low + (z, y, x))
        else:
            for site in sites:
                assert h[site] == delta + 1
                assert e[site] == delta + int(pipeline == 3)
            events.append((delta, pipeline))
    assert np.all(h == steps)
    assert np.all(e == steps)
    assert events == [(t, op) for t in range(steps) for op in (2, 3) if sites]


@pytest.mark.parametrize("source", [(0, 0, 0), (12, 14, 15), (22, 23, 24)])
def test_skipped_tiles_are_outside_discrete_domain_of_dependence(source):
    from beamz.simulation.metal.schedule import fused_schedule

    shape = (23, 24, 25)
    ops = [Dispatch(i, *shape[::-1], 4, 2, 1) for i in (0, 1)]
    depth, _, tiles = fused_schedule(
        ops, shape, [source], depth=5, group=(2, 4, 4), sites_x=2, launch=[source]
    )
    starts = tiles[:, :3].astype(int)[:, ::-1]
    earliest = tiles[:, 3]
    assert np.any(earliest > 2 * depth)
    # Propagate Boolean support one half-step at a time, independently
    # of the distance formula used by the scheduler.
    e = np.zeros(shape, bool)
    h = np.zeros_like(e)
    e[source] = True
    for step in range(int(earliest.max()) + depth):
        h |= e
        for axis in range(3):
            np.moveaxis(h, axis, 0)[:-1] |= np.moveaxis(e, axis, 0)[1:]
        e |= h
        for axis in range(3):
            np.moveaxis(e, axis, 0)[1:] |= np.moveaxis(h, axis, 0)[:-1]
        t = step % depth
        for corner in starts[earliest > step - t]:
            box = tuple(slice(max(0, v - t), max(0, v - t + 4)) for v in corner)
            assert not e[box].any()
