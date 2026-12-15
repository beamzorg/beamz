"""Whole-column two-step scheduling, derived from the tiling in PR #308.

The numerical operations remain in the CUDA Yee primitives. This module only
proves which cells can advance twice and which intermediate cells must exist.
Tiles are 16x32; eligibility and scratch allocation use 8x16 quadrants.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np

from beamz.simulation.compile.backend import CudaBackendUnavailable
from beamz.simulation.cuda.engine._contracts import _FIELDS

TILE_Y, TILE_X = 16, 32
QUAD_Y, QUAD_X = TILE_Y // 2, TILE_X // 2
_QUAD_BITS = np.array(((1, 2), (4, 8)), np.int32)
_PLAN_CACHE = OrderedDict()
_PLAN_LOCK = threading.RLock()
_PLAN_CACHE_BYTES = 256 << 20


@dataclass(frozen=True)
class MstepGeometry:
    shape: tuple[int, int, int]
    bounds: np.ndarray
    core_masks: np.ndarray
    core_cells: int

    def summary(self):
        return {
            "core_fraction": self.core_cells / int(np.prod(self.shape)),
            "active_tiles": int(np.count_nonzero(self.core_masks)),
            "column_depth": max(0, int(self.bounds[1] - self.bounds[0])),
            "owned_quadrants": sum(
                int(np.count_nonzero(self.core_masks & bit)) for bit in _QUAD_BITS.flat
            ),
        }


@dataclass(frozen=True)
class MstepPlan(MstepGeometry):
    slots: np.ndarray
    first_cells: np.ndarray
    edge_cells: np.ndarray
    scratch_cells: int
    _allocation: tuple[str, int] | None = None

    @property
    def allocation(self):
        from beamz.simulation.cuda.runtime.capabilities import mstep_allocation_contract

        return self._allocation or mstep_allocation_contract(self.scratch_cells)

    @property
    def nbytes(self):
        return sum(array.nbytes for array in _plan_arrays(self))

    def summary(self):
        return {
            **super().summary(),
            "schedule": "cuda_mstep",
            "tile": (TILE_Y, TILE_X),
            "temporal_steps": 2,
            "first_step_cells": self.first_cells.size,
            "edge_cells": self.edge_cells.size,
            "scratch_bytes": 6 * self.scratch_cells * 4,
            "plan_bytes": self.nbytes,
        }


def build_mstep_geometry(field_shapes, cpml, groups):
    """Prove column eligibility before allocating any intermediate queues."""
    shape = tuple(map(max, zip(*field_shapes, strict=True)))
    nz, ny, nx = shape
    if int(np.prod(shape)) >= np.iinfo(np.int32).max:
        raise CudaBackendUnavailable("cuda_mstep cell indices exceed int32")
    # Include both quadrants of each tile, including the final partial tile.
    nq_y, nq_x = 2 * ((ny + TILE_Y - 1) // TILE_Y), 2 * ((nx + TILE_X - 1) // TILE_X)
    low = np.ones(3, dtype=int)
    high = np.asarray(shape) - 3
    for term in (*cpml.h_terms, *cpml.e_terms):
        axis = int(term.axis)
        low[axis] = max(low[axis], int(term.slab.low))
        if term.slab.high:
            size = field_shapes[_FIELDS.index(term.component.lower())][axis]
            high[axis] = min(high[axis], size - int(term.slab.high) - 1)
    zb, zt = int(low[0] + 2), int(high[0])
    # A two-cell halo must fit inside the uniform region and avoid all sources.
    step = np.asarray((QUAD_Y, QUAD_X))
    start = (low[1:] + 2 + step - 1) // step
    stop = (high[1:] - 1) // step
    core = np.zeros((nq_y, nq_x), bool)
    if zt - zb >= 4 and np.all(stop > start):
        core[start[0] : stop[0], start[1] : stop[1]] = True
        for group in groups:
            if group is None:
                continue
            starts = np.asarray(group.starts, dtype=np.int64).reshape(-1, 3)
            ends = starts + group.coeffs.shape[1:]
            active = ((ends > 0) & (starts < shape)).all(axis=1)
            lower = np.maximum(0, (starts[active, 1:] - 2) // step)
            upper = (ends[active, 1:] + 2 + step - 1) // step
            for (y, x), (yy, xx) in zip(lower, upper, strict=True):
                core[y:yy, x:xx] = False
    masks = sum(core[y::2, x::2] * bit for (y, x), bit in np.ndenumerate(_QUAD_BITS))
    cells = int(core.sum()) * QUAD_Y * QUAD_X * max(0, zt - zb)
    return MstepGeometry(
        shape, np.asarray((zb, zt), np.int32), np.asarray(masks, np.int32), cells
    )


def _index_token(values):
    indices = np.ascontiguousarray(values)
    return indices.shape, indices.dtype.str, hashlib.sha256(indices.data).digest()


def build_mstep_plan(
    field_shapes, cpml, groups, monitor_indices=None, *, _geometry=None
):
    """Reuse dependency plans when only execution settings or values change."""
    key = (
        tuple(field_shapes),
        tuple(
            (t.axis, t.component, t.slab.low, t.slab.high)
            for t in (*cpml.h_terms, *cpml.e_terms)
        ),
        tuple(
            None if group is None else (group.coeffs.shape, _index_token(group.starts))
            for group in groups
        ),
        None if monitor_indices is None else _index_token(monitor_indices),
    )
    with _PLAN_LOCK:
        if key in _PLAN_CACHE:
            _PLAN_CACHE.move_to_end(key)
            return _PLAN_CACHE[key]
    geometry = _geometry or build_mstep_geometry(field_shapes, cpml, groups)
    # A one-cell Chebyshev margin supplies first-step E at positive
    # neighbours and its H inputs at negative neighbours. Monitors request
    # additional cells, while source columns already exclude their halo.
    from scipy.ndimage import maximum_filter

    nz, ny, nx = shape = geometry.shape
    plane = ny * nx
    zb, zt = map(int, geometry.bounds)
    masks = geometry.core_masks
    nq_y, nq_x = masks.shape[0] * 2, masks.shape[1] * 2
    # Split the four quadrant bits into their physical 2x2 arrangement.
    edge_quads = ((masks[:, None, :, None] & _QUAD_BITS[:, None, :]) == 0).reshape(
        nq_y, nq_x
    )
    edge_xy = np.repeat(np.repeat(edge_quads, QUAD_Y, axis=0), QUAD_X, axis=1)[:ny, :nx]
    first_xy = maximum_filter(edge_xy, size=3, mode="constant", cval=1)
    # DFT gathers use E,H order. Map each sample and its three negative
    # neighbours into the common volume before grouping them by plane.
    requests = []
    if monitor_indices is not None:
        for c, dims in enumerate((*field_shapes[3:], *field_shapes[:3])):
            indices = np.asarray(monitor_indices)[:, c].ravel()
            indices = np.unique(indices[(indices >= 0) & (indices < np.prod(dims))])
            coords = np.unravel_index(indices, dims)
            rows = np.ravel_multi_index(coords, shape).astype(np.int32)
            requests.append(rows)
            for position, stride in zip(coords, (plane, nx, 1), strict=True):
                requests.append(rows[position > 0] - stride)
    watched = np.unique(np.concatenate(requests)) if requests else np.empty(0, np.int32)
    # Full planes and the shell already supply these requests.
    watched = watched[
        watched.searchsorted((zb + 1) * plane) : watched.searchsorted((zt - 1) * plane)
    ]
    watched = watched[np.logical_not(first_xy.ravel()[watched % plane])]
    cuts = watched.searchsorted(np.arange(nz + 1) * plane)
    all_xy = np.arange(plane, dtype=np.int32)

    # Outer planes are full. Interior planes omit exactly their owned columns.
    edge_rows = np.flatnonzero(edge_xy).astype(np.int32)
    shell_rows = np.flatnonzero(first_xy).astype(np.int32)
    del requests, edge_xy, first_xy
    edge = np.empty(nz * plane - geometry.core_cells, np.int32)
    omitted = max(0, zt - zb - 2) * (plane - shell_rows.size)
    first = np.empty(nz * plane - omitted + watched.size, np.int32)
    # A one-cell margin touches every quadrant adjacent to an edge quadrant.
    # Exclude storage padding but retain any partially occupied quadrant.
    slots = np.zeros((nz, nq_y, nq_x), np.int32)
    slots[:, : (ny + QUAD_Y - 1) // QUAD_Y, : (nx + QUAD_X - 1) // QUAD_X] = 1
    slots[zb + 1 : zt - 1] &= np.asarray(
        maximum_filter(edge_quads, size=3, mode="constant", cval=1), bool
    )
    first_start = edge_start = 0
    for z in range(nz):
        offset = z * plane
        boundary = edge_rows if zb <= z < zt else all_xy
        rows = shell_rows if zb < z < zt - 1 else all_xy
        if cuts[z] != cuts[z + 1]:
            extra = watched[cuts[z] : cuts[z + 1]] - offset
            y, x = np.divmod(extra, nx)
            slots[z, y // QUAD_Y, x // QUAD_X] = 1
            rows = np.concatenate((rows, extra))
            rows.sort()
        np.add(boundary, offset, out=edge[edge_start : edge_start + boundary.size])
        np.add(rows, offset, out=first[first_start : first_start + rows.size])
        edge_start += boundary.size
        first_start += rows.size
    # Number active slots in the same C order as the first-step queue.
    missing = slots == 0
    np.cumsum(slots, dtype=np.int32, out=slots.ravel())
    slot_count = int(slots.flat[-1]) if slots.size else 0
    slots -= 1
    # Missing intermediate cells map to one initialized spare quadrant. Values
    # from it may feed discarded edge calculations, never an owned result.
    slots[missing] = slot_count
    scratch = (slot_count + 1) * QUAD_Y * QUAD_X
    if scratch >= np.iinfo(np.int32).max:
        raise CudaBackendUnavailable("cuda_mstep scratch offsets exceed int32")
    plan = MstepPlan(
        shape, geometry.bounds, masks, geometry.core_cells, slots, first, edge, scratch
    )
    for array in _plan_arrays(plan):
        array.setflags(write=False)
    with _PLAN_LOCK:
        if plan.nbytes <= _PLAN_CACHE_BYTES:
            _PLAN_CACHE[key] = plan
            while (
                len(_PLAN_CACHE) > 2
                or sum(entry.nbytes for entry in _PLAN_CACHE.values())
                > _PLAN_CACHE_BYTES
            ):
                _PLAN_CACHE.popitem(last=False)
    return plan


def run_mstep(
    state,
    ctx,
    coeffs,
    groups,
    packed_monitors,
    plan,
    nsteps,
    *,
    observation_origin,
    observation_step_offset,
    plan_buffers=None,
):
    """Lower the shared CUDA program with compact intermediate field storage."""
    import jax.numpy as jnp

    from beamz.simulation.cuda import runtime as rt

    if nsteps < 2 or not plan.core_cells:
        # Ordinary execution has no pair workspace, including a one-step tail
        # after native chunks. Force the shared in-place program here.
        return rt.run_native_steps(
            state,
            replace(ctx, low_memory=True),
            coeffs,
            groups,
            packed_monitors,
            nsteps,
            observation_origin=observation_origin,
            observation_step_offset=observation_step_offset,
        )
    fields = rt._fields(state)
    if any(f.dtype != jnp.float32 for f in fields):
        raise CudaBackendUnavailable("cuda_mstep requires float32 fields")
    launch = rt._graph_io(state, ctx, coeffs)
    final = launch.inout(map(jnp.empty_like, fields))
    target, scratch_cells = plan.allocation
    launch.inout(jnp.zeros((scratch_cells,), jnp.float32) for _ in fields)
    launch.arguments.extend(rt._source_group_arguments(groups))
    monitor_start = len(launch.banks)
    count = rt._add_monitors(
        launch, state, packed_monitors, observation_origin, observation_step_offset
    )
    buffers = (
        map(jnp.asarray, _plan_arrays(plan)) if plan_buffers is None else plan_buffers
    )
    launch.arguments.extend(buffers)
    attributes = rt._mstep_attributes(
        ctx, coeffs, nsteps, count, rt._source_group_masks(groups)
    )
    outputs = launch.call(target, attributes)
    bank = final.start if (nsteps // 2) % 2 else 0
    dft = monitor_start if count else None
    return rt._finish_graph(
        state, outputs, ctx.boundary.cpml.enabled, dft, field_start=bank
    )


def _plan_arrays(plan):
    return (plan.bounds, plan.core_masks, plan.slots, plan.first_cells, plan.edge_cells)


class _BoundPlan:
    """Keep plan values out of compiled code while preserving the two-input API."""

    def __init__(self, executable, buffers):
        self.executable, self.buffers = executable, buffers

    def __call__(self, state, coefficients):
        return self.executable(state, coefficients, None, self.buffers)

    def lower(self, state, coefficients):
        return _BoundPlanLowered(
            self.executable.lower(state, coefficients, None, self.buffers), self.buffers
        )

    def __getattr__(self, name):
        return getattr(self.executable, name)


class _BoundPlanLowered:
    def __init__(self, lowered, buffers):
        self.lowered, self.buffers = lowered, buffers

    def compile(self, *args, **kwargs):
        return _BoundPlan(self.lowered.compile(*args, **kwargs), self.buffers)

    def __getattr__(self, name):
        return getattr(self.lowered, name)


def bind_plan_buffers(scan, plan):
    import jax

    buffers = jax.device_put(_plan_arrays(plan))
    # Include the one-time upload in preparation, not the first execution.
    jax.block_until_ready(buffers)
    return _BoundPlan(scan, buffers)
