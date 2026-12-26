"""Plan cache-sized wavefronts without approximating the Yee stencil."""

from itertools import pairwise
from typing import NamedTuple

import numpy as np


class Dispatch(NamedTuple):
    pipeline: int
    x: int
    y: int
    z: int
    tx: int
    ty: int
    tz: int
    offset: int = 0
    delta: int = 0


def schedule(ops, shape, planes, pre_e):
    """Shift the internal z cuts down one plane after each complete step.

    H[z] reads E[z+1] and E[z] consumes H[z-1]. A tile can therefore
    take another step up to (but excluding) its previous last plane.
    Source patches and all interpolation taps must remain in a single
    tile for every substep. Pre-E injection requires a global barrier.
    """
    nz, ny, nx = shape
    first, last = (min(planes), max(planes)) if planes else (nz // 2, nz // 2)
    area = nx * ny
    # On M4 a strip of about 56k sites keeps fields and auxiliary state
    # resident. Only the strip carrying sources and observations needs
    # the extra depth-1 planes to cover the full moving aperture.
    # A deep aperture can exceed cache capacity on wider cross sections.
    # Limit its footprint when it would dominate a short guide.
    depth = 16 if area <= 8192 and nz >= 64 and (area <= 6144 or nz >= 160) else 8
    width = min(24, max(2, 56_000 // area))
    aperture = max(width, last - first + depth)
    start = min(first, max(0, (first + last + depth - aperture + 1) // 2))
    stop = min(nz, start + aperture)
    if pre_e or nz <= aperture or area > 32_768 or np.prod(shape) < 175_000:
        return 1, np.asarray(ops, np.uint32)
    cuts = [0, *reversed(range(start, 0, -width)), *range(stop, nz, width), nz]
    result = []
    for left, right in pairwise(cuts):
        for delta in range(depth):
            lo = max(0, left - delta)
            hi = nz if right == nz else right - delta
            if hi <= lo:
                continue
            for op in ops:
                if op.pipeline < 2:
                    result.append(op._replace(z=hi - lo, offset=lo, delta=delta))
                elif left == start:
                    result.append(op._replace(delta=delta))
    return depth, np.asarray(result, np.uint32)


def fused_schedule(
    ops, shape, sites, *, depth=8, group=(16, 8, 4), sites_x=1, launch=()
):
    """Partition the moving grid into a prefix, an I/O box and a suffix.

    For local step t, a site p belongs to q = p + (t,t,t). H needs the
    preceding E at q-1 and q-1+axis. E needs H at q and q-axis. Every
    dependency therefore stays in the tile or comes from an earlier tile
    along at least one axis and no later tile along any other axis. The
    same ordering protects in-place reads from the next write.

    Rectangular tiles sharing a coordinate sum can run concurrently. A
    separate box contains all injections and samples for *every* step.
    Standard half-step dispatches there preserve the source/DFT barriers.
    Coordinates are x, y, z in Metal and z, y, x at the Python boundary.
    """
    dims = np.asarray(shape[::-1], np.int64)
    tx, ty, tz = group
    size = np.array((tx * sites_x, ty, tz), np.int64)
    counts = (dims + depth - 2 + size) // size
    coords = np.indices(tuple(counts[::-1]), dtype=np.int32).reshape(3, -1).T[:, ::-1]
    rank = coords.sum(axis=1)
    if sites:
        points = np.asarray(sites)[:, ::-1]
        lower = points.min(axis=0) // size
        upper = (points.max(axis=0) + depth + size - 1) // size
        # A tile below any low face cannot depend on the I/O box. A tile
        # beyond any high face cannot feed it. Balance incomparable tiles
        # across the two sweeps to avoid long, nearly empty diagonals.
        below = np.any(coords < lower, axis=1)
        above = np.any(coords >= upper, axis=1)
        before = below & (~above | (2 * rank < (lower + upper).sum()))
        after = above & ~before
    else:
        before = np.ones(len(coords), bool)
        after = ~before

    commands = []
    origins = []

    def sweep(mask):
        if not mask.any():
            return
        levels = rank[mask]
        ordered = coords[mask][np.argsort(levels, kind="stable")]
        offset = sum(len(part) for part in origins)
        origins.append(ordered * size)
        for count in np.bincount(levels):
            if count:
                commands.append(Dispatch(4, tx * count, ty, tz, tx, ty, tz, offset))
                offset += count

    sweep(before)
    if sites:
        for t in range(depth):
            start = np.maximum(0, lower * size - t)
            stop = np.minimum(dims, upper * size - t)
            nx, ny, nz = stop - start
            offset = np.ravel_multi_index(tuple(start[::-1]), shape)
            for op in ops:
                if op.pipeline < 2:
                    op = op._replace(x=nx, y=ny, z=nz, offset=offset)
                commands.append(op._replace(delta=t))
    sweep(after)
    tiles = np.zeros((sum(map(len, origins)), 4), dtype=np.uint32)
    if origins:
        tiles[:, :3] = np.concatenate(origins)
        if launch:
            # With zero fields and histories, a complete Yee step can
            # propagate by at most one negative and one positive unit
            # vector. CPML is local. Bound these two distances separately
            # from the source box to the *whole* moving tile trajectory.
            sources = np.asarray(launch)[:, ::-1]
            start = tiles[:, :3].astype(np.int64)
            high = start + size - 1
            low = start - (depth - 1)
            forward = np.maximum(0, low - sources.max(axis=0)).sum(axis=1)
            backward = np.maximum(0, sources.min(axis=0) - high).sum(axis=1)
            # At substep t the high corner moves down by t, so any
            # nonzero backward distance grows by at least t as well.
            tiles[:, 3] = np.maximum(0, np.maximum(forward - depth, backward - 1))
    return depth, np.asarray(commands, np.uint32), tiles
