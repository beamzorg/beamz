"""Cacheable experimental launch choices for the shared two-step planner."""

from beamz.simulation.compile.backend import _cuda_choice
from beamz.simulation.compile.resources import _cuda_abi as abi

TILES = {
    "16x32": 0,
    "8x32": abi.CUDA_MSTEP_TILE8X32,
    "8x16": abi.CUDA_MSTEP_TILE8X16,
    "16x16": abi.CUDA_MSTEP_TILE16X16,
}
SEGMENTS = {
    "whole": 0,
    "32": abi.CUDA_MSTEP_SEGMENT32,
    "64": abi.CUDA_MSTEP_SEGMENT64,
    "128": abi.CUDA_MSTEP_SEGMENT128,
    "256": abi.CUDA_MSTEP_SEGMENT256,
}
VARIANT_FLAGS = sum(TILES.values()) | sum(SEGMENTS.values())
ALLOWED_FLAGS = abi.CUDA_GRAPH_CACHE | VARIANT_FLAGS


def variant_flags_from_env():
    tile = _cuda_choice("BEAMZ_CUDA_MSTEP_TILE", TILES, "16x32", join=" or ")
    segment = _cuda_choice("BEAMZ_CUDA_MSTEP_SEGMENT", SEGMENTS, "whole", join=" or ")
    return tile | segment


def variant_summary(flags):
    tiles = [name for name, bit in TILES.items() if bit and flags & bit]
    segments = [name for name, bit in SEGMENTS.items() if bit and flags & bit]
    if len(tiles) > 1 or len(segments) > 1:
        raise ValueError("Conflicting mstep tile or segment flags")
    tile = tiles[0] if tiles else "16x32"
    segment = int(segments[0]) if segments else 0
    return {"tile": tuple(map(int, tile.split("x"))), "column_segment": segment}
