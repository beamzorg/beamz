from __future__ import annotations

from typing import Any

import numpy as np

from beamz.devices.monitors.compiler import vector_dft_only
from beamz.simulation.compile.resources import _cuda_abi as abi

from ._contracts import _FIELDS, _YEE


class _Unsupported(ValueError):
    pass


_STORAGE_AXES = (0, 1, 2)


def _validate(program: Any = "", ctx: Any = "", *, native_effects: bool = False) -> None:
    if (not native_effects and program.coefficients.e_inverse_offdiagonal.size or
        program.dispersion is not None and (
            program.dispersion.regions
            or program.dispersion.interfaces
            or program.dispersion.anisotropic
        )):
        raise _Unsupported("tensor/dispersive physics uses the CUDA interoperability binding")
    if any(getattr(program.grid, name.capitalize()).dtype != np.dtype("float32") for name in _FIELDS):
        raise _Unsupported("non-FP32 fields use the CUDA interoperability binding")
    if program.sharding.layout.enabled: raise _Unsupported("Shared traced compiler requires an unsharded simulation")
    if any(
        (m.accumulate_power or m.accumulate_frequency) if native_effects else not vector_dft_only(m)
        for m in program.monitors
    ):
        raise _Unsupported("Shared traced compiler admits field/flux DFT monitors; time recorders require another lowering")
    if isinstance(ctx, str): return

    if program.config.cuda_storage_axes != _STORAGE_AXES:
        raise _Unsupported("Native compiler currently requires canonical physical storage")
    if not native_effects and any(rest for _,rest in ctx.source_batches.values()):
        raise _Unsupported("Native compiler requires batched slab/volume sources")


def _effect_restriction(module, packet, effects, chunk, depth):
    """Return the highest-priority reason a captured session needs ordinary execution."""
    tensor, scatters, recorders = effects
    if recorders:
        if not getattr(module, "compiled_temporal_recorders", False):
            return "installed CUDA component requires ordinary execution for field recorders"
        if chunk < depth:
            return f"field recorder staging cannot fit a {depth}-step temporal block"
    if tensor and not getattr(module, "compiled_temporal_tensor", False):
        return "off-diagonal electric tensors require ordinary execution"
    if not getattr(module, "compiled_temporal_sources", False):
        if scatters:
            return "irregular sources require ordinary execution"
        slots = packet._layout.source_slots(abi.SOURCE_GROUP_COEFFICIENTS_INPUT)
        mask = int(packet.attributes["coincident_source_group_mask"])
        if any(packet.arguments[slot].shape[0] > 1 and not mask & (1 << index) for index, slot in enumerate(slots)):
            return "noncoincident sources require ordinary execution"
    if not getattr(module, "compiled_temporal_boundary_widths", False):
        if packet.attributes["boundary_code"] != 12 << 8:
            return "temporal execution requires symmetric CPML12 without PEC"
        if any(min(packet._buffer(name).shape) <= 24 for name in _FIELDS):
            return "temporal execution requires a positive interior beyond CPML12"
    return ""


def _packet_restriction(inputs, layout, module, reason):
    pre_e = layout.source_slots(abi.SOURCE_GROUP_COEFFICIENTS_INPUT)[:3]
    if not getattr(module, "compiled_temporal_sources", False) and any(inputs[slot].shape[0] for slot in pre_e):
        return "pre-electric sources require ordinary execution"
    if layout is _YEE and not getattr(module, "compiled_temporal_boundary_widths", False):
        return "temporal execution requires CPML12"
    if reason or getattr(module, "compiled_temporal_diagonal_materials", False):
        return reason
    if any(value.shape for value in inputs[abi.FIELD_COUNT:2 * abi.FIELD_COUNT]):
        return "spatial magnetic coefficients require ordinary execution"
    if any(inputs[layout.inputs[f"e_source_{axis}"]].dtype != np.int32 for axis in "xyz"):
        return "dense electric coefficients require ordinary execution"
    return ""
