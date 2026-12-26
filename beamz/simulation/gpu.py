"""Host-side source and monitor geometry shared by CUDA and Metal."""

from math import prod

import numpy as np


def source_indices(spec, shape, index_dtype):
    """Expand only the indexed source points, without a dense coordinate grid."""
    flat = np.asarray(0, dtype=index_dtype)
    for axis, coordinates in enumerate(
        np.indices(shape, dtype=index_dtype, sparse=True)
    ):
        local = np.broadcast_to(coordinates, shape)[spec.index]
        flat = flat + local * index_dtype(prod(shape[axis + 1 :]))
    coefficients = np.broadcast_to(np.asarray(spec.coeff, np.float32), flat.shape)
    return flat.ravel(), coefficients.ravel()


def dft_gathers(monitor, *, dense=False):
    """Preserve the compiler's component, sample and interpolation order."""
    for c, (indices, weights) in enumerate(
        zip(monitor.dft_flat_idx, monitor.dft_weights, strict=True)
    ):
        if not dense and (
            not monitor.dft_component_mask[c] or not monitor.dft_point_count
        ):
            continue
        if not dense and indices.shape[0] != monitor.dft_point_count:
            raise ValueError("DFT gather does not cover its monitor points")
        yield c, indices, weights


def recorder_channels(monitors):
    for spec in monitors:
        if spec.recorder_index < 0:
            continue
        for component, sign, index, indices, weights in zip(
            spec.canonical_components,
            spec.component_signs,
            spec.field_buffer_indices,
            spec.field_interp_flat_idx,
            spec.field_interp_weights,
            strict=True,
        ):
            yield (
                component.lower(),
                int(spec.record_interval),
                sign,
                index,
                indices,
                weights,
            )
