"""Native streamed-CUDA corrections for tensor permeability and tensor-pole media.

Each tensor-pole region takes two ``beamz_cuda_tensor_media`` launches per
half-step: the pole advance, then the inverse-background correction applied in
place to the field box. They reproduce
:meth:`beamz.simulation.anisotropic.TensorPolarizationRegion.advance` and
``apply_tensor_operator`` exactly, up to float32 rounding order. The inverse
launch also maps full static tensors (non-symmetric eps or mu, conductivity
tensors) through their antisymmetric cross terms. For CCPR regions
(:mod:`beamz.simulation.ccpr`) the pole launch also applies the explicit half
``k r`` of the centred ``B`` term, ``k = (dt / (2 d)) B`` and ``r`` the
previous field change, and a third launch adds the implicit half
``k (E^{n+1} - E^n)`` to the pole state.
"""

from __future__ import annotations

from itertools import chain

import jax.numpy as jnp
import numpy as np

from beamz.lattice import _YeeWindow
from beamz.simulation.compile.backend import CUDA_ABI_VERSION
from beamz.simulation.compile.resources import _cuda_abi as abi
from beamz.simulation.cuda.runtime import _Launch

_OP_POLE = 0
_OP_INVERSE = 1
_OP_EDOT = 2


def _empty():
    return jnp.zeros((0,), dtype=jnp.float32)


def supports(box, dtype) -> bool:
    """Whether a box runs natively: 3D, float32, and without periodic seams."""
    return (
        len(box.components) == 3 and not box.seams and jnp.dtype(dtype) == jnp.float32
    )


def _attributes(box, *, op, coupled, poles=0, sign=0.0):
    window = _YeeWindow(box.cell_slices)
    return {
        "abi_version": np.int32(CUDA_ABI_VERSION),
        "op": np.int32(op),
        "family": np.int32(0 if box.family == "E" else 1),
        "coupled": np.int32(coupled),
        "poles": np.int32(poles),
        **{f"cells_{a}": np.int32(n) for a, n in zip("zyx", window.shape, strict=True)},
        **{
            f"origin_{a}": np.int32(n)
            for a, n in zip("zyx", window.origin, strict=True)
        },
        "sign": np.float32(sign),
    }


def _widths(box):
    """Cell widths in storage order (z, y, x); empty for uniform axes."""
    if box.widths is None:
        return (_empty(),) * 3
    return tuple(map(_optional_f32, reversed(box.widths)))


def _f32(value, shape):
    return jnp.broadcast_to(jnp.asarray(value, jnp.float32), shape)


def _components(box, values, *prefix):
    return tuple(
        _f32(v, (*prefix, *shape)) for v, shape in zip(values, box.shapes, strict=True)
    )


def _optional_f32(values):
    return _empty() if values is None else jnp.asarray(values, jnp.float32)


def advance_poles(region, old_fields, flat):
    """Native ``region.advance``: (site delta, new pole state).

    For CCPR regions ``flat`` ends with the previous field change ``r``.
    """
    box = region.box
    poles = int(np.shape(region.c1)[0])
    edot = getattr(region, "edot_diagonal", ())
    if edot:
        explicit = (
            *_components(box, flat[6:9]),
            *_components(box, edot, poles),
            _optional_f32(region.edot_offdiagonal),
        )
    else:
        explicit = (_empty(),) * 7
    fields = _components(box, old_fields)
    launch = _Launch([*fields, *_widths(box)], [])
    launch.arguments.extend(
        jnp.asarray(c, jnp.float32).reshape(-1) for c in (region.c1, region.c2)
    )
    launch.arguments.extend(_components(box, region.diagonal, poles))
    launch.arguments.append(_optional_f32(region.offdiagonal))
    # The flat state interleaves (current, previous) per component.
    launch.inout((*flat[0:6:2], *flat[1:6:2]))
    launch.arguments.extend(explicit)
    attrs = _attributes(
        box, op=_OP_POLE, coupled=region.offdiagonal is not None, poles=poles
    )
    outputs = launch.call(abi.CUDA_TENSOR_MEDIA_TARGET, attrs, extra=fields)
    pairs = zip(outputs[:3], outputs[3:6], strict=True)
    return tuple(outputs[6:9]), tuple(chain.from_iterable(pairs))


def apply_inverse(state, box, inverse, source, *, base=None, sign):
    """``field = (base or field) + sign * Inv(source)`` on the box, in place.

    ``inverse`` may carry antisymmetric cross terms (``inverse.skew``).
    """
    names = tuple(c.lower() for c in box.components)
    launch = _Launch([], [])
    launch.inout(getattr(state, name) for name in names)
    base = (_empty(),) * 3 if base is None else _components(box, base)
    launch.arguments.extend((*_components(box, source), *base, *_widths(box)))
    launch.arguments.extend(_components(box, inverse.diagonal))
    launch.arguments.extend(map(_optional_f32, (inverse.offdiagonal, inverse.skew)))
    attrs = _attributes(
        box, op=_OP_INVERSE, coupled=inverse.offdiagonal is not None, sign=sign
    )
    outputs = launch.call(abi.CUDA_TENSOR_MEDIA_TARGET, attrs)
    return state._replace(**dict(zip(names, outputs, strict=True)))


def add_edot(region, change, flat):
    """Native CCPR update ``p += (dt / d) B change`` per pole; returns the flat state."""
    box = region.box
    poles = int(np.shape(region.c1)[0])
    launch = _Launch([*_components(box, change), *_widths(box)], [])
    launch.arguments.extend(_components(box, region.edot_diagonal, poles))
    launch.arguments.append(_optional_f32(region.edot_offdiagonal))
    launch.inout(flat[0::2])
    attrs = _attributes(
        box, op=_OP_EDOT, coupled=region.edot_offdiagonal is not None, poles=poles
    )
    outputs = launch.call(abi.CUDA_TENSOR_MEDIA_TARGET, attrs)
    return tuple(chain.from_iterable(zip(outputs, flat[1::2], strict=True)))
