"""Lossless electric constitutive coefficients used by propagation and ports."""

from __future__ import annotations

from functools import partial

import jax.numpy as jnp
import numpy as np

from beamz.const import EPS_0
from beamz.lattice import _TENSOR, _axis_index, component_axis_offsets_3d

_PAIR = {(0, 1): 0, (0, 2): 1, (1, 2): 2}
_as_material = partial(jnp.asarray, dtype=jnp.float32)


def inverse_permittivity_components(values, xp=np):
    """Invert packed (xx, yy, zz, xy, xz, yz) tensors; components are trailing.

    ``xp`` selects the array module; pass ``jax.numpy`` to trace the inverse.
    """
    return _inverse_at(values, None, xp)


def _inverse_at(values, support, xp=np):
    """Form only the cofactors used on this support, or all six for a full inverse."""
    packed = xp.asarray(values)
    if packed.shape[0] != 6:
        raise ValueError("Full electric constitutive support requires six components")
    xx, yy, zz, xy, xz, yz = packed
    determinant = (
        xx * yy * zz + 2.0 * xy * xz * yz - xx * yz * yz - yy * xz * xz - zz * xy * xy
    )
    minors = ((yy, zz, yz), (xx, zz, xz), (xx, yy, xy))
    if support not in (None, "Node", "Cell"):
        left, right, cross = minors[_axis_index(support)]
        return xp.asarray((left * right - cross * cross) / determinant)
    cofactors = (xz * yz - xy * zz, xy * yz - xz * yy, xy * xz - xx * yz)
    if support is None:
        diagonal = tuple(left * right - cross * cross for left, right, cross in minors)
        cofactors = diagonal + cofactors
    return xp.stack(cofactors, axis=-1) / determinant[..., None]


def _lossless_coefficients(tensors, family, shared):
    def inverse(component):
        values = tensors[_TENSOR[component]]
        if family == "H":
            values = expand_packed(values)
        return _inverse_at(values, component)

    return tuple(inverse(family + axis) for axis in "xyz"), inverse(shared)


def electric_tensor_coefficients(tensors):
    """Return E-site inverse diagonals and shared-node inverse cross terms."""
    return _lossless_coefficients(tensors, "E", "Node")


def magnetic_tensor_coefficients(tensors):
    """Return H-site inverse diagonals and shared-cell inverse cross terms.

    ``tensors`` holds packed permeability on the H supports (``mu_hx``,
    ``mu_hy``, ``mu_hz``) and at cell centers (``mu_cell``), the shared support
    of magnetic cross coupling, mirroring :func:`electric_tensor_coefficients`.
    """
    return _lossless_coefficients(tensors, "H", "Cell")


def expand_packed(values) -> np.ndarray:
    """Expand compact ``(1|3|6, ...)`` symmetric tensors to six components."""

    values = np.asarray(values, dtype=np.float64)
    if values.shape[0] == 6:
        return values
    packed = np.zeros((6, *values.shape[1:]))
    packed[:3] = values
    return packed


def lossy_tensor_inverse(support, shared_tensor, losses, shared):
    """Invert ``T + diag(loss)`` on Yee supports and on the shared cross support.

    ``support`` maps each active component to its packed tensor field at that
    component's sites; ``shared_tensor`` is the packed tensor at the shared
    support (``"Node"`` for E, ``"Cell"`` for H). ``losses`` maps components to
    the dimensionless semi-implicit loss ``sigma * dt / 2`` (normalized by the
    vacuum constant) at their own sites, or a scalar. Each loss is collocated
    to every support before it joins that support's diagonal, so diagonal and
    cross terms always invert the same lossy tensor. Returns
    ``({component: inverse diagonal}, inverse cross terms (..., 3))``.
    """

    def inverse(tensor, target):
        if not losses:
            return _inverse_at(expand_packed(tensor), target)
        out = expand_packed(tensor).copy()
        for component, loss in losses.items():
            loss = np.asarray(loss, dtype=np.float64)
            if loss.ndim:
                moved = collocate_yee_component(loss, component, target, out.shape[1:])
                loss = np.asarray(moved, np.float64)
            out[_axis_index(component)] += loss
        return _inverse_at(out, target)

    diagonal = {name: inverse(tensor, name) for name, tensor in support.items()}
    return diagonal, inverse(shared_tensor, shared)


def fit_array_to_shape(arr, target_shape, *, pad_value=0.0):
    """Crop or high-pad a JAX array to one static component shape."""
    values = jnp.asarray(arr)
    return _fit_shape(
        values, target_shape, jnp, jnp.asarray(pad_value, dtype=values.dtype)
    )


def _fit_shape(values, shape: tuple, xp, fill):
    """Apply the same high-side crop and padding to NumPy and JAX storage."""
    shape = tuple(map(int, shape))
    if values.ndim != len(shape):
        raise ValueError(
            f"Cannot fit rank-{values.ndim} array to rank-{len(shape)} shape"
        )
    if values.shape == shape:
        return values
    cropped = values[tuple(slice(0, n) for n in shape)]
    if cropped.shape == shape:
        return cropped
    pads = tuple((0, n - size) for size, n in zip(cropped.shape, shape, strict=True))
    return xp.pad(cropped, pads, constant_values=fill)


def periodic_seams(periodic_axes, periodic_phases, ndim: int) -> tuple:
    """``(public axis, phase)`` seams from storage-axis periodic metadata."""
    axes = ("z", "y", "x")[-ndim:]
    return tuple(
        (axes[int(a)], periodic_phases[int(a)] if periodic_phases else 1.0)
        for a in sorted(periodic_axes)
    )


def _support_offsets(support: str) -> dict[str, float]:
    """Yee offsets of a field component, a primal node, or a cell center."""
    if support == "Node":
        return {"z": 0.0, "y": 0.0, "x": 0.0}
    if support == "Cell":
        return {"z": 0.5, "y": 0.5, "x": 0.5}
    return component_axis_offsets_3d(support)


def collocate_yee_component(
    value, source: str, target: str, target_shape, *, cell_widths=None, seams=()
):
    """Average Yee, node, or cell supports with reciprocal control-volume weights.

    ``cell_widths`` is an optional (x, y, z) tuple of primal widths. Center-to-node
    averaging is the volume-weighted adjoint of node-to-center averaging. This
    preserves constants and symmetry of the coupled constitutive operator in
    the Yee volume inner product, including on graded meshes.

    ``seams`` lists ``(axis, phase)`` pairs for periodic/Bloch axes the arrays
    span completely (``axis`` is a public name ``"x"|"y"|"z"``). There the end
    node averages across the seam, ``(c[-1] / phase, c[0])``, and its duplicate
    is ``phase`` times the first node, matching the stored Bloch supports. On
    other axes the end node copies its single neighbor.
    """

    out = jnp.asarray(value)
    seam_phase = dict(seams)
    axes = ("z", "y", "x")[-out.ndim :]
    source_offsets = _support_offsets(source)
    target_offsets = _support_offsets(target)
    for axis_index, axis in enumerate(axes):
        source_offset = source_offsets[axis]
        target_offset = target_offsets[axis]
        if source_offset == target_offset:
            continue
        # Work along the leading axis so widths and boundaries share one stencil.
        samples = jnp.moveaxis(out, axis_index, 0)
        low, high = samples[:-1], samples[1:]
        if source_offset == 0.0:
            out = jnp.moveaxis(0.5 * (low + high), 0, axis_index)
            continue

        first, last = samples[:1], samples[-1:]
        widths = None if cell_widths is None else cell_widths["xyz".index(axis)]
        if widths is not None and (jnp.ndim(widths) == 0 or jnp.size(widths) == 0):
            widths = None
        if widths is None:
            middle = 0.5 * (low + high)
        else:
            widths = jnp.asarray(widths, dtype=out.real.dtype)
            if widths.shape != (samples.shape[0],):
                raise ValueError(
                    "Constitutive cell widths must match the electric support"
                )
            weight = widths[:-1] / (widths[:-1] + widths[1:])
            weight = weight.reshape((weight.size,) + (1,) * (out.ndim - 1))
            middle = weight * low + (1.0 - weight) * high
        if axis in seam_phase:
            phase = seam_phase[axis]
            if widths is None:
                edge = 0.5 * (last / phase + first)
            else:
                edge = (widths[-1] * last / phase + widths[0] * first) / (
                    widths[-1] + widths[0]
                )
            first, last = edge, phase * edge
        out = jnp.moveaxis(jnp.concatenate((first, middle, last)), 0, axis_index)
    return fit_array_to_shape(out, target_shape)


def advance_e_tensor_dense(
    fields,
    curls,
    inverse_diagonals,
    inverse_offdiagonal,
    components,
    dt,
    *,
    cell_widths=None,
    seams=(),
):
    """Apply the lossless dense Yee tensor update shared by sources and propagation."""
    scale = jnp.asarray(dt, dtype=fields[0].dtype) / jnp.asarray(EPS_0, fields[0].dtype)
    coupled = apply_tensor_dense(
        curls,
        inverse_diagonals,
        inverse_offdiagonal,
        components,
        "Node",
        cell_widths=cell_widths,
        seams=seams,
    )
    return tuple(
        field + scale * value for field, value in zip(fields, coupled, strict=True)
    )


def apply_tensor_dense(
    values,
    diagonals,
    offdiagonal,
    components,
    shared,
    *,
    cell_widths=None,
    seams=(),
):
    """Apply a packed symmetric tensor to one Yee vector field.

    Diagonals act on each component's own support; cross terms act on the
    ``shared`` support (``"Node"`` for E, ``"Cell"`` for H), reached and left
    with the reciprocal averaging of :func:`collocate_yee_component`.
    """
    collocate = partial(collocate_yee_component, cell_widths=cell_widths, seams=seams)
    shared_shape = offdiagonal.shape[:-1]
    centered = tuple(
        collocate(value, source, shared, shared_shape)
        for value, source in zip(values, components, strict=True)
    )
    out = []
    for row, (value, diagonal, target) in enumerate(
        zip(values, diagonals, components, strict=True)
    ):
        coupled = diagonal * value
        for column, shared_value in enumerate(centered):
            if row == column:
                continue
            pair = (min(row, column), max(row, column))
            cross = offdiagonal[..., _PAIR[pair]] * shared_value
            coupled = coupled + collocate(cross, shared, target, value.shape)
        out.append(coupled)
    return tuple(out)
