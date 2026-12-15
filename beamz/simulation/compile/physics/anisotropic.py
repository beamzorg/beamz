"""Tensor permeability and tensor-pole dispersion on the single-device JAX path.

Both features run as exact corrections around the unchanged vacuum-permeability
H kernel and the existing (diagonal or full-tensor) E kernel:

* Off-diagonal permeability. The kernel advances ``H' = H - dt/mu0 * curl E`` (with
  CPML stretching inside ``curl``). The physical update is the same increment
  mapped through the inverse permeability, ``H = H_old + mu^-1 (H' - H_old)``.
* Tensor poles. Each pole carries a symmetric tensor strength ``W``, so a
  normalized polarization ``p = P / eps0`` obeys
  ``p'' + gamma p' + omega0^2 p = W E``. Its central-difference recurrence is
  explicit in ``E`` (off-diagonal coupling mixes neighboring Yee sites, so an
  implicit local solve does not exist), and the field receives
  ``E -= eps_inf^-1 (p_new - p_old)``. Magnetic poles mirror this on H.

* Full static tensors. Non-symmetric eps or mu, off-diagonal electric and any
  magnetic conductivity use the semi-implicit (Cayley) update
  ``(T + B) F_new = (T - B) F_old + inc`` with ``B = sigma dt / (2 eps0)`` (or
  ``mu0``), i.e. ``F_new = F_old + (T + B)^-1 (inc - 2 B F_old)``, where
  ``inc`` is the vacuum kernel's increment (CPML terms included; sources inject
  afterwards). The E kernel sees vacuum coefficients inside that box (see
  :func:`vacuum_coefficient_grid`); the H kernel is always vacuum.

Every tensor operator keeps its diagonal on the component's own Yee support and
its cross terms on the shared support — primal nodes for E, cell centers for H —
reached with the reciprocal averaging of :func:`collocate_yee_component`. That
averaging is the volume-weighted adjoint of its reverse, so each discrete
operator is symmetric in the Yee energy inner product, which is what keeps the
explicit recurrences stable for mixed-sign (hyperbolic) responses.

All work happens on static bounding boxes around the media with a two-cell
halo, so the cost scales with the anisotropic volume, not the domain.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from dataclasses import fields as dataclass_fields
from functools import cache
from itertools import combinations
from operator import add, sub
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from beamz import _region_array, lattice
from beamz._region_array import TILE_BYTES, active_bounds, any_nonzero, tiles
from beamz.const import EPS_0, MU_0
from beamz.constitutive import (
    _PAIR,
    _as_material,
    _support_offsets,
    collocate_yee_component,
    expand_packed,
    lossy_tensor_inverse,
)
from beamz.design import anisotropic as media_types
from beamz.design.material_views import _media_in, _port_window, foldable
from beamz.design.material_views import port_cells as port_cells
from beamz.lattice import _ACTIVE_2D, _FIELD_COMPONENTS, _TENSOR, _axis_index

_HALO = 2
_SHARED = {"E": "Node", "H": "Cell"}
_LOSS = {"E": ("sig_", EPS_0), "H": ("sigma_m_h", MU_0)}
_PACKED_IDENTITY = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])


@dataclass(frozen=True)
class YeeBox:
    """A cropped, self-consistent Yee sub-lattice covering whole cells."""

    family: str
    components: tuple[str, ...]
    slices: tuple[tuple[slice, ...], ...]
    shapes: tuple[tuple[int, ...], ...]
    shared_shape: tuple[int, ...]
    shared_slices: tuple[slice, ...]
    cell_slices: tuple[slice, ...]
    widths: tuple | None
    seams: tuple = ()  # (public axis, phase) for fully spanned periodic axes

    @property
    def shared(self) -> str:
        return _SHARED[self.family]

    @property
    def _sites(self):
        return zip(self.components, self.slices, self.shapes, strict=True)

    @property
    def _tensor_sites(self):
        return (*self._sites, (self.shared, self.shared_slices, self.shared_shape))

    @property
    def _axes(self):
        return tuple(map(_axis_index, self.components))

    def _pole_shapes(self, coefficients):
        count = np.shape(coefficients)[0]
        return tuple((count, *shape) for shape in self.shapes for _ in range(2))

    def _conductivity(self, grid, component, part, shape):
        prefix, _ = _LOSS[self.family]
        return _crop_or_fill(getattr(grid, prefix + component[-1], 0.0), part, shape)

    def _project_material(self, value, source, target, shape):
        if source == target:
            return value
        seams = _material_seams(self)
        return _collocate(value, source, target, shape, self.widths, seams)

    def _material_at(self, value, source: str, target: str, shape: tuple) -> np.ndarray:
        """Remap real coefficients without applying a Bloch phase."""
        result = self._project_material(value, source, target, shape)
        return np.asarray(result, dtype=np.float64)


def _material_seams(box: YeeBox) -> tuple:
    """Seams for material coefficients, which are periodic without Bloch phase."""
    return tuple((axis, 1.0) for axis, _ in box.seams)


@dataclass(frozen=True)
class InverseOperator:
    """Tensor operator restricted to a box (diagonal + cross terms).

    ``offdiagonal`` holds the symmetric cross terms ``(xy, xz, yz)`` on the
    shared support; ``skew`` the antisymmetric ones, so entry ``(r, c)`` is
    ``offdiagonal + skew`` above the diagonal and ``offdiagonal - skew``
    below it.
    """

    diagonal: tuple
    offdiagonal: jax.Array | None
    skew: jax.Array | None = None


@dataclass(frozen=True)
class StaticTensorPlan:
    """Static tensor update on one box: ``F + (T + B)^-1 (inc - 2 B F)``.

    ``loss`` is the diagonal ``beta`` the vacuum kernel already applied (an H
    sponge), used to recover its increment; ``damping`` is the full ``B`` when
    it differs from that diagonal.
    """

    box: YeeBox
    inverse: InverseOperator
    loss: tuple | None = None  # sponge beta = sigma_m dt / (2 mu0) per component
    damping: InverseOperator | None = None


MagneticPlan = StaticTensorPlan


@dataclass(frozen=True)
class TensorPolarizationRegion:
    """All poles of one medium on one field family, cropped to its box."""

    box: YeeBox
    c1: jax.Array
    c2: jax.Array
    diagonal: tuple  # drive strengths with dt^2 / (1 + gamma dt / 2) folded in
    offdiagonal: jax.Array | None
    inverse: InverseOperator

    @property
    def state_shapes(self) -> tuple[tuple[int, ...], ...]:
        """Flat state layout: (current, previous) per component."""
        return self.box._pole_shapes(self.c1)

    def advance(self, fields, flat, extra=None):
        """Advance from the previous box fields; return (site delta p, new state).

        ``extra`` adds a per-component, per-pole drive (the explicit CCPR term).
        """
        driven = apply_tensor_operator(
            fields, self.diagonal, self.offdiagonal, self.box
        )
        if extra is not None:
            driven = tuple(d + e for d, e in zip(driven, extra, strict=True))
        new_flat, delta = [], []
        for drive, current, previous in zip(driven, flat[::2], flat[1::2], strict=True):
            new = self.c1 * current + self.c2 * previous + drive.astype(current.dtype)
            new_flat += [new, current]
            delta.append(jnp.sum(new - current, axis=0))
        return tuple(delta), tuple(new_flat)


@dataclass(frozen=True)
class GyrotropicRegion:
    """Gyrotropic poles: local diagonal response, precession via shared support.

    Each polarization component lives on its own Yee site and is driven
    locally (``w W F``), exactly like a diagonal tensor pole, so the strongly
    negative response of a plasma stays exact at every wavevector. Only the
    precession ``gyration x p'`` couples components; it reaches the other
    components through the reciprocal shared-support collocation, scaled by
    the receiving site's weight. That operator is antisymmetric in the
    polarization energy, and Crank-Nicolson keeps it energy-neutral. The
    implicit rotation is solved by a fixed-point iteration contracting with
    |gyration| dt / 2.
    """

    box: YeeBox
    rotation: jax.Array  # (poles, n, n) dt [gyration]x on the active axes
    strength: jax.Array  # (poles,) dt^2 * strength
    resonance_squared: jax.Array  # (poles,) (resonance dt)^2
    damping: jax.Array  # (poles,) damping dt / 2
    weights: tuple  # medium fraction per component site
    iterations: int
    inverse: InverseOperator

    @property
    def state_shapes(self) -> tuple[tuple[int, ...], ...]:
        """Flat state layout: (polarization p, scaled current dt p') per component.

        All coefficients are dimensionless: the state is p and dt p', so no
        factor of dt or dt^2 meets a 1/s^2 strength inside the float32 update.
        """
        return self.box._pole_shapes(self.rotation)

    def _precession(self, currents):
        spatial = (None,) * len(self.box.shared_shape)

        def entry(row: int, col: int) -> jax.Array:
            return self.rotation[:, row, col, *spatial]

        mixing = _cross_terms(currents, self.box, entry)
        return [w * v for w, v in zip(self.weights, mixing, strict=True)]

    def advance(self, fields, flat):
        polarization, previous = flat[::2], flat[1::2]
        spatial = (slice(None),) + (None,) * len(self.box.shared_shape)
        strength = self.strength[spatial]
        resonance = self.resonance_squared[spatial]
        half = self.damping[spatial]
        rotate = self._precession(previous)
        rhs = [
            (1 - half) * old
            + strength * weight * field.astype(old.dtype)
            - resonance * value
            + 0.5 * spin
            for old, weight, field, value, spin in zip(
                previous, self.weights, fields, polarization, rotate, strict=True
            )
        ]
        current = [r / (1 + half) for r in rhs]
        for _ in range(self.iterations):
            rotate = self._precession(current)
            current = [
                (r + 0.5 * g) / (1 + half) for r, g in zip(rhs, rotate, strict=True)
            ]
        new_flat = []
        for value, change in zip(polarization, current, strict=True):
            new_flat.extend((value + change, change))
        return tuple(jnp.sum(change, axis=0) for change in current), tuple(new_flat)


@dataclass(frozen=True)
class AnisotropicPlan:
    magnetic: MagneticPlan | None
    electric_regions: tuple[TensorPolarizationRegion, ...]
    magnetic_regions: tuple[TensorPolarizationRegion, ...]
    electric: StaticTensorPlan | None = None  # full static eps / sigma tensors

    @property
    def regions(self) -> tuple[TensorPolarizationRegion, ...]:
        return (*self.electric_regions, *self.magnetic_regions)

    @property
    def state_shapes(self) -> tuple:
        return tuple(shape for region in self.regions for shape in region.state_shapes)


# ---------------------------------------------------------------------------
# Discrete operators


def _collocate(value, source, target, shape, widths, seams=()):
    """Collocate one spatial support, mapping over any leading pole axis."""

    if jnp.ndim(value) > len(shape):
        return jax.vmap(lambda v: _collocate(v, source, target, shape, widths, seams))(
            value
        )
    return collocate_yee_component(
        value, source, target, shape, cell_widths=widths, seams=seams
    )


def _cross_terms(values, box: YeeBox, entry) -> tuple:
    """Mix components on their shared support and project back to each site."""
    shared = tuple(
        _collocate(v, c, box.shared, box.shared_shape, box.widths, box.seams)
        for v, c in zip(values, box.components, strict=True)
    )
    out = []
    for row, (c, _, shape) in enumerate(box._sites):
        terms = (entry(row, col) * v for col, v in enumerate(shared) if row != col)
        cross = sum(terms) if len(shared) > 1 else jnp.zeros_like(shared[row])
        out.append(_collocate(cross, box.shared, c, shape, box.widths, box.seams))
    return tuple(out)


def apply_tensor_operator(values, diagonal, offdiagonal, box: YeeBox, skew=None):
    """Apply a packed symmetric tensor field to one vector on the Yee box.

    ``values`` holds one array per box component. ``diagonal`` and
    ``offdiagonal`` may carry a leading pole axis that broadcasts against them.
    ``skew`` adds antisymmetric cross terms (see :class:`InverseOperator`).
    """

    out = [d * v for d, v in zip(diagonal, values, strict=True)]
    if (offdiagonal is None and skew is None) or len(box.components) < 2:
        return tuple(out)
    axes = box._axes

    def entry(row, col):
        pair = _PAIR[(min(axes[row], axes[col]), max(axes[row], axes[col]))]
        value = 0.0 if offdiagonal is None else offdiagonal[..., pair]
        if skew is not None:
            sign = 1.0 if axes[row] < axes[col] else -1.0
            value = value + sign * skew[..., pair]
        return value

    cross = _cross_terms(values, box, entry)
    return tuple(d + x for d, x in zip(out, cross, strict=True))


def apply_operator(values, operator: InverseOperator, box: YeeBox):
    """Apply an :class:`InverseOperator` (including skew terms) on the box."""
    return apply_tensor_operator(
        values, operator.diagonal, operator.offdiagonal, box, operator.skew
    )


def _crop(state, box: YeeBox):
    return tuple(getattr(state, c.lower())[s] for c, s, _ in box._sites)


def _scatter(state, box: YeeBox, values):
    return {
        c.lower(): getattr(state, c.lower())
        .at[s]
        .set(v.astype(getattr(state, c.lower()).dtype))
        for c, s, v in zip(box.components, box.slices, values, strict=True)
    }


@dataclass(frozen=True)
class BoxFields:
    """Pre-update fields cropped to each correction box.

    Taking these crops before the vacuum kernel lets an in-place (CUDA) update
    reuse the field buffers instead of XLA copying whole arrays to keep the
    previous fields alive.
    """

    regions: tuple  # per region: one cropped array per box component
    magnetic: tuple | None = None  # static tensor-permeability box
    electric: tuple | None = None  # static full-tensor permittivity box


def snapshot_electric(state, plan: AnisotropicPlan) -> BoxFields:
    return BoxFields(
        tuple(_crop(state, r.box) for r in plan.electric_regions),
        electric=None if plan.electric is None else _crop(state, plan.electric.box),
    )


def snapshot_magnetic(state, plan: AnisotropicPlan) -> BoxFields:
    return BoxFields(
        tuple(_crop(state, r.box) for r in plan.magnetic_regions),
        None if plan.magnetic is None else _crop(state, plan.magnetic.box),
    )


def _use_native(native: bool, box: YeeBox, state) -> bool:
    """Whether ``box`` runs on the streamed-CUDA tensor-media kernels."""
    if not native:
        return False
    from beamz.simulation.cuda.tensor_media import supports

    return supports(box, state.ex.dtype)


def _advance_poles(region, fields, flat, state, native):
    native = native and isinstance(region, TensorPolarizationRegion)
    if _use_native(native, region.box, state):
        from beamz.simulation.cuda.tensor_media import advance_poles

        return True, *advance_poles(region, fields, flat)
    return False, *region.advance(fields, flat)


def _apply_regions(regions, old_fields, state, flat, native=False):
    """Advance each region and subtract eps_inf^-1 (or mu_inf^-1) of its delta."""
    new_flat = []
    for region, fields in zip(regions, old_fields, strict=True):
        start = len(new_flat)
        part = flat[start : start + len(region.state_shapes)]
        if getattr(region, "edot_diagonal", None):
            from beamz.simulation.compile.physics.ccpr import apply_ccpr_region

            state, advanced = apply_ccpr_region(region, fields, part, state, native)
        else:
            device, delta, advanced = _advance_poles(
                region, fields, part, state, native
            )
            state = _apply_inverse(state, region, delta, None, device)
        new_flat.extend(advanced)
    return state, tuple(new_flat)


def _state_count(regions) -> int:
    return sum(len(region.state_shapes) for region in regions)


def _static_increment(plan: StaticTensorPlan, before, after):
    """``inc - 2 B F_old`` from the box fields before and after the kernel."""
    if plan.loss is None:
        increment = tuple(a - b for a, b in zip(after, before, strict=True))
    else:
        # The lossy vacuum kernel gives F' = a F + b inc with
        # a = (1 - beta) / (1 + beta) and b = 1 / (1 + beta), so
        # inc = (F' - a F)(1 + beta).
        increment = tuple(
            (a - (1 - beta) / (1 + beta) * b) * (1 + beta)
            for a, b, beta in zip(after, before, plan.loss, strict=True)
        )
    # B F_old: the full damping operator when present, else the diagonal loss.
    if plan.damping is not None:
        damped = apply_operator(before, plan.damping, plan.box)
    elif plan.loss is not None:
        damped = tuple(beta * b for b, beta in zip(before, plan.loss, strict=True))
    else:
        return increment
    return tuple(i - 2 * d for i, d in zip(increment, damped, strict=True))


def _apply_static(plan: StaticTensorPlan, before, state, native):
    """Replace the box fields by ``F_old + (T + B)^-1 (inc - 2 B F_old)``."""
    box = plan.box
    increment = _static_increment(plan, before, _crop(state, box))
    return _apply_inverse(
        state, plan, increment, before, _use_native(native, box, state)
    )


def _apply_inverse(
    state: Any, plan: Any, increment: tuple, base: tuple | None, native: bool
) -> Any:
    # Plain poles subtract from the updated field. Reconstructed increments
    # add to the pre-update snapshot, including the lossy static correction.
    box = plan.box
    if native:
        from beamz.simulation.cuda.tensor_media import apply_inverse

        return apply_inverse(
            state,
            box,
            plan.inverse,
            increment,
            base=base,
            sign=-1.0 if base is None else 1.0,
        )
    mapped = apply_operator(increment, plan.inverse, box)
    start, apply = (_crop(state, box), sub) if base is None else (base, add)
    values = tuple(apply(b, m) for b, m in zip(start, mapped, strict=True))
    return state._replace(**_scatter(state, box, values))


def update_magnetic(old, state, plan: AnisotropicPlan, tail, native=False):
    """Apply tensor permeability and magnetic poles after the vacuum H kernel.

    ``old`` is the pre-update state or its :func:`snapshot_magnetic`.
    ``native`` selects the streamed-CUDA kernels where a box supports them.
    """

    if not isinstance(old, BoxFields):
        old = snapshot_magnetic(old, plan)
    if plan.magnetic is not None:
        state = _apply_static(plan.magnetic, old.magnetic, state, native)
    if not plan.magnetic_regions:
        return state, tail
    split = _state_count(plan.electric_regions)
    state, magnetic = _apply_regions(
        plan.magnetic_regions, old.regions, state, tail[split:], native
    )
    return state, tuple(tail[:split]) + magnetic


def update_static_electric(old, state, plan: AnisotropicPlan, native=False):
    """Apply full static eps / sigma tensors right after the vacuum E kernel.

    Like the permeability mapping, this runs before E-phase sources inject, so
    sources see the same update as in any other medium. ``old`` is the
    pre-update state or its :func:`snapshot_electric`.
    """

    if plan.electric is None:
        return state
    if not isinstance(old, BoxFields):
        old = snapshot_electric(old, plan)
    return _apply_static(plan.electric, old.electric, state, native)


def update_electric(old, state, plan: AnisotropicPlan, tail, native=False):
    """Apply electric tensor poles after the E kernel and E-phase sources.

    ``old`` is the pre-update state or its :func:`snapshot_electric`.
    ``native`` selects the streamed-CUDA kernels where a box supports them.
    """

    if not plan.electric_regions:
        return state, tail
    if not isinstance(old, BoxFields):
        old = snapshot_electric(old, plan)
    state, electric = _apply_regions(
        plan.electric_regions, old.regions, state, tail, native
    )
    return state, electric + tuple(tail[len(electric) :])


def initial_states(plan: AnisotropicPlan, dtype) -> tuple:
    return tuple(jnp.zeros(shape, dtype=dtype) for shape in plan.state_shapes)


# ---------------------------------------------------------------------------
# Compilation


def _active_components(family: str, grid) -> tuple[str, ...]:
    active = (
        _FIELD_COMPONENTS
        if len(grid.material_grid.shape) == 3
        else _ACTIVE_2D[grid.polarization_2d]
    )
    return tuple(c for c in active if c[0] == family)


def _make_box(family: str, active: np.ndarray, grid, periodic) -> YeeBox:
    # A halo reaching a periodic seam must span the whole axis to average
    # with the opposite edge. Determine slices and seams in storage order.
    axes = "zyx"[-active.ndim :]
    bounds, seams = [], []
    for i, (a, b) in enumerate(active_bounds(active)):
        count = active.shape[i]
        start, stop = max(0, a - _HALO), min(count, b + _HALO)
        if i in (periodic or {}) and (start == 0 or stop == count):
            start, stop = 0, count
            seams.append((axes[i], periodic[i]))
        bounds.append(slice(start, stop))
    cells = tuple(bounds)
    components = _active_components(family, grid)

    widths = None
    if grid.material_grid.metric_kind != "isotropic_uniform":
        local = {
            axis: _as_material(np.asarray(grid.geometry.cell_widths(axis))[part])
            for axis, part in zip(axes, cells, strict=True)
        }
        widths = tuple(map(local.get, "xyz"))
    return _yee_box(family, components, cells, widths, tuple(seams))


def _yee_box(
    family: str, components: tuple, cells: tuple, widths, seams: tuple
) -> YeeBox:
    """Derive all field sites from whole cells, including their outer nodes."""
    window = lattice._YeeWindow(cells)
    slices = tuple(map(window.component, components))
    shared = window.nodes if _SHARED[family] == "Node" else cells
    return YeeBox(
        family,
        components,
        slices,
        tuple(lattice._YeeWindow(part).shape for part in slices),
        lattice._YeeWindow(shared).shape,
        shared,
        cells,
        widths,
        seams,
    )


def _support_to_cells(values: np.ndarray, component: str, cell_shape) -> np.ndarray:
    """Map nonzero entries of a Yee support onto the cells sharing it."""

    axes = "zyx"[-len(cell_shape) :]
    offsets = _support_offsets(component)
    mask = np.asarray(values, dtype=bool)
    for index, axis in enumerate(axes):
        if offsets[axis] == 0.0:  # node-aligned: one more site than cells
            planes = np.moveaxis(mask, index, 0)
            mask = np.moveaxis(planes[:-1] | planes[1:], 0, index)
    return mask


def electric_losses(grid, components, dt) -> dict:
    """Semi-implicit electric loss ``sigma dt / (2 eps0)`` at each E support."""
    return _losses(grid, components, dt, "E")


def magnetic_losses(grid, components, dt) -> dict:
    """Semi-implicit magnetic (sponge) loss ``sigma_m dt / (2 mu0)`` at H supports."""
    return _losses(grid, components, dt, "H")


def _losses(grid, components, dt, family):
    prefix, vacuum = _LOSS[family]
    losses = {}
    for component in components:
        name = prefix + component[-1].lower()
        sigma = getattr(grid, name) if family == "E" else getattr(grid, name, 0.0)
        losses[component] = dt * np.asarray(sigma, np.float64) / (2.0 * vacuum)
    return losses


def _crop_or_fill(value, part, shape) -> np.ndarray:
    """Crop a support array to a box component, or fill it with a scalar."""
    if np.ndim(value) == 0:
        return np.broadcast_to(float(value), shape)
    return np.asarray(value[part], dtype=np.float64)


def _crop_inverse(diagonal, cross, box: YeeBox) -> InverseOperator:
    cropped = tuple(_as_material(diagonal[name][part]) for name, part, _ in box._sites)
    shared = _cross_array(cross[box.shared_slices]) if len(cropped) > 1 else None
    return InverseOperator(cropped, shared)


def _cross_array(values, floor=1e-12):
    return _as_material(values) if np.any(np.abs(values) > floor) else None


def _tensor_inverse(grid, components: tuple, dt: float, tensors, *, lossy: bool = True):
    """Use one support convention for propagation, polarization and static media."""
    family = components[0][0]
    shared = _SHARED[family]
    return lossy_tensor_inverse(
        {c: tensors[_TENSOR[c]] for c in components},
        tensors[_TENSOR[shared]],
        _losses(grid, components, dt, family) if lossy else {},
        shared,
    )


def _diagonal_inverse(grid, box, dt):
    scale = dt / (2.0 * _LOSS[box.family][1])
    diagonal = []
    for component, part, shape in box._sites:
        base = _crop_or_fill(getattr(grid, _TENSOR[component]), part, shape)
        loss = box._conductivity(grid, component, part, shape)
        diagonal.append(_as_material(1.0 / (base + scale * loss)))
    return InverseOperator(tuple(diagonal), None)


def static_media(grid, family: str) -> list:
    """``(medium, fraction)`` pairs whose static terms need the box update.

    For E: non-symmetric permittivity or off-diagonal conductivity. For H:
    non-symmetric permeability or any magnetic conductivity.
    """
    two_d = len(grid.material_grid.shape) == 2
    out = []
    for medium, fraction in grid.material_grid.tensor_dispersion:
        tensor, loss = _static_extras(medium, family, 1.0)
        coupling = np.abs(tensor) + np.abs(loss)
        if not np.any(coupling != 0.0):
            continue
        if two_d and (np.any(coupling[2, :2] != 0.0) or np.any(coupling[:2, 2] != 0.0)):
            raise ValueError(
                "2D simulations require static tensors and conductivities "
                "without xz or yz coupling; use a 3D simulation."
            )
        out.append((medium, np.asarray(fraction, dtype=np.float64)))
    return out


def _static_extras(medium, family: str, dt):
    """Box-update terms beyond the raster: (T extra, B extra) as 3x3 matrices.

    The raster already holds the symmetric tensor and the diagonal electric
    conductivity; the box adds the antisymmetric tensor part, the off-diagonal
    electric conductivity, and the whole magnetic conductivity.
    """
    if family == "E":
        tensor = medium.permittivity_matrix
        sigma = medium.conductivity_matrix
        sigma = sigma - np.diag(sigma.diagonal())
    else:
        tensor = medium.permeability_matrix
        sigma = medium.magnetic_conductivity_matrix
    skew = media_types.skew_matrix(media_types.skew_values(tensor))
    return skew, sigma * dt / (2.0 * _LOSS[family][1])


def coupled_operators(grid, box: YeeBox, dt, media):
    """Pointwise ``(T + B)^-1`` and ``B`` of the full static tensors on a box.

    ``T`` is the raster's tensor plus each medium's antisymmetric part, and
    ``B = sigma dt / (2 eps0)`` (``mu0`` for H) the raster's diagonal loss plus
    each medium's remaining conductivity, both volume-averaged by the medium's
    cell fraction. Each support (component sites and the shared support)
    inverts its own full tensor; diagonals stay on the sites and the cross
    terms, split into symmetric and antisymmetric parts, on the shared
    support, exactly like the symmetric full-tensor update. Returns
    ``(inverse, damping)`` operators, ``damping`` None when ``B`` vanishes.
    """
    from beamz.design.materials import _MATRIX_INDEX

    materials = grid.material_grid
    index = box._axes
    count = len(index)
    supports = box._tensor_sites if count > 1 else box._sites
    move = box._material_at
    electric = box.family == "E"
    packed = materials.yee_tensors if electric else materials.magnetic_tensors
    full = materials.uses_full_permittivity if electric else bool(packed)
    scale = dt / (2.0 * _LOSS[box.family][1])
    # Restrict each medium to the active axes once for every target support.
    submatrix = np.ix_(index, index)
    slots = _MATRIX_INDEX[submatrix]
    extras = []
    for medium, fraction in media:
        extra, loss = _static_extras(medium, box.family, dt)
        cropped = np.asarray(fraction[box.cell_slices], dtype=np.float64)
        extras.append((cropped, extra[submatrix], loss[submatrix]))
    inverses, losses = [], []
    damped = False
    for row, (support, part, shape) in enumerate(supports):
        if full:
            values = expand_packed(packed[_TENSOR[support]][(slice(None), *part)])
            tensor = np.moveaxis(values[slots], (0, 1), (-2, -1))
        else:
            tensor = np.zeros((*shape, count, count))
        loss = np.zeros_like(tensor)
        for k, (c, cut, extent) in enumerate(box._sites):
            if not full and electric:
                value = _crop_or_fill(getattr(grid, _TENSOR[c]), cut, extent)
                tensor[..., k, k] = move(value, c, support, shape)
            elif not full:
                tensor[..., k, k] = 1.0
            sigma = box._conductivity(grid, c, cut, extent)
            if np.any(sigma):
                loss[..., k, k] = scale * move(sigma, c, support, shape)
        for fraction, extra_tensor, extra_loss in extras:
            weight = move(fraction, "Cell", support, shape)[..., None, None]
            tensor += weight * extra_tensor
            loss += weight * extra_loss
        damped = damped or np.any(loss)
        inverse = np.linalg.inv(tensor + loss)
        if row < count:
            inverse = inverse[..., row, row].copy()
            loss = loss[..., row, row].copy()
        inverses.append(inverse)
        losses.append(loss)

    def operator(matrices) -> InverseOperator:
        diagonal = tuple(map(_as_material, matrices[:count]))
        if count < 2:
            return InverseOperator(diagonal, None)
        shared = matrices[count]
        symmetric = np.zeros((*box.shared_shape, 3))
        skew = np.zeros((*box.shared_shape, 3))
        for row, col in combinations(range(count), 2):
            pair = _PAIR[(index[row], index[col])]
            upper, lower = shared[..., row, col], shared[..., col, row]
            symmetric[..., pair] = 0.5 * (upper + lower)
            skew[..., pair] = 0.5 * (upper - lower)
        # Drop cross terms that are roundoff relative to the diagonal.
        floor = 1e-12 * max(float(np.abs(d).max(initial=0.0)) for d in diagonal)

        return InverseOperator(
            diagonal, _cross_array(symmetric, floor), _cross_array(skew, floor)
        )

    return operator(inverses), operator(losses) if damped else None


def static_electric_box(grid, periodic_axes=frozenset()) -> YeeBox | None:
    """The E box of the full static-tensor update, or None without such media."""
    media = static_media(grid, "E")
    if media and np.any(active := _static_cells(grid, media)):
        return _make_box("E", active, grid, _seam_phases(grid, periodic_axes))
    return None


def _static_cells(grid, media: list) -> np.ndarray:
    active = np.zeros(grid.material_grid.shape, dtype=bool)
    for _, fraction in media:
        active |= fraction > 1e-7
    return active


def vacuum_coefficient_grid(grid, periodic_axes=frozenset()):
    """Grid and full-tensor supports whose E coefficients are vacuum on the box.

    The E kernel then returns ``E + inc`` there and the static plan applies
    the full ``(T + B)^-1``. Returns ``(grid, yee_tensors)``; both are the
    inputs unchanged without non-symmetric or off-diagonal-conductive media.
    """
    from dataclasses import replace

    materials = grid.material_grid
    box = static_electric_box(grid, periodic_axes)
    if box is None:
        return grid, materials.yee_tensors
    changes = {}
    for component, part, _ in box._sites:
        axis = component[-1].lower()
        shape = tuple(grid.component_shapes[component])
        for prefix, value in (("eps_", 1.0), ("sig_", 0.0)):
            array = jnp.asarray(getattr(grid, prefix + axis))
            array = jnp.broadcast_to(array, shape).at[part].set(value)
            changes[prefix + axis] = array
            if prefix == "eps_":
                changes["eps_e" + axis] = array
    tensors = materials.yee_tensors
    if materials.uses_full_permittivity:
        node = expand_packed(tensors["eps_node"][(slice(None), *box.shared_slices)])
        # Only non-periodic faces need a diagonal halo around this box.
        axes = "zyx"[-len(box.shared_shape) :]
        seams = dict(box.seams)
        if any(
            np.any(np.abs(np.moveaxis(node[3:], i, 0)[[0, -1]]) > 1e-10)
            for i, axis in enumerate(axes, 1)
            if axis not in seams
        ):
            raise ValueError(
                "Non-symmetric or off-diagonal-conductive media must stay at "
                f"least {_HALO + 1} cells from other off-diagonal permittivity."
            )
        identity = _PACKED_IDENTITY.reshape((6,) + (1,) * len(box.shared_shape))
        tensors = dict(tensors)
        for component, part, _ in box._tensor_sites:
            name = _TENSOR[component]
            values = expand_packed(tensors[name]).copy()
            values[(slice(None), *part)] = identity
            tensors[name] = values
    return replace(grid, **changes), tensors


def _cropped_losses(losses, box: YeeBox):
    """Per-component box arrays of a loss mapping, or None when lossless."""
    if not any(map(any_nonzero, losses.values())):
        return None
    return tuple(
        _as_material(_crop_or_fill(losses[name], part, shape))
        for name, part, shape in box._sites
    )


def _packed_tiles(tensor):
    """Read compact supports in tiles sized for their expanded 3x3 matrices."""
    for part in tiles(tensor.shape[1:], np.float64, TILE_BYTES // 9):
        yield part, expand_packed(tensor[(slice(None), *part)])


def _minimum_eigenvalue(tensor):
    if tensor.shape[0] in (1, 3):
        return np.float64(min(map(np.min, _region_array._material_tiles(tensor))))
    matrices = (
        media_types.packed_to_matrix(np.moveaxis(block, 0, -1))
        for _, block in _packed_tiles(tensor)
    )
    return min(np.linalg.eigvalsh(matrix).min() for matrix in matrices)


def _include_permeability(active: np.ndarray, grid, dt: float) -> None:
    """Extend H support to every cell touching a non-vacuum permeability."""
    tensors = grid.material_grid.magnetic_tensors
    _check_static_tensor_stability(grid, dt)
    identity = _PACKED_IDENTITY.reshape((6,) + (1,) * active.ndim)
    for component in (*_active_components("H", grid), "Cell"):
        name = _TENSOR[component]
        if name in tensors:
            differs = np.empty(tensors[name].shape[1:], dtype=bool)
            for part, block in _packed_tiles(tensors[name]):
                differs[part] = np.any(np.abs(block - identity) > 1e-10, axis=0)
            active |= _support_to_cells(differs, component, active.shape)


def _check_static_tensor_stability(grid, dt):
    """Bound the wave speed using the smallest constitutive eigenvalues."""
    materials = grid.material_grid
    electric = (materials.tensors["epsilon"], *materials.yee_tensors.values())
    eps_min = min(map(_minimum_eigenvalue, electric))
    mu_min = min(map(_minimum_eigenvalue, materials.magnetic_tensors.values()))
    axes = tuple("xyz"[: len(materials.shape)])
    limit = grid.geometry.cfl_time_step(np.sqrt(eps_min * mu_min), active_axes=axes)
    if dt > limit * (1 + 1e-6):
        raise ValueError(
            f"Static tensor media exceed the CFL stability bound at dt={dt:.3e} s; "
            f"use dt <= {limit:.3e} s."
        )


def _pole_coefficients(poles, dt):
    resonance = np.array([p.resonance for p in poles])
    damping = np.array([p.damping for p in poles])
    denominator = 1.0 + 0.5 * damping * dt
    c1 = (2.0 - (resonance * dt) ** 2) / denominator
    c2 = -(1.0 - 0.5 * damping * dt) / denominator
    c3 = dt**2 / denominator
    return c1, c2, c3


def max_stable_timestep(medium, family, spacings, polarization=None) -> float:
    """Largest stable dt for a medium's poles on a grid with these ``spacings``.

    A von Neumann analysis of the implemented scheme (see
    :mod:`beamz.simulation.pole_stability`); with two spacings,
    ``polarization`` (``"te"`` or ``"tm"``) keeps only the simulated field
    components, both when None.
    """
    from beamz.simulation.compile.physics import pole_stability

    return pole_stability.max_stable_timestep(medium, family, spacings, polarization)


def _compile_gyrotropic_region(poles, fraction, box, dt, inverse):
    if fraction.ndim == 2 and any(any(pole.gyration[:2]) for pole in poles):
        raise ValueError(
            "2D simulations support gyration along z only (in-plane fields "
            "precess about the out-of-plane axis)."
        )
    cropped = _as_material(fraction[box.cell_slices])
    weights = _site_fractions(cropped, "Cell", box)
    axes = np.ix_(box._axes, box._axes)
    rotation = np.stack([media_types._cross_matrix(p.gyration)[axes] for p in poles])
    contraction = 0.5 * dt * max(float(np.linalg.norm(p.gyration)) for p in poles)
    if contraction >= 0.5:
        raise ValueError(
            f"Gyration is too fast for dt={dt:.3e} s: |gyration| dt / 2 = "
            f"{contraction:.3f} must stay below 0.5. Reduce the timestep."
        )
    iterations = (
        int(np.clip(np.ceil(-9 / np.log10(contraction)), 1, 12)) if contraction else 0
    )
    return GyrotropicRegion(
        box,
        _as_material(rotation * dt),
        _as_material([pole.strength * dt**2 for pole in poles]),
        _as_material([(pole.resonance * dt) ** 2 for pole in poles]),
        _as_material([0.5 * pole.damping * dt for pole in poles]),
        weights,
        iterations,
        inverse,
    )


def _site_fractions(fraction, support: str, box: YeeBox) -> tuple:
    return tuple(
        box._project_material(fraction, support, component, shape)
        for component, _, shape in box._sites
    )


def _pole_fractions(fraction, drive, box: YeeBox) -> tuple:
    # Cross terms live on the shared support. With coupling, the diagonal weight
    # of each site must be the shared weight averaged back to it: the operator
    # is then a sum of per-support forms w * avg(E)^T W avg(E) (Jensen), hence
    # positive semidefinite. Plain cell averages leave sites just outside a
    # tilted medium with cross coupling but no diagonal, an indefinite operator
    # that diverges for Drude (hyperbolic) poles.
    coupled = len(box.components) > 1 and np.any(drive[:, 3:])
    shared = box._project_material(fraction, "Cell", box.shared, box.shared_shape)
    values, support = (shared, box.shared) if coupled else (fraction, "Cell")
    return _site_fractions(values, support, box), shared, coupled


def tensor_pole_weights(fraction, drive, box: YeeBox):
    """Per-site and shared-support pole strengths for a cropped cell fraction.

    ``fraction`` is the medium's volume fraction on ``box.cell_slices`` (JAX or
    NumPy; traced values are fine), ``drive`` the folded strengths (poles, 6).
    Returns ``(diagonal per component, cross terms or None)``.
    """
    return _weighted_poles(drive, box, _pole_fractions(fraction, drive, box))


def _weighted_poles(drive, box, projections):
    sites, shared, coupled = projections
    shape = (-1,) + (1,) * len(box.shared_shape)
    strengths = _as_material(drive)
    diagonal = tuple(
        strengths[:, axis].reshape(shape) * site[None]
        for axis, site in zip(box._axes, sites, strict=True)
    )
    cross = (
        strengths[:, 3:].reshape((*shape, 3)) * shared[None, ..., None]
        if coupled
        else None
    )
    return diagonal, cross


def _check_pole_axes(weights, box):
    if len(box.shared_shape) == 2 and np.any(weights[:, 4:] != 0.0):
        raise ValueError(
            "2D simulations require tensor poles without xz or yz coupling; "
            "use a 3D simulation for out-of-plane coupling."
        )


def _compile_tensor_region(poles, fraction, box, dt, inverse, *, dtype=jnp.float32):
    weights = np.asarray([pole.weight for pole in poles])
    _check_pole_axes(weights, box)
    c1, c2, c3 = _pole_coefficients(poles, dt)
    # Fold dt^2/(1 + gamma dt / 2) into the strengths in float64: separately
    # they are ~1e-31 and ~1e31, and reverse-mode cotangents multiplied by the
    # tiny factor first would underflow float32.
    drive = weights * c3[:, None]
    reshape = (-1,) + (1,) * fraction.ndim
    cropped = jnp.asarray(fraction[box.cell_slices], dtype=dtype)
    strengths = tensor_pole_weights(cropped, drive, box)
    return TensorPolarizationRegion(
        box,
        _as_material(c1.reshape(reshape)),
        _as_material(c2.reshape(reshape)),
        *strengths,
        inverse,
    )


def _warn_on_absorber_overlap(grid) -> None:
    if not getattr(grid, "has_cpml", False):
        return  # loss-based sponges absorb backward waves too
    mask = (getattr(grid, "pml_data", None) or {}).get("mask")
    if mask is None:
        return
    mask = np.asarray(mask, dtype=bool)
    for medium, fraction in grid.material_grid.tensor_dispersion:
        fraction = np.asarray(fraction)
        if not medium.is_indefinite():
            continue
        if mask.shape == fraction.shape and np.any(mask & (fraction > 1e-7)):
            warnings.warn(
                "A hyperbolic (indefinite) tensor medium extends into a PML. Such media carry "
                "backward waves (phase and energy opposed along the absorber "
                "normal) that a PML amplifies, which shows up as late-time "
                "exponential growth inside the absorber. Terminate such media "
                "in a lossless background before the PML, or use bz.Absorber "
                "(a graded-loss sponge, which absorbs backward waves).",
                UserWarning,
                stacklevel=4,
            )
            return


def _seam_phases(grid, periodic_axes) -> dict:
    """Map periodic storage axes to their forward Bloch seam phase (1 if plain)."""
    if not periodic_axes:
        return {}
    from beamz.devices.boundaries import bloch_storage_phases

    is_3d = len(grid.material_grid.shape) == 3
    phases = bloch_storage_phases(
        grid.boundaries,
        grid.geometry,
        is_3d=is_3d,
        plane_2d=getattr(grid, "plane_2d", "xy"),
    )
    out = {}
    for axis in periodic_axes:
        phase = complex(phases[int(axis)])
        out[int(axis)] = phase.real if phase.imag == 0.0 else phase
    return out


def compile_anisotropic(
    grid, dt, periodic_axes=frozenset(), *, electric_inverse=None
) -> AnisotropicPlan | None:
    """Build static tensor-permeability and tensor-pole plans for a compiled grid."""

    material_grid = grid.material_grid
    magnetic_update = material_grid.requires_magnetic_tensor_update
    if not magnetic_update and not material_grid.tensor_dispersion:
        return None
    periodic = _seam_phases(grid, periodic_axes)
    _warn_on_absorber_overlap(grid)
    electric, e_regions = _compile_family(
        "E", grid, dt, periodic, material_grid.uses_full_permittivity, electric_inverse
    )
    magnetic, h_regions = _compile_family("H", grid, dt, periodic, magnetic_update)
    return AnisotropicPlan(magnetic, e_regions, h_regions, electric)


def _pole_groups(materials, family):
    for medium, fraction in materials.tensor_dispersion:
        poles = medium.electric_poles if family == "E" else medium.magnetic_poles
        if poles:
            gyro = media_types.GyrotropicPole
            tensor = [pole for pole in poles if not isinstance(pole, gyro)]
            gyrotropic = [pole for pole in poles if isinstance(pole, gyro)]
            yield medium, fraction, tensor, gyrotropic


def _compile_family(
    family: str, grid, dt: float, periodic: dict, full: bool, supplied=None
) -> tuple:
    """Share the static medium selection and lazy full inverse across pole boxes."""
    materials = grid.material_grid
    electric = family == "E"
    tensors = materials.yee_tensors if electric else materials.magnetic_tensors
    media = static_media(grid, family)

    @cache
    def full_inverse():
        if supplied is not None:
            return supplied
        return _tensor_inverse(grid, _active_components(family, grid), dt, tensors)

    def operators(box: YeeBox):
        if media:
            return coupled_operators(grid, box, dt, media)
        if full:
            diagonal, cross = full_inverse()
            return _crop_inverse(diagonal, cross, box), None
        return _diagonal_inverse(grid, box, dt), None

    from beamz.simulation.compile.physics import ccpr, pole_stability

    compiled = []
    for medium, fraction, tensor, gyrotropic in _pole_groups(materials, family):
        fraction = np.asarray(fraction, dtype=np.float64)
        active = fraction > 1e-7
        if not np.any(active):
            continue
        pole_stability.check_stability(medium, family, dt, grid)
        box = _make_box(family, active, grid, periodic)
        inverse, _ = operators(box)
        if tensor:
            region = _compile_tensor_region(tensor, fraction, box, dt, inverse)
            if ccpr.has_edot(tensor):
                region = ccpr.compile_ccpr_region(
                    region, tensor, fraction, grid, dt, periodic
                )
            compiled.append(region)
        if gyrotropic:
            compiled.append(
                _compile_gyrotropic_region(gyrotropic, fraction, box, dt, inverse)
            )
    regions = tuple(compiled)
    permeability = not electric and full and bool(tensors)
    if not media and not permeability:
        return None, regions
    active = _static_cells(grid, media)
    if media and regions:
        _reject_ccpr_static_overlap(active, regions)
    if permeability:
        _include_permeability(active, grid, dt)
    if not np.any(active):
        return None, regions
    box = _make_box(family, active, grid, periodic)
    loss = (
        None
        if electric
        else _cropped_losses(magnetic_losses(grid, box.components, dt), box)
    )
    inverse, damping = operators(box)
    return StaticTensorPlan(box, inverse, loss, damping), regions


def _reject_ccpr_static_overlap(static: np.ndarray, regions: tuple) -> None:
    """The CCPR derivative and a static box both replace the kernel tensor."""
    from beamz.simulation.compile.physics.ccpr import CCPRPolarizationRegion

    for region in regions:
        if not isinstance(region, CCPRPolarizationRegion):
            continue
        reach = tuple(
            slice(max(0, s.start - _HALO), s.stop + _HALO)
            for s in region.box.cell_slices
        )
        if np.any(static[reach]):
            raise ValueError(
                "CCPR poles with an E' (b != 0) term cannot yet overlap media "
                "with non-symmetric tensors or off-diagonal/magnetic "
                f"conductivity (within {_HALO} cells)."
            )


def validate_mode_ports(material_grid, sources, monitors) -> None:
    """Reject mode ports whose modal solve cannot reproduce the propagation media.

    Mode sources and mode monitors inside tensor-pole media are solved at each
    of their frequencies (see
    :class:`beamz.design.material_views.DispersionFolding`), with electric
    poles folded into permittivity and magnetic poles into permeability.
    Diagonal and full symmetric permeability tensors are reproduced by the 3D
    port solve; a 2D (line) port supports diagonal permeability only. Ports
    must avoid gyrotropic media, whose poles cannot be frozen into static
    reciprocal tensors, and media needing the full static-tensor update
    (non-symmetric tensors, off-diagonal or magnetic conductivity).
    """
    if not sources and not monitors:
        return

    # Only 2D TM line ports see in-plane (xy) magnetic coupling.
    tm_2d = len(material_grid.shape) == 2 and material_grid.polarization == "tm"
    static, gyrotropic, coupled = 1, 2, 3
    cell = material_grid.magnetic_tensors.get("mu_cell") if tm_2d else None
    cross = cell[3] if cell is not None and cell.shape[0] == 6 else None

    def priority(medium):
        if not foldable(medium):
            return gyrotropic
        if tm_2d and any(
            pole.weight[3] or (pole.edot and pole.edot[3])
            for pole in medium.magnetic_poles
        ):
            return coupled
        return static if medium.requires_static_correction else 0

    for kind, ports in (("ModeSource", sources), ("ModeMonitor", monitors)):
        for port in ports:
            cells = _port_window(material_grid, port.center, port.size, port=port)
            media = _media_in(material_grid, cells)
            conflict = max((priority(medium) for medium, _ in media), default=0)
            if conflict == coupled or (
                cross is not None
                and np.any(np.abs(np.asarray(cross[cells], float)) > 1e-10)
            ):
                raise ValueError(
                    f"2D TM {kind} planes cannot yet overlap off-diagonal (xy) "
                    "permeability; use a diagonal permeability tensor at the "
                    "port or a 3D simulation."
                )
            if conflict == gyrotropic:
                raise ValueError(
                    f"{kind} planes cannot yet overlap gyrotropic media; "
                    "place the port outside them."
                )
            if conflict == static:
                raise ValueError(
                    f"{kind} planes cannot yet overlap media with non-symmetric "
                    "tensors, off-diagonal conductivity or magnetic "
                    "conductivity; place the port outside them."
                )


# ---------------------------------------------------------------------------
# Pytree registration: plans can be rebuilt from traced design parameters and
# passed through jitted scans. Boxes are static metadata (slices are stored as
# (start, stop, step) tuples because slices are unhashable on older Pythons); every
# array is a leaf.


def _flatten_box(box: YeeBox):
    bounds = tuple((part.start, part.stop, part.step) for part in box.cell_slices)
    return (box.widths,), (box.family, box.components, bounds, box.seams)


def _unflatten_box(meta: tuple, children: tuple) -> YeeBox:
    family, components, bounds, seams = meta
    cells = tuple(slice(*part) for part in bounds)
    return _yee_box(family, components, cells, children[0], seams)


def _register_fields(cls: type, meta: tuple[str, ...] = ()) -> None:
    data = tuple(f.name for f in dataclass_fields(cls) if f.name not in meta)
    jax.tree_util.register_dataclass(cls, data_fields=data, meta_fields=meta)


jax.tree_util.register_pytree_node(YeeBox, _flatten_box, _unflatten_box)
_register_fields(InverseOperator)
_register_fields(StaticTensorPlan)
_register_fields(TensorPolarizationRegion)
_register_fields(GyrotropicRegion, ("iterations",))
_register_fields(AnisotropicPlan)
