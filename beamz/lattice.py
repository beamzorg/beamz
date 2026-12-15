"""Shared Yee-lattice geometry, coordinates, sampling, and material colocation."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import product
from types import MappingProxyType
from typing import Any, Literal, Mapping

import jax.numpy as jnp
import numpy as np

from beamz._region_array import _region_shape
from beamz._region_array import flat_tiles as _flat_tiles
from beamz.const import EPS_0, MU_0, µm

# Electric samples are centered along their axis, magnetic samples across it.
_COMPONENT_AXIS_OFFSETS_3D = {
    family + a: {b: 0.5 if (a == b) == (family == "E") else 0.0 for b in "zyx"}
    for family in "EH"
    for a in "xyz"
}


def component_axis_offsets_3d(component: str) -> dict[str, float]:
    """Return physical Yee offsets, in grid-cell units, for a 3D component."""
    try:
        return _COMPONENT_AXIS_OFFSETS_3D[component].copy()
    except KeyError as exc:
        raise ValueError(f"Unsupported component {component!r}") from exc


def component_shape_3d(
    component: str, grid_shape: tuple[int, ...]
) -> tuple[int, int, int]:
    """Return the complete stored 3D Yee support for a field component."""
    # Material cells are the common basis; complete supports retain both domain walls
    # instead of introducing a second expanded representation only for PEC cavities.
    if len(grid_shape) != 3:
        raise ValueError(f"A 3D grid shape must have three dimensions: {grid_shape!r}")
    offsets = component_axis_offsets_3d(component)
    nz, ny, nx = map(int, grid_shape)
    return nz + (not offsets["z"]), ny + (not offsets["y"]), nx + (not offsets["x"])


@dataclass(frozen=True, slots=True)
class _YeeWindow:
    """Contiguous cell slices in storage order and their bounding Yee supports."""

    cells: tuple[slice, ...]

    @classmethod
    def from_bounds(cls, bounds):
        return cls(tuple(slice(start, stop) for start, stop in bounds))

    @property
    def origin(self):
        return tuple(span.start or 0 for span in self.cells)

    @property
    def shape(self):
        return _region_shape(self.cells)

    @property
    def nodes(self):
        return tuple(
            slice(span.start, None if span.stop is None else span.stop + 1)
            for span in self.cells
        )

    def component(self, name, field_shape=None):
        offsets = component_axis_offsets_3d(name)
        axes = "zyx"[-len(self.cells) :]
        spans = tuple(
            cell if offsets[axis] else node
            for axis, cell, node in zip(axes, self.cells, self.nodes, strict=True)
        )
        if field_shape is None:
            return spans
        clipped = []
        for span, size in zip(spans, field_shape, strict=True):
            start = max(0, min(int(span.start or 0), int(size)))
            stop = int(size) if span.stop is None else min(int(span.stop), int(size))
            clipped.append(slice(start, max(start, stop)))
        return tuple(clipped)

    def edges(self, grid):
        axes = "xyz"[: len(self.cells)]
        return tuple(
            grid.axis_edges(axis)[span]
            for axis, span in zip(axes, self.nodes[::-1], strict=True)
        )

    def packed(self, tensors, *, supports=None, copy=False):
        """Keep the component axis and the full bounding support of each tensor."""
        supports = self.nodes if supports is None else supports
        result = {}
        for name, tensor in tensors.items():
            region = self.cells if name in ("epsilon", "mu", "mu_cell") else supports
            data = np.asarray(tensor[:, *region])
            result[name] = data.copy() if copy else data
        return result


def _uniform_samples(count, offset, dx_um, span=slice(None)):
    samples = np.arange(*span.indices(count), dtype=np.float64)
    if offset:
        samples += offset
    # Leave promotion and tracing to the spacing's own multiply for non-floats.
    return (
        operator.imul(samples, dx_um) if isinstance(dx_um, float) else samples * dx_um
    )


def component_coordinates_3d_um(
    component: str, grid_shape: tuple[int, ...], dx_um: float
) -> dict[str, np.ndarray]:
    """Return Beamz raw Yee sample coordinates for a stored 3D component."""

    shape = component_shape_3d(component, grid_shape)
    offsets = _COMPONENT_AXIS_OFFSETS_3D[component]
    return {
        a: _uniform_samples(n, offsets[a], dx_um)
        for a, n in zip("zyx", shape, strict=True)
    }


def _edge_samples(grid, axis, offset, index=slice(None)):
    edges = np.asarray(grid.axis_edges(axis), dtype=np.float64)
    if offset == 0.0:
        return edges[index]
    return 0.5 * (edges[:-1][index] + edges[1:][index])


def component_coordinates_rectilinear(
    component: str, grid, *, plane: str | None = None, polarization: str = "tm"
) -> dict[str, np.ndarray]:
    """Return exact physical Yee coordinates from rectilinear grid edges."""

    if plane is None:
        offsets = component_axis_offsets_3d(component)
        return {a: _edge_samples(grid, a, offset) for a, offset in offsets.items()}

    canonical = canonical_component_2d(component, plane, polarization)
    if canonical is None:
        return {}
    offsets = _COMPONENT_AXIS_OFFSETS_3D[canonical]
    col, row, _ = grid_axes_in_physical_frame_2d(plane)
    return {
        row: _edge_samples(grid, "y", offsets["y"]),
        col: _edge_samples(grid, "x", offsets["x"]),
    }


_FRAME_2D = {
    "xy": ("x", "y", "z"),
    "xz": ("x", "z", "y"),
    "yz": ("y", "z", "x"),
}


def grid_axes_in_physical_frame_2d(plane: str) -> tuple[str, str, str]:
    """Map stored rectilinear ``(x, y, z)`` axes to physical axes for a 2D plane."""
    try:
        return _FRAME_2D[str(plane).lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported 2D plane {plane!r}.") from exc


def grid_vector_to_physical_2d(
    values: tuple[float, float, float], plane: str
) -> tuple[float, float, float]:
    """Permute a stored-grid vector into public physical ``(x, y, z)`` order."""
    stored = tuple(map(float, values))
    if len(stored) != 3:
        raise ValueError("A stored-grid vector must contain three values.")
    physical = dict(zip(grid_axes_in_physical_frame_2d(plane), stored, strict=True))
    return physical["x"], physical["y"], physical["z"]


def physical_vector_to_grid_2d(
    values: tuple[float, float, float], plane: str
) -> tuple[float, float, float]:
    """Permute a public physical vector into stored-grid ``(x, y, z)`` order."""
    physical = dict(zip("xyz", map(float, values), strict=True))
    grid_x, grid_y, grid_z = grid_axes_in_physical_frame_2d(plane)
    return physical[grid_x], physical[grid_y], physical[grid_z]


def in_plane_vector_2d(
    values: tuple[float, float, float], plane: str
) -> tuple[float, float]:
    """Select the public offsets corresponding to stored grid ``(x, y)`` order."""
    return physical_vector_to_grid_2d(values, plane)[:2]


def coordinates_in_public_frame(
    coordinates: Mapping[str, Any], coordinate_offset: tuple[float, float, float]
) -> dict[str, np.ndarray]:
    """Translate solver-local axis coordinates into the public coordinate frame.

    Simulation devices are lowered according to ``local = public + offset``.
    Analysis therefore applies the inverse translation to exact Yee coordinates.
    """

    offsets = dict(zip("xyz", map(float, coordinate_offset), strict=True))
    return {
        axis: np.asarray(values, dtype=np.float64) - offsets.get(axis, 0.0)
        for axis, values in coordinates.items()
    }


_FIELD_COMPONENTS = tuple(_COMPONENT_AXIS_OFFSETS_3D)
_ACTIVE_2D = {"tm": ("Ez", "Hx", "Hy"), "te": ("Ex", "Ey", "Hz")}
_FIELD_MATERIALS = {
    name: ("eps_" if name.startswith("E") else "mu_") + name.lower()
    for name in _FIELD_COMPONENTS
}


@dataclass(frozen=True, slots=True)
class _MaterialSupport:
    """One diagonal sample, from a native raster output to a solver field."""

    cell: str
    component: str
    raster: str
    diagonal: int


_MATERIAL_SUPPORTS = {
    prefix + axis: _MaterialSupport(cell, family + axis, raster + axis, i)
    for prefix, family, cell, raster in (
        ("eps_", "E", "permittivity", "epsilon_e"),
        ("sig_", "E", "conductivity", "conductivity_e"),
        ("mu_h", "H", "permeability", "mu_h"),
    )
    for i, axis in enumerate("xyz")
}


_TENSOR = {
    s.component: name
    for name, s in _MATERIAL_SUPPORTS.items()
    if s.cell != "conductivity"
}
_TENSOR.update(Node="eps_node", Cell="mu_cell")


def _axis_index(component: str) -> int:
    return "xyz".index(component[-1].lower())


def common_grid_shape_3d(fields) -> tuple[int, int, int]:
    """Return the largest logical Yee component support for a field container."""
    shapes = getattr(fields, "_logical_component_shapes", None) or getattr(
        fields, "component_shapes", None
    )
    supports = (
        shapes.values()
        if shapes
        else (getattr(fields, c).shape for c in _FIELD_COMPONENTS if hasattr(fields, c))
    )
    rank3 = [tuple(map(int, s)) for s in supports if len(s) == 3]
    if rank3:
        return tuple(map(max, zip(*rank3, strict=True)))
    fallback = getattr(fields, "grid_shape", None)
    if fallback is None:
        fallback = np.shape(fields.permittivity)
    if len(fallback) != 3:
        raise ValueError("A common 3D Yee shape requires rank-3 fields.")
    z, y, x = map(int, fallback)
    return z, y, x


def plane_axes_3d(normal_axis: str) -> tuple[str, str]:
    """Return tangential axes in stored plane-array order."""
    axis = str(normal_axis).lower()
    if axis not in ("x", "y", "z"):
        raise ValueError(f"Unsupported plane normal {normal_axis!r}.")
    first, second = "zyx".replace(axis, "")
    return first, second


def _uniform_axis_centers(lower: float, upper: float, count: int) -> np.ndarray:
    count = int(count)
    if count <= 0:
        return np.zeros((0,), dtype=np.float64)
    lower, upper = float(lower), float(upper)
    if count == 1:
        return np.asarray([0.5 * (lower + upper)], dtype=np.float64)
    return lower + _uniform_samples(count, 0.5, (upper - lower) / count)


def _plane_spans(normal_axis, region):
    for axis in plane_axes_3d(normal_axis):
        interval = region.axis_interval(axis)
        if interval is None:
            raise ValueError(f"Plane is missing its {axis!r} tangential interval.")
        yield axis, "xyz".index(axis), slice(int(interval.start), int(interval.stop))


def yee_plane_coordinates_3d(center, size, normal_axis: str, region, grid=None):
    """Return tangential cell-center coordinates for a snapped physical plane."""
    center, size = tuple(map(float, center)), tuple(map(float, size))
    rows, cols = (
        _edge_samples(grid, axis, 0.5, span)
        if grid is not None
        else _uniform_axis_centers(
            center[i] - size[i] / 2, center[i] + size[i] / 2, span.stop - span.start
        )
        for axis, i, span in _plane_spans(normal_axis, region)
    )
    return rows, cols


def linear_interpolation_plan(source, target):
    source = np.asarray(source, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    if source.size == 0:
        raise ValueError("Yee interpolation source coordinates cannot be empty.")
    # Endpoints collapse to a single sample, including singleton axes.
    high = source.searchsorted(target, side="right")
    high[target <= source[0]] = 0
    high[target >= source[-1]] = source.size
    low = np.maximum(0, high - 1)
    np.minimum(high, source.size - 1, out=high)
    left = source[low]
    gap = source[high] - left
    alpha = np.divide(
        target - left, gap, out=np.zeros_like(target), where=np.abs(gap) > 0
    )
    return (
        low.astype(np.int32),
        high.astype(np.int32),
        (1.0 - alpha).astype(np.float32),
        alpha.astype(np.float32),
    )


def _axis_samples_m(offset, axis, grid_shape, resolution, grid, span=slice(None)):
    """Read one Yee support in metres, preserving each solver's unit conversion."""
    if grid is not None:
        return _edge_samples(grid, axis, offset, span)
    count = int(grid_shape[-1 - "xyz".index(axis)]) + (not offset)
    if len(grid_shape) == 2:
        return _uniform_samples(count, offset, resolution, span)
    samples = _uniform_samples(count, offset, float(resolution / µm), span)
    return np.multiply(samples, µm, out=samples)


def _sample_window(axis, target, shape, resolution, grid, stop=None):
    """Keep the neighbors of a point or short aperture, even at a clipped wall."""
    edges = None if grid is None else grid.axis_edges(axis)
    count = len(edges) if edges is not None else int(shape[-1 - "xyz".index(axis)]) + 1
    limit = count if stop is None else min(count, stop)
    # For short axes the two extra searches cost more than the coordinates.
    if limit <= 8192 or not target.size or 2 * target.size >= limit:
        return slice(0, stop)
    lo, hi = target.min(), target.max()
    if edges is None:
        if not resolution or not (math.isfinite(lo) and math.isfinite(hi)):
            return slice(0, stop)
        lo, hi = float(lo) / resolution, float(hi) / resolution
    else:
        lo, hi = np.searchsorted(edges, (lo, hi))
    start = int(max(0, min(limit, lo) - 2))
    end = int(min(limit, max(0, hi) + 3))
    return slice(start, end)


def _axis_plan(offset, axis, shape, resolution, grid, target, stop=None):
    span = _sample_window(axis, target, shape, resolution, grid, stop)
    samples = _axis_samples_m(offset, axis, shape, resolution, grid, span)
    low, high, a, b = linear_interpolation_plan(samples, target)
    if span.start:
        low += span.start
        high += span.start
    return low, high, a, b


def normal_plane_wave_transfer(
    component, *, axis, plane_position, wave_number, grid_shape, resolution, grid=None
):
    """Normal gather response to exp(+i k (x - plane)) on a Yee component.

    ``wave_number`` is signed. Modal projection applies this measurement factor
    before normalizing the measured basis to unit discrete Poynting flux.
    Transverse quadrature and temporal leapfrog phases are separate operations.
    """
    if grid is None and len(grid_shape) != 3:
        raise ValueError(f"A 3D grid shape must have three dimensions: {grid_shape!r}")
    position = np.asarray([plane_position])
    span = _sample_window(axis, position, grid_shape, resolution, grid)
    offset = component_axis_offsets_3d(component)[axis]
    coordinates = _axis_samples_m(offset, axis, grid_shape, resolution, grid, span)
    low, high, wlow, whigh = linear_interpolation_plan(coordinates, position)
    phase = np.exp(1j * wave_number * (coordinates[[low, high]] - plane_position))
    return complex((wlow * phase[0] + whigh * phase[1])[0])


def sampling_coordinates(indices, shape):
    """Decode static global indices before JAX can narrow them to 32 bits.

    Large sharded domains need wide host flat indices even when each dimension
    and each local native buffer fits 32-bit addressing. Coordinates stay small.
    """
    if isinstance(indices, np.ndarray) or math.prod(shape) > np.iinfo(np.int32).max:
        return tuple(
            jnp.asarray(value, dtype=jnp.int32)
            for value in np.unravel_index(np.asarray(indices), shape)
        )
    return jnp.unravel_index(indices, shape)


# Stable compacting order for all 256 masks of the eight trilinear corners.
# A set bit marks a discarded corner, including in the zero-weight padding.
_CORNER_ORDER = np.argsort(
    np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=-1), kind="stable"
)


def _component_plane_plan_3d(
    component: str,
    *,
    normal_axis: str,
    plane_position: float,
    coordinates: tuple[np.ndarray, np.ndarray],
    resolution: float,
    grid_shape: tuple[int, int, int],
    field_shape: tuple[int, int, int],
    grid=None,
):
    axes = (*plane_axes_3d(normal_axis), normal_axis)
    # A Cartesian product only needs one interpolation per coordinate axis.
    coords0, coords1 = map(np.ravel, coordinates)
    position = np.asarray([plane_position], dtype=coords0.dtype)
    nz, ny, nx = map(int, field_shape)
    storage = ((nz, ny * nx), (ny, nx), (nx, 1))
    dtype = np.int64 if nz * ny * nx > np.iinfo(np.int32).max else np.int32
    stagger = component_axis_offsets_3d(component)
    offsets, weights = [], []
    for axis, target in zip(axes, (coords0, coords1, position), strict=True):
        stop, stride = storage["zyx".index(axis)]
        low, high, a, b = _axis_plan(
            stagger[axis], axis, grid_shape, resolution, grid, target, stop
        )
        offsets.append(tuple(np.multiply(i, stride, dtype=dtype) for i in (low, high)))
        weights.append((a, b))
    shape = (coords0.size, coords1.size)
    threshold = 4.0 * np.finfo(np.float32).eps

    def batches():
        # Bound temporary memory to 16,384 points independently of plane area.
        return _flat_tiles(shape, np.float32, 64 * 1024)

    def corners(op, pairs, part, out=None):
        row, col = part
        if out is None:
            rows, cols, _ = pairs
            out = np.empty((*rows[0][row].shape, cols[0][col].size, 8), rows[0].dtype)
        for lane, (u, v, w) in enumerate(product(*pairs)):
            op(op(u[row, None], v[col]), w[0], out=out[..., lane])
        return out

    # All batches need the same width, including any nonfinite sample weights.
    width = 0
    for part in batches():
        valid = np.abs(corners(np.multiply, weights, part)) > threshold
        width = max(width, int(valid.sum(axis=-1, dtype=np.uint8).max()))
        if width == 8:
            break
    width = width or 8
    indices = np.empty((*shape, width), dtype)
    combined = np.empty((*shape, width), np.float32)
    for part in batches():
        values = corners(
            np.multiply, weights, part, combined[part] if width == 8 else None
        )
        valid = np.abs(values) > threshold
        values[~valid] = 0
        total = values.sum(axis=-1, keepdims=True)
        np.divide(values, total, out=values, where=total != 0)
        block = corners(np.add, offsets, part, indices[part] if width == 8 else None)
        if width != 8:
            discarded = np.packbits(~valid, axis=-1)[..., 0]
            order = _CORNER_ORDER[discarded, :width]
            combined[part] = np.take_along_axis(values, order, axis=-1)
            indices[part] = np.take_along_axis(block, order, axis=-1)
            del values, block
    return indices.reshape(-1, width), combined.reshape(-1, width)


@dataclass(frozen=True, slots=True)
class YeePlaneQuadrature:
    """Compiled field colocation and area integration for one Yee-grid plane."""

    normal_axis: int
    sample_area: float
    integration_weights: np.ndarray
    coordinates: tuple[np.ndarray, np.ndarray]
    plans: Mapping[str, tuple[np.ndarray, np.ndarray]]

    @property
    def point_count(self) -> int:
        return int(self.coordinates[0].size * self.coordinates[1].size)

    def plan(self, component: str):
        return self.plans[component]

    def sample(self, fields: Mapping[str, np.ndarray]):
        return tuple(
            np.sum(np.asarray(fields[name]).reshape(-1)[indices] * weights, axis=-1)
            for name, (indices, weights) in self.plans.items()
        )


def yee_plane_area_weights(*, center, size, normal_axis, region, grid):
    """Physical cell areas clipped to the requested rectilinear aperture."""
    clipped = []
    for axis, i, span in _plane_spans(normal_axis, region):
        edges = np.asarray(grid.axis_edges(axis))
        mid, half = float(center[i]), float(size[i]) / 2
        widths = np.minimum(edges[1:][span], mid + half) - np.maximum(
            edges[:-1][span], mid - half
        )
        clipped.append(np.maximum(0.0, widths, out=widths))
    return np.outer(*clipped).reshape(-1)


def compile_yee_plane_quadrature_3d(
    *,
    center,
    size,
    normal_axis: str,
    region,
    resolution: float,
    grid_shape: tuple[int, int, int],
    component_shapes: Mapping[str, tuple[int, int, int]],
    grid=None,
    components: tuple[str, ...] = _FIELD_COMPONENTS,
) -> YeePlaneQuadrature:
    """Compile the canonical plane colocation used by monitors and sources."""
    normal_axis = str(normal_axis).lower()
    coordinates = yee_plane_coordinates_3d(center, size, normal_axis, region, grid=grid)
    normal = "xyz".index(normal_axis)
    plane_position = float(tuple(center)[normal])
    plans = {
        component: _component_plane_plan_3d(
            component,
            normal_axis=normal_axis,
            plane_position=plane_position,
            coordinates=coordinates,
            resolution=float(resolution),
            grid_shape=grid_shape,
            field_shape=component_shapes[component],
            grid=grid,
        )
        for component in components
    }
    if grid is None:
        # These samples are cell centers inside the requested aperture, not
        # endpoint samples. An N/(N-1) endpoint correction overcounts its area.
        i, j = map("xyz".index, plane_axes_3d(normal_axis))
        count = math.prod(c.size for c in coordinates)
        sample_area = float(size[i] * size[j]) / max(count, 1)
        weights = np.empty((0,), dtype=np.float64)
    else:
        weights = yee_plane_area_weights(
            center=center, size=size, normal_axis=normal_axis, region=region, grid=grid
        )
        sample_area = float(np.mean(weights))
    return YeePlaneQuadrature(normal, sample_area, weights, coordinates, plans)


# Positive cyclic tangents (electric, magnetic) for x, y and z normals.
_CYCLIC = ((1, 2), (2, 0), (0, 1))


def _poynting_component(fields, axis, *, phasor):
    def magnetic(i):
        value = fields[3 + i]
        return jnp.conj(value) if phasor else value

    a, b = _CYCLIC[axis]
    return fields[a] * magnetic(b) - fields[b] * magnetic(a)


def yee_flux(
    samples, normal_axis: int, *, normal_sign=1.0, measure: Any = 1.0, phasor=False
):
    """Integrate signed Poynting flux from six colocated Yee field samples."""
    ex, ey, ez, hx, hy, hz = map(jnp.asarray, samples)
    axis = int(normal_axis)
    if phasor:
        hx, hy, hz = map(jnp.conj, (hx, hy, hz))
    fields = ex, ey, ez, hx, hy, hz
    if axis < 0:
        sx, sy, sz = (_poynting_component(fields, i, phasor=False) for i in range(3))
        flux = jnp.sqrt(jnp.abs(sx) ** 2 + jnp.abs(sy) ** 2 + jnp.abs(sz) ** 2)
    else:
        flux = _poynting_component(fields, axis, phasor=False) * float(normal_sign)
    total = jnp.sum(flux * jnp.asarray(measure, dtype=flux.dtype))
    return 0.5 * jnp.real(total) if phasor else total


CURL_TERMS = tuple(((b, 2 - a), (a, 2 - b)) for a, b in _CYCLIC)
_EDGES = (("front", "back"), ("bottom", "top"), ("left", "right"))


@dataclass(frozen=True, slots=True)
class YeeDerivative:
    """One signed curl contribution, in the order used by packed CPML memory."""

    target: str
    source: str
    direction: str
    axis: int
    sign: float
    profile: str


@cache
def _curl_term(target, sign, index, axis, is_3d):
    source = ("E" if target[0] == "H" else "H") + "xyz"[index]
    direction = "zyx"[axis]
    profile = f"cpml3d_{target}{direction}" if is_3d else f"{target}_{direction}"
    return YeeDerivative(
        target, source, direction, axis if is_3d else axis - 1, sign, profile
    )


def yee_curl_terms(
    phase: Literal["H", "E"], is_3d: bool, polarization_2d: str = "tm"
) -> tuple[YeeDerivative, ...]:
    """Project the positive/negative (source xyz, axis zyx) pairs onto active supports."""
    pol = "tm" if polarization_2d == "tm" else "te"
    targets = _FIELD_COMPONENTS if is_3d else _ACTIVE_2D[pol]
    return tuple(
        _curl_term(target, sign, index, axis, is_3d)
        for target in targets
        if target[0] == phase
        for sign, (index, axis) in zip(
            (1.0, -1.0), CURL_TERMS[_axis_index(target)], strict=True
        )
        if is_3d or axis
    )


def curl_e_to_h_3d(ex, ey, ez, resolution):
    """Differentiate the complete electric Yee supports onto H sites."""
    return _curl_3d((ex, ey, ez), resolution, None)


def _inverse_distances(
    widths: np.ndarray, *, backward: bool, periodic: bool = False
) -> np.ndarray:
    """Inverse distances along one primal or dual Yee axis."""
    widths = np.asarray(widths, dtype=np.float64)
    if not backward:
        return 1.0 / widths
    inverse = np.empty(widths.size + 1, dtype=np.float64)
    inverse[1:-1] = 2.0 / (widths[:-1] + widths[1:])
    if periodic:
        inverse[0] = inverse[-1] = 2.0 / (widths[-1] + widths[0])
    else:
        inverse[0], inverse[-1] = 1.0 / widths[0], 1.0 / widths[-1]
    return inverse


def curl_e_to_h_3d_metric(ex, ey, ez, grid):
    """Differentiate electric fields using exact rectilinear cell widths."""
    return _curl_3d((ex, ey, ez), None, grid)


def _raw_difference(array, axis):
    leading = (slice(None),) * axis
    return array[(*leading, slice(1, None))] - array[(*leading, slice(None, -1))]


def _difference(array: Any, axis: int, distance: Any, scale: Any) -> Any:
    values = jnp.moveaxis(array, axis, 0)
    distance = jnp.asarray(distance, dtype=values.dtype)
    if distance.ndim == 1:
        distance = distance.reshape((-1,) + (1,) * (values.ndim - 1))
    return jnp.moveaxis(scale(values[1:] - values[:-1], distance), 0, axis)


def adjacent_difference(array, axis, resolution):
    return _difference(array, axis, resolution, operator.truediv)


def metric_adjacent_difference(array, axis, inverse_distance):
    """Apply an adjacent difference scaled by a precomputed inverse distance."""
    return _difference(jnp.asarray(array), axis, inverse_distance, operator.mul)


def h_boundary_views(
    terms,
    fields,
    metallic_edges,
    *,
    logical_shapes=None,
    periodic_axes=frozenset(),
    periodic_phases=(),
):
    """Ghost-pad each H source along its derivative axis, in curl order."""
    views = []
    for term in terms:
        axis, array = term.axis, fields[term.source]
        size = None if logical_shapes is None else logical_shapes[term.source][axis]
        logical_size = int(array.shape[axis] if size is None else size)
        if not 0 < logical_size <= int(array.shape[axis]):
            raise ValueError(
                f"Logical boundary size {logical_size} is invalid for shape {array.shape}."
            )

        # Keep the storage order through the curl. Transposing before the
        # concatenation changes JAX fusion and roundoff near field nulls.
        prefix = (slice(None),) * (axis % array.ndim)
        physical = array[(*prefix, slice(logical_size))]
        low = physical[(*prefix, slice(1))]
        high = physical[(*prefix, slice(-1, None))]
        periodic = axis in periodic_axes
        if periodic:
            periodic_phase = periodic_phases[axis] if periodic_phases else 1.0
            low, high = high / periodic_phase, low * periodic_phase
        if not periodic or array.ndim == 2:
            low_edge, high_edge = _EDGES[axis - array.ndim]
            low = jnp.zeros_like(low) if low_edge in metallic_edges else low
            high = jnp.zeros_like(high) if high_edge in metallic_edges else high
        parts = (low, physical, high)
        if array.ndim == 3:
            parts += (array[(*prefix, slice(logical_size, None))],)
        views.append(jnp.concatenate(parts, axis=axis))
    return tuple(views)


def build_h_boundary_views_for_e_3d(
    hx,
    hy,
    hz,
    metallic_edges=frozenset(),
    *,
    logical_shapes=None,
    periodic_axes=frozenset(),
    periodic_phases=(),
):
    """Create the six ghost-padded H views consumed by the 3D E curl."""
    terms = yee_curl_terms("E", True)
    views = h_boundary_views(
        terms,
        {"Hx": hx, "Hy": hy, "Hz": hz},
        metallic_edges,
        logical_shapes=logical_shapes,
        periodic_axes=periodic_axes,
        periodic_phases=periodic_phases,
    )
    return {
        f"{term.source.lower()}_{term.direction}": view
        for term, view in zip(terms, views, strict=True)
    }


def _curl_3d(sources, resolution, grid, *, backward=False):
    metrics = grid is not None and tuple(
        _inverse_distances(grid.cell_widths(axis), backward=backward) for axis in "zyx"
    )

    def derivative(source: int, axis: int):
        key = f"h{'xyz'[source]}_{'zyx'[axis]}" if backward else source
        values = sources[key]
        if metrics:
            return metric_adjacent_difference(values, axis, metrics[axis])
        return (
            adjacent_difference(values, axis, resolution)
            if backward
            else _raw_difference(values, axis)
        )

    curls = (derivative(*p) - derivative(*n) for p, n in CURL_TERMS)
    return tuple(curls) if backward or metrics else tuple(c / resolution for c in curls)


def _curl_h(fields: tuple, resolution, grid, *, shapes: tuple, views: Mapping) -> tuple:
    # A backward difference adds one node on its derivative axis.
    expected = tuple(
        shape
        if shape is not None
        else tuple(n + (d == axis) for d, n in enumerate(fields[source].shape))
        for shape, ((source, axis), _) in zip(shapes, CURL_TERMS, strict=True)
    )

    curls = _curl_3d(views, resolution, grid, backward=True)
    actual = tuple(curl.shape for curl in curls)
    if actual != expected:
        raise ValueError(f"curl(H) shapes {actual} do not match {expected}")
    return curls


def curl_h_to_e_3d(
    hx,
    hy,
    hz,
    resolution,
    ex_shape=None,
    ey_shape=None,
    ez_shape=None,
    *,
    boundary_views,
):
    """Differentiate H onto E sites using explicit boundary ghost views."""
    shapes = ex_shape, ey_shape, ez_shape
    return _curl_h((hx, hy, hz), resolution, None, shapes=shapes, views=boundary_views)


def curl_h_to_e_3d_metric(
    hx, hy, hz, grid, ex_shape=None, ey_shape=None, ez_shape=None, *, boundary_views
):
    """Differentiate magnetic fields using exact dual-grid distances."""
    shapes = ex_shape, ey_shape, ez_shape
    return _curl_h((hx, hy, hz), None, grid, shapes=shapes, views=boundary_views)


def advance_h_field(field, curl, sigma_m, dt):
    """Advance one magnetic Yee component through a source-free half-step."""
    loss = sigma_m * dt / (2.0 * MU_0)
    denominator = 1.0 + loss
    return field * (1.0 - loss) / denominator - (dt / MU_0) / denominator * curl


def advance_e_field(field, curl, conductivity, permittivity, dt, region):
    """Advance one electric Yee component through a source-free half-step."""
    loss = conductivity * dt / (2.0 * EPS_0 * permittivity)
    denominator = 1.0 + loss
    updated = field[region] * (1.0 - loss) / denominator
    updated += (dt / (EPS_0 * permittivity)) / denominator * curl[region]
    return field.at[region].set(updated)


def _yee_indices(shape, region=None):
    if not region:
        return [np.arange(n, dtype=np.int32) for n in shape]
    return [
        np.arange(*span.indices(n), dtype=np.int32)
        if isinstance(span, slice)
        else np.arange(n, dtype=np.int32)[span]
        for n, span in zip(shape, region, strict=False)
    ]


def component_index_arrays_3d(
    component: str,
    grid_shape: tuple[int, ...],
    *,
    stored_shape: tuple[int, ...] | None = None,
    region: tuple[slice, slice, slice] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return voxel indices sampled by a 3D Yee component on a cell-centered raster."""

    # Stored-shape overrides support padded/cropped views while grid_shape still bounds voxels.
    if stored_shape is None:
        shape = component_shape_3d(component, grid_shape)
    else:
        component_axis_offsets_3d(component)
        shape = tuple(map(int, stored_shape))
    indices = [
        np.clip(index, 0, size - 1)
        for index, size in zip(_yee_indices(shape, region), grid_shape, strict=False)
    ]
    return indices[0], indices[1], indices[2]


def sample_voxel_grid_at_component_3d(
    grid,
    component: str,
    *,
    stored_shape: tuple[int, ...] | None = None,
    region: tuple[slice, slice, slice] | None = None,
):
    """Sample a cell-centered 3D raster on a Yee component lattice."""

    values = jnp.asarray(grid)
    if stored_shape is None:
        stored_shape = component_shape_3d(component, values.shape)
    return _sample_yee_axes(values, component, _yee_indices(stored_shape, region), jnp)


def sample_voxel_grid_at_e_component_3d_centered(
    grid,
    component: str,
    *,
    stored_shape: tuple[int, ...] | None = None,
    region: tuple[slice, slice, slice] | None = None,
):
    """Sample a cell-centered 3D raster onto a staggered E site by symmetric averaging."""

    if component not in ("Ex", "Ey", "Ez"):
        raise ValueError(
            "sample_voxel_grid_at_e_component_3d_centered only supports Ex/Ey/Ez"
        )
    return sample_voxel_grid_at_component_3d(
        grid, component, stored_shape=stored_shape, region=region
    )


@cache
def _yee_halo(component):
    """Lower neighbors needed to center the 3D electric raster gathers."""
    offsets = component_axis_offsets_3d(component)
    return tuple(component[0] == "E" and not offset for offset in offsets.values())


def _sample_yee_axes(
    values: Any, component: str, indices: list[np.ndarray], xp: Any
) -> Any:
    """Apply the same axis-ordered gather to a complete raster or a local tile."""
    halo = _yee_halo(component)
    for d, index in enumerate(indices):
        end = values.shape[d] - 1
        high = xp.take(values, np.clip(index, 0, end), axis=d)
        # Clip each neighbor independently so a padded upper node samples the last cell twice.
        if values.ndim == 3 and halo[d]:
            low = xp.take(values, np.clip(index - 1, 0, end), axis=d)
            high = 0.5 * (low + high)
        values = high
    return values


def component_shape_2d(
    component: str,
    grid_shape: tuple[int, ...],
    plane: str = "xy",
    polarization: str = "tm",
) -> tuple[int, int]:
    """Return a public component shape on the selected canonical 2D lattice."""
    canonical = canonical_component_2d(component, plane, polarization)
    return _planar_shape(canonical, grid_shape)


def _planar_shape(canonical, grid_shape):
    if len(grid_shape) != 2:
        raise ValueError(f"A 2D grid shape must have two dimensions: {grid_shape!r}")
    if canonical is None:
        return 1, 1
    offsets = _COMPONENT_AXIS_OFFSETS_3D[canonical]
    ny, nx = map(int, grid_shape)
    return ny + (not offsets["y"]), nx + (not offsets["x"])


def component_shapes(
    grid_shape: tuple[int, ...], polarization: str = "tm"
) -> dict[str, tuple[int, ...]]:
    """Return every canonical field support for a material-grid shape."""
    if len(grid_shape) == 3:
        return {c: component_shape_3d(c, grid_shape) for c in _FIELD_COMPONENTS}
    active = _CANONICAL_2D[normalize_polarization_2d(polarization), "xy"]
    return {c: _planar_shape(active.get(c), grid_shape) for c in _FIELD_COMPONENTS}


def normalize_polarization_2d(value: str) -> Literal["tm", "te"]:
    """Normalize a 2D electromagnetic polarization name."""

    polarization = str(value).strip().lower()
    if polarization in ("tm", "te"):
        return polarization
    raise ValueError("polarization must be 'tm' or 'te'.")


# One axis permutation maps both polarizations. Only the normal component
# changes sign when the physical frame is left-handed (xz).
_PLANES_2D = {
    (pol, plane): {c: c[0] + axes["xyz".index(c[1])] for c in active}
    for pol, active in _ACTIVE_2D.items()
    for plane, axes in _FRAME_2D.items()
}


_CANONICAL_2D = {k: {v: c for c, v in m.items()} for k, m in _PLANES_2D.items()}


def canonical_component_2d(
    component: str, plane: str, polarization: str = "tm"
) -> str | None:
    """Map a public plane component to the selected canonical xy lattice."""
    key = normalize_polarization_2d(polarization), str(plane).lower()
    if key not in _PLANES_2D:
        raise ValueError(f"Unsupported plane {plane!r}")
    return _CANONICAL_2D[key].get(component)


def public_component_2d(
    component: str, plane: str, polarization: str = "tm"
) -> tuple[str, float]:
    """Map a canonical 2D component back to its public label and orientation."""
    key = normalize_polarization_2d(polarization), str(plane).lower()
    try:
        public = _PLANES_2D[key][component]
    except KeyError as exc:
        raise ValueError(
            f"Component {component!r} is not active in canonical 2D plane {plane!r}"
        ) from exc
    return public, -1.0 if key[1] == "xz" and component[1] == "z" else 1.0


def component_coordinates_2d_um(
    component: str,
    grid_shape: tuple[int, ...],
    dx_um: float,
    plane: str,
    polarization: str = "tm",
) -> dict[str, np.ndarray]:
    """Return public-axis coordinates for a canonical 2D Yee component."""
    canonical = canonical_component_2d(component, plane, polarization)
    ny, nx = _planar_shape(canonical, grid_shape)
    offsets = _COMPONENT_AXIS_OFFSETS_3D[canonical or "Ez"]
    col, row, _ = grid_axes_in_physical_frame_2d(plane)
    return {
        row: _uniform_samples(ny, offsets["y"], dx_um),
        col: _uniform_samples(nx, offsets["x"], dx_um),
    }


def sample_voxel_grid_at_component_2d(
    grid,
    component: str,
    plane: str,
    polarization: str = "tm",
    *,
    stored_shape: tuple[int, ...] | None = None,
    region: tuple[slice, slice] | None = None,
):
    """Sample a material raster on the selected canonical 2D Yee support."""
    grid_values = jnp.asarray(grid)
    canonical = canonical_component_2d(component, plane, polarization)
    if canonical is None:
        return grid_values[:1, :1]
    shape = _planar_shape(canonical, grid_values.shape)
    if stored_shape is not None and tuple(map(int, stored_shape)) != shape:
        raise ValueError(f"stored_shape={stored_shape!r} does not match {shape!r}")
    # Both half-cell and node offsets floor to the current cell.
    grid_values = _sample_yee_axes(grid_values, canonical, _yee_indices(shape), jnp)
    return grid_values[region] if region else grid_values


class MaterialCoefficients:
    """Read-only attribute view of material arrays on Yee component supports."""

    __slots__ = ("_values",)

    def __init__(self, **values):
        object.__setattr__(self, "_values", MappingProxyType(values))

    def __getattr__(self, name):
        try:
            return self._values[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def items(self):
        return self._values.items()


def _total_conductivity(fields):
    # Sponge PML contributes physical conductivity; CPML damping lives in psi state.
    base_sigma = fields.conductivity
    if not (fields.has_pml and not fields.has_cpml and hasattr(fields, "pml_data")):
        return base_sigma
    profiles = fields.pml_data
    axes = "xyz" if fields.permittivity.ndim == 3 else "xy"
    sigma_pml = sum(
        (profiles[key] for axis in axes if (key := "sigma_" + axis) in profiles),
        jnp.zeros_like(base_sigma),
    )
    grid = getattr(fields, "material_grid", None)
    isotropic = getattr(grid, "metric_kind", "isotropic_uniform") == "isotropic_uniform"
    return jnp.maximum(base_sigma, sigma_pml) if isotropic else base_sigma + sigma_pml


def _material_conductivities(fields):
    # Only the artificial sponge contributes matched magnetic loss. CPML
    # applies its damping through auxiliary fields.
    total = _total_conductivity(fields)
    if fields.has_pml and not fields.has_cpml:
        return total, total - fields.conductivity
    return total, jnp.zeros((), dtype=jnp.asarray(total).dtype)


def build_material_coefficients(fields, *, yee_materials=None):
    """Collocate every material array once before runtime execution."""

    # The standalone API accepts pre-sampled 3D permittivity only.
    direct = {}
    if fields.permittivity.ndim == 3 and yee_materials:
        direct = {
            key: jnp.asarray(value)
            for key in map(_TENSOR.__getitem__, _FIELD_COMPONENTS[:3])
            if (value := yee_materials.get(key)) is not None
        }
    return _assemble_materials(fields, direct)


def _assemble_materials(
    fields: Any,
    direct: Mapping[str, Any],
    *,
    regional: Callable | None = None,
    seam: Callable | None = None,
) -> MaterialCoefficients:
    """Resolve each Yee support once, before binding the electric aliases."""
    eps, mu = fields.permittivity, fields.permeability
    volume = eps.ndim == 3
    if not volume:
        pol = normalize_polarization_2d(getattr(fields, "polarization_2d", "tm"))
    sponge = getattr(fields, "has_pml", False) and not fields.has_cpml
    if regional is not None:
        # Regional preparation is restricted to CPML and lossless magnetic updates.
        total, sigma = fields.conductivity, np.asarray(0, np.float32)
    else:
        total, sigma = _material_conductivities(fields)
        if sponge:
            sigma = jnp.asarray(sigma)
            if sigma.ndim or float(sigma) != 0.0:
                sigma = sigma * mu * MU_0 / EPS_0
            elif volume:
                sigma = jnp.zeros((), dtype=sigma.dtype)

    def sample(values: Any, component: str) -> Any:
        if regional is not None:
            return regional(values, component, getattr(fields, component).shape)
        electric = component.startswith("E")
        if not jnp.ndim(values):
            return jnp.asarray(values) if volume and electric else values
        if not volume:
            return sample_voxel_grid_at_component_2d(values, component, "xy", pol)
        shape = None if electric else getattr(fields, component).shape
        return sample_voxel_grid_at_component_3d(values, component, stored_shape=shape)

    data = {"total_conductivity": total}
    region = (slice(None),) * eps.ndim
    for axis in "xyz":
        e, h = "E" + axis, "H" + axis
        for key, grid in ((_TENSOR[e], eps), ("sig_" + axis, total)):
            value = direct[key] if key in direct else sample(grid, e)
            if sponge and key.startswith("sig_") and key in direct:
                # Add only the sponge contribution to the supplied conductivity.
                physical = sample(fields.conductivity, e)
                value = value + sample(total, e) - physical
            data[key] = seam(value) if seam is not None else value
        data["sigma_m_h" + axis] = sample(sigma, h)
        key = _TENSOR[h]
        data[key] = direct[key] if key in direct else sample(mu, h)
        data[_FIELD_MATERIALS[e]] = data[_TENSOR[e]]
        data["region_" + axis] = region
    return MaterialCoefficients(**data)


def attach_material_coefficients(fields, materials) -> None:
    fields.materials = materials
    for name, value in materials.items():
        setattr(fields, name, value)


def material_for_component(materials, component: str):
    try:
        return getattr(materials, _FIELD_MATERIALS[component])
    except KeyError as exc:
        raise ValueError(f"Unsupported field component {component!r}") from exc


def component_material_at(fields, component: str, index):
    materials = getattr(fields, "materials", fields)
    material = material_for_component(materials, component)
    return material if material.ndim == 0 else material[index]
