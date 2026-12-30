"""Shared Yee-lattice geometry, coordinates, sampling, and material colocation."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, Mapping

import jax.numpy as jnp
import numpy as np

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
        return dict(_COMPONENT_AXIS_OFFSETS_3D[component])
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
    shape = tuple(
        int(size) + int(offsets[axis] == 0.0)
        for axis, size in zip(("z", "y", "x"), grid_shape, strict=True)
    )
    return shape[0], shape[1], shape[2]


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
        return tuple(span.stop - (span.start or 0) for span in self.cells)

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


def component_coordinates_3d_um(
    component: str, grid_shape: tuple[int, ...], dx_um: float
) -> dict[str, np.ndarray]:
    """Return Beamz raw Yee sample coordinates for a stored 3D component."""

    # Derive coordinates from the same shape/offset contract used by storage allocation.
    shape = component_shape_3d(component, grid_shape)
    offsets = _COMPONENT_AXIS_OFFSETS_3D[component]
    return {
        a: (np.arange(n, dtype=np.float64) + offsets[a]) * dx_um
        for a, n in zip("zyx", shape, strict=True)
    }


def component_coordinates_rectilinear(
    component: str, grid, *, plane: str | None = None, polarization: str = "tm"
) -> dict[str, np.ndarray]:
    """Return exact physical Yee coordinates from rectilinear grid edges."""

    def samples(axis: str, offset: float) -> np.ndarray:
        edges = np.asarray(grid.axis_edges(axis), dtype=np.float64)
        return edges if offset == 0.0 else 0.5 * (edges[:-1] + edges[1:])

    if plane is None:
        offsets = component_axis_offsets_3d(component)
        return {a: samples(a, offset) for a, offset in offsets.items()}

    normalized_plane = str(plane).lower()
    canonical = canonical_component_2d(component, normalized_plane, polarization)
    if canonical is None:
        return {}
    offsets = _COMPONENT_AXIS_OFFSETS_3D[canonical]
    col, row, _ = grid_axes_in_physical_frame_2d(normalized_plane)
    return {row: samples("y", offsets["y"]), col: samples("x", offsets["x"])}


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
    axes = grid_axes_in_physical_frame_2d(plane)
    physical = dict(zip(axes, stored, strict=True))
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
    shapes = getattr(fields, "_logical_component_shapes", None)
    if not shapes:
        shapes = getattr(fields, "component_shapes", None)
    if not shapes:
        shapes = {
            name: tuple(getattr(fields, name).shape)
            for name in _FIELD_COMPONENTS
            if hasattr(fields, name)
        }
    rank3 = [tuple(map(int, shape)) for shape in shapes.values() if len(shape) == 3]
    if not rank3:
        fallback = getattr(fields, "grid_shape", np.asarray(fields.permittivity).shape)
        if len(fallback) != 3:
            raise ValueError("A common 3D Yee shape requires rank-3 fields.")
        return int(fallback[0]), int(fallback[1]), int(fallback[2])
    maxima = tuple(max(shape[axis] for shape in rank3) for axis in range(3))
    return maxima[0], maxima[1], maxima[2]


def plane_axes_3d(normal_axis: str) -> tuple[str, str]:
    """Return tangential axes in stored plane-array order."""
    axis = str(normal_axis).lower()
    if axis not in ("x", "y", "z"):
        raise ValueError(f"Unsupported plane normal {normal_axis!r}.")
    first, second = "zyx".replace(axis, "")
    return first, second


def _uniform_axis_centers(lower: float, upper: float, count: int) -> np.ndarray:
    count = max(0, int(count))
    if count == 0:
        return np.zeros((0,), dtype=np.float64)
    lower, upper = float(lower), float(upper)
    if count == 1:
        return np.asarray([0.5 * (lower + upper)], dtype=np.float64)
    step = (upper - lower) / float(count)
    return lower + (np.arange(count, dtype=np.float64) + 0.5) * step


def yee_plane_coordinates_3d(center, size, normal_axis: str, region, grid=None):
    """Return tangential cell-center coordinates for a snapped physical plane."""
    center = tuple(map(float, center))
    size = tuple(map(float, size))
    coordinates = []
    for axis in plane_axes_3d(normal_axis):
        index = "xyz".index(axis)
        interval = region.axis_interval(axis)
        if interval is None:
            raise ValueError(f"Plane is missing its {axis!r} tangential interval.")
        if grid is not None:
            coordinates.append(
                np.asarray(grid.centers(axis))[int(interval.start) : int(interval.stop)]
            )
        else:
            lower = center[index] - 0.5 * size[index]
            upper = center[index] + 0.5 * size[index]
            coordinates.append(
                _uniform_axis_centers(
                    lower, upper, int(interval.stop) - int(interval.start)
                )
            )
    return coordinates[0], coordinates[1]


def linear_interpolation_plan(source, target):
    source = np.asarray(source, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    if source.size == 0:
        raise ValueError("Yee interpolation source coordinates cannot be empty.")
    high = np.searchsorted(source, target, side="right")
    low = np.maximum(0, high - 1)
    high = np.minimum(high, source.size - 1)
    # Endpoints collapse to a single sample, including singleton axes.
    low[target <= source[0]] = high[target <= source[0]] = 0
    low[target >= source[-1]] = high[target >= source[-1]] = source.size - 1
    denominator = source[high] - source[low]
    alpha = np.divide(
        target - source[low],
        denominator,
        out=np.zeros_like(target),
        where=(high != low) & (np.abs(denominator) > 0.0),
    )
    return (
        low.astype(np.int32),
        high.astype(np.int32),
        (1.0 - alpha).astype(np.float32),
        alpha.astype(np.float32),
    )


def _component_coordinates_m(
    component: str, grid_shape: tuple, resolution: float, grid: Any
) -> dict[str, np.ndarray]:
    """Use the same physical sample locations in the plane gather and mode response."""
    if grid is not None:
        return component_coordinates_rectilinear(component, grid)
    samples = component_coordinates_3d_um(component, grid_shape, float(resolution / µm))
    return {axis: values * µm for axis, values in samples.items()}


def normal_plane_wave_transfer(
    component, *, axis, plane_position, wave_number, grid_shape, resolution, grid=None
):
    """Normal gather response to exp(+i k (x - plane)) on a Yee component.

    ``wave_number`` is signed. Modal projection applies this measurement factor
    before normalizing the measured basis to unit discrete Poynting flux.
    Transverse quadrature and temporal leapfrog phases are separate operations.
    """
    samples = _component_coordinates_m(component, grid_shape, resolution, grid)
    coordinates = samples[axis]
    low, high, wlow, whigh = linear_interpolation_plan(coordinates, [plane_position])
    phase = np.exp(1j * wave_number * (coordinates - plane_position))
    return complex((wlow * phase[low] + whigh * phase[high])[0])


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
    sources = _component_coordinates_m(component, grid_shape, resolution, grid)
    lengths = dict(zip("zyx", field_shape, strict=True))
    # A Cartesian product only needs one interpolation per coordinate axis.
    coords0, coords1 = map(np.ravel, coordinates)
    position = np.full(1, plane_position, dtype=coords0.dtype)
    plans = [
        linear_interpolation_plan(sources[axis][: lengths[axis]], target)
        for axis, target in zip(axes, (coords0, coords1, position), strict=True)
    ]
    shape = (coords0.size, coords1.size)
    size = math.prod(shape)
    dtype = np.int64 if math.prod(field_shape) > np.iinfo(np.int32).max else np.int32
    if not size:
        return np.empty((0, 8), dtype), np.empty((0, 8), np.float32)
    strides = {"z": field_shape[1] * field_shape[2], "y": field_shape[2], "x": 1}
    offsets = [
        [index.astype(dtype, copy=False) * strides[axis] for index in plan[:2]]
        for plan, axis in zip(plans, axes, strict=True)
    ]
    weights = [plan[2:] for plan in plans]
    threshold = 4.0 * np.finfo(np.float32).eps
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    # A batch bounds temporary memory independently of the plane area.
    columns_per_batch = min(shape[1], 16384)
    rows_per_batch = 16384 // columns_per_batch

    def batches():
        for row in range(0, shape[0], rows_per_batch):
            for column in range(0, shape[1], columns_per_batch):
                yield (
                    slice(row, row + rows_per_batch),
                    slice(column, column + columns_per_batch),
                )

    # On a regularly aligned axis every sample has the same weights,
    # even when its field indices differ. Normalize and sort one copy,
    # then broadcast the lane order over the full index batch.
    same_rows, same_columns = (
        all(np.all(w == w[0]) for w in pair) for pair in weights[:2]
    )

    def corner_weights(rows, columns):
        if same_rows:
            rows = slice(0, 1)
        if same_columns:
            columns = slice(0, 1)
        return np.stack(
            [
                weights[0][i][rows, None] * weights[1][j][columns] * weights[2][k][0]
                for i, j, k in corners
            ],
            axis=-1,
        )

    # Exact upper bound on surviving lanes includes every Cartesian combination.
    # Nonfinite input takes the full eight-lane path through the same comparisons.
    upper = [[np.max(np.abs(v)) for v in pair] for pair in weights]
    limit = sum(
        not (upper[0][i] * upper[1][j] * upper[2][k] <= threshold)
        for i, j, k in corners
    )
    width = 0
    for rows, columns in batches():
        valid = np.abs(corner_weights(rows, columns)) > threshold
        width = max(width, int(valid.sum(axis=-1).max()))
        if width == limit:
            break
    width = width or 8
    indices = np.empty((*shape, width), dtype)
    combined = np.empty((*shape, width), np.float32)
    for rows, columns in batches():
        values = corner_weights(rows, columns)
        valid = np.abs(values) > threshold
        values[~valid] = 0
        total = values.sum(axis=-1, keepdims=True)
        np.divide(values, total, out=values, where=total != 0)
        block = indices[rows, columns]
        if width != 8:
            block = np.empty((*block.shape[:2], 8), dtype)
        for lane, (i, j, k) in enumerate(corners):
            block[..., lane] = (
                offsets[0][i][rows, None] + offsets[1][j][columns] + offsets[2][k][0]
            )
        if width == 8:
            combined[rows, columns] = values
        else:
            order = np.argsort(~valid, axis=-1, kind="stable")[..., :width]
            combined[rows, columns] = np.take_along_axis(values, order, axis=-1)
            indices[rows, columns] = np.take_along_axis(block, order, axis=-1)
    return indices.reshape(size, width), combined.reshape(size, width)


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
            np.sum(
                np.asarray(fields[name]).reshape(-1)[self.plans[name][0]]
                * self.plans[name][1],
                axis=-1,
            )
            for name in self.plans
        )


def yee_plane_area_weights(*, center, size, normal_axis, region, grid):
    """Physical cell areas clipped to the requested rectilinear aperture."""
    axis0, axis1 = plane_axes_3d(normal_axis)
    interval0 = region.axis_interval(axis0)
    interval1 = region.axis_interval(axis1)

    def clipped_widths(axis, interval):
        edges = np.asarray(grid.axis_edges(axis))
        i = {"x": 0, "y": 1, "z": 2}[axis]
        lower = float(center[i]) - float(size[i]) / 2
        upper = float(center[i]) + float(size[i]) / 2
        widths = np.maximum(
            0.0, np.minimum(edges[1:], upper) - np.maximum(edges[:-1], lower)
        )
        return widths[int(interval.start) : int(interval.stop)]

    widths0 = clipped_widths(axis0, interval0)
    widths1 = clipped_widths(axis1, interval1)
    return (widths0[:, None] * widths1[None, :]).reshape(-1)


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
    plane_position = float(tuple(center)[{"x": 0, "y": 1, "z": 2}[normal_axis]])
    plans = {}
    for component in components:
        shape = component_shapes[component]
        plans[component] = _component_plane_plan_3d(
            component,
            normal_axis=normal_axis,
            plane_position=plane_position,
            coordinates=coordinates,
            resolution=float(resolution),
            grid_shape=grid_shape,
            field_shape=(int(shape[0]), int(shape[1]), int(shape[2])),
            grid=grid,
        )
    if grid is None:
        # These samples are cell centers inside the requested aperture, not
        # endpoint samples. An N/(N-1) endpoint correction overcounts its area.
        axis0, axis1 = plane_axes_3d(normal_axis)
        positions = {"x": 0, "y": 1, "z": 2}
        count = int(coordinates[0].size * coordinates[1].size)
        sample_area = float(size[positions[axis0]] * size[positions[axis1]]) / max(
            count, 1
        )
        integration_weights = np.empty((0,), dtype=np.float64)
    else:
        integration_weights = yee_plane_area_weights(
            center=center, size=size, normal_axis=normal_axis, region=region, grid=grid
        )
        sample_area = float(np.mean(integration_weights))
    return YeePlaneQuadrature(
        normal_axis={"x": 0, "y": 1, "z": 2}[normal_axis],
        sample_area=sample_area,
        integration_weights=integration_weights,
        coordinates=coordinates,
        plans=plans,
    )


def yee_flux(
    samples,
    normal_axis: int,
    *,
    normal_sign=1.0,
    measure: Any = 1.0,
    phasor=False,
    xp=jnp,
):
    """Integrate signed Poynting flux from six colocated Yee field samples."""
    ex, ey, ez, hx, hy, hz = (xp.asarray(value) for value in samples)
    if phasor:
        hx, hy, hz = xp.conjugate(hx), xp.conjugate(hy), xp.conjugate(hz)
    sx = ey * hz - ez * hy
    sy = ez * hx - ex * hz
    sz = ex * hy - ey * hx
    if int(normal_axis) < 0:
        flux = xp.sqrt(xp.abs(sx) ** 2 + xp.abs(sy) ** 2 + xp.abs(sz) ** 2)
    else:
        flux = (sx, sy, sz)[int(normal_axis)] * float(normal_sign)
    total = xp.sum(flux * xp.asarray(measure, dtype=flux.dtype))
    return 0.5 * xp.real(total) if phasor else total


CURL_TERMS = (((2, 1), (1, 0)), ((0, 0), (2, 2)), ((1, 2), (0, 1)))


@dataclass(frozen=True, slots=True)
class YeeDerivative:
    """One signed curl contribution, in the order used by packed CPML memory."""

    target: str
    source: str
    direction: str
    axis: int
    sign: float
    profile: str


def yee_curl_terms(
    phase: Literal["H", "E"], is_3d: bool, polarization_2d: str = "tm"
) -> tuple[YeeDerivative, ...]:
    """Project the positive/negative (source xyz, axis zyx) pairs onto active supports."""
    source = "E" if phase == "H" else "H"
    targets = (
        "xyz"
        if is_3d
        else ("xy" if (phase == "H") == (polarization_2d == "tm") else "z")
    )
    terms = []
    for component in targets:
        target = phase + component
        pair = CURL_TERMS["xyz".index(component)]
        for sign, (index, axis) in zip((1.0, -1.0), pair, strict=True):
            if not is_3d and axis == 0:
                continue
            direction = "zyx"[axis]
            terms.append(
                YeeDerivative(
                    target,
                    source + "xyz"[index],
                    direction,
                    axis if is_3d else axis - 1,
                    sign,
                    f"cpml3d_{target}{direction}" if is_3d else f"{target}_{direction}",
                )
            )
    return tuple(terms)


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
        shape = array.shape if logical_shapes is None else logical_shapes[term.source]
        size = shape[axis]
        logical_size = int(array.shape[axis] if size is None else size)
        if logical_size <= 0 or logical_size > int(array.shape[axis]):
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
            edges = (("front", "back"), ("bottom", "top"), ("left", "right"))
            low_edge, high_edge = edges[axis - array.ndim]
            if low_edge in metallic_edges:
                low = jnp.zeros_like(low)
            if high_edge in metallic_edges:
                high = jnp.zeros_like(high)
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
    metrics = ()
    if grid is not None:
        metrics = tuple(
            _inverse_distances(grid.cell_widths(axis), backward=backward)
            for axis in "zyx"
        )

    def derivative(source: int, axis: int):
        key = f"h{'xyz'[source]}_{'zyx'[axis]}" if backward else source
        values = sources[key]
        if metrics:
            return metric_adjacent_difference(values, axis, metrics[axis])
        if backward:
            return adjacent_difference(values, axis, resolution)
        return _raw_difference(values, axis)

    curls = []
    for positive, negative in CURL_TERMS:
        curl = derivative(*positive) - derivative(*negative)
        curls.append(curl if backward or metrics else curl / resolution)
    return tuple(curls)


def _curl_h(fields: tuple, resolution, grid, *, shapes: tuple, views: Mapping) -> tuple:
    hx, hy, hz = fields
    ex, ey, ez = shapes
    expected = (
        (hz.shape[0], hz.shape[1] + 1, hz.shape[2]) if ex is None else ex,
        (hx.shape[0] + 1, hx.shape[1], hx.shape[2]) if ey is None else ey,
        (hy.shape[0], hy.shape[1], hy.shape[2] + 1) if ez is None else ez,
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
    return [
        np.arange(length, dtype=np.int32)[span]
        for length, span in zip(
            shape, region or (slice(None),) * len(shape), strict=False
        )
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
    shape = (
        component_shape_3d(component, values.shape)
        if stored_shape is None
        else stored_shape
    )
    return _sample_yee_axes(values, component, _yee_indices(shape, region), jnp)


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


def _sample_yee_axes(
    values: Any, component: str, indices: list[np.ndarray], xp: Any
) -> Any:
    """Apply the same axis-ordered gather to a complete raster or a local tile."""
    offsets = component_axis_offsets_3d(component)
    centered = values.ndim == 3 and component.startswith("E")
    for d, index in enumerate(indices):
        end = values.shape[d] - 1
        high = xp.take(values, np.clip(index, 0, end), axis=d)
        # Clip each neighbor independently so a padded upper node samples the last cell twice.
        if centered and offsets["zyx"[d]] == 0:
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
    if len(grid_shape) != 2:
        raise ValueError(f"A 2D grid shape must have two dimensions: {grid_shape!r}")
    canonical = canonical_component_2d(component, plane, polarization)
    if canonical is None:
        return (1, 1)
    offsets = _COMPONENT_AXIS_OFFSETS_3D[canonical]
    ny, nx = map(int, grid_shape)
    return ny + (offsets["y"] == 0), nx + (offsets["x"] == 0)


def component_shapes(
    grid_shape: tuple[int, ...], polarization: str = "tm"
) -> dict[str, tuple[int, ...]]:
    """Return every canonical field support for a material-grid shape."""
    if len(grid_shape) == 3:
        return {c: component_shape_3d(c, grid_shape) for c in _FIELD_COMPONENTS}
    return {
        c: component_shape_2d(c, grid_shape, "xy", polarization)
        for c in _FIELD_COMPONENTS
    }


def normalize_polarization_2d(value: str) -> Literal["tm", "te"]:
    """Normalize a 2D electromagnetic polarization name."""

    polarization = str(value).strip().lower()
    if polarization not in {"tm", "te"}:
        raise ValueError("polarization must be 'tm' or 'te'.")
    return "tm" if polarization == "tm" else "te"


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
    ny, nx = component_shape_2d(component, grid_shape, plane, polarization)
    canonical = canonical_component_2d(component, plane, polarization)
    offsets = _COMPONENT_AXIS_OFFSETS_3D[canonical or "Ez"]
    col, row, _ = grid_axes_in_physical_frame_2d(plane)
    return {
        row: (np.arange(ny, dtype=np.float64) + offsets["y"]) * dx_um,
        col: (np.arange(nx, dtype=np.float64) + offsets["x"]) * dx_um,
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
    shape = component_shape_2d(component, grid_values.shape, plane, polarization)
    if stored_shape is not None and tuple(map(int, stored_shape)) != shape:
        raise ValueError(f"stored_shape={stored_shape!r} does not match {shape!r}")
    # Both half-cell and node offsets floor to the current cell.
    grid_values = _sample_yee_axes(grid_values, canonical, _yee_indices(shape), jnp)
    return grid_values[region] if region else grid_values


class MaterialCoefficients:
    """Read-only attribute view of material arrays on Yee component supports."""

    __slots__ = ("_values",)

    def __init__(self, **values):
        object.__setattr__(self, "_values", MappingProxyType(dict(values)))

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
    axes = "xyz" if fields.permittivity.ndim == 3 else "xy"
    sigma_pml = jnp.zeros_like(base_sigma)
    for axis in axes:
        key = "sigma_" + axis
        if key in fields.pml_data:
            sigma_pml = sigma_pml + fields.pml_data[key]
    material_grid = getattr(fields, "material_grid", None)
    if (
        getattr(material_grid, "metric_kind", "isotropic_uniform")
        != "isotropic_uniform"
    ):
        return base_sigma + sigma_pml
    return jnp.maximum(base_sigma, sigma_pml)


def _material_conductivities(fields):
    # Only the artificial sponge contributes matched magnetic loss. CPML
    # applies its damping through auxiliary fields.
    total_sigma = _total_conductivity(fields)
    magnetic_sigma = (
        total_sigma - fields.conductivity
        if fields.has_pml and not fields.has_cpml
        else jnp.zeros((), dtype=jnp.asarray(total_sigma).dtype)
    )
    return total_sigma, magnetic_sigma


def build_material_coefficients(fields, *, yee_materials=None):
    """Collocate every material array once before runtime execution."""

    # The standalone API accepts pre-sampled 3D permittivity only.
    direct = {}
    if fields.permittivity.ndim == 3:
        for axis in "xyz":
            name = "eps_" + axis
            if (value := (yee_materials or {}).get(name)) is not None:
                direct[name] = jnp.asarray(value)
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
    pol = (
        "tm"
        if volume
        else normalize_polarization_2d(getattr(fields, "polarization_2d", "tm"))
    )
    if regional is None:
        total, magnetic = _material_conductivities(fields)
        sigma = jnp.asarray(magnetic)
        if sigma.ndim or float(sigma) != 0.0:
            sigma = sigma * mu * MU_0 / EPS_0
        elif volume:
            sigma = jnp.zeros((), dtype=sigma.dtype)
    else:
        # Regional preparation is restricted to CPML and lossless magnetic updates.
        total, sigma = fields.conductivity, np.asarray(0, np.float32)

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

    def electric(name: str, grid: Any, component: str) -> Any:
        if name not in direct:
            value = sample(grid, component)
        else:
            value = direct[name]
            if name.startswith("sig_") and fields.has_pml and not fields.has_cpml:
                # Add only the sponge contribution to the supplied conductivity.
                physical = sample(fields.conductivity, component)
                value = value + sample(total, component) - physical
        return value if seam is None else seam(value)

    data = {"total_conductivity": total}
    region = (slice(None),) * eps.ndim
    for axis in "xyz":
        e, h = "E" + axis, "H" + axis
        data["eps_" + axis] = electric("eps_" + axis, eps, e)
        data["sig_" + axis] = electric("sig_" + axis, total, e)
        data["sigma_m_h" + axis] = sample(sigma, h)
        key = _FIELD_MATERIALS[h]
        data[key] = direct[key] if key in direct else sample(mu, h)
        data[_FIELD_MATERIALS[e]] = data["eps_" + axis]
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
