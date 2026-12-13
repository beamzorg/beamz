from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from beamz.design.materials import MaterialProtocol

DEFAULT_COLOR = "#6699cc"


def _position(value, z=None):
    values = tuple(value)
    if len(values) == 2:
        values = (*values, 0.0)
    if len(values) != 3:
        raise ValueError("Position must be (x,y) or (x,y,z)")
    if z is not None:
        values = (values[0], values[1], z)
    result = tuple(float(v) for v in values)
    if not all(np.isfinite(result)):
        raise ValueError(f"Position must be finite, got {value!r}")
    return result


def _vertices(values, z=0.0, *, ccw=True):
    result = []
    for vertex in values or ():
        if len(vertex) == 2:
            result.append((float(vertex[0]), float(vertex[1]), float(z)))
        elif len(vertex) == 3:
            result.append(tuple(float(v) for v in vertex))
        else:
            raise ValueError(f"Vertex must have 2 or 3 coordinates, got {len(vertex)}")
    if ccw and len(result) >= 3:
        area = sum(
            result[i][0] * result[(i + 1) % len(result)][1]
            - result[(i + 1) % len(result)][0] * result[i][1]
            for i in range(len(result))
        )
        if area < 0:
            result.reverse()
    return tuple(result)


def _path_center(path):
    return tuple(sum(vertex[i] for vertex in path) / len(path) for i in range(3))


def _positive(name, value, *, allow_zero=False):
    value = float(value)
    valid = np.isfinite(value) and (value >= 0.0 if allow_zero else value > 0.0)
    if not valid:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}, got {value}")
    return value


def _normalize_common(structure):
    """Normalize fields shared by public immutable structure specs."""
    field_names = structure.__dataclass_fields__
    if (
        "material" in field_names
        and structure.material is not None
        and not isinstance(structure.material, MaterialProtocol)
    ):
        raise TypeError(
            f"{type(structure).__name__}.material must satisfy MaterialProtocol."
        )
    if "color" in field_names:
        object.__setattr__(
            structure,
            "color",
            DEFAULT_COLOR if structure.color is None else str(structure.color),
        )
    if "facecolor" in field_names and structure.facecolor is not None:
        object.__setattr__(structure, "facecolor", str(structure.facecolor))
    for name in ("optimize", "sidewall_angle", "width_to_z"):
        if name in field_names:
            value = (
                bool(getattr(structure, name))
                if name == "optimize"
                else float(getattr(structure, name) or 0.0)
            )
            object.__setattr__(structure, name, value)


class Structure:
    """Shared functional operations for immutable geometry specifications."""

    __slots__ = ()

    def updated_copy(self, **changes):
        try:
            return replace(self, **changes)  # type: ignore[arg-type]
        except TypeError as exc:
            fields = getattr(self, "__dataclass_fields__", {})
            unknown = sorted(set(changes) - fields.keys())
            if unknown:
                raise TypeError(
                    f"Unexpected update fields: {', '.join(unknown)}"
                ) from None
            raise exc

    def with_material(self, material):
        return self.updated_copy(material=material)

    def copy(self):
        return self

    def _mesh_feature_sizes(self):
        """Return optional axis-specific physical sizes for automatic meshing."""
        return None


class PlanarStructure(Structure):
    """Geometry operations shared by polygon-backed structures."""

    __slots__ = ()
    vertices: tuple[tuple[float, float, float], ...]
    interiors: tuple[tuple[tuple[float, float, float], ...], ...]
    depth: float
    z: float
    sidewall_angle: float
    width_to_z: float
    material: Any
    color: str
    optimize: bool
    position: tuple[float, float, float]

    def _normalize_profile(self, *dimensions: str) -> None:
        position = _position(self.position, self.z)
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "z", position[2])
        for name in dimensions:
            object.__setattr__(self, name, _positive(name, getattr(self, name)))
        object.__setattr__(
            self, "depth", _positive("depth", self.depth, allow_zero=True)
        )
        _normalize_common(self)

    def _transform(self, transform, *, depth: float) -> Polygon:
        return Polygon(
            vertices=transform(self.vertices),
            interiors=tuple(transform(p) if p else () for p in self.interiors),
            material=self.material,
            color=self.color,
            optimize=self.optimize,
            depth=depth,
            z=self.z,
            sidewall_angle=self.sidewall_angle,
            width_to_z=self.width_to_z,
        )

    def shift(self, x, y, z=0):
        dx, dy, dz = float(x), float(y), float(z)
        if hasattr(self, "position") and not isinstance(self, Polygon):
            px, py, pz = self.position
            return self.updated_copy(position=(px + dx, py + dy, pz + dz), z=pz + dz)
        return self.updated_copy(
            vertices=tuple((vx + dx, vy + dy, vz + dz) for vx, vy, vz in self.vertices),
            interiors=tuple(
                tuple((vx + dx, vy + dy, vz + dz) for vx, vy, vz in path)
                for path in self.interiors
            ),
            z=self.z + dz,
        )

    def scale(self, s_x, s_y=None, s_z=None):
        s_x = float(s_x)
        s_y = s_x if s_y is None else float(s_y)
        s_z = (1.0 if s_y != s_x else s_x) if s_z is None else float(s_z)
        if not self.vertices:
            return self
        center = np.asarray(_path_center(self.vertices))
        factors = (s_x, s_y, s_z)

        def scaled(path: tuple) -> list:
            return (center + (np.asarray(path) - center) * factors).tolist()

        return self._transform(scaled, depth=self.depth * s_z)

    def rotate(self, angle, axis="z", point=None):
        if not self.vertices:
            return self
        cx, cy, cz = _path_center(self.vertices) if point is None else _position(point)
        radians = np.radians(float(angle))
        c, s = np.cos(radians), np.sin(radians)

        def rotated(path: tuple) -> tuple:
            x, y, z = np.asarray(path).T
            dx, dy, dz = x - cx, y - cy, z - cz
            if axis == "z":
                x, y = cx + dx * c - dy * s, cy + dx * s + dy * c
            elif axis == "x":
                y, z = cy + dy * c - dz * s, cz + dy * s + dz * c
            elif axis == "y":
                x, z = cx + dx * c + dz * s, cz - dx * s + dz * c
            else:
                raise ValueError(
                    f"Invalid rotation axis {axis!r}; expected 'x', 'y', or 'z'."
                )
            return tuple(zip(x, y, z, strict=True))

        return self._transform(rotated, depth=self.depth)


@dataclass(frozen=True, eq=False, slots=True)
class Polygon(PlanarStructure):
    vertices: Any = ()
    material: Any = None
    color: str = field(default=DEFAULT_COLOR, metadata={"beamz_cache": False})
    optimize: bool = False
    interiors: Any = ()
    depth: float = 0.0
    z: float = 0.0
    sidewall_angle: float = 0.0
    width_to_z: float = 0.0

    def __post_init__(self):
        z = float(0.0 if self.z is None else self.z)
        object.__setattr__(self, "z", z)
        object.__setattr__(
            self,
            "depth",
            _positive(
                "depth", 0.0 if self.depth is None else self.depth, allow_zero=True
            ),
        )
        object.__setattr__(self, "vertices", _vertices(self.vertices, z))
        object.__setattr__(
            self,
            "interiors",
            tuple(_vertices(path, z, ccw=False) for path in (self.interiors or ())),
        )
        _normalize_common(self)


@dataclass(frozen=True, eq=False, slots=True)
class Rectangle(PlanarStructure):
    position: Any = (0.0, 0.0, 0.0)
    width: float = 1.0
    height: float = 1.0
    depth: float = 1.0
    material: Any = None
    color: str = field(default=DEFAULT_COLOR, metadata={"beamz_cache": False})
    is_pml: bool = False
    optimize: bool = False
    z: float | None = None
    sidewall_angle: float = 0.0
    width_to_z: float = 0.0
    vertices: tuple = field(init=False)
    interiors: tuple = field(init=False, default=())

    def __post_init__(self):
        self._normalize_profile("width", "height")
        x, y, z = self.position
        right, top = x + self.width, y + self.height
        object.__setattr__(self, "is_pml", bool(self.is_pml))
        vertices = ((x, y, z), (right, y, z), (right, top, z), (x, top, z))
        object.__setattr__(self, "vertices", vertices)

    def scale(self, s_x, s_y=None, s_z=None):
        s_y = s_x if s_y is None else s_y
        s_z = (1.0 if s_y != s_x else s_x) if s_z is None else s_z
        return self.updated_copy(
            width=self.width * float(s_x),
            height=self.height * float(s_y),
            depth=self.depth * float(s_z),
        )

    def _mesh_feature_sizes(self):
        return self.width, self.height, self.depth or None


def _arc(position: tuple, radius: float, theta: np.ndarray) -> tuple:
    x, y, z = position
    return tuple((x + radius * np.cos(t), y + radius * np.sin(t), z) for t in theta)


def _circle_angles(points: int) -> np.ndarray:
    if points < 3:
        raise ValueError(f"points must be at least 3, got {points}")
    return np.linspace(0.0, 2.0 * np.pi, points, endpoint=False)


@dataclass(frozen=True, eq=False, slots=True)
class Circle(PlanarStructure):
    position: Any = (0.0, 0.0)
    radius: float = 1.0
    points: int = 32
    material: Any = None
    color: str = field(default=DEFAULT_COLOR, metadata={"beamz_cache": False})
    optimize: bool = False
    depth: float = 0.0
    z: float = 0.0
    sidewall_angle: float = 0.0
    width_to_z: float = 0.0
    vertices: tuple = field(init=False)
    interiors: tuple = field(init=False, default=())

    def __post_init__(self):
        self._normalize_profile("radius")
        object.__setattr__(self, "points", int(self.points))
        vertices = _arc(self.position, self.radius, _circle_angles(self.points))
        object.__setattr__(self, "vertices", vertices)

    def scale(self, s_x, s_y=None, s_z=None):
        if s_y is not None and not np.isclose(float(s_x), float(s_y)):
            return PlanarStructure.scale(self, s_x, s_y, s_z)
        return self.updated_copy(radius=self.radius * float(s_x))

    def _mesh_feature_sizes(self):
        diameter = 2.0 * self.radius
        return diameter, diameter, self.depth or None


class _AnnularStructure(PlanarStructure):
    """Shared operations for shapes described by inner and outer radii."""

    __slots__ = ()
    inner_radius: float
    outer_radius: float
    points: int

    def _normalize_annulus(self) -> None:
        self._normalize_profile("inner_radius", "outer_radius")
        if self.outer_radius <= self.inner_radius:
            raise ValueError(
                f"outer_radius ({self.outer_radius}) must be greater than inner_radius ({self.inner_radius})"
            )
        object.__setattr__(self, "points", int(self.points))

    def scale(self, s_x, s_y=None, s_z=None):
        if s_y is not None and not np.isclose(float(s_x), float(s_y)):
            return PlanarStructure.scale(self, s_x, s_y, s_z)
        return self.updated_copy(
            inner_radius=self.inner_radius * float(s_x),
            outer_radius=self.outer_radius * float(s_x),
        )

    def _mesh_feature_sizes(self):
        wall = self.outer_radius - self.inner_radius
        return wall, wall, self.depth or None


@dataclass(frozen=True, eq=False, slots=True)
class Ring(_AnnularStructure):
    position: Any = (0.0, 0.0)
    inner_radius: float = 1.0
    outer_radius: float = 2.0
    material: Any = None
    color: str = field(default=DEFAULT_COLOR, metadata={"beamz_cache": False})
    optimize: bool = False
    points: int = 256
    depth: float = 0.0
    z: float | None = None
    sidewall_angle: float = 0.0
    width_to_z: float = 0.0
    vertices: tuple = field(init=False)
    interiors: tuple = field(init=False)

    def __post_init__(self):
        self._normalize_annulus()
        theta = _circle_angles(self.points)
        object.__setattr__(
            self, "vertices", _arc(self.position, self.outer_radius, theta)
        )
        hole = _arc(self.position, self.inner_radius, theta[::-1])
        object.__setattr__(self, "interiors", (hole,))


@dataclass(frozen=True, eq=False, slots=True)
class CircularBend(_AnnularStructure):
    position: Any = (0.0, 0.0)
    inner_radius: float = 1.0
    outer_radius: float = 2.0
    angle: float = 90.0
    rotation: float = 0.0
    material: Any = None
    facecolor: str | None = None
    optimize: bool = False
    points: int = 64
    depth: float = 0.0
    z: float = 0.0
    sidewall_angle: float = 0.0
    width_to_z: float = 0.0
    vertices: tuple = field(init=False)
    interiors: tuple = field(init=False, default=())

    def __post_init__(self):
        self._normalize_annulus()
        if self.points < 2:
            raise ValueError(f"points must be at least 2, got {self.points}")
        theta = np.linspace(
            0.0, np.radians(float(self.angle)), self.points
        ) + np.radians(float(self.rotation))
        outer = _arc(self.position, self.outer_radius, theta)
        inner = _arc(self.position, self.inner_radius, theta[::-1])
        object.__setattr__(self, "vertices", outer + inner)

    @property
    def color(self):
        return DEFAULT_COLOR if self.facecolor is None else str(self.facecolor)

    def updated_copy(self, **changes):
        if "color" in changes:
            changes["facecolor"] = changes.pop("color")
        return Structure.updated_copy(self, **changes)

    def rotate(self, angle, axis="z", point=None):
        if axis == "z" and (
            point is None or tuple(_position(point)) == tuple(self.position)
        ):
            return self.updated_copy(rotation=(self.rotation + float(angle)) % 360.0)
        return PlanarStructure.rotate(self, angle, axis, point)


@dataclass(frozen=True, eq=False, slots=True)
class Taper(PlanarStructure):
    position: Any = (0.0, 0.0)
    input_width: float = 1.0
    output_width: float = 0.5
    length: float = 1.0
    material: Any = None
    color: str = field(default=DEFAULT_COLOR, metadata={"beamz_cache": False})
    optimize: bool = False
    depth: float = 0.0
    z: float = 0.0
    sidewall_angle: float = 0.0
    width_to_z: float = 0.0
    vertices: tuple = field(init=False)
    interiors: tuple = field(init=False, default=())

    def __post_init__(self):
        self._normalize_profile("input_width", "output_width", "length")
        x, y, z = self.position
        end = x + self.length
        a, b = self.input_width / 2, self.output_width / 2
        vertices = ((x, y - a, z), (end, y - b, z), (end, y + b, z), (x, y + a, z))
        object.__setattr__(self, "vertices", vertices)

    def _mesh_feature_sizes(self):
        return (
            self.length,
            min(self.input_width, self.output_width),
            self.depth or None,
        )


@dataclass(frozen=True, eq=False, slots=True)
class Box(Structure):
    center: Any = (0.0, 0.0, 0.0)
    size: Any = (1.0, 1.0, 1.0)
    material: Any = None

    def __post_init__(self):
        center = _position(self.center)
        size = tuple(self.size)
        if len(size) == 2:
            size = (*size, 0.0)
        if len(size) != 3:
            raise ValueError("Box center and size must be 2D or 3D coordinate tuples.")
        size = tuple(float(value) for value in size)
        if any(np.isnan(value) or value < 0.0 for value in size):
            raise ValueError(f"Box sizes must be non-negative, got {size!r}.")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "size", size)
        _normalize_common(self)

    @property
    def lower(self):
        return tuple(c - 0.5 * s for c, s in zip(self.center, self.size, strict=True))

    @property
    def upper(self):
        return tuple(c + 0.5 * s for c, s in zip(self.center, self.size, strict=True))

    position = property(lambda self: self.lower)
    width = property(lambda self: self.size[0])
    height = property(lambda self: self.size[1])
    depth = property(lambda self: self.size[2])
    is_3d = property(lambda self: bool(self.size[2] != 0.0))

    def shifted(self, offset):
        return self.updated_copy(
            center=tuple(c + d for c, d in zip(self.center, offset, strict=True))
        )

    def shift(self, x, y, z=0):
        return self.shifted((float(x), float(y), float(z)))

    def to_rectangle(self, offset=(0.0, 0.0, 0.0), material=None):
        shifted = self.shifted(offset)
        if not all(np.isfinite(value) for value in (*shifted.lower, *shifted.size)):
            raise ValueError(
                "Infinite Box sizes must be clipped by Simulation(domain=...) before rasterization."
            )
        return Rectangle(
            position=shifted.lower,
            width=max(shifted.width, np.finfo(float).eps),
            height=max(shifted.height, np.finfo(float).eps),
            depth=max(shifted.depth, 0.0),
            material=self.material if material is None else material,
        )

    def _mesh_feature_sizes(self):
        return tuple(value if value > 0.0 else None for value in self.size)


@dataclass(frozen=True, eq=False, slots=True)
class Sphere(Structure):
    position: Any = (0.0, 0.0, 0.0)
    radius: float = 1.0
    material: Any = None
    color: str = field(default=DEFAULT_COLOR, metadata={"beamz_cache": False})
    optimize: bool = False
    sidewall_angle: float = 0.0
    width_to_z: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "position", _position(self.position))
        object.__setattr__(self, "radius", _positive("radius", self.radius))
        _normalize_common(self)

    center = property(lambda self: self.position)
    vertices = property(lambda self: ())
    interiors = property(lambda self: ())
    depth = property(lambda self: 2.0 * self.radius)
    z = property(lambda self: self.position[2] - self.radius)

    def shift(self, x, y, z=0):
        px, py, pz = self.position
        return self.updated_copy(position=(px + float(x), py + float(y), pz + float(z)))

    def scale(self, s_x, s_y=None, s_z=None):
        if any(
            value is not None and not np.isclose(float(s_x), float(value))
            for value in (s_y, s_z)
        ):
            raise ValueError("Sphere scaling must be uniform.")
        return self.updated_copy(radius=self.radius * float(s_x))

    def _mesh_feature_sizes(self):
        diameter = 2.0 * self.radius
        return diameter, diameter, diameter
