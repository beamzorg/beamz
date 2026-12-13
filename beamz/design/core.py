from dataclasses import dataclass, field
from itertools import chain
from typing import Any, cast

import numpy as np
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import unary_union

from beamz._cache_tokens import cache_token
from beamz.const import µm
from beamz.design.materials import Material, MaterialProtocol
from beamz.design.structures import (
    Polygon,
    Ring,
)

_DEFAULT_DOMAIN_SIZE = object()


def _material_key(material):
    """Return a hashable key for a material based on its physical properties."""
    if hasattr(material, "cache_spec"):
        return material.cache_spec()
    return (
        getattr(material, "permittivity", None),
        getattr(material, "permeability", None),
        getattr(material, "conductivity", None),
    )


def _merge_group_key(structure):
    """Return a hashable key for planar-union compatibility.

    Structures can only be merged safely when both their material properties and
    their z/depth placement match; the shapely union ignores z entirely.
    """
    return (
        _material_key(getattr(structure, "material", None)),
        getattr(structure, "z", None),
        getattr(structure, "depth", None),
        getattr(structure, "sidewall_angle", None),
        getattr(structure, "width_to_z", None),
    )


def _unify_polygons(structures: tuple) -> tuple:
    """Replace each compatible group at its first position in painter's order."""
    groups = {}
    for index, shape in enumerate(structures):
        # Rings retain their parametric inner and outer radii.
        if isinstance(shape, Ring) or not getattr(shape, "material", None):
            continue
        if not getattr(shape, "vertices", None):
            continue
        holes = [path for path in (getattr(shape, "interiors", ()) or ()) if path]
        polygon = ShapelyPolygon(shape.vertices, holes)
        if polygon.is_valid:
            groups.setdefault(_merge_group_key(shape), {})[index] = polygon

    result = [[shape] for shape in structures]
    for group in groups.values():
        if len(group) < 2:
            continue
        merged = unary_union(list(group.values()))
        if merged.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        parts = cast(
            tuple[ShapelyPolygon, ...], tuple(getattr(merged, "geoms", (merged,)))
        )
        if any(len(part.exterior.coords) < 4 for part in parts):
            continue
        first = next(iter(group))
        source = structures[first]
        for index in group:
            result[index] = []
        result[first] = [
            Polygon(
                vertices=part.exterior.coords[:-1],
                interiors=[ring.coords[:-1] for ring in part.interiors],
                material=source.material,
                depth=getattr(source, "depth", 0.0),
                z=getattr(source, "z", 0.0),
                sidewall_angle=getattr(source, "sidewall_angle", 0.0),
                width_to_z=getattr(source, "width_to_z", 0.0),
            )
            for part in parts
        ]
    return tuple(chain.from_iterable(result))


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Design:
    """Immutable geometry specification with a functional convenience facade.

    ``background`` is the sole background material. ``structures`` contains only
    user geometry, in painter's order. Python's augmented assignment still gives
    a friendly workflow because ``design += structure`` rebinds ``design`` to the
    new value returned by :meth:`with_structure`.

    Parameters
    ----------
    width : float, default=4 um
        Domain extent along x in metres; must be finite and positive.
    height : float, default=4 um
        Domain extent along y in metres; must be finite and positive.
    depth : float, default=0
        Domain extent along z in metres. Zero selects a 2D design.
    material : Material, optional
        Backward-compatible name for the background material.
    background : Material, optional
        Material filling cells not covered by a structure. Do not pass together
        with a different ``material`` value.
    structures : iterable, optional
        Geometry primitives in painter's order; later structures overwrite
        earlier structures during rasterization.

    Raises
    ------
    ValueError
        If an extent is invalid or both background aliases disagree.
    TypeError
        If ``structures`` contains unsupported mutable geometry.

    Notes
    -----
    Public geometry coordinates use ``(x, y, z)`` order and SI units. A design
    is immutable: methods such as ``with_structure`` return a new value.

    Examples
    --------
    >>> import beamz as bz
    >>> design = bz.Design(
    ...     width=6 * bz.um,
    ...     height=3 * bz.um,
    ...     background=bz.Material(permittivity=1.44**2),
    ... )
    >>> design += bz.Rectangle(
    ...     position=(1 * bz.um, 1.25 * bz.um),
    ...     width=4 * bz.um,
    ...     height=0.5 * bz.um,
    ...     material=bz.Material(permittivity=3.48**2),
    ... )
    """

    width: float
    height: float
    depth: float
    background: Any
    structures: tuple[Any, ...]
    _centered_coordinates: bool = field(
        default=False, repr=False, compare=False, metadata={"beamz_cache": False}
    )

    def __init__(
        self,
        width: float | object = _DEFAULT_DOMAIN_SIZE,
        height: float | object = _DEFAULT_DOMAIN_SIZE,
        depth: float | object = _DEFAULT_DOMAIN_SIZE,
        material: Any = None,
        background: Any = None,
        structures=(),
    ):
        """Create a design domain with specified dimensions and background material."""
        default = _DEFAULT_DOMAIN_SIZE
        centered = background is not None and width is height is depth is default
        if background is not None:
            if material is not None and background is not material:
                raise ValueError("Pass only one of background=... or material=....")
            material = background
        if material is None:
            material = Material()
        if not isinstance(material, MaterialProtocol):
            raise TypeError("Design background must satisfy MaterialProtocol.")

        width = 4 * µm if width is default else float(cast(float, width))
        height = 4 * µm if height is default else float(cast(float, height))
        depth = 0.0 if depth is default else float(cast(float, depth))
        if not np.isfinite(width) or width <= 0:
            raise ValueError("Design width must be finite and positive.")
        if not np.isfinite(height) or height <= 0:
            raise ValueError("Design height must be finite and positive.")
        if not np.isfinite(depth) or depth < 0:
            raise ValueError("Design depth must be finite and non-negative.")

        normalized_structures = tuple(structures)
        for structure in normalized_structures:
            self._validate_structure(structure)

        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "background", material)
        object.__setattr__(self, "structures", normalized_structures)
        object.__setattr__(self, "_centered_coordinates", centered)

    @staticmethod
    def _validate_structure(structure):
        from beamz.design.structures import Structure

        if not isinstance(structure, Structure):
            raise TypeError(
                "Design only accepts immutable geometry specs; pass sources and "
                "monitors to Simulation instead."
            )

    @property
    def is_3d(self):
        """Return whether the design has a positive z extent."""
        return self.depth > 0

    def __str__(self):
        return f"Design with {len(self.structures)} structures ({'3D' if self.is_3d else '2D'})"

    def canonical_spec(self):
        """Return the immutable values defining physical cache identity."""
        return self.width, self.height, self.depth, self.background, self.structures

    def __eq__(self, other):
        if not isinstance(other, Design):
            return NotImplemented
        return cache_token(self.canonical_spec()) == cache_token(other.canonical_spec())

    def __hash__(self):
        return hash(cache_token(self.canonical_spec()))

    def __iadd__(self, structure):
        return self.with_structure(structure)

    def with_structure(self, structure):
        """Return a design with one geometry appended in painter's order.

        Parameters
        ----------
        structure : Polygon or Box
            Immutable geometry to place above existing structures.
        """
        self._validate_structure(structure)
        return self.updated_copy(structures=(*self.structures, structure))

    def updated_copy(self, **changes):
        """Return a new design with the requested fields replaced.

        Parameters
        ----------
        **changes
            Any of ``width``, ``height``, ``depth``, ``background``, or
            ``structures`` and their replacement values.
        """
        dimensions = ("width", "height", "depth")
        values = {
            k: getattr(self, k) for k in (*dimensions, "background", "structures")
        }
        unknown = changes.keys() - values.keys()
        if unknown:
            raise TypeError(f"Unknown Design field(s): {', '.join(sorted(unknown))}.")
        result = type(self)(**(values | changes))
        if changes.keys().isdisjoint(dimensions):
            object.__setattr__(
                result, "_centered_coordinates", self._centered_coordinates
            )
        return result

    def unified_polygons(self):
        """Return a design with compatible overlapping polygons merged."""
        return self.updated_copy(structures=_unify_polygons(self.structures))

    def rasterize(
        self,
        resolution,
        grid_type: str = "auto",
        force_recompute: bool = False,
        progress: bool = False,
        **kwargs,
    ):
        """Rasterize this design on a scalar spacing or realized grid."""
        from beamz.design.raster.integration import _rasterize_design

        return _rasterize_design(
            self,
            resolution,
            grid_type=grid_type,
            force_recompute=force_recompute,
            progress=progress,
            **kwargs,
        )

    def discretize(self, resolution, **kwargs):
        """Return design-owned material grids at the requested resolution.

        Parameters
        ----------
        resolution : float
            In-plane cell spacing in metres.
        **kwargs
            Additional options forwarded to :func:`build_material_grid`.
        """
        from beamz.design.discretization import build_material_grid

        return build_material_grid(self, resolution, **kwargs)

    def plot(self, **kwargs):
        """Plot the design layout using the matplotlib backend.

        Parameters
        ----------
        **kwargs
            Plotting options forwarded to the design plotting backend. ``show``
            defaults to false.
        """
        from beamz.analysis.plotting import plot_design

        kwargs.setdefault("show", False)
        return plot_design(self, **kwargs)

    def show(self, **kwargs):
        """Display the design layout using the matplotlib backend.

        Parameters
        ----------
        **kwargs
            Plotting options forwarded to :meth:`plot`. ``show`` defaults to
            true.
        """
        kwargs.setdefault("show", True)
        return self.plot(**kwargs)

    def copy(self):
        """Return this immutable specification."""
        return self

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        del memo
        return self
