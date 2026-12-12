"""Bounded in-plane polygon optimization on the design pixel grid."""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from shapely import MultiPoint, Polygon, STRtree

from .region import TopologyDesignRegion


def _check_motion(vertices, limits):
    """Exclude crossings throughout the box of allowed vertex positions."""
    if not Polygon(vertices).is_valid or len(np.unique(vertices, axis=0)) != len(
        vertices
    ):
        raise ValueError("Provide a simple polygon without repeated vertices.")
    # The swept edge is contained in the convex hull of its endpoint boxes.
    # A first crossing would put a nonincident vertex on such an edge.
    corners = vertices[:, None, :] + limits[:, None, :] * np.array(
        [[-1, -1], [-1, 1], [1, -1], [1, 1]]
    )
    boxes = [MultiPoint(c).convex_hull for c in corners]
    tree = STRtree(boxes)
    for i, start in enumerate(boxes):
        j = (i + 1) % len(vertices)
        swept = start.union(boxes[j]).convex_hull
        if start.intersects(boxes[j]) or any(
            k not in (i, j) for k in tree.query(swept, predicate="intersects")
        ):
            raise ValueError(
                "Reduce max_displacement to prevent edge collapse or crossing."
            )


def _signed_distance(vertices, points):
    """Nearest boundary in pixel units, positive inside either winding."""
    # Select edges without retaining an (edges, height, width) reverse tape.
    # Only the selected segment needs to be differentiated.
    frozen = jax.lax.stop_gradient(vertices)

    def visit(i, state):
        best, index, inside = state
        a, b = frozen[i - 1], frozen[i]
        edge = b - a
        rel = points - a
        t = jnp.clip(jnp.sum(rel * edge, axis=-1) / jnp.dot(edge, edge), 0, 1)
        d2 = jnp.sum((rel - t[..., None] * edge) ** 2, axis=-1)
        cross = edge[0] * rel[..., 1] - edge[1] * rel[..., 0]
        spans = (a[1] > points[..., 1]) != (b[1] > points[..., 1])
        hit = spans & jnp.where(edge[1] > 0, cross > 0, cross < 0)
        return jnp.minimum(d2, best), jnp.where(d2 < best, i, index), inside ^ hit

    shape = points.shape[:-1]
    initial = (
        jnp.full(shape, jnp.inf, dtype=vertices.dtype),
        jnp.zeros(shape, jnp.int32),
        jnp.zeros(shape, bool),
    )
    _, index, inside = jax.lax.fori_loop(0, len(vertices), visit, initial)
    a, b = vertices[index - 1], vertices[index]
    edge, rel = b - a, points - a
    length2 = jnp.sum(edge**2, axis=-1)
    t = jnp.sum(rel * edge, axis=-1) / length2
    # Use the oriented line distance for interior projections. This keeps
    # the normal derivative when a vertex moves an edge through a pixel center.
    x, y = vertices.T
    winding = jnp.sign(jnp.sum(x * jnp.roll(y, -1) - y * jnp.roll(x, -1)))
    line = (
        winding
        * (edge[..., 0] * rel[..., 1] - edge[..., 1] * rel[..., 0])
        / jnp.sqrt(length2)
    )
    delta = points - jnp.where((t < 0)[..., None], a, b)
    endpoint = jnp.sqrt(jnp.sum(delta**2, axis=-1) + 1e-20)
    return jnp.where((t >= 0) & (t <= 1), line, jnp.where(inside, endpoint, -endpoint))


@dataclass(frozen=True, kw_only=True)
class PolygonDesignRegion(TopologyDesignRegion):
    """Optimize one simple polygon extruded through a planar design region.

    Supply unclosed xy vertices relative to the region center, in metres.
    max_displacement is a symmetric per-coordinate bound in metres, broadcast
    to (N, 2). Zero pins a coordinate. Normalized parameters start at 0.5
    by default. A cubic transition of full width smoothing (default two
    pixels) smooths the boundary before masks, transforms and etch bias.
    """

    vertices: Any
    max_displacement: Any
    smoothing: float | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.parameterization != "planar" or self.penalty_input != "density":
            raise ValueError(
                "Polygon regions require planar parameters and density penalties."
            )
        vertices = np.array(self.vertices, dtype=float, copy=True)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 2
            or len(vertices) < 3
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("vertices must contain at least three finite xy pairs.")
        limits = np.broadcast_to(
            np.asarray(self.max_displacement, dtype=float), vertices.shape
        ).copy()
        if not np.isfinite(limits).all() or np.any(limits < 0):
            raise ValueError("max_displacement must be finite and nonnegative.")
        if np.any(
            np.abs(vertices) + limits
            > np.asarray(self.size[:2]) / 2 + self.pixel_size * 1e-9
        ):
            raise ValueError("Vertex motion must stay inside the design region.")
        smoothing = 2 * self.pixel_size if self.smoothing is None else self.smoothing
        if not np.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("smoothing must be finite and positive.")
        _check_motion(vertices, limits)
        for key, value in (("vertices", vertices), ("max_displacement", limits)):
            value.setflags(write=False)
            object.__setattr__(self, key, value)

    @property
    def params_shape(self):
        return len(self.vertices), 2

    def vertices_at(self, params):
        """Return the displaced xy vertices relative to the center in metres."""
        values = jnp.asarray(params, dtype=jnp.result_type(self.vertices, jnp.float32))
        if values.shape != self.params_shape:
            raise ValueError("Expected one normalized xy pair per vertex.")
        if not isinstance(values, Tracer):
            self.check_params(values)
        return jnp.asarray(self.vertices) + (2 * values - 1) * self.max_displacement

    def _parameter_density(self, params):
        vertices = self.vertices_at(params) / self.pixel_size
        ny, nx = self.density_shape
        xy = jnp.meshgrid(
            jnp.arange(nx, dtype=vertices.dtype) - (nx - 1) / 2,
            jnp.arange(ny, dtype=vertices.dtype) - (ny - 1) / 2,
        )
        distance = _signed_distance(vertices, jnp.stack(xy, axis=-1))
        width = 2.0 if self.smoothing is None else self.smoothing / self.pixel_size
        t = jnp.clip(0.5 + distance / width, 0, 1)
        return t * t * (3 - 2 * t)
