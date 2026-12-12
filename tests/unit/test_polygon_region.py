"""Polygon motion bounds, analytical geometry and derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from shapely import Point, Polygon

from beamz.optimization import PolygonDesignRegion

nm = 1e-9


def _region(**kwargs):
    options = dict(
        size=(600 * nm, 500 * nm, np.inf),
        center=(0, 0, 0),
        pixel_size=25 * nm,
        eps_bounds=(1, 4),
        vertices=nm
        * np.array([[-211, -135], [181, -144], [172, 145], [14, 43], [-179, 169]]),
        max_displacement=21 * nm,
    )
    return PolygonDesignRegion(**(options | kwargs))


@pytest.mark.parametrize("reverse", [False, True])
def test_concave_shape_matches_signed_distance(reverse):
    base = _region()
    region = base.updated_copy(vertices=base.vertices[::-1]) if reverse else base
    params = (
        np.random.default_rng(32)
        .uniform(0.15, 0.85, region.params_shape)
        .astype(np.float32)
    )
    vertices = region.vertices + (2 * params - 1) * region.max_displacement
    polygon = Polygon(vertices / nm)
    actual = region.material_density(params)
    expected = np.empty(region.density_shape)
    for y, x in np.ndindex(expected.shape):
        point = Point((x - 11.5) * 25, (y - 9.5) * 25)
        d = point.distance(polygon.boundary) * (1 if polygon.contains(point) else -1)
        t = np.clip(0.5 + d / 50, 0, 1)
        expected[y, x] = t * t * (3 - 2 * t)
    np.testing.assert_allclose(actual, expected, atol=2e-6)
    assert not np.shares_memory(region.vertices, params)
    assert not region.vertices.flags.writeable


def test_vertex_gradient_matches_differences_and_stays_finite_on_edges():
    region = _region()
    params = region.initial_parameters
    weights = jnp.asarray(
        np.random.default_rng(10).normal(size=region.density_shape), dtype=jnp.float32
    )

    def score(x):
        return jnp.sum(weights * region.material_density(x))

    grad = jax.jit(jax.grad(score))(params)
    h = 0.002
    directions = np.eye(params.size, dtype=np.float32).reshape((-1, *params.shape))
    diff = jax.vmap(
        lambda d: (score(params + h * d) - score(params - h * d)) / (2 * h)
    )(directions)
    np.testing.assert_allclose(grad, diff.reshape(params.shape), rtol=0.004, atol=0.001)
    aligned = _region(
        vertices=nm
        * np.array(
            [[-212.5, -112.5], [212.5, -112.5], [212.5, 112.5], [-212.5, 112.5]]
        ),
        max_displacement=(0, 25 * nm),
    )
    derivative = jax.grad(lambda x: aligned.material_density(x).sum())(
        aligned.initial_parameters
    )
    np.testing.assert_array_equal(derivative[:, 0], 0)
    assert np.isfinite(derivative).all() and np.min(np.abs(derivative[:, 1])) > 1


@pytest.mark.parametrize(
    "changes",
    [
        dict(vertices=[[0, 0], [1, 1]]),
        dict(vertices=np.array([[0, 0], [100, 100], [0, 100], [100, 0]]) * nm),
        dict(max_displacement=-nm),
        dict(max_displacement=200 * nm),
        dict(smoothing=0.0),
        dict(penalty_input="parameters"),
        dict(vertices=nm * np.array([[0, 0], [30, 0], [0, 100]])),
        dict(vertices=nm * np.array([[-110, 0], [110, 0], [0, 40]])),
    ],
)
def test_invalid_polygon_or_motion_box(changes):
    with pytest.raises(ValueError):
        _region(**changes)


def test_masks_use_density_shape_and_pinned_vertices_stay_fixed():
    region = _region()
    fixed = np.zeros(region.density_shape, bool)
    fixed[:2] = True
    limits = region.max_displacement.copy()
    limits[0] = 0
    region = region.updated_copy(max_displacement=limits, fixed_solid=fixed)
    params = np.ones(region.params_shape, dtype=np.float32)
    np.testing.assert_allclose(region.vertices_at(params)[0], region.vertices[0])
    np.testing.assert_array_equal(
        region.material_density(params, etch_bias=-20 * nm)[fixed], 1
    )
    with pytest.raises(ValueError, match="xy pair"):
        region.vertices_at(np.zeros(region.density_shape))
