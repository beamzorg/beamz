"""Region transforms/penalties are differentiable, SI-based, and reproducible."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from beamz.optimization import (
    CustomInitializationSpec,
    ErosionDilationPenalty,
    EtchRobustness,
    FilterProject,
    MinimumFeaturePenalty,
    RandomInitializationSpec,
    TopologyDesignRegion,
)


def test_filter_and_penalty_gradient_and_constant_limits():
    values = np.random.default_rng(5).uniform(0.2, 0.8, (11, 12)).astype(np.float32)
    transform = FilterProject(230e-9, beta=4)
    penalty = ErosionDilationPenalty(230e-9, beta=8, weight=0.8)

    def objective(x):
        density = transform(x, 100e-9)
        return jnp.mean(density**2) - penalty(density, 100e-9)

    gradient = jax.grad(objective)(values)
    direction = gradient / jnp.linalg.norm(gradient)
    h = 0.003
    fd = (objective(values + h * direction) - objective(values - h * direction)) / (
        2 * h
    )
    np.testing.assert_allclose(fd, jnp.sum(gradient * direction), rtol=0.002)
    for value in (0, 1):
        constant = jnp.full((11, 12), value, dtype=jnp.float32)
        np.testing.assert_allclose(transform(constant, 100e-9), value, atol=3e-7)
        assert np.all(np.asarray(transform(constant, 100e-9)) >= 0)
        assert np.all(np.asarray(transform(constant, 100e-9)) <= 1)
        assert abs(float(penalty(constant, 100e-9))) < 1e-6
        assert np.isfinite(jax.grad(lambda x: penalty(x, 100e-9))(constant)).all()


def test_region_initialization_and_transform_order():
    r = TopologyDesignRegion(
        size=(1.2e-6, 1e-6, np.inf),
        center=(0, 0, 0),
        eps_bounds=(1, 4),
        pixel_size=100e-9,
        transformations=(FilterProject(150e-9, beta=2), FilterProject(100e-9, beta=3)),
        initialization_spec=RandomInitializationSpec(seed=3),
    )
    x = r.initial_parameters
    assert x.shape == (10, 12)
    np.testing.assert_array_equal(x, r.initial_parameters)
    np.testing.assert_allclose(
        r.material_density(x),
        r.transformations[1](r.transformations[0](x, 100e-9), 100e-9),
    )
    copy = CustomInitializationSpec(x)
    x[:] = 0
    assert np.any(copy.params != 0)
    with pytest.raises(ValueError):
        copy.create_parameters((3, 4))


def test_unseeded_random_initialization_is_stable_within_spec():
    spec = RandomInitializationSpec(min_value=0.45, max_value=0.55)
    assert spec.seed is not None
    np.testing.assert_array_equal(
        spec.create_parameters((4, 5)), spec.create_parameters((4, 5))
    )


def test_fixed_port_masks_survive_filtering_and_have_zero_gradients():
    solid = np.zeros((10, 12), dtype=bool)
    solid[4:6, :2] = True
    void = np.zeros_like(solid)
    void[:4, :2] = True
    region = TopologyDesignRegion(
        size=(1.2e-6, 1e-6, np.inf),
        center=(0, 0, 0),
        eps_bounds=(1, 4),
        pixel_size=100e-9,
        transformations=(FilterProject(250e-9, beta=4),),
        fixed_solid=solid,
        fixed_void=void,
    )
    params = jnp.full((10, 12), 0.5)
    density = np.asarray(region.material_density(params))
    assert np.all(density[solid] == 1)
    assert np.all(density[void] == 0)
    gradient = np.asarray(
        jax.grad(lambda x: jnp.sum(region.material_density(x)))(params)
    )
    assert np.all(gradient[solid | void] == 0)
    assert np.any(gradient[~(solid | void)] > 0)
    solid[:] = False
    assert region.fixed_solid.any()  # Input mutation cannot change the specification.
    assert not region.fixed_solid.flags.writeable
    with pytest.raises(ValueError, match="overlap"):
        region.updated_copy(fixed_void=region.fixed_solid)
    with pytest.raises(ValueError, match="shape"):
        region.updated_copy(fixed_void=np.zeros((1, 2), dtype=bool))


def test_topology_transform_fixed_mask_vjp_matches_finite_difference():
    from beamz.optimization.autodiff import (
        compute_parameter_gradient_vjp,
        transform_density,
    )

    solid = np.zeros((10, 12), dtype=bool)
    solid[4:6, :2] = True
    void = np.zeros_like(solid)
    void[:4, :2] = True
    options = dict(
        mask=jnp.ones((10, 12), dtype=bool),
        beta=4,
        eta=0.5,
        radius=2,
        fixed_solid=solid,
        fixed_void=void,
    )
    params = jnp.full((10, 12), 0.5)
    physical = np.asarray(transform_density(params, **options))
    assert np.all(physical[solid] == 1)
    assert np.all(physical[void] == 0)
    grad = compute_parameter_gradient_vjp(params, jnp.ones_like(params), **options)
    assert np.all(np.asarray(grad)[solid | void] == 0)
    direction = grad / jnp.linalg.norm(grad)
    h = 0.01
    fd = (
        transform_density(params + h * direction, **options).sum()
        - transform_density(params - h * direction, **options).sum()
    ) / (2 * h)
    np.testing.assert_allclose(fd, jnp.sum(grad * direction), rtol=0.002)


def test_volumetric_filter_is_isotropic_and_has_correct_vjp():
    values = np.random.default_rng(6).uniform(0.2, 0.8, (7, 7, 7)).astype(np.float32)
    transform = FilterProject(230e-9, beta=3)

    def fun(x):
        return jnp.mean(transform(x, 100e-9) ** 2)

    gradient = jax.grad(fun)(values)
    direction = gradient / jnp.linalg.norm(gradient)
    fd = (fun(values + 0.003 * direction) - fun(values - 0.003 * direction)) / 0.006
    np.testing.assert_allclose(fd, jnp.sum(gradient * direction), rtol=0.003)
    filtered = np.asarray(transform(values, 100e-9))
    np.testing.assert_allclose(
        transform(values.transpose(2, 0, 1), 100e-9),
        filtered.transpose(2, 0, 1),
        atol=1e-6,
    )
    for value in (0, 1):
        np.testing.assert_allclose(
            transform(jnp.full(values.shape, value, dtype=jnp.float32), 100e-9),
            value,
            atol=5e-7,
        )
    region = TopologyDesignRegion(
        size=(1e-6, 0.8e-6, 0.6e-6),
        center=(0, 0, 0),
        eps_bounds=(1, 4),
        pixel_size=100e-9,
        parameterization="volumetric",
    )
    assert region.params_shape == (6, 8, 10)
    with pytest.raises(ValueError, match="positive z"):
        region.updated_copy(size=(1e-6, 0.8e-6, 0))


@pytest.mark.parametrize("width,spacing", [(2, 3), (4, 2), (1, 0), (0, 9)])
def test_feature_masks_match_exhaustive_square_coverage(width, spacing):
    pixel = 50e-9
    rule = MinimumFeaturePenalty(width * pixel, spacing * pixel, weight=2)
    rho = np.random.default_rng(10).choice([0.4, 0.5, 0.8], size=(2, 7, 11))
    rho[0, :4, :4] = 0.8
    rho[1, -3:, -3:] = 0.4
    masks = rule.violations(rho, pixel)
    for key, phase, n in (
        ("width", rho > 0.5, width),
        ("spacing", rho <= 0.5, spacing),
    ):
        expected = phase.copy() if n else np.zeros_like(phase)
        for z, y, x in np.ndindex(phase.shape):
            square = z, slice(y, y + n), slice(x, x + n)
            if phase[square].shape == (n, n) and phase[square].all():
                expected[square] = False
        np.testing.assert_array_equal(masks[key], expected)
    np.testing.assert_allclose(
        rule(rho > 0.5, pixel),
        2 * np.mean(masks["width"] | masks["spacing"]),
        atol=1e-7,
    )


def test_feature_limits_and_rounding():
    rule = MinimumFeaturePenalty(min_width=200e-9, min_spacing=201e-9)
    rho = np.tile([1, 1, 0, 0, 1, 1, 0, 0, 0, 1], (5, 1))
    masks = rule.violations(rho, 100e-9)
    np.testing.assert_array_equal(np.where(masks["width"][0])[0], [9])
    np.testing.assert_array_equal(np.where(masks["spacing"][0])[0], [2, 3])
    assert rule.violations(rho, 100e-9, threshold=0.7)["width"].sum() == 5
    for value in (0.0, 1.0):
        constant = jnp.full(rho.shape, value)
        assert rule(constant, 100e-9) == 0
        np.testing.assert_array_equal(jax.grad(lambda x: rule(x, 100e-9))(constant), 0)


def test_feature_penalty_jit_gradient_through_region():
    fixed = np.zeros((8, 9), bool)
    fixed[3:5, :2] = True
    region = TopologyDesignRegion(
        size=(900e-9, 800e-9, np.inf),
        center=(0, 0, 0),
        pixel_size=100e-9,
        eps_bounds=(1, 4),
        fixed_solid=fixed,
        penalties=(MinimumFeaturePenalty(200e-9, 300e-9),),
        transformations=(FilterProject(150e-9, beta=2),),
        initialization_spec=RandomInitializationSpec(seed=7),
    )
    rho = region.initial_parameters
    loss, grad = jax.jit(jax.value_and_grad(region.penalty_value))(rho)
    assert loss > 0
    np.testing.assert_array_equal(grad[fixed], 0)
    direction = grad / jnp.linalg.norm(grad)
    h = 0.001
    hi, lo = (region.penalty_value(rho + s * h * direction) for s in (1, -1))
    assert lo < loss < hi
    np.testing.assert_allclose((hi - lo) / (2 * h), jnp.linalg.norm(grad), rtol=0.003)


@pytest.mark.parametrize("args", [(), (-1, 1), (1, np.nan), (1, 1, -1), (np.inf, 0)])
def test_invalid_feature_rule(args):
    with pytest.raises(ValueError):
        MinimumFeaturePenalty(*args)


def test_fractional_etch_preserves_area_of_straight_edges_and_fixed_pixels():
    pixel = 100e-9
    region = TopologyDesignRegion(
        size=(9 * pixel, 7 * pixel, 2 * pixel),
        center=(0, 0, 0),
        eps_bounds=(1, 4),
        pixel_size=pixel,
        parameterization="volumetric",
    )
    rho = np.zeros(region.params_shape, dtype=np.float32)
    rho[0, 1:6, 2:7] = 1
    for delta in (-1.25, -0.25, 0.0, 0.25, 1.25):
        etched = region.material_density(rho, etch_bias=delta * pixel)
        np.testing.assert_array_equal(etched[1], 0)
        if delta <= 1:
            np.testing.assert_allclose(etched[0].sum(), (5 + 2 * delta) ** 2)
        np.testing.assert_allclose(etched[0, 3].sum(), 5 + 2 * delta)
    fixed = np.zeros_like(rho, dtype=bool)
    fixed[0, 1, 2] = True
    void = np.zeros_like(fixed)
    void[0, 1, 1] = True
    pinned = region.updated_copy(fixed_solid=fixed, fixed_void=void)
    for bias in (-pixel, pixel):

        def total(x, bias=bias):
            return pinned.material_density(x, etch_bias=bias).sum()

        grad = jax.jit(jax.grad(total))(rho)
        np.testing.assert_array_equal(grad[fixed | void], 0)
        output = pinned.material_density(rho, etch_bias=bias)
        assert output[fixed].item() == 1 and output[void].item() == 0


@pytest.mark.parametrize("maximize", [True, False])
def test_soft_etch_extremum_is_stable_and_normalized(maximize):
    rule = EtchRobustness(20e-9, 30e-9, temperature=0.01)

    def score(x):
        return rule.aggregate(dict(zip(rule.biases, x, strict=True)), maximize=maximize)

    np.testing.assert_allclose(score(jnp.full(3, 10.0)), 10.0)
    np.testing.assert_allclose(
        jax.grad(score)(jnp.full(3, 10.0)), np.full(3, 1 / 3), atol=1e-6
    )
    assert np.isfinite(score(jnp.array([-1e6, 0.0, 1e6])))


@pytest.mark.parametrize("args", [(0, 0), (-1, 1), (1, np.nan), (1, 1, -1), (True, 1)])
def test_invalid_etch_settings(args):
    with pytest.raises(ValueError):
        EtchRobustness(*args)
