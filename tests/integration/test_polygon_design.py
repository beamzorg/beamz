"""A shape derivative through the 3D solve, optimizer and export path."""

import jax
import numpy as np
import pytest

import beamz as bz
from beamz.optimization import AdamOptimizer
from tests.topology_3d_case import make_polygon_design, mode_power


def test_robust_shape_gradient_and_checkpoint(tmp_path):
    design = make_polygon_design()
    region = design.design_region
    params = region.initial_parameters
    fn = design.make_objective_fn(mode_power)
    value, gradient = jax.value_and_grad(fn)(params)
    np.testing.assert_array_equal(gradient[:, 0], 0)
    norm = np.linalg.norm(gradient)
    assert norm > 1e-7
    direction = np.asarray(gradient) / norm
    h = 0.003
    derivative = (fn(params + h * direction) - fn(params - h * direction)) / (2 * h)
    np.testing.assert_allclose(derivative, norm, rtol=0.015)
    path = tmp_path / "vertices.npz"
    opt = AdamOptimizer(design, learning_rate=0.025)
    result = opt.run(mode_power, steps=1, checkpoint=path)
    restored = opt.load_result(path, mode_power)
    assert restored.final_params.shape == region.params_shape
    np.testing.assert_array_equal(restored.final_params, result.final_params)
    assert fn(restored.final_params) > value
    assert restored.to_simulation().grid == design.simulation.grid
    other = design.updated_copy(design_region=region.updated_copy(smoothing=75e-9))
    with pytest.raises(ValueError, match="different|incompatible|match"):
        AdamOptimizer(other, learning_rate=0.025).load_result(path, mode_power)


def test_shape_contour_export_with_layout_checks():
    pytest.importorskip("klayout.db")
    design = make_polygon_design()
    result = AdamOptimizer(design, learning_rate=0.02).run(mode_power, steps=0)
    layout = result.export_design(check_features="layout")
    assert len(layout.structures) == len(design.simulation.design.structures) + 2
    rule = design.design_region.penalties[0]
    assert not rule.layout_violations(layout, bz.Material(4))
