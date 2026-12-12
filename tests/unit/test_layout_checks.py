"""Euclidean layout rules after material painting and database grid snapping."""

import numpy as np
import pytest

import beamz as bz
from beamz.optimization import MinimumFeaturePenalty

pytest.importorskip("klayout.db")

nm = 1e-9
high, low = bz.Material(4), bz.Material(1)


def _design(depth=0):
    return bz.Design(width=1000 * nm, height=1000 * nm, depth=depth * nm, material=low)


def _rect(x, y, w, h, material=high, z=0, depth=0):
    return bz.Rectangle(
        position=(x * nm, y * nm, z * nm),
        width=w * nm,
        height=h * nm,
        depth=depth * nm,
        material=material,
    )


def test_diagonal_spacing_and_edge_locations():
    design = _design()
    design += _rect(100, 100, 200, 200)
    design += _rect(330, 340, 200, 200)
    rule = MinimumFeaturePenalty(200 * nm, 50 * nm)
    assert not rule.layout_violations(design, high)
    errors = rule.updated_copy(min_spacing=51 * nm).layout_violations(design, high)
    assert errors and all(e.rule == "spacing" for e in errors)
    points = np.array([errors[0].first, errors[0].second]).reshape(-1, 2) / nm
    for corner in ((300, 300), (330, 340)):
        assert np.min(np.linalg.norm(points - corner, axis=1)) < 1e-9


def test_diagonal_width_and_painted_hole():
    design = _design()
    # Parallel 45-degree edges 200/sqrt(2) nm apart.
    design += bz.Polygon(
        vertices=[
            (x * nm, y * nm)
            for x, y in [(100, 200), (200, 100), (500, 400), (400, 500)]
        ],
        material=high,
    )
    assert not MinimumFeaturePenalty(140 * nm).layout_violations(design, high)
    assert (
        MinimumFeaturePenalty(142 * nm).layout_violations(design, high)[0].rule
        == "width"
    )
    ring = _design()
    ring += _rect(100, 100, 600, 600)
    ring += _rect(300, 300, 80, 200, low)
    rule = MinimumFeaturePenalty(100 * nm, 81 * nm)
    errors = rule.layout_violations(ring, high)
    assert errors and all(e.rule == "spacing" for e in errors)
    ring += _rect(300, 300, 80, 200)
    assert not rule.layout_violations(ring, high)


def test_joined_shapes_and_z_intervals():
    design = _design(500)
    design += _rect(100, 100, 90, 400, z=100, depth=300)
    design += _rect(190, 100, 90, 400, z=100, depth=200)
    errors = MinimumFeaturePenalty(170 * nm).layout_violations(design, high)
    assert len(errors) == 1 and errors[0].rule == "width"
    np.testing.assert_allclose(errors[0].z_range, [300 * nm, 400 * nm], atol=1e-18)


def test_layout_precision_and_invalid_inputs():
    design = _design()
    design += _rect(100, 100, 99.6, 400)
    rule = MinimumFeaturePenalty(100 * nm)
    assert not rule.layout_violations(design, high)
    assert rule.layout_violations(design, high, grid_size=0.1 * nm)
    with pytest.raises(ValueError, match="grid_size"):
        rule.layout_violations(design, high, grid_size=0)
    with pytest.raises(ValueError, match="collapsed"):
        rule.layout_violations(design, high, grid_size=500 * nm)
    design += _rect(400, 400, 200, 200).updated_copy(sidewall_angle=5)
    with pytest.raises(ValueError, match="vertical"):
        rule.layout_violations(design, high)


def test_holes_and_full_depth_boxes():
    design = _design(600)
    design += bz.Polygon(
        vertices=[
            (x * nm, y * nm)
            for x, y in [(100, 100), (700, 100), (700, 700), (100, 700)]
        ],
        interiors=[
            [
                (x * nm, y * nm)
                for x, y in [(300, 300), (380, 300), (380, 500), (300, 500)]
            ]
        ],
        material=high,
    )
    rule = MinimumFeaturePenalty(min_spacing=90 * nm)
    assert rule.layout_violations(design, high)[0].rule == "spacing"
    design += bz.Box(
        center=(340 * nm, 400 * nm, 0), size=(100 * nm, 220 * nm, 0), material=high
    )
    assert not rule.layout_violations(design, high)
    with pytest.raises(TypeError, match="material"):
        rule.layout_violations(design, 4)
