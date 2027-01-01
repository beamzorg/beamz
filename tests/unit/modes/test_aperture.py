"""Finite-aperture currents and overlap on a homogeneous Yee border."""

from types import SimpleNamespace

import numpy as np
import pytest

from beamz.analysis.modal_projection import colocation
from beamz.devices.modes._aperture import Cladding, _weights, cladding_for
from beamz.devices.sources.mode_launch import _match_aperture_currents
from beamz.devices.sources.planar_tfsf import ModeSource3DResidual


@pytest.mark.parametrize("match", [None, "angular", "minimum"])
@pytest.mark.parametrize("flux, penalty", [(False, 0.01), (True, 0.001)])
def test_edge_fit_matches_independent_plane_wave_quadrature(flux, penalty, match):
    # Integrate the directions explicitly, with an infinite geometric tail.
    # This avoids using either correlation kernel from the implementation.
    model = Cladding(decay=0.3, phase=0.4, width=9)
    length = 37
    weights = _weights(model, length, flux, penalty, match)
    assert not weights.flags.writeable
    theta, quadrature = np.polynomial.legendre.leggauss(64)
    theta = (theta + 1) * (np.pi / 2)
    if flux:
        quadrature *= np.sin(theta)
    quadrature /= quadrature.sum()
    for harmonic in (0, 1, 2):
        tangent = np.sin(np.pi * harmonic / length) ** 2
        k = 2 * np.arcsin(np.sqrt(np.sin(model.phase / 2) ** 2 - tangent))
        alpha = 2 * np.arcsinh(np.sqrt(np.sinh(model.decay / 2) ** 2 + tangent))
        normal = k * np.cos(theta)
        exterior = 1 / np.expm1(alpha - 1j * normal)
        interior = np.exp(-1j * np.outer(normal, np.arange(model.width)))
        adjoint = interior.conj().T * quadrature
        gram = (adjoint @ interior).real + penalty * np.eye(model.width)
        rhs = (adjoint @ exterior).real
        expected = np.linalg.solve(gram, rhs)
        if match is not None:
            # Solve the full constrained system independently, summing
            # the exterior overlaps explicitly over a long cladding.
            rates = np.array([alpha, 0.0] if flux or harmonic == 0 else [alpha])
            tests = np.exp(np.outer(rates, np.arange(model.width)))
            overlaps = np.exp(-np.outer(alpha + rates, np.arange(1, 257))).sum(axis=1)
            if match == "minimum":
                gram, rhs = np.eye(model.width), expected
            zeros = np.zeros((len(rates), len(rates)))
            system = np.block([[gram, tests.T], [tests, zeros]])
            expected = np.linalg.solve(system, np.r_[rhs, overlaps])[: model.width]
            np.testing.assert_allclose(
                tests @ weights[:, harmonic], overlaps, atol=1e-12, rtol=0
            )
        np.testing.assert_allclose(weights[:, harmonic], expected, atol=1e-10)
        np.testing.assert_array_equal(weights[:, -harmonic], weights[:, harmonic])
        if match is not None:
            continue
        # Compare with the former constant-edge approximation on the same
        # waves. A smaller fitted sheet alone would not ensure less leakage.
        original = 1 / np.expm1(model.decay)
        fitted = interior @ weights[:, harmonic]
        assert quadrature @ abs(exterior - fitted) ** 2 < 0.2 * (
            quadrature @ abs(exterior - original) ** 2
        )
    np.testing.assert_array_equal(weights[:, 3:-2], 0)


def test_cladding_limits_strip_to_measured_margin_and_propagating_band():
    checks = {"cladding_decay_per_cell": 0.25}
    mode = SimpleNamespace(
        k_num_axis=0.5,
        diagnostics={"yee_refinement_validation": checks},
    )
    assert cladding_for(mode, 1.0) is None
    checks["cladding_margin_cells"] = 4
    model = cladding_for(mode, 1.0)
    assert model.width == 4
    checks["cladding_margin_cells"] = 20
    model = cladding_for(mode, 1.0)
    assert (model.width, model.margin) == (12, 16)
    mode.k_num_axis = 0.1
    assert cladding_for(mode, 1.0) is None


def test_correction_is_linear_and_keeps_interior_and_symmetry():
    model = Cladding(decay=0.35, phase=0.28, width=5)

    def edge(a):
        return model.correction(a, flux=True, penalty=0.001)

    a, b = np.random.default_rng(42).standard_normal((2, 19, 24))
    result = edge(a + 2j * b)
    np.testing.assert_allclose(result, edge(a) + 2j * edge(b), atol=1e-13)
    np.testing.assert_allclose(edge(a[::-1].T), edge(a)[::-1].T, atol=1e-13)
    np.testing.assert_array_equal(result[5:-5, 5:-5], 0)


@pytest.mark.parametrize("flux, penalty", [(False, 0.01), (True, 0.001)])
def test_cropping_exponential_tail_preserves_integrated_current_and_overlap(
    flux, penalty
):
    model = Cladding(decay=0.3, phase=0.25, width=10)
    # Taper to zero at the sides so that only the top and bottom contribute.
    # Sum over the tangent to probe the zero harmonic of a nonuniform edge.
    taper = np.hanning(36)
    full = np.exp(-model.decay * abs(np.arange(-150, 151)))
    for radius in (10, 13, 19):
        profile = full[150 - radius : 151 + radius]
        sheet = profile[:, None] * taper
        corrected = sheet + model.correction(
            sheet, flux=flux, penalty=penalty, match="angular"
        )
        current = corrected.sum(axis=1) / taper.sum()
        np.testing.assert_allclose(current.sum(), full.sum(), rtol=1e-13)
        np.testing.assert_allclose(current @ profile, full @ full, rtol=1e-13)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_launch_uses_each_staggered_support_and_bounds_the_whole_group(axis):
    model = Cladding(decay=0.3, phase=0.25, width=6)
    normal = "zyx".index(axis)
    field = "E" + "xyz"[("xyz".index(axis) + 1) % 3]
    indices = [slice(3, 21), slice(7, 27)]
    bounds = [slice(2, 22), slice(7, 27)]
    indices.insert(normal, slice(5, 6))
    bounds.insert(normal, slice(6, 7))
    profile = SimpleNamespace(axis=axis, indices={field: tuple(indices)})
    sheet = np.zeros((20, 20), complex)
    sheet[10, 10] = 1
    sheet[1, 10] = 1e-3j
    sheet[0, 10] = 1e-4

    def residual():
        values = np.expand_dims(sheet.copy(), normal)
        return ModeSource3DResidual(field, "E", tuple(bounds), values)

    first = residual()
    (fixed,) = _match_aperture_currents((first,), profile, model)
    expected = sheet[1:-1] + model.correction(
        sheet[1:-1], flux=False, penalty=0.01, match="angular"
    )
    assert fixed.index[normal] == bounds[normal]
    assert np.delete(fixed.residual.shape, normal).tolist() == [18, 20]
    np.testing.assert_allclose(fixed.residual.squeeze(normal), expected)
    np.testing.assert_array_equal(first.residual.squeeze(normal), sheet)
    for row in (0, 1):  # large removed fringe or large added current
        sheet[row, 10] = 1
        group = (first, residual())
        assert _match_aperture_currents(group, profile, model) is group
        sheet[row, 10] = 0


def test_launch_retries_constrained_fit_on_available_cladding_for_all_sheets():
    model = Cladding(decay=0.3, phase=0.25, width=10, margin=13)
    wider = Cladding(decay=0.3, phase=0.25, width=13)
    index = (slice(0, 32), slice(0, 32), slice(0, 1))
    profile = SimpleNamespace(axis="x", indices={"Ey": index, "Hz": index})
    sheets = []
    for name, edge in (("Ey", 0.0005), ("Hz", 0.0013)):
        values = np.zeros((32, 32, 1), complex)
        values[16, 16] = 1
        values[0, 1:-1] = edge
        sheets.append(ModeSource3DResidual(name, name[0], index, values))
    options = dict(flux=False, penalty=0.01, match="angular")
    assert np.linalg.norm(model.correction(values[..., 0], **options)) > 0.05
    corrected = _match_aperture_currents(tuple(sheets), profile, model)
    for old, new in zip(sheets, corrected, strict=True):
        x = old.residual[..., 0]
        extra = wider.correction(x, **options)
        assert np.linalg.norm(extra) < 0.05
        np.testing.assert_allclose(new.residual[..., 0], x + extra)


def test_weak_confinement_retries_all_sheets_with_stronger_penalty():
    model = Cladding(decay=0.3, phase=0.25, width=10)
    index = (slice(3, 27), slice(3, 27), slice(4, 5))
    profile = SimpleNamespace(axis="x", indices={"Ey": index, "Hz": index})
    sheets = []
    for name, edge in (("Ey", 0.001), ("Hz", 0.003)):
        values = np.zeros((24, 24, 1), complex)
        values[12, 12] = 1
        values[0, 1:-1] = edge
        sheets.append(ModeSource3DResidual(name, name[0], index, values))
    corrected = _match_aperture_currents(tuple(sheets), profile, model)
    for old, new in zip(sheets, corrected, strict=True):
        x = old.residual[..., 0]
        extra = model.correction(x, flux=False, penalty=0.1)
        assert np.linalg.norm(extra) < 0.05 * np.linalg.norm(x)
        np.testing.assert_allclose(new.residual[..., 0], x + extra)


def test_monitor_retains_moments_when_angular_optimum_exceeds_limit():
    model = Cladding(decay=0.3, phase=0.25, width=10)
    shape = (32, 32)
    size = int(np.prod(shape))
    spans = {"Ey": slice(0, size), "Hz": slice(size, 2 * size)}
    rows = np.zeros((2, 2 * size), complex)
    plane = rows[:, :size].reshape(2, *shape)
    plane[:, 16, 16] = 1
    plane[:, 0, 1:-1] = 0.0009
    rows[:, size:] = rows[:, :size]
    args = (spans, "x", shape, [model])
    angular = colocation._edge_rows(rows, *args, match="angular")
    minimum = colocation._edge_rows(rows, *args, match="minimum")
    assert not colocation._bounded_edges(rows, spans, angular)
    assert colocation._bounded_edges(rows, spans, minimum)
    expected = rows.copy()
    colocation._correct_midpoint_rows(expected, spans, "x", shape, [0.0])
    colocation._correct_midpoint_rows(rows, *args)
    np.testing.assert_allclose(rows, expected + minimum)


def test_large_angular_fit_falls_back_to_bounded_constant_edge():
    model = Cladding(decay=0.3, phase=0.25, width=10)
    shape = (24, 24)
    size = int(np.prod(shape))
    spans = {"Ey": slice(0, size), "Hz": slice(size, 2 * size)}
    rows = np.zeros((2, 2 * size), complex)
    plane = rows[:, :size].reshape(2, *shape)
    plane[:, 12, 12] = 1
    plane[:, 0, :] = 0.003
    rows[:, size:] = rows[:, :size]
    extra = colocation._edge_rows(rows, spans, "x", shape, [model])
    assert np.linalg.norm(extra) > 0.05 * np.linalg.norm(rows)
    expected = rows.copy()
    colocation._correct_midpoint_rows(
        expected, spans, "x", shape, [1 / np.expm1(model.decay)]
    )
    assert not np.array_equal(expected, rows)
    colocation._correct_midpoint_rows(rows, spans, "x", shape, [model])
    np.testing.assert_array_equal(rows, expected)
