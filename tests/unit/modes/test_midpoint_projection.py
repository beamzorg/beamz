from types import SimpleNamespace

import numpy as np
import pytest

from beamz.analysis import mode_projection as mp
from beamz.analysis.modal_projection import colocation
from beamz.lattice import component_axis_offsets_3d, plane_axes_3d


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_corrected_overlap_cancels_leading_midpoint_error(axis):
    shape = (24, 19)
    size = int(np.prod(shape))
    names = mp._TANGENTIAL_COMPONENTS[axis]
    spans = {k: slice(i * size, (i + 1) * size) for i, k in enumerate(names)}
    rows = np.zeros((2, 4 * size), complex)
    expected = rows.copy()
    for name, span in spans.items():
        dim = next(
            i
            for i, a in enumerate(plane_axes_3d(axis))
            if component_axis_offsets_3d(name)[a] == 0
        )
        n = shape[dim]
        theta = 3 * np.pi / n
        wave = np.cos(theta * (np.arange(n) + 0.5))
        wave = np.broadcast_to(wave[:, None] if dim == 0 else wave, shape).ravel()
        # The two midpoint averages attenuate a sampled cosine by cos²(theta/2).
        rows[:, span] = wave * np.cos(theta / 2) ** 2
        expected[:, span] = wave * (1 - np.sin(theta / 2) ** 4)
    colocation._correct_midpoint_rows(rows, spans, axis, shape, [0.0])
    np.testing.assert_allclose(rows, expected, atol=1e-14)


def test_exterior_overlap_requires_aligned_continued_mode():
    x = np.arange(8) + 0.5
    info = {}
    mode = SimpleNamespace(diagnostics={"yee_refinement_validation": info})
    assert colocation._edge_weight(mode, (x, x), 1.0) is None
    info["cladding_decay_per_cell"] = np.log(2.0)
    assert colocation._edge_weight(mode, (x, x + 0.25), 1.0) is None
    assert colocation._edge_weight(mode, (x, x), 1.0) == pytest.approx(
        sum(0.5**j for j in range(1, 100))
    )


def test_truncated_mode_keeps_whole_group_on_measured_quadrature():
    spans = {"Ey": slice(0, 25), "Hz": slice(25, 50)}
    rows = np.zeros((4, 50), complex)
    rows[:, [12, 37]] = 1
    rows[3, 25] = 0.1
    before = rows.copy()
    colocation._correct_midpoint_rows(rows, spans, "x", (5, 5), [1.0, 1.0])
    np.testing.assert_array_equal(rows, before)


def test_corrected_coupled_fit_preserves_flux_and_differentiable_rows():
    n = 10
    x = np.zeros((n, n))
    x[2:-2, 2:-2] = 1
    x[0, 5] = 0.01
    empty = np.zeros_like(x)

    def fields(sign):
        return {"Ey": x, "Ez": empty, "Hy": empty, "Hz": sign * x}

    proj = dict(
        axis="x",
        components=tuple(fields(1)),
        mode_components=fields(1),
        mode_components_bwd=fields(-1),
        analysis_coords0=np.arange(n),
        analysis_coords1=np.arange(n),
        edge_weight=2.0,
    )
    a, b = 0.8 - 0.1j, 0.25 + 0.3j
    field = {k: a * v + b * fields(-1)[k] for k, v in fields(1).items()}
    pairs, residual, _, diag = mp._project_modal_coefficients_3d_group(field, [proj])
    assert residual < 1e-12
    np.testing.assert_allclose(pairs[0], (a, b), atol=1e-13)
    expected = 0.5 * (abs(a) ** 2 - abs(b) ** 2) * np.sum(x**2)
    assert diag["projected_signed_power"] == pytest.approx(expected, rel=1e-13)
    field["Ey"][3, 4] += 0.1
    coeff = mp._project_modal_coefficients_3d_group(field, [proj])[0][0]
    vector = np.concatenate([v.ravel() for v in field.values()])
    np.testing.assert_allclose(mp._modal_coefficient_rows_3d([proj]) @ vector, coeff)
