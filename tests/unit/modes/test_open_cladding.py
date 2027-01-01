import numpy as np
import pytest

from beamz.devices.modes.plane import solve_mode_plane_3d


def _strip(n, sign="+", axis="x", touch=False):
    h = 50e-9
    eps = np.full((64, 64, 5), 1.444**2)
    eps[29:35, 27:37] = 3.4**2
    if touch:
        eps[:, 27:37] = 3.4**2
    center = (2 * h, 32 * h, 32 * h)
    if axis == "y":
        eps = eps.swapaxes(1, 2)
        center = (32 * h, 2 * h, 32 * h)
    return solve_mode_plane_3d(
        eps,
        np.ones_like(eps),
        frequency=299792458 / 1.55e-6,
        dt=8e-17,
        axis=axis,
        direction=sign + axis,
        width=n * h,
        height=n * h,
        resolution=h,
        snapped_region=None,
        polarization="te",
        target_neff=3.1,
        num_modes=1,
        mode_index=0,
        grid_shape=eps.shape,
        center=center,
        plane_index=2,
        offset_index=1 if sign == "+" else 3,
    )


@pytest.mark.parametrize(("axis", "sign"), [("x", "+"), ("y", "-")])
def test_internal_yee_aperture_matches_wide_finite_section(axis, sign):
    small = _strip(24, sign, axis)
    medium = _strip(32, sign, axis)
    # This aperture touches the domain boundary and uses the independent
    # finite-section eigenproblem with cladding on all sides of the strip.
    wide = _strip(64, sign, axis)
    assert "finite_section" not in wide.diagnostics["yee_refinement_validation"]
    for mode in (small, medium):
        diagnostics = mode.diagnostics["yee_refinement_validation"]
        assert diagnostics["finite_section"]["accepted"]
        assert diagnostics["cladding_margin_cells"] >= 2
        assert diagnostics["ampere_residual"] < 1e-10
        assert diagnostics["faraday_residual"] < 1e-10
        assert mode.k_num_axis == pytest.approx(wide.k_num_axis, rel=1e-8)
    # All six components, including the exterior-facing Yee nodes, must be
    # invariant under a pure crop up to the common normalization and phase.
    assert small.k_num_axis == pytest.approx(medium.k_num_axis, rel=1e-11)
    assert (
        medium.diagnostics["yee_refinement_validation"]["cladding_margin_cells"]
        == small.diagnostics["yee_refinement_validation"]["cladding_margin_cells"] + 4
    )
    assert small.profiles["Ez"].shape == (24, 25)
    for family in ("E", "H"):
        a, b = (
            np.concatenate([plane.ravel() for plane in fields])
            for fields in (
                [small.profiles[family + c] for c in "xyz"],
                [medium.profiles[family + c][4:-4, 4:-4] for c in "xyz"],
            )
        )
        scale = np.vdot(b, a) / np.vdot(b, b)
        assert np.linalg.norm(a - b * scale) < 1e-9 * np.linalg.norm(a)


def test_open_cladding_falls_back_to_validated_finite_solution(monkeypatch):
    from beamz.devices.modes import _cladding

    attempted = []

    def fail(*args, **kwargs):
        attempted.append(True)
        return None

    monkeypatch.setattr(_cladding, "_solve_contrast", fail)
    finite = _strip(24)
    assert attempted == [True]
    assert finite.diagnostics["yee_refinement_accepted"]
    assert "finite_section" not in finite.diagnostics["yee_refinement_validation"]
    _strip(24, touch=True)
    assert attempted == [True]
