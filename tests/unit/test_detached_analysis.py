"""Independent checks of the shared result views and modal reduction."""

import numpy as np
import pytest

import beamz as bz
from beamz.analysis.mode_projection import (
    _modal_coefficient_rows_3d,
    _project_modal_coefficients_3d_group,
)
from beamz.devices.modes.fields import _modal_overlap
from beamz.simulation.results import FieldMetadata, SimulationMetadata


def _result(**recorders):
    metadata = SimulationMetadata(
        dt=1e-15,
        resolution=1e-6,
        is_3d=False,
        plane_2d="xy",
        coordinate_offset=(1e-6, 1e-6, 0),
        time=np.array([0.0, 1e-15]),
        width=2e-6,
        height=2e-6,
        depth=0,
        fields=FieldMetadata((2, 2), {}),
    )
    spectrum = bz.MonitorResults(
        monitor=bz.FieldMonitor(
            name="sweep", center=(0, 0, 0), size=(0, 2e-6, 0), freqs=np.array([2.5e14])
        ),
        fields={},
        power_history=np.empty(0),
        power_timestamps=np.empty(0),
        power_spectrum=np.array([36.0]),
        dft_fields={"Ez": np.array([[6 + 3j, 2 - 4j]])},
        dft_weight_sum=np.ones(1),
    )
    source = bz.GaussianSource(position=(0, 0), width=0.5e-6, signal=[2.0, 0.0])
    return bz.SimulationResults(metadata, {"sweep": spectrum, **recorders}, (source,))


@pytest.mark.parametrize("source", [None, 0])
def test_archived_spectra_retain_raw_values_and_share_unscaled_payloads(
    tmp_path, source
):
    raw = _result()
    result = raw.renormalize(source)
    path = tmp_path / "sweep.beamz"
    result.save(path)
    restored = bz.SimulationResults.load(path)
    spectrum = restored["sweep"]
    assert (spectrum._raw_dft_fields is spectrum.dft_fields) == (source is None)
    assert (spectrum._raw_power_spectrum is spectrum.power_spectrum) == (source is None)
    for expected, actual in ((result, restored), (raw, restored.renormalize(None))):
        np.testing.assert_array_equal(
            actual["sweep"].power_spectrum, expected["sweep"].power_spectrum
        )
        np.testing.assert_array_equal(
            actual["sweep"].dft_fields["Ez"], expected["sweep"].dft_fields["Ez"]
        )
        assert not actual["sweep"].dft_fields["Ez"].flags.writeable


def test_domain_export_only_materializes_the_selected_recorder(monkeypatch):
    frames = np.arange(18, dtype=float).reshape(2, 3, 3)
    recorder = bz.MonitorResults(
        monitor=bz.FieldRecorder(("Ez",), name="frames"),
        fields={"Ez": frames},
        field_times=np.array([1e-15, 2e-15]),
        field_steps=np.array([1, 2]),
        power_history=np.empty(0),
        power_timestamps=np.empty(0),
        power_spectrum=np.empty(0),
    )

    def fail(*args):
        pytest.fail("a domain export should not normalize an unrelated DFT sweep")

    monkeypatch.setattr(bz.MonitorResults, "get_dft_component", fail)
    data = _result(frames=recorder).to_xarray()
    np.testing.assert_array_equal(data.Ez, frames)
    np.testing.assert_array_equal(data.step, [1, 2])
    np.testing.assert_allclose(data.x, [-1e-6, 0, 1e-6], atol=1e-20)


@pytest.mark.parametrize("extra_node", [0, 1])
def test_weighted_modal_rows_match_pairwise_complex_overlaps(extra_node):
    rng = np.random.default_rng(42)
    names = ("Hz", "Ey", "Hy", "Ez")
    weights = {"Ey": np.linspace(0.1, 0.4, 6), "Ez": np.linspace(0.7, 0.2, 6)}

    def fields():
        result = {}
        for name in names:
            count = 6 + extra_node if name in ("Ey", "Hy") else 6
            result[name] = rng.normal(size=count) + 1j * rng.normal(size=count)
        return result

    basis = [fields() for _ in range(4)]
    projections = [
        dict(
            axis="x",
            components=names,
            direction_sign=-1,
            integration_weights=weights,
            mode_components=forward,
            mode_components_bwd=backward,
        )
        for forward, backward in zip(basis[::2], basis[1::2], strict=True)
    ]
    measured = fields()
    system = np.array(
        [
            [_modal_overlap(mode, test, "x", weights, -1) for mode in basis]
            for test in basis
        ]
    )
    rhs = np.array([_modal_overlap(measured, test, "x", weights, -1) for test in basis])
    expected = np.linalg.solve(system, rhs)
    rows = _modal_coefficient_rows_3d(projections)
    actual, _, _, diagnostics = _project_modal_coefficients_3d_group(
        measured, projections
    )
    np.testing.assert_allclose(rows @ np.concatenate(list(measured.values())), expected)
    np.testing.assert_allclose(np.ravel(actual), expected)
    assert diagnostics["projected_signed_power"] == pytest.approx(
        np.vdot(expected, rhs).real
    )
