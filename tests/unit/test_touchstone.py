"""Independent-reader checks for the Touchstone exporter."""

import numpy as np
import pytest
import skrf

from beamz import SParameterResult


def _result(n=2, diagnostics=None, frequencies=None):
    frequencies = np.array([3e9, 1e9, 2e9]) if frequencies is None else frequencies
    ports = tuple(f"o{i + 1}" for i in range(n))
    # Asymmetric complex entries distinguish both axes and every frequency.
    matrix = {
        (out, source): (10 * i + j + 1 + 1j * (i - 2 * j + 1))
        * np.arange(1, len(frequencies) + 1)
        for i, out in enumerate(ports)
        for j, source in enumerate(ports)
    }
    return SParameterResult(
        matrix,
        frequencies,
        {"port_order": ports} if diagnostics is None else diagnostics,
    )


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_independent_reader_preserves_axes_frequencies_and_phase(tmp_path, n):
    result = _result(n)
    ports = tuple(reversed(result.diagnostics["port_order"]))
    path = tmp_path / f"asymmetric.s{n}p"
    assert (
        result.write_touchstone(path, port_order=ports, reference_impedance=75) == path
    )
    network = skrf.Network(path)
    order = np.argsort(result.frequencies)
    np.testing.assert_array_equal(network.f, result.frequencies[order])
    for i, out in enumerate(ports):
        for j, source in enumerate(ports):
            np.testing.assert_allclose(
                network.s[:, i, j], result.s_matrix[out, source][order].conj()
            )
    np.testing.assert_array_equal(network.z0, 75 * np.ones((3, n)))
    assert network.port_names == list(ports)
    data = [
        line.split()
        for line in path.read_text().splitlines()
        if line and line[0] not in "!#"
    ]
    assert all(len(tokens) <= 9 for tokens in data)
    if n == 5:
        assert [len(tokens) for tokens in data[:10]] == [9, 2, 8, 2, 8, 2, 8, 2, 8, 2]
    # Sorting/conjugation must not change result-owned arrays or metadata.
    np.testing.assert_array_equal(result.frequencies, [3e9, 1e9, 2e9])
    assert not result.frequencies.flags.writeable
    assert result.diagnostics["port_order"] == tuple(f"o{i + 1}" for i in range(n))
    original = _result(n)
    for key in result.s_matrix:
        np.testing.assert_array_equal(result.s_matrix[key], original.s_matrix[key])
        assert not result.s_matrix[key].flags.writeable


def test_known_delay_has_correct_rf_phase_and_positive_group_delay(tmp_path):
    frequencies = np.linspace(1e9, 2e9, 101)
    delay = 100e-12
    # A delayed real signal has +omega*tau phase with BeamZ's exp(-i*omega*t).
    transmission = np.exp(2j * np.pi * frequencies * delay)
    zeros = np.zeros_like(transmission)
    result = SParameterResult(
        {
            ("a", "a"): zeros,
            ("b", "a"): transmission,
            ("a", "b"): transmission,
            ("b", "b"): zeros,
        },
        frequencies,
        {},
    )
    path = result.write_touchstone(tmp_path / "delay.s2p", port_order=("a", "b"))
    network = skrf.Network(path)
    np.testing.assert_allclose(
        network.s[:, 1, 0], np.exp(-2j * np.pi * frequencies * delay)
    )
    np.testing.assert_allclose(network.group_delay[:, 1, 0].real, delay, rtol=1e-11)


@pytest.mark.parametrize("invalid", ["raise", "drop"])
def test_combines_standalone_and_column_masks_before_sorting(tmp_path, invalid):
    result = _result(
        diagnostics={
            "port_order": ("o1", "o2"),
            "valid_mask": [True, False, True],
            "source_columns": {
                "o1": {"valid_mask": [True, True, False]},
                "o2": {"valid_mask": [True, True, True]},
            },
        }
    )
    path = tmp_path / "mask.s2p"
    if invalid == "raise":
        with pytest.raises(ValueError, match="invalid='drop'"):
            result.write_touchstone(path)
        assert not path.exists()
    else:
        result.write_touchstone(path, invalid=invalid)
        network = skrf.Network(path)
        np.testing.assert_array_equal(network.f, [3e9])
        np.testing.assert_allclose(
            network.s[:, 1, 0], result.s_matrix["o2", "o1"][:1].conj()
        )


@pytest.mark.parametrize(
    "diagnostics,match",
    [
        ({}, "port_order"),
        ({"port_order": "o1"}, "port_order"),
        ({"port_order": ()}, "ASCII"),
        ({"port_order": ("o1", "o1")}, "duplicate"),
        ({"port_order": ("o1", "o2\n# bad")}, "ASCII"),
        ({"port_order": ("o1", "端口")}, "ASCII"),
        ({"port_order": ("o1", " o1")}, "whitespace"),
        ({"port_order": ("o1 ", "o2")}, "whitespace"),
        ({"port_order": ("o1", "o2"), "valid_mask": [True]}, "valid_mask"),
        ({"port_order": ("o1", "o2"), "valid_mask": [1, 0, 1]}, "boolean"),
        ({"port_order": ("o1", "o2"), "source_columns": []}, "mapping"),
        ({"port_order": ("o1", "o2"), "source_columns": {"other": {}}}, "known port"),
        (
            {
                "port_order": ("o1", "o2"),
                "source_columns": {"o1": {"valid_mask": [False]}},
            },
            "valid_mask",
        ),
        (
            {
                "port_order": ("o1", "o2"),
                "source_columns": {"o1": {"frequencies": [1, 2, 3]}},
            },
            "frequency order",
        ),
    ],
)
def test_rejects_bad_metadata_without_overwriting(tmp_path, diagnostics, match):
    path = tmp_path / "unchanged.s2p"
    path.write_text("keep me")
    with pytest.raises(ValueError, match=match):
        _result(diagnostics=diagnostics).write_touchstone(path)
    assert path.read_text() == "keep me"


@pytest.mark.parametrize(
    "frequencies", [[], [1, 1], [np.nan], [np.inf], [0], [-1], [[1, 2]], [1j]]
)
def test_rejects_bad_frequency_grids(tmp_path, frequencies):
    result = _result(frequencies=np.asarray(frequencies))
    with pytest.raises(ValueError, match="frequenc"):
        result.write_touchstone(tmp_path / "bad.s2p")


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, 50j, [50, 50], True, "50"])
def test_rejects_bad_reference_resistance(tmp_path, value):
    with pytest.raises(ValueError, match="reference_impedance"):
        _result().write_touchstone(tmp_path / "bad.s2p", reference_impedance=value)


def test_reference_resistance_must_remain_finite_when_serialized(tmp_path):
    value = np.finfo(np.longdouble).max
    path = tmp_path / "extended.s2p"
    if np.isfinite(float(value)):
        _result().write_touchstone(path, reference_impedance=value)
        assert f"R {float(value):.17g}" in path.read_text()
    else:
        with pytest.raises(ValueError, match="reference_impedance"):
            _result().write_touchstone(path, reference_impedance=value)
        assert not path.exists()


@pytest.mark.parametrize(
    "value",
    [
        [1, 2],
        [1, np.nan, 3],
        [1, 2, np.inf],
        [[1, 2, 3]],
        np.arange(3).astype("datetime64[D]"),
    ],
)
def test_rejects_bad_matrix_entries_even_when_dropping(tmp_path, value):
    original = _result()
    matrix = dict(original.s_matrix)
    matrix["o2", "o1"] = np.asarray(value)
    result = SParameterResult(matrix, original.frequencies, original.diagnostics)
    with pytest.raises(ValueError, match="finite and match"):
        result.write_touchstone(tmp_path / "bad.s2p", invalid="drop")


def test_incomplete_matrix_reports_missing_source_columns(tmp_path):
    original = _result()
    result = SParameterResult(
        {key: value for key, value in original.s_matrix.items() if key[1] == "o1"},
        original.frequencies,
        original.diagnostics,
    )
    with pytest.raises(ValueError, match="missing source columns.*o2"):
        result.write_touchstone(tmp_path / "incomplete.s2p")
    with pytest.raises(ValueError, match="outside port_order"):
        original.write_touchstone(tmp_path / "subset.s1p", port_order=("o1",))


def test_rejects_suffix_policy_and_empty_valid_set(tmp_path):
    for suffix in [".s1p", ".txt", ""]:
        with pytest.raises(ValueError, match="filename"):
            _result().write_touchstone(tmp_path / f"bad{suffix}")
    with pytest.raises(ValueError, match="invalid must"):
        _result().write_touchstone(tmp_path / "bad.s2p", invalid="ignore")
    result = _result(
        diagnostics={"port_order": ("o1", "o2"), "valid_mask": [False] * 3}
    )
    with pytest.raises(ValueError, match="No valid frequencies"):
        result.write_touchstone(tmp_path / "empty.s2p", invalid="drop")
    _result().write_touchstone(tmp_path / "upper.S2P")
