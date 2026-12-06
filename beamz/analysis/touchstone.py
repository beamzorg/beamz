"""Touchstone 1.0 serialization, independent of simulation and layout tooling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from beamz.analysis.sparameters import SParameterResult


def _port_order(result: SParameterResult, requested: Sequence[str] | None):
    stored = result.diagnostics.get("port_order") if requested is None else requested
    if not isinstance(stored, Sequence) or isinstance(stored, (str, bytes)):
        raise ValueError("Provide port_order explicitly when no stored order exists.")
    ports = tuple(stored)
    if not ports or any(
        not isinstance(name, str)
        or not name.strip()
        or any(ord(char) < 32 or ord(char) > 126 for char in name)
        for name in ports
    ):
        raise ValueError("port_order must contain nonempty printable ASCII names.")
    if len(set(ports)) != len(ports):
        raise ValueError("port_order must not contain duplicate names.")
    keys = set(result.s_matrix)
    expected = {(out, source) for out in ports for source in ports}
    missing = expected - keys
    extra = keys - expected
    if missing or extra:
        columns = [
            source for source in ports if any((out, source) in missing for out in ports)
        ]
        raise ValueError(
            "Touchstone requires a complete square S-matrix; "
            f"missing source columns (possibly partial): {columns}; "
            f"missing entries: {sorted(missing)}; entries outside port_order: {sorted(extra)}. "
            "Run all port excitations before exporting."
        )
    return ports


def _valid_samples(diagnostics: Mapping, frequencies: np.ndarray) -> np.ndarray:
    valid = np.ones(frequencies.size, dtype=bool)
    if "valid_mask" in diagnostics:
        mask = np.asarray(diagnostics["valid_mask"])
        if mask.shape != frequencies.shape or mask.dtype.kind != "b":
            raise ValueError(
                "valid_mask must be a boolean vector matching frequencies."
            )
        valid &= mask
    if "frequencies" in diagnostics and not np.array_equal(
        np.asarray(diagnostics["frequencies"]), frequencies
    ):
        raise ValueError(
            "Diagnostic frequencies must match the S-matrix frequency order."
        )
    return valid


def _write_touchstone(
    result: SParameterResult,
    path: str | Path,
    *,
    port_order: Sequence[str] | None,
    reference_impedance: float,
    invalid: str,
) -> Path:
    if invalid not in {"raise", "drop"}:
        raise ValueError("invalid must be 'raise' or 'drop'.")
    resistance = np.asarray(reference_impedance)
    if (
        resistance.ndim != 0
        or resistance.dtype.kind not in "iuf"
        or not np.isfinite(resistance)
        or resistance <= 0
    ):
        raise ValueError(
            "reference_impedance must be one finite positive real resistance."
        )
    ports = _port_order(result, port_order)
    destination = Path(path)
    if destination.suffix.lower() != f".s{len(ports)}p":
        raise ValueError(f"Expected a .s{len(ports)}p filename for {len(ports)} ports.")
    frequencies = np.asarray(result.frequencies)
    if (
        frequencies.ndim != 1
        or not frequencies.size
        or frequencies.dtype.kind not in "iuf"
        or not np.all(np.isfinite(frequencies))
        or np.any(frequencies <= 0)
    ):
        raise ValueError(
            "frequencies must be a nonempty finite positive real vector in Hz."
        )
    order = np.argsort(frequencies, kind="stable")
    if np.any(np.diff(frequencies[order]) == 0):
        raise ValueError("Duplicate frequencies cannot be exported.")
    values = {}
    for key, vector in result.s_matrix.items():
        vector = np.asarray(vector)
        if vector.shape != frequencies.shape or not np.all(np.isfinite(vector)):
            raise ValueError(
                f"S-matrix entry {key} must be finite and match frequencies."
            )
        values[key] = vector

    valid = _valid_samples(result.diagnostics, frequencies)
    columns = result.diagnostics.get("source_columns", {})
    if not isinstance(columns, Mapping):
        raise ValueError("source_columns diagnostics must be a mapping.")
    for name, diagnostics in columns.items():
        if name not in ports or not isinstance(diagnostics, Mapping):
            raise ValueError("source_columns must map known port names to diagnostics.")
        valid &= _valid_samples(diagnostics, frequencies)
    if not np.all(valid) and invalid == "raise":
        raise ValueError(
            "Invalid incident-normalization samples; use invalid='drop' to remove "
            "these frequencies across the entire S-matrix."
        )
    order = order[valid[order]]
    if not order.size:
        raise ValueError("No valid frequencies remain for Touchstone export.")

    lines = [
        "! BeamZ Touchstone 1.0; S[output, input]",
        "! Conjugated from BeamZ exp(-i*omega*t) to RF exp(+i*omega*t).",
        "! R is an equivalent-network reference; no impedance renormalization applied.",
        *(f"! Port[{i}] = {name}" for i, name in enumerate(ports, 1)),
        f"# Hz S RI R {float(resistance):.17g}",
    ]
    # Two ports use column order; larger networks start each matrix row on a
    # new line and continue rows after at most four complex pairs (IBIS 1.0).
    rows = (
        [
            [
                (ports[0], ports[0]),
                (ports[1], ports[0]),
                (ports[0], ports[1]),
                (ports[1], ports[1]),
            ]
        ]
        if len(ports) == 2
        else [[(out, source) for source in ports] for out in ports]
    )
    for sample in order:
        first = True
        for row in rows:
            for start in range(0, len(row), 4):
                tokens = [f"{frequencies[sample]:.17g}"] if first else []
                first = False
                for key in row[start : start + 4]:
                    value = np.conjugate(values[key][sample])
                    tokens.extend((f"{value.real:.17g}", f"{value.imag:.17g}"))
                lines.append(" ".join(tokens))
    destination.write_text("\n".join(lines) + "\n", encoding="ascii")
    return destination
