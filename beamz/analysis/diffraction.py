"""Plane-wave decomposition of full-period 3D DFT monitors."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np

from beamz._helpers import positive_float
from beamz.analysis._coordinates import monitor_plane_quadrature
from beamz.const import EPS_0, LIGHT_SPEED, MU_0
from beamz.simulation.observe import _flux_component


@dataclass(frozen=True, slots=True)
class DiffractionOrder:
    """One frequency and reciprocal-lattice pair, in ascending tangential axis order.

    Plus and minus denote travel along the positive and negative monitor axis.
    Amplitudes are electric (s, p) phasors at the monitor center. At grazing
    incidence the directional decomposition is singular. Powers are nonnegative
    magnitudes with the same normalization as monitor flux.
    """

    frequency: float
    m: int
    n: int
    kind: Literal["propagating", "evanescent", "grazing"]
    transverse_wavevector: tuple[float, float, float]
    k_normal: complex
    angle_rad: float | None
    plus: tuple[complex, complex] | None
    minus: tuple[complex, complex] | None
    power_plus: float
    power_minus: float

    @property
    def net_power(self) -> float:
        """Signed far-field power along the positive normal."""
        return self.power_plus - self.power_minus


def _split(frequency, pair, kt, k, normal, first_axis, e, h, impedance, area):
    length = np.linalg.norm(kt)
    delta = 1 - (length / k) ** 2
    common = (float(frequency), int(pair[0]), int(pair[1]))
    vector = (float(kt[0]), float(kt[1]), float(kt[2]))
    if abs(delta) <= 1e-12:
        return DiffractionOrder(
            *common, "grazing", vector, 0j, np.pi / 2, None, None, 0.0, 0.0
        )
    cosine = np.sqrt(complex(delta))
    tangent = kt / length if length else np.eye(3)[first_axis]
    s = np.cross(normal, tangent)
    # p = s cross khat. E_s and H_s give sums, E_t and H_t give differences.
    es, et = e @ s, e @ tangent
    hs, ht = impedance * (h @ s), impedance * (h @ tangent)
    plus = (complex((es - ht / cosine) / 2), complex((hs + et / cosine) / 2))
    minus = (complex((es + ht / cosine) / 2), complex((hs - et / cosine) / 2))

    def power(amplitudes):
        return float(
            area * cosine.real / (2 * impedance) * sum(abs(v) ** 2 for v in amplitudes)
        )

    return DiffractionOrder(
        *common,
        "propagating" if delta > 0 else "evanescent",
        vector,
        complex(k * cosine),
        float(np.arccos(cosine.real)) if delta > 0 else None,
        plus,
        minus,
        power(plus),
        power(minus),
    )


def _pairs(orders):
    values = np.asarray(tuple(orders))
    if (
        values.ndim != 2
        or values.shape[1] != 2
        or not len(values)
        or values.dtype.kind not in "iu"
    ):
        raise ValueError("orders must contain integer (m, n) pairs.")
    pairs = tuple((int(m), int(n)) for m, n in values)
    if len(set(pairs)) != len(pairs):
        raise ValueError("Duplicate diffraction orders.")
    return pairs


def diffraction_orders(
    results, monitor: str, *, orders=None, refractive_index=1.0
) -> tuple[DiffractionOrder, ...]:
    """Resolve signed s/p waves on a full periodic plane in a lossless nonmagnetic medium.

    By default return all propagating orders per frequency. Pass explicit
    integer pairs to include grazing and evanescent orders. The plane must
    be in a homogeneous region. Angles are measured from the travel-side
    normal, and transverse wavevectors are in rad/m.
    """
    index = positive_float(refractive_index, name="refractive_index")
    selected = None if orders is None else _pairs(orders)
    metadata = results.metadata
    data = results[monitor]
    grid = metadata.grid
    axis = data.normal_axis
    if not metadata.is_3d or grid is None or axis not in (0, 1, 2):
        raise ValueError("Diffraction requires a 3D plane with compiled grid geometry.")
    axes = [i for i in range(3) if i != axis]
    vector = [metadata.periodic_wavevector[i] for i in axes]
    if None in vector:
        raise ValueError("Both tangential axes must be periodic or Bloch.")
    bloch = np.asarray(vector, dtype=float)
    edges = [grid.axis_edges("xyz"[i]) for i in axes]
    periods = np.array([np.ptp(x) for x in edges])
    center = np.asarray(data.monitor.center)
    if not (
        np.allclose(np.asarray(data.monitor.size)[axes], periods, rtol=1e-9, atol=0)
        and np.allclose(
            center[axes], [(x[0] + x[-1]) / 2 for x in edges], rtol=1e-9, atol=1e-15
        )
    ):
        raise ValueError("Monitor must span exactly one full periodic cell.")
    if not data.dft_frequencies.size or not np.all(data.dft_weight_sum > 0):
        raise ValueError("Monitor requires nonempty DFT data.")
    points, weights = monitor_plane_quadrature(data, grid)
    points -= center
    area = float(np.prod(periods))
    fields = np.stack(
        [_flux_component(data, family + "xyz"[i]) for family in "EH" for i in axes],
        axis=-1,
    )
    impedance = np.sqrt(MU_0 / EPS_0) / index
    reciprocal = 2 * np.pi / periods
    nyquist = np.pi / np.array([np.max(np.diff(x)) for x in edges])
    normal = np.eye(3)[axis]
    output = []
    for f, frequency in enumerate(data.dft_frequencies):
        k = 2 * np.pi * frequency * index / LIGHT_SPEED
        if selected is None:
            ranges = [
                range(int(np.ceil((-k - b) / g)), int(np.floor((k - b) / g)) + 1)
                for b, g in zip(bloch, reciprocal, strict=True)
            ]
            candidates = product(*ranges)
        else:
            candidates = selected
        for pair in candidates:
            kt = np.zeros(3)
            kt[axes] = bloch + reciprocal * pair
            if selected is None and kt @ kt >= k * k * (1 - 1e-12):
                continue
            if np.any(abs(kt[axes]) >= nyquist * (1 - 1e-12)):
                raise ValueError(
                    f"Mesh is too coarse to resolve diffraction order {pair}."
                )
            basis = np.exp(-1j * (points @ kt)) * weights / area
            eh = np.zeros((2, 3), dtype=complex)
            eh[:, axes] = (basis @ fields[f]).reshape(2, 2)
            output.append(
                _split(
                    frequency,
                    pair,
                    kt,
                    k,
                    normal,
                    axes[0],
                    eh[0],
                    eh[1],
                    impedance,
                    area,
                )
            )
    return tuple(output)
