"""Outward spectral flux and homogeneous exterior radiation from six Yee planes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from beamz._helpers import positive_float
from beamz.analysis._coordinates import monitor_plane_quadrature
from beamz.const import LIGHT_SPEED, MU_0
from beamz.devices._immutable import finite_tuple, readonly_array
from beamz.devices.monitors import FluxMonitor
from beamz.simulation.observe import _flux_component, monitor_dft_flux

_FACES = ("-x", "+x", "-y", "+y", "-z", "+z")


def _xyz(value, name):
    xyz = finite_tuple(value, name=name)
    if len(xyz) != 3:
        raise ValueError(f"{name} requires three coordinates.")
    return xyz


@dataclass(frozen=True, eq=False)
class FarField:
    """Outgoing E coefficient in Cartesian components, shaped (frequency, direction, 3).

    With exp(-i omega t), E(r) approaches electric * exp(ikr) / r.
    For SI phasors the coefficient is in volts and intensity is in W/sr.
    Both retain the input run's source normalization.
    """

    frequencies: np.ndarray
    directions: np.ndarray
    electric: np.ndarray
    origin: tuple[float, ...]
    refractive_index: float

    @property
    def intensity(self) -> np.ndarray:
        """Time-averaged radiated power per solid angle."""
        return (
            np.sum(abs(self.electric) ** 2, axis=-1)
            * self.refractive_index
            / (2 * MU_0 * LIGHT_SPEED)
        )


@dataclass(frozen=True, init=False)
class RadiationBox:
    """Six tangential DFT monitors on a 3D box in public coordinates (metres).

    Pass box.monitors to Simulation. Keep every face within the physical
    domain, clear of absorbers. Use distinct names for multiple boxes.
    """

    center: tuple[float, ...]
    monitors: tuple[FluxMonitor, ...]

    def __init__(self, *, center, size, freqs, name="radiation"):
        object.__setattr__(self, "center", _xyz(center, "center"))
        size = _xyz(size, "size")
        if min(size) <= 0:
            raise ValueError("Box extents must be positive.")
        monitors = []
        for face in _FACES:
            axis = "xyz".index(face[1])
            position = list(self.center)
            extent = list(size)
            position[axis] += (-0.5 if face[0] == "-" else 0.5) * size[axis]
            extent[axis] = 0.0
            monitors.append(
                FluxMonitor(
                    center=(position[0], position[1], position[2]),
                    size=(extent[0], extent[1], extent[2]),
                    freqs=freqs,
                    name=f"{name}{face}",
                )
            )
        object.__setattr__(self, "monitors", tuple(monitors))

    def _faces(self, results, selected):
        if not results.metadata.is_3d:
            raise ValueError("RadiationBox requires a 3D simulation.")
        offset = results.metadata.coordinate_offset
        for face, spec in zip(_FACES, self.monitors, strict=True):
            if face not in selected:
                continue
            data = results[spec.name]
            if (
                data.monitor != spec.shifted(offset)
                or not np.array_equal(data.dft_frequencies, spec.freqs)
                or not set(spec.dft_components).issubset(data.dft_fields)
                or data.normal_axis != "xyz".index(face[1])
                or data.dft_weight_sum.size != spec.freqs.size
                or not np.all(data.dft_weight_sum > 0)
            ):
                raise ValueError(
                    f"Incompatible or incomplete radiation monitor {spec.name}."
                )
            yield (-1 if face[0] == "-" else 1), data

    def flux(self, results, *, faces=_FACES) -> np.ndarray:
        """Net outward time-averaged power per frequency, optionally on selected faces."""
        faces = (faces,) if isinstance(faces, str) else tuple(faces)
        if not faces or len(set(faces)) != len(faces) or set(faces).difference(_FACES):
            raise ValueError(f"Select unique faces from {_FACES}.")
        return np.sum(
            [
                sign * monitor_dft_flux(data)
                for sign, data in self._faces(results, faces)
            ],
            axis=0,
        )

    def far_field(
        self, results, directions, *, refractive_index=1.0, origin=None
    ) -> FarField:
        """Project onto Cartesian unit directions using equivalent surface currents.

        Assumes a homogeneous, lossless, nonmagnetic exterior extending to infinity.
        Enclose all radiating sources and inhomogeneities. The phase origin
        defaults to the box center. Pass one vector or an (N, 3) array.
        """
        n = positive_float(refractive_index, name="refractive_index")
        origin = self.center if origin is None else _xyz(origin, "origin")
        rays = np.atleast_2d(np.asarray(directions, dtype=float))
        if (
            rays.ndim != 2
            or rays.shape[1] != 3
            or not rays.size
            or not np.allclose(np.linalg.norm(rays, axis=1), 1, rtol=1e-7)
        ):
            raise ValueError("directions must be Cartesian unit vectors.")
        freqs = self.monitors[0].freqs
        k = 2 * np.pi * freqs * n / LIGHT_SPEED
        impedance = MU_0 * LIGHT_SPEED / n
        electric = np.zeros((len(k), len(rays), 3), dtype=complex)
        local_origin = np.asarray(origin) + results.metadata.coordinate_offset
        for sign, data in self._faces(results, _FACES):
            points, weights = monitor_plane_quadrature(data, results.metadata.grid)
            points -= local_origin
            # Love's equivalence principle, J = n x H and M = -n x E.
            j = _surface_current(data, "H", sign)
            m = _surface_current(data, "E", -sign)
            # Bound temporary phase storage independently of angular resolution.
            batch = max(1, 262144 // len(points))
            for start in range(0, len(rays), batch):
                u = rays[start : start + batch]
                distance = u @ points.T
                for i, wave_number in enumerate(k):
                    phase = np.exp(-1j * wave_number * distance) * weights
                    current = phase @ j[i]
                    transverse = current - u * np.sum(
                        u * current, axis=1, keepdims=True
                    )
                    electric[i, start : start + batch] += (
                        impedance * transverse - np.cross(u, phase @ m[i])
                    )
        electric *= (1j * k / (4 * np.pi))[:, None, None]
        return FarField(
            freqs, readonly_array(rays), readonly_array(electric), origin, n
        )


def _surface_current(data, family, sign):
    """Compute sign * axis cross field directly from its two tangential components."""
    a = (data.normal_axis + 1) % 3
    b = (data.normal_axis + 2) % 3
    first = _flux_component(data, family + "xyz"[a])
    current = np.zeros((*first.shape, 3), dtype=complex)
    current[..., b] = sign * first
    current[..., a] = -sign * _flux_component(data, family + "xyz"[b])
    return current
