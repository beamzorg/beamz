"""Small, trace-preserving modal-data interface for user objective functions.

This deliberately implements named selection, not the complete xarray API.
Selecting static coordinates never converts the differentiable values to NumPy.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import jax.numpy as jnp
import numpy as np

from beamz.devices.monitors import ModeMonitor

from .objectives import ModePower, _coordinate_indices


@dataclass(frozen=True)
class ModeAmplitudes:
    values: Any
    dims: tuple[str, ...]
    coords: Mapping[str, Any]

    @property
    def data(self):
        return self.values

    @property
    def shape(self):
        return self.values.shape

    def sel(self, **selectors):
        values, dims, coords = self.values, list(self.dims), dict(self.coords)
        for name, requested in selectors.items():
            if name not in dims:
                raise KeyError(f"Unknown or already selected dimension {name!r}.")
            axis = dims.index(name)
            coordinates = np.asarray(coords[name])
            scalar = np.ndim(requested) == 0
            indices = _coordinate_indices(name, coordinates, np.atleast_1d(requested))
            values = jnp.take(
                values, indices[0] if scalar else jnp.asarray(indices), axis=axis
            )
            if scalar:
                dims.pop(axis)
                coords.pop(name)
            else:
                coords[name] = coordinates[indices]
        return ModeAmplitudes(values, tuple(dims), MappingProxyType(coords))


@dataclass(frozen=True)
class ModeData:
    amps: ModeAmplitudes
    source_power: float = 1.0


def bind_modal_data(results, program, names, cache=None):
    """Bind named complex amplitudes; every mode/direction stays differentiable."""
    cache = {} if cache is None else cache
    plans = []
    for name in names:
        monitor = results.monitors[name].monitor
        if not isinstance(monitor, ModeMonitor):
            raise ValueError(
                "Differentiable simulation data currently supports ModeMonitor only."
            )
        frequencies = tuple(map(float, monitor.freqs))
        modes = tuple(range(monitor.mode_spec.num_modes))
        directions = ("+", "-")
        coords = MappingProxyType(
            dict(direction=directions, f=frequencies, mode_index=modes)
        )
        functions = [
            ModePower(name, index, direction)._bind_amplitude(
                results, program, frequencies, cache
            )
            for direction in directions
            for index in modes
        ]
        plans.append((name, functions, coords))

    def data(state):
        values = {}
        for name, functions, coords in plans:
            # Bound rows are ordered by direction, then by mode. Only the
            # frequency samples in each row are dynamic.
            rows = jnp.stack([fn(state) for fn in functions])
            samples = rows.reshape(2, -1, len(coords["f"])).transpose(0, 2, 1)
            amplitudes = ModeAmplitudes(samples, tuple(coords), coords)
            values[name] = ModeData(
                amplitudes, source_power=float(results.sources[0].power)
            )
        return MappingProxyType(values)

    return data
