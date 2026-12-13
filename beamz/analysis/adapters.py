"""Labeled-data and modal-analysis adapters for raw simulation results."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from beamz.analysis.data import AnalysisData, analysis_data, analysis_inputs
from beamz.const import LIGHT_SPEED
from beamz.devices._immutable import readonly_array
from beamz.devices.monitors.monitors import ModeMonitor


def mode_data_to_dataframe(modes):
    """Return effective index, loss, and mode area as a pandas DataFrame."""
    import pandas as pd

    rows, index = [], []
    cell_area = (float(modes.resolution) * 1e6) ** 2
    for i, f in enumerate(modes.frequencies):
        wavelength = LIGHT_SPEED / float(f)
        for j, n in enumerate(np.atleast_1d(modes.neffs[i])):
            field = np.asarray(modes.e_fields[i, j])
            intensity = np.sum(np.abs(field) ** 2, axis=0)
            area = (float(intensity.sum()) * cell_area) ** 2 / max(
                float(np.sum(intensity**2)) * cell_area, 1e-30
            )
            loss = float(max(np.imag(n), 0.0))
            db_cm = (
                4 * np.pi * loss / (wavelength * 100) * (10 / np.log(10.0))
                if loss
                else 0.0
            )
            index.append((float(f), j))
            rows.append((wavelength * 1e6, float(np.real(n)), loss, db_cm, area))
    columns = ["wavelength", "n eff", "k eff", "loss (dB/cm)", "mode area"]
    labels = pd.MultiIndex.from_tuples(index, names=("f", "mode_index"))
    return pd.DataFrame(rows, index=labels, columns=pd.Index(columns) if rows else None)


_FIELD_UNITS = {
    **{f"E{a}": "V/m" for a in "xyz"},
    **{f"H{a}": "A/m" for a in "xyz"},
    "permittivity": "relative",
}


def _xarray():
    import xarray as xr

    return xr


def _spatial_dims(ndim, plane_2d="xy"):
    if ndim == 3:
        return ("z", "y", "x")
    if ndim == 2:
        return {"yz": ("z", "y"), "xz": ("z", "x")}.get(
            str(plane_2d).lower(), ("y", "x")
        )
    if ndim == 1:
        return ("s",)
    return tuple(f"dim_{idx}" for idx in range(ndim))


def _time_coords(length, *, times=None, steps=None):
    if times is not None and len(times) == length:
        dim, values, units = "t", np.asarray(times, dtype=float), {"units": "s"}
    else:
        dim, values, units = "frame", np.arange(length, dtype=int), {}
    coords = {dim: (dim, values, units)}
    if steps is not None and len(steps) == length:
        coords["step"] = (dim, np.asarray(steps, dtype=int), {})
    return dim, coords


def _yee_coords(name, dims, shape, simulation):
    if len(shape) not in {2, 3}:
        return None
    from beamz.analysis._coordinates import _component_coordinates
    from beamz.lattice import coordinates_in_public_frame

    raw_shape = simulation.fields.grid_shape
    if len(shape) == 3 and len(raw_shape) != 3:
        raw_shape = shape
    try:
        coords_m = _component_coordinates(
            name,
            raw_shape,
            simulation.resolution * 1e6,
            simulation.grid,
            plane=simulation.plane_2d if len(shape) == 2 else "",
            polarization=simulation.polarization_2d,
        )
        coords_m = coordinates_in_public_frame(
            coords_m,
            simulation.coordinate_offset,
        )
    except Exception:
        return None
    if any(
        dim not in coords_m or len(coords_m[dim]) != length
        for dim, length in zip(dims, shape, strict=True)
    ):
        return None
    return {
        dim: (dim, np.asarray(coords_m[dim], dtype=float), {"units": "m"})
        for dim in dims
    }


def _field_array(
    data: AnalysisData, name: str, values: np.ndarray, domain: dict | None = None
) -> Any:
    """Time-series monitors use sample indices. Domain fields use physical Yee coordinates."""
    attrs = {"units": _FIELD_UNITS.get(name, "")}
    coords, leading = {}, ()
    if domain is None or values.ndim in (3, 4):
        steps = None if domain is None else data.fields.get("step")
        dim, coords = _time_coords(
            len(values), times=data.coordinates.time, steps=steps
        )
        leading = (dim,)
    shape = values.shape[len(leading) :]
    dims = _spatial_dims(len(shape), data.plane_2d if domain is not None else "xy")
    spatial = None
    if domain is not None:
        attrs.update(domain, component=name)
        spatial = _yee_coords(name, dims, shape, data.coordinates)
    if spatial is None:
        spatial = {}
        for dim, n in zip(dims, shape, strict=True):
            axis = np.arange(n, dtype=float)
            physical = domain is not None and dim in ("x", "y", "z", "s")
            if physical:
                axis *= data.resolution
            spatial[dim] = (dim, axis, {"units": "m"} if physical else {})
    coords.update(spatial)
    return _xarray().DataArray(
        values, coords=coords, dims=leading + dims, name=name, attrs=attrs
    )


def to_xarray(results):
    """Return stored simulation fields as an xarray Dataset."""
    xr = _xarray()
    if isinstance(results, xr.Dataset):
        return results
    inputs = analysis_inputs(results).values()
    skip = {"power", "flux", "step"}
    data = next(
        (d for d in inputs if not d.frequencies.size and d.fields.keys() - skip),
        next(iter(inputs)),
    )
    meta = data.coordinates
    attrs = dict(
        coordinate_frame="public",
        design_width=meta.width,
        design_height=meta.height,
        design_depth=meta.depth,
    )
    variables = {}
    for key, values in data.fields.items():
        if key in skip:
            continue
        arr = np.asarray(values)
        if arr.ndim < 2:
            raise ValueError(f"Field {key!r} must be at least 2D, got {arr.shape}.")
        variables[key] = _field_array(data, str(key), arr, attrs)
    attrs.update(
        beamz_kind="SimulationResults",
        resolution=data.resolution,
        plane_2d=data.plane_2d,
    )
    return xr.Dataset(variables, attrs=attrs)


def monitor_to_xarray(result):
    """Return one canonical analysis contract as an xarray Dataset."""
    xr = _xarray()
    data = analysis_data(result)
    variables = {}
    freqs = data.frequencies
    for name, values in data.fields.items():
        if name in {"t", "step"} or not np.size(values):
            continue
        arr = np.asarray(values)
        if name != "power" and freqs.size and arr.shape[0] == freqs.size:
            dims = ("f", *(f"sample_{i}" for i in range(1, arr.ndim)))
            coords = {"f": ("f", freqs, {"units": "Hz"})}
            variables[name] = xr.DataArray(arr, dims=dims, coords=coords, name=name)
        else:
            samples = arr[:, None] if arr.ndim == 1 else arr
            variables[name] = _field_array(data, name, samples)
    return xr.Dataset(variables, attrs={"monitor_name": data.name})


@dataclass(frozen=True)
class ModeMonitorData:
    """Store labeled modal amplitudes and projection diagnostics.

    Parameters
    ----------
    monitor : object
        Detached mode-monitor configuration.
    amps : array-like or xarray.DataArray
        Complex forward/backward modal amplitudes in sqrt(W). In 3D, power is
        defined by the measured basis's discrete Poynting flux, matching the
        source calibration and flux monitor at equivalent sampling planes.
    flux : array-like or xarray.DataArray, optional
        Total measured flux in watts.
    modal_flux : array-like or xarray.DataArray, optional
        Sampled flux reconstructed from projected modes, including overlap cross
        terms. Compare this to ``flux``, not a sum of squared modal amplitudes.
    projection_residual : array-like or xarray.DataArray, optional
        Relative field reconstruction residual.
    condition_number : array-like or xarray.DataArray, optional
        Conditioning of the modal overlap system.
    """

    monitor: object
    amps: Any
    flux: Any = None
    modal_flux: Any = None
    projection_residual: Any = None
    condition_number: Any = None

    def __post_init__(self):
        for name, value in vars(self).items():
            if name == "monitor" or value is None:
                continue
            if type(value).__module__.startswith("xarray"):
                value = value.copy(deep=True, data=readonly_array(value.data))
            else:
                value = readonly_array(value)
            object.__setattr__(self, name, value)

    def to_xarray(self):
        """Return amplitudes and diagnostics as an xarray Dataset."""
        return _xarray().Dataset(
            data_vars={
                name: value
                for name, value in vars(self).items()
                if name != "monitor" and value is not None
            }
        )

    @property
    def power(self):
        """Directional modal contributions in discrete Poynting-flux watts.

        These are individual mode contributions. In a coherent, nonorthogonal
        basis their sum is not the reconstructed flux; use ``modal_flux`` for
        measured-field power accounting.
        """
        value = np.abs(self.amps) ** 2
        if hasattr(value, "rename"):
            value = value.rename("power")
            value.attrs = {"units": "W", "power_convention": "modal"}
        return value

    @property
    def unresolved_flux(self):
        """Measured flux minus its sampled modal reconstruction, in W."""
        if self.flux is None or self.modal_flux is None:
            raise ValueError("Flux accounting requires flux and modal_flux.")
        value = self.flux - self.modal_flux
        if hasattr(value, "rename"):
            value = value.rename("unresolved_flux")
            value.attrs = {"units": "W", "power_convention": "sampled"}
        return value

    def normalized_to(self, reference, *, mode_index=0, direction="+", power=1.0):
        """Return a view referenced to one incident mode's power spectrum.

        ``reference`` is modal data from a matched incident monitor or reference
        simulation, in the same raw/source-normalized convention as this data.
        Frequency coordinates must match exactly. Both flux quantities use the
        same scale as the amplitudes; their sampled-power convention is retained.
        Residuals and condition numbers are dimensionless and remain unchanged.
        """
        if not isinstance(reference, ModeMonitorData):
            raise TypeError("A modal power reference must be ModeMonitorData.")
        if direction not in ("+", "-"):
            raise ValueError("Reference direction must be '+' or '-'.")
        if not np.isfinite(power) or power <= 0:
            raise ValueError("Reference power must be finite and positive.")
        if not hasattr(self.amps, "coords") or not hasattr(reference.amps, "coords"):
            raise TypeError(
                "Modal reference normalization requires labeled amplitudes."
            )
        if not np.array_equal(self.amps.coords["f"], reference.amps.coords["f"]):
            raise ValueError("Modal reference frequencies must match exactly.")
        incident = reference.power.sel(
            direction=direction, mode_index=mode_index, drop=True
        )
        if np.any(~np.isfinite(incident)) or np.any(incident <= 0):
            raise ValueError("Incident modal power must be finite and positive.")
        scale = power / incident
        return replace(
            self,
            amps=self.amps * np.sqrt(scale),
            flux=None if self.flux is None else self.flux * scale,
            modal_flux=None if self.modal_flux is None else self.modal_flux * scale,
        )


def mode_data(results, name):
    """Project one raw mode-monitor result into labeled modal data.

    Parameters
    ----------
    results : SimulationResults
        Detached simulation results containing the named mode monitor.
    name : str
        Monitor result name.

    Returns
    -------
    ModeMonitorData
        Forward/backward amplitudes, flux, and projection diagnostics labeled by
        frequency and mode.

    Raises
    ------
    KeyError
        If no monitor result exists under ``name``.
    """
    from beamz.analysis import sparameters as _sp
    from beamz.devices.ports import Port

    data = analysis_data(results, name)
    monitor = data.monitor_geometry
    if not isinstance(monitor, ModeMonitor):
        raise TypeError(f"Monitor {name!r} is not a mode monitor.")
    freqs = data.frequencies
    spec = monitor.mode_spec
    if not data.is_3d and not spec.polarization:
        spec = replace(spec, polarization=data.coordinates.polarization_2d)
    num_modes = int(spec.num_modes or 1)
    monitor_name = str(monitor.name or name)
    ports = [
        Port(
            center=monitor.center,
            size=monitor.size,
            name=f"{monitor_name}_m{idx}",
            monitor_name=monitor_name,
            direction="+",
            mode_spec=replace(spec, mode_index=idx),
        )
        for idx in range(num_modes)
    ]
    waves = _sp._extract_port_waves_dft(
        {monitor_name: data}, ports=ports, frequencies=freqs
    )
    amps = np.empty((freqs.size, 2, num_modes), dtype=np.complex128)
    for idx, port in enumerate(ports):
        for lane, side in enumerate(_sp._wave_selectors(port, is_3d=data.is_3d)):
            amps[:, lane, idx] = waves[port.name]["a_" + side]

    xr = _xarray()
    frequency = {"f": ("f", freqs, {"units": "Hz"})}
    amp_data = xr.DataArray(
        amps,
        dims=("f", "direction", "mode_index"),
        coords={
            **frequency,
            "direction": np.asarray(["+", "-"], dtype=object),
            "mode_index": np.arange(num_modes),
        },
        name="amps",
        attrs={"monitor_name": monitor_name},
    )
    diagnostics = waves[ports[0].name]
    default = np.full(freqs.size, np.nan)
    series = {
        "flux": data.fields.get("flux", default),
        "modal_flux": np.asarray(
            diagnostics.get("projected_signed_power", default), dtype=float
        ),
        "projection_residual": diagnostics.get("projection_residual", default),
        "condition_number": diagnostics.get("condition_number", default),
    }
    labeled = {
        k: xr.DataArray(np.asarray(v), dims=("f",), coords=frequency, name=k)
        for k, v in series.items()
    }
    return ModeMonitorData(monitor=monitor, amps=amp_data, **labeled)
