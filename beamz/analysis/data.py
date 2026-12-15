"""The immutable input contract shared by BeamZ analysis operations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from beamz.devices._immutable import immutable_snapshot, readonly_array
from beamz.devices.monitors.monitors import FluxMonitor, ModeMonitor, _Monitor
from beamz.simulation.results import (
    MaterialRegion,
    MonitorResults,
    SimulationMetadata,
    SimulationResults,
    _convert,
    _member,
)
from beamz.simulation.results.observe import _dft_flux


def static_fields(value):
    """Return field metadata without consulting live runtime state."""
    fields = getattr(value, "fields", None)
    if fields is not None:
        return fields
    compile_simulation = getattr(value, "compile", None)
    if callable(compile_simulation):
        return cast(Any, compile_simulation()).grid
    raise TypeError(f"{type(value).__name__} does not provide field metadata.")


def _snapshot_region(region):
    # MaterialRegion already detaches all grids when constructed. Only its
    # optional dispersion model needs a separate recursive snapshot.
    if (
        type(region) is MaterialRegion
        and region.permittivity.dtype != object
        and region.permeability.dtype != object
    ):
        return replace(
            region, dispersion_folding=immutable_snapshot(region.dispersion_folding)
        )
    return immutable_snapshot(region)


@dataclass(frozen=True, slots=True)
class AnalysisData:
    """Coordinates, fields, materials, frequencies, and monitor geometry."""

    coordinates: SimulationMetadata
    fields: Mapping[str, np.ndarray]
    materials: MaterialRegion | None
    frequencies: np.ndarray
    monitor_geometry: _Monitor | None

    def __post_init__(self) -> None:
        _member(self, "coordinates", SimulationMetadata)
        _member(self, "materials", MaterialRegion, optional=True)
        if self.monitor_geometry is not None and not isinstance(
            self.monitor_geometry, _Monitor
        ):
            raise TypeError(
                "AnalysisData.monitor_geometry must be a canonical monitor."
            )
        object.__setattr__(self, "fields", immutable_snapshot(dict(self.fields)))
        _convert(self, _snapshot_region, "materials")
        _convert(self, immutable_snapshot, "monitor_geometry")
        _convert(self, readonly_array, "frequencies", dtype=float)

    name = property(lambda self: getattr(self.monitor_geometry, "name", None))
    dt = property(lambda self: self.coordinates.dt)
    resolution = property(lambda self: self.coordinates.resolution)
    is_3d = property(lambda self: self.coordinates.is_3d)
    plane_2d = property(lambda self: self.coordinates.plane_2d)

    def field(self, component: str) -> np.ndarray:
        try:
            return np.asarray(self.fields[component])
        except KeyError as exc:
            raise ValueError(f"No analysis field recorded for {component!r}.") from exc


def _lower_monitor(
    metadata: SimulationMetadata, result: MonitorResults, *, fields_only=False
) -> AnalysisData:
    sample_times = (
        result.field_times if result.field_times.size else result.power_timestamps
    )
    coordinates = (
        replace(metadata, time=sample_times) if sample_times.size else metadata
    )
    fields = dict(result.fields)
    for name in result.dft_fields:
        fields[name] = result.get_dft_component(name)
    frequencies = result.get_dft_frequencies()
    if frequencies.size and (
        result.power_spectrum.size
        or (
            result.dft_fields and isinstance(result.monitor, (FluxMonitor, ModeMonitor))
        )
    ):
        fields["flux"] = (
            _dft_flux(result, fields.__getitem__)
            if type(result) is MonitorResults
            else result.get_dft_flux()
        )
    if result.power_history.size:
        fields["power"] = result.power_history
    if result.field_steps.size:
        fields["step"] = result.field_steps
    materials = (
        None if fields_only else result.material_region or metadata.fields.materials
    )
    return AnalysisData(coordinates, fields, materials, frequencies, result.monitor)


def analysis_inputs(value) -> Mapping[str, AnalysisData]:
    """Return canonical named analysis inputs without live-object adaptation."""
    if isinstance(value, SimulationResults):
        meta = value.metadata
        if value.monitors:
            return MappingProxyType(
                {k: _lower_monitor(meta, v) for k, v in value.monitors.items()}
            )
        value = AnalysisData(meta, {}, meta.fields.materials, np.empty(0), None)
    if isinstance(value, AnalysisData):
        return MappingProxyType({value.name or "analysis": value})
    if isinstance(value, Mapping) and all(
        isinstance(item, AnalysisData) for item in value.values()
    ):
        return MappingProxyType(dict(value))
    raise TypeError(
        "Analysis requires AnalysisData, SimulationResults, or a named "
        "mapping of AnalysisData."
    )


def analysis_data(value, name: str | None = None) -> AnalysisData:
    """Return one named contract, or the sole available contract."""
    return _one_monitor(value, name, fields_only=False)


def _one_monitor(value, name=None, *, fields_only, select=None):
    """Select a packed acquisition before copying fields or material grids."""
    if isinstance(value, SimulationResults):
        if not value.monitors and fields_only:
            return AnalysisData(value.metadata, {}, None, np.empty(0), None)
        records = value.monitors or analysis_inputs(value)
    else:
        records = analysis_inputs(value)
    if select is not None:
        item = select(records.values())
    elif name is not None:
        item = records[str(name)]
    elif len(records) == 1:
        (item,) = records.values()
    else:
        raise ValueError("name is required when multiple monitor results are present.")
    if isinstance(item, AnalysisData):
        return item
    return _lower_monitor(value.metadata, item, fields_only=fields_only)


__all__ = ["AnalysisData", "analysis_data", "analysis_inputs"]
