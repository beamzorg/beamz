"""Detached raw outputs produced by simulation execution."""

from beamz.design.grid import RectilinearGrid
from beamz.devices._immutable import _convert
from beamz.simulation.model import CompiledGrid, SimulationState

from .metadata import (
    FieldMetadata,
    MaterialRegion,
    RunProgress,
    RunTermination,
    SimulationMetadata,
    SimulationPerformance,
    _analysis_function,
    _counts,
    _member,
    _optional_float,
    _shape,
    _snapshot_material_region,
    material_region_for_monitor,
)
from .monitor import (
    MonitorResults,
    _MonitorBuffers,
    _raw_dft_fields,
    _RunConfigLike,
    _snapshot_fields,
)
from .result import SimulationResults, SimulationRun
