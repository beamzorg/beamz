"""Public immutable simulation specification and convenience API."""

from beamz.const import µm
from beamz.design.core import Design
from beamz.design.discretization import MaterialGrid, build_material_grid
from beamz.design.grid import RectilinearGrid
from beamz.design.grid_spec import GridSpec
from beamz.design.materials import Material
from beamz.design.structures import Box
from beamz.devices.monitors.monitors import (
    FieldMonitor,
    FieldRecorder,
    FluxMonitor,
    ModeMonitor,
)
from beamz.simulation.compile import CompiledProgramKey as CompiledProgramKey
from beamz.simulation.compile import (
    _resolved_setup_device_context as _resolved_setup_device_context,
)
from beamz.simulation.compile import compile_simulation as compile_simulation
from beamz.simulation.model import (
    AutoTermination,
    CompiledProgram,
    DomainSpec,
    RunSpec,
    SimulationRequest,
    SimulationState,
)
from beamz.simulation.results import MonitorResults as MonitorResults
from beamz.simulation.results import RunProgress
from beamz.simulation.results import SimulationResults as SimulationResults
from beamz.simulation.results import SimulationRun as SimulationRun

from .configuration import (
    _MONITOR_TYPES,
    _normalization_index,
    _normalize_devices,
    _normalize_domain,
    _normalize_plane_2d,
    _normalize_time,
    _setup_device_policy,
    _shift_devices,
)
from .geometry import (
    _grid_domain,
    _prepare_design,
    _raster_options,
    _resolved_raster_options,
    _scene_grid,
    _shift_grid_spec_to_domain,
    _structure_to_domain,
    _validate_material_input,
)
from .simulation import _MATERIAL_GRID_CACHE, _MAX_MATERIAL_GRIDS, Simulation
