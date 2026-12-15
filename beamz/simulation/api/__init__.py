"""Public immutable simulation specification and convenience API."""

from beamz._cache_tokens import _register_split
from beamz.const import µm

from ..compile import (
    CompiledProgramKey,
    clear_program_cache,
    compile_program,
)
from ..compile import simulation_memory_estimate as memory_estimate
from ..results import MonitorResults
from . import configuration, geometry, simulation
from .configuration import _MONITOR_TYPES
from .simulation import _MATERIAL_GRID_CACHE, _MAX_MATERIAL_GRIDS, Simulation

_register_split(__name__, configuration, geometry, simulation)
