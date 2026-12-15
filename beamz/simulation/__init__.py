"""Simulation module for BEAMZ."""

from beamz._cache_tokens import _register_module_aliases
from beamz.design.grid_spec import GridSpec
from beamz.devices.boundaries import PEC, PML, Absorber, Bloch, Periodic
from beamz.devices.modes.specs import ModeSpec
from beamz.devices.ports import Port
from beamz.devices.sources.time import GaussianPulse
from beamz.simulation.api import Simulation
from beamz.simulation.model import AutoTermination, SimulationState
from beamz.simulation.results import (
    MonitorResults,
    RunProgress,
    RunTermination,
    SimulationResults,
    SimulationRun,
)

from .compile import backend
from .compile.arrays import (
    boundary_masks,
    material_blocks,
    region_materials,
    tensor_regions,
)
from .compile.physics import (
    anisotropic,
    ccpr,
    dispersion,
    interface_dispersion,
    kernels,
    pole_stability,
)
from .compile.resources import _cuda_abi, memory, preparation_trace
from .execute.gradients import autodiff as differentiation
from .execute.gradients import coefficients as differentiable
from .execute.gradients import host_checkpoint, spectral_adjoint
from .execute.sharding import exchange as distributed
from .execute.sharding import gradients as distributed_differentiation
from .execute.sharding import jax_stencil as jax_sharding
from .execute.sharding import monitors as distributed_monitors
from .execute.sharding import placement as sharding
from .execute.sharding import sources as distributed_sources
from .results import observe, result_io

# Keep this facade deliberately small: importing ``beamz.simulation`` should expose
# stable user concepts without pulling private compiler implementation names into API docs.
inf = float("inf")

__all__ = [
    "Simulation",
    "Port",
    "MonitorResults",
    "SimulationResults",
    "SimulationRun",
    "SimulationState",
    "AutoTermination",
    "RunProgress",
    "RunTermination",
    "GridSpec",
    "GaussianPulse",
    "ModeSpec",
    "inf",
    "PML",
    "PEC",
    "Absorber",
    "Periodic",
    "Bloch",
]

_register_module_aliases(__name__)
