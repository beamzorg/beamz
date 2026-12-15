"""Simulation module for BEAMZ."""

import sys as _sys

from beamz._cache_tokens import _TOKEN_MODULES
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


# Existing imports and pickles must resolve to the same module objects.
for _name, _module in (
    ("boundary_masks", boundary_masks),
    ("material_blocks", material_blocks),
    ("region_materials", region_materials),
    ("tensor_regions", tensor_regions),
    ("kernels", kernels),
    ("anisotropic", anisotropic),
    ("ccpr", ccpr),
    ("dispersion", dispersion),
    ("interface_dispersion", interface_dispersion),
    ("pole_stability", pole_stability),
    ("_cuda_abi", _cuda_abi),
    ("memory", memory),
    ("preparation_trace", preparation_trace),
    ("backend", backend),
    ("distributed", distributed),
    ("distributed_sources", distributed_sources),
    ("distributed_monitors", distributed_monitors),
    ("distributed_differentiation", distributed_differentiation),
    ("jax_sharding", jax_sharding),
    ("sharding", sharding),
    ("differentiable", differentiable),
    ("differentiation", differentiation),
    ("host_checkpoint", host_checkpoint),
    ("spectral_adjoint", spectral_adjoint),
    ("observe", observe),
    ("result_io", result_io),
):
    _old_path = f"{__name__}.{_name}"
    _sys.modules[_old_path] = _module
    _TOKEN_MODULES[_module.__name__] = _old_path

# Splitting the original modules must not invalidate serialized cache keys.
for _part in (
    "api.configuration",
    "api.geometry",
    "api.simulation",
    "compile.arrays.coefficients",
    "compile.assembly",
    "compile.program",
    "compile.resources.report",
    "execute.step",
    "execute.scan",
    "execute.runtime",
    "execute.schedule",
    "results.metadata",
    "results.monitor",
    "results.result",
):
    _TOKEN_MODULES[f"{__name__}.{_part}"] = f"{__name__}.{_part.split('.')[0]}"
