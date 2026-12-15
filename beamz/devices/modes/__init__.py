"""Native finite-difference mode solving for BeamZ devices."""

from __future__ import annotations

from beamz._cache_tokens import _register_module_aliases

from .backend import _ordering, _scipy, _tensor_yee, _yee, constants, solver
from .backend.solver import solve_grid
from .result import Result
from .spatial import _sampling, discrete, fields, line, plane
from .specs import ModeData, ModeSpec
from .support import _bend, _cache, _symmetry, constitutive, policy

# BeamZ users configure modes through ModeSpec/ModeData. ``solve_grid`` and its
# Result are the only supported low-level escape hatch; placement contracts and
# numerical implementation models remain internal.
__all__ = ["ModeData", "ModeSpec", "Result", "solve_grid"]

_register_module_aliases(__name__)
