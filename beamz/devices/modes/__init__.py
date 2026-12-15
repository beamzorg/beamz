"""Native finite-difference mode solving for BeamZ devices."""

from __future__ import annotations

import sys as _sys

from beamz._cache_tokens import _TOKEN_MODULES

from .backend import _ordering, _scipy, _tensor_yee, _yee, constants, solver
from .backend.solver import solve_grid
from .result import Result
from .spatial import _sampling, discrete, fields, line, plane
from .specs import ModeData, ModeSpec
from .support import _bend, _cache, _symmetry, constitutive, policy

# BeamZ users configure modes through ModeSpec/ModeData. ``solve_grid`` and its
# Result are the only supported low-level escape hatch; placement contracts and
# numerical implementation models remain internal.
__all__ = [
    "ModeData",
    "ModeSpec",
    "Result",
    "solve_grid",
]


# Keep one module object for both import paths, including old pickles and patches.
for _module in (
    _ordering,
    _scipy,
    _tensor_yee,
    _yee,
    constants,
    solver,
    _sampling,
    discrete,
    fields,
    line,
    plane,
    _bend,
    _cache,
    _symmetry,
    constitutive,
    policy,
):
    _old_path = f"{__name__}.{_module.__name__.rsplit('.', 1)[-1]}"
    _sys.modules[_old_path] = _module
    _TOKEN_MODULES[_module.__name__] = _old_path
