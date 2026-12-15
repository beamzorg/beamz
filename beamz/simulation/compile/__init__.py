"""Lower discretized simulation requests into immutable execution programs."""

from beamz._cache_tokens import _register_split

from ..execute.sharding.placement import (
    lower_compiled_arrays,
    lower_derivative_metrics,
    sharding_cache_token,
)
from . import assembly, program
from .arrays import coefficients
from .arrays.coefficients import (
    _CUDA_CODEBOOK_CHUNK_CELLS,
    _elide_uniform_grid,
    _pack_cuda_lossless_e_coefficients,
)
from .program import (
    _MAX_COMPILED_PROGRAMS,
    _PROGRAM_CACHE,
    CompiledProgramKey,
    _cached,
    _resolved_setup_device_context,
    build_sharding_plan,
    clear_program_cache,
    compile_program,
    compile_simulation,
)
from .resources import report
from .resources.report import (
    _FIELD_GROUPS,
    _REFERENCED_COEFFICIENTS,
    simulation_memory_estimate,
)

_register_split(__name__, assembly, coefficients, program, report)
