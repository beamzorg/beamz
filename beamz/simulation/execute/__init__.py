"""Scan execution, caching, continuation, and runtime placement."""

from beamz._cache_tokens import _register_split
from beamz.const import EPS_0, MU_0

from ..compile.physics import kernels as update_runtime
from ..results import observe as monitor_runtime
from . import runtime, scan, schedule, step
from .runtime import (
    _run_results,
    build_program_scan,
    clear_execution_cache,
    compiled_xla_memory_analysis,
    cuda_schedule_report,
    execution_cache,
    initial_program_state,
    program_is_compiled,
    run_program,
    runtime_inputs,
    step_program,
)
from .scan import (
    CUDA_GRAPH_MAX_STEPS,
    _step_kernel,
    build_scan,
    build_step_context,
    scan_compiler_options,
)
from .schedule import (
    _PROGRESS_CHUNK_COUNT,
    _axis_integration_weights,
    _chunk_lengths,
    _integration_widths,
    _run_schedule,
    _segments,
    execute_simulation,
    run_until_terminated,
)
from .sharding import placement as sharding_runtime
from .step import (
    SOURCE_PHASE_COMPONENTS,
    ScanResult,
    SourceBatchMap,
    apply_source_phase,
    compiled_source_batches,
    constrain_phase,
    forward_step,
)

_register_split(__name__, runtime, scan, schedule, step)
