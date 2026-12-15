"""Scan execution, caching, continuation, and runtime placement."""

from time import perf_counter

from beamz.const import EPS_0, MU_0
from beamz.simulation.compile.arrays.boundary_masks import compact_boundary_masks
from beamz.simulation.compile.physics import kernels as update_runtime
from beamz.simulation.compile.resources.memory import cuda_capacity_schedule
from beamz.simulation.execute.sharding import placement as sharding_runtime
from beamz.simulation.model import (
    AutoTermination,
    CompiledProgram,
    RunConfig,
    SimulationState,
    UpdateCoefficients,
    _copy_initial_field,
)
from beamz.simulation.results import (
    MonitorResults,
    RunProgress,
    RunTermination,
    SimulationPerformance,
    SimulationResults,
    SimulationRun,
)
from beamz.simulation.results import observe as monitor_runtime

from .runtime import (
    _compiled_source_launch_powers,
    _decode_monitor_results,
    _execution_arguments,
    _execution_report,
    _ExecutionCache,
    _init_persistent_cache,
    _monitor_inputs,
    _place_state,
    _prepare_execution,
    _ProgramStepper,
    _promoted,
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
    _bounded_steps,
    _BoundedCompileScan,
    _material_scales,
    _observation_clock,
    _runtime_program,
    _scan_layout,
    _scan_schedule,
    _scan_steps,
    _step_context,
    _step_kernel,
    build_scan,
    build_step_context,
    scan_compiler_options,
)
from .schedule import (
    _PROGRESS_CHUNK_COUNT,
    _AdaptiveSchedule,
    _advance_interop,
    _axis_integration_weights,
    _chunk_lengths,
    _compiling,
    _configured_dft_weight_sum,
    _energy_terms,
    _field_diagnostics,
    _integration_widths,
    _monitor_vectors,
    _relative_monitor_change,
    _remaining_source_activity,
    _run_chunks,
    _run_schedule,
    _segments,
    _selected_monitors,
    _source_residual,
    execute_simulation,
    run_until_terminated,
)
from .step import (
    SOURCE_PHASE_COMPONENTS,
    ScanResult,
    SourceBatchMap,
    _add_source_slab,
    _apply_batched_slabs,
    _apply_specs,
    _known_primal,
    _known_primal_backward,
    _known_primal_forward,
    apply_source_phase,
    compiled_source_batches,
    constrain_phase,
    forward_step,
)
