"""Lower discretized simulation requests into immutable execution programs."""

from beamz.design.discretization import MaterialGrid
from beamz.simulation.execute.sharding.placement import build_sharding_plan
from beamz.simulation.model import (
    BoundaryPlan,
    CompiledGrid,
    CompiledProgram,
    CpmlPlan,
    DerivativeMetricPlan,
    DomainSpec,
    MetallicPlan,
    RunConfig,
    RunSpec,
    ShardingPlan,
    SimulationRequest,
    UpdateCoefficients,
)

from .arrays.coefficients import (
    _CUDA_CODEBOOK_CHUNK_CELLS,
    _compact_electric,
    _compile_coefficients,
    _electric_pairs,
    _elide_uniform_grid,
    _elide_zero_conductivity_grid,
    _magnetic_kernel_permeability,
    _pack_below_byte_bound,
    _pack_cuda_coefficient_ids,
    _pack_cuda_lossless_e_coefficients,
    _permeable_h_coefficients,
)
from .assembly import (
    _check_magnetic_cfl,
    _compile_boundary,
    _compile_cpml_plan,
    _compile_derivative_metrics,
    _compile_grid,
    _loop_kind,
    _minimum_material,
    _prepare_compilation,
    _run_fields,
    _vacuum_cfl,
    _validate_media,
    _wavevector,
)
from .program import (
    _MAX_COMPILED_PROGRAMS,
    _PROGRAM_CACHE,
    CompiledProgramKey,
    _cached,
    _lower_program,
    _preparation_key,
    _resolved_setup_device_context,
    clear_program_cache,
    compile_program,
    compile_simulation,
)
from .resources.report import (
    _FIELD_GROUPS,
    _REFERENCED_COEFFICIENTS,
    _add_memory_arrays,
    _compiled_memory_entries,
    _compiled_memory_report,
    _memory_summary,
    simulation_memory_estimate,
)
