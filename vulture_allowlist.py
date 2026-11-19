"""Intentional dynamic fields and public entry points for Vulture."""

projection_residual
condition_number
plot_mode_field_components
plot_result_field
overlay_simulation_devices
view_simulation_3d
_.discretize
_.add_task
_.cache_spec
_.__path__
_.update_grid
_.auto
_.to_monitor
_.to_source
_.selected_mode
_.world_origin
gaussian_band_pulse
# Standalone grid assembly helpers used by kernels and regional preparation tests.
build_material_coefficients
build_region_materials
attach_material_coefficients
MaterialGrid.from_raster_result
pad_component
ForwardFieldChunkWriter
_.finalize
compute_overlap_gradient_memmap
_.with_objective
_.initial_state
_.density_for_step
_.apply_gradient
compute_overlap_gradient
create_optimization_mask
_.clear_compiled_cache
_.host_checkpointed_value_and_grad
# Modal cache diagnostics are read by regression tests and profiling tools.
_.hits
_.misses
_.memory_estimate
_.show3d
total_conductivity
eps_ex
eps_ey
eps_ez
mu_hx
mu_hy
mu_hz
# CompiledGrid and UpdateCoefficients are populated and read by axis.
CompiledGrid.Hx
CompiledGrid.Hy
CompiledGrid.Hz
MetallicPlan.ex_mask
MetallicPlan.ey_mask
MetallicPlan.ez_mask
MetallicPlan.hx_mask
MetallicPlan.hy_mask
MetallicPlan.hz_mask
sigma_m_hx
sigma_m_hy
sigma_m_hz
h_decay_x
h_sigma_m_x
h_decay_y
h_source_y
h_sigma_m_y
h_decay_z
h_source_z
h_sigma_m_z
UpdateCoefficients.e_decay_x
UpdateCoefficients.e_decay_y
UpdateCoefficients.e_decay_z
e_conductivity_x
e_permittivity_x
e_inverse_diagonal_x
e_conductivity_y
e_permittivity_y
e_inverse_diagonal_y
e_conductivity_z
e_permittivity_z
e_inverse_diagonal_z
_.removed_degenerate_triangles
_.removed_duplicate_triangles
_.removed_unreferenced_vertices
_.winding_or_normals_fixed
_.remaining_issues
_.connected_components
MeshInspection.boundary_edges
MeshInspection.nonmanifold_edges
MeshInspection.inconsistent_edges
MeshInspection.degenerate_triangles
MeshInspection.self_intersections
MeshInspection.topology_is_valid
RectilinearGrid.axis_extent
_.is_uniform
_.is_axis_uniform
_.uniform_spacing
_.coord_to_edge_index
_.cell_volume
_.face_area
_.is_automatic
_.quality_report
_.satisfies_max_scale
maximum_spacing
mean_spacing
worst_pair_index

# functools.singledispatch registrations are reached through lower_source.dispatch().
_lower_custom_source
_lower_gaussian_beam_source
_lower_gaussian_source
_lower_mode_source

# Public native mode-solver fields and methods are consumed by downstream users
# and optional serialization paths, not necessarily by BeamZ itself.
_.component_offsets
_.phase_reference_component
_.from_subpixel_diagonal
_.diagonal_eps
_.to_hdf5
_.from_hdf5
_.n_group
_.dispersion
_.n_eff
_.k_eff
GaussianBeamProfile.propagation_vector
GaussianBeamProfile.magnetic_unit_vector
component_slices_from_cell_bounds

# Public design metadata is consumed by callers and examples outside beamz/.
_.component_name

# The direct GDSFactory workflow is public API exercised by optional consumers.
datum_center
outward_direction
inward_direction
_.port_metadata
ComponentSimulationResults.provenance
_.estimate_resources
_.preview
_.run_sparameters
_.plot_sparameters
_.check_reciprocity
_.check_passivity
_.write_touchstone

# Public inverse-design and plotting entry points are exercised by notebooks
# and downstream callers, outside Vulture's package-only scan.
plot_simulation_permittivity
build_mode_projector
_.plot_eps
_.initial_simulation
_.make_objective_fn
_.eps_values
TopologyDesignRegion.penalty_value
DifferentiableSimulation.prepare_permittivity
DifferentiableSimulation.bind_permittivity_region
OptimizationStep.max_update
_.gradient_norm
_.elapsed_seconds
_.post_process_val
_.schedule_history
_.plot_optimization
get_amps
sum_abs_squared

# CUDA diagnostics are consumed by benchmark scripts; cache fields are serialized.
tuning_report
_.cuda_tuning_policy
_.execution_plan

# Public dispersive-material APIs are used by user code and validation examples.
_.to_spec
_.from_spec
_.lorentz
_.drude
_.magnetized_plasma
_.critical_point
_.from_pole_residue
_.from_complex_permittivity
_.complex_permittivity
_.complex_permeability
_.fold_fast_poles

# singledispatch invokes this registered source compiler.
_lower_plane_wave_source

# Public bundled material metadata and optical constants.
MaterialVariant.license
MaterialVariant.nk_data
MaterialVariant.fit
MaterialVariant.references
MaterialVariant.conditions

# Public modal diagnostics/reference API, exercised by notebooks and tests.
inverse_operator
inverse_magnetic_operator
unresolved_flux
propagation_power
normalized_to
RunTermination.peak_energy
MonitorResults.objective_value

# JAX calls registered pytree protocols dynamically.
tree_flatten
tree_unflatten

# JAX registers the CPML derivative by decorator. ctypes reads the native ABI.
_rounded_derivative_jvp
_.argtypes
_.restype

# Region rasterization is opt-in from examples and external benchmark scripts.
rasterize_regions

# Public diagnostics and CUDA plan fields exported through dataclasses.asdict.
cuda_backend_status
CudaBackendStatus.extension_version
CudaBackendStatus.gpu_devices
CudaBackendStatus.compute_capabilities
SimulationResults.cuda_plan
_.binding
_.state_ownership
_.physics_sha256
_.estimated_ordinary_s
_.estimated_first_solve_s

# Native resource planner keywords and reported plan fields.
_.packed_only
_.minimum_overlap
_.macro_level_stride
_.observation_slots

fused_update_h_lossy_3d_material_metric
component_index_arrays_3d
sample_voxel_grid_at_e_component_3d_centered
curl_e_to_h_3d
curl_e_to_h_3d_metric
curl_h_to_e_3d
curl_h_to_e_3d_metric
tm_xy_curl_e_to_h_2d
tm_xy_curl_e_to_h_2d_metric
tm_xy_curl_h_to_e_2d
tm_xy_curl_h_to_e_2d_metric
te_xy_curl_e_to_h_2d
te_xy_curl_h_to_e_2d

# Standalone validation entry points and diagnostics used by tests and examples.
checkpointed_reference_gradient
CheckpointGradientResult.execution_seconds
run_until_spectra_converge
SpectralCheck.consecutive_passes
SpectralStopResult.efficiency
fit_pencil_tail
PencilFit.dft_tail
PencilFit.holdout_error
