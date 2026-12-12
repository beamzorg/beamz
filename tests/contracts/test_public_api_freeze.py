"""Regression guard for the refactor branch's supported import surface."""

from __future__ import annotations

import beamz
import beamz.analysis as analysis
import beamz.design as design
import beamz.devices.modes as modes
import beamz.devices.monitors as monitors
import beamz.devices.sources as sources
import beamz.optimization as optimization
import beamz.simulation as simulation

EXPECTED_EXPORTS = {
    "beamz": (
        "LIGHT_SPEED",
        "VAC_PERMITTIVITY",
        "VAC_PERMEABILITY",
        "EPS_0",
        "MU_0",
        "um",
        "nm",
        "µm",
        "μm",
        "Material",
        "PoleResidue",
        "AnisotropicMedium",
        "TensorPole",
        "GyrotropicPole",
        "fit_nk",
        "fit_nk_vector",
        "material_library",
        "design",
        "optimization",
        "Design",
        "Box",
        "Rectangle",
        "Circle",
        "Ring",
        "CircularBend",
        "Polygon",
        "Taper",
        "Sphere",
        "ModeSource",
        "ModeData",
        "GaussianSource",
        "GaussianBeamSource",
        "PlaneWaveSource",
        "CustomSource",
        "FieldMonitor",
        "FieldRecorder",
        "FluxMonitor",
        "ModeMonitor",
        "Port",
        "ramped_cosine",
        "Simulation",
        "GridSpec",
        "MeshOverride",
        "Grid",
        "RectilinearGrid",
        "AxisGridQuality",
        "GridQualityReport",
        "GaussianPulse",
        "SampledSignal",
        "ModeSpec",
        "inf",
        "MonitorResults",
        "SimulationResults",
        "SimulationRun",
        "SimulationState",
        "AutoTermination",
        "RunProgress",
        "RunTermination",
        "PML",
        "PEC",
        "Absorber",
        "Periodic",
        "Bloch",
        "display_status",
        "create_plain_progress",
        "get_si_scale_and_label",
        "calc_optimal_fdtd_params",
        "dxdt",
        "SParameterResult",
    ),
    "beamz.analysis": (
        "DiffractionOrder",
        "FarField",
        "ProjectedLDOS",
        "RadiationBox",
        "Resonance",
        "RingdownFit",
        "ModeMonitorData",
        "SParameterResult",
        "SourceNormalization",
        "diffraction_orders",
        "dipole_simulation",
        "fit_resonances",
        "mode_data",
        "mode_data_to_dataframe",
        "monitor_dft_component",
        "monitor_flux",
        "monitor_to_xarray",
        "projected_ldos",
        "s_parameters",
        "save_field_video",
        "source_normalization",
        "to_xarray",
    ),
    "beamz.design": (
        "Material",
        "PoleResidue",
        "AnisotropicMedium",
        "TensorPole",
        "GyrotropicPole",
        "fit_nk",
        "fit_nk_vector",
        "Design",
        "MaterialGrid",
        "build_material_grid",
        "Box",
        "Rectangle",
        "Circle",
        "Ring",
        "CircularBend",
        "Polygon",
        "Taper",
        "GridSpec",
        "MeshOverride",
        "Grid",
        "RectilinearGrid",
        "AxisGridQuality",
        "GridQualityReport",
        "ImportedComponent",
        "import_component",
        "import_gds",
        "export_gds",
        "GDSFactorySettings",
        "ComponentSimulationResults",
        "PortMetadata",
        "PreparedComponent",
        "prepare_gdsfactory",
    ),
    "beamz.devices.monitors": (
        "FieldMonitor",
        "FieldRecorder",
        "FluxMonitor",
        "ModeMonitor",
    ),
    "beamz.devices.modes": (
        "ModeData",
        "ModeSpec",
        "Result",
        "solve_grid",
    ),
    "beamz.devices.sources": (
        "ModeSource",
        "ModeSpec",
        "ModeData",
        "GaussianPulse",
        "SampledSignal",
        "GaussianSource",
        "GaussianBeamSource",
        "PlaneWaveSource",
        "CustomSource",
    ),
    "beamz.optimization": (
        "LinearSchedule",
        "OptimizationSchedule",
        "StepSchedule",
        "AdamOptimizer",
        "CustomInitializationSpec",
        "ErosionDilationPenalty",
        "EtchRobustness",
        "FilterProject",
        "MinimumFeaturePenalty",
        "InverseDesign",
        "InverseDesignResult",
        "OptimizationStep",
        "PolygonDesignRegion",
        "RandomInitializationSpec",
        "TopologyDesignRegion",
        "UniformInitializationSpec",
        "utils",
        "ModePower",
        "SoftMinModePower",
        "WeightedObjective",
        "TopologyProblem",
        "TopologyResult",
        "topology",
        "adjoint_memmap",
        "smoothed_heaviside",
        "subpixel_smoothed_projection",
        "density_to_shapely_geometry",
        "shapely_geometry_to_polygons",
        "density_to_polygons",
        "TopologySpec",
        "TopologyState",
    ),
    "beamz.simulation": (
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
    ),
}


def test_supported_module_exports_are_frozen():
    modules = (
        beamz,
        analysis,
        design,
        modes,
        monitors,
        sources,
        optimization,
        simulation,
    )
    for module in modules:
        expected = EXPECTED_EXPORTS[module.__name__]
        assert tuple(module.__all__) == expected
        assert all(hasattr(module, name) for name in expected)


def test_sparameter_touchstone_method_contract():
    """Issue #315 adds a result method without adding module-level exports."""
    import inspect

    assert beamz.SParameterResult is analysis.SParameterResult
    parameters = inspect.signature(beamz.SParameterResult.write_touchstone).parameters
    assert tuple(parameters) == (
        "self",
        "path",
        "port_order",
        "reference_impedance",
        "invalid",
    )
    assert parameters["port_order"].kind == inspect.Parameter.KEYWORD_ONLY
    assert parameters["port_order"].default is None
    assert parameters["reference_impedance"].default == 50.0
    assert parameters["invalid"].default == "raise"


def test_mode_symmetry_is_explicit_public_opt_in():
    default = beamz.ModeSpec()
    requested = modes.ModeSpec(force_symmetry=True)
    assert default.force_symmetry is False
    assert requested.force_symmetry is True
    assert default != requested


def test_mode_padding_is_explicit_public_opt_in():
    assert beamz.ModeSpec().solver_padding_cells == (0, 0)
    assert modes.ModeSpec(solver_padding_cells=0).solver_padding_cells == (0, 0)
    assert modes.ModeSpec(solver_padding_cells=(3, 8)).solver_padding_cells == (3, 8)
