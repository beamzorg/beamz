from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from beamz import GaussianPulse, ModeSource, ModeSpec, RectilinearGrid, SampledSignal
from beamz.devices.modes.discrete import DiscreteMode
from beamz.devices.sources import compiler as source_compiler
from beamz.devices.sources import mode_launch as mode_launch_module
from beamz.devices.sources.compiler import (
    _profile_launch_scale,
    compile_source_specs,
)
from beamz.devices.sources.mode_launch import (
    Mode3DLaunchPlan,
    _launch_amplitude_scale,
    _launch_power_diagnostics_3d,
    plan_mode_source_launch,
)
from beamz.devices.sources.planar_tfsf import ModeSource3DResidual
from beamz.devices.sources.solve import mode_plane_context
from beamz.devices.sources.specs import FieldProfile3D
from beamz.devices.sources.time import (
    chebyshev_frequency_nodes,
    sample_source_waveforms,
)
from beamz.lattice import component_coordinates_rectilinear, component_shapes
from beamz.simulation.observe import source_normalization as _source_normalization
from tests.utils import compiled_grid

ROOT = Path(__file__).resolve().parents[2]


def test_lossless_host_phasor_matches_both_compiled_half_steps(monkeypatch):
    from beamz.devices.sources import planar_tfsf as incident
    from tests.jax_compat import enable_x64

    rng = np.random.default_rng(42)
    resolution, dt = 37e-9, 6.7e-17
    shapes = component_shapes((12, 9, 14))
    state = {
        name: (rng.normal(size=s) + 1j * rng.normal(size=s)).astype(np.complex64)
        for name, s in shapes.items()
    }
    fields = SimpleNamespace(boundaries=())
    for axis in "xyz":
        es, hs = shapes["E" + axis], shapes["H" + axis]
        setattr(fields, "sigma_m_h" + axis, np.zeros(hs, np.float32))
        setattr(fields, "sig_" + axis, np.zeros(es, np.float32))
        setattr(fields, "eps_" + axis, rng.uniform(1, 12, size=es).astype(np.float32))
        setattr(fields, "region_" + axis, (slice(None),) * 3)

    def run():
        h = incident.advance_incident_h_3d(fields, state, dt, resolution=resolution)
        e = incident.advance_incident_e_3d(fields, state, h, dt, resolution=resolution)
        return {**h, **e}

    with enable_x64(False):
        assert incident._host_incident_state(state.values())
        actual = run()
        monkeypatch.setattr(incident, "_host_incident_state", lambda values: False)
        expected = run()
    for name in actual:
        np.testing.assert_allclose(actual[name], expected[name], rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("axis", ("x", "y", "z"))
@pytest.mark.parametrize("direction", (-1, 1))
@pytest.mark.parametrize("position", (0.4, 0.45, 0.427))
@pytest.mark.parametrize("stretched", (False, True))
def test_launch_power_matches_independently_interpolated_flux(
    monkeypatch, axis, direction, position, stretched
):
    """Launch calibration must match direct E/H interpolation and integration.

    The independent oracle uses NumPy interpolation of analytic native waves,
    rather than the source diagnostic or modal transfer helper.
    """
    edges = np.linspace(0, 1, 11)
    normal = (
        np.array([0, 0.08, 0.19, 0.31, 0.44, 0.59, 0.72, 0.84, 0.93, 1])
        if stretched
        else edges
    )
    grid = RectilinearGrid(*(normal if a == axis else edges for a in "xyz"))
    shape = tuple(len(grid.axis_edges(a)) - 1 for a in ("z", "y", "x"))
    shapes = component_shapes(shape)
    fields = SimpleNamespace(
        permittivity=np.ones(shape),
        geometry=grid if stretched else None,
        **{name: np.zeros(size) for name, size in shapes.items()},
    )
    normal_index = {"x": 2, "y": 1, "z": 0}[axis]
    electric, magnetic = {"x": ("Ey", "Hz"), "y": ("Ez", "Hx"), "z": ("Ex", "Hy")}[axis]
    components, indices = {}, {}
    for name, size in shapes.items():
        index = [slice(None)] * 3
        index[normal_index] = 4
        indices[name] = tuple(index)
        transverse = tuple(n for i, n in enumerate(size) if i != normal_index)
        amplitude = 2 if name == electric else direction * 3 if name == magnetic else 0
        components[name] = np.full(transverse, amplitude, dtype=complex)
    source = ModeSource(
        center=tuple(position if a == axis else 0.5 for a in "xyz"),
        size=tuple(0 if a == axis else 0.4 for a in "xyz"),
        direction="+" if direction > 0 else "-",
        source_time=GaussianPulse(freq0=1, fwidth=0.1),
    )
    profile = FieldProfile3D(
        components=components,
        indices=indices,
        axis=axis,
        direction_sign=direction,
        omega=2 * np.pi,
        k_axis=direction * 5.8,
        phase_ref_coord=0.5,
        phase_plane_coord=position,
        grid=grid if stretched else None,
    )
    # Construct the oracle on the actual native Yee supports, independently of
    # the launch planner's phase-reference representation.
    state = {}
    for name, size in shapes.items():
        coordinates = component_coordinates_rectilinear(name, grid)[axis]
        normal_shape = [1, 1, 1]
        normal_shape[normal_index] = len(coordinates)
        amplitude = 2 if name == electric else direction * 3 if name == magnetic else 0
        values = amplitude * np.exp(-1j * direction * 5.8 * (coordinates - position))
        state[name] = np.broadcast_to(values.reshape(normal_shape), size)
    monkeypatch.setattr(
        mode_launch_module.planar_tfsf,
        "build_incident_3d_phasor_state",
        lambda *args, **kwargs: state,
    )
    power = mode_launch_module._yee_plane_power_3d(
        source, profile, fields, resolution=0.1
    )
    sampled = {}
    for name, amplitude in ((electric, 2), (magnetic, direction * 3)):
        x = component_coordinates_rectilinear(name, grid)[axis]
        wave = amplitude * np.exp(-1j * direction * 5.8 * (x - position))
        sampled[name] = np.interp(position, x, wave)
    expected = (
        direction
        * 0.5
        * np.real(sampled[electric] * np.conj(sampled[magnetic]))
        * 0.4**2
    )
    assert power == pytest.approx(expected, rel=2e-6)


def _uniform_3d_fields(shape=(5, 5, 6), resolution=1.0):
    fields = compiled_grid(
        permittivity=np.ones(shape, dtype=np.float32) * 2.25,
        conductivity=np.zeros(shape, dtype=np.float32),
        permeability=np.ones(shape, dtype=np.float32),
        resolution=resolution,
    )
    fields.boundaries = []
    return fields


def _direct_yee_2d_fields(shape, *, resolution=1.0):
    fields = compiled_grid(
        permittivity=np.ones(shape, dtype=np.float32) * 2.25,
        conductivity=np.zeros(shape, dtype=np.float32),
        permeability=np.ones(shape, dtype=np.float32),
        resolution=resolution,
    )
    yee_materials = {"eps_z": np.ones(tuple(value + 1 for value in shape))}
    fields.material_grid = replace(
        fields.material_grid,
        yee_materials=yee_materials,
        smoothing="farjadpour_diagonal",
    )
    return fields


def _full_tensor_2d_fields(shape, *, resolution=1.0):
    fields = _direct_yee_2d_fields(shape, resolution=resolution)
    support_shape = fields.material_grid.yee_materials["eps_z"].shape
    tensor = np.zeros((6, *support_shape), dtype=np.float32)
    tensor[:3] = 2.25
    tensor[3] = 0.1
    fields.material_grid = replace(
        fields.material_grid,
        yee_tensors={"eps_z": tensor},
        smoothing="farjadpour_full",
    )
    return fields


def _mode_source(**overrides):
    source_time = overrides.pop(
        "source_time", GaussianPulse(freq0=2.0e14, fwidth=2.0e13)
    )
    signal = overrides.pop("signal", None)
    profile_frequencies = overrides.pop("profile_frequencies", None)
    if source_time is None:
        source_time = SampledSignal(
            np.ones(8) if signal is None else signal,
            dt=1e-16,
            freq0=2.0e14,
        )
    mode_spec = ModeSpec(
        num_freqs=1 if profile_frequencies is None else len(profile_frequencies),
        polarization="te",
    )
    kwargs = dict(
        center=(2.5, 2.5, 2.5),
        size=(0.0, 2.0, 2.0),
        source_time=source_time,
        direction="+",
        mode_spec=mode_spec,
    )
    kwargs.update(overrides)
    return ModeSource(**kwargs)


def _fake_discrete_mode():
    profile = np.ones((2, 2), dtype=np.complex128)
    profiles = {"Ey": profile, "Hz": profile}
    return DiscreteMode(
        neff=1.5 + 0.0j,
        profiles=profiles,
        backward_profiles={"Ey": profile.copy(), "Hz": -profile},
        component_indices={
            "Ey": (slice(1, 3), slice(1, 3), 1),
            "Hz": (slice(1, 3), slice(1, 3), 1),
        },
        axis="x",
        direction="+x",
        transverse_axes=("z", "y"),
        phase_reference_component="Hz",
        phase_reference_coord=1.5,
        phase_plane_coord=1.5,
        k_num_axis=2.0,
        power_scale=1.0,
        diagnostics={},
    )


def test_mode_source_frequency_nodes_cover_tidy_style_band():
    freq0 = 2.0e14
    fwidth = 0.1 * freq0

    nodes = chebyshev_frequency_nodes(freq0, fwidth, 7)

    half_span = 1.5 * fwidth * np.cos(np.pi / 14.0)
    assert nodes[0] == pytest.approx(freq0 - half_span)
    assert nodes[-1] == pytest.approx(freq0 + half_span)


@pytest.mark.parametrize("force_symmetry", [False, True])
def test_mode_launch_planner_consumes_native_discrete_mode(monkeypatch, force_symmetry):
    fields = _uniform_3d_fields()
    source = _mode_source()
    source = replace(
        source, mode_spec=replace(source.mode_spec, force_symmetry=force_symmetry)
    )
    before = dict(source.__dict__)
    seen = {}

    def fake_solve_beamz_mode(spec):
        seen.update(vars(spec))
        return _fake_discrete_mode()

    monkeypatch.setattr(mode_launch_module, "solve_beamz_mode", fake_solve_beamz_mode)

    plan = plan_mode_source_launch(source, fields, resolution=1.0, dt=1e-15)

    assert isinstance(plan, Mode3DLaunchPlan)
    assert {res.component for res in plan.residuals} == {"Ey", "Hz"}
    assert seen["force_symmetry"] is force_symmetry
    for name, values in _fake_discrete_mode().profiles.items():
        np.testing.assert_array_equal(plan.field_profile.components[name], values)
    assert seen["axis"] == "x"
    assert seen["direction"] == "+x"
    assert seen["solver_direction"] == "+x"
    assert seen["polarization"] == "te"
    assert source.__dict__ == before
    for removed_attr in (
        "_initialized",
        "_discrete_mode",
        "_Ey_profile",
        "_Hz_profile",
    ):
        assert not hasattr(source, removed_attr)


def test_mode_launch_receives_same_diagonal_tensor_material_view(monkeypatch):
    fields = _uniform_3d_fields()
    shape = fields.permittivity.shape
    epsilon = np.stack(
        [
            np.full(shape, value, dtype=np.float32)
            for value in (2.0, 3.0, 4.0, 0.0, 0.0, 0.0)
        ]
    )
    mu = np.stack(
        [
            np.full(shape, value, dtype=np.float32)
            for value in (1.0, 1.0, 1.0, 0.0, 0.0, 0.0)
        ]
    )
    fields.material_grid = replace(
        fields.material_grid,
        tensors={"epsilon": epsilon, "mu": mu},
    )
    seen = {}

    def fake_solve(spec):
        seen.update(vars(spec))
        return _fake_discrete_mode()

    monkeypatch.setattr(mode_launch_module, "solve_beamz_mode", fake_solve)
    plan_mode_source_launch(_mode_source(), fields, resolution=1.0, dt=1e-15)

    assert set(seen["diagonal_permittivity"]) == {"xx", "yy", "zz"}
    assert np.all(seen["diagonal_permittivity"]["xx"] == 2.0)
    assert np.all(seen["diagonal_permittivity"]["yy"] == 3.0)
    assert np.all(seen["diagonal_permittivity"]["zz"] == 4.0)


def test_3d_mode_launch_receives_direct_yee_material_view(monkeypatch):
    fields = _uniform_3d_fields()
    shapes = component_shapes(fields.material_grid.shape)
    yee_materials = {
        name: np.full(shapes[component], value)
        for name, component, value in (
            ("eps_x", "Ex", 2.0),
            ("eps_y", "Ey", 3.0),
            ("eps_z", "Ez", 4.0),
            ("mu_hx", "Hx", 1.0),
            ("mu_hy", "Hy", 1.0),
            ("mu_hz", "Hz", 1.0),
        )
    }
    fields.material_grid = replace(
        fields.material_grid,
        yee_materials=yee_materials,
        smoothing="farjadpour_diagonal",
    )
    seen = {}

    def fake_solve(spec):
        seen.update(vars(spec))
        return _fake_discrete_mode()

    monkeypatch.setattr(mode_launch_module, "solve_beamz_mode", fake_solve)
    plan_mode_source_launch(_mode_source(), fields, resolution=1.0, dt=1e-15)

    assert np.all(seen["component_permittivity"]["Ex"] == 2.0)
    assert np.all(seen["component_permittivity"]["Ey"] == 3.0)
    assert np.all(seen["component_permittivity"]["Ez"] == 4.0)


def test_mode_launch_rejects_conductive_material_profile():
    fields = _uniform_3d_fields()
    fields.conductivity = np.full(fields.permittivity.shape, 0.1)

    with pytest.raises(ValueError, match="conductive material"):
        plan_mode_source_launch(_mode_source(), fields, resolution=1.0, dt=1e-15)


def test_2d_mode_launch_rejects_full_off_diagonal_materials():
    fields = _full_tensor_2d_fields((5, 6))
    source = _mode_source(mode_spec=ModeSpec(polarization="tm"))

    with pytest.raises(ValueError, match="full off-diagonal"):
        plan_mode_source_launch(source, fields, resolution=1.0, dt=1e-15)


def test_2d_te_mode_launch_uses_te_solver_and_te_yee_components(monkeypatch):
    fields = compiled_grid(
        permittivity=np.ones((7, 8), dtype=np.float32) * 2.25,
        conductivity=np.zeros((7, 8), dtype=np.float32),
        permeability=np.ones((7, 8), dtype=np.float32),
        resolution=1.0,
        polarization="te",
    )
    source = _mode_source(
        center=(3.0, 3.0, 0.0),
        size=(0.0, 4.0, 1.0),
        mode_spec=ModeSpec(polarization=None),
    )
    seen = {}

    def fake_solve_modes(**kwargs):
        seen.update(kwargs)
        count = np.asarray(kwargs["eps"]).size
        e = np.zeros((1, 3, count), dtype=np.complex128)
        h = np.zeros_like(e)
        e[0, 1] = 2.0
        h[0, 2] = 1.0
        return np.asarray([1.5]), e, h, None

    monkeypatch.setattr(mode_launch_module, "solve_modes", fake_solve_modes)
    plan = plan_mode_source_launch(source, fields, resolution=1.0, dt=1e-15)

    assert {entry.component for entry in plan.entries} == {"Ey", "Hz"}
    assert seen["filter_pol"] == "te"
    assert seen["grid_edges"] is None
    assert plan.normal_spacing is None


def test_2d_mode_source_rejects_polarization_mismatch():
    fields = compiled_grid(
        permittivity=np.ones((7, 8), dtype=np.float32),
        conductivity=np.zeros((7, 8), dtype=np.float32),
        permeability=np.ones((7, 8), dtype=np.float32),
        resolution=1.0,
        polarization="te",
    )
    source = _mode_source(mode_spec=ModeSpec(polarization="tm"))

    with pytest.raises(ValueError, match="does not match"):
        plan_mode_source_launch(source, fields, resolution=1.0, dt=1e-15)


def test_public_mode_solve_rejects_full_off_diagonal_materials():
    fields = _full_tensor_2d_fields((5, 6))
    simulation = SimpleNamespace(fields=fields, resolution=1.0)
    plane = SimpleNamespace(
        center=(2.5, 2.5, 2.5),
        size=(0.0, 2.0, 2.0),
        axis="x",
    )

    with pytest.raises(ValueError, match="full off-diagonal"):
        mode_plane_context(simulation=simulation, plane=plane)


def test_public_mode_solve_rejects_conductive_materials():
    fields = compiled_grid(
        permittivity=np.ones((5, 6)),
        conductivity=np.ones((5, 6)),
        permeability=np.ones((5, 6)),
        resolution=1.0,
    )
    simulation = SimpleNamespace(
        fields=fields,
        resolution=1.0,
        design=SimpleNamespace(width=6.0, height=5.0, depth=0.0),
    )
    plane = SimpleNamespace(center=(2.5, 2.5, 2.5), size=(0.0, 2.0, 2.0))

    with pytest.raises(ValueError, match="conductive material"):
        mode_plane_context(simulation=simulation, plane=plane)


def test_mode_launch_recomputes_nonfinite_discrete_wave_number(monkeypatch):
    mode = replace(_fake_discrete_mode(), k_num_axis=np.nan)
    calls = []
    monkeypatch.setattr(
        mode_launch_module,
        "solve_mode_plane_3d",
        lambda *_args, **_kwargs: mode,
    )
    monkeypatch.setattr(
        mode_launch_module,
        "_numeric_wave_number",
        lambda *args: calls.append(args) or 3.0,
    )

    plan = plan_mode_source_launch(
        _mode_source(),
        _uniform_3d_fields(),
        resolution=1.0,
        dt=1e-15,
    )

    assert isinstance(plan, Mode3DLaunchPlan)
    assert len(calls) == 1


def test_project_packages_the_native_solver_without_external_micromode():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    lockfile = (ROOT / "uv.lock").read_text(encoding="utf-8")

    assert '"micromode' not in pyproject
    assert 'name = "micromode"' not in lockfile
    assert "mode-io" not in pyproject
    assert "h5py" not in pyproject


def test_mode_source_compile_is_deterministic_and_does_not_mutate_source(monkeypatch):
    fields = _uniform_3d_fields()
    source = _mode_source(
        source_time=GaussianPulse(freq0=2.0e14, fwidth=2.0e13),
        signal=None,
        profile_frequencies=np.asarray([1.9e14, 2.1e14], dtype=float),
    )
    before = dict(source.__dict__)
    calls = []

    def fake_plan_mode_source_launch(profile_source, fields_arg, *, resolution, dt):
        del fields_arg, resolution, dt
        calls.append(float(profile_source.frequency))
        residual = ModeSource3DResidual(
            component="Hz",
            timing="h",
            index=(slice(1, 3), slice(1, 3), slice(1, 2)),
            residual=np.ones((2, 2, 1), dtype=np.complex128)
            * (1.0 / float(profile_source.frequency)),
        )
        return Mode3DLaunchPlan((residual,))

    monkeypatch.setattr(
        source_compiler,
        "plan_mode_source_launch",
        fake_plan_mode_source_launch,
    )

    first = compile_source_specs(
        (source,),
        fields,
        dt=1e-15,
        resolution=1.0,
        num_steps=6,
        t0=0.0,
        total_steps=6,
    )
    second = compile_source_specs(
        (source,),
        fields,
        dt=1e-15,
        resolution=1.0,
        num_steps=6,
        t0=0.0,
        total_steps=6,
    )

    assert source.__dict__ == before
    assert len(first) == len(second) == 2
    assert len(calls) == 4
    for lhs, rhs in zip(first, second, strict=True):
        assert lhs.component == rhs.component == "Hz"
        assert lhs.timing == rhs.timing == "h"
        np.testing.assert_allclose(np.asarray(lhs.coeff), np.asarray(rhs.coeff))
        np.testing.assert_allclose(np.asarray(lhs.waveform), np.asarray(rhs.waveform))


def test_mode_source_flux_normalization_uses_waveform_only():
    fields = _uniform_3d_fields()
    freq0 = 2.0e14
    freqs = np.asarray([freq0, 1.05 * freq0], dtype=float)
    source = _mode_source(
        source_time=GaussianPulse(freq0=freq0, fwidth=0.1 * freq0),
        signal=None,
    )
    before = dict(source.__dict__)

    normalization = _source_normalization(
        [source],
        freqs,
        fields=fields,
        dt=1e-15,
    )
    assert normalization is not None

    expected = source.source_spectrum(freqs, normalize=True)
    np.testing.assert_allclose(normalization.field_amplitude_norm, expected)
    assert normalization.launch_power_ratio is None
    assert source.__dict__ == before


def test_sampled_mode_source_normalization_does_not_replan_launch(monkeypatch):
    fields = _uniform_3d_fields()
    freqs = np.asarray([2.0e14, 2.1e14], dtype=float)
    source = _mode_source(signal=np.ones(8, dtype=float), source_time=None)
    before = dict(source.__dict__)
    calls = []

    def fake_plan_mode_source_launch(profile_source, fields_arg, *, resolution, dt):
        calls.append((profile_source, fields_arg, resolution, dt))
        return Mode3DLaunchPlan((), launch_power_ratio=1.44)

    monkeypatch.setattr(
        mode_launch_module,
        "plan_mode_source_launch",
        fake_plan_mode_source_launch,
    )

    normalization = _source_normalization(
        [source],
        freqs,
        time=np.arange(8, dtype=float),
        fields=fields,
        dt=1e-15,
    )
    assert normalization is not None

    assert normalization.launch_power_ratio is None
    assert calls == []
    assert source.__dict__ == before


def test_mode_launch_amplitude_scale_normalizes_measured_launch_power():
    assert _launch_amplitude_scale(0.25) == pytest.approx(2.0)
    assert _launch_amplitude_scale(4.0) == pytest.approx(0.5)
    assert _launch_amplitude_scale(None) == pytest.approx(1.0)
    assert _launch_amplitude_scale(0.0) == pytest.approx(1.0)


def test_launch_diagnostics_fall_back_to_mode_profile_power_contract():
    fields = _uniform_3d_fields()
    source = _mode_source(power=2.0)
    profile = np.ones((2, 2), dtype=np.complex128)
    field_profile = FieldProfile3D(
        components={"Ey": profile, "Hz": profile},
        indices={
            "Ey": (slice(1, 3), slice(1, 3), 1),
            "Hz": (slice(1, 3), slice(1, 3), 1),
        },
        axis="x",
        direction_sign=1.0,
        omega=2.0,
        k_axis=1.0,
        phase_ref_coord=1.5,
        phase_plane_coord=1.5,
        power_weights={"Ey": np.ones((2, 2))},
    )

    ratio, power = _launch_power_diagnostics_3d(
        source,
        field_profile,
        (),
        fields,
        resolution=1.0,
        dt=0.1,
        context=None,
        masked_state={},
    )

    assert power == pytest.approx(2.0)
    assert ratio == pytest.approx(1.0)


def test_launch_diagnostics_prefer_reconstructed_yee_plane_power(monkeypatch):
    fields = _uniform_3d_fields()
    source = _mode_source(power=2.0)
    profile = np.ones((2, 2), dtype=np.complex128)
    field_profile = FieldProfile3D(
        components={"Ey": profile, "Hz": profile},
        indices={
            "Ey": (slice(1, 3), slice(1, 3), 1),
            "Hz": (slice(1, 3), slice(1, 3), 1),
        },
        axis="x",
        direction_sign=1.0,
        omega=2.0,
        k_axis=1.0,
        phase_ref_coord=1.5,
        phase_plane_coord=1.5,
        power_weights={"Ey": np.ones((2, 2))},
    )
    residual = ModeSource3DResidual(
        component="Ey",
        timing="pre_e",
        index=(slice(1, 3), slice(1, 3), 1),
        residual=profile,
    )
    state = {"Ey": np.ones_like(fields.Ey)}

    def deembed(profile, masked, fields, *, residuals, **kwargs):
        assert masked is state
        assert residuals == (residual,)
        return field_profile.components

    monkeypatch.setattr(
        mode_launch_module.planar_tfsf, "deembed_3d_phasor_profiles", deembed
    )
    monkeypatch.setattr(
        mode_launch_module,
        "_yee_plane_power_3d",
        lambda *args, **kwargs: 2.5,
    )

    ratio, power = _launch_power_diagnostics_3d(
        source,
        field_profile,
        (residual,),
        fields,
        resolution=1.0,
        dt=0.1,
        context=None,
        masked_state=state,
    )

    assert power == pytest.approx(2.5)
    assert ratio == pytest.approx(1.25)


def test_mode_launch_plan_reports_scaled_net_launched_power():
    plan = Mode3DLaunchPlan(
        (),
        launch_amplitude_scale=0.9,
        unscaled_launched_power=1.2,
    )

    assert plan.launched_power == pytest.approx(1.2 * 0.9**2)


def test_broadband_launch_scales_normalize_every_profile_node():
    ratios = np.asarray([1.0, 4.0, 9.0])
    plans = [
        SimpleNamespace(launch_power_ratio=ratio, launch_amplitude_scale=1.0)
        for ratio in ratios
    ]

    scales = np.asarray([_profile_launch_scale(plan) for plan in plans])

    np.testing.assert_allclose(scales, [1.0, 0.5, 1.0 / 3.0])
    np.testing.assert_allclose(ratios * scales**2, np.ones_like(ratios))
    assert scales[1] == pytest.approx(_launch_amplitude_scale(ratios[1]))
    assert _profile_launch_scale(plans[1], normalize=False) == 1.0


def test_multifrequency_source_normalization_uses_requested_waveform(monkeypatch):
    fields = _uniform_3d_fields()
    freq0 = 2.0e14
    fwidth = 0.1 * freq0
    freqs = np.asarray([0.95 * freq0, freq0, 1.05 * freq0], dtype=float)
    nodes = np.asarray([0.9 * freq0, freq0, 1.1 * freq0], dtype=float)
    time = np.arange(4096, dtype=float) * 1e-16
    source = _mode_source(
        source_time=GaussianPulse(freq0=freq0, fwidth=fwidth),
        signal=None,
        profile_frequencies=nodes,
    )

    def fake_plan_mode_source_launch(profile_source, fields_arg, *, resolution, dt):
        raise AssertionError("source-time result normalization must not re-plan launch")

    monkeypatch.setattr(
        mode_launch_module,
        "plan_mode_source_launch",
        fake_plan_mode_source_launch,
    )

    normalization = _source_normalization(
        [source],
        freqs,
        time=time,
        fields=fields,
        dt=1e-16,
    )

    assert normalization is not None
    signal, quadrature = sample_source_waveforms(
        source.source_time,
        t0=float(time[0]),
        dt=1e-16,
        num_steps=time.size,
        total_steps=time.size,
    )
    del quadrature
    expected_signal = np.asarray(signal, dtype=float)
    phase = np.exp(1j * 2.0 * np.pi * time[:, None] * freqs[None, :])
    expected = (2.0 / time.size) * np.sum(expected_signal[:, None] * phase, axis=0)

    np.testing.assert_allclose(normalization.field_amplitude_norm, expected)


def test_mode_source_compile_applies_launch_amplitude_scale(monkeypatch):
    fields = _uniform_3d_fields()
    source = _mode_source(
        source_time=GaussianPulse(freq0=2.0e14, fwidth=2.0e13),
        signal=None,
    )
    before = dict(source.__dict__)

    residual = ModeSource3DResidual(
        component="Hz",
        timing="h",
        index=(slice(1, 3), slice(1, 3), slice(1, 2)),
        residual=np.ones((2, 2, 1), dtype=np.complex128),
    )

    def fake_plan_mode_source_launch(profile_source, fields_arg, *, resolution, dt):
        del profile_source, fields_arg, resolution, dt
        return Mode3DLaunchPlan(
            (residual,),
            launch_power_ratio=1.44,
            launch_amplitude_scale=1.2,
            unscaled_launched_power=0.8,
        )

    monkeypatch.setattr(
        source_compiler,
        "plan_mode_source_launch",
        fake_plan_mode_source_launch,
    )

    specs = compile_source_specs(
        (source,),
        fields,
        dt=1e-15,
        resolution=1.0,
        num_steps=6,
        t0=0.0,
        total_steps=6,
    )

    assert len(specs) == 1
    np.testing.assert_allclose(
        np.asarray(specs[0].coeff),
        np.full((2, 2, 1), 1.2),
    )
    assert specs[0].source_index == 0
    assert specs[0].launched_power == pytest.approx(0.8 * 1.2**2)
    assert source.__dict__ == before


def test_mode_source_compile_accepts_reload_equivalent_3d_launch_plan(monkeypatch):
    fields = _uniform_3d_fields()
    source = _mode_source(
        source_time=GaussianPulse(freq0=2.0e14, fwidth=2.0e13),
        signal=None,
    )
    residual = ModeSource3DResidual(
        component="Hz",
        timing="h",
        index=(slice(1, 3), slice(1, 3), slice(1, 2)),
        residual=np.ones((2, 2, 1), dtype=np.complex128),
    )

    def fake_plan_mode_source_launch(profile_source, fields_arg, *, resolution, dt):
        del profile_source, fields_arg, resolution, dt
        return SimpleNamespace(
            residuals=(residual,),
            launch_amplitude_scale=1.2,
        )

    monkeypatch.setattr(
        source_compiler,
        "plan_mode_source_launch",
        fake_plan_mode_source_launch,
    )

    specs = compile_source_specs(
        (source,),
        fields,
        dt=1e-15,
        resolution=1.0,
        num_steps=6,
        t0=0.0,
        total_steps=6,
    )

    assert len(specs) == 1
    np.testing.assert_allclose(
        np.asarray(specs[0].coeff),
        np.full((2, 2, 1), 1.2),
    )


def test_mode_source_rejects_removed_runtime_launch_attributes():
    with pytest.raises(TypeError, match="unexpected keyword"):
        ModeSource(
            center=(0.0, 0.0, 0.0),
            size=(0.0, 1.0, 1.0),
            source_time=GaussianPulse(freq0=2e14, fwidth=2e13),
            direction="+",
            _initialized=True,
        )


@pytest.mark.parametrize("direction", ("+", "-"))
def test_guided_3d_launch_is_equivalent_under_xy_reflection(direction):
    """Y-directed modes must share x-directed Yee refinement and H handedness."""
    dx = 100e-9
    epsilon = np.ones((24, 20, 24), dtype=np.float32)
    epsilon[10:14, 8:12, :] = 4.0
    frequency = 299_792_458.0 / 1e-6
    dt = 0.8 * dx / (299_792_458.0 * np.sqrt(3))
    plans = []
    for _axis, material, center, size in (
        ("x", epsilon, (0.7e-6, 1e-6, 1.2e-6), (0.0, 1e-6, 1e-6)),
        ("y", epsilon.swapaxes(1, 2), (1e-6, 0.7e-6, 1.2e-6), (1e-6, 0.0, 1e-6)),
    ):
        fields = compiled_grid(
            permittivity=material,
            conductivity=np.zeros_like(material),
            permeability=np.ones_like(material),
            resolution=dx,
        )
        source = ModeSource(
            center=center,
            size=size,
            direction=direction,
            mode_spec=ModeSpec(polarization="te"),
            source_time=GaussianPulse(freq0=frequency, fwidth=frequency / 10),
        )
        plans.append(plan_mode_source_launch(source, fields, resolution=dx, dt=dt))
    x_plan, y_plan = plans
    assert isinstance(x_plan, Mode3DLaunchPlan)
    assert isinstance(y_plan, Mode3DLaunchPlan)
    x_profile, y_profile = x_plan.field_profile, y_plan.field_profile
    assert x_profile is not None and y_profile is not None
    rename = {"x": "y", "y": "x", "z": "z"}
    for name, values in x_profile.components.items():
        counterpart = name[0] + rename[name[1]]
        # Reflection reverses axial H, and dominant-H-positive gauging adds
        # one global minus sign: E changes sign while H retains its sign.
        sign = -1 if name.startswith("E") else 1
        np.testing.assert_allclose(
            y_profile.components[counterpart],
            sign * values,
            rtol=2e-5,
            atol=1e-5,
        )
        index = x_profile.indices[name]
        assert y_profile.indices[counterpart] == (index[0], index[2], index[1])
    np.testing.assert_allclose(x_profile.k_axis, y_profile.k_axis, rtol=1e-6)
    np.testing.assert_allclose(
        x_plan.launch_amplitude_scale,
        y_plan.launch_amplitude_scale,
        rtol=2e-5,
    )


@pytest.mark.parametrize("axis", ("x", "y", "z"))
@pytest.mark.parametrize("direction", (-1, 1))
@pytest.mark.parametrize("plane", (2, 25, "upper"))
@pytest.mark.parametrize(
    "grid_kind", ("uniform", "graded", "uniform-crop", "anisotropic_uniform")
)
def test_local_launch_power_matches_dense_yee_diagnostic(
    monkeypatch, axis, direction, plane, grid_kind
):
    """Cropping must preserve staggering, launch direction, and outer Yee edges."""
    fields = _uniform_3d_fields(shape=(48, 52, 56))
    normal = {"x": 2, "y": 1, "z": 0}[axis]
    if plane == "upper":
        plane = fields.permittivity.shape[normal] - 2
    center_indices = [28, 26, 24]
    center_indices[2 - normal] = plane
    center = [float(i) for i in center_indices]
    center[2 - normal] = plane + 0.5
    grid = None
    if grid_kind != "uniform":
        edges = []
        for count, origin in zip((56, 52, 48), (-3.0, 1.25, -2.0), strict=True):
            widths = np.ones(count)
            if grid_kind == "graded":
                widths += 0.15 * np.sin(np.linspace(0.0, 3.0, count))
            elif grid_kind == "uniform-crop":
                widths[:3] = 0.8
                widths[-3:] = 1.2
            else:
                widths *= {56: 1.0, 52: 1.25, 48: 0.75}[count]
            edges.append(origin + np.r_[0.0, np.cumsum(widths)])
        grid = RectilinearGrid(*edges)
        fields.geometry = grid
        center = [
            grid.centers(a)[i] for a, i in zip("xyz", center_indices, strict=True)
        ]
    size = tuple(0.0 if name == axis else 6.0 for name in ("x", "y", "z"))
    source = _mode_source(
        center=tuple(center), size=size, direction="+" if direction > 0 else "-"
    )
    electric, magnetic = {"x": ("Ey", "Hz"), "y": ("Ez", "Hx"), "z": ("Ex", "Hy")}[axis]
    components, indices = {}, {}
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        index = [
            slice(center_indices[2 - d] - 5, center_indices[2 - d] + 5)
            for d in range(3)
        ]
        index[normal] = plane
        indices[name] = tuple(index)
        amplitude = (
            1.0 if name == electric else direction / 250.0 if name == magnetic else 0.0
        )
        components[name] = np.full((10, 10), amplitude, dtype=np.complex128)
    profile = FieldProfile3D(
        components=components,
        indices=indices,
        axis=axis,
        direction_sign=float(direction),
        omega=2.0e8,
        k_axis=direction * 1.0,
        phase_ref_coord=plane + 1.0
        if grid is None
        else grid.axis_edges(axis)[plane + 1],
        phase_plane_coord=plane + 0.5 if grid is None else grid.centers(axis)[plane],
        grid=grid,
    )
    planar = mode_launch_module.planar_tfsf
    dt = 1e-10
    masked = {}
    residuals, context = planar._incident_residuals(
        profile, fields, resolution=1.0, max_shift=12, dt=dt, masked_state=masked
    )
    assert context is not None
    assert np.prod(context[1].Ex.shape) < np.prod(fields.Ex.shape) / 2
    powers = []
    measure = mode_launch_module._yee_plane_power_3d

    def record(*args, **kwargs):
        value = measure(*args, **kwargs)
        powers.append(value)
        return value

    monkeypatch.setattr(mode_launch_module, "_yee_plane_power_3d", record)
    local = _launch_power_diagnostics_3d(
        source,
        profile,
        residuals,
        fields,
        resolution=1.0,
        dt=dt,
        context=context,
        masked_state=masked,
    )
    monkeypatch.setattr(planar, "local_3d_phasor_context", lambda *a, **kw: None)
    dense_state = {}
    dense_residuals = planar.compute_discrete_3d_phasor_residuals(
        profile, fields, resolution=1.0, max_shift=12, dt=dt, masked_state=dense_state
    )
    assert len(residuals) == len(dense_residuals)
    for local_residual, dense_residual in zip(residuals, dense_residuals, strict=True):
        assert (
            local_residual.component,
            local_residual.timing,
            local_residual.index,
        ) == (dense_residual.component, dense_residual.timing, dense_residual.index)
        np.testing.assert_allclose(
            local_residual.residual, dense_residual.residual, rtol=2e-6, atol=1e-10
        )
    dense = _launch_power_diagnostics_3d(
        source,
        profile,
        residuals,
        fields,
        resolution=1.0,
        dt=dt,
        context=None,
        masked_state=dense_state,
    )
    assert len(powers) == 2  # Neither path may silently fall back to modal weights.
    np.testing.assert_allclose(powers[0], powers[1], rtol=2e-6, atol=1e-10)
    assert local == pytest.approx(dense, rel=2e-6, abs=1e-10)


def _graded_waveguide_simulation(axis, direction="+", *, full_plane=False, core=0.5e-6):
    """A square silicon core whose refined cells make the grid rectilinear."""
    from beamz import (
        PML,
        Design,
        GridSpec,
        Material,
        MeshOverride,
        Rectangle,
        Simulation,
    )

    um = 1e-6
    normal = "xyz".index(axis)
    size = [3.0 * um] * 3
    size[normal] = 4.0 * um
    design = Design(*size, material=Material(permittivity=1.444**2))
    extent = [core] * 3
    extent[normal] = size[normal]
    design += Rectangle(
        position=tuple((s - e) / 2 for s, e in zip(size, extent, strict=True)),
        width=extent[0],
        height=extent[1],
        depth=extent[2],
        material=Material(permittivity=3.476**2),
    )
    refined = tuple(size[i] if i == normal else 2.0 * core for i in range(3))
    grid_spec = GridSpec.auto(
        min_steps_per_wvl=10,
        wavelength=1.55 * um,
        overrides=(
            MeshOverride(
                center=tuple(s / 2 for s in size),
                size=refined,
                dl=tuple(None if i == normal else 0.03 * um for i in range(3)),
            ),
        ),
    )
    center = [s / 2 for s in size]
    center[normal] = 1.5 * um if direction == "+" else size[normal] - 1.5 * um
    plane = list(size) if full_plane else [2.0 * um] * 3
    plane[normal] = 0.0
    frequency = 299_792_458.0 / (1.55 * um)
    source = ModeSource(
        center=tuple(center),
        size=tuple(plane),
        direction=direction,
        mode_spec=ModeSpec(num_modes=1),
        source_time=GaussianPulse(freq0=frequency, fwidth=frequency / 10),
    )
    return Simulation(
        design=design,
        sources=[source],
        monitors=[],
        boundaries=[PML(edges="all", thickness=0.8 * um, formulation="cpml")],
        grid_spec=grid_spec,
        run_time=2e-14,
    )


def _expanded_residuals(residuals, fields):
    expanded = {}
    for residual in residuals:
        values = expanded.setdefault(
            residual.component,
            np.zeros(getattr(fields, residual.component).shape, dtype=np.complex128),
        )
        values[residual.index] += residual.residual
    return expanded


@pytest.mark.parametrize(
    ("axis", "direction", "full_plane"),
    (
        ("x", "+", False),
        ("x", "-", False),
        ("y", "+", False),
        ("z", "-", False),
        # A plane spanning the PML crops the window at both domain faces.
        ("x", "+", True),
    ),
)
def test_rectilinear_launch_is_source_local_and_matches_dense_residuals(
    monkeypatch, axis, direction, full_plane
):
    """Graded-grid launches must not plan over the whole domain.

    The source-local window must be used and must reproduce the full-grid
    TF/SF residuals exactly.
    """
    planar = mode_launch_module.planar_tfsf
    residuals_3d = planar._incident_residuals
    compared = []

    def checked(field_profile, fields, **kw):
        profile = field_profile
        assert fields.geometry.metric_kind == "rectilinear"
        residuals, window = residuals_3d(profile, fields, **kw)
        assert window is not None
        with monkeypatch.context() as dense:
            dense.setattr(planar, "local_3d_phasor_context", lambda *a, **k: None)
            dense.setattr(planar, "_incident_residuals", residuals_3d)
            reference = planar.compute_discrete_3d_phasor_residuals(
                profile, fields, **{k: v for k, v in kw.items() if k != "masked_state"}
            )
        actual = _expanded_residuals(residuals, fields)
        expected = _expanded_residuals(reference, fields)
        assert actual.keys() == expected.keys() and actual
        for component, values in expected.items():
            np.testing.assert_array_equal(actual[component], values)
        compared.extend({residual.timing for residual in residuals})
        return residuals, window

    monkeypatch.setattr(planar, "_incident_residuals", checked)
    _graded_waveguide_simulation(axis, direction, full_plane=full_plane).compile(
        num_steps=1
    )
    assert sorted(compared) == ["e", "h"]


def test_segment_recompile_reuses_mode_launch_plan(monkeypatch):
    """A shorter continuation segment must not solve and plan the launch again."""
    calls = []
    plan = mode_launch_module._plan_3d_mode_source

    def counted(*args, **kwargs):
        calls.append(args[0])
        return plan(*args, **kwargs)

    monkeypatch.setattr(mode_launch_module, "_plan_3d_mode_source", counted)
    # A core width used by no other test keeps the program cache cold.
    simulation = _graded_waveguide_simulation("x", core=0.47e-6)
    first = simulation.compile(num_steps=4)
    second = simulation.compile(num_steps=3)
    assert len(calls) == 1
    assert second.grid is first.grid
    assert second.config.num_steps == 3
