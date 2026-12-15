"""Real multimode previews reuse eigenpairs and match launch/projection modes."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

import beamz as bz
from beamz.analysis import mode_projection, sparameters
from beamz.analysis.data import analysis_data
from beamz.design.discretization import MaterialGrid
from beamz.design.grid import RectilinearGrid
from beamz.devices.modes import discrete, plane
from beamz.devices.modes._sampling import collocate_result
from beamz.devices.modes.plane import solve_mode_plane_3d


@pytest.fixture
def preview_fixture():
    def make(num_modes=3, *, confinement=None, axis="x", direction="+"):
        eps = np.full((40, 80, 4), 1.444**2, dtype=np.float32)
        eps[12:28, 22:58, :] = 3.476**2
        edges = (
            np.linspace(0, 0.2e-6, 5),
            np.linspace(0, 4e-6, 81),
            np.linspace(0, 2e-6, 41),
        )
        center, size = (0.1e-6, 2e-6, 1e-6), (0, 2.8e-6, 1.8e-6)
        if axis == "y":
            eps = eps.swapaxes(1, 2)
            edges = edges[1], edges[0], edges[2]
            center, size = (
                (center[1], center[0], center[2]),
                (size[1], size[0], size[2]),
            )
        elif axis == "z":
            eps = eps.transpose(2, 0, 1)
            edges = edges[1], edges[2], edges[0]
            center, size = (
                (center[1], center[2], center[0]),
                (size[1], size[2], size[0]),
            )
        material = MaterialGrid(
            eps,
            np.zeros_like(eps),
            np.ones_like(eps),
            0.05e-6,
            eps.shape,
            grid=RectilinearGrid(*edges),
        )
        frequency = bz.LIGHT_SPEED / 1.55e-6
        source = bz.ModeSource(
            center=center,
            size=size,
            direction=direction,
            source_time=bz.GaussianPulse(freq0=frequency, fwidth=frequency / 10),
            mode_spec=bz.ModeSpec(
                num_modes=num_modes,
                polarization="te",
                target_neff=2.4,
                min_aperture_fraction=confinement,
            ),
        )
        return bz.Simulation(
            material_grid=material, sources=[source], run_time=1e-15
        ), source

    return make


def discrete_overlap(left, right):
    vectors = [
        np.concatenate(
            [
                (mode.profiles[n] * np.sqrt(mode.integration_weights[n])).ravel()
                for n in ("Ex", "Ey", "Ez")
            ]
        )
        for mode in (left, right)
    ]
    a, b = vectors
    return abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real)


@pytest.mark.parametrize("axis,direction", [("x", "+"), ("y", "-"), ("z", "+")])
def test_default_preview_returns_eigenfields_without_launch_preparation(
    preview_fixture, axis, direction
):
    sim, source = preview_fixture(axis=axis, direction=direction)
    results = []
    solve = discrete.solve_grid

    def capture(**kwargs):
        result = solve(**kwargs)
        results.append(result)
        return result

    with (
        patch.object(discrete, "solve_grid", side_effect=capture),
        patch.object(
            discrete,
            "_prepare_discrete_mode",
            side_effect=AssertionError(
                "Solver previews must bypass launch preparation"
            ),
        ),
    ):
        preview = source.solve_modes(sim)
    assert len(results) == 1
    result = collocate_result(
        results[0],
        preview.transverse_axes,
        tuple(e / bz.um for e in preview.grid_edges),
    )
    assert preview.diagnostics[0]["field_representation"] == "solver"
    assert preview.e_fields.shape[-2:] == tuple(len(e) - 1 for e in preview.grid_edges)
    for mode in range(3):
        index = int(np.argmin(abs(result.n_complex.values[0] - preview.neffs[0, mode])))
        expected = np.stack(
            [
                result.field_components[prefix + a]
                .isel({axis: 0, "f": 0, "mode_index": index})
                .transpose(*preview.transverse_axes)
                .values
                for prefix in "EH"
                for a in "xyz"
            ]
        )
        actual = np.concatenate((preview.e_fields[0, mode], preview.h_fields[0, mode]))
        gauge = np.vdot(expected, actual) / np.vdot(expected, expected)
        assert abs(abs(gauge) - 1) < 1e-12
        np.testing.assert_allclose(actual, gauge * expected, atol=1e-12, rtol=1e-10)
    assert not preview.e_fields.flags.writeable


@pytest.mark.parametrize("representation", ["prepared", "raw", None])
def test_preview_rejects_unknown_field_representation(preview_fixture, representation):
    sim, source = preview_fixture()
    with pytest.raises(ValueError, match="field_representation"):
        source.solve_modes(sim, field_representation=representation)


def test_prepared_launch_preview_requires_3d():
    from types import SimpleNamespace

    from beamz.devices.sources.solve import solve_mode_plane

    with pytest.raises(ValueError, match="3D"):
        solve_mode_plane(
            simulation=SimpleNamespace(),
            plane=None,
            mode_spec=None,
            freqs=[2e14],
            field_representation="launch",
        )


@pytest.mark.parametrize("num_modes", [1, 2, 3])
def test_preview_solves_each_candidate_pool_once(preview_fixture, num_modes):
    sim, source = preview_fixture(num_modes)
    with patch.object(discrete, "solve_grid", wraps=discrete.solve_grid) as solve:
        data = source.solve_modes(sim)
    assert [call.kwargs["num_modes"] for call in solve.call_args_list] == [
        2 * num_modes + 5
    ]
    vectors = data.e_fields[0, :, 1].reshape(num_modes, -1)
    vectors = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    assert np.linalg.eigvalsh(vectors.conj() @ vectors.T)[0] > 0.9


def test_preparing_modes_does_not_mutate_the_shared_candidates(
    monkeypatch, preview_fixture
):
    sim, source = preview_fixture()
    captured = []
    resolve = discrete._resolve_mode_basis

    def observe(*args, **kwargs):
        basis = resolve(*args, **kwargs)
        captured.append(
            (
                basis,
                [
                    {n: f.copy() for n, f in c["fields"].items()}
                    for c in basis.candidates
                ],
            )
        )
        return basis

    monkeypatch.setattr(discrete, "_resolve_mode_basis", observe)
    source.solve_modes(sim, field_representation="launch")
    assert len(captured) == 1
    basis, original = captured[0]
    for candidate, fields in zip(basis.candidates, original, strict=True):
        for name, reference in fields.items():
            np.testing.assert_array_equal(candidate["fields"][name], reference)


def test_preview_resolves_a_separate_basis_at_each_frequency(preview_fixture):
    sim, source = preview_fixture()
    with patch.object(discrete, "solve_grid", wraps=discrete.solve_grid) as solve:
        preview = source.solve_modes(
            sim, freqs=[source.frequency, 1.01 * source.frequency]
        )
    assert preview.neffs.shape == (2, 3)
    assert [call.kwargs["num_modes"] for call in solve.call_args_list] == [11, 11]
    assert (
        solve.call_args_list[0].kwargs["freqs"]
        != solve.call_args_list[1].kwargs["freqs"]
    )


def test_unrestricted_preview_retains_radiation_candidates_for_inspection(
    preview_fixture,
    caplog,
):
    sim, source = preview_fixture()
    material = sim._material_grid()
    eps = np.ones(material.shape, dtype=np.float32)
    eps[:20, :, :] = 1.444**2
    eps[20:24, 35:44, :] = 3.476**2
    sim = sim.updated_copy(material_grid=replace(material, permittivity=eps))
    source = source.updated_copy(
        size=(0, 0.8e-6, 0.8e-6),
        mode_spec=replace(
            source.mode_spec,
            polarization=None,
            target_neff=3.4,
            min_aperture_fraction=None,
        ),
    )
    preview = source.solve_modes(sim)
    assert "does not decay at the solve boundaries" in caplog.text
    assert preview.neffs.shape == (1, 3)
    # Tutorials may deliberately inspect alternatives below the light line.
    assert np.any(preview.neffs[0].real < 1.444)
    assert any(
        not mode["fields_decay_at_boundary"] for mode in preview.diagnostics[0]["modes"]
    )


def test_single_basis_sweep_reuses_one_overlap_system(preview_fixture):
    sim, source = preview_fixture(num_modes=2, confinement=0.5)
    freqs = source.frequency * np.array([1.02, 1, 0.98])
    monitor = bz.ModeMonitor(
        center=source.center,
        size=source.size,
        freqs=freqs,
        name="sweep",
        mode_spec=source.mode_spec,
    )
    result = sim.updated_copy(monitors=[monitor]).run(backend="jax", progress=False)
    data = analysis_data(result, "sweep")
    rng = np.random.default_rng(411)
    # The short run gives the physical sampling plane. Exercise nonzero complex
    # spectra independently of the source's turn-on time.
    data = replace(
        data,
        fields={
            name: rng.normal(size=v.shape) + 1j * rng.normal(size=v.shape)
            for name, v in data.fields.items()
        },
    )
    ports = mode_projection._monitor_ports(monitor, "sweep", source.mode_spec)
    with patch.object(
        mode_projection, "_coupled_system", wraps=mode_projection._coupled_system
    ) as build:
        actual = sparameters._extract_port_waves_dft(
            data, ports, freqs, mode_strategy="single"
        )
    assert build.call_count == 1
    # Compare against projecting each frequency independently with the same basis.
    projections = sparameters._projection_group(data, ports, source.frequency, {})
    fields = sparameters._projection_samples(data, projections[0], freqs, {})
    for i in range(len(freqs)):
        frame = {name: samples[i] for name, samples in fields.items()}
        expected, *_ = mode_projection._project_modal_coefficients_3d_group(
            frame, projections
        )
        for port, (plus, minus) in zip(ports, expected, strict=True):
            np.testing.assert_allclose(actual[port.name]["a_plus"][i], plus, atol=1e-14)
            np.testing.assert_allclose(
                actual[port.name]["a_minus"][i], minus, atol=1e-14
            )


@pytest.mark.parametrize("padding", [None, (2, 4)])
@pytest.mark.parametrize("axis,direction", [("x", "+"), ("y", "-")])
def test_preview_launch_and_projection_share_the_mode_family(
    preview_fixture, axis, direction, padding
):
    sim, source = preview_fixture(
        num_modes=3, confinement=0.5, axis=axis, direction=direction
    )
    source = source.updated_copy(
        mode_spec=replace(source.mode_spec, solver_padding_cells=padding)
    )
    sim = sim.updated_copy(sources=[source])
    monitor = bz.ModeMonitor(
        center=source.center,
        size=source.size,
        freqs=[source.frequency],
        name="review",
        mode_spec=source.mode_spec,
    )
    sim = sim.updated_copy(monitors=[monitor])
    preview = source.solve_modes(sim)
    prepared = source.solve_modes(sim, field_representation="launch")
    launched = []

    def launch(*args, **kwargs):
        mode = solve_mode_plane_3d(*args, **kwargs)
        launched.append(mode)
        return mode

    for index in range(3):
        src = source.updated_copy(mode_spec=replace(source.mode_spec, mode_index=index))
        with patch("beamz.devices.sources.mode_launch.solve_mode_plane_3d", launch):
            sim.updated_copy(sources=[src]).compile(backend="jax")
    assert len(launched) == 3
    for mode in launched:
        assert (
            mode.diagnostics["solver_padding_cells"]
            == source.mode_spec.solver_padding_cells
        )
        assert (
            mode.diagnostics["solver_bounds"] == preview.diagnostics[0]["solver_bounds"]
        )
    np.testing.assert_allclose(preview.neffs[0], [m.neff for m in launched], rtol=1e-9)
    np.testing.assert_allclose(prepared.neffs, preview.neffs, rtol=1e-9)
    assert prepared.diagnostics[0]["field_representation"] == "launch"
    assert preview.diagnostics[0]["field_representation"] == "solver"
    # The short run supplies real stored monitor/material metadata; these checks
    # concern basis identity, not converged transmission or propagated power.
    result = sim.run(backend="jax", progress=False)
    projected = []

    def projection(*args, **kwargs):
        mode = solve_mode_plane_3d(*args, **kwargs)
        projected.append(mode)
        return mode

    with (
        patch("beamz.analysis.mode_projection.solve_mode_plane_3d", projection),
        patch.object(
            plane, "_prepare_mode_plane_3d", wraps=plane._prepare_mode_plane_3d
        ) as prepare,
    ):
        result.mode("review")
    assert prepare.call_count == 1
    assert len(projected) == 3
    for mode in projected:
        assert (
            mode.diagnostics["solver_bounds"] == preview.diagnostics[0]["solver_bounds"]
        )
    projected.sort(key=lambda m: m.diagnostics["mode_index"])
    np.testing.assert_allclose([m.neff for m in projected], preview.neffs[0], rtol=1e-9)
    # Public modal extraction uses the positive-direction basis and reports
    # both amplitudes. Reverse launch is its time-reversed, lossless partner.
    projected = [
        mode
        if mode.direction == launched[0].direction
        else replace(
            mode,
            profiles={
                n: (1 if n.startswith("E") else -1) * np.conj(v)
                for n, v in mode.profiles.items()
            },
        )
        for mode in projected
    ]
    assert all(
        discrete_overlap(a, b) > 0.999 for a, b in zip(launched, projected, strict=True)
    )


@pytest.mark.parametrize("padding", [None, (2, 2), (100, 100)])
@pytest.mark.parametrize("outside", ["neighbor", "substrate"])
def test_preview_and_launch_share_material_window_and_select_wire(
    preview_fixture, outside, padding
):
    from scipy.ndimage import label

    sim, source = preview_fixture(num_modes=1, confinement=0.5)
    material = sim._material_grid()
    eps = np.full(material.shape, 1.444**2, dtype=np.float32)
    if outside == "neighbor":
        eps[18:22, 35:44, :] = 3.476**2
        eps[18:22, 50:60, :] = 3.476**2
        source = source.updated_copy(size=(0, 0.8e-6, 1.2e-6))
        expected_peak = (0.8e-6, 1.2e-6)
    else:
        eps[26:, :, :] = 1
        eps[:16, :, :] = 3.476**2
        eps[26:30, 35:45, :] = 3.476**2
        source = source.updated_copy(
            center=(0.1e-6, 2e-6, 1.4e-6), size=(0, 0.8e-6, 0.8e-6)
        )
        expected_peak = (1.2e-6, 1.6e-6)
    source = source.updated_copy(
        mode_spec=replace(source.mode_spec, solver_padding_cells=padding)
    )
    sim = sim.updated_copy(material_grid=replace(material, permittivity=eps))
    with patch.object(discrete, "solve_grid", wraps=discrete.solve_grid) as solve:
        preview = source.solve_modes(sim)
    preview_material = solve.call_args.kwargs["eps_xx"]
    source = source.updated_copy(
        mode_spec=replace(source.mode_spec, target_neff=float(preview.neffs[0, 0].real))
    )
    with patch.object(discrete, "solve_grid", wraps=discrete.solve_grid) as solve:
        program = sim.updated_copy(sources=[source]).compile(backend="jax")
    np.testing.assert_array_equal(preview_material, solve.call_args.kwargs["eps_xx"])
    assert label(preview_material > 5)[1] == (2 if padding == (100, 100) else 1)
    assert label(preview.eps_profiles[0] > 5)[1] == (2 if padding == (100, 100) else 1)
    peaks = [
        sim.grid.z_edges[
            term.slab_starts[0]
            + np.unravel_index(
                np.argmax(abs(np.asarray(term.coeff))), term.coeff.shape
            )[0]
        ]
        for term in program.sources
        if term.component == "Ey"
    ]
    assert peaks and all(expected_peak[0] < z < expected_peak[1] for z in peaks)


@pytest.mark.parametrize("wavelength_um", [1.9375, 1.823529411764706])
def test_graded_soi_mode_refinement_tracks_long_wavelength_guided_branch(wavelength_um):
    """The modal tutorial must not fall back to a continuum seed at band edges."""
    um = bz.um
    silicon = bz.Material(permittivity=3.48**2)
    silica = bz.Material(permittivity=1.45**2)
    design = bz.Design(background=bz.Material(permittivity=1.0))
    design += bz.Box(
        center=(0, 0, -3 * um), size=(bz.inf, bz.inf, 6 * um), material=silica
    )
    design += bz.Box(
        center=(0, 0, 0.11 * um), size=(bz.inf, 0.45 * um, 0.22 * um), material=silicon
    )
    frequency = bz.LIGHT_SPEED / (1.55 * um)
    source = bz.ModeSource(
        center=(-2 * um, 0, 0),
        size=(0, 3 * um, 2 * um),
        direction="+",
        source_time=bz.GaussianPulse(freq0=frequency, fwidth=frequency / 10),
        mode_spec=bz.ModeSpec(
            num_modes=3, target_neff=0.98 * 3.48, min_aperture_fraction=None
        ),
    )
    simulation = bz.Simulation(
        domain=(8 * um, 7 * um, 6 * um),
        design=design,
        grid_spec=bz.GridSpec.auto(
            wavelength=1.55 * um, min_steps_per_wvl=10, max_scale=1.25
        ),
        sources=[source],
        run_time=1e-15,
    )
    modes = source.solve_modes(
        simulation,
        freqs=[bz.LIGHT_SPEED / (wavelength_um * um)],
        field_representation="launch",
    )
    diagnostic = modes.diagnostics[0]["modes"][0]
    assert diagnostic["solver_padding_cells"] == (0, 0)
    assert not diagnostic["force_symmetry_applied"]
    assert diagnostic["yee_refinement_accepted"]
    validation = diagnostic["yee_refinement_validation"]
    assert validation["magnetic_overlap"] > 0.5
    assert validation["faraday_residual"] < 5e-8
    assert validation["ampere_residual"] < 5e-8
