"""Full-vector 3D time/Nyquist adjoints against AD on identical finite horizons."""

import jax.numpy as jnp
import numpy as np
import pytest

import beamz as bz
from beamz.optimization import TimeIntegratedIntensity, TopologyProblem, TopologySpec

pytestmark = pytest.mark.optimization


def vector_case(
    component="Ex",
    stride=1,
    form="increment",
    backend="time",
    sharding=None,
    periodic_phase=None,
    grid_spec=None,
    **history_options,
):
    dx = 0.1e-6
    dt = 0.9 * dx / (bz.LIGHT_SPEED * np.sqrt(3))
    times = np.arange(125) * dt
    signal = np.exp(-0.5 * ((times - 4e-15) / 1e-15) ** 2) * np.cos(
        2 * np.pi * 3e14 * times
    )
    normal = 0 if component == "Ez" else 2
    focus = [1.03e-6, 1.04e-6, 1.05e-6]
    focus[normal] = 1.55e-6
    recorder = bz.FieldRecorder(
        (component,), interval=1, name="focus", center=tuple(focus), size=(0, 0, 0)
    )
    boundaries = [bz.PML(thickness=0.3e-6, formulation="cpml")]
    if periodic_phase is not None:
        boundaries = [
            bz.Periodic(axes="y")
            if periodic_phase == 0
            else bz.Bloch(axes="y", wavevector=(0, periodic_phase / 2e-6, 0)),
            bz.PML(
                edges=("left", "right", "front", "back"),
                thickness=0.3e-6,
                formulation="cpml",
            ),
        ]
    base = bz.Simulation(
        design=bz.Design(width=2e-6, height=2e-6, depth=2e-6, material=bz.Material(1)),
        resolution=dx,
        grid_spec=grid_spec,
        time=times,
        sources=[],
        monitors=[recorder],
        boundaries=boundaries,
        normalize_source=None,
    )
    shape = getattr(
        base.compile(backend="jax").grid, "eps_" + component[-1].lower()
    ).shape
    index = [slice(4, 16)] * 3
    index[2 - normal] = slice(5, 6)
    coeff = np.full(
        tuple(len(range(*s.indices(n))) for s, n in zip(index, shape, strict=True)),
        -bz.LIGHT_SPEED * dt / dx,
        dtype=np.float32,
    )
    source = bz.CustomSource(
        component=component,
        timing="e",
        index=tuple(index),
        coeff=coeff,
        waveform=signal,
        target_shape=shape,
    )
    sim = base.updated_copy(sources=[source])
    z, y, x = np.meshgrid(*(base.grid.centers(axis) for axis in "zyx"), indexing="ij")
    coords = (x, y, z)
    mask = np.ones(x.shape, dtype=bool)
    for axis, coordinate in enumerate(coords):
        if axis == 1 and periodic_phase is not None:
            continue
        lo, hi = (0.9e-6, 1.1e-6) if axis == normal else (0.8e-6, 1.2e-6)
        mask &= (coordinate > lo) & (coordinate < hi)
    topo = TopologySpec(
        design=sim.design,
        region_mask=mask,
        resolution=dx,
        eps_min=1,
        eps_max=4,
        projection_type="heaviside",
        filter_radius=0,
    )
    objective = (0.5 / 1e-15) * TimeIntegratedIntensity(
        "focus", (1.0,), component=component
    )
    options = (
        dict(sampling_stride=stride, overlap_form=form) if backend == "time" else {}
    )
    problem = TopologyProblem(
        sim,
        topo,
        objective,
        gradient_backend=backend,
        checkpoint_interval=8,
        sharding=sharding,
        **options,
        **history_options,
    )
    rho = np.where(mask, 0.4, 0).astype(np.float32)
    return problem, rho


@pytest.mark.parametrize(
    "component,form", [("Ex", "increment"), ("Ey", "field"), ("Ez", "increment")]
)
def test_vector_3d_exact_time_gradient(component, form):
    problem, rho = vector_case(component, form=form)
    reference, _ = vector_case(component, backend="autodiff")
    value, gradient = problem.value_and_grad(rho, beta=2)
    expected, ad = reference.value_and_grad(rho, beta=2)
    np.testing.assert_allclose(value, expected, rtol=3e-6)
    assert (
        np.linalg.norm((gradient - ad).astype(np.float64))
        / np.linalg.norm(ad.astype(np.float64))
        < 1e-4
    )
    np.testing.assert_array_equal(gradient[~problem.topology.region_mask], 0)
    direction = ad / max(np.max(abs(ad)), 1e-30)
    fd = (
        problem.value(rho + 0.002 * direction, beta=2)
        - problem.value(rho - 0.002 * direction, beta=2)
    ) / 0.004
    np.testing.assert_allclose(
        fd, np.sum(gradient.astype(np.float64) * direction), rtol=0.005
    )
    assert problem.gradient_diagnostics["adjoint_solves"] == 1
    assert problem.gradient_diagnostics["dft_frequencies"] == 0


@pytest.mark.parametrize("form", ["increment", "field"])
def test_vector_3d_sampled_history(form):
    sampled, rho = vector_case(stride=3, form=form)
    reference, _ = vector_case()
    value, g = sampled.value_and_grad(rho)
    expected, full = reference.value_and_grad(rho)
    np.testing.assert_allclose(value, expected, rtol=3e-6)
    assert (
        np.linalg.norm((g - full).astype(np.float64))
        / np.linalg.norm(full.astype(np.float64))
        < 0.005
    )
    assert sampled.gradient_diagnostics["sampled_timesteps"] == 42
    assert sampled.gradient_diagnostics["last_sample_weight"] == 2
    assert len(sampled._spectral_adjoint.e_names) == 3


@pytest.mark.parametrize("component", ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"])
def test_3d_point_recorder_interpolates_affine_fields(component):
    dx = 0.1e-6
    sim = bz.Simulation(
        design=bz.Design(width=2e-6, height=2e-6, depth=2e-6, material=bz.Material(1)),
        resolution=dx,
        time=np.arange(2) * 1e-17,
        sources=[],
        monitors=[
            bz.FieldRecorder(
                (component,),
                interval=1,
                name="point",
                center=(1.03e-6, 1.04e-6, 1.05e-6),
                size=(0, 0, 0),
            )
        ],
    )
    program = sim.compile(backend="jax")
    from beamz.lattice import component_axis_offsets_3d
    from beamz.simulation.observe import sample_recorder_fields

    offsets = component_axis_offsets_3d(component)
    z, y, x = np.indices(getattr(program.grid, component).shape, dtype=float)
    value = (
        3 * (x + offsets["x"]) * dx / 1e-6
        + 2 * (y + offsets["y"]) * dx / 1e-6
        + (z + offsets["z"]) * dx / 1e-6
    )
    fields = {
        c: jnp.zeros_like(getattr(program.grid, c))
        for c in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    }
    fields[component] = jnp.asarray(value, dtype=jnp.float32)
    sampled = sample_recorder_fields(program.monitors[0], fields)[0]
    np.testing.assert_allclose(sampled, 3 * 1.03 + 2 * 1.04 + 1.05, rtol=2e-6)


def test_time_adjoint_keeps_only_abstract_dual_template_and_monitor_output():
    import inspect

    import jax

    problem, rho = vector_case(stride=3, form="field")
    adjoint = problem._spectral_adjoint
    primals = inspect.getclosurevars(adjoint._reverse.__wrapped__).nonlocals["zero"]
    assert all(isinstance(v, jax.ShapeDtypeStruct) for v in primals)
    state, history = adjoint._forward(*problem._parameters(rho, 1.0))
    assert all(
        getattr(state, name) is None for name in ("ex", "ey", "ez", "hx", "hy", "hz")
    )
    assert state.cpml_psi_h_terms == state.cpml_psi_e_terms == ()
    analysis = (
        adjoint._forward.lower(*problem._parameters(rho, 1.0))
        .compile()
        .memory_analysis()
    )
    # Output contains histories/monitor traces, with only small tuple/clock overhead.
    # A final Maxwell/CPML state would exceed this allowance by hundreds of KiB.
    history_bytes = sum(v.nbytes for v in history)
    trace_bytes = sum(v.nbytes for v in state.recorded_fields)
    assert analysis.output_size_in_bytes < history_bytes + trace_bytes + 4096
