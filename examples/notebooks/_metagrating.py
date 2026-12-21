"""BeamZ unit cell and diffraction analysis shared by the metagrating notebooks.

Lengths passed to these helpers are in nm. The returned JAX functions operate on
a row of silicon fill fractions ordered by increasing x.
"""

import jax
import jax.numpy as jnp
import numpy as np

import beamz as bz
from beamz.design.discretization import MaterialGrid

PERIOD = 2000
HEIGHT = 500
SILICA = 1.444
SILICON = 3.48
ORDERS = np.array([-1, 0, 1])


def unit_cell(dx, wavelengths, duration_fs, *, field_map=False):
    """Compile the periodic TM cell and calibrate the upward incident wave."""
    nx, ny = PERIOD // dx, 5000 // dx
    assert nx * dx == PERIOD and ny * dx == 5000 and HEIGHT % dx == 0
    ds = dx * 1e-9
    dt = 0.68 * ds / bz.LIGHT_SPEED
    t = np.arange(0, duration_fs * 1e-15, dt)
    f0 = bz.LIGHT_SPEED / 1550e-9
    pulse = np.exp(-0.5 * ((t - 45e-15) / 9e-15) ** 2) * np.cos(2 * np.pi * f0 * t)
    # Ez lives on nodes. The last x node is a periodic copy of the first.
    source = bz.CustomSource(
        component="Ez",
        timing="e",
        index=(round(1250 / dx), slice(None)),
        coeff=np.ones(nx + 1, np.float32),
        waveform=pulse.astype(np.float32),
        target_shape=(ny + 1, nx + 1),
    )
    monitors = [
        bz.FieldMonitor(
            center=(0, y * 1e-9, 0),
            size=(PERIOD * 1e-9, 0, 0),
            freqs=bz.LIGHT_SPEED / (np.asarray(wavelengths) * 1e-9),
            fields=("Ez",),
            name=name,
            interval=4,
        )
        for name, y in (("lower", -750), ("upper", 1250))
    ]
    if field_map:
        monitors.append(
            bz.FieldMonitor(
                center=(0, 200e-9, 0),
                size=(PERIOD * 1e-9, 2400e-9, 0),
                freqs=[f0],
                fields=("Ez",),
                name="section",
                interval=12,
            )
        )

    base = np.ones((ny, nx), np.float32)
    base[: ny // 2] = SILICA**2
    sim = bz.Simulation(
        material_grid=MaterialGrid(
            base, 0.0, 1.0, ds, base.shape, origin=(-1e-6, -2.5e-6, 0)
        ),
        time=t,
        polarization="tm",
        sources=[source],
        monitors=monitors,
        boundaries=[
            bz.Periodic(axes=("x",)),
            bz.PML(edges=("bottom", "top"), thickness=800e-9, formulation="cpml"),
        ],
    )
    solver = sim.differentiable(backend="jax")

    @jax.jit
    def acquire(eps):
        state = solver(eps)
        lower, upper = (
            solver.monitor_fields(state, name)[2] for name in ("lower", "upper")
        )
        # Uniform line monitors sample both ends. Retain one period for the FFT.
        assert lower.shape[-1] == nx + 1
        section = None
        if field_map:
            section = solver.monitor_fields(state, "section")[2, 0].reshape(-1, nx)
        return lower[:, :-1], upper[:, :-1], section

    incident, _, _ = acquire(jnp.full_like(base, SILICA**2))
    np.testing.assert_allclose(np.asarray(incident.std(axis=1)), 0, atol=1e-6)
    assert np.min(np.abs(incident.mean(axis=1))) > 1e-5

    def scatter(fill):
        layer = slice(ny // 2, ny // 2 + HEIGHT // dx)
        eps = jnp.asarray(base).at[layer, :].set(1 + (SILICON**2 - 1) * fill)
        lower, upper, section = acquire(eps)
        return lower - incident, upper, section

    return scatter, incident.mean(axis=1)


def efficiencies(field, incident, wavelengths, index):
    """Return fractions of incident normal power, sorted by wavelength then m."""
    tangential = np.asarray(wavelengths)[:, None] * ORDERS / PERIOD
    if np.any(2 * np.asarray(wavelengths) / PERIOD < index):
        raise ValueError(
            "Higher diffraction orders propagate outside the three-order model."
        )
    # Evanescent and grazing orders carry zero power normal to the interface.
    normal = np.sqrt(np.maximum(index**2 - tangential**2, 0))
    amplitude = np.fft.fft(np.asarray(field), axis=1, norm="forward")[:, ORDERS]
    return np.abs(amplitude / np.asarray(incident)[:, None]) ** 2 * normal / SILICA


def fourier_orders(wavelengths, ridges, harmonics):
    """Solve the scalar Ez Helmholtz equation in one patterned layer.

    Ridges are nonoverlapping (center, width) pairs in nm. Keep harmonics
    from -harmonics to +harmonics and return T[-1,0,1] then R[-1,0,1].
    """
    if harmonics < 1 or np.any(2 * np.asarray(wavelengths) / PERIOD <= SILICA):
        raise ValueError(
            "Use at least three harmonics and stay above the order-2 cutoff."
        )
    m = np.arange(-harmonics, harmonics + 1)
    delta = m[:, None] - m
    eps = np.eye(len(m), dtype=complex)
    for x, width in ridges:
        fraction = width / PERIOD
        phase = np.exp(-2j * np.pi * delta * x / PERIOD)
        eps += (SILICON**2 - 1) * fraction * np.sinc(delta * fraction) * phase

    incident = (m == 0).astype(float)
    orders = []
    for wavelength in wavelengths:
        kx2 = (m * wavelength / PERIOD) ** 2
        lower = np.sqrt(SILICA**2 - kx2 + 0j)
        upper = np.sqrt(1 - kx2 + 0j)
        values, modes = np.linalg.eigh(eps - np.diag(kx2))
        q = np.sqrt(values.astype(complex))
        phase = np.exp(2j * np.pi * HEIGHT * q / wavelength)

        # Match Ez and its normal derivative at both interfaces.
        # Reference each wave at its entrance to avoid growing exponentials.
        bottom = lower[:, None] * modes
        top = upper[:, None] * modes
        slopes = modes * q
        system = np.block(
            [
                [bottom + slopes, (bottom - slopes) * phase],
                [(top - slopes) * phase, top + slopes],
            ]
        )
        rhs = np.r_[2 * SILICA * incident, np.zeros_like(incident)]
        up, down = np.split(np.linalg.solve(system, rhs), 2)
        r = modes @ (up + phase * down) - incident
        t = modes @ (phase * up + down)
        T = upper.real * abs(t) ** 2 / SILICA
        R = lower.real * abs(r) ** 2 / SILICA
        orders.append(np.r_[T[harmonics + ORDERS], R[harmonics + ORDERS]])
    return np.array(orders)
