"""Point-source placement and spectral validity."""

import numpy as np
import pytest

import beamz as bz
from beamz.analysis import dipole_simulation, projected_ldos


def _domain(*boundaries):
    return bz.Simulation(
        size=(1e-6,) * 3,
        resolution=50e-9,
        time=np.arange(16) * 5e-17,
        boundaries=boundaries,
    )


def test_dipole_rejects_unsupported_locations():
    options = dict(component="Ez", signal=np.ones(16))
    with pytest.raises(ValueError, match="absorbing"):
        dipole_simulation(
            _domain(bz.PML(edges="left", thickness=200e-9)),
            position=(-400e-9, 0, 0),
            **options,
        )
    with pytest.raises(ValueError, match="Periodic"):
        dipole_simulation(_domain(bz.Periodic(axes="x")), position=(0, 0, 0), **options)
    with pytest.raises(ValueError, match="inside"):
        dipole_simulation(_domain(), position=(0, 0, 1e-6), **options)


def test_ldos_rejects_early_stop_and_unexcited_frequencies():
    sim = dipole_simulation(
        _domain(), position=(0, 0, 0), component="Hy", signal=np.ones(16)
    )
    partial = sim.advance(num_steps=8, backend="jax", performance=False).results
    with pytest.raises(ValueError, match="complete"):
        projected_ldos(partial, [2e14])
    data = sim.run(backend="jax", performance=False)
    with pytest.raises(ValueError, match="Insufficient"):
        projected_ldos(data, [1 / (sim.dt * 16)])
    with pytest.raises(ValueError, match="Nyquist"):
        projected_ldos(data, [1 / sim.dt])
