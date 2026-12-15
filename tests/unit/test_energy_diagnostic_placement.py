"""Sharded automatic termination keeps its energy integrands on the field devices."""

import os
import subprocess
import sys


def test_sharded_energy_terms_follow_field_sharding():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import jax
import numpy as np
import beamz as bz
from beamz import PML, Design, Material, Rectangle, Simulation
from beamz.const import µm
from beamz.simulation.execute import schedule

design = Design(width=4 * µm, height=2 * µm, depth=1 * µm, material=Material(1.44**2))
design += Rectangle(position=(0, 0.75 * µm, 0.39 * µm), width=4 * µm,
                    height=0.5 * µm, depth=0.22 * µm, material=Material(3.48**2))
dx = 0.1 * µm
sim = Simulation(design=design, sources=[], monitors=[],
                 boundaries=[PML(edges='all', thickness=0.3 * µm)],
                 time=np.arange(40) * 0.99 * dx / (3e8 * 3**0.5), resolution=dx)

captured = []
diagnostics = schedule._field_diagnostics
def capture(state, plan):
    captured.append((state, plan))
    return diagnostics(state, plan)
schedule._field_diagnostics = capture
sim.run(termination=bz.AutoTermination(field_decay=1e-5, chunk_steps=20),
        sharding={'axis': 'x', 'num_devices': 2, 'backend': 'cpu'},
        backend='jax', progress=False)
schedule._field_diagnostics = diagnostics

state, plan = captured[0]
rng = np.random.default_rng(0)
fields = {}
for name, material, measure, _ in plan[0]:
    field = getattr(state, name)
    assert len(field.sharding.device_set) == 2, (name, field.sharding)
    assert measure.sharding.is_equivalent_to(field.sharding, field.ndim), name
    if getattr(material, 'shape', ()) == field.shape:
        assert material.sharding.is_equivalent_to(field.sharding, field.ndim), name
    fields[name] = rng.standard_normal(field.shape).astype(np.float32)

sharded = state._replace(**{
    n: jax.device_put(v, getattr(state, n).sharding) for n, v in fields.items()})
single = state._replace(**{n: jax.device_put(v, jax.devices()[0]) for n, v in fields.items()})
program = sim.compile(num_steps=20, backend='jax')
expected = diagnostics(single, schedule._energy_terms(program))
actual = diagnostics(sharded, plan)
np.testing.assert_allclose(actual[0], expected[0], rtol=1e-6)
assert actual[1:] == expected[1:]
""",
        ],
        env=dict(
            os.environ,
            XLA_FLAGS="--xla_force_host_platform_device_count=2",
            JAX_PLATFORMS="cpu",
        ),
        check=True,
        timeout=300,
    )
