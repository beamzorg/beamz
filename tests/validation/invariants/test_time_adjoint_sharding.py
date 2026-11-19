"""Exercise actual SPMD placement in a fresh process with virtual CPU devices."""

import pytest

from tests.cpu_devices import run_on_cpu_devices


@pytest.mark.optimization
def test_distributed_time_adjoint():
    script = r"""
import runpy
import numpy as np
case = runpy.run_path("tests/validation/invariants/test_time_adjoint_3d.py")["vector_case"]
options = dict(axis="x", num_devices=3, backend="cpu")
reference, rho = case("Ey", 3, "field")
device, _ = case("Ey", 3, "field", sharding=options)
host, _ = case("Ey", 3, "field", sharding=options, history_storage="host", history_chunk_size=5)
value, gradient = reference.value_and_grad(rho)
for problem in (device, host):
    actual, derivative = problem.value_and_grad(rho)
    np.testing.assert_allclose(actual, value, rtol=2e-5)
    assert np.linalg.norm(derivative-gradient)/np.linalg.norm(gradient) < 2e-4
    assert problem.gradient_diagnostics["device_count"] == 3
state, history = device._spectral_adjoint._forward(*device._parameters(rho, 1.0))
for array in history:
    assert not array.is_fully_replicated
    assert len(array.addressable_shards) == 3
    assert sum(shard.data.nbytes for shard in array.addressable_shards) == array.nbytes
assert state.ex is None
assert host.gradient_diagnostics["host_history_chunks"] == 9
"""
    run_on_cpu_devices(3, script, timeout=300)


@pytest.mark.optimization
def test_periodic_and_bloch_time_adjoint_on_three_devices():
    script = r"""
import numpy as np
from tests.validation.invariants.test_time_adjoint_3d import vector_case

# The 20-cell period with 21 staggered faces does not divide evenly by three.
for phase, axes in ((0.0, ("y",)), (0.7, ("y", "x"))):
    stride = 1 if phase == 0 else 3
    reference, rho = vector_case("Ex", stride, "field", periodic_phase=phase)
    value, gradient = reference.value_and_grad(rho)
    for axis in axes:
        options = dict(axis=axis, num_devices=3, backend="cpu")
        problem, _ = vector_case("Ex", stride, "field", periodic_phase=phase, sharding=options)
        actual, derivative = problem.value_and_grad(rho)
        np.testing.assert_allclose(actual, value, rtol=2e-5)
        assert np.linalg.norm(derivative-gradient)/np.linalg.norm(gradient) < 5e-4
        diagnostics = problem.gradient_diagnostics
        assert diagnostics["device_count"] == 3
        assert diagnostics["spatial_update"] == "local_halo"
"""
    run_on_cpu_devices(3, script, timeout=300)


@pytest.mark.optimization
def test_distributed_bloch_frequency_adjoint():
    script = r"""
from dataclasses import replace
import numpy as np
import beamz as bz
from beamz.optimization import FieldIntensity, TopologyProblem
from tests.validation.invariants.test_time_adjoint_3d import vector_case

ref, rho = vector_case("Ex", periodic_phase=0.7)
base = ref.simulation
time = np.arange(0, 1.4e-12, base.time[1]-base.time[0])
freq = 2.1e14
source = base.sources[0]
# Excite the fundamental Bloch order with a matched transverse phase.
shape = source.target_shape
index = list(source.index)
index[1] = slice(0,shape[1])
coeff = np.full(tuple(len(range(*s.indices(n))) for s,n in zip(index,shape)), -0.5, dtype=np.float32)
coeff = coeff * np.exp(1j * 0.7 * np.arange(shape[1])[None,:,None] / 20)
source = replace(source,index=tuple(index), coeff=coeff,
    waveform=(np.exp(-0.5*((time-45e-15)/6e-15)**2)*np.cos(2*np.pi*freq*(time-45e-15))).astype(np.float32))
monitor = bz.FieldMonitor(name="focus", center=base.monitors[0].center,
                          size=(0.2e-6,0.2e-6,0),freqs=[freq],fields=("Ex",))
sim=base.updated_copy(time=time,sources=[source],monitors=[monitor])
mon=sim.compile(backend="jax").monitors[0]
obj=FieldIntensity("focus",(1.,)*mon.dft_point_count,(1.,),component="Ex")
rho=np.zeros_like(rho)
p=TopologyProblem(sim,ref.topology,obj,gradient_backend="frequency")
v,g=p.value_and_grad(rho)
assert p.gradient_diagnostics.get("gradient_backend_used", "frequency")=="frequency"
q=TopologyProblem(sim,ref.topology,obj,gradient_backend="frequency",sharding=dict(axis="y",num_devices=3,backend="cpu"))
w,h=q.value_and_grad(rho)
assert q.gradient_diagnostics.get("gradient_backend_used", "frequency")=="frequency"
err=np.linalg.norm(h-g)/np.linalg.norm(g)
np.testing.assert_allclose(w,v,rtol=2e-5)
assert q.gradient_diagnostics["spatial_update"] == "local_halo"
assert q.gradient_diagnostics["design_dft_partitions"] == (3, 3, 3)
assert err<5e-4
"""
    run_on_cpu_devices(3, script, timeout=300)


@pytest.mark.optimization
def test_graded_grid_time_adjoint_on_three_devices():
    run_on_cpu_devices(
        3,
        """
        import numpy as np
        import beamz as bz
        from tests.validation.invariants.test_time_adjoint_3d import vector_case

        mesh = bz.GridSpec.auto(
            wavelength=2e-6,
            dl_min=0.1e-6,
            dl_max=0.2e-6,
            max_scale=1.5,
            overrides=(bz.MeshOverride(center=(1e-6,) * 3, size=(0.4e-6, 0.4e-6, 2e-6),
                                       dl=0.1e-6, exact=True),),
        )
        reference, rho = vector_case("Ex", grid_spec=mesh)
        assert reference.program.config.metric_kind == "rectilinear"
        distributed, _ = vector_case(
            "Ex", grid_spec=mesh, sharding=dict(axis="y", num_devices=3, backend="cpu")
        )
        value, gradient = reference.value_and_grad(rho)
        actual, derivative = distributed.value_and_grad(rho)
        np.testing.assert_allclose(actual, value, rtol=2e-5)
        assert np.linalg.norm(derivative - gradient) / np.linalg.norm(gradient) < 2e-4
        """,
        timeout=300,
    )
