"""Checkpoint tails and gradient accumulation across unequal segment lengths."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from beamz.optimization.adjoint_memmap import (
    ForwardFieldChunkWriter,
    MemmapConfig,
    ReverseFieldChunkReader,
    compute_overlap_gradient_memmap,
)
from tests.integration.test_differentiable_simulation import (
    field_loss,
    make_simulation,
    seeded_state,
)


@pytest.mark.parametrize("segment_steps", [2, 12])
def test_host_replay_with_tree_parameters_and_short_tail(segment_steps):
    simulation, epsilon = make_simulation(dimensions=2, timesteps=7)
    assert not isinstance(epsilon, tuple)
    solver = simulation.differentiable(backend="jax", num_steps=7)
    initial = seeded_state(solver)
    params = {"left": jnp.float32(0.1), "right": jnp.float32(0.2)}

    def material(values):
        return epsilon + jnp.where(
            jnp.arange(epsilon.shape[1]) < 5, values["left"], values["right"]
        )

    def objective(values):
        return field_loss(solver(material(values), state=initial))

    host = solver.host_checkpointed_value_and_grad(
        material, field_loss, segment_steps=segment_steps
    )
    expected = jax.value_and_grad(objective)(params)
    actual = host(params, initial_state=initial)
    assert actual[1].keys() == params.keys()
    for value, reference in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert float(reference) != 0
        np.testing.assert_allclose(value, reference, rtol=2e-5)


def test_overlap_pairs_partial_history_across_disk_chunks(tmp_path):
    writer = ForwardFieldChunkWriter(
        MemmapConfig(str(tmp_path), chunk_size=3), ("Ez",), (1,)
    )
    for value in range(1, 8):
        writer.append({"Ez": np.array([value])})
    writer.finalize()

    reader = ReverseFieldChunkReader(str(tmp_path))
    duals = (np.array([value]) for value in (1, 10, 100, 1000, 10000))
    np.testing.assert_array_equal(
        compute_overlap_gradient_memmap(reader, duals), [34567]
    )
