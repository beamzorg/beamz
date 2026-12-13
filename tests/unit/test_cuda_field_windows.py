"""Cross-rank observations on cyclically ordered Yee supports."""

from types import SimpleNamespace

import numpy as np
import pytest

from beamz.devices.monitors.compiler import CompiledMonitorSpec
from beamz.lattice import component_shape_3d
from beamz.simulation.cuda.engine._contracts import _FIELDS
from beamz.simulation.cuda.runtime.native_sharding import (
    _FIELD_ORDER,
    _local_monitors,
    _local_scatters,
    _Partition,
    _Shard,
    _ShardStepper,
)
from beamz.simulation.cuda.storage import _field_indices, _Rotation
from tests.unit.test_cuda_runtime_contract import _program_and_state


def _owner(contributions):
    downloads = iter((contributions, -contributions, np.array([3], np.float32)))
    return SimpleNamespace(
        clocks=lambda: dict(current_step=7, elapsed_steps=3, time=7.0),
        download_into=lambda index, values: np.copyto(values, next(downloads)),
    )


@pytest.mark.parametrize("axes", [(0, 1, 2), (1, 2, 0), (2, 0, 1)])
def test_rotated_cross_rank_dft_with_empty_owners_and_prior_integral(axes):
    rotation = _Rotation(axes)
    shapes = {
        name: component_shape_3d(name.capitalize(), (8, 4, 5)) for name in _FIELDS
    }
    fields = [
        np.arange(np.prod(shapes[name]), dtype=np.float32).reshape(shapes[name])
        + 1000 * lane
        for lane, name in enumerate(_FIELD_ORDER)
    ]
    raw = np.array(
        [
            [np.ravel_multi_index((depth, 1, 2), field.shape) for depth in (3, 4)]
            + [-1]
            for field in fields
        ]
    )
    rotated = rotation.monitor_indices(raw[None, :, None], tuple(shapes.values()), np)[
        0
    ]
    weights = np.array([[0.25, 0.75, 0]], dtype=np.float32)
    spec = CompiledMonitorSpec(
        name="crossing",
        monitor_index=0,
        record_interval=1,
        freq_count=1,
        dft_point_count=1,
        dft_component_mask=np.ones(6),
        dft_enabled=True,
        dft_flat_idx=tuple(rotated),
        dft_weights=(weights,) * 6,
    )
    banks = [fields[lane].transpose(axes) for lane in rotation.lanes]
    logical = dict(zip(_FIELD_ORDER, (bank.shape for bank in banks), strict=True))
    axis = axes.index(0)
    shards = []
    for rank in range(4):
        part = _Partition(logical, axis, 8, rank * 2, rank * 2 + 2, 2)
        specs, scatter = _local_monitors([spec], part)
        assert bool(specs) == (rank < 3)
        values = np.zeros(6, np.float32)
        if specs:
            for lane, bank in enumerate(banks):
                cut = part.interval(bank.shape[axis])
                local = np.take(bank, range(cut.start, cut.stop), axis=axis)
                samples = local.ravel()[specs[0].dft_flat_idx[lane]]
                values[lane] = np.sum(samples * specs[0].dft_weights[lane])
        if rank == 0:
            np.testing.assert_array_equal(values, 0)
        shards.append(_Shard(rank, _owner(values), part, specs, scatter))

    program, state, _ = _program_and_state(cpml=False)
    prior = np.arange(6, dtype=np.float32) + 10
    state = state._replace(
        dft_vec_re=prior, dft_vec_im=2 * prior, dft_weight_sum=np.array([4])
    )
    stepper = _ShardStepper(
        module=SimpleNamespace(_set_device=lambda ordinal: 0),
        program=program,
        initial=state,
        shards=tuple(shards),
        domain_measure=0,
        edges=(),
        payloads=(),
        temporal=(),
        recordings=(),
        key=None,
        release=None,
        _completed=7,
        prefix=state,
        observation_step=4,
    )
    result = stepper._snapshot(include_recorders=False)
    expected = np.array(
        [field[3, 1, 2] * 0.25 + field[4, 1, 2] * 0.75 for field in fields]
    )
    np.testing.assert_array_equal(
        result.dft_vec_re, prior + expected[list(rotation.lanes)]
    )
    np.testing.assert_array_equal(
        result.dft_vec_im, 2 * prior - expected[list(rotation.lanes)]
    )
    np.testing.assert_array_equal(result.dft_weight_sum, [7])


@pytest.mark.parametrize("axis", range(3))
def test_wide_global_indices_narrow_only_after_halo_selection(axis):
    shape = (2048, 2048, 1024)
    start = shape[axis] - 3
    part = _Partition({"ex": shape}, axis, shape[axis], start, shape[axis], 1)
    point = [size - 1 for size in shape]
    point[axis] = start - 1
    raw = np.array([-1, np.ravel_multi_index(point, shape), np.prod(shape)])
    assert raw[1] > np.iinfo(np.int32).max
    np.testing.assert_array_equal(part.indices("ex", raw), -1)
    axes = tuple((axis + shift) % 3 for shift in range(3))
    expected = np.ravel_multi_index(np.take(point, axes), np.take(shape, axes))
    np.testing.assert_array_equal(
        _field_indices(raw, shape, axis, rotate=True), [-1, expected, -1]
    )
    point[axis] = 0
    source = (0, 0, raw, np.array([1, 3, 4]), np.arange(4), np.ones(2))
    (packet,) = _local_scatters([source], part)
    np.testing.assert_array_equal(
        packet[2], [np.ravel_multi_index(point, part.shape("ex"))]
    )
    np.testing.assert_array_equal(packet[3], [2])
    np.testing.assert_array_equal(packet[4], [1, 2])
