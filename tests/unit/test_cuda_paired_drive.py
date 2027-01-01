"""Lossless native coefficient rounding on a global material palette."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from beamz.const import EPS_0, LIGHT_SPEED, MU_0
from beamz.simulation.cuda.engine._rounding import (
    PairedDrive,
    _choose_drive,
    paired_coefficients,
)
from beamz.simulation.cuda.runtime.native_sharding import (
    _local_coefficients,
    _Partition,
)
from beamz.simulation.cuda.storage.material_blocks import unpack_material_blocks
from beamz.simulation.model import UpdateCoefficients
from beamz.simulation.region_materials import lossless_electric_source


@pytest.mark.parametrize("dx", [20e-9, 26e-9, 32e-9, 40e-9, 47e-9, 90e-9])
@pytest.mark.parametrize("indices", [[1.0], [1.44, 3.48], [1.0, 1.8, 2.4, 3.6]])
def test_rounding_respects_every_medium_and_bounds_impedance(dx, indices):
    eps = (np.array(indices) ** 2).astype("f")
    dt = 0.99 * dx / (np.sqrt(3) * LIGHT_SPEED)
    drive = _choose_drive(dt, dx, eps, lossless_electric_source)
    if drive is None:
        return
    old = lossless_electric_source(eps, dt).astype(float)
    magnetic = np.float32(dt / MU_0)
    expected = dt**2 / (EPS_0 * MU_0 * eps.astype(float))
    scale = float(np.float32(1) / np.float32(dx)) * dx
    before = abs(old * float(magnetic) * scale**2 / expected - 1)
    electric = drive(eps).astype(float)
    after = abs(electric * float(drive.magnetic) * scale**2 / expected - 1)
    assert np.all(after <= before + 1e-15)
    assert after.max() < before.max()
    assert abs(float(drive.magnetic) - float(magnetic)) <= np.spacing(magnetic)
    impedance = np.sqrt(electric / float(drive.magnetic))
    np.testing.assert_allclose(
        impedance,
        np.sqrt(MU_0 / (EPS_0 * eps.astype(float))),
        rtol=2 * np.finfo(np.float32).eps,
        atol=0,
    )


@dataclass
class _Program:
    grid: SimpleNamespace
    config: SimpleNamespace
    coefficients: UpdateCoefficients


def _program():
    dx = 40e-9
    dt = 0.99 * dx / (np.sqrt(3) * LIGHT_SPEED)
    eps = np.full((2, 3, 80), 1.44**2, np.float32)
    eps[1, 0, ::2] = 3.48**2
    grid = SimpleNamespace(eps_ex=eps, **{"eps_" + a: eps for a in "xyz"})
    config = SimpleNamespace(resolution=dx, dt=dt, metric_kind="isotropic_uniform")
    kw = dict.fromkeys(UpdateCoefficients._fields, np.empty(0, np.float32))
    for a in "xyz":
        kw["h_decay_" + a] = np.asarray(1, np.float32)
        kw["h_source_" + a] = np.asarray(dt / MU_0, np.float32)
    return _Program(grid, config, UpdateCoefficients(**kw))


def test_global_pair_is_identical_on_packed_and_dense_shards(monkeypatch):
    from beamz.simulation.cuda.storage import material_blocks as mb

    original = _program()
    program, table = paired_coefficients(original, lossless_electric_source)
    assert isinstance(table, PairedDrive)
    assert program.coefficients is not original.coefficients
    eps = original.grid.eps_x
    full = table(eps)
    for begin in [0, 1]:
        part = _Partition({"ex": eps.shape, "hx": eps.shape}, 0, 2, begin, begin + 1)

        def local(part=part):
            return _local_coefficients(program, table, part, frozenset("xyz"))

        coeff = local()
        assert coeff.h_source_x == table.magnetic
        exact = full[begin : begin + 1]
        assert coeff.e_source_x.dtype == np.int32
        actual = unpack_material_blocks(coeff.e_decay_x, coeff.e_source_x, exact.shape)
        np.testing.assert_array_equal(actual, exact)
        with monkeypatch.context() as m:
            m.setattr(mb, "_pack_epsilon", lambda *args: None)
            dense = local()
        np.testing.assert_array_equal(dense.e_source_x, exact)
        assert dense.h_source_x == table.magnetic
        assert dense.e_decay_x == 1


@pytest.mark.parametrize("unsupported", ["magnetic", "loss", "graded", "palette"])
def test_nonuniform_or_incompatible_media_keep_original_coefficients(unsupported):
    p = _program()
    if unsupported == "graded":
        p.config.metric_kind = "rectilinear"
    elif unsupported == "magnetic":
        p.coefficients = p.coefficients._replace(h_source_y=np.float32(1.0))
    elif unsupported == "loss":
        p.coefficients = p.coefficients._replace(h_decay_z=np.float32(0.5))
    else:
        p.grid.eps_z = np.arange(1, 270, dtype=np.float32)

    def unexpected(*args):
        pytest.fail("ineligible material triggered a table probe")

    unchanged, table = paired_coefficients(p, unexpected)
    assert unchanged is p and table is unexpected
