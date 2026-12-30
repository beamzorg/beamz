"""Admission and cache identity for the packed temporal sweep."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from beamz.simulation.backend import _CudaOptions
from beamz.simulation.cuda.engine._contracts import _CPML
from beamz.simulation.cuda.engine._plan import _RESERVE_BYTES, _schedule
from tests.cuda_source_layout import CUDA_INCLUDE_FLAGS


def _plan(
    *,
    cells=(128, 128, 128),
    extra=100,
    keys=3,
    workspace=100,
    supported=True,
    shared_kib=88,
    major=8,
    packed=None,
    metric=0,
    savings=0,
    **options,
):
    module = SimpleNamespace(
        compiled_program_sha256="hash",
        compiled_temporal_sources=True,
        compiled_temporal_diagonal_materials=True,
        compiled_packed_temporal=supported,
        compiled_layered_material=bool(savings),
        layered_savings=lambda *args: savings,
        moving_resource_plan=lambda *a, **kw: dict(
            packed_extra_bytes=extra, observation_keys=keys
        ),
    )
    device = dict(
        multiprocessors=64, major=major, shared_memory_per_block_optin=shared_kib * 1024
    )
    return _schedule(
        (SimpleNamespace(shape=cells),) * _CPML.input_count,
        module,
        device,
        _CPML,
        1000,
        budget=_RESERVE_BYTES + 1000 + workspace,
        steps=options.pop("steps", 512),
        attributes=dict(metric_kind=metric, boundary_code=12 << 8),
        packed=packed,
        **options,
    )


def test_packed_temporal_priced_once_without_a_device_name():
    plan = _plan()
    assert plan.packed_temporal and plan.schedule == "temporal"
    assert (plan.depth, plan.observation_slots, plan.payload_bytes) == (4, 1, 1100)
    assert plan._available == 0
    assert _plan(keys=0).observation_slots == 0


@pytest.mark.parametrize(
    "options",
    [
        dict(extra=None),
        dict(workspace=99),
        dict(shared_kib=87),
        dict(major=7),
        dict(metric=1),
        dict(supported=False),
        dict(memory_policy="capacity"),
        dict(requested="ordinary"),
        dict(temporal_reason="incompatible"),
        dict(tensor=True),
        dict(steps=7),
        dict(cells=(47, 128, 128)),
    ],
)
def test_packed_override_respects_native_contract(options):
    assert not _plan(packed=True, **options).packed_temporal


@pytest.mark.parametrize(
    "options", [dict(cells=(72, 64, 128)), dict(keys=100_000), dict(steps=32)]
)
def test_sweep_avoids_poor_occupancy_and_dense_output(options):
    assert not _plan(**options).packed_temporal
    assert _plan(packed=True, **options).packed_temporal


def test_port_density_threshold_relaxes_with_more_parallel_work():
    assert _plan(keys=35_000).packed_temporal
    assert not _plan(keys=40_000).packed_temporal
    assert _plan(cells=(128, 128, 256), keys=80_000).packed_temporal
    assert not _plan(cells=(128, 128, 256), keys=90_000).packed_temporal


def test_packed_sweep_cannot_spend_layered_storage_savings():
    plan = _plan(savings=200, workspace=-100, packed=True)
    assert plan.schedule == "ordinary"
    assert plan.payload_bytes == 800
    assert plan.layered_savings_bytes == 200
    with pytest.raises(MemoryError):
        _plan(savings=99, workspace=-100, packed=True)


def test_sweep_options_are_part_of_resident_cache_key(monkeypatch):
    names = ("PACKED", "MIRROR", "SPARSE", "MONITOR_CONE")
    for name in names:
        monkeypatch.delenv(f"BEAMZ_CUDA_{name}", raising=False)
    options = _CudaOptions.from_env()
    assert (
        options.packed is None
        and options.mirror
        and options.skip_empty
        and options.monitor_cone
    )
    for name in names:
        monkeypatch.setenv(f"BEAMZ_CUDA_{name}", "0")
        assert _CudaOptions.from_env() != options
        monkeypatch.delenv(f"BEAMZ_CUDA_{name}")
    monkeypatch.setenv("BEAMZ_CUDA_PACKED", "unknown")
    with pytest.raises(ValueError, match="BEAMZ_CUDA_PACKED"):
        _CudaOptions.from_env()


def test_packed_overlap_and_halos(tmp_path):
    """Check both traversal directions with the real C++ planner on the CPU."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    directory = (
        Path(__file__).resolve().parents[2] / "cuda/src/temporal/stencils/packed"
    )
    source = tmp_path / "layout.cc"
    source.write_text(
        r"""
#include "packed.h"
#include <algorithm>
#include <cassert>
using namespace beamz::cuda::packed;

void check(int x, int y, int z, int w, bool zero_boundary = false) {
  const std::array<int,3> shape{z,y,x};
  if (!Supports(shape,w)) return;
  auto p = MakePlan(shape,w);
  p.zero_boundary = zero_boundary;
  const int width = zero_boundary ? x : p.pitch;
  const int height = zero_boundary ? y : p.height;
  assert(p.Bytes() == MakePlan(shape,w,false).Bytes());
  assert(p.tiles.size() <= p.capacity);
  size_t end = 0;
  for (int i = -1; i < 3; ++i) {
    const auto& r = i < 0 ? p.fields : p.history[i];
    const int c = i < 0 ? 6 : 4;
    assert(r.base == end && r.slot % (c*Brick*Rows) == 0);
    assert(r.slot <= p.fields.shift);
    end = r.Offset(1) + c*r.slot;
  }
  assert(end == p.bank_floats);
  for (auto& t : p.tiles) {
    if ((t.left+t.bottom+t.z)%7==0) t.flags |= Mixed;
    if (zero_boundary && (t.right == p.pitch || t.top == p.height)) continue;
    if ((t.left+t.bottom+t.z)%5==0) {
      t.flags |= Effects;
      t.effects = 1u << (t.left-t.x);
    }
  }
  Split(p);
  size_t volume = 0;
  int next = 0;
  for (const auto& b : p.bands) {
    assert(b.first == next && b.count > 0);
    int lo = p.pitch, hi = 0, first = p.pitch, last = 0;
    for (int i=0; i<b.count; ++i) {
      const auto& t = p.tiles[next++];
      // Match the footprint selected by Dispatch after subdivision.
      const int mask = t.flags >> AxisShift;
      const bool narrow = !(t.flags & Mixed) && (mask & 4) &&
                          (t.right <= 12 || (zero_boundary && t.left >= x-12));
      const bool short_y = (mask == 2 && (t.top <= 12 || (zero_boundary && t.bottom >= y-12)));
      const int sx = (t.flags & Effects) || narrow ? 16 : TileWidth;
      const int sy = (t.flags & (Effects|Mixed)) || short_y || (!narrow && (mask & (mask-1))) ?
                     16 : TileWidth;
      assert(t.left%4==0 && t.right%4==0 && t.left<t.right);
      assert(t.bottom<t.top && t.z<t.end);
      assert(t.x >= 0 && t.x+sx <= p.pitch);
      assert(t.x <= std::max(0,t.left-Depth));
      assert(t.x+sx >= std::min(width,t.right+Depth));
      assert(t.y >= 0 && t.y+sy <= p.height);
      assert(t.y <= std::max(0,t.bottom-Depth));
      assert(t.y+sy >= std::min(height,t.top+Depth));
      volume += size_t(t.right-t.left)*(t.top-t.bottom)*(t.end-t.z);
      lo=std::min(lo,t.x);
      hi=std::max(hi,t.x+sx);
      first=std::min(first,t.left);
      last=std::max(last,t.right);
    }
    const int span=std::max(hi-first,last-lo);
    assert(p.fields.shift >= 6ull*span*p.height*(z+1));
    assert(p.history[0].shift >= 4ull*span*p.height*(2*w+1));
    assert(p.history[1].shift >= 4ull*span*p.y_slab*(z+1));
    if (p.history[2].shift < 4ull*p.x_slab*p.height*(z+1)) {
      const int high=(x-w)&~3;
      assert(lo>=p.side || last<=high);
      assert(first>=p.side || hi<=high);
    }
  }
  assert(size_t(next)==p.tiles.size() && p.tiles.size()<=p.capacity);
  assert(volume==size_t(width)*height*(z+1));
}

int main() {
  for (int i=48;i<336;++i)
    for (int w : {1,4,5,7,8,9,12,16,19,23,29})
      check(i,48+(i*17%66),63,w);
  for (int i=48;i<336;i+=4)
    for (int w : {1,2,3,4,5,6,7,8})
      check(i,48+(i*17%68),63,w,true);
  for (int i : {384,512,1024,1536,2048}) check(i,80,80,12);
  for (int w : {8,12,16}) {
    auto p = Layout({256,256,256},w);
    size_t single = 6*p.fields.slot;
    for (auto r : p.history) single += 4*r.slot;
    assert(p.bank_floats*2 < 3*single);
  }
  // Splitting short monitor-only runs should give a finer causal bound
  // without a second work list on the device or a larger allocation.
  auto full = MakePlan({384,384,384},12);
  auto short_run = full;
  short_run.monitor_steps = 1000;
  Split(full);
  Split(short_run);
  assert(short_run.Bytes() == full.Bytes());
  assert(short_run.tiles.size() <= short_run.capacity);
  assert(short_run.tiles.size() > full.tiles.size());
  const auto long_run = [](const Tile& t) { return t.end-t.z > 48; };
  assert(std::none_of(short_run.tiles.begin(), short_run.tiles.end(), long_run));
  assert(std::any_of(full.tiles.begin(), full.tiles.end(), long_run));
  assert(!Supports({100000,100000,100000},12));
}
"""
    )
    binary = tmp_path / "layout"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            *CUDA_INCLUDE_FLAGS,
            "-I",
            str(directory),
            str(source),
            str(directory / "plan.cc"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
