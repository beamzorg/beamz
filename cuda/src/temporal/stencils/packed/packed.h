#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "native_moving.h"

namespace beamz::cuda::packed {

constexpr int Depth = 4;
constexpr int Brick = 8;
constexpr int Rows = 4;
constexpr int Threads = 256;
constexpr int TileWidth = 32;
constexpr int Output = TileWidth - 2 * Depth;
// Exchange two tangential components for each E level. Alternate between
// two H frames so the next phase can issue before the previous read ends.
constexpr int Frames = Depth + 2;
// Six incoming field planes and at most one axis of histories in the
// largest tile. Smaller tiles can fit all three axes in this budget.
constexpr int SharedBytes = (2 * Frames + 6 + 4) * TileWidth * TileWidth * sizeof(float);
// Low bits identify the tile's work. The three bits above them are
// the mask of CPML axes in the read footprint (z = 1, y = 2, x = 4).
constexpr int AxisShift = 8;
constexpr int Mixed = 32;
constexpr int Effects = moving::kMayHaveSources | moving::kMayObserve;

struct Tile {
  int x, y, z;  // low corner of the transverse read footprint and first output plane
  int left, right, bottom, top, end;
  int flags;
  int distance;
  int latest = INT32_MAX;
  float electric[3];
  uint32_t effects;  // local columns affected by sources or observations
};

// Endpoints of the same sliding storage at alternating four-step boundaries.
// The canonical views occupy contiguous component slots at the lower end.
struct Region {
  size_t base, slot, shift;

  size_t Offset(int bank) const { return base + bank * shift; }
};

struct Band {
  int first, count, reflected;
};

struct Plan {
  int nx, ny, nz;
  int pitch, height;
  size_t field_floats, bank_floats;
  Region fields, history[3];
  std::vector<int> cuts;
  std::vector<Band> bands;
  std::vector<Tile> alternate_tiles;
  std::vector<Band> alternate_bands;
  int side, layers, x_slab, y_slab, profile_stride;
  std::vector<Tile> tiles;
  // Capacity counts the most finely subdivided output jobs. The first
  // upload uses the same allocation for the unsplit classification pass.
  size_t capacity = 0;
  int max_planes, wall_planes;
  bool align = false;
  bool mirror_allowed = false, mirror = false;
  bool reverse = false;
  bool can_use_zero_boundary = false, zero_boundary = false;
  bool zero_start = false, skip_empty = false;
  int half_jobs = 0;
  int monitor_steps = 0;
  float* storage{};
  float* profiles{};
  float* Scratch() const { return storage + fields.base + 6 * fields.slot; }
  Tile* device_tiles{};

  size_t ProfileFloats() const { return 12 * 4 * size_t(profile_stride); }
  size_t Bytes() const { return (bank_floats + ProfileFloats()) * sizeof(float) + capacity * sizeof(Tile); }
};

bool Supports(const std::array<int, 3>& shape, int width);
Plan Layout(const std::array<int, 3>& shape, int width);
Plan MakePlan(const std::array<int, 3>& shape, int width, bool materialize = true);

void Split(Plan& plan);
int SelectBoundary(void* stream, Plan& plan, bool restored);

int Prepare(void* stream, const BeamzProgramLaunch& program, const BeamzBuffer* final,
            const BeamzNativeMovingWorkspace& workspace, Plan& plan);
int Convert(void* stream, const BeamzBuffer* fields, const Plan& plan, bool pack);
int Advance(void* stream, const BeamzProgramLaunch& program, const BeamzBuffer* final,
            const BeamzNativeMovingWorkspace& workspace, const Plan& plan, int offset, bool import_state,
            bool export_state);

}  // namespace beamz::cuda::packed
