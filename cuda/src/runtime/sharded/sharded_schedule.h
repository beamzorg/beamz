#ifndef BEAMZ_CUDA_SHARDED_SCHEDULE_H_
#define BEAMZ_CUDA_SHARDED_SCHEDULE_H_

#include "sharded_uniform.h"

#ifdef __CUDACC__
#define BEAMZ_SCHEDULE __host__ __device__ inline
#else
#define BEAMZ_SCHEDULE inline
#endif

namespace beamz::cuda::sharded {

constexpr int kThreads = 128;
constexpr int kMaxBlocks = 65535;

BEAMZ_SCHEDULE int64_t CellCount(const BeamzBuffer& buffer) {
  return buffer.dims[0] * buffer.dims[1] * buffer.dims[2];
}

inline int LaunchBlocks(const BeamzLaunch& launch) {
  int64_t count = 0;
  for (int c = 0; c < 3; ++c) {
    const int64_t cells = CellCount(launch.outputs[c]);
    if (cells > count) count = cells;
  }
  const int64_t blocks = (count + kThreads - 1) / kThreads;
  return static_cast<int>(blocks > kMaxBlocks ? kMaxBlocks : blocks);
}

// ValidBuffer restricts every buffer to INT_MAX elements. Coordinates can use
// 32-bit division while the grid-stride increment stays 64-bit to avoid overflow
// after the final iteration. Phase and component are fixed for each traversal.
template <int Phase, int Component>
BEAMZ_SCHEDULE void UpdateComponent(const ShardPhase<false, false>& view, int64_t first,
                                    int64_t stride) {
  const auto* extent = view.output[Component].extent;
  const int nx = extent[2], ny = extent[1];
  const int64_t count = int64_t(extent[0]) * ny * nx;
  for (int64_t index = first; index < count; index += stride) {
    const int cell = static_cast<int>(index);
    const int row = cell / nx;
    const int point[3] = {row / ny, row % ny, cell % nx};
    UpdateUniformPoint<Phase, Component, -1, true, true>(view, point);
  }
}

BEAMZ_SCHEDULE void UpdateThread(const ShardPhase<false, false>& view, int phase,
                                 int64_t first, int64_t stride) {
  if (view.axis < 0 || view.axis > 2) return;
  if (phase == 0) {
    UpdateComponent<0, 0>(view, first, stride);
    UpdateComponent<0, 1>(view, first, stride);
    UpdateComponent<0, 2>(view, first, stride);
  } else {
    UpdateComponent<1, 0>(view, first, stride);
    UpdateComponent<1, 1>(view, first, stride);
    UpdateComponent<1, 2>(view, first, stride);
  }
}

BEAMZ_SCHEDULE void UpdateThread(const BeamzLaunch& launch, int64_t first,
                                 int64_t stride) {
  UpdateThread(PrepareGeneral(launch), launch.phase, first, stride);
}

}  // namespace beamz::cuda::sharded
#undef BEAMZ_SCHEDULE
#endif
