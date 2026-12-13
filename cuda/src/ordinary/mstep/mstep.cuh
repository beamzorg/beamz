// Two-step column tiles. Eligibility and compact storage retain 8x16 quadrants.
#include "mstep_index.h"
#include "mstep_regions.h"
// CMake selects the validated defaults and leaves research-only schedules off.
// Compile-time switches retain exact A/B provenance without changing the
// schedule ABI or a graph-cache key within one loaded component. Standalone
// inclusion falls back to the original schedule unless explicitly configured.
#ifndef BEAMZ_CUDA_MSTEP_SKIP_FINAL_BARRIER
#define BEAMZ_CUDA_MSTEP_SKIP_FINAL_BARRIER 0
#endif
#ifndef BEAMZ_CUDA_MSTEP_EDGE_SPECIALIZE
#define BEAMZ_CUDA_MSTEP_EDGE_SPECIALIZE 0
#endif
#ifndef BEAMZ_CUDA_MSTEP_EXACT_INDEX
#define BEAMZ_CUDA_MSTEP_EXACT_INDEX 0
#endif
#ifndef BEAMZ_CUDA_MSTEP_REGISTER_CORE
#define BEAMZ_CUDA_MSTEP_REGISTER_CORE 0
#endif
#ifndef BEAMZ_CUDA_MSTEP_REGISTER_FOUR_CTAS
#define BEAMZ_CUDA_MSTEP_REGISTER_FOUR_CTAS 0
#endif
#ifndef BEAMZ_CUDA_MSTEP_EARLY_PREFETCH_WAIT
#define BEAMZ_CUDA_MSTEP_EARLY_PREFETCH_WAIT 0
#endif
#ifndef BEAMZ_CUDA_MSTEP_LAYOUT_SPECIALIZE
#define BEAMZ_CUDA_MSTEP_LAYOUT_SPECIALIZE 0
#endif
#ifndef BEAMZ_CUDA_MSTEP_CPML_AXIS_MASK
#define BEAMZ_CUDA_MSTEP_CPML_AXIS_MASK 0
#endif
#ifndef BEAMZ_CUDA_MSTEP_INPLACE_EDGES
#define BEAMZ_CUDA_MSTEP_INPLACE_EDGES 0
#endif
#ifndef BEAMZ_CUDA_MSTEP_FULL_INTERMEDIATES
#define BEAMZ_CUDA_MSTEP_FULL_INTERMEDIATES 0
#endif
#ifndef BEAMZ_CUDA_MSTEP_FULL_EDGE_TYPED
#define BEAMZ_CUDA_MSTEP_FULL_EDGE_TYPED 0
#endif
#ifndef BEAMZ_CUDA_MSTEP_FULL_EDGE_COEFFICIENTS
#define BEAMZ_CUDA_MSTEP_FULL_EDGE_COEFFICIENTS 0
#endif

template <int Phase, typename Other>
__device__ __forceinline__ float MstepCellAdvance(
    int component, float old, float decay, float source, float inv_spacing,
    Other other) {
#if BEAMZ_CUDA_MSTEP_TRACED_CELL
  const auto read = [&](int field, int version, int dz, int dy, int dx) {
    // The generated one-cell contract reads only the old same component and
    // the opposite family's staggered neighbours. The enclosing stage proves
    // the relative version: E reads updated H, H reads initial E.
    return field / 3 == Phase ? old : other(field % 3, dz, dy, dx);
  };
  const auto coefficient = [&](int kind, int c) {
    return kind == 0 ? decay : source;
  };
  if (component == 0)
    return beamz::cuda::generated::AdvanceYeeCell<Phase, 0>(inv_spacing, read, coefficient);
  if (component == 1)
    return beamz::cuda::generated::AdvanceYeeCell<Phase, 1>(inv_spacing, read, coefficient);
  return beamz::cuda::generated::AdvanceYeeCell<Phase, 2>(inv_spacing, read, coefficient);
#else
  const float curl = beamz::cuda::yee::InteriorCurl<Phase>(component, other, inv_spacing);
  return beamz::cuda::yee::AdvanceYeeField(Phase, old, decay, source, curl);
#endif
}

template <int X, int Y> struct MstepTile {
  static constexpr int wx = X + 4, wy = Y + 4;
  static constexpr int threads = wx * wy;
  static constexpr int input = PairStage<X, Y, 3>::offset;
  static constexpr size_t shared = (input + 3 * threads) * sizeof(float);
  static constexpr size_t packed_shared = shared + 3 * threads * sizeof(float);
};
template <int X, int Y>
__device__ __forceinline__ float &MstepInput(float *shared, int c, int y, int x) {
  return shared[MstepTile<X,Y>::input + c * MstepTile<X,Y>::threads + y * MstepTile<X,Y>::wx + x];
}
// Full field banks are canonical; compact addressing belongs only to edges.
struct MstepHScalars {
  float decay[3], source[3];
};

struct MstepRange {
  int ox, oy, mask, zb, zt;
};

__device__ __forceinline__ int MstepQuadrant(int iy, int ix) {
  return (iy >= 8 ? 2 : 0) + (ix >= 16 ? 1 : 0);
}

template <int X, int Y>
__device__ __forceinline__ MstepRange MstepColumn(
    const int* masks, const int* bounds, int ntx, int segment) {
  const int ox = blockIdx.x * X, oy = blockIdx.y * Y;
  const int mask = masks[(oy / 16) * ntx + ox / 32] >> MstepQuadrant(oy % 16, ox % 32);
  if (!mask) return {};
  const int zb = bounds[0] + blockIdx.z * segment;
  return {ox, oy, mask, zb, segment ? min(bounds[1], zb + segment) : bounds[1]};
}

template <bool ScalarH, int X, int Y>
struct MstepQuadrants {
  static constexpr bool column = true, boundary = false;
  const MstepHScalars& coefficients;
  int mask;

  __device__ bool Owns(int iy, int ix) const {
    return mask & (1 << MstepQuadrant(iy, ix));
  }

  __device__ float Input(float* shared, int component, int iy, int ix) const {
    return MstepInput<X, Y>(shared, component, iy, ix);
  }

  __device__ float Magnetic(const FusedYeePhase& launch, int component, int z, int y, int x,
                             float old, float curl) const {
    if constexpr (ScalarH) {
      return yee::AdvanceYeeField(0, old, coefficients.decay[component],
                                 coefficients.source[component], curl);
    } else {
      return MaterialUpdate<0, false>(launch, component, z, y, x, old, curl);
    }
  }
};

template <bool Packed, bool ScalarH, int X, int Y>
__global__ __launch_bounds__(MstepTile<X,Y>::threads) void MstepColumnCore(
    const __grid_constant__ FusedYeePhase h,
    const __grid_constant__ FusedYeePhase e,
    const __grid_constant__ PairFieldOutputs final,
    const __grid_constant__ BeamzBuffer masks,
    const __grid_constant__ BeamzBuffer bounds, int segment) {
  const auto [ox, oy, mask, zb, zt] = MstepColumn<X, Y>(static_cast<const int*>(masks.data),
      static_cast<const int*>(bounds.data), masks.dims[1], segment);
  if (zb >= zt) return;
  MstepHScalars hc{};
  if constexpr (ScalarH) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      hc.decay[c] = static_cast<const float *>(h.inputs[6 + c].data)[0];
      hc.source[c] = static_cast<const float *>(h.inputs[9 + c].data)[0];
    }
  }
  extern __shared__ float shared[];
  for (int wave = 0; wave < zt - zb + 3; ++wave) {
    const int y = threadIdx.x / MstepTile<X,Y>::wx;
    const int x = threadIdx.x % MstepTile<X,Y>::wx;
    const int z = zb + wave - 2;
    const int gy = oy - 2 + y;
    const int gx = ox - 2 + x;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const auto &f = h.inputs[3 + c];
      MstepInput<X,Y>(shared, c, y, x) =
          BufferContains(f, z, gy, gx) ? Read3D(f, z, gy, gx) : 0.f;
    }
    __syncthreads();
    const MstepQuadrants<ScalarH, X, Y> quadrants{hc, mask};
    PairStages<Packed, X, Y>(std::make_integer_sequence<int, 4>{}, shared, h, e, final,
                             {ox, oy, zb, 0, 0, 0}, quadrants, wave);
  }
}

template <int X, int Y>
__device__ __forceinline__ float &MstepPackedInput(float *shared, int c, int z, int y, int x) {
  return shared[MstepTile<X,Y>::input + ((z & 1) * 3 + c) * MstepTile<X,Y>::threads + y * MstepTile<X,Y>::wx + x];
}

// Lean core for packed E and scalar H coefficients. Buffer metadata is lowered
// once on the host; plane coordinates/clamping are invariant along the column.
// The planner proves every dependency of an owned quadrant lies inside all six
// fields. Clamping affects only discarded halo results of partially owned
// tiles.
struct MstepCoreField {
  float *data;
  int row, plane;
};
struct MstepPublicationView {
  float *fields[6];
  const int *slots;
  const int *masks;
  const int *bounds;
  int qy, qx, mask_x, spare;
};
#if BEAMZ_CUDA_MSTEP_INPLACE_EDGES
MstepPublicationView MakeMstepPublicationView(
    const BeamzBuffer *fields, const BeamzBuffer &slots,
    const BeamzBuffer &masks, const BeamzBuffer &bounds) {
  MstepPublicationView result{};
  for (int c = 0; c < 6; ++c)
    result.fields[c] = static_cast<float *>(fields[c].data);
  result.slots = static_cast<const int *>(slots.data);
  result.masks = static_cast<const int *>(masks.data);
  result.bounds = static_cast<const int *>(bounds.data);
  result.qy = static_cast<int>(slots.dims[1]);
  result.qx = static_cast<int>(slots.dims[2]);
  result.mask_x = static_cast<int>(masks.dims[1]);
  result.spare = static_cast<int>(fields[0].dims[0] / 128 - 1);
  return result;
}

#endif

__device__ __forceinline__ bool MstepOwnsCoreCell(
    const MstepPublicationView &publication, int z, int y, int x) {
  if (z < publication.bounds[0] || z >= publication.bounds[1]) return false;
  const int mask = publication.masks[(y / 16) * publication.mask_x + x / 32];
  return mask & (1 << MstepQuadrant(y & 15, x & 31));
}

struct MstepPackedCoreView {
  MstepCoreField input[6], output[6];
  const uint32_t *codes[3];
  const float *tables[3], *h_decay[3], *h_source[3];
  int table_sizes[3], code_ranks[3], min_y, min_x;
  float inv;
#if BEAMZ_CUDA_MSTEP_INPLACE_EDGES
  MstepPublicationView publication;
#endif
};
template <int Layout = 0>
__device__ __forceinline__ float MstepMaterialSource(
    const MstepPackedCoreView &view, int component, int logical) {
  // Rank-two packed coefficients store one signed header per 32 cells.
  // A negative header points to one uniform value, a nonnegative header to
  // 32 exact dense values. It is not a byte-codebook ID array.
  return beamz::cuda::yee::PackedMaterialSource<Layout>(
      view.tables[component], view.table_sizes[component], view.codes[component],
      logical, view.code_ranks[component]);
}
struct MstepCoreLane {
  int ix, iy, x, y;
};
template <int X, int Y, int K>
__device__ __forceinline__ MstepCoreLane MstepMakeLane(int ox, int oy, int ny,
                                                       int nx) {
  using Stage = PairStage<X, Y, K>;
  int ix = threadIdx.x % Stage::sx, iy = threadIdx.x / Stage::sx;
  return {ix, iy, min(max(ox - 2 + (K + 1) / 2 + ix, 0), nx - 1),
          min(max(oy - 2 + (K + 1) / 2 + iy, 0), ny - 1)};
}
__device__ __forceinline__ int MstepCoreOffset(const MstepCoreField &f, int z,
                                               int y, int x) {
  return z * f.plane + y * f.row + x;
}

template <int X, int Y, int K, int Layout = 0, bool Publish = false>
__device__ __forceinline__ void
MstepPackedStage(float *shared, const MstepPackedCoreView &v,
                 const MstepHScalars &hc, const MstepCoreLane &lane, int z,
                 bool owned, const int (&logical)[3],
                 const int (&h_output)[3], int core_mask, int publish_zb,
                 int publish_zt) {
  using Stage = PairStage<X, Y, K>;
  constexpr int phase = K % 2, shift = phase == 1 ? 1 : 0;
  if (threadIdx.x < Stage::sx * Stage::sy) {
#if BEAMZ_CUDA_MSTEP_INPLACE_EDGES
    int publication_offset = -1;
    if constexpr (Publish && K < 2) {
      const int ox = blockIdx.x * X, oy = blockIdx.y * Y;
      const int x = ox - 2 + (K + 1) / 2 + lane.ix;
      const int y = oy - 2 + (K + 1) / 2 + lane.iy;
      // Stage K0/K1 lanes differ from final K3 lanes. Only this CTA's useful
      // XY rectangle and Z segment may publish, never a discarded halo.
      if (x >= ox && x < ox + X && y >= oy && y < oy + Y &&
          z >= publish_zb && z < publish_zt) {
        if (core_mask & (1 << MstepQuadrant(y - oy, x - ox))) {
          const auto &p = v.publication;
          const int slot = p.slots[(z * p.qy + y / 8) * p.qx + x / 16];
          // All missing quadrants alias one spare slot; publishing those
          // would create unrelated writers and is neither needed nor safe.
          if (slot >= 0 && slot < p.spare)
            publication_offset = slot * 128 + (y & 7) * 16 + (x & 15);
        }
      }
    }
#endif
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      auto other = [&](int component, int dz, int dy, int dx) {
        if constexpr (K == 0) {
          return MstepPackedInput<X,Y>(shared, component, z + dz, lane.iy + dy,
                                  lane.ix + dx);
        } else
          return PairStage<X, Y, K - 1>::At(shared, component, z + dz,
                                              lane.iy + shift + dy,
                                              lane.ix + shift + dx);
      };
      // c is unrolled; the same component/axis convention as all CUDA phases.
      float old;
      if constexpr (K == 0) {
        const auto &f = v.input[c];
        old = f.data[logical[c]];
      } else if constexpr (K == 1)
        old = MstepPackedInput<X,Y>(shared, c, z, lane.iy + 1, lane.ix + 1);
      else
        old = PairStage<X, Y, K - 2>::At(shared, c, z, lane.iy + 1,
                                           lane.ix + 1);
      float decay, source;
      if constexpr (phase == 0) {
        decay = hc.decay[c];
        source = hc.source[c];
      } else {
        decay = 1.f;
        source = MstepMaterialSource<Layout>(v, c, logical[c]);
      }
      const float next = MstepCellAdvance<phase>(c, old, decay, source, v.inv, other);
#if BEAMZ_CUDA_MSTEP_INPLACE_EDGES
      if constexpr (Publish && K < 2) {
        if (publication_offset >= 0)
          v.publication.fields[3 * phase + c][publication_offset] = next;
      }
#endif
      if constexpr (K == 3) {
        if (owned) {
          const auto &e = v.output[3 + c];
          const auto &h = v.output[c];
          e.data[logical[c]] = next;
          h.data[h_output[c]] =
              PairStage<X, Y, 2>::At(shared, c, z, lane.iy + 1, lane.ix + 1);
        }
      } else
        Stage::At(shared, c, z, lane.iy, lane.ix) = next;
    }
  }
  // E2 publishes only global final fields and reads the H2 ring. The caller
  // waits for the asynchronous E0 input plane, then executes a block barrier
  // before another wave can overwrite shared state. Thus that caller barrier
  // also covers E2's final H2 reads. On the terminal wave no shared successor
  // exists, so no final-stage barrier is needed at all.
  // K2's publication barrier can also certify the next E0 plane, avoiding a
  // second loop-end barrier. The prologue waves that do not execute K2 retain
  // the old completion barrier in the caller.
  if constexpr (BEAMZ_CUDA_MSTEP_EARLY_PREFETCH_WAIT && K == 2)
    __pipeline_wait_prior(0);
  if constexpr ((!BEAMZ_CUDA_MSTEP_SKIP_FINAL_BARRIER &&
                 !BEAMZ_CUDA_MSTEP_EARLY_PREFETCH_WAIT) || K != 3)
    __syncthreads();
}

template <int X, int Y, int Layout = 0, bool Publish = false>
__global__ __launch_bounds__(MstepTile<X,Y>::threads, 1) void MstepPackedColumnCore(
    const MstepPackedCoreView v, const int *masks, const int *bounds, int ntx, int segment) {
  const auto [ox, oy, mask, zb, zt] = MstepColumn<X, Y>(masks, bounds, ntx, segment);
  if (zb >= zt) return;
  const auto l0 = MstepMakeLane<X,Y,0>(ox, oy, v.min_y, v.min_x);
  const auto l1 = MstepMakeLane<X,Y,1>(ox, oy, v.min_y, v.min_x);
  const auto l2 = MstepMakeLane<X,Y,2>(ox, oy, v.min_y, v.min_x);
  const auto l3 = MstepMakeLane<X,Y,3>(ox, oy, v.min_y, v.min_x);
  const bool owned = mask & (1 << MstepQuadrant(l3.iy, l3.ix));
  const int wx = threadIdx.x % MstepTile<X,Y>::wx;
  const int wy = threadIdx.x / MstepTile<X,Y>::wx;
  const int gx = min(max(ox - 2 + wx, 0), v.min_x - 1);
  const int gy = min(max(oy - 2 + wy, 0), v.min_y - 1);
  MstepHScalars hc;
  // Carry linear addresses along the column rather than recomputing the
  // invariant y/x products in every stage of every wave. Full input/output
  // banks have identical canonical component pitches.
  int old_h[3], first_e[3], final_e[3], final_h[3], next_input[3];
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    hc.decay[c] = *v.h_decay[c];
    hc.source[c] = *v.h_source[c];
    old_h[c] = MstepCoreOffset(v.input[c], zb - 2, l0.y, l0.x);
    first_e[c] = MstepCoreOffset(v.input[3 + c], zb - 2, l1.y, l1.x);
    final_e[c] = MstepCoreOffset(v.input[3 + c], zb - 3, l3.y, l3.x);
    final_h[c] = MstepCoreOffset(v.output[c], zb - 3, l3.y, l3.x);
    next_input[c] = MstepCoreOffset(v.input[3 + c], zb, gy, gx);
  }
  extern __shared__ float shared[];
  // Two E0 planes rotate through the input ring. Prefetch p+2 after E1's last
  // use of p, while H2/E2 consume separate shared rings. The block waits before
  // the next wave may read a neighbour's asynchronous copy.
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const auto &f = v.input[3 + c];
    MstepPackedInput<X,Y>(shared, c, zb - 2, wy, wx) =
        f.data[MstepCoreOffset(f, zb - 2, gy, gx)];
    MstepPackedInput<X,Y>(shared, c, zb - 1, wy, wx) =
        f.data[MstepCoreOffset(f, zb - 1, gy, gx)];
  }
  __syncthreads();
  const int waves = zt - zb + 3;
  for (int wave = 0; wave < waves; ++wave) {
    int p = zb + wave - 2;
    MstepPackedStage<X,Y,0,Layout,Publish>(shared, v, hc, l0, p, owned, old_h, final_h, mask, zb, zt);
    if (wave >= 1)
      MstepPackedStage<X,Y,1,Layout,Publish>(shared, v, hc, l1, p, owned, first_e, final_h, mask, zb, zt);
    if (wave + 1 < waves) {
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const auto &f = v.input[3 + c];
        __pipeline_memcpy_async(&MstepPackedInput<X,Y>(shared, c, p + 2, wy, wx),
                                f.data + next_input[c], sizeof(float));
      }
      __pipeline_commit();
    }
    if (wave >= 2)
      MstepPackedStage<X,Y,2,Layout,Publish>(shared, v, hc, l2, p - 1, owned, old_h, final_h, mask, zb, zt);
    if (wave >= 3)
      MstepPackedStage<X,Y,3,Layout,Publish>(shared, v, hc, l3, p - 1, owned, final_e, final_h, mask, zb, zt);
    if (wave + 1 < waves) {
#if BEAMZ_CUDA_MSTEP_EARLY_PREFETCH_WAIT
      if (wave < 2) {
        __pipeline_wait_prior(0);
        __syncthreads();
      }
#else
      __pipeline_wait_prior(0);
      __syncthreads();
#endif
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        old_h[c] += v.input[c].plane;
        first_e[c] += v.input[3 + c].plane;
        final_e[c] += v.input[3 + c].plane;
        final_h[c] += v.output[c].plane;
        next_input[c] += v.input[3 + c].plane;
      }
    }
  }
}

#if BEAMZ_CUDA_MSTEP_REGISTER_CORE
#include "mstep_register.cuh"
#endif

struct MstepPoint {
  int z, y, x;
};

__device__ __forceinline__ MstepPoint MstepEdgeCell(
    const BeamzBuffer& cells, int index, int ny, int nx, MstepIndexDecode decode) {
  const int row = static_cast<const int*>(cells.data)[index];
#if BEAMZ_CUDA_MSTEP_EXACT_INDEX
  const int z = MstepQuotient(static_cast<uint32_t>(row), decode.plane);
  const int plane_row = row - z * ny * nx;
  const int y = MstepQuotient(static_cast<uint32_t>(plane_row), decode.x);
  const int x = plane_row - y * nx;
#else
  const int z = row / (ny * nx), y = (row / nx) % ny, x = row % nx;
#endif
  return {z, y, x};
}

template <int Phase, bool Cpml, bool Packed, bool UniformCpml = false,
          bool HasMetallicEdges = true>
__global__ void MstepEdgePhase(const __grid_constant__ StreamedYeePhase launch,
                               const __grid_constant__ BeamzBuffer cells,
                               int ny, int nx, const MstepIndexDecode decode) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= cells.dims[0]) return;
  const auto [z, y, x] = MstepEdgeCell(cells, index, ny, nx, decode);
#if BEAMZ_CUDA_MSTEP_CPML_AXIS_MASK || BEAMZ_CUDA_MSTEP_EDGE_SPECIALIZE
  if constexpr (Cpml && UniformCpml) {
    const int coordinate[] = {z, y, x};
    int axes = 0;
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
      if (MstepCpmlAxisMayBeActive(coordinate[axis], launch.uniform_cpml_thickness,
                                   launch.outputs[0].dims[axis],
                                   launch.outputs[1].dims[axis],
                                   launch.outputs[2].dims[axis]))
        axes |= 1 << axis;
    }
#if BEAMZ_CUDA_MSTEP_CPML_AXIS_MASK
    // Only proven-inactive axes bypass the recurrence. Included axes retain
    // CorrectCpml's own staggered-extent, precision and packed-index checks.
    switch (axes) {
      case 0: return YeeUpdate<Phase, true, 0, Packed, HasMetallicEdges, true, true, 0>::Apply(launch, z, y, x);
      case 1: return YeeUpdate<Phase, true, 0, Packed, HasMetallicEdges, true, true, 1>::Apply(launch, z, y, x);
      case 2: return YeeUpdate<Phase, true, 0, Packed, HasMetallicEdges, true, true, 2>::Apply(launch, z, y, x);
      case 3: return YeeUpdate<Phase, true, 0, Packed, HasMetallicEdges, true, true, 3>::Apply(launch, z, y, x);
      case 4: return YeeUpdate<Phase, true, 0, Packed, HasMetallicEdges, true, true, 4>::Apply(launch, z, y, x);
      case 5: return YeeUpdate<Phase, true, 0, Packed, HasMetallicEdges, true, true, 5>::Apply(launch, z, y, x);
      case 6: return YeeUpdate<Phase, true, 0, Packed, HasMetallicEdges, true, true, 6>::Apply(launch, z, y, x);
      case 7: return YeeUpdate<Phase, true, 0, Packed, HasMetallicEdges, true, true, 7>::Apply(launch, z, y, x);
    }
#else
    // The first-step compact queue includes monitor samples and dependencies
    // around core ownership boundaries, not only physical absorbing cells.
    // Prove all three components are outside every absorbing slab before
    // bypassing the six recurrence eligibility tests and wall predicates.
    if (!axes) {
      YeeUpdate<Phase, false, 0, Packed, false, false, true>::Apply(launch, z, y, x);
      return;
    }
#endif
  }
#endif
  YeeUpdate<Phase, Cpml, 0, Packed, HasMetallicEdges, UniformCpml, true>::Apply(
      launch, z, y, x);
}

template <int Phase, bool Cpml, bool Packed, bool UniformCpml, bool CopyCore, bool HasMetallicEdges = true, int CoefficientLayout = 0>
__global__ void MstepFullEdgePhase(
    const __grid_constant__ StreamedYeePhase launch,
    const __grid_constant__ BeamzBuffer cells, int ny, int nx,
    const MstepIndexDecode decode, const MstepPublicationView publication) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= cells.dims[0]) return;
  const auto [z, y, x] = MstepEdgeCell(cells, index, ny, nx, decode);
  if constexpr (CopyCore) {
    if (MstepOwnsCoreCell(publication, z, y, x)) {
      const int slot = publication.slots[(z * publication.qy + y / 8) *
                                         publication.qx + x / 16];
      const int offset = slot * 128 + (y & 7) * 16 + (x & 15);
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const auto &out = launch.outputs[c];
        static_cast<float *>(out.data)[BeamzOffset3D<false>(out, z, y, x)] =
            publication.fields[Phase * 3 + c][offset];
      }
      return;
    }
  }
  // The core kernel has already finished all reads of the frozen input bank.
  // During each edge phase only this family is written; every neighbour read
  // is from the opposite family and therefore cannot race another row here.
  YeeUpdate<Phase, Cpml, 0, Packed, HasMetallicEdges, UniformCpml, false, -1,
            CoefficientLayout>::Apply(launch, z, y, x);
}

// All queues select exactly one phase, material representation and CPML
// specialization. Compact and full kernels keep distinct parameter lists.
enum class MstepEdgeMode { Compact, Full, Publish };

template <MstepEdgeMode Mode>
struct MstepEdgeQueue {
  cudaStream_t stream;
  const BeamzLaunch &launch;
  const BeamzBuffer &cells;
  int ny, nx;
  MstepPublicationView publication{};
  static constexpr bool compact = Mode == MstepEdgeMode::Compact;
  static constexpr bool typed = compact ? BEAMZ_CUDA_MSTEP_EDGE_SPECIALIZE
                                        : BEAMZ_CUDA_MSTEP_FULL_EDGE_TYPED;

  template <int Phase, bool Packed, bool Cpml, bool Uniform = false,
            bool Metallic = true, int Layout = 0>
  void Submit() const {
    const int blocks = (cells.dims[0] + 255) / 256;
    const auto decode = MakeMstepIndexDecode(ny, nx);
    if constexpr (compact)
      MstepEdgePhase<Phase, Cpml, Packed, Uniform, Metallic>
          <<<blocks, 256, 0, stream>>>(StreamedYeePhase(launch), cells, ny, nx, decode);
    else
      MstepFullEdgePhase<Phase, Cpml, Packed, Uniform,
                         Mode == MstepEdgeMode::Publish, Metallic, Layout>
          <<<blocks, 256, 0, stream>>>(StreamedYeePhase(launch), cells, ny, nx, decode, publication);
  }

  template <int Phase, bool Packed, bool Metallic>
  void Uniform() const {
    if constexpr (!compact && typed && BEAMZ_CUDA_MSTEP_FULL_EDGE_COEFFICIENTS) {
      if constexpr (Phase == 0) {
        bool scalar = true;
        for (int i = 6; i < 12; ++i)
          scalar &= launch.inputs[i].rank == 0 && launch.inputs[i].element_type == kBeamzF32;
        if (scalar) return Submit<Phase, Packed, true, true, Metallic, -1>();
      } else if constexpr (Packed) {
        const int layout = launch.inputs[9].rank;
        bool homogeneous = true;
        for (int c = 0; c < 3; ++c) {
          const auto &codes = launch.inputs[9 + c];
          const auto &table = launch.inputs[6 + c];
          homogeneous &= codes.rank == layout && codes.element_type == kBeamzS32 &&
              table.rank == 1 && table.element_type == kBeamzF32 &&
              table.dims[0] > 0 && table.dims[0] <= INT32_MAX;
        }
        if (homogeneous && layout == 1) return Submit<Phase, Packed, true, true, Metallic, 1>();
        if (homogeneous && layout == 2) return Submit<Phase, Packed, true, true, Metallic, 2>();
      }
    }
    Submit<Phase, Packed, true, true, Metallic>();
  }

  template <int Phase, bool Packed>
  void Dispatch() const {
    if (launch.uniform_cpml_thickness > 0) {
      if constexpr (typed)
        if (!launch.metallic_edges) return Uniform<Phase, Packed, false>();
      return Uniform<Phase, Packed, true>();
    }
    if (launch.nterms) return Submit<Phase, Packed, true>();
    Submit<Phase, Packed, false>();
  }

  cudaError_t Enqueue() const {
    if (!cells.dims[0]) return cudaSuccess;
    if (launch.phase == 0) Dispatch<0, false>();
    else if (launch.inputs[9].element_type == kBeamzS32) Dispatch<1, true>();
    else Dispatch<1, false>();
    return cudaGetLastError();
  }
};
