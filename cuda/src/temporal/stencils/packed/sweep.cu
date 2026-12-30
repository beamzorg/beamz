// Four-level plane sweep over overlapping, aligned Yee field regions. Shared
// rows and warp shuffles exchange the two tangential components of each face.
// Retain the native CPML state, sparse observation map and source semantics.
#include <algorithm>
#include <type_traits>
#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include "abi_layout.h"
#include "kernels.h"
#include "launch.h"
#include "yee_primitives.cuh"
#include "mstep_index.h"
#include "packed.h"
#define BEAMZ_CUDA_TEMPORAL_CELL_ONLY
#include "temporal/kernel.cuh"

namespace beamz::cuda::packed {
namespace {
// Only source-bearing tiles need the pre-E exchange barrier. Observation
// tiles publish intermediate samples but can use the regular E pipeline.
enum Work { Plain, Inject, ObserveOnly, LocalDrive };
namespace native = beamz::cuda::moving_native;
using native::Parameters;

struct Geometry {
  int pitch, height, planes;
  int side, layers, x_slab, y_slab, profile_stride;
  int mirror_y, skip_empty, reverse;
  int nx, ny, zero_boundary;
  const float4* profiles;
  float *psi[3], *next[3];
  // Consecutive z planes of an 8 x 4 column stay on the same small set of
  // pages. One 32-byte sector covers eight consecutive x samples.
  __device__ __forceinline__ int Column(int x, int y) const {
    return (x / Brick) * (height / Rows) + y / Rows;
  }
  __device__ __forceinline__ size_t Index(int x, int y, int z) const {
    return (size_t(Column(x, y)) * planes + z) * (6 * Brick * Rows) + (y % Rows) * Brick + (x % Brick);
  }
  __device__ __forceinline__ static int Pair(int term) {
    // z: 1/2, y: 0/5, x: 3/4. The electric family follows the magnetic one.
    return 2 * (term / 6) + int(term % 6 == 2 || term % 6 >= 4);
  }
  __device__ __forceinline__ int History(int axis, int x, int y, int z) const {
    int rows = height, depth = planes;
    if (axis == 0) {
      depth = 2 * layers + 1;
      if (z >= layers) z += depth - planes;
    } else if (axis == 1) {
      rows = y_slab;
      if (y >= ((layers + Rows - 1) / Rows) * Rows) y += rows - height;
    } else {
      if (x >= side) x += side - ((nx - layers) & ~3);
    }
    return (((x / Brick) * (rows / Rows) + y / Rows) * depth + z) * (4 * Brick * Rows) + (y % Rows) * Brick +
           (x % Brick);
  }
  __device__ __forceinline__ bool Covered(int axis, int x, int y, int z) const {
    if (unsigned(z) >= unsigned(planes)) return false;
    if (axis == 0) return z < layers || z >= planes - layers - 1;
    if (axis == 1) return y < layers || (y >= ny - layers && y <= ny);
    return x < layers || (x >= ((nx - layers) & ~3) && x <= nx);
  }
};

Geometry Shape(const Plan& plan, int bank = 0) {
  Geometry g{plan.pitch,  plan.height, plan.nz + 1, plan.side,
             plan.layers, plan.x_slab, plan.y_slab, plan.profile_stride};
  g.mirror_y = plan.mirror ? plan.ny : 0;
  g.skip_empty = plan.skip_empty;
  g.reverse = plan.reverse;
  g.nx = plan.nx;
  g.ny = plan.ny;
  g.zero_boundary = plan.zero_boundary;
  for (int a = 0; a < 3; ++a) {
    g.psi[a] = plan.storage + plan.history[a].Offset(bank);
    g.next[a] = plan.storage + plan.history[a].Offset(1 - bank);
  }
  g.profiles = reinterpret_cast<const float4*>(plan.profiles) + 2 * Depth;
  return g;
}

// E is polar, H is axial. On reflection through a y-normal plane the
// staggered components change sign for the even-polarization solution. A curl history transforms as the
// field to which it contributes, including for a normal derivative.
__device__ constexpr bool StaggeredY(int field) {
  return field == 0 || field == 2 || field == 4;
}

__global__ void CheckReflection(const __grid_constant__ Parameters p, int* asymmetric) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  bool reject = false;
  const auto& e = p.phase[1];
  for (int c = 0; c < 3; ++c) {
    const auto& f = e.own[c];
    const int half = f.y / 2;
    if (i >= f.z * half * f.x) continue;
    const int x = i % f.x, y = i / f.x % half, z = i / (f.x * half);
    const auto value = [&](int row) {
      return trace_native::BlockCoefficient(e.tables[c], e.codes[c], (z * f.y + row) * f.x + x);
    };
    reject |= value(y) != value(f.y - 1 - y);
  }
  if (__any_sync(~0u, reject)) {
    if ((threadIdx.x & 31) == 0) atomicOr(asymmetric, 3);
  }
  if (blockIdx.x) return;
  for (int family = 0; family < 2; ++family)
    for (int term : {0, 5}) {
      const auto& psi = p.phase[family].psi[term];
      for (int j = threadIdx.x; j < psi.low; j += blockDim.x) {
        const int other = 2 * psi.low - 1 - j;
        if (psi.a[j] != psi.a[other] || psi.b[j] != psi.b[other] || psi.inv[j] != psi.inv[other])
          atomicOr(asymmetric, 3);
      }
    }
  for (int group = 0; group < 9; ++group) {
    const int field = group < 3 ? group + 3 : group - 3;
    const auto& src = group < 3 ? p.pre_e[group] : p.sources[field];
    const int height = p.physical_n[1] + !StaggeredY(field);
    for (int j = threadIdx.x; j < src.count; j += blockDim.x)
      if (int64_t(src.starts[3 * j + 1]) * 2 + src.ny != height) atomicOr(asymmetric, 3);
    for (size_t j = threadIdx.x; j < size_t(src.count) * src.nz * src.ny * src.nx; j += blockDim.x) {
      const int y = j / src.nx % src.ny;
      const auto pair = src.coefficients[j + int64_t(src.ny - 1 - 2 * y) * src.nx];
      const float reflected = StaggeredY(field) ? -pair : pair;
      const int reject =
          int(src.coefficients[j] != reflected) | (int(src.coefficients[j] != -reflected) << 1);
      if (reject) atomicOr(asymmetric, reject);
    }
  }
}

// Only the next four rows can enter the retained half's domain of
// dependence. The rest of the reflected state is reconstructed on export.
__global__ void ReflectHalo(Geometry g, float* fields) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int x = i % g.pitch, z = i / (g.pitch * Depth);
  if (z >= g.planes) return;
  const int y = g.mirror_y / 2 + 1 + i / g.pitch % Depth;
  const auto dst = g.Index(x, y, z);
  const auto even = g.Index(x, g.mirror_y - y, z);
  const auto odd = g.Index(x, g.mirror_y - y - 1, z);
#pragma unroll
  for (int c = 0; c < 6; ++c)
    fields[dst + Brick * Rows * c] =
        (StaggeredY(c) ? -fields[odd + Brick * Rows * c] : fields[even + Brick * Rows * c]) *
        (g.reverse ? -1.f : 1.f);
#pragma unroll
  for (int slot = 0; slot < 12; ++slot) {
    const int axis = yee::CpmlAxis(slot % 6);
    if (axis == 1 || !g.Covered(axis, x, y, z)) continue;
    const bool invert = StaggeredY(slot / 2);
    const int source = g.mirror_y - y - int(invert);
    auto* hist = g.next[axis] + Geometry::Pair(slot) * Brick * Rows;
    const float value = hist[g.History(axis, x, source, z)];
    hist[g.History(axis, x, y, z)] = (invert != g.reverse) ? -value : value;
  }
}

__global__ void ExpandProfiles(const __grid_constant__ Parameters p, Geometry g) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 12 * g.profile_stride) return;
  const int slot = i / g.profile_stride, pos = i % g.profile_stride - 2 * Depth;
  const int family = slot / 6, term = slot % 6, axis = yee::CpmlAxis(term);
  const auto& psi = p.phase[family].psi[term];
  const int size = p.physical_n[axis] + family;
  const int j = yee::CpmlIndex(pos, size, psi.low, psi.high);
  float4 value = make_float4(0.f, 0.f, 1.f, 0.f);
  if (pos >= 0 && pos < size && j >= 0) value = make_float4(psi.a[j], psi.b[j], psi.inv[j], 1.f);
  const_cast<float4*>(g.profiles)[i - 2 * Depth] = value;
}

// Convert one component at a time through the unused band. A final
// in-place square transpose interleaves the components of each brick.
// Partition each padded component into C equal ranges and exchange the
// range and component indices. This permutation is its own inverse.
template <int C>
__device__ __forceinline__ size_t Unzipped(size_t index, size_t slot) {
  constexpr int plane = Brick * Rows;
  const unsigned length = unsigned(slot / C);
  const unsigned brick = unsigned(index / (C * plane));
  const unsigned group = brick / (length / plane);
  return size_t(brick % (length / plane)) * (C * plane) + group * plane + index % plane;
}

template <int C>
__global__ void Interleave(float* base, size_t slot) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= slot / C) return;
  constexpr int plane = Brick * Rows;
  const size_t index = (i / plane) * (C * plane) + i % plane;
#pragma unroll
  for (int a = 0; a < C; ++a)
#pragma unroll
    for (int b = a + 1; b < C; ++b) {
      auto& left = base[a * slot + index + b * plane];
      auto& right = base[b * slot + index + a * plane];
      const float tmp = left;
      left = right;
      right = tmp;
    }
}

template <bool Pack>
__global__ void TransposeHistory(const __grid_constant__ Parameters p, Geometry g, int axis, int slot,
                                 size_t length, float* scratch) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = g.layers, width = axis == 2 ? g.x_slab : g.pitch;
  const int height = axis == 1 ? g.y_slab : g.height;
  const int depth = axis == 0 ? 2 * g.layers + 1 : g.planes;
  if (i >= width * height * depth) return;
  int x = i % width, y = i / width % height, z = i / (width * height);
  if (axis == 0 && z >= g.layers) z += g.planes - depth;
  if (axis == 1 && y >= ((g.layers + Rows - 1) / Rows) * Rows) y += g.height - height;
  if (axis == 2 && x >= g.side) x += ((g.nx - g.layers) & ~3) - g.side;
  const int pos = axis == 0 ? z : axis == 1 ? y : x;
  const int term = slot % 6, family = slot / 6;
  const auto& psi = p.phase[family].psi[term];
  const auto& f = p.phase[family].own[term / 2];
  const int index = yee::CpmlIndex(pos, p.physical_n[axis] + family, n, n);
  const auto packed =
      (axis == 0 ? index : z) * psi.plane + (axis == 1 ? index : y) * psi.row + (axis == 2 ? index : x);
  const bool live = index >= 0 && x < f.x && y < f.y && z < f.z;
  if constexpr (Pack) {
    scratch[Unzipped<4>(g.History(axis, x, y, z), length)] = live ? psi.input[packed] : 0.f;
  } else if (live) {
    const bool reflect = g.mirror_y && y > g.mirror_y / 2;
    const auto src = g.History(axis, x, reflect ? f.y - 1 - y : y, z);
    const float value = psi.input[Unzipped<4>(src, length)];
    scratch[packed] = g.zero_boundary && (x == g.nx || y == g.ny)    ? 0.f
                      : reflect && StaggeredY(slot / 2) != g.reverse ? -value
                                                                     : value;
  }
}

template <bool Pack>
__global__ void Transpose(MstepCompactField f, Geometry g, int c, size_t length, float* scratch) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int x = i % g.pitch, y = (i / g.pitch) % g.height, z = i / (g.pitch * g.height);
  if (z >= g.planes) return;
  const bool live = x < f.x && y < f.y && z < f.z;
  const int j = z * f.plane + y * f.row + x;
  if constexpr (Pack) {
    scratch[Unzipped<6>(g.Index(x, y, z), length)] = live ? f.data[j] : 0.f;
  } else if (live) {
    const bool reflect = g.mirror_y && y > g.mirror_y / 2;
    const auto src = g.Index(x, reflect ? f.y - 1 - y : y, z);
    const float value = f.data[Unzipped<6>(src, length)];
    scratch[j] = g.zero_boundary && (x == g.nx || y == g.ny) ? 0.f
                 : reflect && StaggeredY(c) != g.reverse     ? -value
                                                             : value;
  }
}

template <int C, class Transform>
cudaError_t ConvertRegion(cudaStream_t stream, const Plan& plan, const Region& r, bool pack,
                          Transform transform) {
  auto* base = plan.storage + r.base;
  const auto transpose = [&] { Interleave<C><<<(r.slot / C + 255) / 256, 256, 0, stream>>>(base, r.slot); };
  if (!pack) transpose();
  for (int c = 0; c < C; ++c) {
    transform(c);
    auto error = cudaMemcpyAsync(base + c * r.slot, plan.Scratch(), r.slot * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream);
    if (error != cudaSuccess) return error;
  }
  if (pack) transpose();
  return cudaGetLastError();
}

bool Describe(Parameters& p, const BeamzProgramLaunch& program, const BeamzBuffer* final,
              const BeamzNativeMovingWorkspace& w, const Plan& plan, int offset) {
  auto h = program.h_ab, e = program.e_ab;
  for (int c = 0; c < 3; ++c) {
    h.outputs[c] = final[c];
    e.outputs[c] = final[c + 3];
  }
  int unused;
  if (h.metric_kind || e.metric_kind || h.metallic_edges || e.metallic_edges || h.nterms != 6 ||
      e.nterms != 6 || e.tensor || h.tensor || !(w.data_flags & moving::kLosslessIsotropicH) ||
      !(w.data_flags & moving::kBlockPackedE) ||
      !MakeMstepCompactEdge(h, &p.phase[0], &unused, false, w.cpml_widths.data()) ||
      !MakeMstepCompactEdge(e, &p.phase[1], &p.material_layout, false, w.cpml_widths.data() + 6) ||
      !trace_native::PrepareGrid(p) || p.material_layout != 2 || program.source_group_count != 9 ||
      p.physical_n[2] != plan.nx || p.physical_n[1] != plan.ny || p.physical_n[0] != plan.nz)
    return false;
  for (int family = 0; family < 2; ++family)
    for (int term = 0; term < 6; ++term) {
      auto& psi = p.phase[family].psi[term];
      if (psi.low != w.cpml_widths[0].low || psi.high != psi.low || psi.input != psi.output || !psi.input)
        return false;
    }
  p.depth = Depth;
  p.macro_step = offset;
  p.isotropic_h = true;
  p.h_source = w.h_source[0];
  p.current_step = static_cast<const int32_t*>(program.source_groups[0].current_step.data);
  p.scatters = w.scatters;
  std::copy(w.scatter_offsets.begin(), w.scatter_offsets.end(), p.scatter_offsets);
  for (int i = 0; i < 9; ++i) {
    auto& source = i < 3 ? p.pre_e[i] : p.sources[i - 3];
    if (!trace_native::MakeSource(program.source_groups[i], &source)) return false;
    if (i < 3 && (source.count || w.scatter_offsets[i] != w.scatter_offsets[i + 1])) p.pre_e_mask |= 1u << i;
  }
  p.observation = w.observation;
  p.observation_tiles = w.observation_tiles;
  p.observation_leaf = w.observation_leaf;
  std::copy_n(w.observation_origin, 3, p.observation_origin);
  p.observation_nz = w.observation_grid[0];
  p.observation_ny = w.observation_grid[1];
  p.observation_nx = w.observation_grid[2];
  return !w.volumes && w.depth == Depth;
}

__global__ void Classify(const __grid_constant__ Parameters p, Tile* tiles, bool reflect) {
  auto& t = tiles[blockIdx.x];
  const int z0 = max(t.z - Depth, 0), z1 = min(t.end + Depth, p.physical_n[0] + 1);
  const int x0 = t.x, y0 = t.y;
  unsigned flags = 0;
  __shared__ int distance;
  if (!threadIdx.x) distance = INT_MAX;
  __syncthreads();
  unsigned columns = 0;
  const auto range = [&](int start, int end) {
    const int first = max(0, start - x0), last = min(32, end - x0);
    if (first < last) columns |= (~0u << first) & (~0u >> (32 - last));
  };
  for (int i = 0; i < 9; ++i) {
    const auto& s = i < 3 ? p.pre_e[i] : p.sources[i - 3];
    for (int j = threadIdx.x; j < s.count; j += blockDim.x) {
      const auto* start = s.starts + (s.coincident ? 0 : j * 3);
      // In one full Yee update a dependency moves by at most one
      // positive and one negative axial edge. The distance between
      // source support and owned cells is a lower bound on arrival.
      const int forward = max(0, t.z - start[0] - s.nz + 1) + max(0, t.bottom - start[1] - s.ny + 1) +
                          max(0, t.left - start[2] - s.nx + 1);
      const int backward =
          max(0, start[0] - t.end + 1) + max(0, start[1] - t.top + 1) + max(0, start[2] - t.right + 1);
      atomicMin(&distance, max(forward, backward));
      if (start[0] < z1 && int64_t(start[0]) + s.nz > z0 && start[1] < y0 + TileWidth &&
          int64_t(start[1]) + s.ny > y0 && start[2] < x0 + TileWidth && int64_t(start[2]) + s.nx > x0) {
        flags |= moving::kMayHaveSources;
        range(start[2] - Depth, start[2] + s.nx + Depth);
      }
    }
  }
  if (p.scatters) {
    for (int group = 0; group < 9; ++group) {
      const auto& f = native::FinalField(p, group < 3 ? group + 3 : group - 3);
      for (int s = p.scatter_offsets[group]; s < p.scatter_offsets[group + 1]; ++s) {
        const auto& src = p.scatters[s];
        for (int i = threadIdx.x; i < (z1 - z0) * TileWidth; i += blockDim.x) {
          const int z = z0 + i / TileWidth, y = y0 + i % TileWidth;
          if (y >= f.y || z >= f.z) continue;
          const int base = (z * f.y + y) * f.x;
          int left = 0, right = src.count;
          while (left < right) {
            const int mid = (left + right) / 2;
            if (src.indices[mid] < base + x0)
              left = mid + 1;
            else
              right = mid;
          }
          for (; left < src.count; ++left) {
            const int x = src.indices[left] - base;
            if (x >= min(f.x, x0 + TileWidth)) break;
            flags |= moving::kMayHaveSources;
            range(x - Depth, x + Depth + 1);
          }
        }
      }
    }
  }
  // The reflected Yee support differs by one row between staggerings.
  // Flag the union here and leave exact field selection to Observe.
  const auto classify_rows = [&](int bottom, int top) {
    const int nx = (t.right + 15) / 16 - t.left / 16;
    const int ny = (top + 7) / 8 - bottom / 8;
    for (int i = threadIdx.x; i < (t.end - t.z) * ny * nx; i += blockDim.x) {
      const int x = t.left / 16 + i % nx - p.observation_origin[2];
      const int y = bottom / 8 + (i / nx) % ny - p.observation_origin[1];
      const int z = t.z + i / (nx * ny) - p.observation_origin[0];
      if (unsigned(x) >= unsigned(p.observation_nx) || unsigned(y) >= unsigned(p.observation_ny) ||
          unsigned(z) >= unsigned(p.observation_nz))
        continue;
      const int encoded = p.observation_tiles[(z * p.observation_ny + y) * p.observation_nx + x];
      if (encoded < 0) continue;
      const auto* rows = reinterpret_cast<const uint64_t*>(p.observation_leaf) + size_t(encoded >> 6) * 48;
      unsigned used = 0;
      for (int field = 0; field < 6; ++field)
        if (encoded & (1u << field))
          for (int j = 0; j < 8; ++j) used |= rows[field * 8 + j] & 65535;
      const int shift = (x + p.observation_origin[2]) * 16 - x0;
      columns |= shift < 0 ? used >> -shift : used << shift;
      flags |= moving::kMayObserve;
    }
  };
  if (p.observation_tiles) {
    classify_rows(t.bottom, t.top);
    const int ny = p.physical_n[1];
    if (reflect && t.bottom <= ny / 2) classify_rows(max(0, ny - t.top), ny + 1 - t.bottom);
  }
  // The certificate is over the complete read footprint, including halos.
  for (int c = 0; c < 3; ++c) {
    const auto& e = p.phase[1];
    const auto& f = e.own[c];
    const auto at = [&](int i) { return trace_native::BlockCoefficient(e.tables[c], e.codes[c], i); };
    const float ref = at((z0 * f.y + y0) * f.x + x0);
    if (!threadIdx.x) t.electric[c] = ref;
    const int ny = min(y0 + TileWidth, f.y) - y0;
    for (int i = threadIdx.x; i < (min(z1, f.z) - z0) * ny * TileWidth; i += blockDim.x) {
      const int x = x0 + i % TileWidth, y = y0 + i / TileWidth % ny, z = z0 + i / (TileWidth * ny);
      if (x < f.x && __float_as_uint(at((z * f.y + y) * f.x + x)) != __float_as_uint(ref)) flags |= Mixed;
    }
  }
  if (columns) atomicOr(&t.effects, columns);
  const int mixed = __syncthreads_or(flags & Mixed);
  const int source = __syncthreads_or(flags & moving::kMayHaveSources);
  const int observe = __syncthreads_or(flags & moving::kMayObserve);
  if (!threadIdx.x) t.distance = distance;
  if (!threadIdx.x)
    t.flags |= mixed * Mixed | source * moving::kMayHaveSources | observe * moving::kMayObserve;
}

template <int K>
struct alignas(K * sizeof(float)) Vector {
  float v[K];
};
template <int K>
struct Triple {
  Vector<K> c[3];
};
constexpr int Plane = Brick * Rows;
constexpr int Stride = 6 * Plane;

template <int K>
__device__ __forceinline__ Triple<K> Load(const float* ptr) {
  Triple<K> data;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    using Word = std::conditional_t<K == 4, float4, std::conditional_t<K == 2, float2, float>>;
    const auto value = __ldg(reinterpret_cast<const Word*>(ptr + Plane * c));
    data.c[c] = *reinterpret_cast<const Vector<K>*>(&value);
  }
  return data;
}

template <int K>
__device__ __forceinline__ void Store(float* ptr, Triple<K> data) {
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    using Word = std::conditional_t<K == 4, float4, std::conditional_t<K == 2, float2, float>>;
    *reinterpret_cast<Word*>(ptr + Plane * c) = *reinterpret_cast<const Word*>(&data.c[c]);
  }
}

template <int Axes, Work Detailed, int Cells>
struct Window
    : native::Environment<native::KernelFacts<2, true>, false, true, 5, false, Axes, false, false, true> {
  using Base =
      native::Environment<native::KernelFacts<2, true>, false, true, 5, false, Axes, false, false, true>;
  using Base::p;
  float electric[3];
  const Triple<Cells / Threads>* material;
  const Geometry& g;
  static constexpr int Count = 4 * ((Axes & 1) + ((Axes >> 1) & 1) + (Axes >> 2));
  Vector<Cells / Threads>* state;
  Vector<Cells / Threads>* pending;
  int lane, level;
  bool owner;
  static constexpr int K = Cells / Threads;
  // The issuing lane also consumes each asynchronous copy. SM86 benefits
  // from direct field loads in the large tiles, while other targets keep
  // the staged fields to limit register pressure. Histories stay staged.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
  static constexpr bool StageFields = K == 2 && Axes != 0;
#else
  static constexpr bool StageFields = K >= 2;
#endif
  Vector<K> local[6];
  Vector<K>* staged_psi;
  __device__ __forceinline__ void Prefetch(int z, int y, int x) {
    if constexpr (K >= 2 && Axes) {
#pragma unroll
      for (int axis = 0; axis < 3; ++axis)
        if (Axes & (1 << axis)) {
          const bool live = g.Covered(axis, x, y, (Axes & 1) ? z : 0);
          const int offset = live ? g.History(axis, x, y, z) : 0;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            __pipeline_memcpy_async(
                staged_psi + (j + (4 * __popc(Axes & ((1 << axis) - 1)))) * Threads + threadIdx.x,
                g.psi[axis] + offset + Plane * j, sizeof(Vector<K>), live ? 0 : sizeof(Vector<K>));
        }
      __pipeline_commit();
    }
  }

  __device__ __forceinline__ float Difference(int family, int, int axis, int z, int y, int x, float center,
                                              float adjacent) const {
    if constexpr (Axes != 0) {
      // With implicit high planes both wall strips fit the two-cell
      // kernels. The four-cell sweeps never reach a zero boundary.
      // Elide the predicate in staged kernels to avoid spilling registers.
      if ((K != 4 || !StageFields) && !family && axis && (Axes & (1 << axis))) {
        const int pos = axis == 1 ? y : x;
        if (g.zero_boundary && pos + 1 == p.physical_n[axis]) adjacent = 0.f;
      }
      if (family && (Axes & (1 << axis))) {
        const int pos = axis == 0 ? z : axis == 1 ? y : x;
        if (pos == 0 || pos == p.physical_n[axis]) return 0.f;
      }
    }
    return yee::ScaleYeeDifference(family ? center - adjacent : adjacent - center, p.phase[family].inv);
  }
  __device__ __forceinline__ static int Slot(int term) {
    int index = 0;
#pragma unroll
    for (int i = 0; i < 12; ++i)
      if (i < term && (Axes & (1 << yee::CpmlAxis(i % 6)))) ++index;
    return index;
  }
  float4 cached[2][(Axes == 4) ? K : 1];
  __device__ __forceinline__ float4 wall(int field, int axis, int pos, int channel) const {
    if constexpr (Axes == 2 || Axes == 4) return cached[field / 6][Axes == 4 ? lane : 0];
    return __ldg(g.profiles + channel * g.profile_stride + pos);
  }
  __device__ __forceinline__ float Coefficient(int kind, int field, int z, int y, int x) const {
    if (kind == 1 && field >= 3) {
      if (material) return material->c[field - 3].v[lane];
      return electric[field - 3];
    }
    if (kind == 1 && field < 3) return p.h_source;
    if (kind >= 2) {
      const int axis = yee::CpmlAxis(field % 6);
      const int pos = axis == 0 ? z : axis == 1 ? y : x;
      const int channel = field / 6 * 6 + (axis == 0 ? 1 : axis == 1 ? 0 : 3);
      const auto profile = wall(field, axis, pos, channel);
      return kind == 2 ? profile.x : kind == 3 ? profile.y : profile.z;
    }
    return Base::Coefficient(kind, field, z, y, x);
  }
  __device__ __forceinline__ bool LocalActive(int slot, int, int, int) const {
    return (Axes & (1 << yee::CpmlAxis(slot % 6))) != 0;
  }
  template <int Phase, bool Write>
  __device__ __forceinline__ void Transfer(int z, int y, int x) {
#pragma unroll
    for (int term = 0; term < 6; ++term) {
      const int axis = yee::CpmlAxis(term);
      if (!(Axes & (1 << axis))) continue;
      const int slot = 6 * Phase + term;
      if (level == (Write ? Depth - 1 : 0)) {
        const bool live = g.Covered(axis, x, y, (Axes & 1) ? z : 0);
        const int offset = live ? g.History(axis, x, y, z) + Geometry::Pair(slot) * Plane : 0;
        if constexpr (Write) {
          if (owner && live) *reinterpret_cast<Vector<K>*>(g.next[axis] + offset) = local[term];
        } else {
          if constexpr (K >= 2)
            local[term] =
                staged_psi[(Geometry::Pair(slot) + (4 * __popc(Axes & ((1 << axis) - 1)))) * Threads +
                           threadIdx.x];
          else
            local[term] = live ? *reinterpret_cast<const Vector<K>*>(g.psi[axis] + offset) : Vector<K>{};
        }
      } else {
        const int idx = (level - int(!Write)) * Count + Slot(slot);
        auto& value = (Write ? pending : state)[idx];
        if constexpr (Write)
          value = local[term];
        else
          local[term] = value;
      }
    }
  }
  __device__ __forceinline__ float LoadLocal(int slot, int, int, int) const {
    return local[slot % 6].v[lane];
  }
  __device__ __forceinline__ void StoreLocal(int slot, int, int, int, float v) {
    local[slot % 6].v[lane] = v;
  }
  __device__ __forceinline__ float Finish(int field, int time, int z, int y, int x, float value) const {
    if constexpr (Detailed == LocalDrive) {
      const auto& src = p.sources[field];
      if (!src.count) return value;
      const int i = z - __ldg(src.starts), j = y - __ldg(src.starts + 1), k = x - __ldg(src.starts + 2);
      if (unsigned(i) < unsigned(src.nz) && unsigned(j) < unsigned(src.ny) &&
          unsigned(k) < unsigned(src.nx)) {
        const int spatial = (i * src.ny + j) * src.nx + k;
        const int tick = min(*p.current_step + p.macro_step + time - 1, src.ntime - 1);
        const float a = __ldg(src.coefficients + spatial), b = __ldg(src.waveforms + tick);
        if (src.count == 1) return __fmaf_rn(a, b, value);
        const float c = __ldg(src.coefficients + spatial + src.nx * src.ny * src.nz);
        const float d = __ldg(src.waveforms + tick + src.ntime);
        return __fadd_rn(__fadd_rn(value, __fmul_rn(a, b)), __fmul_rn(c, d));
      }
      return value;
    }
    if constexpr (Detailed == ObserveOnly) {
      if (owner) native::Observe(p, field, time, z, y, x, value);
    } else if constexpr (Detailed == Inject) {
      if (!p.scatters || Base::Valid(field, z, y, x)) value = Base::Finish(field, time, z, y, x, value);
    }
    if constexpr (Detailed == ObserveOnly || Detailed == Inject) {
      if (owner && g.mirror_y) {
        const int row = g.mirror_y - y - int(StaggeredY(field));
        if (row > g.mirror_y / 2)
          native::Observe(p, field, time, z, row, x, StaggeredY(field) != g.reverse ? -value : value);
      }
    }
    return value;
  }
};

template <int Phase, Work Detailed, int Width, int K, class Env>
__device__ __forceinline__ Triple<K> Curl(Env& env, Triple<K> old, Triple<K> here, Triple<K> other,
                                          Vector<K>* exchange, int time, int z, int y, int x) {
  constexpr int Columns = Width / K;
  constexpr int d = Phase == 0 ? 1 : -1;
  const int t = threadIdx.x;
  env.template Transfer<Phase, false>(z, y, x);
  if constexpr (Phase || Detailed == Inject) {
    exchange[t] = here.c[0];
    exchange[t + Threads] = here.c[2];
  }
  constexpr int q = Phase == 0 ? 0 : K - 1;
  const float xy = __shfl_sync(~0u, here.c[1].v[q], (t + d) & (Columns - 1), Columns);
  const float xz = __shfl_sync(~0u, here.c[2].v[q], (t + d) & (Columns - 1), Columns);
  if constexpr (Phase || Detailed == Inject) __syncthreads();
  const int adjacent = (t + d * Columns) & (Threads - 1);
  const auto yx = exchange[adjacent], yz = exchange[adjacent + Threads];
  Triple<K> out;
#pragma unroll
  for (int j = 0; j < K; ++j) {
    env.lane = j;
    const auto read = [&](int field, int, int dz, int dy, int dx) {
      const int c = field % 3;
      if (field / 3 == Phase) return old.c[c].v[j];
      if (dz) return other.c[c].v[j];
      if (dy) return c == 0 ? yx.v[j] : yz.v[j];
      if (dx) {
        if (j + d >= 0 && j + d < K) return here.c[c].v[j + d];
        return c == 1 ? xy : xz;
      }
      return here.c[c].v[j];
    };
    constexpr bool checked = false;
    out.c[0].v[j] = trace_native::AdvanceNativeCell<Phase, 0, checked, true>(env, read, time, z, y, x + j);
    out.c[1].v[j] = trace_native::AdvanceNativeCell<Phase, 1, checked, true>(env, read, time, z, y, x + j);
    out.c[2].v[j] = trace_native::AdvanceNativeCell<Phase, 2, checked, true>(env, read, time, z, y, x + j);
  }
  env.template Transfer<Phase, true>(z, y, x);
  return out;
}

template <int Axes, Work Detailed, int Width, int K, bool Varying = false>
__device__ __forceinline__ void Sweep(const Parameters& p, const Geometry& g, const Tile& __restrict__ t,
                                      const float* __restrict__ input, float* __restrict__ output) {
  constexpr int Cells = Threads * K;

  // x runs within a warp. A lane owns K consecutive cells. The tile
  // computes a redundant halo of Depth cells, but only its disjoint
  // output box can publish fields, CPML histories or observations.
  const int ox = __ldg(&t.x), oy = __ldg(&t.y);
  const int origin = __ldg(&t.z), limit = __ldg(&t.end);
  const int left = t.left, right = t.right, bottom = t.bottom, top = t.top;
  const int x = ox + (threadIdx.x % (Width / K)) * K, y = oy + threadIdx.x / (Width / K);
  // Retire only complete warps outside the four-level dependence cone.
  if (__all_sync(~0u, y < bottom - Depth || y >= top + Depth || y > g.ny)) return;
  const bool live = x <= g.nx && y <= g.ny;
  const bool owner =
      live && x >= left && x < right && y >= bottom && y < top && (!g.mirror_y || y <= g.mirror_y / 2);
  extern __shared__ __align__(16) float scratch[];
  auto* frame = reinterpret_cast<Vector<K>*>(scratch);
  using W = Window<Axes, Detailed, Cells>;
  constexpr int extra = K >= 2 ? 6 + W::Count : 0;
  static_assert((2 * Frames + extra) * Cells * sizeof(float) <= SharedBytes);
  Vector<K> state[W::Count * (Depth - 1) + 1]{};
  W env{{p, 0},  {__ldg(&t.electric[0]), __ldg(&t.electric[1]), __ldg(&t.electric[2])},
        nullptr, g,
        state,   nullptr,
        0,       0,
        false};
  if constexpr (Axes == 4 || Axes == 2) {
#pragma unroll
    for (int f = 0; f < 2; ++f)
#pragma unroll
      for (int j = 0; j < (Axes == 4 ? K : 1); ++j) {
        const int pos = Axes == 4 ? x + j : y;
        env.cached[f][j] = __ldg(g.profiles + (f * 6 + (Axes == 4 ? 3 : 0)) * g.profile_stride + pos);
      }
  }
  const int first = max(0, origin - Depth), stop = limit + Depth;
  const size_t base = g.Index(x, y, 0);
  Triple<K> es[Depth]{}, hs[Depth + 1]{};
  [[maybe_unused]] Triple<K> coeff[Depth]{};
  auto load = [&](int plane) {
    return input + base + ((Axes & 1) ? min(plane, g.planes - 1) : min(plane, stop - 1)) * Stride;
  };
  if constexpr (Detailed != Inject) {
#pragma unroll
    for (int j = 0; j < 2 * Depth; ++j) frame[threadIdx.x + Threads * j] = {};
    __syncthreads();
  }
  constexpr bool Pipe = W::StageFields;
  auto* stage = frame + 2 * Frames * Threads;
  env.staged_psi = stage + 6 * Threads;
  [[maybe_unused]] auto prefetch = [&](const float* start) {
#pragma unroll
    for (int j = 0; j < 6; ++j)
      __pipeline_memcpy_async(stage + threadIdx.x + Threads * j, start + j * Plane, sizeof(Vector<K>));
    __pipeline_commit();
  };
  [[maybe_unused]] auto staged = [&](int component) {
    Triple<K> fields;
#pragma unroll
    for (int c = 0; c < 3; ++c) fields.c[c] = stage[threadIdx.x + Threads * (c + component)];
    return fields;
  };
  // Corner tiles keep three axes of CPML history live. Stage H in the
  // remaining shared memory to reduce register pressure in this case.
  constexpr bool UseShared = K == 2 && Axes == 7;
  auto* magnetic = reinterpret_cast<Triple<K>*>(env.staged_psi + Threads * W::Count);
  if constexpr (UseShared) {
    static_assert((2 * Frames + extra + 3 * Depth) * Cells * sizeof(float) <= SharedBytes);
#pragma unroll
    for (int j = 0; j < Depth; ++j) magnetic[threadIdx.x + Threads * j] = {};
  }
  auto* src = load(first);
  [[maybe_unused]] Triple<K> hn, en;
  if constexpr (Pipe) {
    prefetch(src);

  } else {
    hn = Load<K>(src);
    en = Load<K>(src + 3 * Plane);
  }
  env.Prefetch(first - 1, y, x);
#pragma unroll 1
  for (int z = first; z < stop; ++z) {
    Triple<K> h, e;
    if constexpr (Pipe || (K >= 2 && Axes)) __pipeline_wait_prior(0);
    if constexpr (Pipe) {
      h = staged(0);
      e = staged(3);
      prefetch(load(z + 1));
    } else {
      constexpr bool Prefetch = Axes == 0 || (K != 4 && Axes != 7);
      h = hn;
      e = en;
      auto* next = load(z + int(Prefetch));
      hn = Load<K>(next);
      en = Load<K>(next + 3 * Plane);
      if constexpr (!Prefetch) {
        e = en;
        h = hn;
      }
    }
    // Keep every level a constant even when the boundary closure is too
    // large for the compiler's loop unroller. Dynamically indexed plane
    // arrays otherwise become hundreds of bytes of local memory per lane.
    [[maybe_unused]] Triple<K> material;
    if constexpr (Varying) {
      const auto& ph = p.phase[1];
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const auto& f = ph.own[c];
        const int offset = (min(z, f.z - 1) * f.y + min(y, f.y - 1)) * f.x;
#pragma unroll
        for (int j = 0; j < K; ++j)
          material.c[c].v[j] =
              trace_native::BlockCoefficient(ph.tables[c], ph.codes[c], offset + min(x + j, f.x - 1));
      }
    }
    // The next level consumes the previous plane of the preceding time.
    // Reverse staging keeps the old CPML histories live until then.
    Vector<K> pending[W::Count * (Depth - 1) + 1];
    env.pending = pending;
    const auto level = [&](auto step) {
      constexpr int s = decltype(step)::value;
      const int target = z - s - 1;
      env.owner = owner && target >= origin && target < limit;
      env.level = s;
      if constexpr (Varying) env.material = &coeff[s];
      auto* ef = Detailed == Inject ? frame : frame + 2 * Threads * s;
      auto low = es[s], high = e;
      // Reuse the two tangential components already staged for neighbors.
      if constexpr (Detailed != Inject && Axes != 0) {
        low.c[0] = ef[threadIdx.x];
        low.c[2] = ef[threadIdx.x + Threads];
      }
      if constexpr (Detailed == Inject) {
        env.flags = (t.flags & moving::kMayHaveSources) | (env.owner ? t.flags & moving::kMayObserve : 0);
        if (p.pre_e_mask && (env.flags & moving::kMayHaveSources)) {
#pragma unroll
          for (int c = 0; c < 3; ++c) {
            low.c[c].v[0] = env.PreElectric(3 + c, s + 1, target, y, x, low.c[c].v[0]);
            high.c[c].v[0] = env.PreElectric(3 + c, s + 1, target + 1, y, x, high.c[c].v[0]);
          }
        }
      }

      auto* hf = Detailed == Inject ? frame + 2 * Threads : frame + 2 * Threads * (Depth + (s & 1));
      auto& previousH = (UseShared && s < Depth) ? magnetic[threadIdx.x + Threads * s] : hs[s];
      auto& adjacentH = (UseShared && s + 1 < Depth) ? magnetic[threadIdx.x + Threads * (s + 1)] : hs[s + 1];
      auto h1 = Curl<0, Detailed, Width>(env, previousH, low, high, ef, s + 1, target, y, x);
      auto e1 = Curl<1, Detailed, Width>(env, low, h1, adjacentH, hf, s + 1, target, y, x);
      if constexpr (Detailed != Inject) {
        ef[threadIdx.x] = e.c[0];
        ef[threadIdx.x + Threads] = e.c[2];
      }
      if constexpr (Varying) {
        auto incoming = material;
        material = coeff[s];
        coeff[s] = incoming;
      }
      es[s] = e;
      previousH = h;
      e = e1;
      h = h1;
    };
    static_assert(Depth == 4);
    level(std::integral_constant<int, 0>{});
    env.Prefetch(z, y, x);
    level(std::integral_constant<int, 1>{});
    level(std::integral_constant<int, 2>{});
    level(std::integral_constant<int, 3>{});
#pragma unroll
    for (int k = 0; k < W::Count * (Depth - 1); ++k) state[k] = pending[k];
    hs[Depth] = h;
    if (owner && z >= origin + Depth) {
      auto* dst = output + base + (z - Depth) * Stride;
      Store(dst, h);
      Store(dst + 3 * Plane, e);
    }
  }
}

// A skipped destination can contain the previous strip's data. Publish
// zeros until a signal can reach this tile. Late, unobserved values die
// without any consumer and need no store.
__device__ __forceinline__ void ClearTile(const Geometry& g, const Tile& t, float* out) {
  const int width = (t.right - t.left) / 4;
  const int layer = width * (t.top - t.bottom);
  for (int i = threadIdx.x; i < layer * (t.end - t.z); i += Threads) {
    const int x = t.left + 4 * (i % width);
    const int y = t.bottom + i % layer / width;
    const int z = t.z + i / layer;
    if (g.mirror_y && y > g.mirror_y / 2) continue;
    const auto zero = make_float4(0.f, 0.f, 0.f, 0.f);
    auto* dst = out + g.Index(x, y, z);
#pragma unroll
    for (int c = 0; c < 6; ++c) *reinterpret_cast<float4*>(dst + c * Plane) = zero;
#pragma unroll
    for (int a = 0; a < 3; ++a)
      if (g.Covered(a, x, y, z)) {
        auto* psi = g.next[a] + g.History(a, x, y, z);
#pragma unroll
        for (int c = 0; c < 4; ++c) *reinterpret_cast<float4*>(psi + c * Plane) = zero;
      }
  }
}

// A single work queue allows a long interior column to run concurrently
// with several shorter intersections of absorbing faces.
__global__ __launch_bounds__(Threads, 1) void Dispatch(const __grid_constant__ Parameters p,
                                                       const __grid_constant__ Geometry g,
                                                       const Tile* __restrict__ tiles,
                                                       const float* __restrict__ in,
                                                       float* __restrict__ out) {
  const auto& t = tiles[blockIdx.x];
  if (g.skip_empty && !(t.flags & moving::kMayObserve)) {
    const int step = *p.current_step + p.macro_step + Depth;
    if (step > t.latest) return;
    if (step < t.distance) return ClearTile(g, t, out);
  }
  const int mask = t.flags >> AxisShift;
  if (mask == 0 && !(t.flags & (Mixed | Effects))) {
    Sweep<0, Plain, 32, 4>(p, g, t, in, out);
    return;
  }
  if (t.flags & moving::kMayHaveSources) {
    // At most two coincident profiles can be applied locally without a
    // pre-E exchange. Match the native one-source FMA and the two rounded
    // multiply/add pairs used by additive coincident sources.
    bool local = !p.scatters && !p.pre_e_mask && !(t.flags & moving::kMayObserve) && !g.mirror_y;
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      const auto& src = p.sources[c];
      local &= src.count < 2 || (src.count == 2 && src.coincident);
    }
    if (local) {
      if (mask)
        Sweep<7, LocalDrive, 16, 1, true>(p, g, t, in, out);
      else
        Sweep<0, LocalDrive, 16, 1, true>(p, g, t, in, out);
      return;
    }
    if (mask)
      Sweep<7, Inject, 16, 1, true>(p, g, t, in, out);
    else
      Sweep<0, Inject, 16, 1, true>(p, g, t, in, out);
    return;
  }
  if (t.flags & moving::kMayObserve) {
    if (mask)
      Sweep<7, ObserveOnly, 16, 1, true>(p, g, t, in, out);
    else
      Sweep<0, ObserveOnly, 16, 1, true>(p, g, t, in, out);
    return;
  }
  if (t.flags & Mixed) {
    if (mask)
      Sweep<7, Plain, 32, 2, true>(p, g, t, in, out);
    else
      Sweep<0, Plain, 32, 2, true>(p, g, t, in, out);
    return;
  }
  if ((t.right <= 12 || (g.zero_boundary && t.left >= g.nx - 12)) && (mask & 4)) {
    if (mask == 4)
      Sweep<4, Plain, 16, 2>(p, g, t, in, out);
    else if (mask == 5)
      Sweep<5, Plain, 16, 2>(p, g, t, in, out);
    else if (mask == 6)
      Sweep<6, Plain, 16, 2>(p, g, t, in, out);
    else
      Sweep<7, Plain, 16, 2>(p, g, t, in, out);
    return;
  }
  if ((t.top <= 12 || (g.zero_boundary && t.bottom >= g.ny - 12)) && mask == 2) {
    Sweep<2, Plain, 32, 2>(p, g, t, in, out);
    return;
  }
  switch (mask) {
    case 1:
      Sweep<1, Plain, 32, 4>(p, g, t, in, out);
      break;
    case 2:
      Sweep<2, Plain, 32, 4>(p, g, t, in, out);
      break;
    case 4:
      Sweep<4, Plain, 32, 4>(p, g, t, in, out);
      break;
    case 3:
      Sweep<3, Plain, 32, 2>(p, g, t, in, out);
      break;
    case 5:
      Sweep<5, Plain, 32, 2>(p, g, t, in, out);
      break;
    case 6:
      Sweep<6, Plain, 32, 2>(p, g, t, in, out);
      break;
    case 7:
      Sweep<7, Plain, 32, 2>(p, g, t, in, out);
      break;
  }
}

}  // namespace

int Prepare(void* opaque, const BeamzProgramLaunch& program, const BeamzBuffer* final,
            const BeamzNativeMovingWorkspace& workspace, Plan& plan) {
  auto stream = static_cast<cudaStream_t>(opaque);
  Parameters p{};
  if (!Describe(p, program, final, workspace, plan, 0)) return cudaErrorInvalidValue;
  cudaError_t error;
  auto transfer = [&](cudaMemcpyKind kind) {
    const bool send = kind == cudaMemcpyHostToDevice;
    return cudaMemcpyAsync(send ? plan.device_tiles : plan.tiles.data(),
                           send ? plan.tiles.data() : plan.device_tiles, plan.tiles.size() * sizeof(Tile),
                           kind, stream);
  };
  if ((error = transfer(cudaMemcpyHostToDevice)) != cudaSuccess) return error;
  if ((error = cudaFuncSetAttribute(Dispatch, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes)) !=
      cudaSuccess)
    return error;
  Classify<<<unsigned(plan.tiles.size()), 128, 0, stream>>>(p, plan.device_tiles, plan.mirror_allowed);
  ExpandProfiles<<<(12 * plan.profile_stride + 255) / 256, 256, 0, stream>>>(p, Shape(plan));
  int asymmetric = 3;
  if (plan.mirror_allowed && plan.ny / 2 > plan.layers + Depth + 1) {
    auto* flag = reinterpret_cast<int*>(plan.Scratch());
    if ((error = cudaMemsetAsync(flag, 0, sizeof(int), stream)) != cudaSuccess) return error;
    const size_t cells = size_t(plan.nx + 1) * ((plan.ny + 1) / 2) * (plan.nz + 1);
    CheckReflection<<<unsigned((cells + 255) / 256), 256, 0, stream>>>(p, flag);
    if ((error = cudaMemcpyAsync(&asymmetric, flag, sizeof(int), cudaMemcpyDeviceToHost, stream)) !=
        cudaSuccess)
      return error;
  }
  if ((error = transfer(cudaMemcpyDeviceToHost)) != cudaSuccess) return error;
  if ((error = cudaStreamSynchronize(stream)) != cudaSuccess) return error;
  plan.mirror_allowed = asymmetric != 3;
  plan.reverse = asymmetric == 1;
  // The high staggered plane carries normal H and tangential E. Their
  // tangential derivatives involve only this plane. The normal derivative
  // of H at an E boundary is zero. Starting from zero with no excitation
  // there, all these values and their CPML histories remain zero. Enforce
  // that value at the last H update and on export. This still advances
  // all nx*ny*nz cells, including the last absorbing cell on each face.
  plan.can_use_zero_boundary &= plan.layers <= 8 && plan.nx % 4 == 0 && plan.ny % 4 == 0;
  if (plan.can_use_zero_boundary) {
    for (const auto& t : plan.tiles) {
      if ((t.flags & Effects) && (t.right == plan.pitch || t.top == plan.height))
        plan.can_use_zero_boundary = false;
    }
  }
  if (plan.can_use_zero_boundary) {
    // A checkpoint can supply arbitrary boundary values. Keep its full
    // work list on the host. Both lists reuse the same device capacity.
    Plan complete = plan;
    complete.mirror_allowed = false;
    Split(complete);
    plan.alternate_tiles.swap(complete.tiles);
    plan.alternate_bands.swap(complete.bands);
    plan.zero_boundary = true;
  }
  Split(plan);
  if (plan.monitor_steps && p.observation_tiles) {
    // When no field snapshot will be returned, a tile's final fields
    // need only be produced while a later sample can still depend on
    // them. Bound all requested Yee sites by the row directory, with
    // half-open ranges along z, y and x. One time step can traverse
    // at most one positive and one negative axial edge.
    const int z = p.observation_origin[0], y = 8 * p.observation_origin[1], x = 16 * p.observation_origin[2];
    const int end = z + p.observation_nz, top = y + 8 * p.observation_ny, right = x + 16 * p.observation_nx;
    for (auto& t : plan.tiles) {
      auto distance = [&](int lo, int hi) {
        const int positive =
            std::max(0, z - t.end + 1) + std::max(0, y - hi + 1) + std::max(0, x - t.right + 1);
        const int negative =
            std::max(0, t.z - end + 1) + std::max(0, lo - top + 1) + std::max(0, t.left - right + 1);
        return std::max(positive, negative);
      };
      int travel = distance(t.bottom, t.top);
      // The same retained value also represents its reflected image.
      // Take the union of both possible Yee staggerings in that image.
      if (plan.mirror_allowed) travel = std::min(travel, distance(plan.ny - t.top, plan.ny + 1 - t.bottom));
      t.latest = plan.monitor_steps - travel;
    }
  }
  return transfer(cudaMemcpyHostToDevice);
}

int SelectBoundary(void* opaque, Plan& plan, bool restored) {
  const bool use_zero_boundary = plan.can_use_zero_boundary && !restored;
  if (plan.zero_boundary == use_zero_boundary) return cudaSuccess;
  plan.tiles.swap(plan.alternate_tiles);
  plan.bands.swap(plan.alternate_bands);
  plan.zero_boundary = use_zero_boundary;
  return cudaMemcpyAsync(plan.device_tiles, plan.tiles.data(), plan.tiles.size() * sizeof(Tile),
                         cudaMemcpyHostToDevice, static_cast<cudaStream_t>(opaque));
}

int Convert(void* opaque, const BeamzBuffer* fields, const Plan& plan, bool pack) {
  auto stream = static_cast<cudaStream_t>(opaque);
  const auto g = Shape(plan);
  const int blocks = int((plan.field_floats / 6 + 255) / 256);
  return ConvertRegion<6>(stream, plan, plan.fields, pack, [&](int c) {
    const auto& b = fields[c];
    MstepCompactField f{static_cast<float*>(b.data),
                        int(b.dims[0]),
                        int(b.dims[1]),
                        int(b.dims[2]),
                        b.row_stride,
                        b.plane_stride};
    if (pack)
      Transpose<true><<<blocks, 256, 0, stream>>>(f, g, c, plan.fields.slot, plan.Scratch());
    else
      Transpose<false><<<blocks, 256, 0, stream>>>(f, g, c, plan.fields.slot, plan.Scratch());
  });
}

int Advance(void* opaque, const BeamzProgramLaunch& program, const BeamzBuffer* final,
            const BeamzNativeMovingWorkspace& workspace, const Plan& plan, int offset, bool import_state,
            bool export_state) {
  auto stream = static_cast<cudaStream_t>(opaque);
  Parameters p{};
  if (!Describe(p, program, final, workspace, plan, offset)) return cudaErrorInvalidValue;
  const int bank = (offset / Depth) & 1;
  const auto* in = plan.storage + plan.fields.Offset(bank);
  auto* out = plan.storage + plan.fields.Offset(1 - bank);
  const auto g = Shape(plan, bank);
  const auto transfer = [&](bool pack) {
    const auto canonical = Shape(plan);
    for (int a = 0; a < 3; ++a) {
      const auto& r = plan.history[a];
      auto error = ConvertRegion<4>(stream, plan, r, pack, [&](int c) {
        const int slot = 6 * (c / 2) + (a == 0 ? 1 + c % 2 : a == 1 ? 5 * (c % 2) : 3 + c % 2);
        const int blocks = (r.slot + 255) / 256;
        if (pack)
          TransposeHistory<true><<<blocks, 256, 0, stream>>>(p, canonical, a, slot, r.slot, plan.Scratch());
        else
          TransposeHistory<false><<<blocks, 256, 0, stream>>>(p, canonical, a, slot, r.slot, plan.Scratch());
      });
      if (error != cudaSuccess) return error;
    }
    return cudaSuccess;
  };
  if (import_state) {
    auto error = transfer(true);
    if (error != cudaSuccess) return error;
  }
  for (size_t i = 0; i < plan.bands.size(); ++i) {
    const auto& band = plan.bands[bank ? i : plan.bands.size() - i - 1];
    const int jobs = plan.mirror ? band.reflected : band.count;
    if (jobs) Dispatch<<<jobs, Threads, SharedBytes, stream>>>(p, g, plan.device_tiles + band.first, in, out);
  }
  if (plan.mirror && !export_state)
    ReflectHalo<<<(g.pitch * g.planes * Depth + 255) / 256, 256, 0, stream>>>(g, out);
  if (export_state) return transfer(false);
  return cudaGetLastError();
}

}  // namespace beamz::cuda::packed
