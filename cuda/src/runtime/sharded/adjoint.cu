// Exact first-order transpose of the streamed Yee/CPML phase. Inputs and
// cotangents are read-only: reverse-mode residuals must survive recomputation.
#include <cuda_runtime_api.h>

#include <cstdint>

#include "kernels.h"
#include "launch.h"
#include "mstep_index.h"
#include "yee_primitives.cuh"

namespace {

__device__ __forceinline__ void WarpAdd(float* address, float gradient) {
  // Live lanes are contiguous: only x support bounds can split a 32-wide
  // warp for y/z profiles. A one-entry x absorber profile has one live lane.
  const unsigned mask = __activemask();
  const int lane = threadIdx.x & 31;
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_down_sync(mask, gradient, offset);
    if (lane + offset < 32 && (mask & (1u << (lane + offset)))) gradient += other;
  }
  if (lane == __ffs(mask) - 1) atomicAdd(address, gradient);
}

using namespace beamz::cuda::dispatch;
namespace yee = beamz::cuda::yee;

bool Active(const BeamzAdjointLaunch& launch, int input) {
  return (launch.gradient_mask & (uint64_t{1} << input)) != 0;
}

struct AdjointView {
  float *data;
  int stride[3];
};

struct AdjointField {
  AdjointView view;
  int size[3];
};

struct MaterialAdjoint {
  static constexpr bool general = false;
  AdjointField target[3], source[3];
  AdjointView target_cotangent[3], target_gradient[3];
  AdjointView source_cotangent[3], source_gradient[3], source_decay[3];
  AdjointView decay[3], coefficient[3], material_gradient[3], curl[3], old_e[3],
      decay_gradient[3];
  AdjointView psi_old[6], psi_cotangent[6], psi_gradient[6];
  AdjointView cpml_a[6], cpml_b[6], cpml_k[6];
  const float *metric[3];
  const int *metadata;
  int uniform_cpml_thickness;
  int metallic_edges;
  int psi_bank_stride[6];
  const int *reverse_iteration;
  BeamzCurlRegion region;
  bool compact[3];
};

// This material-only path has no PEC masks or warp reductions, so a warp
// can span multiple rows without mixing profile or metric gradients.
struct OpenAdjoint : MaterialAdjoint {
  static constexpr int metallic_edges = 0;
  MstepDivisor nx;
  unsigned plane;
};

struct StripAdjoint : MaterialAdjoint {
  static constexpr int metallic_edges = 0;
  unsigned row_shift;
};

// Streaming hints are limited to the uniform, no-PEC material kernels.
template <class Data>
constexpr bool StreamAdjoint = std::is_same_v<Data, StripAdjoint> ||
                               std::is_same_v<Data, OpenAdjoint>;

struct GeneralAdjoint : MaterialAdjoint {
  static constexpr bool general = true;
  AdjointView profile_gradient[18];
  float *metric_gradient[3];
  bool dense_decay[3], dense_material[3];
  bool accumulate_sources, accumulate_material;
};

AdjointView View(const BeamzBuffer &buffer, bool broadcast = false) {
  AdjointView result{static_cast<float *>(buffer.data), {0, 0, 0}};
  if (buffer.rank == 3) {
    result.stride[0] =
        broadcast && buffer.dims[0] == 1 ? 0 : buffer.plane_stride;
    result.stride[1] = broadcast && buffer.dims[1] == 1 ? 0 : buffer.row_stride;
    result.stride[2] = broadcast && buffer.dims[2] == 1 ? 0 : 1;
  }
  return result;
}

AdjointField Field(const BeamzBuffer &buffer) {
  return {View(buffer),
          {int(buffer.dims[0]), int(buffer.dims[1]), int(buffer.dims[2])}};
}

template <class Data>
Data PrepareAdjoint(const BeamzAdjointLaunch &launch, const BeamzBuffer *curls,
                    const BeamzBuffer *old_e, const BeamzBuffer *decay_gradients) {
  Data result{};
  const auto gradient = [&](int input, bool broadcast = false) {
    if constexpr (Data::general) {
      if (!Active(launch, input)) return AdjointView{};
    }
    return View(launch.gradients[input], broadcast);
  };
  const auto &phase = launch.phase;
  if constexpr (Data::general) {
    result.accumulate_sources = launch.accumulate_sources;
    result.accumulate_material = launch.accumulate_material;
    for (int index = 0; index < 3 * phase.nterms; ++index)
      result.profile_gradient[index] = gradient(13 + index, true);
  }
  result.metallic_edges = phase.metallic_edges;
  result.region = launch.curl_region;
  result.metadata = static_cast<const int *>(phase.inputs[12].data);
  result.uniform_cpml_thickness = phase.uniform_cpml_thickness;
  result.reverse_iteration =
      static_cast<const int *>(launch.reverse_iteration.data);
  for (int c = 0; c < 3; ++c) {
    result.target[c] = Field(phase.inputs[c]);
    result.source[c] = Field(phase.inputs[3 + c]);
    result.target_cotangent[c] = View(phase.outputs[c]);
    result.target_gradient[c] = gradient(c);
    result.source_cotangent[c] = View(launch.source_cotangents[c]);
    result.source_gradient[c] = gradient(3 + c);
    result.source_decay[c] = View(launch.source_decays[c], true);
    result.decay[c] = View(phase.inputs[6 + c], true);
    result.coefficient[c] = View(phase.inputs[9 + c], true);
    result.material_gradient[c] = gradient(9 + c, Data::general);
    result.compact[c] = launch.curl_region.origin &&
                         !SameShape(launch.gradients[9 + c], phase.inputs[c]);
    if constexpr (Data::general) {
      result.decay_gradient[c] = gradient(6 + c, true);
      result.dense_decay[c] = SameShape(phase.inputs[c], launch.gradients[6 + c]);
      result.dense_material[c] = SameShape(phase.inputs[c], launch.gradients[9 + c]);
      if (phase.metric_kind && Active(launch, 13 + 4 * phase.nterms + c))
        result.metric_gradient[c] = static_cast<float *>(launch.metric_gradients[c].data);
    }
    if (curls)
      result.curl[c] = View(curls[c]);
    if (old_e) {
      result.old_e[c] = View(old_e[c]);
      result.decay_gradient[c] = View(decay_gradients[c]);
    }
    const auto &metric = phase.metrics[c];
    result.metric[c] = phase.metric_kind == 0
                           ? nullptr
                           : static_cast<const float *>(metric.data);
  }
  for (int t = 0; t < phase.nterms; ++t) {
    const int psi = 13 + 3 * phase.nterms + t;
    result.psi_old[t] = View(phase.inputs[psi]);
    result.psi_cotangent[t] = View(phase.outputs[3 + t]);
    result.psi_gradient[t] = gradient(psi);
    result.psi_bank_stride[t] = launch.psi_bank_stride[t];
    result.cpml_a[t] = View(phase.inputs[13 + 3 * t], true);
    result.cpml_b[t] = View(phase.inputs[14 + 3 * t], true);
    result.cpml_k[t] = View(phase.inputs[15 + 3 * t], true);
  }
  return result;
}

__device__ __forceinline__ int Index(const AdjointView &view, const int *p) {
  return p[0] * view.stride[0] + p[1] * view.stride[1] + p[2] * view.stride[2];
}

__device__ __forceinline__ float Read(const AdjointView &view, const int *p) {
  return view.data[Index(view, p)];
}

__device__ __forceinline__ bool Contains(const AdjointField &field,
                                         const int *p) {
  return p[0] < field.size[0] && p[1] < field.size[1] && p[2] < field.size[2];
}

template <int Phase, int Component>
__device__ __forceinline__ bool Wall(int edges, const AdjointField &field,
                                     const int *p) {
  return beamz::cuda::yee::PecConstrained(field.size, Phase, Component, edges,
                                          p[0], p[1], p[2]);
}

template <int Term, bool UniformSlabs>
__device__ __forceinline__ int PackedCoordinate(const MaterialAdjoint &data,
                                                int size, int p) {
  const int low =
      UniformSlabs ? data.uniform_cpml_thickness : data.metadata[5 * Term + 2];
  const int high = UniformSlabs ? low : data.metadata[5 * Term + 3];
  return yee::CpmlIndex(p, size, low, high);
}

template <class Data>
__device__ __forceinline__ float CpmlSum(float scale, float field, float coupling, float memory) {
  if constexpr (Data::general) return __fmaf_rn(coupling, memory, scale * field);
  return scale * field + coupling * memory;
}

template <int Phase, int Term, int Metric, bool Cpml, bool UniformSlabs, bool SavePsi, class Data>
__device__ __forceinline__ float WeightedCotangent(const Data &data,
                                                   const int *p, float inv_dx,
                                                   int bank) {
  constexpr int component = Term / 2;
  constexpr int axis = yee::CpmlAxis(Term);
  const auto &target = data.target[component];
  constexpr float sign =
      ((Term & 1) ? -1.0f : 1.0f) * (Phase == 0 ? -1.0f : 1.0f);
  const float g = Wall<Phase, component>(data.metallic_edges, target, p)
                      ? 0.0f
                      : Read(data.target_cotangent[component], p);
  float weighted = sign * Read(data.coefficient[component], p) * g;
  if constexpr (Cpml) {
    const int packed =
        PackedCoordinate<Term, UniformSlabs>(data, target.size[axis], p[axis]);
    if (packed >= 0) {
      int q[3] = {p[0], p[1], p[2]};
      q[axis] = packed;
      const auto &psi = data.psi_cotangent[Term];
      const float gp =
          psi.data[Index(psi, q) + bank * data.psi_bank_stride[Term]] +
          weighted;
      if constexpr (StreamAdjoint<Data>) {
        // In the H transpose, the unshifted gather visits each target once.
        // Save its recurrence in the other bank while gp is still live.
        if constexpr (SavePsi) {
          const auto &gradient = data.psi_gradient[Term];
          const auto &b = data.cpml_b[Term];
          __stcs(gradient.data + Index(gradient, q) + (bank ^ 1) * data.psi_bank_stride[Term],
                 b.data[packed * b.stride[axis]] * gp);
        }
        // Each profile varies only along its derivative axis. Retain its pitch.
        const auto &k = data.cpml_k[Term];
        const auto &a = data.cpml_a[Term];
        weighted = CpmlSum<Data>(k.data[packed * k.stride[axis]], weighted,
                                 a.data[packed * a.stride[axis]], gp);
      } else {
        weighted = CpmlSum<Data>(Read(data.cpml_k[Term], q), weighted,
                                 Read(data.cpml_a[Term], q), gp);
      }
    }
  }
  const float scale = yee::MetricScale<Metric>(data.metric, inv_dx, axis, p[axis]);
  if constexpr (Data::general) return __fmul_rn(scale, weighted);
  return scale * weighted;
}

template <int Phase, int Term, int Metric, bool Cpml, bool UniformSlabs, class Data>
__device__ __forceinline__ float Gather(const Data &data,
                                        const AdjointField &source,
                                        const int *p, float inv_dx, int bank) {
  constexpr int axis = yee::CpmlAxis(Term);
  const int coord = p[axis];
  int neighbor[3] = {p[0], p[1], p[2]};
  float g = 0.0f;
  // Phase validation proves equal transverse extents and an exact one-cell
  // offset along this derivative axis. The source-coordinate tests below
  // therefore bound every target sample before WeightedCotangent reads it.
  neighbor[axis] += Phase == 0 ? -1 : 1;
  const int edges = Phase == 0 ? 0 : data.metallic_edges;
  if (coord > 0 || (edges & (1 << (2 * axis))))
    g += WeightedCotangent<Phase, Term, Metric, Cpml, UniformSlabs, false>(
        data, Phase == 0 ? neighbor : p, inv_dx, bank);
  if (coord + 1 < source.size[axis] || (edges & (2 << (2 * axis))))
    g -= WeightedCotangent<Phase, Term, Metric, Cpml, UniformSlabs, Phase == 0>(
        data, Phase == 0 ? p : neighbor, inv_dx, bank);
  return g;
}

__device__ __forceinline__ void Accumulate(const AdjointView &gradient, const int *point,
                                           float value, bool dense = false, bool add = false) {
  if (!gradient.data) return;
  auto *address = gradient.data + Index(gradient, point);
  if (dense) *address = add ? value + *address : value;
  else if (!gradient.stride[2]) WarpAdd(address, value);
  else atomicAdd(address, value);
}

template <int Phase, int Term>
__device__ __forceinline__ float PrimalDifference(const MaterialAdjoint &data, const int *point) {
  constexpr auto term = yee::TermAt(Term);
  constexpr int axis = term.derivative_axis;
  const auto &source = data.source[term.source_component];
  int neighbor[3] = {point[0], point[1], point[2]};
  if constexpr (Phase == 0) {
    ++neighbor[axis];
    return Read(source.view, neighbor) - Read(source.view, point);
  }
  --neighbor[axis];
  const int coord = point[axis];
  const bool high = coord < source.size[axis] &&
                    (coord > 0 || (data.metallic_edges & (1 << (2 * axis))));
  const bool low = coord > 0 && (coord < source.size[axis] ||
                                 (data.metallic_edges & (1 << (2 * axis + 1))));
  return (high ? Read(source.view, point) : 0.0f) - (low ? Read(source.view, neighbor) : 0.0f);
}

template <int Phase, int Term, int Metric, bool Cpml, bool UniformSlabs,
          bool SavedCurl, class Data>
__device__ __forceinline__ float
TransposeRecurrence(const Data &data, const AdjointField &target,
                    const int *point, float inv_dx, int bank, float gcurl) {
  constexpr int axis = yee::CpmlAxis(Term);
  // The E transpose still needs the two endpoints omitted by its gather.
  if constexpr (StreamAdjoint<Data> && Phase == 0) return 0.f;
  bool material = Phase == 1 && !SavedCurl;
  bool need_difference = material;
  if constexpr (Data::general) {
    material = data.material_gradient[Term / 2].data != nullptr;
    need_difference = material || data.metric_gradient[axis] ||
        (Cpml && (data.profile_gradient[3 * Term].data || data.profile_gradient[3 * Term + 2].data));
  }
  const float raw = need_difference ? PrimalDifference<Phase, Term>(data, point) : 0.0f;
  const float derivative = need_difference
      ? raw * yee::MetricScale<Metric>(data.metric, inv_dx, axis, point[axis]) : 0.0f;
  float corrected = derivative;
  float adjoint = (Term & 1) ? -gcurl : gcurl;
  if constexpr (Cpml) {
    const int packed = PackedCoordinate<Term, UniformSlabs>(data, target.size[axis], point[axis]);
    if (packed >= 0) {
      int slab[3] = {point[0], point[1], point[2]};
      slab[axis] = packed;
      const float decay = Read(data.cpml_b[Term], slab);
      const auto &psi = data.psi_cotangent[Term];
      const auto &gradient = data.psi_gradient[Term];
      const int stride = data.psi_bank_stride[Term];
      const float memory = psi.data[Index(psi, slab) + bank * stride] + adjoint;
      if constexpr (StreamAdjoint<Data>)
        __stcs(gradient.data + Index(gradient, slab) + (bank ^ 1) * stride, decay * memory);
      else if (!Data::general || gradient.data)
        gradient.data[Index(gradient, slab) + (bank ^ 1) * stride] = decay * memory;
      if (material)
        corrected = Read(data.cpml_k[Term], slab) * derivative +
                    CpmlSum<Data>(decay, Read(data.psi_old[Term], slab),
                                  Read(data.cpml_a[Term], slab), derivative);
      if constexpr (Data::general) {
        const auto *profiles = data.profile_gradient + 3 * Term;
        Accumulate(profiles[0], slab, derivative * memory);
        if (profiles[1].data) Accumulate(profiles[1], slab, Read(data.psi_old[Term], slab) * memory);
        Accumulate(profiles[2], slab, derivative * adjoint);
        adjoint = CpmlSum<Data>(Read(data.cpml_k[Term], slab), adjoint,
                                Read(data.cpml_a[Term], slab), memory);
      }
    }
  }
  if constexpr (Data::general && Metric != 0) {
    if (auto *gradient = data.metric_gradient[axis]) {
      if constexpr (Metric == 2) gradient += point[axis];
      if constexpr (Metric == 1 || axis != 2) WarpAdd(gradient, raw * adjoint);
      else atomicAdd(gradient, raw * adjoint);
    }
  }
  return corrected;
}

template <int Phase, int Component, int Metric, bool Cpml, bool UniformSlabs,
          bool SavedCurl, class Data>
__device__ __forceinline__ void TransposeComponent(const Data &data, const int *point,
                                                   float inv_dx, int bank) {
  const auto &source = data.source[Component];
  const auto &source_gradient = data.source_gradient[Component];
  if ((!Data::general || source_gradient.data) && Contains(source, point)) {
    constexpr int first = 2 - Component;
    float gathered = Gather<Phase, first, Metric, Cpml, UniformSlabs>(data, source, point, inv_dx, bank) +
                     Gather<Phase, first + 3, Metric, Cpml, UniformSlabs>(data, source, point, inv_dx, bank);
    bool accumulate = true;
    if constexpr (Data::general) accumulate = data.accumulate_sources;
    if (accumulate) {
      float base;
      if constexpr (StreamAdjoint<Data>) {
        const auto &v = data.source_cotangent[Component];
        base = __ldcs(v.data + Index(v, point));
      } else {
        base = Read(data.source_cotangent[Component], point);
      }
      if constexpr (Phase == 0) {
        if (Wall<1, Component>(data.metallic_edges, source, point)) base = 0.0f;
        base *= Read(data.source_decay[Component], point);
      }
      gathered += base;
    }
    if constexpr (StreamAdjoint<Data> && Phase == 1)
      __stcs(source_gradient.data + Index(source_gradient, point), gathered);
    else
      source_gradient.data[Index(source_gradient, point)] = gathered;
  }
  const auto &target = data.target[Component];
  if (!Contains(target, point)) return;
  const float incoming = Wall<Phase, Component>(data.metallic_edges, target, point)
                             ? 0.0f : Read(data.target_cotangent[Component], point);
  constexpr float sign = Phase == 0 ? -1.0f : 1.0f;
  const float gcurl = sign * Read(data.coefficient[Component], point) * incoming;
  const float first = TransposeRecurrence<Phase, 2 * Component, Metric, Cpml, UniformSlabs,
                                           SavedCurl>(data, target, point, inv_dx, bank, gcurl);
  const float second = TransposeRecurrence<Phase, 2 * Component + 1, Metric, Cpml, UniformSlabs,
                                            SavedCurl>(data, target, point, inv_dx, bank, gcurl);
  const auto &diagonal = data.target_gradient[Component];
  if constexpr (StreamAdjoint<Data> && Phase == 0) {
    if (diagonal.data != data.target_cotangent[Component].data)
      __stcs(diagonal.data + Index(diagonal, point), Read(data.decay[Component], point) * incoming);
  } else if (Data::general ? diagonal.data != nullptr : Phase == 0)
    diagonal.data[Index(diagonal, point)] = Read(data.decay[Component], point) * incoming;
  const auto &gradient = data.material_gradient[Component];
  const auto &decay = data.decay_gradient[Component];
  if constexpr (Data::general) {
    if (decay.data) Accumulate(decay, point, Read(target.view, point) * incoming, data.dense_decay[Component]);
    Accumulate(gradient, point, sign * (first - second) * incoming + 0.0f,
               data.dense_material[Component], data.accumulate_material);
  } else if constexpr (Phase == 1) {
    if constexpr (SavedCurl) {
      if (data.region.origin) {
        const int slot = data.region.Index(Component, point[0], point[1], point[2]);
        if (slot >= 0) {
          const int offset = data.compact[Component] ? slot : Index(gradient, point);
          gradient.data[offset] += data.curl[Component].data[slot] * incoming;
        }
        return;
      }
    }
    const float curl = SavedCurl ? Read(data.curl[Component], point) : first - second;
    gradient.data[Index(gradient, point)] += curl * incoming;
    if constexpr (SavedCurl) {
      if (decay.data) decay.data[Index(decay, point)] += Read(data.old_e[Component], point) * incoming;
    }
  }
}

template <int Phase, int Metric, bool Cpml, bool UniformSlabs, bool SavedCurl, class Data>
__global__ void PhaseAdjoint(const __grid_constant__ Data data, float inv_dx) {
  int point[3] = {static_cast<int>(blockIdx.z),
                  static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y),
                  static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x)};
  if constexpr (std::is_same_v<Data, StripAdjoint>) {
    // Visit one strip across consecutive z planes to reuse neighbor reads.
    const unsigned shift = data.row_shift;
    point[0] = blockIdx.y >> shift;
    point[1] = ((blockIdx.z << shift) + (blockIdx.y & ((1u << shift) - 1))) * blockDim.y +
               threadIdx.y;
  } else if constexpr (std::is_same_v<Data, OpenAdjoint>) {
    // On compact launches start H near the planes E just wrote.
    if constexpr (Phase == 0) {
      if (blockDim.x * blockDim.y <= 256) point[0] = gridDim.z - 1 - blockIdx.z;
    }
    if (data.plane) {
      const unsigned index = point[2];
      if (index >= data.plane) return;
      point[1] = MstepQuotient(index, data.nx);
      point[2] = index - point[1] * data.nx.divisor;
    }
  }
  const int bank = data.reverse_iteration ? (*data.reverse_iteration & 1) : 0;
  TransposeComponent<Phase, 0, Metric, Cpml, UniformSlabs, SavedCurl>(data, point, inv_dx, bank);
  TransposeComponent<Phase, 1, Metric, Cpml, UniformSlabs, SavedCurl>(data, point, inv_dx, bank);
  TransposeComponent<Phase, 2, Metric, Cpml, UniformSlabs, SavedCurl>(data, point, inv_dx, bank);
}

template <int Phase, bool SavedCurl, class Data>
cudaError_t DispatchAdjoint(cudaStream_t stream, const BeamzLaunch& phase, dim3 blocks,
                            dim3 threads, const Data& data) {
  if constexpr (!Data::general) {
    if (phase.metric_kind == 0 && phase.nterms && phase.uniform_cpml_thickness &&
        !phase.metallic_edges) {
      const auto shape = Geometry(phase.inputs, 6);
      const int64_t cells = int64_t(shape.max_y) * shape.max_x;
      // Pack heavily padded rows and small planes between the 128- and
      // 256-wide cases. Larger blocks amortize coordinate decoding.
      const bool pack = cells <= INT32_MAX &&
          (shape.max_x <= 28 * int(blocks.x) ||
           (shape.max_x > 128 && shape.max_x < 256 && cells <= 24 * 1024));
      OpenAdjoint open{data, {}, 0};
      if (pack) {
        open.nx = MakeMstepDivisor(shape.max_x);
        open.plane = static_cast<unsigned>(cells);
        const unsigned tile = blocks.x >= 4 ? 256 : 128;
        threads = dim3(tile);
        blocks = dim3((open.plane + tile - 1) / tile, 1, shape.max_z);
      } else if (blocks.x == 4 && shape.max_y <= 2 * 65535) {
        threads = dim3(128, 2);
        blocks = shape.Blocks(128, 2, 1);
      } else if (shape.max_x > 128) {
        threads = dim3(128, 4);
        blocks = shape.Blocks(128, 4, 1);
        // Bound the strip's working set as rows get wider.
        unsigned shift = 3;
        while (shift && (blocks.x << shift) > 64) --shift;
        const unsigned rows = 1u << shift;
        if (cells >= 96 * 1024 && blocks.x <= 64 && blocks.z <= 65535 / rows) {
          blocks = dim3(blocks.x, blocks.z * rows, (blocks.y + rows - 1) / rows);
          PhaseAdjoint<Phase, 0, true, true, SavedCurl>
              <<<blocks, threads, 0, stream>>>(StripAdjoint{data, shift}, phase.inv_resolution);
          return cudaPeekAtLastError();
        }
      }
      PhaseAdjoint<Phase, 0, true, true, SavedCurl>
          <<<blocks, threads, 0, stream>>>(open, phase.inv_resolution);
      return cudaPeekAtLastError();
    }
  }
  WithBoundary(phase, [&](auto metric, auto treatment) {
    constexpr int cpml = decltype(treatment)::value;
    PhaseAdjoint<Phase, decltype(metric)::value, cpml != 0, !Data::general && cpml == 2, SavedCurl>
        <<<blocks, threads, 0, stream>>>(data, phase.inv_resolution);
  });
  return cudaPeekAtLastError();
}

template <int Phase>
cudaError_t LaunchPhase(cudaStream_t stream, const BeamzAdjointLaunch &launch,
                        const BeamzBuffer *curls, const BeamzBuffer *old_e,
                        const BeamzBuffer *decay_gradients) {
  const dim3 threads(32, 4, 1);
  const dim3 blocks = Geometry(launch.phase.inputs, 6).Blocks(32, 4, 1);
  // Specialize the common lossless inverse-design cases, while keeping the
  // complete coefficient/CPML/metric VJP for callers who train those inputs.
  const uint64_t psi_mask = launch.phase.nterms ? uint64_t{63} << 31 : 0;
  const bool material =
      launch.accumulate_sources &&
      (Phase == 0
           ? launch.gradient_mask == (psi_mask | 63)
           : launch.accumulate_material &&
                 launch.gradient_mask == (psi_mask | 56 | (uint64_t{7} << 9)) &&
                 SameShape(launch.phase.inputs[9], launch.phase.inputs[0]) &&
                 SameShape(launch.phase.inputs[10], launch.phase.inputs[1]) &&
                 SameShape(launch.phase.inputs[11], launch.phase.inputs[2]));
  if (material) {
    const auto data = PrepareAdjoint<MaterialAdjoint>(launch, curls, old_e, decay_gradients);
    if constexpr (Phase == 1) {
      if (curls) return DispatchAdjoint<Phase, true>(stream, launch.phase, blocks, threads, data);
    }
    return DispatchAdjoint<Phase, false>(stream, launch.phase, blocks, threads, data);
  }
  if (curls) return cudaErrorInvalidValue;
  const auto data = PrepareAdjoint<GeneralAdjoint>(launch, nullptr, nullptr, nullptr);
  return DispatchAdjoint<Phase, false>(stream, launch.phase, blocks, threads, data);
}

cudaError_t Zero(cudaStream_t stream, const BeamzBuffer& value) {
  int64_t count = 1;
  for (int axis = 0; axis < value.rank; ++axis) count *= value.dims[axis];
  return count == 0 ? cudaSuccess :
      cudaMemsetAsync(value.data, 0, count * sizeof(float), stream);
}

}  // namespace

static int LaunchAdjoint(void *stream, const BeamzAdjointLaunch &launch,
                         const BeamzBuffer *curls, const BeamzBuffer *old_e,
                         const BeamzBuffer *decay_gradients) {
  const auto& phase = launch.phase;
  if (auto error = BeamzValidatePhase(phase); error != cudaSuccess) return error;
  const int payload = 13 + 4 * phase.nterms;
  // Packed material codebooks have no exact material VJP.
  // The differentiable planner supplies ordinary float32 coefficients instead.
  for (int index = 0; index < payload + 3; ++index) {
    if (index == 12) continue;
    const auto& input = index < payload ? phase.inputs[index] : phase.metrics[index - payload];
    const auto& gradient = index < payload ? launch.gradients[index] : launch.metric_gradients[index - payload];
    // A compact accumulator uses the tape frame's dense local layout.
    const bool local = curls && launch.curl_region.origin && phase.phase == 1 &&
                       launch.accumulate_material && index >= 9 && index < 12 &&
                       gradient.data && SameShape(gradient, curls[index - 9]) &&
                       gradient.plane_stride == curls[index - 9].plane_stride &&
                       gradient.row_stride == curls[index - 9].row_stride;
    if (input.element_type != kBeamzF32 || gradient.element_type != kBeamzF32 ||
        (Active(launch, index) && !SameShape(input, gradient) && !local))
      return cudaErrorInvalidValue;
  }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  for (int index = 6; index < 13 + 3 * phase.nterms; ++index) {
    if (index == 12) continue;
    if (launch.accumulate_material && index >= 9 && index < 12) continue;
    // Fields, recurrence memories, and whole-grid coefficients have exactly
    // one writer per element. Only broadcast reductions need initialization.
    if (index < 12 &&
        SameShape(launch.gradients[index], phase.inputs[(index - 6) % 3])) continue;
    if (auto error = Zero(cuda_stream, launch.gradients[index]);
        error != cudaSuccess) return error;
  }
  for (const auto& metric : launch.metric_gradients) {
    if (auto error = Zero(cuda_stream, metric); error != cudaSuccess) return error;
  }
  return phase.phase == 0 ? LaunchPhase<0>(cuda_stream, launch, curls, old_e,
                                           decay_gradients)
                          : LaunchPhase<1>(cuda_stream, launch, curls, old_e,
                                           decay_gradients);
}

int BeamzLaunchAdjoint(void *stream, const BeamzAdjointLaunch &launch) {
  return LaunchAdjoint(stream, launch, nullptr, nullptr, nullptr);
}

int BeamzLaunchAdjointFromCurl(void *stream, const BeamzAdjointLaunch &launch,
                               const BeamzBuffer *curls,
                               const BeamzBuffer *old_e,
                               const BeamzBuffer *decay_gradients) {
  return LaunchAdjoint(stream, launch, curls, old_e, decay_gradients);
}
