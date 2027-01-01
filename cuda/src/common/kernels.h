#ifndef BEAMZ_CUDA_KERNELS_H_
#define BEAMZ_CUDA_KERNELS_H_

#include <cuda_runtime_api.h>

#include <algorithm>
#include <type_traits>

#include "launch.h"

namespace beamz::cuda::dispatch {

inline bool SameShape(const BeamzBuffer& left, const BeamzBuffer& right) {
  return left.rank == right.rank && std::equal(left.dims, left.dims + left.rank, right.dims);
}

inline int64_t MagneticExtent(const BeamzLaunch& magnetic, int axis) {
  return std::min({magnetic.outputs[0].dims[axis], magnetic.outputs[1].dims[axis],
                   magnetic.outputs[2].dims[axis]});
}

inline bool ScalarMaterial(const BeamzLaunch& launch) {
  for (int index = 6; index < 12; ++index)
    if (launch.inputs[index].rank != 0) return false;
  return true;
}

#ifdef __CUDACC__
template <class Function>
decltype(auto) WithFlag(bool flag, Function apply) {
  if (flag) return apply(std::true_type{});
  return apply(std::false_type{});
}

template <class Function>
decltype(auto) WithIndex(int index, Function apply) {
  if (index == 0) return apply(std::integral_constant<int, 0>{});
  if (index == 1) return apply(std::integral_constant<int, 1>{});
  return apply(std::integral_constant<int, 2>{});
}

template <class Function>
void WithBoundary(const BeamzLaunch& launch, Function submit) {
  WithIndex(launch.metric_kind, [&](auto metric) {
    WithIndex(!launch.nterms ? 0 : launch.uniform_cpml_thickness ? 2 : 1,
              [&](auto treatment) { submit(metric, treatment); });
  });
}

struct PhaseGeometry {
  int max_z = 0, max_y = 0, max_x = 0;

  dim3 Blocks(int tx, int ty, int tz) const {
    return dim3((max_x + tx - 1) / tx, (max_y + ty - 1) / ty, (max_z + tz - 1) / tz);
  }
};

inline PhaseGeometry Geometry(const BeamzBuffer* fields, int count = 3, PhaseGeometry geometry = {}) {
  for (int component = 0; component < count; ++component) {
    const auto* dims = fields[component].dims;
    geometry.max_z = std::max(geometry.max_z, int(dims[0]));
    geometry.max_y = std::max(geometry.max_y, int(dims[1]));
    geometry.max_x = std::max(geometry.max_x, int(dims[2]));
  }
  return geometry;
}

__device__ __forceinline__ float SourceProduct(const BeamzSourceGroupLaunch& group,
    int source, int z, int y, int x, int step_offset) {
  const auto* dims = group.coefficients.dims;
  const int cell = ((source * int(dims[1]) + z) * int(dims[2]) + y) * int(dims[3]) + x;
  const int samples = int(group.waveforms.dims[1]);
  const int step = *static_cast<const int32_t*>(group.current_step.data) + step_offset;
  const int time = source * samples + min(max(step, 0), samples - 1);
  return static_cast<const float*>(group.coefficients.data)[cell] *
         static_cast<const float*>(group.waveforms.data)[time];
}

__device__ __forceinline__ float ScatterContributions(float value, int index, float amplitude,
    const int32_t* ends, const float* coefficients) {
  // Each cell has one writer. Preserve all duplicate contributions in their
  // original order and round the multiply separately from the scatter add.
  const int begin = ends ? (index ? ends[index - 1] : 0) : index;
  const int end = ends ? ends[index] : index + 1;
  for (int item = begin; item < end; ++item)
    value = __fadd_rn(value, __fmul_rn(coefficients[item], amplitude));
  return value;
}

__device__ __forceinline__ bool ScaleDft(
    const BeamzDftGroupLaunch& monitors, int monitor, float dt, float& scale) {
  if (static_cast<const int32_t*>(monitors.codes.data)[2 * monitor + 1] == 1) {
    const float length = static_cast<const float*>(monitors.windows.data)[3 * monitor + 2];
    if (!isfinite(length) || length <= 0.f) return false;
    const auto* counts = static_cast<const int32_t*>(monitors.counts.data);
    const int interval = max(1, counts[5 * monitor + 2]);
    scale *= dt * static_cast<float>(interval) * 299792458.0f /
             length / sqrtf(6.2831853071795864769f);
  }
  return true;
}

struct DftRow {
  int frequencies, points, weight, stride;
  BeamzDftStorage storage;

  __device__ DftRow() = default;
  __device__ __forceinline__ DftRow(const BeamzDftGroupLaunch& monitors, int monitor) {
    const auto* counts = static_cast<const int32_t*>(monitors.counts.data) + 5 * monitor;
    frequencies = counts[0];
    points = counts[1];
    weight = counts[4];
    stride = monitors.frequencies.dims[1];
    storage = BeamzDftStorageFor(monitors, monitor, frequencies, points);
  }

  __device__ __forceinline__ bool Valid(const BeamzDftGroupLaunch& monitors) const {
    const int64_t end = storage.offset + storage.count;
    return frequencies > 0 && frequencies <= stride && points > 0 &&
           points <= BeamzDftPointCapacity(monitors.indices) && storage.offset >= 0 &&
           end <= monitors.dft_re.dims[0] && end <= monitors.dft_im.dims[0] &&
           weight >= 0 && int64_t(weight) + frequencies <= monitors.dft_weight.dims[0];
  }

  __device__ bool FindPacked(const BeamzDftGroupLaunch& monitors, int offset,
                             int& monitor, int& slot, int& frequency, int& point) {
    if (offset >= monitors.dft_re.dims[0]) return false;
    for (monitor = 0; monitor < monitors.monitor_count; ++monitor) {
      *this = DftRow(monitors, monitor);
      if (frequencies <= 0 || points <= 0 || offset < storage.offset ||
          offset >= storage.offset + storage.count) continue;
      if (!Valid(monitors)) return false;
      const int local = offset - storage.offset;
      slot = local / (frequencies * points);
      frequency = (local / points) % frequencies;
      point = local % points;
      return true;
    }
    return false;
  }
};

// Keep the low part of a long Fourier sum. Explicit round-to-nearest
// operations preserve Kahan's subtraction under CUDA fast math. Fuse the
// phase multiply with the previous correction to round the product just once.
__device__ __forceinline__ void AddDftTerm(float& sum, float& error,
                                           float sample, float phase) {
  const float term = __fmaf_rn(sample, phase, -error);
  const float next = __fadd_rn(sum, term);
  error = __fsub_rn(__fsub_rn(next, sum), term);
  sum = next;
}

// Weight ownership is independent of the component mask. Preserve each
// frequency's original rounded accumulator rather than adding a window sum.
template <int Batch, int FixedDepth = 0, class Sample>
__device__ __forceinline__ void AccumulateDftWindow(
    const BeamzDftGroupLaunch& monitors, const DftRow& row, int monitor, int first,
    int offset, bool owns_weight, bool active, int depth, Sample sample) {
  const int stride = monitors.monitor_count * row.stride;
  const auto* windows = static_cast<const float*>(monitors.phase_window.data) + monitor * row.stride + first;
  auto* weights = static_cast<float*>(monitors.dft_weight.data) + row.weight + first;
  float weight = 0.f;
  if constexpr (Batch == 1) {
    if (owns_weight) weight = weights[0];
  } else {
    if (owns_weight) {
#pragma unroll
      for (int lane = 0; lane < Batch; ++lane) {
        if (first + lane >= row.frequencies) continue;
        float value = weights[lane];
        for (int version = 0; version < depth; ++version) {
          const float window = windows[version * stride + lane];
          if (window != 0.f) value += window;
        }
        weights[lane] = value;
      }
    }
    if (!active) return;
    if (static_cast<const int32_t*>(monitors.codes.data)[2 * monitor + 1] == 1) {
      const float length = static_cast<const float*>(monitors.windows.data)[3 * monitor + 2];
      if (!isfinite(length) || length <= 0.f) return;
    }
  }
  float2 error{};
  if constexpr (Batch == 1) {
    if (monitors.compensation && offset >= 0)
      error = reinterpret_cast<const float2*>(monitors.compensation)[offset];
  }
  float real[Batch], imag[Batch];
#pragma unroll
  for (int lane = 0; lane < Batch; ++lane) {
    if (offset < 0 || first + lane >= row.frequencies) continue;
    real[lane] = static_cast<const float*>(monitors.dft_re.data)[offset + lane * row.points];
    imag[lane] = static_cast<const float*>(monitors.dft_im.data)[offset + lane * row.points];
  }
  for (int version = 0; version < (FixedDepth ? FixedDepth : depth); ++version) {
    float scale = windows[version * stride];
    if (scale == 0.f) continue;
    if (Batch == 1 && owns_weight) weight += scale;
    if (!active) continue;
    float dt;
    const float value = sample(version, dt);
    if (!ScaleDft(monitors, monitor, dt, scale)) continue;
    const int phase = version * stride + monitor * row.stride + first;
#pragma unroll
    for (int lane = 0; lane < Batch; ++lane) {
      if (first + lane >= row.frequencies) continue;
      const float c = static_cast<const float*>(monitors.phase_cos.data)[phase + lane];
      const float s = static_cast<const float*>(monitors.phase_sin.data)[phase + lane];
      if (Batch == 1 && monitors.compensation) {
        AddDftTerm(real[lane], error.x, scale * value, c);
        AddDftTerm(imag[lane], error.y, scale * value, s);
      } else {
        real[lane] += scale * value * c;
        imag[lane] += scale * value * s;
      }
    }
  }
  if (Batch == 1 && owns_weight) weights[0] = weight;
  if (Batch == 1 && monitors.compensation && offset >= 0)
    reinterpret_cast<float2*>(monitors.compensation)[offset] = error;
#pragma unroll
  for (int lane = 0; lane < Batch; ++lane) {
    if (offset < 0 || first + lane >= row.frequencies) continue;
    static_cast<float*>(monitors.dft_re.data)[offset + lane * row.points] = real[lane];
    static_cast<float*>(monitors.dft_im.data)[offset + lane * row.points] = imag[lane];
  }
}

#endif

}

// Rank-one tables and either dense or block-packed signed codes.
inline bool BeamzHasPackedTables(const BeamzLaunch &launch) {
  for (int c = 0; c < 3; ++c) {
    const auto &codes = launch.inputs[9 + c];
    if (launch.inputs[6 + c].rank != 1 || codes.element_type != kBeamzS32 ||
        (codes.rank != 1 && codes.rank != 2)) return false;
  }
  return true;
}


cudaError_t BeamzEnqueueElectricCurl(cudaStream_t stream, const BeamzLaunch& launch,
                                   const BeamzBuffer* curls, const BeamzBuffer* old_e,
                                   bool last_step, const BeamzCurlRegion& region);

cudaError_t BeamzEnqueueMstepCore(cudaStream_t stream, const BeamzLaunch &h,
                                  const BeamzLaunch &e,
                                  const BeamzBuffer *final_fields,
                                  const BeamzBuffer &masks,
                                  const BeamzBuffer &bounds);
cudaError_t BeamzEnqueueMstepEdge(cudaStream_t stream, const BeamzLaunch &phase,
                                  const BeamzBuffer &cells, int ny, int nx);
// Optional internal schedule. External FFI buffers and the Python plan stay
// unchanged; packed/scalar-H cores publish only allocated intermediate cells.
bool BeamzMstepCanPublish(const BeamzLaunch &h, const BeamzLaunch &e);
cudaError_t BeamzEnqueueMstepCorePublish(
    cudaStream_t stream, const BeamzLaunch &h, const BeamzLaunch &e,
    const BeamzBuffer *final_fields, const BeamzBuffer *publication_fields,
    const BeamzBuffer &slots, const BeamzBuffer &masks, const BeamzBuffer &bounds);
cudaError_t BeamzEnqueueMstepEdgeAndPublish(
    cudaStream_t stream, const BeamzLaunch &phase, const BeamzBuffer &cells,
    const BeamzBuffer *publication_fields, const BeamzBuffer &slots,
    const BeamzBuffer &masks, const BeamzBuffer &bounds, int ny, int nx);
cudaError_t BeamzEnqueueMstepEdgeFull(
    cudaStream_t stream, const BeamzLaunch &phase, const BeamzBuffer &cells,
    int ny, int nx);

cudaError_t BeamzEnqueueTemporalCpml(cudaStream_t stream, const BeamzLaunch &h,
    const BeamzLaunch &e, const BeamzBuffer *final_fields,
    const BeamzSourceGroupLaunch *groups, int step, BeamzBuffer publication, int tile = 0);

cudaError_t BeamzEnqueueSpatialCpml(cudaStream_t stream, const BeamzLaunch &h,
    const BeamzLaunch &e, const BeamzSourceGroupLaunch *groups, int step);

// Leaf launchers enqueue one operation and own no graph or timestep policy.
cudaError_t BeamzValidatePhase(const BeamzLaunch &launch);
cudaError_t BeamzEnqueuePhase(void *stream, const BeamzLaunch &launch);
cudaError_t BeamzEnqueueCpmlPhase(cudaStream_t stream, const BeamzLaunch &launch,
                                  bool recording = false);
cudaError_t BeamzEnqueueCpmlShell(cudaStream_t stream,
                                  const BeamzLaunch &launch);
cudaError_t BeamzEnqueueCpmlCore(cudaStream_t stream, const BeamzLaunch &h,
                                 const BeamzLaunch &e,
                                 const BeamzSourceGroupLaunch *groups, int step,
                                 int tile = 0, bool band = false);
cudaError_t BeamzEnqueueCpmlPairBand(cudaStream_t stream, const BeamzLaunch &h,
                                     const BeamzLaunch &e,
                                     const BeamzSourceGroupLaunch *groups,
                                     int step);
cudaError_t BeamzEnqueueCpmlPairCore(cudaStream_t stream, const BeamzLaunch &h,
                                     const BeamzLaunch &e,
                                     const BeamzBuffer *final_fields,
                                     const BeamzSourceGroupLaunch *groups,
                                     int step, BeamzBuffer publication = {},
                                     int tile = 0);
cudaError_t BeamzEnqueueFusedFullStep(cudaStream_t stream,
                                      const BeamzLaunch &h_launch,
                                      const BeamzLaunch &e_launch);
cudaError_t BeamzEnqueueSourceGroup(cudaStream_t stream,
                                    const BeamzLaunch &launch,
                                    const BeamzBuffer &target,
                                    const BeamzSourceGroupLaunch &group,
                                    int32_t step);
cudaError_t BeamzEnqueueSourcePhase(cudaStream_t stream,
                                    const BeamzLaunch &h_launch,
                                    const BeamzLaunch &e_launch,
                                    const BeamzSourceGroupLaunch *groups,
                                    int32_t count, int timing, int32_t step,
                                    bool shell_only = false,
                                    int inner_margin = -1);
cudaError_t BeamzEnqueueDftGroups(cudaStream_t stream,
                                  const BeamzLaunch &h_launch,
                                  const BeamzLaunch &e_launch,
                                  const BeamzDftGroupLaunch &monitors,
                                  int32_t step, int32_t steps = 1);

cudaError_t BeamzEnqueueBatchedDftGroups(
    cudaStream_t stream, const BeamzLaunch& h_launch, const BeamzLaunch& e_launch,
    const BeamzDftGroupLaunch& monitors, int32_t step);

cudaError_t BeamzEnqueueDftPhases(cudaStream_t stream, float dt,
                                          const BeamzDftGroupLaunch& monitors,
                                          int32_t first_step, int32_t steps);

// Transpose the linear vector-DFT acquisition, adding directly to the six
// incoming field cotangents in Ex/Ey/Ez/Hx/Hy/Hz order.
cudaError_t BeamzEnqueueDftTranspose(cudaStream_t stream,
                                    const BeamzBuffer* field_cotangents,
                                    float dt,
                                    const BeamzDftGroupLaunch& monitors,
                                    int32_t phase_step);

cudaError_t BeamzEnqueueDftPair(cudaStream_t stream, const BeamzLaunch &h1,
                                const BeamzLaunch &e1, const BeamzLaunch &h2,
                                const BeamzLaunch &e2,
                                const BeamzDftGroupLaunch &monitors, int step);

#endif // BEAMZ_CUDA_KERNELS_H_
