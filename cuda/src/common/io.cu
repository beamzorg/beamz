#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "kernels.h"
#include "launch.h"
#include "native_runtime.h"
#include "yee_primitives.cuh"

namespace {

using namespace beamz::cuda::dispatch;

constexpr int kTileX = 32;
constexpr int kPointThreads = 128;

dim3 SourceThreads(int64_t x_extent) {
  if (x_extent >= kTileX) return dim3(kTileX, 4, 2);
  if (x_extent <= 1) return dim3(1, 64, 2);
  if (x_extent <= 2) return dim3(2, 16, 4);
  if (x_extent <= 4) return dim3(4, 16, 2);
  if (x_extent <= 8) return dim3(8, 8, 2);
  return dim3(16, 4, 2);
}

struct DftFields {
  BeamzBuffer values[6];
  float dt;
};

DftFields MakeDftFields(const BeamzLaunch& h_launch,
                        const BeamzLaunch& e_launch) {
  DftFields fields{};
  std::copy_n(e_launch.outputs, 3, fields.values);
  std::copy_n(h_launch.outputs, 3, fields.values + 3);
  fields.dt = e_launch.dt;
  return fields;
}

dim3 PointBlocks(const BeamzDftGroupLaunch& monitors, int batches = 1) {
  const int count = BeamzDftPointCapacity(monitors.indices);
  return dim3((count + kPointThreads - 1) / kPointThreads, monitors.monitor_count * 6, batches);
}

dim3 SampleBlocks(const BeamzDftGroupLaunch& monitors, dim3 threads) {
  const PhaseGeometry extent{monitors.monitor_count * 6, int(monitors.frequencies.dims[1]),
                             BeamzDftPointCapacity(monitors.indices)};
  return extent.Blocks(threads.x, threads.y, threads.z);
}

dim3 SourceBlocks(const BeamzSourceGroupLaunch& group, dim3 threads) {
  const auto* dims = group.coefficients.dims;
  return dim3((dims[3] + threads.x - 1) / threads.x, (dims[2] + threads.y - 1) / threads.y,
              (dims[1] + threads.z - 1) / threads.z);
}

enum class SourceWrite { Direct, Atomic, Coincident, Batched };

template <SourceWrite Write, int Timing = -1>
__device__ __forceinline__ void ApplySourceGroupCell(
    const BeamzBuffer& target, const BeamzSourceGroupLaunch& group,
    int source_index, int step_offset, int metallic_edges, int z, int y, int x,
    int low = 0, const int* high = nullptr) {
  const auto* dims = group.coefficients.dims;
  if (z >= dims[1] || y >= dims[2] || x >= dims[3]) return;
  const auto* start = static_cast<const int32_t*>(group.starts.data) + 3 * source_index;
  const int64_t target_z = int64_t(start[0]) + z;
  const int64_t target_y = int64_t(start[1]) + y;
  const int64_t target_x = int64_t(start[2]) + x;
  if (target_z < 0 || target_z >= target.dims[0] || target_y < 0 || target_y >= target.dims[1] ||
      target_x < 0 || target_x >= target.dims[2]) return;
  if (low > 0 && target_z >= low && target_y >= low && target_x >= low &&
      target_z < high[0] && target_y < high[1] && target_x < high[2]) return;
  // Sources injected after a field update are followed by PEC restoration in the
  // canonical step. Skipping those constrained additions is equivalent because
  // the native field update has already written zero to every constrained cell.
  const int timing = Timing < 0 ? group.timing : Timing;
  if (timing != 0 && beamz::cuda::yee::PecConstrained(
      target, timing == 1 ? 0 : 1, group.component, metallic_edges, target_z, target_y, target_x)) {
    return;
  }
  const int target_offset = BeamzOffset3D<true, true>(target, target_z, target_y, target_x);
  auto* output = static_cast<float*>(target.data) + target_offset;
  if (Write == SourceWrite::Coincident || (Write == SourceWrite::Batched && group.coincident && dims[0] > 1)) {
    float value = *output;
    // Source products are formed before the scatter-add in the JAX reference.
    for (int source = 0; source < dims[0]; ++source)
      value = __fadd_rn(value, SourceProduct(group, source, z, y, x, step_offset));
    *output = value;
  } else {
    const float contribution = SourceProduct(group, source_index, z, y, x, step_offset);
    if (Write == SourceWrite::Atomic || (Write == SourceWrite::Batched && !group.disjoint && dims[0] != 1))
      atomicAdd(output, contribution);
    else
      *output += contribution;
  }
}

template <SourceWrite Write, int Timing = -1>
__global__ void ApplySourceGroup(BeamzBuffer target, BeamzSourceGroupLaunch group,
                                 int step, int metallic_edges, int z_blocks = 0) {
  int source = 0;
  if constexpr (Timing < 0 && Write != SourceWrite::Coincident) {
    source = blockIdx.z / z_blocks;
  }
  const int z = (blockIdx.z - source * z_blocks) * blockDim.z + threadIdx.z;
  ApplySourceGroupCell<Write, Timing>(target, group, source, step, metallic_edges,
      z, blockIdx.y * blockDim.y + threadIdx.y, blockIdx.x * blockDim.x + threadIdx.x);
}

struct SourcePhasePlan {
  BeamzBuffer targets[3];
  BeamzSourceGroupLaunch groups[3];
  int ends[3];
  int x_blocks[3];
  int y_blocks[3];
  int z_blocks[3];
  int low;
  int high[3];
};

__global__ void ApplySourcePhase(SourcePhasePlan plan, int step,
                                 int metallic_edges) {
  const int block = blockIdx.x;
  const int index = block < plan.ends[0] ? 0 : (block < plan.ends[1] ? 1 : 2);
  int local = block - (index == 0 ? 0 : plan.ends[index - 1]);
  const int bx = local % plan.x_blocks[index];
  local /= plan.x_blocks[index];
  const int by = local % plan.y_blocks[index];
  local /= plan.y_blocks[index];
  const auto &group = plan.groups[index];
  const int x = bx * blockDim.x + threadIdx.x;
  const int y = by * blockDim.y + threadIdx.y;
  const int source = local / plan.z_blocks[index];
  const int z = (local % plan.z_blocks[index]) * blockDim.z + threadIdx.z;
  ApplySourceGroupCell<SourceWrite::Batched>(plan.targets[index], group, source,
      step, metallic_edges, z, y, x, plan.low, plan.high);
}

struct DftPhase {
  float window, sine, cosine;
};

__device__ __forceinline__ bool ValidDftCodes(
    const BeamzDftGroupLaunch& monitors, int monitor) {
  const auto* codes = static_cast<const int32_t*>(monitors.codes.data) + 2 * monitor;
  return (codes[0] == 0 || codes[0] == 1) && (codes[1] == 0 || codes[1] == 1);
}

__device__ __forceinline__ DftPhase PhaseAt(
    const BeamzDftGroupLaunch& monitors, float dt, int step_offset,
    int monitor, int frequency_offset) {
  DftPhase phase{};
  const auto* codes = static_cast<const int32_t*>(monitors.codes.data);
  const auto* counts = static_cast<const int32_t*>(monitors.counts.data);
  const int interval = max(1, counts[5 * monitor + 2]);
  const int64_t absolute_step =
      static_cast<int64_t>(
          static_cast<const int32_t *>(monitors.current_step.data)[0]) +
      step_offset;
  // Keep the invocation origin across graph boundaries. Window comparisons
  // use the same FP32 clock as JAX, even for an off-grid continuation.
  const int64_t tick = int64_t(static_cast<const int32_t*>(monitors.elapsed_steps.data)[0]) +
                       step_offset + 1;
  const float origin = static_cast<const float*>(monitors.time.data)[0];
  const float time = __fmaf_rn(float(tick), dt, origin);
  const auto *windows = static_cast<const float *>(monitors.windows.data);
  const float start = windows[3 * monitor];
  const float end = windows[3 * monitor + 1];
  if (absolute_step % interval == 0 && time >= start && time <= end) {
    phase.window = 1.0f;
    if (codes[2 * monitor] == 1 && isfinite(end) && end > start) {
      const float tau =
          fminf(fmaxf((time - start) / (end - start), 0.0f), 1.0f);
      phase.window = 0.5f * (1.0f - cosf(6.2831853071795864769f * tau));
    }
    // Reduce in cycles before the float conversion. Rounding the absolute
    // phase to FP32 first loses significant bits late in a long acquisition.
    const auto* frequencies = static_cast<const float*>(monitors.frequencies.data);
    double cycles;
    if (monitors.frequencies.rank == 3) {
      // The host splits frequency and cycles per step into FP32 high/low
      // pairs to keep rounding of dt and frequency from accumulating.
      const auto* clock = frequencies + 4 * frequency_offset;
      const double hz = double(clock[0]) + clock[2];
      const double increment = double(clock[1]) + clock[3];
      cycles = hz * origin + increment * tick;
    } else {
      cycles = frequencies[frequency_offset] * (origin + double(dt) * tick);
    }
    const float angle = float(6.2831853071795864769 * (cycles - nearbyint(cycles)));
    sincosf(angle, &phase.sine, &phase.cosine);
  }
  return phase;
}

__global__ void PrepareDftPhases(float dt, BeamzDftGroupLaunch monitors,
                                 int step_offset) {
  const int frequency = blockIdx.x * blockDim.x + threadIdx.x;
  const int monitor = blockIdx.y;
  const int capacity = monitors.frequencies.dims[1];
  if (monitor >= monitors.monitor_count || frequency >= capacity) return;
  const int index = monitor * capacity + frequency;
  const int offset = index + blockIdx.z * monitors.monitor_count * capacity;
  const int count = static_cast<const int32_t*>(monitors.counts.data)[5 * monitor];
  DftPhase phase{};
  if (frequency < count && count <= capacity && ValidDftCodes(monitors, monitor)) {
    phase = PhaseAt(monitors, dt, step_offset + blockIdx.z, monitor, index);
  }
  static_cast<float*>(monitors.phase_window.data)[offset] = phase.window;
  static_cast<float*>(monitors.phase_sin.data)[offset] = phase.sine;
  static_cast<float*>(monitors.phase_cos.data)[offset] = phase.cosine;
}

template <bool Affine = false, class Visit>
__device__ __forceinline__ void ForDftNeighbors(
    const BeamzDftGroupLaunch& monitors, int monitor, int component, int point,
    int64_t elements, Visit visit) {
  if constexpr (Affine) {
    const int base = (6 * monitor + component) * kAffineDftColumns;
    const auto* map = static_cast<const int32_t*>(monitors.indices.data) + base;
    const auto* weights = static_cast<const float*>(monitors.weights.data) + base;
    const unsigned row = point / map[0];
    const unsigned shift = row * map[2] + (point - row * map[0]) * map[1];
    for (int i = 0; i < map[3]; ++i) {
      const unsigned index = shift + map[4 + i];
      if (index < elements) visit(int(index), weights[i]);
    }
    return;
  }
  const int neighbors = BeamzDftNeighbors(monitors.indices);
  const int base = BeamzDftGatherBase(monitors.indices, monitor, component, point);
  for (int neighbor = 0; neighbor < neighbors; ++neighbor) {
    const int index = static_cast<const int32_t*>(monitors.indices.data)[base + neighbor];
    if (index >= 0 && index < elements)
      visit(index, static_cast<const float*>(monitors.weights.data)[base + neighbor]);
  }
}

__device__ __forceinline__ bool ValidDftPoint(
    const BeamzDftGroupLaunch& monitors, const DftRow& row, int point) {
  return row.frequencies > 0 && row.frequencies <= row.stride &&
         point < row.points && row.points <= BeamzDftPointCapacity(monitors.indices);
}

template <bool Paired, bool Affine = false>
__device__ __forceinline__ float2 GatherDftSample(
    const BeamzDftGroupLaunch& monitors, int monitor, int component, int point,
    const DftFields& first, const DftFields& second, bool active0, bool active1) {
  const auto& field = first.values[component];
  int64_t elements = 1;
  for (int axis = 0; axis < field.rank; ++axis) elements *= field.dims[axis];
  float2 sample{};
  ForDftNeighbors<Affine>(monitors, monitor, component, point, elements, [&](int index, float weight) {
    if (active0) sample.x += static_cast<const float*>(field.data)[BeamzPhysicalIndex(field, index)] * weight;
    if (Paired && active1) {
      const auto& other = second.values[component];
      sample.y += static_cast<const float*>(other.data)[BeamzPhysicalIndex(other, index)] * weight;
    }
  });
  return sample;
}

__global__ void
ScatterDftTranspose(const __grid_constant__ DftFields fields,
                    const __grid_constant__ BeamzDftGroupLaunch monitors,
                    int step) {
  const int point = blockIdx.x * blockDim.x + threadIdx.x;
  const int monitor = blockIdx.y / 6, component = blockIdx.y % 6;
  const DftRow row(monitors, monitor);
  if (!ValidDftPoint(monitors, row, point) ||
      row.storage.offset + row.storage.count > monitors.dft_re.dims[0]) return;
  const int slot = BeamzDftSlot(monitors, monitor, component, row.storage.compact);
  if (slot < 0) return;
  const int phase_offset = (step * monitors.monitor_count + monitor) * row.stride;
  float scale = static_cast<const float*>(monitors.phase_window.data)[phase_offset];
  if (scale == 0.f) return;
  if (!ScaleDft(monitors, monitor, fields.dt, scale)) return;
  const int offset = row.storage.offset + slot * row.frequencies * row.points + point;
  const auto* re = static_cast<const float*>(monitors.dft_re.data) + offset;
  const auto* im = static_cast<const float*>(monitors.dft_im.data) + offset;
  const auto* cosines = static_cast<const float*>(monitors.phase_cos.data) + phase_offset;
  const auto* sines = static_cast<const float*>(monitors.phase_sin.data) + phase_offset;
  float cotangent = 0.f;
  for (int frequency = 0; frequency < row.frequencies; ++frequency)
    cotangent += cosines[frequency] * re[frequency * row.points] +
                 sines[frequency] * im[frequency * row.points];
  const float mask = static_cast<const float*>(monitors.component_masks.data)[6 * monitor + component];
  cotangent *= scale * (row.storage.compact ? 1.0f : mask);
  const auto& dst = fields.values[component];
  const int64_t elements = dst.dims[0] * dst.dims[1] * dst.dims[2];
  ForDftNeighbors(monitors, monitor, component, point, elements, [&](int index, float weight) {
    if (weight != 0.f)
      atomicAdd(static_cast<float*>(dst.data) + BeamzPhysicalIndex(dst, index), cotangent * weight);
  });
}

template <bool CachedPhase, int Batch = 1, bool Affine = false>
__device__ __forceinline__ void AccumulateDftSample(
    const DftFields& fields, const BeamzDftGroupLaunch& monitors, const DftRow& row,
    int monitor, int component, int point, int first, bool owns_weight, int step = 0,
    int packed_offset = -1) {
  const int base = monitor * row.stride;
  DftPhase phase{};
  if constexpr (CachedPhase) {
    phase.window = static_cast<const float*>(monitors.phase_window.data)[base + (Batch == 1 ? first : 0)];
  } else {
    if (threadIdx.x == 0) phase = PhaseAt(monitors, fields.dt, step, monitor, base + first);
    phase.window = __shfl_sync(0xffffffff, phase.window, 0);
    phase.sine = __shfl_sync(0xffffffff, phase.sine, 0);
    phase.cosine = __shfl_sync(0xffffffff, phase.cosine, 0);
  }
  if (phase.window == 0.f || point >= row.points) return;
  const int stop = Batch == 1 ? first + 1 : min(row.frequencies, first + Batch);
  if (owns_weight && point == 0) {
    for (int frequency = first; frequency < stop; ++frequency)
      static_cast<float*>(monitors.dft_weight.data)[row.weight + frequency] += phase.window;
  }
  if (component < 0) return;
  const int slot = BeamzDftSlot(monitors, monitor, component, row.storage.compact);
  if (slot < 0) return;
  const float sample = GatherDftSample<false, Affine>(monitors, monitor, component, point,
                                                      fields, fields, true, false).x;
  float scale = phase.window;
  if (!ScaleDft(monitors, monitor, fields.dt, scale)) return;
  for (int frequency = first; frequency < stop; ++frequency) {
    if constexpr (CachedPhase) {
      phase.cosine = static_cast<const float*>(monitors.phase_cos.data)[base + frequency];
      phase.sine = static_cast<const float*>(monitors.phase_sin.data)[base + frequency];
    }
    const int output = packed_offset >= 0 ? packed_offset :
        row.storage.offset + (slot * row.frequencies + frequency) * row.points + point;
    auto& re = static_cast<float*>(monitors.dft_re.data)[output];
    auto& im = static_cast<float*>(monitors.dft_im.data)[output];
    if (monitors.compensation) {
      auto& saved = reinterpret_cast<float2*>(monitors.compensation)[output];
      float2 error = saved;
      AddDftTerm(re, error.x, scale * sample, phase.cosine);
      AddDftTerm(im, error.y, scale * sample, phase.sine);
      saved = error;
    } else {
      re += scale * sample * phase.cosine;
      im += scale * sample * phase.sine;
    }
  }
}

template <bool SingleMonitor, bool CachedPhase>
__global__ void AccumulateDftGroups(DftFields fields, BeamzDftGroupLaunch monitors, int step) {
  const int point = blockIdx.x * blockDim.x + threadIdx.x;
  const int frequency = blockIdx.y * blockDim.y + threadIdx.y;
  const int lane = blockIdx.z * blockDim.z + threadIdx.z;
  const int monitor = SingleMonitor ? 0 : lane / 6;
  const int component = SingleMonitor ? lane : lane % 6;
  if (!SingleMonitor && monitor >= monitors.monitor_count) return;
  const DftRow row(monitors, monitor);
  if (!row.Valid(monitors) || frequency >= row.frequencies || !ValidDftCodes(monitors, monitor)) return;
  AccumulateDftSample<CachedPhase>(fields, monitors, row, monitor, component, point, frequency,
                                    component == 0, step);
}

// Interpolation geometry is shared by both times and every frequency. Gather
// once per point, retaining the original neighbor accumulation order.
__global__ void
GatherDftPair(const __grid_constant__ DftFields first,
              const __grid_constant__ DftFields second,
              const __grid_constant__ BeamzDftGroupLaunch monitors) {
  const int point = blockIdx.x * blockDim.x + threadIdx.x;
  const int monitor = blockIdx.y / 6, component = blockIdx.y % 6;
  const DftRow row(monitors, monitor);
  if (!ValidDftPoint(monitors, row, point) ||
      static_cast<const float*>(monitors.component_masks.data)[monitor * 6 + component] == 0.f) return;
  const auto* windows = static_cast<const float*>(monitors.phase_window.data);
  const bool active0 = windows[monitor * row.stride] != 0.f;
  const bool active1 = windows[(monitor + monitors.monitor_count) * row.stride] != 0.f;
  if (!active0 && !active1) return;
  const auto sample = GatherDftSample<true>(monitors, monitor, component, point,
                                            first, second, active0, active1);
  const int output = ((monitor * 6 + component) * BeamzDftPointCapacity(monitors.indices) + point) * 2;
  static_cast<float*>(monitors.pair_samples.data)[output] = sample.x;
  static_cast<float*>(monitors.pair_samples.data)[output + 1] = sample.y;
}

// Accumulate both observations in chronological order, retaining the DFT
// accumulator in registers between them. The intermediate field bank is sparse
// but includes every interpolation neighbor in this gather plan.
__global__ void
AccumulateDftPair(const __grid_constant__ DftFields first,
                  const __grid_constant__ DftFields second,
                  const __grid_constant__ BeamzDftGroupLaunch monitors) {
  const int point = blockIdx.x * blockDim.x + threadIdx.x;
  const int frequency = blockIdx.y * blockDim.y + threadIdx.y;
  const int lane = blockIdx.z * blockDim.z + threadIdx.z;
  const int monitor = lane / 6, component = lane % 6;
  if (monitor >= monitors.monitor_count)
    return;
  const DftRow row(monitors, monitor);
  if (!row.Valid(monitors) || frequency >= row.frequencies || point >= row.points) return;
  const int slot = BeamzDftSlot(monitors, monitor, component, row.storage.compact);
  const int offset = slot < 0 ? -1 : row.storage.offset + (slot * row.frequencies + frequency) * row.points + point;
  const int base = ((monitor * 6 + component) * BeamzDftPointCapacity(monitors.indices) + point) * 2;
  auto sample = [&](int version, float& dt) {
    dt = version ? second.dt : first.dt;
    return static_cast<const float*>(monitors.pair_samples.data)[base + version];
  };
  AccumulateDftWindow<1, 2>(monitors, row, monitor, frequency, offset,
                             component == 0 && point == 0, slot >= 0, 2, sample);
}

// Each lane owns one interpolation point. Reuse its sample in registers across
// a small frequency batch; separate batches retain frequency parallelism.
// Small frequency plans keep the original fused kernel.
constexpr int kDftFrequencyBatch = 8;
__global__ void AccumulateDftReusedSamples(
    const __grid_constant__ DftFields fields,
    const __grid_constant__ BeamzDftGroupLaunch monitors) {
  const int point = blockIdx.x * blockDim.x + threadIdx.x;
  const int monitor = blockIdx.y / 6, component = blockIdx.y % 6;
  const int first_frequency = blockIdx.z * kDftFrequencyBatch;
  const DftRow row(monitors, monitor);
  if (!row.Valid(monitors) || first_frequency >= row.frequencies) return;
  AccumulateDftSample<true, kDftFrequencyBatch>(fields, monitors, row, monitor, component,
                                                 point, first_frequency, component == 0);
}

// Severe aperture/frequency mismatch makes a rectangular launch mostly empty.
// Traverse the exact packed accumulator arena instead, retaining frequency
// parallelism. Bound monitor count so the small descriptor search stays cheap.
__global__ void AccumulateDftPacked(
    const __grid_constant__ DftFields fields,
    const __grid_constant__ BeamzDftGroupLaunch monitors) {
  const int offset = blockIdx.x * blockDim.x + threadIdx.x;
  DftRow row;
  int monitor, slot, frequency, point;
  if (!row.FindPacked(monitors, offset, monitor, slot, frequency, point)) return;
  const int component = BeamzDftComponent(monitors, monitor, slot, row.storage.compact);
  AccumulateDftSample<true>(fields, monitors, row, monitor, component, point, frequency, slot == 0, 0, offset);
}

// A block owns one component. For wide spectra, stage each interpolated
// sample once and update the complex accumulators in chronological order.
enum class AffinePass { Direct, Gather, Reduce };

template <AffinePass Pass>
__global__ void AccumulateAffine(const __grid_constant__ DftFields fields,
                                 const __grid_constant__ BeamzDftGroupLaunch monitors,
                                 int version = 0) {
  int block = blockIdx.x;
  int base = 0;
  for (int m = 0; m < monitors.monitor_count; ++m) {
    const DftRow row(monitors, m);
    if (!row.Valid(monitors)) return;
    const bool wide = row.frequencies > kAffineDftBatch;
    if (Pass == AffinePass::Reduce && !wide) continue;
    const int np = (row.points - 1) / kAffineDftThreads + 1;
    const int nf = Pass == AffinePass::Gather ? 1 : (row.frequencies - 1) / kAffineDftBatch + 1;
    const int slots = row.storage.count / (row.points * row.frequencies);
    const int blocks = np * nf * slots;
    if (block < blocks) {
      const int slot = block / (np * nf);
      const int point = (block % np) * kAffineDftThreads + threadIdx.x;
      if (point >= row.points) return;
      const int first = (block / np % nf) * kAffineDftBatch;
      const int sample = base + slot * row.points + point;
      if constexpr (Pass == AffinePass::Reduce) {
        const int offset = row.storage.offset + (slot * row.frequencies + first) * row.points + point;
        AccumulateDftWindow<kAffineDftBatch>(
            monitors, row, m, first, offset, slot == 0 && point == 0, true, version + 1,
            [&](int i, float& dt) {
              dt = fields.dt;
              return monitors.window.data[i * monitors.window.stride + sample];
            });
      } else {
        const int component = BeamzDftComponent(monitors, m, slot, true);
        if (Pass == AffinePass::Gather && wide) {
          if (static_cast<const float*>(monitors.phase_window.data)[m * row.stride] == 0.f) return;
          monitors.window.data[version * monitors.window.stride + sample] =
              GatherDftSample<false, true>(monitors, m, component, point, fields, fields, true, false).x;
        } else {
          AccumulateDftSample<true, kAffineDftBatch, true>(fields, monitors, row, m, component,
                                                           point, first, slot == 0);
        }
      }
      return;
    }
    block -= blocks;
    if (wide) base += slots * row.points;
  }
}

// No samples survive the current graph, including a partial final window.
// This also flushes the state before any host convergence check or segment end.
cudaError_t LaunchAffineWindow(cudaStream_t stream, const DftFields& fields,
                               BeamzDftGroupLaunch monitors, int step, int steps) {
  const auto& window = monitors.window;
  const int version = step % kAffineDftDepth;
  const int stride = monitors.monitor_count * monitors.frequencies.dims[1];
  float* phases = window.data + kAffineDftDepth * window.stride;
  monitors.phase_window.data = phases;
  monitors.phase_sin.data = phases + kAffineDftDepth * stride;
  monitors.phase_cos.data = phases + 2 * kAffineDftDepth * stride;
  if (!version) {
    const auto error = BeamzEnqueueDftPhases(stream, fields.dt, monitors, step,
                                            std::min(kAffineDftDepth, steps - step));
    if (error != cudaSuccess) return error;
  }
  auto current = monitors;
  for (auto* phase : {&current.phase_sin, &current.phase_cos, &current.phase_window})
    phase->data = static_cast<float*>(phase->data) + version * stride;
  AccumulateAffine<AffinePass::Gather><<<window.gather_blocks, kAffineDftThreads, 0, stream>>>(
      fields, current, version);
  const auto error = cudaGetLastError();
  if (error != cudaSuccess || (version + 1 < kAffineDftDepth && step + 1 < steps)) return error;
  AccumulateAffine<AffinePass::Reduce><<<window.reduce_blocks, kAffineDftThreads, 0, stream>>>(
      fields, monitors, version);
  return cudaGetLastError();
}

cudaError_t LaunchDftGroups(cudaStream_t stream, const BeamzLaunch &h_launch,
                            const BeamzLaunch &e_launch,
                            BeamzDftGroupLaunch monitors, int32_t step,
                            bool batched_phases = false) {
  const DftFields fields = MakeDftFields(h_launch, e_launch);
  const int frequency_threads =
      monitors.monitor_count == 1 && monitors.frequencies.dims[1] == 3 ? 3 : 2;
  const dim3 threads(32, frequency_threads, 2);
  const dim3 blocks = SampleBlocks(monitors, threads);
  // A phase is shared by every component and point of one monitor/frequency.
  // For monitor-heavy work, one tiny producer launch removes repeated sincosf
  // calls from every 32-point block. Small plans keep the original fused path
  // so an extra kernel launch cannot dominate a short gather.
  const int affine_blocks = monitors.indices.rank == 2 ? monitors.indices.plane_stride : 0;
  const bool cache_phase =
      batched_phases || affine_blocks || BeamzDftPointCapacity(monitors.indices) > kTileX ||
      monitors.monitor_count * monitors.frequencies.dims[1] >= 32;
  if (batched_phases) {
    const int offset =
        step * monitors.monitor_count * monitors.frequencies.dims[1];
    for (auto *phase :
         {&monitors.phase_sin, &monitors.phase_cos, &monitors.phase_window})
      phase->data = static_cast<float *>(phase->data) + offset;
  } else if (cache_phase) {
    const auto error = BeamzEnqueueDftPhases(stream, fields.dt, monitors, step, 1);
    if (error != cudaSuccess) return error;
  }
  const int64_t rectangular_values = monitors.monitor_count * 6LL *
      BeamzDftPointCapacity(monitors.indices) * monitors.frequencies.dims[1];
  const bool packed_launch = cache_phase && monitors.monitor_count <= 8 &&
      monitors.dft_re.dims[0] > 0 &&
      monitors.dft_re.dims[0] <= std::numeric_limits<int>::max() &&
      monitors.dft_re.dims[0] * 4 < rectangular_values;
  if (affine_blocks) {
    AccumulateAffine<AffinePass::Direct><<<affine_blocks, kAffineDftThreads, 0, stream>>>(fields, monitors);
  } else if (packed_launch) {
    const int threads = 256;
    const int blocks = (monitors.dft_re.dims[0] + threads - 1) / threads;
    AccumulateDftPacked<<<blocks, threads, 0, stream>>>(fields, monitors);
  } else if (cache_phase && monitors.frequencies.dims[1] >= 16) {
    const int batches = (monitors.frequencies.dims[1] + kDftFrequencyBatch - 1) / kDftFrequencyBatch;
    AccumulateDftReusedSamples<<<PointBlocks(monitors, batches), kPointThreads, 0, stream>>>(
        fields, monitors);
  } else {
    WithFlag(monitors.monitor_count == 1, [&](auto single) {
      WithFlag(cache_phase, [&](auto cached) {
        AccumulateDftGroups<decltype(single)::value, decltype(cached)::value>
            <<<blocks, threads, 0, stream>>>(fields, monitors, step);
      });
    });
  }
  return cudaPeekAtLastError();
}

}  // namespace

cudaError_t BeamzEnqueueSourceGroup(
    cudaStream_t stream, const BeamzLaunch& launch, const BeamzBuffer& target,
    const BeamzSourceGroupLaunch& group, int32_t step) {
  const dim3 threads = SourceThreads(group.coefficients.dims[3]);
  dim3 blocks = SourceBlocks(group, threads);
  if (group.coefficients.dims[0] == 1) {
    WithIndex(group.timing, [&](auto timing) {
      ApplySourceGroup<SourceWrite::Direct, decltype(timing)::value>
          <<<blocks, threads, 0, stream>>>(target, group, step, launch.metallic_edges);
    });
  } else if (group.coincident) {
    ApplySourceGroup<SourceWrite::Coincident><<<blocks, threads, 0, stream>>>(
        target, group, step, launch.metallic_edges);
  } else {
    const int z_blocks = blocks.z;
    blocks.z *= group.coefficients.dims[0];
    WithFlag(group.disjoint, [&](auto disjoint) {
      constexpr auto mode = decltype(disjoint)::value ? SourceWrite::Direct : SourceWrite::Atomic;
      ApplySourceGroup<mode><<<blocks, threads, 0, stream>>>(target, group, step, launch.metallic_edges, z_blocks);
    });
  }
  return cudaPeekAtLastError();
}

namespace {
__global__ void ApplySparseSource(BeamzBuffer target, BeamzNativeScatter source,
                                  const int32_t* current, int offset, int edges) {
  const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= source.indices.dims[0]) return;
  const int logical = static_cast<const int32_t*>(source.indices.data)[i];
  const int nx = int(target.dims[2]), ny = int(target.dims[1]);
  const int zy = logical / nx;
  if (source.timing && beamz::cuda::yee::PecConstrained(
      target, source.timing == 1 ? 0 : 1, source.component, edges, zy / ny, zy % ny, logical % nx))
    return;
  const int sample = min(*current + offset, int(source.waveform.dims[0]) - 1);
  const float amp = static_cast<const float*>(source.waveform.data)[sample];
  const auto* ends = static_cast<const int32_t*>(source.ends.data);
  const auto* weights = static_cast<const float*>(source.coefficients.data);
  auto* values = static_cast<float*>(target.data);
  const int index = BeamzPhysicalIndex(target, logical);
  values[index] = ScatterContributions(values[index], i, amp, ends, weights);
}
}  // namespace

cudaError_t BeamzEnqueueNativeScatter(cudaStream_t stream,
                                      const BeamzProgramLaunch& program,
                                      const BeamzNativeScatter& source,
                                      int offset) {
  const BeamzBuffer& target = source.timing == 0
      ? program.h_ab.inputs[3 + source.component]
      : (source.timing == 1 ? program.h_ab : program.e_ab).outputs[source.component];
  constexpr int threads = 256;
  const int blocks = int((source.indices.dims[0] + threads - 1) / threads);
  if (!blocks) return cudaSuccess;
  ApplySparseSource<<<blocks, threads, 0, stream>>>(
      target, source,
      static_cast<const int32_t*>(program.source_groups[0].current_step.data),
      offset, program.h_ab.metallic_edges);
  return cudaGetLastError();
}

cudaError_t BeamzEnqueueDftGroups(cudaStream_t stream,
                                  const BeamzLaunch& h_launch,
                                  const BeamzLaunch& e_launch,
                                  const BeamzDftGroupLaunch& monitors,
                                  int32_t step, int32_t steps) {
  if (monitors.window.data && steps > 1)
    return LaunchAffineWindow(stream, MakeDftFields(h_launch, e_launch), monitors, step, steps);
  return LaunchDftGroups(stream, h_launch, e_launch, monitors, step);
}

cudaError_t BeamzEnqueueBatchedDftGroups(cudaStream_t stream,
                                         const BeamzLaunch &h_launch,
                                         const BeamzLaunch &e_launch,
                                         const BeamzDftGroupLaunch &monitors,
                                         int32_t step) {
  return LaunchDftGroups(stream, h_launch, e_launch, monitors, step, true);
}

cudaError_t BeamzEnqueueDftPhases(cudaStream_t stream, float dt,
                                  const BeamzDftGroupLaunch &monitors,
                                  int32_t first_step, int32_t steps) {
  const int frequencies = monitors.frequencies.dims[1];
  constexpr int phase_threads = 32;
  const dim3 phase_blocks((frequencies + phase_threads - 1) / phase_threads,
                          monitors.monitor_count, steps);
  PrepareDftPhases<<<phase_blocks, phase_threads, 0, stream>>>(dt, monitors, first_step);
  return cudaGetLastError();
}

cudaError_t BeamzEnqueueDftTranspose(cudaStream_t stream,
                                     const BeamzBuffer *field_cotangents,
                                     float dt,
                                     const BeamzDftGroupLaunch &monitors,
                                     int32_t phase_step) {
  DftFields fields{};
  fields.dt = dt;
  std::copy_n(field_cotangents, 6, fields.values);
  ScatterDftTranspose<<<PointBlocks(monitors), kPointThreads, 0, stream>>>(
      fields, monitors, phase_step);
  return cudaGetLastError();
}

cudaError_t BeamzEnqueueSourcePhase(cudaStream_t stream, const BeamzLaunch& h,
                                    const BeamzLaunch& e,
                                    const BeamzSourceGroupLaunch* groups,
                                    int32_t count, int timing, int32_t step,
                                    bool shell_only, int inner_margin) {
  if (groups == nullptr || count == 0)
    return cudaSuccess;
  if (count != 9 || timing < 0 || timing > 2)
    return cudaErrorInvalidValue;
  SourcePhasePlan plan{};
  if (shell_only || inner_margin >= 0) {
    plan.low = h.uniform_cpml_thickness + (shell_only ? 0 : inner_margin);
    for (int axis = 0; axis < 3; ++axis) plan.high[axis] = MagneticExtent(h, axis) - plan.low;
  }
  int64_t max_x_extent = 1;
  for (int component = 0; component < 3; ++component) {
    const auto &group = groups[timing * 3 + component];
    if (group.coefficients.dims[0] > 0)
      max_x_extent = std::max(max_x_extent, group.coefficients.dims[3]);
  }
  const dim3 threads = SourceThreads(max_x_extent);
  int total = 0, active = 0, last = -1;
  for (int component = 0; component < 3; ++component) {
    const auto &group = groups[timing * 3 + component];
    plan.groups[component] = group;
    plan.targets[component] = timing == 0   ? e.inputs[component]
                              : timing == 1 ? h.outputs[component]
                                            : e.outputs[component];
    if (group.coefficients.dims[0] > 0) {
      ++active;
      last = component;
      const auto shape = SourceBlocks(group, threads);
      plan.x_blocks[component] = shape.x;
      plan.y_blocks[component] = shape.y;
      plan.z_blocks[component] = shape.z;
      const int64_t blocks = int64_t(shape.x) * shape.y * shape.z *
                             (group.coincident ? 1 : group.coefficients.dims[0]);
      if (blocks > std::numeric_limits<int>::max() - total)
        return cudaErrorInvalidValue;
      total += static_cast<int>(blocks);
    }
    plan.ends[component] = total;
  }
  if (active == 0)
    return cudaSuccess;
  if (active == 1 && !shell_only && inner_margin < 0)
    return BeamzEnqueueSourceGroup(stream, h, plan.targets[last],
                                   plan.groups[last], step);
  ApplySourcePhase<<<total, threads, 0, stream>>>(plan, step, h.metallic_edges);
  return cudaPeekAtLastError();
}

cudaError_t BeamzEnqueueDftPair(cudaStream_t stream, const BeamzLaunch &h1,
                                const BeamzLaunch &e1, const BeamzLaunch &h2,
                                const BeamzLaunch &e2,
                                const BeamzDftGroupLaunch &monitors, int step) {
  const auto &samples = monitors.pair_samples;
  if (monitors.phase_sin.dims[0] < 2 * monitors.monitor_count ||
      samples.rank != 4 || samples.element_type != kBeamzF32 ||
      samples.data == nullptr || samples.dims[0] != monitors.monitor_count ||
      samples.dims[1] != 6 || samples.dims[2] != BeamzDftPointCapacity(monitors.indices) ||
      samples.dims[3] != 2)
    return cudaErrorInvalidValue;
  const auto first = MakeDftFields(h1, e1), second = MakeDftFields(h2, e2);
  const auto status = BeamzEnqueueDftPhases(stream, first.dt, monitors, step, 2);
  if (status != cudaSuccess) return status;
  GatherDftPair<<<PointBlocks(monitors), kPointThreads, 0, stream>>>(first, second, monitors);
  if (auto error = cudaPeekAtLastError(); error != cudaSuccess)
    return error;
  const dim3 threads(32, 2, 2);
  AccumulateDftPair<<<SampleBlocks(monitors, threads), threads, 0, stream>>>(first, second, monitors);
  return cudaPeekAtLastError();
}
