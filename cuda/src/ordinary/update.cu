#include <cuda_runtime_api.h>

#include "abi_layout.h"
#include "kernels.h"
#include "launch.h"
#include "yee_primitives.cuh"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_pipeline.h>
#include <iterator>
#include <limits>
#include <type_traits>
#include <utility>
#ifndef BEAMZ_CUDA_MSTEP_TRACED_CELL
#define BEAMZ_CUDA_MSTEP_TRACED_CELL 0
#endif
#if BEAMZ_CUDA_MSTEP_TRACED_CELL
#include "yee_cell_generated.cuh"
#endif

namespace {

namespace yee = beamz::cuda::yee;
using namespace beamz::cuda::dispatch;

constexpr int kTileX = 32;
constexpr int kTileY = 4;
constexpr int kTileZ = 2;
constexpr int kPressureTileZ = 1;
constexpr int kPecStripBlocks = 8;

template <int X_, int Y_, int Z_, int Planes>
struct FusedTile {
  static constexpr int X = X_, Y = Y_, Z = Z_;
  static constexpr int SharedX = X + 1, SharedY = Y + 1;
  static constexpr int Plane = SharedX * SharedY, Volume = Planes * Plane;
  static constexpr size_t SharedBytes = 3 * Volume * sizeof(float);
  __device__ static int Offset(int z, int y, int x) {
    return (z * SharedY + y) * SharedX + x;
  }
};

using PecTile = FusedTile<32, 16, 2, 3>;
template <int Width, int Height, int Depth>
using CpmlTile = FusedTile<Width, Height, Depth, 2>;

template <bool Streamed>
struct YeePhase {
  [[maybe_unused]] static constexpr int nterms = beamz::cuda::abi::kCpmlTermCount;
  float inv_resolution, dt_over_eps;
  int metallic_edges, uniform_cpml_thickness;
  const float* metrics[3];
  BeamzBuffer inputs[Streamed ? 37 : 12];
  BeamzBuffer outputs[Streamed ? 9 : 3];

  YeePhase() = default;
  explicit YeePhase(const BeamzLaunch& launch)
      : inv_resolution(launch.inv_resolution), dt_over_eps(launch.dt_over_eps),
        metallic_edges(launch.metallic_edges),
        uniform_cpml_thickness(launch.uniform_cpml_thickness) {
    for (int axis = 0; axis < 3; ++axis)
      metrics[axis] = static_cast<const float*>(launch.metrics[axis].data);
    std::copy_n(launch.inputs, std::size(inputs), inputs);
    std::copy_n(launch.outputs, std::size(outputs), outputs);
  }
};

using FusedYeePhase = YeePhase<false>;
using StreamedYeePhase = YeePhase<true>;
static_assert(sizeof(StreamedYeePhase) + sizeof(BeamzTensorLaunch) <= 4096);

bool ValidField(const BeamzBuffer& value) {
  return value.element_type == kBeamzF32 && value.rank == 3 && value.data &&
         BeamzCheckedElements(value) > 0;
}

bool ValidMaterial(const BeamzLaunch& launch, int component, bool packed) {
  const auto& decay = launch.inputs[6 + component];
  const auto& source = launch.inputs[9 + component];
  const auto& target = launch.outputs[component];
  if (!decay.data || !source.data || decay.element_type != kBeamzF32 ||
      BeamzCheckedElements(decay) <= 0 || BeamzCheckedElements(source) <= 0) return false;
  if (packed) {
    const int64_t cells = BeamzCheckedElements(target);
    if (source.rank == 1) return source.dims[0] >= (cells + 3) / 4;
    return source.dims[0] == 1 && source.dims[1] == (cells + 31) / 32;
  }
  if (source.element_type != kBeamzF32) return false;
  for (const auto* value : {&decay, &source}) {
    if (value->rank == 0) continue;
    if (value->rank != 3) return false;
    for (int axis = 0; axis < 3; ++axis)
      if (value->dims[axis] != 1 && value->dims[axis] != target.dims[axis]) return false;
  }
  return true;
}

// CUDA's three phase outputs are the Yee components of one vector field.  The
// curl inputs must be the complementary staggered field: forward H curls use
// one extra cell on their derivative axis; backward E curls use one fewer.
// Requiring this exact relationship catches mismatched FFI buffers before any
// kernel computes a flat address from a foreign shape.
bool CompatibleCurlInput(const BeamzLaunch& launch, const BeamzBuffer& output, yee::CurlTerm term) {
  const auto& source = launch.inputs[3 + term.source_component];
  const int axis = term.derivative_axis;
  // Only transverse components take a derivative along this axis.
  if (launch.metric_kind == 2 && launch.metrics[axis].dims[0] < output.dims[axis]) return false;
  for (int dimension = 0; dimension < 3; ++dimension) {
    const int shift = dimension == axis ? (launch.phase == 0 ? 1 : -1) : 0;
    if (source.dims[dimension] != output.dims[dimension] + shift) return false;
  }
  return true;
}

bool ValidSlab(const BeamzBuffer& value, const BeamzBuffer& target, int axis, bool profile) {
  // An inactive CPML axis has an empty packed slab.  It needs no allocation;
  // CorrectCpml bypasses it before reading either the profile or psi buffer.
  if (value.rank != 3 || value.element_type != kBeamzF32 || BeamzCheckedElements(value) < 0) return false;
  const auto thickness = value.dims[axis];
  if (thickness > target.dims[axis] || (thickness && !value.data)) return false;
  for (int dimension = 0; dimension < 3; ++dimension) {
    if (dimension == axis || (profile && value.dims[dimension] == 1)) continue;
    if ((profile && thickness) || value.dims[dimension] != target.dims[dimension]) return false;
  }
  return true;
}

cudaError_t ValidatePhase(const BeamzLaunch& launch) {
  if (launch.phase < 0 || launch.phase > 1 || launch.metric_kind < 0 ||
      launch.metric_kind > 2 || (launch.nterms != 0 && launch.nterms != 6) ||
      launch.metallic_edges < 0 || launch.metallic_edges > 63 ||
      !std::isfinite(launch.dt) || !std::isfinite(launch.resolution) ||
      !std::isfinite(launch.inv_resolution) || launch.dt <= 0.0f ||
      launch.resolution <= 0.0f || launch.inv_resolution <= 0.0f ||
      launch.uniform_cpml_thickness < 0 ||
      (launch.nterms == 0 && launch.uniform_cpml_thickness != 0)) {
    return cudaErrorInvalidValue;
  }
  for (const auto& metric : launch.metrics) {
    if (BeamzCheckedElements(metric) < 0 || metric.element_type != kBeamzF32 ||
        (launch.metric_kind && (metric.rank != launch.metric_kind - 1 || !metric.data)))
      return cudaErrorInvalidValue;
  }
  const bool packed = launch.phase == 1 && BeamzHasPackedTables(launch);
  for (int component = 0; component < 6; ++component)
    if (!ValidField(launch.inputs[component])) return cudaErrorInvalidValue;
  for (int component = 0; component < 3; ++component) {
    const auto& output = launch.outputs[component];
    if (!output.data || output.element_type != kBeamzF32 || !SameShape(launch.inputs[component], output) ||
        !CompatibleCurlInput(launch, output, yee::FirstCurlTerm(component)) ||
        !CompatibleCurlInput(launch, output, yee::SecondCurlTerm(component)) ||
        !ValidMaterial(launch, component, packed)) return cudaErrorInvalidValue;
  }
  if (launch.tensor) {
    const auto& t = *launch.tensor;
    if (launch.phase != 1 || t.cross.rank != 4 || t.cross.dims[3] != 3 ||
        t.cross.element_type != kBeamzF32 || !t.cross.data || BeamzCheckedElements(t.cross) < 0 ||
        t.origin.rank != 1 || t.origin.dims[0] != 3 ||
        t.origin.element_type != kBeamzS32 || !t.origin.data)
      return cudaErrorInvalidValue;
    for (int axis = 0; axis < 3; ++axis) {
      const auto& width = t.widths[axis];
      if (t.cross.dims[axis] < 2 || width.element_type != kBeamzF32 || !width.data ||
          !(width.rank == 0 || (width.rank == 1 &&
            width.dims[0] == launch.outputs[2 - axis].dims[axis])))
        return cudaErrorInvalidValue;
    }
    for (int c = 0; c < 3; ++c) {
      if (!ValidField(t.curls[c])) return cudaErrorInvalidValue;
      for (int axis = 0; axis < 3; ++axis)
        if (t.curls[c].dims[axis] != t.cross.dims[axis] - (axis == 2 - c))
          return cudaErrorInvalidValue;
    }
  }
  if (launch.nterms != 0) {
    const BeamzBuffer& metadata = launch.inputs[12];
    if (metadata.element_type != kBeamzS32 || metadata.rank != 2 ||
        metadata.dims[0] != 6 || metadata.dims[1] != 5 ||
        metadata.data == nullptr) {
      return cudaErrorInvalidValue;
    }
    const int psi_input_base = 13 + 3 * launch.nterms;
    for (int term = 0; term < launch.nterms; ++term) {
      const BeamzBuffer& input = launch.inputs[psi_input_base + term];
      const BeamzBuffer& output = launch.outputs[3 + term];
      const BeamzBuffer& target = launch.outputs[term / 2];
      const int axis = yee::CpmlAxis(term);
      if (!ValidSlab(input, target, axis, false) || input.element_type != output.element_type ||
          !SameShape(input, output) ||
          (output.dims[axis] > 0 && !output.data))
        return cudaErrorInvalidValue;
      if (launch.uniform_cpml_thickness > 0 && input.dims[axis] != 2LL * launch.uniform_cpml_thickness)
        return cudaErrorInvalidValue;
      for (int coefficient = 0; coefficient < 3; ++coefficient) {
        const auto& profile = launch.inputs[13 + 3 * term + coefficient];
        if (!ValidSlab(profile, target, axis, true) || profile.dims[axis] != input.dims[axis])
          return cudaErrorInvalidValue;
      }
    }
  }
  return cudaSuccess;
}

__device__ __forceinline__ bool BufferContains(const BeamzBuffer& value, int z, int y, int x) {
  return z >= 0 && y >= 0 && x >= 0 && z < value.dims[0] &&
         y < value.dims[1] && x < value.dims[2];
}

template <bool Compact = false>
__device__ __forceinline__ float Read3D(const BeamzBuffer& value, int z, int y,
                                        int x) {
  const int offset = BeamzOffset3D<Compact>(value, z, y, x);
  return static_cast<const float*>(value.data)[offset];
}

template <bool Compact = false>
struct FieldReader {
  const BeamzBuffer* inputs;
  int z, y, x;

  __device__ __forceinline__ float operator()(int component, int dz, int dy, int dx) const {
    return Read3D<Compact>(inputs[3 + component], z + dz, y + dy, x + dx);
  }
};

template <bool Compact = false>
__device__ __forceinline__ void Store3D(const BeamzBuffer& field, int z, int y, int x,
                                       float value) {
  static_cast<float*>(field.data)[BeamzOffset3D<Compact>(field, z, y, x)] = value;
}

__device__ __forceinline__ int LogicalIndex(const BeamzBuffer& field, int z, int y, int x) {
  return (z * int(field.dims[1]) + y) * int(field.dims[2]) + x;
}

template <int Phase, bool Packed, int Layout = 0, bool Compact = false, class Launch>
__device__ __forceinline__ float MaterialUpdate(const Launch& launch, int component,
                                                int z, int y, int x, float old, float curl) {
  const auto& decay = launch.inputs[6 + component];
  const auto& source = launch.inputs[9 + component];
  if constexpr (Packed) {
    const int linear = LogicalIndex(launch.outputs[component], z, y, x);
    const float coefficient = yee::PackedMaterialSource<Layout>(
        static_cast<const float*>(decay.data), decay.dims[0],
        static_cast<const uint32_t*>(source.data), linear, source.rank);
    return yee::AdvanceYeeField(Phase, old, 1.f, coefficient, curl);
  } else {
    auto coefficient = [&](const BeamzBuffer& field) {
      if (Layout == -1 || field.rank == 0) return *static_cast<const float*>(field.data);
      if constexpr (Layout == -2) {
        if (field.compact_slots) {
          const int offset = __ldg(field.compact_slots + z);
          const int index = offset < 0 ? ~offset : offset +
              (field.dims[1] == 1 ? 0 : y*field.row_stride) + (field.dims[2] == 1 ? 0 : x);
          return __ldg(static_cast<const float*>(field.data) + index);
        }
      }
      return Read3D<Compact>(field, field.dims[0] == 1 ? 0 : z,
                            field.dims[1] == 1 ? 0 : y, field.dims[2] == 1 ? 0 : x);
    };
    return yee::AdvanceYeeField(Phase, old, coefficient(decay), coefficient(source), curl);
  }
}

template <int Term, bool UniformCpml, int ActiveAxes>
__device__ __forceinline__ float CorrectCpml(float derivative, int z, int y,
                                             int x, const StreamedYeePhase& launch) {
  // The 3D compiler emits the six curl terms in this fixed derivative order.
  // CPML coefficient buffers are 1D profiles along their derivative axis.
  constexpr int axis = yee::CpmlAxis(Term);
  constexpr float sign = yee::CpmlSign(Term);
  if constexpr (ActiveAxes >= 0 && !(ActiveAxes & (1 << axis)))
    return sign * derivative;
  const auto* descriptor = static_cast<const int32_t*>(launch.inputs[12].data);
  const int low = UniformCpml ? launch.uniform_cpml_thickness : descriptor[5 * Term + 2];
  const int high = UniformCpml ? low : descriptor[5 * Term + 3];
  const int size = int(launch.outputs[Term / 2].dims[axis]);
  int point[3] = {z, y, x};
  int packed;
  if constexpr (UniformCpml) {
    packed = yee::CpmlIndex(point[axis], size, low, high);
    if (packed < 0) return sign * derivative;
  } else if (!yee::CpmlPackedCoordinate(point[axis], size, low, high, &packed) ||
             packed >= int(launch.outputs[3 + Term].dims[axis])) {
    // Metadata arrives in a device buffer, so the host cannot inspect its
    // values without synchronizing every launch. Invalid foreign metadata is a
    // no-op recurrence rather than an out-of-bounds packed-slab access.
    return sign * derivative;
  }

  point[axis] = packed;
  const auto& psi = launch.outputs[3 + Term];
  const int offset = LogicalIndex(psi, point[0], point[1], point[2]);
  return yee::CpmlView(launch, Term).Correct(packed, offset, sign, derivative);
}

struct CurlTape {
  float* curl[3];
  float* old_e[3];
  bool last_step;
  BeamzCurlRegion region;
};

// One policy applies to all three components. The destination itself selects
// tensor scratch or the adjoint tape, so a flag cannot silently drop a write.
template <int Phase, bool Cpml, int MetricKind, bool PackedLosslessMaterial,
          bool HasMetallicEdges = true, bool UniformCpml = false, bool Compact = false,
          int ActiveAxes = -1, int CoefficientLayout = 0>
struct YeeUpdate {
  template <typename Capture = std::nullptr_t>
  static __device__ __forceinline__ void Apply(
      const StreamedYeePhase& launch, int z, int y, int x,
      const Capture& capture = nullptr) {
    Write<0>(launch, z, y, x, capture);
    Write<1>(launch, z, y, x, capture);
    Write<2>(launch, z, y, x, capture);
  }

 private:
  template <int Component, typename Capture>
  static __device__ __forceinline__ void Write(
      const StreamedYeePhase& launch, int z, int y, int x, const Capture& capture) {
    constexpr bool Tensor = std::is_same_v<Capture, BeamzTensorLaunch>;
    constexpr bool RecordCurl = std::is_same_v<Capture, CurlTape>;
    static_assert(std::is_same_v<Capture, std::nullptr_t> ||
                  (Phase == 1 && (Tensor || RecordCurl)));
    const BeamzBuffer& input = launch.inputs[Component];
    const BeamzBuffer& output = launch.outputs[Component];
    if (z >= int(output.dims[0]) || y >= int(output.dims[1]) || x >= int(output.dims[2])) return;
    const bool zero_on_wall = HasMetallicEdges &&
        yee::PecConstrained(output, Phase, Component, launch.metallic_edges, z, y, x);
    if constexpr (!Cpml && !Tensor && !RecordCurl) {
      if (zero_on_wall) return Store3D<Compact>(output, z, y, x, 0.f);
    }
    const FieldReader<Compact> read{launch.inputs, z, y, x};
    auto difference = [&](yee::CurlTerm term) {
      const int axis = term.derivative_axis;
      const int coordinate = axis == 0 ? z : axis == 1 ? y : x;
      const int size = int(launch.inputs[3 + term.source_component].dims[axis]);
      const float scale = yee::MetricScale<MetricKind>(launch.metrics, launch.inv_resolution, axis, coordinate);
      return yee::Difference<Phase, Phase == 1>(term, read, scale, coordinate, size,
                                               HasMetallicEdges ? launch.metallic_edges : 0);
    };
    const float first = difference(yee::FirstCurlTerm(Component));
    const float second = difference(yee::SecondCurlTerm(Component));
    float curl;
    if constexpr (Cpml) {
      curl = CorrectCpml<2 * Component, UniformCpml, ActiveAxes>(first, z, y, x, launch) +
             CorrectCpml<2 * Component + 1, UniformCpml, ActiveAxes>(second, z, y, x, launch);
    } else {
      curl = first - second;
    }
    if constexpr (RecordCurl) {
      const int linear = LogicalIndex(output, z, y, x);
      const int slot = capture.region.origin
          ? capture.region.Index(Component, z, y, x) : linear;
      if (slot >= 0) capture.curl[Component][slot] = curl;
      if (capture.old_e[Component])
        capture.old_e[Component][linear] =
            static_cast<const float*>(input.data)[linear];
      if (capture.last_step) return;
    }
    if constexpr (Tensor) {
      const auto* origin = static_cast<const int32_t*>(capture.origin.data);
      const int tz = z - origin[0], ty = y - origin[1], tx = x - origin[2];
      const auto& scratch = capture.curls[Component];
      if (BufferContains(scratch, tz, ty, tx)) Store3D<true>(scratch, tz, ty, tx, curl);
    }
    if (zero_on_wall) {
      // CPML memory still evolves where an absorbing face intersects a PEC face;
      // only the constrained field value is masked after the recurrence update.
      return Store3D<Compact>(output, z, y, x, 0.f);
    }
    const float old = Read3D<Compact>(input, z, y, x);
    Store3D<Compact>(output, z, y, x,
        MaterialUpdate<Phase, PackedLosslessMaterial, CoefficientLayout, Compact>(
            launch, Component, z, y, x, old, curl));
  }
};

template <int Phase, bool Packed, class Function>
void WithUpdate(const BeamzLaunch& launch, Function submit) {
  WithBoundary(launch, [&](auto metric, auto treatment) {
    WithFlag(launch.metallic_edges != 0, [&](auto metallic) {
      constexpr int cpml = decltype(treatment)::value;
      submit(YeeUpdate<Phase, cpml != 0, decltype(metric)::value, Packed,
                       decltype(metallic)::value, cpml == 2>{});
    });
  });
}

template <class Update, class Capture>
__global__ void UpdateFusedComponents(const __grid_constant__ StreamedYeePhase launch,
                                      const __grid_constant__ Capture capture) {
  Update::Apply(launch, blockIdx.z * blockDim.z + threadIdx.z,
                blockIdx.y * blockDim.y + threadIdx.y, blockIdx.x * blockDim.x + threadIdx.x, capture);
}

#include "tensor/tensor.cuh"

template <class Function>
__device__ __forceinline__ void ForComponents(Function apply) {
  apply(std::integral_constant<int, 0>{});
  apply(std::integral_constant<int, 1>{});
  apply(std::integral_constant<int, 2>{});
}

template <int Phase, int Metric, class Launch, class Read>
__device__ __forceinline__ float ScaledCurl(const Launch& launch, int component,
                                            int z, int y, int x, Read read) {
  auto difference = [&](yee::CurlTerm term) {
    const int axis = term.derivative_axis;
    const int coordinate = axis == 0 ? z : axis == 1 ? y : x;
    const float scale = yee::MetricScale<Metric>(launch.metrics, launch.inv_resolution, axis, coordinate);
    return yee::Difference<Phase>(term, read, scale);
  };
  return difference(yee::FirstCurlTerm(component)) - difference(yee::SecondCurlTerm(component));
}

template <int Phase, int Layout, int Metric, bool AcrossPlanes = false>
__global__ void UpdateUniformCpml(const __grid_constant__ StreamedYeePhase launch,
                                  int high_z, int high_y, int high_x) {
  const int cell_x = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = AcrossPlanes ? blockIdx.z * 4 + (blockIdx.y & 3) : blockIdx.y;
  const int cell_y = row * blockDim.y + threadIdx.y;
  const int cell_z = AcrossPlanes ? blockIdx.y / 4 : blockIdx.z;
  const int low = launch.uniform_cpml_thickness;
  if (cell_x >= low && cell_x < high_x && cell_y >= low && cell_y < high_y &&
      cell_z >= low && cell_z < high_z) {
    const FieldReader<> read{launch.inputs, cell_z, cell_y, cell_x};
    ForComponents([&](auto tag) {
      constexpr int component = decltype(tag)::value;
      const float curl = ScaledCurl<Phase, Metric>(launch, component, cell_z, cell_y, cell_x, read);
      const float old = Read3D(launch.inputs[component], cell_z, cell_y, cell_x);
      const float next = MaterialUpdate<Phase, Layout == 2, Layout>(
          launch, component, cell_z, cell_y, cell_x, old, curl);
      Store3D(launch.outputs[component], cell_z, cell_y, cell_x, next);
    });
  } else {
    YeeUpdate<Phase, true, Metric, Layout == 2, false, true, false, -1, Layout>::Apply(
        launch, cell_z, cell_y, cell_x);
  }
}

template <int Phase, bool Scalar, int Metric, bool SingleEntry = false, class Launch, class ReadField>
__device__ __forceinline__ float FullPecValue(const Launch& launch, int component,
                                              int z, int y, int x, ReadField read) {
  const auto& output = launch.outputs[component];
  if (yee::PecConstrained(output, Phase, component, 63, z, y, x)) return 0.f;
  const float curl = ScaledCurl<Phase, Metric>(launch, component, z, y, x, read);
  auto material = [&](int base) {
    const auto& value = launch.inputs[base + component];
    return Scalar ? *static_cast<const float*>(value.data) : Read3D(value, z, y, x);
  };
  const float old = Read3D(launch.inputs[component], z, y, x);
  if constexpr (SingleEntry) return yee::AdvanceYeeField<true>(Phase, old, 1.f, material(6), curl);
  const float decay = material(6), source = material(9);
  return yee::AdvanceYeeField(Phase, old, decay, source, curl);
}

template <int Phase, bool SingleEntry = false, int Metric = 0>
__global__ void UpdateFusedFullPecScalarComponents(FusedYeePhase launch, bool strips) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const bool across = Metric == 2 && strips;
  const int row = across ? blockIdx.z * kPecStripBlocks + blockIdx.y % kPecStripBlocks : blockIdx.y;
  const int y = row * blockDim.y + threadIdx.y;
  const int z = (across ? blockIdx.y / kPecStripBlocks : blockIdx.z) * blockDim.z + threadIdx.z;
  const FieldReader<> read{launch.inputs, z, y, x};
  ForComponents([&](auto tag) {
    constexpr int component = decltype(tag)::value;
    const auto& output = launch.outputs[component];
    if (z < int(output.dims[0]) && y < int(output.dims[1]) && x < int(output.dims[2]))
      Store3D(output, z, y, x, FullPecValue<Phase, true, Metric, SingleEntry>(launch, component, z, y, x, read));
  });
}

struct CpmlGeometry {
  PhaseGeometry field;
  int low, high_z, high_y, high_x;

  PhaseGeometry Interior(int margin = 0) const {
    return {high_z - low - margin, high_y - low - margin, high_x - low - margin};
  }
};

CpmlGeometry MakeCpmlGeometry(const BeamzLaunch& launch) {
  const int low = launch.uniform_cpml_thickness;
  auto high = [&](int axis) { return int(MagneticExtent(launch, axis)) - low; };
  return {Geometry(launch.outputs), low, high(0), high(1), high(2)};
}

template <int Phase, bool Packed = (Phase == 1), bool Layered = false, int Metric = 0>
void LaunchUniformCpml(cudaStream_t stream, const BeamzLaunch& launch) {
  constexpr int layout = Phase == 0 ? -1 : (Packed ? 2 : (Layered ? -2 : 0));
  const auto geometry = MakeCpmlGeometry(launch);
  auto volume = [](PhaseGeometry shape) { return int64_t(shape.max_z) * shape.max_y * shape.max_x; };
  if (2 * volume(geometry.Interior()) > volume(geometry.field)) {
    const dim3 threads(kTileX, kTileY, 1);
    const auto blocks = geometry.field.Blocks(kTileX, kTileY, 1);
    // Visit a narrow strip through Z while the neighboring fields and
    // repeated material planes are still resident in L2.
    if constexpr (Layered || Phase == 0) {
      if (blocks.z <= 129 && blocks.x >= 8 && blocks.y >= 64) {
        const dim3 grid(blocks.x, blocks.z * 4, (blocks.y + 3) / 4);
        UpdateUniformCpml<Phase, layout, Metric, true><<<grid, threads, 0, stream>>>(
            StreamedYeePhase(launch), geometry.high_z, geometry.high_y, geometry.high_x);
        return;
      }
    }
    UpdateUniformCpml<Phase, layout, Metric><<<blocks, threads, 0, stream>>>(
        StreamedYeePhase(launch), geometry.high_z, geometry.high_y, geometry.high_x);
  } else {
    using Update = YeeUpdate<Phase, true, Metric, Packed, false, true, false, -1, layout>;
    const int depth = geometry.field.max_y > 65535 * (kTileY / kTileZ) ? 1 : kTileZ;
    const dim3 threads(kTileX, kTileY / depth, depth);
    const auto blocks = geometry.field.Blocks(threads.x, threads.y, threads.z);
    UpdateFusedComponents<Update><<<blocks, threads, 0, stream>>>(StreamedYeePhase(launch), nullptr);
  }
}

struct ShellPoint {
  int z, y, x;
};

template <int TileX, int TileY>
__device__ __forceinline__ ShellPoint DecodeShell(
    int block, int z_blocks, int y_blocks, int lane_x, int lane_y, int max_x, int max_y,
    int low, int high_z, int high_y, int high_x) {
  const bool z_face = block < z_blocks, x_face = block >= z_blocks + y_blocks;
  const int width = x_face ? low + max_x - high_x : max_x;
  const int height = z_face ? max_y : x_face ? high_y - low : low + max_y - high_y;
  block -= z_face ? 0 : x_face ? z_blocks + y_blocks : z_blocks;
  const int columns = (width + TileX - 1) / TileX, rows = (height + TileY - 1) / TileY;
  const int plane = block / (columns * rows);
  block -= plane * columns * rows;
  const int row = block / columns;
  const int local_x = (block - row * columns) * TileX + lane_x;
  const int local_y = row * TileY + lane_y;
  if constexpr (TileX > 1 || TileY > 1) {
    if (local_x >= width || local_y >= height) return {-1, -1, -1};
  }
  auto face = [&](int local, int high) { return local < low ? local : high + local - low; };
  return {z_face ? face(plane, high_z) : low + plane,
          z_face ? local_y : x_face ? low + local_y : face(local_y, high_y),
          x_face ? face(local_x, high_x) : local_x};
}

template <int Phase, bool Packed, bool Metallic, int TileX, int TileY,
          int CoreTileX, int CoreTileY, bool WarpTile = false>
__global__ void UpdateCombinedCpmlQueue(
    StreamedYeePhase launch, int max_z, int max_y, int max_x, int high_z,
    int high_y, int high_x, int z_blocks, int y_blocks,
    int shell_blocks, int core_x_blocks, int core_y_blocks) {
  const int low = launch.uniform_cpml_thickness;
  int block = blockIdx.x;
  if (block < shell_blocks) {
    constexpr int tx = WarpTile ? 32 : TileX, ty = WarpTile ? 1 : TileY;
    const auto point = DecodeShell<tx, ty>(block, z_blocks, y_blocks,
        WarpTile ? threadIdx.x & 31 : threadIdx.x, WarpTile ? 0 : threadIdx.y,
        max_x, max_y, low, high_z, high_y, high_x);
    if (point.z >= 0)
      YeeUpdate<Phase, true, 0, Packed, Metallic, true>::Apply(launch, point.z, point.y, point.x);
    return;
  }
  constexpr int tx = WarpTile ? 32 : CoreTileX, ty = WarpTile ? 1 : CoreTileY;
  block -= shell_blocks;
  const int plane = block / (core_x_blocks * core_y_blocks);
  block -= plane * core_x_blocks * core_y_blocks;
  const int row = block / core_x_blocks;
  const int lane = WarpTile ? threadIdx.x & 31 : threadIdx.y * blockDim.x + threadIdx.x;
  const int z = low + plane;
  const int y = low + row * ty + lane / tx;
  const int x = low + (block - row * core_x_blocks) * tx + lane % tx;
  if (z >= high_z || y >= high_y || x >= high_x) return;
  YeeUpdate<Phase, false, 0, Packed, Metallic>::Apply(launch, z, y, x);
}

// Fuse a complete leapfrog timestep without a device-wide barrier.  Each block
// redundantly computes the one-cell low halo of H in shared memory, then uses it
// to update its disjoint E/H core into a frozen out-of-place destination.
template <bool ScalarCoefficients, int MetricKind>
__global__ void FusedFullStepPec(FusedYeePhase h_launch,
                                 FusedYeePhase e_launch) {
  extern __shared__ float h_fields[];
  const int thread = threadIdx.y * blockDim.x + threadIdx.x;
  const int threads = blockDim.x * blockDim.y;
  const int origin_x = blockIdx.x * PecTile::X - 1;
  const int origin_y = blockIdx.y * PecTile::Y - 1;
  const int origin_z = blockIdx.z * PecTile::Z - 1;
  for (int index = thread; index < PecTile::Volume; index += threads) {
    const int x = origin_x + index % PecTile::SharedX;
    const int y = origin_y + (index / PecTile::SharedX) % PecTile::SharedY;
    const int z = origin_z + index / PecTile::Plane;
    const FieldReader<> read{h_launch.inputs, z, y, x};
    ForComponents([&](auto tag) {
      constexpr int component = decltype(tag)::value;
      h_fields[component * PecTile::Volume + index] =
          BufferContains(h_launch.outputs[component], z, y, x)
          ? FullPecValue<0, ScalarCoefficients, MetricKind>(h_launch, component, z, y, x, read)
          : 0.f;
    });
  }
  __syncthreads();

  const int local_x = threadIdx.x + 1;
  const int local_y = threadIdx.y + 1;
  const int x = origin_x + local_x;
  const int y = origin_y + local_y;
  for (int core_z = 0; core_z < PecTile::Z; ++core_z) {
    const int local_z = core_z + 1;
    const int z = origin_z + local_z;
    auto read = [&](int source, int dz, int dy, int dx) {
      return h_fields[source * PecTile::Volume + PecTile::Offset(local_z + dz, local_y + dy, local_x + dx)];
    };
    ForComponents([&](auto tag) {
      constexpr int component = decltype(tag)::value;
      const auto& magnetic = h_launch.outputs[component];
      const auto& electric = e_launch.outputs[component];
      if (BufferContains(magnetic, z, y, x))
        Store3D(magnetic, z, y, x, read(component, 0, 0, 0));
      if (BufferContains(electric, z, y, x))
        Store3D(electric, z, y, x,
            FullPecValue<1, ScalarCoefficients, MetricKind>(e_launch, component, z, y, x, read));
    });
  }
}

// The shell has already advanced H and injected its H sources. Interior H
// values (including tile halos) are recomputed from the frozen input bank so
// adjacent blocks never read another block's in-flight interior writes.
struct FusedHSources {
  BeamzSourceGroupLaunch groups[3];
  int step;
};

__device__ __forceinline__ float AddFusedSource(float value, const FusedHSources& sources,
                                                int component, int z, int y, int x,
                                                int step_offset = 0) {
  const auto& group = sources.groups[component];
  const auto *starts = static_cast<const int32_t *>(group.starts.data);
  for (int source = 0; source < group.coefficients.dims[0]; ++source) {
    const int sz = z - starts[3 * source];
    const int sy = y - starts[3 * source + 1];
    const int sx = x - starts[3 * source + 2];
    if (sz < 0 || sy < 0 || sx < 0 || sz >= group.coefficients.dims[1] ||
        sy >= group.coefficients.dims[2] || sx >= group.coefficients.dims[3])
      continue;
    const float contribution = SourceProduct(group, source, sz, sy, sx, sources.step + step_offset);
    // Match the separately rounded multiply then source addition.
    value = __fadd_rn(value, contribution);
  }
  return value;
}

__device__ __forceinline__ float CoreHValue(const FusedYeePhase& launch,
    const FusedHSources& sources, int component, int z, int y, int x,
    int low, int hz, int hy, int hx) {
  const auto& output = launch.outputs[component];
  if (!BufferContains(output, z, y, x)) return 0.f;
  if (z < low || y < low || x < low || z >= hz || y >= hy || x >= hx)
    return Read3D(output, z, y, x);
  const FieldReader<> read{launch.inputs, z, y, x};
  const float curl = yee::InteriorCurl<0>(component, read, launch.inv_resolution);
  const float old = Read3D(launch.inputs[component], z, y, x);
  const float value = MaterialUpdate<0, false>(launch, component, z, y, x, old, curl);
  return AddFusedSource(value, sources, component, z, y, x);
}

template <bool Packed, typename Tile, bool Band = false>
__global__ __launch_bounds__(Tile::X* Tile::Y, 6) void FusedCpmlCore(
    FusedYeePhase h, FusedYeePhase e, FusedHSources sources, int low, int hz,
    int hy, int hx) {
  extern __shared__ float h_fields[];
  const int thread = threadIdx.y * blockDim.x + threadIdx.x;
  const int threads = blockDim.x * blockDim.y;
  const int ox = low + blockIdx.x * Tile::X;
  const int oy = low + blockIdx.y * Tile::Y;
  const int oz = low + blockIdx.z * Tile::Z;
  if constexpr (Band) {
    if (ox >= low + 2 && oy >= low + 2 && oz >= low + 2 &&
        ox + Tile::X <= hx - 2 && oy + Tile::Y <= hy - 2 &&
        oz + Tile::Z <= hz - 2)
      return;
  }
  auto stage = [&](int z, int slot) {
    for (int index = thread; index < Tile::Plane; index += threads) {
      const int x = ox + index % Tile::SharedX - 1;
      const int y = oy + index / Tile::SharedX - 1;
      const int dest = slot * Tile::Plane + index;
      ForComponents([&](auto tag) {
        constexpr int component = decltype(tag)::value;
        h_fields[component * Tile::Volume + dest] =
            CoreHValue(h, sources, component, z, y, x, low, hz, hy, hx);
      });
    }
  };
  // Only two H planes are live: the current plane and its backward z halo.
  stage(oz - 1, 1);
  const int lx = threadIdx.x + 1, ly = threadIdx.y + 1;
  const int x = ox + threadIdx.x, y = oy + threadIdx.y;
  for (int dz = 0; dz < Tile::Z && oz + dz < hz; ++dz) {
    const int z = oz + dz, lz = dz & 1;
    stage(z, lz);
    __syncthreads();
    if (y < hy && x < hx &&
        (!Band || x < low + 2 || y < low + 2 || z < low + 2 || x >= hx - 2 ||
         y >= hy - 2 || z >= hz - 2)) {
      auto read = [&](int source, int dz, int dy, int dx) {
        return h_fields[source * Tile::Volume + Tile::Offset(dz ? lz ^ 1 : lz, ly + dy, lx + dx)];
      };
      ForComponents([&](auto tag) {
        constexpr int component = decltype(tag)::value;
        Store3D(h.outputs[component], z, y, x, read(component, 0, 0, 0));
        const float curl = yee::InteriorCurl<1>(component, read, e.inv_resolution);
        const float old = Read3D(e.inputs[component], z, y, x);
        Store3D(e.outputs[component], z, y, x,
                MaterialUpdate<1, Packed>(e, component, z, y, x, old, curl));
      });
    }
    __syncthreads();
  }
}

// These implementation fragments depend on the preceding stage definitions.
// clang-format off
#include "temporal_pair.cuh"
#include "temporal_cpml.cuh"
#include "mstep.cuh"
// clang-format on

}  // namespace

cudaError_t BeamzValidatePhase(const BeamzLaunch& launch) {
  return ValidatePhase(launch);
}

int BeamzLaunchStreamed(void* raw_stream, const BeamzLaunch& launch) {
  if (cudaError_t error = BeamzValidatePhase(launch); error != cudaSuccess) {
    return static_cast<int>(error);
  }
  auto stream = reinterpret_cast<cudaStream_t>(raw_stream);
  const int tile_z = launch.nterms || launch.metric_kind ? kPressureTileZ : kTileZ;
  const dim3 threads(kTileX, kTileY, tile_z);
  const dim3 blocks = Geometry(launch.outputs).Blocks(kTileX, kTileY, tile_z);
  // Cover 32 rows per Z plane on broad rectilinear PEC grids.
  const bool strips = launch.metric_kind == 2 && blocks.x * blocks.y >= 1024 &&
                      blocks.z <= 65535 / kPecStripBlocks;
  const dim3 pec_blocks = strips ? dim3(blocks.x, blocks.z * kPecStripBlocks,
                                        (blocks.y - 1) / kPecStripBlocks + 1) : blocks;
  if (launch.tensor) {
    WithIndex(launch.metric_kind, [&](auto metric) {
      EnqueueTensorElectric<decltype(metric)::value>(stream, launch, blocks, threads);
    });
  } else if (!launch.nterms && launch.metallic_edges == 63 &&
             ScalarMaterial(launch)) {
    WithFlag(launch.phase != 0, [&](auto electric) {
      WithIndex(launch.metric_kind, [&](auto metric) {
        UpdateFusedFullPecScalarComponents<decltype(electric)::value, false, decltype(metric)::value>
            <<<pec_blocks, threads, 0, stream>>>(FusedYeePhase(launch), strips);
      });
    });
  } else {
    auto submit = [&](auto update) {
      UpdateFusedComponents<decltype(update)><<<blocks, threads, 0, stream>>>(
          StreamedYeePhase(launch), nullptr);
    };
    const bool uniform = launch.uniform_cpml_thickness && !launch.metric_kind && !launch.metallic_edges;
    const bool graded = launch.metric_kind == 2 && launch.uniform_cpml_thickness == 12 && !launch.metallic_edges;
    if (launch.phase == 0) {
      if (graded && ScalarMaterial(launch)) LaunchUniformCpml<0, false, false, 2>(stream, launch);
      else if (uniform && ScalarMaterial(launch)) LaunchUniformCpml<0>(stream, launch);
      else WithUpdate<0, false>(launch, submit);
    } else if (BeamzHasPackedTables(launch)) {
      const bool block = launch.inputs[9].rank == 2 && launch.inputs[10].rank == 2 &&
                         launch.inputs[11].rank == 2;
      if (uniform && block) LaunchUniformCpml<1>(stream, launch);
      else if (block && !launch.nterms && launch.metallic_edges == 63 &&
               launch.inputs[6].dims[0] == 1 && launch.inputs[7].dims[0] == 1 && launch.inputs[8].dims[0] == 1) {
        WithIndex(launch.metric_kind, [&](auto metric) {
          UpdateFusedFullPecScalarComponents<1, true, decltype(metric)::value>
              <<<pec_blocks, threads, 0, stream>>>(FusedYeePhase(launch), strips);
        });
      } else WithUpdate<1, true>(launch, submit);
    } else if (graded &&
               std::any_of(launch.inputs + 6, launch.inputs + 12, [](const auto& b) { return b.compact_slots; })) {
      LaunchUniformCpml<1, false, true, 2>(stream, launch);
    } else if (uniform) {
      bool layered = false;
      for (int k = 6; k < 12; ++k) layered |= launch.inputs[k].compact_slots != nullptr;
      if (layered) LaunchUniformCpml<1, false, true>(stream, launch);
      else LaunchUniformCpml<1, false>(stream, launch);
    } else WithUpdate<1, false>(launch, submit);
  }
  return static_cast<int>(cudaPeekAtLastError());
}

// Pack short, partially occupied rows across a plane during regional recording.
// Both phases keep the ordinary Yee update and its exact CPML and tape indexing.
template <int Phase, class Capture>
__global__ void RecordPlane(const __grid_constant__ StreamedYeePhase launch,
                            const __grid_constant__ Capture tape, MstepDivisor nx, unsigned plane) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= plane) return;
  const unsigned y = MstepQuotient(i, nx);
  using Update = YeeUpdate<Phase, true, 0, false, false, true, false, -1, Phase == 0 ? -1 : 0>;
  Update::Apply(launch, blockIdx.z, y, i - y * nx.divisor, tape);
}

template <int Phase, class Capture>
bool PackRecordPlane(cudaStream_t stream, const BeamzLaunch& launch, Capture tape) {
  if (!launch.uniform_cpml_thickness || launch.metallic_edges || launch.metric_kind) return false;
  const auto shape = Geometry(launch.outputs);
  const int width = shape.max_x;
  if (width > 128 || width > 28 * ((width + 31) / 32)) return false;
  const int64_t plane = int64_t(shape.max_y) * width;
  if (plane > INT32_MAX) return false;
  const dim3 blocks((plane + 127) / 128, 1, shape.max_z);
  RecordPlane<Phase><<<blocks, 128, 0, stream>>>(StreamedYeePhase(launch), tape,
                                                MakeMstepDivisor(width), plane);
  return true;
}

cudaError_t BeamzEnqueueElectricCurl(cudaStream_t stream, const BeamzLaunch& launch,
                                     const BeamzBuffer* curls, const BeamzBuffer* old_e,
                                     bool last_step, const BeamzCurlRegion& region) {
  const dim3 threads(kTileX, kTileY, 1);
  const dim3 blocks = Geometry(launch.outputs).Blocks(kTileX, kTileY, 1);
  auto pointer = [](const BeamzBuffer* fields, int component) {
    return fields ? static_cast<float*>(fields[component].data) : nullptr;
  };
  const CurlTape tape{{pointer(curls, 0), pointer(curls, 1), pointer(curls, 2)},
                      {pointer(old_e, 0), pointer(old_e, 1), pointer(old_e, 2)}, last_step, region};
  if (region.origin && PackRecordPlane<1>(stream, launch, tape)) return cudaPeekAtLastError();
  WithUpdate<1, false>(launch, [&](auto update) {
    UpdateFusedComponents<decltype(update)><<<blocks, threads, 0, stream>>>(
        StreamedYeePhase(launch), tape);
  });
  return cudaPeekAtLastError();
}

cudaError_t BeamzEnqueuePhase(void* raw_stream, const BeamzLaunch& launch) {
  return static_cast<cudaError_t>(BeamzLaunchStreamed(raw_stream, launch));
}

template <int Phase, bool Packed, int TileX, int TileY,
          int CoreX = 64, int CoreY = TileX * TileY / CoreX>
void LaunchCpmlQueueTile(cudaStream_t stream, const BeamzLaunch& launch,
                         const CpmlGeometry& geometry, bool shell_only) {
  static_assert(TileX * TileY == CoreX * CoreY);
  const auto& field = geometry.field;
  const auto inner = geometry.Interior();
  auto blocks = [](int width, int height, int depth) {
    return ((width + TileX - 1) / TileX) * ((height + TileY - 1) / TileY) * depth;
  };
  const int z_blocks = blocks(field.max_x, field.max_y, field.max_z - inner.max_z);
  const int y_blocks = blocks(field.max_x, field.max_y - inner.max_y, inner.max_z);
  const int x_blocks = blocks(field.max_x - inner.max_x, inner.max_y, inner.max_z);
  const int shell = z_blocks + y_blocks + x_blocks;
  const dim3 core = inner.Blocks(CoreX, CoreY, 1);
  const int count = shell + (shell_only ? 0 : core.x * core.y * core.z);
  WithFlag(launch.metallic_edges != 0, [&](auto metallic) {
    UpdateCombinedCpmlQueue<Phase, Packed, decltype(metallic)::value, TileX, TileY, CoreX, CoreY>
        <<<count, dim3(TileX, TileY), 0, stream>>>(
            StreamedYeePhase(launch), field.max_z, field.max_y, field.max_x, geometry.high_z, geometry.high_y,
            geometry.high_x, z_blocks, y_blocks, shell, core.x, core.y);
  });
}

template <int Phase, bool Packed>
void LaunchCombinedCpmlQueueForPhase(cudaStream_t stream, const BeamzLaunch& launch,
                                    const CpmlGeometry& geometry, bool shell_only) {
  if (launch.cuda_flags & beamz::cuda::abi::kBeamzShell32x8)
    LaunchCpmlQueueTile<Phase, Packed, 32, 8>(stream, launch, geometry, shell_only);
  else if (launch.cuda_flags & beamz::cuda::abi::kBeamzShell32x4)
    LaunchCpmlQueueTile<Phase, Packed, 32, 4>(stream, launch, geometry, shell_only);
  else
    LaunchCpmlQueueTile<Phase, Packed, 64, 4>(
        stream, launch, geometry, shell_only);
}

cudaError_t LaunchCombinedCpmlQueuePhase(cudaStream_t stream,
                                         const BeamzLaunch &launch,
                                         bool shell_only = false) {
  const CpmlGeometry geometry = MakeCpmlGeometry(launch);
  if (launch.phase == 0) {
    LaunchCombinedCpmlQueueForPhase<0, false>(stream, launch, geometry, shell_only);
  } else if (BeamzHasPackedTables(launch)) {
    LaunchCombinedCpmlQueueForPhase<1, true>(stream, launch, geometry, shell_only);
  } else {
    LaunchCombinedCpmlQueueForPhase<1, false>(stream, launch, geometry, shell_only);
  }
  return cudaPeekAtLastError();
}

cudaError_t BeamzEnqueueCpmlPhase(cudaStream_t stream, const BeamzLaunch& launch, bool recording) {
  // Combined CPML scheduling validates scalar magnetic coefficients.
  if (recording && launch.phase == 0 && PackRecordPlane<0>(stream, launch, nullptr))
    return cudaPeekAtLastError();
  return LaunchCombinedCpmlQueuePhase(stream, launch);
}

cudaError_t BeamzEnqueueFusedFullStep(cudaStream_t stream,
                                      const BeamzLaunch& h_launch,
                                      const BeamzLaunch& e_launch) {
  const auto geometry = Geometry(h_launch.outputs, 3, Geometry(e_launch.outputs));
  const dim3 threads(PecTile::X, PecTile::Y);
  const dim3 blocks = geometry.Blocks(PecTile::X, PecTile::Y, PecTile::Z);
  WithIndex(h_launch.metric_kind, [&](auto metric) {
    WithFlag(ScalarMaterial(h_launch) && ScalarMaterial(e_launch), [&](auto scalar) {
      FusedFullStepPec<decltype(scalar)::value, decltype(metric)::value>
          <<<blocks, threads, PecTile::SharedBytes, stream>>>(
              FusedYeePhase(h_launch), FusedYeePhase(e_launch));
    });
  });
  return cudaPeekAtLastError();
}

cudaError_t BeamzEnqueueCpmlShell(cudaStream_t stream,
                                  const BeamzLaunch &launch) {
  return LaunchCombinedCpmlQueuePhase(stream, launch, true);
}

FusedHSources MakeSources(const BeamzSourceGroupLaunch* groups, int offset, int step) {
  FusedHSources sources{};
  sources.step = step;
  if (groups) std::copy_n(groups + offset, 3, sources.groups);
  return sources;
}

PairFieldOutputs MakePairOutputs(const BeamzBuffer* fields) {
  PairFieldOutputs outputs{};
  std::copy_n(fields, 6, outputs.fields);
  return outputs;
}

cudaError_t BeamzEnqueueCpmlCore(cudaStream_t stream, const BeamzLaunch& h,
                                 const BeamzLaunch& e,
                                 const BeamzSourceGroupLaunch* groups, int step,
                                 int tile, bool band) {
  const auto geometry = MakeCpmlGeometry(h);
  auto enqueue = [&](auto shape) {
    using Tile = decltype(shape);
    const dim3 blocks = geometry.Interior().Blocks(Tile::X, Tile::Y, Tile::Z);
    WithFlag(BeamzHasPackedTables(e), [&](auto packed) {
      WithFlag(band, [&](auto coupling) {
        FusedCpmlCore<decltype(packed)::value, Tile, decltype(coupling)::value>
            <<<blocks, dim3(Tile::X, Tile::Y), Tile::SharedBytes, stream>>>(
                FusedYeePhase(h), FusedYeePhase(e), MakeSources(groups, 3, step),
                geometry.low, geometry.high_z, geometry.high_y, geometry.high_x);
      });
    });
    return cudaPeekAtLastError();
  };
  switch (tile) {
    case 0: return enqueue(CpmlTile<32, 8, 8>{});
    case 1: return enqueue(CpmlTile<64, 4, 8>{});
    case 2: return enqueue(CpmlTile<32, 4, 8>{});
    default: return cudaErrorInvalidValue;
  }
}

cudaError_t BeamzEnqueueCpmlPairCore(cudaStream_t stream, const BeamzLaunch& h,
                                     const BeamzLaunch& e, const BeamzBuffer* final_fields,
                                     const BeamzSourceGroupLaunch* groups, int step,
                                     BeamzBuffer publication, int tile) {
  const auto geometry = MakeCpmlGeometry(h);
  auto enqueue = [&](auto shape) {
    using Tile = decltype(shape);
    const dim3 blocks = geometry.Interior(4).Blocks(Tile::X, Tile::Y, Tile::Z);
    WithFlag(BeamzHasPackedTables(e), [&](auto packed) {
      constexpr size_t bytes = PairStage<Tile::X, Tile::Y, 3>::offset * sizeof(float);
      TemporalPairCore<decltype(packed)::value, Tile::X, Tile::Y, Tile::Z>
          <<<blocks, 256, bytes, stream>>>(
              FusedYeePhase(h), FusedYeePhase(e), MakePairOutputs(final_fields),
              MakeSources(groups, 3, step), MakeSources(groups, 6, step), publication,
              geometry.low, geometry.high_z, geometry.high_y, geometry.high_x);
    });
    return cudaPeekAtLastError();
  };
  switch (tile) {
    case 0: return enqueue(CpmlTile<16, 8, 16>{});
    case 1: return enqueue(CpmlTile<32, 4, 16>{});
    case 2: return enqueue(CpmlTile<32, 8, 16>{});
    default: return cudaErrorInvalidValue;
  }
}

cudaError_t BeamzEnqueueCpmlPairBand(cudaStream_t stream, const BeamzLaunch& h,
                                     const BeamzLaunch& e,
                                     const BeamzSourceGroupLaunch* groups, int step) {
  const auto geometry = MakeCpmlGeometry(h);
  const auto inner = geometry.Interior();
  const int nx = inner.max_x, ny = inner.max_y, nz = inner.max_z;
  const int count = nx * ny * nz - (nx - 4) * (ny - 4) * (nz - 4);
  WithFlag(BeamzHasPackedTables(e), [&](auto packed) {
    TemporalPairBand<decltype(packed)::value><<<(count + 255) / 256, 256, 0, stream>>>(
        FusedYeePhase(h), FusedYeePhase(e), MakeSources(groups, 3, step),
        geometry.low, geometry.high_z, geometry.high_y, geometry.high_x);
  });
  return cudaPeekAtLastError();
}

template <bool Packed, int Layout, int Mask, int Steps>
cudaError_t LaunchTemporalCpmlMask(cudaStream_t stream,
    const PairCpmlPhase &h, const PairCpmlPhase &e, const PairFieldOutputs &final,
    const FusedHSources &hs, const FusedHSources &es, BeamzBuffer publication,
    PairCpmlGrid grid) {
  constexpr bool face = Layout == 2 && (Mask == 1 || Mask == 2 || Mask == 4);
  constexpr int width = Steps == 1 ? ((Mask & 4) ? 15 : 31)
      : !face ? 16 : Mask == 4 ? 15 : Mask == 2 ? 16 : 32;
  constexpr int height = Steps == 1 ? ((Mask & 4) ? 15 : 7)
      : !face ? 8 : Mask == 4 ? 16 : Mask == 2 ? 15 : 4;
  constexpr int depth = Steps == 1 || !Mask || !Layout || face ? 16 : 4;
  int counts[3];
  const int sizes[3] = {depth, height, width};
  for (int axis = 0; axis < 3; ++axis) {
    auto tiles = [&](int span) { return (span + sizes[axis] - 1) / sizes[axis]; };
    counts[axis] = Mask & (1 << axis)
        ? tiles(grid.high[axis]) + tiles(grid.extent[axis] - grid.boundary[axis])
        : tiles(grid.boundary[axis] - grid.high[axis]);
    if (!counts[axis]) return cudaSuccess;
  }
  constexpr size_t words = Steps == 1 ? PairStage<width - 2, height - 2, 1>::offset
      : PairPsiStage<width, height, 1, Mask>::offset + 2 * PairPsiTerms(Mask) * (width + 2) * (height + 2);
  constexpr int threads = Steps == 2 && face && Mask != 1 ? 384 : 256;
  TemporalCpmlPair<Packed, width, height, depth, Mask, Steps>
      <<<dim3(counts[2], counts[1], counts[0]), threads, words * sizeof(float), stream>>>(
          h, e, final, hs, es, publication, grid);
  return cudaPeekAtLastError();
}

template <int Steps, int... Masks, class Layout, class Packed, class... Args>
cudaError_t SubmitMasks(Layout, Packed, const Args&... args) {
  cudaError_t status = cudaSuccess;
  (void)(((status = LaunchTemporalCpmlMask<Packed::value, Layout::value, Masks, Steps>(
      args...)) == cudaSuccess) && ...);
  return status;
}

template <int Steps>
cudaError_t LaunchTemporalCpmlMasks(cudaStream_t stream, const BeamzLaunch& h,
    const BeamzLaunch& e, const BeamzBuffer* final_fields, const BeamzSourceGroupLaunch* groups,
    int step, BeamzBuffer publication, int tile) {
  if (tile < 0 || tile > 2) return cudaErrorInvalidValue;
  const auto final = MakePairOutputs(final_fields);
  const auto hs = MakeSources(groups, 3, step), es = MakeSources(groups, 6, step);
  const auto hp = MakePairCpmlPhase(h), ep = MakePairCpmlPhase(e);
  const auto extent = Geometry(final_fields, 6);
  PairCpmlGrid grid{};
  grid.extent[0] = extent.max_z;
  grid.extent[1] = extent.max_y;
  grid.extent[2] = extent.max_x;
  for (int axis = 0; axis < 3; ++axis) {
    grid.field_high[axis] = MagneticExtent(h, axis);
    grid.high[axis] = h.uniform_cpml_thickness + Steps;
    grid.boundary[axis] = grid.field_high[axis] - grid.high[axis];
  }
  return WithIndex(tile, [&](auto shape) {
    return WithFlag(BeamzHasPackedTables(e), [&](auto packed) {
      return SubmitMasks<Steps, 0, 1, 2, 4, 3, 5, 6, 7>(
          shape, packed, stream, hp, ep, final, hs, es, publication, grid);
    });
  });
}

cudaError_t BeamzEnqueueTemporalCpml(cudaStream_t stream, const BeamzLaunch& h,
    const BeamzLaunch& e, const BeamzBuffer* final_fields,
    const BeamzSourceGroupLaunch* groups, int step, BeamzBuffer publication, int tile) {
  return LaunchTemporalCpmlMasks<2>(stream, h, e, final_fields, groups, step, publication, tile);
}

cudaError_t BeamzEnqueueSpatialCpml(cudaStream_t stream, const BeamzLaunch& h,
    const BeamzLaunch& e, const BeamzSourceGroupLaunch* groups, int step) {
  BeamzBuffer final[6];
  std::copy_n(h.outputs, 3, final);
  std::copy_n(e.outputs, 3, final + 3);
  return LaunchTemporalCpmlMasks<1>(stream, h, e, final, groups, step, {}, 2);
}

template <int X, int Y, bool Publish>
cudaError_t EnqueueMstepTile(cudaStream_t stream, const BeamzLaunch& h, const BeamzLaunch& e,
    const BeamzBuffer* final_fields, const BeamzBuffer& masks, const BeamzBuffer& bounds,
    int segment, const BeamzBuffer* publication_fields, const BeamzBuffer* publication_slots) {
  const dim3 blocks(masks.dims[1] * (32 / X), masks.dims[0] * (16 / Y),
                    segment ? (h.inputs[0].dims[0] + segment - 1) / segment : 1);
  const bool packed = e.inputs[9].element_type == kBeamzS32, scalar = ScalarMaterial(h);
  if (!packed || !scalar) {
    if constexpr (Publish) return cudaErrorNotSupported;
    auto submit = [&](auto electric, auto magnetic) {
      using Tile = MstepTile<X, Y>;
      constexpr bool Packed = decltype(electric)::value, ScalarH = decltype(magnetic)::value;
      // Map one thread to each lane in the shared input-plane window.
      const auto status = cudaFuncSetAttribute(MstepColumnCore<Packed, ScalarH, X, Y>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, Tile::shared);
      if (status != cudaSuccess) return status;
      MstepColumnCore<Packed, ScalarH, X, Y><<<blocks, Tile::threads, Tile::shared, stream>>>(
          FusedYeePhase(h), FusedYeePhase(e), MakePairOutputs(final_fields), masks, bounds, segment);
      return cudaGetLastError();
    };
    if (packed) return submit(std::true_type{}, std::false_type{});
    return WithFlag(scalar, [&](auto magnetic) { return submit(std::false_type{}, magnetic); });
  }
  MstepPackedCoreView view{};
  view.min_y = view.min_x = std::numeric_limits<int>::max();
  view.inv = h.inv_resolution;
#if BEAMZ_CUDA_MSTEP_INPLACE_EDGES
  if constexpr (Publish)
    view.publication = MakeMstepPublicationView(publication_fields, *publication_slots,
                                             masks, bounds);
#endif
  for (int c = 0; c < 6; ++c) {
    const auto &in = h.inputs[c];
    const auto &out = final_fields[c];
    view.input[c] = {static_cast<float *>(in.data), in.row_stride, in.plane_stride};
    view.output[c] = {static_cast<float *>(out.data), out.row_stride, out.plane_stride};
    view.min_y = std::min(view.min_y, static_cast<int>(in.dims[1]));
    view.min_x = std::min(view.min_x, static_cast<int>(in.dims[2]));
  }
  for (int c = 0; c < 3; ++c) {
    view.codes[c] = static_cast<const uint32_t *>(e.inputs[9 + c].data);
    view.tables[c] = static_cast<const float *>(e.inputs[6 + c].data);
    view.table_sizes[c] = static_cast<int>(e.inputs[6 + c].dims[0]);
    view.code_ranks[c] = e.inputs[9 + c].rank;
    view.h_decay[c] = static_cast<const float *>(h.inputs[6 + c].data);
    view.h_source[c] = static_cast<const float *>(h.inputs[9 + c].data);
  }
  auto submit = [&](auto rank) {
    constexpr int Layout = decltype(rank)::value;
    const auto* indices = static_cast<const int*>(masks.data);
    const auto* limits = static_cast<const int*>(bounds.data);
#if BEAMZ_CUDA_MSTEP_REGISTER_CORE
    if constexpr (Publish) return cudaErrorNotSupported;
    using Tile = MstepRegisterTile<X, Y>;
    const auto status = cudaFuncSetAttribute(MstepRegisterColumnCore<X, Y, Layout>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, Tile::shared_bytes);
    if (status != cudaSuccess) return status;
    MstepRegisterColumnCore<X, Y, Layout><<<blocks, Tile::threads, Tile::shared_bytes, stream>>>(
        view, indices, limits, masks.dims[1], segment);
#else
    using Tile = MstepTile<X, Y>;
    const auto status = cudaFuncSetAttribute(MstepPackedColumnCore<X, Y, Layout, Publish>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, Tile::packed_shared);
    if (status != cudaSuccess) return status;
    MstepPackedColumnCore<X, Y, Layout, Publish><<<blocks, Tile::threads, Tile::packed_shared, stream>>>(
        view, indices, limits, masks.dims[1], segment);
#endif
    return cudaGetLastError();
  };
#if BEAMZ_CUDA_MSTEP_LAYOUT_SPECIALIZE
  // Prove a homogeneous representation once on the host, avoiding a rank
  // branch at every E1/E2 material sample. Mixed component layouts remain
  // supported by one dynamic fallback rather than eight kernel patterns.
  const int layout = view.code_ranks[0] == view.code_ranks[1] && view.code_ranks[0] == view.code_ranks[2]
      ? view.code_ranks[0] : 0;
  return WithIndex(layout == 1 || layout == 2 ? layout : 0, submit);
#else
  return submit(std::integral_constant<int, 0>{});
#endif
}

template <bool Publish>
cudaError_t EnqueueMstepCoreImpl(cudaStream_t stream, const BeamzLaunch &h,
    const BeamzLaunch &e, const BeamzBuffer *final_fields,
    const BeamzBuffer &masks, const BeamzBuffer &bounds,
    const BeamzBuffer *publication_fields, const BeamzBuffer *publication_slots) {
  const int segment = (h.cuda_flags & beamz::cuda::abi::kBeamzMstepSegment32) ? 32 :
      (h.cuda_flags & beamz::cuda::abi::kBeamzMstepSegment64) ? 64 :
      (h.cuda_flags & beamz::cuda::abi::kBeamzMstepSegment128) ? 128 :
      (h.cuda_flags & beamz::cuda::abi::kBeamzMstepSegment256) ? 256 : 0;
  auto enqueue = [&](auto shape) {
    using Tile = decltype(shape);
    return EnqueueMstepTile<Tile::X, Tile::Y, Publish>(stream, h, e, final_fields,
        masks, bounds, segment, publication_fields, publication_slots);
  };
  if (h.cuda_flags & beamz::cuda::abi::kBeamzMstepTile8x32) return enqueue(CpmlTile<32, 8, 1>{});
  if (h.cuda_flags & beamz::cuda::abi::kBeamzMstepTile8x16) return enqueue(CpmlTile<16, 8, 1>{});
  if (h.cuda_flags & beamz::cuda::abi::kBeamzMstepTile16x16) return enqueue(CpmlTile<16, 16, 1>{});
  return enqueue(CpmlTile<32, 16, 1>{});
}

cudaError_t BeamzEnqueueMstepCore(cudaStream_t stream, const BeamzLaunch &h,
    const BeamzLaunch &e, const BeamzBuffer *final_fields,
    const BeamzBuffer &masks, const BeamzBuffer &bounds) {
  return EnqueueMstepCoreImpl<false>(stream, h, e, final_fields, masks, bounds,
                                    nullptr, nullptr);
}

#if BEAMZ_CUDA_MSTEP_INPLACE_EDGES
bool BeamzMstepCanPublish(const BeamzLaunch &h, const BeamzLaunch &e) {
#if BEAMZ_CUDA_MSTEP_REGISTER_CORE
  return false;
#else
  return BeamzHasPackedTables(e) && ScalarMaterial(h);
#endif
}

cudaError_t BeamzEnqueueMstepCorePublish(
    cudaStream_t stream, const BeamzLaunch &h, const BeamzLaunch &e,
    const BeamzBuffer *final_fields, const BeamzBuffer *publication_fields,
    const BeamzBuffer &slots, const BeamzBuffer &masks, const BeamzBuffer &bounds) {
#if BEAMZ_CUDA_MSTEP_REGISTER_CORE
  return cudaErrorNotSupported;
#else
  return EnqueueMstepCoreImpl<true>(stream, h, e, final_fields, masks, bounds,
                                   publication_fields, &slots);
#endif
}

cudaError_t BeamzEnqueueMstepEdgeAndPublish(
    cudaStream_t stream, const BeamzLaunch &phase, const BeamzBuffer &cells,
    const BeamzBuffer *publication_fields, const BeamzBuffer &slots,
    const BeamzBuffer &masks, const BeamzBuffer &bounds, int ny, int nx) {
  return MstepEdgeQueue<MstepEdgeMode::Publish>{
      stream, phase, cells, ny, nx,
      MakeMstepPublicationView(publication_fields, slots, masks, bounds)}.Enqueue();
}
#endif

#if BEAMZ_CUDA_MSTEP_INPLACE_EDGES || BEAMZ_CUDA_MSTEP_FULL_INTERMEDIATES
cudaError_t BeamzEnqueueMstepEdgeFull(
    cudaStream_t stream, const BeamzLaunch &phase, const BeamzBuffer &cells,
    int ny, int nx) {
  return MstepEdgeQueue<MstepEdgeMode::Full>{stream, phase, cells, ny, nx}.Enqueue();
}
#endif

cudaError_t BeamzEnqueueMstepEdge(cudaStream_t stream,
                                  const BeamzLaunch &launch,
                                  const BeamzBuffer &cells, int ny, int nx) {
  return MstepEdgeQueue<MstepEdgeMode::Compact>{stream, launch, cells, ny, nx}.Enqueue();
}
