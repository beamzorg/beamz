#include <nanobind/stl/array.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../runtime/sharded/halo/packets.h"
#include "native_launch.h"
#include "native_deep.h"
#include "native_runtime.h"
#include "native_moving.h"
#include "native_macro_slab.h"
#include "temporal/rolling.cuh"
#include "temporal/stencils/packed/packed.h"
#include "host/observation/dft_work.h"
#include "native_zero_reset.inc"
#include "native_observation_rows.inc"
#include "native_observation_keys.inc"
#include "native_moving_chunks.inc"
#include "kernels.h"
#ifndef BEAMZ_CUDA_NATIVE_MOVING
#define BEAMZ_CUDA_NATIVE_MOVING 0
#endif
#include "graph.h"
cudaError_t BeamzEnqueueTemporalDft(cudaStream_t,const BeamzLaunch&,const BeamzLaunch&,const BeamzDftGroupLaunch&,int,int,int,float*,const uint64_t*,const int32_t*,const void*,int,uint64_t);
cudaError_t BeamzEnqueueShardFace(cudaStream_t, BeamzBuffer, BeamzBuffer, int, int);
bool BeamzValidateNativeShard(const BeamzLaunch&);
int BeamzEnqueueNativeShard(void*, const BeamzLaunch&, const int*);
cudaError_t BeamzEnqueueElectricCoefficients(cudaStream_t,const float*,float*,int,float,float);
namespace nb = nanobind;
using namespace nb::literals;
using namespace beamz::cuda::abi;
using beamz::cuda::moving::kSlabMacros;

namespace {

void Check(cudaError_t error, const char* operation) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}

int CurrentDevice() {
  int device = 0;
  Check(cudaGetDevice(&device), "read CUDA device");
  return device;
}

struct DeviceScope {
  const int previous = CurrentDevice();
  ~DeviceScope() { cudaSetDevice(previous); }
};

bool CanAccessPeer(int from, int to) {
  int supported = 0;
  Check(cudaDeviceCanAccessPeer(&supported, from, to), "query CUDA peer route");
  return supported != 0;
}

bool HasDirectExchange(int a, int b) {
  return a == b || (CanAccessPeer(a, b) && CanAccessPeer(b, a));
}

void EnablePeerPair(int a, int b) {
  // Non-peer GPU pairs still support the CUDA-staged copy route.
  if (a == b) return;
  for (const auto& [from, to] : {std::pair{a, b}, std::pair{b, a}}) {
    if (!CanAccessPeer(from, to)) continue;
    Check(cudaSetDevice(from), "select shard peer device");
    const auto status = cudaDeviceEnablePeerAccess(to, 0);
    if (status == cudaErrorPeerAccessAlreadyEnabled)
      cudaGetLastError();
    else
      Check(status, "enable shard peer access");
  }
}

struct DeviceMemory {
  void* data = nullptr;
  explicit DeviceMemory(size_t size) {
    // Zero-length ABI placeholders must still have a non-null device pointer.
    Check(cudaMalloc(&data, std::max(size, size_t{1})), "cudaMalloc");
  }
  ~DeviceMemory() { if (data) cudaFree(data); }
  DeviceMemory(DeviceMemory&& other) noexcept : data(std::exchange(other.data, nullptr)) {}
  DeviceMemory(const DeviceMemory&) = delete;
  DeviceMemory& operator=(const DeviceMemory&) = delete;
};

// DLPack views retain this detached allocation, independently of the session.
struct CheckpointStorage {
  void* data = nullptr;
  int device = 0;
  size_t bytes = 0;
  std::shared_ptr<std::atomic<size_t>> live_bytes;
  ~CheckpointStorage() {
    if (!data) return;
    int previous = device;
    cudaGetDevice(&previous);
    cudaSetDevice(device);
    cudaFree(data);
    cudaSetDevice(previous);
    live_bytes->fetch_sub(bytes, std::memory_order_relaxed);
  }
};

struct Stream {
  cudaStream_t value = nullptr;
  Stream() { Check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create stream"); }
  Stream(const Stream&) = delete;
  ~Stream() { if (value) { cudaStreamSynchronize(value); cudaStreamDestroy(value); } }
  void Finish(const char* operation) const { Check(cudaStreamSynchronize(value), operation); }
  template <class Value> void Upload(void* target, const Value& source, const char* operation) const {
    Check(cudaMemcpyAsync(target, &source, sizeof(Value), cudaMemcpyHostToDevice, value), operation);
  }
  template <class Value> void Download(Value& target, const void* source, const char* operation) const {
    Check(cudaMemcpyAsync(&target, source, sizeof(Value), cudaMemcpyDeviceToHost, value), operation);
  }
};

struct Event {
  cudaEvent_t value = nullptr;
  explicit Event(unsigned flags = cudaEventDefault, const char* operation = "create event") {
    Check(cudaEventCreateWithFlags(&value, flags), operation);
  }
  Event(const Event&) = delete;
  ~Event() { if (value) cudaEventDestroy(value); }
  void Record(cudaStream_t stream, const char* operation) const { Check(cudaEventRecord(value, stream), operation); }
  void Wait(cudaStream_t stream, const char* operation) const { Check(cudaStreamWaitEvent(stream, value, 0), operation); }
  float Since(const Event& start, const char* operation) const {
    float elapsed;
    Check(cudaEventElapsedTime(&elapsed, start.value, value), operation);
    return elapsed;
  }
};

#include "../runtime/sharded/halo/transport.inc"

#if BEAMZ_CUDA_NATIVE_MOVING_PARALLEL_POLICIES
struct MovingPolicy {
  Stream stream;
  Event done{cudaEventDisableTiming, "create moving dependency event"};
};
#endif

struct CompiledZeroBuffer {
 const std::vector<int64_t>shape;const std::string dtype;size_t elements=1;
 CompiledZeroBuffer(std::vector<int64_t>dims,std::string type):shape(std::move(dims)),dtype(std::move(type)){
  if(shape.empty()||shape.size()>4||(dtype!="float32"&&dtype!="int32"))throw std::invalid_argument("zero descriptor requires rank1..4 and FP32 or int32");
  for(int64_t n:shape){if(n<0||n>INT32_MAX||(n&&elements>size_t(INT32_MAX)/n))throw std::invalid_argument("zero descriptor offsets exceed int32");elements*=n;}
  if(shape.size()==3&&shape[1]*shape[2]>INT32_MAX)throw std::invalid_argument("zero descriptor plane stride exceeds int32");
 }
 size_t nbytes()const{return elements*sizeof(float);}
};

void* ArrayData(nb::handle array) {
  const auto interface = nb::cast<nb::dict>(array.attr("__array_interface__"));
  return reinterpret_cast<void*>(nb::cast<uintptr_t>(nb::cast<nb::tuple>(interface["data"])[0]));
}

struct HostBuffer {
  nb::object array, dtype;
  nb::tuple shape;
  BeamzBuffer descriptor{};
  const void* data = nullptr;
  size_t bytes = 0;
  bool literal_zero = false;
  size_t plane_pitch = 0;  // Optional distance in floats between mapped electric planes.

  bool Is(int type, int rank) const {
    return descriptor.element_type == type && descriptor.rank == rank;
  }
  bool Matches(const HostBuffer& other) const {
    return bytes == other.bytes && Is(other.descriptor.element_type, other.descriptor.rank) &&
           std::equal(descriptor.dims, descriptor.dims + descriptor.rank, other.descriptor.dims);
  }
  template <class Value> const Value* Values() const { return static_cast<const Value*>(data); }
  void Capture(const nb::module_& numpy) {
    array = numpy.attr("array")(array, "copy"_a=true, "order"_a="C");
    data = ArrayData(array);
    plane_pitch = 0;
  }
  void Release() {
    array.reset();
    data = nullptr;
  }
};

struct DeviceUploads {
  cudaStream_t stream = nullptr;
  size_t bytes = 0;
  std::vector<DeviceMemory> allocations;

  void* operator()(const void* source, size_t count, bool zero = false,
                   cudaMemcpyKind kind = cudaMemcpyHostToDevice) {
    auto* pointer = allocations.emplace_back(count).data;
    if (count && zero)
      Check(cudaMemsetAsync(pointer, 0, count, stream), "initialize native workspace");
    else if (count && source)
      Check(cudaMemcpyAsync(pointer, source, count, kind, stream),
            "upload native buffer");
    bytes += count;
    return pointer;
  }

  template <class Value> Value* Copy(const std::vector<Value>& values, bool enabled = true) {
    return static_cast<Value*>((*this)(values.data(), enabled ? values.size() * sizeof(Value) : 0));
  }

  template <class Value> Value* Allocate(size_t count, bool zero = false) {
    return static_cast<Value*>((*this)(nullptr, count * sizeof(Value), zero));
  }

  BeamzBuffer operator()(const HostBuffer& host, bool synchronize = true) {
    auto result = host.descriptor;
    if (host.bytes) {
      result.data = (*this)(host.literal_zero ? nullptr : host.data, host.bytes);
      if (synchronize && !host.literal_zero)
        Check(cudaStreamSynchronize(stream), "finish native effect upload");
    }
    return result;
  }
};

struct ShardResources {
  int axis = -1, origin = 0;
  std::array<int, 2> neighbors{-2, -2};  // -1 physical wall, -2 unspecified by a raw caller
  DeviceUploads storage;
  struct Phase {
    BeamzBuffer geometry{}, faces[6]{};
    std::array<int, 27> host_geometry{};
    void* send[3]{};
    Event packed{cudaEventDisableTiming, "create shard pack event"};
    Event copied{cudaEventDisableTiming, "create shard copy event"};
  } phases[2];
};

struct RecordingDestination {
  nb::object owner;
  float* data;
  int64_t frames, points;
};

struct NativeRecording {
  BeamzNativeRecorder plan;
  RecordingDestination destination;
  HostBuffer host_indices;
  BeamzBuffer moving_indices{};

  int Through(int step) const { return std::min(int(destination.frames), step / plan.interval); }
  int Count(int first, int steps) const { return Through(first + steps) - Through(first); }
};

RecordingDestination DescribeRecordingDestination(nb::handle value,const nb::object& numpy) {
  auto owner=nb::borrow<nb::object>(value);
  if(!nb::isinstance(owner,numpy.attr("ndarray"))||
     !nb::cast<bool>(owner.attr("flags").attr("c_contiguous"))||
     !nb::cast<bool>(owner.attr("flags").attr("writeable"))||
     nb::cast<std::string>(owner.attr("dtype").attr("name"))!="float32"||
     !nb::cast<bool>(owner.attr("dtype").attr("isnative")))
    throw std::invalid_argument("native recorder history requires writable contiguous FP32");
  const auto shape=nb::cast<nb::tuple>(owner.attr("shape"));
  if(shape.size()!=2)throw std::invalid_argument("native recorder requires [frames, points] history");
  auto* data = static_cast<float*>(ArrayData(owner));
  return {std::move(owner), data,
          nb::cast<int64_t>(shape[0]),nb::cast<int64_t>(shape[1])};
}

int AttributeInt(const nb::dict& attributes, const char* key, int fallback) {
  if (!attributes.contains(key)) return fallback;
  nb::object integer = nb::steal<nb::object>(PyNumber_Index(attributes[key].ptr()));
  if (!integer.is_valid()) throw nb::python_error();
  const auto value = nb::cast<int64_t>(integer);
  if (value < INT32_MIN || value > INT32_MAX)
    throw std::invalid_argument(std::string(key) + " exceeds int32");
  return static_cast<int>(value);
}

float AttributeFloat(const nb::dict& attributes, const char* key) {
  if (!attributes.contains(key))
    throw std::invalid_argument(std::string("missing attribute ") + key);
  const double value = PyFloat_AsDouble(attributes[key].ptr());
  if (PyErr_Occurred()) throw nb::python_error();
  if (!std::isfinite(value) || value <= 0 || value > std::numeric_limits<float>::max())
    throw std::invalid_argument(std::string(key) + " must be finite and positive");
  return static_cast<float>(value);
}

BeamzProgramAttributes Attributes(const nb::dict& attributes) {
  BeamzProgramAttributes a;
  a.abi_version = AttributeInt(attributes, "abi_version", kAbiVersion);
  a.cuda_flags = AttributeInt(attributes, "cuda_flags", kBeamzGraphCache);
  a.nsteps = AttributeInt(attributes, "nsteps", 1);
  a.boundary_code = AttributeInt(attributes, "boundary_code", 0);
  a.metric_kind = AttributeInt(attributes, "metric_kind", 0);
  const int cpml = AttributeInt(attributes, "cpml_enabled", 0);
  if (cpml != 0 && cpml != 1)
    throw std::invalid_argument("cpml_enabled must be zero or one");
  a.cpml_enabled = cpml != 0;
  a.monitor_count = AttributeInt(attributes, "monitor_count", 0);
  a.coincident_source_group_mask = AttributeInt(attributes, "coincident_source_group_mask", 0);
  a.disjoint_source_group_mask = AttributeInt(attributes, "disjoint_source_group_mask", 0);
  a.graph_cache_capacity = AttributeInt(attributes, "graph_cache_capacity", 32);
  a.schedule_flags = AttributeInt(attributes, "schedule_flags", 0);
  a.dt = AttributeFloat(attributes, "dt");
  a.resolution = AttributeFloat(attributes, "resolution");
  if (!a.Valid())
    throw std::invalid_argument("invalid native program attributes");
  return a;
}

HostBuffer Describe(nb::handle value, const nb::module_& numpy, bool electric_planes = false) {
  HostBuffer host;
  host.literal_zero = nb::isinstance<CompiledZeroBuffer>(value);
  if (!host.literal_zero && !nb::isinstance(value, numpy.attr("ndarray")))
    throw std::invalid_argument("native inputs must be NumPy ndarrays");
  host.array = nb::borrow<nb::object>(value);
  if (!host.literal_zero) host.data = ArrayData(value);
  host.dtype = host.array.attr("dtype");
  const nb::object shape = host.array.attr("shape");
  host.shape = nb::tuple(shape);
  host.bytes = nb::cast<size_t>(host.array.attr("nbytes"));
  const auto name = nb::cast<std::string>(host.dtype.attr("name"));
  auto& buffer = host.descriptor;
  if (name == "float32") buffer.element_type = kBeamzF32;
  else if (name == "int32") buffer.element_type = kBeamzS32;
  else throw std::invalid_argument("native inputs support float32 and int32");
  if (!nb::cast<bool>(host.dtype.attr("isnative")))
    throw std::invalid_argument("native inputs require native byte order");
  if (host.shape.size() > 4) throw std::invalid_argument("native buffer rank exceeds four");
  buffer.rank = int(host.shape.size());
  for (int axis = 0; axis < 4; ++axis)
    buffer.dims[axis] = axis < buffer.rank ? nb::cast<int64_t>(host.shape[axis]) : 1;
  if (BeamzCheckedElements(buffer) < 0)
    throw std::invalid_argument("native buffer offsets exceed int32");
  if (buffer.rank == 3) BeamzDenseStrides(buffer);
  if (!host.literal_zero && !nb::cast<bool>(host.array.attr("flags").attr("c_contiguous"))) {
    if (!electric_planes || !host.Is(kBeamzF32, 3))
      throw std::invalid_argument("native inputs must be C-contiguous");
    const auto strides = nb::cast<std::array<int64_t, 3>>(value.attr("strides"));
    if (strides[2] != 4 || strides[1] != 4 * buffer.dims[2] ||
        strides[0] < 4LL * buffer.plane_stride || strides[0] % 4 ||
        strides[0] > INT64_MAX / std::max<int64_t>(1, buffer.dims[0]))
      throw std::invalid_argument("electric material requires contiguous XY planes");
    host.plane_pitch = size_t(strides[0]) / sizeof(float);
  }
  return host;
}

HostBuffer DiagnosticArray(nb::handle value, const nb::module_& numpy,
                           const char* dtype) {
  if (!nb::isinstance(value, numpy.attr("ndarray")))
    throw std::invalid_argument("diagnostic inputs must be NumPy arrays");
  HostBuffer host;
  host.array = nb::borrow<nb::object>(value);
  host.dtype = host.array.attr("dtype");
  host.shape = nb::cast<nb::tuple>(host.array.attr("shape"));
  if (host.shape.size() != 1 ||
      nb::cast<std::string>(host.dtype.attr("name")) != dtype ||
      !nb::cast<bool>(host.dtype.attr("isnative")) ||
      !nb::cast<bool>(host.array.attr("flags").attr("c_contiguous")))
    throw std::invalid_argument(std::string("diagnostic arrays require contiguous native ") + dtype + " vectors");
  host.bytes = nb::cast<size_t>(host.array.attr("nbytes"));
  host.data = ArrayData(host.array);
  return host;
}

void CheckOffsets(const HostBuffer& ends, int64_t count, const char* invalid, const char* incomplete) {
  int32_t previous = 0;
  for (size_t index = 0; index < ends.bytes / sizeof(int32_t); ++index) {
    const auto next = ends.Values<int32_t>()[index];
    if (next <= previous || next > count) throw std::invalid_argument(invalid);
    previous = next;
  }
  if (previous != count) throw std::invalid_argument(incomplete);
}

nb::dict DeepObservationPlan(nb::sequence field_shapes, nb::handle packed_indices) {
  if (nb::len(field_shapes) != 6)
    throw std::invalid_argument("deep observation plan requires six field shapes");
  const auto numpy = nb::module_::import_("numpy");
  const auto indices = Describe(packed_indices, numpy);
  BeamzBuffer fields[6]{};
  for (int c = 0; c < 6; ++c) {
    const auto shape = nb::borrow<nb::sequence>(field_shapes[c]);
    if (nb::len(shape) != 3) throw std::invalid_argument("field shapes must have three axes");
    fields[c].rank = 3;
    for (int axis = 0; axis < 3; ++axis)
      fields[c].dims[axis] = nb::cast<int64_t>(shape[axis]);
  }
  const auto plan = BeamzBuildNativeDeepPlan(fields, indices.descriptor, indices.Values<int32_t>());
  const auto copy = [&](const auto& values, const char* dtype, nb::tuple shape) {
    auto array = numpy.attr("empty")(shape, "dtype"_a=dtype);
    if (!values.empty()) std::memcpy(ArrayData(array), values.data(), values.size() * sizeof(values[0]));
    return array;
  };
  nb::dict result;
  result["keys"] = copy(plan.keys, "int64", nb::make_tuple(plan.keys.size()));
  result["remapped_indices"] = copy(plan.remapped_indices, "int32", indices.shape);
  result["publication_words"] = copy(plan.publication_words, "int32", nb::make_tuple(plan.publication_words.size()));
  result["field_base"] = copy(plan.field_base, "int64", nb::make_tuple(6));
  result["mask_shape_zyx"] = copy(plan.mask_shape, "int32", nb::make_tuple(3));
  result["key_count"] = plan.keys.size();
  result["staged_bytes_d4"] = plan.keys.size() * 4 * sizeof(float);
  return result;
}


struct PreparedPacket {
  enum Role { Immutable, State, Final, Scratch, Phase, Plan };
  enum Lifetime { Upload, Planning, Session };
  struct Input : HostBuffer {
    Role role = Immutable;
    Lifetime keep = Upload;
    bool deferred = false, zero = false, material = false;
    size_t zero_prefix = 0;
    void* snapshot = nullptr;
  };
  BeamzProgramAttributes attributes;
  int graph, electric, source, monitor;
  int64_t waveform_limit = INT32_MAX;
  std::vector<Input> host;
  std::vector<BeamzBuffer> inputs;
  std::vector<int> state, aliases;
  size_t bytes[Plan + 1]{};
  BeamzDftWindow window{};

  // Validate the host row table once before using it for ownership or device gathers.
  void BindPackedDftGather(bool affine) {
    auto& indices = inputs[monitor];
    const int monitors = attributes.monitor_count;
    const auto* descriptors = host.data() + monitor;
    if (indices.rank != 2) return;
    const auto& weights = descriptors[kMonitorWeightsInput];
    const auto& counts = descriptors[kMonitorCountsInput];
    const auto& masks = descriptors[kMonitorComponentMasksInput];
    const int64_t neighbors = indices.dims[1];
    if (monitors < 1 || neighbors < 1 || indices.element_type != kBeamzS32 ||
        !weights.Is(kBeamzF32, 2) || weights.descriptor.dims[0] != indices.dims[0] ||
        weights.descriptor.dims[1] != neighbors || !counts.Is(kBeamzS32, 2) ||
        counts.descriptor.dims[0] != monitors || counts.descriptor.dims[1] != 5 ||
        !masks.Is(kBeamzF32, 2) || masks.descriptor.dims[0] != monitors || masks.descriptor.dims[1] != 6 ||
        !descriptors[kMonitorIndicesInput].data || !counts.data || !masks.data)
      throw std::invalid_argument("invalid packed DFT gather descriptors");
    if (affine) {
      if (indices.dims[0] != 6LL * monitors || neighbors != kAffineDftColumns || !weights.data)
        throw std::invalid_argument("invalid affine DFT table");
      int64_t blocks = 0, end = 0;
      for (int i = 0; i < monitors; ++i) {
        const auto* row = counts.Values<int32_t>() + 5 * i;
        const int freqs = row[0], points = row[1];
        if (freqs < 1 || points < 1 || ~row[3] != end || int64_t(freqs) * points > INT_MAX)
          throw std::invalid_argument("invalid affine DFT counts");
        indices.row_stride = std::max(indices.row_stride, points);
        int slots = 0;
        for (int c = 0; c < 6; ++c) {
          const float slot = masks.Values<float>()[6 * i + c];
          if (!slot) continue;
          const auto* r = descriptors->Values<int32_t>() + (6 * i + c) * kAffineDftColumns;
          if (slot != ++slots || r[0] <= 0 || r[3] < 1 || r[3] > kAffineDftColumns - 4)
            throw std::invalid_argument("invalid affine DFT stencil");
        }
        end += int64_t(slots) * points * freqs;
        if (!slots || end > INT_MAX) throw std::invalid_argument("invalid affine DFT capacity");
        const int point_blocks = slots * ((points - 1) / kAffineDftThreads + 1);
        const int row_blocks = point_blocks * ((freqs - 1) / kAffineDftBatch + 1);
        blocks += row_blocks;
        window.gather_blocks += point_blocks;
        if (freqs > kAffineDftBatch) {
          window.stride += slots * points;
          window.reduce_blocks += row_blocks;
        }
      }
      if (end != inputs[monitor + kMonitorDftReInput].dims[0])
        throw std::invalid_argument("affine DFT accumulator size differs");
      indices.plane_stride = int(blocks);
      return;
    }
    int64_t next = (int64_t(6) * monitors + neighbors - 1) / neighbors;
    if (next > indices.dims[0])
      throw std::invalid_argument("packed DFT gather omits its row header");
    const auto* rows = descriptors[kMonitorIndicesInput].Values<int32_t>();
    const auto* sizes = counts.Values<int32_t>();
    const auto* active = masks.Values<float>();
    int maximum = 0;
    for (int i = 0; i < monitors; ++i) {
      const int points = sizes[5LL * i + 1];
      if (points < 1 || sizes[5LL * i] < 1)
        throw std::invalid_argument("packed DFT gather requires positive point and frequency counts");
      maximum = std::max(maximum, points);
      for (int axis = 0; axis < 6; ++axis) {
        const int64_t slot = 6LL * i + axis;
        const bool used = active[slot] != 0.0f;
        if (rows[slot] != (used ? next : -1))
          throw std::invalid_argument("packed DFT gather row offsets do not cover the declared points");
        if (used) next += points;
      }
    }
    if (next != indices.dims[0])
      throw std::invalid_argument("packed DFT gather row capacity differs");
    indices.row_stride = maximum;
  }

  void Read(nb::sequence values, const nb::module_& numpy, bool moving, bool price = false, bool affine = false) {
    const auto count = nb::len(values);
    constexpr size_t workspace = 2 * kFieldCount + kMstepPlanBufferCount;
    if (price) attributes.cpml_enabled = count != attributes.InputCount() + workspace;
    if (count == attributes.InputCount() + workspace) attributes.workspace_count = 2 * kFieldCount;
    else if (moving || count != size_t(attributes.InputCount()))
      throw std::invalid_argument(price ? "moving plan requires a prepared Yee packet" :
                                  "input count does not match the prepared native ABI");
    graph = attributes.GraphCount();
    electric = attributes.cpml_enabled ? kCpmlEInputOffset : 12;
    source = attributes.SourceOffset();
    monitor = attributes.MonitorOffset();
    host.reserve(count);
    inputs.reserve(count);
    for (size_t index = 0; index < count; ++index) {
      const bool mapped = attributes.cpml_enabled && index >= electric && index < electric + 6;
      host.push_back({Describe(values[index], numpy, mapped)});
      inputs.push_back(host.back().descriptor);
    }
    if (price) attributes.monitor_count = int(inputs[monitor + kMonitorCountsInput].dims[0]);
    BindPackedDftGather(affine);
    for (int group = 0; group < int(kSourceGroupCount); ++group) {
      const int offset = source + group * kSourceGroupBufferCount;
      const auto& coefficients = inputs[offset];
      const int64_t sources = coefficients.dims[0];
      if (sources) waveform_limit = std::min(waveform_limit, inputs[offset + kSourceGroupWaveformsInput].dims[1]);
      const bool coincident = sources > 1 && (attributes.coincident_source_group_mask >> group & 1);
      if (!sources || (!coincident && !price)) continue;
      const auto& starts = host[offset + kSourceGroupStartsInput];
      if (!starts.data || !starts.Is(kBeamzS32, 2) || starts.descriptor.dims[0] != sources ||
          starts.descriptor.dims[1] != 3 || (coincident && coefficients.rank != 4))
        throw std::invalid_argument(price ? "moving source starts require int32[G,3] host storage" :
                                    "coincident sources require matching int32 starts");
      const auto* positions = starts.Values<int32_t>();
      if (coincident && !std::equal(positions + 3, positions + 3 * sources, positions))
        throw std::invalid_argument("coincident source starts differ");
    }
    if (price) return;
    const auto assign = [&](int start, int size, Role role, bool output = true) {
      for (int index = start; index < start + size; ++index) {
        auto& input = host[index];
        input.role = role;
        input.deferred = role == Plan || role == Scratch || (role == Final && !moving);
        bytes[role] += input.bytes;
        if (output) aliases.push_back(index);
        if (role == State) state.push_back(index);
      }
    };
    assign(0, kFieldCount, State);
    if (attributes.cpml_enabled) {
      assign(kCpmlHPsiInputOffset, kCpmlTermCount, State);
      assign(kCpmlEPsiInputOffset, kCpmlTermCount, State);
    }
    if (attributes.workspace_count) {
      assign(graph, kFieldCount, Final);
      assign(graph + kFieldCount, kFieldCount, Scratch);
      assign(attributes.InputCount(), kMstepPlanBufferCount, Plan, false);
    }
    assign(monitor + kMonitorDftReInput, 3, State);
    assign(monitor + kMonitorPhaseSinInput, 3, Phase);
    assign(monitor + kMonitorTimeInput, 3, State, false);
  }

  const int32_t* CpmlTerms(int phase, const char* error) const {
    const auto& meta = host[phase ? electric + 6 : 12];
    if (!meta.data || !meta.Is(kBeamzS32, 2) || meta.descriptor.dims[0] != kCpmlTermCount ||
        meta.descriptor.dims[1] != 5) throw std::invalid_argument(error);
    return meta.Values<int32_t>();
  }

  void ValidateRolling(int index) const {
    const auto& code = host[index];
    const auto& table = host[index - 3];
    if (code.Is(kBeamzF32, 3) && table.Is(kBeamzF32, 3)) {
      // The slab kernel indexes each coefficient with the field's own XY pitch.
      const auto& target = inputs[index - electric];
      for (const auto* value : {&code.descriptor, &table.descriptor})
        for (int axis = 0; axis < 3; ++axis)
          if (value->dims[axis] != target.dims[axis])
            throw std::invalid_argument("slab coefficients must match the electric field");
      return;
    }
    if (!code.Is(kBeamzS32, 2) || code.descriptor.dims[0] != 1 || !table.Is(kBeamzF32, 1))
      throw std::invalid_argument("rolling requires block-coded electric coefficients");
    const auto& field = inputs[index - electric];
    const auto cells = BeamzCheckedElements(field);
    if (field.rank != 3 || cells < 1) throw std::invalid_argument("invalid rolling support");
    if (code.descriptor.dims[1] != (cells + 31) / 32)
      throw std::invalid_argument("invalid rolling coefficient header count");
    BeamzValidateMovingBlockHeaders(code.Values<int32_t>(), cells, table.descriptor.dims[0]);
  }

  void PlanInput(int index, bool moving, bool rolling, bool preserve) {
    auto& input = host[index];
    const bool stateful = input.role == State || input.deferred;
    if (input.literal_zero && !stateful && input.role != Final)
      throw std::invalid_argument("zero descriptors are admitted only for evolving state and workspace");
    input.zero = stateful && (input.literal_zero || BeamzNativeAllPositiveZero(input.data, input.bytes));
    input.material = index >= electric && index < electric + 6;
    if (rolling && input.material && index >= electric + 3) ValidateRolling(index);
    if (stateful && !input.zero && (input.deferred || !preserve)) input.keep = Session;
#if BEAMZ_CUDA_NATIVE_MOVING
    if (attributes.cpml_enabled && (index == 12 || index == electric + 6)) input.keep = Session;
    // Packed sweeps compare the two tangential profiles at planning time.
    const auto profile = [&](int psi) { return index >= psi - 3 * int(kCpmlTermCount) && index < psi; };
    if (moving && rolling && (profile(kCpmlHPsiInputOffset) || profile(kCpmlEPsiInputOffset)))
      input.keep = Planning;
    const bool starts = index >= source && index < monitor && (index - source) % 3 == 2;
    if (moving && ((index >= 6 && index < 12 && !input.descriptor.rank) || starts ||
                   (input.material && !rolling) || index == monitor || index == monitor + int(kMonitorCountsInput)))
      input.keep = Planning;
#endif
  }
};

bool CanLayer(const PreparedPacket& packet) {
  return (packet.attributes.metric_kind == 0 || packet.attributes.metric_kind == 2) &&
      packet.attributes.cpml_enabled &&
      packet.attributes.boundary_code == (12 << 8) &&
      !(packet.attributes.schedule_flags & kNativeScheduleCombinedCpmlCore) &&
      packet.host[packet.electric].Is(kBeamzF32, 3) &&
      packet.host[packet.electric + 3].Is(kBeamzF32, 3);
}

struct LayerMap {
  std::vector<int> offsets;
  size_t size = 0;

  // A negative offset names a constant, a nonnegative offset a full plane.
  // Compare bytes so signed zeros and NaNs retain their representations.
  bool Build(const HostBuffer& host) {
    const auto& field = host.descriptor;
    if (!host.Is(kBeamzF32, 3) || !host.data || field.dims[0] < 4 ||
        field.plane_stride < 4096 || field.plane_stride != field.dims[1]*field.dims[2])
      return false;
    const int nz = int(field.dims[0]), plane = field.plane_stride;
    const auto* data = host.Values<float>();
    const size_t pitch = host.plane_pitch ? host.plane_pitch : size_t(plane);
    // A mapped raster aliases immutable physical planes. Reuse its IDs
    // without touching every logical alias during planning and upload.
    // Different IDs can still carry identical bytes after interpolation.
    std::vector<int64_t> ids;
    if (auto* module = PyDict_GetItemString(PyImport_GetModuleDict(), "beamz._plane_array")) {
      auto dictionary = nb::borrow<nb::module_>(module).attr("plane_dictionary")(host.array);
      if (!dictionary.is_none()) {
        ids = nb::cast<std::vector<int64_t>>(dictionary[1].attr("tolist")());
        if (ids.size() != size_t(nz))
          throw std::invalid_argument("electric material plane count does not match the grid");
      }
    }
    offsets.resize(nz);
    size = 0;
    const float* previous = nullptr;
    for (int z = 0; z < nz; ++z) {
      const auto* p = data + size_t(z)*pitch;
      if (z && ((!ids.empty() && ids[z] == ids[z-1]) ||
                !std::memcmp(p, previous, plane*sizeof(float)))) {
        offsets[z] = offsets[z-1];
        continue;
      }
      previous = p;
      const bool uniform = !std::memcmp(p, p+1, (plane-1)*sizeof(float));
      const int count = uniform ? 1 : plane;
      if ((size + count + nz) * sizeof(float) > host.bytes / 2) return false;
      offsets[z] = uniform ? ~int(size) : int(size);
      size += count;
    }
    return true;
  }

  size_t Savings(const HostBuffer& host) const {
    return host.bytes - (size + offsets.size()) * sizeof(float);
  }
};

// Price compressed coefficients for the in-place solver and slab workspace
// before allocating on the GPU. Count each immutable array once.
size_t LayeredSavings(nb::sequence inputs, nb::dict attributes) {
  PreparedPacket packet{Attributes(attributes)};
  packet.Read(inputs, nb::module_::import_("numpy"), false, false, AttributeInt(attributes, "affine_dft", 0));
  if (!CanLayer(packet)) return 0;
  size_t savings = 0;
  std::set<PyObject*> seen;
  for (int i = packet.electric; i < packet.electric + 6; ++i) {
    const auto& host = packet.host[i];
    LayerMap map;
    if (seen.insert(host.array.ptr()).second && map.Build(host))
      savings += map.Savings(host);
  }
  return savings;
}

// The sliding window shares the ordinary field addresses outside its kernel.
size_t RollingGuardBytes(const BeamzBuffer& buffer,size_t index,int band,int nz,bool slab){
  if(!band||buffer.rank!=3||buffer.element_type!=kBeamzF32||
     !buffer.dims[0]||!buffer.dims[1]||!buffer.dims[2])return 0;
  int planes=beamz::cuda::rolling::FieldGuard(int(buffer.dims[0]),band,slab);
  if(index>=6){
    const int term=index>=kCpmlEPsiInputOffset?int(index)-kCpmlEPsiInputOffset:int(index)-kCpmlHPsiInputOffset;
    if(term<0||term>=6)return 0;
    if(beamz::cuda::moving::kCpmlAxes[term]==0) {
      // Z derivatives target Hx/Hy on nz planes and Ex/Ey on nz+1.
      planes=beamz::cuda::rolling::ZHistoryGuard(
          nz + int(index >= kCpmlEPsiInputOffset), band, int(buffer.dims[0]), slab);
    }
  }
  return size_t(planes)*buffer.plane_stride*sizeof(float);
}

#if BEAMZ_CUDA_NATIVE_MOVING
unsigned TransparentCpmlFaces(const PreparedPacket::Input* host, int boundary_code) {
  if (boundary_code != (12 << 8)) return 0;
  unsigned faces = 63;
  for (int phase = 0; phase < 2; ++phase) {
    const int start = phase ? kCpmlEInputOffset + 7 : 13;
    for (int term = 0; term < 6; ++term) {
      const int axis = beamz::cuda::moving::kCpmlAxes[term];
      for (int kind = 0; kind < 3; ++kind) {
        const auto& profile = host[start + 3 * term + kind];
        const auto* values = static_cast<const float*>(profile.data);
        for (int side = 0; side < 2; ++side) {
          const unsigned mask = 1u << (2 * axis + side);
          if (!(faces & mask)) continue;
          if (!values || profile.descriptor.element_type != kBeamzF32 ||
              profile.bytes != 24 * sizeof(float) ||
              !std::all_of(values + 12 * side, values + 12 * (side + 1),
                           [kind](float v) { return v == float(kind == 2); }))
            faces &= ~mask;
        }
      }
    }
  }
  return faces;
}

unsigned SyntheticFaces(const std::array<int, 3>& cut) {
  return cut[0] < 0 ? 0u :
      (unsigned(cut[1] >= 0) | (unsigned(cut[2] >= 0) << 1)) << (2 * cut[0]);
}

void AppendMovingSourceCells(std::vector<beamz::cuda::moving::SourceCell>& points,
                             const BeamzBuffer* fields,int timing,int component,
                             const HostBuffer& indices) {
  if(timing<0||timing>2||component<0||component>2||!indices.data||
     indices.descriptor.rank!=1||indices.descriptor.element_type!=kBeamzS32)
    throw std::invalid_argument("invalid moving sparse source indices");
  const auto& field=fields[(timing==1?0:3)+component];
  const int64_t nx=field.dims[2],ny=field.dims[1],nz=field.dims[0];
  if(nx<1||ny<1||nz<1||nx>INT32_MAX/ny||nx*ny>INT32_MAX/nz)
    throw std::invalid_argument("moving sparse source field exceeds int32");
  const auto* cells=static_cast<const int32_t*>(indices.data);
  for(size_t i=0;i<indices.bytes/sizeof(int32_t);++i){
    const int index=cells[i];
    if(index<0||index>=nx*ny*nz)throw std::invalid_argument("moving sparse source outside its field");
    points.push_back({{int(index/(nx*ny)),int((index/nx)%ny),int(index%nx)},timing==0});
  }
}

// Include regular currents whenever an irregular current uses this certificate.
std::array<int,2> MovingSourceZSpan(const std::vector<beamz::cuda::moving::SourceCell>& points,
                               const BeamzSourceGroupLaunch* groups,const int32_t*const* starts) {

  int64_t first=INT32_MAX,end=0;
  for(const auto& cell:points){
    first=std::min(first,int64_t(cell.point[0]));
    end=std::max(end,int64_t(cell.point[0])+1);
  }
  for(int g=0;g<9;++g)for(int64_t i=0;i<groups[g].coefficients.dims[0];++i){
    const int64_t z=starts[g][3*i];
    first=std::min(first,z);end=std::max(end,z+groups[g].coefficients.dims[1]);
  }
  if(first>=end)return {};
  return {int(std::max<int64_t>(0,first)),int(std::min<int64_t>(INT32_MAX,end))};
}

void AppendMovingRecorderKeys(BeamzNativeDeepPlan& plan,const BeamzBuffer* fields,
                              int component,const HostBuffer& indices) {
  if(!indices.bytes)return;
  if(component<0||component>=6||!indices.data||indices.descriptor.rank!=2||
     indices.descriptor.element_type!=kBeamzS32)
    throw std::invalid_argument("invalid moving recorder gather descriptor");
  const auto& f=fields[component];
  const int64_t extent=f.dims[0]*f.dims[1]*f.dims[2],base=plan.field_base[component];
  const auto* data=static_cast<const int32_t*>(indices.data);
  for(size_t i=0;i<indices.bytes/sizeof(int32_t);++i){
    const int index=data[i];
    if(index<0||index>=extent)throw std::invalid_argument("moving recorder gather outside its field");
    if(plan.keys.empty()||plan.keys.back()!=base+index)plan.keys.push_back(base+index);
  }
}

void SortMovingKeys(BeamzNativeDeepPlan& plan) {
  std::sort(plan.keys.begin(),plan.keys.end());
  plan.keys.erase(std::unique(plan.keys.begin(),plan.keys.end()),plan.keys.end());
  if(plan.keys.size()>INT32_MAX)throw std::invalid_argument("moving unique observations exceed int32");
}

bool RecordVolumesAtBoundaries(double frames_per_step,int depth) {
  // Each cut can cost one temporal block, so only cut for sparse acquisitions.
  return frames_per_step>0 && frames_per_step*depth<=0.125;
}

std::vector<int32_t> MovingMonitorRows(const BeamzBuffer&indices,const BeamzBuffer&counts,const int32_t*data){
  if (indices.rank == 2) return {};
  if(indices.rank!=4||indices.element_type!=kBeamzS32||indices.dims[1]!=6||indices.dims[3]<1||
     counts.rank!=2||counts.element_type!=kBeamzS32||counts.dims[0]!=indices.dims[0]||counts.dims[1]!=5)
    throw std::invalid_argument("moving monitor counts require an int32[M,5] table matching the indices");
  if(indices.dims[0]&&!data)throw std::invalid_argument("moving monitor counts require host storage");
  std::vector<int32_t>offsets(size_t(indices.dims[0])+1,0);size_t total=0;
  for(int64_t m=0;m<indices.dims[0];++m){
    const int np=data[5*m+1];if(np<0||np>indices.dims[2])throw std::invalid_argument("moving monitor point count exceeds its index support");
    total+=size_t(np)*6*size_t(indices.dims[3]);
    if(total>size_t(INT32_MAX))throw std::invalid_argument("moving compact index offsets exceed int32");
    offsets[size_t(m)+1]=int32_t(total);
  }
  if(total==size_t(indices.dims[0])*6*size_t(indices.dims[2])*size_t(indices.dims[3]))offsets.clear();
  return offsets;
}

struct MovingFootprint {
  size_t indices = 0, offsets = 0, lookup = 0, samples = 0, phases = 0, effects = 0;
  size_t Observations(int slots) const { return indices + offsets + lookup + samples * slots; }
  size_t SingleSlot() const { return sizeof(int32_t) + Observations(1) + phases + effects; }
  size_t Rolling(const BeamzNativeMovingPlan& plan) const {
    return plan.tile_flags.size() + SingleSlot();
  }
};

struct MovingPreparation {
  const PreparedPacket& packet;
  int depth;
  bool tensor;
  std::array<int, 3> cut;
  beamz::cuda::moving::CpmlWidths widths{};
  BeamzNativeDeepPlan observation;
  BeamzNativeRowObservation sparse;
  MovingFootprint storage;
  std::vector<int32_t> rows;
  std::array<int, 2> source_z{};
  std::array<int, 3> shape{INT32_MAX, INT32_MAX, INT32_MAX};
  size_t width = 4, volumes = 0;
  double volume_rate = 0;
  uint64_t dft_tiles = 0;

  MovingPreparation(const PreparedPacket& packet, int depth, bool tensor, std::array<int, 3> cut)
      : packet(packet), depth(depth), tensor(tensor), cut(cut) {
    if (tensor && depth != 4) throw std::invalid_argument("tensor moving execution uses four-step blocks");
    if (packet.attributes.cpml_enabled) for (int phase = 0; phase < 2; ++phase) {
      const auto* terms = packet.CpmlTerms(phase, "moving CPML metadata requires int32[6,5] host storage");
      for (int term = 0; term < 6; ++term)
        widths[6 * phase + term] = {terms[5 * term + 2], terms[5 * term + 3]};
    }
    const auto* fields = packet.inputs.data();
    for (int component = 0; component < int(kFieldCount); ++component)
      for (int axis = 0; axis < 3; ++axis)
        shape[axis] = std::min(shape[axis], int(fields[component].dims[axis]));
    if (cut != std::array<int, 3>{-1, -1, -1}) {
      const auto [axis, low, high] = cut;
      if (axis < 0 || axis > 2 || low < -1 || high < -1 ||
          (low < 0 && high < 0) || (high >= 0 && low >= high))
        throw std::invalid_argument("invalid temporal resource-plan partition cut");
      for (int component = 0; component < int(kFieldCount); ++component)
        if (std::max(low, high) > fields[component].dims[axis])
          throw std::invalid_argument("temporal resource-plan cut exceeds field extent");
    }
    const auto* monitor = fields + packet.monitor;
    const auto* host = packet.host.data() + packet.monitor;
    const auto* counts = host[kMonitorCountsInput].Values<int32_t>();
    const auto& frequencies = monitor[kMonitorFrequenciesInput];
    rows = MovingMonitorRows(monitor[0], monitor[kMonitorCountsInput], counts);
    if (host[0].bytes && !host[0].data) throw std::invalid_argument("moving monitor indices require host storage");
    observation = BeamzBuildNativeMovingKeyPlan(fields, monitor[0], host[0].Values<int32_t>(),
                                               counts, packet.attributes.monitor_count);
    storage.offsets = rows.size() * sizeof(int32_t);
    storage.phases = size_t(depth) * frequencies.dims[0] * frequencies.dims[1] * 3 * sizeof(float);
  }

  bool LosslessMagnetic(BeamzNativeMovingWorkspace* workspace = nullptr) const {
    bool lossless = true;
    for (int component = 0; component < 3; ++component) {
      const auto& decay = packet.host[6 + component];
      const auto& drive = packet.host[9 + component];
      if (decay.descriptor.rank || drive.descriptor.rank) {
        lossless = false;
        continue;
      }
      if (!decay.Is(kBeamzF32, 0) || !drive.Is(kBeamzF32, 0) || !decay.data || !drive.data) {
        if (workspace) throw std::invalid_argument("moving requires FP32 H coefficients");
        return false;
      }
      float factor, source;
      std::memcpy(&factor, decay.data, sizeof(float));
      std::memcpy(&source, drive.data, sizeof(float));
      if (workspace) {
        if (!std::isfinite(factor) || !std::isfinite(source))
          throw std::invalid_argument("moving requires finite H coefficients");
        workspace->h_decay[component] = factor;
        workspace->h_source[component] = source;
      }
      lossless = lossless && factor == 1.f && !std::memcmp(packet.host[9].data, drive.data, sizeof(float));
    }
    return lossless;
  }

  bool SlabCompatible() const {
    if (!packet.attributes.cpml_enabled || cut[0] >= 0 || shape[0] > 128 ||
        shape[1] < 64 || shape[2] < 64 || shape[1] > 8 * 65535) return false;
    for (int component = 0; component < 3; ++component) {
      if (packet.inputs[packet.source + component * kSourceGroupBufferCount].dims[0]) return false;
      for (int i : {component, component + 3}) {
        const auto& value = packet.host[packet.electric + i];
        if (!value.Is(kBeamzF32, 3)) return false;
        for (int axis = 0; axis < 3; ++axis)
          if (value.descriptor.dims[axis] != packet.inputs[3 + component].dims[axis]) return false;
      }
    }
    return true;
  }

  bool CanRoll(int boundary_code) const {
    if (boundary_code != (packet.attributes.cpml_enabled ? 12 << 8 : 63) || tensor ||
        depth % (packet.host[packet.electric + 3].Is(kBeamzF32, 3) ? 4 : 8) ||
        *std::min_element(shape.begin(), shape.end()) < 24 || !LosslessMagnetic()) return false;
    if (packet.attributes.cpml_enabled) {
      for (int term = 0; term < 6; ++term)
        if (packet.inputs[kCpmlHPsiInputOffset + term].element_type != kBeamzF32 ||
            packet.inputs[kCpmlEPsiInputOffset + term].element_type != kBeamzF32) return false;
    }
    if (packet.host[packet.electric + 3].Is(kBeamzF32, 3)) return SlabCompatible();
    for (int component = 0; component < 3; ++component)
      if (!packet.host[packet.electric + 3 + component].Is(kBeamzS32, 2)) return false;
    return true;
  }

  bool CanPack(int boundary_code) const {
    const int width = widths[0].low;
    if (depth != beamz::cuda::packed::Depth || tensor || volumes || cut[0] >= 0 ||
        !packet.attributes.cpml_enabled || !beamz::cuda::packed::Supports(shape, width) ||
        boundary_code != (width << 8) || !LosslessMagnetic())
      return false;
    for (const auto& pair : widths) if (pair.low != width || pair.high != width) return false;
    for (int c = 0; c < int(kFieldCount); ++c) {
      const auto& field = packet.inputs[c];
      if (field.rank != 3 || field.element_type != kBeamzF32) return false;
      for (int a = 0; a < 3; ++a)
        if (field.dims[a] != int64_t(shape[a]) + BeamzYeeStagger(c, a)) return false;
    }
    for (int group = 0; group < int(kSourceGroupCount); ++group) {
      const int offset = packet.source + group * kSourceGroupBufferCount;
      if (packet.inputs[offset].dims[0] && !packet.host[offset + kSourceGroupStartsInput].data)
        throw std::invalid_argument("moving source starts missing");
    }
    for (int c = 0; c < 3; ++c)
      if (!packet.host[packet.electric + c + 3].Is(kBeamzS32, 2)) return false;
    for (int term = 0; term < 6; ++term)
      if (packet.inputs[kCpmlHPsiInputOffset + term].element_type != kBeamzF32 ||
          packet.inputs[kCpmlEPsiInputOffset + term].element_type != kBeamzF32) return false;
    // Two tangential differences share each axial profile. Validate
    // both phases and all three coefficients before sharing a load.
    for (int base : {13, int(kCpmlEInputOffset) + 7}) {
      constexpr int first[] = {0, 1, 1, 3, 3, 0};
      for (int t : {2, 4, 5}) for (int k = 0; k < 3; ++k) {
        const auto& a = packet.host[base + 3 * t + k];
        const auto& b = packet.host[base + 3 * first[t] + k];
        if (!a.data || !b.data || a.bytes != b.bytes || std::memcmp(a.data, b.data, a.bytes)) return false;
      }
    }
    return true;
  }

  void Record(int component, int interval, const HostBuffer& indices) {
    if (indices.bytes) {
      AppendMovingRecorderKeys(observation, packet.inputs.data(), component, indices);
      storage.effects += indices.bytes;
    } else {
      if (interval < 1) throw std::invalid_argument("invalid moving recorder cadence");
      volume_rate += 1.0 / interval;
      ++volumes;
    }
  }

  bool RecordVolume() const { return volumes && !RecordVolumesAtBoundaries(volume_rate, depth); }

  // Key validation is shared. Only wavefront and rolling schedules need
  // to enumerate legacy moving tiles and partition them into ranks.
  void PrepareEffects(size_t scatters) {
    using namespace beamz::cuda::moving;
    if (storage.effects) SortMovingKeys(observation);
    storage.samples = size_t(depth) * observation.keys.size() * sizeof(float);
    storage.effects += scatters * sizeof(Scatter) + (RecordVolume() ? volumes * sizeof(VolumeRecording) : 0);
  }

  BeamzNativeMovingPlan Build(const std::vector<beamz::cuda::moving::SourceCell>& cells,
                             bool rolling, unsigned neutral_faces) {
    const auto* fields = packet.inputs.data();
    const auto& keys = observation.keys;
    BeamzSourceGroupLaunch groups[kSourceGroupCount]{};
    const int32_t* starts[kSourceGroupCount]{};
    for (int group = 0; group < int(kSourceGroupCount); ++group) {
      const int offset = packet.source + group * kSourceGroupBufferCount;
      groups[group].coefficients = fields[offset];
      starts[group] = packet.host[offset + kSourceGroupStartsInput].Values<int32_t>();
    }
    if (rolling && (!cells.empty() || packet.host[packet.electric + 3].Is(kBeamzF32, 3)))
      source_z = MovingSourceZSpan(cells, groups, starts);
    return BeamzBuildNativeMovingPlan(fields, depth, {}, groups, starts, widths,
        bool(BEAMZ_CUDA_NATIVE_MOVING_POLICIES), cells, RecordVolume(), tensor, keys,
        neutral_faces & SyntheticFaces(cut));
  }

  template <bool Materialize> void PrepareObservations() {
    const auto* fields = packet.inputs.data();
    const auto& indices = fields[packet.monitor];
    const auto* host = packet.host.data() + packet.monitor;
    const auto& keys = observation.keys;
    width = BeamzMovingIndexWidth(BeamzDftNeighbors(indices), keys.size());
    storage.indices = width * (rows.empty() ? host->bytes / sizeof(int32_t) : size_t(rows.back()));
#if BEAMZ_CUDA_NATIVE_SPARSE_OBSERVATION
    if (!keys.empty()) sparse = BeamzBuildNativeMovingRowObservation<Materialize>(fields, keys);
    storage.lookup = sparse.device_bytes;
#endif
    if constexpr (Materialize) {
      const auto* counts = host[kMonitorCountsInput].Values<int32_t>();
      if (fields[packet.monitor + kMonitorFrequenciesInput].dims[1] >= beamz::cuda::temporal::kDftFrequencyBatch)
        for (int row = 0; row < packet.attributes.monitor_count; ++row)
          dft_tiles += beamz::cuda::temporal::DftWorkFor(counts[5 * row], counts[5 * row + 1]).blocks;
#if BEAMZ_CUDA_NATIVE_SPARSE_OBSERVATION
      if (!keys.empty()) {
        BeamzRemapNativeMovingRows(fields, indices, host->Values<int32_t>(), observation, sparse,
                                   rows, counts, packet.attributes.monitor_count, width);
        if (storage.indices != observation.remapped_indices.size() * sizeof(int32_t))
          throw std::logic_error("temporal gather allocation differs from plan");
      } else storage.indices = 0;
#else
      storage.indices = 0;
#endif
    }
  }

  size_t Wavefront(BeamzNativeMovingPlan& plan, BeamzNativeMovingMacroSlab& slab,
                   int macros, int raw_slots, int scheduling_sms, bool materialize,
                   int minimum_overlap = 0, size_t budget = SIZE_MAX) const {
    using namespace beamz::cuda::moving;
    const size_t faces = tensor ? 0 : FaceLines(plan.counts);
    const size_t slots = (plan.tile_ids.size() + faces) * macros;
    const size_t metadata = plan.metadata_bytes + faces * sizeof(int32_t);
    for (;; --raw_slots) {
      slab = BeamzBuildNativeMovingMacroSlab(plan, macros, raw_slots, materialize,
          observation.keys.empty() ? 0 : scheduling_sms, cut);
      if (materialize && !tensor) {
        BeamzColorMovingFaces(plan.slots, plan.counts, 0, -1, plan.max_frontier);
        BeamzColorMovingFaces(slab.slots, plan.counts, slab.macro_level_stride, cut[0], slab.max_frontier);
      }
      if (materialize && slab.slots.size() != slots)
        throw std::logic_error("temporal slot allocation differs from plan");
      plan.metadata_bytes = metadata + size_t(plan.epochs) * (slab.max_frontier - plan.max_frontier) * sizeof(uint64_t);
      plan.trail_floats = TrailOwners(slab.max_frontier, tensor) * ((tensor ? 9 : 6) * depth - 3) * plan.surface_points;
      const size_t bytes = plan.metadata_bytes + plan.trail_floats * sizeof(float) + slab.device_bytes() +
          slots * sizeof(int32_t) + storage.Observations(slab.observation_slots) + storage.phases + storage.effects;
      if (bytes <= budget || raw_slots == minimum_overlap) return bytes;
    }
  }
};

nb::dict MovingResourcePlan(nb::sequence inputs,int depth,int raw_slots,nb::sequence scatters,nb::sequence recorders,bool tensor,size_t budget,int minimum_overlap,int scheduling_sms,int macros,std::array<int,3> cut,int boundary_code,int rolling_band,bool packed_only){
  if(macros<2||macros>kSlabMacros||macros%2)throw std::invalid_argument("macro slab count must be even and within the compiled limit");
  if(minimum_overlap==0)minimum_overlap=raw_slots;
  if(minimum_overlap<2||minimum_overlap>raw_slots)throw std::invalid_argument("minimum macro overlap exceeds the requested overlap range");
  if(raw_slots<2||raw_slots>16)throw std::invalid_argument("raw bank count must be2..16");
  if(!beamz::cuda::moving::ValidDepth(depth))throw std::invalid_argument("temporal depth must be a multiple of four from 4 to 32");
  const auto numpy = nb::module_::import_("numpy");
  PreparedPacket packet{};
  packet.Read(inputs, numpy, true, true);
  const auto& host = packet.host;
  const auto& fields = packet.inputs;
  const bool cpml = packet.attributes.cpml_enabled;
  MovingPreparation prepared(packet, depth, tensor, cut);
  for (nb::handle entry : recorders) {
    const auto spec = nb::cast<nb::sequence>(entry);
    if (nb::len(spec) != 6) throw std::invalid_argument("invalid moving recorder descriptor");
    const auto indices = Describe(spec[3], numpy);
    prepared.Record(nb::cast<int>(spec[0]), indices.bytes ? 0 : nb::cast<int>(spec[1]), indices);
  }
  std::vector<beamz::cuda::moving::SourceCell> sparse;
  for(nb::handle entry:scatters){
    const auto spec=nb::cast<nb::sequence>(entry);
    if(nb::len(spec)!=6)throw std::invalid_argument("invalid moving sparse source descriptor");
    AppendMovingSourceCells(sparse,fields.data(),nb::cast<int>(spec[0]),nb::cast<int>(spec[1]),Describe(spec[2],numpy));
  }
  prepared.PrepareEffects(nb::len(scatters));
  prepared.PrepareObservations<false>();
  const auto& storage = prepared.storage;
  const auto& obs = prepared.observation;
  nb::dict r;
  if (packed_only) {
    if (!prepared.CanPack(boundary_code)) return r;
    const auto packed = beamz::cuda::packed::MakePlan(prepared.shape, prepared.widths[0].low, false);
    size_t state_bytes = 0;
    for (int c = 0; c < 6; ++c) state_bytes += host[c].bytes;
    for (int term = 0; term < kCpmlTermCount; ++term)
      state_bytes += host[kCpmlHPsiInputOffset + term].bytes + host[kCpmlEPsiInputOffset + term].bytes;
    r["packed_extra_bytes"] = storage.SingleSlot() + packed.Bytes() - state_bytes;
    r["observation_keys"] = obs.keys.size();
    return r;
  }

  const unsigned neutral = cpml && cut[0] >= 0 ? TransparentCpmlFaces(host.data(), boundary_code) : 0;
  auto p = prepared.Build(sparse, rolling_band != 0, neutral);
  decltype(sparse)().swap(sparse);
  BeamzCompactNativeMovingUniformTiles(p, false);
  const int scatter_sweep_planes = prepared.source_z[1] - prepared.source_z[0];
  BeamzNativeMovingMacroSlab slab;
  const size_t extra_bytes = prepared.Wavefront(p, slab, macros, raw_slots, scheduling_sms,
                                                false, minimum_overlap, budget);
  // A rolling band may spend one additional live frontier of field values.
  // The caller always caps the total against the available device memory.
  if(scatter_sweep_planes)r["scatter_sweep_planes"]=scatter_sweep_planes;
  r["field_frontier_bytes"]=tensor?0:size_t(slab.max_frontier)*(6*depth-3)*p.surface_points*sizeof(float);
  if(rolling_band){
    const bool layered = host[packet.electric+3].Is(kBeamzF32,3);
    if (!beamz::cuda::rolling::ValidBand(rolling_band, layered))
      throw std::invalid_argument("invalid CUDA rolling band");
    if (prepared.CanRoll(boundary_code) &&
        (host[packet.electric+3].Is(kBeamzS32,2) || (!nb::len(scatters) && !nb::len(recorders)))) {
      const auto bytes = [&](int band) {
        size_t size = storage.Rolling(p);
        if (!layered)
          size += beamz::cuda::rolling::MakePlan(prepared.shape, band, cut, 0, {}, depth, !cpml).mask_bytes;
        const int nz = prepared.shape[0];
        const int span = layered ? beamz::cuda::rolling::SlabSpan(nz, band) : beamz::cuda::rolling::BandSpan(nz, band);
        for (size_t index = 0; index < fields.size(); ++index)
          size += RollingGuardBytes(fields[index], index, span, nz, layered);
        return size;
      };
      nb::dict alternatives;
      if (layered) {
        // Include each distinct balanced span between the usual power-of-two
        // caps. The planner picks the widest affordable cap, including ties.
        const int nz = prepared.shape[0];
        for (int cap = 4; cap < std::min(nz, rolling_band); ++cap) {
          if ((cap & (cap - 1)) && beamz::cuda::rolling::SlabSpan(nz, cap) == cap)
            alternatives[nb::int_(cap)] = bytes(cap);
        }
      } else {
        for (int cap : beamz::cuda::rolling::NarrowBands)
          if (cap < rolling_band) alternatives[nb::int_(cap)] = bytes(cap);
      }
      for (int band = layered ? 4 : 32; band < rolling_band; band *= 2)
        alternatives[nb::int_(band)] = bytes(band);
      const auto preferred = bytes(rolling_band);
      alternatives[nb::int_(rolling_band)] = preferred;
      if (layered) {
        r["layered_band_bytes"] = alternatives;
      } else {
        r["rolling_extra_bytes"] = preferred;
        r["rolling_band_bytes"] = alternatives;
      }
    }
  }
  r["depth"]=depth;r["counts_zyx"]=nb::make_tuple(p.counts[0],p.counts[1],p.counts[2]);r["tile_count"]=p.tile_ids.size();r["rank_count"]=p.bulk_counts.size();r["max_frontier"]=slab.max_frontier;r["rank_frontier"]=p.max_frontier;r["raw_slots"]=slab.overlap_slots;r["observation_slots"]=obs.keys.empty()?0:slab.observation_slots;r["observation_end"]=slab.observation_end;r["macro_level_stride"]=slab.macro_level_stride;r["macro_levels"]=slab.level_count;r["epochs"]=p.epochs;r["surface_points"]=p.surface_points;r["trail_bytes"]=p.trail_floats*4;r["metadata_bytes"]=p.metadata_bytes;r["observation_bytes"]=storage.Observations(slab.observation_slots);r["observation_keys"]=obs.keys.size();r["direct_lookup_bytes"]=storage.lookup;r["extra_gpu_bytes"]=extra_bytes;r["temporal_dft_phase_bytes"]=storage.phases;r["macro_slab_count"]=macros;
  r["monitor_index_bytes"]=storage.indices;r["monitor_index_offsets_bytes"]=storage.offsets;
  std::vector<int64_t>policy_counts(6,0);
  for(size_t rank=0;rank<p.bulk_counts.size();++rank)if(!p.policy_offsets.empty())for(int policy=0;policy<6;++policy)policy_counts[policy]+=p.policy_offsets[7*rank+policy+1]-p.policy_offsets[7*rank+policy];
  r["policy_tile_counts"]=nb::cast(policy_counts);r["policy_host_bytes"]=(p.policy_offsets.size()+2*p.bulk_counts.size())*4;r["compact_noio_host_bytes"]=p.bulk_counts.size()*4;r["compact_observer_host_bytes"]=p.bulk_counts.size()*4;
  size_t bulk=0;for(int count:p.bulk_counts)bulk+=count;r["bulk_tile_count"]=bulk;return r;
}
#endif

// The prefix of every row is aligned, with its remainder packed after all
// prefixes. The logical field and its compact representation have equal size.
void CopyShardRows(const BeamzBuffer& field, void* dense, cudaMemcpyKind kind,
                   cudaStream_t stream, size_t first_row, size_t rows,
                   int source_device = -1, int destination_device = -1) {
  const size_t nx = field.dims[2], head = field.row_stride;
  const size_t total_rows = size_t(field.dims[0]) * field.dims[1];
  const size_t chunk = std::max(size_t(1), (64u << 20) / (nx * sizeof(float)));
  const bool upload = kind == cudaMemcpyHostToDevice;
  for (size_t row = 0; row < rows; row += chunk) {
    const size_t height = std::min(rows - row, chunk);
    for (int tail = 0; tail < 2; ++tail) {
      const size_t width = tail ? nx - head : head;
      if (!width) continue;
      auto* segment = static_cast<float*>(field.data) +
          (tail ? total_rows * head : 0) + (first_row + row) * width;
      auto* full = static_cast<float*>(dense) + row * nx + (tail ? head : 0);
      if (source_device != destination_device) {
        cudaMemcpy3DPeerParms p{};
        p.srcDevice = source_device;
        p.dstDevice = destination_device;
        p.srcPtr = {segment, width * 4, width * 4, height};
        p.dstPtr = {full, nx * 4, nx * 4, height};
        p.extent = {width * 4, height, 1};
        Check(cudaMemcpy3DPeerAsync(&p, stream), "copy compact peer face");
      } else {
        Check(cudaMemcpy2DAsync(upload ? segment : full, 4 * (upload ? width : nx),
                                upload ? full : segment, 4 * (upload ? nx : width),
                                4 * width, height, kind, stream), "copy compact field rows");
      }
    }
    if (kind != cudaMemcpyDeviceToDevice)
      Check(cudaStreamSynchronize(stream), "finish compact host transfer");
  }
}

void TransferField(const BeamzBuffer& field, const void* dense, size_t bytes,
                   cudaMemcpyKind kind, cudaStream_t stream, bool bounded = false) {
  auto* linear = static_cast<unsigned char*>(const_cast<void*>(dense));
  if (BeamzSplitRows(field)) {
    CopyShardRows(field, linear, kind, stream, 0, size_t(field.dims[0]) * field.dims[1]);
    return;
  }
  auto* resident = static_cast<unsigned char*>(field.data);
  const bool upload = kind == cudaMemcpyHostToDevice;
  const size_t limit = bounded ? 64u << 20 : bytes;
  for (size_t offset = 0; offset < bytes; offset += limit) {
    Check(cudaMemcpyAsync((upload ? resident : linear) + offset,
                          (upload ? linear : resident) + offset,
                          std::min(limit, bytes - offset), kind, stream), "transfer native buffer");
    if (bounded) Check(cudaStreamSynchronize(stream), "finish bounded native transfer");
  }
  if (bounded && !bytes && !upload) Check(cudaStreamSynchronize(stream), "finish empty native download");
}

void ReleaseMappedPages(nb::handle original, cudaStream_t stream) {
  const auto mode = nb::getattr(original, "mode", nb::none());
  if (!nb::isinstance<nb::str>(mode) || nb::cast<std::string>(mode) != "r") return;
  const auto mapping = nb::getattr(original, "_mmap", nb::none());
  if (!nb::hasattr(mapping, "madvise")) return;
  const auto mmap = nb::module_::import_("mmap");
  if (nb::hasattr(mmap, "MADV_DONTNEED")) {
    Check(cudaStreamSynchronize(stream), "finish bounded mapped input upload");
    mapping.attr("madvise")(mmap.attr("MADV_DONTNEED"));
  }
}

class NativeSession {
  struct PartitionRun {
    DeviceScope restore;
    std::vector<NativeSession*> ranks;
    std::vector<std::unique_lock<std::mutex>> locks;
    int steps;

    PartitionRun(nb::sequence owners, int count) : steps(count) {
      for (auto owner : owners) ranks.push_back(nb::cast<NativeSession*>(owner));
      auto ordered = ranks;
      std::sort(ordered.begin(), ordered.end(), std::less<NativeSession*>{});
      if (std::adjacent_find(ordered.begin(), ordered.end()) != ordered.end())
        throw std::invalid_argument("each shard needs independent field ownership");
      for (auto* rank : ordered) {
        if (!rank) throw std::invalid_argument("expected a native session for each partition");
        locks.push_back(rank->LockOpen());
      }
      for (auto* rank : ranks)
        if (rank->step_ != ranks.front()->step_ || rank->elapsed_ != ranks.front()->elapsed_ ||
            int64_t(std::max(rank->step_, rank->elapsed_)) + steps > INT32_MAX)
          throw std::invalid_argument("shards must have synchronized int32 clocks");
    }

    void EnablePeers() const {
      for (size_t rank = 1; rank < ranks.size(); ++rank)
        EnablePeerPair(ranks[rank - 1]->device_, ranks[rank]->device_);
    }

    template <typename Execute>
    double Run(Execute execute) const {
      const auto started = std::chrono::steady_clock::now();
      nb::gil_scoped_release release;
      const int initial_step = ranks.front()->step_;
      try {
        execute();
      } catch (...) {
        for (auto* rank : ranks) {
          rank->step_ = initial_step;
          if (cudaSetDevice(rank->device_) != cudaSuccess) continue;
          if (rank->mstep_) cudaDeviceSynchronize();
          else cudaStreamSynchronize(rank->stream_.value);
        }
        throw;
      }
      for (auto* rank : ranks) {
        rank->step_ = initial_step + steps;
        rank->elapsed_ += steps;
        rank->last_nsteps_ = steps;
        ++rank->runs_;
      }
      return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }
  };

 public:
  NativeSession(nb::sequence inputs, nb::dict attributes, bool preserve_inputs,
                std::string kind, bool initialize_scratch)
      : packet_{Attributes(attributes)}, preserve_(preserve_inputs),
        mstep_(kind == "mstep"), generated_(kind == "generated" || kind == "sharded"),
        shard_layout_(kind == "sharded"),
        numpy_(nb::module_::import_("numpy")) {
    moving_macros_=AttributeInt(attributes,"moving_macros",kSlabMacros);
    if(moving_macros_<2||moving_macros_>kSlabMacros||moving_macros_%2)
      throw std::invalid_argument("invalid temporal macro count");
    allow_peer_packets_=AttributeInt(attributes,"allow_peer_packets",1)!=0;
    rolling_band_=AttributeInt(attributes,"rolling_band",0);
    packed_enabled_ = AttributeInt(attributes, "packed_temporal", 0) != 0;
    packed_mirror_ = AttributeInt(attributes, "packed_mirror", 0) != 0;
    packed_sparse_ = AttributeInt(attributes, "packed_sparse", 0) != 0;
    packed_monitor_steps_ = AttributeInt(attributes, "packed_monitor_steps", 0);
    if (packed_enabled_ && (!mstep_ || rolling_band_ || packet_.attributes.metric_kind ||
                            !packet_.attributes.cpml_enabled))
      throw std::invalid_argument("invalid packed temporal storage contract");
    if(rolling_band_&&(!BEAMZ_CUDA_NATIVE_MOVING||!mstep_||packet_.attributes.metric_kind||
       packet_.attributes.boundary_code!=(packet_.attributes.cpml_enabled ? 12<<8 : 63)))
      throw std::invalid_argument("invalid rolling CUDA storage contract");
    clamp_source_tails_ = AttributeInt(attributes, "clamp_source_tails", 0) != 0;
    (void)initialize_scratch; // Compatibility argument; unused workspace stays deferred.
    if (shard_layout_ && preserve_) throw std::invalid_argument("sharded layout requires owned fields");
    if (!mstep_ && !generated_ && kind != "program")
      throw std::invalid_argument("kind must be mstep, program, generated or sharded");
    if (mstep_ && (AttributeInt(attributes, "temporal_steps", 2) != 2 ||
        AttributeInt(attributes, "program_layout", 0) != 0))
      throw std::invalid_argument("mstep requires the Cartesian two-step layout");
    packet_.Read(inputs, numpy_, mstep_, false,
                 kind == "generated" && AttributeInt(attributes, "affine_dft", 0));
    if (rolling_band_ && !beamz::cuda::rolling::ValidBand(
        rolling_band_, packet_.host[packet_.electric+3].Is(kBeamzF32,3)))
      throw std::invalid_argument("invalid CUDA rolling band");
    PrepareBuffers(AttributeInt(attributes, "layered_material", 0) != 0);
    step_ = initial_step_;
    elapsed_ = initial_elapsed_;
    outputs_.reserve(packet_.aliases.size());
    for (int index : packet_.aliases) outputs_.push_back(packet_.inputs[index]);
    launch_.Bind(packet_.attributes, packet_.inputs.data(), outputs_.data());
    const int correction_bytes = AttributeInt(attributes, "dft_compensation_bytes", 0);
    if (correction_bytes) {
      auto& monitors = launch_.monitors;
      if (correction_bytes < 0 || !launch_.program.monitors ||
          monitors.frequencies.dims[1] >= beamz::cuda::temporal::kDftFrequencyBatch ||
          monitors.dft_re.dims[0] != monitors.dft_im.dims[0] ||
          correction_bytes != 8LL * monitors.dft_re.dims[0])
        throw std::invalid_argument("invalid DFT compensation size");
      monitors.compensation = allocations_.Allocate<float>(correction_bytes / sizeof(float));
      ClearDftCompensation();
      resident_bytes_ += correction_bytes;
    }
    const int window_bytes = AttributeInt(attributes, "affine_dft_window_bytes", 0);
    if (window_bytes) {
      auto& monitors = launch_.monitors;
      const auto& window = packet_.window;
      const int64_t phases = monitors.monitor_count * monitors.frequencies.dims[1];
      if (!window.stride || phases <= 0 || phases > INT_MAX / (3 * kAffineDftDepth) ||
          window_bytes != 4LL * kAffineDftDepth * (window.stride + 3 * phases))
        throw std::invalid_argument("invalid affine DFT window size");
      monitors.window = window;
      monitors.window.data = allocations_.Allocate<float>(window_bytes / sizeof(float));
      resident_bytes_ += window_bytes;
    }
    UpdateClocks(0);
    stream_.Finish("finish native preparation");
#if BEAMZ_CUDA_NATIVE_MOVING
    RetireUploadedHostArrays();
#endif
  }


  ~NativeSession(){
    if(closed_)return;
    int previous;
    if(cudaGetDevice(&previous)!=cudaSuccess||cudaSetDevice(device_)!=cudaSuccess)return;
    if(cudaStreamSynchronize(stream_.value)==cudaSuccess)
      BeamzReleaseStreamGraphs(device_,stream_.value);
#if BEAMZ_CUDA_NATIVE_MOVING_PARALLEL_POLICIES
    if (policies_) for (const auto& policy : *policies_) cudaStreamSynchronize(policy.stream.value);
#endif
    cudaSetDevice(previous);
  }

  void Reset() {
    auto guard = LockOpen();
    nb::gil_scoped_release release;
    stream_.Finish("synchronize before reset");
    RestoreInitial();
    UpdateClocks(0);
    stream_.Finish("finish native reset");
  }

  void ConfigureShard(nb::sequence geometries, std::array<int,2> neighbors) {
    auto guard = LockOpen();
    if (mstep_ || preserve_ || shard_ || nb::len(geometries) != 2)
      throw std::invalid_argument("shards require a fresh private ordinary session");
    DeviceScope device_scope;
    Check(cudaSetDevice(device_), "select shard allocation device");
    auto shard = std::make_unique<ShardResources>();
    shard->neighbors = neighbors;
    shard->storage.stream = stream_.value;
    std::array<bool,2> stage{};
    for (int side = 0; side < 2; ++side) {
      const int peer = neighbors[side];
      if (peer < -2) throw std::invalid_argument("invalid shard neighbor ordinal");
      stage[side] = peer == -2 || (peer >= 0 && !HasDirectExchange(device_,peer));
    }
    for (int phase = 0; phase < 2; ++phase) {
      const auto host = Describe(geometries[phase], numpy_);
      const auto& shape = host.descriptor;
      if (!host.Is(kBeamzS32, 2) ||
          shape.dims[0] != 9 || shape.dims[1] != 3 || !host.data)
        throw std::invalid_argument("shard geometry must be a 9 x 3 int32 array");
      const auto* geometry = host.Values<int32_t>();
      if (geometry[0] < 0 || geometry[0] > 2 || geometry[1] < 0 || geometry[2] != 0 ||
          (phase && (geometry[0] != shard->axis || geometry[1] != shard->origin)))
        throw std::invalid_argument("invalid owned shard coordinates");
      shard->axis = geometry[0];
      shard->origin = geometry[1];
      auto& local = shard->phases[phase];
      std::copy_n(geometry, local.host_geometry.size(), local.host_geometry.begin());
      for (int index = 0; index < 6; ++index) {
        const auto& field = outputs_[(phase * 3 + index) % 6];
        for (int d = 0; d < 3; ++d) {
          const auto logical = geometry[3 + index * 3 + d];
          if (field.dims[d] < 1 ||
              (d != shard->axis && field.dims[d] != logical) ||
              (d == shard->axis && shard->origin + field.dims[d] > logical))
            throw std::invalid_argument("owned field does not fit its global Yee support");
        }
      }
      if (packet_.attributes.cpml_enabled) {
        const auto* terms = packet_.CpmlTerms(phase, "invalid packed shard CPML metadata");
        for (int term = 0; term < 6; ++term) {
          const int axis = terms[5 * term + 1];
          if (axis < 0 || axis > 2) throw std::invalid_argument("invalid shard CPML axis");
          const int component = term / 2;
          const auto& psi = outputs_[kFieldCount + phase * kCpmlTermCount + term];
          const auto& target = outputs_[phase * 3 + component];
          const int stop = geometry[3 + component * 3 + axis];
          const int low = terms[5 * term + 2], high = terms[5 * term + 3];
          const int base = geometry[21 + term];
          const int begin = axis == shard->axis ? shard->origin : 0;
          const int end = begin + int(target.dims[axis]);
          if (low < 0 || high < 0 || low + int64_t(high) > stop || base < 0)
            throw std::invalid_argument("invalid shard CPML geometry");
          const auto covers = [&](int from, int to, int shift) {
            const int start = std::max(begin, from), finish = std::min(end, to);
            return start >= finish || (base <= start + shift &&
                finish + shift <= base + psi.dims[axis]);
          };
          if (!covers(0, low, 0) || !covers(stop - high, stop, low + high - stop))
            throw std::invalid_argument("owned CPML storage misses active recurrence entries");
          for (int d = 0; d < 3; ++d)
            if (d != axis && psi.dims[d] != target.dims[d])
              throw std::invalid_argument("shard CPML transverse dimensions differ from its field");
        }
      }
      local.geometry = shard->storage(host);
      for (int component = 0; component < 3; ++component) {
        const auto& field = outputs_[(1 - phase) * 3 + component];
        auto face = field;
        face.dims[shard->axis] = 1;
        BeamzDenseStrides(face);
        const size_t bytes = size_t(face.dims[0]) * face.plane_stride * sizeof(float);
        const bool exchanged = component != 2 - shard->axis;
        if (exchanged && stage[1-phase]) face.data = shard->storage(nullptr, bytes);
        if (exchanged && shard->axis != 0 && stage[phase])
          local.send[component] = shard->storage(nullptr, bytes);
        local.faces[2 * component] = local.faces[2 * component + 1] = face;
      }
    }
    stream_.Finish("finish shard preparation");
    resident_bytes_ += shard->storage.bytes;
    shard_ = std::move(shard);
  }

  static double RunSharded(nb::sequence owners, int steps) {
    if (steps < 1 || nb::len(owners) < 2)
      throw std::invalid_argument("sharded CUDA requires at least two partitions and one step");
    PartitionRun run(owners, steps);
    const auto& shards = run.ranks;
    struct Rank {
      BeamzLaunch magnetic, electric, source;
      const Event* copied[2]{};
    };
    std::vector<Rank> launches(shards.size());
    std::vector<size_t> pre_electric;
    const int axis = shards.front()->shard_ ? shards.front()->shard_->axis : -1;
    int origin = 0;
    for (size_t rank = 0; rank < shards.size(); ++rank) {
      auto& shard = *shards[rank];
      if (axis < 0 || !shard.shard_ || shard.shard_->axis != axis || shard.shard_->origin != origin)
        throw std::invalid_argument("shards must have adjacent ownership");
      for (int field = 0; field < int(kFieldCount); ++field)
        if (shard.outputs_[field].dims[axis] > INT32_MAX - origin)
          throw std::invalid_argument("shard extents exceed int32");
      for (int side = 0; side < 2; ++side) {
        const int peer = int(rank) + 2*side - 1;
        const int actual = peer >= 0 && peer < int(shards.size()) ? shards[peer]->device_ : -1;
        const int expected = shard.shard_->neighbors[side];
        if (expected != -2 && expected != actual)
          throw std::invalid_argument("shard neighbor differs from prepared transfer route");
      }
      origin += int(shard.outputs_[0].dims[axis]);
      const auto& program = shard.launch_.program;
      auto& local_rank = launches[rank];
      if (std::any_of(program.source_groups, program.source_groups + 3,
                      [](const auto& group) { return group.coefficients.dims[0] != 0; }))
        pre_electric.push_back(rank);
      for (int phase = 0; phase < 2; ++phase) {
        auto& launch = phase ? local_rank.electric : local_rank.magnetic;
        launch = phase ? program.e_ab : program.h_ab;
        const auto& local = shard.shard_->phases[phase];
        launch.shard_geometry = local.geometry;
        std::copy_n(local.faces, 6, launch.shard_halos);
        if (!BeamzValidateNativeShard(launch))
          throw std::invalid_argument("invalid prepared shard phase");
      }
      if (int64_t(shard.step_) + steps > shard.packet_.waveform_limit)
        throw std::invalid_argument("sharded execution exceeds prepared source waveforms");
    }
    run.EnablePeers();
    struct Plane {
      BeamzBuffer field, packed;
      void* target;
      size_t bytes;
      int plane;
    };
    struct Link {
      NativeSession &sender, &receiver;
      std::vector<Plane> planes;
    };
    std::vector<Link> links[2];
    for (size_t edge = 0; edge + 1 < shards.size(); ++edge) {
      const auto& low = *shards[edge];
      const auto& high = *shards[edge + 1];
      const bool prepared = low.shard_->neighbors[1] >= 0 || high.shard_->neighbors[0] >= 0;
      const bool direct = (prepared || (low.shard_layout_ && high.shard_layout_)) &&
                          HasDirectExchange(low.device_, high.device_);
      for (int phase = 0; phase < 2; ++phase) {
        const size_t from = edge + 1 - phase, to = edge + phase;
        auto& link = links[phase].emplace_back(Link{*shards[from], *shards[to], {}});
        auto& launch = phase ? launches[to].electric : launches[to].magnetic;
        const auto& outgoing = link.sender.shard_->phases[phase];
        const auto& incoming = link.receiver.shard_->phases[phase];
        if (!direct) launches[from].copied[phase] = &incoming.copied;
        for (int component = 0; component < 3; ++component) {
          auto field = link.sender.outputs_[(1 - phase) * 3 + component];
          const int plane = phase ? int(field.dims[axis]) - 1 : 0;
          if (direct) {
            field.rank = 4;
            field.dims[3] = plane;
            launch.shard_halos[2 * component + 1 - phase] = field;
          } else if (component != 2 - axis) {
            auto packed = outgoing.faces[2 * component];
            const auto& target = incoming.faces[2 * component];
            const size_t bytes = size_t(packed.dims[0]) * packed.plane_stride * sizeof(float);
            if (bytes != size_t(target.dims[0]) * target.plane_stride * sizeof(float))
              throw std::invalid_argument("shard peer faces have different sizes");
            packed.data = axis ? outgoing.send[component] : static_cast<char*>(field.data) + plane * bytes;
            link.planes.push_back({field, packed, target.data, bytes, plane});
          }
        }
      }
    }
    for (size_t rank = 0; rank < shards.size(); ++rank) {
      auto& source = launches[rank].source;
      source = launches[rank].magnetic;
      if (rank) source.metallic_edges &= ~(1 << (2 * axis));
      if (rank + 1 < shards.size()) source.metallic_edges &= ~(1 << (2 * axis + 1));
    }
    const auto inject = [&](size_t rank, int timing, int step) {
      const auto& local = launches[rank];
      const auto& program = shards[rank]->launch_.program;
      Check(BeamzEnqueueSourcePhase(shards[rank]->stream_.value, timing ? local.source : local.magnetic,
            local.electric, program.source_groups, program.source_group_count, timing, step),
            timing ? "inject source on owned cells" : "inject pre-electric source on owned cells");
    };
    return run.Run([&] {
      for (int step = 0; step < steps; ++step) {
        for (size_t rank : pre_electric) {
          Check(cudaSetDevice(shards[rank]->device_), "select pre-electric source device");
          inject(rank, 0, step);
        }
        for (int phase = 0; phase < 2; ++phase) {
          for (const auto& link : links[phase]) {
            Check(cudaSetDevice(link.sender.device_), "select halo packing device");
            const auto stream = link.sender.stream_.value;
            if (axis) for (const auto& face : link.planes)
              Check(BeamzEnqueueShardFace(stream, face.field, face.packed, axis, face.plane), "pack outgoing halo");
            link.sender.shard_->phases[phase].packed.Record(stream, "record outgoing halo");
          }
          for (const auto& link : links[phase]) {
            const int from = link.sender.device_, to = link.receiver.device_;
            Check(cudaSetDevice(to), "select halo receiving device");
            const auto stream = link.receiver.stream_.value;
            link.sender.shard_->phases[phase].packed.Wait(stream, "wait for outgoing halo");
            if (link.planes.empty()) continue;
            for (const auto& face : link.planes) {
              if (!axis && BeamzSplitRows(face.field)) {
                const size_t rows = face.field.dims[1];
                CopyShardRows(face.field, face.target, cudaMemcpyDeviceToDevice, stream,
                              face.plane * rows, rows, from, to);
              } else {
                Check(from == to
                    ? cudaMemcpyAsync(face.target, face.packed.data, face.bytes, cudaMemcpyDeviceToDevice, stream)
                    : cudaMemcpyPeerAsync(face.target, to, face.packed.data, from, face.bytes, stream), "copy halo face");
              }
            }
            link.receiver.shard_->phases[phase].copied.Record(stream, "record halo receipt");
          }
          for (size_t rank = 0; rank < shards.size(); ++rank) {
            const auto& shard = *shards[rank];
            const auto& local = launches[rank];
            const auto stream = shard.stream_.value;
            Check(cudaSetDevice(shard.device_), "select sharded Yee update device");
            const auto* geometry = shard.shard_->phases[phase].host_geometry.data();
            Check(static_cast<cudaError_t>(BeamzEnqueueNativeShard(stream,
                  phase ? local.electric : local.magnetic, geometry)), "advance owned Yee fields");
            if (local.copied[phase]) local.copied[phase]->Wait(stream, "retain halo until its copy completes");
            inject(rank, phase + 1, step);
            const auto* monitors = shard.launch_.program.monitors;
            if (phase && monitors)
              Check(BeamzEnqueueDftGroups(stream, local.magnetic, local.electric, *monitors, step),
                    "acquire sharded DFT rows");
          }
        }
      }
      for (auto* shard : shards) {
        Check(cudaSetDevice(shard->device_), "select sharded clock device");
        shard->UpdateClocks(steps);
        shard->stream_.Finish("finish sharded solve");
      }
    });
  }

  void RestoreState(nb::sequence values, float origin, int step, int elapsed) {
    auto guard = LockOpen();
    if (preserve_ || !std::isfinite(origin) || step < 0 || elapsed < 0 || elapsed > step)
      throw std::invalid_argument("invalid native continuation clocks or ownership");
    // The persistent inputs are ordered as fields, CPML terms, DFT rows, then
    // clocks. Validate every leaf before touching the resident state.
    if (nb::len(values) != packet_.state.size() - 3)
      throw std::invalid_argument("native continuation has the wrong number of state buffers");
    std::vector<HostBuffer> checkpoint;
    checkpoint.reserve(nb::len(values));
    const int clock = packet_.monitor + kMonitorTimeInput;
    for (size_t leaf = 0; leaf < nb::len(values); ++leaf) {
      auto value = Describe(values[leaf], numpy_);
      if (!value.Matches(packet_.host[packet_.state[leaf]]))
        throw std::invalid_argument("native continuation dtype/shape differs from the prepared state");
      checkpoint.push_back(std::move(value));
    }

    nb::gil_scoped_release release;
    last_nsteps_ = 0;
    packed_restored_ = true;
    ClearDftCompensation();
    for (size_t leaf = 0; leaf < checkpoint.size(); ++leaf)
      RestoreBuffer(packet_.state[leaf], &checkpoint[leaf]);
    stream_.Upload(packet_.inputs[clock].data, origin, "restore observation origin");
    stream_.Upload(packet_.inputs[clock + 1].data, step, "restore absolute step");
    stream_.Upload(packet_.inputs[clock + 2].data, elapsed, "restore observation step");
    step_ = step; elapsed_ = elapsed;
    UpdateClocks(0);
    stream_.Finish("finish continuation restore");
#if BEAMZ_CUDA_NATIVE_MOVING
    // An arbitrary checkpoint can contain energy outside the source box.
    // Previously captured launches carry the old bounds by value.
    restored_ = true;
    if (rolling_plan_ && rolling_plan_->support.guard) {
      rolling_plan_->support = {};
      BeamzReleaseStreamGraphs(device_, stream_.value);
    }
#endif
  }

  nb::dict Run(int nsteps) {
    if (nsteps < 0) nsteps = packet_.attributes.nsteps;
    return RunSchedule({nsteps});
  }

  nb::dict RunSchedule(const std::vector<int>& chunks) {
    if(mstep_)throw std::invalid_argument("One-bank temporal sessions require run_moving; ordinary execution uses kind=generated or program");
    auto guard = LockOpen();
    if (shard_ || shard_layout_) throw std::invalid_argument("owned shards must be advanced together");
    if (chunks.empty()) throw std::invalid_argument("native schedule cannot be empty");
    int64_t total_steps = 0;
    for (int count : chunks) {
      if (count < 1) throw std::invalid_argument("native chunk steps must be positive");
      if (!recordings_.empty() && count > recording_chunk_steps_)
        throw std::invalid_argument("native recorder chunk exceeds staging capacity");
      total_steps += count;
      if (total_steps > INT32_MAX) throw std::invalid_argument("native schedule exceeds int32");
    }
    CheckHorizon(total_steps);
    return RunChunks(chunks, int(total_steps), nullptr, [&](const BeamzProgramLaunch& program) {
      Check(static_cast<cudaError_t>(LaunchOrdinary(program)), "execute native program");
    });
  }

  nb::dict ConfigureDiagnostics(nb::sequence specifications, nb::sequence axes,
                                double domain_measure, std::array<int, 3> owned, nb::sequence interpolation) {
    auto guard = LockOpen();
    const size_t terms = nb::len(specifications);
    if ((terms != 6 && (terms != 9 || !tensor_enabled_)) || nb::len(axes) != terms ||
        !std::isfinite(domain_measure) || domain_measure <= 0)
      throw std::invalid_argument("diagnostics require six field materials, optional tensor terms, and a positive domain measure");
    DeviceUploads upload{stream_.value};
    std::vector<BeamzDiagnosticMaterial> materials(terms);
    auto nodes = outputs_[3];
    if (terms == 9) {
      ++nodes.dims[2];
      for (int component = 0; component < 3; ++component)
        for (int axis = 0; axis < 3; ++axis)
          if (outputs_[3 + component].dims[axis] != nodes.dims[axis] - (axis == 2 - component))
            throw std::invalid_argument("tensor diagnostics require complete Yee supports");
    }
    const size_t interpolation_count = nb::len(interpolation);
    if (interpolation_count && (interpolation_count != 3 || terms != 9))
      throw std::invalid_argument("tensor diagnostic interpolation requires three width arrays");
    const int cut_axis = owned[0];
    if (cut_axis < -1 || cut_axis > 2 ||
        (cut_axis >= 0 && (terms != 6 || owned[1] < 0 || (owned[2] != -1 && owned[2] <= owned[1]))))
      throw std::invalid_argument("invalid diagnostics ownership interval");
    const auto upload_width = [&](nb::handle value, int64_t count, bool interpolate) {
      const auto width = DiagnosticArray(value, numpy_, "float64");
      const auto* values = width.Values<double>();
      if (width.bytes / sizeof(double) != size_t(count))
        throw std::invalid_argument(interpolate ? "invalid tensor diagnostic interpolation widths" :
                                                "diagnostic width length differs from field support");
      const bool allow_zero = interpolation_count && !interpolate;
      for (int64_t index = 0; index < count; ++index)
        if (!std::isfinite(values[index]) || (allow_zero ? values[index] < 0 : values[index] <= 0))
          throw std::invalid_argument(interpolate ? "invalid tensor diagnostic interpolation widths" :
                                                  "invalid diagnostic integration width");
      return static_cast<const double*>(upload(width, false).data);
    };
    for (size_t component = 0; component < terms; ++component) {
      auto field = component < 6 ? outputs_[component] : nodes;
      if (cut_axis >= 0) {
        const int64_t end = owned[2] < 0 ? field.dims[cut_axis] : owned[2];
        if (end > field.dims[cut_axis] || end <= owned[1])
          throw std::invalid_argument("diagnostics ownership exceeds field support");
        field.dims[cut_axis] = end - owned[1];
      }
      if (field.rank != 3 || field.element_type != kBeamzF32)
        throw std::invalid_argument("diagnostics require rank-three FP32 fields");
      const int64_t count = field.dims[0] * field.dims[1] * field.dims[2];
      if (count < 1 || count > INT32_MAX)
        throw std::invalid_argument("diagnostic field size must fit positive int32 indexing");
      const auto spec = nb::cast<nb::dict>(specifications[component]);
      if (!spec.contains("values") || !spec.contains("ends"))
        throw std::invalid_argument("diagnostic material requires values and ends");
      const auto values = DiagnosticArray(spec["values"], numpy_, "float32");
      const auto ends = DiagnosticArray(spec["ends"], numpy_, "int32");
      const size_t size = values.bytes / sizeof(float);
      if (!size || size > INT32_MAX)
        throw std::invalid_argument("diagnostic material size is out of range");
      const auto* host_values = static_cast<const float*>(values.data);
      for (size_t index = 0; index < size; ++index)
        if (!std::isfinite(host_values[index]))
          throw std::invalid_argument("diagnostic materials must be finite");
      auto& material = materials[component]; material.count = int(size);
      if (ends.bytes) {
        if (ends.bytes / sizeof(int32_t) != size)
          throw std::invalid_argument("diagnostic RLE values/ends size differs");
        CheckOffsets(ends, count, "diagnostic RLE ends must increase within the field",
                     "diagnostic RLE must cover the full field");
        material.encoding = 2;
      } else if (size == 1) material.encoding = 0;
      else if (int64_t(size) == count) material.encoding = 1;
      else throw std::invalid_argument("diagnostic material is neither scalar, dense nor complete RLE");
      material.values = static_cast<const float*>(upload(values, false).data);
      material.ends = static_cast<const int32_t*>(upload(ends, false).data);
      const auto widths = nb::cast<nb::sequence>(axes[component]);
      if (nb::len(widths) != 3)
        throw std::invalid_argument("diagnostic axes require z, y, x widths");
      for (int axis = 0; axis < 3; ++axis)
        material.widths[axis] = upload_width(widths[axis], field.dims[axis], false);
    }
    std::array<const double*, 3> interpolation_widths;
    for (int component = 0; component < 3; ++component) {
      const int axis = 2 - component;
      interpolation_widths[component] = interpolation_count
          ? upload_width(interpolation[component], outputs_[3 + component].dims[axis], true)
          : materials[3 + component].widths[axis];
    }
    auto* partials = upload.Allocate<BeamzDiagnosticPartial>(terms * kBeamzDiagnosticBlocks);
    stream_.Finish("finish diagnostic preparation");
    resident_bytes_ = resident_bytes_ - diagnostics_.bytes + upload.bytes;
    diagnostic_domain_measure_ = domain_measure;
    diagnostic_materials_ = std::move(materials);
    diagnostic_ownership_ = owned;
    diagnostic_interpolation_ = interpolation_widths;
    diagnostics_ = std::move(upload);
    diagnostic_partials_ = partials;
    nb::dict result; result["gpu_bytes"] = diagnostics_.bytes; return result;
  }

  size_t ConfigureEffects(nb::sequence tensor, nb::sequence scatters,
                          nb::sequence recorders, int chunk_steps, bool gather_at_boundaries=false) {
    auto guard = LockOpen();
    if (layered_savings_ && nb::len(tensor))
      throw std::invalid_argument("layered electric materials require diagonal coefficients");
    if (runs_ || tensor_enabled_ || !effects_.allocations.empty())
      throw std::invalid_argument("effects are configured once on a supported unused session");
    if (gather_at_boundaries && (!mstep_ || !rolling_band_))
      throw std::invalid_argument("boundary sampling requires rolling CUDA");
    if (chunk_steps < 1 || chunk_steps > 256)
      throw std::invalid_argument("invalid native effect chunk capacity");
    DeviceUploads upload{stream_.value};
    std::vector<BeamzNativeScatter> scatter_plans;
    std::vector<NativeRecording> recordings;
#if BEAMZ_CUDA_NATIVE_MOVING
    std::vector<beamz::cuda::moving::SourceCell> source_cells;
#endif
    BeamzTensorLaunch tensor_plan{};
    auto count_field = [&](int component) {
      const auto& field = packet_.inputs.at(component);
      if (field.rank != 3 || field.element_type != kBeamzF32)
        throw std::invalid_argument("native effects require rank-three FP32 fields");
      return field.dims[0] * field.dims[1] * field.dims[2];
    };
    auto checked_indices = [](const HostBuffer& host, int64_t count) {
      if (host.descriptor.element_type != kBeamzS32 || host.literal_zero)
        throw std::invalid_argument("effect gathers require int32 indices");
      const auto* indices = static_cast<const int32_t*>(host.data);
      for (size_t i = 0; i < host.bytes / sizeof(int32_t); ++i)
        if (indices[i] < 0 || indices[i] >= count)
          throw std::invalid_argument("effect gather index exceeds its field");
    };
    const auto tensor_size = nb::len(tensor);
    if (tensor_size) {
      if (tensor_size != kTensorInputCount)
        throw std::invalid_argument("native tensor effect requires eight descriptors");
      BeamzBuffer buffers[kTensorInputCount];
      for (size_t index = 0; index < tensor_size; ++index) buffers[index] = upload(Describe(tensor[index], numpy_));
      tensor_plan = BeamzTensor(buffers, buffers + 5);
    }
    for (nb::handle entry : scatters) {
      const auto spec = nb::cast<nb::sequence>(entry);
      if (nb::len(spec) != 6)
        throw std::invalid_argument("invalid native scatter descriptor");
      const int timing = nb::cast<int>(spec[0]), component = nb::cast<int>(spec[1]);
      if (timing < 0 || timing > 2 || component < 0 || component > 2)
        throw std::invalid_argument("invalid native scatter timing/component");
      const auto indices = Describe(spec[2], numpy_);
      const auto ends = Describe(spec[3], numpy_);
      const auto coefficients = Describe(spec[4], numpy_);
      const auto waveform = Describe(spec[5], numpy_);
      checked_indices(indices, count_field((timing == 1 ? 0 : 3) + component));
      const auto n = indices.descriptor.dims[0], ncoeff = coefficients.descriptor.dims[0];
      if (indices.descriptor.rank != 1 || !n || !ends.Is(kBeamzS32, 1) ||
          !coefficients.Is(kBeamzF32, 1) || !waveform.Is(kBeamzF32, 1) ||
          !waveform.bytes || waveform.literal_zero || coefficients.literal_zero ||
          (ends.bytes ? ends.descriptor.dims[0] != n || ends.literal_zero : ncoeff != n))
        throw std::invalid_argument("invalid native scatter shape/type");
      const auto* cells = indices.Values<int32_t>();
      for (int64_t i = 1; i < n; ++i)
        if (cells[i - 1] >= cells[i])
          throw std::invalid_argument("native scatter cells must be distinct and ordered");
      if (ends.bytes) CheckOffsets(ends, ncoeff, "invalid native scatter offsets", "native scatter offsets are incomplete");
#if BEAMZ_CUDA_NATIVE_MOVING
      if(mstep_)AppendMovingSourceCells(source_cells,packet_.inputs.data(),timing,component,indices);
#endif
      scatter_plans.push_back({upload(indices), upload(ends), upload(coefficients),
                               upload(waveform), timing, component});
    }
    for (nb::handle entry : recorders) {
      const auto spec = nb::cast<nb::sequence>(entry);
      if (nb::len(spec) != 6)
        throw std::invalid_argument("invalid native recorder descriptor");
      const int component = nb::cast<int>(spec[0]), interval = nb::cast<int>(spec[1]);
      const float sign = nb::cast<float>(spec[2]);
      if (component < 0 || component > 5 || interval < 1 || std::abs(sign) != 1)
        throw std::invalid_argument("invalid native recorder component/cadence");
      auto indices = Describe(spec[3], numpy_);
      const auto weights = Describe(spec[4], numpy_);
      checked_indices(indices, count_field(component));
      // The host history can exceed int32 total elements. Only a bounded
      // interval of history resides on the GPU, with positive int32 points.
      auto destination=DescribeRecordingDestination(spec[5],numpy_);
      const auto capacity=destination.frames, points=destination.points;
      if (capacity < 0 || capacity > INT32_MAX || points < 1 || points > INT32_MAX ||
          (indices.bytes
              ? indices.descriptor.rank != 2 || weights.descriptor.rank != 2 ||
                indices.descriptor.dims[0] != points || weights.descriptor.dims[0] != points ||
                weights.descriptor.dims[1] != indices.descriptor.dims[1] ||
                weights.descriptor.element_type != kBeamzF32 || weights.literal_zero
              : weights.bytes || points != count_field(component)))
        throw std::invalid_argument("invalid native recorder gather plan");
      if (gather_at_boundaries && !indices.bytes)
        throw std::invalid_argument("boundary gathers require interpolation indices");
      const int64_t staging_count = std::min(capacity, int64_t(gather_at_boundaries?1:1+(chunk_steps-1)/interval));
      auto* frames = staging_count ? upload.Allocate<float>(size_t(staging_count) * points) : nullptr;
      BeamzBuffer scratch{frames, 2, kBeamzF32, {staging_count, points, 1, 1}};
      BeamzNativeRecorder plan{upload(indices), upload(weights), scratch, component, interval, sign};
      if (mstep_ && !gather_at_boundaries && indices.bytes) indices.Capture(numpy_);
      else indices = {};
      recordings.push_back({plan, std::move(destination), std::move(indices)});
    }
    tensor_enabled_ = tensor_size != 0;
    recording_chunk_steps_ = chunk_steps;
    tensor_ = tensor_plan;
    launch_.program.e_ab.tensor = tensor_enabled_ ? &tensor_ : nullptr;
    scatters_ = std::move(scatter_plans);
#if BEAMZ_CUDA_NATIVE_MOVING
    moving_source_cells_=std::move(source_cells);
#endif
    recordings_ = std::move(recordings);
    boundary_gathers_ = gather_at_boundaries;
    effects_ = std::move(upload);
    resident_bytes_ += effects_.bytes;
    return effects_.bytes;
  }

  void RebindRecordings(nb::sequence histories) {
    auto guard = LockOpen();
    if(nb::len(histories)!=recordings_.size())throw std::invalid_argument("native recorder destination count differs");
    std::vector<RecordingDestination> destinations;
    destinations.reserve(recordings_.size());
    for(size_t i=0;i<recordings_.size();++i){
      auto destination=DescribeRecordingDestination(histories[i],numpy_);
      const auto& record=recordings_[i];
      if(destination.frames!=record.destination.frames||destination.points!=record.plan.frames.dims[1])
        throw std::invalid_argument("native recorder destination shape differs");
      destinations.push_back(std::move(destination));
    }
    for (size_t index = 0; index < recordings_.size(); ++index)
      recordings_[index].destination = std::move(destinations[index]);
  }

  nb::dict FieldDiagnostics() {
    auto guard = LockOpen();
    if (!diagnostic_partials_)
      throw std::invalid_argument("configure_diagnostics must precede field_diagnostics");
    std::vector<BeamzDiagnosticPartial> partials(diagnostic_materials_.size() * kBeamzDiagnosticBlocks);
    {
      nb::gil_scoped_release release;
      for (int component = 0; component < 6; ++component) {
        auto field = outputs_[component];
        const auto [axis, begin, end] = diagnostic_ownership_;
        if (axis >= 0) {
          const int64_t strides[] = {field.plane_stride, field.row_stride, 1};
          field.data = static_cast<float*>(field.data) + begin * strides[axis];
          field.dims[axis] = (end < 0 ? field.dims[axis] : end) - begin;
        }
        Check(BeamzEnqueueFieldDiagnostics(stream_.value, field,
            diagnostic_materials_[component], diagnostic_domain_measure_,
            diagnostic_partials_ +
                component * kBeamzDiagnosticBlocks), "reduce native field diagnostics");
      }
      if (diagnostic_materials_.size() == 9) {
        auto nodes = outputs_[3];
        ++nodes.dims[2];
        constexpr int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        for (int term = 0; term < 3; ++term) {
          const int left = pairs[term][0], right = pairs[term][1];
          Check(BeamzEnqueueTensorDiagnostics(
              stream_.value, outputs_[3 + left], 2 - left, outputs_[3 + right], 2 - right,
              nodes, diagnostic_materials_[6 + term],
              diagnostic_interpolation_[left], diagnostic_interpolation_[right], diagnostic_domain_measure_,
              diagnostic_partials_ +
                  (6 + term) * kBeamzDiagnosticBlocks), "reduce native tensor energy");
        }
      }
      Check(cudaMemcpyAsync(partials.data(), diagnostic_partials_,
          partials.size() * sizeof(BeamzDiagnosticPartial), cudaMemcpyDeviceToHost,
          stream_.value), "read diagnostic partials");
      stream_.Finish("finish native field diagnostics");
    }
    nb::list sums, maxima, finite;
    for (size_t component = 0; component < diagnostic_materials_.size(); ++component) {
      double sum = 0; float maximum = 0; uint32_t nonfinite = 0;
      for (int block = 0; block < kBeamzDiagnosticBlocks; ++block) {
        const auto& value = partials[component * kBeamzDiagnosticBlocks + block];
        sum += value.sum; maximum = std::max(maximum, value.maximum);
        nonfinite |= value.nonfinite;
      }
      sums.append(float(sum));
      maxima.append(nonfinite & 1 ? std::numeric_limits<float>::quiet_NaN() : maximum);
      finite.append(nonfinite == 0);
    }
    nb::dict result; result["sums"] = sums; result["max_fields"] = maxima;
    result["finite"] = finite; result["gpu_bytes"] = diagnostics_.bytes;
    return result;
  }

  int64_t ConfigureMonitorDiagnostics(int real, int imag,
      const std::vector<std::vector<int64_t>>& rows, size_t budget) {
    auto guard = LockOpen();
    ClearMonitorDiagnosticsUnlocked();
    if (rows.empty()) return 0;
    const auto valid_output = [&](int index) {
      return index >= 0 && size_t(index) < outputs_.size() &&
          outputs_[index].rank == 1 && outputs_[index].element_type == kBeamzF32;
    };
    if (!valid_output(real) || !valid_output(imag) ||
        outputs_[real].dims[0] != outputs_[imag].dims[0])
      throw std::invalid_argument("monitor diagnostics need matching packed FP32 DFT vectors");
    size_t previous_values = 0, max_partials = 0;
    int64_t end = 0;
    MonitorReduction reduction;
    for (const auto& row : rows) {
      if (row.size() != 3 || row[0] < end || row[1] <= 0 || row[2] <= 0 ||
          row[1] > std::numeric_limits<int>::max() || row[2] > std::numeric_limits<int>::max())
        throw std::invalid_argument("invalid monitor diagnostic range");
      const int64_t count = row[1] * row[2];
      if (row[0] > outputs_[real].dims[0] || count > outputs_[real].dims[0] - row[0])
        throw std::invalid_argument("monitor diagnostic range exceeds DFT arena");
      const size_t partials = row[1] * (1 + (row[2] - 1) / kBeamzDftDiagnosticTile);
      if (partials > std::numeric_limits<int>::max()) return -1;
      reduction.rows.push_back({size_t(row[0]), previous_values, int(row[1]), int(row[2])});
      max_partials = std::max(max_partials, partials);
      previous_values += count;
      end = row[0] + count;
    }
    if (previous_values > budget / (2 * sizeof(float))) return -1;
    const size_t previous_bytes = previous_values * 2 * sizeof(float);
    const size_t partial_bytes = max_partials * sizeof(BeamzDftNorms);
    const size_t bytes = previous_bytes + partial_bytes + sizeof(BeamzDftResidual);
    size_t free_bytes = 0, total_bytes = 0;
    Check(cudaMemGetInfo(&free_bytes, &total_bytes), "read monitor diagnostic capacity");
    if (bytes > budget || bytes > free_bytes) return -1;
    auto& upload = reduction.storage;
    reduction.previous = upload.Allocate<float>(2 * previous_values);
    reduction.partials = upload.Allocate<BeamzDftNorms>(max_partials);
    reduction.residual = upload.Allocate<BeamzDftResidual>(1);
    reduction.previous_imag = reduction.previous + previous_values;
    reduction.real = static_cast<const float*>(outputs_[real].data);
    reduction.imag = static_cast<const float*>(outputs_[imag].data);
    monitor_ = std::move(reduction);
    resident_bytes_ += monitor_.storage.bytes;
    return monitor_.storage.bytes;
  }

  nb::tuple MonitorDiagnostics() {
    auto guard = LockOpen();
    if (!monitor_.residual) return nb::make_tuple(nb::none(), true);
    BeamzDftResidual result{};
    {
      nb::gil_scoped_release release;
      Check(cudaMemsetAsync(monitor_.residual, 0, sizeof(result), stream_.value),
            "reset monitor diagnostic reduction");
      for (const auto& row : monitor_.rows)
        Check(BeamzEnqueueDftDiagnostics(stream_.value,
            monitor_.real + row.offset, monitor_.imag + row.offset,
            monitor_.previous + row.previous, monitor_.previous_imag + row.previous,
            row.frequencies, row.points, monitor_.ready, monitor_.partials, monitor_.residual),
            "reduce native DFT change");
      stream_.Download(result, monitor_.residual, "read monitor diagnostic reduction");
      stream_.Finish("finish monitor diagnostics");
    }
    double change = 0;
    std::memcpy(&change, &result.maximum_bits, sizeof(change));
    const bool compare = std::exchange(monitor_.ready, true);
    return nb::make_tuple(compare ? nb::cast(change) : nb::none(), !result.nonfinite);
  }

  void ClearMonitorDiagnostics() {
    auto guard = LockOpen();
    ClearMonitorDiagnosticsUnlocked();
  }

  void ClearMonitorDiagnosticsUnlocked() {
    resident_bytes_ -= monitor_.storage.bytes;
    monitor_ = {};
  }

  nb::object Probe(const std::vector<std::vector<int>>&requests){
    auto guard = LockOpen();
    auto array=numpy_.attr("empty")(nb::make_tuple(requests.size()),"dtype"_a="int32");
    const auto host=Describe(array,numpy_);auto*target=static_cast<int32_t*>(const_cast<void*>(host.data));
    for(size_t i=0;i<requests.size();++i){const auto&r=requests[i];
      if(r.size()!=2||r[0]<0||size_t(r[0])>=outputs_.size()||!(r[0]<18||(r[0]>=30&&r[0]<=32)))throw std::invalid_argument("probe requires physical state or DFT outputs");
      const auto&value=outputs_[r[0]];int64_t size=1;for(int a=0;a<value.rank;++a)size*=value.dims[a];
      if(r[1]<0||r[1]>=size||value.element_type!=kBeamzF32)throw std::invalid_argument("probe index/type differs from state");
      const int offset=value.rank==3?BeamzPhysicalIndex(value,r[1]):r[1];
      Check(cudaMemcpyAsync(target+i,static_cast<const float*>(value.data)+offset,4,cudaMemcpyDeviceToHost,stream_.value),"probe native state");
    }
    stream_.Finish("finish state probe");return array;
  }

  nb::list Download() {
    auto guard = LockOpen();
    nb::list result;
    for (size_t i = 0; i < outputs_.size(); ++i) {
      const auto& host = packet_.host[packet_.aliases[i]];
      nb::object array = numpy_.attr("empty")(host.shape, "dtype"_a=host.dtype);
      const auto destination = Describe(array, numpy_);
      CopyOutput(i, destination, false);
      result.append(array);
    }
    stream_.Finish("finish native download");
    return result;
  }

  nb::object DownloadDeviceState(size_t budget) {
    auto guard = LockOpen();
    std::vector<std::pair<size_t, size_t>> leaves;
    size_t bytes = 0;
    for (size_t i = 0; i < outputs_.size(); ++i) {
      const int input = packet_.aliases[i];
      if (packet_.host[input].role != PreparedPacket::State) continue;
      if (outputs_[i].element_type != kBeamzF32)
        throw std::invalid_argument("native CUDA checkpoints require FP32 buffers");
      bytes = (bytes + 255) & ~size_t(255);
      leaves.emplace_back(i, bytes);
      bytes += packet_.host[input].bytes;
    }
    const auto live = checkpoint_bytes_->load(std::memory_order_relaxed);
    if (live > budget || bytes > budget - live) return nb::none();
    DeviceScope device_scope;
    Check(cudaSetDevice(device_), "select checkpoint CUDA device");
    auto checkpoint = std::make_unique<CheckpointStorage>();
    checkpoint->device = device_;
    checkpoint->bytes = bytes;
    checkpoint->live_bytes = checkpoint_bytes_;
    cudaError_t status;
    {
      nb::gil_scoped_release release;
      status = cudaMalloc(&checkpoint->data, std::max(bytes, size_t{1}));
      if (status == cudaSuccess) {
        checkpoint_bytes_->fetch_add(bytes, std::memory_order_relaxed);
        auto* destination = static_cast<unsigned char*>(checkpoint->data);
        for (const auto& [output, offset] : leaves) {
          const auto length = packet_.host[packet_.aliases[output]].bytes;
          TransferField(outputs_[output], destination + offset, length,
                        cudaMemcpyDeviceToDevice, stream_.value);
        }
        stream_.Finish("finish native CUDA checkpoint");
      }
    }
    if (status == cudaErrorMemoryAllocation) {
      cudaGetLastError();
      return nb::none();
    }
    Check(status, "allocate native CUDA checkpoint");
    auto* destination = static_cast<unsigned char*>(checkpoint->data);
    nb::capsule owner(checkpoint.get(), [](void* address) noexcept {
      delete static_cast<CheckpointStorage*>(address);
    });
    checkpoint.release();
    nb::list result;
    for (const auto& [output, offset] : leaves) {
      const auto& value = outputs_[output];
      size_t shape[4]{};
      for (int axis = 0; axis < value.rank; ++axis)
        shape[axis] = size_t(value.dims[axis]);
      result.append(nb::ndarray<nb::jax, nb::device::cuda, nb::c_contig>(
          destination + offset, value.rank, shape, owner, nullptr,
          nb::dtype<float>(), nb::device::cuda::value, device_).cast());
    }
    return result;
  }

  void DownloadInto(int output_index, nb::handle destination_value) {
    auto guard = LockOpen();
    if (output_index < 0 ||
        static_cast<size_t>(output_index) >= outputs_.size())
      throw std::invalid_argument("native output index is out of range");
    // Describe retains the caller's ndarray (including a NumPy memmap) while
    // the GIL is released. No full-sized host staging array is allocated.
    const auto destination = Describe(destination_value, numpy_);
    if (!nb::cast<bool>(destination.array.attr("flags").attr("writeable")))
      throw std::invalid_argument("native download destination must be writable");
    if (!destination.Matches(packet_.host[packet_.aliases[output_index]]))
      throw std::invalid_argument("native download destination dtype/shape differs");
    nb::gil_scoped_release release;
    CopyOutput(output_index, destination, true);
  }

  // Each rank owns [begin,end) in global cells and carries a causal halo on
  // every internal face. The first window starts from consistent initial data.
  // Subsequent windows consume only the neighbor's finished physical fields.
#if BEAMZ_CUDA_NATIVE_MOVING
  static double RunTemporalPartitions(nb::sequence owners, const std::vector<std::array<int, 3>>& spans,
                                      int axis, int steps, int window, int depth, int slots,
                                      bool asynchronous, const std::vector<bool>& packet_links) {
    const int macros = depth > 0 ? window / depth : 0;
    const int count = int(nb::len(owners));
    if (count < 2 || int(spans.size()) != count || axis < 0 || axis > 2 || steps <= 0 ||
        !beamz::cuda::moving::ValidDepth(depth) || macros < 2 || macros > kSlabMacros || macros % 2 ||
        window != macros * depth || slots < 2 || slots > 16)
      throw std::invalid_argument("invalid temporal partition dimensions or window");
    if (!packet_links.empty() && packet_links.size() != size_t(count - 1))
      throw std::invalid_argument("packet_links must contain one entry per temporal interface");
    PartitionRun run(owners, steps);
    const auto& ranks = run.ranks;
    const bool tensor = ranks.front()->tensor_enabled_;
    const int exchange_width = tensor ? 2 * window : window;
    if (tensor) asynchronous = false;
    struct Stage {
      int device = CurrentDevice();
      Stream stream;
      Event sent, unpacked;
      DeviceMemory send, receive;
      explicit Stage(size_t bytes) : send(bytes), receive(bytes) {}
      ~Stage() { cudaSetDevice(device); }
    };
    using Face = TemporalFace;
    struct Part {
      const int device;
      explicit Part(int device) : device(device) {}
      ~Part() { cudaSetDevice(device); }
      std::vector<Face> up, down;
      std::unique_ptr<TemporalPeerTransport> peer_transport;
      std::unique_ptr<Stage> upper_stage, lower_stage;
      Event low, high, exchanged;
      Stream transfer;
      int low_done, high_needed;
      std::array<int, 4> cuts{};
    };
    std::deque<Part> parts;
    for (int i = 0; i < count; ++i) {
      auto& s = *ranks[i];
      const auto [origin, begin, end] = spans[i];
      const bool fixed_cpml = s.packet_.attributes.boundary_code == (12 << 8);
      const int low_guard = fixed_cpml && !(s.neutral_faces_ & (1 << (2 * axis))) ? 13 : 1;
      const int high_guard = fixed_cpml && !(s.neutral_faces_ & (2 << (2 * axis))) ? 13 : 1;
      if (origin < 0 || begin < origin || end <= begin ||
          (i ? begin != spans[i - 1][2] : begin != 0 || origin != 0) ||
          (i && begin - origin < exchange_width + low_guard) ||
          (i + 1 < count && s.outputs_[0].dims[axis] - (end - origin) < exchange_width + high_guard) ||
          end - begin < exchange_width + 1 || !s.mstep_ || s.preserve_ ||
          s.tensor_enabled_ != tensor || s.boundary_gathers_ ||
          (!s.recordings_.empty() && s.recording_chunk_steps_ < window))
        throw std::invalid_argument("incompatible temporal partition or insufficient halo");
      Check(cudaSetDevice(s.device_), "select temporal partition");
      s.CheckHorizon(steps);
      s.EnsureMovingResources(depth, slots, 0, macros, {axis, i?begin-origin:-1, i+1<count?end-origin:-1});
      cudaStream_t st = s.stream_.value;
      Check(cudaMemsetAsync(s.moving_workspace_.bad, 0, sizeof(int), st),
            "clear temporal partition diagnostic");
      auto& p = parts.emplace_back(s.device_);
      s.launch_.program.nsteps = window;
      const auto& plan = s.moving_plan_;
      const auto& slab = s.moving_macro_slab_;
      // At version v a tile touches coordinates around tile*owned-v.
      // Include the staggered neighbor and a guard tile on either side.
      const int tile = plan.owned[axis];
      int transverse = 0;
      for (int a = 0; a < 3; ++a)
        if (a != axis) transverse += plan.counts[a] - 1;
      p.low_done = std::clamp((begin - origin + window + depth + 3) / tile + 2 + transverse +
                                  (macros - 1) * slab.macro_level_stride,
                              1, slab.level_count);
      p.high_needed = std::clamp((end - origin - window - 3) / tile - 1, 0, slab.level_count);
      if (!i || !asynchronous || s.rolling_band_) p.low_done = slab.level_count;
      if (i + 1 == count || !asynchronous || s.rolling_band_) p.high_needed = 0;
      p.cuts = {0, p.low_done, p.high_needed, slab.level_count};
      std::sort(p.cuts.begin(), p.cuts.end());
    }
    run.EnablePeers();
    auto faces = [&](int from, int to, int cut, bool from_lower, std::vector<Face>& descriptors) {
      size_t bytes = 0;
      auto& s = *ranks[from];
      auto& d = *ranks[to];
      const int n = s.packet_.attributes.StateCount();
      if (n != d.packet_.attributes.StateCount())
        throw std::invalid_argument("inconsistent partition CPML");
      auto append = [&](const BeamzBuffer& src, const BeamzBuffer& dst, int a, int b, int width) {
        if (width <= 0 || !src.dims[0] || !src.dims[1] || !src.dims[2]) return;
        if (src.rank != 3 || dst.rank != 3 || src.element_type != kBeamzF32 ||
            dst.element_type != src.element_type || src.compact_slots || dst.compact_slots || a < 0 || b < 0 ||
            a + width > src.dims[axis] || b + width > dst.dims[axis])
          throw std::invalid_argument("unsupported temporal exchange buffer");
        for (int k = 0; k < 3; ++k)
          if (k != axis && src.dims[k] != dst.dims[k])
            throw std::invalid_argument("cross-section mismatch");
        const int element_bytes = sizeof(float);
        cudaMemcpy3DPeerParms q{};
        q.srcDevice = s.device_;
        q.dstDevice = d.device_;
        q.srcPtr = {src.data, size_t(element_bytes * src.row_stride), size_t(element_bytes * src.dims[2]),
                    size_t(src.plane_stride / src.row_stride)};
        q.dstPtr = {dst.data, size_t(element_bytes * dst.row_stride), size_t(element_bytes * dst.dims[2]),
                    size_t(dst.plane_stride / dst.row_stride)};
        q.srcPos = {size_t(axis == 2 ? element_bytes * a : 0), size_t(axis == 1 ? a : 0), size_t(axis == 0 ? a : 0)};
        q.dstPos = {size_t(axis == 2 ? element_bytes * b : 0), size_t(axis == 1 ? b : 0), size_t(axis == 0 ? b : 0)};
        q.extent = {size_t(element_bytes * (axis == 2 ? width : src.dims[2])), size_t(axis == 1 ? width : src.dims[1]),
                    size_t(axis == 0 ? width : src.dims[0])};
        descriptors.push_back({q, bytes});
        bytes += descriptors.back().Bytes();
      };
      for (int j = 0; j < n; ++j) {
        const int field = j < 6 ? j : (j - 6) / 2;
        const bool axial = field % 3 == 2 - axis;
        const int width = tensor ? exchange_width : j < 6 ? window - (from_lower ? (field < 3 && axial) : (field < 3 || axial))
                               : window - (from_lower ? (field >= 3 || axial) : 1 + (field >= 3 && axial));
        const int first = from_lower ? cut - width : cut;
        const int source_origin = spans[from][0], destination_origin = spans[to][0];
        const auto& src = s.outputs_[j];
        const auto& dst = d.outputs_[j];
        if (j < 6 || beamz::cuda::moving::kCpmlAxes[(j - 6) % 6] != axis) {
          append(src, dst, first - source_origin, first - destination_origin, width);
        } else if (!(s.packet_.attributes.boundary_code >> 8)) {
          // Normal-axis CPML history is packed into two physical intervals.
          // A thick absorber can cross an internal cut, so exchange each real
          // intersection using its packed offsets on the two owners.
          const auto sw = s.moving_workspace_.cpml_widths[j - 6];
          const auto dw = d.moving_workspace_.cpml_widths[j - 6];
          const int starts[] = {source_origin,
              source_origin + int(s.outputs_[field].dims[axis]) - sw.high};
          const int targets[] = {destination_origin,
              destination_origin + int(d.outputs_[field].dims[axis]) - dw.high};
          const int source_widths[] = {sw.low, sw.high};
          const int destination_widths[] = {dw.low, dw.high};
          for (int side = 0; side < 2; ++side) {
            const int lo = std::max({first, starts[side], targets[side]});
            const int hi = std::min({first + width, starts[side] + source_widths[side], targets[side] + destination_widths[side]});
            append(src, dst, lo - starts[side] + (side ? sw.low : 0),
                   lo - targets[side] + (side ? dw.low : 0), hi - lo);
          }
        }
      }
      return bytes;
    };
    for (int i = 0; i + 1 < count; ++i) {
      auto& p = parts[i];
      const int a = ranks[i]->device_, b = ranks[i + 1]->device_;
      const size_t up = faces(i, i + 1, spans[i][2], true, p.up);
      const size_t down = faces(i + 1, i, spans[i][2], false, p.down);
      if (HasDirectExchange(a, b)) continue;
      if (axis == 0 && !p.up.empty() && p.up.size()==p.down.size() &&
          std::all_of(p.up.begin(),p.up.end(),Face::Linear) && std::all_of(p.down.begin(),p.down.end(),Face::Linear)) {
        const auto aligned = [](const Face& f) {
          return f.Bytes() % sizeof(unsigned) == 0 &&
              f.region.srcPtr.pitch * f.region.srcPtr.ysize % sizeof(unsigned) == 0 &&
              f.region.dstPtr.pitch * f.region.dstPtr.ysize % sizeof(unsigned) == 0;
        };
        p.peer_transport=std::make_unique<TemporalPeerTransport>(
            a,b,(packet_links.empty() || packet_links[i]) &&
                ranks[i]->allow_peer_packets_ && ranks[i+1]->allow_peer_packets_ &&
                std::all_of(p.up.begin(), p.up.end(), aligned) &&
                std::all_of(p.down.begin(), p.down.end(), aligned));
      } else if (axis != 0) {
        Check(cudaSetDevice(a), "select upper staging device");
        p.upper_stage = std::make_unique<Stage>(std::max(up, down));
        Check(cudaSetDevice(b), "select lower staging device");
        parts[i + 1].lower_stage = std::make_unique<Stage>(std::max(up, down));
      }
    }
    const auto copy = [](const std::vector<Face>& faces, cudaStream_t stream,
                         void* source = nullptr, void* target = nullptr) {
      for (const auto& face : faces) {
        const auto& region = face.region;
        if (!source && !target && region.srcDevice != region.dstDevice) {
          Check(cudaMemcpy3DPeerAsync(&region, stream), "copy peer temporal overlap");
          continue;
        }
        const auto linear = [&](void* base) {
          return cudaPitchedPtr{static_cast<char*>(base) + face.offset, region.extent.width,
                                region.extent.width, region.extent.height};
        };
        cudaMemcpy3DParms local{};
        local.kind = cudaMemcpyDeviceToDevice;
        local.extent = region.extent;
        local.srcPtr = source ? linear(source) : region.srcPtr;
        local.dstPtr = target ? linear(target) : region.dstPtr;
        if (!source) local.srcPos = region.srcPos;
        if (!target) local.dstPos = region.dstPos;
        Check(cudaMemcpy3DAsync(&local, stream), source || target ? "stage temporal halo" : "copy local temporal overlap");
      }
    };
    auto exchange = [&]() {
      for (int i = 0; i + 1 < count; ++i) {
        auto& p = parts[i];
        Check(cudaSetDevice(ranks[i]->device_), "select temporal exchange device");
        auto st = p.transfer.value;
        const auto wait = [&](cudaStream_t stream) {
          p.high.Wait(stream, "wait for upper producer");
          parts[i + 1].low.Wait(stream, "wait for lower producer");
        };
        wait(st);
        if (p.peer_transport) {
          p.peer_transport->Exchange(p.up, p.down, p.high, parts[i + 1].low, p.device, st);
        } else if (!p.upper_stage) {
          copy(p.up, st);
          copy(p.down, st);
        } else {
          auto& left = *p.upper_stage;
          auto& right = *parts[i + 1].lower_stage;
          // Stage strided faces on each GPU. The non-peer PCIe route then
          // transports one contiguous allocation per direction.
          auto send = [&](Stage& src, Stage& dst, const std::vector<Face>& fs) {
            Check(cudaSetDevice(src.device), "select sending GPU");
            auto stream = src.stream.value;
            wait(stream);
            copy(fs, stream, nullptr, src.send.data);
            const auto& last = fs.back();
            Check(cudaMemcpyPeerAsync(dst.receive.data, dst.device, src.send.data, src.device,
                                      last.offset + last.Bytes(), stream),
                  "transfer staged temporal halo");
            src.sent.Record(stream, "publish staged halo");
          };
          auto receive = [&](Stage& src, Stage& dst, const std::vector<Face>& fs) {
            Check(cudaSetDevice(dst.device), "select receiving GPU");
            src.sent.Wait(dst.stream.value, "wait for staged halo");
            copy(fs, dst.stream.value, dst.receive.data);
            dst.unpacked.Record(dst.stream.value, "publish unpacked halo");
          };
          send(left, right, p.up);
          send(right, left, p.down);
          receive(left, right, p.up);
          receive(right, left, p.down);
          left.unpacked.Wait(st, "join upper stage");
          right.unpacked.Wait(st, "join lower stage");
        }
        p.exchanged.Record(st, "publish temporal exchange");
      }
    };
    return run.Run([&] {
      for (int offset = 0; offset <= steps - window; offset += window) {
        for (int i = 0; i < count; ++i) {
          auto& s = *ranks[i];
          auto& p = parts[i];
          const auto st = s.stream_.value;
          Check(cudaSetDevice(s.device_), "enqueue temporal partition");
          for (size_t split = 1; split < p.cuts.size(); ++split) {
            const int first = p.cuts[split - 1], last = p.cuts[split];
            if (first == last) continue;
            if (offset && i && !first) parts[i - 1].exchanged.Wait(st, "wait for lower temporal face");
            if (offset && i + 1 < count && first == p.high_needed) p.exchanged.Wait(st, "wait for upper temporal face");
            s.SubmitMoving(first, last, "advance temporal frontier", [&] {
              return s.EnqueueSlab(s.launch_.program, 0, first, last);
            });
            if (i && last == p.low_done) p.low.Record(st, "publish lower temporal face");
          }
          p.high.Record(st, "publish upper temporal face");
          s.CopyRecordings(window);
          s.UpdateClocks(window);
          s.step_ += window;
        }
        exchange();
      }
      // Drain neighbor transfers before the unblocked tail or a subsequent call.
      const int tail = steps % window;
      for (int i = 0; i < count; ++i) {
        auto& s = *ranks[i];
        Check(cudaSetDevice(s.device_), "select temporal tail");
        const auto st = s.stream_.value;
        if (steps >= window && i)
          parts[i - 1].exchanged.Wait(st, "drain lower temporal face");
        if (steps >= window && i + 1 < count)
          parts[i].exchanged.Wait(st, "drain upper temporal face");
        if (tail) {
          Check(s.EnqueueTail(s.launch_.program, 0, tail), "advance temporal tail");
          s.CopyRecordings(tail);
          s.UpdateClocks(tail);
          parts[i].low.Record(st, "publish lower tail");
          parts[i].high.Record(st, "publish upper tail");
        }
      }
      if (tail) exchange();
      for (int i = 0; i < count; ++i) {
        auto& s = *ranks[i];
        Check(cudaSetDevice(s.device_), "select final temporal partition");
        if (tail && i)
          parts[i - 1].exchanged.Wait(s.stream_.value, "retire lower halo");
        if (tail && i + 1 < count)
          parts[i].exchanged.Wait(s.stream_.value, "retire upper halo");
        s.stream_.Finish("complete temporal partition");
        int bad = 0;
        Check(cudaMemcpy(&bad, s.moving_workspace_.bad, sizeof(bad), cudaMemcpyDeviceToHost),
              "check temporal partition");
        if (bad) throw std::runtime_error("temporal partition ownership check failed");
      }
    });
  }
#endif
  nb::dict RunMoving(const std::vector<int>& requested_chunks, int depth, int raw_slots,
                     int scheduling_sms) {
    if (raw_slots < 2 || raw_slots > 16) throw std::invalid_argument("raw bank count must be 2..16");
#if !BEAMZ_CUDA_NATIVE_MOVING
    throw std::invalid_argument("native moving support not compiled");
#else
    auto guard = LockOpen();
    if (!beamz::cuda::moving::ValidDepth(depth))
      throw std::invalid_argument("temporal depth must be a multiple of four from 4 to 32");
    const int capacity = recordings_.empty() ? kSlabMacros * depth : recording_chunk_steps_;
    const int alignment = packed_enabled_ ? 2 * beamz::cuda::packed::Depth : depth;
    auto chunks = BeamzAlignNativeMovingChunks(requested_chunks, alignment, capacity);
    const int total = std::accumulate(chunks.begin(), chunks.end(), 0);
    CheckHorizon(total);
    EnsureMovingResources(depth, raw_slots, scheduling_sms, moving_macros_);
    if (packed_plan_) {
      packed_plan_->mirror = packed_plan_->half_jobs && !packed_restored_;
      packed_plan_->skip_empty = packed_plan_->zero_start && !packed_restored_;
      Check(static_cast<cudaError_t>(beamz::cuda::packed::SelectBoundary(
                stream_.value, *packed_plan_, packed_restored_)), "select packed boundary support");
    }
    if (volume_boundaries_) {
      const int first = preserve_ ? initial_step_ : step_;
      chunks = MovingVolumeChunks(first, first + total, depth, capacity);
    }
    int progress = 0;
    const int packed_steps = total / alignment * alignment;
    auto result = RunChunks(chunks, total, &moving_workspace_, [&](const BeamzProgramLaunch& program) {
      LaunchMoving(program, progress == 0, progress + program.nsteps >= packed_steps);
      progress += program.nsteps;
    });
    int macros = 0;
    for (int count : chunks) macros += (count / alignment) * (alignment / depth);
    result["requested_chunks"] = nb::cast(requested_chunks);
    result["algorithm"] = packed_enabled_ ? "packed_temporal" : "asymmetric_moving";
    result["mirror_y"] = packed_plan_ && packed_plan_->mirror;
    result["skip_empty"] = packed_plan_ && packed_plan_->skip_empty;
    result["monitor_cone"] = packed_plan_ && packed_plan_->skip_empty && packed_plan_->monitor_steps > 0;
    result["moving_depth"] = depth;
    result["moving_macro_count"] = macros;
    result["rolling_source_support"] = bool(macros && rolling_plan_ && rolling_plan_->support.guard);
    result["ordinary_tail_steps"] = total - macros * depth;
    result["physics_timing_scope"] = "moving_rank_kernels_sources_raw_observations_DFT_tails_and_clock_advance";
    result["diagnostic_read_after_cuda_timer"] = true;
    return result;
#endif
  }

  nb::dict RunDeep4(const std::vector<int>& chunks) {
    (void) chunks;
    throw std::runtime_error("deep D4 is not compiled into this native component");
  }

  nb::dict Clocks() {
    auto guard = LockOpen();
    int step = 0, elapsed = 0;
    float time = 0, origin = 0;
    const auto* monitor = packet_.inputs.data() + packet_.monitor;
    stream_.Download(origin, monitor[kMonitorTimeInput].data, "download observation origin");
    stream_.Download(step, monitor[kMonitorCurrentStepInput].data, "download step");
    stream_.Download(elapsed, monitor[kMonitorElapsedStepsInput].data, "download elapsed");
    stream_.Download(time, clock_time_, "download time");
    stream_.Finish("finish clock download");
    nb::dict result;
    result["current_step"] = step;
    result["elapsed_steps"] = elapsed;
    result["time"] = time;
    result["t"] = time;
    result["observation_origin"] = origin;
    return result;
  }

  nb::dict Metadata() const {
    auto guard = Guard();
    auto result = ExecutionInfo();
    result["kind"] = mstep_ ? "mstep" : generated_ ? "generated" : "program";
    result["input_count"] = packet_.host.size();
    result["output_count"] = packet_.aliases.size();
    result["resident_bytes"] = closed_ ? 0 : resident_bytes_ + preserve_bytes_;
    result["checkpoint_device_bytes"] = checkpoint_bytes_->load(std::memory_order_relaxed);
    result["allocated_payload_bytes"] = resident_bytes_ + preserve_bytes_;
    result["layered_savings_bytes"] = layered_savings_;
    result["diagnostics_gpu_bytes"] = diagnostics_.bytes;
    result["monitor_diagnostic_gpu_bytes"] = monitor_.storage.bytes;
    result["effects_gpu_bytes"] = effects_.bytes;
    result["preserve_snapshot_bytes"] = preserve_bytes_;
    result["immutable_input_alias_count"]=immutable_aliases_;
    result["immutable_gpu_alias_bytes"]=immutable_gpu_alias_bytes_;
    result["immutable_host_alias_bytes"]=immutable_host_alias_bytes_;
    const auto scratch = packet_.bytes[PreparedPacket::Scratch];
    const auto final = packet_.bytes[PreparedPacket::Final];
    result["persistent_state_bytes"] = packet_.bytes[PreparedPacket::State];
    result["scratch_bytes"] = scratch;
    result["deferred_plan_bytes"] = packet_.bytes[PreparedPacket::Plan];
    result["bounded_mapped_upload"] = true;
    result["deferred_scratch_bytes"] = scratch + (mstep_ ? 0 : final);
    result["deferred_scratch_only_bytes"] = scratch;
    result["deferred_final_workspace_bytes"] = mstep_ ? 0 : final;
    result["allocated_scratch_bytes"] = 0;
    result["aliased_final_workspace_bytes"] = mstep_ ? final : 0;
    result["allocated_final_workspace_bytes"] = 0;
    result["final_workspace_bytes"] = final;
    result["phase_workspace_bytes"] = packet_.bytes[PreparedPacket::Phase];
    result["preserving_copy_bytes_per_run"] = preserve_ ? preserve_bytes_ : 0;
    result["scratch_zero_bytes_per_run"] = 0;
    result["final_phase_zero_bytes_per_run"] = 0;
    result["workspace_policy"] =
        "unused_workspace_deferred_no_scratch_fill";
    result["execution_policy"] = preserve_ ? "preserve_initial_state" : "owned_resident";
    result["runs"] = runs_;
    result["last_nsteps"] = last_nsteps_;
    result["closed"] = closed_;
    result["moving_compiled"]=bool(BEAMZ_CUDA_NATIVE_MOVING);
#if BEAMZ_CUDA_NATIVE_MOVING
    result["moving_parallel_policies_compiled"]=bool(BEAMZ_CUDA_NATIVE_MOVING_PARALLEL_POLICIES);result["moving_parallel_policies_active"]=moving_workspace_.parallel_policies;result["moving_ready"]=moving_ready_;result["retired_coefficient_host_bytes"]=retired_coefficient_host_bytes_;result["retired_upload_host_bytes"]=retired_upload_host_bytes_;result["moving_policies_compiled"]=bool(BEAMZ_CUDA_NATIVE_MOVING_POLICIES);result["moving_policy_host_bytes"]=(moving_plan_.policy_offsets.size()+moving_plan_.uniform_noio_counts.size()+moving_plan_.uniform_observer_counts.size())*4;result["moving_compact_noio_host_bytes"]=moving_plan_.uniform_noio_counts.size()*4;result["moving_compact_noio_tiles"]=moving_uniform_noio_;result["moving_uniform_observer_tiles"]=moving_uniform_observer_;result["moving_compact_observer_host_bytes"]=moving_plan_.uniform_observer_counts.size()*4;result["moving_extra_bytes"]=moving_extra_bytes_;
    result["moving_raw_ring_slots"]=moving_macro_slab_.overlap_slots;result["moving_observation_slots"]=moving_workspace_.observation.key_count?moving_macro_slab_.observation_slots:0;result["moving_observation_end"]=moving_macro_slab_.observation_end;result["moving_macro_level_stride"]=moving_macro_slab_.macro_level_stride;
    result["moving_macro_slab_count"]=moving_ready_?moving_macro_slab_.macro_count:kSlabMacros;result["moving_macro_slab_levels"]=moving_macro_slab_.level_count;
    result["moving_observation_bytes"]=moving_storage_.Observations(moving_macro_slab_.observation_slots) + moving_storage_.phases;result["moving_direct_lookup_bytes"]=moving_storage_.lookup;result["moving_trail_bytes"]=moving_plan_.trail_floats*4;
    result["moving_dft_frequency_blocks"]=6*moving_dft_tiles_;
    result["moving_monitor_index_bytes"]=moving_storage_.indices;result["moving_monitor_index_offsets_bytes"]=moving_storage_.offsets;
    result["moving_source_presence_mask"]=moving_workspace_.source_presence_mask;
    std::array<int64_t,3> source_tiles{};
    for(size_t rank=0;rank<moving_plan_.bulk_counts.size();++rank){
     if(!moving_plan_.policy_offsets.empty())for(int policy=3;policy<=5;++policy)source_tiles[policy-3]+=moving_plan_.policy_offsets[rank*7+policy+1]-moving_plan_.policy_offsets[rank*7+policy];
     else source_tiles[2]+=moving_plan_.rank_offsets[rank+1]-moving_plan_.rank_offsets[rank]-moving_plan_.bulk_counts[rank];
    }
    result["moving_source_policy_tiles"]=nb::make_tuple(source_tiles[0],source_tiles[1],source_tiles[2]);
    result["moving_source_lowering"]="ordered_coincident_runtime";
    result["moving_geometry_lowering"]="canonical_geometry";
    nb::list source_counts;for(int c=0;c<6;++c)source_counts.append(packet_.inputs[packet_.source+3*(3+c)].dims[0]);
    result["moving_source_counts"]=source_counts;
    result["moving_source_pending_barriers"]=5;
    result["moving_source_pending_shared_bytes"]=58744;result["moving_original_shared_bytes"]=51812;
    result["moving_uniform_noio_tiles"]=moving_uniform_noio_;result["moving_noio_uniform_isotropic_only"]=true;result["moving_uniform_bulk_tiles"]=moving_uniform_bulk_;result["moving_uniform_certificate_prefix_bytes"]=moving_uniform_prefix_bytes_;
    result["moving_uniform_certificate_host_scratch_bytes"]=moving_uniform_prefix_bytes_;
    result["rolling_band"]=rolling_band_;
    result["rolling_source_support"] = bool(rolling_plan_ && rolling_plan_->support.guard);
    result["packed_temporal"] = packed_enabled_;
    result["moving_depth"]=moving_workspace_.depth;result["moving_rank_count"]=moving_workspace_.rank_count;
    result["moving_epoch_policy"]="monotone_operational_epoch_not_restored_with_physics";
#endif
    result["deep_d4_compiled"] = false;
    return result;
  }

  void Close() {
    auto guard = Guard();
    if (closed_) return;
    DeviceScope device_scope;
    Check(cudaSetDevice(device_), "select native session device for close");
    stream_.Finish("close native session");
    shard_.reset();
#if BEAMZ_CUDA_NATIVE_MOVING_PARALLEL_POLICIES
    if (policies_) for (const auto& policy : *policies_) policy.stream.Finish("close moving policy stream");
#endif
    BeamzReleaseStreamGraphs(device_,stream_.value);
    diagnostics_ = {};
    diagnostic_partials_ = nullptr;
    diagnostic_materials_.clear();
    ClearMonitorDiagnosticsUnlocked();
#if BEAMZ_CUDA_NATIVE_MOVING
#if BEAMZ_CUDA_NATIVE_MOVING_PARALLEL_POLICIES
    policies_.reset();
    moving_policy_fork_.reset();
#endif
    moving_uploads_ = {};
    moving_dft_.reset();
    moving_ready_ = false;
#endif
    effects_ = {};
    recordings_.clear();
    scatters_.clear();
    allocations_ = {};
    for (auto& host : packet_.host) host.Release();
    clock_time_ = nullptr;
    chunk_events_.clear();
    for (Event* event : {&start_, &end_}) {
      Check(cudaEventDestroy(event->value), "destroy native event");
      event->value = nullptr;
    }
    Check(cudaStreamDestroy(stream_.value), "destroy native stream");
    stream_.value = nullptr;
    closed_ = true;
  }

 private:
  void CopyOutput(size_t output, const HostBuffer& destination, bool bounded) const {
    const int input = packet_.aliases[output];
    if (!packet_.host[input].deferred) {
      TransferField(outputs_[output], destination.data, destination.bytes, cudaMemcpyDeviceToHost,
                    stream_.value, bounded);
    } else if (destination.bytes) {
      void* target = const_cast<void*>(destination.data);
      if (packet_.host[input].zero) std::memset(target, 0, destination.bytes);
      else std::memcpy(target, packet_.host[input].data, destination.bytes);
    }
  }

  void CheckHorizon(int64_t steps) const {
    const int first = preserve_ ? initial_step_ : step_;
    const int elapsed = preserve_ ? initial_elapsed_ : elapsed_;
    if (std::max(first, elapsed) + steps > INT32_MAX)
      throw std::invalid_argument("native continuation clock exceeds int32");
    if (!clamp_source_tails_ && first + steps > packet_.waveform_limit)
      throw std::invalid_argument("nsteps exceeds a prepared source waveform");
  }

  nb::dict ExecutionInfo() const {
    nb::dict result;
    result["output_bank"] = 0;
    result["physical_field_bank"] = 0;
    result["preserve_inputs"] = preserve_;
    result["initialize_scratch"] = false;
    return result;
  }

  template <typename Launch>
  nb::dict RunChunks(const std::vector<int>& chunks, int total_steps,
                     const BeamzNativeMovingWorkspace* moving, Launch launch) {
    float cuda_ms = 0, physics_ms = 0, copy_ms = 0;
    const auto started = std::chrono::steady_clock::now();
    {
      nb::gil_scoped_release release;
      if (chunk_events_.size() < chunks.size()) chunk_events_.resize(chunks.size());
      start_.Record(stream_.value, "record native start");
      if (preserve_) RestoreInitial();
      if (moving)
        Check(cudaMemsetAsync(moving->bad, 0, sizeof(int32_t), stream_.value),
              "clear moving invocation diagnostic");
      for (size_t chunk = 0; chunk < chunks.size(); ++chunk) {
        const int steps = chunks[chunk];
        auto& events = chunk_events_[chunk];
        if (chunk) events.start.Record(stream_.value, "record chunk start");
        events.ready.Record(stream_.value, "record chunk ready");
        launch_.program.nsteps = steps;
        launch(launch_.program);
        CopyRecordings(steps);
        events.finished.Record(stream_.value, "record chunk physics end");
        if (!moving) UpdateClocks(steps);
        step_ += steps;
        elapsed_ += steps;
      }
      end_.Record(stream_.value, "record native end");
      Check(cudaEventSynchronize(end_.value), "synchronize native result");
      cuda_ms = end_.Since(start_, "measure native time");
      for (size_t chunk = 0; chunk < chunks.size(); ++chunk) {
        const auto& events = chunk_events_[chunk];
        physics_ms += events.finished.Since(events.ready, "measure physics time");
        copy_ms += events.ready.Since(chunk ? events.start : start_, "measure input preparation");
      }
      last_nsteps_ = total_steps;
      ++runs_;
      if (moving) {
        int32_t bad = 0;
        Check(cudaMemcpy(&bad, moving->bad, sizeof(bad), cudaMemcpyDeviceToHost),
              "read moving ownership diagnostic");
        if (bad) throw std::runtime_error("native moving producer/staging diagnostic failed: " + std::to_string(bad));
      }
    }
    const double host_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    auto result = ExecutionInfo();
    result["cuda_ms"] = cuda_ms;
    result["physics_cuda_ms"] = physics_ms;
    result["prepare_cuda_ms"] = copy_ms;
    result["host_ms"] = host_ms;
    result["nsteps"] = total_steps;
    result["chunks"] = nb::cast(chunks);
    result["scratch_zero_bytes"] = 0;
    result["preserving_copy_bytes"] = preserve_ ? preserve_bytes_ : 0;
    return result;
  }

  std::vector<int> MovingVolumeChunks(int first,int last,int depth,int capacity) const {
    std::vector<int> chunks;
    for(int step=first;step<last;){
      int next=last;
      for(const auto& record:recordings_){
        if(record.plan.indices.data && !boundary_gathers_)continue;
        const int64_t frame=int64_t(step)/record.plan.interval+1;
        if(frame<=record.destination.frames)next=int(std::min(int64_t(next),frame*record.plan.interval));
      }
      const auto span=BeamzAlignNativeMovingChunks({next-step},depth,capacity);
      chunks.insert(chunks.end(),span.begin(),span.end());
      step=next;
    }
    return chunks;
  }

  cudaError_t EnqueueFrames(cudaStream_t stream, const BeamzProgramLaunch& program,
                            int end, bool boundaries_only) const {
    for (const auto& record : recordings_) {
      if (boundaries_only && record.plan.indices.data && !boundary_gathers_) continue;
      const int interval = record.plan.interval;
      if (end % interval || end / interval > record.destination.frames) continue;
      const int frame = end / interval - step_ / interval - 1;
      const auto error = BeamzEnqueueNativeRecorder(stream, program, record.plan, frame);
      if (error != cudaSuccess) return error;
    }
    return cudaSuccess;
  }

  std::string RecordingKey(int nsteps) const {
    // Freeze only relative sample positions into a graph. Ordinary chunks
    // with no acquisition keep the normal graph-cache entry.
    std::string recorder_key;
    bool recording = false;
    for (const auto& record : recordings_) {
      const int count = record.Count(step_, nsteps);
      const int phase = count ? step_ % record.plan.interval : 0;
      recorder_key.append(reinterpret_cast<const char*>(&count), sizeof(count));
      recorder_key.append(reinterpret_cast<const char*>(&phase), sizeof(phase));
      recording |= count != 0;
    }
    return recording?recorder_key:std::string{};
  }

  int LaunchOrdinary(const BeamzProgramLaunch& program) {
    const auto recorder_key = RecordingKey(program.nsteps);
    if (generated_ && !shard_layout_ && program.h_ab.metric_kind == 2 && program.h_ab.nterms == 6 &&
        program.h_ab.uniform_cpml_thickness != 12 && scatters_.empty() && recorder_key.empty()) {
      return BeamzLaunchTracedProgramEffects(stream_.value, program, nullptr,
          packet_.CpmlTerms(0, "missing magnetic CPML widths"),
          packet_.CpmlTerms(1, "missing electric CPML widths"));
    }
    if (scatters_.empty() && recorder_key.empty()) {
      return generated_ ? BeamzLaunchTracedProgram(stream_.value, program)
                        : BeamzLaunchProgram(stream_.value, program);
    }
    const BeamzNativeStepEffects effects{
        &NativeSession::EnqueueEffects, this, "native-effects-v1" + recorder_key};
    if (generated_)
      return BeamzLaunchTracedProgramEffects(stream_.value, program, &effects);
    return BeamzLaunchProgramEffects(stream_.value, program, &effects);
  }

  static cudaError_t EnqueueEffects(cudaStream_t stream,
                                     const BeamzProgramLaunch& program,
                                     int stage, int offset, const void* context) {
    const auto& owner = *static_cast<const NativeSession*>(context);
    if (stage >= 3) return owner.EnqueueFrames(stream, program, owner.step_ + offset + 1, false);
    for (const auto& scatter : owner.scatters_) if (scatter.timing == stage) {
      const auto error = BeamzEnqueueNativeScatter(stream, program, scatter, offset);
      if (error != cudaSuccess) return error;
    }
    return cudaSuccess;
  }

  void CopyRecordings(int nsteps) {
    for (const auto& record : recordings_) {
      const int count = record.Count(step_, nsteps);
      if (!count) continue;
      const size_t points = record.plan.frames.dims[1];
      Check(cudaMemcpyAsync(record.destination.data + size_t(step_ / record.plan.interval) * points,
                            record.plan.frames.data, size_t(count) * points * sizeof(float),
                            cudaMemcpyDeviceToHost, stream_.value), "drain native recorder frames");
    }
  }

  bool tensor_enabled_ = false, boundary_gathers_ = false;
  int recording_chunk_steps_ = 256;
  BeamzTensorLaunch tensor_{};
  std::vector<NativeRecording> recordings_;
  std::vector<BeamzNativeScatter> scatters_;
  DeviceUploads effects_;

#if BEAMZ_CUDA_NATIVE_MOVING
  void RetireUploadedHostArrays() {
    std::set<PyObject*> owners, coefficients;
    for (auto& input : packet_.host) {
      if (!input.array.is_valid() || input.keep == PreparedPacket::Session ||
          (input.keep == PreparedPacket::Planning && !moving_ready_)) continue;
      if (owners.insert(input.array.ptr()).second) retired_upload_host_bytes_ += input.bytes;
      if (mstep_ && input.material && coefficients.insert(input.array.ptr()).second)
        retired_coefficient_host_bytes_ += input.bytes;
      input.Release();
    }
  }

  void CertifyMovingTiles(bool packed_e, int depth) {
    // Wavefront tiles use a frozen host palette. Rolling tiles trace the immutable device upload.
    const int electric = packet_.electric;
    const void*table_data[3]{},*code_data[3]{};
    for(int c=0;c<3;++c){table_data[c]=packet_.host[electric+c].data;code_data[c]=packet_.host[electric+3+c].data;}
    const auto certificate=packed_e&&!rolling_band_?BeamzCertifyNativeMovingUniformE(packet_.inputs.data(),packet_.inputs.data()+electric,packet_.inputs.data()+electric+3,table_data,code_data,moving_plan_):BeamzNativeMovingUniformE{};
    const bool cached_cpml=packet_.attributes.boundary_code==(12<<8);
    size_t certified_bulk=0,certified_noio=0,certified_observer=0;
    if(certificate.supported){
      std::copy(certificate.values.begin(),certificate.values.end(),moving_workspace_.common_e);
      for(size_t tile=0;tile<moving_plan_.tile_flags.size();++tile){
        if(!certificate.admitted[tile])continue;
        const uint8_t flags=moving_plan_.tile_flags[tile];
        if(flags==0){moving_plan_.tile_flags[tile]|=64;++certified_bulk;continue;}
        if (!(moving_workspace_.data_flags & beamz::cuda::moving::kLosslessIsotropicH)) continue;
        // Count only real E update trajectories, not empty high-side boxes.
        const int q[3]={int(tile/(moving_plan_.counts[1]*moving_plan_.counts[2])),int((tile/moving_plan_.counts[2])%moving_plan_.counts[1]),int(tile%moving_plan_.counts[2])};
        bool has_e_update=false;
        for(int c=0;c<3;++c){int64_t first=1,last=depth;const auto&f=packet_.inputs[3+c];
          for(int axis=0;axis<3;++axis){const int64_t origin=int64_t(q[axis])*moving_plan_.owned[axis];
            first=std::max<int64_t>(first,origin-f.dims[axis]+1);
            last=std::min<int64_t>(last,origin+moving_plan_.owned[axis]-1);
          }
          has_e_update|=first<=last;
        }
        if(has_e_update){
          const int policy=beamz::cuda::moving::Policy(flags);
          if(policy==1&&!cached_cpml)continue;
          moving_plan_.tile_flags[tile]|=64;
          if(policy==1)++certified_noio;
          else if(policy==2)++certified_observer;
        }
      }
    }
    moving_uniform_bulk_=certified_bulk;moving_uniform_noio_=certified_noio;moving_uniform_observer_=certified_observer;moving_uniform_prefix_bytes_=certificate.peak_scratch_bytes;
    const bool compact_enabled=!tensor_enabled_&&bool(moving_workspace_.data_flags&beamz::cuda::moving::kLosslessIsotropicH);
    BeamzCompactNativeMovingUniformTiles(moving_plan_,compact_enabled);
    size_t compact_count=0;for(int count:moving_plan_.uniform_noio_counts)compact_count+=count;
    if(BEAMZ_CUDA_NATIVE_MOVING_POLICIES&&compact_enabled&&compact_count!=certified_noio)throw std::logic_error("compact NoIO certificate count differs");
    size_t observer_count=0;for(int count:moving_plan_.uniform_observer_counts)observer_count+=count;
    if(BEAMZ_CUDA_NATIVE_MOVING_POLICIES&&compact_enabled&&observer_count!=certified_observer)throw std::logic_error("compact observer certificate count differs");
  }

  bool FiniteCpml() const {
    // All coefficients are still resident on the host here. Avoid a scan
    // of dense electric arrays when the rolling block palette is absent.
    if (!rolling_band_ || !packet_.attributes.cpml_enabled ||
        packet_.attributes.resolution < std::numeric_limits<float>::min()) return false;
    cudaDeviceProp prop{};
    Check(cudaGetDeviceProperties(&prop, device_), "query rolling CPML device");
    if (std::string(prop.name) != "NVIDIA GeForce RTX 3090") return false;
    for (int c = packet_.electric; c < packet_.electric + 3; ++c) {
      const auto& table = packet_.host[c];
      if (!table.Is(kBeamzF32, 1) || !table.data || table.bytes > (256 << 20)) return false;
      const auto* values = table.Values<float>();
      if (!std::all_of(values, values + table.bytes / sizeof(float),
                       [](float x) { return std::isfinite(x); })) return false;
    }
    for (int phase = 0; phase < 2; ++phase) {
      const int start = phase ? kCpmlEInputOffset + 7 : 13;
      // a may be negative. Nonnegative b and inverse kappa keep a
      // positive-zero history and zero curl at positive zero.
      for (int i = 0; i < 3 * int(kCpmlTermCount); ++i) {
        const auto& profile = packet_.host[start + i];
        if (!profile.data || profile.descriptor.element_type != kBeamzF32 ||
            profile.bytes != 24 * sizeof(float)) return false;
        const auto* values = profile.Values<float>();
        if (!std::all_of(values, values + 24, [i](float x) {
              return std::isfinite(x) && (i % 3 == 0 || !std::signbit(x));
            })) return false;
      }
    }
    return true;
  }

  beamz::cuda::rolling::SourceSupport InitialSourceSupport(int span) const {
    if (restored_ || (!finite_cpml_ && !finite_uniform_pec_) ||
        !scatters_.empty() || !recordings_.empty() || tensor_enabled_ || moving_cut_[0] >= 0)
      return {};
    for (int f = 0; f < int(kFieldCount); ++f)
      if (!packet_.host[f].zero) return {};

    // Use the frozen starts of all E, H and pre-E groups, including the
    // complete spatial extent of each coefficient array.
    beamz::cuda::rolling::SourceSupport box;
    box.pec_monitor = finite_uniform_pec_ && packet_.attributes.monitor_count;
    if (finite_cpml_) {
      for (int i = 0; i < int(kCpmlTermCount); ++i)
        if (!packet_.host[kCpmlHPsiInputOffset + i].zero ||
            !packet_.host[kCpmlEPsiInputOffset + i].zero) return {};
      box.cpml = true;
    }
    for (int& low : box.low) low = INT32_MAX;
    for (int group = 0; group < int(kSourceGroupCount); ++group) {
      const int i = packet_.source + group * kSourceGroupBufferCount;
      const auto& coeff = packet_.inputs[i];
      if (!coeff.dims[0]) continue;
      const auto& starts = packet_.host[i + kSourceGroupStartsInput];
      if (!starts.data || !starts.Is(kBeamzS32, 2) || starts.descriptor.dims[1] != 3 ||
          starts.descriptor.dims[0] != coeff.dims[0] || coeff.rank != 4) return {};
      const auto* positions = starts.Values<int32_t>();
      for (int64_t j = 0; j < coeff.dims[0]; ++j) {
        for (int a = 0; a < 3; ++a) {
          const int first = positions[3*j + a];
          const int64_t last = first + coeff.dims[a + 1] - 1;
          if (first < 0 || last < first || last > INT32_MAX / 4) return {};
          box.low[a] = std::min(box.low[a], first);
          box.high[a] = std::max(box.high[a], int(last));
        }
      }
    }
    if (box.low[0] == INT32_MAX) return {};
    box.guard = span + beamz::cuda::rolling::Steps;
    return box;
  }

  void EnsureMovingResources(int depth,int raw_slots,int scheduling_sms,int macros=kSlabMacros,std::array<int,3> cut={-1,-1,-1}){
    // Acquired slices sample the completed staggered fields. They need no per-step temporal observation keys.
    std::vector<NativeRecording> empty;
    auto& moving_recordings=boundary_gathers_?empty:recordings_;
    if(moving_ready_){if(cut!=moving_cut_||macros!=moving_macro_slab_.macro_count||depth!=moving_workspace_.depth||raw_slots!=moving_macro_slab_.overlap_slots||scheduling_sms!=moving_macro_slab_.scheduling_sms)throw std::invalid_argument("moving depth and wavefront schedule are fixed per session");return;}
    // A failed upload must not leave a half-built plan on a retry.
    if(!moving_uploads_.allocations.empty()){
      stream_.Finish("retire incomplete moving upload");
      moving_uploads_ = {};
    }
    // Large multi-stream wavefront graphs can fault inside the driver on A100 SXM4.
    // Direct submission retains policy-stream concurrency and the same dependencies.
    cudaDeviceProp prop{};
    Check(cudaGetDeviceProperties(&prop,device_),"query temporal submission capability");
    moving_direct_submission_=std::string(prop.name)=="NVIDIA A100-SXM4-80GB";
    moving_workspace_ = {};
    moving_dft_.reset();
    if (!mstep_) throw std::invalid_argument("moving requires a Cartesian FP32 Mstep packet");
    MovingPreparation prepared(packet_, depth, tensor_enabled_, cut);
    for (int component = 0; component < int(kFieldCount); ++component) {
      const auto& field = packet_.host[component];
      const auto& final = packet_.host[packet_.graph + component];
      if (!field.Is(kBeamzF32, 3) || !final.Is(kBeamzF32, 3))
        throw std::invalid_argument("moving requires canonical FP32 field descriptors");
      for (int axis = 0; axis < 3; ++axis)
        if (field.descriptor.dims[axis] != int64_t(prepared.shape[axis]) + BeamzYeeStagger(component, axis) ||
            final.descriptor.dims[axis] != field.descriptor.dims[axis])
          throw std::invalid_argument("moving requires canonical staggered supports");
    }
    const bool lossless = prepared.LosslessMagnetic(&moving_workspace_);
    const int electric = packet_.electric;
    const bool packed_e=packet_.inputs[electric+3].element_type==kBeamzS32;
    if (rolling_band_ && !packed_e &&
        (!prepared.CanRoll(packet_.attributes.boundary_code) || !scatters_.empty() ||
         !recordings_.empty() || shard_layout_ || preserve_))
      throw std::invalid_argument("unsupported layered rolling configuration");
    if(packed_e&&lossless)moving_workspace_.data_flags|=beamz::cuda::moving::kLosslessIsotropicH;
    const int layout=packet_.inputs[electric+3].rank;
    if(packed_e)for(int c=0;c<3;++c){const auto&table=packet_.inputs[electric+c];const auto&codes=packet_.inputs[electric+3+c];
      if(table.rank!=1||table.element_type!=kBeamzF32||table.dims[0]<1||table.dims[0]>INT32_MAX||codes.element_type!=kBeamzS32||codes.rank!=layout||(layout!=1&&layout!=2))throw std::invalid_argument("moving requires homogeneous byte/block packed E coefficients");
    }
    if(packed_e)moving_workspace_.data_flags|=layout==1?beamz::cuda::moving::kBytePackedE:beamz::cuda::moving::kBlockPackedE;
    auto& program = launch_.program;
    program.nsteps = std::min(depth, packet_.attributes.nsteps);
    Check(static_cast<cudaError_t>(BeamzValidateNativeProgram(program)),"validate moving packet");
    moving_workspace_.source_presence_mask=BeamzNativeMovingSourcePresenceMask(program.source_groups,program.source_group_count);
    moving_workspace_.cpml_widths = prepared.widths;
    for (int family = 0; family < 2; ++family) {
      const auto& phase = family ? program.e_ab : program.h_ab;
      for (int term = 0; term < phase.nterms; ++term) {
        const auto [low, high] = prepared.widths[6 * family + term];
        const auto& psi = phase.inputs[kCpmlHPsiInputOffset + term];
        const int axis = beamz::cuda::moving::kCpmlAxes[term], fixed = phase.uniform_cpml_thickness;
        if (low < 0 || high < 0 || (fixed && (low != fixed || high != fixed)))
          throw std::invalid_argument("moving CPML metadata disagrees with the Yee supports");
        if (phase.outputs[3 + term].data != psi.data || psi.compact_slots)
          throw std::invalid_argument("moving requires in-place FP32 packed psi");
        if (psi.dims[axis] != int64_t(low) + high)
          throw std::invalid_argument("moving packed psi shape differs");
      }
    }
    const auto& observation = prepared.observation;
    if (packet_.attributes.monitor_count && observation.keys.empty())
      throw std::invalid_argument("moving monitor has no valid raw samples");
    for (const auto& record : moving_recordings)
      prepared.Record(record.plan.component, record.plan.interval, record.host_indices);
    volume_boundaries_ = boundary_gathers_ || (prepared.volumes && !prepared.RecordVolume());
    prepared.PrepareEffects(scatters_.size());
    if (!packed_enabled_)
      moving_plan_ = prepared.Build(moving_source_cells_, rolling_band_ != 0, neutral_faces_);
    std::vector<beamz::cuda::moving::Scatter> moving_scatters;
    moving_scatters.reserve(scatters_.size());
    for(int group=0;group<9;++group){
      for(const auto& s:scatters_)if(3*s.timing+s.component==group){
        moving_scatters.push_back({static_cast<const int32_t*>(s.indices.data),
          static_cast<const int32_t*>(s.ends.data),static_cast<const float*>(s.coefficients.data),
          static_cast<const float*>(s.waveform.data),int(s.indices.dims[0]),int(s.waveform.dims[0])});
      }
      moving_workspace_.scatter_offsets[group+1]=int(moving_scatters.size());
    }
    std::vector<beamz::cuda::moving::VolumeRecording> volumes;
    if(prepared.RecordVolume())for(int component=0;component<6;++component){
      for(const auto& record:moving_recordings)if(record.plan.component==component&&!record.host_indices.bytes)
        volumes.push_back({static_cast<float*>(record.plan.frames.data),int(record.plan.frames.dims[1]),
                           record.plan.interval,int(record.destination.frames),record.plan.sign});
      moving_workspace_.volume_offsets[component+1]=int(volumes.size());
    }
    if (!packed_enabled_) CertifyMovingTiles(packed_e, depth);
    prepared.PrepareObservations<true>();
    const auto& sparse = prepared.sparse;
    moving_dft_tiles_ = prepared.dft_tiles;
    moving_storage_ = prepared.storage;
    moving_cut_=cut;
    if (packed_enabled_) {
      if (!prepared.CanPack(packet_.attributes.boundary_code) ||
          prop.major < 8 || prop.sharedMemPerBlockOptin < beamz::cuda::packed::SharedBytes)
        throw std::invalid_argument("unsupported packed temporal packet or shared memory limit");
      packed_plan_ = std::make_unique<beamz::cuda::packed::Plan>(
          beamz::cuda::packed::MakePlan(prepared.shape, prepared.widths[0].low));
      // Initial fields and all twelve convolution histories must start at
      // zero. External checkpoint uploads disable the reflection reduction.
      bool zero_start = scatters_.empty();
      for (int i = 0; i < 18; ++i) zero_start &= packet_.host[packet_.state[i]].zero;
      packed_zero_ = zero_start;
      packed_plan_->can_use_zero_boundary = zero_start;
      packed_plan_->zero_start = zero_start && packed_sparse_;
      if (packed_plan_->zero_start && !observation.keys.empty())
        packed_plan_->monitor_steps = packed_monitor_steps_;
      packed_plan_->mirror_allowed = zero_start && packed_mirror_;
      moving_macro_slab_ = {};
      moving_macro_slab_.macro_count = macros;
      moving_macro_slab_.overlap_slots = raw_slots;
      moving_macro_slab_.observation_slots = 1;
      moving_macro_slab_.observation_end = !observation.keys.empty();
      moving_plan_.trail_floats = 0;
      if (packed_plan_->bank_floats != packed_bank_floats_)
        throw std::logic_error("packed field storage differs from planned support");
      moving_extra_bytes_ = moving_storage_.SingleSlot() + packed_plan_->Bytes()
                          - packed_bank_floats_ * sizeof(float);
    } else if(rolling_band_){
      auto retained = cut;
      if (retained[0] == 0) {
        // A raw DFT gather can explicitly observe an unowned overlap cell.
        // That entire side must keep the original evolution across exchanges.
        auto first = observation.keys.begin();
        for (int component = 0; component < 6; ++component) {
          const auto& field = packet_.inputs[component];
          const int64_t plane = field.dims[1] * field.dims[2];
          const int64_t base = observation.field_base[component];
          const auto end = std::lower_bound(first, observation.keys.end(), base + field.dims[0] * plane);
          if (first != end) {
            if (retained[1] >= 0 && *first < base + retained[1] * plane) retained[1] = -1;
            if (retained[2] >= 0 && end[-1] >= base + retained[2] * plane) retained[2] = -1;
          }
          first = end;
        }
      }
      namespace rolling = beamz::cuda::rolling;
      const int nz = prepared.shape[0];
      rolling_plan_=std::make_unique<rolling::Plan>(packed_e
          ? rolling::MakePlan(prepared.shape, rolling_band_, retained, macros * depth,
                              prepared.source_z, depth, !packet_.attributes.cpml_enabled)
          : rolling::MakeSlabPlan(nz, rolling_band_, prepared.source_z));
      moving_workspace_.rolling = rolling_plan_.get();
      moving_workspace_.rolling_band = packed_e ? rolling::BandSpan(nz, rolling_band_)
                                               : rolling::SlabSpan(nz, rolling_band_);
      if (packed_e && lossless && std::string(prop.name) == "NVIDIA GeForce RTX 3090" &&
          *std::max_element(prepared.shape.begin(), prepared.shape.end()) < INT32_MAX / 4)
        rolling_plan_->support = InitialSourceSupport(moving_workspace_.rolling_band);
      moving_macro_slab_={};moving_macro_slab_.macro_count=macros;moving_macro_slab_.overlap_slots=raw_slots;
      moving_macro_slab_.observation_slots=1;moving_macro_slab_.observation_end=observation.keys.empty()?0:1;
      moving_macro_slab_.level_count=1;moving_macro_slab_.macro_level_stride=1;moving_macro_slab_.max_frontier=moving_plan_.max_frontier;
      moving_plan_.trail_floats = 0;
      moving_extra_bytes_ = moving_storage_.Rolling(moving_plan_) + rolling_plan_->mask_bytes;
    } else {
      moving_extra_bytes_ = prepared.Wavefront(moving_plan_, moving_macro_slab_, macros, raw_slots,
                                               scheduling_sms, true);
    }
    moving_macro_slab_.scheduling_sms = scheduling_sms;
    const int observation_slots = moving_workspace_.raw_slots = moving_macro_slab_.observation_slots;
#if BEAMZ_CUDA_NATIVE_MOVING_PARALLEL_POLICIES
    if (!packed_enabled_) {
      if(!BEAMZ_CUDA_NATIVE_MOVING_POLICIES)throw std::invalid_argument("parallel moving requires policy partition");
      if (!policies_) policies_ = std::make_unique<Policies>();
      if (!moving_policy_fork_) moving_policy_fork_ = std::make_unique<Event>(cudaEventDisableTiming, "create moving dependency event");
      for (size_t index = 0; index < policies_->size(); ++index) {
        moving_workspace_.policy_streams[index] = (*policies_)[index].stream.value;
        moving_workspace_.policy_done_events[index] = (*policies_)[index].done.value;
      }
      moving_workspace_.policy_fork_event = moving_policy_fork_->value;
      moving_workspace_.parallel_policies = true;
    }
#endif
    size_t free,total;Check(cudaMemGetInfo(&free,&total),"query moving admission");
    if(moving_extra_bytes_+(256ULL<<20)>free)throw std::invalid_argument("moving workspace plus256MiB reserve exceeds actual free GPU memory");
    auto& upload = moving_uploads_;
    upload.stream = stream_.value;
    if (rolling_band_ && rolling_plan_->mask_bytes)
      moving_workspace_.rolling_masks = upload.Allocate<uint8_t>(rolling_plan_->mask_bytes);
    if (packed_plan_) {
      auto& plan = *packed_plan_;
      plan.storage = packed_bank_;
      plan.profiles = upload.Allocate<float>(plan.ProfileFloats());
      plan.device_tiles = upload.Allocate<beamz::cuda::packed::Tile>(plan.capacity);
    }

    if (!moving_scatters.empty()) moving_workspace_.scatters = upload.Copy(moving_scatters);
    if (!volumes.empty()) moving_workspace_.volumes = upload.Copy(volumes);
    std::vector<std::vector<int32_t>> recorder_indices(moving_recordings.size());
    for(size_t i=0;i<moving_recordings.size();++i){
      const auto& rec=moving_recordings[i];
      if(!rec.host_indices.bytes)continue;
      const int component=rec.plan.component;
      const int64_t base=observation.field_base[component];
      const auto* input=static_cast<const int32_t*>(rec.host_indices.data);
      auto& output=recorder_indices[i];output.reserve(rec.host_indices.bytes/sizeof(int32_t));
      for(size_t j=0;j<rec.host_indices.bytes/sizeof(int32_t);++j){
        const auto key=base+input[j];
        const auto& field=packet_.inputs[component];
        const int64_t nx=field.dims[2],ny=field.dims[1],index=input[j];
        const int raw=BeamzMovingRawOffset(sparse,component,int(index/(nx*ny)),int((index/nx)%ny),int(index%nx));
        if(raw<0||size_t(raw)>=observation.keys.size()||observation.keys[raw]!=key)
          throw std::logic_error("moving recorder key was lost");
        output.push_back(raw);
      }
      auto& device = moving_recordings[i].moving_indices;
      device = rec.plan.indices;
      device.data = upload.Copy(output);
    }
    moving_workspace_.slab_tile_ids_device=static_cast<int32_t*>(upload(moving_macro_slab_.tile_ids.data(),moving_macro_slab_.device_bytes()));
    moving_workspace_.slab_policy_offsets_host=moving_macro_slab_.policy_offsets.data();
    moving_workspace_.slab_noio_counts_host=moving_macro_slab_.uniform_noio_counts.data();moving_workspace_.slab_observer_counts_host=moving_macro_slab_.uniform_observer_counts.data();
    moving_workspace_.slab_level_count=moving_macro_slab_.level_count;
    moving_workspace_.slab_slots_device = upload.Copy(moving_macro_slab_.slots);
    moving_workspace_.slab_max_frontier = moving_macro_slab_.max_frontier;
    moving_workspace_.slab_macro_stride = moving_macro_slab_.macro_level_stride;
    const bool wavefront = !rolling_band_ && !packed_enabled_;
    moving_workspace_.tile_ids_device = upload.Copy(moving_plan_.tile_ids, wavefront);
    moving_workspace_.slots_device = upload.Copy(moving_plan_.slots, wavefront);
    moving_workspace_.tile_flags_device = upload.Copy(moving_plan_.tile_flags);
    moving_workspace_.trails = upload.Allocate<float>(moving_plan_.trail_floats);
    const size_t tags = wavefront ? size_t(moving_plan_.epochs) * moving_macro_slab_.max_frontier : 0;
    moving_workspace_.owner_tags = upload.Allocate<uint64_t>(tags, true);
    moving_workspace_.epoch = upload.Allocate<uint32_t>(wavefront, true);
    moving_workspace_.bad = upload.Allocate<int32_t>(1, true);
    moving_workspace_.uniform_observer_counts_host=moving_plan_.uniform_observer_counts.data();
    moving_workspace_.uniform_noio_counts_host=moving_plan_.uniform_noio_counts.data();
    moving_workspace_.policy_offsets_host=moving_plan_.policy_offsets.empty()?nullptr:moving_plan_.policy_offsets.data();
    moving_workspace_.rank_offsets_host=moving_plan_.rank_offsets.data();moving_workspace_.bulk_counts_host=moving_plan_.bulk_counts.data();
    std::copy(moving_plan_.counts.begin(),moving_plan_.counts.end(),moving_workspace_.counts);std::copy(moving_plan_.owned.begin(),moving_plan_.owned.end(),moving_workspace_.owned);
    moving_workspace_.max_frontier=moving_plan_.max_frontier;moving_workspace_.rank_count=moving_plan_.bulk_counts.size();moving_workspace_.tile_count=moving_plan_.tile_ids.size();moving_workspace_.depth=depth;moving_workspace_.epochs=moving_plan_.epochs;moving_workspace_.trail_floats=moving_plan_.trail_floats;
#if BEAMZ_CUDA_NATIVE_SPARSE_OBSERVATION
    moving_workspace_.observation_tiles = upload.Copy(sparse.coarse);
    moving_workspace_.observation_leaf = reinterpret_cast<const int32_t*>(upload.Copy(sparse.leaf));
    std::copy(sparse.origin.begin(),sparse.origin.end(),moving_workspace_.observation_origin);
    std::copy(sparse.grid.begin(),sparse.grid.end(),moving_workspace_.observation_grid);
#endif
    auto&obs=moving_workspace_.observation;
    obs.values = upload.Allocate<float>(observation.keys.size() * depth * observation_slots);
    obs.key_count = observation.keys.size();
    std::copy(observation.field_base.begin(), observation.field_base.end(), obs.field_base);
    obs.mask_nz = observation.mask_shape[0];
    obs.mask_ny = observation.mask_shape[1];
    obs.mask_nx = observation.mask_shape[2];
    auto* phases = static_cast<float*>(upload(nullptr, moving_storage_.phases));
    auto* remapped = upload.Copy(observation.remapped_indices);
    const auto* offsets = prepared.rows.empty() ? nullptr : upload.Copy(prepared.rows);
    if (program.monitors) {
      moving_dft_ = std::make_unique<MovingDft>();
      auto& dft = *moving_dft_;
      dft.magnetic = program.h_ab;
      dft.electric = program.e_ab;
      dft.monitors = *program.monitors;
      dft.width = int(prepared.width);
      dft.phases = phases;
      dft.remapped = remapped;
      dft.offsets = offsets;
      if (dft.width == 4) dft.monitors.indices.data = remapped;
      const auto field = ObservationField(0);
      for (int component = 0; component < 3; ++component)
        dft.magnetic.outputs[component] = dft.electric.outputs[component] = field;
    }
    static std::atomic<uint64_t> next_plan_id{1};
    moving_plan_id_=next_plan_id.fetch_add(1,std::memory_order_relaxed);
    if(rolling_band_)Check(static_cast<cudaError_t>(BeamzPrepareNativeRolling(stream_.value,program,outputs_.data(),moving_workspace_)),"compile rolling CUDA tile effects");
    // Source and monitor locations are immutable. Reuse the existing
    // preparation fence to find empty launch classes once, before capture.
    std::vector<beamz::cuda::rolling::TileTrace> dispatch;
    if (rolling_plan_ && (rolling_plan_->support.cpml || rolling_plan_->support.pec_monitor)
        && rolling_plan_->mask_bytes) {
      dispatch.resize(rolling_plan_->mask_bytes / sizeof(dispatch[0]));
      Check(cudaMemcpyAsync(dispatch.data(), moving_workspace_.rolling_masks,
                            rolling_plan_->mask_bytes, cudaMemcpyDeviceToHost, stream_.value),
            "read rolling CUDA tile effects");
    }
    if (packed_plan_)
      Check(static_cast<cudaError_t>(beamz::cuda::packed::Prepare(
          stream_.value, program, outputs_.data(), moving_workspace_, *packed_plan_)),
          "prepare packed temporal tiles");
    stream_.Finish("finish moving workspace preparation");
    if (!dispatch.empty()) rolling_plan_->Summarize(dispatch.data());
    if (upload.bytes != moving_extra_bytes_)
      throw std::logic_error("temporal allocation differs from planned storage");
    // Per-rank ranges stay live on the host. The device owns the tile maps.
    std::vector<int32_t>().swap(moving_plan_.tile_ids);
    std::vector<int32_t>().swap(moving_plan_.slots);
    std::vector<uint8_t>().swap(moving_plan_.tile_flags);
    std::vector<int32_t>().swap(moving_macro_slab_.tile_ids);
    std::vector<int32_t>().swap(moving_macro_slab_.slots);
    std::vector<beamz::cuda::moving::SourceCell>().swap(moving_source_cells_);
    for(auto& record:moving_recordings)record.host_indices={};
    resident_bytes_+=moving_extra_bytes_;moving_ready_=true;
    RetireUploadedHostArrays();

  }
  cudaError_t EnqueueTail(const BeamzProgramLaunch& program, int first, int end) {
    const BeamzNativeStepEffects effects{&NativeSession::EnqueueEffects, this, {}};
    for (int offset = first; offset < end; ++offset) {
      const int error = scatters_.empty() && recordings_.empty()
          ? BeamzEnqueueProgramStepAt(stream_.value, program, offset)
          : BeamzEnqueueProgramStepAtWithEffects(stream_.value, program, offset, effects);
      if (error) return static_cast<cudaError_t>(error);
    }
    return cudaSuccess;
  }

  cudaError_t EnqueueObservations(int offset, int raw_step) {
    if (moving_dft_) {
      const auto& dft = *moving_dft_;
      const auto error = BeamzEnqueueTemporalDft(stream_.value, dft.magnetic, dft.electric, dft.monitors,
          offset, raw_step, moving_workspace_.depth, dft.phases, nullptr, dft.offsets,
          dft.remapped, dft.width, moving_dft_tiles_);
      if (error != cudaSuccess) return error;
    }
    return static_cast<cudaError_t>(EnqueueMovingRecorders(offset, raw_step));
  }

  cudaError_t EnqueueBlock(const BeamzProgramLaunch& program, int offset, bool observe) {
    const int error = BeamzEnqueueNativeAsymmetric(stream_.value, program, outputs_.data(), offset, moving_workspace_);
    if (error || !observe) return static_cast<cudaError_t>(error);
    return EnqueueObservations(offset, 0);
  }

  cudaError_t EnqueueSlab(const BeamzProgramLaunch& program, int offset, int first, int last) {
    const auto& slab = moving_macro_slab_;
    const int depth = moving_workspace_.depth;
    if (rolling_band_) {
      for (int block = 0; block < slab.macro_count; ++block) {
        const auto error = EnqueueBlock(program, offset + block * depth, slab.observation_end != 0);
        if (error != cudaSuccess) return error;
      }
      return cudaSuccess;
    }
    const auto advance = [&](int stop) {
      return static_cast<cudaError_t>(BeamzEnqueueNativeMacroSlab(
          stream_.value, program, outputs_.data(), offset, moving_workspace_, first, stop, first == 0));
    };
    for (int block = 0; slab.observation_end && block < slab.macro_count; ++block) {
      const int stop = slab.observation_end + block * slab.macro_level_stride;
      if (stop <= first || stop > last) continue;
      auto error = advance(stop);
      if (error != cudaSuccess) return error;
      const int raw_step = (block % slab.observation_slots) * depth;
      error = EnqueueObservations(offset + block * depth, raw_step);
      if (error != cudaSuccess) return error;
      first = stop;
    }
    return first < last ? advance(last) : cudaSuccess;
  }

  template <typename Enqueue>
  void SubmitMoving(int first, int last, const char* operation, Enqueue enqueue) const {
    if (moving_direct_submission_) return Check(enqueue(), operation);
    std::string key = "native-temporal";
    key.append(reinterpret_cast<const char*>(&moving_plan_id_), sizeof(moving_plan_id_));
    const int steps = launch_.program.nsteps;
    for (const int value : {steps, first, last})
      key.append(reinterpret_cast<const char*>(&value), sizeof(value));
    key += RecordingKey(steps);
    const auto& attributes = packet_.attributes;
    Check(BeamzLaunchGraph(stream_.value, key, attributes.cuda_flags & kBeamzGraphCache,
                           attributes.graph_cache_capacity, enqueue), operation);
  }

  void LaunchMoving(const BeamzProgramLaunch& program, bool first, bool last) {
    const int steps = program.nsteps;
    const int depth = moving_workspace_.depth;
    const int slab_steps = moving_macro_slab_.macro_count * depth;
    // A zero state is already in both layouts after a single clear.
    // The graph for a continuation must still import the canonical state.
    const bool clear = first && packed_zero_ && !packed_restored_ && step_ == initial_step_;
    const int stage = packed_plan_ ? 1 + int(first) + 2 * int(last) + 4 * int(clear) : 1;
    const int mode = packed_plan_ ? int(packed_plan_->mirror) + 2 * int(packed_plan_->skip_empty)
                                      + 4 * int(packed_plan_->zero_boundary) : 0;
    SubmitMoving(-1 - mode, -stage,
                 "execute native temporal schedule", [&]() -> cudaError_t {
      int offset = 0;
      if (packed_plan_ && steps >= 2 * depth) {
        namespace packed = beamz::cuda::packed;
        const auto& plan = *packed_plan_;
        int error = clear ? cudaMemsetAsync(plan.storage, 0, plan.bank_floats * sizeof(float), stream_.value)
                          : first ? packed::Convert(stream_.value, outputs_.data(), plan, true) : 0;
        if (error) return static_cast<cudaError_t>(error);
        // Pairs return fields and histories to bank zero. Internal graph
        // boundaries consume raw observations and require no transposes.
        const int stop = steps / (2 * depth) * (2 * depth);
        for (; offset < stop; offset += depth) {
          error = packed::Advance(stream_.value, program, outputs_.data(), moving_workspace_, plan,
                                  offset, first && !offset && !clear, last && offset + depth == stop);
          if (!error) error = EnqueueObservations(offset, 0);
          if (error) return static_cast<cudaError_t>(error);
        }
        error = last ? packed::Convert(stream_.value, outputs_.data(), plan, false) : 0;
        if (error) return static_cast<cudaError_t>(error);
      }
      while (!packed_plan_ && !rolling_band_ && steps - offset >= slab_steps) {
        const auto error = EnqueueSlab(program, offset, 0, moving_macro_slab_.level_count);
        if (error != cudaSuccess) return error;
        offset += slab_steps;
      }
      while (!packed_plan_ && steps - offset >= depth) {
        const auto error = EnqueueBlock(program, offset, true);
        if (error != cudaSuccess) return error;
        offset += depth;
      }
      const auto error = offset < steps ? EnqueueTail(program, offset, steps)
          : volume_boundaries_ ? EnqueueFrames(stream_.value, program, step_ + steps, true) : cudaSuccess;
      return error == cudaSuccess ? EnqueueClocks(steps) : error;
    });
  }

  BeamzBuffer ObservationField(int raw) const {
    const auto& obs = moving_workspace_.observation;
    return {obs.values + size_t(raw) * obs.key_count, 3, kBeamzF32,
            {1, 1, obs.key_count, 0}, obs.key_count, obs.key_count};
  }

  int EnqueueMovingRecorders(int offset, int raw_step_offset) {
    for (const auto& record : recordings_) {
      if (!record.moving_indices.data) continue;
      auto plan = record.plan;
      plan.indices = record.moving_indices;
      const int interval = plan.interval;
      const int previous = (step_ + offset) / interval;
      const int last = record.Through(step_ + offset + moving_workspace_.depth);
      for(int frame=previous;frame<last;){
        ++frame;
        const int raw=raw_step_offset+frame*interval-step_-offset-1;
        const auto field = ObservationField(raw);
        const auto error=BeamzEnqueueNativeRecorderFrame(stream_.value,field,plan,frame-step_/interval-1);
        if(error!=cudaSuccess)return error;
      }
    }
    return cudaSuccess;
  }

#endif

  std::unique_lock<std::mutex> Guard() const {
    std::unique_lock<std::mutex> guard(mutex_, std::defer_lock);
    // Another Python thread must not hold the GIL while waiting for a session
    // whose GPU operation is about to reacquire it to return its result.
    { nb::gil_scoped_release release; guard.lock(); }
    return guard;
  }


  void RestoreBuffer(int index, const HostBuffer* checkpoint = nullptr) {
    const auto& input = packet_.host[index];
    const auto& field = packet_.inputs[index];
    if (!input.bytes) return;
    if (checkpoint ? checkpoint->literal_zero : input.zero)
      Check(cudaMemsetAsync(static_cast<char*>(field.data) - input.zero_prefix,
                            0, input.bytes + input.zero_prefix, stream_.value),
            checkpoint ? "clear continuation state" : "restore captured zero state");
    else if (!checkpoint && input.snapshot)
      Check(cudaMemcpyAsync(field.data, input.snapshot, input.bytes, cudaMemcpyDeviceToDevice,
                            stream_.value), "restore preserved device state");
    else TransferField(field, checkpoint ? checkpoint->data : input.data, input.bytes,
                       cudaMemcpyHostToDevice, stream_.value, checkpoint != nullptr);
  }

  void ClearDftCompensation() {
    const auto& monitors = launch_.monitors;
    if (monitors.compensation)
      Check(cudaMemsetAsync(monitors.compensation, 0,
                            2 * sizeof(float) * monitors.dft_re.dims[0], stream_.value),
            "clear DFT compensation");
  }

  void RestoreInitial() {
    ClearDftCompensation();
    packed_restored_ = false;
    last_nsteps_ = 0;
    step_ = initial_step_;
    elapsed_ = initial_elapsed_;
    for (int index : packet_.state) RestoreBuffer(index);
  }

  std::unique_lock<std::mutex> LockOpen() const {
    auto guard = Guard();
    if (closed_) throw std::runtime_error("native session is closed");
    return guard;
  }

  bool UploadLayers(const HostBuffer& host, BeamzBuffer& field) {
    LayerMap map;
    if (!map.Build(host)) return false;
    const auto* data = host.Values<float>();
    const int plane = field.plane_stride;
    std::vector<float> values;
    values.reserve(map.size);
    for (size_t z = 0; z < map.offsets.size(); ++z) {
      if (z && map.offsets[z] == map.offsets[z-1]) continue;
      const auto* p = data + z * (host.plane_pitch ? host.plane_pitch : size_t(plane));
      values.insert(values.end(), p, p + (map.offsets[z] < 0 ? 1 : plane));
    }
    field.compact_slots = allocations_.Copy(map.offsets);
    field.data = allocations_.Copy(values);
    stream_.Finish("upload layered material");
    layered_savings_ += map.Savings(host);
    return true;
  }

  void PrepareBuffers(bool layered) {
    layered = layered && ((generated_ && !mstep_) || (rolling_band_ && !packet_.attributes.metric_kind)) &&
              !shard_layout_ && !preserve_ && CanLayer(packet_);
    auto& upload = allocations_;
    upload.stream = stream_.value;
    upload.allocations.reserve(packet_.host.size());
    int span = 0, nz = INT32_MAX;
    const bool slab = rolling_band_ && packet_.host[packet_.electric+3].Is(kBeamzF32,3);
    if (rolling_band_) {
      for (size_t i = 0; i < kFieldCount; ++i)
        nz = std::min(nz, int(packet_.inputs[i].dims[0]));
      span = slab ? beamz::cuda::rolling::SlabSpan(nz, rolling_band_)
                  : beamz::cuda::rolling::BandSpan(nz, rolling_band_);
    }
    // Uniform electric block headers are contiguous prefixes of a single
    // immutable array. Staggered supports may have different block counts.
    const int codes = packet_.electric + 3;
#if BEAMZ_CUDA_NATIVE_MOVING
    // Read the palette before upload-only host buffers are retired.
    finite_cpml_ = !slab && FiniteCpml();
    finite_uniform_pec_ = rolling_band_ && !packet_.attributes.cpml_enabled &&
                          packet_.attributes.boundary_code == 63;
    for (int c = packet_.electric; c < codes && finite_uniform_pec_; ++c) {
      const auto& table = packet_.host[c];
      finite_uniform_pec_ = table.Is(kBeamzF32, 1) && table.bytes == sizeof(float) &&
                            table.data && std::isfinite(*table.Values<float>());
    }
#endif
    const auto* shared = packet_.host[codes].data;
    size_t max_bytes = 0, total_bytes = 0;
    for (int c = 0; c < 3; ++c) {
      const auto& input = packet_.host[codes + c];
      total_bytes += input.bytes;
      if (!input.Is(kBeamzS32, 2) || input.data != shared) shared = nullptr;
      max_bytes = std::max(max_bytes, input.bytes);
    }
    if (shared) {
      immutable_aliases_ += 2;
      immutable_gpu_alias_bytes_ += total_bytes - max_bytes;
    }
    // Canonical state occupies the low endpoint of each sliding region.
    beamz::cuda::packed::Plan layout{};
    if (packed_enabled_) {
      const auto* fields = packet_.inputs.data();
      const auto& d = fields[0].dims;
      const int64_t nx = fields[1].dims[2], ny = d[1], nz = d[0];
      if (nx < 48 || ny < 48 || nz < 48 || nx > INT32_MAX || ny > INT32_MAX ||
          nz > INT32_MAX || (nx + 1) * (ny + 1) > INT32_MAX / (nz + 1))
        throw std::invalid_argument("invalid packed field extent");
      layout = beamz::cuda::packed::Layout(
          {int(nz), int(ny), int(nx)}, packet_.attributes.boundary_code >> 8);
      packed_bank_floats_ = layout.bank_floats;
      packed_bank_ = upload.Allocate<float>(packed_bank_floats_);
    }
    std::map<std::string, int> immutable;
    for (int index = 0; index < int(packet_.host.size()); ++index) {
      packet_.PlanInput(index, mstep_, rolling_band_ != 0 || packed_enabled_, preserve_);
      auto& host = packet_.host[index];
      auto& descriptor = packet_.inputs[index];
      const bool capture = host.keep != PreparedPacket::Upload;
      if (shared && index >= codes && index < codes + 3) {
        descriptor.data = index == codes ? upload(shared, max_bytes) : packet_.inputs[codes].data;
        if (capture) host.Capture(numpy_);
        continue;
      }
      if (host.role == PreparedPacket::Immutable && host.bytes) {
        auto identity = descriptor;
        identity.data = host.array.ptr();
        std::string key(1, capture || host.material);
        BeamzAppendBufferKey(&key, identity);
        const auto [entry, inserted] = immutable.emplace(std::move(key), index);
        if (!inserted) {
          static_cast<HostBuffer&>(host) = packet_.host[entry->second];
          descriptor = packet_.inputs[entry->second];
          ++immutable_aliases_;
          immutable_gpu_alias_bytes_ += host.bytes;
          if (capture) immutable_host_alias_bytes_ += host.bytes;
          continue;
        }
      }
      const auto original = host.array;
      if (capture) host.Capture(numpy_);
      if (shard_layout_ && index < int(kFieldCount) && host.Is(kBeamzF32, 3)) {
        const int nx = int(descriptor.dims[2]);
        if (nx >= 64 && nx % 32) {
          descriptor.compact_ny = -1;
          descriptor.row_stride = nx / 32 * 32;
          descriptor.plane_stride = descriptor.row_stride * int(descriptor.dims[1]);
        }
      }
      if (layered && host.material && UploadLayers(host, descriptor)) {
        ReleaseMappedPages(original, stream_.value);
        continue;
      }
      // Non-layered paths always consume tightly packed material storage.
      if (host.plane_pitch) host.Capture(numpy_);
      const auto cpml = [&](int start) { return index >= start && index < start + kCpmlTermCount; };
      if (packed_enabled_ && (index < kFieldCount || cpml(kCpmlHPsiInputOffset) || cpml(kCpmlEPsiInputOffset))) {
        const bool electric = cpml(kCpmlEPsiInputOffset);
        const int term = index - (electric ? kCpmlEPsiInputOffset : kCpmlHPsiInputOffset);
        const bool field = index < kFieldCount;
        const auto& region = field ? layout.fields : layout.history[beamz::cuda::moving::kCpmlAxes[term]];
        const int slot = field ? index : 2 * int(electric) + int(term == 2 || term >= 4);
        if (host.bytes > region.slot * sizeof(float))
          throw std::invalid_argument("canonical state exceeds packed component slot");
        descriptor.data = packed_bank_ + region.base + slot * region.slot;
        if (host.literal_zero)
          Check(cudaMemsetAsync(descriptor.data, 0, host.bytes, stream_.value), "clear packed field");
        else TransferField(descriptor, host.data, host.bytes, cudaMemcpyHostToDevice, stream_.value);
      } else if (host.deferred) descriptor.data = upload(nullptr, 0);
      else if (host.role == PreparedPacket::Final) descriptor.data = packet_.inputs[index - packet_.graph].data;
      else {
        const size_t guard = RollingGuardBytes(descriptor, index, span, nz, slab);
        auto* memory = static_cast<char*>(upload(nullptr, host.bytes + guard, host.literal_zero));
        descriptor.data = memory + guard;
#if BEAMZ_CUDA_NATIVE_MOVING
        if ((finite_uniform_pec_ || finite_cpml_) && host.zero && guard) {
          host.zero_prefix = guard;
          if (!host.literal_zero)
            Check(cudaMemsetAsync(memory, 0, guard, stream_.value), "clear rolling field prefix");
        }
#endif
        if (!host.literal_zero && host.bytes)
          TransferField(descriptor, host.data, host.bytes, cudaMemcpyHostToDevice, stream_.value);
      }
      ReleaseMappedPages(original, stream_.value);
    }
#if BEAMZ_CUDA_NATIVE_MOVING
    if (mstep_ && packet_.attributes.cpml_enabled)
      neutral_faces_ = TransparentCpmlFaces(packet_.host.data(), packet_.attributes.boundary_code);
#endif
    const auto read = [&](int slot, int type, auto& target) {
      const auto& host = packet_.host[packet_.monitor + slot];
      if (!host.Is(type, 0) || host.bytes != sizeof(target))
        throw std::invalid_argument("native clocks must be scalar float32/int32");
      if (host.data) std::memcpy(&target, host.data, sizeof(target));
    };
    float origin = 0;
    read(kMonitorTimeInput, kBeamzF32, origin);
    read(kMonitorCurrentStepInput, kBeamzS32, initial_step_);
    read(kMonitorElapsedStepsInput, kBeamzS32, initial_elapsed_);
    if (initial_step_ < 0 || initial_elapsed_ < 0 || !std::isfinite(origin))
      throw std::invalid_argument("native clocks require nonnegative steps and finite origin");
    clock_time_ = upload.Allocate<float>(1);
    resident_bytes_ = upload.bytes;
    if (preserve_) for (int index : packet_.state) {
      auto& host = packet_.host[index];
      if (!host.zero) host.snapshot = upload(packet_.inputs[index].data, host.bytes, false, cudaMemcpyDeviceToDevice);
    }
    preserve_bytes_ = upload.bytes - resident_bytes_;
  }

  cudaError_t EnqueueClocks(int nsteps) {
    const auto* monitor = packet_.inputs.data() + packet_.monitor;
    return BeamzNativeAdvanceClocks(stream_.value, static_cast<int*>(monitor[kMonitorCurrentStepInput].data),
        static_cast<int*>(monitor[kMonitorElapsedStepsInput].data),
        static_cast<const float*>(monitor[kMonitorTimeInput].data), clock_time_, packet_.attributes.dt, nsteps);
  }

  void UpdateClocks(int nsteps) {
    Check(EnqueueClocks(nsteps), "advance native clocks");
  }


#if BEAMZ_CUDA_NATIVE_MOVING
  size_t moving_uniform_bulk_=0,moving_uniform_noio_=0,moving_uniform_observer_=0,moving_uniform_prefix_bytes_=0;
  bool moving_ready_ = false, volume_boundaries_ = false;
  size_t retired_coefficient_host_bytes_=0;
  size_t moving_extra_bytes_ = 0;
  MovingFootprint moving_storage_{};
  std::array<int,3> moving_cut_{-1,-1,-1};
  BeamzNativeMovingMacroSlab moving_macro_slab_;
  BeamzNativeMovingPlan moving_plan_;
  int neutral_faces_ = 0;
  std::unique_ptr<beamz::cuda::rolling::Plan> rolling_plan_;
  std::unique_ptr<beamz::cuda::packed::Plan> packed_plan_;
  bool packed_enabled_ = false;
  int packed_monitor_steps_ = 0;
  bool packed_zero_ = false;
  bool packed_mirror_ = false, packed_restored_ = false, packed_sparse_ = false;
  float* packed_bank_ = nullptr;
  size_t packed_bank_floats_ = 0;
  bool moving_direct_submission_=false;
  bool finite_uniform_pec_ = false, finite_cpml_ = false, restored_ = false;
  BeamzNativeMovingWorkspace moving_workspace_{};
  std::vector<beamz::cuda::moving::SourceCell> moving_source_cells_;
  struct MovingDft {
    BeamzLaunch magnetic, electric;
    BeamzDftGroupLaunch monitors;
    float* phases;
    const int32_t *offsets, *remapped;
    int width;
  };
  std::unique_ptr<MovingDft> moving_dft_;
  uint64_t moving_dft_tiles_=0;
  DeviceUploads moving_uploads_;
  size_t retired_upload_host_bytes_=0;
  uint64_t moving_plan_id_=0;
#if BEAMZ_CUDA_NATIVE_MOVING_PARALLEL_POLICIES
  using Policies = std::array<MovingPolicy, 6>;
  std::unique_ptr<Policies> policies_;
  std::unique_ptr<Event> moving_policy_fork_;
#endif
#endif
  bool allow_peer_packets_=true;
  int rolling_band_=0, moving_macros_=kSlabMacros;
  PreparedPacket packet_;
  mutable std::mutex mutex_;
  bool preserve_ = false, mstep_ = true, generated_ = false, shard_layout_ = false, closed_ = false;
  int initial_step_ = 0, initial_elapsed_ = 0, step_ = 0, elapsed_ = 0;
  int last_nsteps_ = 0;
  uint64_t runs_ = 0;
  size_t resident_bytes_ = 0, preserve_bytes_ = 0, layered_savings_ = 0;
  std::shared_ptr<std::atomic<size_t>> checkpoint_bytes_ = std::make_shared<std::atomic<size_t>>(0);
  size_t immutable_aliases_=0,immutable_gpu_alias_bytes_=0,immutable_host_alias_bytes_=0;
  nb::module_ numpy_;
  const int device_ = CurrentDevice();
  Stream stream_;
  std::unique_ptr<ShardResources> shard_;
  struct ChunkEvents { Event start, ready, finished; };
  Event start_, end_;
  std::deque<ChunkEvents> chunk_events_;
  DeviceUploads allocations_;
  float* clock_time_ = nullptr;
  std::array<const double*, 3> diagnostic_interpolation_{};
  std::array<int, 3> diagnostic_ownership_{-1, 0, 0};
  double diagnostic_domain_measure_ = 0;
  std::vector<BeamzDiagnosticMaterial> diagnostic_materials_;
  DeviceUploads diagnostics_;
  BeamzDiagnosticPartial* diagnostic_partials_ = nullptr;
  struct MonitorReduction {
    struct Row { size_t offset, previous; int frequencies, points; };
    std::vector<Row> rows;
    DeviceUploads storage;
    const float *real = nullptr, *imag = nullptr;
    float *previous = nullptr, *previous_imag = nullptr;
    BeamzDftNorms* partials = nullptr;
    BeamzDftResidual* residual = nullptr;
    bool ready = false;
  } monitor_;
  bool clamp_source_tails_ = false;
  std::vector<BeamzBuffer> outputs_;
  BeamzProgramStorage launch_;
};

}  // namespace

std::string DeviceUuid(const cudaDeviceProp& prop) {
  constexpr char digits[] = "0123456789abcdef";
  std::string uuid;
  for (unsigned char byte : prop.uuid.bytes) {
    uuid += digits[byte >> 4];
    uuid += digits[byte & 15];
  }
  return uuid;
}

nb::dict DeviceIdentity(const cudaDeviceProp& prop) {
  nb::dict result;
  result["uuid"] = DeviceUuid(prop);
  result["major"] = prop.major;
  result["minor"] = prop.minor;
  return result;
}

nb::dict CompiledDeviceInfo(int device){
 DeviceScope device_scope;
 if(device<0)device=device_scope.previous;
 else Check(cudaSetDevice(device),"select native device for query");
 int runtime=0,driver=0;
 cudaDeviceProp prop{};Check(cudaGetDeviceProperties(&prop,device),"query native properties");
 Check(cudaRuntimeGetVersion(&runtime),"query runtime version");Check(cudaDriverGetVersion(&driver),"query driver version");
 nb::dict r=DeviceIdentity(prop);r["name"]=prop.name;r["ordinal"]=device;
 r["multiprocessors"]=prop.multiProcessorCount;r["total_memory_bytes"]=prop.totalGlobalMem;
 r["shared_memory_per_block_optin"] = prop.sharedMemPerBlockOptin;
 size_t free_bytes=0,total_bytes=0;Check(cudaMemGetInfo(&free_bytes,&total_bytes),"query native memory");
 r["free_memory_bytes"]=free_bytes;r["runtime_version"]=runtime;r["driver_version"]=driver;
 return r;
}

void RegisterNativeCuda(nb::module_& module) {
  module.def("layered_savings", &LayeredSavings);
  module.attr("__version__") = kComponentVersion;
  module.attr("__abi_version__") = kAbiVersion;
  module.attr("compiled_split_dft_clock") = true;
  module.attr("compiled_dft_compensation_limit") = beamz::cuda::temporal::kDftFrequencyBatch;
  module.attr("compiled_affine_dft_window") = nb::make_tuple(kAffineDftBatch, kAffineDftDepth);
  for (const char* capability : {
      "compiled_tensor_diagnostics", "compiled_general_ordinary", "compiled_immutable_aliases", "compiled_shared_material_headers",
      "compiled_compact_temporal_indices", "compiled_clamped_source_tails", "compiled_compact_dft_components",
      "compiled_rectilinear", "compiled_one_field_bank", "compiled_zero_descriptors", "compiled_shard_rows",
      "generated_ordinary", "temporal_dft", "unified_temporal", "moving_key_only_observations",
      "moving_observation_row_rank", "moving_terminal_e_pruning", "moving_unified_sources",
      "compiled_rectilinear_planes", "compiled_mapped_electric_planes",
      "compiled_layered_rolling", "compiled_layered_depth4", "compiled_rolling_tiles", "compiled_rolling_pec", "compiled_deep_rolling", "compiled_layered_material", "compiled_rolling_material_trace", "compiled_rolling_volume_windows",
      "compiled_rolling_source_bounds", "compiled_rolling_cpml_bounds", "compiled_boundary_acquisition", "moving_block_uniform_e",
      "compiled_packed_temporal",
      "dynamic_macro_pipeline", "native_lazy_mstep_scratch", "moving_noio_uniform_e",
      "moving_observer_uniform_1024", "moving_compact_observer_dispatch", "moving_compact_noio_dispatch",
      "moving_noio_axis_bundle", "moving_noio_uniform_1024", "moving_noio_uniform_isotropic_only",
#if BEAMZ_CUDA_NATIVE_SPARSE_OBSERVATION
      "compiled_ragged_dft_gather", "compiled_affine_dft",
#endif
#if BEAMZ_CUDA_NATIVE_MOVING
      "compiled_temporal_boundary_widths", "compiled_temporal_packet_links", "compiled_transparent_halos",
      "compiled_shard_resource_cuts", "compiled_temporal_sources", "compiled_temporal_recorders",
      "compiled_temporal_diagonal_materials", "compiled_temporal_tensor", "compiled_budgeted_overlap",
      "compiled_observation_spacing",
#endif
      "jax_independent"}) module.attr(capability) = true;
  module.attr("compiled_electric_coefficient_math") = "cuda_fast_divide_f32";
  module.attr("compiled_coefficient_staging_bytes") = 32 << 20;
 module.def("electric_coefficient_table",[](nb::object values,float dt,float eps0){
   auto numpy=nb::module_::import_("numpy");
   auto input=Describe(values,numpy);
   if(input.descriptor.rank!=1||input.descriptor.element_type!=kBeamzF32||input.descriptor.dims[0]<1||input.descriptor.dims[0]>INT32_MAX)
     throw std::invalid_argument("A nonempty contiguous FP32 material table is required");
   auto output=numpy.attr("empty")(nb::make_tuple(input.descriptor.dims[0]),numpy.attr("float32"));
   auto destination=Describe(output,numpy);
   {
     nb::gil_scoped_release release;
     const size_t size=input.descriptor.dims[0],capacity=std::min(size,size_t(1)<<22);
     Stream stream;DeviceMemory source(capacity*sizeof(float)),target(capacity*sizeof(float));
     for(size_t start=0;start<size;start+=capacity){const size_t count=std::min(capacity,size-start),bytes=count*sizeof(float);
       Check(cudaMemcpyAsync(source.data,static_cast<const float*>(input.data)+start,bytes,cudaMemcpyHostToDevice,stream.value),"upload epsilon table");
       Check(BeamzEnqueueElectricCoefficients(stream.value,static_cast<const float*>(source.data),static_cast<float*>(target.data),int(count),dt,eps0),"lower electric coefficient table");
       Check(cudaMemcpyAsync(static_cast<float*>(const_cast<void*>(destination.data))+start,target.data,bytes,cudaMemcpyDeviceToHost,stream.value),"download electric coefficient table");
       stream.Finish("finish electric coefficient tile");
     }
   }
   return output;
 },"epsilon"_a,"dt"_a,"eps0"_a);

  module.attr("compiled_trail_surface_points") = beamz::cuda::moving::kTrailSurfacePoints;
  nb::class_<CompiledZeroBuffer>(module,"ZeroBuffer")
    .def(nb::init<std::vector<int64_t>,std::string>(),"shape"_a,"dtype"_a="float32")
    .def_prop_ro("shape",[](const CompiledZeroBuffer&z){return nb::cast(z.shape);})
    .def_prop_ro("dtype",[](const CompiledZeroBuffer&z){return nb::module_::import_("numpy").attr("dtype")(z.dtype);})
    .def_prop_ro("nbytes",&CompiledZeroBuffer::nbytes)
    .def_prop_ro("size",[](const CompiledZeroBuffer&z){return z.elements;});

  module.def("device_info",&CompiledDeviceInfo,"ordinal"_a=-1);
 module.def("device_identity", [] {
   cudaDeviceProp prop{};
   Check(cudaGetDeviceProperties(&prop, CurrentDevice()), "query native properties");
   return DeviceIdentity(prop);
 });
 module.def("begin_device_setup", [] {
   // Initialize the selected primary context while the caller compiles the CPU
   // plan. No Python objects or user streams are accessed on the worker.
   auto ready = std::async(std::launch::async, [device = CurrentDevice()] {
     Check(cudaSetDevice(device), "select native device");
     Check(cudaFree(nullptr), "initialize native device");
   }).share();
   return nb::cpp_function([ready] {
     { nb::gil_scoped_release release; ready.get(); }
     return CompiledDeviceInfo(-1);
   });
 });
  module.def("_device_count", []{
    int count = 0;
    Check(cudaGetDeviceCount(&count), "count native CUDA devices");
    return count;
  });
  module.def("_has_direct_exchange", &HasDirectExchange);
  module.def("_set_device", [](int ordinal){
    const int previous = CurrentDevice();
    if (previous != ordinal) Check(cudaSetDevice(ordinal), "select native CUDA device");
    return previous;
  });
  module.attr("compiled_depths")=nb::make_tuple(4,8,12,16,20,24,28,32);
  module.attr("compiled_program_sha256")=BEAMZ_CUDA_PHYSICS_SHA256;
  module.attr("compiled_dft_frequency_batch") = beamz::cuda::temporal::kDftFrequencyBatch;
  module.attr("compiled_cta_threads") = 1024;
  module.attr("compiled_shared_bytes") = 51812;
  module.attr("compiled_profile_shared_bytes") = 55268;
  module.attr("compiled_source_shared_bytes") = 58744;
  module.attr("compiled_owned_zyx") = nb::make_tuple(7, 15, 31);
  module.attr("moving_macro_slab_count") = kSlabMacros;
  module.attr("moving_raw_ring_slots") = 3;
  module.attr("compiled_raw_slots") = nb::make_tuple(2, 3, 4, 6, 8, 12, 16);
  module.attr("moving_noio_uniform_gated") = false;
  module.attr("moving_noio_uniform_threads") = 1024;
  module.attr("full_intermediates") = bool(BEAMZ_CUDA_MSTEP_FULL_INTERMEDIATES);
  module.attr("moving")=bool(BEAMZ_CUDA_NATIVE_MOVING);
#if BEAMZ_CUDA_NATIVE_MOVING
  module.attr("temporal_peer_staging_bytes") = beamz::cuda::halo::kEndpointBytes;
  module.def("moving_resource_plan",&MovingResourcePlan,"inputs"_a,"depth"_a=16,"raw_slots"_a=3,"scatters"_a=nb::tuple(),"recorders"_a=nb::tuple(),"tensor"_a=false,"budget"_a=SIZE_MAX,"minimum_overlap"_a=0,"scheduling_sms"_a=0,"macro_slab_count"_a=kSlabMacros,"partition_cut"_a=std::array<int,3>{-1,-1,-1},"boundary_code"_a=0,"rolling_band"_a=0,"packed_only"_a=false);
#endif
  module.attr("deep_d4") = false;
  module.attr("deep_admission_kind") = -1;
  module.def("deep_observation_plan", &DeepObservationPlan,
              "field_shapes"_a, "packed_indices"_a);
  nb::class_<NativeSession>(module, "NativeSession")
      .def(nb::init<nb::sequence, nb::dict, bool, std::string, bool>(),
           "inputs"_a, "attributes"_a, "preserve_inputs"_a=false,
           "kind"_a="mstep", "initialize_scratch"_a=true)
      .def("reset", &NativeSession::Reset)
      .def("restore_state", &NativeSession::RestoreState,
           "state_buffers"_a, "observation_origin"_a, "current_step"_a, "elapsed_steps"_a)
      .def("run", &NativeSession::Run, "nsteps"_a=-1)
      .def("run_schedule", &NativeSession::RunSchedule, "chunks"_a)
      .def("configure_effects", &NativeSession::ConfigureEffects,
           "tensor"_a, "scatters"_a, "recorders"_a, "chunk_steps"_a=256,"at_boundaries"_a=false)
      .def("rebind_recordings", &NativeSession::RebindRecordings)
      .def("_configure_shard", &NativeSession::ConfigureShard, "geometries"_a,
           "neighbors"_a = std::array<int,2>{-2,-2})
      #if BEAMZ_CUDA_NATIVE_MOVING
      .def_static("_run_temporal_partitions",&NativeSession::RunTemporalPartitions,
                  "owners"_a,"spans"_a,"axis"_a,"steps"_a,"window"_a,"depth"_a,"slots"_a,
                  "asynchronous"_a,"packet_links"_a=std::vector<bool>{})
#endif
      .def_static("_run_shards", &NativeSession::RunSharded)
      .def("configure_diagnostics", &NativeSession::ConfigureDiagnostics,
           "materials"_a, "axes"_a, "domain_measure"_a,
           "owned"_a=std::array<int,3>{-1,0,0}, "interpolation"_a=nb::tuple())
      .def("field_diagnostics", &NativeSession::FieldDiagnostics)
      .def("_configure_monitor_diagnostics", &NativeSession::ConfigureMonitorDiagnostics)
      .def("_monitor_diagnostics", &NativeSession::MonitorDiagnostics)
      .def("_clear_monitor_diagnostics", &NativeSession::ClearMonitorDiagnostics)
      .def("run_moving",&NativeSession::RunMoving,"chunks"_a,"depth"_a=16,"raw_slots"_a=3,"scheduling_sms"_a=0)
      .def("run_deep4", &NativeSession::RunDeep4, "chunks"_a)
      .def("probe", &NativeSession::Probe,"requests"_a)
      .def("download", &NativeSession::Download)
      .def("download_device_state", &NativeSession::DownloadDeviceState, "budget"_a)
      .def("download_into", &NativeSession::DownloadInto,
           "output_index"_a, "destination"_a)
      .def("clocks", &NativeSession::Clocks)
      .def("metadata", &NativeSession::Metadata)
      .def("close", &NativeSession::Close);
}
