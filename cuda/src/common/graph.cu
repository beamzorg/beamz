#include "graph.h"

#include <cstddef>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace {

// A graph executable stays alive until the event recorded after its most recent
// replay completes. The event gives cache eviction a non-blocking lifetime
// check instead of assuming that submission means completion.
struct GraphCacheEntry {
  cudaStream_t stream = nullptr;
  cudaGraphExec_t executable = nullptr;
  cudaEvent_t completion = nullptr;
  uint64_t last_used = 0;
  bool completion_recorded = false;

  GraphCacheEntry() = default;
  GraphCacheEntry(const GraphCacheEntry&) = delete;
  GraphCacheEntry& operator=(const GraphCacheEntry&) = delete;
  ~GraphCacheEntry() {
    if (completion) cudaEventDestroy(completion);
    if (executable) cudaGraphExecDestroy(executable);
  }
};

struct DeviceGraphCache {
  using Entry = std::unique_ptr<GraphCacheEntry>;
  std::unordered_map<std::string, Entry> entries;
  uint64_t use_clock = 0;

  cudaError_t Replay(decltype(entries)::iterator position, cudaStream_t stream,
                     Entry* rollback = nullptr) {
    auto& entry = *position->second;
    const auto error = cudaGraphLaunch(entry.executable, stream);
    if (error != cudaSuccess) {
      if (rollback) {
        *rollback = std::move(position->second);
        entries.erase(position);
      }
      return error;
    }
    entry.last_used = ++use_clock;
    const auto recorded = cudaEventRecord(entry.completion, stream);
    // Do not use an older event to free a newer in-flight launch. A context error
    // is returned to the caller and the process-lifetime cache remains safe.
    entry.completion_recorded = recorded == cudaSuccess;
    return recorded;
  }

  void Prune(size_t capacity) {
    while (entries.size() > capacity) {
      auto victim = entries.end();
      for (auto current = entries.begin(); current != entries.end(); ++current) {
        const auto& entry = *current->second;
        if (entry.completion_recorded && cudaEventQuery(entry.completion) == cudaSuccess &&
            (victim == entries.end() || entry.last_used < victim->second->last_used))
          victim = current;
      }
      if (victim == entries.end()) return;
      entries.erase(victim);
    }
  }
};

struct GraphCache {
  std::mutex mutex;
  // Graph executables and CUDA events belong to their creating device. Keep
  // independent LRU clocks per device so eviction never destroys a resource
  // while another device is current on the calling thread.
  std::unordered_map<int, DeviceGraphCache> devices;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t instantiations = 0;
  uint64_t instantiation_nanoseconds = 0;
};

GraphCache& CachedGraphs() {
  // CUDA contexts may already be gone when static destructors run. Retain this
  // deliberately bounded cache until process teardown instead.
  static auto* cache = new GraphCache();
  return *cache;
}

bool GraphCacheStatsEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("BEAMZ_CUDA_GRAPH_CACHE_STATS");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
  }();
  return enabled;
}

void ReportGraphCacheStatsLocked(const GraphCache& cache) {
  if (!GraphCacheStatsEnabled()) return;
  const uint64_t lookups = cache.hits + cache.misses;
  // Emit a first sample and periodic summaries. Diagnostics are strictly
  // opt-in so ordinary graph replays retain the same hot-path cost.
  if (lookups != 1 && lookups % 128 != 0) return;
  const double hit_rate = lookups == 0
                              ? 0.0
                              : 100.0 * static_cast<double>(cache.hits) / lookups;
  const double average_ms = cache.instantiations == 0
                                ? 0.0
                                : static_cast<double>(cache.instantiation_nanoseconds) /
                                      cache.instantiations / 1.0e6;
  std::fprintf(stderr,
               "BeamZ CUDA graph cache: hits=%llu misses=%llu hit_rate=%.1f%% "
               "mean_instantiate_ms=%.3f\n",
               static_cast<unsigned long long>(cache.hits),
               static_cast<unsigned long long>(cache.misses), hit_rate,
               average_ms);
}

template <typename... Values>
void Append(std::string* key, const Values&... values) {
  char bytes[(sizeof(Values) + ...)];
  char* next = bytes;
  const auto encode = [&](const auto& value) {
    std::memcpy(next, &value, sizeof(value));
    next += sizeof(value);
  };
  (encode(values), ...);
  key->append(bytes, sizeof(bytes));
}

void AppendBuffer(std::string* key, const BeamzBuffer& value) {
  Append(key, value.data, value.rank, value.element_type, value.row_stride, value.plane_stride,
         value.compact_slots, value.compact_ny, value.compact_nx, value.dims);
}

void AppendLaunch(std::string* key, const BeamzLaunch& value) {
  Append(key, value.abi_version, value.cuda_flags, value.phase, value.nterms, value.metric_kind,
         value.dt, value.resolution, value.inv_resolution, value.dt_over_eps, value.dt_over_mu,
         value.metallic_edges, value.uniform_cpml_thickness);
  for (const BeamzBuffer& buffer : value.inputs) AppendBuffer(key, buffer);
  for (const BeamzBuffer& buffer : value.metrics) AppendBuffer(key, buffer);
  for (const BeamzBuffer& buffer : value.outputs) AppendBuffer(key, buffer);
  Append(key, value.tensor != nullptr);
  if (value.tensor) {
    AppendBuffer(key, value.tensor->cross);
    AppendBuffer(key, value.tensor->origin);
    for (const auto& buffer : value.tensor->widths) AppendBuffer(key, buffer);
    for (const auto& buffer : value.tensor->curls) AppendBuffer(key, buffer);
  }
}

void AppendSourceGroup(std::string* key,
                       const BeamzSourceGroupLaunch& value) {
  AppendBuffer(key, value.coefficients);
  AppendBuffer(key, value.waveforms);
  AppendBuffer(key, value.starts);
  AppendBuffer(key, value.current_step);
  Append(key, value.component, value.timing, value.coincident, value.disjoint);
}

void AppendMonitors(std::string* key, const BeamzDftGroupLaunch& value) {
  for (const auto* buffer : {&value.indices, &value.weights, &value.frequencies,
                             &value.component_masks, &value.counts, &value.codes, &value.windows,
                             &value.dft_re, &value.dft_im, &value.dft_weight, &value.phase_sin,
                             &value.phase_cos, &value.phase_window, &value.pair_samples,
                             &value.time, &value.current_step, &value.elapsed_steps})
    AppendBuffer(key, *buffer);
  Append(key, value.monitor_count);
  Append(key, value.compensation);
  Append(key, value.window.data);
  Append(key, value.window.stride);
  Append(key, value.window.gather_blocks);
  Append(key, value.window.reduce_blocks);
}

}  // namespace

void BeamzReleaseStreamGraphs(int device, cudaStream_t stream) {
  GraphCache& cache = CachedGraphs();
  std::lock_guard<std::mutex> lock(cache.mutex);
  const auto found = cache.devices.find(device);
  if (found == cache.devices.end()) return;
  auto& entries = found->second.entries;
  for (auto it = entries.begin(); it != entries.end();) {
    if (it->second->stream == stream) it = entries.erase(it);
    else ++it;
  }
}

void BeamzAppendBufferKey(std::string* key, const BeamzBuffer& buffer) {
  AppendBuffer(key, buffer);
}

std::string BeamzGraphKey(const char* schedule, void* stream,
                          const BeamzProgramLaunch& program) {
  std::string key(schedule);
  key.push_back('\0');
  Append(&key, stream, program.field_bank_count, program.nsteps, program.schedule_flags);
  AppendLaunch(&key, program.h_ab);
  AppendLaunch(&key, program.e_ab);
  if (program.field_bank_count >= 2) {
    AppendLaunch(&key, program.h_ba);
    AppendLaunch(&key, program.e_ba);
  }
  if (program.field_bank_count == 3)
    for (const auto& field : program.pair_fields) AppendBuffer(&key, field);
  AppendBuffer(&key, program.pair_publication);
  Append(&key, program.source_group_count);
  for (int32_t index = 0; index < program.source_group_count; ++index) {
    AppendSourceGroup(&key, program.source_groups[index]);
  }
  const bool has_monitors = program.monitors != nullptr;
  Append(&key, has_monitors);
  if (has_monitors) AppendMonitors(&key, *program.monitors);
  return key;
}

cudaError_t BeamzLaunchGraph(cudaStream_t stream, const std::string& key,
                             bool cache_enabled, int32_t cache_capacity,
                             const std::function<cudaError_t()>& enqueue) {
  cache_enabled = cache_enabled && cache_capacity > 0;
  const size_t capacity = static_cast<size_t>(cache_capacity);
  GraphCache& cache = CachedGraphs();
  int device = -1;
  if (cache_enabled && cudaGetDevice(&device) != cudaSuccess) {
    // Capturing is still useful after a cache bookkeeping failure, but never
    // insert a resource whose owning device is unknown.
    cache_enabled = false;
  }
  if (cache_enabled) {
    std::lock_guard<std::mutex> lock(cache.mutex);
    DeviceGraphCache& device_cache = cache.devices[device];
    device_cache.Prune(capacity);
    const auto cached = device_cache.entries.find(key);
    if (cached != device_cache.entries.end()) {
      const auto error = device_cache.Replay(cached, stream);
      if (GraphCacheStatsEnabled()) {
        ++cache.hits;
        ReportGraphCacheStatsLocked(cache);
      }
      return error;
    }
    if (GraphCacheStatsEnabled()) ++cache.misses;
  }

  auto candidate = std::make_unique<GraphCacheEntry>();
  candidate->stream = stream;
  cudaGraph_t graph = nullptr;
  cudaError_t error =
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
  if (error != cudaSuccess) {
    (void)cudaGetLastError();
    return enqueue();
  }
  error = enqueue();
  const cudaError_t end_error = cudaStreamEndCapture(stream, &graph);
  if (error == cudaSuccess) error = end_error;
  const bool measure = cache_enabled && GraphCacheStatsEnabled();
  using Clock = std::chrono::steady_clock;
  if (error == cudaSuccess) {
    const auto start = measure ? Clock::now() : Clock::time_point{};
    error = cudaGraphInstantiate(&candidate->executable, graph, 0);
    if (measure) {
      const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
      std::lock_guard<std::mutex> lock(cache.mutex);
      ++cache.instantiations;
      cache.instantiation_nanoseconds += static_cast<uint64_t>(elapsed.count());
      ReportGraphCacheStatsLocked(cache);
    }
  }
  if (graph) cudaGraphDestroy(graph);
  if (error != cudaSuccess) return error;
  if (!cache_enabled || cudaEventCreateWithFlags(&candidate->completion, cudaEventDisableTiming) != cudaSuccess)
    return cudaGraphLaunch(candidate->executable, stream);

  // Captures can race between host threads. Reuse the first complete
  // executable and dispose of the unlaunched duplicate after unlocking.
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& device_cache = cache.devices[device];
  device_cache.Prune(capacity);
  const auto [position, inserted] = device_cache.entries.try_emplace(key, std::move(candidate));
  return device_cache.Replay(position, stream, inserted ? &candidate : nullptr);
}
