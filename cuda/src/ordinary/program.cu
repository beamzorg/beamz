#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

#include "abi_layout.h"
#include "graph.h"
#include "kernels.h"
#include "launch.h"
#include "native_runtime.h"

#ifndef BEAMZ_CUDA_MSTEP_INPLACE_EDGES
#define BEAMZ_CUDA_MSTEP_INPLACE_EDGES 0
#endif
#ifndef BEAMZ_CUDA_MSTEP_FULL_INTERMEDIATES
#define BEAMZ_CUDA_MSTEP_FULL_INTERMEDIATES 0
#endif

namespace {

using namespace beamz::cuda::abi;

bool FlagEnabled(const BeamzLaunch& launch, int32_t flag) {
  return (launch.cuda_flags & flag) != 0;
}

bool ScheduleFlagEnabled(const BeamzProgramLaunch& program, int32_t flag) {
  return (program.schedule_flags & flag) != 0;
}

bool FitsIntOffsets(const BeamzBuffer& value) {
  if (value.rank < 0 || value.rank > 4) return false;
  int64_t elements = 1;
  for (int axis = 0; axis < value.rank; ++axis) {
    if (value.dims[axis] < 0 ||
        value.dims[axis] > std::numeric_limits<int>::max()) {
      return false;
    }
    if (value.dims[axis] != 0 &&
        elements > std::numeric_limits<int>::max() / value.dims[axis]) {
      return false;
    }
    elements *= value.dims[axis];
    if (elements > std::numeric_limits<int>::max()) return false;
  }
  return true;
}

bool ValidBuffer(const BeamzBuffer& buffer, BeamzElementType type, int rank, bool empty = false) {
  return buffer.element_type == type && buffer.rank == rank && (empty || buffer.data) &&
         FitsIntOffsets(buffer);
}

bool ValidSourceGroups(const BeamzSourceGroupLaunch* groups, int count) {
  if (!groups) return count == 0;
  if (count != kSourceGroupCount) return false;
  for (int index = 0; index < count; ++index) {
    const auto& group = groups[index];
    const auto& shape = group.coefficients.dims;
    if (group.component != index % 3 || group.timing != index / 3 ||
        group.coincident < 0 || group.coincident > 1 || group.disjoint < 0 ||
        group.disjoint > 1 || (group.coincident && group.disjoint) ||
        !ValidBuffer(group.coefficients, kBeamzF32, 4, !shape[0]) ||
        !ValidBuffer(group.waveforms, kBeamzF32, 2, !shape[0]) ||
        !ValidBuffer(group.starts, kBeamzS32, 2, !shape[0]) ||
        !ValidBuffer(group.current_step, kBeamzS32, 0) ||
        shape[0] != group.waveforms.dims[0] || shape[0] != group.starts.dims[0] ||
        group.starts.dims[1] != 3 || group.waveforms.dims[1] < 1 ||
        shape[1] < 1 || shape[2] < 1 || shape[3] < 1) return false;
  }
  return true;
}

bool HasPackedLosslessMaterial(const BeamzLaunch& launch) {
  if (launch.phase != 1) return false;
  for (int component = 0; component < 3; ++component) {
    if (launch.inputs[6 + component].rank != 1 ||
        (launch.inputs[9 + component].rank != 1 &&
         launch.inputs[9 + component].rank != 2) ||
        launch.inputs[9 + component].element_type != kBeamzS32) {
      return false;
    }
  }
  return true;
}

bool UniformCpml(const BeamzProgramLaunch& program) {
  const int width = program.h_ab.uniform_cpml_thickness;
  return program.h_ab.nterms == kCpmlTermCount && width > 0 &&
         program.e_ab.uniform_cpml_thickness == width &&
         (program.field_bank_count == 1 || (program.h_ba.uniform_cpml_thickness == width &&
                                            program.e_ba.uniform_cpml_thickness == width));
}

int64_t MagneticExtent(const BeamzLaunch& magnetic, int axis) {
  return std::min({magnetic.outputs[0].dims[axis], magnetic.outputs[1].dims[axis],
                   magnetic.outputs[2].dims[axis]});
}

bool CombinedCpmlCoreSupported(const BeamzProgramLaunch& program, int margin = 0) {
  if (!UniformCpml(program)) return false;
  const auto valid = [](const BeamzLaunch& magnetic, const BeamzLaunch& electric) {
    if (magnetic.metric_kind != 0 || electric.metric_kind != 0) return false;
    for (int material = 6; material < 12; ++material)
      if (magnetic.inputs[material].rank != 0) return false;
    return true;
  };
  if (!valid(program.h_ab, program.e_ab) ||
      (program.field_bank_count >= 2 && !valid(program.h_ba, program.e_ba))) return false;
  const int64_t thickness = program.h_ab.uniform_cpml_thickness;
  for (int axis = 0; axis < 3; ++axis)
    if (MagneticExtent(program.h_ab, axis) <= 2 * (thickness + margin)) return false;
  return true;
}

cudaError_t ValidateSchedulePlan(const BeamzProgramLaunch& program) {
  const bool temporal = program.field_bank_count >= 2;
  const bool combined = ScheduleFlagEnabled(program, kNativeScheduleCombinedCpmlCore);
  if (program.e_ab.tensor && (temporal || combined)) return cudaErrorInvalidValue;
  if (combined && !CombinedCpmlCoreSupported(program)) return cudaErrorInvalidValue;
  int flags = combined ? kNativeScheduleCombinedCpmlCore : 0;
  if (program.h_ab.nterms == kCpmlTermCount) flags |= kNativeScheduleCpml;
  if (temporal) flags |= kNativeScheduleTemporal;
  if (UniformCpml(program)) flags |= kNativeScheduleUniformCpml;
  if (HasPackedLosslessMaterial(program.e_ab) && (!temporal || HasPackedLosslessMaterial(program.e_ba)))
    flags |= kNativeSchedulePackedMaterial;
  if (program.source_group_count) flags |= kNativeScheduleSources;
  if (program.monitors) flags |= kNativeScheduleMonitors;
  if (FlagEnabled(program.h_ab, kBeamzGraphCache)) flags |= kNativeScheduleGraphCache;
  return flags == program.schedule_flags ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t ValidateMonitors(const BeamzDftGroupLaunch* value) {
  if (value == nullptr) return cudaSuccess;
  const int count = value->monitor_count;
  const auto& indices = value->indices;
  const auto& weights = value->weights;
  const int rank = indices.rank == 2 ? 2 : 4;
  if (count < 1 || !ValidBuffer(indices, kBeamzS32, rank) || !ValidBuffer(weights, kBeamzF32, rank) ||
      (rank == 4 && (indices.dims[0] < count || indices.dims[1] != 6)) ||
      BeamzDftPointCapacity(indices) < 1 || BeamzDftNeighbors(indices) < 1)
    return cudaErrorInvalidValue;
  for (int axis = 0; axis < 4; ++axis)
    if (weights.dims[axis] != indices.dims[axis]) return cudaErrorInvalidValue;
  const auto rows = [count](const BeamzBuffer& buffer, BeamzElementType type, int64_t columns) {
    return ValidBuffer(buffer, type, 2) && buffer.dims[0] >= count && buffer.dims[1] == columns;
  };
  const auto frequencies = value->frequencies.dims[1];
  if (frequencies < 1 || !rows(value->frequencies, kBeamzF32, frequencies) ||
      !rows(value->component_masks, kBeamzF32, 6) || !rows(value->counts, kBeamzS32, 5) ||
      !rows(value->codes, kBeamzS32, 2) || !rows(value->windows, kBeamzF32, 3) ||
      !ValidBuffer(value->time, kBeamzF32, 0) || !ValidBuffer(value->current_step, kBeamzS32, 0) ||
      !ValidBuffer(value->elapsed_steps, kBeamzS32, 0)) return cudaErrorInvalidValue;
  for (const auto* phase : {&value->phase_sin, &value->phase_cos, &value->phase_window})
    if (!rows(*phase, kBeamzF32, frequencies) || phase->dims[0] != value->phase_sin.dims[0])
      return cudaErrorInvalidValue;
  for (const auto* accumulator : {&value->dft_re, &value->dft_im, &value->dft_weight})
    if (!ValidBuffer(*accumulator, kBeamzF32, 1) || accumulator->dims[0] < 1)
      return cudaErrorInvalidValue;
  return value->dft_re.dims[0] == value->dft_im.dims[0] ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t ValidateProgram(const BeamzProgramLaunch& program) {
  if (program.nsteps < 1 || program.graph_cache_capacity < 0 ||
      program.field_bank_count < 1 || program.field_bank_count > 3 ||
      !ValidSourceGroups(program.source_groups, program.source_group_count))
    return cudaErrorInvalidValue;
  const bool temporal = program.field_bank_count >= 2;
  const int terms = program.h_ab.nterms;
  const BeamzLaunch* phases[] = {&program.h_ab, &program.e_ab, &program.h_ba, &program.e_ba};
  for (int index = 0; index < (temporal ? 4 : 2); ++index) {
    const auto& phase = *phases[index];
    if (phase.phase != index % 2 || phase.nterms != terms) return cudaErrorInvalidValue;
    if (const auto error = BeamzValidatePhase(phase); error != cudaSuccess) return error;
    if (temporal && !terms &&
        (phase.metric_kind != program.h_ab.metric_kind || phase.metallic_edges != 63))
      return cudaErrorInvalidValue;
  }
  if (temporal && !terms) {
    if (program.nsteps < 4 || program.source_group_count || program.monitors)
      return cudaErrorInvalidValue;
    for (const auto* phase : {&program.h_ab, &program.e_ab}) {
      for (int material = 6; material < 12; ++material) {
        const int rank = phase->inputs[material].rank;
        if (rank != 0 && rank != 3) return cudaErrorInvalidValue;
      }
    }
  } else if (temporal && (terms != kCpmlTermCount || program.source_group_count != kSourceGroupCount)) {
    return cudaErrorInvalidValue;
  }
  if (program.field_bank_count == 3) {
    if (!CombinedCpmlCoreSupported(program, 2)) return cudaErrorInvalidValue;
    for (int component = 0; component < 3; ++component)
      if (program.source_groups[component].coefficients.dims[0]) return cudaErrorInvalidValue;
    if (FlagEnabled(program.h_ab, kBeamzCpmlPair)) {
      for (const auto* phase : {&program.h_ab, &program.e_ab})
        for (int term = 0; term < kCpmlTermCount; ++term)
          if (phase->inputs[kCpmlHPsiInputOffset + term].element_type != kBeamzF32 ||
              phase->outputs[3 + term].element_type != kBeamzF32) return cudaErrorInvalidValue;
    }
    for (int c = 0; c < 6; ++c) {
      const auto& reference =
          c < 3 ? program.h_ab.inputs[c] : program.e_ab.inputs[c - 3];
      const auto& scratch = program.pair_fields[c];
      if (scratch.rank != 3 || scratch.element_type != kBeamzF32 ||
          !scratch.data || !FitsIntOffsets(scratch) ||
          scratch.data == reference.data)
        return cudaErrorInvalidValue;
      for (int axis = 0; axis < 3; ++axis)
        if (scratch.dims[axis] != reference.dims[axis])
          return cudaErrorInvalidValue;
    }
  }
  if (const auto error = ValidateMonitors(program.monitors); error != cudaSuccess) return error;
  return ValidateSchedulePlan(program);
}

enum class SourceRoute { Batch, Separate, FusedCore, PairBand };

cudaError_t EnqueueProgramSources(cudaStream_t stream, const BeamzProgramLaunch& program,
                                  const BeamzLaunch& magnetic, const BeamzLaunch& electric,
                                  int timing, int step, SourceRoute route) {
  if (route == SourceRoute::Separate) {
    const auto* targets = timing == 0 ? electric.inputs : timing == 1 ? magnetic.outputs : electric.outputs;
    for (int component = 0; component < 3; ++component) {
      const auto& group = program.source_groups[3 * timing + component];
      if (!group.coefficients.dims[0]) continue;
      const auto error = BeamzEnqueueSourceGroup(stream, magnetic, targets[component], group, step);
      if (error != cudaSuccess) return error;
    }
    return cudaSuccess;
  }
  const bool shell = timing == 1 && (route == SourceRoute::FusedCore || route == SourceRoute::PairBand);
  const int margin = timing == 2 && route == SourceRoute::PairBand ? 2 : -1;
  return BeamzEnqueueSourcePhase(stream, magnetic, electric, program.source_groups,
                                 program.source_group_count, timing, step, shell, margin);
}

cudaError_t ObserveProgramStep(cudaStream_t stream,
                               const BeamzProgramLaunch& program,
                               const BeamzLaunch& h, const BeamzLaunch& e,
                               int step) {
  return program.monitors
             ? BeamzEnqueueDftGroups(stream, h, e, *program.monitors, step)
             : cudaSuccess;
}

enum class StepEnd { Magnetic, Curl, BeforeObservation, Complete };

struct YeeStep {
  cudaStream_t stream;
  const BeamzProgramLaunch& program;
  const BeamzNativeStepEffects* effects = nullptr;
  bool batched_phases = false;

  template <class Advance>
  cudaError_t Enqueue(int step, const BeamzLaunch& magnetic, const BeamzLaunch& electric,
                      Advance advance, StepEnd end = StepEnd::Complete,
                      SourceRoute route = SourceRoute::Batch) const {
    const auto effect = [&](int timing) {
      return effects ? effects->enqueue(stream, program, timing, step, effects->context)
                     : cudaSuccess;
    };
    const auto source = [&](int timing) {
      if (!program.source_groups) return cudaSuccess;
      const auto error = EnqueueProgramSources(stream, program, magnetic, electric, timing, step, route);
      return error == cudaSuccess ? effect(timing) : error;
    };
    if (program.field_bank_count != 3) {
      if (auto error = source(0); error != cudaSuccess) return error;
    }
    if (auto error = advance(magnetic); error != cudaSuccess) return error;
    if (auto error = source(1); error != cudaSuccess || end == StepEnd::Magnetic) return error;
    if (auto error = advance(electric); error != cudaSuccess || end == StepEnd::Curl) return error;
    if (auto error = source(2); error != cudaSuccess || end == StepEnd::BeforeObservation) return error;
    const auto observed = batched_phases
        ? BeamzEnqueueBatchedDftGroups(stream, magnetic, electric, *program.monitors, step)
        : ObserveProgramStep(stream, program, magnetic, electric, step);
    return observed == cudaSuccess ? effect(3) : observed;
  }

  cudaError_t Temporal(int step, const BeamzLaunch& magnetic, const BeamzLaunch& electric,
                       SourceRoute route, int tile, bool spatial, StepEnd end = StepEnd::Complete) const {
    if (spatial) {
      if (program.field_bank_count != 3) {
        const auto error = EnqueueProgramSources(stream, program, magnetic, electric, 0, step, route);
        if (error != cudaSuccess) return error;
      }
      const auto error = BeamzEnqueueSpatialCpml(stream, magnetic, electric, program.source_groups, step);
      return error == cudaSuccess && end == StepEnd::Complete
          ? ObserveProgramStep(stream, program, magnetic, electric, step) : error;
    }
    const auto advance = [&](const BeamzLaunch& phase) {
      if (route != SourceRoute::FusedCore && route != SourceRoute::PairBand)
        return ScheduleFlagEnabled(program, kNativeScheduleCombinedCpmlCore) || program.field_bank_count == 3
            ? BeamzEnqueueCpmlPhase(stream, phase) : BeamzEnqueuePhase(stream, phase);
      if (phase.phase == 1) {
        const auto error = route == SourceRoute::PairBand
            ? BeamzEnqueueCpmlPairBand(stream, magnetic, electric, program.source_groups, step)
            : BeamzEnqueueCpmlCore(stream, magnetic, electric, program.source_groups, step, tile);
        if (error != cudaSuccess) return error;
      }
      return BeamzEnqueueCpmlShell(stream, phase);
    };
    return Enqueue(step, magnetic, electric, advance, end, route);
  }

  cudaError_t Ordinary(int step, bool split_cpml, bool magnetic_only = false) const {
    const auto advance = [&](const BeamzLaunch& phase) {
      return split_cpml ? BeamzEnqueueCpmlPhase(stream, phase) : BeamzEnqueuePhase(stream, phase);
    };
    return Enqueue(step, program.h_ab, program.e_ab, advance,
                   magnetic_only ? StepEnd::Magnetic : StepEnd::Complete);
  }
};

int LaunchInPlaceProgram(void* raw_stream, const BeamzProgramLaunch& program,
                         const BeamzNativeStepEffects* effects = nullptr) {
  const auto stream = static_cast<cudaStream_t>(raw_stream);
  auto key = BeamzGraphKey("in-place", raw_stream, program);
  if (effects) key += effects->key;
  const auto enqueue = [&]() {
    const auto* monitors = program.monitors;
    const bool batched = monitors && program.nsteps > 1 && program.nsteps <= 65535 &&
        monitors->phase_sin.dims[0] >= int64_t{program.nsteps} * monitors->monitor_count &&
        int64_t{program.nsteps} * monitors->monitor_count * monitors->frequencies.dims[1] <= INT32_MAX;
    if (batched) {
      const auto error = BeamzEnqueueDftPhases(stream, program.h_ab.dt, *monitors, 0, program.nsteps);
      if (error != cudaSuccess) return error;
    }
    const YeeStep sequence{stream, program, effects, batched};
    const bool split_cpml = ScheduleFlagEnabled(program, kNativeScheduleCombinedCpmlCore);
    for (int step = 0; step < program.nsteps; ++step) {
      if (auto error = sequence.Ordinary(step, split_cpml); error != cudaSuccess) return error;
    }
    return cudaSuccess;
  };
  return BeamzLaunchGraph(stream, key, FlagEnabled(program.h_ab, kBeamzGraphCache),
                          program.graph_cache_capacity, enqueue);
}

int LaunchTemporalYeeProgram(void* raw_stream,
                             const BeamzProgramLaunch& program) {
  const BeamzLaunch& h_ab = program.h_ab;
  const BeamzLaunch& e_ab = program.e_ab;
  const BeamzLaunch& h_ba = program.h_ba;
  const BeamzLaunch& e_ba = program.e_ba;
  auto stream = reinterpret_cast<cudaStream_t>(raw_stream);

  BeamzLaunch h_tail = h_ab;
  BeamzLaunch e_tail = e_ab;
  for (int component = 0; component < 3; ++component) {
    h_tail.outputs[component] = h_ba.outputs[component];
    e_tail.inputs[3 + component] = h_tail.outputs[component];
    e_tail.outputs[component] = e_ba.outputs[component];
  }

  const std::string graph_key =
      BeamzGraphKey("temporal-yee", raw_stream, program);
  const bool cache_enabled = FlagEnabled(h_ab, kBeamzGraphCache);
  auto enqueue = [&]() {
    cudaError_t error = cudaSuccess;
    for (int32_t pair = 0; pair < program.nsteps / 2; ++pair) {
      error = BeamzEnqueueFusedFullStep(stream, h_ab, e_ab);
      if (error != cudaSuccess) return error;
      error = BeamzEnqueueFusedFullStep(stream, h_ba, e_ba);
      if (error != cudaSuccess) return error;
    }
    for (int32_t step = 2 * (program.nsteps / 2); step < program.nsteps;
         ++step) {
      error = BeamzEnqueuePhase(raw_stream, h_tail);
      if (error != cudaSuccess) return error;
      error = BeamzEnqueuePhase(raw_stream, e_tail);
      if (error != cudaSuccess) return error;
    }
    return error;
  };
  return BeamzLaunchGraph(stream, graph_key, cache_enabled,
                          program.graph_cache_capacity, enqueue);
}

// The ring kernel is tuned on GA102. Keep the established phase queue for
// smaller/narrower grids and unmeasured architectures; those cases did not
// consistently benefit from fusion. The override also lets parity tests cover
// tile tails and shell intersections without allocating multi-million-cell
// grids.
bool FuseCpmlCore(const BeamzProgramLaunch &program) {
  if (!ScheduleFlagEnabled(program, kNativeScheduleCombinedCpmlCore))
    return false;
  const char *override = std::getenv("BEAMZ_CUDA_CPML_CORE_FUSION");
  if (override != nullptr && std::strcmp(override, "0") == 0)
    return false;
  if (override != nullptr && std::strcmp(override, "1") == 0)
    return true;
  int64_t shape[3];
  for (int axis = 0; axis < 3; ++axis) shape[axis] = MagneticExtent(program.h_ab, axis);
  if (shape[2] < kCpmlFusionMinWidth ||
      shape[0] * shape[1] * shape[2] < kCpmlFusionMinCells)
    return false;
  int device, major, minor;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                             device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                             device) != cudaSuccess)
    return false;
  return major == 8 && minor == 6;
}

// Two completed timesteps share tile-local fields in the deep interior. The
// intermediate bank remains observable by DFTs; a disjoint final bank prevents
// inter-block read/write hazards. The CPML and a two-cell coupling band advance
// conventionally at both substeps.
cudaError_t EnqueueTemporalPairProgram(cudaStream_t stream,
                                       const BeamzProgramLaunch &program,
                                       int tile, int pair_tile,
                                       bool fused_core, int cpml_tile, bool spatial) {
  BeamzBuffer initial[6], intermediate[6];
  for (int component = 0; component < 3; ++component) {
    initial[component] = program.h_ab.inputs[component];
    initial[3 + component] = program.e_ab.inputs[component];
    intermediate[component] = program.h_ab.outputs[component];
    intermediate[3 + component] = program.e_ab.outputs[component];
  }
  const YeeStep sequence{stream, program};
  const bool rolling = pair_tile < 3 && !spatial;
  const auto tail = pair_tile < 3 || fused_core ? SourceRoute::FusedCore : SourceRoute::Separate;
  const auto route = rolling ? SourceRoute::PairBand : tail;
  const bool cpml_pair = FlagEnabled(program.h_ab, kBeamzCpmlPair);
  for (int pair = 0; pair < program.nsteps / 2; ++pair) {
    const auto *input = (pair & 1) ? program.pair_fields : initial;
    const auto *output = (pair & 1) ? initial : program.pair_fields;
    auto h1 = program.h_ab, e1 = program.e_ab;
    auto h2 = program.h_ba, e2 = program.e_ba;
    BeamzBindFields(h1, e1, input, intermediate);
    BeamzBindFields(h2, e2, intermediate, output);
    auto error = cudaSuccess;
    if (cpml_pair) {
      const auto &hp = (pair & 1) ? program.h_ba : program.h_ab;
      const auto &ep = (pair & 1) ? program.e_ba : program.e_ab;
      for (int t=0;t<6;++t) {
        h1.inputs[31+t]=hp.inputs[31+t]; h1.outputs[3+t]=hp.outputs[3+t];
        e1.inputs[31+t]=ep.inputs[31+t]; e1.outputs[3+t]=ep.outputs[3+t];
      }
      error = BeamzEnqueueTemporalCpml(stream,h1,e1,output,program.source_groups,
                                      2*pair,program.pair_publication,cpml_tile);
      if (error != cudaSuccess) return error;
    } else if (rolling) {
      error = BeamzEnqueueCpmlPairCore(stream, h1, e1, output,
                                       program.source_groups, 2 * pair,
                                       program.pair_publication, pair_tile);
      if (error != cudaSuccess)
        return error;
    }
    if (!cpml_pair) {
      error = sequence.Temporal(2 * pair, h1, e1, route, tile, spatial, StepEnd::BeforeObservation);
      if (error != cudaSuccess) return error;
      error = sequence.Temporal(2 * pair + 1, h2, e2, route, tile, spatial, StepEnd::BeforeObservation);
      if (error != cudaSuccess) return error;
    }
    if (program.monitors) {
      error = BeamzEnqueueDftPair(stream, h1, e1, h2, e2, *program.monitors,
                                  2 * pair);
      if (error != cudaSuccess)
        return error;
    }
  }
  if (program.nsteps & 1) {
    const bool alternate = (program.nsteps / 2) & 1;
    auto magnetic = cpml_pair && alternate ? program.h_ba : program.h_ab;
    auto electric = cpml_pair && alternate ? program.e_ba : program.e_ab;
    BeamzBindFields(magnetic, electric, alternate ? program.pair_fields : initial, intermediate);
    return sequence.Temporal(program.nsteps - 1, magnetic, electric, tail, tile, spatial);
  }
  return cudaSuccess;
}

int LaunchTemporalCpmlProgram(void *raw_stream,
                              const BeamzProgramLaunch &program) {
  const BeamzLaunch &h_ab = program.h_ab;
  const BeamzLaunch &e_ab = program.e_ab;
  const BeamzLaunch &h_ba = program.h_ba;
  const BeamzLaunch &e_ba = program.e_ba;
  auto stream = reinterpret_cast<cudaStream_t>(raw_stream);
  const bool fused_core = FuseCpmlCore(program);
  int tile = 0;
  if (const char *value = std::getenv("BEAMZ_CUDA_CPML_TILE")) {
    if (std::strcmp(value, "64x4x8") == 0)
      tile = 1;
    else if (std::strcmp(value, "32x4x8") == 0)
      tile = 2;
    else if (std::strcmp(value, "32x8x8") != 0 &&
             std::strcmp(value, "auto") != 0)
      return cudaErrorInvalidValue;
  }
  // Source batching regressed the large unfused graph by 3.5% on GA102.
  // Preserve its established launch sequence; small and fused runs benefit.
  const auto &shape = h_ab.outputs[0].dims;
  const bool batch_sources =
      fused_core || shape[0] * shape[1] * shape[2] < 1024 * 1024;
  std::string graph_key =
      BeamzGraphKey(fused_core ? "temporal-cpml-fused-core" : "temporal-cpml",
                    raw_stream, program);
  graph_key.append(reinterpret_cast<const char *>(&tile), sizeof(tile));
  int pair_tile = 0;
  if (program.field_bank_count == 3) {
    const char *choice = std::getenv("BEAMZ_CUDA_PAIR_TILE");
    if (choice && std::strcmp(choice, "32x4x16") == 0)
      pair_tile = 1;
    else if (choice && std::strcmp(choice, "32x8x16") == 0)
      pair_tile = 2;
    else if (choice && std::strcmp(choice, "single") == 0)
      pair_tile = 3;
    else if (choice && std::strcmp(choice, "16x8x16") != 0)
      return cudaErrorInvalidValue;
  }
  graph_key.append(reinterpret_cast<const char *>(&pair_tile),
                   sizeof(pair_tile));
  int cpml_tile=0;
  if (FlagEnabled(h_ab,kBeamzCpmlPair)) {
    if (const char *choice=std::getenv("BEAMZ_CUDA_CPML_PAIR_TILE")) {
      if (std::strcmp(choice,"16x8x4")==0) cpml_tile=1;
      else if (std::strcmp(choice,"oriented")==0) cpml_tile=2;
      else if (std::strcmp(choice,"16x8x16")!=0) return cudaErrorInvalidValue;
    }
  }
  graph_key.append(reinterpret_cast<const char *>(&cpml_tile),sizeof(cpml_tile));
  const char *spatial_choice=std::getenv("BEAMZ_CUDA_CPML_SPATIAL");
  bool spatial=spatial_choice && std::strcmp(spatial_choice,"1")==0 &&
      CombinedCpmlCoreSupported(program) && !FlagEnabled(h_ab,kBeamzCpmlPair);
  const int psi_type=h_ab.inputs[31].element_type;
  for(int t=0;t<6;++t)
    spatial &= h_ab.inputs[31+t].element_type==psi_type &&
               e_ab.inputs[31+t].element_type==psi_type;
  graph_key.append(reinterpret_cast<const char *>(&spatial),sizeof(spatial));
  const bool cache_enabled = FlagEnabled(h_ab, kBeamzGraphCache);

  auto enqueue = [&]() {
    if (program.field_bank_count == 3)
      return EnqueueTemporalPairProgram(stream, program, tile, pair_tile,
                                        fused_core, cpml_tile, spatial);
    const YeeStep sequence{stream, program};
    const auto route = fused_core ? SourceRoute::FusedCore
                                  : batch_sources ? SourceRoute::Batch : SourceRoute::Separate;
    for (int step = 0; step < program.nsteps; ++step) {
      const auto& magnetic = (step & 1) ? h_ba : h_ab;
      const auto& electric = (step & 1) ? e_ba : e_ab;
      const auto error = sequence.Temporal(step, magnetic, electric, route, tile, spatial);
      if (error != cudaSuccess) return error;
    }
    return cudaSuccess;
  };
  return BeamzLaunchGraph(stream, graph_key, cache_enabled,
                          program.graph_cache_capacity, enqueue);
}

}  // namespace

int BeamzValidateNativeProgram(const BeamzProgramLaunch &program) {
  return static_cast<int>(ValidateProgram(program));
}

int BeamzValidateNativeMonitors(const BeamzDftGroupLaunch& monitors) {
  return static_cast<int>(ValidateMonitors(&monitors));
}

int BeamzLaunchProgram(void* raw_stream, const BeamzProgramLaunch& program) {
  if (const auto error = ValidateProgram(program); error != cudaSuccess) return error;
  if (program.field_bank_count == 1) return LaunchInPlaceProgram(raw_stream, program);
  return program.h_ab.nterms ? LaunchTemporalCpmlProgram(raw_stream, program)
                             : LaunchTemporalYeeProgram(raw_stream, program);
}

int BeamzLaunchProgramEffects(void* stream, const BeamzProgramLaunch& program,
                              const BeamzNativeStepEffects* effects) {
  if (program.field_bank_count != 1) return cudaErrorInvalidValue;
  if (const auto error = ValidateProgram(program); error != cudaSuccess)
    return error;
  return LaunchInPlaceProgram(stream, program, effects);
}

namespace {
bool ValidReplayTape(const BeamzBuffer& tape, const BeamzBuffer& field,
                     int32_t steps) {
  if (tape.rank != 4 || tape.element_type != kBeamzF32 ||
      field.rank != 3 || field.element_type != kBeamzF32 ||
      tape.dims[0] != steps || field.compact_slots ||
      field.row_stride != field.dims[2] ||
      field.plane_stride != field.dims[1] * field.dims[2]) return false;
  for (int axis = 0; axis < 3; ++axis) {
    if (field.dims[axis] != tape.dims[axis + 1]) return false;
  }
  return field.dims[0] * field.plane_stride == 0 || (tape.data && field.data);
}

BeamzBuffer ReplayFrame(const BeamzBuffer& tape, BeamzBuffer field, int step) {
  if (field.dims[0] * field.plane_stride != 0)
    field.data = static_cast<float*>(tape.data) +
        static_cast<size_t>(step) * field.dims[0] * field.plane_stride;
  return field;
}
}  // namespace

int BeamzEnqueueProgramStepAt(void* stream, const BeamzProgramLaunch& program,
                             int32_t step) {
  if (step < 0) return cudaErrorInvalidValue;
  return YeeStep{static_cast<cudaStream_t>(stream), program}.Ordinary(step, false);
}

int BeamzEnqueueProgramStepAtWithEffects(void* stream,const BeamzProgramLaunch& program,
                                        int step,const BeamzNativeStepEffects& effects) {
  if(step<0)return cudaErrorInvalidValue;
  return YeeStep{static_cast<cudaStream_t>(stream), program, &effects}.Ordinary(step, false);
}

int BeamzLaunchReplayTape(void* raw_stream, const BeamzProgramLaunch& program,
                         const BeamzBuffer* magnetic_tape,
                         const BeamzBuffer* electric_psi_tape) {
  if (program.field_bank_count != 1 || program.monitors || program.e_ab.tensor)
    return cudaErrorInvalidValue;
  if (auto error = ValidateProgram(program); error != cudaSuccess) return error;
  const auto stream = reinterpret_cast<cudaStream_t>(raw_stream);
  auto key = BeamzGraphKey("adjoint-replay-tape", raw_stream, program);
  for (int component = 0; component < 3; ++component) {
    if (!ValidReplayTape(magnetic_tape[component], program.h_ab.inputs[component],
                         program.nsteps))
      return cudaErrorInvalidValue;
    BeamzAppendBufferKey(&key, magnetic_tape[component]);
  }
  constexpr int psi_input = 13 + 3 * kCpmlTermCount;
  for (int term = 0; term < program.e_ab.nterms; ++term) {
    if (!ValidReplayTape(electric_psi_tape[term], program.e_ab.inputs[psi_input + term],
                         program.nsteps))
      return cudaErrorInvalidValue;
    BeamzAppendBufferKey(&key, electric_psi_tape[term]);
  }
  const bool split_cpml = ScheduleFlagEnabled(program, kNativeScheduleCombinedCpmlCore);
  const auto enqueue = [&]() {
    auto current = program;
    for (int term = 0; term < current.e_ab.nterms; ++term) {
      const auto& input = current.e_ab.inputs[psi_input + term];
      const size_t bytes = static_cast<size_t>(input.dims[0]) * input.plane_stride * sizeof(float);
      if (bytes == 0) continue;
      auto error = cudaMemcpyAsync(electric_psi_tape[term].data, input.data, bytes,
                                   cudaMemcpyDeviceToDevice, stream);
      if (error != cudaSuccess) return error;
    }
    for (int step = 0; step < program.nsteps; ++step) {
      const bool magnetic_only = step == program.nsteps - 1;
      for (int component = 0; component < 3; ++component) {
        // The E half-step and the next H half-step consume the same saved H.
        auto& output = current.h_ab.outputs[component];
        output = ReplayFrame(magnetic_tape[component], output, step);
        current.e_ab.inputs[3 + component] = output;
      }
      if (!magnetic_only) {
        for (int term = 0; term < current.e_ab.nterms; ++term) {
          auto& output = current.e_ab.outputs[3 + term];
          output = ReplayFrame(electric_psi_tape[term], output, step + 1);
        }
      }
      cudaError_t error;
      if (!BeamzEnqueueTracedReplayStep(raw_stream, current, step, magnetic_only, &error))
        error = YeeStep{stream, current}.Ordinary(step, split_cpml, magnetic_only);
      if (error != cudaSuccess) return error;
      for (int component = 0; component < 3; ++component)
        current.h_ab.inputs[component] = current.h_ab.outputs[component];
      for (int term = 0; term < current.e_ab.nterms; ++term)
        current.e_ab.inputs[psi_input + term] = current.e_ab.outputs[3 + term];
    }
    return cudaSuccess;
  };
  return BeamzLaunchGraph(stream, key, FlagEnabled(program.h_ab, kBeamzGraphCache),
                          program.graph_cache_capacity, enqueue);
}

int BeamzLaunchCurlTape(void *raw_stream, const BeamzProgramLaunch &program,
                        const BeamzBuffer *curls, const BeamzBuffer *old_e) {
  if (program.field_bank_count != 1 || program.monitors || program.e_ab.tensor)
    return cudaErrorInvalidValue;
  if (auto error = ValidateProgram(program); error != cudaSuccess)
    return error;
  const auto stream = static_cast<cudaStream_t>(raw_stream);
  const auto &h = program.h_ab;
  const auto &e = program.e_ab;
  auto key = BeamzGraphKey("adjoint-electric-curl-tape", raw_stream, program);
  for (int c = 0; c < 3; ++c) {
    if (!ValidReplayTape(curls[c], e.outputs[c], program.nsteps) ||
        e.inputs[9 + c].element_type != kBeamzF32)
      return cudaErrorInvalidValue;
    BeamzAppendBufferKey(&key, curls[c]);
    if (old_e) {
      if (!ValidReplayTape(old_e[c], e.outputs[c], program.nsteps))
        return cudaErrorInvalidValue;
      BeamzAppendBufferKey(&key, old_e[c]);
    }
  }
  const bool split_cpml =
      ScheduleFlagEnabled(program, kNativeScheduleCombinedCpmlCore);
  const auto enqueue = [&]() {
    for (int step = 0; step < program.nsteps; ++step) {
      const bool last = step == program.nsteps - 1;
      const auto advance = [&](const BeamzLaunch& phase) {
        if (phase.phase == 0)
          return split_cpml ? BeamzEnqueueCpmlPhase(stream, phase) : BeamzEnqueuePhase(stream, phase);
        BeamzBuffer frames[3], previous[3];
        for (int component = 0; component < 3; ++component) {
          frames[component] = ReplayFrame(curls[component], phase.outputs[component], step);
          if (old_e)
            previous[component] = ReplayFrame(old_e[component], phase.outputs[component], step);
        }
        return BeamzEnqueueElectricCurl(stream, phase, frames, old_e ? previous : nullptr, last);
      };
      const auto error = YeeStep{stream, program}.Enqueue(
          step, h, e, advance, last ? StepEnd::Curl : StepEnd::Complete);
      if (error != cudaSuccess) return error;
    }
    return cudaSuccess;
  };
  return BeamzLaunchGraph(stream, key, FlagEnabled(h, kBeamzGraphCache),
                          program.graph_cache_capacity, enqueue);
}

int BeamzLaunchMstep(void *raw_stream, const BeamzMstepLaunch &launch) {
  const auto &program = launch.program;
  using namespace beamz::cuda::abi;
  const int tiles = program.h_ab.cuda_flags &
      (kBeamzMstepTile8x32 | kBeamzMstepTile8x16 | kBeamzMstepTile16x16);
  const int segments = program.h_ab.cuda_flags &
      (kBeamzMstepSegment32 | kBeamzMstepSegment64 |
       kBeamzMstepSegment128 | kBeamzMstepSegment256);
  if ((tiles && (tiles & (tiles - 1))) ||
      (segments && (segments & (segments - 1))))
    return cudaErrorInvalidValue;
  if (auto error = ValidateProgram(program); error != cudaSuccess)
    return error;
  if (program.h_ab.metric_kind != 0 || program.field_bank_count != 1 ||
      program.source_group_count != 9)
    return cudaErrorInvalidValue;
  int extent[3] = {};
  for (int c = 0; c < 6; ++c) {
    const auto &reference =
        c < 3 ? program.h_ab.outputs[c] : program.e_ab.outputs[c - 3];
    const auto &final = launch.final_fields[c];
    const auto &scratch = launch.scratch_fields[c];
    if (final.rank != 3 || final.element_type != kBeamzF32 || !final.data ||
        scratch.rank != 1 || scratch.element_type != kBeamzF32 ||
        !scratch.data || scratch.dims[0] < 128 || scratch.dims[0] % 128 ||
        !FitsIntOffsets(final) || !FitsIntOffsets(scratch) ||
        final.data == reference.data || scratch.data == reference.data ||
        scratch.data == final.data)
      return cudaErrorInvalidValue;
    // The core bypasses compact/padded addressing for full field banks.
    for (const auto &field : {reference, final})
      if (field.compact_slots || field.row_stride != field.dims[2] ||
          field.plane_stride != field.dims[1] * field.dims[2])
        return cudaErrorInvalidValue;
    for (int a = 0; a < 3; ++a) {
      if (final.dims[a] != reference.dims[a])
        return cudaErrorInvalidValue;
      extent[a] = std::max(extent[a], static_cast<int>(reference.dims[a]));
    }
    if (scratch.dims[0] != launch.scratch_fields[0].dims[0])
      return cudaErrorInvalidValue;
  }
  const BeamzBuffer buffers[] = {launch.bounds, launch.core_masks, launch.slots,
                                 launch.first_cells, launch.edge_cells};
  for (const auto &b : buffers)
    if (b.element_type != kBeamzS32 || !b.data || !FitsIntOffsets(b))
      return cudaErrorInvalidValue;
  const int qy = ((extent[1] + 15) / 16) * 2, qx = ((extent[2] + 31) / 32) * 2;
  if (launch.bounds.rank != 1 || launch.bounds.dims[0] != 2 ||
      launch.core_masks.rank != 2 || launch.core_masks.dims[0] != qy / 2 ||
      launch.core_masks.dims[1] != qx / 2 || launch.slots.rank != 3 ||
      launch.slots.dims[0] != extent[0] || launch.slots.dims[1] != qy ||
      launch.slots.dims[2] != qx || launch.first_cells.rank != 1 ||
      launch.edge_cells.rank != 1 ||
      launch.first_cells.dims[0] >
          static_cast<int64_t>(extent[0]) * extent[1] * extent[2] ||
      launch.edge_cells.dims[0] > launch.first_cells.dims[0])
    return cudaErrorInvalidValue;
  BeamzBuffer original[6], scratch[6];
  for (int c = 0; c < 6; ++c) {
    original[c] = c < 3 ? program.h_ab.outputs[c] : program.e_ab.outputs[c - 3];
    scratch[c] = original[c];
    scratch[c].data = launch.scratch_fields[c].data;
    scratch[c].compact_slots = static_cast<const int *>(launch.slots.data);
    scratch[c].compact_ny = qy;
    scratch[c].compact_nx = qx;
  }
  auto phases = [&](const BeamzBuffer *old, const BeamzBuffer *next) {
    auto h = program.h_ab, e = program.e_ab;
    BeamzBindFields(h, e, old, next);
    return std::pair<BeamzLaunch, BeamzLaunch>(h, e);
  };
  auto stream = reinterpret_cast<cudaStream_t>(raw_stream);
  const bool use_full_intermediates = BEAMZ_CUDA_MSTEP_FULL_INTERMEDIATES;
  const bool use_inplace_edges =
#if BEAMZ_CUDA_MSTEP_INPLACE_EDGES
      use_full_intermediates || BeamzMstepCanPublish(program.h_ab, program.e_ab);
#else
      use_full_intermediates;
#endif
  std::string key = BeamzGraphKey(
      use_full_intermediates ? "mstep-full-intermediates-k2" :
      (use_inplace_edges ? "mstep-inplace-edges-k2" : "mstep-column-k2"),
      raw_stream, program);
  for (const auto &b : buffers)
    BeamzAppendBufferKey(&key, b);
  for (int c = 0; c < 6; ++c) {
    BeamzAppendBufferKey(&key, launch.final_fields[c]);
    BeamzAppendBufferKey(&key, launch.scratch_fields[c]);
  }
  auto enqueue = [&]() {
    const BeamzBuffer *current = original;
    const BeamzBuffer *dest = launch.final_fields;
    const YeeStep sequence{stream, program};
    auto enqueue_core = [&](const auto &p, const BeamzBuffer *next) {
#if BEAMZ_CUDA_MSTEP_INPLACE_EDGES
      if (use_inplace_edges && !use_full_intermediates)
        return BeamzEnqueueMstepCorePublish(
            stream, p.first, p.second, next, launch.scratch_fields,
            launch.slots, launch.core_masks, launch.bounds);
#endif
      return BeamzEnqueueMstepCore(stream, p.first, p.second, next,
                                    launch.core_masks, launch.bounds);
    };
    auto first_edge = [&](const BeamzLaunch &phase) {
#if BEAMZ_CUDA_MSTEP_FULL_INTERMEDIATES
      if (use_full_intermediates)
        return BeamzEnqueueMstepEdgeFull(
            stream, phase, launch.first_cells, extent[1], extent[2]);
#endif
#if BEAMZ_CUDA_MSTEP_INPLACE_EDGES
      if (use_inplace_edges)
        return BeamzEnqueueMstepEdgeAndPublish(
            stream, phase, launch.first_cells, launch.scratch_fields,
            launch.slots, launch.core_masks, launch.bounds, extent[1], extent[2]);
#endif
      return BeamzEnqueueMstepEdge(
          stream, phase, launch.first_cells, extent[1], extent[2]);
    };
    auto second_edge = [&](const BeamzLaunch &phase) {
#if BEAMZ_CUDA_MSTEP_INPLACE_EDGES || BEAMZ_CUDA_MSTEP_FULL_INTERMEDIATES
      if (use_inplace_edges)
        return BeamzEnqueueMstepEdgeFull(
            stream, phase, launch.edge_cells, extent[1], extent[2]);
#endif
      return BeamzEnqueueMstepEdge(
          stream, phase, launch.edge_cells, extent[1], extent[2]);
    };
    for (int step = 0; step + 1 < program.nsteps; step += 2) {
      const auto advance_first = [&](const BeamzLaunch& phase) {
        if (phase.phase == 0) {
          const auto error = enqueue_core(phases(current, current), dest);
          if (error != cudaSuccess) return error;
        }
        return first_edge(phase);
      };
      // All frozen-input core reads finish before first_cells updates A. The
      // publication variant copies core H1/E1; FULL_INTERMEDIATES recomputes
      // all S=first_cells directly. The latter only promises correct values
      // at actual second-step/observation dependencies, not discarded halos.
      const BeamzBuffer *first_fields = use_inplace_edges ? current : scratch;
      auto first = phases(current, first_fields);
      if (auto error = sequence.Enqueue(step, first.first, first.second, advance_first);
          error != cudaSuccess) return error;
      // E2 must read H2 from the complete destination bank, not from the
      // partially advanced input bank. phases(A,B) preserves that distinction.
      auto second = phases(first_fields, dest);
      if (auto error = sequence.Enqueue(step + 1, second.first, second.second, second_edge);
          error != cudaSuccess) return error;
      current = dest;
      dest = current == original ? launch.final_fields : original;
    }
    if (program.nsteps % 2) {
      const int step = program.nsteps - 1;
      auto tail = phases(current, current);
      return sequence.Enqueue(step, tail.first, tail.second, [&](const BeamzLaunch& phase) {
        return BeamzEnqueuePhase(stream, phase);
      });
    }
    return cudaSuccess;
  };
  return BeamzLaunchGraph(stream, key,
                          FlagEnabled(program.h_ab, kBeamzGraphCache),
                          program.graph_cache_capacity, enqueue);
}
