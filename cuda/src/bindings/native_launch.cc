#include "native_launch.h"

#include <algorithm>

using namespace beamz::cuda::abi;

bool BeamzProgramAttributes::Valid() const {
  constexpr int limit = 1 << kSourceGroupCount;
  return abi_version == kAbiVersion && nsteps > 0 && boundary_code >= 0 &&
         metric_kind >= 0 && metric_kind <= 2 && monitor_count >= 0 &&
         graph_cache_capacity >= 0 && graph_cache_capacity <= 4096 &&
         coincident_source_group_mask >= 0 && coincident_source_group_mask < limit &&
         disjoint_source_group_mask >= 0 && disjoint_source_group_mask < limit &&
         !(coincident_source_group_mask & disjoint_source_group_mask);
}

int BeamzProgramAttributes::GraphCount() const {
  return cpml_enabled ? kCpmlGraphInputCount : kYeeGraphInputCount;
}

int BeamzProgramAttributes::StateCount() const {
  return cpml_enabled ? kCpmlGraphOutputCount : kYeeGraphOutputCount;
}

int BeamzProgramAttributes::MonitorOffset() const {
  return SourceOffset() + (sources ? kSourceGroupCount * kSourceGroupBufferCount : 0);
}

int BeamzProgramAttributes::InputCount() const {
  return MonitorOffset() + (monitor_packet ? kMonitorInputCount : int(sources));
}

BeamzLaunch BeamzPhase(int abi_version, int flags, int phase, int terms,
                       int metric, float dt, float resolution, int boundary) {
  BeamzLaunch launch{};
  launch.abi_version = abi_version;
  launch.cuda_flags = flags;
  launch.phase = phase;
  launch.nterms = terms;
  launch.metric_kind = metric;
  launch.dt = dt;
  launch.resolution = resolution;
  launch.inv_resolution = 1.0f / resolution;
  launch.dt_over_eps = dt / 8.8541878128e-12f;
  launch.dt_over_mu = dt / 1.25663706212e-6f;
  launch.metallic_edges = boundary & 0x3f;
  launch.uniform_cpml_thickness = boundary >> 8;
  return launch;
}

BeamzDftGroupLaunch BeamzDftGroups(const BeamzBuffer* descriptors,
                                   const BeamzBuffer* accumulators,
                                   const BeamzBuffer* phases,
                                   const BeamzBuffer* clocks, int count) {
  BeamzDftGroupLaunch monitors{};
  monitors.indices = descriptors[kMonitorIndicesInput];
  monitors.weights = descriptors[kMonitorWeightsInput];
  monitors.frequencies = descriptors[kMonitorFrequenciesInput];
  monitors.component_masks = descriptors[kMonitorComponentMasksInput];
  monitors.counts = descriptors[kMonitorCountsInput];
  monitors.codes = descriptors[kMonitorCodesInput];
  monitors.windows = descriptors[kMonitorWindowsInput];
  monitors.dft_re = accumulators[0];
  monitors.dft_im = accumulators[1];
  monitors.dft_weight = accumulators[2];
  monitors.phase_sin = phases[0];
  monitors.phase_cos = phases[1];
  monitors.phase_window = phases[2];
  monitors.time = clocks[0];
  monitors.current_step = clocks[1];
  monitors.elapsed_steps = clocks[2];
  monitors.monitor_count = count;
  return monitors;
}

void BeamzProgramStorage::Bind(const BeamzProgramAttributes& attributes,
                               const BeamzBuffer* inputs, const BeamzBuffer* outputs,
                               const BeamzBuffer* dft, const BeamzBuffer* resident_fields) {
  const bool cpml = attributes.cpml_enabled;
  const bool temporal = attributes.field_banks > 1;
  const int terms = cpml ? kCpmlTermCount : 0;
  const int material = !cpml && temporal ? 2 * kFieldCount : kFieldCount;
  const int phase_size = cpml ? kCpmlPhaseInputCount : kFieldCount;
  const auto* metrics = inputs + material + 2 * phase_size;
  const auto bind_bank = [&](BeamzLaunch& magnetic, BeamzLaunch& electric,
                             const BeamzBuffer* current, const BeamzBuffer* next,
                             const BeamzBuffer* psi, bool reverse) {
    for (int phase = 0; phase < 2; ++phase) {
      auto& launch = phase ? electric : magnetic;
      launch = BeamzPhase(attributes.abi_version, attributes.cuda_flags, phase,
                          terms, attributes.metric_kind, attributes.dt,
                          attributes.resolution, attributes.boundary_code);
      std::copy_n(inputs + material + phase * phase_size, phase_size,
                  launch.inputs + kFieldCount);
      std::copy_n(metrics + 3 * phase, 3, launch.metrics);
      if (cpml) {
        std::copy_n(psi + phase * terms, terms, launch.outputs + 3);
        if (reverse)
          std::copy_n(outputs + kTemporalHPsiWorkspaceOffset + phase * terms,
                      terms, launch.inputs + kCpmlHPsiInputOffset);
      }
    }
    BeamzBindFields(magnetic, electric, current, next);
  };
  if (temporal) {
    const auto* alternate = outputs + kFieldCount;
    bind_bank(program.h_ab, program.e_ab, cpml ? outputs : inputs, alternate,
              cpml ? outputs + kTemporalHPsiWorkspaceOffset : nullptr, false);
    bind_bank(program.h_ba, program.e_ba, alternate, outputs,
              cpml ? outputs + kTemporalHPsiOutputOffset : nullptr, true);
    if (attributes.field_banks == 3)
      std::copy_n(outputs + attributes.DftOffset() - kFieldCount, kFieldCount,
                  program.pair_fields);
  } else {
    bind_bank(program.h_ab, program.e_ab, resident_fields ? resident_fields : inputs,
              resident_fields ? resident_fields : outputs, outputs + kFieldCount, false);
  }
  program.field_bank_count = attributes.field_banks;
  program.nsteps = attributes.nsteps;
  program.graph_cache_capacity = attributes.graph_cache_capacity;
  program.schedule_flags = attributes.schedule_flags;
  if (!attributes.sources) return;
  const auto* monitor = inputs + attributes.MonitorOffset();
  const auto& clock = monitor[attributes.monitor_packet ? kMonitorCurrentStepInput : 0];
  const auto* source = inputs + attributes.SourceOffset();
  for (int index = 0; index < int(kSourceGroupCount); ++index, source += kSourceGroupBufferCount) {
    auto& group = groups[index];
    group.coefficients = source[kSourceGroupCoefficientsInput];
    group.waveforms = source[kSourceGroupWaveformsInput];
    group.starts = source[kSourceGroupStartsInput];
    group.current_step = clock;
    group.component = index % 3;
    group.timing = index / 3;
    group.coincident = (attributes.coincident_source_group_mask >> index) & 1;
    group.disjoint = (attributes.disjoint_source_group_mask >> index) & 1;
  }
  program.source_groups = groups;
  program.source_group_count = kSourceGroupCount;
  if (attributes.monitor_count) {
    if (!dft) dft = outputs + attributes.DftOffset();
    monitors = BeamzDftGroups(monitor, dft, dft + 3, monitor + kMonitorTimeInput,
                              attributes.monitor_count);
    program.monitors = &monitors;
  }
}
