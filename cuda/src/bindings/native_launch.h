#ifndef BEAMZ_CUDA_NATIVE_LAUNCH_H_
#define BEAMZ_CUDA_NATIVE_LAUNCH_H_

#include "abi_layout.h"
#include "launch.h"

struct BeamzProgramAttributes {
  int abi_version = beamz::cuda::abi::kAbiVersion;
  int cuda_flags = beamz::cuda::abi::kBeamzGraphCache;
  int nsteps = 1, boundary_code = 0, metric_kind = 0;
  int monitor_count = 0, coincident_source_group_mask = 0;
  int disjoint_source_group_mask = 0, graph_cache_capacity = 32;
  int schedule_flags = 0;
  bool cpml_enabled = false;
  float dt = 0.f, resolution = 0.f;
  int field_banks = 1, workspace_count = 0;
  bool sources = true, monitor_packet = true;

  bool Valid() const;
  int GraphCount() const;
  int StateCount() const;
  int SourceOffset() const { return GraphCount() + workspace_count; }
  int MonitorOffset() const;
  int DftOffset() const { return StateCount() + workspace_count; }
  int InputCount() const;
};

struct BeamzProgramStorage {
  BeamzSourceGroupLaunch groups[beamz::cuda::abi::kSourceGroupCount]{};
  BeamzDftGroupLaunch monitors{};
  BeamzProgramLaunch program{};

  void Bind(const BeamzProgramAttributes& attributes, const BeamzBuffer* inputs,
            const BeamzBuffer* outputs, const BeamzBuffer* dft = nullptr,
            const BeamzBuffer* resident_fields = nullptr);
};

BeamzLaunch BeamzPhase(int abi_version, int flags, int phase, int terms,
                       int metric, float dt, float resolution, int boundary);
BeamzDftGroupLaunch BeamzDftGroups(const BeamzBuffer* descriptors,
                                   const BeamzBuffer* accumulators,
                                   const BeamzBuffer* phases,
                                   const BeamzBuffer* clocks, int count);

#endif
