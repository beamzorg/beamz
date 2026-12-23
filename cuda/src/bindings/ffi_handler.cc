#include "ffi_handler.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <string>

#include "abi_layout.h"
#include "native_launch.h"
#ifndef BEAMZ_CUDA_CPU_CONTRACT
#include "kernels.h"
#endif
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using namespace beamz::cuda::abi;

namespace {

ffi::Error LaunchStatus(int error, const char* operation = "BeamZ CUDA program") {
  if (!error) return ffi::Error::Success();
  return ffi::Error::Internal(std::string(operation) + " launch failed: " + std::to_string(error));
}

ffi::Error DecodeBuffer(const ffi::AnyBuffer& value, BeamzBuffer& output) {
  const auto type = value.element_type();
  if (type != ffi::DataType::F32 && type != ffi::DataType::S32)
    return ffi::Error::InvalidArgument("BeamZ CUDA accepts f32 and s32 buffers");
  const auto dims = value.dimensions();
  if (dims.size() > 4) return ffi::Error::InvalidArgument("BeamZ CUDA accepts buffers of rank <= 4");
  output = {value.untyped_data(), int(dims.size()), type == ffi::DataType::F32 ? kBeamzF32 : kBeamzS32,
            {1, 1, 1, 1}};
  std::copy_n(dims.begin(), dims.size(), output.dims);
  if (output.rank == 3) {
    if (dims[1] > INT32_MAX || dims[2] > INT32_MAX || dims[1] * dims[2] > INT32_MAX)
      return ffi::Error::InvalidArgument("rank-three pitches exceed int32 offsets");
    BeamzDenseStrides(output);
  }
  return ffi::Error::Success();
}

ffi::Error DecodeBuffer(ffi::Result<ffi::AnyBuffer>& value, BeamzBuffer& output) {
  return DecodeBuffer(*value, output);
}

struct BufferRange {
  BeamzBuffer* data;
  size_t count;
  template <size_t Size>
  BufferRange(BeamzBuffer (&buffers)[Size], size_t count = Size, size_t offset = 0)
      : data(offset <= Size && count <= Size - offset ? buffers + offset : nullptr), count(count) {}
  BufferRange(BeamzBuffer& scalar, bool present) : data(&scalar), count(present) {}
};

template <class Packet>
ffi::Error Decode(const Packet& packet, std::initializer_list<BufferRange> ranges) {
  size_t cursor = 0;
  for (const auto& range : ranges) {
    if (!range.data || range.count > packet.size() - cursor)
      return ffi::Error::InvalidArgument("too many BeamZ CUDA buffers");
    for (size_t index = 0; index < range.count; ++index) {
      auto value = packet.template get<ffi::AnyBuffer>(cursor++);
      if (!value) return value.error();
      if (auto error = DecodeBuffer(*value, range.data[index]); error.failure()) return error;
    }
  }
  return cursor == packet.size() ? ffi::Error::Success()
                                 : ffi::Error::InvalidArgument("too many BeamZ CUDA buffers");
}

bool ValidPhase(int phase, int terms, int metric) {
  return (phase == 0 || phase == 1) && (terms == 0 || terms == kCpmlTermCount) && metric >= 0 && metric <= 2;
}

template <bool sharded>
ffi::Error PhaseHandler(void* stream, ffi::RemainingArgs args, ffi::RemainingRets rets,
                        int32_t abi_version, int32_t cuda_flags, int32_t phase,
                        int32_t nterms, float dt, float resolution,
                        int32_t boundary_code, int32_t metric_kind) {
  if (abi_version != kAbiVersion) return ffi::Error::InvalidArgument("beamz_cuda ABI version mismatch");
  if (!ValidPhase(phase, nterms, metric_kind))
    return ffi::Error::InvalidArgument("invalid BeamZ CUDA phase or CPML term count");
  const size_t payload_count = 13 + 4 * static_cast<size_t>(nterms);
  const size_t output_count = 3 + static_cast<size_t>(nterms);
  constexpr auto launcher = sharded ? BeamzLaunchSharded : BeamzLaunchStreamed;
  const bool tensor = !sharded && phase == 1 &&
                      args.size() == payload_count + 3 + kTensorInputCount;
  if (args.size() != payload_count + 3 + (sharded ? 7 : 0) +
                         (tensor ? kTensorInputCount : 0) ||
      rets.size() != output_count + (tensor ? 3 : 0)) {
    return ffi::Error::InvalidArgument("invalid BeamZ CUDA phase buffer count");
  }
  auto launch = BeamzPhase(abi_version, cuda_flags, phase, nterms, metric_kind,
                           dt, resolution, boundary_code);
  BeamzBuffer buffers[kTensorInputCount]{}, scratch[3]{};
  if (auto error = Decode(args, {{launch.inputs, payload_count}, launch.metrics,
                                 {launch.shard_geometry, sharded}, {launch.shard_halos, sharded ? 6u : 0u},
                                 {buffers, tensor ? kTensorInputCount : 0}}); error.failure()) return error;
  if (auto error = Decode(rets, {{launch.outputs, output_count}, {scratch, tensor ? 3u : 0u}});
      error.failure()) return error;
  BeamzTensorLaunch tensor_launch{};
  if (tensor) {
    tensor_launch = BeamzTensor(buffers, scratch);
    launch.tensor = &tensor_launch;
  }
  return LaunchStatus(launcher(stream, launch), "BeamZ CUDA kernel");
}

constexpr auto StreamedHandler = PhaseHandler<false>;
constexpr auto ShardedHandler = PhaseHandler<true>;

#ifdef BEAMZ_CUDA_CPU_CONTRACT
// The test harness executes the same cell arithmetic and typed FFI decoder on
// CPU. CPU FFI contexts have no CUDA stream; production builds use the GPU bind.
ffi::Error ShardedHostHandler(ffi::RemainingArgs args, ffi::RemainingRets rets,
                              int32_t abi_version, int32_t cuda_flags,
                              int32_t phase, int32_t nterms, float dt,
                              float resolution, int32_t boundary_code,
                              int32_t metric_kind) {
  return ShardedHandler(nullptr, args, rets, abi_version, cuda_flags, phase,
                        nterms, dt, resolution, boundary_code, metric_kind);
}
#endif

#ifndef BEAMZ_CUDA_CPU_CONTRACT
ffi::Error AdjointHandler(void* stream, ffi::RemainingArgs args,
                          ffi::RemainingRets rets, int32_t abi_version,
                          int32_t cuda_flags, int32_t phase, int32_t nterms,
                          float dt, float resolution, int32_t boundary_code,
                          int32_t metric_kind, int64_t gradient_mask) {
  if (abi_version != kAbiVersion || !ValidPhase(phase, nterms, metric_kind))
    return ffi::Error::InvalidArgument("invalid BeamZ CUDA adjoint attributes");
  const size_t payload = 13 + 4 * static_cast<size_t>(nterms);
  const size_t output_count = 3 + static_cast<size_t>(nterms);
  if (args.size() != payload + 3 + output_count ||
      rets.size() != payload + 2) {
    return ffi::Error::InvalidArgument("invalid BeamZ CUDA adjoint buffer count");
  }
  BeamzAdjointLaunch launch{};
  launch.gradient_mask = static_cast<uint64_t>(gradient_mask);
  launch.phase = BeamzPhase(abi_version, cuda_flags, phase, nterms, metric_kind,
                            dt, resolution, boundary_code);
  if (auto error = Decode(args, {{launch.phase.inputs, payload}, launch.phase.metrics,
                                 {launch.phase.outputs, output_count}}); error.failure()) return error;
  if (auto error = Decode(rets, {{launch.gradients, 12}, {launch.gradients, payload - 13, 13},
                                 launch.metric_gradients}); error.failure()) return error;
  // Empty primal slots carry no numerical data. Their shape follows the exact
  // Yee supports of the incoming cotangents, so no full zero-valued residual
  // fields need to be allocated, initialized, or copied by XLA.
  const auto restore_shape = [](BeamzBuffer* value, const BeamzBuffer& support) {
    if (value->rank == 1 && value->dims[0] == 0) *value = support;
  };
  for (int component = 0; component < 3; ++component) {
    restore_shape(&launch.phase.inputs[component], launch.phase.outputs[component]);
    auto& source = launch.phase.inputs[3 + component];
    if (source.rank == 1 && source.dims[0] == 0) {
      const int target = component == 0 ? 1 : 0;
      const int axis = component == 2 ? 1 : 0;
      source = launch.phase.outputs[target];
      source.dims[axis] += phase == 0 ? 1 : -1;
      BeamzDenseStrides(source);
    }
  }
  for (int term = 0; term < nterms; ++term)
    restore_shape(&launch.phase.inputs[13 + 3 * nterms + term],
                  launch.phase.outputs[3 + term]);
  return LaunchStatus(BeamzLaunchAdjoint(stream, launch), "BeamZ CUDA adjoint");
}

ffi::Error MaterialAdjointHandler(void* stream, ffi::RemainingArgs args,
                                  ffi::RemainingRets rets, int32_t abi_version,
                                  int32_t cuda_flags, int32_t nterms, float dt,
                                  float resolution, int32_t boundary_code_h,
                                  int32_t boundary_code_e, int32_t metric_kind,
                                  int32_t e_gradient_mask) {
  if (nterms != 0 && nterms != 6)
    return ffi::Error::InvalidArgument("invalid material-adjoint CPML term count");
  constexpr size_t observation_inputs = kMonitorInputCount - 3;
  const bool unit_h = e_gradient_mask == 111;
  const bool regional = unit_h || e_gradient_mask == 47;
  if (unit_h && (nterms != 6 || metric_kind != 0 || boundary_code_h <= 0 ||
                 boundary_code_h != boundary_code_e || (boundary_code_h & 255)))
    return ffi::Error::InvalidArgument("in-place H requires open uniform CPML");
  const bool saved_decay = e_gradient_mask == 31;
  const bool saved_curl = e_gradient_mask == 15 || saved_decay || regional;
  const int metadata_h = 12, metadata_e = metadata_h + 1 + 3 * nterms;
  const int metrics = metadata_e + 1 + 3 * nterms, known_h = metrics + 6;
  const int old_psi_e = known_h + 3, cot_fields = old_psi_e + nterms;
  const int cot_psi_h = cot_fields + 6, cot_psi_e = cot_psi_h + nterms;
  const int accumulated = cot_psi_e + nterms, old_e = accumulated + 4;
  const int material_out = 6 + 2 * nterms, workspace = material_out + 3, decay_out = workspace + 3;
  const size_t base_args = old_e + (saved_decay ? 6 : regional ? 1 : 0);
  const size_t base_rets = decay_out + (saved_decay ? 3 : 0);
  const bool observe = args.size() == base_args + observation_inputs;
  if (saved_curl) e_gradient_mask = 7;
  if (abi_version != kAbiVersion || metric_kind < 0 || metric_kind > 2 ||
      e_gradient_mask < 0 || e_gradient_mask > 7 || (!observe && args.size() != base_args) ||
      rets.size() != base_rets + (observe ? 3 : 0))
    return ffi::Error::InvalidArgument("invalid material-adjoint attributes/counts");
  BeamzBuffer in[93 + observation_inputs]{}, out[30]{};
  if (auto error = Decode(args, {{in, args.size()}}); error.failure()) return error;
  if (auto error = Decode(rets, {{out, rets.size()}}); error.failure()) return error;
  const auto frame = [](const BeamzBuffer& bank, int index = 0) {
    BeamzBuffer view{bank.data, 3, bank.element_type, {bank.dims[1], bank.dims[2], bank.dims[3], 0}};
    BeamzDenseStrides(view);
    const size_t elements = size_t(view.dims[0]) * view.plane_stride;
    if (index && elements) view.data = static_cast<float*>(bank.data) + elements * index;
    return view;
  };
  const auto& iteration = in[accumulated + 3];
  const bool chunk = iteration.rank == 1;
  if ((!chunk && iteration.rank != 0) ||
      ((observe || saved_curl) && !chunk) ||
      iteration.element_type != kBeamzS32 || !iteration.data ||
      (chunk && (iteration.dims[0] < 1 || iteration.dims[0] > INT32_MAX)))
    return ffi::Error::InvalidArgument("reverse iteration must be an int32 scalar or vector");
  BeamzAdjointLaunch magnetic{}, electric{};
  const bool replay_fields = e_gradient_mask && !saved_curl;
  for (int kind = 0; kind < 2; ++kind) {
    auto& launch = kind ? electric : magnetic;
    auto& phase = launch.phase;
    phase = BeamzPhase(abi_version, cuda_flags, kind, nterms, metric_kind, dt, resolution,
                       kind ? boundary_code_e : boundary_code_h);
    std::copy_n(in + 6 * kind, 6, phase.inputs + 6);
    std::copy_n(in + (kind ? metadata_e : metadata_h), 1 + 3 * nterms, phase.inputs + 12);
    std::copy_n(in + metrics + 3 * kind, 3, phase.metrics);
    std::copy_n(in + cot_fields + 3 * kind, 3, launch.source_cotangents);
    for (auto& gradient : launch.gradients) gradient.rank = 1;
    for (auto& gradient : launch.metric_gradients) gradient.rank = 1;
    launch.accumulate_sources = true;
    launch.reverse_iteration = iteration;
    launch.reverse_iteration.rank = 0;
    for (int term = 0; term < nterms; ++term) {
      const auto& input = in[(kind ? cot_psi_e : cot_psi_h) + term];
      const auto& output = out[6 + kind * nterms + term];
      if (input.rank != 4 || input.dims[0] != 2 || output.rank != 4 ||
          output.dims[0] != 2 || input.data != output.data)
        return ffi::Error::InvalidArgument("CPML cotangent banks must alias two-bank inputs");
      const auto bank = frame(input);
      const int slot = 13 + 3 * nterms + term;
      phase.inputs[slot] = kind && replay_fields ? in[old_psi_e + term] : bank;
      phase.outputs[3 + term] = bank;
      launch.gradients[slot] = frame(output);
      const auto stride = BeamzCheckedElements(bank);
      if (stride < 0) return ffi::Error::InvalidArgument("CPML bank stride exceeds int32");
      launch.psi_bank_stride[term] = int32_t(stride);
    }
  }
  for (int component = 0; component < 3; ++component) {
    const auto& target = in[cot_fields + component];
    const auto& source = in[cot_fields + 3 + component];
    if (chunk && (target.data != out[component].data || source.data != out[3 + component].data))
      return ffi::Error::InvalidArgument("chunk field cotangents must alias inputs");
    if ((e_gradient_mask & (1 << component)) && in[accumulated + component].data != out[material_out + component].data)
      return ffi::Error::InvalidArgument("material accumulator must alias input");
    magnetic.phase.inputs[component] = source;
    magnetic.phase.inputs[3 + component] = electric.phase.inputs[component] = target;
    electric.phase.inputs[3 + component] = replay_fields ? in[known_h + component] : source;
    electric.phase.outputs[component] = target;
    if (unit_h && (in[component].rank != 0 || out[workspace + component].rank != 1 ||
                   out[workspace + component].dims[0] != 0))
      return ffi::Error::InvalidArgument("expected scalar H decay and no workspace");
    // E gathers its neighbors from E only and reads the old H at this point.
    // The following H transpose reads H and skips the identity diagonal.
    magnetic.phase.outputs[component] = electric.gradients[3 + component] =
        unit_h ? out[3 + component] : out[workspace + component];
    magnetic.gradients[component] = out[3 + component];
    magnetic.gradients[3 + component] = out[component];
    electric.gradients[9 + component] = out[material_out + component];
    magnetic.source_decays[component] = in[6 + component];
  }
  const uint64_t psi_mask = nterms ? uint64_t{63} << 31 : 0;
  magnetic.gradient_mask = uint64_t{63} | psi_mask;
  electric.gradient_mask = uint64_t{56} | psi_mask | (static_cast<uint64_t>(e_gradient_mask) << 9);
  electric.accumulate_material = true;
  const int steps = chunk ? static_cast<int>(iteration.dims[0]) : 1;
  BeamzDftGroupLaunch monitors{};
  if (observe) {
    const auto* descriptors = in + base_args;
    const int64_t monitor_count = descriptors[kMonitorIndicesInput].dims[0];
    if (monitor_count < 1 || monitor_count > 65535 / 6)
      return ffi::Error::InvalidArgument("invalid material-adjoint monitor count");
    monitors = BeamzDftGroups(descriptors, descriptors + kMonitorDftReInput,
                               out + base_rets, descriptors + kMonitorPhaseSinInput,
                               static_cast<int>(monitor_count));
    if (BeamzValidateNativeMonitors(monitors))
      return ffi::Error::InvalidArgument("invalid material-adjoint monitor buffers");
  }
  const auto valid_tape = [&](const BeamzBuffer& tape, const BeamzBuffer& field) {
    if (tape.rank != 4 || tape.dims[0] != steps || tape.element_type != kBeamzF32)
      return false;
    for (int axis = 0; axis < 3; ++axis)
      if (tape.dims[axis + 1] != field.dims[axis]) return false;
    return tape.data || field.dims[0] * field.dims[1] * field.dims[2] == 0;
  };
  if (saved_decay) {
    for (int c = 0; c < 3; ++c) {
      const auto &target = in[cot_fields + c];
      const auto &decay = electric.phase.inputs[6 + c];
      const auto &gradient = out[decay_out + c];
      if (!valid_tape(in[old_e + c], target) || decay.rank != 3 ||
          gradient.rank != 3 || gradient.element_type != kBeamzF32 ||
          gradient.data != in[old_e + 3 + c].data)
        return ffi::Error::InvalidArgument(
            "invalid electric decay adjoint tape/accumulator");
      for (int axis = 0; axis < 3; ++axis)
        if (decay.dims[axis] != target.dims[axis] ||
            gradient.dims[axis] != target.dims[axis])
          return ffi::Error::InvalidArgument(
              "decay adjoint requires dense Yee coefficients");
    }
  }
  if (regional) {
    if (!electric.curl_region.Bind(in[old_e], in + known_h, in + cot_fields, steps))
      return ffi::Error::InvalidArgument("invalid regional electric curl tape");
  } else if (chunk && e_gradient_mask) {
    for (int c = 0; c < 3; ++c)
      if (!valid_tape(in[known_h + c],
                      in[cot_fields + c + (saved_curl ? 0 : 3)]))
        return ffi::Error::InvalidArgument("invalid material adjoint tape");
    for (int term = 0; !saved_curl && term < nterms; ++term)
      if (!valid_tape(in[old_psi_e + term], frame(in[cot_psi_e + term])))
        return ffi::Error::InvalidArgument("invalid electric CPML adjoint tape");
  }
  // E produces the H cotangents for the H transpose. Only non-identity
  // diagonals need a distinct H bank for the result of that transpose.
  const auto cuda_stream = static_cast<cudaStream_t>(stream);
  const bool batched_phases =
      observe && steps <= 65535 &&
      monitors.phase_sin.dims[0] >= int64_t{steps} * monitors.monitor_count &&
      int64_t{steps} * monitors.monitor_count * monitors.frequencies.dims[1] <=
          INT32_MAX;
  int error = batched_phases
                  ? BeamzEnqueueDftPhases(cuda_stream, dt, monitors, 0, steps)
                  : 0;
  for (int reverse = 0; reverse < steps && error == 0; ++reverse) {
    const int index = steps - 1 - reverse;
    magnetic.reverse_iteration.data = electric.reverse_iteration.data =
        static_cast<int32_t*>(iteration.data) + reverse;
    if (chunk && replay_fields) {
      for (int component = 0; component < 3; ++component)
        electric.phase.inputs[3 + component] = frame(in[known_h + component], index);
      for (int term = 0; term < nterms; ++term)
        electric.phase.inputs[13 + 3 * nterms + term] = frame(in[old_psi_e + term], index);
    }
    if (observe && !batched_phases)
      error = BeamzEnqueueDftPhases(cuda_stream, dt, monitors, index, 1);
    if (observe && error == 0)
      error = BeamzEnqueueDftTranspose(cuda_stream, in + cot_fields, dt,
                                       monitors, batched_phases ? index : 0);
    if (error == 0 && saved_curl) {
      BeamzBuffer curls[3], old_fields[3];
      for (int component = 0; component < 3; ++component) {
        curls[component] = frame(in[known_h + component], index);
        if (saved_decay) old_fields[component] = frame(in[old_e + component], index);
      }
      error = BeamzLaunchAdjointFromCurl(
          stream, electric, curls, saved_decay ? old_fields : nullptr,
          saved_decay ? out + decay_out : nullptr);
    } else if (error == 0) {
      error = BeamzLaunchAdjoint(stream, electric);
    }
    if (error == 0) error = BeamzLaunchAdjoint(stream, magnetic);
  }
  return LaunchStatus(error, "material adjoint");
}
#endif

// Input/output aliasing has already been established by XLA. Only the six
// field components in each bank have padded storage; coefficients and
// compressed CPML recurrences retain their logical indexing and allocations.
ffi::Error ConfigurePaddedFields(BeamzBuffer* outputs, const BeamzProgramAttributes& attributes,
                                 int nz, int ny, int nx) {
  if (nz <= 0 || ny <= 0 || nx <= 0 || nz >= INT32_MAX || ny >= INT32_MAX || nx >= INT32_MAX)
    return ffi::Error::InvalidArgument("invalid logical field extents");
  for (int bank = 0; bank < attributes.field_banks; ++bank) {
    const int first = bank == 2 ? attributes.DftOffset() - kFieldCount : bank * kFieldCount;
    for (int component = 0; component < int(kFieldCount); ++component) {
      auto& field = outputs[first + component];
      const int64_t depth = nz + BeamzYeeStagger(component, 0);
      const int64_t height = ny + BeamzYeeStagger(component, 1);
      const int64_t width = nx + BeamzYeeStagger(component, 2);
      if (field.rank != 3 || field.element_type != kBeamzF32 || field.dims[0] != depth ||
          field.dims[1] < height || field.dims[2] < width || BeamzCheckedElements(field) < 0)
        return ffi::Error::InvalidArgument("invalid padded field allocation");
      field.dims[1] = height;
      field.dims[2] = width;
    }
  }
  return ffi::Error::Success();
}

ffi::Error BindReplayState(const BeamzBuffer* inputs, const BeamzBuffer* outputs,
                           BeamzBuffer* state, int terms) {
  for (int component = 0; component < 3; ++component) {
    state[component] = inputs[component];
    state[3 + component] = outputs[component];
    if (outputs[component].data != inputs[3 + component].data)
      return ffi::Error::InvalidArgument("replay electric scratch must alias its input");
  }
  for (int term = 0; term < terms; ++term) {
    state[6 + term] = outputs[3 + term];
    state[6 + terms + term] = inputs[kCpmlEPsiInputOffset + term];
    if (outputs[3 + term].data != inputs[kCpmlHPsiInputOffset + term].data)
      return ffi::Error::InvalidArgument("replay magnetic CPML scratch must alias its input");
  }
  return ffi::Error::Success();
}

ffi::Error BindPublication(BeamzProgramLaunch& program, const BeamzBuffer& mask,
                            const BeamzBuffer* fields) {
  int64_t extent[3] = {};
  for (int component = 0; component < int(kFieldCount); ++component)
    for (int axis = 0; axis < 3; ++axis)
      extent[axis] = std::max(extent[axis], fields[component].dims[axis]);
  if (mask.rank != 3 || mask.element_type != kBeamzS32 ||
      mask.dims[0] != extent[0] || mask.dims[1] != (extent[1] + 7) / 8 ||
      mask.dims[2] != (extent[2] + 15) / 16)
    return ffi::Error::InvalidArgument("invalid temporal publication map");
  program.pair_publication = mask;
  return ffi::Error::Success();
}

#ifndef BEAMZ_CUDA_CPU_CONTRACT
int LaunchMstep(void* stream, const BeamzProgramLaunch& program,
                const BeamzBuffer* workspace, const BeamzBuffer* plan) {
  BeamzMstepLaunch launch{program, {}, {}, plan[0], plan[1], plan[2], plan[3], plan[4]};
  std::copy_n(workspace, kFieldCount, launch.final_fields);
  std::copy_n(workspace + kFieldCount, kFieldCount, launch.scratch_fields);
  return BeamzLaunchMstep(stream, launch);
}
#endif

template <bool Mstep>
ffi::Error ProgramHandler(
    void* stream, ffi::RemainingArgs args, ffi::RemainingRets rets,
    int32_t abi_version, int32_t cuda_flags, int32_t nsteps, float dt,
    float resolution, int32_t boundary_code, int32_t metric_kind,
    int32_t layout, int32_t cpml_enabled, int32_t monitor_count,
    int32_t coincident_mask, int32_t disjoint_mask,
    int32_t graph_cache_capacity, int32_t schedule_flags, int32_t logical_z,
    int32_t logical_y, int32_t logical_x, int32_t temporal_steps) {
  BeamzProgramAttributes attributes{abi_version, cuda_flags, nsteps, boundary_code, metric_kind,
      monitor_count, coincident_mask, disjoint_mask, graph_cache_capacity, schedule_flags,
      cpml_enabled != 0, dt, resolution};
  if (!attributes.Valid() || cpml_enabled < 0 || cpml_enabled > 1 ||
      temporal_steps < 1 || temporal_steps > 2)
    return ffi::Error::InvalidArgument("invalid BeamZ CUDA program attributes");

  const bool padded = logical_z || logical_y || logical_x;
  const bool temporal_cpml = layout == kProgramLayoutSourceTemporalCpml ||
                             layout == kProgramLayoutMonitorTemporalCpml;
  if constexpr (Mstep) {
    if (layout != kProgramLayoutYeeInPlace || temporal_steps != 2 || padded || metric_kind != 0)
      return ffi::Error::InvalidArgument("invalid cuda_mstep attributes");
    attributes.workspace_count = 2 * kFieldCount;
  } else {
    if (layout < kProgramLayoutYeeInPlace || layout > kProgramLayoutMonitorTemporalCpml)
      return ffi::Error::InvalidArgument("unknown BeamZ CUDA program buffer layout");
    attributes.sources = layout >= kProgramLayoutSourceInPlace;
    attributes.monitor_packet = layout >= kProgramLayoutMonitorInPlace;
    if (!attributes.sources && cpml_enabled != (layout == kProgramLayoutCpmlInPlace))
      return ffi::Error::InvalidArgument("inconsistent Yee and CPML layout");
    if ((!attributes.monitor_packet && monitor_count) ||
        (temporal_cpml && !cpml_enabled) || (!temporal_cpml && (padded || temporal_steps == 2)))
      return ffi::Error::InvalidArgument("inconsistent BeamZ CUDA program layout");
    if (temporal_cpml || layout == kProgramLayoutYeeTemporal) {
      attributes.field_banks = 1 + temporal_steps;
      attributes.workspace_count = attributes.StateCount() + (temporal_steps - 1) * kFieldCount;
    }
  }

  const size_t input_count = attributes.InputCount();
  const size_t state_count = attributes.DftOffset();
  const bool publication = attributes.field_banks == 3 && attributes.monitor_packet;
  const bool tensor = layout == kProgramLayoutMonitorInPlace &&
                      args.size() == input_count + kTensorInputCount;
  if (!Mstep && attributes.monitor_packet && !tensor && !monitor_count)
    return ffi::Error::InvalidArgument("empty monitor program requires tensor payload");
  const bool source_only = layout == kProgramLayoutSourceInPlace;
  const bool regional = (source_only || layout == kProgramLayoutMonitorInPlace) &&
                        args.size() == input_count + 1;
  const bool decay = source_only && !regional && rets.size() == state_count + 6;
  const bool curl = regional || (source_only && (decay || rets.size() == state_count + 3));
  const size_t expected_inputs = input_count + publication + regional +
      (Mstep ? kMstepPlanBufferCount : tensor ? kTensorInputCount : 0);
  const size_t expected_outputs = state_count + publication +
      (attributes.monitor_packet ? 6 : 0) + (tensor || curl ? 3 : 0) + (decay ? 3 : 0);
  if (args.size() != expected_inputs || rets.size() != expected_outputs)
    return ffi::Error::InvalidArgument("invalid BeamZ CUDA program buffer count");

  constexpr size_t workspace = kCpmlGraphOutputCount + kFieldCount;
  BeamzBuffer inputs[kCpmlGraphInputCount + workspace + kSourceGroupCount *
                      kSourceGroupBufferCount + kMonitorInputCount + 1]{};
  BeamzBuffer outputs[kCpmlGraphOutputCount + workspace + 6 + 1]{};
  if (auto error = Decode(args, {{inputs, expected_inputs}}); error.failure()) return error;
  if (auto error = Decode(rets, {{outputs, expected_outputs}}); error.failure()) return error;
  if (padded) {
    auto error = ConfigurePaddedFields(outputs, attributes, logical_z, logical_y, logical_x);
    if (error.failure()) return error;
  }

  const bool replay = source_only && outputs[state_count - 1].rank == 4;
  BeamzBuffer replay_state[kCpmlGraphOutputCount]{};
  const int terms = cpml_enabled ? kCpmlTermCount : 0;
  if (replay) {
    if (auto error = BindReplayState(inputs, outputs, replay_state, terms);
        error.failure()) return error;
  }
  BeamzProgramStorage storage;
  const auto* dft = layout == kProgramLayoutMonitorInPlace
                        ? inputs + attributes.MonitorOffset() + kMonitorDftReInput : nullptr;
  storage.Bind(attributes, inputs, replay ? replay_state : outputs, dft);
  auto& program = storage.program;
  BeamzTensorLaunch tensor_launch{};
  if (tensor) {
    tensor_launch = BeamzTensor(inputs + input_count, outputs + state_count + 6);
    program.e_ab.tensor = &tensor_launch;
  }
  if (publication) {
    storage.monitors.pair_samples = outputs[state_count + 6];
    if (auto error = BindPublication(program, inputs[input_count], outputs); error.failure()) return error;
  }
#ifdef BEAMZ_CUDA_CPU_CONTRACT
  if (Mstep || replay || curl) return ffi::Error::InvalidArgument("program requires CUDA");
#else
  if constexpr (Mstep)
    return LaunchStatus(LaunchMstep(stream, program, outputs + attributes.StateCount(),
                                    inputs + input_count));
  if (regional)
    return LaunchStatus(BeamzLaunchCurlTape(stream, program, outputs + expected_outputs - 3,
                                           nullptr, inputs + input_count));
  if (curl)
    return LaunchStatus(BeamzLaunchCurlTape(stream, program, outputs + state_count,
                                             decay ? outputs + state_count + 3 : nullptr));
  if (replay)
    return LaunchStatus(BeamzLaunchReplayTape(stream, program, outputs + 3 + terms,
                                               outputs + 6 + terms));
  if (attributes.sources && attributes.field_banks == 1 &&
      program.e_ab.uniform_cpml_thickness == 12 && program.e_ab.inputs[9].element_type == kBeamzF32)
    return LaunchStatus(BeamzLaunchTracedProgram(stream, program));
#endif
  return LaunchStatus(BeamzLaunchProgram(stream, program));
}

auto StreamBinding() {
  return ffi::Ffi::Bind().Ctx<ffi::PlatformStream<void*>>().RemainingArgs().RemainingRets()
      .Attr<int32_t>("abi_version").Attr<int32_t>("cuda_flags");
}

template <class Binding>
auto PhaseBinding(Binding binding) {
  return std::move(binding).template Attr<int32_t>("phase").template Attr<int32_t>("nterms")
      .template Attr<float>("dt").template Attr<float>("resolution")
      .template Attr<int32_t>("boundary_code").template Attr<int32_t>("metric_kind");
}

auto ProgramBinding() {
  return StreamBinding()
      .Attr<int32_t>("nsteps")
      .Attr<float>("dt")
      .Attr<float>("resolution")
      .Attr<int32_t>("boundary_code")
      .Attr<int32_t>("metric_kind")
      .Attr<int32_t>("program_layout")
      .Attr<int32_t>("cpml_enabled")
      .Attr<int32_t>("monitor_count")
      .Attr<int32_t>("coincident_source_group_mask")
      .Attr<int32_t>("disjoint_source_group_mask")
      .Attr<int32_t>("graph_cache_capacity")
      .Attr<int32_t>("schedule_flags")
      .Attr<int32_t>("logical_z")
      .Attr<int32_t>("logical_y")
      .Attr<int32_t>("logical_x")
      .Attr<int32_t>("temporal_steps");
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(beamz_cuda_streamed, StreamedHandler, PhaseBinding(StreamBinding()),
                              {ffi::Traits::kCmdBufferCompatible});

// This handler only validates descriptors and enqueues kernels on XLA's stream.
// Declaring capture compatibility lets XLA include distributed phases in its
// command buffers instead of forcing a host launch boundary at each half-step.
#ifdef BEAMZ_CUDA_CPU_CONTRACT
XLA_FFI_DEFINE_HANDLER_SYMBOL(beamz_cuda_sharded, ShardedHostHandler,
    PhaseBinding(ffi::Ffi::Bind().RemainingArgs().RemainingRets()
        .Attr<int32_t>("abi_version").Attr<int32_t>("cuda_flags")), {ffi::Traits::kCmdBufferCompatible});
#else
XLA_FFI_DEFINE_HANDLER_SYMBOL(beamz_cuda_sharded, ShardedHandler, PhaseBinding(StreamBinding()),
                              {ffi::Traits::kCmdBufferCompatible});
#endif

XLA_FFI_DEFINE_HANDLER_SYMBOL(beamz_cuda_program, ProgramHandler<false>, ProgramBinding());
XLA_FFI_DEFINE_HANDLER_SYMBOL(beamz_cuda_mstep, ProgramHandler<true>, ProgramBinding());

#ifndef BEAMZ_CUDA_CPU_CONTRACT
XLA_FFI_DEFINE_HANDLER_SYMBOL(beamz_cuda_adjoint, AdjointHandler,
                              PhaseBinding(StreamBinding()).Attr<int64_t>("gradient_mask"),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(beamz_cuda_material_adjoint, MaterialAdjointHandler,
    StreamBinding().Attr<int32_t>("nterms").Attr<float>("dt").Attr<float>("resolution")
        .Attr<int32_t>("boundary_code_h").Attr<int32_t>("boundary_code_e")
        .Attr<int32_t>("metric_kind").Attr<int32_t>("e_gradient_mask"),
    {ffi::Traits::kCmdBufferCompatible});
#endif
