#include "ffi_handler.h"

#include <algorithm>
#include <cstdint>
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

ffi::Error DecodeBuffer(const ffi::AnyBuffer& value, BeamzBuffer* output) {
  if (value.element_type() != ffi::DataType::F32 &&
      value.element_type() != ffi::DataType::S32) {
    return ffi::Error::InvalidArgument(
        "BeamZ CUDA accepts f32 and s32 buffers");
  }
  const auto dims = value.dimensions();
  if (dims.size() > 4) {
    return ffi::Error::InvalidArgument(
        "BeamZ CUDA accepts buffers of rank <= 4");
  }
  output->data = value.untyped_data();
  output->rank = static_cast<int32_t>(dims.size());
  output->element_type = value.element_type() == ffi::DataType::F32
                             ? kBeamzF32
                             : kBeamzS32;
  output->dims[0] = output->dims[1] = output->dims[2] = output->dims[3] = 1;
  for (size_t index = 0; index < dims.size(); ++index) {
    output->dims[index] = dims[index];
  }
  if (dims.size() == 3) {
    if (dims[1] > INT32_MAX || dims[2] > INT32_MAX ||
        dims[1] * dims[2] > INT32_MAX)
      return ffi::Error::InvalidArgument(
          "rank-three pitches exceed int32 offsets");
    output->row_stride = static_cast<int32_t>(dims[2]);
    output->plane_stride = static_cast<int32_t>(dims[1] * dims[2]);
  }
  return ffi::Error::Success();
}

ffi::Error DecodeBuffer(ffi::Result<ffi::AnyBuffer>& value, BeamzBuffer* output) {
  return DecodeBuffer(*value, output);
}

template <class Packet, size_t Capacity>
ffi::Error Decode(const Packet& packet, BeamzBuffer (&buffers)[Capacity],
                  size_t count = Capacity, size_t start = 0, size_t offset = 0) {
  if (offset > Capacity || count > Capacity - offset)
    return ffi::Error::InvalidArgument("too many BeamZ CUDA buffers");
  for (size_t index = 0; index < count; ++index) {
    auto decoded = packet.template get<ffi::AnyBuffer>(start + index);
    if (!decoded) return decoded.error();
    if (auto error = DecodeBuffer(*decoded, &buffers[offset + index]); error.failure())
      return error;
  }
  return ffi::Error::Success();
}

ffi::Error DecodePhase(const ffi::RemainingArgs& args, BeamzLaunch& launch, size_t payload) {
  if (auto error = Decode(args, launch.inputs, payload); error.failure()) return error;
  return Decode(args, launch.metrics, 3, payload);
}

using Launcher = int (*)(void*, const BeamzLaunch&);

void InitializeTensor(BeamzTensorLaunch* tensor, const BeamzBuffer* inputs,
                      const BeamzBuffer* scratch) {
  tensor->cross = inputs[0];
  tensor->origin = inputs[1];
  for (int c = 0; c < 3; ++c) {
    tensor->widths[c] = inputs[2 + c];
    tensor->curls[c] = scratch[c];
  }
}

template <Launcher launcher>
ffi::Error PhaseHandler(void* stream, ffi::RemainingArgs args, ffi::RemainingRets rets,
                        int32_t abi_version, int32_t cuda_flags, int32_t phase,
                        int32_t nterms, float dt, float resolution,
                        int32_t boundary_code, int32_t metric_kind) {
  if (abi_version != kAbiVersion) {
    return ffi::Error::InvalidArgument("beamz_cuda ABI version mismatch");
  }
  if (phase < 0 || phase > 1 || (nterms != 0 && nterms != 6) ||
      metric_kind < 0 || metric_kind > 2) {
    return ffi::Error::InvalidArgument(
        "invalid BeamZ CUDA phase or CPML term count");
  }
  const size_t payload_count = 13 + 4 * static_cast<size_t>(nterms);
  const size_t output_count = 3 + static_cast<size_t>(nterms);
  constexpr bool sharded = launcher == BeamzLaunchSharded;
  const bool tensor = !sharded && phase == 1 &&
                      args.size() == payload_count + 3 + kTensorInputCount;
  if (args.size() != payload_count + 3 + (sharded ? 7 : 0) +
                         (tensor ? kTensorInputCount : 0) ||
      rets.size() != output_count + (tensor ? 3 : 0)) {
    return ffi::Error::InvalidArgument("invalid BeamZ CUDA phase buffer count");
  }
  auto launch = BeamzPhase(abi_version, cuda_flags, phase, nterms, metric_kind,
                           dt, resolution, boundary_code);
  if (auto error = DecodePhase(args, launch, payload_count); error.failure()) return error;
  if (auto error = Decode(rets, launch.outputs, output_count); error.failure()) return error;
  BeamzTensorLaunch tensor_launch{};
  const size_t extra = payload_count + 3;
  if constexpr (sharded) {
    auto geometry = args.get<ffi::AnyBuffer>(extra);
    if (!geometry) return geometry.error();
    if (auto error = DecodeBuffer(*geometry, &launch.shard_geometry); error.failure())
      return error;
    if (auto error = Decode(args, launch.shard_halos, 6, extra + 1); error.failure())
      return error;
  } else if (tensor) {
    BeamzBuffer buffers[kTensorInputCount]{}, scratch[3]{};
    if (auto error = Decode(args, buffers, kTensorInputCount, extra); error.failure())
      return error;
    if (auto error = Decode(rets, scratch, 3, output_count); error.failure()) return error;
    InitializeTensor(&tensor_launch, buffers, scratch);
    launch.tensor = &tensor_launch;
  }
  const int error = launcher(stream, launch);
  return error == 0 ? ffi::Error::Success()
                    : ffi::Error::Internal("BeamZ CUDA kernel launch failed: " +
                                           std::to_string(error));
}

constexpr auto StreamedHandler = PhaseHandler<BeamzLaunchStreamed>;
constexpr auto ShardedHandler = PhaseHandler<BeamzLaunchSharded>;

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
  if (abi_version != kAbiVersion || phase < 0 || phase > 1 ||
      (nterms != 0 && nterms != 6) || metric_kind < 0 || metric_kind > 2) {
    return ffi::Error::InvalidArgument("invalid BeamZ CUDA adjoint attributes");
  }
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
  if (auto error = DecodePhase(args, launch.phase, payload); error.failure()) return error;
  if (auto error = Decode(args, launch.phase.outputs, output_count, payload + 3);
      error.failure()) return error;
  if (auto error = Decode(rets, launch.gradients, 12); error.failure()) return error;
  if (auto error = Decode(rets, launch.gradients, payload - 13, 12, 13);
      error.failure()) return error;
  if (auto error = Decode(rets, launch.metric_gradients, 3, payload - 1);
      error.failure()) return error;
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
      source.row_stride = static_cast<int32_t>(source.dims[2]);
      source.plane_stride = static_cast<int32_t>(source.dims[1] * source.dims[2]);
    }
  }
  for (int term = 0; term < nterms; ++term)
    restore_shape(&launch.phase.inputs[13 + 3 * nterms + term],
                  launch.phase.outputs[3 + term]);
  const int error = BeamzLaunchAdjoint(stream, launch);
  return error == 0 ? ffi::Error::Success() :
      ffi::Error::Internal("BeamZ CUDA adjoint launch failed: " + std::to_string(error));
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
  const bool saved_decay = e_gradient_mask == 31;
  const bool saved_curl = e_gradient_mask == 15 || saved_decay;
  const int old_e = 33 + 9 * nterms;
  const int base_args = old_e + (saved_decay ? 6 : 0);
  const int base_rets = 12 + 2 * nterms + (saved_decay ? 3 : 0);
  const bool observe = args.size() == base_args + observation_inputs;
  if (saved_curl)
    e_gradient_mask = 7;
  if (abi_version != kAbiVersion || metric_kind < 0 || metric_kind > 2 ||
      e_gradient_mask < 0 ||
      e_gradient_mask > 7 || (!observe && args.size() != base_args) ||
      rets.size() != base_rets + (observe ? 3 : 0))
    return ffi::Error::InvalidArgument("invalid material-adjoint attributes/counts");
  BeamzBuffer in[93 + observation_inputs]{}, out[30]{};
  if (auto error = Decode(args, in, args.size()); error.failure()) return error;
  if (auto error = Decode(rets, out, rets.size()); error.failure()) return error;
  BeamzBuffer empty{}; empty.rank = 1;
  BeamzAdjointLaunch h{}, e{};
  h.phase = BeamzPhase(abi_version, cuda_flags, 0, nterms, metric_kind,
                            dt, resolution, boundary_code_h);
  e.phase = BeamzPhase(abi_version, cuda_flags, 1, nterms, metric_kind,
                            dt, resolution, boundary_code_e);
  for (int i = 0; i < 37; ++i) h.gradients[i] = e.gradients[i] = empty;
  for (int i = 0; i < 3; ++i) h.metric_gradients[i] = e.metric_gradients[i] = empty;
  const int metadata_h = 12, metadata_e = 13 + 3 * nterms;
  const int metrics = 14 + 6 * nterms;
  const int known_h = metrics + 6, old_psi_e = known_h + 3;
  const int cot_fields = old_psi_e + nterms;
  const int cot_psi_h = cot_fields + 6, cot_psi_e = cot_psi_h + nterms;
  const int accumulated = cot_psi_e + nterms;
  const int material_out = 6 + 2 * nterms, workspace = material_out + 3;
  const auto logical_psi = [](const BeamzBuffer& banked) {
    BeamzBuffer value = banked;
    value.rank = 3;
    for (int axis = 0; axis < 3; ++axis) value.dims[axis] = banked.dims[axis + 1];
    value.dims[3] = 0;
    value.row_stride = static_cast<int32_t>(value.dims[2]);
    value.plane_stride = static_cast<int32_t>(value.dims[1] * value.dims[2]);
    return value;
  };
  const auto& iteration = in[accumulated + 3];
  const bool chunk = iteration.rank == 1;
  if ((!chunk && iteration.rank != 0) ||
      ((observe || saved_curl) && !chunk) ||
      iteration.element_type != kBeamzS32 || !iteration.data ||
      (chunk && (iteration.dims[0] < 1 || iteration.dims[0] > INT32_MAX)))
    return ffi::Error::InvalidArgument("reverse iteration must be an int32 scalar or vector");
  h.phase.inputs[12] = in[metadata_h]; e.phase.inputs[12] = in[metadata_e];
  for (int c = 0; c < 3; ++c) {
    if (chunk && (in[cot_fields + c].data != out[c].data ||
                  in[cot_fields + c + 3].data != out[c + 3].data))
      return ffi::Error::InvalidArgument("chunk field cotangents must alias inputs");
    h.phase.inputs[c] = in[cot_fields + 3 + c];
    h.phase.inputs[3 + c] = in[cot_fields + c];
    e.phase.inputs[c] = in[cot_fields + c];
    e.phase.inputs[3 + c] =
        (e_gradient_mask && !saved_curl ? in[known_h + c]
                                        : in[cot_fields + 3 + c]);
    for (int k = 0; k < 2; ++k) {
      h.phase.inputs[6 + 3 * k + c] = in[3 * k + c];
      e.phase.inputs[6 + 3 * k + c] = in[6 + 3 * k + c];
    }
    h.phase.metrics[c] = in[metrics + c]; e.phase.metrics[c] = in[metrics + 3 + c];
    e.phase.outputs[c] = in[cot_fields + c]; h.phase.outputs[c] = out[workspace + c];
    e.gradients[3 + c] = out[workspace + c];
    h.gradients[c] = out[3 + c]; h.gradients[3 + c] = out[c];
    e.gradients[9 + c] = out[material_out + c];
    e.source_cotangents[c] = in[cot_fields + 3 + c];
    h.source_cotangents[c] = in[cot_fields + c];
    h.source_decays[c] = in[6 + c];
    if (e_gradient_mask & (1 << c)) {
      // Accumulator aliases are mandatory: every full-grid cell has one
      // writer and broadcast gradients atomically add to the existing sum.
      if (in[accumulated + c].data != out[material_out + c].data)
        return ffi::Error::InvalidArgument("material accumulator must alias input");
    }
  }
  for (int t = 0; t < nterms; ++t) {
    for (int k = 0; k < 3; ++k) {
      h.phase.inputs[13 + 3 * t + k] = in[metadata_h + 1 + 3 * t + k];
      e.phase.inputs[13 + 3 * t + k] = in[metadata_e + 1 + 3 * t + k];
    }
    for (int kind = 0; kind < 2; ++kind) {
      const auto& input = in[(kind == 0 ? cot_psi_h : cot_psi_e) + t];
      const auto& output = out[6 + kind * nterms + t];
      if (input.rank != 4 || input.dims[0] != 2 || output.rank != 4 ||
          output.dims[0] != 2 || input.data != output.data)
        return ffi::Error::InvalidArgument("CPML cotangent banks must alias two-bank inputs");
    }
    const auto hp = logical_psi(in[cot_psi_h + t]);
    const auto ep = logical_psi(in[cot_psi_e + t]);
    h.phase.inputs[13 + 3 * nterms + t] = hp;
    e.phase.inputs[13 + 3 * nterms + t] =
        e_gradient_mask && !saved_curl ? in[old_psi_e + t] : ep;
    h.phase.outputs[3 + t] = hp; e.phase.outputs[3 + t] = ep;
    h.gradients[13 + 3 * nterms + t] = logical_psi(out[6 + t]);
    e.gradients[13 + 3 * nterms + t] = logical_psi(out[6 + nterms + t]);
    const int64_t h_stride = hp.dims[0] * hp.dims[1] * hp.dims[2];
    const int64_t e_stride = ep.dims[0] * ep.dims[1] * ep.dims[2];
    if (h_stride > INT32_MAX || e_stride > INT32_MAX)
      return ffi::Error::InvalidArgument("CPML bank stride exceeds int32");
    h.psi_bank_stride[t] = static_cast<int32_t>(h_stride);
    e.psi_bank_stride[t] = static_cast<int32_t>(e_stride);
  }
  const uint64_t psi_mask = nterms ? uint64_t{63} << 31 : 0;
  h.gradient_mask = uint64_t{63} | psi_mask;
  e.gradient_mask = uint64_t{56} | psi_mask | (static_cast<uint64_t>(e_gradient_mask) << 9);
  h.accumulate_sources = e.accumulate_sources = true;
  e.accumulate_material = true;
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
  const int decay_out = workspace + 3;
  if (saved_decay) {
    for (int c = 0; c < 3; ++c) {
      const auto &target = in[cot_fields + c];
      const auto &decay = e.phase.inputs[6 + c];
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
  if (chunk && e_gradient_mask) {
    for (int c = 0; c < 3; ++c)
      if (!valid_tape(in[known_h + c],
                      in[cot_fields + c + (saved_curl ? 0 : 3)]))
        return ffi::Error::InvalidArgument("invalid material adjoint tape");
    for (int term = 0; !saved_curl && term < nterms; ++term)
      if (!valid_tape(in[old_psi_e + term], logical_psi(in[cot_psi_e + term])))
        return ffi::Error::InvalidArgument("invalid electric CPML adjoint tape");
  }
  const auto frame = [&](const BeamzBuffer& tape, int index) {
    BeamzBuffer value = logical_psi(tape);
    const size_t elements = static_cast<size_t>(value.dims[0]) * value.plane_stride;
    if (elements) value.data = static_cast<float*>(tape.data) + elements * index;
    return value;
  };
  // E writes a separate intermediate H cotangent bank. H then consumes it,
  // updates aliased E cotangents, and writes H's diagonal into the old H bank.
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
    h.reverse_iteration = e.reverse_iteration = iteration;
    if (chunk) {
      h.reverse_iteration.rank = e.reverse_iteration.rank = 0;
      h.reverse_iteration.data = e.reverse_iteration.data =
          static_cast<int32_t*>(iteration.data) + reverse;
      if (e_gradient_mask && !saved_curl) {
        for (int c = 0; c < 3; ++c)
          e.phase.inputs[3 + c] = frame(in[known_h + c], index);
        for (int term = 0; term < nterms; ++term)
          e.phase.inputs[13 + 3 * nterms + term] = frame(in[old_psi_e + term], index);
      }
    }
    if (observe && !batched_phases)
      error = BeamzEnqueueDftPhases(cuda_stream, dt, monitors, index, 1);
    if (observe && error == 0)
      error = BeamzEnqueueDftTranspose(cuda_stream, in + cot_fields, dt,
                                       monitors, batched_phases ? index : 0);
    if (error == 0 && saved_curl) {
      BeamzBuffer curls[3];
      for (int c = 0; c < 3; ++c)
        curls[c] = frame(in[known_h + c], index);
      BeamzBuffer old_fields[3];
      if (saved_decay)
        for (int c = 0; c < 3; ++c)
          old_fields[c] = frame(in[old_e + c], index);
      error = BeamzLaunchAdjointFromCurl(
          stream, e, curls, saved_decay ? old_fields : nullptr,
          saved_decay ? out + decay_out : nullptr);
    } else if (error == 0) {
      error = BeamzLaunchAdjoint(stream, e);
    }
    if (error == 0) error = BeamzLaunchAdjoint(stream, h);
  }
  return error == 0 ? ffi::Error::Success() :
      ffi::Error::Internal("material adjoint launch failed: " + std::to_string(error));
}

#endif

// Input/output aliasing has already been established by XLA. Only the six
// field components in each bank have padded storage; coefficients and
// compressed CPML recurrences retain their logical indexing and allocations.
ffi::Error ConfigurePaddedFields(BeamzBuffer* outputs, int nz, int ny, int nx,
                                 int count = 2 * kFieldCount) {
  if (nz == 0 && ny == 0 && nx == 0) return ffi::Error::Success();
  if (nz <= 0 || ny <= 0 || nx <= 0 || nz >= INT32_MAX || ny >= INT32_MAX ||
      nx >= INT32_MAX)
    return ffi::Error::InvalidArgument("invalid logical field extents");
  for (int i = 0; i < count; ++i) {
    auto& field = outputs[i];
    const int c = i % kFieldCount;
    const bool electric = c >= 3;
    const int axis = c % 3;
    const int64_t z = nz + (electric ? axis != 2 : axis == 2);
    const int64_t y = ny + (electric ? axis != 1 : axis == 1);
    const int64_t x = nx + (electric ? axis != 0 : axis == 0);
    if (field.rank != 3 || field.element_type != kBeamzF32 ||
        field.dims[0] != z || field.dims[1] < y || field.dims[2] < x ||
        field.dims[1] > INT32_MAX || field.dims[2] > INT32_MAX ||
        field.dims[1] * field.dims[2] > INT32_MAX / z)
      return ffi::Error::InvalidArgument("invalid padded field allocation");
    field.row_stride = static_cast<int32_t>(field.dims[2]);
    field.plane_stride = static_cast<int32_t>(field.dims[1] * field.dims[2]);
    field.dims[0] = z;
    field.dims[1] = y;
    field.dims[2] = x;
  }
  return ffi::Error::Success();
}

ffi::Error LaunchStatus(int error) {
  return error == 0 ? ffi::Error::Success()
                    : ffi::Error::Internal("BeamZ CUDA program launch failed: " +
                                           std::to_string(error));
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
  for (int component = 0; component < kFieldCount; ++component)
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
  BeamzMstepLaunch launch{};
  launch.program = program;
  std::copy_n(workspace, kFieldCount, launch.final_fields);
  std::copy_n(workspace + kFieldCount, kFieldCount, launch.scratch_fields);
  launch.bounds = plan[0];
  launch.core_masks = plan[1];
  launch.slots = plan[2];
  launch.first_cells = plan[3];
  launch.edge_cells = plan[4];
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
  BeamzProgramAttributes attributes;
  attributes.abi_version = abi_version;
  attributes.cuda_flags = cuda_flags;
  attributes.nsteps = nsteps;
  attributes.dt = dt;
  attributes.resolution = resolution;
  attributes.boundary_code = boundary_code;
  attributes.metric_kind = metric_kind;
  attributes.cpml_enabled = cpml_enabled != 0;
  attributes.monitor_count = monitor_count;
  attributes.coincident_source_group_mask = coincident_mask;
  attributes.disjoint_source_group_mask = disjoint_mask;
  attributes.graph_cache_capacity = graph_cache_capacity;
  attributes.schedule_flags = schedule_flags;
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
    switch (layout) {
      case kProgramLayoutYeeInPlace:
      case kProgramLayoutYeeTemporal:
      case kProgramLayoutCpmlInPlace:
        if (cpml_enabled != (layout == kProgramLayoutCpmlInPlace))
          return ffi::Error::InvalidArgument("inconsistent Yee and CPML layout");
        attributes.sources = false;
        attributes.monitor_packet = false;
        break;
      case kProgramLayoutSourceInPlace:
      case kProgramLayoutSourceTemporalCpml:
        attributes.monitor_packet = false;
        break;
      case kProgramLayoutMonitorInPlace:
      case kProgramLayoutMonitorTemporalCpml:
        break;
      default:
        return ffi::Error::InvalidArgument("unknown BeamZ CUDA program buffer layout");
    }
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
  const bool decay = source_only && rets.size() == state_count + 6;
  const bool curl = source_only && (decay || rets.size() == state_count + 3);
  const size_t expected_inputs = input_count + publication +
      (Mstep ? kMstepPlanBufferCount : tensor ? kTensorInputCount : 0);
  const size_t expected_outputs = state_count + publication +
      (attributes.monitor_packet ? 6 : 0) + (tensor || curl ? 3 : 0) + (decay ? 3 : 0);
  if (args.size() != expected_inputs || rets.size() != expected_outputs)
    return ffi::Error::InvalidArgument("invalid BeamZ CUDA program buffer count");

  constexpr size_t workspace = kCpmlGraphOutputCount + kFieldCount;
  BeamzBuffer inputs[kCpmlGraphInputCount + workspace + kSourceGroupCount *
                      kSourceGroupBufferCount + kMonitorInputCount + 1]{};
  BeamzBuffer outputs[kCpmlGraphOutputCount + workspace + 6 + 1]{};
  if (auto error = Decode(args, inputs, expected_inputs); error.failure()) return error;
  if (auto error = Decode(rets, outputs, expected_outputs); error.failure()) return error;
  if (padded) {
    if (auto error = ConfigurePaddedFields(outputs, logical_z, logical_y, logical_x);
        error.failure()) return error;
    if (attributes.field_banks == 3) {
      if (auto error = ConfigurePaddedFields(outputs + state_count - kFieldCount,
                                             logical_z, logical_y, logical_x, kFieldCount);
          error.failure()) return error;
    }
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
    InitializeTensor(&tensor_launch, inputs + input_count, outputs + state_count + 6);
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

auto PhaseBinding() {
  return ffi::Ffi::Bind().Ctx<ffi::PlatformStream<void*>>()
      .RemainingArgs()
      .RemainingRets()
      .Attr<int32_t>("abi_version")
      .Attr<int32_t>("cuda_flags")
      .Attr<int32_t>("phase")
      .Attr<int32_t>("nterms")
      .Attr<float>("dt")
      .Attr<float>("resolution")
      .Attr<int32_t>("boundary_code")
      .Attr<int32_t>("metric_kind");
}

auto ProgramBinding() {
  return ffi::Ffi::Bind().Ctx<ffi::PlatformStream<void*>>()
      .RemainingArgs()
      .RemainingRets()
      .Attr<int32_t>("abi_version")
      .Attr<int32_t>("cuda_flags")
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

XLA_FFI_DEFINE_HANDLER_SYMBOL(beamz_cuda_streamed, StreamedHandler, PhaseBinding(),
                              {ffi::Traits::kCmdBufferCompatible});

// This handler only validates descriptors and enqueues kernels on XLA's stream.
// Declaring capture compatibility lets XLA include distributed phases in its
// command buffers instead of forcing a host launch boundary at each half-step.
#ifdef BEAMZ_CUDA_CPU_CONTRACT
XLA_FFI_DEFINE_HANDLER_SYMBOL(beamz_cuda_sharded, ShardedHostHandler,
                              ffi::Ffi::Bind()
#else
XLA_FFI_DEFINE_HANDLER_SYMBOL(beamz_cuda_sharded, ShardedHandler,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<void*>>()
#endif
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attr<int32_t>("abi_version")
                                  .Attr<int32_t>("cuda_flags")
                                  .Attr<int32_t>("phase")
                                  .Attr<int32_t>("nterms")
                                  .Attr<float>("dt")
                                  .Attr<float>("resolution")
                                  .Attr<int32_t>("boundary_code")
                                  .Attr<int32_t>("metric_kind"),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(beamz_cuda_program, ProgramHandler<false>, ProgramBinding());
XLA_FFI_DEFINE_HANDLER_SYMBOL(beamz_cuda_mstep, ProgramHandler<true>, ProgramBinding());

#ifndef BEAMZ_CUDA_CPU_CONTRACT
XLA_FFI_DEFINE_HANDLER_SYMBOL(beamz_cuda_adjoint, AdjointHandler,
                              PhaseBinding().Attr<int64_t>("gradient_mask"),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(beamz_cuda_material_adjoint, MaterialAdjointHandler,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<void*>>().RemainingArgs().RemainingRets()
        .Attr<int32_t>("abi_version").Attr<int32_t>("cuda_flags")
        .Attr<int32_t>("nterms").Attr<float>("dt").Attr<float>("resolution")
        .Attr<int32_t>("boundary_code_h").Attr<int32_t>("boundary_code_e")
        .Attr<int32_t>("metric_kind").Attr<int32_t>("e_gradient_mask"),
    {ffi::Traits::kCmdBufferCompatible});
#endif
