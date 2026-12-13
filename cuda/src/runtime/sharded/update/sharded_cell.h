#ifndef BEAMZ_CUDA_SHARDED_CELL_H_
#define BEAMZ_CUDA_SHARDED_CELL_H_

#include <type_traits>

#include "yee_primitives.cuh"

#ifdef __CUDACC__
#define BEAMZ_CELL __host__ __device__ __forceinline__
#else
#define BEAMZ_CELL inline
#endif

// This arithmetic is shared by the CUDA launch and the CPU FFI contract tests.
// Fields and transverse CPML slabs are local; one-cell source faces are passed
// separately from the contiguous owned fields. CPML slabs normal to that axis are small
// replicated packed arrays, with each rank owning disjoint recurrence entries.
namespace beamz::cuda::sharded {

struct UniformField {
  float* data;
  int extent[3], stride[3];
};
struct UniformPsi {
  yee::CpmlMemory memory;
  int stride[3], origin;
};
struct UniformFace {
  UniformField field;
  int plane;
};
struct UniformBounds {
  int begin[3], end[3];
};
struct UniformTiles {
  UniformBounds bulk, inner;
};
struct ShardMetrics {
  const int32_t* metadata;
  const float* scale[3];
  int size[3], kind;
};
struct UniformCoefficient {
  const void* data;
  int element_type, stride[3];

  BEAMZ_CELL float At(const int point[3]) const {
    const int index = point[0] * stride[0] + point[1] * stride[1] + point[2] * stride[2];
    return static_cast<const float*>(data)[index];
  }
};

template <bool Simple, bool Uniform>
struct ShardPhase {
  using Coefficient = std::conditional_t<Simple, const void*, UniformCoefficient>;
  UniformField output[3], source[3];
  const float* previous[3];
  UniformFace halo[3][2];
  UniformPsi psi[6];
  Coefficient decay[3], scale[3];
  int target_extent[3][3], source_extent[3][3];
  std::conditional_t<Uniform, UniformTiles, ShardMetrics> domain;
  int axis, origin, metallic, thickness;
  bool return_curl;
  float inverse_spacing;
};

template <bool Simple>
using UniformPhase = ShardPhase<Simple, true>;

BEAMZ_CELL int RowAddress(const UniformField& field, const int point[3]) {
  const int pitch = field.stride[1];
  if (pitch < field.extent[2] && point[2] >= pitch)
    return BeamzRowTailOffset(point[0] * field.extent[1] + point[1], field.extent[0] * field.extent[1],
                              field.extent[2], pitch, point[2]);
  return point[0] * field.stride[0] + point[1] * pitch + point[2];
}

BEAMZ_CELL float HaloValue(const UniformFace& face, const int point[3], int axis) {
  // A direct peer descriptor retains its complete field and names the remote
  // plane in dims[3]. Staged descriptors contain one contiguous plane.
  const int local[3] = {axis == 0 ? face.plane : point[0], axis == 1 ? face.plane : point[1],
                        axis == 2 ? face.plane : point[2]};
  return face.field.data[RowAddress(face.field, local)];
}

template <int Phase, int Rank, bool Edge, bool Simple, bool Uniform>
struct ShardPoint {
  const ShardPhase<Simple, Uniform>& view;
  const int* point;

  BEAMZ_CELL int Global(int axis) const {
    return point[axis] + (axis == (Rank < 0 ? view.axis : Rank) ? view.origin : 0);
  }

  BEAMZ_CELL float operator()(int component, int dz, int dy, int dx) const {
    const auto& field = view.source[component];
    const int local[3] = {point[0] + dz, point[1] + dy, point[2] + dx};
    if constexpr (!Edge)
      return field.data[local[0] * field.stride[0] + local[1] * field.stride[1] + local[2]];
    const int rank = Rank < 0 ? view.axis : Rank;
    if constexpr (!Uniform) {
      for (int axis = 0; axis < 3; ++axis) {
        const int coordinate = local[axis] + (axis == rank ? view.origin : 0);
        if (coordinate < 0 || coordinate >= view.source_extent[component][axis]) return 0.f;
        if (axis != rank && (local[axis] < 0 || local[axis] >= field.extent[axis])) return 0.f;
      }
    }
    if (local[rank] < 0 || local[rank] >= field.extent[rank]) {
      if (!Uniform && local[rank] != -1 && local[rank] != field.extent[rank]) return 0.f;
      return HaloValue(view.halo[component][local[rank] >= 0], local, rank);
    }
    return field.data[RowAddress(field, local)];
  }

  template <int Term>
  BEAMZ_CELL float Difference() const {
    constexpr auto term = yee::TermAt(Term);
    constexpr int axis = term.derivative_axis;
    const int coordinate = Global(axis);
    const int size = view.source_extent[term.source_component][axis];
    float scale = view.inverse_spacing;
    if constexpr (!Uniform) {
      if (coordinate > size) return 0.f;
      if (view.domain.kind) {
        const int index = view.domain.kind == 1 ? 0 : coordinate;
        if (index >= view.domain.size[axis]) return 0.f;
        scale = view.domain.scale[axis][index];
      }
    }
    return yee::Difference<Phase, Edge>(term, *this, scale, coordinate, size, view.metallic);
  }

  template <int Term>
  BEAMZ_CELL float Correct(float derivative) const {
    int axis = yee::CpmlAxis(Term), low = view.thickness, high = low;
    float sign = yee::CpmlSign(Term);
    if constexpr (!Uniform) {
      const auto* descriptor = view.domain.metadata + 5 * Term;
      axis = descriptor[1];
      low = descriptor[2];
      high = descriptor[3];
      sign = float(descriptor[4]);
    }
    const int packed = yee::CpmlIndex(Global(axis), view.target_extent[Term / 2][axis], low, high);
    if (packed < 0) return sign * derivative;
    const auto& slab = view.psi[Term];
    const int offset = point[0] * slab.stride[0] + point[1] * slab.stride[1] +
                       (Uniform ? point[2] : point[2] * slab.stride[2]) +
                       (packed - slab.origin - point[axis]) * slab.stride[axis];
    return slab.memory.template Correct<(Simple && Rank >= 0)>(packed, offset, sign, derivative);
  }
};

template <int Phase, int Component, int Rank, bool Edge, bool Shell, bool Simple, bool Uniform>
BEAMZ_CELL void UpdateUniformPoint(const ShardPhase<Simple, Uniform>& view, const int point[3]) {
  const ShardPoint<Phase, Rank, Edge, Simple, Uniform> cell{view, point};
  const auto& output = view.output[Component];
  const auto* extent = view.target_extent[Component];
  if constexpr (Edge) {
    for (int axis = 0; axis < 3; ++axis)
      if (point[axis] >= output.extent[axis]) return;
  }
  const int address = Edge ? RowAddress(output, point)
                           : point[0] * output.stride[0] + point[1] * output.stride[1] + point[2];
  if constexpr (Edge) {
    for (int axis = 0; axis < 3; ++axis)
      if ((!Uniform && cell.Global(axis) < 0) || cell.Global(axis) >= extent[axis]) {
        output.data[address] = 0.f;
        return;
      }
  }
  const float first = cell.template Difference<2 * Component>();
  const float second = cell.template Difference<2 * Component + 1>();
  bool absorb = Shell;
  if constexpr (!Uniform) absorb = view.domain.metadata != nullptr;
  const float curl = absorb ? cell.template Correct<2 * Component>(first) +
                              cell.template Correct<2 * Component + 1>(second)
                            : first - second;
  if constexpr (!Simple || Rank < 0) {
    // Coupled tensor constitutive updates run in JAX after global assembly.
    // Preserve curls at constrained sites until that coupling is complete.
    if (view.return_curl) {
      output.data[address] = curl;
      return;
    }
  }
  const int logical = (point[0] * output.extent[1] + point[1]) * output.extent[2] + point[2];
  const auto& table = view.decay[Component];
  const auto& source = view.scale[Component];
  float decay, scale;
  if constexpr (Simple) {
    const auto* values = static_cast<const float*>(table);
    decay = Phase == 0 ? *values : 1.f;
    scale = Phase == 0 ? *static_cast<const float*>(source) : yee::BlockMaterialSource(values, source, logical);
  } else {
    const bool packed = source.element_type == kBeamzS32;
    decay = packed ? 1.f : table.At(point);
    scale = packed ? yee::BlockMaterialSource(static_cast<const float*>(table.data), source.data, logical)
                   : source.At(point);
  }
  const float* previous = Simple && Rank >= 0 ? output.data : view.previous[Component];
  const float next = yee::AdvanceYeeField(Phase, previous[address], decay, scale, curl);
  const bool wall = Edge && yee::PecConstrained(extent, Phase, Component, view.metallic,
                                               cell.Global(0), cell.Global(1), cell.Global(2));
  output.data[address] = wall ? 0.f : next;
}

inline bool ValidBuffer(const BeamzBuffer& a) {
  const int64_t count = BeamzCheckedElements(a);
  return a.rank <= 3 && count >= 0 && (count == 0 || a.data != nullptr);
}

inline bool Validate(const BeamzLaunch& l) {
  if (l.phase < 0 || l.phase > 1 || (l.nterms != 0 && l.nterms != 6) ||
      l.metric_kind < 0 || l.metric_kind > 2) return false;
  const auto& g = l.shard_geometry;
  if (!ValidBuffer(g) || g.rank != 2 || (g.dims[0] != 7 && g.dims[0] != 9) || g.dims[1] != 3 ||
      g.element_type != kBeamzS32) return false;
  for (int i = 0; i < 13 + 4 * l.nterms; ++i)
    if (!ValidBuffer(l.inputs[i])) return false;
  for (int i = 0; i < 3 + l.nterms; ++i) {
    const auto& a = l.outputs[i];
    const auto& input = l.inputs[i < 3 ? i : 13 + 3 * l.nterms + i - 3];
    if (!ValidBuffer(a) || a.rank != 3 || input.rank != 3 ||
        a.element_type != input.element_type) return false;
    if (a.element_type != kBeamzF32) return false;
    for (int d = 0; d < 3; ++d) if (a.dims[d] != input.dims[d]) return false;
  }
  for (int i = 0; i < 6; ++i)
    if (l.inputs[i].rank != 3 || l.inputs[i].element_type != kBeamzF32) return false;
  for (int c = 0; c < 3; ++c) {
    for (int side = 0; side < 2; ++side) {
      const auto& face = l.shard_halos[2*c + side];
      if (!ValidBuffer(face) || face.rank != 3 || face.element_type != kBeamzF32)
        return false;
      bool compatible = false;
      for (int axis = 0; axis < 3; ++axis) {
        bool match = face.dims[axis] == 1;
        for (int d = 0; d < 3; ++d)
          if (d != axis) match &= face.dims[d] == l.inputs[3+c].dims[d];
        compatible |= match;
      }
      if (!compatible) return false;
      for (int d = 0; d < 3; ++d)
        if (face.dims[d] != l.shard_halos[2*c].dims[d]) return false;
    }
  }
  for (int c = 0; c < 3; ++c) {
    const auto& decay = l.inputs[6 + c];
    const auto& source = l.inputs[9 + c];
    if (source.element_type == kBeamzS32) {
      const auto& field = l.outputs[c];
      const int64_t cells = field.dims[0] * field.dims[1] * field.dims[2];
      if (g.dims[0] != 9 || l.phase != 1 || decay.element_type != kBeamzF32 ||
          decay.rank != 1 || decay.dims[0] < 1 || source.rank != 2 ||
          source.dims[0] * source.dims[1] < (cells + 31) / 32) return false;
    } else if (decay.element_type != kBeamzF32 || source.element_type != kBeamzF32 ||
               (decay.rank != 0 && decay.rank != 3) ||
               (source.rank != 0 && source.rank != 3)) return false;
  }
  if (l.nterms) {
    const auto& m = l.inputs[12];
    if (m.rank != 2 || m.element_type != kBeamzS32 || m.dims[0] != 6 || m.dims[1] != 5) return false;
    for (int i = 13; i < 31; ++i)
      if (l.inputs[i].rank != 3 || l.inputs[i].element_type != kBeamzF32) return false;
  }
  for (const auto& m : l.metrics)
    if (!ValidBuffer(m) || m.element_type != kBeamzF32 ||
        (l.metric_kind == 1 && m.rank != 0) ||
        (l.metric_kind == 2 && (m.rank != 1 || m.dims[0] < 1))) return false;
  return true;
}

}  // namespace beamz::cuda::sharded
#undef BEAMZ_CELL
#endif
