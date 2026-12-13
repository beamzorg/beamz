#ifndef BEAMZ_CUDA_SHARDED_UNIFORM_H_
#define BEAMZ_CUDA_SHARDED_UNIFORM_H_

#include "update/sharded_cell.h"

#ifdef __CUDACC__
#define BEAMZ_UNIFORM __host__ __device__ __forceinline__
#else
#define BEAMZ_UNIFORM inline
#endif
namespace beamz::cuda::sharded {

BEAMZ_UNIFORM UniformCoefficient CoefficientView(const BeamzBuffer& b) {
  const bool spatial = b.rank == 3;
  return {b.data,
          b.element_type,
          {spatial && b.dims[0] > 1 ? int(b.dims[1] * b.dims[2]) : 0,
           spatial && b.dims[1] > 1 ? int(b.dims[2]) : 0, int(spatial && b.dims[2] > 1)}};
}

BEAMZ_UNIFORM UniformField FieldView(const BeamzBuffer& field, bool uniform = true) {
  const int nx = int(field.dims[2]), ny = int(field.dims[1]);
  const bool pitched = uniform || BeamzSplitRows(field);
  return {static_cast<float*>(field.data), {int(field.dims[0]), ny, nx},
          {pitched && field.plane_stride ? field.plane_stride : nx * ny,
           pitched && field.row_stride ? field.row_stride : nx, 1}};
}

BEAMZ_UNIFORM UniformFace FaceView(const BeamzBuffer& face, bool uniform) {
  return {FieldView(face, uniform), face.rank == 4 ? int(face.dims[3]) : 0};
}

BEAMZ_UNIFORM int FieldOffset(const BeamzBuffer& field, const int point[3]) {
  return RowAddress(FieldView(field, false), point);
}

BEAMZ_UNIFORM float HaloValue(const BeamzBuffer& face, const int point[3], int axis) {
  return HaloValue(FaceView(face, false), point, axis);
}

BEAMZ_UNIFORM int Smaller(int a, int b) { return a < b ? a : b; }
BEAMZ_UNIFORM int Larger(int a, int b) { return a > b ? a : b; }

template <bool Simple, bool Uniform>
BEAMZ_UNIFORM ShardPhase<Simple, Uniform> PrepareShard(const BeamzLaunch& l, const int* g) {
  ShardPhase<Simple, Uniform> p{};
  p.axis = g[0];
  p.origin = g[1];
  p.return_curl = bool(g[2]);
  p.metallic = l.metallic_edges;
  p.thickness = l.uniform_cpml_thickness;
  p.inverse_spacing = l.inv_resolution;
  for (int c = 0; c < 3; ++c) {
    p.output[c] = FieldView(l.outputs[c], Uniform);
    p.previous[c] = static_cast<const float*>(l.inputs[c].data);
    p.source[c] = FieldView(l.inputs[3 + c], Uniform);
    for (int side = 0; side < 2; ++side)
      p.halo[c][side] = FaceView(l.shard_halos[2 * c + side], Uniform);
    if constexpr (Simple) {
      p.decay[c] = l.inputs[6 + c].data;
      p.scale[c] = l.inputs[9 + c].data;
    } else {
      p.decay[c] = CoefficientView(l.inputs[6 + c]);
      p.scale[c] = CoefficientView(l.inputs[9 + c]);
    }
    for (int d = 0; d < 3; ++d) {
      p.target_extent[c][d] = g[3 + 3 * c + d];
      p.source_extent[c][d] = g[12 + 3 * c + d];
    }
  }
  for (int term = 0; term < l.nterms; ++term) {
    auto& slab = p.psi[term];
    slab.memory = yee::CpmlView(l, term);
    slab.origin = l.shard_geometry.dims[0] == 9 ? g[21 + term] : 0;
    const auto output = FieldView(l.outputs[3 + term], Uniform);
    for (int axis = 0; axis < 3; ++axis)
      slab.stride[axis] = !Uniform && output.extent[axis] == 1 ? 0 : output.stride[axis];
  }
  return p;
}

BEAMZ_UNIFORM ShardPhase<false, false> PrepareGeneral(const BeamzLaunch& launch) {
  auto view = PrepareShard<false, false>(launch, static_cast<const int32_t*>(launch.shard_geometry.data));
  auto& domain = view.domain;
  if (launch.nterms) domain.metadata = static_cast<const int32_t*>(launch.inputs[12].data);
  domain.kind = launch.metric_kind;
  for (int axis = 0; axis < 3; ++axis) {
    const auto& metric = launch.metrics[axis];
    domain.scale[axis] = static_cast<const float*>(metric.data);
    domain.size[axis] = metric.rank == 0 ? 1 : int(metric.dims[0]);
  }
  return view;
}

template <bool Simple>
BEAMZ_UNIFORM UniformPhase<Simple> PrepareUniform(const BeamzLaunch& l, const int* g) {
  auto p = PrepareShard<Simple, true>(l, g);
  for (int pass = 0; pass < 2; ++pass) {
    auto& bounds = pass ? p.domain.bulk : p.domain.inner;
    const int margin = pass ? p.thickness : 0;
    for (int d = 0; d < 3; ++d) {
      const bool partitioned = d == p.axis;
      const int origin = partitioned ? p.origin : 0;
      bounds.begin[d] = Larger(int(partitioned), margin + 1 - origin);
      bounds.end[d] = p.output[0].extent[d] - int(partitioned);
      for (int c = 0; c < 3; ++c) {
        bounds.end[d] = Smaller(bounds.end[d], p.output[c].extent[d]);
        bounds.end[d] = Smaller(bounds.end[d], p.target_extent[c][d] - margin - origin - 1);
        if (d == 2) {
          for (int which = 0; which != 2; ++which) {
            const auto& field = which ? p.output[c] : p.source[c];
            if (field.stride[1] < field.extent[2])
              bounds.end[d] = Smaller(bounds.end[d], field.stride[1] - 1);
          }
        }
      }
    }
  }
  return p;
}

inline bool UniformSupported(const BeamzLaunch& l) {
  if (l.metric_kind != 0 || l.nterms != 6 || l.uniform_cpml_thickness <= 0) return false;
  for (int t = 0; t < 6; ++t)
    if (l.inputs[31 + t].element_type != kBeamzF32) return false;
  return true;
}
}  // namespace beamz::cuda::sharded
#undef BEAMZ_UNIFORM
#endif
