#ifndef BEAMZ_CUDA_YEE_PRIMITIVES_CUH_
#define BEAMZ_CUDA_YEE_PRIMITIVES_CUH_

#include <cstdint>

#include "launch.h"

#ifdef __CUDACC__
#define BEAMZ_YEE __host__ __device__ __forceinline__
#else
#define BEAMZ_YEE inline
#endif

// Shared numerical conventions for every CUDA Yee implementation.  Launchers
// may choose different staging and tiling, but they must agree on these fixed
// curl, CPML, and material-update definitions.
namespace beamz::cuda::yee {

#if defined(__CUDACC__) || defined(__device__)
#include "curl_terms.inc"
#else
#define __host__
#define __device__
#include "curl_terms.inc"
#undef __device__
#undef __host__
#endif

BEAMZ_YEE constexpr CurlTerm TermAt(int term) {
  return term % 2 ? SecondCurlTerm(term / 2) : FirstCurlTerm(term / 2);
}

template <int Kind>
BEAMZ_YEE float MetricScale(const float* const metrics[3], float inverse_spacing,
                            int axis, int coordinate) {
  if constexpr (Kind == 0) return inverse_spacing;
  return metrics[axis][Kind == 1 ? 0 : coordinate];
}

BEAMZ_YEE int CpmlIndex(int coordinate, int size, int low, int high) {
  if (coordinate < low) return coordinate;
  const int start = size - high;
  return coordinate >= start ? low + (coordinate - start) : -1;
}

// Returns false before any packed CPML index is formed from untrusted metadata.
BEAMZ_YEE bool CpmlPackedCoordinate(
    int coordinate, int axis_size, int low, int high, int* packed) {
  if (low < 0 || high < 0 || static_cast<int64_t>(low) + high > axis_size) return false;
  if (coordinate >= low && coordinate < axis_size - high) return false;
  *packed = CpmlIndex(coordinate, axis_size, low, high);
  return true;
}

#if defined(__CUDA_ARCH__) || (!defined(__CUDACC__) && defined(__device__))
BEAMZ_YEE float ScaleYeeDifference(float difference, float inv_spacing) {
  // Round each derivative before curl subtraction or CPML correction. An
  // inlined multiply must not contract with a different stage's arithmetic.
  return __fmul_rn(difference, inv_spacing);
}

template <bool UnitDecay = false>
BEAMZ_YEE float AdvanceYeeField(int phase, float old_field, float decay, float source, float curl) {
  // Fix the multiply/FMA order across ordinary, fused and temporal kernels.
  // Compiler contraction otherwise depends on inlining and tile specialization.
  return __fmaf_rn(phase == 0 ? -source : source, curl,
                   UnitDecay ? old_field : __fmul_rn(decay, old_field));
}

BEAMZ_YEE float AdvanceCpmlPsi(float b, float old_psi, float a, float derivative) {
  return __fmaf_rn(b, old_psi, __fmul_rn(a, derivative));
}

BEAMZ_YEE float CorrectCpmlDerivative(float sign, float derivative, float inv_kappa, float next_psi) {
  return __fmul_rn(sign, __fmaf_rn(derivative, inv_kappa, next_psi));
}
#else
BEAMZ_YEE float ScaleYeeDifference(float difference, float inv_spacing) {
  return difference * inv_spacing;
}

template <bool UnitDecay = false>
BEAMZ_YEE float AdvanceYeeField(int phase, float old_field, float decay, float source, float curl) {
  return (UnitDecay ? old_field : decay * old_field) + (phase == 0 ? -source : source) * curl;
}

BEAMZ_YEE float AdvanceCpmlPsi(float b, float old_psi, float a, float derivative) {
  return b * old_psi + a * derivative;
}

BEAMZ_YEE float CorrectCpmlDerivative(float sign, float derivative, float inv_kappa, float next_psi) {
  return sign * (derivative * inv_kappa + next_psi);
}
#endif

struct CpmlMemory {
  float* output;
  const float *previous, *a, *b, *inverse_kappa;

  template <bool InPlace = false>
  BEAMZ_YEE float Correct(int packed, int offset, float sign, float derivative) const {
    const float old = (InPlace ? output : previous)[offset];
    const float next = AdvanceCpmlPsi(b[packed], old, a[packed], derivative);
    output[offset] = next;
    return CorrectCpmlDerivative(sign, derivative, inverse_kappa[packed], next);
  }
};

template <class Launch>
BEAMZ_YEE CpmlMemory CpmlView(const Launch& launch, int term) {
  const auto* profiles = launch.inputs + 13 + 3 * term;
  return {static_cast<float*>(launch.outputs[3 + term].data),
          static_cast<const float*>(launch.inputs[13 + 3 * launch.nterms + term].data),
          static_cast<const float*>(profiles[0].data), static_cast<const float*>(profiles[1].data),
          static_cast<const float*>(profiles[2].data)};
}

template <class Index>
BEAMZ_YEE float BlockMaterialSource(const float* table, const void* codes, Index linear) {
  // One cached header/constant per 32 Yee samples in homogeneous interiors.
  // Mixed blocks retain every original coefficient without quantization.
  const int header = static_cast<const int32_t*>(codes)[linear >> 5];
  const int index = header < 0 ? ~header : header + (linear & 31);
  return table[index];
}

template <int Layout = 0, typename Index>
BEAMZ_YEE float PackedMaterialSource(
    const float* codebook, int64_t codebook_size, const uint32_t* packed,
    Index linear, int rank = 1) {
  if (Layout == 2 || (Layout == 0 && rank == 2)) return BlockMaterialSource(codebook, packed, linear);
  const uint32_t word = packed[linear >> 2];
  const uint32_t code = (word >> (8 * (linear & 3))) & 0xffu;
  return code < codebook_size ? codebook[code] : 0.0f;
}

template <int Phase, bool Bounded = false, class Read>
BEAMZ_YEE float Difference(CurlTerm term, Read read, float scale, int coordinate = 0,
                          int size = 0, int edges = 0) {
  constexpr int step = Phase == 0 ? 1 : -1;
  const int axis = term.derivative_axis, source = term.source_component;
  auto neighbor = [&] {
    return read(source, axis == 0 ? step : 0, axis == 1 ? step : 0, axis == 2 ? step : 0);
  };
  if constexpr (Bounded && Phase == 0) {
    if (coordinate + 1 >= size) return 0.f;
  } else if constexpr (Bounded) {
    if (coordinate == 0)
      return edges & (1 << (2 * axis)) ? ScaleYeeDifference(read(source, 0, 0, 0), scale) : 0.f;
    if (coordinate == size)
      return edges & (2 << (2 * axis)) ? ScaleYeeDifference(-neighbor(), scale) : 0.f;
  }
  const float center = read(source, 0, 0, 0);
  return ScaleYeeDifference(Phase == 0 ? neighbor() - center : center - neighbor(), scale);
}

template <int Phase, class Read>
BEAMZ_YEE float InteriorCurl(int component, Read read, float scale) {
  return Difference<Phase>(FirstCurlTerm(component), read, scale) -
         Difference<Phase>(SecondCurlTerm(component), read, scale);
}

template <class Dimension>
BEAMZ_YEE bool PecConstrained(
    const Dimension* dims, int phase, int component, int metallic_edges,
    int z, int y, int x) {
  const int normal_axis = 2 - component;
  const int coordinates[3] = {z, y, x};
  for (int axis = 0; axis < 3; ++axis) {
    if ((phase == 0) != (axis == normal_axis)) continue;
    const int coordinate = coordinates[axis];
    if ((coordinate == 0 && (metallic_edges & (1 << (2 * axis)))) ||
        (coordinate == dims[axis] - 1 &&
         (metallic_edges & (1 << (2 * axis + 1))))) {
      return true;
    }
  }
  return false;
}

BEAMZ_YEE bool PecConstrained(
    const BeamzBuffer& output, int phase, int component, int metallic_edges,
    int z, int y, int x) {
  return PecConstrained(output.dims,phase,component,metallic_edges,z,y,x);
}

}  // namespace beamz::cuda::yee

#undef BEAMZ_YEE
#endif  // BEAMZ_CUDA_YEE_PRIMITIVES_CUH_
