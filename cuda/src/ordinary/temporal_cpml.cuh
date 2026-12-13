// Included by update.cu. Independent overlapping two-step tiles. Every tile
// reads frozen fields/psi and writes only its rectangular ownership region.
struct PairCpmlPhase {
  FusedYeePhase field;
  void *psi[6], *final_psi[6];
  int psi_row[6], psi_plane[6];
  const float *profiles[18];
  int thickness, metallic_edges;
};

PairCpmlPhase MakePairCpmlPhase(const BeamzLaunch &launch) {
  PairCpmlPhase p{};
  p.field = FusedYeePhase(launch);
  p.thickness = launch.uniform_cpml_thickness;
  p.metallic_edges = launch.metallic_edges;
  for (int t = 0; t < 6; ++t) {
    p.psi[t] = launch.inputs[31 + t].data;
    p.final_psi[t] = launch.outputs[3 + t].data;
    p.psi_row[t] = launch.inputs[31 + t].row_stride;
    p.psi_plane[t] = launch.inputs[31 + t].plane_stride;
    for (int q = 0; q < 3; ++q)
      p.profiles[3 * t + q] =
          static_cast<const float *>(launch.inputs[13 + 3 * t + q].data);
  }
  return p;
}

__host__ __device__ constexpr int PairPsiTerms(int mask) {
  return 2 * ((mask & 1) + ((mask >> 1) & 1) + ((mask >> 2) & 1));
}
__host__ __device__ constexpr int PairPsiSlot(int mask, int term) {
  int slot=0;
  for(int t=0;t<term;++t)
    slot += bool(mask & (1 << beamz::cuda::yee::CpmlAxis(t)));
  return slot;
}
struct PairCpmlGrid {
  int high[3], field_high[3], extent[3], boundary[3];
};

template <int X, int Y, int K, int Mask> struct PairPsiStage {
  static constexpr int sx = X + 3 - K, sy = Y + 3 - K;
  static constexpr int offset = PairStage<X, Y, 3>::offset +
                                (K == 0 ? 0 : 2 * PairPsiTerms(Mask) * (X + 3) * (Y + 3));
  __device__ static __forceinline__ float &At(float *shared, int term, int z,
                                              int y, int x) {
    return (shared + offset)[((PairPsiSlot(Mask,term)*2+(z&1))*sy+y)*sx+x];
  }
};

template <int X, int Y, int K, int Term, int Mask, int Steps>
__device__ __forceinline__ float PairCpmlDerivative(
    float derivative, float *shared, const PairCpmlPhase &p, int c, int z, int y,
    int x, int iy, int ix, bool owned) {
  constexpr int axis = beamz::cuda::yee::CpmlAxis(Term);
  constexpr float sign = beamz::cuda::yee::CpmlSign(Term);
  if constexpr (!(Mask & (1 << axis))) return sign * derivative;
  const auto &out = p.field.outputs[c];
  const int coord = axis == 0 ? z : axis == 1 ? y : x;
  int packed;
  if (!beamz::cuda::yee::CpmlPackedCoordinate(
          coord, out.dims[axis], p.thickness, p.thickness, &packed))
    return sign * derivative;
  const int pz = axis == 0 ? packed : z;
  const int py = axis == 1 ? packed : y;
  const int px = axis == 2 ? packed : x;
  const auto &input = p.psi[Term];
  const int index = pz*p.psi_plane[Term] + py*p.psi_row[Term] + px;
  float old;
  if constexpr (K < 2) {
    old = static_cast<const float *>(input)[index];
  } else {
    old = PairPsiStage<X,Y,K-2,Mask>::At(shared,Term,z,iy+1,ix+1);
  }
  const float next = beamz::cuda::yee::AdvanceCpmlPsi(
      p.profiles[3 * Term + 1][packed], old,
      p.profiles[3 * Term][packed], derivative);
  if constexpr (K < 2*(Steps-1)) {
    PairPsiStage<X,Y,K,Mask>::At(shared,Term,z,iy,ix) = next;
  } else if (owned) {
    static_cast<float *>(p.final_psi[Term])[index] = next;
  }
  return beamz::cuda::yee::CorrectCpmlDerivative(
      sign, derivative, p.profiles[3 * Term + 2][packed], next);
}

template <int Mask>
struct PairBoundary : PairSources {
  static constexpr bool column = false, boundary = true;
  const PairCpmlPhase& magnetic_phase;
  const PairCpmlPhase& electric_phase;

  __device__ bool Publish(int z, int y, int x) const { return Observed(z, y, x); }

  __device__ bool Constrained(int phase, int component, int z, int y, int x) const {
    const auto& launch = phase ? electric_phase : magnetic_phase;
    return launch.metallic_edges && yee::PecConstrained(
        launch.field.outputs[component], phase, component, launch.metallic_edges, z, y, x);
  }

  template <int X, int Y, int K, int Steps, int Component, class ReadField>
  __device__ __forceinline__ float Curl(float* shared, ReadField read,
      int z, int y, int x, int iy, int ix, bool owned) const {
    constexpr int phase = K % 2;
    const auto& launch = phase ? electric_phase : magnetic_phase;
    auto difference = [&](yee::CurlTerm term) {
      const int axis = term.derivative_axis;
      const int coordinate = axis == 0 ? z : axis == 1 ? y : x;
      const int size = int(launch.field.inputs[3 + term.source_component].dims[axis]);
      return yee::Difference<phase, true>(term, read, launch.field.inv_resolution,
                                           coordinate, size, launch.metallic_edges);
    };
    // Unrolled c gives constant term IDs without device-side metadata.
    const float first = difference(yee::FirstCurlTerm(Component));
    const float second = difference(yee::SecondCurlTerm(Component));
    return PairCpmlDerivative<X, Y, K, 2 * Component, Mask, Steps>(
               first, shared, launch, Component, z, y, x, iy, ix, owned) +
           PairCpmlDerivative<X, Y, K, 2 * Component + 1, Mask, Steps>(
               second, shared, launch, Component, z, y, x, iy, ix, owned);
  }
};

// The oriented y-face tile needs three resident 384-thread blocks on SM86.
// Bound registers so its 32-KiB shared stages, rather than registers, set residency.
template <bool Packed, int X, int Y, int Z, int Mask, int Steps>
__global__ __launch_bounds__(
    (Steps == 2 && ((Mask == 4 && X == 15 && Y == 16) ||
                    (Mask == 2 && X == 16 && Y == 15))) ? 384 : 256,
    (Steps == 2 && Mask == 2 && X == 16 && Y == 15) ? 3 : 1)
void TemporalCpmlPair(
    const __grid_constant__ PairCpmlPhase h,
    const __grid_constant__ PairCpmlPhase e,
    const __grid_constant__ PairFieldOutputs final,
    const __grid_constant__ FusedHSources hs,
    const __grid_constant__ FusedHSources es,
    const __grid_constant__ BeamzBuffer publication, PairCpmlGrid grid) {
  extern __shared__ float shared[];
  auto range = [&](int axis, int local, int size, int& origin, int& end) {
    const int low_count = (grid.high[axis] + size - 1) / size;
    if (Mask & (1 << axis)) {
      origin = local < low_count ? local * size : grid.boundary[axis] + (local - low_count) * size;
      end = min(origin + size, local < low_count ? grid.high[axis] : grid.extent[axis]);
    } else {
      origin = grid.high[axis] + local * size;
      end = min(origin + size, grid.boundary[axis]);
    }
  };
  PairRegion region;
  range(2, blockIdx.x, X, region.ox, region.end_x);
  range(1, blockIdx.y, Y, region.oy, region.end_y);
  range(0, blockIdx.z, Z, region.oz, region.end_z);
  __shared__ bool active[6];
  const auto sources = StageSources(hs, es, publication, active,
                                    region.ox, region.oy, region.oz, X, Y, Z);
  using Stages = std::make_integer_sequence<int, 2 * Steps>;
  for (int wave = 0; wave < region.end_z - region.oz + 2 * Steps - 1; ++wave) {
    if constexpr (Mask == 0 && Steps == 2) {
      const PairInterior<false> core{sources, h.thickness, grid.field_high[0] - h.thickness,
                                    grid.field_high[1] - h.thickness, grid.field_high[2] - h.thickness};
      PairStages<Packed, X, Y>(Stages{}, shared, h.field, e.field, final, region, core, wave);
    } else {
      const PairBoundary<Mask> boundary{sources, h, e};
      PairStages<Packed, X, Y>(Stages{}, shared, h.field, e.field, final, region, boundary, wave);
    }
  }
}
