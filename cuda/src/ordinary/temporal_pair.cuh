// Included inside update.cu's implementation namespace. Two complete Yee steps
// share three rolling, two-plane stages: H1, E1, H2. E2 is written directly.
// The original field bank stays frozen until all blocks have completed.
struct PairFieldOutputs {
  BeamzBuffer fields[6];
};

template <int X, int Y, int K> struct PairStage {
  static constexpr int sx = X + 3 - K, sy = Y + 3 - K;
  static constexpr int offset = [] {
    int value = 0;
    for (int k = 0; k < K; ++k)
      value += 6 * (X + 3 - k) * (Y + 3 - k);
    return value;
  }();
  __device__ static __forceinline__ float &At(float *shared, int c, int z,
                                              int y, int x) {
    return shared[offset + ((c * 2 + (z & 1)) * sy + y) * sx + x];
  }
};

struct PairRegion {
  int ox, oy, oz, end_x, end_y, end_z;

  __device__ bool Owns(int z, int y, int x) const {
    return x >= ox && y >= oy && z >= oz && x < end_x && y < end_y && z < end_z;
  }
};

struct PairSources {
  const FusedHSources& magnetic;
  const FusedHSources& electric;
  const BeamzBuffer& publication;
  const bool* active;

  __device__ bool Observed(int z, int y, int x) const {
    return publication.data && static_cast<const int*>(publication.data)[
        BeamzOffset3D<false>(publication, z, y / 8, x / 16)];
  }
};

// Most blocks do not intersect any source. Determine that once per block,
// rather than rereading slab metadata in every stage and halo cell.
__device__ __forceinline__ PairSources StageSources(
    const FusedHSources& hs, const FusedHSources& es, const BeamzBuffer& publication,
    bool* active, int ox, int oy, int oz, int width, int height, int depth) {
  if (threadIdx.x < 6) {
    const int field = threadIdx.x;
    const auto& group = field < 3 ? hs.groups[field] : es.groups[field - 3];
    const auto* starts = static_cast<const int*>(group.starts.data);
    bool overlaps = false;
    for (int source = 0; source < group.coefficients.dims[0]; ++source) {
      overlaps |= starts[3 * source] < oz + depth + 2 &&
                  starts[3 * source] + group.coefficients.dims[1] > oz - 2 &&
                  starts[3 * source + 1] < oy + height + 2 &&
                  starts[3 * source + 1] + group.coefficients.dims[2] > oy - 2 &&
                  starts[3 * source + 2] < ox + width + 2 &&
                  starts[3 * source + 2] + group.coefficients.dims[3] > ox - 2;
    }
    active[field] = overlaps;
  }
  __syncthreads();
  return {hs, es, publication, active};
}

template <bool Coupling>
struct PairInterior : PairSources {
  static constexpr bool column = false, boundary = false;
  int low, hz, hy, hx;

  __device__ bool Inside(int z, int y, int x, int margin = 0) const {
    return x >= low + margin && y >= low + margin && z >= low + margin &&
           x < hx - margin && y < hy - margin && z < hz - margin;
  }

  __device__ bool Publish(int z, int y, int x) const {
    // The second boundary substep consumes two layers of the deep
    // core. Other intermediate fields are needed only by monitors.
    return (Coupling && !Inside(z, y, x, 4)) || Observed(z, y, x);
  }
};

template <bool Packed, int X, int Y, int Steps, int K, class Policy>
__device__ __forceinline__ void PairStageStep(
    float* shared, const FusedYeePhase& magnetic, const FusedYeePhase& electric,
    const PairFieldOutputs& final, const PairRegion& region, const Policy& policy, int wave) {
  constexpr int phase = K % 2, width = X + 2 * (Steps - 2), height = Y + 2 * (Steps - 2);
  using Here = PairStage<width, height, K>;
  const auto& launch = phase == 0 ? magnetic : electric;
  const int z = region.oz + wave - Steps - K / 2;
  if (wave >= K) {
    for (int index = threadIdx.x; index < Here::sx * Here::sy; index += blockDim.x) {
      const int ix = index % Here::sx, iy = index / Here::sx;
      const int x = region.ox - Steps + (K + 1) / 2 + ix;
      const int y = region.oy - Steps + (K + 1) / 2 + iy;
      bool owned;
      if constexpr (Policy::column) owned = policy.Owns(iy, ix);
      else owned = region.Owns(z, y, x);
      auto read = [&](int component, int dz, int dy, int dx) {
        if constexpr (K > 0) {
          return PairStage<width, height, K - 1>::At(
              shared, component, z + dz, iy + phase + dy, ix + phase + dx);
        } else {
          const auto& input = magnetic.inputs[3 + component];
          if constexpr (Policy::column) {
            if (!dz) return policy.Input(shared, component, iy + dy, ix + dx);
            if (!BufferContains(input, z + dz, y + dy, x + dx)) return 0.f;
          }
          return Read3D(input, z + dz, y + dy, x + dx);
        }
      };
      ForComponents([&](auto tag) {
        constexpr int component = decltype(tag)::value, field = 3 * phase + component;
        const auto& output = launch.outputs[component];
        bool valid;
        if constexpr (Policy::column || Policy::boundary) valid = BufferContains(output, z, y, x);
        else valid = policy.Inside(z, y, x);
        float next = 0.f;
        if (valid) {
          float old;
          if constexpr (K >= 2)
            old = PairStage<width, height, K - 2>::At(shared, component, z, iy + 1, ix + 1);
          else if constexpr (Policy::column && K == 1)
            old = policy.Input(shared, component, iy + 1, ix + 1);
          else
            old = Read3D(launch.inputs[component], z, y, x);
          float curl;
          if constexpr (Policy::boundary)
            curl = policy.template Curl<X, Y, K, Steps, component>(shared, read, z, y, x, iy, ix, owned);
          else
            curl = yee::InteriorCurl<phase>(component, read, launch.inv_resolution);
          if constexpr (Policy::column && phase == 0)
            next = policy.Magnetic(launch, component, z, y, x, old, curl);
          else
            next = MaterialUpdate<phase, phase == 1 && Packed>(launch, component, z, y, x, old, curl);
          if constexpr (Policy::boundary)
            if (policy.Constrained(phase, component, z, y, x)) next = 0.f;
          if constexpr (!Policy::column) {
            if (policy.active[field])
              next = AddFusedSource(next, phase ? policy.electric : policy.magnetic,
                                    component, z, y, x, K / 2);
            if constexpr (K < 2 * (Steps - 1)) {
              if (owned && policy.Publish(z, y, x)) Store3D(output, z, y, x, next);
            } else if constexpr (Policy::boundary) {
              if (owned) Store3D(final.fields[field], z, y, x, next);
            }
          }
        }
        if constexpr (K < 2 * Steps - 1) {
          Here::At(shared, component, z, iy, ix) = next;
        } else if constexpr (!Policy::boundary) {
          if (owned) {
            Store3D(final.fields[field], z, y, x, next);
            Store3D(final.fields[component], z, y, x, read(component, 0, 0, 0));
          }
        }
      });
    }
  }
  __syncthreads();
}

template <bool Packed, int X, int Y, int... Stage, class Policy>
__device__ __forceinline__ void PairStages(std::integer_sequence<int, Stage...>, float* shared,
    const FusedYeePhase& magnetic, const FusedYeePhase& electric, const PairFieldOutputs& final,
    const PairRegion& region, const Policy& policy, int wave) {
  constexpr int steps = sizeof...(Stage) / 2;
  (PairStageStep<Packed, X, Y, steps, Stage>(shared, magnetic, electric, final, region, policy, wave), ...);
}

template <bool Packed, int X, int Y, int Z>
__global__ __launch_bounds__(256) void TemporalPairCore(
    const __grid_constant__ FusedYeePhase h,
    const __grid_constant__ FusedYeePhase e,
    const __grid_constant__ PairFieldOutputs final,
    const __grid_constant__ FusedHSources hs,
    const __grid_constant__ FusedHSources es,
    const __grid_constant__ BeamzBuffer publication, int low, int hz, int hy,
    int hx) {
  extern __shared__ float shared[];
  const int ox = low + 2 + blockIdx.x * X;
  const int oy = low + 2 + blockIdx.y * Y;
  const int oz = low + 2 + blockIdx.z * Z;
  const int depth = min(Z, hz - 2 - oz);
  __shared__ bool active[6];
  const auto sources = StageSources(hs, es, publication, active, ox, oy, oz, X, Y, depth);
  const PairRegion region{ox, oy, oz, min(ox + X, hx - 2), min(oy + Y, hy - 2), oz + depth};
  const PairInterior<true> core{sources, low, hz, hy, hx};
  for (int wave = 0; wave < depth + 3; ++wave)
    PairStages<Packed, X, Y>(std::make_integer_sequence<int, 4>{}, shared, h, e, final, region, core, wave);
}

// A compact queue visits exactly the two-cell coupling band, avoiding full
// interior tiles whose outputs would mostly be discarded. H neighbors are
// recomputed from frozen inputs so blocks never depend on one another.
template <bool Packed>
__global__ void TemporalPairBand(FusedYeePhase h, FusedYeePhase e,
                                 FusedHSources sources, int low, int hz, int hy,
                                 int hx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int nx = hx - low, ny = hy - low, nz = hz - low;
  const int z_faces = 4 * ny * nx;
  const int y_faces = (nz - 4) * 4 * nx;
  const int x_faces = (nz - 4) * (ny - 4) * 4;
  if (i >= z_faces + y_faces + x_faces) return;
  const auto point = DecodeShell<1, 1>(i, z_faces, y_faces, 0, 0, nx, ny, 2, nz - 2, ny - 2, nx - 2);
  const int z = low + point.z, y = low + point.y, x = low + point.x;
  float values[3];
  ForComponents([&](auto tag) {
    constexpr int component = decltype(tag)::value;
    values[component] = CoreHValue(h, sources, component, z, y, x, low, hz, hy, hx);
  });
  auto read = [&](int source, int dz, int dy, int dx) {
    if (!dz && !dy && !dx) return values[source];
    return CoreHValue(h, sources, source, z + dz, y + dy, x + dx, low, hz, hy, hx);
  };
  ForComponents([&](auto tag) {
    constexpr int component = decltype(tag)::value;
    const float curl = yee::InteriorCurl<1>(component, read, e.inv_resolution);
    const float old = Read3D(e.inputs[component], z, y, x);
    Store3D(h.outputs[component], z, y, x, values[component]);
    Store3D(e.outputs[component], z, y, x,
            MaterialUpdate<1, Packed>(e, component, z, y, x, old, curl));
  });
}
