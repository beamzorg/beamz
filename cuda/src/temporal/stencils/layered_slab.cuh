// Included inside beamz::cuda::rolling, after the common four-step window.
// XY tiles sweep the Z layers in order, writing only their owned region.
#pragma once

struct SlabCell : WindowEnv<1, false, true, false> {
  static constexpr bool UnitDecay = false;
  const int* planes;
  int drive_lo, drive_hi;
  bool record;
  __device__ __forceinline__ float Coefficient(int kind, int idx, int z, int y, int x) const {
    if (kind >= 2 || idx < 3) return Base::Coefficient(kind, idx, z, y, x);
    const int c = idx - 3;
    int pos = planes[z * 6 + kind * 3 + c];
    const auto& ph = p.phase[1];
    const float* values = kind ? ph.source[c] : ph.decay[c];
    return __ldg(values + (pos < 0 ? ~pos : pos + y * ph.own[c].row + x));
  }
  __device__ __forceinline__ float Finish(int f, int time, int z, int y, int x, float value) const {
    return FinishSlab(p, drive_lo, drive_hi, record, f, time, z, y, x, value);
  }
};

// In uniform lossless layers the CPML history still advances. The
// electric drive stays fixed for both targets and no effects can fire.
struct UniformZ : SlabCell {
  static constexpr bool UnitDecay = true;
  Three drive;
  __device__ __forceinline__ float Coefficient(int kind, int idx, int z, int y, int x) const {
    if (kind >= 2 || idx < 3) return Base::Coefficient(kind, idx, z, y, x);
    return drive.v[idx - 3];
  }
  __device__ __forceinline__ float Finish(int, int, int, int, int, float value) const {
    return value;
  }
};

// Both slab kernels read the same dense, scalar or repeated XY plane
// offsets. The following block barrier publishes all six maps at once.
template <int Threads>
__device__ __forceinline__ void StageSlabOffsets(const SlabFields& p, int* planes) {
  for (int i = threadIdx.x; i < (p.physical_n[0] + 1) * 6; i += Threads) {
    const int q = i % 6;
    const auto& field = p.phase[1].own[q % 3];
    const int z = min(i / 6, field.z - 1);
    planes[i] = p.offsets[q] ? p.offsets[q][z] : z * field.plane;
  }
}

template <int Y>
__global__ __launch_bounds__(32 * Y) void Slab(const __grid_constant__ SlabFields p, int phase,
                                               int start, int end) {
  const int lo = p.drive_lo, hi = p.drive_hi;
  const int lane = threadIdx.x & 31, row = threadIdx.x >> 5;
  int x = 14 + blockIdx.x * 28 + lane, y = 14 + blockIdx.y * (Y - 4) + row;
  const int nz = p.physical_n[0], ny = p.physical_n[1], nx = p.physical_n[2];
  bool owner = lane >= 2 && lane < 30 && row >= 2 && row < Y - 2 && x < nx - 15 && y < ny - 15;
  x = min(x, nx - 12);
  y = min(y, ny - 12);
  __shared__ float2 frame[4][Y * 32];
  __shared__ float profiles[864];
  __shared__ int planes[6 * 129];
  native::StageIndependentCpmlProfiles<32 * Y>(p, profiles, 1);
  StageSlabOffsets<32 * Y>(p, planes);
  // An interior group may use a single coefficient triplet only when
  // both staggered targets share their exact maps and unit decay.
  // Exclude the complete source and monitor dependency intervals.
  enum Layer { General, Interior, Absorbing };
  __shared__ Layer layer[128 + SlabSteps + 1];
  __syncthreads();
  int k = threadIdx.x;
  if (k <= nz + SlabSteps) {
    bool ok = k >= 3 && k < nz && (k <= lo || k >= hi + 2) &&
              (k <= p.observation_origin[0] || k >= p.observation_origin[0] + p.observation_nz + 2);
    if (ok) {
#pragma unroll
      for (int q = 0; q < 6; ++q) {
        int base = planes[6 * (k - 1) + q];
        if (q < 3 && (base >= 0 || p.phase[1].decay[q][~base] != 1.f)) ok = false;
        ok &= planes[6 * (k - 2) + q] == base;
      }
    }
    layer[k] = !ok ? General : (k >= 14 && k < nz - 12 ? Interior : Absorbing);
  }
  SlabCell env{{{p, 2, profiles}, false, nullptr, nullptr, y, x}, planes, lo, hi, false};
  Three cached{};
  bool repeated = false;
  Three e[2]{}, h[3]{};
  History<1> states[2]{};
  StageY(frame[0], e[0]);
  __syncthreads();
  // Two Yee steps advance in a register pipeline. Only the two Z
  // derivatives per field family need histories away from the XY rim.
  // Overlap the next six field loads with the current curls. Keep the last
  // prefetch within the halo to avoid another guard plane on reverse sweeps.
  auto ahead = native::LoadPacket<1, false>(p, max(0, start - 2), y, x);
  for (int z = max(0, start - 2); z < end + 2; ++z) {
    auto packet = ahead;
    if (z <= end) ahead = native::LoadPacket<1, false>(p, z + 1, y, x);
    Three en = packet.electric, hn = packet.magnetic;
    if (layer[z] == Interior) {
      // Consecutive simple steps share an identical offset triplet on
      // their overlapping plane. Reload after any transition or effect.
      if (!repeated) {
#pragma unroll
        for (int c = 0; c < 3; ++c) cached.v[c] = env.Coefficient(1, c + 3, z - 1, y, x);
      }
      repeated = true;
      InteriorCoefficients common{p.h_source, {p.phase[0].inv, p.phase[1].inv}, cached};
#pragma unroll
      for (int step = 0; step < 2; ++step) {
        int slot = 2 * (step & 1);
        auto hnew =
            Phase<true, Y, false>(common, h[step], e[step], en, frame[slot], lane, row, 0, 0, 0, 0);
        StageY(frame[2 - slot], e[(step + 1) % 2]);
        StageY(frame[slot + 1], hnew);
        __syncthreads();
        auto enew = Phase<false, Y, false>(common, e[step], hnew, h[step + 1], frame[slot + 1], lane,
                                           row, 0, 0, 0, 0);
        e[step] = en;
        h[step] = hn;
        en = enew;
        hn = hnew;
        states[step] = {};
      }
      if (z >= start + 2 && owner) native::StorePacket<1, true>(p, z - 2, y, x, 0, hn, en);
      h[2] = hn;
      continue;
    }
    repeated = false;
    History<1> next{};
#pragma unroll
    for (int j = 0; j < 12; ++j)
      if ((j % 6 == 1 || j % 6 == 2) && env.Valid(j / 2, z, y, x) && env.LocalActive(j, z, y, x))
        next.v[env.Key(j)] = env.Base::LoadLocal(j, z, y, x);
    auto advance = [&](auto& cell) {
      constexpr bool support = std::is_same_v<decltype(cell), SlabCell&>;
#pragma unroll
      for (int step = 0; step < 2; ++step) {
        int target = z - step - 1, time = phase + step + 1;
        cell.record = owner && target >= start && target < end;
        auto state = states[step];
        cell.history = state.v;
        int slot = 2 * (step & 1);
        auto hnew =
            Phase<true, Y, support>(cell, h[step], e[step], en, frame[slot], lane, row, time, target, y, x);
        StageY(frame[2 - slot], e[(step + 1) % 2]);
        StageY(frame[slot + 1], hnew);
        __syncthreads();
        auto enew = Phase<false, Y, support>(cell, e[step], hnew, h[step + 1], frame[slot + 1], lane, row,
                                          time, target, y, x);
        e[step] = en;
        h[step] = hn;
        en = enew;
        hn = hnew;
        states[step] = next;
        next = state;
      }
    };
    if (layer[z] == Absorbing) {
      UniformZ uniform{env, {}};
#pragma unroll
      for (int c = 0; c < 3; ++c) uniform.drive.v[c] = env.Coefficient(1, c + 3, z - 1, y, x);
      advance(uniform);
    } else {
      advance(env);
    }
    if (z >= start + 2 && owner) {
      const int target = z - 2;
      native::StorePacket<1, false>(p, target, y, x, 0, hn, en);
#pragma unroll
      for (int j = 0; j < 12; ++j)
        if ((j % 6 == 1 || j % 6 == 2) && env.Valid(j / 2, target, y, x) &&
            env.LocalActive(j, target, y, x))
          env.Base::StoreLocal(j, target, y, x, next.v[env.Key(j)]);
    }
    h[2] = hn;
  }
}

__global__ __launch_bounds__(640) void Rim(const __grid_constant__ SlabFields p, int phase,
                                           const __grid_constant__ Tiles tiles) {
  __shared__ float2 frame[2][20 * 32];
  __shared__ float profiles[864], histories[2 * 4 * 20 * 32];
  __shared__ int planes[6 * 129];
  native::StageIndependentCpmlProfiles<640>(p, profiles, 7);
  StageSlabOffsets<640>(p, planes);
  __syncthreads();
  auto t = Locate(tiles, blockIdx.x);
  int x = t.box.lo[2] + t.x * 28, y = t.box.lo[1] + t.y * 16;
  const unsigned flags = Source | Observation | Mixed | 14;
  // Drop a CPML axis only when the entire two-step dependency halo
  // is outside its 12-cell shell. Corners keep all three axes.
  const int first = t.box.lo[0] + t.z * t.box.z_planes;
  const int last = min(t.box.hi[0], first + t.box.z_planes);
  const bool middle = first >= 14 && last <= p.physical_n[0] - 14;
  const bool inside_x = x >= 14 && x + 30 <= p.physical_n[2] - 12;
  const bool inside_y = y >= 14 && y + 18 <= p.physical_n[1] - 12;
  if (middle && inside_x)
    Window<20, 2, false, true, false>(p, t, flags, phase, frame, profiles, histories, nullptr, planes);
  else if (middle && inside_y)
    Window<20, 4, false, true, false>(p, t, flags, phase, frame, profiles, histories, nullptr, planes);
  else if (inside_x)
    Window<20, 3, false, true, false>(p, t, flags, phase, frame, profiles, histories, nullptr, planes);
  else if (inside_y)
    Window<20, 5, false, true, false>(p, t, flags, phase, frame, profiles, histories, nullptr, planes);
  else
    Window<20, -1, false, true, false>(p, t, flags, phase, frame, profiles, histories, nullptr, planes);
}
inline cudaError_t LaunchSlab(cudaStream_t stream, const Parameters& params, const Band& b, int phase,
                              const BeamzLaunch& electric) {
  SlabFields p{params, {}, b.source_z[0], b.source_z[1]};
  for (int i = 0; i < 6; ++i) p.offsets[i] = electric.inputs[6 + i].compact_slots;
  const int ny = p.physical_n[1], nx = p.physical_n[2];
  constexpr int Y = 20;
  dim3 grid((nx - 31 + 27) / 28, (ny - 31 + Y - 5) / (Y - 4));
  Slab<Y><<<grid, 32 * Y, 0, stream>>>(p, phase, b.first, b.end);
  // Keep the 16-cell perimeter on the regular 28 by 16 edge tiles.
  Tiles rim;
  auto edge = [&](int a, int b1, int c, int d) { rim.Add(Box{{b.first, a, c}, {b.end, b1, d}}, 16, 28); };
  edge(0, 16, 0, nx + 1);
  edge(ny - 15, ny + 1, 0, nx + 1);
  edge(16, ny - 15, 0, 16);
  edge(16, ny - 15, nx - 15, nx + 1);
  Rim<<<rim.size(), 640, 0, stream>>>(p, phase, rim);
  return cudaGetLastError();
}
