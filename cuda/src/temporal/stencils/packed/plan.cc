#include "packed.h"
#include <algorithm>
#include <stdexcept>
#include <tuple>

namespace beamz::cuda::packed {
namespace {

struct Span {
  int start, first, last;
};

std::vector<Span> Partition(int padded, int width, int physical, bool align = false) {
  // Place the first interior footprint just beyond the absorbing face
  // where possible. Neither end requires an exterior halo. Align the
  // boundaries of all output spans to the widest four-cell stores.
  // For thin walls isolate both CPML faces. A short last interior
  // interval borrows its halo from the preceding interior, never the wall.
  const int low = (width + Depth + 3) / 4 * 4, high = (physical - width - Depth) / 4 * 4;
  if (low <= 12 && high - low >= Output && padded - high <= TileWidth - Depth) {
    std::vector<Span> parts{{0, 0, low}};
    for (int i = low; i < high; i += Output)
      parts.push_back({std::min(i, high - Output) - Depth, i, std::min(i + Output, high)});
    parts.push_back({padded - TileWidth, high, padded});
    return parts;
  }
  const int count = (padded - 2 * Depth + Output - 1) / Output;
  const int surplus = padded - (count - 2) * Output;
  const int first = std::clamp(low, std::max(surplus - (TileWidth - Depth), Depth),
                               std::min(TileWidth - Depth, surplus - Depth));
  // Shift only if the far face can absorb the surplus with a complete
  // halo. Aligning the inner reads helps when there are few y rows.
  const bool room = surplus - first + Depth <= TileWidth - Depth;
  const int padding = align && room && count >= 4 && (first - Depth) % Brick ? Depth : 0;
  const int last = first + (count - 2) * Output - padding;
  std::vector<Span> result;
  result.push_back({0, 0, first});
  for (int i = first; i < last;) {
    const int next = i + Output - (i == first ? padding : 0);
    result.push_back({i - Depth, i, next});
    i = next;
  }
  result.push_back({padded - TileWidth, last, padded});
  return result;
}

}  // namespace

bool Supports(const std::array<int, 3>& shape, int width) {
  const auto [nz, ny, nx] = shape;
  const int minimum = std::min({nx, ny, nz});
  if (minimum < 48 || width < 1 || width > 255 || width > (minimum - 1) / 2) return false;
  const int side = (width + Brick - 1) / Brick * Brick;
  if (nx - width < side || ny - width < side) return false;
  // Staggered fields and per-face history offsets fit signed int32. Bank
  // addresses (all fields concatenated) use size_t throughout.
  const int64_t pitch = (int64_t(nx) / Brick + 1) * Brick;
  const int64_t height = (int64_t(ny) / Rows + 1) * Rows;
  const int64_t planes = int64_t(nz) + 1;
  if (pitch * height > (INT32_MAX - 255) / planes) return false;
  const auto x_slab = pitch - (nx - width) / Brick * Brick + side;
  const auto y_slab = height - (ny - width) / Rows * Rows + (width + Rows - 1) / Rows * Rows;
  return 4 * (2 * width + 1) * pitch * height <= INT32_MAX && 4 * x_slab * height * planes <= INT32_MAX &&
         4 * y_slab * pitch * planes <= INT32_MAX;
}

Plan Layout(const std::array<int, 3>& shape, int width) {
  const auto [nz, ny, nx] = shape;
  if (!Supports(shape, width)) throw std::invalid_argument("invalid packed temporal domain");
  const int pitch = (nx / Brick + 1) * Brick, height = (ny / Rows + 1) * Rows;
  Plan plan{nx, ny, nz, pitch, height};
  plan.field_floats = 6 * size_t(pitch) * height * (nz + 1);
  // Align the high slab with the field bricks and include the staggered
  // endpoint. Each face has four independent tangential curl histories.
  plan.side = (width + Brick - 1) / Brick * Brick;
  plan.layers = width;
  const int high_x = (nx - width) & ~3;
  const int high_width = (nx + Brick - high_x) / Brick * Brick;
  plan.x_slab = plan.side + high_width;
  plan.y_slab = height - (ny - width) / Rows * Rows + (width + Rows - 1) / Rows * Rows;
  plan.profile_stride = std::max({pitch, height, nz + 1}) + 4 * Depth;
  // A band writes only beyond its own read footprint. Traverse bands
  // right to left when writing to higher addresses and reverse for the
  // return sweep. This also protects the input halos of all later bands.
  // Choose work granularity by transverse occupancy. Long axial runs
  // amortize the eight halo planes if a band already fills the device.
  // Limit their length on small cross sections and at the CPML corners.
  const int transverse = std::min(nx, ny) / Output;
  plan.align = transverse < 13;
  plan.max_planes = transverse >= 15 ? std::min(nz, 512) : transverse >= 13 ? 128 : transverse >= 9 ? 96 : 64;
  plan.wall_planes = transverse >= 19 ? 64 : 128;
  const auto xs = Partition(pitch, width, nx, plan.align);
  const int count = int(xs.size());
  const int groups = std::min(count, transverse >= 15 ? 6 : (nx / Output >= 13 ? 5 : 4));
  const int bias = transverse >= 19 ? groups / 3 : transverse >= 13 ? groups - 1 : 1;
  int shift = (pitch + 5) / 6;
  for (int i = 0; i < groups; ++i) {
    const auto& left = xs[(i * count + bias) / groups];
    const auto& right = xs[((i + 1) * count + bias) / groups - 1];
    plan.cuts.push_back(left.first);
    shift = std::max({shift, right.start + TileWidth - left.first, right.last - left.start});
  }
  shift = (shift + Brick - 1) / Brick * Brick;
  // A component-sized staging area also serves as the overlap between
  // sweeps. Round each slot to complete rows of the conversion transpose.
  plan.bank_floats = 0;
  const auto region = [&](int components, int columns, int rows, int planes, int offset) {
    const size_t stripe = size_t(rows) * planes;
    const int unit = components * Brick * Rows;
    const size_t slot = (columns * stripe + unit - 1) / unit * unit;
    const size_t displacement = components * stripe * offset;
    Region r{plan.bank_floats, slot, displacement};
    plan.bank_floats += components * slot + displacement;
    return r;
  };
  plan.fields = region(6, pitch, height, nz + 1, shift);
  plan.history[0] = region(4, pitch, height, 2 * width + 1, shift);
  plan.history[1] = region(4, pitch, plan.y_slab, nz + 1, shift);
  // The compressed x coordinate has a gap between the two faces.
  // If a band can see only one face, its output can occupy the retired
  // face at the opposite end. Otherwise keep two disjoint copies.
  const int span = high_x - plan.side >= shift ? std::max(plan.side, high_width) : plan.x_slab;
  plan.history[2] = region(4, plan.x_slab, height, nz + 1, span);
  if (plan.fields.shift <
      std::max({plan.fields.slot, plan.history[0].slot, plan.history[1].slot, plan.history[2].slot}))
    throw std::logic_error("insufficient packed conversion space");
  return plan;
}

Plan MakePlan(const std::array<int, 3>& shape, int width, bool materialize) {
  auto plan = Layout(shape, width);
  const auto [nz, ny, nx] = shape;
  const int pitch = plan.pitch, height = plan.height;

  const auto xs = Partition(pitch, width, nx, plan.align), ys = Partition(height, width, ny);
  const int lo = width + Depth, hi = nz - width - Depth;
  const int dist = plan.max_planes;
  const int segments = std::max(1, (hi - lo + dist - 1) / dist);
  std::vector<int> cuts{0};
  if (hi > lo)
    for (int i = 0; i <= segments; ++i) cuts.push_back(lo + int(int64_t(hi - lo) * i / segments));
  cuts.push_back(nz + 1);
  for (size_t i = 1; i < cuts.size(); ++i) {
    const int z = cuts[i - 1], end = cuts[i];
    for (auto y : ys)
      for (auto x : xs) {
        plan.capacity +=
            size_t((x.last - x.first + 7) / 8) * ((y.last - y.first + 7) / 8) * ((end - z + 7) / 8);
        if (!materialize) continue;
        const int axes = int(z < lo || end > hi) |
                         (int(y.start < width || y.start + TileWidth > ny - width) << 1) |
                         (int(x.start < width || x.start + TileWidth > nx - width) << 2);
        // Certify subintervals including their halos. Split coalesces
        // adjacent certified runs before the first graph is captured.
        for (int plane = z; plane < end; plane += Brick)
          plan.tiles.push_back({x.start, y.start, plane, x.first, x.last, y.first, y.last,
                                std::min(plane + Brick, end), axes << AxisShift});
      }
  }
  return plan;
}

void Split(Plan& plan) {
  // In short monitor-only runs the wave may reach only part of a long
  // column. Bound the runs before computing arrival and last-use times
  // so distant planes need not be stepped with their nearest neighbor.
  const bool short_run = plan.monitor_steps > 0 &&
                         plan.monitor_steps <= 4 * std::min({plan.nx, plan.ny, plan.nz});
  const int max_run = short_run ? std::min(plan.max_planes, 48) : plan.max_planes;
  std::vector<Tile> runs;
  runs.reserve(plan.tiles.size());
  for (const auto& t : plan.tiles) {
    if (!runs.empty()) {
      auto& prev = runs.back();
      if (prev.end == t.z && prev.left == t.left && prev.bottom == t.bottom && prev.flags == t.flags &&
          t.end - prev.z <= max_run &&
          ((t.flags & Mixed) || std::equal(prev.electric, prev.electric + 3, t.electric))) {
        prev.end = t.end;
        prev.effects |= t.effects;
        prev.distance = std::min(prev.distance, t.distance);
        continue;
      }
    }
    runs.push_back(t);
  }
  std::vector<Tile> jobs;
  for (auto t : runs) {
    if (plan.zero_boundary) {
      t.right = std::min(t.right, plan.nx);
      t.top = std::min(t.top, plan.ny);
    }
    const int mask = t.flags >> AxisShift;
    const auto active = [&](int x) {
      const int end = std::min(t.right, x + 8);
      return bool(t.effects & (~0u << (x - t.x)) & (~0u >> (32 - end + t.x)));
    };
    for (int x = t.left; x < t.right;) {
      const bool detailed = active(x);
      int right = std::min(t.right, x + 8);
      if (!detailed)
        while (right < t.right && !active(right)) right = std::min(t.right, right + 8);
      // Each lane owns four cells in uniform tiles. Varying dielectric
      // coefficients and multiple walls need more live registers. Halve
      // the height for these and halve the width again for I/O.
      const bool narrow = (t.right <= 12 || (plan.zero_boundary && t.left >= plan.nx - 12)) && (mask & 4) &&
                          !(t.flags & Mixed);
      const int sy = detailed || (!narrow && (mask & (mask - 1))) || (t.flags & Mixed) ? 8 : TileWidth;
      const int sz = detailed                 ? 16
                     : mask == 4              ? 128
                     : mask == 2 || mask == 6 ? plan.wall_planes
                                              : t.end - t.z;
      for (int z = t.z; z < t.end; z += sz)
        for (int y = t.bottom; y < t.top;) {
          Tile piece = t;
          piece.left = x;
          piece.right = right;
          piece.bottom = y;
          const bool edge = y == 0 || y + 12 >= (plan.zero_boundary ? plan.ny : plan.height);
          piece.top = std::min(t.top, y + sy + (edge && sy == 8 ? 4 : 0));
          piece.z = z;
          piece.end = std::min(t.end, z + sz);
          // Subtiles must stay inside the classified footprint. Crossing
          // it can both invalidate the material certificate and overlap a
          // concurrent write when a band ends with a partial tile.
          if (detailed)
            piece.x = std::clamp(x - Depth, t.x, t.x + TileWidth - 16);
          else
            piece.flags &= ~Effects;
          if (sy == 8) piece.y = std::clamp(y - Depth, t.y, t.y + TileWidth - 16);
          if (detailed) {
            const int axes = int(z < plan.layers + Depth || piece.end > plan.nz - plan.layers - Depth) |
                             (int(piece.y < plan.layers || piece.y + 16 > plan.ny - plan.layers) << 1) |
                             (int(piece.x < plan.layers || piece.x + 16 > plan.nx - plan.layers) << 2);
            piece.flags = (piece.flags & ((1 << AxisShift) - 1)) | (axes << AxisShift);
          }
          if (plan.zero_boundary && !detailed && !(t.flags & Mixed)) {
            if (narrow && x >= plan.nx - 12) piece.x = plan.nx - 16;
            if ((mask == 2 || sy == 8) && y >= plan.ny - 12) piece.y = plan.ny - 16;
          }
          jobs.push_back(piece);
          y = piece.top;
        }
      x = right;
    }
  }
  // Long boxes with one axial interior run and few I/O jobs have a
  // short tail of costly z faces. Keep the interior together and queue
  // those faces separately. Dense ports benefit from work ordering.
  const bool endcaps = plan.nx / 4 >= std::max(plan.ny, plan.nz) &&
                       plan.nz - 2 * (plan.layers + Depth) <= plan.max_planes &&
                       size_t(std::count_if(jobs.begin(), jobs.end(), [](const Tile& t) {
                         return t.flags & Effects;
                       })) * 32 < jobs.size();
  // Schedule costly tiles first within each group. Weights estimate
  // relative work per plane. Spatial groups keep nearby halos in cache.
  const auto priority = [&](const Tile& t) {
    const int mask = t.flags >> AxisShift;
    int weight = 1;
    if (t.flags & moving::kMayHaveSources)
      weight = 16;
    else if (t.flags & moving::kMayObserve)
      weight = 6;
    else if (t.flags & Mixed)
      weight = mask ? 7 : 2;
    else if (mask)
      weight = mask == 7 ? 5 : mask == 6 ? 4 : 3;
    const int work = (t.end - t.z + Depth + std::min(Depth, t.z)) * weight;
    if (short_run || endcaps) return std::make_tuple(mask & 1, t.z / 48, -work, t.bottom, t.left);
    const int zgroup = plan.layers <= 8 ? t.z / 48 : 0;
    return std::make_tuple(zgroup, -work, t.z, t.bottom, t.left);
  };
  // The band order is a dependency, the order within a band is a
  // scheduling heuristic. Reflection selects a prefix of each band.
  if (jobs.size() > plan.capacity) throw std::logic_error("packed tile capacity exceeded");
  std::sort(jobs.begin(), jobs.end(), [](const Tile& a, const Tile& b) { return a.left < b.left; });
  plan.tiles.swap(jobs);
  const int jobs_count = int(plan.tiles.size());
  int end = 0;
  for (size_t i = 0; i < plan.cuts.size(); ++i) {
    const int first = end;
    const int limit = i + 1 == plan.cuts.size() ? plan.pitch : plan.cuts[i + 1];
    while (end < jobs_count && plan.tiles[end].left < limit) ++end;
    auto lo = plan.tiles.begin() + first, hi = plan.tiles.begin() + end;
    std::sort(lo, hi, [&](const Tile& a, const Tile& b) { return priority(a) < priority(b); });
    int reflected = 0;
    if (plan.mirror_allowed) {
      auto stop = std::stable_partition(lo, hi, [&](const Tile& t) { return t.bottom <= plan.ny / 2; });
      reflected = int(stop - lo);
      plan.half_jobs += reflected;
    }
    plan.bands.push_back({first, end - first, reflected});
  }
}

}  // namespace beamz::cuda::packed
