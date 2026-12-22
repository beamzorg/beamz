// Four-step Yee windows over native staggered field and compact CPML descriptors.
// Include after temporal/kernel.cuh in CUDA translation units.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace beamz::cuda::rolling {

constexpr int Steps = 4, SlabSteps = 2, MaxZPlanes = 64;
struct Box { int lo[3]{}, hi[3]{}, z_planes = 32; };
struct Tiles {
  Box boxes[6]{};
  int first[7]{}, nx[6]{}, ny[6]{}, count = 0;
  int size() const { return first[count]; }
  void Add(Box box,int y_height,int x_width=24) {
    if (box.lo[0]>=box.hi[0] || box.lo[1]>=box.hi[1] || box.lo[2]>=box.hi[2]) return;
    const int index=count++;
    boxes[index]=box;
    nx[index]=1+(box.hi[2]-box.lo[2]-1)/x_width;
    ny[index]=1+(box.hi[1]-box.lo[1]-1)/y_height;
    const int nz=1+(box.hi[0]-box.lo[0]-1)/box.z_planes;
    first[index+1]=first[index]+nx[index]*ny[index]*nz;
  }
};
struct TileTrace { unsigned flags; float electric[3]; };
constexpr unsigned Observation = moving::kMayObserve, Source = moving::kMayHaveSources;
constexpr unsigned Volume = 32, ColumnInvariant = 64, Mixed = 128, PlaneInvariant = 256;

// Restrict repeated effect and boundary launches to the interval containing
// their classified tiles. The kernel still checks the exact per-tile flags.
struct TileRange {
  int first = 0, end = 0;
  void Include(int tile) {
    if (!end) first = tile;
    end = tile + 1;
  }
  int size() const { return end - first; }
};
struct TileClasses {
  TileRange uniform, mixed, effects;
  void Include(int tile, unsigned flags, bool core) {
    if (flags & (Source | Observation)) effects.Include(tile);
    else if ((flags & Mixed) && !(core && (flags & ColumnInvariant))) mixed.Include(tile);
    else uniform.Include(tile);
  }
};
struct Band {
  TileClasses core_work, face_work, edge_work;
  Tiles core, shell;
  std::array<int,2> source_z{};
  size_t offset = 0;
  int first = 0, end = 0;
};
struct BandReplacement { size_t index; std::vector<Band> pieces; };
// Inclusive source bounds on a zero-initialized grid. A zero guard
// selects the dense sweep, including for restored fields.
struct SourceSupport {
  bool cpml = false, pec_monitor = false;
  int low[3]{}, high[3]{}, guard = 0;
};
struct Plan {
  SourceSupport support;
  std::vector<Band> bands;
  size_t mask_bytes = 0;
  std::vector<std::vector<BandReplacement>> windows;

  void Summarize(const TileTrace* trace) {
    for (auto& b : bands) {
      const auto* read = trace + b.offset / sizeof(TileTrace);
      for (int i = 0; i < b.core.size(); ++i)
        b.core_work.Include(i, read[i].flags, true);
      read += b.core.size();
      for (int i = 0; i < b.shell.size(); ++i) {
        const unsigned f = read[i].flags, axes = (f >> 1) & 7;
        auto& work = (axes & (axes - 1)) ? b.edge_work : b.face_work;
        work.Include(i, f, false);
      }
    }
  }

  std::pair<const Band*, size_t> View(size_t index, int elapsed) const {
    if (!windows.empty()) {
      for (const auto& change : windows[size_t(elapsed / Steps) % windows.size()])
        if (change.index == index) return {change.pieces.data(), change.pieces.size()};
    }
    return {&bands[index], 1};
  }
};

// Each piece points at a contiguous interval of the original material/effect
// trace. Split its first Z tile when the causal boundary is not tile-aligned.
inline std::vector<Band> ClipZ(const Band& band, int low, int high) {
  std::vector<Band> pieces;
  for (bool shell : {false, true}) {
    const auto& tiles = shell ? band.shell : band.core;
    const size_t base = band.offset / sizeof(TileTrace) + (shell ? band.core.size() : 0);
    for (int i = 0; i < tiles.count; ++i) {
      const auto& original = tiles.boxes[i];
      const int stop = std::min(high, original.hi[0]);
      for (int z = std::max(low, original.lo[0]); z < stop;) {
        const int offset = z - original.lo[0], remainder = offset % original.z_planes;
        const int end = remainder ? z + std::min(stop - z, original.z_planes - remainder) : stop;
        const size_t first = base + tiles.first[i] +
            size_t(offset / original.z_planes) * tiles.nx[i] * tiles.ny[i];
        if (pieces.empty() || !shell || pieces.back().shell.count == 6 ||
            pieces.back().offset / sizeof(TileTrace) + pieces.back().core.size() +
                pieces.back().shell.size() != first) {
          auto& piece = pieces.emplace_back();
          piece.offset = first * sizeof(TileTrace);
          piece.first = band.first;
          piece.end = band.end;
        }
        auto& group = shell ? pieces.back().shell : pieces.back().core;
        Box clipped = original;
        clipped.lo[0] = z;
        clipped.hi[0] = end;
        group.Add(clipped, shell ? 16 : 24);
        z = end;
      }
    }
  }
  return pieces;
}

inline constexpr std::array<int, 4> NarrowBands{8, 12, 16, 24};

inline bool ValidBand(int band, bool slab) {
  if (slab && band >= 4 && band <= 128) return true;
  if (band < 32)
    return std::find(NarrowBands.begin(), NarrowBands.end(), band) != NarrowBands.end();
  return band <= 512 && band % 32 == 0;
}

// Spread the staggered end plane over the minimum number of launches.
// Layered slabs and bands shorter than one Z tile can balance every cut.
inline int SlabSpan(int nz, int cap) {
  if (nz <= cap) return nz + 1;
  const int count = 1 + nz / cap;
  return 1 + nz / count;
}

// Keep whole Z tiles aligned with the low CPML shell on wider bands.
// Only one full-domain launch needs the extra staggered end plane.
inline int BandSpan(int nz, int band) {
  if (band < 32) return SlabSpan(nz, band);
  return nz <= band ? nz + 1 : band;
}

inline Plan MakeSlabPlan(int nz, int cap, std::array<int,2> source_z) {
  Plan plan;
  const int span = SlabSpan(nz, cap);
  for (int first = 0; first <= nz; first += span) {
    auto& band = plan.bands.emplace_back();
    band.first = first;
    band.end = std::min(nz + 1, first + span);
    band.source_z = source_z;
  }
  return plan;
}

// A band writes its own interval and reads one dependency halo on the
// side facing the retired data. Each Yee component has its own Z extent.
inline int FieldGuard(int planes, int span, bool slab) {
  return std::min(planes, span + (slab ? SlabSteps : Steps));
}

// Only the CPML12 faces carry Z history. An interval crossing both
// faces must spend the entire unrecorded interior between them.
inline int ZHistoryGuard(int nz, int span, int packed, bool slab) {
  const int width = FieldGuard(nz, span, slab);
  if (packed != 24) return std::min(packed, width);
  const int both = width - (nz - packed);
  return std::min(width, std::max(packed / 2, both));
}

// Each tile has one immutable record describing its material, observation,
// source and CPML footprint. No intermediate fields or CPML banks are needed.
inline Plan MakePlan(std::array<int,3> physical, int band,
                     std::array<int,3> cut = {-1,-1,-1}, int window = 0, std::array<int,2> source_z = {}, int depth = 16, bool pec = false) {
  if (!ValidBand(band, false) ||
      std::any_of(physical.begin(), physical.end(), [](int n){ return n < 24 || n == INT32_MAX; }))
    throw std::invalid_argument("rolling requires a CPML12 or full PEC domain and a supported Z band");
  Box center, domain;
  // A larger Z tile amortizes the register pipeline fill. Use it with
  // eight-step macros on wide bands, leaving exchange windows unchanged.
  const bool deep = (depth == 8 && band >= 128) || (pec && band >= 64 && physical[0] >= 512);
  const int planes = deep && cut[0] < 0 ? MaxZPlanes : 32;
  center.z_planes = domain.z_planes = planes;
  for (int a=0; a<3; ++a) {
    domain.hi[a]=physical[a]+1;
    center.lo[a]=16;
    // The Z and X face tiles can absorb a seventeenth plane without
    // another block. Avoid a one-plane core tile on an aligned axis.
    const bool fold = (a==0 && physical[a]%planes==0) ||
                      (a==2 && (physical[a]-32)%24==0);
    center.hi[a]=std::max(16, domain.hi[a]-16-int(fold));
  }
  Plan plan;
  for (int first=0; first<domain.hi[0];) {
    Band b;
    b.source_z=source_z;
    b.first=first;
    if (band < 32) {
      b.end = first + std::min(domain.hi[0] - first, BandSpan(physical[0], band));
    } else {
      b.end=physical[0]-first <= band ? domain.hi[0] : first+band;
      if(!first && physical[0]>band && physical[0]%planes==0) b.end-=center.lo[0];
    }
    b.offset=plan.mask_bytes;
    auto add=[&](Tiles& tiles, Box box, int y_height) {
      box.lo[0]=std::max(box.lo[0],b.first); box.hi[0]=std::min(box.hi[0],b.end);
      tiles.Add(box,y_height);
    };
    add(b.core,center,24);
    // Mutually exclusive slabs cover corners and edges as well as flat faces.
    Box rest=domain;
    for (int axis=0; axis<3; ++axis) {
      Box low=rest, high=rest;
      low.hi[axis]=center.lo[axis]; high.lo[axis]=center.hi[axis];
      add(b.shell,low,16); add(b.shell,high,16);
      rest.lo[axis]=center.lo[axis]; rest.hi[axis]=center.hi[axis];
    }
    first=b.end; plan.mask_bytes+=sizeof(TileTrace)*(b.core.size()+b.shell.size()); plan.bands.push_back(b);
  }
  if (cut[0] == 0 && (cut[1] >= 0 || cut[2] >= 0)) {
    for (int elapsed = Steps; elapsed <= window; elapsed += Steps) {
      // A Yee step spreads information at most one cell in Z. Retain one
      // extra staggered plane on both sides through the end of the exchange.
      const int halo = window - elapsed + 1;
      const int low = cut[1] < 0 ? 0 : std::max(0, cut[1] - halo);
      const int high = cut[2] < 0 ? domain.hi[0] :
          int(std::min<int64_t>(domain.hi[0], int64_t(cut[2]) + halo));
      auto& changes = plan.windows.emplace_back();
      for (size_t i = 0; i < plan.bands.size(); ++i) {
        const auto& b = plan.bands[i];
        if (low > b.first || high < b.end) changes.push_back({i, ClipZ(b, low, high)});
      }
    }
  }
  return plan;
}

#ifdef __CUDACC__
namespace native = beamz::cuda::moving_native;
using native::Parameters;
constexpr unsigned SourceStartShift=9, SourceWidthShift=15, SourceResidueMask=63;

struct Tile { Box box; int x, y, z; };
__device__ __forceinline__ Tile Locate(const Tiles& tiles,int id) {
  int k=0; while(k+1<tiles.count && id>=tiles.first[k+1]) ++k;
  const int i=id-tiles.first[k], nx=tiles.nx[k], ny=tiles.ny[k];
  return {tiles.boxes[k],i%nx,i/nx%ny,i/(nx*ny)};
}

// A Yee curl can take one positive neighbor step in one half-step
// and one negative step in the other. The larger of the two L1 gaps
// lower-bounds the time for any component to reach the output tile.
// A skipped store must leave a zero in its destination too. Enlarge
// the Z interval towards the previous contents of the aliased bank:
// forward writes z-guard, reverse writes z+guard. The prefix is zero
// initially and on each reset. Round down and saturate to wake early.
constexpr unsigned ReachBits = 11, ReachMask = (1u << ReachBits) - 1;
template<bool Shell>
__device__ unsigned ReachFlags(const SourceSupport& source, const int* lo, const int* end,
                               int packed_nz = 0) {
  unsigned flags = 0;
  int up = 0, down = 0;
  #pragma unroll
  for (int a = 1; a < 3; ++a) {
    up += max(lo[a] - source.high[a], 0);
    down += max(source.low[a] - (end[a] - Steps - 1), 0);
  }
  // The core has no histories. Keep both transverse gaps so each
  // launch can intersect its Z interval with the current wavefront.
  if constexpr (!Shell) {
    return (min(up / Steps, ReachMask) << 10) |
           (min(down / Steps, ReachMask) << (10 + ReachBits));
  } else {
    #pragma unroll
    for (int reverse = 0; reverse < 2; ++reverse) {
      const int first = lo[0] - (reverse ? 0 : source.guard);
      const int last = end[0] - Steps - 1 + (reverse ? source.guard : 0);
      int bound = max(up + max(first - source.high[0], 0),
                      down + max(source.low[0] - last, 0));
      if (packed_nz) {
        // Compact Z histories can map between opposite faces. Take the
        // least bound over the regular field, low face and high face.
        bound = min(bound, max(up, down + max(source.low[0] - 12, 0)));
        bound = min(bound, max(up + max(packed_nz - 12 - source.high[0], 0), down));
      }
      const unsigned distance = bound / Steps;
      flags |= min(distance, ReachMask) << (10 + reverse * ReachBits);
    }
  }
  return flags;
}

template<bool Shell> __device__ void ClassifyEffects(const Parameters& p,const Box& box,
    const int* base,const int* end,TileTrace& entry,int2 source_z,const SourceSupport& support) {
  constexpr int Y=Shell?24:32;
  const int begin[]={base[0]-Steps,base[1]-Steps,base[2]-Steps};
  const int span_size[]={native::BZ,native::BY,native::BX}, counts[]={p.nz,p.ny,p.nx};
  int lo[3],span[3]; unsigned flags=Mixed|(p.volumes?Volume:0);
  #pragma unroll
  for(int a=0;a<3;++a) {
    lo[a]=max(0,(begin[a]+1)/span_size[a]);
    span[a]=max(0,min(counts[a]-1,end[a]/span_size[a])-lo[a]+1);
    if constexpr(Shell) if(!p.phase[0].metallic_edges && (begin[a]<12 || end[a]>p.physical_n[a]-12)) flags|=2u<<a;
  }
  for(int i=threadIdx.x;i<span[0]*span[1]*span[2];i+=32) {
    int z=lo[0]+i/(span[1]*span[2]),y=lo[1]+i/span[2]%span[1],x=lo[2]+i%span[2];
    const unsigned f=p.flags[(z*p.ny+y)*p.nx+x];
    if(p.scatters || p.pre_e_mask) flags|=f&Source;
    if(!p.observation_tiles && p.observation.key_count) flags|=f&Observation;
  }
  for(const auto& s:p.sources) for(int j=threadIdx.x;j<(s.coincident?min(s.count,1):s.count);j+=32) {
    const int* q=s.starts+3*j;
    if(q[0]<end[0] && int64_t(q[0])+s.nz>begin[0] && q[1]<end[1] && int64_t(q[1])+s.ny>begin[1] &&
       q[2]<end[2] && int64_t(q[2])+s.nx>begin[2]) flags|=Source;
  }
  if(p.observation_tiles) {
    const int z0=max(base[0],p.observation_origin[0]),y0=max(base[1]/8,p.observation_origin[1]),x0=max(base[2]/16,p.observation_origin[2]);
    const int nz=min(end[0]-Steps,p.observation_origin[0]+p.observation_nz)-z0;
    const int ny=min((min(base[1]+Y-2*Steps,box.hi[1])+7)/8,p.observation_origin[1]+p.observation_ny)-y0;
    const int nx=min((min(base[2]+24,box.hi[2])+15)/16,p.observation_origin[2]+p.observation_nx)-x0;
    for(int i=threadIdx.x;i<max(0,nz)*max(0,ny)*max(0,nx);i+=32) {
      int z=z0+i/(ny*nx)-p.observation_origin[0],y=y0+i/nx%ny-p.observation_origin[1],x=x0+i%nx-p.observation_origin[2];
      if(p.observation_tiles[(z*p.observation_ny+y)*p.observation_nx+x]>=0) flags|=Observation;
    }
  }
  for(int d=16;d;d>>=1) flags|=__shfl_xor_sync(0xffffffffu,flags,d);
  if(!threadIdx.x){
    const int width=source_z.y-source_z.x;
    if((flags&Source) && width>0 && width<=2){
      // Pre-electric injection also reads target+1. Absolute residues stay
      // valid when an exchange window trims the lower edge of a tile.
      const int first=source_z.x-1;
      if(first>=end[0] || source_z.y<=base[0]-2*Steps)flags&=~Source;
      else flags|=((unsigned(first)&SourceResidueMask)<<SourceStartShift)|((width+1)<<SourceWidthShift);
    }
    // Only tiles without source residues or observable side effects
    // may reuse the high bits. A CPML recurrence is local to its cell.
    if (support.cpml && !(flags & (Source | Observation)))
      flags |= ReachFlags<Shell>(support, base, end, (flags & 2u) ? p.physical_n[0] : 0);
    entry.flags=flags;
  }
}

// Prove a material triplet over the complete staggered read footprint. This
// certifies any constant region, including regions different from the scene mode.
__device__ void TraceMaterial(const Parameters& p,const int* origin,const int* end,TileTrace& entry) {
  const int low[]={max(0,origin[0]-2*Steps),max(0,origin[1]-Steps),max(0,origin[2]-Steps)};
  for(int c=0;c<3;++c){
    const auto& field=native::FinalField(p,c+3);const auto& phase=p.phase[1];
    const int z1=min(end[0],field.z),y1=min(end[1],field.y),x1=min(end[2],field.x);
    if(z1<=low[0]||y1<=low[1]||x1<=low[2])return;
    const float first=trace_native::BlockCoefficient(phase.tables[c],phase.codes[c],(low[0]*field.y+low[1])*field.x+low[2]);
    bool mismatch=false;
    // Each warp checks the 32-aligned coefficient groups intersecting one row.
    // A repeat header proves the complete group from one value comparison.
    const int nx=x1-low[2],ny=y1-low[1],nr=(z1-low[0])*ny;
    for(int i=threadIdx.x/32;i<nr;i+=blockDim.x/32){
      const int base=((low[0]+i/ny)*field.y+(low[1]+i%ny))*field.x+low[2];
      const int stop=base+nx;
      for(int j=base&~31;j<stop;j+=32){
        const int h=__ldg(reinterpret_cast<const int*>(phase.codes[c])+(j>>5));
        const int lane=threadIdx.x&31;
        if(h<0){if(!lane&&__float_as_uint(__ldg(phase.tables[c]+~h))!=__float_as_uint(first))mismatch=true;}
        else if(j+lane>=base&&j+lane<stop&&__float_as_uint(__ldg(phase.tables[c]+h+lane))!=__float_as_uint(first))mismatch=true;
      }
    }
    if(__syncthreads_or(mismatch))return;
    if(!threadIdx.x)entry.electric[c]=first;
  }
  if(!threadIdx.x)entry.flags&=~Mixed;
}
// Check both symmetries over the complete staggered dependency footprint.
// Each proof is independent and compares the exact IEEE bits of every component.
__device__ void TraceMaterialAxes(const Parameters& p,const int* origin,int end,TileTrace& entry){
  if(!(entry.flags&Mixed)||entry.flags&(Source|Observation))return;
  const int first=origin[0]-2*Steps,y0=origin[1]-Steps,x0=origin[2]-Steps;
  bool columns=true,planes=true;
  for(int c=0;c<3&&(columns||planes);++c){
    const auto& field=native::FinalField(p,c+3);const auto& ph=p.phase[1];
    const auto value=[&]__device__(int linear){
      return __float_as_uint(trace_native::BlockCoefficient(ph.tables[c],ph.codes[c],linear));
    };
    bool varying_z=false,varying_xy=false;
    const int pitch=field.x*field.y,anchor=min(y0,p.physical_n[1]-1)*field.x+min(x0,p.physical_n[2]-1);
    for(int t=threadIdx.x;t<1024;t+=blockDim.x){
      const int x=min(x0+t%32,p.physical_n[2]-1),y=min(y0+t/32,p.physical_n[1]-1);
      const int line=y*field.x+x;const unsigned base=value(first*pitch+line);
      for(int z=first;z<end&&((columns&&!varying_z)||(planes&&!varying_xy));++z){
        const unsigned v=value(z*pitch+line);
        varying_z|=(v!=base);if(planes&&!varying_xy)varying_xy=(v!=value(z*pitch+anchor));
      }
    }
    columns&=!__syncthreads_or(varying_z);planes&=!__syncthreads_or(varying_xy);
  }
  if(!threadIdx.x)entry.flags|=(columns?ColumnInvariant:0)|(planes?PlaneInvariant:0);
}
template<bool Shell> __global__ void Classify(const __grid_constant__ Parameters p,
    const __grid_constant__ Tiles tiles,TileTrace* trace,int2 source_z,SourceSupport support){
  const auto tile=Locate(tiles,blockIdx.x);
  constexpr int yout=Shell?16:24;
  const int origin[]={tile.box.lo[0]+tile.z*tile.box.z_planes,tile.box.lo[1]+tile.y*yout,tile.box.lo[2]+tile.x*24};
  const int end[]={min(tile.box.hi[0],origin[0]+tile.box.z_planes)+Steps,origin[1]+yout+Steps,origin[2]+24+Steps};
  auto& entry=trace[blockIdx.x];
  if(threadIdx.x<32)ClassifyEffects<Shell>(p,tile.box,origin,end,entry,source_z,support);
  __syncthreads();
  if (support.guard && !support.cpml) {
    // A one-entry palette needs no scan. Only tiles without sources or
    // observations can reuse the upper bits of the existing trace.
    if (!threadIdx.x) {
      for (int c = 0; c < 3; ++c) entry.electric[c] = p.phase[1].tables[c][0];
      entry.flags &= ~Mixed;
      if (!(entry.flags & (Source | Observation))) entry.flags |= ReachFlags<Shell>(support, origin, end);
    }
    return;
  }
  TraceMaterial(p,origin,end,entry);
  if constexpr(!Shell){__syncthreads();TraceMaterialAxes(p,origin,end[0],entry);}
}

using native::Three;
// Each active derivative axis owns two histories per field family. On an
// edge the third axis stays in the ordinary curl and consumes no history slots.
template<int Axes> inline constexpr int ActiveAxes =
    Axes < 0 ? 3 : (Axes & 1) + ((Axes >> 1) & 1) + ((Axes >> 2) & 1);
template<bool Uniform,int Axes> inline constexpr int SharedTerms =
    Uniform ? (Axes<0?2:0) : (Axes<0?4:2);
template<int Axes> struct History { float v[Axes == 0 ? 1 : 4 * ActiveAxes<Axes>]; };

// Adapt the canonical cell trace to register-resident CPML histories. Standard
// CPML profiles come from the existing cache. Native Finish owns all additive
// sources, sparse scatters, DFT publication and volume recorder semantics.
template<int Axes,bool Core,bool Effects,bool Uniform,bool Reflecting=false>
struct WindowEnv : native::Environment<native::KernelFacts<2,true>,false,true,5,false,Axes,true> {
  using Base=native::Environment<native::KernelFacts<2,true>,false,true,5,false,Axes,true>;
  using IO=native::Environment<native::KernelFacts<2,true>,true,true,4,false,0,false,false,true>;
  bool common; const float* electric; float* history; int sample_y,sample_x;
  __device__ __forceinline__ static int Key(int slot) {
    if constexpr(Axes<=0) return slot;
    int n=(slot/6)*2*ActiveAxes<Axes>;
    #pragma unroll
    for(int t=0;t<6;++t) if(t<slot%6 && (Axes&(1<<yee::CpmlAxis(t)))) ++n;
    return n;
  }
  // Uniform tiles never fetch spatial material coefficients. Keep the
  // curl arithmetic converged, guard CPML accesses here and zero fields
  // outside their staggered support in Finish before the next phase.
  __device__ __forceinline__ bool LocalActive(int j,int z,int y,int x)const{
    if constexpr(!Core && Uniform) if(!this->Valid(j/2,z,y,x)) return false;
    return Base::LocalActive(j,z,y,x);
  }
  __device__ __forceinline__ float LoadLocal(int j,int,int,int)const{return history[Key(j)];}
  __device__ __forceinline__ void StoreLocal(int j,int,int,int,float v)const{history[Key(j)]=v;}
  __device__ __forceinline__ float Coefficient(int kind,int idx,int z,int y,int x)const {
    if(kind==1 && idx>=3 && (Uniform||common)) return electric[idx-3];
    return Base::Coefficient(kind,idx,z,Core?sample_y:y,Core?sample_x:x);
  }
  __device__ __forceinline__ float Finish(int f,int time,int z,int y,int x,float value)const {
    if constexpr(Reflecting) {
      // Only normal H and tangential E vanish on a PEC plane. Outside
      // support, the remaining values can only feed a constrained curl.
      // Loads and stores still use the full staggered support checks.
      const bool iz=unsigned(z-1)<unsigned(this->p.physical_n[0]-1);
      const bool iy=unsigned(y-1)<unsigned(this->p.physical_n[1]-1);
      const bool ix=unsigned(x-1)<unsigned(this->p.physical_n[2]-1);
      const bool free=f==0?ix:f==1?iy:f==2?iz:f==3?iy&&iz:f==4?ix&&iz:ix&&iy;
      return free?value:0.f;
    }
    if constexpr(!Core && Uniform) {
      if(!this->Valid(f,z,y,x)) return 0.f;
    }
    // A PEC shell has no histories. Constrain every intermediate Yee
    // update before injection and sample the constrained value at the wall.
    if constexpr(!Core && Axes==0) {
      using Wall=native::Environment<native::KernelFacts<2,true>,false,true,Effects?5:0,false,0,false,false,true>;
      return Wall{this->p,this->flags}.Finish(f,time,z,y,x,value);
    }
    if constexpr(Effects) return IO{this->p,this->flags}.Finish(f,time,z,y,x,value);
    return value;
  }
};

// The four XY edges of a layered slab use the full staggered support and
// CPML update, with coefficient offsets for dense, constant or shared planes.
struct SlabFields : Parameters {
  const int* offsets[6];
  int drive_lo, drive_hi;
};

// Admission excludes pre-electric sources, scattered cells and recorders.
// Both magnetic and electric drives can reach the rim of the slab. Publish
// only the owned cells, including when a source overlaps an observation.
__device__ __forceinline__ float FinishSlab(const Parameters& p, int lo, int hi, bool record,
                                           int f, int time, int z, int y, int x, float value) {
  if (z >= lo && z < hi) {
    const auto& group = p.sources[f];
    if (group.count)
      value = native::ApplyUnstagedGroup(group, *p.current_step + p.macro_step + time - 1,
                                         z, y, x, value);
  }
  if (record && z >= p.observation_origin[0] && z < p.observation_origin[0] + p.observation_nz)
    native::Observe(p, f, time, z, y, x, value);
  return value;
}

template<int Axes>
struct SlabEdge : WindowEnv<Axes,false,true,false> {
  static constexpr bool UnitDecay=false;
  const SlabFields& fields;
  const int* planes;
  __device__ __forceinline__ float Finish(int f, int time, int z, int y, int x, float value) const {
    return FinishSlab(fields, fields.drive_lo, fields.drive_hi, this->flags & Observation,
                      f, time, z, y, x, value);
  }
  __device__ __forceinline__ float Coefficient(int kind,int idx,int z,int y,int x)const {
    if(kind>=2 || idx<3)return WindowEnv<Axes,false,true,false>::Coefficient(kind,idx,z,y,x);
    const int c=idx-3;
    const auto& ph=fields.phase[1];
    const auto& f=ph.own[c];
    const int pos=planes[6*z+3*kind+c];
    return __ldg((kind?ph.source[c]:ph.decay[c])+(pos<0?~pos:pos+y*f.row+x));
  }
};

// Each Y neighbor supplies two field components. Exchange them with
// one aligned load/store per lane. X neighbors stay within a warp.
__device__ __forceinline__ void StageY(float2* frame,Three f) {
  frame[threadIdx.x]=make_float2(f.v[0],f.v[2]);
}

template<bool H,int Y,bool Support,class Env>
__device__ __forceinline__ Three Phase(Env& env,Three own,Three f,Three z_neighbor,float2* frame,
    int lane,int row,int time,int z,int y,int x) {
  constexpr int D=H?1:-1, family=H?0:1;
  const int yy=((Y&(Y-1))?min(Y-1,max(0,row+D)):((row+D)&(Y-1)))*32+lane,xx=(lane+D)&31;
  const float2 neighbor=frame[yy];
  const float xy=__shfl_sync(0xffffffffu,f.v[1],xx),xz=__shfl_sync(0xffffffffu,f.v[2],xx);
  const auto read=[&]__device__(int field,int,int dz,int dy,int dx) {
    int c=field%3;
    if((field<3)==H) return own.v[c];
    if(dz) return z_neighbor.v[c];
    if(dy) return c==0?neighbor.x:neighbor.y;
    if(dx) return c==1?xy:xz;
    return f.v[c];
  };
  return native::AdvanceThree<family,Support>(env,read,time,z,y,x);
}

struct VolumeClock {
  const int* step;
  const moving::VolumeRecording* records;
  int count, offset;

  __device__ __forceinline__ unsigned ActiveEffects(unsigned flags) const {
    if(!(flags&Volume) || (flags&Observation)) return flags;
    const int first=*step+offset, last=first+Steps;
    for(int i=0;i<count;++i) {
      const int interval=records[i].interval, frame=first/interval;
      if(frame<last/interval && frame<records[i].capacity) return flags|Observation;
    }
    return flags;
  }
};
// A full-volume recorder touches every tile only in windows that end a frame.
// The device clock follows the resident checkpoint across captured launches.
__host__ __device__ inline VolumeClock MakeVolumeClock(const Parameters& p,int phase) {
  return {p.current_step,p.volumes,p.volume_offsets[6],p.macro_step+phase};
}
struct BulkGeometry {
 int3 bounds;  // Lowest and highest source Z, then the field guard.
 VolumeClock clock;
 const float* input[6];float* output[6];
 const float* table[3];const uint32_t* code[3];
 float hscale,hm,em;int nx,ny;
};
inline bool CompactLayout(const Parameters&p,BulkGeometry&g){
 g.nx=p.physical_n[2];g.ny=p.physical_n[1];g.hm=p.phase[0].inv;g.em=p.phase[1].inv;g.hscale=p.h_source;
 for(int c=0;c<6;++c){
  const auto&in=native::InitialField(p,c);const auto&out=native::FinalField(p,c);
  if(in.row!=in.x||in.plane!=in.y*in.x||out.row!=in.row||out.plane!=in.plane)return false;
  g.input[c]=in.data;g.output[c]=out.data;
  if(c<3){g.table[c]=p.phase[1].tables[c];g.code[c]=p.phase[1].codes[c];}
 }
 return true;
}
// Six staggered arrays share four physical offsets. The prepared descriptor
// proves these pitches before the compact path can use them.
struct NativeIndices {
 int i[4];
 __device__ static __forceinline__ NativeIndices at(int z,int y,int x,int ny,int nx){
  const int line=z*ny+y,base=line*nx+x;
  return {{base,base+line,base+z*nx,base+line+z*(nx+1)}};
 }
 template<int C>__device__ __forceinline__ int field()const{
  return i[C==0||C==4?1:C==1||C==3?2:C==2?0:3];
 }
};
struct InteriorCoefficients {
 static constexpr bool UnitDecay=true;
 float h,inv[2]; Three e;
 __device__ __forceinline__ bool LocalActive(int,int,int,int)const{return false;}
 __device__ __forceinline__ float LoadLocal(int,int,int,int)const{return 0.f;}
 __device__ __forceinline__ void StoreLocal(int,int,int,int,float)const{}
 __device__ __forceinline__ float PreElectric(int,int,int,int,int,float value)const{return value;}
 __device__ __forceinline__ float Finish(int,int,int,int,int,float value)const{return value;}
 __device__ __forceinline__ float Coefficient(int kind,int field,int,int,int)const{
  return kind!=1?1.f:field<3?h:e.v[field-3];
 }
 __device__ __forceinline__ float Difference(int family,int,int,int,int,int,float center,float adjacent)const{
  return yee::ScaleYeeDifference(family?__fsub_rn(center,adjacent):__fsub_rn(adjacent,center),inv[family]);
 }
};
template<int C>__device__ __forceinline__ float material(const BulkGeometry&g,const NativeIndices&i){
 return trace_native::BlockCoefficient(g.table[C],g.code[C],i.template field<C+3>());
}

template<int Y,int Axes,bool Core,bool Effects,bool Uniform,bool Planar=false,bool Reflecting=false,class Fields>
__device__ __forceinline__ void Window(const Fields&p,Tile t,unsigned flags,int phase,
    float2 (*frame)[Y*32],const float* profiles,float* shared_history,const float* electric,
    const int* planes=nullptr) {
  int lane=threadIdx.x&31,row=threadIdx.x>>5;
  // The number of owned rows and columns excludes the dependency halo.
  constexpr int span=std::is_same_v<Fields,SlabFields> ? SlabSteps : Steps;
  constexpr int rows=Y-2*span, columns=32-2*span;
  int x=t.box.lo[2]+t.x*columns-span+lane,y=t.box.lo[1]+t.y*rows-span+row;
  int start=t.box.lo[0]+t.z*t.box.z_planes,end=min(start+t.box.z_planes,t.box.hi[0]);
  constexpr bool compact=std::is_same_v<Fields,BulkGeometry>;
  int sx=x,sy=y;
  if constexpr(compact) {sx=min(x,p.nx-1);sy=min(y,p.ny-1);}
  else if constexpr(Core) {sx=min(x,p.physical_n[2]-1);sy=min(y,p.physical_n[1]-1);}

  const bool owner=lane>=span&&lane<columns+span&&row>=span&&row<rows+span&&x<t.box.hi[2]&&y<t.box.hi[1];
  auto env=[&](){
    if constexpr(compact) return InteriorCoefficients{p.hscale,{p.hm,p.em},{}};
    else if constexpr(std::is_same_v<Fields,SlabFields>)
      return SlabEdge<Axes>{{{p,uint8_t(flags&31),profiles},false,nullptr,nullptr,sy,sx},p,planes};
    else return WindowEnv<Axes,Core,Effects,Uniform,Reflecting>{{p,uint8_t(flags&31),profiles},!(flags&Mixed),electric,nullptr,sy,sx};
  }();

  if constexpr(compact&&Uniform){
    if(flags&ColumnInvariant){const auto i=NativeIndices::at(start,sy,sx,p.ny,p.nx);
      env.e={{material<0>(p,i),material<1>(p,i),material<2>(p,i)}};}
    else env.e={{electric[0],electric[1],electric[2]}};
  }
  // The classifier proved equality across this whole footprint on each z plane.
  if constexpr(Planar){
    const int i=threadIdx.x;
    if(i<end-start+3*span){
      const auto at=NativeIndices::at(start-2*span+i,
          min(t.box.lo[1]+t.y*(Y-2*span)-span,p.ny-1),
          min(t.box.lo[2]+t.x*24-span,p.nx-1),p.ny,p.nx);
      shared_history[3*i]=material<0>(p,at);shared_history[3*i+1]=material<1>(p,at);
      shared_history[3*i+2]=material<2>(p,at);
    }
    __syncthreads();
  }
  Three e[span]{},h[span+1]{};
  // On the compact interior path the next plane's E input can also be
  // published by the last step. Prime its first (zero) input once.
  constexpr bool paired = Uniform && (compact || !Core);
  constexpr bool across_planes = (compact || Reflecting) && Uniform;
  static_assert(span%2==0);
  if constexpr(across_planes) {
    StageY(frame[0],e[0]);
    __syncthreads();
  }
  History<Axes> saved[span]{};
  // Uniform faces and edges can keep all histories in registers.
  // Corners have a third derivative axis and still need shared storage.
  constexpr int spilled=SharedTerms<Uniform,Axes>;
  if constexpr(Axes!=0) {
    #pragma unroll
    for(int i=0;i<span*spilled;++i) shared_history[i*Y*32+threadIdx.x]=0.f;
  }

  // The pipeline starts at zero, including the halo below the low Z wall.
  for(int z=max(0,start-span);z<end+span;++z) {
    Three en,hn; History<Axes> next{};
    if constexpr(compact) {
      const auto i=NativeIndices::at(z,sy,sx,p.ny,p.nx);
      hn={{p.input[0][i.template field<0>()],p.input[1][i.template field<1>()],p.input[2][i.template field<2>()]}};
      en={{p.input[3][i.template field<3>()],p.input[4][i.template field<4>()],p.input[5][i.template field<5>()]}};
    } else {
      const auto packet=native::LoadPacket<Axes,Core>(p,z,sy,sx);
      hn=packet.magnetic;en=packet.electric;
    }
    if constexpr(Axes!=0) {
      #pragma unroll
      for(int j=0;j<12;++j) if(env.Valid(j/2,z,y,x)&&env.LocalActive(j,z,y,x))
        next.v[env.Key(j)]=env.Base::LoadLocal(j,z,y,x);
    }
    #pragma unroll
    for(int step=0;step<span;++step) {
      const int target=z-step-1,time=phase+step+1;
      History<Axes> state{};
      if constexpr(Axes!=0) {
        #pragma unroll
        for(int j=0;j<int(sizeof(state.v)/sizeof(float));++j)
          state.v[j]=j<spilled?shared_history[(step*spilled+j)*Y*32+threadIdx.x]:saved[step].v[j];
      }
      if constexpr(compact) {
        if constexpr(Planar){ int i=3*(target-start+2*span);env.e={{shared_history[i],shared_history[i+1],shared_history[i+2]}};}
        else if constexpr(!Uniform) {const auto i=NativeIndices::at(target,sy,sx,p.ny,p.nx);
          env.e={{material<0>(p,i),material<1>(p,i),material<2>(p,i)}};}
      }else env.history=state.v;
      if constexpr(Effects){
        const unsigned width=(flags>>SourceWidthShift)&3u, first=(flags>>SourceStartShift)&SourceResidueMask;
        const bool current=!width || ((unsigned(target)-first)&SourceResidueMask)<width;
        env.flags=uint8_t((flags&(62^Source))|(current?(flags&Source):0)|((flags&Observation)&&owner&&target>=start&&target<end));
      }
      // The low E plane drives both curls. The high E plane supplies the
      // forward Z difference. Pipeline registers retain the uninjected values.
      auto local_e=e[step], upper_e=en;
      if constexpr(Effects && !std::is_same_v<Fields,SlabFields>) if(p.pre_e_mask && (env.flags&Source)) {
        typename WindowEnv<Axes,Core,Effects,Uniform>::IO io{p,uint8_t(flags)};
        #pragma unroll
        for(int c=0;c<3;++c) {
          local_e.v[c]=io.PreElectric(3+c,time,target,y,x,local_e.v[c]);
          upper_e.v[c]=io.PreElectric(3+c,time,target+1,y,x,upper_e.v[c]);
        }
      }
      constexpr bool check_support = !Core && !Uniform;

      // H only needs the low E plane from neighboring rows. Publish
      // the next step's low E alongside this H and use a single barrier
      // for both. Alternate frame pairs to protect unfinished readers.
      // Source tiles must first apply their time-dependent injection.
      const int slot=paired?2*(step&1):0;
      if(!paired || (!across_planes && step==0)) {
        StageY(frame[slot],local_e);
        __syncthreads();
      }
      auto hnew=Phase<true,Y,check_support>(env,h[step],local_e,upper_e,frame[slot],lane,row,time,target,y,x);
      if(paired && (across_planes || step+1<span))
        StageY(frame[2-slot],e[(step+1)%span]);
      StageY(frame[slot+1],hnew);
      __syncthreads();
      auto enew=Phase<false,Y,check_support>(env,local_e,hnew,h[step+1],frame[slot+1],lane,row,time,target,y,x);
      e[step]=en; h[step]=hn; en=enew; hn=hnew;
      if constexpr(Axes!=0) {
        #pragma unroll
        for(int j=0;j<int(sizeof(state.v)/sizeof(float));++j) {
          if(j<spilled) shared_history[(step*spilled+j)*Y*32+threadIdx.x]=next.v[j];
          else saved[step].v[j]=next.v[j];
        }
        next=state;
      }
    }
    if(z>=start+span && owner) {
      const int target=z-span;
      if constexpr(compact) {
        const auto i=NativeIndices::at(target,sy,sx,p.ny,p.nx);
        p.output[0][i.template field<0>()]=hn.v[0]; p.output[1][i.template field<1>()]=hn.v[1]; p.output[2][i.template field<2>()]=hn.v[2];
        p.output[3][i.template field<3>()]=en.v[0]; p.output[4][i.template field<4>()]=en.v[1]; p.output[5][i.template field<5>()]=en.v[2];
      } else native::StorePacket<Axes,Core>(p,target,y,x,0,hn,en);
      if constexpr(Axes!=0) {
        #pragma unroll
        for(int j=0;j<12;++j) if(env.Valid(j/2,target,y,x)&&env.LocalActive(j,target,y,x))
          env.Base::StoreLocal(j,target,y,x,next.v[env.Key(j)]);
      }
    }
    h[span]=hn;
  }
}

// Read the live clock so replaying a captured graph advances the front.
__device__ __forceinline__ bool Unreached(unsigned flags, VolumeClock clock, bool opposite = false) {
  const int shift = 10 + ReachBits * (((clock.offset / Steps) & 1) ^ int(opposite));
  const int distance = ((flags >> shift) & ReachMask) * Steps;
  return distance > *clock.step + clock.offset + Steps;
}

// Both directional bounds include the nominal output tile. When
// only the shifted destination may be nonzero, retire its old values
// without evaluating a zero stencil. CPML histories stay on their
// original path, since opposite faces may alias one packed bank.
template<class Geometry>
__device__ __forceinline__ void ClearTile(const Geometry& g, Tile t) {
  constexpr bool core = std::is_same_v<Geometry, BulkGeometry>;
  constexpr int rows = core ? 24 : 16;
  const int lane = threadIdx.x % 32, row = threadIdx.x / 32;
  const int x = t.box.lo[2] + t.x * 24 + lane;
  const int y = t.box.lo[1] + t.y * rows + row;
  if (lane >= 24 || row >= rows || x >= t.box.hi[2] || y >= t.box.hi[1]) return;
  const int start = t.box.lo[0] + t.z * t.box.z_planes;
  const int end = min(start + t.box.z_planes, t.box.hi[0]);
  for (int z = start; z < end; ++z) {
    if constexpr (core) {
      const auto i = NativeIndices::at(z, y, x, g.ny, g.nx);
      g.output[0][i.field<0>()] = 0.f;
      g.output[1][i.field<1>()] = 0.f;
      g.output[2][i.field<2>()] = 0.f;
      g.output[3][i.field<3>()] = 0.f;
      g.output[4][i.field<4>()] = 0.f;
      g.output[5][i.field<5>()] = 0.f;
    } else {
      native::StorePacket<0, false>(g, z, y, x, 0, Three{}, Three{});
    }
  }
}

// A dedicated launch keeps the CPML history and profile registers out of
// the uniform, source-free reflecting faces.
template<bool Bounded>
__global__ __launch_bounds__(768) void AdvancePec(const __grid_constant__ Parameters p,
    const __grid_constant__ Tiles tiles,int phase,const TileTrace* mask) {
  const int tile=blockIdx.x;
  const unsigned flags=MakeVolumeClock(p,phase).ActiveEffects(mask[tile].flags);
  if(flags&(Source|Observation|Mixed))return;
  if constexpr (Bounded) {
    const auto clock = MakeVolumeClock(p, phase);
    if (Unreached(flags, clock)) return;
    if (Unreached(flags, clock, true)) {
      ClearTile(p, Locate(tiles, tile));
      return;
    }
  }
  __shared__ float2 frame[4][24*32];
  Window<24,0,false,false,true,false,true>(p,Locate(tiles,tile),flags,phase,frame,nullptr,nullptr,mask[tile].electric);
}

template<int Y,bool Core,bool Effects,bool Uniform,bool Multi=false,bool Bounded=false>
__global__ __launch_bounds__(32*Y,1) void Advance(const __grid_constant__ Parameters p,
    const __grid_constant__ Tiles tiles,int phase,const TileTrace* mask, int first = 0) {
  constexpr int split=(Core?24:16)/(Y-2*Steps);
  const int tile = first + blockIdx.x / split;
  const unsigned flags = MakeVolumeClock(p,phase).ActiveEffects(mask[tile].flags);
  const int axes = (flags >> 1) & 7;
  if(bool(flags&(Source|Observation))!=Effects) return;
  if constexpr(!Effects) {if(bool(flags&Mixed)==Uniform) return;}
  if constexpr(!Core) {if(bool(axes&(axes-1))!=Multi) return;}
  if constexpr (Bounded) {
    if (Unreached(flags, MakeVolumeClock(p, phase))) return;
  }
  const float* electric=mask[tile].electric;
  auto t=Locate(tiles,tile);
  t.y=t.y*split+blockIdx.x%split;
  if(t.y*(Y-2*Steps)>=t.box.hi[1]-t.box.lo[1]) return;
  __shared__ float2 frame[Uniform && !Core?4:2][Y*32];
  if constexpr(Core) {
    Window<Y,0,true,Effects,Uniform>(p,t,flags,phase,frame,nullptr,nullptr,electric);
  } else {
    constexpr int terms=SharedTerms<Uniform,Multi?-1:1>;
    __shared__ float profiles[864],histories[terms?terms*Steps*Y*32:1];
    if(axes) {
      native::StageIndependentCpmlProfiles<32*Y>(p,profiles,axes);
      __syncthreads();
    }
    if constexpr(Multi) {
      switch(axes) {
        case 3: Window<Y,3,false,Effects,Uniform>(p,t,flags,phase,frame,profiles,histories,electric);break;
        case 5: Window<Y,5,false,Effects,Uniform>(p,t,flags,phase,frame,profiles,histories,electric);break;
        case 6: Window<Y,6,false,Effects,Uniform>(p,t,flags,phase,frame,profiles,histories,electric);break;
        default: Window<Y,-1,false,Effects,Uniform>(p,t,flags,phase,frame,profiles,histories,electric);break;
      }
    } else {
      switch(axes) {
        case 0: Window<Y,0,false,Effects,Uniform>(p,t,flags,phase,frame,profiles,histories,electric);break;
        case 1: Window<Y,1,false,Effects,Uniform>(p,t,flags,phase,frame,profiles,histories,electric);break;
        case 2: Window<Y,2,false,Effects,Uniform>(p,t,flags,phase,frame,profiles,histories,electric);break;
        default: Window<Y,4,false,Effects,Uniform>(p,t,flags,phase,frame,profiles,histories,electric);break;
      }
    }
  }
}

inline cudaError_t Prepare(cudaStream_t stream,const Parameters&p,const Band& b,uint8_t* plan_masks,SourceSupport support) {
  auto* masks=reinterpret_cast<TileTrace*>(plan_masks+b.offset);
  const int2 source_z=make_int2(b.source_z[0],b.source_z[1]);
  if(b.core.size()) Classify<false><<<b.core.size(),128,0,stream>>>(p,b.core,masks,source_z,support);
  if(b.shell.size()) Classify<true><<<b.shell.size(),128,0,stream>>>(p,b.shell,masks+b.core.size(),source_z,support);
  return cudaGetLastError();
}

template<bool Uniform, bool Bounded=false>
__global__ __launch_bounds__(1024) void BulkRoll(const __grid_constant__ BulkGeometry g,
    Box box,const TileTrace* mask) {
  const int id=(blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x, flags=g.clock.ActiveEffects(mask[id].flags);
  if((flags&(Source|Observation)) || bool((flags&Mixed)&&!(flags&ColumnInvariant))==Uniform) return;
  __shared__ float2 frame[Uniform?4:2][32*32];
  const float* electric=mask[id].electric;
  Tile t{box,int(blockIdx.x),int(blockIdx.y),int(blockIdx.z)};
  if constexpr (Bounded) {
    // Shape and source coordinates are below INT32_MAX / 4. Saturate
    // long simulations once every site is inside this bound.
    const int through = min(*g.clock.step + g.clock.offset + Steps, INT32_MAX / 2);
    const int up = ((flags >> 10) & ReachMask) * Steps;
    const int down = ((flags >> (10 + ReachBits)) & ReachMask) * Steps;
    if (max(up, down) > through) return;
    const int start = t.box.lo[0] + t.z * t.box.z_planes;
    const int end = min(start + t.box.z_planes, t.box.hi[0]);
    // After accounting for the XY distances, the remaining positive
    // and negative steps bound the half-open interval [low, high).
    const int low = g.bounds.x - (through - down);
    const int high = g.bounds.y + 1 + (through - up);
    const bool reverse = (g.clock.offset / Steps) & 1;
    t.z = 0;
    // A forward store at z overwrites z-guard, a reverse store
    // overwrites z+guard. Clear only the clipped portion whose old
    // data may be live. The active portion still reads its full halo.
    const int a = reverse ? max(start, low - g.bounds.z) : max(start, high);
    const int b = reverse ? min(end, low) : min(end, high + g.bounds.z);
    if (a < b) {
      t.box.lo[0] = a;
      t.box.hi[0] = b;
      ClearTile(g, t);
    }
    t.box.lo[0] = max(start, low);
    t.box.hi[0] = min(end, high);
    if (t.box.lo[0] >= t.box.hi[0]) return;
  }
  if constexpr(!Uniform){
    if(flags&PlaneInvariant){
      __shared__ float profile[3*(MaxZPlanes+3*Steps)];
      Window<32,0,true,false,false,true>(g,t,flags,0,frame,nullptr,profile,electric);
      return;
    }
  }
  Window<32,0,true,false,Uniform>(g,t,flags,0,frame,nullptr,nullptr,electric);
}

#include "stencils/layered_slab.cuh"

// Each face tile spans sixteen output rows. Edge and corner kernels
// split it between two blocks to leave space for the extra histories.
template<bool Multi>
inline void LaunchBoundary(cudaStream_t stream, const Parameters& p, const Tiles& tiles,
                           int phase, const TileTrace* mask, const TileClasses& work) {
  constexpr int split = Multi ? 2 : 1, Y = Multi ? 16 : 24;
  if (work.uniform.size())
    Advance<Y,false,false,true,Multi,true><<<work.uniform.size()*split,32*Y,0,stream>>>(
        p,tiles,phase,mask,work.uniform.first);
  if (work.mixed.size())
    Advance<Y,false,false,false,Multi,true><<<work.mixed.size()*split,32*Y,0,stream>>>(
        p,tiles,phase,mask,work.mixed.first);
  if (work.effects.size())
    Advance<16,false,true,false,Multi><<<work.effects.size()*2,512,0,stream>>>(
        p,tiles,phase,mask,work.effects.first);
}

inline cudaError_t Launch(cudaStream_t stream,const Parameters&p,const Band& b,int phase,const uint8_t* plan_masks,SourceSupport support) {
  // ClassifyEffects uses the same Z halo. Pre-electric sites also use
  // coarse tile flags, so keep their effect launches on every band.
  const bool pec = support.guard && !support.cpml;
  const bool sources = !pec || p.pre_e_mask ||
      (b.first-Steps<=support.high[0] && b.end+Steps>support.low[0]);
  const int c=b.core.size(),s=b.shell.size(); const auto* m=reinterpret_cast<const TileTrace*>(plan_masks+b.offset);
  if(c) {
    BulkGeometry geom;
    if(CompactLayout(p,geom)) {
      geom.clock=MakeVolumeClock(p,phase);
      geom.bounds = make_int3(support.low[0], support.high[0], support.guard);
      const auto& box=b.core.boxes[0];
      dim3 grid(b.core.nx[0],b.core.ny[0],1+(box.hi[0]-box.lo[0]-1)/box.z_planes);
      if (support.guard) {
        if (pec || b.core_work.uniform.size())
          BulkRoll<true,true><<<grid,1024,0,stream>>>(geom,box,m);
        if (support.cpml && b.core_work.mixed.size())
          BulkRoll<false,true><<<grid,1024,0,stream>>>(geom,box,m);
      } else {
        BulkRoll<true><<<grid,1024,0,stream>>>(geom,box,m);
        BulkRoll<false><<<grid,1024,0,stream>>>(geom,box,m);
      }
    } else {
      Advance<32,true,false,true><<<c,1024,0,stream>>>(p,b.core,phase,m);
      Advance<32,true,false,false><<<c,1024,0,stream>>>(p,b.core,phase,m);
    }
    if (support.cpml || support.pec_monitor) {
      const auto& range = b.core_work.effects;
      if (range.size())
        Advance<16,true,true,false><<<range.size()*3,512,0,stream>>>(p,b.core,phase,m,range.first);
    } else if(sources)Advance<16,true,true,false><<<c*3,512,0,stream>>>(p,b.core,phase,m);
  }
  if(s) {
    m+=c;
    if (support.cpml) {
      LaunchBoundary<false>(stream,p,b.shell,phase,m,b.face_work);
      LaunchBoundary<true>(stream,p,b.shell,phase,m,b.edge_work);
      return cudaGetLastError();
    }
    if(pec)AdvancePec<true><<<s,768,0,stream>>>(p,b.shell,phase,m);
    else if(p.phase[0].metallic_edges)AdvancePec<false><<<s,768,0,stream>>>(p,b.shell,phase,m);
    else Advance<24,false,false,true><<<s,768,0,stream>>>(p,b.shell,phase,m);
    if(!pec)Advance<24,false,false,false><<<s,768,0,stream>>>(p,b.shell,phase,m);
    if (support.pec_monitor) {
      // PEC has no CPML axes, so every shell tile is in face_work.
      // Source and DFT tiles always execute, even on an untouched plane.
      const auto& range = b.face_work.effects;
      if (range.size())
        Advance<16,false,true,false><<<range.size()*2,512,0,stream>>>(p,b.shell,phase,m,range.first);
    } else if(sources)Advance<16,false,true,false><<<s*2,512,0,stream>>>(p,b.shell,phase,m);
    if(pec)return cudaGetLastError();
    Advance<16,false,false,true,true><<<s*2,512,0,stream>>>(p,b.shell,phase,m);
    Advance<16,false,false,false,true><<<s*2,512,0,stream>>>(p,b.shell,phase,m);
    Advance<16,false,true,false,true><<<s*2,512,0,stream>>>(p,b.shell,phase,m);
  }
  return cudaGetLastError();
}
#endif
}  // namespace beamz::cuda::rolling
