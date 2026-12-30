// Shared bounded temporal CUDA engine. Shapes and source topology are captured
// descriptor facts; no benchmark dimensions, source masks or term counts select code.
#pragma once
#ifndef BEAMZ_CUDA_NATIVE_MOVING_PARALLEL_POLICIES
#define BEAMZ_CUDA_NATIVE_MOVING_PARALLEL_POLICIES 0
#endif
#ifndef BEAMZ_CUDA_NATIVE_MOVING_POLICIES
#define BEAMZ_CUDA_NATIVE_MOVING_POLICIES 0
#endif
#include "native_moving.h"
#include "temporal/stencils/compact_full_edge.cuh"
#include "cell.cuh"
#include <algorithm>
#include <cmath>
#include <limits>
#ifndef BEAMZ_NATIVE_ASYMMETRIC_SWIZZLE
#define BEAMZ_NATIVE_ASYMMETRIC_SWIZZLE 0
#endif
namespace beamz::cuda::moving_native {
using trace_native::Contains;
using trace_native::InitialField;
using trace_native::FinalField;
using trace_native::KernelFacts;
using trace_native::Source;
constexpr int BZ=7,BY=15,BX=31,CZ=8,CY=16,CX=32;
constexpr int PAD=CZ*CY*CX,SurfacePoints=beamz::cuda::moving::kTrailSurfacePoints;
constexpr int LowXPoints=BZ*BY;
constexpr size_t SharedBytes=3ULL*PAD*sizeof(float)+16*sizeof(size_t)+3*sizeof(int)+6ULL*LowXPoints*sizeof(float);
constexpr size_t ProfileCachedSharedBytes=SharedBytes+864ULL*sizeof(float);
static_assert(SharedBytes==51812&&ProfileCachedSharedBytes==55268,"Exact appended profile layout");
enum GeneralEffect : unsigned {
 WideBoundary=1, GeneralSource=2, DenseMaterial=4, VolumeOutput=8,
};
struct Parameters {
 MstepCompactEdgeView phase[2];Source sources[6],pre_e[3];
 const int32_t* current_step;
 const beamz::cuda::moving::Scatter* scatters;
 int scatter_offsets[10];
 const beamz::cuda::moving::VolumeRecording* volumes;
 int volume_offsets[7];
 unsigned pre_e_mask;
 unsigned general_effects;
 beamz::cuda::deep::Observation observation;
 const int32_t* observation_tiles;const int32_t* observation_leaf;
 int observation_ny,observation_nx,observation_nz,observation_origin[3];
 const int32_t* slots;const int32_t* face_lines;const uint8_t* flags;float* trails;
 uint64_t* owner_tags;const uint32_t* epoch;int32_t* bad;
 int nz,ny,nx,frontier,macro_step,macro_level_stride;int physical_n[3];float h_source;float common_e[3];int raw_slots=3;int source_wave_count=0;int source_wave_offsets[6]{};
 int material_layout,depth;
 bool isotropic_h;
};
__device__ __forceinline__ int PhysicalTileID(const Parameters&p,int encoded){return encoded%(p.nz*p.ny*p.nx);}
__device__ __forceinline__ int MacroIndex(const Parameters&p,int encoded){return encoded/(p.nz*p.ny*p.nx);}

__device__ __forceinline__ int Slot(int z,int y,int x){
 z&=CZ-1;y&=15;x&=31;
#if BEAMZ_NATIVE_ASYMMETRIC_SWIZZLE
 x^=y|((z&1)<<4);
#endif
 return (z*CY+y)*CX+x;
}
__host__ __device__ __forceinline__ int Surface(int z,int y,int x){
 if(z==BZ-1)return y*CX+x;
 if(y==BY-1)return BY*CX+z*CX+x;
 if(x==BX-1)return BY*CX+(BZ-1)*CX+z*CY+y;
 return -1;
}
__device__ __forceinline__ const MstepCompactField& MacroFinalField(const Parameters&p,int field,int bank){return (bank&1)?InitialField(p,field):FinalField(p,field);}
struct Three {float v[3];};
struct FieldPacket {Three magnetic,electric;};
template<int Axes=-1,bool Safe=false>__device__ __forceinline__ float Initial(const Parameters&p,int field,int z,int y,int x,int bank=0){
 const auto&f=(bank&1)?FinalField(p,field):InitialField(p,field);
 return Safe||Contains<Axes>(f,z,y,x)?__ldcg(f.data+z*f.plane+y*f.row+x):0.f;
}
template<int Axes,bool Safe=false>
__device__ __forceinline__ FieldPacket LoadPacket(const Parameters&p,int z,int y,int x,int bank=0){
 FieldPacket packet;
 #pragma unroll
 for(int component=0;component<3;++component){
  packet.magnetic.v[component]=Initial<Axes,Safe>(p,component,z,y,x,bank);
  packet.electric.v[component]=Initial<Axes,Safe>(p,component+3,z,y,x,bank);
 }
 return packet;
}
template<int Axes,bool Safe=false>
__device__ __forceinline__ void StorePacket(const Parameters&p,int z,int y,int x,int bank,const Three& magnetic,const Three& electric){
 #pragma unroll
 for(int component=0;component<3;++component){
  const auto&hf=MacroFinalField(p,component,bank);
  const auto&ef=MacroFinalField(p,component+3,bank);
  if(Safe||Contains<Axes>(hf,z,y,x))hf.data[z*hf.plane+y*hf.row+x]=magnetic.v[component];
  if(Safe||Contains<Axes>(ef,z,y,x))ef.data[z*ef.plane+y*ef.row+x]=electric.v[component];
 }
}
__device__ __forceinline__ void Observe(const Parameters&p,int field,int version,int z,int y,int x,float value){
 const auto&o=p.observation;if(!o.values)return;
#if BEAMZ_CUDA_NATIVE_SPARSE_OBSERVATION
 const int iz=z-p.observation_origin[0],iy=(y>>3)-p.observation_origin[1],ix=(x>>4)-p.observation_origin[2];
 if(unsigned(iz)>=unsigned(p.observation_nz)||unsigned(iy)>=unsigned(p.observation_ny)||unsigned(ix)>=unsigned(p.observation_nx))return;
 const int tile=(iz*p.observation_ny+iy)*p.observation_nx+ix;
 const int encoded=__ldg(p.observation_tiles+tile);
 if(encoded<0||!(encoded&(1u<<field)))return;
 const int slot=encoded>>6;
 const uint64_t row=__ldg(reinterpret_cast<const uint64_t*>(p.observation_leaf)+size_t(slot)*48+field*8+(y&7));
 const unsigned mask=unsigned(row&65535u),column=x&15,bit=1u<<column;
 if(mask&bit){const int raw=int(row>>16)+__popc(mask&(bit-1));o.values[size_t(version-1)*o.key_count+raw]=value;}
#else
 if(z<0||y<0||x<0||z>=o.mask_nz||y>=o.mask_ny||x>=o.mask_nx)return;
 const int cell=(z*o.mask_ny+y)*o.mask_nx+x;
 const uint32_t word=__ldg(o.publication_words+(cell>>2));
 if(!((word>>(8*(cell&3)))&(1u<<field)))return;
 const auto&f=FinalField(p,field);
 const int64_t key=o.field_base[field]+(static_cast<int64_t>(z)*f.y+y)*f.x+x;
 int lo=0,hi=o.key_count;while(lo<hi){const int middle=(lo+hi)/2;if(o.keys[middle]<key)lo=middle+1;else hi=middle;}
 if(lo<o.key_count&&o.keys[lo]==key)o.values[static_cast<size_t>(version-1)*o.key_count+lo]=value;
#endif
}

static __device__ __noinline__ void RecordVolume(const Parameters&p,int field,int offset,int version,
                                          int z,int y,int x,float value){
 const int start=*p.current_step, step=start+p.macro_step+offset+version;
 const auto& f=FinalField(p,field);
 const int point=(z*f.y+y)*f.x+x;
 for(int i=p.volume_offsets[field];i<p.volume_offsets[field+1];++i){
  const auto& record=p.volumes[i];
  const int frame=step/record.interval;
  if(step%record.interval==0&&frame<=record.capacity)
   record.frames[size_t(frame-start/record.interval-1)*record.points+point]=value*record.sign;
 }
}

template<int Threads>__device__ __forceinline__ void StageIndependentCpmlProfiles(const Parameters&p,float*profiles,int axes){
 if(threadIdx.x<Threads)for(int i=threadIdx.x;i<864;i+=Threads){
  const int profile=i/24,packed=i%24,slot=profile/3,kind=profile%3;
  if(!(axes&(1<<beamz::cuda::yee::CpmlAxis(slot%6))))continue;
  const auto&psi=p.phase[slot/6].psi[slot%6];
  const float*input=kind==0?psi.a:kind==1?psi.b:psi.inv;
  profiles[i]=__ldg(input+packed);
 }
}

// Source waveform indices depend on time/contributor, never spatial cell.
__device__ __forceinline__ void StageSourceWaves(const Parameters&p,int step_offset,float*stage){
 #pragma unroll
 for(int field=0;field<6;++field){const auto&s=p.sources[field];
  for(int i=threadIdx.x;i<s.count*p.depth;i+=1024){const int source=i/p.depth,version=i%p.depth;
   int time=*s.current_step+p.macro_step+step_offset+version;time=max(0,min(time,s.ntime-1));
   stage[(p.source_wave_offsets[field]+source)*p.depth+version]=__ldg(s.waveforms+source*s.ntime+time);
  }
 }
}

static __device__ __noinline__ float ApplySparse(const beamz::cuda::moving::Scatter* sources,
    int first,int last,int index,int time,float value) {
 for(int s=first;s<last;++s){
  const auto& source=sources[s];
  int low=0,high=source.count;
  while(low<high){const int mid=low+(high-low)/2;if(source.indices[mid]<index)low=mid+1;else high=mid;}
  if(low==source.count||source.indices[low]!=index)continue;
  const float amp=source.waveform[min(time,source.samples-1)];
  value=dispatch::ScatterContributions(value,low,amp,source.ends,source.coefficients);
 }
 return value;
}

static __device__ __noinline__ float ApplyUnstagedGroup(const Source& source,int time,
    int z,int y,int x,float value) {
 const int volume=source.nz*source.ny*source.nx;
 time=min(time,source.ntime-1);
 for(int s=0;s<source.count;++s){
  const int start=source.coincident?0:3*s;
  const int64_t sz=int64_t(z)-source.starts[start],sy=int64_t(y)-source.starts[start+1],sx=int64_t(x)-source.starts[start+2];
  if(sz<0||sy<0||sx<0||sz>=source.nz||sy>=source.ny||sx>=source.nx)continue;
  const int spatial=(int(sz)*source.ny+int(sy))*source.nx+int(sx);
  const float a=source.coefficients[s*volume+spatial],b=source.waveforms[s*source.ntime+time];
  value=(source.count==1||source.disjoint)?__fmaf_rn(a,b,value):__fadd_rn(value,__fmul_rn(a,b));
 }
 return value;
}

// Fast is admitted only for source/CPML/observation/native-wall-free OWNED
// trajectories. Startup field reads always retain real support checks.
template<class Cell, bool SupportSafe, bool HasSources, bool HasObserve, bool StagedSources, bool General>
struct MovingCell : Cell {
 using Cell::p;
 using Cell::flags;
 int step_offset=0,raw_step_offset=0;
 const float* source_waves=nullptr;
 __device__ __forceinline__ float Sparse(int group,int field,int time,int z,int y,int x,float value)const{
  const int first=p.scatter_offsets[group],last=p.scatter_offsets[group+1];
  if(first==last)return value;
  const auto& f=FinalField(p,field);
  return ApplySparse(p.scatters,first,last,(z*f.y+y)*f.x+x,time,value);
 }
 __device__ __forceinline__ float PreElectric(int field,int version,int z,int y,int x,float value)const{
  if constexpr(General&&HasSources){
   if(field>=3&&(p.pre_e_mask&(1u<<(field-3)))&&(flags&beamz::cuda::moving::kMayHaveSources)
      &&Contains(FinalField(p,field),z,y,x)){
    const int time=*p.current_step+p.macro_step+step_offset+version-1;
    value=ApplyUnstagedGroup(p.pre_e[field-3],time,z,y,x,value);
    return Sparse(field-3,field,time,z,y,x,value);
   }
  }
  return value;
 }
 __device__ __forceinline__ float Finish(int field,int version,int z,int y,int x,float value)const{
  bool constrained=false;
  if constexpr(General&&!SupportSafe){
   const int metallic=p.phase[field/3].metallic_edges;
   if(metallic){
    const auto&f=FinalField(p,field);
    const int dims[3]{f.z,f.y,f.x};
    constrained=beamz::cuda::yee::PecConstrained(dims,field/3,field%3,metallic,z,y,x);
    if(constrained)value=0.f;
   }
  }
  if constexpr(HasSources||HasObserve){
   if constexpr(HasSources)if(!constrained&&(flags&beamz::cuda::moving::kMayHaveSources)){
    const auto&s=p.sources[field];
    if(s.count&&(!General||s.count==1||s.coincident)){
     value=Cell::template Finish<StagedSources>(field,version,z,y,x,value,step_offset,source_waves);
    }else if constexpr(General){
     if(s.count)value=ApplyUnstagedGroup(s,*p.current_step+p.macro_step+step_offset+version-1,z,y,x,value);
    }
    if constexpr(General)if(p.scatters){
     const int time=*p.current_step+p.macro_step+step_offset+version-1;
     value=Sparse(field+3,field,time,z,y,x,value);
    }
   }
   if constexpr(HasObserve)if(flags&beamz::cuda::moving::kMayObserve){
    Observe(p,field,version+raw_step_offset,z,y,x,value);
    if constexpr(General)if(p.volumes&&p.volume_offsets[field]!=p.volume_offsets[field+1])
      RecordVolume(p,field,step_offset,version,z,y,x,value);
   }
  }
  return value;
 }
};
template<class Layout, bool Fast, bool IsotropicH, int Policy=(Fast?0:5), bool UniformE=false,
         int ActiveAxes=-1, bool CachedProfiles=false, bool StagedSources=false, bool General=false>
using Environment=MovingCell<
    trace_native::CompiledCell<Parameters,Layout,Fast||(Policy>=2&&Policy<=4),Policy==1||Policy==5,
                               ActiveAxes,General,IsotropicH,UniformE,CachedProfiles>,
    Fast||(Policy>=2&&Policy<=4),Policy>=3,Policy==2||Policy==4||Policy==5,StagedSources,General>;

template<int Phase,int Component,bool CheckSupport,class Env,class Read>
__device__ __forceinline__ float AdvanceCell(Env& env,Read read,int version,int z,int y,int x) {
 const auto with_pre=[&] __device__(int field,int step,int dz,int dy,int dx){
  const float value=read(field,step,dz,dy,dx);
  return env.PreElectric(field,version,z+dz,y+dy,x+dx,value);
 };
 return beamz::cuda::trace_native::AdvanceNativeCell<Phase,Component,CheckSupport,Env::UnitDecay>(env,with_pre,version,z,y,x);
}
template<int Phase,bool Support,class Env,class Read>
__device__ __forceinline__ Three AdvanceThree(Env&env,Read read,int version,int z,int y,int x){
 return {{AdvanceCell<Phase,0,Support>(env,read,version,z,y,x),
          AdvanceCell<Phase,1,Support>(env,read,version,z,y,x),
          AdvanceCell<Phase,2,Support>(env,read,version,z,y,x)}};
}
#ifdef BEAMZ_CUDA_TEMPORAL_CELL_ONLY
} // namespace beamz::cuda::moving_native
#else
// Canonical staggering was proved by Prepare before this kernel can run.
// Bounds are rectangular; imports outside every support never touch trails.
template<int Axes=-1>__device__ __forceinline__ unsigned NativeSupportMask(const Parameters&p,int z,int y,int x){
 if constexpr(Axes==1||Axes==2||Axes==4){
  constexpr int axis=Axes==1?0:Axes==2?1:2;
  constexpr unsigned upper=Axes==1?28u:Axes==2?42u:49u;
  const int coordinate=axis==0?z:axis==1?y:x,n=p.physical_n[axis];
  return unsigned(coordinate)<unsigned(n)?63u:coordinate==n?upper:0u;
 }
 const int nz=p.physical_n[0],ny=p.physical_n[1],nx=p.physical_n[2];
 if(z<0||y<0||x<0||z>nz||y>ny||x>nx)return 0;
 const unsigned iz=z<nz,iy=y<ny,ix=x<nx;
 return (iz&&iy)|((iz&&ix)<<1)|((iy&&ix)<<2)|(ix<<3)|(iy<<4)|(iz<<5);
}
__device__ __forceinline__ int EdgeKey(int z,int y,int x){
 if(z==BZ-1 && y==BY-1)return x;
 if(z==BZ-1 && x==BX-1)return BX+y;
 if(y==BY-1 && x==BX-1)return BX+BY+z;
 return -1;
}
__device__ __forceinline__ size_t PointBase(const size_t*bases,int neighbor,int z,int y,int x,int surface){
 const int edge=EdgeKey(z,y,x);
 return edge>=0?bases[8+neighbor]+edge:bases[z==BZ-1?1:y==BY-1?2:4]+surface;
}
__device__ __forceinline__ void StageTrailBases(const Parameters&p,size_t*bases,int encoded,int bz,int by,int bx,int macro,int rank,uint64_t epoch){
 using namespace beamz::cuda::moving;
 static_assert(BX+BY+BZ<=kEdgePitch && SurfacePoints%kEdgePitch==0);
 const int bits=threadIdx.x;
 if(bits>=8)return;
 const size_t stride=size_t(6*p.depth-3)*SurfacePoints;
 if(bits==1||bits==2||bits==4){
  const int axis=bits==1?0:bits==2?1:2;
  bases[bits]=size_t(p.face_lines[FaceLine(p.nz,p.ny,p.nx,bz,by,bx,macro,axis)])*stride;
 }
 const int dz=bits&1,dy=(bits>>1)&1,dx=(bits>>2)&1;
 size_t edge=size_t(-2);
 if(bz>=dz&&by>=dy&&bx>=dx){
  const int producer=encoded-dz*p.nx*p.ny-dy*p.nx-dx,slot=p.slots[producer];
  if(slot>=0){
   const int owner=((rank-dz-dy-dx)&3)*p.frontier+slot;
   if(bits && p.owner_tags[owner]!=(epoch|uint32_t(producer))){atomicOr(p.bad,1);edge=size_t(-1);}
   else edge=(size_t(p.frontier)+owner/kEdgeOwnersPerRow)*stride+(owner%kEdgeOwnersPerRow)*kEdgePitch;
  }
 }
 bases[8+bits]=edge;
}
template<bool Fast,int Axes=-1>
__device__ __forceinline__ FieldPacket ImportPacket(const Parameters&p,const size_t*bases,int version,
 int oz,int oy,int ox,int dz,int dy,int dx){
 unsigned mask=63;
 if constexpr(!Fast)mask=NativeSupportMask<Axes>(p,oz-1+dz-version,oy-1+dy-version,ox-1+dx-version);
 if(!mask)return {};
 const int neighbor=(dz==0)|((dy==0)<<1)|((dx==0)<<2);
 const int surface=Surface(dz?dz-1:BZ-1,dy?dy-1:BY-1,dx?dx-1:BX-1);
 const size_t base=bases[8+neighbor];
 if(base==size_t(-2))return {};
 if(!neighbor||surface<0||base==static_cast<size_t>(-1)){
  atomicOr(p.bad,2);const float bad=__int_as_float(0x7fffffff);
  return {mask&1?bad:0.f,mask&2?bad:0.f,mask&4?bad:0.f,mask&8?bad:0.f,mask&16?bad:0.f,mask&32?bad:0.f};
 }
 if(version==p.depth)mask&=7u;
 const float*point=p.trails+PointBase(bases,neighbor,dz?dz-1:BZ-1,dy?dy-1:BY-1,dx?dx-1:BX-1,surface)+static_cast<size_t>(version-1)*6*SurfacePoints;
 return {mask&1?__ldcg(point+0*SurfacePoints):0.f,mask&2?__ldcg(point+1*SurfacePoints):0.f,
         mask&4?__ldcg(point+2*SurfacePoints):0.f,mask&8?__ldcg(point+3*SurfacePoints):0.f,
         mask&16?__ldcg(point+4*SurfacePoints):0.f,mask&32?__ldcg(point+5*SurfacePoints):0.f};
}
__global__ void BeginEpoch(uint32_t*epoch,int32_t*bad){if(!threadIdx.x){if(*epoch==0xffffffffu){atomicOr(bad,4);return;}++*epoch;}}

template<bool Safe,int T,bool Paired,int Axes>
__device__ __forceinline__ void StageRegisterLow(const Parameters&p,float*stage,const size_t*bases,int n,int oz,int oy,int ox){
 for(int i=threadIdx.x;i<LowXPoints;i+=T){const int dz=1+i/BY,dy=1+i%BY;
  const auto packet=ImportPacket<Safe,Axes>(p,bases,n,oz,oy,ox,dz,dy,0);
  #pragma unroll
  for(int component=0;component<3;++component){
   stage[component*LowXPoints+i]=packet.magnetic.v[component];
   if constexpr(!Paired)stage[(component+3)*LowXPoints+i]=packet.electric.v[component];
  }
 }
}
template<int Axes>
__device__ __forceinline__ void PublishCell(const Parameters&p,const size_t*bases,int macro,int version,
    int dz,int dy,int dx,int z,int y,int x,const Three& magnetic,const Three& electric){
 const int surface=Surface(dz-1,dy-1,dx-1);
 if(surface>=0){
  const size_t dest=PointBase(bases,0,dz-1,dy-1,dx-1,surface);
  #pragma unroll
  for(int component=0;component<3;++component){
   p.trails[dest+((version-1)*6+component)*SurfacePoints]=magnetic.v[component];
   if(version<p.depth)p.trails[dest+((version-1)*6+component+3)*SurfacePoints]=electric.v[component];
  }
 }
 if(version==p.depth)StorePacket<Axes>(p,z,y,x,macro,magnetic,electric);
}

template<int Phase,bool Paired,int ZStep,class Env,int Slots>
__device__ __forceinline__ void AdvanceRegisters(Env&env,const float*frame,Three(&own)[Slots],
    const Three(&other)[Slots],int version,int low,int oz,int oy,int ox,int zbase,int sy,int sx){
 const int hz=low&7,hy=low&15,hx=low&31;
 const int y=oy+low+((sy-hy)&15),x=ox+low+((sx-hx)&31);
 #pragma unroll
 for(int lane=0;lane<Slots;++lane){
  const int zs=zbase+lane*ZStep,z=oz+low+((zs-hz)&7);
  const float ey_x=Paired?frame[2*PAD+Slot(zs,sy,sx+1)]:0.f;
  if(zs==hz||sy==hy||sx==hx)continue;
  const auto read=[&] __device__(int field,int,int dz,int dy,int dx){
   if(field/3==Phase)return own[lane].v[field-3*Phase];
   if constexpr(Paired){
    if(field==4&&dx)return ey_x;
    const int plane=field==3?0:field==4?2:1;
    return frame[plane*PAD+Slot(zs+dz,sy+dy,sx+dx)];
   }else{
    const int component=field-3*(1-Phase);
    if(!dz&&!dy&&!dx)return other[lane].v[component];
    return frame[component*PAD+Slot(zs+dz,sy+dy,sx+dx)];
   }
  };
  own[lane]=AdvanceThree<Phase,true>(env,read,version,z,y,x);
 }
}

template<int Slots,int ZStep>
__device__ __forceinline__ void PublishFrame(float*frame,const Three(&values)[Slots],int zbase,int sy,int sx){
 #pragma unroll
 for(int lane=0;lane<Slots;++lane){
  const int slot=Slot(zbase+lane*ZStep,sy,sx);
  #pragma unroll
  for(int component=0;component<3;++component)frame[component*PAD+slot]=values[lane].v[component];
 }
}

// Private source-only storage schedule; source-bound to the proven shared-Ey body.
// Two-plane publication groups; use after the reviewed base SourcePendingBody helpers.
template<class Env,int Slots>
__device__ __forceinline__ void AdvancePlanePairs(Env&env,const Parameters&p,float*frame,const float*snapshots,
    const size_t*bases,const Three(&magnetic)[Slots],int macro,int version,int oz,int low,
    int hz,int hy,int hx,int zbase,int sy,int sx,int y,int x,int dy,int dx){
 float pending_ex[2],pending_ez[2];
 const auto retire=[&] __device__(int start){
  #pragma unroll
  for(int plane=0;plane<2;++plane){
   const int slot=Slot(zbase+start+plane,sy,sx);
   frame[slot]=pending_ex[plane];frame[PAD+slot]=pending_ez[plane];
  }
 };
 #pragma unroll
 for(int start=0;start<Slots;start+=2){
  float ex[2],ez[2];
  #pragma unroll
  for(int plane=0;plane<2;++plane){
   const int lane=start+plane,slot=Slot(zbase+lane,sy,sx);
   ex[plane]=frame[slot];ez[plane]=frame[PAD+slot];
   frame[slot]=magnetic[lane].v[0];frame[PAD+slot]=magnetic[lane].v[2];
  }
  __syncthreads(); // Ppair publishes BOTH planes and retires ALL previous-pair XY readers.
  if(start)retire(start-2);
  #pragma unroll
  for(int plane=0;plane<2;++plane){
   const int lane=start+plane,zs=zbase+lane;
   const float hy_x=__shfl_sync(0xffffffffu,magnetic[lane].v[1],(sx+31)&31);
   if(zs!=hz&&sy!=hy&&sx!=hx){
    const int dz=(zs-hz)&7,z=oz+low+dz;
    float& ey=frame[2*PAD+Slot(zs,sy,sx)];
    const auto read=[&] __device__(int field,int,int ddz,int ddy,int ddx){
     if(field>=3)return field==3?ex[plane]:field==4?ey:ez[plane];
     if(!ddz&&!ddy&&!ddx)return magnetic[lane].v[field];
     if(ddz)return lane?magnetic[lane-1].v[field]:snapshots[field*1024+(threadIdx.x^512)];
     if(field==1)return hy_x;
     return frame[(field==0?0:1)*PAD+Slot(zs,sy+ddy,sx+ddx)];
    };
    const auto values=AdvanceThree<1,true>(env,read,version,z,y,x);
    ex[plane]=values.v[0];ey=values.v[1];ez[plane]=values.v[2];
    PublishCell<-1>(p,bases,macro,version,dz,dy,dx,z,y,x,magnetic[lane],values);
   }
   pending_ex[plane]=ex[plane];pending_ez[plane]=ez[plane];
  }
 }
 __syncthreads(); // RLpair retires BOTH final planes' H XY readers.
 retire(Slots-2);
}

constexpr size_t SourcePendingSharedBytes=(3ULL*PAD+2048)*sizeof(float)+16*sizeof(size_t)+3*sizeof(int)+3ULL*LowXPoints*sizeof(float);
static_assert(SourcePendingSharedBytes==58744,"Shared paired-plane source schedule");

template<class Layout,bool IsotropicH,int Policy,bool Paired,bool StagedSources,bool General,int ActiveAxes,bool UniformE>
__device__ __forceinline__ void UniformBody(const Parameters&p,const int32_t*tiles){
 constexpr bool Fast=Policy==0,CachedProfiles=!Paired&&Policy==1;
 constexpr int T=1024;
 constexpr int Slots=PAD/T,ZStep=Paired?1:T/512,Axes=Paired?-1:ActiveAxes;
 constexpr bool SupportSafe=Fast||(Policy>=2&&Policy<=4);
 static_assert(!CachedProfiles||(!Paired&&!Fast&&IsotropicH&&Policy==1&&UniformE),"Profile staging only certified NoIO1024");
 static_assert(!Paired||(CZ==8&&CY==16&&CX==32&&T==1024&&Slots==4),"Paired source mapping only");
 extern __shared__ float frame[];
 float*snapshots=frame+3*PAD;
 size_t*bases=reinterpret_cast<size_t*>(snapshots+(Paired?2048:0));
 volatile int*phase_step=reinterpret_cast<volatile int*>(bases+16);
 volatile int*window=phase_step+1;
 float*low_stage=reinterpret_cast<float*>(bases+16)+3;
 float*profiles=CachedProfiles?frame+SharedBytes/sizeof(float):nullptr;
 if constexpr(CachedProfiles)StageIndependentCpmlProfiles<512>(p,profiles,ActiveAxes);
 const int encoded=tiles[blockIdx.x],macro_index=MacroIndex(p,encoded),tile=PhysicalTileID(p,encoded),bz=tile/(p.nx*p.ny),by=(tile/p.nx)%p.ny,bx=tile%p.nx;
 const int oz=bz*BZ,oy=by*BY,ox=bx*BX,rank=bz+by+bx+macro_index*p.macro_level_stride;
 if constexpr(StagedSources){
  if(p.flags[tile]&beamz::cuda::moving::kMayHaveSources)StageSourceWaves(p,macro_index*p.depth,frame+SourcePendingSharedBytes/sizeof(float));
 }
 const uint64_t epoch=uint64_t(*p.epoch)<<32;
 if(!threadIdx.x){const int owner=(rank&3)*p.frontier+p.slots[encoded];p.owner_tags[owner]=epoch|uint32_t(encoded);}
 __syncthreads();
 if constexpr(!Fast){
  if(!threadIdx.x){
   const int mz=p.phase[0].own[0].z+1,my=p.phase[0].own[0].y+1,mx=p.phase[0].own[1].x+1;
   window[0]=max(1,max(oz-mz+1,max(oy-my+1,ox-mx+1)));
   window[1]=min(p.depth,min(oz+BZ-1,min(oy+BY-1,ox+BX-1)));
  }
  __syncthreads();
  // The owner tag remains published even when no component can consume trails.
  if(window[0]>window[1])return;
 }
 StageTrailBases(p,bases,encoded,bz,by,bx,macro_index,rank,epoch);
 const int sx=threadIdx.x&31,sy=(threadIdx.x/32)&15,zbase=(threadIdx.x/512)*(Paired?Slots:1);
 Three magnetic[Slots],electric[Slots];
 const auto stage_electric=[&] __device__(int lane,const Three& values){
  if constexpr(Paired){
   const int slot=Slot(zbase+lane*ZStep,sy,sx);
   frame[slot]=values.v[0];frame[PAD+slot]=values.v[2];frame[2*PAD+slot]=values.v[1];
  }else electric[lane]=values;
 };
 // A late start must see the neighbor base table before reading trails.
 if constexpr(!Fast)__syncthreads();
 const int first=Fast?1:window[0],prev=first-1;
 #pragma unroll
 for(int lane=0;lane<Slots;++lane){
  const int zs=zbase+lane*ZStep;
  FieldPacket packet{};
  if(first==1){
   const int z=oz+(zs==7?-1:zs),y=oy+(sy==15?-1:sy),x=ox+(sx==31?-1:sx);
   packet=LoadPacket<Axes>(p,z,y,x,macro_index);
  }else{
   const int hz=(-prev-1)&7,hy=(-prev-1)&15,hx=(-prev-1)&31;
   // Previous owned volume is wholly invalid; only the low ghost union may live.
   if(zs==hz||sy==hy||sx==hx)packet=ImportPacket<false,Axes>(p,bases,prev,oz,oy,ox,(zs-hz)&7,(sy-hy)&15,(sx-hx)&31);
  }
  magnetic[lane]=packet.magnetic;
  stage_electric(lane,packet.electric);
 }
 if constexpr(Paired){
  if(!threadIdx.x)*phase_step=first;
 }else{
  PublishFrame<Slots,ZStep>(frame,electric,zbase,sy,sx);
 }
 __syncthreads();
 const uint8_t flags=Policy==0?0:Policy==2?1:Policy==3?16:Policy==4?17:p.flags[tile];
 Environment<Layout,Fast,IsotropicH,Policy,UniformE,ActiveAxes,CachedProfiles,StagedSources,General>env{p,flags,profiles};
 if constexpr(StagedSources)env.source_waves=frame+SourcePendingSharedBytes/sizeof(float);
 env.step_offset=macro_index*p.depth;env.raw_step_offset=(macro_index%p.raw_slots)*p.depth;
 #pragma unroll 1
 for(int version=first;version<=(Fast?p.depth:window[1]);++version){
  int step;
  if constexpr(Paired){step=*phase_step;}
  else{asm volatile("mov.b32 %0,%1;":"=r"(step):"r"(version));}
  AdvanceRegisters<0,Paired,ZStep>(env,frame,magnetic,electric,version,-step-1,oz,oy,ox,zbase,sy,sx);
  const int low=-version-1,hz=low&7,hy=low&15,hx=low&31;
  const int dy=(sy-hy)&15,dx=(sx-hx)&31,y=oy+low+dy,x=ox+low+dx;
  #pragma unroll
  for(int lane=0;lane<Slots;++lane){
   const int zs=zbase+lane*ZStep;
   if(zs!=hz&&sy!=hy)continue;
   const auto packet=ImportPacket<SupportSafe,Axes>(p,bases,version,oz,oy,ox,(zs-hz)&7,dy,dx);
   magnetic[lane]=packet.magnetic;
   if constexpr(!Paired)electric[lane]=packet.electric;
  }
  StageRegisterLow<SupportSafe,T,Paired,Axes>(p,low_stage,bases,version,oz,oy,ox);
  __syncthreads(); // B1/R0 retires all old-E frame readers and publishes low-X H imports.
  #pragma unroll
  for(int lane=0;lane<Slots;++lane){
   const int zs=zbase+lane*ZStep,dz=(zs-hz)&7;
   if(sx==hx&&sy!=hy&&zs!=hz){
    const int key=(dz-1)*BY+dy-1;
    #pragma unroll
    for(int component=0;component<3;++component){
     magnetic[lane].v[component]=low_stage[component*LowXPoints+key];
     if constexpr(!Paired)electric[lane].v[component]=low_stage[(component+3)*LowXPoints+key];
    }
   }
   if constexpr(Paired){
    if(zs==hz||sy==hy||sx==hx)stage_electric(lane,ImportPacket<SupportSafe>(p,bases,version,oz,oy,ox,dz,dy,dx).electric);
    if(lane==Slots-1){snapshots[threadIdx.x]=magnetic[lane].v[0];snapshots[1024+threadIdx.x]=magnetic[lane].v[1];}
   }
  }
  if constexpr(Paired){
   AdvancePlanePairs(env,p,frame,snapshots,bases,magnetic,macro_index,version,oz,low,hz,hy,hx,zbase,sy,sx,y,x,dy,dx);
   if(!threadIdx.x)*phase_step=version+1;
   __syncthreads(); // RE: publish all current E and retire scratch readers for next H.
  }else{
   PublishFrame<Slots,ZStep>(frame,magnetic,zbase,sy,sx);
   __syncthreads(); // B2 publishes all current H values.
   asm volatile("mov.b32 %0,%1;":"=r"(step):"r"(version));
   AdvanceRegisters<1,false,ZStep>(env,frame,electric,magnetic,version,-step-1,oz,oy,ox,zbase,sy,sx);
   if(version<(Fast?p.depth:window[1])){
    __syncthreads(); // B3 retires current-H frame readers before E overwrite.
    PublishFrame<Slots,ZStep>(frame,electric,zbase,sy,sx);
    __syncthreads(); // B4 publishes E and the next phase counter.
   }
   #pragma unroll
   for(int lane=0;lane<Slots;++lane){
    const int zs=zbase+lane*ZStep,dz=(zs-hz)&7;
    if(zs==hz||sy==hy||sx==hx)continue;
    PublishCell<Axes>(p,bases,macro_index,version,dz,dy,dx,oz+low+dz,y,x,magnetic[lane],electric[lane]);
   }
  }
 }
}

template<class Layout,bool IsotropicH,int Policy,bool Paired,bool StagedSources,bool General,int Axes>
__device__ __forceinline__ void TemporalEffectBody(const Parameters&p,const int32_t*ids){
 constexpr bool certified=!Paired&&Policy!=0;
 static_assert(!certified||(IsotropicH&&(Policy==1||Policy==2)));
 if constexpr(!certified)if(!(p.flags[PhysicalTileID(p,ids[blockIdx.x])]&64))
  return UniformBody<Layout,IsotropicH,Policy,Paired,StagedSources,General,Axes,false>(p,ids);
 UniformBody<Layout,IsotropicH,Policy,Paired,StagedSources,General,Axes,true>(p,ids);
}
template<class Layout,bool IsotropicH,int Policy,bool Paired,bool StagedSources,bool General>
__global__ __launch_bounds__(1024,1) void TemporalEffects(
 const __grid_constant__ Parameters p,const int32_t*ids){
 if constexpr((Policy==5&&!General)||(!Paired&&Policy==1)){
  switch(p.flags[PhysicalTileID(p,ids[blockIdx.x])]&14){
   case 2:TemporalEffectBody<Layout,IsotropicH,Policy,Paired,StagedSources,General,1>(p,ids);return;
   case 4:TemporalEffectBody<Layout,IsotropicH,Policy,Paired,StagedSources,General,2>(p,ids);return;
   case 8:TemporalEffectBody<Layout,IsotropicH,Policy,Paired,StagedSources,General,4>(p,ids);return;
  }
 }
 TemporalEffectBody<Layout,IsotropicH,Policy,Paired,StagedSources,General,-1>(p,ids);
}

inline bool Prepare(const BeamzProgramLaunch&program,const BeamzBuffer*final,
 const BeamzNativeMovingWorkspace&w,int macro,Parameters*out){
 using namespace beamz::cuda::moving;
 const bool tensor=program.e_ab.tensor!=nullptr;
 const std::array<int,3> sizes=tensor?kTensorOwned:std::array<int,3>{BZ,BY,BX};
 if(!final||!out||macro<0||!program.source_groups||program.source_group_count!=9||
    program.h_ab.tensor||w.epochs!=4||!std::equal(sizes.begin(),sizes.end(),w.owned)||(tensor&&w.depth!=4)||
    !ValidDepth(w.depth)||w.max_frontier<1||w.rank_count<1||w.tile_count<1||
    !w.rank_offsets_host||!w.bulk_counts_host||!w.tile_flags_device||!w.bad||(!w.rolling&&(!w.tile_ids_device||!w.slots_device||!w.trails||!w.owner_tags||!w.epoch)))return false;
 auto h=program.h_ab,e=program.e_ab;
 for(int c=0;c<3;++c){h.outputs[c]=final[c];e.outputs[c]=final[3+c];}
 if(w.raw_slots<1||w.raw_slots>16)return false;
 *out={};int h_layout=0;out->raw_slots=w.raw_slots;
 const bool dense_e=e.inputs[9].element_type==kBeamzF32;
 // The slab launch carries the layer maps separately. Validate the logical
 // dense strides here, as for an uncompressed diagonal update.
 if(w.rolling && dense_e)for(int j=6;j<12;++j)e.inputs[j].compact_slots=nullptr;
 if(!MakeMstepCompactEdge(h,&out->phase[0],&h_layout,false,w.cpml_widths.data())||
    !MakeMstepCompactEdge(e,&out->phase[1],&out->material_layout,dense_e,w.cpml_widths.data()+6))return false;
 out->depth=w.depth;
 out->isotropic_h=w.data_flags&kLosslessIsotropicH;
 if(dense_e&&(w.data_flags&kLosslessIsotropicH))return false;
 if(h.uniform_cpml_thickness!=12||e.uniform_cpml_thickness!=12||h.metallic_edges||e.metallic_edges)
   out->general_effects|=WideBoundary;
 if(dense_e||std::any_of(h.inputs+6,h.inputs+12,[](const auto& coefficient){return coefficient.rank!=0;}))
   out->general_effects|=DenseMaterial;
 for(int term=0;term<h.nterms;++term){
  if(h.inputs[31+term].data!=h.outputs[3+term].data||e.inputs[31+term].data!=e.outputs[3+term].data)return false;
 }
 if(!trace_native::PrepareGrid(*out))return false;
 for(int field=0;field<6;++field)for(int input=0;input<6;++input)
  if(field!=input&&FinalField(*out,field).data==InitialField(*out,input).data)return false;
 int64_t tiles=1;
 const int reach=(tensor?2:1)*w.depth;
 for(int a=0;a<3;++a){if(w.counts[a]!=(int64_t(out->physical_n[a])+1+reach+sizes[a]-1)/sizes[a])return false;tiles*=w.counts[a];}
 if(tiles!=w.tile_count||w.rank_count!=w.counts[0]+w.counts[1]+w.counts[2]-2||w.rank_offsets_host[0]!=0||w.rank_offsets_host[w.rank_count]!=w.tile_count)return false;
 for(int rank=0;rank<w.rank_count;++rank){const int count=w.rank_offsets_host[rank+1]-w.rank_offsets_host[rank];if(count<0||count>w.max_frontier||w.bulk_counts_host[rank]<0||w.bulk_counts_host[rank]>count)return false;}
#if BEAMZ_CUDA_NATIVE_MOVING_POLICIES
 if(!w.policy_offsets_host)return false;
#if BEAMZ_CUDA_NATIVE_MOVING_PARALLEL_POLICIES
 if(w.parallel_policies){
  if(!w.policy_fork_event)return false;
  for(int policy=0;policy<6;++policy)if(!w.policy_streams[policy]||!w.policy_done_events[policy])return false;
 }
#endif
 for(int rank=0;rank<w.rank_count;++rank){const auto*offsets=w.policy_offsets_host+rank*7;
  if(offsets[0]!=w.rank_offsets_host[rank]||offsets[6]!=w.rank_offsets_host[rank+1])return false;
  for(int policy=0;policy<6;++policy)if(offsets[policy]>offsets[policy+1])return false;
 }
#endif
 const size_t owners=beamz::cuda::moving::TrailOwners(w.max_frontier,tensor);
 const size_t rows=(tensor?9:6)*w.depth-3, surface=tensor?kTensorTrailPoints:SurfacePoints;
 if(!w.rolling&&(owners>std::numeric_limits<size_t>::max()/rows/surface||w.trail_floats<owners*rows*surface))return false;
 out->current_step=static_cast<const int32_t*>(program.source_groups[0].current_step.data);
 out->scatters=w.scatters;
 std::copy(w.scatter_offsets.begin(),w.scatter_offsets.end(),out->scatter_offsets);
 out->volumes=w.volumes;
 std::copy(w.volume_offsets.begin(),w.volume_offsets.end(),out->volume_offsets);
 for(int c=0;c<3;++c){
  if(!MakeSource(program.source_groups[c],&out->pre_e[c]))return false;
  if(out->pre_e[c].count||w.scatter_offsets[c]!=w.scatter_offsets[c+1])out->pre_e_mask|=1u<<c;
 }
 const size_t wave_limit=(65536-SourcePendingSharedBytes)/(w.depth*sizeof(float));
 size_t wave_count=0;bool needs_general=out->pre_e_mask||out->scatters;
 uint32_t actual_source_presence=0;
 for(int field=0;field<6;++field){
  auto& source=out->sources[field];
  if(!MakeSource(program.source_groups[3+field],&source))return false;
  if(source.count)actual_source_presence|=1u<<field;
  out->source_wave_offsets[field]=wave_count<=wave_limit?int(wave_count):0;
  wave_count+=source.count;needs_general|=source.count>1&&!source.coincident;
 }
 out->source_wave_count=!needs_general&&wave_count<=wave_limit?int(wave_count):-1;
 if(needs_general)out->general_effects|=GeneralSource;
 if(out->volumes)out->general_effects|=VolumeOutput;

 if(actual_source_presence!=w.source_presence_mask)return false;
 if(w.observation.key_count<0||(w.observation.key_count&&!w.observation.values))return false;
#if !BEAMZ_CUDA_NATIVE_SPARSE_OBSERVATION
 if(w.observation.key_count&&(!w.observation.keys||!w.observation.publication_words))return false;
#else
 if(w.observation.key_count){
  if(!w.observation_tiles||!w.observation_leaf)return false;
  const int full[]={w.observation.mask_nz,(w.observation.mask_ny+7)/8,(w.observation.mask_nx+15)/16};
  for(int a=0;a<3;++a)if(w.observation_grid[a]<1||w.observation_origin[a]<0||w.observation_origin[a]>full[a]-w.observation_grid[a])return false;
 }
#endif
 out->observation_tiles=w.observation_tiles;out->observation_leaf=w.observation_leaf;
 std::copy_n(w.observation_origin,3,out->observation_origin);out->observation_nz=w.observation_grid[0];out->observation_ny=w.observation_grid[1];out->observation_nx=w.observation_grid[2];
 out->observation=w.observation;out->slots=w.slots_device;out->face_lines=w.slots_device?w.slots_device+w.tile_count:nullptr;out->flags=w.tile_flags_device;out->trails=w.trails;out->owner_tags=w.owner_tags;out->epoch=w.epoch;out->bad=w.bad;
 out->nz=w.counts[0];out->ny=w.counts[1];out->nx=w.counts[2];out->frontier=w.max_frontier;out->macro_step=macro;out->macro_level_stride=w.slab_macro_stride;out->h_source=w.h_source[0];std::copy(w.common_e,w.common_e+3,out->common_e);return true;
}
template<class Layout,bool IsotropicH,int Policy,bool Paired,bool StagedSources=false,bool General=false>
inline cudaError_t Launch(cudaStream_t stream,const Parameters&p,const int32_t*ids,int count){
 if(!count)return cudaSuccess;
 const size_t bytes=Paired?SourcePendingSharedBytes+(StagedSources?size_t(p.source_wave_count)*p.depth*sizeof(float):0):
                    Policy==1?ProfileCachedSharedBytes:SharedBytes;
 const auto kernel=TemporalEffects<Layout,IsotropicH,Policy,Paired,StagedSources,General>;
 const auto status=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
 if(status!=cudaSuccess)return status;
 TemporalEffects<Layout,IsotropicH,Policy,Paired,StagedSources,General><<<count,1024,bytes,stream>>>(p,ids);
 return cudaGetLastError();
}
template<class Layout,bool IsotropicH,int Policy>
inline cudaError_t LaunchRange(cudaStream_t stream,const Parameters&p,const int32_t*ids,int count,int uniform_count=0){
 if constexpr(Policy==1||Policy==2){
  if(uniform_count<0||uniform_count>count||(!IsotropicH&&uniform_count))return cudaErrorInvalidValue;
  const auto status=Launch<Layout,IsotropicH,Policy,true>(stream,p,ids+uniform_count,count-uniform_count);
  if constexpr(IsotropicH)if(status==cudaSuccess)return Launch<Layout,true,Policy,false>(stream,p,ids,uniform_count);
  return status;
 }else{
  if constexpr(Policy>=3)if(p.source_wave_count>0)return Launch<Layout,IsotropicH,Policy,true,true>(stream,p,ids,count);
  return Launch<Layout,IsotropicH,Policy,Policy!=0>(stream,p,ids,count);
 }
}
template<int Policy=5>
inline cudaError_t LaunchGeneral(cudaStream_t stream,const Parameters&p,const int32_t*ids,int count){
 return Launch<KernelFacts<0,false>,false,Policy,true,false,true>(stream,p,ids,count);
}
template<class Layout,bool IsotropicH>
inline cudaError_t LaunchRanks(cudaStream_t stream,const Parameters&p,const BeamzNativeMovingWorkspace&w){
#if BEAMZ_CUDA_NATIVE_MOVING_POLICIES
 constexpr unsigned effects_by_policy[]{DenseMaterial,DenseMaterial|WideBoundary,
   DenseMaterial|VolumeOutput,DenseMaterial|GeneralSource,DenseMaterial|GeneralSource|VolumeOutput,~0u};
 for(int rank=0;rank<w.rank_count;++rank){const auto*offsets=w.policy_offsets_host+rank*7;
#if BEAMZ_CUDA_NATIVE_MOVING_PARALLEL_POLICIES
  const bool parallel=w.parallel_policies;
  if(parallel){const auto status=cudaEventRecord(static_cast<cudaEvent_t>(w.policy_fork_event),stream);if(status!=cudaSuccess)return status;}
#endif
  for(int policy=0;policy<6;++policy){const int start=offsets[policy],count=offsets[policy+1]-start;
   if(!count)continue;cudaError_t status=cudaSuccess;cudaStream_t branch=stream;
#if BEAMZ_CUDA_NATIVE_MOVING_PARALLEL_POLICIES
   if(parallel){branch=static_cast<cudaStream_t>(w.policy_streams[policy]);status=cudaStreamWaitEvent(branch,static_cast<cudaEvent_t>(w.policy_fork_event),0);if(status!=cudaSuccess)return status;}
#endif
   if(p.general_effects&effects_by_policy[policy]){
    status=policy==1?LaunchGeneral<1>(branch,p,w.tile_ids_device+start,count):
                     LaunchGeneral<>(branch,p,w.tile_ids_device+start,count);
   }else switch(policy){
    case 0:status=LaunchRange<Layout,IsotropicH,0>(branch,p,w.tile_ids_device+start,count);break;
    case 1:status=LaunchRange<Layout,IsotropicH,1>(branch,p,w.tile_ids_device+start,count,w.uniform_noio_counts_host[rank]);break;
    case 2:status=LaunchRange<Layout,IsotropicH,2>(branch,p,w.tile_ids_device+start,count,w.uniform_observer_counts_host[rank]);break;
    case 3:status=LaunchRange<Layout,IsotropicH,3>(branch,p,w.tile_ids_device+start,count);break;
    case 4:status=LaunchRange<Layout,IsotropicH,4>(branch,p,w.tile_ids_device+start,count);break;
    case 5:status=LaunchRange<Layout,IsotropicH,5>(branch,p,w.tile_ids_device+start,count);break;
   }
   if(status!=cudaSuccess)return status;
#if BEAMZ_CUDA_NATIVE_MOVING_PARALLEL_POLICIES
   if(parallel){status=cudaEventRecord(static_cast<cudaEvent_t>(w.policy_done_events[policy]),branch);if(status!=cudaSuccess)return status;}
#endif
  }
#if BEAMZ_CUDA_NATIVE_MOVING_PARALLEL_POLICIES
  if(parallel)for(int policy=0;policy<6;++policy){
   if(offsets[policy]==offsets[policy+1])continue;
   const auto status=cudaStreamWaitEvent(stream,static_cast<cudaEvent_t>(w.policy_done_events[policy]),0);if(status!=cudaSuccess)return status;
  }
#endif
 }
 return cudaSuccess;
#else
 for(int rank=0;rank<w.rank_count;++rank){const int start=w.rank_offsets_host[rank],count=w.rank_offsets_host[rank+1]-start,bulk=w.bulk_counts_host[rank];
  const int classic_bulk=(p.general_effects&DenseMaterial)?0:bulk;
  auto status=LaunchRange<Layout,IsotropicH,0>(stream,p,w.tile_ids_device+start,classic_bulk);if(status!=cudaSuccess)return status;
  if(p.general_effects)status=LaunchGeneral<>(stream,p,w.tile_ids_device+start+classic_bulk,count-classic_bulk);
  else status=LaunchRange<Layout,IsotropicH,5>(stream,p,w.tile_ids_device+start+bulk,count-bulk);
  if(status!=cudaSuccess)return status;
 }
 return cudaSuccess;
#endif
}

template<class Layout>
inline cudaError_t DispatchClass(cudaStream_t stream,const Parameters&p,const BeamzNativeMovingWorkspace&w){
 if(w.data_flags&beamz::cuda::moving::kLosslessIsotropicH)return LaunchRanks<Layout,true>(stream,p,w);
 return LaunchRanks<Layout,false>(stream,p,w);
}
template<int Material>
inline cudaError_t DispatchMetric(cudaStream_t stream,const Parameters&p,const BeamzNativeMovingWorkspace&w){
 if(p.phase[0].metric_kind==0&&p.phase[1].metric_kind==0)return DispatchClass<KernelFacts<Material,true>>(stream,p,w);
 return DispatchClass<KernelFacts<Material,false>>(stream,p,w);
}
#include "temporal/stencils/tensor_wavefront.cuh"
inline cudaError_t DispatchRanks(cudaStream_t stream,const Parameters&p,const BeamzNativeMovingWorkspace&w,
                                 const BeamzLaunch& electric,bool begin_epoch){
 if(begin_epoch){BeginEpoch<<<1,1,0,stream>>>(w.epoch,w.bad);auto status=cudaGetLastError();if(status!=cudaSuccess)return status;}
 if(electric.tensor)return LaunchTensorRanks(stream,p,w,electric);
 return p.material_layout==1?DispatchMetric<1>(stream,p,w):DispatchMetric<2>(stream,p,w);
}
} // namespace beamz::cuda::moving_native

#include "rolling.cuh"

int BeamzPrepareNativeRolling(void*opaque,const BeamzProgramLaunch&program,
 const BeamzBuffer*final,const BeamzNativeMovingWorkspace&w){
 using namespace beamz::cuda;
 moving_native::Parameters p;
 if(!w.rolling||!moving_native::Prepare(program,final,w,0,&p)||
    program.e_ab.tensor||
    ((p.general_effects&moving_native::WideBoundary)&&
     (program.h_ab.nterms||program.e_ab.nterms||program.h_ab.metallic_edges!=63||program.e_ab.metallic_edges!=63))||
    p.phase[0].metric_kind||p.phase[1].metric_kind||
    w.depth%(p.phase[1].dense_e ? 4 : 8))return cudaErrorNotSupported;
 if(p.phase[1].dense_e) {
   if(p.physical_n[0]>128 || p.phase[0].metallic_edges || p.pre_e_mask || p.scatters || p.volumes)
     return cudaErrorNotSupported;
   return cudaSuccess; // The slab sweep uses plane maps instead of tile masks.
 }
 if(!w.rolling_masks||(p.general_effects&moving_native::DenseMaterial)||p.material_layout!=2||!p.isotropic_h)
   return cudaErrorNotSupported;
 for(const auto& band:w.rolling->bands){
  const auto status=rolling::Prepare(static_cast<cudaStream_t>(opaque),p,band,w.rolling_masks,w.rolling->support);
  if(status!=cudaSuccess)return status;
 }
 return cudaSuccess;
}

int BeamzEnqueueNativeAsymmetric(void*opaque_stream,const BeamzProgramLaunch&program,
 const BeamzBuffer*final_fields,int macro_step,const BeamzNativeMovingWorkspace&w){
 using namespace beamz::cuda::moving_native;
 const auto validation=BeamzValidateNativeProgram(program);if(validation)return validation;
 Parameters p;if(!Prepare(program,final_fields,w,macro_step,&p))return cudaErrorInvalidValue;
#if BEAMZ_CUDA_NATIVE_MOVING_POLICIES
 if(!w.uniform_noio_counts_host||!w.uniform_observer_counts_host)return cudaErrorInvalidValue;
#endif
 const auto stream=static_cast<cudaStream_t>(opaque_stream);
 if(w.rolling){
  // Odd windows write into retired Z planes. The even sweep restores the
  // canonical addresses before observations, peer copies or the ordinary tail.
  for(int field=0;field<6;++field){
   const auto& f=InitialField(p,field);
   const int guard=beamz::cuda::rolling::FieldGuard(f.z,w.rolling_band,p.phase[1].dense_e);
   p.phase[field/3].output[field%3].data=const_cast<float*>(f.data)-size_t(guard)*f.plane;
  }
  for(int i=0;i<12;++i){
   auto& psi=p.phase[i/6].psi[i%6];
   const int nz=InitialField(p,i/2).z;
   const int planes=beamz::cuda::moving::kCpmlAxes[i%6]==0
       ?beamz::cuda::rolling::ZHistoryGuard(nz,w.rolling_band,psi.low+psi.high,p.phase[1].dense_e)
       :beamz::cuda::rolling::FieldGuard(nz,w.rolling_band,p.phase[1].dense_e);
   if(psi.input)psi.output=const_cast<float*>(psi.input)-size_t(planes)*psi.plane;
  }
  const auto& bands=w.rolling->bands;
  const int stride=p.phase[1].dense_e ? beamz::cuda::rolling::SlabSteps : beamz::cuda::rolling::Steps;
  for(int phase=0;phase<w.depth;phase+=stride){
   for(size_t k=0;k<bands.size();++k){
    const size_t index=(phase/stride)%2?bands.size()-1-k:k;
    const auto [pieces,count]=w.rolling->View(index,macro_step+phase);
    for(size_t i=0;i<count;++i){
     const auto status=p.phase[1].dense_e
         ? beamz::cuda::rolling::LaunchSlab(stream,p,pieces[i],phase,program.e_ab)
         : beamz::cuda::rolling::Launch(stream,p,pieces[i],phase,w.rolling_masks,w.rolling->support);
     if(status!=cudaSuccess)return status;
    }
   }
   for(int field=0;field<6;++field)std::swap(p.phase[field/3].own[field%3].data,p.phase[field/3].output[field%3].data);
   for(auto& phase_view:p.phase)for(auto& psi:phase_view.psi){
    const auto* old=psi.input;psi.input=psi.output;psi.output=const_cast<float*>(old);
   }
  }
  return cudaSuccess;
 }
 return DispatchRanks(stream,p,w,program.e_ab,true);
}

int BeamzEnqueueNativeMacroSlab(void*opaque_stream,const BeamzProgramLaunch&program,
 const BeamzBuffer*final_fields,int macro_step,const BeamzNativeMovingWorkspace&base,int level_begin,int level_end,bool begin_epoch){
 using namespace beamz::cuda::moving_native;
 const auto validation=BeamzValidateNativeProgram(program);if(validation)return validation;
 Parameters p;if(!Prepare(program,final_fields,base,macro_step,&p))return cudaErrorInvalidValue;
 if(!base.slab_tile_ids_device||!base.slab_policy_offsets_host||!base.slab_noio_counts_host||!base.slab_observer_counts_host||base.slab_level_count<1)return cudaErrorInvalidValue;
 BeamzNativeMovingWorkspace slab=base;
 slab.tile_ids_device=base.slab_tile_ids_device;slab.policy_offsets_host=base.slab_policy_offsets_host;
 slab.uniform_noio_counts_host=base.slab_noio_counts_host;slab.uniform_observer_counts_host=base.slab_observer_counts_host;
 if(level_begin<0||level_end<=level_begin||level_end>base.slab_level_count)return cudaErrorInvalidValue;
 slab.policy_offsets_host+=size_t(level_begin)*7;slab.uniform_noio_counts_host+=level_begin;slab.uniform_observer_counts_host+=level_begin;
 slab.rank_count=level_end-level_begin;
 if(!base.slab_slots_device||base.slab_max_frontier<1)return cudaErrorInvalidValue;
 p.slots=base.slab_slots_device;p.frontier=base.slab_max_frontier;
 p.face_lines=p.slots+size_t(base.tile_count)*(1+(base.slab_level_count-base.rank_count)/base.slab_macro_stride);
 return DispatchRanks(static_cast<cudaStream_t>(opaque_stream),p,slab,program.e_ab,begin_epoch);
}
#endif
