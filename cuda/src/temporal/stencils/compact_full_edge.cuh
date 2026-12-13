#pragma once
#include <initializer_list>
#include "native_moving.h"
struct MstepCompactField {
  float* data;
  int z, y, x, row, plane;
};
struct MstepCompactPsi {
  const float *input, *a, *b, *inv;
  float* output;
  int row, plane;
  int low, high;
};
struct MstepCompactEdgeView {
  MstepCompactField own[3], output[3];
  MstepCompactPsi psi[6];
  const float *decay[3], *source[3], *tables[3];
  const uint32_t* codes[3];
  int table_sizes[3], metallic_edges;
  int decay_strides[3][3], source_strides[3][3];
  bool dense_e;
  float inv;
  int metric_kind;const float*metrics[3];
};
__device__ __forceinline__ float CompactCoefficient(const float* values,const int* strides,
                                                     int z,int y,int x) {
  return __ldg(values+z*strides[0]+y*strides[1]+x*strides[2]);
}
inline bool MakeMstepCompactEdge(const BeamzLaunch&p,MstepCompactEdgeView*v,int*layout,
                                 bool dense_e=false,
                                 const beamz::cuda::moving::CpmlWidth* widths=nullptr) {
  if(p.metric_kind<0||p.metric_kind>2||
     (widths ? p.nterms!=0&&p.nterms!=6 : p.metallic_edges||p.nterms!=6||p.uniform_cpml_thickness!=12))return false;
  *v={};v->inv=p.inv_resolution;*layout=0;
  v->metallic_edges=p.metallic_edges;
  v->metric_kind=p.metric_kind;
  if(p.metric_kind)for(int axis=0;axis<3;++axis){
    const auto&m=p.metrics[axis];
    if(!m.data||m.element_type!=kBeamzF32||m.rank!=(p.metric_kind==1?0:1))return false;
    if(p.metric_kind==2){
      int required=INT32_MAX;for(int c=0;c<3;++c)required=std::min(required,int(p.outputs[c].dims[axis]));
      if(m.dims[0]<required+p.phase)return false;
    }
    v->metrics[axis]=static_cast<const float*>(m.data);
  }
  auto field=[](const BeamzBuffer&b,MstepCompactField*f) {
    if(b.rank!=3||b.element_type!=kBeamzF32||b.compact_slots)return false;
    int64_t cells=1;
    for(int a=0;a<3;++a){if(b.dims[a]<1||b.dims[a]>INT32_MAX||cells>INT32_MAX/b.dims[a])return false;cells*=b.dims[a];}
    if(cells>INT32_MAX||b.row_stride<b.dims[2]||b.plane_stride<b.row_stride*b.dims[1]||
       static_cast<int64_t>(b.plane_stride)*b.dims[0]>INT32_MAX)return false;
    *f={static_cast<float*>(b.data),static_cast<int>(b.dims[0]),static_cast<int>(b.dims[1]),static_cast<int>(b.dims[2]),b.row_stride,b.plane_stride};return true;
  };
  const auto coefficient=[](const BeamzBuffer& b,const BeamzBuffer& target,const float** value,int* strides){
    if(!b.data||b.compact_slots||b.element_type!=kBeamzF32||(b.rank!=0&&b.rank!=3))return false;
    *value=static_cast<const float*>(b.data);
    if(!b.rank)return true;
    for(int d=0;d<3;++d)if(b.dims[d]!=1&&b.dims[d]!=target.dims[d])return false;
    strides[0]=b.dims[0]==1?0:b.plane_stride;
    strides[1]=b.dims[1]==1?0:b.row_stride;
    strides[2]=b.dims[2]==1?0:1;
    return true;
  };
  for(int c=0;c<3;++c) {
    MstepCompactField other;
    if(!field(p.inputs[c],&v->own[c])||!field(p.inputs[3+c],&other)||!field(p.outputs[c],&v->output[c]))return false;
    for(int a=0;a<3;++a)if(p.inputs[c].dims[a]!=p.outputs[c].dims[a])return false;
    if(widths&&(p.phase==0||dense_e)) {
      const auto& target=p.outputs[c];
      if(!coefficient(p.inputs[6+c],target,&v->decay[c],v->decay_strides[c])||
         !coefficient(p.inputs[9+c],target,&v->source[c],v->source_strides[c]))return false;
      if(p.phase!=0){*layout=3;v->dense_e=true;}
    } else if(p.phase==0) {
      for(int k:{6+c,9+c})if(p.inputs[k].rank!=0||p.inputs[k].element_type!=kBeamzF32)return false;
      v->decay[c]=static_cast<const float*>(p.inputs[6+c].data);v->source[c]=static_cast<const float*>(p.inputs[9+c].data);
    } else if(dense_e) {
      const auto& decay = p.inputs[6+c];
      const auto& source = p.inputs[9+c];
      if (decay.rank != 0 || decay.element_type != kBeamzF32 ||
          source.rank != 3 || source.element_type != kBeamzF32 ||
          source.compact_slots || source.row_stride != source.dims[2] ||
          source.plane_stride != source.dims[1] * source.dims[2]) return false;
      for (int axis = 0; axis < 3; ++axis)
        if (source.dims[axis] != p.outputs[c].dims[axis]) return false;
      v->decay[c] = static_cast<const float*>(decay.data);
      v->source[c] = static_cast<const float*>(source.data);
      *layout = 3;
    } else {
      const auto&t=p.inputs[6+c];const auto&codes=p.inputs[9+c];
      if(t.rank!=1||t.element_type!=kBeamzF32||t.dims[0]<1||t.dims[0]>INT32_MAX||
         codes.element_type!=kBeamzS32||(codes.rank!=1&&codes.rank!=2))return false;
      if(c&&*layout!=codes.rank)return false;*layout=codes.rank;
      v->tables[c]=static_cast<const float*>(t.data);v->codes[c]=static_cast<const uint32_t*>(codes.data);v->table_sizes[c]=t.dims[0];
    }
  }
  for(int term=0;term<p.nterms;++term) {
    const int axis=beamz::cuda::yee::CpmlAxis(term);
    const auto&target=p.outputs[term/2];const auto&in=p.inputs[31+term];const auto&out=p.outputs[3+term];
    const int low=widths?widths[term].low:12, high=widths?widths[term].high:12;
    const int64_t packed=int64_t(low)+high;
    if(low<0||high<0||packed>target.dims[axis]||in.rank!=3||out.rank!=3||
       in.element_type!=kBeamzF32||
       out.element_type!=in.element_type||in.compact_slots||out.compact_slots)return false;
    if(widths&&p.uniform_cpml_thickness>0&&(low!=p.uniform_cpml_thickness||high!=p.uniform_cpml_thickness))return false;
    for(int a=0;a<3;++a)if(in.dims[a]!=(a==axis?packed:target.dims[a])||out.dims[a]!=in.dims[a])return false;
    if(!packed)continue;
    // Canonical CorrectCpml uses dense packed-slab offsets, regardless of
    // general field padding. Require that representation for both psi banks.
    for(const auto*psi:{&in,&out})if(psi->row_stride!=psi->dims[2]||psi->plane_stride!=psi->dims[1]*psi->dims[2])return false;
    const float*profiles[3];
    for(int k=0;k<3;++k) {
      const auto&b=p.inputs[13+3*term+k];
      if(b.element_type!=kBeamzF32||b.rank!=3||b.dims[axis]!=packed)return false;
      for(int a=0;a<3;++a)if(a!=axis&&b.dims[a]!=1)return false;
      profiles[k]=static_cast<const float*>(b.data);
    }
    v->psi[term]={static_cast<const float*>(in.data),profiles[0],profiles[1],profiles[2],static_cast<float*>(out.data),out.row_stride,out.plane_stride,low,high};
  }
  return true;
}

namespace beamz::cuda::trace_native {
__device__ __forceinline__ float BlockCoefficient(const float* table,const uint32_t* codes,int linear){
 const int header=__ldg(reinterpret_cast<const int32_t*>(codes)+(linear>>5));
 return __ldg(table+(header<0?~header:header+(linear&31)));
}
template<int Material,bool UniformMetric> struct KernelFacts {
 static constexpr int material=Material;
 static constexpr bool uniform_metric=UniformMetric;
};
struct Source {
 const float* coefficients=nullptr;const float* waveforms=nullptr;
 const int32_t* starts=nullptr;const int32_t* current_step=nullptr;
 int count=0,nz=0,ny=0,nx=0,ntime=0;
 bool coincident=false,disjoint=false;
};
inline bool MakeSource(const BeamzSourceGroupLaunch&g,Source*out){
 *out={};if(g.coefficients.dims[0]==0)return true;
 if(g.coefficients.rank!=4||g.coefficients.element_type!=kBeamzF32||
    g.waveforms.rank!=2||g.waveforms.element_type!=kBeamzF32||
    g.starts.element_type!=kBeamzS32||g.current_step.element_type!=kBeamzS32||
    g.coefficients.dims[0]<1||g.waveforms.dims[0]!=g.coefficients.dims[0])return false;
 for(int a=0;a<4;++a)if(g.coefficients.dims[a]<1||g.coefficients.dims[a]>INT32_MAX)return false;
 if(g.waveforms.dims[1]<1||g.waveforms.dims[1]>INT32_MAX)return false;
 out->coefficients=static_cast<const float*>(g.coefficients.data);out->waveforms=static_cast<const float*>(g.waveforms.data);
 out->starts=static_cast<const int32_t*>(g.starts.data);out->current_step=static_cast<const int32_t*>(g.current_step.data);
 out->count=g.coefficients.dims[0];out->nz=g.coefficients.dims[1];out->ny=g.coefficients.dims[2];out->nx=g.coefficients.dims[3];out->ntime=g.waveforms.dims[1];
 out->coincident=g.coincident;out->disjoint=g.disjoint;return true;
}
template<int Axes=-1>__device__ __forceinline__ bool Contains(const MstepCompactField&f,int z,int y,int x){
 if constexpr(Axes==1)return unsigned(z)<unsigned(f.z);
 if constexpr(Axes==2)return unsigned(y)<unsigned(f.y);
 if constexpr(Axes==4)return unsigned(x)<unsigned(f.x);
 return z>=0&&y>=0&&x>=0&&z<f.z&&y<f.y&&x<f.x;}
template<class Packet>
__host__ __device__ __forceinline__ const MstepCompactField& InitialField(const Packet&p,int field){return p.phase[field/3].own[field%3];}
template<class Packet>
__host__ __device__ __forceinline__ const MstepCompactField& FinalField(const Packet&p,int field){return p.phase[field/3].output[field%3];}

template<class Packet>
inline bool PrepareGrid(Packet& packet) {
  auto& shape = packet.physical_n;
  shape[0] = InitialField(packet, 0).z;
  shape[1] = InitialField(packet, 0).y;
  shape[2] = InitialField(packet, 1).x;
  for (int field = 0; field < 6; ++field) {
    const auto& input = InitialField(packet, field);
    if (input.z - shape[0] != (field == 2 || field == 3 || field == 4) ||
        input.y - shape[1] != (field == 1 || field == 3 || field == 5) ||
        input.x - shape[2] != (field == 0 || field == 4 || field == 5)) return false;
  }
  return true;
}

template<class Packet, class Layout, bool SupportSafe, bool HasCpml, int ActiveAxes,
         bool General=false, bool IsotropicH=false, bool UniformE=false, bool CachedProfiles=false>
struct CompiledCell {
 const Packet& p;
 uint8_t flags=0;
 const float* profiles=nullptr;
 static constexpr bool UnitDecay = IsotropicH;
 __device__ __forceinline__ bool Valid(int field,int z,int y,int x)const{
  if constexpr(SupportSafe)return true;
  const int nz=p.physical_n[0],ny=p.physical_n[1],nx=p.physical_n[2];
  // The symmetric CPML12 footprint encloses the whole one-cell import halo.
  // A certified single-axis trajectory is interior on the two remaining axes.
  if constexpr(!General&&HasCpml&&ActiveAxes==1)return unsigned(z)<unsigned(nz+(field==2||field==3||field==4));
  if constexpr(!General&&HasCpml&&ActiveAxes==2)return unsigned(y)<unsigned(ny+(field==1||field==3||field==5));
  if constexpr(!General&&HasCpml&&ActiveAxes==4)return unsigned(x)<unsigned(nx+(field==0||field==4||field==5));
  if(z<0||y<0||x<0||z>nz||y>ny||x>nx)return false;
  const bool iz=z<nz,iy=y<ny,ix=x<nx;
  return field==0?(iz&&iy):field==1?(iz&&ix):field==2?(iy&&ix):field==3?ix:field==4?iy:iz;
 }
 __device__ __forceinline__ int Packed(int slot,int z,int y,int x)const{
  const int family=slot/6,term=slot%6,axis=beamz::cuda::yee::CpmlAxis(term);
  const int coord=axis==0?z:axis==1?y:x;
  const int size=p.physical_n[axis]+family;
  if constexpr(!General)return coord<12?coord:24+coord-size;
  const auto&psi=p.phase[family].psi[term];
  return coord<psi.low?coord:psi.low+coord-(size-psi.high);
 }
 __device__ __forceinline__ bool LocalActive(int slot,int z,int y,int x)const{
  if constexpr(!HasCpml)return false;
  const int family=slot/6,term=slot%6,axis=beamz::cuda::yee::CpmlAxis(term);
  if constexpr(ActiveAxes>=0){if(!(ActiveAxes&(1u<<axis)))return false;}
  else if(!(flags&(2u<<axis)))return false;
  const int coord=axis==0?z:axis==1?y:x;
  const int size=p.physical_n[axis]+family;
  if constexpr(!General)return coord<12||coord>=size-12;
  const auto&psi=p.phase[family].psi[term];
  return coord<psi.low||coord>=size-psi.high;
 }
 __device__ __forceinline__ int PsiOffset(int slot,int z,int y,int x)const{
  const int family=slot/6,term=slot%6,axis=beamz::cuda::yee::CpmlAxis(term);
  const int packed=Packed(slot,z,y,x);
  if constexpr(!General){
   const int c=term/2;
   const int ny=axis==1?24:p.physical_n[1]+(family?(c!=1):(c==1));
   const int nx=axis==2?24:p.physical_n[2]+(family?(c!=0):(c==0));
   return ((axis==0?packed:z)*ny+(axis==1?packed:y))*nx+(axis==2?packed:x);
  }
  const auto&psi=p.phase[family].psi[term];
  return (axis==0?packed:z)*psi.plane+(axis==1?packed:y)*psi.row+(axis==2?packed:x);
 }
 __device__ __forceinline__ float LoadLocal(int slot,int z,int y,int x)const{
  // Mutable within the same CTA/window: ordinary coherent loads, never __ldg.
  const auto* input=p.phase[slot/6].psi[slot%6].input;
  const int offset=PsiOffset(slot,z,y,x);
  return input[offset];
 }
 __device__ __forceinline__ void StoreLocal(int slot,int z,int y,int x,float value)const{
  auto* output=p.phase[slot/6].psi[slot%6].output;
  const int offset=PsiOffset(slot,z,y,x);
  output[offset]=value;
 }
 __device__ __forceinline__ float Coefficient(int kind,int index,int z,int y,int x)const{
  if(kind>=2){const int packed=Packed(index,z,y,x);
   if constexpr(CachedProfiles)return profiles[(index*3+kind-2)*24+packed];
   else{const auto&psi=p.phase[index/6].psi[index%6];return kind==2?__ldg(psi.a+packed):kind==3?__ldg(psi.b+packed):__ldg(psi.inv+packed);}
  }
  if(index<3){
   if constexpr(IsotropicH)return kind==0?1.f:p.h_source;
   if constexpr(General)if(p.isotropic_h)return kind==0?1.f:p.h_source;
   const auto&v=p.phase[0];
   if constexpr(!General)return kind==0?__ldg(v.decay[index]):__ldg(v.source[index]);
   return kind==0?CompactCoefficient(v.decay[index],v.decay_strides[index],z,y,x):
                  CompactCoefficient(v.source[index],v.source_strides[index],z,y,x);}
  const int c=index-3;const auto&v=p.phase[1];
  if constexpr(General&&!IsotropicH)if(v.dense_e)return kind==0?CompactCoefficient(v.decay[c],v.decay_strides[c],z,y,x):
                                                      CompactCoefficient(v.source[c],v.source_strides[c],z,y,x);
  if(kind==0)return Layout::material==3?__ldg(v.decay[c]):1.f;
  if constexpr(UniformE)return p.common_e[c];
  const int linear=(z*(p.physical_n[1]+(c!=1))+y)*(p.physical_n[2]+(c!=0))+x;
  if constexpr(Layout::material==3)return __ldg(v.source[c]+linear);
  bool blocked=Layout::material==2;
  if constexpr(General)blocked=p.material_layout==2;
  if(blocked)return BlockCoefficient(v.tables[c],v.codes[c],linear);
  return beamz::cuda::yee::PackedMaterialSource(v.tables[c],v.table_sizes[c],v.codes[c],linear);
 }
 __device__ __forceinline__ float Difference(int phase,int source,int axis,int z,int y,int x,float center,float adjacent)const{
  const auto&v=p.phase[phase];
  const int coordinate=axis==0?z:axis==1?y:x;
  if constexpr(!General&&!SupportSafe)
   if(phase&&(ActiveAxes<0||(ActiveAxes&(1<<axis)))&&(coordinate==0||coordinate==p.physical_n[axis]))return 0.f;
  float metric;
  if constexpr(Layout::uniform_metric)metric=v.inv;
  else metric=v.metric_kind==0?v.inv:__ldg(v.metrics[axis]+(v.metric_kind==1?0:coordinate));
  // H's forward wall guard is unreachable after the output support check.
  if constexpr(General&&!SupportSafe){if(phase){
   if(coordinate==0)return v.metallic_edges&(1<<(2*axis))?beamz::cuda::yee::ScaleYeeDifference(center,metric):0.f;
   if(coordinate==p.physical_n[axis])return v.metallic_edges&(2<<(2*axis))?beamz::cuda::yee::ScaleYeeDifference(-adjacent,metric):0.f;
  }}
  return beamz::cuda::yee::ScaleYeeDifference(phase?__fsub_rn(center,adjacent):__fsub_rn(adjacent,center),metric);
 }
 template<bool Staged=false>
 __device__ __forceinline__ float Finish(int field,int version,int z,int y,int x,float value,
                                        int offset=0,const float* waves=nullptr)const{
  const auto& source=p.sources[field];
  if(!source.count)return value;
  const int sz=z-source.starts[0],sy=y-source.starts[1],sx=x-source.starts[2];
  if(sz<0||sy<0||sx<0||sz>=source.nz||sy>=source.ny||sx>=source.nx)return value;
  int time=0;
  if constexpr(!Staged)time=max(0,min(*source.current_step+p.macro_step+offset+version-1,source.ntime-1));
  const auto wave=[&] __device__(int contributor){
   if constexpr(Staged)return waves[(p.source_wave_offsets[field]+contributor)*p.depth+version-1];
   else return __ldg(source.waveforms+contributor*source.ntime+time);
  };
  const int spatial=(sz*source.ny+sy)*source.nx+sx,volume=source.nz*source.ny*source.nx;
  if(source.count==1)return __fmaf_rn(__ldg(source.coefficients+spatial),wave(0),value);
  #pragma unroll 4
  for(int contributor=0;contributor<source.count;++contributor)
   value=__fadd_rn(value,__fmul_rn(__ldg(source.coefficients+contributor*volume+spatial),wave(contributor)));
  return value;
 }
};
}
