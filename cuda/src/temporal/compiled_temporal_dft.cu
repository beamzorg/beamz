#include <cuda_runtime_api.h>
#include <cstdint>
#include "kernels.h"
#include "launch.h"
#include "host/observation/dft_work.h"
using beamz::cuda::temporal::kDftPointsPerBlock;
using beamz::cuda::temporal::kDftFrequencyBatch;
namespace {
struct DftFields {const float*values;int key_count;float dt;const int32_t*index_offsets;const void* remapped;int index_width;};

// The eight-corner gather is invariant throughout each time block.
struct EightNeighbors {
 int indices[8];float weights[8];
 __device__ void Load(const DftFields& fields,const BeamzDftGroupLaunch& monitors,int index_base,int base){
  if(fields.index_width==4){
   const auto* source=static_cast<const int4*>(fields.remapped)+index_base/4;
   #pragma unroll
   for(int i=0;i<2;++i){const int4 ix=source[i];
    indices[4*i]=ix.x;indices[4*i+1]=ix.y;indices[4*i+2]=ix.z;indices[4*i+3]=ix.w;}
  }else{
   const auto* bytes=static_cast<const unsigned char*>(fields.remapped)+size_t(index_base)*fields.index_width;
   const auto* words=reinterpret_cast<const uint2*>(bytes);
   #pragma unroll
   for(int group=0;group<2;++group){
    const uint2 low=words[group];
    const unsigned high=fields.index_width==3?
        reinterpret_cast<const unsigned*>(bytes+16)[group]:0;
    indices[4*group]=(low.x&65535u)|((high&255u)<<16);
    indices[4*group+1]=(low.x>>16)|(((high>>8)&255u)<<16);
    indices[4*group+2]=(low.y&65535u)|(((high>>16)&255u)<<16);
    indices[4*group+3]=(low.y>>16)|((high>>24)<<16);
   }
  }
  const float4* weight=static_cast<const float4*>(monitors.weights.data)+base/4;
  #pragma unroll
  for(int i=0;i<2;++i){
   const float4 w=weight[i];
   weights[4*i]=w.x;weights[4*i+1]=w.y;weights[4*i+2]=w.z;weights[4*i+3]=w.w;
  }
 }
 __device__ float Sample(const DftFields& f,int step)const{
  float sum=0.f;const float* values=f.values+size_t(step)*f.key_count;
  #pragma unroll
  for(int i=0;i<8;++i)if(unsigned(indices[i])<unsigned(f.key_count))sum+=values[indices[i]]*weights[i];
  return sum;
 }
};

template<bool Ragged, bool Eight>
__device__ __forceinline__ float GatherTemporal(const DftFields& fields,
    const BeamzDftGroupLaunch& monitors, const EightNeighbors& cache,
    const uint64_t* locations, int macro, int depth, int raw_step_offset, int version,
    int neighbors, int index_base, int base) {
  if constexpr (Eight) {
    return cache.Sample(fields, raw_step_offset + version);
  } else {
    float sample = 0.f;
    for (int neighbor = 0; neighbor < neighbors; ++neighbor) {
      const int index = static_cast<const int32_t*>(monitors.indices.data)[index_base + neighbor];
      if (index < 0 || index >= fields.key_count) continue;
      size_t address;
      if constexpr (Ragged) {
        const uint64_t row = __ldg(locations + index);
        address = unsigned(row) + ((size_t(macro) & unsigned((row >> 40) & 15)) * depth + version)
                                 * unsigned((row >> 32) & 255);
      } else {
        address = size_t(raw_step_offset + version) * fields.key_count + index;
      }
      sample += fields.values[address] * static_cast<const float*>(monitors.weights.data)[base + neighbor];
    }
    return sample;
  }
}

template<bool Ragged, int Batch, bool Eight>
__global__ void TemporalDft(const __grid_constant__ DftFields fields,
    const __grid_constant__ BeamzDftGroupLaunch monitors,const uint64_t* locations,
    int macro,int depth,int raw_step_offset){
 using namespace beamz::cuda::dispatch;
 DftRow row;
 int monitor,component,point,first,offset,slot;
 bool owns_weight,active;
 if constexpr (Batch==1) {
  offset=blockIdx.x*blockDim.x+threadIdx.x;
  if(!row.FindPacked(monitors,offset,monitor,slot,first,point))return;
  component=BeamzDftComponent(monitors,monitor,slot,row.storage.compact);
  if(component<0)return;
  owns_weight=slot==0&&point==0;
  active=BeamzDftSlot(monitors,monitor,component,row.storage.compact)>=0;
 } else {
  // Flatten only the point/frequency blocks each monitor actually owns.
  // A wide field monitor and a many-frequency port can share one launch.
  static_assert(Batch==kDftFrequencyBatch);
  uint64_t tile=blockIdx.x+uint64_t(blockIdx.z)*gridDim.x;
  const auto*counts=static_cast<const int32_t*>(monitors.counts.data);
  beamz::cuda::temporal::DftWork work{};
  for(monitor=0;monitor<monitors.monitor_count;++monitor){
   work=beamz::cuda::temporal::DftWorkFor(counts[5*monitor],counts[5*monitor+1]);
   if(tile<work.blocks)break;
   tile-=work.blocks;
  }
  if(monitor==monitors.monitor_count)return;
  point=int(tile%work.point_blocks)*kDftPointsPerBlock+threadIdx.x;
  first=int(tile/work.point_blocks)*Batch;
  row=DftRow(monitors,monitor);
  if(!row.Valid(monitors)||point>=row.points||first>=row.frequencies)return;
  component=blockIdx.y;
  owns_weight=component==0&&point==0;
  slot=BeamzDftSlot(monitors,monitor,component,row.storage.compact);
  active=slot>=0;
  if(!active&&!owns_weight)return;
  offset=active?row.storage.offset+(slot*row.frequencies+first)*row.points+point:-1;
 }
 const int neighbors=BeamzDftNeighbors(monitors.indices);
 const int base=BeamzDftGatherBase(monitors.indices,monitor,component,point);
 const int index_base=fields.index_offsets?fields.index_offsets[monitor]+(component*row.points+point)*neighbors:base;
 EightNeighbors cache;
 if constexpr (Eight) {
  if(active)cache.Load(fields,monitors,index_base,base);
 }
 auto sample=[&](int version,float& dt){
  dt=fields.dt;
  return GatherTemporal<Ragged,Eight>(fields,monitors,cache,locations,macro,depth,
                                      raw_step_offset,version,neighbors,index_base,base);
 };
 AccumulateDftWindow<Batch>(monitors,row,monitor,first,offset,owns_weight,active,depth,sample);
}

}
cudaError_t BeamzEnqueueTemporalDft(cudaStream_t stream,const BeamzLaunch&h,const BeamzLaunch&e,
 const BeamzDftGroupLaunch&input,int offset,int raw_step_offset,int depth,float*phase,const uint64_t*locations,const int32_t*index_offsets,const void* remapped,int index_width,uint64_t frequency_tiles){
 if(depth<1||depth>32||!phase||input.monitor_count<1)return cudaErrorInvalidValue;
 auto monitors=input;const size_t count=size_t(depth)*input.monitor_count*input.frequencies.dims[1];
 monitors.phase_window.data=phase;monitors.phase_sin.data=phase+count;monitors.phase_cos.data=phase+2*count;
 const DftFields fields{static_cast<const float*>(e.outputs[0].data),int(e.outputs[0].dims[2]),e.dt,index_offsets,remapped,index_width};
 const auto status = BeamzEnqueueDftPhases(stream, fields.dt, monitors, offset, depth);
 if(status!=cudaSuccess)return status;
 const int blocks=(monitors.dft_re.dims[0]+127)/128;
 if(!blocks)return cudaPeekAtLastError();
 const bool reuse=monitors.frequencies.dims[1]>=kDftFrequencyBatch;
 dim3 grid(blocks);
 if(reuse){
  if(!frequency_tiles)return cudaSuccess;
  const unsigned width=frequency_tiles>INT32_MAX?unsigned(INT32_MAX):unsigned(frequency_tiles);
  const uint64_t planes=1+(frequency_tiles-1)/width;
  if(planes>65535)return cudaErrorInvalidConfiguration;
  grid=dim3(width,6,unsigned(planes));
 }
 beamz::cuda::dispatch::WithFlag(reuse,[&](auto batched){
  auto launch=[&](auto ragged,auto eight){
   constexpr int batch=decltype(batched)::value?kDftFrequencyBatch:1;
   constexpr int threads=decltype(batched)::value?kDftPointsPerBlock:128;
   TemporalDft<decltype(ragged)::value,batch,decltype(eight)::value><<<grid,threads,0,stream>>>(
       fields,monitors,locations,locations?raw_step_offset/depth:0,depth,raw_step_offset);
  };
  if(locations)launch(std::true_type{},std::false_type{});
  else beamz::cuda::dispatch::WithFlag(BeamzDftNeighbors(monitors.indices)==8,
      [&](auto eight){launch(std::false_type{},eight);});
 });
 return cudaPeekAtLastError();
}
