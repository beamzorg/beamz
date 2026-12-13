#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include "abi_layout.h"
#include "kernels.h"
#include "launch.h"
#include "graph.h"
#include "yee_primitives.cuh"
#include "mstep_index.h"
#include "temporal/stencils/compact_full_edge.cuh"
#include "cell.cuh"
#include "native_runtime.h"
namespace beamz::cuda::compiled_native {
using trace_native::Contains;
using trace_native::InitialField;
using trace_native::FinalField;
using trace_native::KernelFacts;
using trace_native::Source;
struct Parameters {
 MstepCompactEdgeView phase[2];Source sources[6];
 int macro_step,physical_n[3];MstepIndexDecode index_decode;
};
template<int Phase>
__device__ __forceinline__ float ReadField(const Parameters&p,int field,int z,int y,int x){
 // The magnetic phase overwrites or publishes H before E reads it. During
 // adjoint replay the published H lives in its tape, apart from the old H.
 const auto&f=Phase==1&&field<3?FinalField(p,field):InitialField(p,field);
 return Contains(f,z,y,x)?f.data[z*f.plane+y*f.row+x]:0.f;
}
// Prepare proves canonical CPML12, scalar H coefficients and coincident source
// starts; unsupported descriptors use the shared general Program operation.
template<int Layout,bool Bulk=false>
using Environment=trace_native::CompiledCell<Parameters,KernelFacts<Layout,false>,Bulk,!Bulk,7>;

template <int Phase, int Layout, bool Bulk, int C>
__device__ __forceinline__ float Compute(const Parameters& p, int z, int y, int x) {
  Environment<Layout, Bulk> env{p};
  const auto read = [&] __device__(int field, int, int dz, int dy, int dx) {
    if constexpr (Bulk) {
      const auto& f = Phase == 1 && field < 3 ? FinalField(p, field) : InitialField(p, field);
      return f.data[(z + dz) * f.plane + (y + dy) * f.row + x + dx];
    }
    return ReadField<Phase>(p, field, z + dz, y + dy, x + dx);
  };
  return beamz::cuda::trace_native::AdvanceNativeCell<Phase, C, false>(env, read, 1, z, y, x);
}
template <int Phase, int C>
__device__ __forceinline__ void Store(const Parameters& p, int z, int y, int x, float value) {
  const auto& f = p.phase[Phase].output[C];
  f.data[z * f.plane + y * f.row + x] = value;
}
template <int Phase, int Layout>
__global__ __launch_bounds__(256) void OrdinaryPhase(const __grid_constant__ Parameters p) {
  const int nx = p.physical_n[2] + 1, ny = p.physical_n[1] + 1, nz = p.physical_n[0] + 1;
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= unsigned(nx * ny * nz)) return;
  const int z = MstepQuotient(i, p.index_decode.plane), r = int(i) - z * nx * ny;
  const int y = MstepQuotient(uint32_t(r), p.index_decode.x), x = r - y * nx;
  if (x >= 12 && x < nx - 13 && y >= 12 && y < ny - 13 && z >= 12 && z < nz - 13) {
    const float f0 = Compute<Phase, Layout, true, 0>(p, z, y, x);
    const float f1 = Compute<Phase, Layout, true, 1>(p, z, y, x);
    const float f2 = Compute<Phase, Layout, true, 2>(p, z, y, x);
    Store<Phase, 0>(p, z, y, x, f0);
    Store<Phase, 1>(p, z, y, x, f1);
    Store<Phase, 2>(p, z, y, x, f2);
  } else {
    Environment<Layout> env{p};
    if (env.Valid(Phase * 3, z, y, x))
      Store<Phase, 0>(p, z, y, x, Compute<Phase, Layout, false, 0>(p, z, y, x));
    if (env.Valid(Phase * 3 + 1, z, y, x))
      Store<Phase, 1>(p, z, y, x, Compute<Phase, Layout, false, 1>(p, z, y, x));
    if (env.Valid(Phase * 3 + 2, z, y, x))
      Store<Phase, 2>(p, z, y, x, Compute<Phase, Layout, false, 2>(p, z, y, x));
  }
}
inline bool PrepareOrdinary(const BeamzProgramLaunch&program,int step,Parameters*out,int*layout,
                            bool replay=false){
 if(step<0||!program.source_groups||program.source_group_count!=9||program.h_ab.tensor||program.e_ab.tensor)return false;
 *out={};int hl=0;
 const bool dense_e=program.e_ab.inputs[9].element_type==kBeamzF32;
 if(!MakeMstepCompactEdge(program.h_ab,&out->phase[0],&hl)||
    !MakeMstepCompactEdge(program.e_ab,&out->phase[1],layout,dense_e))return false;
 if(!trace_native::PrepareGrid(*out))return false;
 const auto& minimum=out->physical_n;
 for(int field=0;field<6;++field){const auto&f=InitialField(*out,field);
  if(f.row!=f.x||f.plane!=f.x*f.y||(!(replay&&field<3)&&FinalField(*out,field).data!=f.data))return false;
 }
 int64_t cells=1;
 for(int extent:minimum){if(extent<=24)return false;cells*=extent+1;}
 if(cells>INT32_MAX)return false;
 for(int g=0;g<3;++g)if(program.source_groups[g].coefficients.dims[0])return false;
 for(int field=0;field<6;++field){
  auto& source=out->sources[field];
  if(!MakeSource(program.source_groups[3+field],&source)||(source.count>1&&!source.coincident))return false;
 }
 for(int phase=0;phase<2;++phase)for(int term=0;term<6;++term){
  const auto&psi=out->phase[phase].psi[term];if(!(replay&&phase==1)&&psi.input!=psi.output)return false;
 }
 out->index_decode=MakeMstepIndexDecode(minimum[1]+1,minimum[2]+1);
 out->macro_step=step;return true;
}
template<int Layout>
inline cudaError_t EnqueueOrdinary(cudaStream_t stream,const Parameters&p,
                                   const BeamzProgramLaunch&program,int step,
                                   bool magnetic_only,
                                   const BeamzNativeStepEffects* effects){
 const auto effect=[&](int stage){
   return effects?effects->enqueue(stream,program,stage,step,effects->context):cudaSuccess;
 };
 auto status=effect(0);if(status!=cudaSuccess)return status;
 const int cells=(p.physical_n[0]+1)*(p.physical_n[1]+1)*(p.physical_n[2]+1),blocks=(cells+256-1)/256;
 OrdinaryPhase<0,Layout><<<blocks,256,0,stream>>>(p);
 status=cudaGetLastError();if(status!=cudaSuccess)return status;
 status=effect(1);if(status!=cudaSuccess||magnetic_only)return status;
 OrdinaryPhase<1,Layout><<<blocks,256,0,stream>>>(p);
 status=cudaGetLastError();if(status!=cudaSuccess)return status;
 status=effect(2);if(status!=cudaSuccess)return status;
 if(program.monitors){
   status=BeamzEnqueueDftGroups(stream,program.h_ab,program.e_ab,*program.monitors,step);
   if(status!=cudaSuccess)return status;
 }
 return effect(3);
}

cudaError_t EnqueueSelectedOrdinary(cudaStream_t stream, const Parameters& p,
                                   const BeamzProgramLaunch& program, int step,
                                   int layout, bool magnetic_only=false,
                                   const BeamzNativeStepEffects* effects=nullptr) {
  if (layout==1) return EnqueueOrdinary<1>(stream,p,program,step,magnetic_only,effects);
  if (layout==2) return EnqueueOrdinary<2>(stream,p,program,step,magnetic_only,effects);
  return EnqueueOrdinary<3>(stream,p,program,step,magnetic_only,effects);
}
}

bool BeamzEnqueueTracedReplayStep(void* opaque_stream, const BeamzProgramLaunch& program,
                                 int step, bool magnetic_only, cudaError_t* status) {
  using namespace beamz::cuda::compiled_native;
  Parameters replay;
  int layout = 0;
  if (!PrepareOrdinary(program, step, &replay, &layout, true)) return false;
  *status = EnqueueSelectedOrdinary(static_cast<cudaStream_t>(opaque_stream),
                                   replay, program, step, layout, magnetic_only);
  return true;
}

int BeamzLaunchTracedProgramEffects(void*opaque_stream,const BeamzProgramLaunch&program,
                                    const BeamzNativeStepEffects* effects){
 using namespace beamz::cuda::compiled_native;
 const auto validation=BeamzValidateNativeProgram(program);if(validation)return validation;
 Parameters initial;int layout=0;if(!PrepareOrdinary(program,0,&initial,&layout))
   return BeamzLaunchProgramEffects(opaque_stream,program,effects);
 const auto stream=static_cast<cudaStream_t>(opaque_stream);
 std::string key=BeamzGraphKey("trace-ordinary-d8631589fcbaea4163da01ab6167261c2a891fe8787a478aab4bc843f26a9f22",opaque_stream,program);
 if(effects)key+=effects->key;
 const auto enqueue=[&]()->cudaError_t{
  for(int step=0;step<program.nsteps;++step){auto p=initial;p.macro_step=step;
   const auto status=EnqueueSelectedOrdinary(stream,p,program,step,layout,false,effects);
   if(status!=cudaSuccess)return status;
  }return cudaSuccess;
 };
 return BeamzLaunchGraph(stream,key,(program.h_ab.cuda_flags&beamz::cuda::abi::kBeamzGraphCache)!=0,program.graph_cache_capacity,enqueue);
}

int BeamzLaunchTracedProgram(void* stream, const BeamzProgramLaunch& program) {
 return BeamzLaunchTracedProgramEffects(stream,program,nullptr);
}
