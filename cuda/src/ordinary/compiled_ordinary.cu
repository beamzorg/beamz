#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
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
using trace_native::InitialField;
using trace_native::FinalField;
using trace_native::KernelFacts;
using trace_native::Source;
struct Parameters {
 MstepCompactEdgeView phase[2];Source sources[6];
 int macro_step,physical_n[3];MstepIndexDecode index_decode;
 // The variable-width specialization only accepts block-coded E and scalar H.
 static constexpr bool isotropic_h = false;
 static constexpr float h_source = 0.f;
 static constexpr int material_layout = 2;
};
constexpr int kRows = 32;
enum Region { Interior, ZFace, Absorber, Wall };
template<int Layout, Region Part, bool Separate, bool Variable>
struct Environment : trace_native::CompiledCell<Parameters, KernelFacts<Layout, false>,
                                                 Part != Wall, Part != Interior, Part == ZFace ? 1 : 7, Variable> {
  __device__ float Finish(int field, int version, int z, int y, int x, float value) const {
    if constexpr (Separate) return value;
    return trace_native::CompiledCell<Parameters, KernelFacts<Layout, false>,
        Part != Wall, Part != Interior, Part == ZFace ? 1 : 7, Variable>::Finish(field, version, z, y, x, value);
  }
};

template <int Phase, int Layout, Region Part, int C, bool Separate, bool Variable>
__device__ __forceinline__ float Compute(const Parameters& p, int z, int y, int x) {
  Environment<Layout, Part, Separate, Variable> env{p};
  const auto read = [&] __device__(int field, int, int dz, int dy, int dx) {
    const auto& f = Phase == 1 && field < 3 ? FinalField(p, field) : InitialField(p, field);
    // PrepareGrid proves that H reads are in bounds. Backward E differences
    // can cross a wall only on the axis transverse to both curl components.
    if constexpr (Phase == 1 && Part == Wall) {
      if (field < 3) {
        const int axis = C + field - 1;  // XYZ components, ZYX storage
        const int coord = axis == 0 ? z + dz : axis == 1 ? y + dy : x + dx;
        if (unsigned(coord) >= unsigned(p.physical_n[axis])) return 0.f;
      }
    }
    return f.data[(z + dz) * f.plane + (y + dy) * f.row + x + dx];
  };
  return beamz::cuda::trace_native::AdvanceNativeCell<Phase, C, false>(env, read, 1, z, y, x);
}
template <int Phase, int C>
__device__ __forceinline__ void Store(const Parameters& p, int z, int y, int x, float value) {
  const auto& f = p.phase[Phase].output[C];
  f.data[z * f.plane + y * f.row + x] = value;
}
template <int Phase, int Layout, bool Separate, bool Variable>
__global__ __launch_bounds__(256) void OrdinaryPhase(const __grid_constant__ Parameters p) {
  const int nx = p.physical_n[2] + 1, ny = p.physical_n[1] + 1, nz = p.physical_n[0] + 1;
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  // Wide planes are visited in strips through Z to reuse neighboring fields in L2.
  const bool strip = Layout == 2 && gridDim.y > 1;
  if (i >= unsigned(strip ? nx * kRows : nx * ny * nz)) return;
  const int z = strip ? blockIdx.y : MstepQuotient(i, p.index_decode.plane);
  const int r = strip ? int(i) : int(i) - z * nx * ny;
  const int row = MstepQuotient(uint32_t(r), p.index_decode.x), x = r - row * nx;
  const int y = strip ? blockIdx.z * kRows + row : row;
  if (strip && y >= ny) return;
  const auto* psi = p.phase[Phase].psi;
  const int wx = Variable ? psi[3].low : 12, wy = Variable ? psi[0].low : 12, wz = Variable ? psi[1].low : 12;
  bool bulk = x >= wx && x < nx - wx - 1 && y >= wy && y < ny - wy - 1 && z >= wz && z < nz - wz - 1;
  // A warp that crosses into CPML can still skip all wall guards if
  // every stencil is in bounds. Mixed warps use the more general path.
  const auto update = [&] __device__(auto region) {
    constexpr Region part = decltype(region)::value;
    const float f0 = Compute<Phase, Layout, part, 0, Separate, Variable>(p, z, y, x);
    const float f1 = Compute<Phase, Layout, part, 1, Separate, Variable>(p, z, y, x);
    const float f2 = Compute<Phase, Layout, part, 2, Separate, Variable>(p, z, y, x);
    Store<Phase, 0>(p, z, y, x, f0);
    Store<Phase, 1>(p, z, y, x, f1);
    Store<Phase, 2>(p, z, y, x, f2);
  };
  if constexpr (Separate) bulk = __all_sync(__activemask(), bulk);
  if (bulk) return update(std::integral_constant<Region, Interior>{});
  if constexpr (Separate) {
    const bool safe = x > 0 && x < nx - 1 && y > 0 && y < ny - 1 && z > 0 && z < nz - 1;
    // A warp on the broad face of a slab can omit both transverse CPML
    // histories. Mixed edge and wall warps keep the full support checks.
    const bool face = safe && x >= wx && x < nx - wx - 1 && y >= wy && y < ny - wy - 1;
    if (__all_sync(__activemask(), face)) return update(std::integral_constant<Region, ZFace>{});
    if (__all_sync(__activemask(), safe)) return update(std::integral_constant<Region, Absorber>{});
  }
  Environment<Layout, Wall, Separate, Variable> env{p};
  if (env.Valid(Phase * 3, z, y, x))
    Store<Phase, 0>(p, z, y, x, Compute<Phase, Layout, Wall, 0, Separate, Variable>(p, z, y, x));
  if (env.Valid(Phase * 3 + 1, z, y, x))
    Store<Phase, 1>(p, z, y, x, Compute<Phase, Layout, Wall, 1, Separate, Variable>(p, z, y, x));
  if (env.Valid(Phase * 3 + 2, z, y, x))
    Store<Phase, 2>(p, z, y, x, Compute<Phase, Layout, Wall, 2, Separate, Variable>(p, z, y, x));
}
inline bool PrepareOrdinary(const BeamzProgramLaunch&program,int step,Parameters*out,int*layout,
                            bool replay=false, const int32_t* h_terms=nullptr, const int32_t* e_terms=nullptr){
 if(step<0||!program.source_groups||program.source_group_count!=9||program.h_ab.tensor||program.e_ab.tensor)return false;
 *out={};int hl=0;
 const bool dense_e=program.e_ab.inputs[9].element_type==kBeamzF32;
 beamz::cuda::moving::CpmlWidths widths{};
 if (h_terms) {
   if (!e_terms || dense_e || program.e_ab.inputs[9].rank != 2) return false;
   for (int phase = 0; phase < 2; ++phase) {
     const auto& launch = phase ? program.e_ab : program.h_ab;
     if (launch.nterms != 6 || launch.metallic_edges || launch.metric_kind != 2) return false;
     if (!phase) for (int i = 6; i < 12; ++i) if (launch.inputs[i].rank) return false;
     int sizes[3]{};
     for (int term = 0; term < 6; ++term) {
       const auto* meta = (phase ? e_terms : h_terms) + 5 * term;
       const int axis = beamz::cuda::yee::CpmlAxis(term), width = meta[2];
       if (width <= 0 || width != meta[3] || (sizes[axis] && sizes[axis] != width)) return false;
       sizes[axis] = width;
       widths[6 * phase + term] = {width, width};
     }
   }
 }
 if(!MakeMstepCompactEdge(program.h_ab,&out->phase[0],&hl,false,h_terms ? widths.data() : nullptr)||
    !MakeMstepCompactEdge(program.e_ab,&out->phase[1],layout,dense_e,h_terms ? widths.data()+6 : nullptr))return false;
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
template<int Layout, bool Separate=false, bool Variable=false>
inline cudaError_t EnqueueOrdinary(cudaStream_t stream,const Parameters&p,
                                   const BeamzProgramLaunch&program,int step,
                                   bool magnetic_only,
                                   const BeamzNativeStepEffects* effects){
 const auto effect=[&](int stage){
   return effects?effects->enqueue(stream,program,stage,step,effects->context):cudaSuccess;
 };
 auto status=effect(0);if(status!=cudaSuccess)return status;
 const int nx = p.physical_n[2] + 1, ny = p.physical_n[1] + 1, nz = p.physical_n[0] + 1;
 const bool strips = Layout == 2 && p.phase[0].metric_kind == 2 && nx * ny >= 128 * 1024 &&
                     ny >= kRows && nz <= 65535 && ny <= kRows * 65535;
 constexpr int threads = 256;
 const dim3 blocks = strips ? dim3((nx * kRows - 1) / threads + 1, nz, (ny - 1) / kRows + 1)
                            : dim3((nx * ny * nz - 1) / threads + 1);
 OrdinaryPhase<0,Layout,Separate,Variable><<<blocks,threads,0,stream>>>(p);
 status=cudaGetLastError();if(status!=cudaSuccess)return status;
 if constexpr (Separate) {
   status=BeamzEnqueueSourcePhase(stream,program.h_ab,program.e_ab,program.source_groups,9,1,step);
   if(status!=cudaSuccess)return status;
 }
 status=effect(1);if(status!=cudaSuccess||magnetic_only)return status;
 OrdinaryPhase<1,Layout,Separate,Variable><<<blocks,threads,0,stream>>>(p);
 status=cudaGetLastError();if(status!=cudaSuccess)return status;
 if constexpr (Separate) {
   status=BeamzEnqueueSourcePhase(stream,program.h_ab,program.e_ab,program.source_groups,9,2,step);
   if(status!=cudaSuccess)return status;
 }
 status=effect(2);if(status!=cudaSuccess)return status;
 if(program.monitors){
   status=BeamzEnqueueDftGroups(stream,program.h_ab,program.e_ab,*program.monitors,step,program.nsteps);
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
                                    const BeamzNativeStepEffects* effects,
                                    const int32_t* h_terms, const int32_t* e_terms){
 using namespace beamz::cuda::compiled_native;
 const auto validation=BeamzValidateNativeProgram(program);if(validation)return validation;
 Parameters initial;int layout=0;if(!PrepareOrdinary(program,0,&initial,&layout,false,h_terms,e_terms))
   return BeamzLaunchProgramEffects(opaque_stream,program,effects);
 // Coincident contributions use the same ordered multiply/add in the
 // batched source kernel. Keep single-source FMA and adjoint replay fused.
 bool separate = layout == 2 && program.h_ab.metric_kind == 2;
 for (const auto& source : initial.sources) separate &= source.count != 1;
 if (h_terms && !separate) return BeamzLaunchProgramEffects(opaque_stream,program,effects);
 const auto stream=static_cast<cudaStream_t>(opaque_stream);
 std::string key=BeamzGraphKey("trace-ordinary-d8631589fcbaea4163da01ab6167261c2a891fe8787a478aab4bc843f26a9f22",opaque_stream,program);
 if(effects)key+=effects->key;
 if (h_terms) for (const auto& phase : initial.phase)
   for (const auto& psi : phase.psi) key.append(reinterpret_cast<const char*>(&psi.low), sizeof(psi.low));
 const auto enqueue=[&]()->cudaError_t{
  for(int step=0;step<program.nsteps;++step){auto p=initial;p.macro_step=step;
   const auto status = h_terms ? EnqueueOrdinary<2,true,true>(stream,p,program,step,false,effects) :
       separate ? EnqueueOrdinary<2,true>(stream,p,program,step,false,effects) :
                  EnqueueSelectedOrdinary(stream,p,program,step,layout,false,effects);
   if(status!=cudaSuccess)return status;
  }return cudaSuccess;
 };
 return BeamzLaunchGraph(stream,key,(program.h_ab.cuda_flags&beamz::cuda::abi::kBeamzGraphCache)!=0,program.graph_cache_capacity,enqueue);
}

int BeamzLaunchTracedProgram(void* stream, const BeamzProgramLaunch& program) {
 return BeamzLaunchTracedProgramEffects(stream,program,nullptr);
}
