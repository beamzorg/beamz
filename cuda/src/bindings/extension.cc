#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "abi_layout.h"
#include "ffi_handler.h"

namespace nb = nanobind;
using namespace beamz::cuda::abi;

void RegisterNativeCuda(nb::module_& module);

NB_MODULE(_cuda, module) {
  RegisterNativeCuda(module);
  module.attr("coherent_backend_version") = 1;
  module.attr("cuda_architectures") = BEAMZ_CUDA_TARGETS;
  for (const char* capability : {"compiled_adjoint_region", "compiled_adjoint_local_region",
       "compiled_adjoint_replay", "compiled_adjoint_general_replay",
       "compiled_adjoint_curl_replay", "compiled_adjoint_decay_replay", "compiled_adjoint_chunk",
       "compiled_adjoint_compact", "compiled_adjoint_batched_dft"})
    module.attr(capability) = true;
  module.def("registrations", []() {
    nb::dict registrations;
    const auto bind = [&](const char* name, XLA_FFI_Handler* handler) {
      registrations[name] = nb::capsule(reinterpret_cast<void*>(handler));
    };
    bind(kStreamedTarget, beamz_cuda_streamed);
    bind(kShardedTarget, beamz_cuda_sharded);
    bind(kProgramTarget, beamz_cuda_program);
    bind(kMstepTarget, beamz_cuda_mstep);
#if BEAMZ_CUDA_MSTEP_FULL_INTERMEDIATES
    // Additive capability contract: this implementation never dereferences
    // compact field scratch. Older callers/registrations remain unchanged.
    bind(kMstepFullIntermediatesTarget, beamz_cuda_mstep);
#endif
    bind(kAdjointTarget, beamz_cuda_adjoint);
    bind(kMaterialAdjointTarget, beamz_cuda_material_adjoint);
    bind(kTensorMediaTarget, beamz_cuda_tensor_media);
    return registrations;
  });
}
