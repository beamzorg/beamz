#ifndef BEAMZ_CUDA_KERNELS_H_
#define BEAMZ_CUDA_KERNELS_H_

#include <cuda_runtime_api.h>

#include "launch.h"

// Rank-one tables and either dense or block-packed signed codes.
inline bool BeamzHasPackedTables(const BeamzLaunch &launch) {
  for (int c = 0; c < 3; ++c) {
    const auto &codes = launch.inputs[9 + c];
    if (launch.inputs[6 + c].rank != 1 || codes.element_type != kBeamzS32 ||
        (codes.rank != 1 && codes.rank != 2)) return false;
  }
  return true;
}


cudaError_t BeamzEnqueueElectricCurl(cudaStream_t stream, const BeamzLaunch& launch,
                                   const BeamzBuffer* curls, const BeamzBuffer* old_e,
                                   bool last_step);

cudaError_t BeamzEnqueueMstepCore(cudaStream_t stream, const BeamzLaunch &h,
                                  const BeamzLaunch &e,
                                  const BeamzBuffer *final_fields,
                                  const BeamzBuffer &masks,
                                  const BeamzBuffer &bounds);
cudaError_t BeamzEnqueueMstepEdge(cudaStream_t stream, const BeamzLaunch &phase,
                                  const BeamzBuffer &cells, int ny, int nx);
// Optional internal schedule. External FFI buffers and the Python plan stay
// unchanged; packed/scalar-H cores publish only allocated intermediate cells.
bool BeamzMstepCanPublish(const BeamzLaunch &h, const BeamzLaunch &e);
cudaError_t BeamzEnqueueMstepCorePublish(
    cudaStream_t stream, const BeamzLaunch &h, const BeamzLaunch &e,
    const BeamzBuffer *final_fields, const BeamzBuffer *publication_fields,
    const BeamzBuffer &slots, const BeamzBuffer &masks, const BeamzBuffer &bounds);
cudaError_t BeamzEnqueueMstepEdgeAndPublish(
    cudaStream_t stream, const BeamzLaunch &phase, const BeamzBuffer &cells,
    const BeamzBuffer *publication_fields, const BeamzBuffer &slots,
    const BeamzBuffer &masks, const BeamzBuffer &bounds, int ny, int nx);
cudaError_t BeamzEnqueueMstepEdgeFull(
    cudaStream_t stream, const BeamzLaunch &phase, const BeamzBuffer &cells,
    int ny, int nx);

cudaError_t BeamzEnqueueTemporalCpml(cudaStream_t stream, const BeamzLaunch &h,
    const BeamzLaunch &e, const BeamzBuffer *final_fields,
    const BeamzSourceGroupLaunch *groups, int step, BeamzBuffer publication, int tile = 0);

cudaError_t BeamzEnqueueSpatialCpml(cudaStream_t stream, const BeamzLaunch &h,
    const BeamzLaunch &e, const BeamzSourceGroupLaunch *groups, int step);

// Leaf launchers enqueue one operation and own no graph or timestep policy.
cudaError_t BeamzValidatePhase(const BeamzLaunch &launch);
cudaError_t BeamzEnqueuePhase(void *stream, const BeamzLaunch &launch);
cudaError_t BeamzEnqueueCpmlPhase(cudaStream_t stream,
                                  const BeamzLaunch &launch);
cudaError_t BeamzEnqueueCpmlShell(cudaStream_t stream,
                                  const BeamzLaunch &launch);
cudaError_t BeamzEnqueueCpmlCore(cudaStream_t stream, const BeamzLaunch &h,
                                 const BeamzLaunch &e,
                                 const BeamzSourceGroupLaunch *groups, int step,
                                 int tile = 0, bool band = false);
cudaError_t BeamzEnqueueCpmlPairBand(cudaStream_t stream, const BeamzLaunch &h,
                                     const BeamzLaunch &e,
                                     const BeamzSourceGroupLaunch *groups,
                                     int step);
cudaError_t BeamzEnqueueCpmlPairCore(cudaStream_t stream, const BeamzLaunch &h,
                                     const BeamzLaunch &e,
                                     const BeamzBuffer *final_fields,
                                     const BeamzSourceGroupLaunch *groups,
                                     int step, BeamzBuffer publication = {},
                                     int tile = 0);
cudaError_t BeamzEnqueueFusedFullStep(cudaStream_t stream,
                                      const BeamzLaunch &h_launch,
                                      const BeamzLaunch &e_launch);
cudaError_t BeamzEnqueueSourceGroup(cudaStream_t stream,
                                    const BeamzLaunch &launch,
                                    const BeamzBuffer &target,
                                    const BeamzSourceGroupLaunch &group,
                                    int32_t step);
cudaError_t BeamzEnqueueSourcePhase(cudaStream_t stream,
                                    const BeamzLaunch &h_launch,
                                    const BeamzLaunch &e_launch,
                                    const BeamzSourceGroupLaunch *groups,
                                    int32_t count, int timing, int32_t step,
                                    bool shell_only = false,
                                    int inner_margin = -1);
cudaError_t BeamzEnqueueDftGroups(cudaStream_t stream,
                                  const BeamzLaunch &h_launch,
                                  const BeamzLaunch &e_launch,
                                  const BeamzDftGroupLaunch &monitors,
                                  int32_t step);

cudaError_t BeamzEnqueueBatchedDftGroups(
    cudaStream_t stream, const BeamzLaunch& h_launch, const BeamzLaunch& e_launch,
    const BeamzDftGroupLaunch& monitors, int32_t step);

cudaError_t BeamzEnqueueDftPhases(cudaStream_t stream, float dt,
                                          const BeamzDftGroupLaunch& monitors,
                                          int32_t first_step, int32_t steps);

// Transpose the linear vector-DFT acquisition, adding directly to the six
// incoming field cotangents in Ex/Ey/Ez/Hx/Hy/Hz order.
cudaError_t BeamzEnqueueDftTranspose(cudaStream_t stream,
                                    const BeamzBuffer* field_cotangents,
                                    float dt,
                                    const BeamzDftGroupLaunch& monitors,
                                    int32_t phase_step);

cudaError_t BeamzEnqueueDftPair(cudaStream_t stream, const BeamzLaunch &h1,
                                const BeamzLaunch &e1, const BeamzLaunch &h2,
                                const BeamzLaunch &e2,
                                const BeamzDftGroupLaunch &monitors, int step);

#endif // BEAMZ_CUDA_KERNELS_H_
