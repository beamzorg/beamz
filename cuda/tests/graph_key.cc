#include <cstdio>

#include "graph.h"

int main() {
  BeamzDftGroupLaunch monitors{};
  BeamzProgramLaunch program{};
  program.monitors = &monitors;
  const auto baseline = BeamzGraphKey("test", nullptr, program);
  BeamzBuffer* buffers[] = {
      &monitors.indices, &monitors.weights, &monitors.frequencies,
      &monitors.component_masks, &monitors.counts, &monitors.codes,
      &monitors.windows, &monitors.dft_re, &monitors.dft_im,
      &monitors.dft_weight, &monitors.phase_sin, &monitors.phase_cos,
      &monitors.phase_window, &monitors.pair_samples, &monitors.time,
      &monitors.current_step, &monitors.elapsed_steps};
  int storage = 0;
  for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); ++i) {
    buffers[i]->data = &storage;
    const auto changed = BeamzGraphKey("test", nullptr, program);
    if (changed == baseline) {
      std::fprintf(stderr, "Graph key ignored monitor buffer %zu\n", i);
      return 1;
    }
    // Replay must read the current contents at the bound address; the value
    // itself must not generate a fresh graph key for every timestep.
    storage += 1;
    if (changed != BeamzGraphKey("test", nullptr, program)) return 2;
    buffers[i]->data = nullptr;
  }
  float sample = 0.f;
  monitors.compensation = &sample;
  if (baseline == BeamzGraphKey("test", nullptr, program)) return 8;
  monitors.compensation = nullptr;
  monitors.window.data = &sample;
  const auto window = BeamzGraphKey("test", nullptr, program);
  if (window == baseline) return 6;
  for (int* dimension : {&monitors.window.stride, &monitors.window.gather_blocks,
                         &monitors.window.reduce_blocks}) {
    *dimension = 1;
    if (window == BeamzGraphKey("test", nullptr, program)) return 7;
    *dimension = 0;
  }
  monitors.window.data = nullptr;
  BeamzTensorLaunch tensor{};
  program.e_ab.tensor = &tensor;
  const auto tensor_baseline = BeamzGraphKey("test", nullptr, program);
  if (tensor_baseline == baseline) return 3;
  BeamzBuffer* tensor_buffers[] = {
      &tensor.cross, &tensor.origin, &tensor.widths[0], &tensor.widths[1],
      &tensor.widths[2], &tensor.curls[0], &tensor.curls[1], &tensor.curls[2]};
  for (auto* buffer : tensor_buffers) {
    buffer->data = &storage;
    if (tensor_baseline == BeamzGraphKey("test", nullptr, program)) return 4;
    buffer->data = nullptr;
    buffer->dims[0] = 1;
    if (tensor_baseline == BeamzGraphKey("test", nullptr, program)) return 5;
    buffer->dims[0] = 0;
  }
  return 0;
}
