# RTX 3090: when does temporal blocking win?

Native CUDA on one 24 GiB RTX 3090 (82 SMs, 250 W, ABI 32, JAX 0.10.2).
Relative to `4588ca45`, the calibrated planner charges 100 instead of 400 ns
per observation key at startup. At 192×384×384 and 224 steps, that reduces the
estimated startup penalty from 508 to 253 ms; the measured difference between
the two schedules' first-minus-warm times was 180 ms. No kernel changes.

## First solve

Each interval spans the **last sampled ordinary win and first temporal win**
or the corresponding automatic decisions. These are not exact thresholds.
Ordinary is `streamed` (O); temporal is `mstep` at depth 16 (T).

| Grid (z×y×x) | Measured switch, steps | Old auto | Calibrated auto (replay) |
|---|---:|---:|---:|
| 128×256×256 | 192–256 | 512–640 | 256–384 |
| 96×385×344 | 128–192 | 320–352 | 128–192 |
| 192×384×384 | 64–128 | 224–256 | 64–128 |

Replaying the measured resource counts, the calibrated planner chose the faster
first solve in 24/25 cases, up from 15/25. At 128×256×256 and 256 steps it chose O
although T was 2.9% faster. Warm solves cross earlier: at 384 steps, T first
beat O between 104×208×208 and 112×224×224 in the 1:2:2 sweep.

We remeasured six changed decisions with both planners on hardware. Median
`auto` wall times in ms (first / warm), four fresh pairs each. All 24 pairs
favored the calibrated schedule on both metrics.

| Grid | Steps | Old auto (O) | Calibrated auto (T) |
|---|---:|---:|---:|
| 128×256×256 | 384 | 770.8 / 555.7 | 732.6 / 389.6 |
| 128×256×256 | 512 | 925.0 / 731.5 | 794.9 / 458.9 |
| 96×385×344 | 256 | 743.1 / 516.4 | 673.7 / 318.4 |
| 192×384×384 | 128 | 921.9 / 524.7 | 834.8 / 271.0 |
| 192×384×384 | 192 | 1159.6 / 767.3 | 972.9 / 397.8 |
| 192×384×384 | 224 | 1293.7 / 873.3 | 1065.6 / 466.5 |

## Independent check

On [13 held-out cases](rtx3090-schedule/held-out.csv), compare the selected
schedule with the lower of the two forced medians, not with the time of a
separate auto run. The old decisions are replays; the new ones ran on GPU.
First-solve matches rose from **6 to 12** and warm matches from **3 to 9**.
At 160×320×320 and 128 steps, T won by only 0.57% first but 35% warm; auto
kept O. The 10% gate is a **prediction**, not a guaranteed saving. Agreement
with requiring a measured first-solve gain over 10% fell from 11/13 to 7/13,
although T was faster in every pair for all six changed decisions.

## Why depth 16 remains the default

We separately tested preferring depth 12 when it filled complete 16-block
slabs but depth 16 left a partial slab. It improved both medians on 15/17
temporal cases, saving 4.4–9.1% on the first solve at 384 steps. At 1,344
steps it lost all three warm pairs on both 128×256×256 and 192×384×384
(0.48% and 0.67% slower). We dropped that rule. The experiment changed no
ordinary/temporal decisions and matched all DFT fields and weights across
216 additional solves. Selecting the faster schedule does not guarantee
the fastest depth.

## Method

Use `build_simulation` from `scripts/benchmark_cuda_realistic.py` with binary
material, mode source, CPML12, two field monitors (mode for the last CSV row)
and three frequencies. Rotate schedules in a conditioned CUDA context. Time
`sim.run(backend="cuda", schedule=choice, progress=False, performance=True)`
through monitor synchronization, excluding construction. Check `cuda_plan`
for native binding, actual depth, blocks and tail. Repeat on the same simulation
for warm samples; clear the compiled cache before each fresh trial. The sweep
used 3–5 fresh and 3–9 warm samples per option; validation used one warm per
fresh trial. DFT fields and weights matched bitwise across schedules in both
studies (690 and 438 solves, including depth sweeps). Some short runs had zero
signal at both monitors. Timings are not guarantees for other GPUs or scenes.

Run the CPU planner replay tests with `python -m pytest tests/unit/test_cuda_coherent_backend.py -k measured_startup_crossover`.
For a single hardware spot check from the checkout root:

```python
from argparse import Namespace
from time import perf_counter
import jax
from scripts.benchmark_cuda_realistic import build_simulation

for choice in ("streamed", "auto", "mstep"):
    sim = build_simulation(Namespace(shape=(128, 256, 256), steps=512, pml=12,
        monitors=2, frequencies=3, material="binary", source="mode", monitor_type="field"))
    for phase in ("first", "warm"):
        start = perf_counter()
        result = sim.run(backend="cuda", schedule=choice, progress=False, performance=True)
        jax.block_until_ready([(mon.dft_fields, mon.dft_weight_sum) for mon in result.monitors.values()])
        seconds = perf_counter() - start
        assert result.cuda_plan["binding"] == "native"
        print(choice, phase, seconds, result.cuda_plan["schedule"], result.cuda_plan["depth"])
    sim.clear_compiled_cache()
```
