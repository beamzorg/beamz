"""Measure full Adam iterations including modal projection, gradient and update."""

import argparse
import json
import platform
from time import perf_counter

import numpy as np

import beamz as bz
from beamz.optimization import (
    AdamOptimizer,
    FilterProject,
    InverseDesign,
    TopologyDesignRegion,
)

CASES = ("bend", "splitter", "demux", "volumetric")


def workload(case, backend, gradient, run_fs):
    """Three-dimensional CPML devices with a common input and design footprint."""
    dx = 1e-7
    f = bz.LIGHT_SPEED / 1e-6
    guide = bz.Material(4)
    design = bz.Design(width=4e-6, height=4e-6, depth=1.6e-6, material=bz.Material(1))
    design += bz.Rectangle(
        position=(0, 1.7e-6, 0.6e-6),
        width=1.4e-6,
        height=0.6e-6,
        depth=0.4e-6,
        material=guide,
    )
    modes = bz.ModeSpec(num_modes=1, polarization="te")
    port = (0, 1.2e-6, 1.2e-6)
    source = bz.ModeSource(
        center=(0.7e-6, 2e-6, 0.8e-6),
        size=port,
        direction="+",
        mode_spec=modes,
        source_time=bz.GaussianPulse(freq0=f, fwidth=0.18 * f, offset=2),
    )
    freqs = [0.95 * f, 1.05 * f] if case == "demux" else [f]
    outputs = []
    if case == "bend":
        design += bz.Rectangle(
            position=(1.7e-6, 3e-6, 0.6e-6),
            width=0.6e-6,
            height=1e-6,
            depth=0.4e-6,
            material=guide,
        )
        outputs.append(
            bz.ModeMonitor(
                center=(2e-6, 3.4e-6, 0.8e-6),
                size=(1.2e-6, 0, 1.2e-6),
                mode_spec=modes,
                freqs=freqs,
                name="a",
            )
        )
    else:
        for name, y in zip("ab", (1.4e-6, 2.6e-6), strict=True):
            design += bz.Rectangle(
                position=(2.6e-6, y - 0.3e-6, 0.6e-6),
                width=1.4e-6,
                height=0.6e-6,
                depth=0.4e-6,
                material=guide,
            )
            outputs.append(
                bz.ModeMonitor(
                    center=(3.3e-6, y, 0.8e-6),
                    size=port,
                    mode_spec=modes,
                    freqs=freqs,
                    name=name,
                )
            )
    simulation = bz.Simulation(
        design=design,
        resolution=dx,
        run_time=run_fs * 1e-15,
        sources=[source],
        monitors=outputs,
        boundaries=[bz.PML(thickness=0.3e-6, formulation="cpml")],
    )
    region = TopologyDesignRegion(
        center=(2e-6, 2e-6, 0.8e-6),
        size=(1.2e-6, 2.0e-6, 0.4e-6),
        eps_bounds=(1, 4),
        pixel_size=dx,
        transformations=[FilterProject(0.15e-6, beta=2)],
        parameterization="volumetric" if case == "volumetric" else "planar",
    )
    return InverseDesign(
        simulation=simulation,
        design_region=region,
        backend=backend,
        gradient_backend=gradient,
        checkpoint_interval=64 if backend == "jax" else None,
    )


def objective(data):
    a = abs(data["a"].amps.sel(direction="+", mode_index=0).values) ** 2
    if "b" not in data:
        return a[0]
    b = abs(data["b"].amps.sel(direction="+", mode_index=0).values) ** 2
    if len(a) == 2:
        return 0.5 * (a[0] + b[1] - b[0] - a[1])
    return (a + b - (a - b) ** 2)[0]


def benchmark(case, backend, gradient, run_fs, steps):
    start = perf_counter()
    design = workload(case, backend, gradient, run_fs)
    setup = perf_counter() - start
    result = AdamOptimizer(design=design, learning_rate=0.03).run(
        objective, steps=steps
    )
    history = result.history
    sim = design.simulation
    return dict(
        case=case,
        platform=platform.platform(),
        backend=backend,
        gradient=gradient,
        grid=sim.grid.shape,
        timesteps=sim.num_steps,
        setup_s=setup,
        first_s=history[0].elapsed_seconds,
        median_warm_s=float(np.median([s.elapsed_seconds for s in history[1:]])),
        scores=[s.objective_before for s in history],
        gradient_norms=[s.gradient_norm for s in history],
        plan=dict(design.execution_plan or {}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--backend", choices=("jax", "metal"), default="metal")
    parser.add_argument(
        "--gradient", choices=("autodiff", "frequency", "adjoint"), default="autodiff"
    )
    parser.add_argument("--run-fs", type=float, default=500)
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps must include a cold and a warm iteration")
    for case in args.case:
        print(
            json.dumps(
                benchmark(case, args.backend, args.gradient, args.run_fs, args.steps)
            ),
            flush=True,
        )
