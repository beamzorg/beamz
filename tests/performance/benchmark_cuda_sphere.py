"""Time a native FP32 Yee solve with a dielectric sphere and one Ez trace."""

import argparse
import gc
import json
import math
import time
from pathlib import Path
from statistics import median

import numpy as np

import beamz as bz
from beamz.design import MaterialGrid

MESH_UM = 0.05


def sphere_materials(n):
    """Evaluate the sphere only in its bounding box on each staggered grid."""
    nodes = np.arange(n + 1) * MESH_UM - n * MESH_UM / 2
    centers = (nodes[1:] + nodes[:-1]) / 2
    yee = {}
    for i, name in enumerate(("eps_x", "eps_y", "eps_z")):
        axes = [centers if j == i else nodes for j in range(3)]
        box = [np.flatnonzero(abs(axis) <= 0.8) for axis in axes]
        x, y, z = (axis[indices] for axis, indices in zip(axes, box, strict=True))
        inside = x**2 + y[:, None] ** 2 + z[:, None, None] ** 2 <= 0.8**2
        values = np.ones(tuple(len(a) for a in reversed(axes)), np.float32)
        values[np.ix_(*reversed(box))] = np.where(inside, 1.45**2, 1.0)
        yee[name] = values
    return yee


def build(n, cpml, steps, offset_y):
    dx = MESH_UM * 1e-6
    dt = 0.99 * MESH_UM * 1e-6 / (299792458 * math.sqrt(3))
    yee = sphere_materials(n)
    grid = MaterialGrid(
        permittivity=yee["eps_z"][:, :n, :n],
        conductivity=0.0,
        permeability=1.0,
        resolution=dx,
        shape=(n, n, n),
        yee_materials=yee,
        smoothing="farjadpour_diagonal",
    )
    y, z = n // 2 + offset_y, n // 2 - 1
    frequency = 299792458 / 1.5e-6
    sigma = 3 / frequency
    t = np.arange(1, steps + 1) * dt
    u = (t - 4 * sigma) / sigma
    pulse = np.exp(-0.5 * u * u) * np.sin(2 * np.pi * frequency * t)
    drive = bz.CustomSource(
        component="Ez",
        timing="e",
        index=(z, y, n // 4),
        coeff=1.0,
        waveform=pulse.astype(np.float32),
        target_shape=yee["eps_z"].shape,
    )
    probe = bz.FieldRecorder(
        components=("Ez",),
        interval=1,
        name="probe",
        center=((3 * n // 4) * dx, y * dx, (z + 0.5) * dx),
        size=(0, 0, 0),
    )
    return bz.Simulation(
        material_grid=grid,
        time=np.arange(steps) * dt,
        sources=[drive],
        monitors=[probe],
        boundaries=[bz.PML(edges="all", thickness=cpml * dx, formulation="cpml")],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=256)
    parser.add_argument("--cpml", type=int, default=8)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--offset-y", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pause", type=float, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    n, p = args.cells, args.cpml
    if p < 1 or n // 4 <= p or not p <= n // 2 + args.offset_y < n - p:
        parser.error("Choose a positive CPML width with both nodes in the interior")
    if args.steps < 2 or args.repeats < 0 or args.pause < 0:
        parser.error("Require at least two steps and nonnegative repeats and pause")
    simulation = build(n, p, args.steps, args.offset_y)
    samples = []

    def sample():
        gc.collect()
        time.sleep(args.pause)
        start = time.perf_counter()
        result = simulation.run(backend="cuda", performance=True)
        trace = np.asarray(result.monitor("probe").fields["Ez"]).reshape(-1).copy()
        wall = time.perf_counter() - start
        assert result.performance.steps == args.steps
        assert result.cuda_plan["binding"] == "native"
        assert trace.size == args.steps and np.isfinite(trace).all() and trace.any()
        loop = result.performance.runtime_s
        samples.append(
            dict(loop_s=loop, wall_s=wall, nominal_gcups=n**3 * args.steps / loop / 1e9)
        )
        print(len(samples) - 1, samples[-1], flush=True)
        return trace, result.cuda_plan

    first, plan = sample()
    for _ in range(args.repeats):
        trace, _ = sample()
        np.testing.assert_array_equal(trace, first)
    keys = (
        "schedule",
        "depth",
        "payload_bytes",
        "packed_temporal",
        "mirror_y",
        "skip_empty",
        "monitor_cone",
    )
    report = dict(
        cells=n,
        cpml=p,
        steps=args.steps,
        offset_y=args.offset_y,
        pause_s=args.pause,
        samples=samples,
        plan={k: plan[k] for k in keys if k in plan},
    )
    if args.repeats:
        report["warm_median"] = {
            k: median(r[k] for r in samples[1:]) for k in samples[0]
        }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.save(args.output.with_suffix(".npy"), first)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
