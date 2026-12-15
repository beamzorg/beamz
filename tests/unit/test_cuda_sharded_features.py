"""Numerical coverage of the production sharded C++ cells through CPU FFI."""

from __future__ import annotations

import os
from itertools import product
from unittest.mock import patch

import jax
import numpy as np
import pytest

import beamz as bz
from tests.cpu_devices import run_on_cpu_devices
from tests.cuda_cases import assert_sharded_state_close, mode_simulation, seed_state
from tests.unit.cuda_host_contract import native_cpu_backend


def compare(sim, *, state=None, steps=None, counts=(4,), continuation=False):
    state = seed_state(sim) if state is None else state
    steps = sim.num_steps if steps is None else steps
    reference = sim.advance(
        num_steps=steps, state=state, backend="jax", progress=False
    ).state
    for count in counts:
        for axis in ("z", "y", "x"):
            cfg = dict(axis=axis, num_devices=count, backend="cpu")
            actual = sim.advance(
                num_steps=steps,
                state=state,
                backend="cuda_streamed",
                sharding=cfg,
                progress=False,
            ).state
            assert_sharded_state_close(reference, actual)
            if continuation:
                first = sim.advance(
                    num_steps=steps // 2,
                    state=state,
                    backend="cuda_streamed",
                    sharding=cfg,
                    progress=False,
                ).state
                # Change the partition axis for the second segment. Packed CPML
                # continuation must not silently reset when storage changes.
                cfg["axis"] = {"x": "y", "y": "z", "z": "x"}[axis]
                continued = sim.advance(
                    num_steps=steps - steps // 2,
                    state=first,
                    backend="cuda_streamed",
                    sharding=cfg,
                    progress=False,
                ).state
                assert_sharded_state_close(actual, continued)
                resumed_jax = sim.advance(
                    num_steps=steps - steps // 2,
                    state=first,
                    backend="jax",
                    progress=False,
                ).state
                assert_sharded_state_close(reference, resumed_jax)


def run_case(case):
    from tests.cuda_cases import (
        feature_simulation,
        nonuniform_simulation,
    )
    from tests.performance.h100_workloads import H100Workload

    with native_cpu_backend():
        if case == "cpml":
            sim = H100Workload(
                name="cpml_sharding",
                shape_zyx=(9, 10, 11),
                timesteps=32,
                resolution=80e-9,
                pml_cells=2,
                cpml=True,
                heterogeneous=True,
                source=True,
                monitor=True,
            ).build()
            compare(sim, counts=(2, 4), continuation=True)
        elif case == "boundaries":
            for profile in (
                "conductive",
                "sponge",
                "mixed_faces",
                "asymmetric_cpml",
                "multiple_sources",
                "overlapping_sources",
                "h_source",
                "gaussian_beam",
                "multiple_monitors",
                "cpml_multiple_monitors",
            ):
                print(profile, flush=True)
                compare(feature_simulation(profile))
            # More than two slabs use the dynamic-batch path in the reference.
            # Include an overlapping third source to check additive ownership.
            sim = feature_simulation("multiple_sources")
            compare(sim.updated_copy(sources=(*sim.sources, sim.sources[0])))
        elif case == "nonuniform":
            for metric in ("axis_uniform", "rectilinear"):
                for cpml in (False, True):
                    sim, state = nonuniform_simulation(metric_kind=metric, cpml=cpml)
                    compare(sim, state=state, continuation=cpml)
        elif case == "tensor":
            from tests.unit.test_execution_backend import _full_tensor_3d_simulation

            base = _full_tensor_3d_simulation()
            for cpml in (False, True):
                sim = bz.Simulation(
                    material_grid=base._material_grid(),
                    time=np.arange(12) * 1e-10,
                    boundaries=[bz.PML(thickness=0.05, formulation="cpml")]
                    if cpml
                    else [bz.PEC(edges="all")],
                )
                compare(sim, continuation=cpml)
        elif case == "mode":
            sim = mode_simulation()
            compare(sim)
        elif case == "recording":
            sim = H100Workload(
                name="recorded_sharding",
                shape_zyx=(9, 10, 11),
                timesteps=12,
                resolution=80e-9,
                pml_cells=2,
                cpml=True,
                source=True,
            ).build()
            sim = sim.updated_copy(
                monitors=[
                    bz.FieldRecorder(
                        components=("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"), interval=3
                    ),
                ]
            )
            compare(sim)
        elif case == "storage":
            sim = H100Workload(
                name="sharded_storage",
                shape_zyx=(13, 14, 21),
                timesteps=24,
                resolution=80e-9,
                pml_cells=2,
                cpml=True,
            ).build()
            state = seed_state(sim)
            reference = sim.advance(
                num_steps=24, state=state, backend="jax", progress=False
            ).state
            cfg = dict(axis="x", num_devices=4, backend="cpu")
            results = []
            programs = []
            for order, expected_axes in (
                ("012", (0, 1, 2)),
                ("201", (2, 0, 1)),
                ("120", (1, 2, 0)),
            ):
                with patch.dict(os.environ, {"BEAMZ_CUDA_STORAGE_AXES": order}):
                    program = sim.compile(
                        num_steps=24, backend="cuda_streamed", sharding=cfg
                    )
                    assert program.config.cuda_storage_axes == expected_axes
                    programs.append(program)
                    actual = sim.advance(
                        num_steps=24,
                        state=state,
                        backend="cuda_streamed",
                        sharding=cfg,
                        progress=False,
                    ).state
                    assert_sharded_state_close(reference, actual)
                    results.append(actual)
            assert len({id(program) for program in programs}) == 3
            for result in results[1:]:
                assert_sharded_state_close(results[0], result)
        else:
            raise AssertionError(case)


@pytest.mark.parametrize(
    "case",
    [
        "cpml",
        "boundaries",
        "nonuniform",
        "tensor",
        "mode",
        "recording",
        "storage",
    ],
)
def test_native_sharded_feature_parity_on_cpu(case):
    run_on_cpu_devices(
        4,
        "import sys; from tests.unit.test_cuda_sharded_features import run_case; run_case(sys.argv[1])",
        case,
        timeout=300,
    )


def check_normal_cpml_placement():
    from beamz.simulation.execute import build_scan, runtime_inputs
    from beamz.simulation.sharding import place_tree, prepare_state
    from tests.performance.h100_workloads import H100Workload

    with native_cpu_backend():
        sim = H100Workload(
            name="cpml_placement",
            shape_zyx=(9, 10, 11),
            timesteps=2,
            resolution=80e-9,
            pml_cells=2,
            cpml=True,
            heterogeneous=True,
        ).build()
        for binding, axis in product(("jax", "cuda_streamed"), "zyx"):
            program = sim.compile(
                num_steps=2,
                backend=binding,
                sharding=dict(axis=axis, num_devices=4, backend="cpu"),
            )
            state = runtime_inputs(program, sim.initial_state(), monitor_steps=2)
            with patch(
                "beamz.simulation.sharding._device_reshard",
                side_effect=AssertionError("Host CPML slabs must be placed directly"),
            ):
                placed = prepare_state(program, state, replicated_fields=())
            partition_axis = program.sharding.layout.axis
            for phase in ("h", "e"):
                values = getattr(placed, f"cpml_psi_{phase}_terms")
                terms = getattr(program.boundary.cpml, f"{phase}_terms")
                for value, term in zip(values, terms, strict=True):
                    spec = value.sharding.spec
                    if term.axis == partition_axis:
                        assert spec == jax.sharding.PartitionSpec()
                    else:
                        assert spec[partition_axis] == "fdtd"
            coefficients = place_tree(program, program.coefficients)
            graph = build_scan(program).lower(placed, coefficients).as_text()
            assert graph.count("stablehlo.collective_permute") == 4
            assert "all_gather" not in graph


def test_normal_cpml_slabs_remain_replicated_between_native_phases():
    run_on_cpu_devices(
        4,
        "from tests.unit.test_cuda_sharded_features import check_normal_cpml_placement; check_normal_cpml_placement()",
        timeout=120,
    )
