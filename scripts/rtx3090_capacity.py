"""Statistics and artifacts for the RTX 3090 CUDA capacity sweep.

The hardware runner lives in :mod:`scripts.benchmark_rtx3090_capacity`.  Keeping
the aggregation and rendering here makes the calculations unit-testable without
requiring a CUDA device.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

if __package__:
    from . import rtx3090_benchmark as benchmark
else:
    import rtx3090_benchmark as benchmark


SCHEMA_VERSION = "beamz.performance/rtx3090-capacity-v2"
MODAL_WORKLOAD = "modal_waveguide_cpml"
BARE_WORKLOAD = "bare_pec"


@dataclass(frozen=True, slots=True)
class CapacityMeasurement:
    """One warm, already-compiled capacity-sweep measurement."""

    workload: str
    resolution_nm: float
    grid_zyx: tuple[int, int, int]
    timesteps: int
    warmups: int
    warm_runtime_samples_s: tuple[float, ...]
    setup_s: float
    trace_lower_s: float
    executable_compile_s: float
    source_spec_count: int
    peak_bytes_in_use: int
    peak_pool_bytes: int
    live_bytes_in_use: int
    process_memory_bytes: int
    allocator_limit_bytes: int
    backend: str
    field_precision: str
    cpml_psi_precision: str
    python_version: str
    jax_version: str
    jaxlib_version: str
    beamz_version: str
    cuda_component_version: str
    cuda_abi_version: int
    cuda_flags: int

    def __post_init__(self) -> None:
        if self.workload not in {MODAL_WORKLOAD, BARE_WORKLOAD}:
            raise ValueError(f"unknown capacity workload {self.workload!r}")
        if not math.isfinite(self.resolution_nm) or self.resolution_nm <= 0.0:
            raise ValueError("resolution_nm must be positive and finite")
        if len(self.grid_zyx) != 3 or any(value <= 2 for value in self.grid_zyx):
            raise ValueError("grid_zyx must contain three sizes greater than two")
        if self.timesteps <= 0 or self.warmups <= 0:
            raise ValueError("timesteps and warmups must be positive")
        benchmark.summarize_timings(self.warm_runtime_samples_s)
        durations = (self.setup_s, self.trace_lower_s, self.executable_compile_s)
        if any(not math.isfinite(value) or value < 0.0 for value in durations):
            raise ValueError("setup and compilation durations must be non-negative")
        byte_values = (
            self.peak_bytes_in_use,
            self.peak_pool_bytes,
            self.live_bytes_in_use,
            self.process_memory_bytes,
            self.allocator_limit_bytes,
        )
        if any(value < 0 for value in byte_values):
            raise ValueError("memory measurements must be non-negative")
        if self.allocator_limit_bytes <= 0:
            raise ValueError("allocator_limit_bytes must be positive")
        if self.backend != "cuda_streamed":
            raise ValueError("capacity records require the streamed CUDA backend")
        if self.field_precision != "float32":
            raise ValueError("capacity records require float32 fields")
        if self.cpml_psi_precision not in {"float32", "bfloat16"}:
            raise ValueError("unknown CPML state precision")
        if not all(
            value.strip()
            for value in (
                self.python_version,
                self.jax_version,
                self.jaxlib_version,
                self.beamz_version,
                self.cuda_component_version,
            )
        ):
            raise ValueError("capacity software provenance must be complete")
        if self.cuda_abi_version <= 0 or self.cuda_flags < 0:
            raise ValueError("capacity CUDA provenance is invalid")

    @property
    def cells(self) -> int:
        return math.prod(self.grid_zyx)

    @property
    def updated_cells(self) -> int:
        return self.cells * self.timesteps

    @property
    def timing(self) -> benchmark.TimingStatistics:
        return benchmark.summarize_timings(self.warm_runtime_samples_s)

    @property
    def median_gcups(self) -> float:
        return self.updated_cells / self.timing.median_s / 1e9

    @property
    def gcups_ci95(self) -> tuple[float, float]:
        timing = self.timing
        return (
            self.updated_cells / timing.median_ci95_high_s / 1e9,
            self.updated_cells / timing.median_ci95_low_s / 1e9,
        )

    @property
    def milliseconds_per_step(self) -> float:
        return self.timing.median_s * 1e3 / self.timesteps

    @property
    def peak_memory_gib(self) -> float:
        return self.peak_bytes_in_use / 2**30

    @property
    def peak_pool_gib(self) -> float:
        return self.peak_pool_bytes / 2**30

    @property
    def process_memory_gib(self) -> float:
        return self.process_memory_bytes / 2**30

    @property
    def allocator_utilization(self) -> float:
        return self.peak_pool_bytes / self.allocator_limit_bytes

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["timing"] = asdict(self.timing)
        payload["timing"]["coefficient_of_variation"] = (
            self.timing.coefficient_of_variation
        )
        payload.update(
            {
                "cells": self.cells,
                "updated_cells": self.updated_cells,
                "median_gcups": self.median_gcups,
                "gcups_ci95": self.gcups_ci95,
                "milliseconds_per_step": self.milliseconds_per_step,
                "peak_memory_gib": self.peak_memory_gib,
                "peak_pool_gib": self.peak_pool_gib,
                "process_memory_gib": self.process_memory_gib,
                "allocator_utilization": self.allocator_utilization,
            }
        )
        return payload

    @classmethod
    def from_child_payload(cls, payload: dict[str, Any]) -> CapacityMeasurement:
        return cls(
            workload=str(payload["workload"]),
            resolution_nm=float(payload["resolution_nm"]),
            **benchmark.measurement_fields(payload),
            warmups=int(payload["warmups"]),
            setup_s=float(payload["setup_s"]),
            executable_compile_s=float(payload["executable_compile_s"]),
            source_spec_count=int(payload["source_spec_count"]),
            peak_bytes_in_use=int(payload["peak_bytes_in_use"]),
            peak_pool_bytes=int(payload["peak_pool_bytes"]),
            live_bytes_in_use=int(payload["live_bytes_in_use"]),
            process_memory_bytes=int(payload["process_memory_bytes"]),
            allocator_limit_bytes=int(payload["allocator_limit_bytes"]),
            cuda_component_version=str(payload["cuda_component_version"]),
            cuda_abi_version=int(payload["cuda_abi_version"]),
        )


@dataclass(frozen=True, slots=True)
class CapacityFailure:
    """A failed child attempt, normally the upper GPU-memory bracket."""

    workload: str
    resolution_nm: float
    kind: str
    returncode: int
    detail: str


def _measurements_for(
    measurements: Iterable[CapacityMeasurement], workload: str
) -> tuple[CapacityMeasurement, ...]:
    return tuple(
        sorted(
            (item for item in measurements if item.workload == workload),
            key=lambda item: item.cells,
        )
    )


def _linear_fit(
    x_values: Iterable[float], y_values: Iterable[float]
) -> dict[str, float]:
    x = tuple(float(value) for value in x_values)
    y = tuple(float(value) for value in y_values)
    if len(x) != len(y) or len(x) < 3:
        raise ValueError("a linear fit needs at least three paired observations")
    x_mean = statistics.fmean(x)
    y_mean = statistics.fmean(y)
    denominator = sum((value - x_mean) ** 2 for value in x)
    if denominator <= 0.0:
        raise ValueError("linear-fit x values must not all be equal")
    slope = (
        sum(
            (x_value - x_mean) * (y_value - y_mean)
            for x_value, y_value in zip(x, y, strict=True)
        )
        / denominator
    )
    intercept = y_mean - slope * x_mean
    residual = sum(
        (y_value - (intercept + slope * x_value)) ** 2
        for x_value, y_value in zip(x, y, strict=True)
    )
    total = sum((value - y_mean) ** 2 for value in y)
    r_squared = 1.0 - residual / total if total > 0.0 else 1.0
    return {"slope": slope, "intercept": intercept, "r_squared": r_squared}


@dataclass(frozen=True, slots=True)
class CapacitySweep:
    """All successful and failed attempts from one controlled GPU sweep."""

    beamz_revision: str
    device: str
    driver_version: str | None
    cuda_version: str | None
    total_gpu_memory_bytes: int
    baseline_gpu_memory_bytes: int
    allocator_fraction: float
    timesteps: int
    samples: int
    warmups: int
    started_at: str
    completed_at: str
    measurements: tuple[CapacityMeasurement, ...]
    failures: tuple[CapacityFailure, ...] = ()

    def __post_init__(self) -> None:
        if not self.beamz_revision.strip() or not self.device.strip():
            raise ValueError("revision and device must be non-empty")
        if self.total_gpu_memory_bytes <= 0 or self.baseline_gpu_memory_bytes < 0:
            raise ValueError("GPU memory metadata is invalid")
        if not 0.0 < self.allocator_fraction <= 1.0:
            raise ValueError("allocator_fraction must lie in (0, 1]")
        if self.timesteps <= 0 or self.samples < 3 or self.warmups <= 0:
            raise ValueError("invalid benchmark repetition counts")
        if not self.measurements:
            raise ValueError("a capacity sweep needs at least one measurement")
        if any(item.timesteps != self.timesteps for item in self.measurements):
            raise ValueError("all points must use the sweep timestep count")
        if any(
            len(item.warm_runtime_samples_s) != self.samples
            for item in self.measurements
        ):
            raise ValueError("all points must use the sweep sample count")
        provenance = {
            (
                item.backend,
                item.field_precision,
                item.cpml_psi_precision,
                item.python_version,
                item.jax_version,
                item.jaxlib_version,
                item.beamz_version,
                item.cuda_component_version,
                item.cuda_abi_version,
                item.cuda_flags,
            )
            for item in self.measurements
        }
        if len(provenance) != 1:
            raise ValueError("all capacity points must share execution provenance")

    @property
    def modal(self) -> tuple[CapacityMeasurement, ...]:
        return _measurements_for(self.measurements, MODAL_WORKLOAD)

    @property
    def bare(self) -> tuple[CapacityMeasurement, ...]:
        return _measurements_for(self.measurements, BARE_WORKLOAD)

    @staticmethod
    def _workload_summary(points: tuple[CapacityMeasurement, ...]) -> dict[str, Any]:
        if not points:
            return {}
        best = max(points, key=lambda item: item.median_gcups)
        largest_cells = max(item.cells for item in points)
        saturated = tuple(item for item in points if item.cells >= largest_cells / 2.0)
        saturated_gcups = tuple(item.median_gcups for item in saturated)
        summary: dict[str, Any] = {
            "point_count": len(points),
            "best_median_gcups": best.median_gcups,
            "best_gcups_ci95": best.gcups_ci95,
            "best_resolution_nm": best.resolution_nm,
            "best_cells": best.cells,
            "saturated_gcups_median": statistics.median(saturated_gcups),
            "saturated_gcups_min": min(saturated_gcups),
            "saturated_gcups_max": max(saturated_gcups),
            "saturated_point_count": len(saturated),
            "largest_successful_cells": largest_cells,
        }
        if len(saturated) >= 3:
            fit = _linear_fit(
                (item.updated_cells for item in saturated),
                (item.timing.median_s for item in saturated),
            )
            summary["large_domain_runtime_fit"] = fit
            if fit["slope"] > 0.0:
                summary["fit_asymptotic_gcups"] = 1.0 / fit["slope"] / 1e9
        return summary

    @property
    def summary(self) -> dict[str, Any]:
        modal_summary = self._workload_summary(self.modal)
        bare_summary = self._workload_summary(self.bare)
        result: dict[str, Any] = {
            MODAL_WORKLOAD: modal_summary,
            BARE_WORKLOAD: bare_summary,
        }
        if self.modal:
            largest = max(self.modal, key=lambda item: item.cells)
            result["capacity"] = {
                "largest_successful_resolution_nm": largest.resolution_nm,
                "largest_successful_cells": largest.cells,
                "largest_successful_peak_memory_gib": largest.peak_memory_gib,
                "largest_successful_peak_pool_gib": largest.peak_pool_gib,
                "largest_successful_process_memory_gib": largest.process_memory_gib,
                "largest_successful_allocator_utilization": (
                    largest.allocator_utilization
                ),
                "first_gpu_oom_resolution_nm": next(
                    (
                        failure.resolution_nm
                        for failure in self.failures
                        if failure.kind == "gpu_oom"
                        and failure.workload == MODAL_WORKLOAD
                    ),
                    None,
                ),
                "shared_gpu_safety_stop_resolution_nm": next(
                    (
                        failure.resolution_nm
                        for failure in self.failures
                        if failure.kind == "shared_gpu_safety_stop"
                        and failure.workload == MODAL_WORKLOAD
                    ),
                    None,
                ),
            }
            memory_points = tuple(
                item for item in self.modal if item.cells >= largest.cells / 8.0
            )
            if len(memory_points) >= 3:
                memory_fit = _linear_fit(
                    (item.cells for item in memory_points),
                    (item.peak_bytes_in_use for item in memory_points),
                )
                result["capacity"]["active_memory_fit"] = memory_fit
                if memory_fit["slope"] > 0.0:
                    result["capacity"]["fitted_bytes_per_cell"] = memory_fit["slope"]
                    available = largest.allocator_limit_bytes - memory_fit["intercept"]
                    result["capacity"]["fitted_allocator_capacity_cells"] = max(
                        0, int(available / memory_fit["slope"])
                    )
                    fitted_allocator_cells = result["capacity"][
                        "fitted_allocator_capacity_cells"
                    ]
                    if fitted_allocator_cells > 0:
                        result["capacity"]["fitted_allocator_resolution_nm"] = (
                            largest.resolution_nm
                            * (largest.cells / fitted_allocator_cells) ** (1.0 / 3.0)
                        )
                    total_vram_available = (
                        self.total_gpu_memory_bytes - memory_fit["intercept"]
                    )
                    fitted_total_vram_cells = max(
                        0, int(total_vram_available / memory_fit["slope"])
                    )
                    result["capacity"]["fitted_total_vram_capacity_cells"] = (
                        fitted_total_vram_cells
                    )
                    if fitted_total_vram_cells > 0:
                        result["capacity"]["fitted_total_vram_resolution_nm"] = (
                            largest.resolution_nm
                            * (largest.cells / fitted_total_vram_cells) ** (1.0 / 3.0)
                        )
        if modal_summary and bare_summary:
            result["bare_to_modal_best_gcups_ratio"] = (
                bare_summary["best_median_gcups"] / modal_summary["best_median_gcups"]
            )
        return result

    def as_dict(self) -> dict[str, Any]:
        first = self.measurements[0]
        return {
            "schema_version": SCHEMA_VERSION,
            "beamz_revision": self.beamz_revision,
            "device": self.device,
            "driver_version": self.driver_version,
            "cuda_version": self.cuda_version,
            "total_gpu_memory_bytes": self.total_gpu_memory_bytes,
            "baseline_gpu_memory_bytes": self.baseline_gpu_memory_bytes,
            "allocator_fraction": self.allocator_fraction,
            "timesteps": self.timesteps,
            "samples": self.samples,
            "warmups": self.warmups,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "execution_provenance": {
                "backend": first.backend,
                "field_precision": first.field_precision,
                "cpml_psi_precision": first.cpml_psi_precision,
                "python_version": first.python_version,
                "jax_version": first.jax_version,
                "jaxlib_version": first.jaxlib_version,
                "beamz_version": first.beamz_version,
                "cuda_component_version": first.cuda_component_version,
                "cuda_abi_version": first.cuda_abi_version,
                "cuda_flags": first.cuda_flags,
            },
            "measurement_definition": {
                "gcups": "prod(grid_zyx) * timesteps / median_warm_runtime_s / 1e9",
                "timing_boundary": (
                    "warm already-compiled full executable; includes all FDTD "
                    "updates, boundaries, sources, and configured monitors"
                ),
                "capacity_boundary": (
                    "fresh child processes with XLA preallocation disabled; first "
                    "observed GPU OOM is the upper bracket"
                ),
            },
            "summary": self.summary,
            "measurements": [item.as_dict() for item in self.measurements],
            "failures": [asdict(item) for item in self.failures],
        }


def _format_cells(cells: int) -> str:
    if cells >= 1_000_000_000:
        return f"{cells / 1e9:.2f}B"
    if cells >= 1_000_000:
        return f"{cells / 1e6:.2f}M"
    return f"{cells / 1e3:.1f}k"


def _csv_rows(sweep: CapacitySweep) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in sorted(
        sweep.measurements, key=lambda point: (point.cells, point.workload)
    ):
        timing = item.timing
        ci_low, ci_high = item.gcups_ci95
        rows.append(
            {
                "workload": item.workload,
                "resolution_nm": item.resolution_nm,
                "nz": item.grid_zyx[0],
                "ny": item.grid_zyx[1],
                "nx": item.grid_zyx[2],
                "domain_cells": item.cells,
                "timesteps": item.timesteps,
                "median_runtime_s": timing.median_s,
                "median_gcups": item.median_gcups,
                "gcups_ci95_low": ci_low,
                "gcups_ci95_high": ci_high,
                "runtime_cv": timing.coefficient_of_variation,
                "milliseconds_per_step": item.milliseconds_per_step,
                "peak_bytes_in_use": item.peak_bytes_in_use,
                "peak_pool_bytes": item.peak_pool_bytes,
                "process_memory_bytes": item.process_memory_bytes,
                "allocator_limit_bytes": item.allocator_limit_bytes,
                "allocator_utilization": item.allocator_utilization,
                "setup_s": item.setup_s,
                "trace_lower_s": item.trace_lower_s,
                "executable_compile_s": item.executable_compile_s,
                "source_spec_count": item.source_spec_count,
                "backend": item.backend,
                "cpml_psi_precision": item.cpml_psi_precision,
                "cuda_component_version": item.cuda_component_version,
                "cuda_abi_version": item.cuda_abi_version,
                "cuda_flags": item.cuda_flags,
            }
        )
    return rows


def _write_csv(sweep: CapacitySweep, path: Path) -> None:
    rows = _csv_rows(sweep)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _markdown_report(sweep: CapacitySweep) -> str:
    summary = sweep.summary
    modal = summary[MODAL_WORKLOAD]
    bare = summary.get(BARE_WORKLOAD, {})
    capacity = summary["capacity"]
    lines = [
        "# RTX 3090 CUDA FDTD capacity sweep",
        "",
        f"BeamZ revision: `{sweep.beamz_revision}`  ",
        f"Device: `{sweep.device}` ({sweep.total_gpu_memory_bytes / 2**30:.2f} GiB)  ",
        f"CUDA component: `{sweep.measurements[0].cuda_component_version}` / ABI "
        f"`{sweep.measurements[0].cuda_abi_version}`, flags "
        f"`{sweep.measurements[0].cuda_flags}`, CPML state "
        f"`{sweep.measurements[0].cpml_psi_precision}`  ",
        (
            f"Protocol: `{sweep.timesteps}` steps, `{sweep.warmups}` warm-ups, "
            f"`{sweep.samples}` timed samples per point; fixed physical waveguide."
        ),
        "",
        "## Headline results",
        "",
        (
            f"- Realistic mode-source + six-face CPML peak: "
            f"**{modal['best_median_gcups']:.3f} GCUPS** at "
            f"{_format_cells(modal['best_cells'])} cells "
            f"(95% median CI {modal['best_gcups_ci95'][0]:.3f}–"
            f"{modal['best_gcups_ci95'][1]:.3f})."
        ),
        (
            f"- Large-domain realistic plateau: "
            f"**{modal['saturated_gcups_median']:.3f} GCUPS** median across "
            f"{modal['saturated_point_count']} points in the upper half of the "
            "successful cell range."
        ),
    ]
    if bare:
        lines.append(
            f"- Matched bare PEC update peak: **{bare['best_median_gcups']:.3f} "
            f"GCUPS**; {summary['bare_to_modal_best_gcups_ratio']:.2f}× the realistic "
            "peak."
        )
    lines.append(
        f"- Largest safely measured realistic domain: "
        f"**{_format_cells(capacity['largest_successful_cells'])} cells** at "
        f"{capacity['largest_successful_resolution_nm']:.3g} nm, using "
        f"{capacity['largest_successful_peak_memory_gib']:.2f} GiB active, "
        f"{capacity['largest_successful_peak_pool_gib']:.2f} GiB pooled, and "
        f"{capacity['largest_successful_process_memory_gib']:.2f} GiB of process "
        "VRAM."
    )
    if capacity["first_gpu_oom_resolution_nm"] is not None:
        lines.append(
            f"- First GPU OOM: **{capacity['first_gpu_oom_resolution_nm']:.3g} nm**, "
            "which supplies the upper capacity bracket."
        )
    elif capacity["shared_gpu_safety_stop_resolution_nm"] is not None:
        lines.append(
            f"- Shared-GPU safety stop: **"
            f"{capacity['shared_gpu_safety_stop_resolution_nm']:.3g} nm** was not "
            "re-run after the allocation transition closed the T3/Chromium GPU "
            "process twice. The active-memory fit projects "
            f"**{_format_cells(capacity['fitted_allocator_capacity_cells'])} "
            "cells** against the configured allocator limit, but that projection "
            "is not a measured capacity point."
        )
    lines.extend(
        [
            "",
            "## Exact measurements",
            "",
            "| Workload | Resolution | Grid (z×y×x) | Cells | Median GCUPS | 95% CI | Peak active memory | CV |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in sorted(
        sweep.measurements, key=lambda point: (point.cells, point.workload)
    ):
        low, high = item.gcups_ci95
        lines.append(
            f"| {item.workload} | {item.resolution_nm:.3g} nm | "
            f"{item.grid_zyx[0]}×{item.grid_zyx[1]}×{item.grid_zyx[2]} | "
            f"{_format_cells(item.cells)} | {item.median_gcups:.3f} | "
            f"{low:.3f}–{high:.3f} | {item.peak_memory_gib:.2f} GiB | "
            f"{item.timing.coefficient_of_variation * 100:.2f}% |"
        )
    lines.extend(
        [
            "",
            "GCUPS uses the conventional base-cell definition: "
            "`nz × ny × nx × timesteps / warm runtime / 1e9`. Setup, mode solving, "
            "lowering, and first compilation are excluded from warm throughput. The "
            "realistic curve includes heterogeneous materials, a solved 3D mode "
            "source, and PML on all six faces.",
            "",
        ]
    )
    return "\n".join(lines)


def _plot_sweep(sweep: CapacitySweep, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {MODAL_WORKLOAD: "#1f77b4", BARE_WORKLOAD: "#d97706"}
    labels = {
        MODAL_WORKLOAD: "Modal source + CPML",
        BARE_WORKLOAD: "Bare PEC ceiling",
    }
    markers = {MODAL_WORKLOAD: "o", BARE_WORKLOAD: "s"}
    linestyles = {MODAL_WORKLOAD: "-", BARE_WORKLOAD: "--"}
    figure, axes = plt.subplots(2, 2, figsize=(14.2, 10.2), layout="constrained")

    for workload, points in (
        (MODAL_WORKLOAD, sweep.modal),
        (BARE_WORKLOAD, sweep.bare),
    ):
        if not points:
            continue
        cells = [item.cells for item in points]
        gcups = [item.median_gcups for item in points]
        ci = [item.gcups_ci95 for item in points]
        axes[0, 0].errorbar(
            cells,
            gcups,
            yerr=(
                [
                    value - interval[0]
                    for value, interval in zip(gcups, ci, strict=True)
                ],
                [
                    interval[1] - value
                    for value, interval in zip(gcups, ci, strict=True)
                ],
            ),
            color=colors[workload],
            marker=markers[workload],
            linestyle=linestyles[workload],
            capsize=3,
            linewidth=2,
            label=labels[workload],
        )
        axes[0, 1].plot(
            cells,
            [item.milliseconds_per_step for item in points],
            color=colors[workload],
            marker=markers[workload],
            linestyle=linestyles[workload],
            linewidth=2,
            label=labels[workload],
        )
        axes[1, 0].plot(
            cells,
            [item.peak_memory_gib for item in points],
            color=colors[workload],
            marker=markers[workload],
            linestyle=linestyles[workload],
            linewidth=2,
            label=labels[workload],
        )
        axes[1, 1].plot(
            cells,
            [item.timing.coefficient_of_variation * 100.0 for item in points],
            color=colors[workload],
            marker=markers[workload],
            linestyle=linestyles[workload],
            linewidth=2,
            label=labels[workload],
        )

    if sweep.modal:
        modal_cells = [item.cells for item in sweep.modal]
        axes[1, 0].plot(
            modal_cells,
            [item.peak_pool_gib for item in sweep.modal],
            color="#1f77b4",
            marker=".",
            linestyle=":",
            linewidth=1.7,
            label="Modal allocator pool",
        )
        axes[1, 0].plot(
            modal_cells,
            [item.process_memory_gib for item in sweep.modal],
            color="#4b5563",
            marker=".",
            linestyle="-.",
            linewidth=1.5,
            label="Modal process VRAM",
        )

    best = max(sweep.modal, key=lambda item: item.median_gcups)
    axes[0, 0].annotate(
        f"realistic peak {best.median_gcups:.2f} GCUPS",
        xy=(best.cells, best.median_gcups),
        xytext=(8, 12),
        textcoords="offset points",
        fontsize=9,
        color="#174a73",
    )
    allocator_limit_gib = (
        max(item.allocator_limit_bytes for item in sweep.measurements) / 2**30
    )
    axes[1, 0].axhline(
        allocator_limit_gib,
        color="#303030",
        linestyle=":",
        linewidth=1.4,
        label=f"JAX allocator limit ({allocator_limit_gib:.1f} GiB)",
    )
    total_memory_gib = sweep.total_gpu_memory_bytes / 2**30
    axes[1, 0].axhline(
        total_memory_gib,
        color="#111827",
        linestyle="--",
        linewidth=1.2,
        label=f"Physical VRAM ({total_memory_gib:.1f} GiB)",
    )

    axes[0, 0].set_title("FDTD throughput by domain size")
    axes[0, 0].set_ylabel("GCUPS (median, 95% bootstrap CI)")
    axes[0, 1].set_title("Warm time per full timestep")
    axes[0, 1].set_ylabel("milliseconds per timestep")
    axes[1, 0].set_title("Active, pooled, and process GPU memory")
    axes[1, 0].set_ylabel("GiB")
    axes[1, 1].set_title("Warm-run timing variability")
    axes[1, 1].set_ylabel("coefficient of variation (%)")
    for axis in axes.flat:
        axis.set_xscale("log")
        axis.set_xlabel("domain cells (log scale)")
        axis.grid(alpha=0.2, which="both")
        axis.legend(loc="best")
    axes[0, 1].set_yscale("log")
    figure.suptitle(
        f"BeamZ 3D CUDA capacity sweep on {sweep.device}\n"
        f"{sweep.timesteps} steps × {sweep.samples} warm samples; fixed physical waveguide",
        fontweight="bold",
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def write_capacity_artifacts(sweep: CapacitySweep, output_dir: Path) -> dict[str, Path]:
    """Write the measurements, table, Markdown report and static graph."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": output_dir / "rtx3090-capacity.json",
        "csv": output_dir / "rtx3090-capacity.csv",
        "markdown": output_dir / "rtx3090-capacity.md",
        "graph": output_dir / "rtx3090-capacity.png",
    }
    paths["json"].write_text(json.dumps(sweep.as_dict(), indent=2) + "\n")
    _write_csv(sweep, paths["csv"])
    paths["markdown"].write_text(_markdown_report(sweep))
    _plot_sweep(sweep, paths["graph"])
    return paths
