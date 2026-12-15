"""Normalize the domain, devices, execution policy and time axis."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any

import numpy as np

from beamz import lattice
from beamz._helpers import env_bool
from beamz.devices.monitors.monitors import (
    FieldMonitor,
    FieldRecorder,
    FluxMonitor,
    ModeMonitor,
)
from beamz.devices.sources import CANONICAL_SOURCE_TYPES
from beamz.simulation.compile import (
    _resolved_setup_device_context as _resolved_setup_device_context,
)

_MONITOR_TYPES = (FieldMonitor, FieldRecorder, FluxMonitor, ModeMonitor)


def _normalize_domain(domain, size):
    # Collapse flexible public inputs here so internal code handles one validated representation.
    if domain is not None and size is not None and tuple(domain) != tuple(size):
        raise ValueError("Pass only one of domain=... or size=....")
    sim_size = size if domain is None else domain
    if sim_size is None:
        return None
    sim_size = tuple(map(float, sim_size))
    if len(sim_size) == 2:
        return (*sim_size, 0.0)
    if len(sim_size) != 3:
        raise ValueError("Simulation size must be a 2D or 3D tuple.")
    return sim_size


def _shift_devices(
    devices: Sequence[Any] | None = (),
    offset: tuple[float, ...] = (0.0, 0.0, 0.0),
    plane: str = "xy",
) -> tuple[Any, ...]:
    # Only planar Gaussian positions use in-plane coordinates.
    shifted = []
    for device in devices or ():
        position = getattr(device, "position", None)
        delta = offset
        if position is not None and len(position) == 2 and len(offset) == 3:
            delta = lattice.in_plane_vector_2d(offset, plane)
        shifted.append(device.shifted(delta))
    return tuple(shifted)


def _normalize_plane_2d(plane) -> str:
    if not isinstance(plane, str):
        raise TypeError("plane_2d must be 'xy', 'yz', or 'xz'.")
    plane = plane.lower()
    if plane not in {"xy", "yz", "xz"}:
        raise ValueError("plane_2d must be 'xy', 'yz', or 'xz'.")
    return plane


def _setup_device_policy(policy: str | None) -> tuple[str, str]:
    label = os.getenv("BEAMZ_SETUP_DEVICE", "auto") if policy is None else str(policy)
    normalized = label.strip().lower()
    if normalized in {"default", "device", "gpu", "accelerator"}:
        return label, "default"
    if normalized not in {"auto", "cpu", "host"}:
        raise ValueError(
            f"setup_device must be one of 'auto', 'cpu', or 'default', got {policy!r}."
        )
    use_cpu = normalized != "auto" or env_bool("BEAMZ_SETUP_CPU")
    if use_cpu and not isinstance(_resolved_setup_device_context("cpu"), nullcontext):
        return label, "cpu"
    return label, "default"


def _normalize_devices(*, sources, monitors):
    def dedupe(devices, *, expected_types, kind):
        # Deduplicate by identity, not equality, because equal devices may be intentional repeats.
        unique = {}
        for device in devices or ():
            if type(device) not in expected_types:
                expected = ", ".join(cls.__name__ for cls in expected_types)
                raise TypeError(
                    f"Simulation {kind} must use canonical immutable device types "
                    f"({expected}); got {type(device).__name__}."
                )
            unique[id(device)] = device
        return tuple(unique.values())

    sources = dedupe(sources, expected_types=CANONICAL_SOURCE_TYPES, kind="sources")
    monitors = dedupe(monitors, expected_types=_MONITOR_TYPES, kind="monitors")
    counts = Counter(m.name for m in monitors)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate monitor names: {', '.join(duplicates)}.")
    return sources, monitors


def _normalization_index(index, sources):
    if index is None:
        return None
    index = int(index)
    if index < 0:
        raise ValueError("normalize_source must be a non-negative index or None.")
    if sources and index >= len(sources):
        raise ValueError(f"normalize_source={index} exceeds {len(sources)} sources.")
    return index


def _normalize_time(time):
    # Collapse flexible public inputs here so internal code handles one validated representation.
    if time is None:
        raise ValueError("Simulation requires time=... or run_time=....")
    values = np.array(time, dtype=float, copy=True)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("FDTD requires a 1D time array with at least two entries")
    steps = np.diff(values)
    if not np.all(np.isfinite(values)) or np.any(steps <= 0.0):
        raise ValueError(
            "Simulation time values must be finite and strictly increasing"
        )
    if not np.allclose(steps, steps[0], rtol=1e-7, atol=0.0):
        raise ValueError("Simulation time values must be uniformly spaced")
    values.setflags(write=False)
    return values
