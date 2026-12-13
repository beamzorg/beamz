from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True, slots=True)
class DeviceVisualSpec:
    kind: str
    center: tuple[float, ...]
    size: tuple[float, ...]
    direction: str | None = None
    label: str | None = None
    style: Mapping[str, Any] | None = None

    def __post_init__(self):
        if self.style is not None:
            object.__setattr__(self, "style", MappingProxyType(dict(self.style)))


def visual_spec_from_device(device: object) -> DeviceVisualSpec | None:
    """Return the built-in plot description for a canonical device spec."""
    from beamz.devices.monitors.monitors import _Monitor
    from beamz.devices.sources.specs import (
        GaussianBeamSource,
        GaussianSource,
        ModeSource,
    )

    if isinstance(device, GaussianSource):
        return DeviceVisualSpec(
            "source",
            _center_tuple(device.position),
            (float(device.width),) * 2,
            style={"shape": "circle"},
        )
    if isinstance(device, (ModeSource, GaussianBeamSource)):
        direction = (
            device.signed_direction
            if isinstance(device, ModeSource)
            else device.direction
        )
        return DeviceVisualSpec(
            "source",
            _center_tuple(device.center),
            _size_tuple(device.size),
            str(direction).lower(),
        )
    if not isinstance(device, _Monitor):
        return None

    start, end = device.start, device.end
    if start is None or end is None:
        return DeviceVisualSpec(
            "monitor-plane",
            _center_tuple(device.position),
            _size_tuple(device.size),
            str(device.plane_normal).lower() or None,
            device.name,
        )
    start, end = _center_tuple(start), _center_tuple(end)
    return DeviceVisualSpec(
        "monitor-line",
        tuple(0.5 * (a + b) for a, b in zip(start, end, strict=True)),
        tuple(abs(b - a) for a, b in zip(start, end, strict=True)),
        label=device.name,
        style={"start": start[:2], "end": end[:2]},
    )


def _center_tuple(value) -> tuple[float, ...]:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size < 2:
        raise ValueError("visual center must have at least two coordinates")
    return tuple(map(float, arr))


def _size_tuple(value: Any) -> tuple[float, ...]:
    values = np.asarray(() if value is None else value, dtype=float).ravel()
    return tuple(map(float, abs(values))) or (0.25e-6, 0.25e-6)
