from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass, replace
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from beamz._plane_array import detached_planes, physical_crop
from beamz._region_array import broadcast_base


def _convert(owner: Any, transform: Callable, *names: str, **options) -> None:
    for name in names:
        object.__setattr__(owner, name, transform(getattr(owner, name), **options))


def readonly_array(value: Any, *, dtype: Any | None = None) -> np.ndarray:
    if isinstance(value, np.ndarray) and (
        dtype is None or value.dtype == np.dtype(dtype)
    ):
        compact = detached_planes(value)
        if compact is not None:
            return compact
    arr = np.asarray(physical_crop(value))
    base = broadcast_base(arr)
    if base.size < arr.size:
        return np.broadcast_to(readonly_array(base, dtype=dtype), arr.shape)
    arr = np.asarray(arr, dtype=dtype)
    if arr.dtype.hasobject or not arr.dtype.itemsize:
        owned = np.array(arr, copy=True)
        owned.setflags(write=False)
        return owned
    # Back the detached snapshot with immutable bytes so a consumer of shared
    # result metadata cannot restore NumPy's WRITEABLE flag.
    order = "F" if arr.flags.f_contiguous and not arr.flags.c_contiguous else "C"
    return np.frombuffer(arr.tobytes(order=order), dtype=arr.dtype).reshape(
        arr.shape, order=order
    )


def readonly_1d_array(value: Any, *, dtype: Any | None = None) -> np.ndarray:
    return readonly_array(np.atleast_1d(np.asarray(value, dtype=dtype)), dtype=dtype)


def immutable_snapshot(value: Any) -> Any:
    """Recursively copy configuration into immutable Python/NumPy containers."""
    if value is None or isinstance(
        value, bool | int | float | complex | str | bytes | slice
    ):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType(
            {immutable_snapshot(k): immutable_snapshot(v) for k, v in value.items()}
        )
    if isinstance(value, tuple | list):
        snapshot = tuple(immutable_snapshot(v) for v in value)
        if isinstance(value, tuple) and all(
            old is new for old, new in zip(value, snapshot, strict=True)
        ):
            return value
        return snapshot
    if is_dataclass(value):
        params = getattr(type(value), "__dataclass_params__", None)
        if not getattr(params, "frozen", False):
            raise TypeError(f"{type(value).__name__} must be a frozen dataclass.")
        updates = {
            item.name: immutable_snapshot(getattr(value, item.name))
            for item in fields(value)
            if item.init
        }
        if all(getattr(value, name) is snapshot for name, snapshot in updates.items()):
            return value
        return replace(cast(Any, value), **updates)
    try:
        arr = np.asarray(value)
    except Exception as exc:
        raise TypeError(
            f"Cannot create an immutable snapshot of {type(value).__name__}."
        ) from exc
    if arr.dtype == object:
        raise TypeError(f"Cannot snapshot object-valued {type(value).__name__}.")
    return readonly_array(arr)


def canonical_tuple(value: Any, *, dtype=float) -> tuple:
    if value is None:
        return ()
    return tuple(dtype(v) for v in value)


def _wavevector(value: Any, name: str) -> tuple[float, ...]:
    vector = tuple(map(float, value))
    if len(vector) != 3 or not all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain three finite values in rad/m.")
    return vector


def finite_tuple(value: Any, *, name: str) -> tuple[float, ...]:
    values = tuple(float(item) for item in value)
    if any(not np.isfinite(item) for item in values):
        raise ValueError(f"{name} must be finite.")
    return values


def nonnegative_finite_extents(value: Any, *, name: str) -> tuple[float, ...]:
    values = finite_tuple(value, name=name)
    if any(item < 0.0 for item in values):
        raise ValueError(f"{name} must contain non-negative finite extents.")
    return values


def normalize_mode_plane(device: Any, name: str) -> None:
    """Normalize the signed plane shared by ports and modal sources."""
    center = finite_tuple(device.center, name=f"{name} center")
    size = nonnegative_finite_extents(device.size, name=f"{name} size")
    if len(center) != 3 or len(size) != 3:
        raise ValueError(f"{name} center and size must contain three values.")
    direction = str(device.direction)
    if direction not in {"+", "-"}:
        raise ValueError(f"{name} direction must be '+' or '-'.")
    if sum(s <= 1e-15 for s in size) != 1:
        label = "Port" if name == "Port" else "A modal plane"
        raise ValueError(f"{label} size must contain exactly one zero extent.")
    object.__setattr__(device, "center", center)
    object.__setattr__(device, "size", size)
    object.__setattr__(device, "direction", direction)


def normalize_mode_spec(device: Any, name: str) -> None:
    from beamz.devices.modes.specs import ModeSpec

    spec = immutable_snapshot(device.mode_spec)
    if not isinstance(spec, ModeSpec):
        raise TypeError(f"{name} mode_spec must be a ModeSpec.")
    object.__setattr__(device, "mode_spec", spec)


def shifted_center(
    center: tuple[float, ...], offset: Any, name: str
) -> tuple[float, ...]:
    delta = tuple(map(float, offset))
    if len(delta) != 3:
        raise ValueError(f"{name} offsets must contain three values.")
    return tuple(value + shift for value, shift in zip(center, delta, strict=True))


def normalize_source_signal(signal: Any, *, name: str = "signal") -> Any:
    if callable(signal):
        raise TypeError(
            f"{name} cannot be a bare callable in compiled Beamz runs. "
            "Use an immutable array or source-time specification."
        )
    if signal is None or isinstance(signal, bool | int | float | complex | str):
        return signal
    try:
        arr = np.asarray(signal)
    except Exception:
        return signal
    if arr.dtype == object:
        return signal
    return readonly_array(arr)
