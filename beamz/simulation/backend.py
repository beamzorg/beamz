"""Execution-backend selection with a lazy optional CUDA extension boundary."""

from __future__ import annotations

import importlib
import os
from dataclasses import asdict, dataclass, replace
from types import ModuleType
from typing import Literal, cast, get_args

import jax

from beamz.simulation._cuda_abi import (
    CUDA_ABI_VERSION,
    CUDA_CPML_PAIR,
    CUDA_DEFAULT_FLAGS,
    CUDA_FIELD_PAD32,
    CUDA_FIELD_PAD64,
    CUDA_FIELD_PAD_Y8,
    CUDA_GRAPH_CACHE,
    CUDA_SHELL32X4,
    CUDA_SHELL32X8,
    CUDA_STREAMED_TARGETS,
    CUDA_TEMPORAL_PAIR,
)

ExecutionBackend = Literal[
    "auto",
    "jax",
    "metal",
    "cuda",
    "cuda_streamed",
    "cuda_mstep",
]
ResolvedBackend = Literal["jax", "metal", "cuda_streamed", "cuda_mstep"]

_EXTENSION_MODULE = "beamz._cuda"
_REGISTERED_MODULE: ModuleType | None = None
_DEFAULT_CUDA_GRAPH_CACHE_CAPACITY = 32
_MAX_CUDA_GRAPH_CACHE_CAPACITY = 4096


class CudaBackendUnavailable(RuntimeError):
    """An explicitly requested CUDA backend cannot run in this process."""


def _env_enabled(name: str, *, default: bool) -> bool:
    value = os.getenv(name, "").strip().lower()
    return value not in {"0", "false", "no", "off"} if value else default


def cuda_flags_from_env() -> int:
    """Snapshot CUDA execution choices into one cacheable bitset."""
    flags = CUDA_DEFAULT_FLAGS
    if _env_enabled("BEAMZ_CUDA_DISABLE_GRAPH_CACHE", default=False):
        flags &= ~CUDA_GRAPH_CACHE
    padding = os.environ.get("BEAMZ_CUDA_FIELD_PADDING", "none").lower()
    layouts = {
        "none": 0,
        "32": CUDA_FIELD_PAD32,
        "64": CUDA_FIELD_PAD64,
        "32x8": CUDA_FIELD_PAD32 | CUDA_FIELD_PAD_Y8,
        "64x8": CUDA_FIELD_PAD64 | CUDA_FIELD_PAD_Y8,
    }
    if padding not in layouts:
        raise ValueError("BEAMZ_CUDA_FIELD_PADDING must be none, 32, 64, 32x8, or 64x8")
    flags |= layouts[padding]
    temporal_steps = os.environ.get("BEAMZ_CUDA_TEMPORAL_STEPS", "1")
    if temporal_steps not in {"1", "2"}:
        raise ValueError("BEAMZ_CUDA_TEMPORAL_STEPS must be 1 or 2")
    if temporal_steps == "2":
        flags |= CUDA_TEMPORAL_PAIR
    if _env_enabled("BEAMZ_CUDA_CPML_TEMPORAL", default=False):
        flags |= CUDA_TEMPORAL_PAIR | CUDA_CPML_PAIR
    shell_tile = os.environ.get("BEAMZ_CUDA_CPML_SHELL_TILE", "64x4")
    shell_tiles = {"64x4": 0, "32x8": CUDA_SHELL32X8, "32x4": CUDA_SHELL32X4}
    if shell_tile not in shell_tiles:
        raise ValueError("BEAMZ_CUDA_CPML_SHELL_TILE must be 64x4, 32x8, or 32x4")
    flags |= shell_tiles[shell_tile]
    from .cuda.mstep.mstep_config import variant_flags_from_env

    return flags | variant_flags_from_env()


def cuda_storage_axes_from_env(*, sharded: bool = False) -> tuple[int, int, int]:
    """Snapshot an experimental, right-handed CUDA storage-axis order."""
    value = os.environ.get(
        "BEAMZ_CUDA_STORAGE_AXES", "201" if sharded else "012"
    ).strip()
    orders = {"012": (0, 1, 2), "120": (1, 2, 0), "201": (2, 0, 1)}
    if value not in orders:
        raise ValueError("BEAMZ_CUDA_STORAGE_AXES must be 012, 120, or 201")
    return orders[value]


def _cuda_legacy_schedule_options() -> tuple[tuple[str, str], ...]:
    """Snapshot explicit compatibility schedules, including their default tiles."""
    cpml = ("CORE_FUSION", "PAIR_TILE", "SHELL_TILE", "SPATIAL", "TEMPORAL", "TILE")
    keys = ["CPML_" + name for name in cpml]
    keys.extend(("MSTEP_SEGMENT", "MSTEP_TILE", "PAIR_TILE", "TEMPORAL_STEPS"))
    names = ("BEAMZ_CUDA_" + key for key in keys)
    return tuple((name, value) for name in names if (value := os.getenv(name)))


_FIELD_PADDING = CUDA_FIELD_PAD32 | CUDA_FIELD_PAD64 | CUDA_FIELD_PAD_Y8


@dataclass(frozen=True, slots=True)
class _CudaOptions:
    """One snapshot for admission, resident ownership and program lowering."""

    flags: int
    graph_capacity: int
    axes: tuple[int, int, int]
    memory_policy: str
    budget: int
    overrides: tuple[tuple[str, str], ...]
    packed: bool | None = None
    mirror: bool = True
    skip_empty: bool = True
    monitor_cone: bool = True

    @classmethod
    def from_env(cls, *, sharded=False):
        from .memory import cuda_memory_policy_from_env

        budget = int(os.getenv("BEAMZ_CUDA_MEMORY_BUDGET_BYTES", "0"))
        if budget < 0:
            raise ValueError("CUDA memory budget must be nonnegative")
        packed = os.getenv("BEAMZ_CUDA_PACKED", "auto").strip().lower()
        if packed not in {"auto", "0", "1"}:
            raise ValueError("BEAMZ_CUDA_PACKED must be auto, 0, or 1")
        return cls(
            cuda_flags_from_env(),
            cuda_graph_cache_capacity_from_env(),
            cuda_storage_axes_from_env(sharded=sharded),
            cuda_memory_policy_from_env(),
            budget,
            _cuda_legacy_schedule_options(),
            None if packed == "auto" else packed == "1",
            _env_enabled("BEAMZ_CUDA_MIRROR", default=True),
            _env_enabled("BEAMZ_CUDA_SPARSE", default=True),
            _env_enabled("BEAMZ_CUDA_MONITOR_CONE", default=True),
        )

    @property
    def requires_ffi(self):
        return bool(
            (self.flags ^ CUDA_DEFAULT_FLAGS) & ~CUDA_GRAPH_CACHE
            or self.axes != (0, 1, 2)
            or self.overrides
        )


def cuda_graph_cache_capacity_from_env() -> int:
    """Snapshot the bounded native graph-cache target for a compiled program.

    A capacity of zero keeps graph capture available but disables persistent
    executables.  Native eviction may briefly exceed a positive target while
    every candidate is still running on its CUDA stream.
    """
    value = os.environ.get("BEAMZ_CUDA_GRAPH_CACHE_CAPACITY")
    if value is None or not value.strip():
        return _DEFAULT_CUDA_GRAPH_CACHE_CAPACITY
    message = (
        "BEAMZ_CUDA_GRAPH_CACHE_CAPACITY must be an integer from 0 to "
        f"{_MAX_CUDA_GRAPH_CACHE_CAPACITY}"
    )
    try:
        capacity = int(value)
    except ValueError as exc:
        raise ValueError(message) from exc
    if not 0 <= capacity <= _MAX_CUDA_GRAPH_CACHE_CAPACITY:
        raise ValueError(message)
    return capacity


@dataclass(frozen=True, slots=True)
class CudaBackendStatus:
    """Diagnostic snapshot used by backend selection and bug reports."""

    available: bool
    extension_version: str | None
    abi_version: int | None
    targets: tuple[str, ...]
    gpu_devices: tuple[str, ...]
    compute_capabilities: tuple[int, ...]
    reason: str | None = None

    def as_dict(self) -> dict[str, object]:
        """Return stable diagnostics suitable for logs and bug reports."""
        return asdict(self)


def normalize_backend(backend: str | None) -> ExecutionBackend:
    value = (
        os.getenv("BEAMZ_EXECUTION_BACKEND", "auto")
        if backend is None
        else str(backend)
    )
    name = value.strip().lower().replace("-", "_")
    aliases = {"xla": "jax", "streamed": "cuda_streamed"}
    name = aliases.get(name, name)
    choices = get_args(ExecutionBackend)
    if name not in choices:
        raise ValueError(
            f"Unknown execution backend {value!r}; use one of: {', '.join(choices)}."
        )
    return cast(ExecutionBackend, name)


def normalize_execution_request(backend, schedule, expected_runs):
    from .cuda.mstep.schedule import normalize_schedule_request

    name = normalize_backend(backend)
    schedule, runs = normalize_schedule_request(name, schedule, expected_runs)
    if (
        schedule == "mstep"
        and os.getenv("BEAMZ_CUDA_MEMORY_POLICY", "auto").strip().lower() == "capacity"
    ):
        raise CudaBackendUnavailable(
            "Temporal CUDA requires extra workspace; memory policy 'capacity' requires ordinary execution"
        )
    return name, schedule, runs


def _load_extension() -> ModuleType:
    return importlib.import_module(_EXTENSION_MODULE)


def _gpu_devices():
    try:
        return tuple(jax.devices("gpu"))
    except Exception:
        return ()


def _compute_capability(device) -> int:
    capability = getattr(device, "compute_capability", None)
    if capability is None:
        stats = getattr(device, "device_stats", lambda: {})() or {}
        capability = stats.get("compute_capability")
    if isinstance(capability, tuple):
        return int(capability[0]) * 10 + int(capability[1])
    if isinstance(capability, str):
        parts = capability.replace("sm_", "").split(".")
        return int(parts[0]) * 10 + int(parts[1]) if len(parts) == 2 else int(parts[0])
    if capability is None:
        # The model name is enough for hardware diagnostics when older jaxlib builds
        # do not expose compute capability directly.
        return 90 if "H100" in str(getattr(device, "device_kind", "")).upper() else 0
    return int(capability)


def _require_cuda_abi(extension: ModuleType) -> None:
    abi_version = getattr(extension, "__abi_version__", None)
    if abi_version != CUDA_ABI_VERSION:
        raise CudaBackendUnavailable(
            "beamz._cuda ABI mismatch: "
            f"runtime requires v{CUDA_ABI_VERSION}, extension provides "
            f"{abi_version!r}"
        )


def _validated_registrations(extension: ModuleType) -> dict[str, object]:
    _require_cuda_abi(extension)
    registrations = extension.registrations()
    if not isinstance(registrations, dict) or not registrations:
        raise CudaBackendUnavailable("beamz._cuda exposes no FFI registrations")
    targets = {str(name) for name in registrations}
    missing = sorted(CUDA_STREAMED_TARGETS - targets)
    if missing:
        raise CudaBackendUnavailable(
            "beamz._cuda is missing required streamed FFI targets: "
            + ", ".join(missing)
        )
    from ._cuda_abi import CUDA_MSTEP_FULL_INTERMEDIATES_TARGET, CUDA_MSTEP_TARGET

    known = CUDA_STREAMED_TARGETS | (
        {CUDA_MSTEP_TARGET, CUDA_MSTEP_FULL_INTERMEDIATES_TARGET} & targets
    )
    return {name: registrations[name] for name in sorted(known)}


def register_cuda_ffi_targets(module: ModuleType | None = None) -> tuple[str, ...]:
    """Register extension-provided typed FFI handlers exactly once."""
    global _REGISTERED_MODULE
    extension = _load_extension() if module is None else module
    registrations = _validated_registrations(extension)
    if _REGISTERED_MODULE is extension:
        return tuple(registrations)
    # Capture-compatible handlers declare the trait in their native FFI metadata.
    # A PJRT plugin can initialize later and reject Python-side traits after
    # registration has already returned, leaving all subsequent targets unbound.
    for name, capsule in registrations.items():
        jax.ffi.register_ffi_target(name, capsule, platform="CUDA", api_version=1)
    _REGISTERED_MODULE = extension
    return tuple(registrations)


def _require_cuda_architecture(extension, capability: int) -> None:
    """Reject missing kernel images before allocating a native session."""
    targets = getattr(extension, "cuda_architectures", "")
    if not targets or not capability:
        return  # Older components or devices without capability metadata.
    for target in targets.split(","):
        arch, _, kind = target.partition("-")
        if not arch.isdecimal():
            return  # CMake selectors such as 'native' are resolved at build time.
        sm = int(arch)
        # The device linker can drop PTX for separately compiled kernels.
        # Only promise a complete backend where we shipped compatible cubins.
        if kind != "virtual" and capability >= sm and capability // 10 == sm // 10:
            return
    raise CudaBackendUnavailable(
        f"CUDA extension built for {targets} cannot run on SM{capability}. "
        "Use JAX or build the extension for this GPU."
    )


def _require_native_device(extension, device) -> None:
    capability = 10 * int(device.get("major", 0)) + int(device.get("minor", 0))
    _require_cuda_architecture(extension, capability)


def _available_status(extension, devices, capabilities, register):
    version = str(getattr(extension, "__version__", "unknown"))
    try:
        for capability in capabilities:
            _require_cuda_architecture(extension, capability)
    except CudaBackendUnavailable as exc:
        return CudaBackendStatus(
            False,
            version,
            getattr(extension, "__abi_version__", None),
            (),
            devices,
            capabilities,
            str(exc),
        )
    targets = register_cuda_ffi_targets if register else _validated_registrations
    registrations = tuple(targets(extension))
    return CudaBackendStatus(
        True,
        version,
        CUDA_ABI_VERSION,
        registrations,
        devices,
        capabilities,
    )


def _ffi_status(*, register: bool = True) -> CudaBackendStatus:
    devices = _gpu_devices()
    device_names = tuple(
        str(getattr(device, "device_kind", device)) for device in devices
    )
    capabilities = tuple(_compute_capability(device) for device in devices)
    if not devices:
        reason = "JAX has no visible CUDA devices"
    else:
        try:
            return _available_status(
                _load_extension(), device_names, capabilities, register
            )
        except (ImportError, OSError, AttributeError, CudaBackendUnavailable) as exc:
            reason = f"optional beamz._cuda extension is unavailable: {exc}"
    return CudaBackendStatus(False, None, None, (), device_names, capabilities, reason)


def cuda_backend_status(*, register: bool = True) -> CudaBackendStatus:
    """Report the coherent CUDA component independently of JAX GPU availability."""
    try:
        extension = _load_extension()
        if getattr(extension, "coherent_backend_version", 0):
            device = extension.device_info()
            return _available_status(
                extension,
                (str(device["name"]),),
                (10 * int(device["major"]) + int(device["minor"]),),
                register,
            )
    except (ImportError, OSError, RuntimeError, AttributeError):
        pass
    return _ffi_status(register=register)


def resolve_backend(backend: str | None) -> ResolvedBackend:
    """Resolve public backend policy without silently weakening explicit requests."""
    requested = normalize_backend(backend)
    if requested == "jax":
        return "jax"
    if requested == "metal":
        from .metal.driver import driver

        driver()
        return "metal"
    status = _ffi_status()
    if not status.available:
        if requested == "auto":
            return "jax"
        raise CudaBackendUnavailable(
            f"CUDA execution backend was requested but is unavailable: {status.reason}. "
            "Run `beamz doctor` for installation help, or use backend='jax'."
        )
    if requested == "cuda_mstep":
        from ._cuda_abi import CUDA_MSTEP_TARGET

        if CUDA_MSTEP_TARGET not in status.targets:
            raise CudaBackendUnavailable(
                "cuda_mstep target is missing from the CUDA component"
            )
        return "cuda_mstep"
    return "cuda_streamed"


def _cuda_rejection(request, full, tensor, multi):
    """Reject invalid physics outright; return a reason when JAX may still run."""
    from beamz.devices.boundaries import Periodic

    run, materials = request.run, request.materials
    name, sharded = run.backend, run.sharding[0]
    implicit_or_temporal = name == "auto" or run.cuda_schedule == "mstep"
    periodic = any(isinstance(boundary, Periodic) for boundary in request.boundaries)
    if full and materials.metric_kind != "isotropic_uniform":
        if sharded or name == "cuda_mstep":
            raise ValueError(
                "Rectilinear full-tensor updates require single-device JAX or streamed CUDA."
            )
        if periodic and name not in {"auto", "jax"}:
            raise ValueError(
                "Rectilinear full-tensor updates with periodic/Bloch seams require backend='jax'."
            )
    if sharded and (materials.dispersion or tensor):
        raise ValueError(
            "Dispersive media currently support single-device execution only."
        )

    if materials.dispersion:
        return "Dispersive media require backend='jax' (including JAX GPU)."
    if tensor and implicit_or_temporal:
        return "Tensor permeability and tensor-pole media require backend='jax' or backend='cuda_streamed'."
    if not request.domain.is_3d:
        return "CUDA execution currently requires a 3D simulation. Use backend='jax'."
    if full and implicit_or_temporal:
        return "Full-tensor permittivity requires backend='jax' or backend='cuda_streamed'; the CUDA mstep schedule is not supported."
    if multi and implicit_or_temporal:
        return "CUDA multi-device sharding requires backend='cuda_streamed'; use backend='jax' for other sharded configurations."
    if periodic:
        return "CUDA execution does not yet support periodic boundaries; use backend='jax'."
    if run.cuda_schedule == "mstep" and materials.metric_kind != "isotropic_uniform":
        return "cuda_mstep requires an unsharded isotropic uniform 3D grid"
    return None


def _resolve_run(request, resolver, native):
    """Admit physics before probing hardware or reading CUDA-only options."""
    run, materials = request.run, request.materials
    name, mstep = run.backend, run.cuda_schedule == "mstep"
    multi = run.sharding[0] and run.sharding[2] != 1
    full = materials.uses_full_permittivity
    tensor = materials.tensor_dispersion or materials.requires_magnetic_tensor_update
    if name == "metal":
        from beamz.devices.boundaries import Periodic

        if (
            not request.domain.is_3d
            or run.sharding[0]
            or (
                resolver is not None
                and (
                    full
                    or tensor
                    or materials.dispersion
                    or materials.metric_kind != "isotropic_uniform"
                    or any(isinstance(b, Periodic) for b in request.boundaries)
                )
            )
        ):
            raise ValueError(
                "Metal requires a single-device 3D grid. Differentiation requires uniform grids without periodic, dispersive or tensor updates"
            )
        (resolver or resolve_backend)(name)
        return replace(run, cuda_graph_cache_capacity=0), ()
    rejection = _cuda_rejection(request, full, tensor, multi)

    if rejection and name != "jax" and (name != "auto" or mstep):
        raise CudaBackendUnavailable(rejection)
    if rejection or name == "jax":
        resolved = "jax"
    elif native is not None:
        resolved = "cuda_streamed"
    else:
        resolved = (resolver or resolve_backend)("cuda_mstep" if mstep else name)
    if resolved == "jax":
        return replace(run, backend="jax", cuda_graph_cache_capacity=0), ()

    from .sharding import _jax_devices_for_config, normalize_sharding_config

    cuda = native
    if cuda is None:
        sharded = run.sharding[0]
        if sharded:
            config = normalize_sharding_config(request.compiler_sharding)
            sharded = bool(_jax_devices_for_config(config))
        cuda = _CudaOptions.from_env(sharded=sharded)
    flags = cuda.flags
    if mstep:
        from .cuda.mstep.mstep_config import ALLOWED_FLAGS

        flags &= ALLOWED_FLAGS
    if (
        (full or tensor)
        and not multi
        and (cuda.axes != (0, 1, 2) or flags & _FIELD_PADDING)
    ):
        raise ValueError(
            "Full-tensor streamed CUDA requires canonical, unpadded field storage."
        )
    return replace(
        run,
        backend=resolved,
        cuda_flags=flags,
        cuda_storage_axes=cuda.axes,
        cuda_graph_cache_capacity=cuda.graph_capacity,
        cuda_memory_policy=cuda.memory_policy,
        _cuda_memory_budget_bytes=cuda.budget,
    ), cuda.overrides
