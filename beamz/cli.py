"""Installation checks for the beamz command."""

import argparse
import os
import platform
import subprocess
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version

import jax
import numpy as np

import beamz as bz
from beamz.simulation._cuda_abi import CUDA_ABI_VERSION
from beamz.simulation.backend import _load_extension, cuda_backend_status


def _driver() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=5,
        ).strip()
    except FileNotFoundError:
        return "nvidia-smi not found"
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable ({exc})"


def _probe(backend: str, *, device=None):
    """Exercise rasterization, source injection and field recording on a tiny grid."""
    dx = 0.1 * bz.um
    steps = np.arange(12)
    simulation = bz.Simulation(
        design=bz.Design(
            width=16 * dx, height=16 * dx, depth=16 * dx, material=bz.Material(1.0)
        ),
        resolution=dx,
        time=steps * (dx / (2 * bz.LIGHT_SPEED)),
        sources=[
            bz.GaussianSource(
                position=(8 * dx,) * 3, width=2 * dx, signal=np.sin(0.4 * steps)
            )
        ],
        boundaries=[],
        monitors=[bz.FieldRecorder(components=("Ez",), interval=2, name="frames")],
    )
    if device is None:
        result = simulation.run(backend=backend, performance=False)
    else:
        # Monitor frames live on the host. Check the actual solver state instead.
        run = simulation.advance(backend=backend, performance=False)
        actual = run.state.ez.devices()
        if actual != {device}:
            raise RuntimeError(f"Requested {device}, but the fields ran on {actual}.")
        result = run.results
    frames = np.asarray(result.monitor("frames").fields["Ez"])
    if not np.isfinite(frames).all() or not np.any(frames):
        raise RuntimeError("The test simulation returned invalid or empty fields.")
    return result.cuda_plan, frames


def _jax_probe(device):
    with jax.default_device(device):
        plan, fields = _probe("jax", device=device)
    if plan["binding"] != "jax":
        raise RuntimeError(f"Expected JAX execution on {device}, got {plan}.")
    print(
        f"JAX {device.platform.upper()} 3D simulation passed on {device} | backend=jax"
    )
    return fields


def _check_fields(reference, fields, label):
    tolerance = 1e-6 * np.max(np.abs(reference))
    if reference.shape != fields.shape or not np.allclose(
        fields, reference, rtol=1e-4, atol=tolerance
    ):
        raise RuntimeError(f"{label} fields disagree with the JAX CPU simulation.")
    print(f"{label} fields match JAX CPU.")


def _doctor(require_cuda: bool) -> int:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    print(
        f"BeamZ {bz.__version__} | Python {platform.python_version()} | "
        f"{platform.system()} {platform.machine()}"
    )
    try:
        legacy = version("beamz-cuda-component")
    except PackageNotFoundError:
        pass
    else:
        print(
            f"Legacy beamz-cuda-component {legacy} detected. "
            "Uninstall it before installing the CUDA extra:\n"
            "python -m pip uninstall beamz-cuda-component\n"
            'python -m pip install -U "beamz[cuda]"\n'
            "python -m pip check"
        )
        return 1
    print(f"NVIDIA GPU and driver: {_driver()}")
    try:
        from beamz.design.raster import _native  # type: ignore[attr-defined]
    except (ImportError, OSError) as exc:
        print(f"Rust rasterizer unavailable: {exc}")
        print("Install a BeamZ wheel or run 'uv sync' with Rust in your checkout.")
        return 1
    print(f"Rust rasterizer: {_native.ENGINE_VERSION}")
    print(f"JAX {jax.__version__}: {jax.default_backend()} {jax.devices()}")
    reference = _jax_probe(jax.local_devices(backend="cpu")[0])
    try:
        gpus = jax.local_devices(backend="gpu")
    except RuntimeError as exc:
        print(f"JAX GPU unavailable: {exc}")
        gpus = []
    if gpus:
        _check_fields(reference, _jax_probe(gpus[0]), "JAX GPU")
    elif require_cuda:
        print("JAX GPU execution is required. Check JAX_PLATFORMS and the CUDA plugin.")
        return 1
    try:
        installed = version("beamz-cuda")
        print(f"beamz-cuda: {installed}")
        if installed != bz.__version__:
            print("BeamZ and beamz-cuda versions differ. Reinstall the CUDA extra.")
            return 1
    except PackageNotFoundError:
        installed = None
        print("beamz-cuda: optional wheel not installed")
    try:
        extension = _load_extension()
    except (ImportError, OSError) as exc:
        if installed or not isinstance(exc, ModuleNotFoundError) or require_cuda:
            print(f"Native CUDA extension unavailable: {exc}")
        if platform.system() == "Linux" and platform.machine() == "x86_64":
            print('For NVIDIA GPUs install: python -m pip install -U "beamz[cuda]"')
        elif require_cuda:
            print("Native CUDA wheels require Linux x86-64. Use JAX on this platform.")
        return int(require_cuda or installed is not None)
    else:
        print(f"Loaded {getattr(extension, '__file__', 'beamz._cuda')}")
        print(
            f"Native CUDA extension: {getattr(extension, '__version__', 'unknown')} "
            f"(ABI {getattr(extension, '__abi_version__', 'unknown')}, expected {CUDA_ABI_VERSION})"
        )
        status = cuda_backend_status()
        print(
            f"Native CUDA: {status.gpu_devices if status.available else status.reason}"
        )
        if not status.available:
            print(
                "Check the NVIDIA driver, GPU architecture and installed wheel versions."
            )
            return int(require_cuda)
    plan, fields = _probe("cuda")
    if plan["binding"] != "native":
        print(f"Expected native CUDA execution, got {plan['binding']}.")
        return 1
    _check_fields(reference, fields, "Native CUDA")
    print(f"3D simulation passed | backend={plan['backend']} | binding=native")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="beamz")
    commands = parser.add_subparsers(required=True)
    doctor = commands.add_parser(
        "doctor", help="Check the installation and run a small 3D simulation"
    )
    doctor.add_argument(
        "--require-cuda",
        action="store_true",
        help="Require JAX CPU, JAX GPU and native CUDA to agree",
    )
    args = parser.parse_args(argv)
    try:
        return _doctor(args.require_cuda)
    except (RuntimeError, ValueError, ImportError, OSError, AttributeError) as exc:
        print(f"Installation check failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
