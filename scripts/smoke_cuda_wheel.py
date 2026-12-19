"""Qualify an installed BeamZ CUDA wheel pair outside the checkout."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import jax
import numpy as np
from packaging.version import Version

import beamz
import beamz._cuda as extension
from beamz.cli import _probe
from beamz.simulation.backend import cuda_backend_status

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="Require a working GPU")
    args = parser.parse_args()
    # Do not let an editable source tree or a stale local extension pass.
    for module in (beamz, extension):
        assert not Path(module.__file__).resolve().is_relative_to(ROOT / "beamz")
    assert (
        Version(version("beamz-cuda"))
        == Version(version("beamz"))
        == Version(beamz.__version__)
    )
    assert Path(extension.__file__).parent.name == "beamz_cuda"
    for package in ("jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt"):
        assert version(package) == jax.__version__, (package, version(package))
    assert extension.cuda_architectures == "80-real,86-real,89-real,90"
    schema = json.loads((ROOT / "cuda/abi_layout.json").read_text())
    assert extension.__version__ == schema["component_version"]
    assert extension.__abi_version__ == schema["abi_version"]
    assert set(extension.registrations()) == set(schema["targets"].values())
    print(f"Loaded {extension.__file__} (ABI {extension.__abi_version__})")
    if args.gpu:
        assert jax.default_backend() == "gpu", jax.devices()
        status = cuda_backend_status()
        assert status.available, status.reason
        plan, fields = _probe("cuda")
        assert plan["binding"] == "native", plan
        _, reference = _probe("jax")
        np.testing.assert_allclose(
            fields, reference, rtol=1e-4, atol=1e-6 * np.max(np.abs(reference))
        )
        print("Native CUDA matches JAX GPU on the 3D test scene.")
    else:
        assert jax.default_backend() == "cpu"
        plan, _ = _probe("auto")
        assert plan["binding"] == "jax", plan


if __name__ == "__main__":
    main()
