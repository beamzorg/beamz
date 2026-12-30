#!/usr/bin/env bash
# Run inside a CUDA 12.8 development Pod with Python 3.11 or 3.12.
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
    echo "Usage: bash docker/runpod/setup-h100.sh"
    echo "Run from a CUDA 12.8 devel/Jupyter Pod. Creates /workspace/.venvs/beamz-h100."
    echo "Optional: BEAMZ_RUNPOD_VENV, BEAMZ_BUILD_JOBS (default 2)."
    exit 0
fi

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if compgen -G "$repo_dir/beamz/_cuda.*.so" >/dev/null; then
    echo "Move the old beamz/_cuda.*.so out of the checkout so it cannot hide the installed wheel." >&2
    exit 1
fi
venv_dir="${BEAMZ_RUNPOD_VENV:-/workspace/.venvs/beamz-h100}"
build_jobs="${BEAMZ_BUILD_JOBS:-2}"
# /workspace may be network-backed and fail concurrent compiler writes.
build_scratch="$(mktemp -d "${TMPDIR:-/tmp}/beamz-build.XXXXXX")"
trap 'rm -rf "$build_scratch"' EXIT
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$build_scratch/rust}"
command -v nvcc >/dev/null || {
    echo "nvcc is missing. Choose a CUDA 12.8 DEVEL template, not a runtime image." >&2
    exit 1
}
nvcc --version
nvcc --version | grep -q 'release 12\.8' || {
    echo "This setup targets CUDA 12.8; use a matching development template." >&2
    exit 1
}
nvidia-smi
python3 -c 'import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 12), "Use Python 3.11 or 3.12"'

if [[ "$(id -u)" == 0 ]]; then
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential curl ca-certificates git pkg-config python3-venv libjpeg-dev zlib1g-dev
fi
for tool in g++ curl git pkg-config; do
    command -v "$tool" >/dev/null || { echo "Missing prerequisite: $tool" >&2; exit 1; }
done
export PATH="${HOME}/.cargo/bin:${PATH}"
if ! command -v cargo >/dev/null; then
    installer="$(mktemp)"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o "$installer"
    sh "$installer" -y --profile minimal --default-toolchain stable
    rm "$installer"
fi
rustc --version

mkdir -p "$(dirname "$venv_dir")"
python3 -m venv "$venv_dir"
py="${venv_dir}/bin/python"
"$py" -m pip install --upgrade pip 'uv==0.13.15'
cd "$repo_dir"
export UV_PROJECT_ENVIRONMENT="$venv_dir"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.80
# Use JAX's pip CUDA libraries rather than inherited PyTorch/cuDNN search paths.
unset LD_LIBRARY_PATH
mkdir -p "$repo_dir/.cache/runpod"
export PATH="${venv_dir}/bin:$PATH"
# Keep the environment's pip and uv. Rebuild both binaries from this snapshot.
CMAKE_BUILD_PARALLEL_LEVEL="$build_jobs" uv sync --locked --inexact --python "$py" \
    --extra dev --extra test --extra gds --extra cuda \
    --reinstall-package beamz --reinstall-package beamz-cuda \
    --config-settings-package="beamz-cuda:build-dir=$build_scratch/cuda" \
    --config-settings-package=beamz-cuda:cmake.define.BEAMZ_CUDA_ARCHITECTURES=90
uv export --frozen --no-emit-project --no-hashes --extra dev --extra test --extra gds \
    --output-file "$repo_dir/.cache/runpod/constraints.txt" >/dev/null
uv pip install --python "$py" --constraint "$repo_dir/.cache/runpod/constraints.txt" jupyterlab
beamz doctor --require-cuda
"$py" -m ipykernel install --user --name beamz-h100 --display-name 'BeamZ H100 (CUDA)'
"$py" - "$repo_dir" <<'PY'
import json
import sys
from pathlib import Path
from jupyter_client.kernelspec import KernelSpecManager

path = Path(KernelSpecManager().get_kernel_spec('beamz-h100').resource_dir) / 'kernel.json'
spec = json.loads(path.read_text())
spec['env'] = dict(PYTHONPATH=sys.argv[1], XLA_PYTHON_CLIENT_PREALLOCATE='false',
                   XLA_PYTHON_CLIENT_MEM_FRACTION='.80', LD_LIBRARY_PATH='')
path.write_text(json.dumps(spec, indent=2) + '\n')
PY
"$py" - <<'PY'
import jax
import jax.numpy as jnp
import beamz._cuda as extension
from beamz.simulation.backend import cuda_backend_status

devices = jax.devices()
assert len(devices) == 1 and 'H100' in devices[0].device_kind, devices
jax.jit(lambda x: x + 1)(jnp.ones(16)).block_until_ready()
status = cuda_backend_status()
print(status.as_dict())
assert status.available, status.reason
print('Native extension:', extension.__file__)
PY
"$py" -m pip freeze > "$repo_dir/.cache/runpod/installed-packages.txt"
echo "Ready. Refresh JupyterLab and select the BeamZ H100 (CUDA) kernel."
echo "Restart existing BeamZ kernels after rebuilding. See docker/runpod/H100.md."
