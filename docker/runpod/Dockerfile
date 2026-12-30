# syntax=docker/dockerfile:1.7

ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.15
ARG RUNPOD_BASE_IMAGE=runpod/base:1.0.2-cuda1281-ubuntu2404

FROM ${UV_IMAGE} AS uv
FROM rust:1.89-slim-bookworm AS rust
FROM ${RUNPOD_BASE_IMAGE}

ARG JUPYTERLAB_VERSION=4.5.9

ENV UV_PROJECT_ENVIRONMENT=/opt/beamz-venv \
    RUSTUP_HOME=/usr/local/rustup \
    PATH="/opt/beamz-venv/bin:/usr/local/cargo/bin:${PATH}" \
    PYTHONPATH=/workspace/beamz \
    BEAMZ_REPO_DIR=/workspace/beamz \
    BEAMZ_REPO_URL=https://github.com/beamzorg/beamz.git \
    BEAMZ_ENABLE_JAX_PERSISTENT_CACHE=1 \
    BEAMZ_JAX_CACHE_DIR=/workspace/.cache/beamz/jax_cache \
    BEAMZ_RASTER_CACHE=1 \
    BEAMZ_RASTER_CACHE_DIR=/workspace/.cache/beamz/raster_cache

COPY --from=uv /uv /uvx /bin/
COPY --from=rust /usr/local/rustup /usr/local/rustup
COPY --from=rust /usr/local/cargo/bin /usr/local/cargo/bin
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/beamz-build

# The locked Pillow security fix currently builds from upstream source.
RUN apt-get update && apt-get install -y --no-install-recommends libjpeg-dev zlib1g-dev && \
    rm -rf /var/lib/apt/lists/*

# Install the locked BeamZ dependencies without baking a source checkout into the
# image. The live checkout is kept on RunPod's persistent /workspace volume.
COPY pyproject.toml uv.lock README.md ./
COPY cuda/pyproject.toml cuda/

RUN --mount=type=cache,target=/root/.cache/uv \
    UV_CACHE_DIR=/root/.cache/uv \
    uv sync \
        --python 3.12 \
        --frozen \
        --no-install-project \
        --extra dev \
        --extra test && \
    UV_CACHE_DIR=/root/.cache/uv \
    uv export \
        --frozen \
        --no-emit-project \
        --no-hashes \
        --extra dev \
        --extra test \
        > /tmp/beamz-constraints.txt && \
    UV_CACHE_DIR=/root/.cache/uv \
    uv pip install \
        --python "${UV_PROJECT_ENVIRONMENT}/bin/python" \
        --constraint /tmp/beamz-constraints.txt \
        "jax[cuda12-local]" \
        "jupyterlab==${JUPYTERLAB_VERSION}" && \
    rm /tmp/beamz-constraints.txt

# RunPod's /start.sh executes this hook before starting JupyterLab and SSH.
COPY --chmod=0755 docker/runpod/start.sh /pre_start.sh

WORKDIR /workspace

# Keep the base image's CMD ["/start.sh"].
