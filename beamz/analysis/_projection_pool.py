"""Process isolation and shared, read-only CPU inputs for modal sweeps."""

from __future__ import annotations

import gc
import multiprocessing
import os
import sys
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import cast

# Bound the extra copy of monitor samples in transit to the helper.
_MAX_SHARED_BYTES = 64 << 20


def _initialize_worker(fit, data, ports, frequencies, samples):
    # Installed only in a dedicated pool child, never in the caller.
    global _fit
    _fit = partial(fit, data, ports, frequencies, samples)


def _fit_section(section):
    return _fit(section)


def _single_threaded():
    """Check native threads too, including any started by BLAS or a plugin."""
    try:
        return len(os.listdir("/proc/self/task")) == 1
    except OSError:
        return False


def _sections(count, workers):
    block = min(8, max(1, count // (4 * workers)))
    return (slice(i, i + block) for i in range(0, count, block))


def _share_in_helper(fit, data, ports, frequencies, samples, workers):
    # This interpreter was started by exec, with no simulation or CUDA state.
    # Load the sparse solver before copying its read-only pages into children.
    import scipy.sparse.linalg  # noqa: F401

    gc.collect()
    if not _single_threaded():
        return None
    gc.freeze()
    try:
        with ProcessPoolExecutor(
            min(workers, len(frequencies)),
            mp_context=multiprocessing.get_context("fork"),
            initializer=_initialize_worker,
            initargs=(fit, data, ports, frequencies, samples),
        ) as pool:
            return list(pool.map(_fit_section, _sections(len(frequencies), workers)))
    finally:
        gc.unfreeze()


def project_blocks(fit, data, ports, frequencies, samples, workers) -> Iterator[list]:
    """Preserve request order without forking an application or GPU process."""
    from joblib import Parallel, delayed, parallel_config

    # The first bin has already established the sample plane in the parent.
    start = 1
    if sys.platform == "linux" and workers >= 3:
        from joblib.externals.loky import ProcessPoolExecutor as FreshInterpreter

        env = {
            "CUDA_VISIBLE_DEVICES": "",
            "JAX_PLATFORMS": "cpu",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "BLIS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
        per_bin = sum(v[0].nbytes for v in samples.values())
        width = max(1, _MAX_SHARED_BYTES // max(1, per_bin))
        with FreshInterpreter(max_workers=1, env=env) as helper:
            while start < len(frequencies):
                span = slice(start, start + width)
                blocks = helper.submit(
                    _share_in_helper,
                    fit,
                    data,
                    ports,
                    frequencies[span],
                    {k: v[span] for k, v in samples.items()},
                    workers,
                ).result()
                if blocks is None:
                    break
                yield from blocks
                start += width
        if start >= len(frequencies):
            return

    # Portable path, also used if the clean helper acquired native threads.
    with parallel_config(backend="loky", inner_max_num_threads=1):
        frequencies = frequencies[start:]
        samples = {k: v[start:] for k, v in samples.items()}
        results = Parallel(
            n_jobs=workers,
            max_nbytes=None,
            idle_worker_timeout=10,
        )(
            delayed(fit)(
                data, ports, frequencies[span], {k: v[span] for k, v in samples.items()}
            )
            for span in _sections(len(frequencies), workers)
        )
        yield from cast(list[list], results)
