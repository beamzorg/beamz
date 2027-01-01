"""Process isolation and shared, read-only CPU inputs for modal sweeps."""

from __future__ import annotations

import gc
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import chain
from typing import cast

# Bound the extra copy of monitor samples in transit to the helper.
_MAX_SHARED_BYTES = 64 << 20


def _initialize_worker(fit):
    # Installed only in a dedicated pool child, never in the caller.
    global _fit
    _fit = fit


def _fit_section(section):
    return _fit(section)


def _single_threaded():
    """Check native threads too, including any started by BLAS or a plugin."""
    try:
        return len(os.listdir("/proc/self/task")) == 1
    except OSError:
        return False


def _sections(count, workers, start=0):
    block = min(8, max(1, (count - start) // (4 * workers)))
    return (slice(i, i + block) for i in range(start, count, block))


def _share_in_helper(fit, frequencies, samples, workers):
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
            initargs=(partial(fit, frequencies, samples),),
        ) as pool:
            return list(pool.map(_fit_section, _sections(len(frequencies), workers)))
    finally:
        gc.unfreeze()


def project_frequencies(fit, frequencies, samples, workers):
    """Project the remaining bins in order without forking the GPU process."""
    from joblib import Parallel, delayed, parallel_config

    def batch(span):
        return frequencies[span], {k: v[span] for k, v in samples.items()}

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
            for start in range(1, len(frequencies), width):
                args = batch(slice(start, start + width))
                blocks = helper.submit(_share_in_helper, fit, *args, workers).result()
                if blocks is None:
                    break
                yield from chain.from_iterable(blocks)
            else:
                return

    # Resume at the first unprocessed bin if the helper acquired native threads.
    with parallel_config(backend="loky", inner_max_num_threads=1):
        pool = Parallel(n_jobs=workers, max_nbytes=None, idle_worker_timeout=10)
        sections = _sections(len(frequencies), workers, start)
        results = pool(delayed(fit)(*batch(s)) for s in sections)
        yield from chain.from_iterable(cast(list[list], results))
