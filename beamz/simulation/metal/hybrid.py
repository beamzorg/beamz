"""Forward compatibility path for periodic seams and advanced constitutive laws.

JAX handles ghost views, CPML and material updates. One Metal submission per
phase differentiates all six transverse components, including complex Bloch data.
"""

from dataclasses import replace
from math import prod
from time import perf_counter

import jax
import numpy as np

from .driver import Session
from .schedule import Dispatch


def requires_hybrid(program):
    media = program.dispersion
    return bool(
        program.boundary.periodic_axes
        or program.coefficients.e_inverse_offdiagonal.size
        or (
            media
            and (media.regions or media.interfaces or media.anisotropic is not None)
        )
        or any(
            getattr(program.coefficients, "h_source_" + axis).size
            or np.any(getattr(program.coefficients, "h_sigma_m_" + axis))
            for axis in "xyz"
        )
        or any(
            np.iscomplexobj(s.coeff) or np.iscomplexobj(s.waveform)
            for s in program.sources
        )
    )


def differences(terms, sources):
    """Describe each flattened difference by its source stride and row width."""
    specs, metadata, commands = [], [], []
    count = 0
    for i, (term, src) in enumerate(zip(terms, sources, strict=True)):
        axis = term.axis
        shape = list(src.shape)
        shape[axis] -= 1
        if src.dtype not in (np.float32, np.complex64):
            raise ValueError("Metal differences require float32 or complex64")
        lanes = 2 if src.dtype == np.complex64 else 1
        stride = prod(shape[axis + 1 :]) * lanes
        size = prod(shape) * lanes
        metadata.append((count, stride, stride * shape[axis], 0))
        commands.append(Dispatch(0, size, 1, 1, 128, 1, 1, i))
        count += src.size * lanes
        specs.append(jax.ShapeDtypeStruct(tuple(shape), src.dtype))
    if count >= 2**32:
        raise ValueError("Metal difference addresses exceed 32 bits")

    grid = sources[0].shape

    def submit(values):
        session = Session("#define HYBRID_CURL 1\n", grid)
        session.upload(
            np.concatenate([np.asarray(v).ravel().view(np.float32) for v in values])
        )
        out = session.allocate((count,))
        session.upload(metadata, np.uint32)
        session.depth, session.commands = 1, np.asarray(commands, np.uint32)
        session.run(0, 1)
        return tuple(
            out[start:].view(spec.dtype)[: prod(spec.shape)].reshape(spec.shape).copy()
            for (start, *_), spec in zip(metadata, specs, strict=True)
        )

    return jax.pure_callback(submit, tuple(specs), sources)


class HybridStepper:
    def __init__(self, program, state):
        self.program = program
        self.initial = self.state = state
        self.plans = {program.config.num_steps: program}

    def _advance(self, steps, *, snapshot=True):
        from ..execute import _prepare_execution

        p = self.program
        if steps not in self.plans:
            self.plans[steps] = replace(p, config=replace(p.config, num_steps=steps))
        scan, args = _prepare_execution(self.plans[steps], self.state, eager=True)
        start = perf_counter()
        self.state = jax.block_until_ready(scan(*args))
        return self.state, perf_counter() - start

    def collect(self, fields=True):
        return self.state

    _final_observations = collect

    def _execution_report(self):
        return dict(backend="metal", binding="hybrid", schedule="jax_scan")

    def _recording_result_options(self, *, checkpoint):
        return {}
