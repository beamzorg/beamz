"""Metal time loops for the shared spectral Maxwell adjoint."""

from dataclasses import replace
from types import MappingProxyType

import numpy as np

from beamz.const import EPS_0

from . import Dispatch, MetalStepper, _addresses, _sources


def _pulse_plan(program, shape, fields, sites, profile, waves):
    """Inject both quadratures of a compact complex source after A.T."""

    def plan(stop):
        ops, bounds, *_ = _sources(program, shape, stop)
        addresses = np.concatenate(
            [
                _addresses(c, np.unravel_index(idx, fields[c].shape), shape, bounds)
                for c, (idx, _) in enumerate(sites.values())
            ]
        )
        n = len(addresses)
        start = 2 * np.arange(n)
        groups = np.column_stack((addresses, start, start + 2, np.zeros(n))).astype(
            np.uint32
        )
        bits = (
            np.stack((profile.real, -profile.imag), axis=1)
            .astype(np.float32)
            .ravel()
            .view(np.uint32)
        )
        terms = np.column_stack((bits, np.tile((0, stop), n))).astype(np.uint32)
        ops.append(Dispatch(2, n, 1, 1, 128, 1, 1))
        return ops, bounds, groups, terms, np.ascontiguousarray(waves, np.float32)

    return plan


def _norm2(values):
    flat = values.ravel()
    return float(np.dot(flat, flat))


def _integrate(stepper, impedance, scratch=None):
    """Sample peak energy at command boundaries and always check the terminal state."""
    cfg = stepper.program.config

    def energy():
        e, h = stepper.packed
        if scratch is None:
            return _norm2(e) + impedance**2 * _norm2(h)
        # Dual of the balanced basis used in SpectralAdjoint.transition.
        psi = stepper.memory if stepper._completed % 2 == 0 else scratch
        return (
            _norm2(e)
            + _norm2(h) / impedance**2
            + sum(
                _norm2(psi[sl]) / (scale * cfg.resolution) ** 2
                for sl, scale in (
                    (slice(0, split), 1.0),
                    (slice(split, None), impedance),
                )
            )
        )

    split = stepper.memory_split
    energies = []
    for start in range(0, cfg.num_steps, 64):
        stepper._advance(min(64, cfg.num_steps - start), snapshot=False)
        energies.append(energy())
    z = stepper.spectra.view(np.complex64).ravel().copy()
    return z, np.asarray(energies)


def metal_solves(adjoint, impedance):
    problem = adjoint.problem
    program = problem.program
    cfg = program.config
    shape = tuple(n + 1 for n in program.grid.permittivity.shape)
    indices = tuple(map(np.asarray, adjoint.design_indices))
    plan = dict(problem.execution_plan)
    plan["dft_bytes"] = sum(map(len, indices)) * len(adjoint.frequencies) * 8
    # Forward spectrum, both quadratures and one working copy.
    plan["estimated_peak_bytes"] += 4 * plan["dft_bytes"]
    if plan["estimated_peak_bytes"] > plan["memory_budget_bytes"]:
        raise MemoryError(
            "Metal spectral adjoint exceeds memory budget. Reduce design sites or frequencies."
        )
    problem.execution_plan = MappingProxyType(plan)
    cuts = np.cumsum([len(x) for x in indices])[:-1]
    initial = problem._initial

    def scales(coeffs):
        return tuple(
            (np.float32(cfg.dt) / np.float32(EPS_0))
            * np.reciprocal(np.asarray(getattr(coeffs, "e_permittivity_" + a)))
            for a in "xyz"
        )

    def ratio(energies):
        return np.sqrt(energies[-1] / np.maximum(energies.max(), 1e-30))

    def forward(density, beta):
        frequencies = adjoint.frequencies
        stepper = MetalStepper(
            program,
            initial,
            scales=scales(problem._coefficients(density, beta)),
            spectra=(indices, frequencies),
        )
        z, energy = _integrate(stepper, impedance)
        return (
            stepper.collect(fields=False),
            tuple(np.split(z.reshape(len(frequencies), -1), cuts, axis=1)),
            ratio(energy),
        )

    def backward(coeffs, compact, frequencies):
        frequencies = np.asarray(frequencies, dtype=float)
        f = frequencies.mean()
        times = np.arange(1, cfg.num_steps + 1) * cfg.dt
        sigma = 3 / f
        pulse = np.diff(
            np.exp(-0.5 * ((times - 8 * sigma) / sigma) ** 2 - 2j * np.pi * f * times),
            prepend=0j,
        )
        # Match the FP32 observation clock and angular frequencies in yee.metal.
        # An ideal FP64 clock here introduces a phase offset between the measured
        # response and its normalizing pulse, especially after many cycles.
        omega = np.float32(2 * np.pi) * frequencies.astype(np.float32)
        clock = np.arange(1, cfg.num_steps + 1, dtype=np.float32) * np.float32(cfg.dt)
        normalization = np.exp(1j * (omega[:, None] * clock)) @ pulse
        profile = np.array(compact)
        for key, (_, sl) in adjoint.sites.items():
            if key.startswith("h"):
                profile[sl] *= impedance
        blank = np.empty(0, np.float32)
        state = initial._replace(
            dft_vec_re=blank, dft_vec_im=blank, dft_weight_sum=blank
        )
        # The synthetic impulse response has its own time origin.
        dual = replace(program, config=replace(cfg, t0=0.0), sources=(), monitors=())

        def solve(waves):
            stepper = MetalStepper(
                dual,
                state,
                scales=scales(coeffs),
                defines={"SPECTRAL": 1},
                spectra=(indices, frequencies),
                source_plan=_pulse_plan(
                    dual, shape, state, adjoint.sites, profile, waves
                ),
            )
            session = stepper.session
            while len(session.buffers) < 16:
                session.allocate((0,))
            scratch = session.allocate(stepper.memory.shape)
            codes = session.commands[:, 0]
            codes[:] = np.array([5, 6, 2, 3, 8], np.uint32)[codes]
            return _integrate(stepper, impedance, scratch)

        re, er = solve((pulse.real, pulse.imag))
        im, ei = solve((pulse.imag, -pulse.real))
        z = (re + 1j * im).reshape(len(frequencies), -1) / normalization[:, None]
        return tuple(np.split(z, cuts, axis=1)), ratio(er + ei), cfg.num_steps

    return forward, backward
