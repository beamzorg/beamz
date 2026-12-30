"""Blockwise convergence checks for raw, incident-referenced detector spectra."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpectralCheck:
    steps: int
    flux_change: float
    phasor_change: float
    consecutive_passes: int


@dataclass(frozen=True)
class SpectralStopResult:
    converged: bool
    steps: int
    efficiency: np.ndarray
    checks: tuple[SpectralCheck, ...]


def _phasors(monitor, components):
    """Remove the running DFT average, which changes even after fields decay."""
    weights = np.asarray(monitor.dft_weight_sum)
    if not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError(f"Monitor {monitor.name!r} has no usable DFT samples.")
    return tuple(
        monitor.get_dft_component(name) * weights[:, None] for name in components
    )


def _rms(values):
    return np.sqrt(np.mean(np.abs(values) ** 2, axis=1))


def run_until_spectra_converge(
    simulation,
    incident_simulation,
    *,
    detector_names,
    incident_name,
    source_end_step,
    block_steps,
    max_steps,
    incident_flux_scale=1.0,
    components=("Ez", "Hy"),
    flux_tolerance=0.005,
    phasor_tolerance=0.005,
    consecutive_blocks=3,
    backend="jax",
    on_check=None,
):
    """Extend two cumulative simulations and check both phasors and signed flux.

    Monitor frequencies must match across the detector and incident runs.
    Compare complex field increments per frequency against the larger of the
    incident and detector field RMS. Flux tolerance is an absolute fraction of
    incident power. A cap result includes the last spectrum for diagnostics.
    The caller supplies an upper bound on the actual source shutoff step.
    """
    detector_names = tuple(detector_names)
    components = tuple(components)
    if not detector_names or not components:
        raise ValueError("Specify at least one detector and field component.")
    for value in (source_end_step, block_steps, max_steps, consecutive_blocks):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(
                "Step counts and consecutive_blocks must be positive integers."
            )
    if (
        not source_end_step
        < max_steps
        <= min(len(simulation.time), len(incident_simulation.time))
    ):
        raise ValueError("The runtime cap must follow shutoff and fit both time grids.")
    if not np.array_equal(
        simulation.time[:max_steps], incident_simulation.time[:max_steps]
    ):
        raise ValueError("Detector and incident time grids must agree.")
    if not all(
        np.isfinite(v) and v > 0
        for v in (flux_tolerance, phasor_tolerance, incident_flux_scale)
    ):
        raise ValueError(
            "Tolerances and incident flux scale must be finite and positive."
        )
    if (
        simulation.normalize_source is not None
        or incident_simulation.normalize_source is not None
    ):
        raise ValueError(
            "Adaptive signed-flux comparisons require raw monitor results."
        )

    state = incident_state = previous = None
    checks = []
    steps = passes = 0
    flux = None
    while steps < max_steps:
        # Establish the baseline at shutoff. Every later comparison is from
        # the previous continuation, with no changes to monitor timing.
        count = source_end_step if steps == 0 else min(block_steps, max_steps - steps)
        reference = incident_simulation.advance(
            state=incident_state, num_steps=count, backend=backend, performance=False
        )
        result = simulation.advance(
            state=state, num_steps=count, backend=backend, performance=False
        )
        incident_state, state = reference.state, result.state
        steps += count
        inc = reference.results[incident_name]
        monitors = tuple(result.results[name] for name in detector_names)
        if any(
            not np.array_equal(m.dft_frequencies, inc.dft_frequencies) for m in monitors
        ):
            raise ValueError("Detector and incident DFT frequencies must match.")
        incoming = (
            np.asarray(inc.flux)
            * np.asarray(inc.dft_weight_sum) ** 2
            * incident_flux_scale
        )
        if not np.all(np.isfinite(incoming) & (incoming > 0)):
            # Radiation may not have reached the incident aperture at shutoff.
            previous = None
            passes = 0
            flux = None
            continue
        flux = np.stack(
            [
                np.asarray(m.flux) * np.asarray(m.dft_weight_sum) ** 2 / incoming
                for m in monitors
            ]
        )
        phasors = tuple(_phasors(m, components) for m in (inc, *monitors))
        if not np.isfinite(flux).all() or any(
            not np.isfinite(a).all() for pair in phasors for a in pair
        ):
            raise FloatingPointError("Nonfinite phasors or detector flux.")
        if previous is not None:
            old_flux, old_phasors = previous
            flux_change = float(np.max(np.abs(flux - old_flux)))
            changes = []
            for pair, old_pair in zip(phasors, old_phasors, strict=True):
                for a, b, ref in zip(pair, old_pair, phasors[0], strict=True):
                    scale = np.maximum(np.maximum(_rms(a), _rms(b)), _rms(ref))
                    delta = _rms(a - b)
                    relative = np.divide(
                        delta, scale, out=np.zeros_like(delta), where=scale > 0
                    )
                    changes.append(float(np.max(relative)))
            phasor_change = max(changes)
            passed = (
                count == block_steps
                and flux_change <= flux_tolerance
                and phasor_change <= phasor_tolerance
            )
            passes = passes + 1 if passed else 0
            check = SpectralCheck(steps, flux_change, phasor_change, passes)
            checks.append(check)
            if on_check is not None:
                on_check(check)
            if passes >= consecutive_blocks:
                return SpectralStopResult(True, steps, flux, tuple(checks))
        previous = flux, phasors
    if flux is None:
        raise ValueError("No positive finite incident flux at the runtime cap.")
    return SpectralStopResult(False, steps, flux, tuple(checks))
