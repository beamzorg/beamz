"""Differentiable modal-power and field-intensity objectives."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from numbers import Real

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from beamz.analysis.data import analysis_data
from beamz.analysis.modal_projection import geometry
from beamz.analysis.mode_projection import _monitor_ports
from beamz.analysis.sparameters import _projection_frame, _projection_group
from beamz.devices.monitors import FluxMonitor, ModeMonitor
from beamz.lattice import _FIELD_COMPONENTS
from beamz.simulation.observe import normalization_from_result

from .modes import _coupled_rows


def _coordinate_indices(name, coordinates, requested, *, monitor=None):
    indices = []
    for value in requested:
        matches = np.flatnonzero(
            np.isclose(coordinates, value, rtol=1e-10, atol=0)
            if name == "f"
            else coordinates == value
        )
        if matches.size != 1:
            if monitor is not None:
                raise ValueError(
                    f"Monitor '{monitor}' must record frequency {value:g} Hz exactly once."
                )
            raise KeyError(f"Coordinate {name}={value!r} is not recorded exactly once.")
        indices.append(int(matches[0]))
    return indices


def _transmission(power, incident):
    return power / jnp.where(incident > 1e-12, incident, jnp.nan)


def _weighted_sum(weights, objectives, state):
    return jnp.sum(weights * jnp.stack([objective(state) for objective in objectives]))


class ModalObjective:
    """Composable scalar monitor objective; all optimization objectives are maximized.

    Combine objectives with ``+``, ``-``, and multiplication by finite real weights.
    For example, ``transmission - 0.2 * reflection`` rewards transmission while
    penalizing reflection. A weighted combination uses one forward simulation.
    Its derivative uses one autodiff reverse pass or frequency-grouped adjoint
    simulations, according to the selected gradient backend.
    """

    def __add__(self, other):
        if not isinstance(other, ModalObjective):
            return NotImplemented
        return WeightedObjective(
            (*self.terms, *other.terms), (*self.weights, *other.weights)
        )

    def __radd__(self, other):
        if isinstance(other, Real) and other == 0:
            return self
        return NotImplemented

    def __mul__(self, weight):
        if not isinstance(weight, Real):
            return NotImplemented
        if not np.isfinite(float(weight)):
            raise ValueError("Objective weights must be finite.")
        return WeightedObjective(
            self.terms, tuple(float(weight) * w for w in self.weights)
        )

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        if not isinstance(other, ModalObjective):
            return NotImplemented
        return self + (-other)

    @property
    def terms(
        self,
    ) -> tuple[ModePower | FieldIntensity | FluxPower | TimeIntegratedIntensity, ...]:
        raise NotImplementedError

    @property
    def weights(self) -> tuple[float, ...]:
        raise NotImplementedError

    def bind(self, results, program, cache=None):
        raise NotImplementedError


@dataclass(frozen=True)
class TimeIntegratedIntensity(ModalObjective):
    """Weighted integral of a field's squared time signal.

    reference_integral=None returns the raw integral in field squared seconds;
    a positive reference divides by that fixed value. Uses a point or slice
    FieldRecorder at interval 1, with no DFTs. A normalized ratio is not focusing
    efficiency. Weights follow flattened recorder point order. Multiply by 0.5
    for the focal-point objective in the paper's supplementary Eq S5.
    """

    monitor: str
    spatial_weights: tuple[float, ...]
    reference_integral: float | None = None
    component: str = "Ez"
    frequencies: None = None
    reference_monitor: None = None

    def __post_init__(self):
        # Reuse component/name/spatial-weight validation, without representing
        # the time integral as a frequency sample in any bound computation.
        checked = FieldIntensity(
            self.monitor, self.spatial_weights, (1.0,), self.component
        )
        object.__setattr__(self, "spatial_weights", checked.spatial_weights)
        if self.reference_integral is not None:
            if (
                isinstance(self.reference_integral, (bool, np.bool_))
                or not isinstance(
                    self.reference_integral, (int, float, np.integer, np.floating)
                )
                or not np.isfinite(self.reference_integral)
                or self.reference_integral <= 0
            ):
                raise ValueError("reference_integral must be finite and positive.")
            object.__setattr__(
                self, "reference_integral", float(self.reference_integral)
            )
        if self.frequencies is not None or self.reference_monitor is not None:
            raise ValueError(
                "TimeIntegratedIntensity uses a fixed time-domain reference."
            )

    @property
    def terms(self):
        return (self,)

    @property
    def weights(self):
        return (1.0,)

    def canonical_spec(self):
        return (
            self.monitor,
            self.component,
            self.spatial_weights,
            self.reference_integral,
        )

    def bind(self, results, program, cache=None):
        mon = next(m for m in program.monitors if m.name == self.monitor)
        if mon.recorder_index < 0 or mon.record_interval != 1:
            raise ValueError(
                "TimeIntegratedIntensity requires an interval-one FieldRecorder."
            )
        if self.component not in mon.components:
            raise ValueError("Intensity component is not recorded by the monitor.")
        ci = mon.components.index(self.component)
        size = int(np.prod(mon.field_shapes[ci]))
        if len(self.spatial_weights) != size:
            raise ValueError("Intensity weights must match the recorder point count.")
        weights = np.asarray(self.spatial_weights)
        weights = jnp.asarray(weights / weights.sum())
        # Form the ratio in host precision to avoid underflow of tiny reference
        # integrals (particularly H-field recordings) before division in FP32.
        gain = (
            program.config.dt
            if self.reference_integral is None
            else program.config.dt / self.reference_integral
        )
        if not np.isfinite(gain) or gain > np.finfo(np.float32).max:
            raise ValueError("Time-integral normalization exceeds the FP32 range.")
        buffer = mon.field_buffer_indices[ci]

        def objective(state):
            fields = state.recorded_fields[buffer].reshape(
                program.config.num_steps, size
            )
            return jnp.sum(jnp.abs(fields) ** 2 @ weights) * gain

        return objective


@dataclass(frozen=True)
class FieldIntensity(ModalObjective):
    """Mean normalized DFT intensity of one field component on a monitor.

    ``spatial_weights`` are nonnegative point weights in flattened monitor order;
    they are normalized to sum to one. ``reference_intensity`` is a fixed,
    positive value per monitor frequency, e.g. an empty-domain focal intensity.
    This is an intensity ratio, not an integrated power efficiency. All monitor
    frequencies are used in their configured order; no source normalization is
    applied in addition to the explicit reference.
    """

    monitor: str
    spatial_weights: tuple[float, ...]
    reference_intensity: tuple[float, ...]
    component: str = "Ez"
    frequencies: None = None
    reference_monitor: None = None

    def __post_init__(self):
        if not isinstance(self.monitor, str) or not self.monitor:
            raise ValueError("FieldIntensity.monitor must be a nonempty name.")
        if self.component not in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            raise ValueError("Unsupported intensity field component.")
        for name in ("spatial_weights", "reference_intensity"):
            values = np.asarray(getattr(self, name), dtype=float)
            if values.ndim != 1 or not values.size or not np.isfinite(values).all():
                raise ValueError(f"{name} must be a nonempty finite vector.")
            if (
                name == "spatial_weights"
                and (np.any(values < 0) or not np.any(values > 0))
            ) or (name == "reference_intensity" and np.any(values <= 0)):
                raise ValueError(f"Invalid {name} values.")
            object.__setattr__(self, name, tuple(float(v) for v in values))
        if self.frequencies is not None or self.reference_monitor is not None:
            raise ValueError(
                "FieldIntensity uses all frequencies and a fixed reference."
            )

    @property
    def terms(self):
        return (self,)

    @property
    def weights(self):
        return (1.0,)

    def canonical_spec(self):
        return (
            self.monitor,
            self.component,
            self.spatial_weights,
            self.reference_intensity,
        )

    def bind(self, results, program, cache=None):
        spectrum = self.bind_spectrum(results, program, cache)
        return lambda state: jnp.mean(spectrum(state))

    def bind_spectrum(self, results, program, cache=None):
        mon = next(m for m in program.monitors if m.name == self.monitor)
        original = results[self.monitor]
        if self.component not in original.monitor.dft_components:
            raise ValueError("Intensity component is not recorded by the monitor.")
        if len(self.spatial_weights) != mon.dft_point_count:
            raise ValueError("Intensity weights must match the monitor point count.")
        if len(self.reference_intensity) != mon.freq_count:
            raise ValueError(
                "Reference intensity must match the monitor frequency count."
            )
        weights = jnp.asarray(self.spatial_weights)
        weights = weights / jnp.sum(weights)
        reference = jnp.asarray(self.reference_intensity)
        ci = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz").index(self.component)
        start = mon.dft_value_offset
        count = 6 * mon.freq_count * mon.dft_point_count

        def spectrum(state):
            field = (
                state.dft_vec_re[start : start + count]
                + 1j * state.dft_vec_im[start : start + count]
            ).reshape(6, mon.freq_count, mon.dft_point_count)[ci]
            temporal = state.dft_weight_sum[
                mon.dft_weight_offset : mon.dft_weight_offset + mon.freq_count
            ]
            field = field * (2.0 / jnp.maximum(temporal, 1e-18))[:, None]
            return (jnp.abs(field) ** 2 @ weights) / reference

        return spectrum


@dataclass(frozen=True)
class FluxPower(ModalObjective):
    """Mean signed detector flux divided by a fixed per-frequency reference.

    Use the incident flux from a separate reference run with the same source
    and normalization. References follow the detector's configured frequency
    order. The normalized power is not clipped.
    """

    monitor: str
    reference_power: tuple[float, ...]
    frequencies: None = None
    reference_monitor: None = None

    def __post_init__(self):
        if not isinstance(self.monitor, str) or not self.monitor:
            raise ValueError("FluxPower.monitor must be a nonempty name.")
        power = np.asarray(self.reference_power, dtype=float)
        if (
            power.ndim != 1
            or not power.size
            or not np.all(np.isfinite(power) & (power > 0))
        ):
            raise ValueError("FluxPower requires finite positive reference powers.")
        if self.frequencies is not None or self.reference_monitor is not None:
            raise ValueError(
                "FluxPower uses all monitor frequencies and a fixed reference."
            )
        object.__setattr__(self, "reference_power", tuple(float(v) for v in power))

    @property
    def terms(self):
        return (self,)

    @property
    def weights(self):
        return (1.0,)

    def canonical_spec(self):
        return self.monitor, self.reference_power

    def bind(self, results, program, cache=None):
        spectrum = self.bind_spectrum(results, program, cache)
        return lambda state: jnp.mean(spectrum(state))

    def bind_spectrum(self, results, program, cache=None):
        mon = next(m for m in program.monitors if m.name == self.monitor)
        result = results[self.monitor]
        if not isinstance(result.monitor, FluxMonitor):
            raise ValueError("FluxPower requires a FluxMonitor.")
        if len(self.reference_power) != mon.freq_count or not mon.dft_point_count:
            raise ValueError(
                "Reference power must match the populated monitor frequencies."
            )
        if not 0 <= mon.normal_axis < 3:
            raise ValueError("FluxPower requires an axis-aligned detector.")

        start = mon.dft_value_offset
        count = 6 * mon.freq_count * mon.dft_point_count
        weights = (
            mon.integration_weights
            if mon.integration_weights.size
            else jnp.full((mon.dft_point_count,), mon.power_scale)
        )
        # Match the H half-step phase correction in monitor_dft_flux.
        phase = jnp.asarray(
            np.exp(-1j * np.pi * np.asarray(mon.freq_hz) * program.config.dt)
        )
        j, k = (mon.normal_axis + 1) % 3, (mon.normal_axis + 2) % 3
        reference = jnp.asarray(self.reference_power)

        def spectrum(state):
            raw = (
                state.dft_vec_re[start : start + count]
                + 1j * state.dft_vec_im[start : start + count]
            ).reshape(6, mon.freq_count, mon.dft_point_count)
            temporal = state.dft_weight_sum[
                mon.dft_weight_offset : mon.dft_weight_offset + mon.freq_count
            ]
            field = (
                raw
                * (result.dft_amplitude_scale / jnp.maximum(temporal, 1e-18))[:, None]
            )
            cross = field[j] * jnp.conj(field[3 + k] * phase[:, None]) - field[
                k
            ] * jnp.conj(field[3 + j] * phase[:, None])
            return 0.5 * mon.normal_sign * (jnp.real(cross) @ weights) / reference

        return spectrum


@dataclass(frozen=True)
class ModePower(ModalObjective):
    """Mean modal power or transmission over selected monitor frequencies.

    ``frequencies=None`` uses every target-monitor frequency with equal weight.
    Otherwise supply a nonempty sequence in Hz; every entry must match a recorded
    frequency (no interpolation). To assign different spectral weights, combine
    multiple ``ModePower`` terms. One frequency retains the original API behavior.

    ``direction`` matches ``results.mode(name).amps``. With ``reference_monitor``,
    divide each power by that monitor's power at the *same frequency*, then average
    the ratios. The reference defaults to the positive-direction fundamental mode.
    Without a reference, divide by nominal source power. Both mode bases stay fixed;
    the derivative includes the measured reference amplitude's dependence on fields.
    """

    monitor: str
    mode_index: int = 0
    direction: str = "+"
    reference_monitor: str | None = None
    frequencies: tuple[float, ...] | None = None
    reference_mode_index: int = 0
    reference_direction: str = "+"

    def __post_init__(self):
        for name in ("monitor", "reference_monitor"):
            monitor = getattr(self, name)
            if monitor is None and name == "reference_monitor":
                continue
            if not isinstance(monitor, str) or not monitor:
                raise ValueError(f"ModePower.{name} must be a nonempty name.")
        for name in ("direction", "reference_direction"):
            if getattr(self, name) not in {"+", "-"}:
                raise ValueError(f"ModePower.{name} must be '+' or '-'.")
        for name in ("mode_index", "reference_mode_index"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(float(value))
                or int(float(value)) != value
                or value < 0
            ):
                raise ValueError(f"ModePower.{name} must be a nonnegative integer.")
            object.__setattr__(self, name, int(float(value)))
        if self.frequencies is not None:
            values = np.asarray(self.frequencies, dtype=float)
            if (
                values.ndim != 1
                or not values.size
                or not np.isfinite(values).all()
                or np.any(values <= 0)
                or np.unique(values).size != values.size
            ):
                raise ValueError(
                    "frequencies must be a nonempty sequence of distinct positive finite values in Hz."
                )
            object.__setattr__(self, "frequencies", tuple(map(float, values)))

    @property
    def terms(self):
        return (self,)

    @property
    def weights(self):
        return (1.0,)

    def __call__(self, data):
        frequencies = self.frequencies or data[self.monitor].amps.coords["f"]

        def power(name, direction, mode_index):
            amps = data[name].amps.sel(
                direction=direction, mode_index=mode_index, f=frequencies
            )
            return jnp.abs(amps.values) ** 2

        values = power(self.monitor, self.direction, self.mode_index)
        if self.reference_monitor is not None:
            incident = power(
                self.reference_monitor,
                self.reference_direction,
                self.reference_mode_index,
            )
            values = _transmission(values, incident)
        else:
            values = values / data[self.monitor].source_power
        return self._reduce(values)

    def _reduce(self, values):
        return jnp.mean(values)

    def bind(self, results, program, cache=None):
        spectrum = self.bind_spectrum(results, program, cache)
        return lambda state: self._reduce(spectrum(state))

    def bind_spectrum(self, results, program, cache=None):
        """Bind per-frequency powers; retain requested order when selecting a band."""
        cache = {} if cache is None else cache
        frequencies = self.frequencies or tuple(
            results[self.monitor].get_dft_frequencies()
        )
        power = self._bind_power(results, program, frequencies, cache)
        if self.reference_monitor is None:
            return power
        reference = replace(
            self,
            monitor=self.reference_monitor,
            mode_index=self.reference_mode_index,
            direction=self.reference_direction,
            reference_monitor=None,
        )._bind_power(results, program, frequencies, cache)

        return lambda state: _transmission(power(state), reference(state))

    def _bind_power(self, results, program, frequencies, cache):
        amplitude = self._bind_amplitude(results, program, frequencies, cache)
        incident_power = float(results.sources[0].power)

        def power_spectrum(state):
            value = amplitude(state)
            return jnp.real(value * jnp.conj(value)) / incident_power

        return power_spectrum

    def _bind_amplitude(self, results, program, frequencies, cache):
        """Bind complex amplitudes using ordinary BeamZ modal normalization."""
        key = ("amplitude", self.monitor, self.mode_index, self.direction, frequencies)
        if key in cache:
            return cache[key]
        name = self.monitor
        record = results[name]
        monitor = record.monitor
        if not isinstance(monitor, ModeMonitor):
            raise ValueError("ModePower requires a ModeMonitor.")
        if self.mode_index >= monitor.mode_spec.num_modes:
            raise ValueError("ModePower.mode_index exceeds the monitor's num_modes.")
        selected = _coordinate_indices(
            "f", record.get_dft_frequencies(), frequencies, monitor=name
        )
        if not selected:
            raise ValueError("ModePower requires at least one recorded frequency.")
        # Reuse the port family for every direction and selected frequency.
        plan = ("monitor", name)
        if plan not in cache:
            data = analysis_data(results, name)
            pol = None if data.is_3d else program.config.polarization_2d
            ports = _monitor_ports(monitor, name, monitor.mode_spec, pol)
            spec = next(mon for mon in program.monitors if mon.name == name)
            spectra = cache.setdefault("source_spectra", {})
            normalization = normalization_from_result(
                results, record, source=0, spectra=spectra
            )
            if normalization is None:
                raise ValueError(
                    "The source has no usable spectrum at the objective frequency."
                )
            norm = np.asarray(normalization.field_amplitude_norm)
            cache[plan] = data, ports, spec, norm, {}
        data, ports, spec, norm, mode_cache = cache[plan]
        norm = norm[selected]
        if not np.isfinite(norm).all() or np.any(abs(norm) < 1e-12):
            raise ValueError(
                "The source spectrum is too small at an objective frequency."
            )
        if not 0 < float(results.sources[0].power) < np.inf:
            raise ValueError("The incident source power must be positive.")
        rows, phase_rows = [], []
        # Share physical mode bases across objectives, directions, and modes.
        # This cache belongs to one fixed simulation; it never follows updates.
        lane = int(self.direction == "-")
        port = ports[self.mode_index]
        for frequency in np.asarray(data.frequencies)[selected]:
            freq = float(frequency)
            if data.is_3d:
                projections, coefficients = _coupled_rows(
                    data, ports, freq, spec.dft_point_count, mode_cache
                )
                projection = projections[self.mode_index]
                row = coefficients[self.mode_index, lane]
            else:
                (projection,) = _projection_group(data, (port,), freq, mode_cache)
                pinv = projection["pinv"][lane]
                row = pinv * projection.get("projection_weights", 1.0)
            rows.append(row)
            aligned = partial(
                geometry._monitor_projection_phase, frequencies=freq, dt=data.dt
            )
            frame = _projection_frame(projection, freq, aligned)
            phase_rows.append([phase[0] for phase in frame.values()])
        indices = jnp.asarray([_FIELD_COMPONENTS.index(name) for name in frame])
        rows = jnp.asarray(np.stack(rows))
        phases = jnp.asarray(phase_rows)[:, :, None]
        norm = jnp.asarray(norm)[:, None, None]
        selected = jnp.asarray(selected)

        def amplitude_spectrum(state):
            fields = spec.complex_dft(state)[indices, selected[:, None]]
            window_sum = jnp.maximum(
                state.dft_weight_sum[spec.dft_weight_offset + selected], 1e-18
            )
            vector = (fields * phases * (2 / window_sum[:, None, None]) / norm).reshape(
                len(frequencies), -1
            )
            return jnp.sum(rows * vector, axis=1)

        cache[key] = amplitude_spectrum
        return amplitude_spectrum


@dataclass(frozen=True)
class SoftMinModePower(ModePower):
    """Smooth lower bound on the weakest selected modal transmission.

    Reduce the normalized spectrum ``p`` as
    ``-temperature * logsumexp(-p / temperature)``. For N frequencies this
    lies between ``min(p) - temperature * log(N)`` and ``min(p)``. There is
    no division by N inside the logarithm. A smaller temperature focuses the
    derivative more strongly on the weakest frequencies. ``spectra`` still
    returns the unreduced physical powers.
    """

    temperature: float = 0.03

    def __post_init__(self):
        super().__post_init__()
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, Real)
            or not np.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("temperature must be a finite positive scalar.")
        object.__setattr__(self, "temperature", float(self.temperature))

    def _reduce(self, values):
        return -self.temperature * logsumexp(-values / self.temperature)


@dataclass(frozen=True, init=False)
class WeightedObjective(ModalObjective):
    """A weighted sum of power/intensity objectives evaluated in one FDTD solve.

    Negative weights penalize unwanted powers. Weights are not automatically
    normalized, and no power values are clipped. Usually construct this through
    objective arithmetic, e.g. ``0.5 * (short_to_top + long_to_bottom) - leakage``.
    """

    _terms: tuple[ModePower | FieldIntensity | FluxPower | TimeIntegratedIntensity, ...]
    _weights: tuple[float, ...]

    def __init__(self, terms, weights):
        terms, weights = tuple(terms), tuple(float(w) for w in weights)
        if not terms or not all(
            isinstance(
                t, (ModePower, FieldIntensity, FluxPower, TimeIntegratedIntensity)
            )
            for t in terms
        ):
            raise ValueError(
                "WeightedObjective requires nonempty power/intensity terms."
            )
        if len(terms) != len(weights) or not np.isfinite(weights).all():
            raise ValueError("Objective weights must be finite and match the terms.")
        object.__setattr__(self, "_terms", terms)
        object.__setattr__(self, "_weights", weights)

    @property
    def terms(self):
        return self._terms

    @property
    def weights(self):
        return self._weights

    def __call__(self, data):
        if any(not isinstance(term, ModePower) for term in self.terms):
            raise TypeError(
                "Flux and field intensity objectives require TopologyProblem; the modal-data callback supports ModePower terms only."
            )
        return _weighted_sum(jnp.asarray(self.weights), self.terms, data)

    def canonical_spec(self):
        return self.terms, self.weights

    def bind(self, results, program, cache=None):
        cache = {} if cache is None else cache
        objectives = [term.bind(results, program, cache) for term in self.terms]
        return partial(_weighted_sum, jnp.asarray(self.weights), objectives)
