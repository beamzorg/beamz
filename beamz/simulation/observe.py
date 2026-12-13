"""Generic monitor and field-recorder sampling and accumulation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from beamz.const import LIGHT_SPEED
from beamz.devices._immutable import readonly_array
from beamz.devices.monitors.compiler import dft_sizes
from beamz.devices.monitors.monitors import _line_integral_scale_2d, _line_normal_2d
from beamz.devices.sources.specs import GaussianBeamSource, GaussianSource, ModeSource
from beamz.lattice import _FIELD_COMPONENTS, sampling_coordinates, yee_flux
from beamz.simulation.model import SimulationState


class _OwnedFields(Mapping[str, np.ndarray]):
    """Read-only result views whose storage is privately owned by the result."""

    def __init__(self, values):
        self._values = MappingProxyType(
            {
                name: np.asarray(memoryview(value).toreadonly())
                for name, value in values.items()
            }
        )

    def __getitem__(self, name):
        return self._values[name]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)


@dataclass(frozen=True)
class SourceNormalization:
    """Store source-spectrum and launch-power normalization data."""

    waveform_spectrum: np.ndarray
    launch_power_ratio: np.ndarray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "waveform_spectrum",
            readonly_array(self.waveform_spectrum, dtype=np.complex128),
        )
        if self.launch_power_ratio is not None:
            object.__setattr__(
                self,
                "launch_power_ratio",
                readonly_array(self.launch_power_ratio, dtype=float),
            )

    @property
    def field_amplitude_norm(self) -> np.ndarray:
        """Return complex field-amplitude normalization by frequency."""
        spectrum = np.asarray(self.waveform_spectrum, dtype=np.complex128).reshape(-1)
        power = self.launch_power_ratio
        if power is None:
            return spectrum
        power = np.asarray(power, dtype=float).reshape(-1)
        if power.shape != spectrum.shape:
            return spectrum
        scale = np.ones_like(power)
        valid = np.isfinite(power) & (power > 1e-24)
        scale[valid] = np.sqrt(power[valid])
        return spectrum * scale

    @property
    def power_norm(self) -> np.ndarray:
        """Return real power normalization by frequency."""
        spectrum = np.asarray(self.waveform_spectrum, dtype=np.complex128).reshape(-1)
        scale = np.abs(spectrum) ** 2
        power = self.launch_power_ratio
        if power is None:
            return scale
        power = np.asarray(power, dtype=float).reshape(-1)
        if power.shape == spectrum.shape:
            valid = np.isfinite(power) & (power > 1e-24)
            scale[valid] *= power[valid]
        return scale


def _source_launch_power_ratio(source, freqs, *, fields=None, dt=None):
    if not isinstance(source, ModeSource):
        return None
    power = source.launch_power_normalization_spectrum(freqs, fields=fields, dt=dt)
    if power is None:
        return None
    power = np.asarray(power, dtype=float).reshape(-1)
    if power.shape != np.asarray(freqs).reshape(-1).shape:
        return None
    valid = np.isfinite(power) & (power > 1e-24)
    if not np.any(valid):
        return None
    return np.where(valid, power, 1.0)


def _signal_dft_spectrum(signal, sample_times, freqs, *, quadrature=None):
    from beamz.devices.sources.time import _discrete_spectrum

    freqs = np.asarray(freqs, dtype=float).reshape(-1)
    times = np.asarray(sample_times, dtype=float).reshape(-1)
    signal = np.asarray(signal, dtype=float).reshape(-1)
    n = min(times.size, signal.size)
    if freqs.size == 0 or n == 0:
        return None
    times, signal = times[:n], signal[:n]
    if quadrature is None:
        spectrum = (2.0 / n) * _discrete_spectrum(signal, times, freqs)
    else:
        # BeamZ monitors use the positive-exponent DFT. The injected forward
        # phasor in that convention has temporal drive I - iQ.
        drive = signal - 1j * np.asarray(quadrature, dtype=float).reshape(-1)[:n]
        spectrum = _discrete_spectrum(drive, times, freqs) / n
    return spectrum if np.any(np.abs(spectrum) > 1e-12) else None


def _sampled_source_spectrum(source, freqs, *, time, dt=None, is_3d=True):
    time = np.asarray(time, dtype=float).reshape(-1)
    if time.size == 0:
        return None
    taper = source.band_taper if isinstance(source, ModeSource) else None
    if taper is not None:
        from beamz.devices.sources.time import sample_tapered_mode_waveform

        if dt is None:
            dt = float(np.median(np.diff(time))) if time.size > 1 else 0.0
        times, signal, quadrature = sample_tapered_mode_waveform(
            source.source_time,
            taper,
            t0=time[0],
            dt=dt,
            num_steps=time.size,
            half_step=not is_3d,
        )
        return _signal_dft_spectrum(signal, times, freqs, quadrature=quadrature)
    sampled_dt = float(np.median(np.diff(time))) if time.size > 1 else 0.0
    if isinstance(source, GaussianSource):
        signal = np.asarray(source.signal, dtype=float).reshape(-1)
        sample_times = time[: signal.size]
    elif isinstance(source, (ModeSource, GaussianBeamSource)) and sampled_dt > 0.0:
        times = float(time[0]) + np.arange(time.size, dtype=np.float64) * sampled_dt
        signal, _ = source.source_time.sample(times)
        sample_dtype = np.float64 if jax.config.read("jax_enable_x64") else np.float32
        signal = np.asarray(signal, dtype=sample_dtype).reshape(-1)
        sample_times = time[: signal.size]
    else:
        return None
    return _signal_dft_spectrum(signal, sample_times, freqs)


def source_normalization(
    sources, freqs, *, time=None, fields=None, dt=None, is_3d=True
):
    """Interpret source configuration as a frequency-domain normalization."""
    return _source_normalization(
        sources, freqs, time=time, fields=fields, dt=dt, is_3d=is_3d, spectra={}
    )


def _source_normalization(sources, freqs, *, time, fields, dt, is_3d, spectra):
    freqs = np.asarray(freqs, dtype=float).reshape(-1)
    if freqs.size == 0:
        return None
    for source in sources or ():
        key = (id(source), tuple(freqs))
        if key not in spectra:
            spectrum = (
                _sampled_source_spectrum(source, freqs, time=time, dt=dt, is_3d=is_3d)
                if time is not None
                else None
            )
            if spectrum is None and (
                isinstance(source, GaussianBeamSource)
                or isinstance(source, ModeSource)
                and source.band_taper is None
            ):
                spectrum = source.source_spectrum(freqs, normalize=True)
            spectra[key] = spectrum
        spectrum = spectra[key]
        if spectrum is None:
            continue
        spectrum = np.asarray(spectrum, dtype=np.complex128).reshape(-1)
        if spectrum.shape == freqs.shape and np.any(np.abs(spectrum) > 1e-12):
            return SourceNormalization(
                spectrum,
                _source_launch_power_ratio(source, freqs, fields=fields, dt=dt),
            )
    return None


def source_field_amplitude_normalization(normalization):
    if normalization is None:
        return None
    value = (
        normalization.field_amplitude_norm
        if isinstance(normalization, SourceNormalization)
        else normalization
    )
    return np.asarray(value, dtype=np.complex128).reshape(-1)


def monitor_frequencies(monitor):
    recorded = np.asarray(monitor.dft_frequencies, dtype=float).reshape(-1)
    return recorded if recorded.size else np.asarray(monitor.monitor.freqs, dtype=float)


def monitor_dft_component(monitor, component):
    component = str(component)
    fields = monitor.dft_fields
    if component not in fields:
        raise ValueError(f"No DFT data recorded for component '{component}'.")
    values = np.asarray(fields[component], dtype=np.complex128)
    nfreq = monitor_frequencies(monitor).size
    if nfreq == 0:
        raise ValueError(f"Monitor '{monitor.name}' has no configured DFT frequencies.")
    values = values.reshape(nfreq, -1)
    weights = np.maximum(
        np.asarray(monitor.dft_weight_sum, dtype=float), 1e-18
    ).reshape(nfreq, 1)
    return (getattr(monitor, "dft_amplitude_scale", 2.0) / weights) * values


def _flux_component(monitor, component):
    values = monitor_dft_component(monitor, component)
    if component.startswith("H") and monitor.dft_base_dt:
        phase = np.exp(-1j * np.pi * monitor_frequencies(monitor) * monitor.dft_base_dt)
        values = values * phase[:, None]
    return values


def _optional_flux_component(monitor, component):
    if component in monitor.dft_fields:
        return _flux_component(monitor, component)
    for available in monitor.dft_fields:
        return np.zeros_like(_flux_component(monitor, available))
    raise ValueError(f"Monitor '{monitor.name}' has no recorded DFT fields.")


def monitor_dft_flux(monitor):
    dx = float(monitor.resolution or 1.0)
    config = monitor.monitor
    if 0 <= monitor.normal_axis <= 2:
        axis = ("x", "y", "z")[monitor.normal_axis]
        sign = monitor.normal_sign
    else:
        normal = _line_normal_2d(config.start, config.end)
        axis, sign = normal or (config.plane_normal, 1.0)

    def field(name):
        return _optional_flux_component(monitor, name)

    if axis == "x":
        component = field("Ey") * np.conjugate(field("Hz")) - field(
            "Ez"
        ) * np.conjugate(field("Hy"))
    elif axis == "y":
        component = field("Ez") * np.conjugate(field("Hx")) - field(
            "Ex"
        ) * np.conjugate(field("Hz"))
    else:
        component = field("Ex") * np.conjugate(field("Hy")) - field(
            "Ey"
        ) * np.conjugate(field("Hx"))

    integration_weights = np.asarray(
        getattr(monitor, "integration_weights", ()), dtype=float
    ).reshape(-1)
    if integration_weights.size == component.shape[1]:
        return 0.5 * np.real(
            np.sum(sign * component * integration_weights[None, :], axis=1)
        )
    measure = float(monitor.power_scale)
    if not measure:
        measure = dx * dx if config.is_3d else _line_integral_scale_2d(axis, dx, dx)
    return 0.5 * np.real(np.sum(sign * component, axis=1)) * measure


def normalization_from_result(results, result, *, source=None, spectra=None):
    """Derive source normalization from a raw run and monitor result."""
    materials = results.metadata.fields.materials or result.material_region
    sources = results.sources if source is None else (results.sources[int(source)],)
    return _source_normalization(
        sources,
        monitor_frequencies(result),
        time=results.metadata.time,
        fields=materials,
        dt=results.metadata.dt,
        is_3d=results.metadata.is_3d,
        spectra={} if spectra is None else spectra,
    )


def monitor_flux(result, results=None):
    del results
    if result.dft_fields:
        return monitor_dft_flux(result)
    return np.asarray(result.power_spectrum)


def _scale_frequency_axis(values, scale):
    array = np.asarray(values)
    scale = np.asarray(scale).reshape(-1)
    if not array.size or array.shape[0] != scale.size:
        return array
    divisor = scale.reshape((scale.size,) + (1,) * (array.ndim - 1))
    return np.divide(
        array,
        divisor,
        out=np.zeros_like(array, dtype=np.result_type(array, divisor)),
        where=np.abs(divisor) > 1e-24,
    )


def renormalize_result(result, source: int | None):
    """Return an immutable raw or source-normalized view of a run result."""
    if source is not None:
        source = int(source)
        if source < 0 or source >= len(result.sources):
            raise ValueError(
                f"normalization source {source} is invalid for "
                f"{len(result.sources)} sources."
            )

    raw_monitors = {
        name: (
            replace(
                monitor,
                dft_fields=monitor._raw_dft_fields or {},
                power_spectrum=monitor._raw_power_spectrum,
            )
            if (
                monitor.dft_fields is not monitor._raw_dft_fields
                or monitor.power_spectrum is not monitor._raw_power_spectrum
            )
            else monitor
        )
        for name, monitor in result.monitors.items()
    }
    raw_result = (
        result
        if result.normalization_source is None
        and all(
            monitor is result.monitors[name] for name, monitor in raw_monitors.items()
        )
        else replace(result, monitors=raw_monitors, normalization_source=None)
    )
    if source is None:
        return raw_result

    calibrations = {}
    # Waveforms share one acquisition window; spatial launch calibration remains
    # monitor-specific. Keep this reuse local to one normalization operation.
    spectra = {}
    for name, monitor in raw_monitors.items():
        if not (monitor.dft_fields or monitor.power_spectrum.size):
            continue
        normalization = normalization_from_result(
            raw_result, monitor, source=source, spectra=spectra
        )
        if normalization is None:
            return raw_result
        calibrations[name] = normalization

    if not calibrations:
        return raw_result
    normalized = dict(raw_monitors)
    for name, normalization in calibrations.items():
        monitor = raw_monitors[name]
        field_scale = np.asarray(
            normalization.field_amplitude_norm, dtype=np.complex128
        )
        normalized[name] = replace(
            monitor,
            dft_fields=_OwnedFields(
                {
                    component: _scale_frequency_axis(values, field_scale)
                    for component, values in monitor.dft_fields.items()
                }
            ),
            power_spectrum=_scale_frequency_axis(
                monitor.power_spectrum, normalization.power_norm
            ),
        )
    return replace(raw_result, monitors=normalized, normalization_source=source)


def step_hits_interval(step, interval):
    """Return whether a zero-based step lands on a positive modulo interval."""
    step = jnp.asarray(step, dtype=jnp.int32)
    interval = jnp.maximum(jnp.asarray(interval, dtype=jnp.int32), 1)
    return (step % interval) == 0


def monitor_records_on_step(step, interval):
    """Return whether a monitor emits after this zero-based simulation step."""
    return step_hits_interval(jnp.asarray(step, dtype=jnp.int32) + 1, interval)


def monitor_dft_should_accumulate(enabled, step, t, t_start, t_end, interval):
    """Apply the compiled time window and sampling interval for one DFT sample."""
    t = jnp.asarray(t, dtype=jnp.float32)
    return (
        jnp.asarray(enabled)
        & (t >= jnp.asarray(t_start, dtype=jnp.float32))
        & (t <= jnp.asarray(t_end, dtype=jnp.float32))
        & step_hits_interval(step, interval)
    )


def monitor_dft_window_weight(t, t_start, t_end, use_hann):
    """Return one or the Hann weight selected by a compiled monitor plan."""
    t, t0, t1 = (jnp.asarray(value, dtype=jnp.float32) for value in (t, t_start, t_end))
    span = jnp.maximum(t1 - t0, jnp.asarray(1e-30, dtype=jnp.float32))
    tau = jnp.clip((t - t0) / span, 0.0, 1.0)
    hann = 0.5 * (1.0 - jnp.cos(jnp.asarray(2.0 * np.pi, dtype=jnp.float32) * tau))
    return jnp.where(jnp.asarray(use_hann) & jnp.isfinite(t1) & (t1 > t0), hann, 1.0)


def monitor_dft_sample_scale(
    weight, *, normalization_code, base_dt, record_interval, length_unit
):
    """Scale a nonnegative DFT weight in native or physical units."""
    dtype = jnp.result_type(weight, base_dt, record_interval)
    native = jnp.maximum(jnp.asarray(weight, dtype=dtype), 0.0)
    physical = native * (
        jnp.asarray(base_dt * record_interval * LIGHT_SPEED / length_unit, dtype=dtype)
        / jnp.sqrt(jnp.asarray(2.0 * np.pi, dtype=dtype))
    )
    return jnp.where(jnp.asarray(normalization_code) == 1, physical, native)


def _sample_components(
    fields,
    indices,
    weights,
    *,
    active_mask=None,
    global_shapes=None,
    local_axis=None,
    shard_index: int | jax.Array = 0,
):
    """Gather on spatial axes, masking neighbors owned by other shards."""
    vectors = []
    for component, (field, flat, weight) in enumerate(
        zip(fields, indices, weights, strict=True)
    ):
        if active_mask is not None and not active_mask[component]:
            vectors.append(jnp.zeros(flat.shape[:-1], dtype=field.dtype))
            continue
        shape = field.shape if global_shapes is None else global_shapes[component]
        coordinates = sampling_coordinates(flat, shape)
        if local_axis is None:
            samples = field[coordinates]
        else:
            coordinates = list(coordinates)
            width = field.shape[local_axis]
            local = coordinates[local_axis] - shard_index * width
            coordinates[local_axis] = jnp.clip(local, 0, width - 1)
            samples = jnp.where(
                (local >= 0) & (local < width), field[tuple(coordinates)], 0
            )
        vectors.append(jnp.sum(samples * weight, axis=-1))
    return jnp.stack(vectors)


def monitor_dft_accumulator_dtype():
    """Return the real dtype used for compiled monitor DFT accumulators."""

    # Match global precision so long accumulations gain x64 accuracy when enabled.
    return jnp.float64 if bool(jax.config.read("jax_enable_x64")) else jnp.float32


# Monitor state is a contiguous group in the public continuation tuple.
_state_fields = SimulationState._fields
MONITOR_FIELDS = _state_fields[_state_fields.index("powers") : _state_fields.index("t")]


def _monitor_layout(program) -> dict[str, Any]:
    """Get allocation shapes and dtypes without allocating any recording history."""
    return jax.eval_shape(lambda: empty_monitor_values(program))


def empty_monitor_values(
    program,
    num_steps: int | None = None,
    *,
    host_recorders: bool = False,
    virtual_dft: bool = False,
) -> dict[str, Any]:
    # The public SimulationState.initial() has no compiled monitor plan. Its
    # placeholder arrays are JAX float32 even when global x64 mode is enabled.
    specs = () if program is None else program.monitors
    value_count, weight_count = dft_sizes(specs)
    dft_dtype = jnp.float32 if program is None else monitor_dft_accumulator_dtype()
    xp = np if virtual_dft or (program is not None and not specs) else jnp
    zeros = np.zeros if host_recorders else jnp.zeros
    steps = 1
    if program is not None and specs:
        steps = max(
            1, int(program.config.num_steps if num_steps is None else num_steps)
        )
    capacities = [
        (m, (steps + m.record_interval - 1) // m.record_interval)
        for m in specs
        if m.recorder_index >= 0 or m.accumulate_power
    ]
    frames = [(m, n) for m, n in capacities if m.recorder_index >= 0]
    field_dtype = program.grid.Ex.dtype if frames and program is not None else None
    records = max(
        (n for m, n in capacities if m.accumulate_power), default=int(bool(specs))
    )
    history = (len(specs), records)
    spectral = (len(specs), max((m.freq_count for m in specs), default=0))

    def arena(count: int):
        if virtual_dft:
            return np.broadcast_to(np.asarray(0, dtype=dft_dtype), (count,))
        return xp.zeros((count,), dtype=dft_dtype)

    return dict(
        powers=xp.zeros(history, np.float32),
        timestamps=xp.zeros(history, np.float32),
        counts=xp.zeros(len(specs), np.int32),
        freq_flux_re=xp.zeros(spectral, np.float32),
        freq_flux_im=xp.zeros(spectral, np.float32),
        freq_phase_re=xp.ones(spectral, np.float32),
        freq_phase_im=xp.zeros(spectral, np.float32),
        dft_vec_re=arena(value_count),
        dft_vec_im=arena(value_count),
        dft_weight_sum=arena(weight_count),
        recorded_fields=tuple(
            zeros((n, *shape), dtype=field_dtype)
            for m, n in frames
            for shape in m.field_shapes
        ),
        recorded_steps=tuple(zeros((n,), dtype=jnp.int32) for _, n in frames),
        recorded_times=tuple(zeros((n,), dtype=jnp.float32) for _, n in frames),
        recorded_counts=tuple(zeros((), dtype=jnp.int32) for _ in frames),
    )


def _update_scalar(state, mon, fields, step, time, dt):
    """Support explicit scalar plans without tracing them for field monitors."""
    row = mon.monitor_index
    count = state.counts[row]
    record = (
        monitor_records_on_step(step, mon.record_interval)
        & (count < state.powers.shape[1])
        & mon.accumulate_power
    )
    frequency = (
        step_hits_interval(step, mon.freq_record_interval) & mon.accumulate_frequency
    )

    def sample():
        samples = _sample_components(fields, mon.sample_flat_idx, mon.sample_weights)
        return yee_flux(
            samples,
            mon.normal_axis,
            normal_sign=mon.normal_sign,
            measure=mon.integration_weights
            if mon.integration_weights.size
            else mon.power_scale,
            phasor=jnp.iscomplexobj(samples),
        ).astype(jnp.float32)

    flux = jax.lax.cond(record | frequency, sample, lambda: jnp.float32(0))
    if mon.accumulate_power:
        slot = jnp.minimum(count, state.powers.shape[1] - 1)

        def write(array, value):
            return array.at[row, slot].set(jnp.where(record, value, array[row, slot]))

        state = state._replace(
            powers=write(state.powers, flux),
            timestamps=write(state.timestamps, time),
            counts=state.counts.at[row].add(record.astype(jnp.int32)),
        )
    if not mon.accumulate_frequency or not mon.freq_count:
        return state
    key = (row, slice(0, mon.freq_count))
    real, imag = state.freq_phase_re[key], state.freq_phase_im[key]
    angle = jnp.float32(2 * np.pi) * jnp.asarray(mon.freq_hz, jnp.float32) * time

    def integrate(array, factor):
        return array.at[key].add(jnp.where(frequency, flux * dt * factor, 0.0))

    def rotate(array, value):
        return array.at[key].set(jnp.where(frequency, value, array[key]))

    return state._replace(
        freq_flux_re=integrate(state.freq_flux_re, jnp.cos(angle)),
        freq_flux_im=integrate(state.freq_flux_im, jnp.sin(angle)),
        freq_phase_re=rotate(
            state.freq_phase_re, real * mon.freq_rot_re - imag * mon.freq_rot_im
        ),
        freq_phase_im=rotate(
            state.freq_phase_im, real * mon.freq_rot_im + imag * mon.freq_rot_re
        ),
    )


def _dft_phase_angle(frequencies, time, dtype):
    """Round angular frequency and observation time before their product.

    XLA otherwise reassociates constant frequencies with the timestep arithmetic.
    That changes optical phases by many float32 ULPs over long runs relative to
    the native monitor kernel, even when the fields and clocks agree.
    """
    omega = jax.lax.optimization_barrier(
        jnp.asarray(2.0 * np.pi, dtype=dtype) * jnp.asarray(frequencies, dtype=dtype)
    )
    time = jax.lax.optimization_barrier(jnp.asarray(time, dtype=dtype))
    return omega * time


def _accumulate_dft(
    mon,
    carry,
    field_arrays,
    t_phys,
    dt_scalar,
    *,
    sampled_vectors=None,
    local_offsets=False,
):
    """Gather and accumulate one monitor's compiled field-vector DFT."""
    d_re, d_im, d_w = carry
    dtype = d_re.dtype
    theta = _dft_phase_angle(mon.freq_hz, t_phys, dtype)
    phase_re, phase_im = jnp.cos(theta), jnp.sin(theta)
    window = jnp.asarray(
        monitor_dft_window_weight(
            t_phys,
            mon.dft_t_start,
            mon.dft_t_end,
            mon.dft_window_code == 1,
        ),
        dtype=jnp.float32,
    )
    scale = jnp.asarray(
        monitor_dft_sample_scale(
            window,
            normalization_code=mon.dft_normalization_code,
            base_dt=dt_scalar,
            record_interval=mon.dft_record_interval,
            length_unit=mon.dft_length_unit,
        ),
        dtype=dtype,
    )

    # Compilation has already encoded dimensional colocation in these weighted gathers.
    vectors = sampled_vectors
    if vectors is None:
        vectors = _sample_components(
            field_arrays,
            mon.dft_flat_idx,
            mon.dft_weights,
            active_mask=np.asarray(mon.dft_component_mask),
        )
    component_mask = mon.dft_component_mask.astype(dtype)[:, None, None]
    vector_re = jnp.real(vectors).astype(dtype)
    vector_im = jnp.imag(vectors).astype(dtype)
    delta_re = (
        scale
        * component_mask
        * (
            jnp.einsum("f,cp->cfp", phase_re, vector_re)
            - jnp.einsum("f,cp->cfp", phase_im, vector_im)
        )
    )
    delta_im = (
        scale
        * component_mask
        * (
            jnp.einsum("f,cp->cfp", phase_im, vector_re)
            + jnp.einsum("f,cp->cfp", phase_re, vector_im)
        )
    )
    values = slice(None) if local_offsets else mon.dft_value_slice
    weights = slice(None) if local_offsets else mon.dft_weight_slice
    return (
        d_re.at[values].add(delta_re.reshape(-1)),
        d_im.at[values].add(delta_im.reshape(-1)),
        d_w.at[weights].add(jnp.full((mon.freq_count,), window, dtype=dtype)),
    )


def _record_fields(program, state, abs_step, t_phys, fields):
    """Update every compiled FieldRecorder and return replacement state members."""
    recorded_fields = list(state.recorded_fields)
    recorded_steps = list(state.recorded_steps)
    recorded_times = list(state.recorded_times)
    recorded_counts = list(state.recorded_counts)
    for spec in program.monitors:
        if spec.recorder_index < 0:
            continue
        recorder_index = spec.recorder_index
        count = recorded_counts[recorder_index]
        capacity = recorded_steps[recorder_index].shape[0]
        should_record = monitor_records_on_step(abs_step, spec.record_interval) & (
            count < capacity
        )
        slot = jnp.minimum(count, capacity - 1)
        for component, sign, buffer_index, shape, flat_idx, weights in zip(
            spec.canonical_components,
            spec.component_signs,
            spec.field_buffer_indices,
            spec.field_shapes,
            spec.field_interp_flat_idx,
            spec.field_interp_weights,
            strict=True,
        ):
            value = (
                jnp.sum(
                    fields[component][
                        sampling_coordinates(flat_idx, fields[component].shape)
                    ]
                    * weights,
                    axis=-1,
                ).reshape(shape)
                if flat_idx.size
                else fields[component][tuple(slice(0, size) for size in shape)]
            )
            recorded_fields[buffer_index] = jax.lax.cond(
                should_record,
                lambda buffer, value=value * sign, slot=slot: buffer.at[slot].set(
                    value
                ),
                lambda buffer: buffer,
                recorded_fields[buffer_index],
            )
        recorded_steps[recorder_index] = jax.lax.cond(
            should_record,
            lambda buffer, slot=slot: buffer.at[slot].set(abs_step + 1),
            lambda buffer: buffer,
            recorded_steps[recorder_index],
        )
        recorded_times[recorder_index] = jax.lax.cond(
            should_record,
            lambda buffer, slot=slot: buffer.at[slot].set(t_phys),
            lambda buffer: buffer,
            recorded_times[recorder_index],
        )
        recorded_counts[recorder_index] = count + should_record.astype(jnp.int32)
    return {
        "recorded_fields": tuple(recorded_fields),
        "recorded_steps": tuple(recorded_steps),
        "recorded_times": tuple(recorded_times),
        "recorded_counts": tuple(recorded_counts),
    }


def update_monitors(
    program,
    state: SimulationState,
    abs_step: jnp.ndarray,
    t_phys: jnp.ndarray,
    dt_scalar: jnp.ndarray,
    ex: jnp.ndarray,
    ey: jnp.ndarray,
    ez: jnp.ndarray,
    hx: jnp.ndarray,
    hy: jnp.ndarray,
    hz: jnp.ndarray,
) -> SimulationState:
    if not program.monitors:
        return state
    fields = (ex, ey, ez, hx, hy, hz)
    carry = state.dft_vec_re, state.dft_vec_im, state.dft_weight_sum
    segments: list[tuple[Any, ...]] | None = (
        list(zip(*carry, strict=True)) if isinstance(carry[0], tuple) else None
    )
    for position, mon in enumerate(program.monitors):
        if mon.recorder_index >= 0:
            continue
        if mon.accumulate_power or mon.accumulate_frequency:
            state = _update_scalar(state, mon, fields, abs_step, t_phys, dt_scalar)
        if not (mon.dft_enabled and mon.freq_count and mon.dft_point_count):
            continue
        enabled = monitor_dft_should_accumulate(
            True,
            abs_step,
            t_phys,
            mon.dft_t_start,
            mon.dft_t_end,
            mon.dft_record_interval,
        )
        current = carry if segments is None else segments[position]

        def accumulate(values, mon=mon):
            if values[0].ndim == 2:
                from .distributed_monitors import accumulate_dft

                return accumulate_dft(program, mon, values, fields, t_phys, dt_scalar)
            return _accumulate_dft(
                mon,
                values,
                fields,
                t_phys,
                dt_scalar,
                local_offsets=segments is not None,
            )

        if (
            mon.dft_record_interval == 1
            and mon.dft_t_start == 0.0
            and np.isinf(mon.dft_t_end)
        ):
            updated = tuple(
                jnp.where(enabled, cast(jax.Array, new), cast(jax.Array, old))
                for new, old in zip(accumulate(current), current, strict=True)
            )
        else:
            updated = jax.lax.cond(enabled, accumulate, lambda values: values, current)
        if segments is None:
            carry = updated
        else:
            segments[position] = tuple(updated)

    real, imag, weights = carry if segments is None else zip(*segments, strict=True)
    recordings = (
        _record_fields(
            program,
            state,
            abs_step,
            t_phys,
            dict(zip(_FIELD_COMPONENTS, fields, strict=True)),
        )
        if state.recorded_counts
        else {}
    )
    return state._replace(
        dft_vec_re=real, dft_vec_im=imag, dft_weight_sum=weights, **recordings
    )
