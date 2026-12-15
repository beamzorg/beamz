"""Decode packed acquisitions into immutable monitor results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np

from beamz import lattice
from beamz.devices._immutable import _convert, immutable_snapshot, readonly_array
from beamz.devices._placement import SnappedRegion
from beamz.devices.monitors.compiler import CompiledMonitorSpec
from beamz.devices.monitors.monitors import _Monitor
from beamz.simulation.results import observe
from beamz.simulation.results.metadata import MaterialRegion, _member, _optional_float


class _MonitorBuffers(Protocol):
    """Packed monitor arrays consumed when detaching a run."""

    powers: Any
    timestamps: Any
    counts: Any
    freq_flux_re: Any
    freq_flux_im: Any
    dft_vec_re: Any
    dft_vec_im: Any
    dft_weight_sum: Any
    recorded_fields: Any
    recorded_steps: Any
    recorded_times: Any
    recorded_counts: Any


class _RunConfigLike(Protocol):
    """Execution values needed to decode packed monitor arrays."""

    dt: float
    resolution: float
    is_3d: bool
    plane_2d: str
    polarization_2d: str


def _raw_dft_fields(
    spec: CompiledMonitorSpec, state: _MonitorBuffers, config: _RunConfigLike
) -> dict[str, np.ndarray]:
    """Detach cumulative DFT vectors with public component names and signs."""
    if not spec.dft_enabled or spec.freq_count <= 0 or spec.dft_point_count <= 0:
        return {}
    packed = spec.dft_packed_components
    components = range(6) if packed is None else packed
    mask = np.asarray(spec.dft_component_mask, dtype=np.float32)
    real = np.asarray(spec.dft_view(state.dft_vec_re))
    imag = np.asarray(spec.dft_view(state.dft_vec_im))
    planar = () if config.is_3d else lattice._ACTIVE_2D[config.polarization_2d]
    fields = {}
    for slot, component in enumerate(components):
        if mask[component] <= 0.0:
            continue
        name = lattice._FIELD_COMPONENTS[component]
        values = np.empty(real.shape[1:], dtype=np.complex128)
        values.real = real[slot]
        values.imag = imag[slot]
        if name in planar:
            name, sign = lattice.public_component_2d(
                name, config.plane_2d, config.polarization_2d
            )
            if sign == -1:
                values *= -1
        fields[name] = values
    return fields


def _snapshot_fields(values: Mapping[str, np.ndarray]) -> Mapping[str, np.ndarray]:
    if not isinstance(values, Mapping):
        raise TypeError("MonitorResults field collections must be mappings.")
    return (
        values
        if isinstance(values, observe._OwnedFields)
        else immutable_snapshot(values)
    )


@dataclass(frozen=True)
class MonitorResults:
    """Store the immutable acquisitions produced by one monitor.

    Instances are created during execution and owned by :class:`SimulationResults`.
    Arrays and mappings are detached from JAX runtime buffers and made read-only, so
    retaining or analyzing monitor data never affects continuation state.

    Attributes
    ----------
    monitor : monitor specification
        Immutable monitor geometry and acquisition settings used for this result.
    fields : mapping of str to numpy.ndarray
        Recorded time-domain field frames keyed by component name.
    power_history, power_timestamps : numpy.ndarray
        Time-domain power samples and their physical times.
    power_spectrum : numpy.ndarray
        Complex frequency-domain flux samples after the selected source
        normalization is applied.
    dft_fields : mapping of str to numpy.ndarray
        Complex frequency-domain field samples keyed by component name.
    dft_frequencies : numpy.ndarray
        Frequencies in hertz corresponding to the first DFT axis.
    dft_weight_sum : numpy.ndarray
        Temporal-window normalization accumulated at each DFT frequency.
    dft_base_dt : float
        Base timestep in seconds used for DFT accumulation.
    resolution : float
        Spatial cell size in metres used for flux integration.
    normal_axis, normal_sign, power_scale
        Orientation and scaling metadata for flux monitors.
    field_times, field_steps : numpy.ndarray
        Physical times and completed-step indices for recorded field frames.
    objective_value : float or None
        Optional scalar objective associated with this acquisition.
    material_region : MaterialRegion or None
        Material snapshot colocated with the monitor for downstream modal analysis.
    sample_region : SnappedRegion or None
        Exact grid-aware spatial region retained from monitor compilation.

    Examples
    --------
    >>> results = sim.run()
    >>> monitor = results["fields"]
    >>> frames = monitor.fields["Ez"]
    >>> steps = monitor.field_steps

    Notes
    -----
    Different monitor types populate different fields. For example, a
    ``FieldRecorder`` fills ``fields`` and frame coordinates, while a frequency
    ``FieldMonitor`` fills ``dft_fields`` and ``dft_frequencies``. Empty arrays or
    mappings indicate that an acquisition was not configured.
    """

    monitor: _Monitor
    fields: Mapping[str, np.ndarray]
    power_history: np.ndarray
    power_timestamps: np.ndarray
    power_spectrum: np.ndarray
    dft_fields: Mapping[str, np.ndarray] = field(default_factory=dict)
    dft_frequencies: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=float)
    )
    dft_weight_sum: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    dft_base_dt: float = 0.0
    # A real carrier contains half its phasor at positive frequency; a complex
    # exp(-i omega t) carrier contains the full phasor.
    dft_amplitude_scale: float = 2.0
    resolution: float = 0.0
    normal_axis: int = -1
    normal_sign: float = 1.0
    power_scale: float = 0.0
    integration_weights: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=float)
    )
    _raw_dft_fields: Mapping[str, np.ndarray] | None = field(
        default=None, compare=False, repr=False
    )
    _raw_power_spectrum: np.ndarray | None = field(
        default=None, compare=False, repr=False
    )
    field_times: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    field_steps: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    objective_value: float | None = None
    material_region: MaterialRegion | None = field(
        default=None, compare=False, repr=False
    )
    sample_region: SnappedRegion | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.monitor, _Monitor):
            raise TypeError("MonitorResults.monitor must be a canonical monitor.")
        _member(self, "material_region", MaterialRegion, optional=True)
        _member(self, "sample_region", SnappedRegion, optional=True)
        object.__setattr__(self, "fields", _snapshot_fields(self.fields))
        # Raw and displayed spectra share one snapshot until normalization.
        for name, freeze in (
            ("dft_fields", _snapshot_fields),
            ("power_spectrum", readonly_array),
        ):
            value = getattr(self, name)
            raw = getattr(self, "_raw_" + name)
            snapshot = freeze(value)
            original = snapshot if raw is None or raw is value else freeze(raw)
            object.__setattr__(self, name, snapshot)
            object.__setattr__(self, "_raw_" + name, original)
        _convert(
            self,
            readonly_array,
            "power_history",
            "power_timestamps",
            "field_times",
            "field_steps",
            "dft_frequencies",
            "dft_weight_sum",
            "integration_weights",
        )
        if self.field_times.shape != self.field_steps.shape:
            raise ValueError(
                "Recorded field times and steps must have matching shapes."
            )
        _convert(self, _optional_float, "objective_value")
        _convert(self, float, "dft_base_dt", "resolution", "normal_sign", "power_scale")
        _convert(self, int, "normal_axis")

    def get_dft_frequencies(self):
        """Return frequencies associated with frequency-domain acquisitions.

        Returns
        -------
        numpy.ndarray
            One-dimensional frequency coordinates in hertz.

        Notes
        -----
        This compatibility accessor applies the same frequency interpretation used
        by BeamZ analysis adapters. The returned data is derived from this immutable
        result and does not access simulation state.
        """
        return observe.monitor_frequencies(self)

    def get_dft_component(self, component: str):
        """Return one complex frequency-domain field component.

        Parameters
        ----------
        component : str
            Public field component name, such as ``"Ez"`` or ``"Hy"``.

        Returns
        -------
        numpy.ndarray
            Complex DFT samples with frequency as the leading axis.

        Raises
        ------
        ValueError
            If the requested component was not acquired by this monitor.

        Examples
        --------
        >>> ez = results["frequency_fields"].get_dft_component("Ez")
        """
        return observe.monitor_dft_component(self, component)

    def get_dft_flux(self):
        """Return the monitor's complex frequency-domain flux.

        Returns
        -------
        numpy.ndarray
            Complex flux indexed by :meth:`get_dft_frequencies`.

        Notes
        -----
        Orientation, integration scale, and source normalization have already been
        applied to this result view.
        """
        return observe.monitor_dft_flux(self)

    @property
    def flux(self):
        """Return the most appropriate flux acquisition for this monitor.

        Returns
        -------
        numpy.ndarray
            Frequency-domain flux when configured, otherwise the recorded
            time-domain power history.

        Examples
        --------
        >>> transmitted = results["output"].flux
        """
        return observe.monitor_flux(self)

    def snapshot(self, component: str, index: int = -1) -> Mapping[str, Any]:
        """Return one immutable view of a recorded field frame.

        Parameters
        ----------
        component : str
            Recorded field component to select.
        index : int, default=-1
            Frame index. Standard Python negative indexing is supported.

        Returns
        -------
        mapping
            Read-only mapping with ``field``, ``field_name``, physical time ``t``,
            and completed ``step``.

        Raises
        ------
        ValueError
            If the monitor did not record ``component``.
        IndexError
            If ``index`` is outside the recorded frame range.

        Examples
        --------
        >>> final = results["fields"].snapshot("Ez")
        >>> final["step"] == results["fields"].field_steps[-1]
        True
        """
        try:
            frames = self.fields[str(component)]
        except KeyError as exc:
            raise ValueError(
                f"Monitor did not record {component!r}; available: {tuple(self.fields)}"
            ) from exc
        return MappingProxyType(
            {
                "field": frames[index],
                "field_name": str(component),
                "t": float(self.field_times[index]),
                "step": int(self.field_steps[index]),
            }
        )

    @classmethod
    def from_compiled_state(
        cls,
        monitor: _Monitor,
        spec: CompiledMonitorSpec,
        state: _MonitorBuffers,
        config: _RunConfigLike,
        *,
        owned_recordings: bool = False,
    ) -> "MonitorResults":
        """Detach one monitor's immutable data from packed runtime state.

        Parameters
        ----------
        monitor : monitor specification
            Public monitor associated with the compiled entry.
        spec : CompiledMonitorSpec
            Grid-aware packed acquisition plan.
        state : monitor-buffer object
            Completed runtime carry containing packed monitor arrays.
        config : run-config object
            Time-step, resolution, dimensionality, and plane metadata.

        Returns
        -------
        MonitorResults
            NumPy-backed, read-only monitor acquisitions independent of runtime state.

        Notes
        -----
        This constructor is part of BeamZ's execution-to-results boundary. Typical
        application code receives instances from ``Simulation.run()`` or
        ``Simulation.advance()`` rather than calling it directly.
        """
        recorder = spec.recorder_index
        if recorder >= 0:
            stop = int(np.asarray(state.recorded_counts[recorder]))
            channels = zip(spec.components, spec.field_buffer_indices, strict=True)
            fields = {
                name: np.asarray(state.recorded_fields[index][:stop])
                for name, index in channels
            }
            return cls(
                monitor=monitor,
                fields=observe._OwnedFields(fields) if owned_recordings else fields,
                power_history=np.empty(0),
                power_timestamps=np.empty(0),
                power_spectrum=np.empty(0, dtype=np.complex64),
                field_times=np.asarray(state.recorded_times[recorder][:stop], float),
                field_steps=np.asarray(state.recorded_steps[recorder][:stop], int),
                sample_region=spec.sample_region,
            )
        index, bins = int(spec.monitor_index), int(spec.freq_count)
        count = int(np.asarray(state.counts)[index])
        weights = np.asarray(state.dft_weight_sum[spec.dft_weight_slice], float)

        def history(values: Any) -> np.ndarray:
            return (
                np.asarray(values[index, :count], dtype=float) if count else np.empty(0)
            )

        spectrum = np.empty(
            bins if spec.accumulate_frequency and bins > 0 else 0, dtype=np.complex64
        )
        if spectrum.size:
            spectrum.real = np.asarray(state.freq_flux_re[index, :bins])
            spectrum.imag = np.asarray(state.freq_flux_im[index, :bins])
        frequencies = (
            monitor.freqs.ravel() if monitor.freqs.size >= bins else spec.freq_hz
        )
        complex_carrier = np.iscomplexobj(getattr(state, "ex", 0.0))
        return cls(
            monitor=monitor,
            fields={},
            power_history=history(state.powers),
            power_timestamps=history(state.timestamps),
            power_spectrum=spectrum,
            dft_fields=observe._OwnedFields(_raw_dft_fields(spec, state, config)),
            dft_frequencies=np.asarray(frequencies[:bins], float),
            dft_weight_sum=weights,
            dft_base_dt=config.dt,
            dft_amplitude_scale=1.0 if complex_carrier else 2.0,
            resolution=config.resolution,
            normal_axis=spec.normal_axis,
            normal_sign=spec.normal_sign,
            power_scale=spec.power_scale,
            integration_weights=np.asarray(spec.integration_weights),
            sample_region=spec.sample_region,
        )
