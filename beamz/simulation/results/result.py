"""Detached simulation results and continuation state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import numpy as np

from beamz.devices._immutable import immutable_snapshot

from ..model import CompiledGrid, SimulationState
from . import observe
from .metadata import (
    RunTermination,
    SimulationMetadata,
    SimulationPerformance,
    _analysis_function,
    _member,
    _optional_float,
    material_region_for_monitor,
)
from .monitor import MonitorResults


def _snapshot_source(source):
    # GaussianSource already copies its numeric waveform in __post_init__.
    if (
        type(source) is observe.GaussianSource
        and isinstance(source.signal, np.ndarray)
        and not source.signal.dtype.hasobject
    ):
        return replace(source)
    return immutable_snapshot(source)


@dataclass(frozen=True)
class SimulationResults:
    """Read-only acquisitions returned by :meth:`Simulation.run`.

    Arrays and mappings are detached from runtime buffers. Results survive
    continuation, donation, cache clearing and deletion of the simulation.
    For continuation state, see :class:`SimulationRun`.

    Attributes
    ----------
    metadata : SimulationMetadata
        Frozen grid, time, dimensionality, coordinate, and optional material data.
    monitors : mapping of str to MonitorResults
        Immutable monitor outputs keyed by canonical monitor name.
    sources : tuple
        Immutable source specifications needed for normalization and analysis.
    normalization_source : int or None
        Source index currently used to normalize frequency-domain acquisitions.
        ``None`` means raw monitor data.
    source_launch_powers : tuple of float or None
        Internally calibrated launched powers corresponding to ``sources``.
    performance : SimulationPerformance or None
        JIT- and setup-free execution statistics for the completed run.

    Examples
    --------
    >>> results = sim.run()
    >>> flux = results["output"].flux
    """

    metadata: SimulationMetadata
    monitors: Mapping[str, MonitorResults] = field(default_factory=dict)
    sources: tuple[object, ...] = field(default_factory=tuple, repr=False)
    normalization_source: int | None = None
    source_launch_powers: tuple[float | None, ...] = field(
        default_factory=tuple, repr=False
    )
    termination: RunTermination | None = None
    performance: SimulationPerformance | None = None

    _cuda_plan: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}),
        init=False,
        repr=False,
        compare=False,
    )

    @property
    def cuda_plan(self) -> Mapping[str, Any]:
        """Describe the frozen CUDA schedule, memory budget and selection reason.

        Returns
        -------
        Mapping[str, Any]
            Read-only plan diagnostics; empty for non-CUDA runs.
        """
        return self._cuda_plan

    def __post_init__(self):
        _member(self, "metadata", SimulationMetadata)
        if not isinstance(self.monitors, Mapping):
            raise TypeError("SimulationResults.monitors must be a mapping.")
        for name, result in self.monitors.items():
            if not isinstance(name, str):
                raise TypeError("SimulationResults.monitors keys must be strings.")
            if not isinstance(result, MonitorResults):
                raise TypeError(
                    "SimulationResults.monitors values must be "
                    f"MonitorResults; got {type(result).__name__}."
                )
        object.__setattr__(self, "monitors", MappingProxyType(dict(self.monitors)))
        object.__setattr__(self, "sources", tuple(map(_snapshot_source, self.sources)))
        launch_powers = tuple(self.source_launch_powers) or (None,) * len(self.sources)
        if len(launch_powers) != len(self.sources):
            raise ValueError(
                "SimulationResults.source_launch_powers must match the number of sources."
            )
        powers = tuple(map(_optional_float, launch_powers))
        object.__setattr__(self, "source_launch_powers", powers)
        source = observe._normalization_index(
            self.normalization_source, len(self.sources)
        )
        object.__setattr__(self, "normalization_source", source)
        _member(self, "termination", RunTermination, optional=True)
        _member(self, "performance", SimulationPerformance, optional=True)

    def __getitem__(self, name):
        """Look up a monitor by name, as in ``results["fields"]``. See :meth:`monitor`."""
        return self.monitor(name)

    def monitor(self, name: str) -> MonitorResults:
        """Look up ``name`` in :attr:`monitors`, raising ``KeyError`` if absent.

        Returns
        -------
        MonitorResults
            Read-only acquisition for the named monitor.
        """
        return self.monitors[str(name)]

    def save(self, path):
        """Save the results, DFTs and port material context to a versioned NPZ.

        Pass a string or path-like destination. The archive uses no pickle
        and adds no suffix. Unsupported custom values and object arrays raise
        ``TypeError``.

        Returns
        -------
        None
        """
        from .result_io import save_results

        save_results(self, path)

    @classmethod
    def load(cls, path):
        """Open a path written by :meth:`save` without a live simulation.

        Unsupported archive versions and invalid records raise ``ValueError``.

        Returns
        -------
        SimulationResults
            Detached results including port material context.
        """
        from .result_io import load_results

        return load_results(path)

    def launched_power(self, source: int = 0) -> float:
        """Return the calibrated power leaving a source without a reference run.

        Mode sources use the discrete source-plane Poynting quadrature with Yee
        interpolation and amplitude correction. Plane offsets, finite apertures and
        discretization can affect downstream flux. Gaussian beams report the
        requested power after discrete source-plane normalization.

        Parameters
        ----------
        source : int, default=0
            Index in the simulation's source sequence.

        Returns
        -------
        float
            Positive net launched power in watts.

        Raises
        ------
        ValueError
            For an invalid source index.
        RuntimeError
            When no finite positive calibration is available.

        Examples
        --------
        >>> transmission = results["output"].flux / results.launched_power(0)
        """
        source = int(source)
        if source < 0 or source >= len(self.sources):
            raise ValueError(
                f"source={source} is invalid for {len(self.sources)} sources."
            )
        power = self.source_launch_powers[source]
        if power is None or not np.isfinite(power) or power <= 0.0:
            raise RuntimeError(
                f"An internally calibrated launched power is unavailable for source {source}."
            )
        return float(power)

    def renormalize(self, source: int | None):
        """Choose a source for field-amplitude and power normalization.

        Parameters
        ----------
        source : int or None
            Source index, or ``None`` for raw data. Invalid indices raise ``ValueError``.

        Returns
        -------
        SimulationResults
            Immutable view sharing the metadata. Each view starts from raw
            acquisitions, so changing sources never compounds the scaling.

        Examples
        --------
        >>> raw = results.renormalize(None)
        >>> source_1 = results.renormalize(1)
        """
        result = observe.renormalize_result(self, source)
        object.__setattr__(result, "_cuda_plan", self._cuda_plan)
        return result

    def to_xarray(self):
        """Convert detached acquisitions to labeled data, importing xarray on demand.

        Returns
        -------
        xarray.Dataset
            Recorded fields and coordinates from the result metadata.
        """
        return _analysis_function("adapters", "to_xarray")(self)

    def mode(self, name: str):
        """Read modal data for the named ``ModeMonitor``.

        Missing names raise ``KeyError``. Acquisitions unsuitable for modal
        analysis raise ``TypeError`` or ``ValueError``.

        Returns
        -------
        ModeMonitorData
            Modal amplitudes, frequencies, mode metadata and coordinates.
        """
        return _analysis_function("adapters", "mode_data")(self, name)

    def plot_field(self, *args, **kwargs):
        """Plot a recorded frame or frequency-domain field.

        Parameters
        ----------
        *args : object
            Optional positional monitor and component selectors.
        **kwargs : object
            Select ``monitor_name``, ``field_name``, ``frequency``, ``frame`` or ``val``,
            and pass Matplotlib options such as ``ax`` and ``figsize``.
            Display defaults to off.

        Returns
        -------
        tuple
            Matplotlib figure and axes.

        Examples
        --------
        >>> fig, ax = results.plot_field(monitor_name="fields", field_name="Ez", val="abs")
        """
        kwargs.setdefault("show", False)
        return _analysis_function("plotting", "plot_result_field")(
            self, *args, **kwargs
        )

    def plot(self, **kwargs):
        """Call :meth:`plot_field` with ``show=False`` by default.

        Returns
        -------
        tuple
            Matplotlib figure and axes.
        """
        # Import plotting lazily so numerical simulation does not require
        # visualization setup.
        kwargs.setdefault("show", False)
        return self.plot_field(**kwargs)

    def show(self, **kwargs):
        """Call :meth:`plot_field` with ``show=True`` by default.

        Returns
        -------
        tuple
            Matplotlib figure and axes.
        """
        kwargs.setdefault("show", True)
        return self.plot_field(**kwargs)

    @classmethod
    def from_run(
        cls,
        simulation,
        *,
        runtime_fields: CompiledGrid,
        monitor_results: Mapping[str, MonitorResults],
        store_full_materials: bool = False,
        source_launch_powers: tuple[float | None, ...] = (),
        performance: SimulationPerformance | None = None,
        completed_steps: int | None = None,
    ) -> "SimulationResults":
        """Detach canonical analysis outputs from completed runtime buffers.

        Parameters
        ----------
        simulation : Simulation
            Immutable specification that produced the run.
        runtime_fields : CompiledGrid
            Compiled lattice used for field shapes and material metadata.
        monitor_results : mapping of str to MonitorResults
            Already-decoded monitor acquisitions.
        store_full_materials : bool, default=False
            Retain the complete material grid instead of monitor-local regions only.
        source_launch_powers : tuple of float or None, optional
            Calibrated launched powers corresponding to simulation sources.
        performance : SimulationPerformance, optional
            Execution statistics measured around the compiled simulation executable.
        completed_steps : int, optional
            Number of acquired steps, including continuation history. Source DFT
            normalization uses this elapsed window rather than the future run horizon.

        Returns
        -------
        SimulationResults
            Detached, normalized, immutable analysis result.

        Raises
        ------
        TypeError
            If ``simulation`` or ``runtime_fields`` has the wrong type.
        """
        from ..api import Simulation

        if not isinstance(simulation, Simulation):
            raise TypeError("SimulationResults.from_run requires Simulation.")
        if not isinstance(runtime_fields, CompiledGrid):
            raise TypeError("SimulationResults.from_run requires CompiledGrid.")
        metadata = SimulationMetadata._snapshot(
            simulation, runtime_fields, store_full_materials, completed_steps
        )
        regions, monitors = {}, dict(monitor_results)
        for name, result in monitors.items():
            region = material_region_for_monitor(
                simulation, result.monitor, runtime_fields=runtime_fields, cache=regions
            )
            if region is not result.material_region:
                monitors[name] = replace(result, material_region=region)
        result = cls(
            metadata=metadata,
            monitors=monitors,
            sources=simulation.sources,
            source_launch_powers=source_launch_powers,
            performance=performance,
        )
        source = simulation.normalize_source if result.sources else None
        if cls is not SimulationResults:
            return result.renormalize(source)
        # Finish the new snapshot before publishing it. Replacing the result here
        # would detach the same source waveforms twice.
        monitors, source = observe._normalized_monitors(result, source)
        if monitors is not result.monitors:
            object.__setattr__(result, "monitors", MappingProxyType(monitors))
            object.__setattr__(result, "normalization_source", source)
        return result


@dataclass(frozen=True, slots=True)
class SimulationRun:
    """Separate analysis results and continuation state from :meth:`Simulation.advance`.

    Attributes
    ----------
    results : SimulationResults
        Immutable acquisitions through the end of the segment. Donating
        the state leaves these results valid.
    state : SimulationState
        Checkpoint positioned at the next timestep. See :meth:`Simulation.advance`
        for examples of branching and donation.

    Examples
    --------
    >>> first = sim.advance(num_steps=50)
    >>> second = sim.advance(state=first.state, num_steps=25)
    >>> results = second.results
    """

    results: SimulationResults
    state: SimulationState = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        _member(self, "results", SimulationResults)
        _member(self, "state", SimulationState)
