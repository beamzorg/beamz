import gc
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from multiprocessing import current_process
from pathlib import Path
from types import MappingProxyType

import numpy as np

from beamz.analysis import mode_projection as _mp
from beamz.analysis.data import analysis_inputs
from beamz.analysis.modal_projection import colocation, geometry
from beamz.analysis.modal_projection.diagnostics import (
    _RECONSTRUCTION_DEFAULTS,
    _modal_projection_reconstruction_residual,
)
from beamz.devices._immutable import immutable_snapshot, readonly_array
from beamz.devices.modes.discrete import _solve_beamz_mode
from beamz.devices.ports import Port


@dataclass(frozen=True, slots=True)
class SParameterResult:
    """Store immutable broadband modal scattering parameters.

    Parameters
    ----------
    s_matrix : mapping
        ``(output_port, source_port)`` keys mapped to complex frequency vectors.
    frequencies : array-like
        Frequencies in hertz shared by every S-parameter vector.
    diagnostics : mapping
        Projection residuals, conditioning, incident thresholds, and related
        extraction metadata.

    Notes
    -----
    Arrays and mappings are copied into read-only result-owned storage.
    """

    s_matrix: Mapping[tuple[str, str], np.ndarray]
    frequencies: np.ndarray
    diagnostics: Mapping[str, object]

    def __post_init__(self) -> None:
        matrix = {key: readonly_array(value) for key, value in self.s_matrix.items()}
        object.__setattr__(self, "s_matrix", MappingProxyType(matrix))
        object.__setattr__(self, "frequencies", readonly_array(self.frequencies))
        object.__setattr__(self, "diagnostics", immutable_snapshot(self.diagnostics))

    def write_touchstone(
        self,
        path: str | Path,
        *,
        port_order: Sequence[str] | None = None,
        reference_impedance: float = 50.0,
        invalid: str = "raise",
    ) -> Path:
        """Write a complete Touchstone 1.0 Hz/RI S-matrix and return its path.

        ``port_order`` defaults to ``diagnostics['port_order']``; otherwise it
        is required. Frequencies are sorted without changing this result.
        Invalid normalization samples raise by default; ``invalid='drop'``
        removes their frequencies from every entry. Nonfinite data always fail.

        Values are conjugated from BeamZ's exp(-i*omega*t) phasors to the RF
        exp(+i*omega*t) convention (positive delay has negative phase slope).
        ``reference_impedance`` is one positive real equivalent-network
        resistance in ohms, not a measured optical impedance or renormalization.
        The filename must have the matching ``.sNp`` suffix. Validation finishes
        before the file is opened; an existing destination is overwritten.
        """
        from beamz.analysis.touchstone import _write_touchstone

        return _write_touchstone(
            self,
            path,
            port_order=port_order,
            reference_impedance=reference_impedance,
            invalid=invalid,
        )


def _port_name(port):
    if isinstance(port, str):
        return port
    if isinstance(port, Port):
        return port.name
    raise TypeError(f"Expected a port name or Port, got {type(port).__name__}.")


def _normalize_ports(ports):
    values = ports.values() if isinstance(ports, Mapping) else ports
    by_name = {}
    for port in values:
        if not isinstance(port, Port):
            raise TypeError(
                f"ports must contain canonical Port objects; got {type(port).__name__}."
            )
        if port.name in by_name:
            raise ValueError("Port names must be unique.")
        by_name[port.name] = port
    if not by_name:
        raise ValueError("ports must contain at least one Port.")
    return by_name


def _normalize_output_port_names(output_ports, port_map):
    names = (
        list(port_map) if output_ports is None else list(map(_port_name, output_ports))
    )
    missing = [name for name in names if name not in port_map]
    if missing:
        raise ValueError(f"output_ports contains unknown ports: {missing}")
    return names


def _wave_selectors(port: Port, *, is_3d: bool) -> tuple[str, str]:
    """Return incident and scattered modal branches for one canonical port."""
    reverse = is_3d and port.axis in {"x", "y"}
    return (
        ("plus", "minus") if (port.direction == "+") != reverse else ("minus", "plus")
    )


def _resample_complex_matrix(freq_src, values_src, freq_dst):
    """Resample a DFT component matrix to requested frequencies.

    Canonical input/output shape is `(nfreq, npoints)`. Any trailing spatial
    dimensions are flattened into `npoints` so monitor consumers never need
    to reason about monitor geometry rank.
    """
    freq_src = np.atleast_1d(np.asarray(freq_src, dtype=float))
    src = np.asarray(values_src)
    if not src.ndim or (src.ndim == 1 and freq_src.size == 1):
        src = src.reshape(1, -1)
    elif len(src) == freq_src.size:
        src = src[:, None] if src.ndim == 1 else src.reshape(len(src), -1)
    elif src.ndim == 1:
        raise ValueError(
            "Cannot infer DFT frequency axis for 1D component array: "
            f"len(values)={src.size}, nfreq={freq_src.size}"
        )
    else:
        raise ValueError(
            "DFT component matrix must use frequency on axis 0: "
            f"got shape={src.shape}, nfreq={freq_src.size}"
        )

    if src.shape[0] == len(freq_dst) and np.allclose(
        freq_src, freq_dst, rtol=1e-9, atol=0.0
    ):
        return np.asarray(src, dtype=np.complex128)

    # Wavelength sweeps commonly record bins in descending frequency order.
    # Gather exact subsets without interpolating or copying the entire field.
    order = np.argsort(freq_src, kind="stable")
    ordered_freqs = freq_src[order]
    if ordered_freqs.size:
        exact = ordered_freqs.searchsorted(freq_dst, side="right") - 1
        if np.array_equal(ordered_freqs[exact], freq_dst):
            return np.asarray(src[order[exact]], dtype=np.complex128)
    ordered_values = np.asarray(src[order], dtype=np.complex128)
    return colocation._interpolate_columns(
        ordered_values, ordered_freqs, freq_dst, fill=0.0
    )


def _sample_monitor_component_dft(data, monitor, component, frequencies):
    freq_src = np.asarray(data.frequencies, dtype=float)
    if not freq_src.size:
        raise ValueError(f"Monitor '{monitor.name}' has no configured DFT frequencies.")
    freq_dst = np.atleast_1d(np.asarray(frequencies, dtype=float))
    sampled = _resample_complex_matrix(freq_src, data.field(component), freq_dst)
    if str(component).startswith("H"):
        phase = geometry._monitor_projection_phase(component, freq_dst, data.dt)
        sampled = sampled * phase[:, None]
    return freq_dst, sampled


def _projection_group(data, ports, frequency, cache, *, local_basis=False):
    """Resolve one ordered port basis on its monitor's physical sample plane."""
    monitor = data.monitor_geometry
    # Sweep bins are used once. Share the eigensolve across the mode indices
    # without serializing every result into two process-wide caches.
    build = _mp._build_port_projection
    if local_basis:
        build = partial(build, solver=partial(_solve_beamz_mode, basis_cache={}))
    return [build(data, port, monitor, frequency, cache) for port in ports]


def _projection_frame(projection, frequency, sample):
    """Apply the spatial correction after time alignment, in basis row order."""
    return {
        name: geometry._apply_modal_projection_spatial_phase(
            name, sample(name), frequency, projection
        )
        for name in geometry._projection_components(projection)
    }


_WAVE_DEFAULTS = {
    "a_plus": 0j,
    "a_minus": 0j,
    "condition_number": 0.0,
    "mode_neff": np.nan,
    "projected_signed_power": np.nan,
    **{"projection_" + key: value for key, value in _RECONSTRUCTION_DEFAULTS.items()},
}


def _projection_samples(data, projection, frequencies, cache):
    """Colocate the entire sweep once on the monitor's fixed spatial support."""
    names = geometry._projection_components(projection)
    monitor = data.monitor_geometry
    samples = {
        name: _sample_monitor_component_dft(data, monitor, name, frequencies)[1]
        for name in names
        if name not in cache
    }
    if samples and data.is_3d:
        samples = colocation._colocate_field_components_to_projection_3d(
            data, monitor, samples, projection
        )
    cache.update(samples)
    return {name: cache[name] for name in names}


def _project_waves(raw, projections, is_3d):
    first = projections[0]
    if not is_3d:
        vector = np.concatenate(tuple(raw.values()))
        weights = np.asarray(first.get("projection_weights", 1.0), dtype=float)
        coeff = first["pinv"] @ (weights * vector)
        return [coeff], {
            "projection_residual": _modal_projection_reconstruction_residual(
                vector, first, coeff
            ),
            "condition_number": float(first.get("condition_number", np.nan)),
        }
    pairs, _, condition, diagnostics = _mp._project_modal_coefficients_3d_group(
        raw, projections
    )
    conditions = [
        condition,
        *(float(proj.get("condition_number", np.nan)) for proj in projections),
    ]
    return pairs, {
        "condition_number": max(filter(np.isfinite, conditions), default=np.nan),
        "projected_signed_power": diagnostics.get("projected_signed_power", np.nan),
        **{"projection_" + key: diagnostics[key] for key in _RECONSTRUCTION_DEFAULTS},
    }


def _fit_frequency(projections, frequency, samples, idx, is_3d):
    """Return small numeric results only, releasing the basis for this bin."""
    raw = _projection_frame(projections[0], frequency, lambda name: samples[name][idx])
    pairs, diagnostics = _project_waves(raw, projections, is_3d)
    return [
        (
            coeff[:2],
            proj.get("normal_power_response"),
            float(proj.get("mode_neff", np.nan)),
        )
        for proj, coeff in zip(projections, pairs, strict=True)
    ], diagnostics


def _fit_band(data, group, freqs, samples, section=slice(None)):
    """Solve every requested eigenproblem, keeping coupled modes together."""
    fits = []
    for i in range(*section.indices(len(freqs))):
        freq = freqs[i]
        fits.append(
            _fit_frequency(
                _projection_group(data, group, float(freq), {}, local_basis=True),
                freq,
                samples,
                i,
                True,
            )
        )
        # ARPACK callbacks can form cycles that retain entire sparse LU
        # factors. Reclaim them between bins in the dedicated workers.
        gc.collect(1)
    return fits


def _projection_workers(data, count, points, modes):
    """Bound worker copies of the local material support and sparse factors."""
    requested = os.environ.get("BEAMZ_MODE_WORKERS")
    # Amortize interpreter startup over at least two bins per worker. The
    # eigenproblem size depends on both aperture and number of guided modes.
    if requested is None:
        work = count * points * modes
        if count < 8 or work < 64 * 1024:
            return 1
        limit = min(8, (count - 1) // 2, work // (16 * 1024))
    else:
        if not requested.isdecimal() or int(requested) < 1:
            raise ValueError("BEAMZ_MODE_WORKERS must be a positive integer")
        limit = int(requested)
    if limit == 1 or count <= 2 or current_process().daemon:
        return 1
    region = data.materials
    if not data.is_3d or region is None or region.dispersion_folding is not None:
        return 1
    if region.permittivity.shape == region.full_shape or points > 16 * 1024:
        return 1
    arrays = [region.permittivity, region.permeability]
    for tensors in (
        region.yee_materials,
        region.yee_tensors,
        region.material_tensors,
        region.magnetic_tensors,
    ):
        arrays.extend(tensors.values())
    if sum(a.nbytes for a in arrays) > 16 * 1024**2:
        return 1

    from joblib import cpu_count
    from joblib.parallel import get_active_backend

    if getattr(get_active_backend()[0], "nesting_level", 0):
        return 1
    return min(limit, cpu_count(only_physical_cores=True), count - 1)


def _parallel_fits(data, group, freqs, samples, workers):
    from ._projection_pool import project_blocks

    # Send the local material support and the current frequency block. A
    # detached result can also contain full-domain materials and a long clock.
    coordinates = replace(
        data.coordinates,
        fields=replace(data.coordinates.fields, materials=None),
        time=data.coordinates.time[:1],
    )
    local = replace(data, coordinates=coordinates, fields={})
    blocks = project_blocks(_fit_band, local, group, freqs, samples, workers)
    for results in blocks:
        yield from results


def _group_fits(data, group, freqs, single_freq, spectra, cache):
    # The first basis fixes the measurement plane for the entire sweep.
    per_bin = single_freq is None and data.is_3d
    projections = _projection_group(
        data,
        group,
        float(freqs[0]) if single_freq is None else single_freq,
        {} if per_bin else cache,
    )
    samples = _projection_samples(data, projections[0], freqs, spectra)
    yield _fit_frequency(projections, freqs[0], samples, 0, data.is_3d)
    workers = (
        _projection_workers(
            data, len(freqs), next(iter(samples.values())).shape[1], len(group)
        )
        if per_bin
        else 1
    )
    if workers > 1:
        yield from _parallel_fits(data, group, freqs, samples, workers)
        return
    for idx, frequency in enumerate(freqs[1:], 1):
        if single_freq is None:
            projections = _projection_group(
                data,
                group,
                float(frequency),
                {} if per_bin else cache,
                local_basis=per_bin and len(freqs) > 32,
            )
        yield _fit_frequency(projections, frequency, samples, idx, data.is_3d)


def _extract_port_waves_dft(
    sim,
    ports,
    frequencies,
    min_incident_db=-40.0,
    return_power=True,
    mode_strategy="per_frequency",
):
    """Extract modal waves after lowering acquisitions to :class:`AnalysisData`."""
    del min_incident_db  # Used by s_parameters validity masking.
    inputs = analysis_inputs(sim)
    context = next(iter(inputs.values()))
    if (not context.is_3d) and context.plane_2d != "xy":
        raise NotImplementedError(
            "Modal DFT extraction currently supports 2D simulations in the xy plane."
        )

    port_map = _normalize_ports(ports)
    freqs = np.atleast_1d(np.asarray(frequencies, dtype=float))
    if freqs.size == 0:
        raise ValueError("frequencies must contain at least one value.")
    if np.any(freqs <= 0):
        raise ValueError("frequencies must be strictly positive.")
    strategy = str(mode_strategy).lower()
    if strategy not in {"per_frequency", "single", "single_frequency", "center"}:
        raise ValueError(
            f"Unsupported mode_strategy '{mode_strategy}'. "
            "Use 'per_frequency' or 'single'."
        )
    per_frequency = strategy == "per_frequency"
    single_freq = None if per_frequency else float(np.median(freqs))

    # Each coupled basis is solved once. Scatter its modal pairs directly to
    # their destination arrays so group size does not multiply the DFT cache.
    groups, waves = {}, {}
    for spec in port_map.values():
        data = inputs.get(spec.monitor_name)
        if data is None or data.monitor_geometry is None:
            raise ValueError(
                f"Missing monitor '{spec.monitor_name}' for port '{spec.name}'."
            )
        if not data.frequencies.size:
            raise ValueError(f"Monitor '{spec.monitor_name}' must define frequencies.")
        key = (
            (spec.monitor_name, spec.axis, spec.polarization)
            if context.is_3d
            else spec.name
        )
        groups.setdefault(key, []).append(spec)
        waves[spec.name] = {
            name: np.full(freqs.size, default)
            for name, default in _WAVE_DEFAULTS.items()
        }
        if context.is_3d:
            for side in ("plus", "minus"):
                waves[spec.name]["response_" + side] = np.full(freqs.size, np.nan)

    dft_cache, projection_cache = {}, {}
    for group in groups.values():
        group.sort(key=lambda port: (port.mode_index, port.name))
        data = inputs[group[0].monitor_name]
        spectra = dft_cache.setdefault(group[0].monitor_name, {})
        fits = _group_fits(data, group, freqs, single_freq, spectra, projection_cache)
        for idx, (modes, diagnostics) in enumerate(fits):
            for spec, (coeff, response, neff) in zip(group, modes, strict=True):
                values = waves[spec.name]
                values["a_plus"][idx], values["a_minus"][idx] = coeff
                if response is not None:
                    values["response_plus"][idx], values["response_minus"][idx] = (
                        response
                    )
                values["mode_neff"][idx] = neff
                for name, value in diagnostics.items():
                    values[name][idx] = value
    if return_power:
        for values in waves.values():
            for side in ("plus", "minus"):
                values[f"P_{side}"] = np.abs(values[f"a_{side}"]) ** 2
    return waves


def s_parameters(
    results_or_sim,
    source_port,
    ports,
    output_ports=None,
    frequencies=None,
    min_incident_db=-40.0,
    mode_strategy="per_frequency",
):
    """Extract broadband modal S-parameters from DFT monitor accumulators.

    Parameters
    ----------
    results_or_sim : SimulationResults or mapping of AnalysisData
        Detached canonical analysis inputs containing named mode monitors.
    source_port : str or Port
        Excited input port.
    ports : mapping or sequence
        Port definitions describing monitor names and modal wave conventions.
    output_ports : sequence, optional
        Output ports to extract. All ports are used when omitted.
    frequencies : array-like, optional
        Requested frequencies in hertz. The source-port monitor grid is used
        by default.
    min_incident_db : float, default=-40
        Incident-amplitude floor relative to its peak, in decibels. Samples below
        the threshold are excluded from stable ratios.
    mode_strategy : {"per_frequency", "tracked"}, default="per_frequency"
        Solve modes independently at each frequency or track branch identity
        across the frequency grid.

    Returns
    -------
    SParameterResult
        Read-only complex scattering vectors and extraction diagnostics.

    Raises
    ------
    ValueError
        If a port, monitor, frequency grid, or mode strategy is invalid.

    Notes
    -----
    ``S[(out, src)]`` is the scattered modal amplitude at ``out`` divided by
    the incident modal amplitude at ``src`` under each port's wave convention.

    Examples
    --------
    >>> result = beamz.analysis.s_parameters(
    ...     simulation_results,
    ...     source_port="in",
    ...     ports=[input_port, output_port],
    ... )
    """
    inputs = analysis_inputs(results_or_sim)
    context = next(iter(inputs.values()))
    port_map = _normalize_ports(ports)
    source_port = _port_name(source_port)
    if source_port not in port_map:
        raise ValueError(f"source_port '{source_port}' not found in ports.")

    if frequencies is None:
        src_spec = port_map[source_port]
        src_data = inputs.get(src_spec.monitor_name)
        if src_data is None:
            raise ValueError(f"Missing source monitor '{src_spec.monitor_name}'.")
        frequencies = src_data.frequencies
    frequencies = np.atleast_1d(np.asarray(frequencies, dtype=float))

    waves = _extract_port_waves_dft(
        inputs,
        port_map.values(),
        frequencies,
        min_incident_db=min_incident_db,
        mode_strategy=mode_strategy,
    )
    output_ports = _normalize_output_port_names(output_ports, port_map)
    flux_checks = _modal_dft_flux_diagnostics(inputs, port_map, waves, frequencies)

    incident, _ = _wave_selectors(port_map[source_port], is_3d=context.is_3d)
    a_in = np.asarray(waves[source_port]["a_" + incident], dtype=np.complex128)
    magnitude = np.abs(a_in)
    peak = float(magnitude.max(initial=0.0))
    floor = max(1e-18, peak * 10.0 ** (float(min_incident_db) / 20.0))
    valid_mask = magnitude >= floor
    divide = valid_mask & (magnitude > 1e-18)

    p_in = magnitude**2
    p_guided_out = np.zeros_like(p_in, dtype=float)
    scattered_waves, s_matrix = {}, {}
    for name in output_ports:
        _, side = _wave_selectors(port_map[name], is_3d=context.is_3d)
        wave = np.asarray(waves[name]["a_" + side], dtype=np.complex128)
        scattered_waves[name] = wave
        p_guided_out += flux_checks[name]["P_" + side]
        s_matrix[name, source_port] = np.divide(
            wave, a_in, out=np.zeros_like(wave), where=divide
        )
    power_sum = np.where(valid_mask, p_guided_out / np.maximum(p_in, 1e-18), np.nan)
    diagnostics = {
        "frequencies": frequencies,
        "source_port": source_port,
        "output_ports": output_ports,
        "mode_strategy": str(mode_strategy).lower(),
        "waves": waves,
        "P_in": p_in,
        "P_guided_out": p_guided_out,
        "power_sum": power_sum,
        "loss_est": 1.0 - power_sum,
        "valid_mask": valid_mask,
        "condition_numbers": {
            name: {
                "monitor": np.asarray(data.get("condition_number", []), dtype=float),
            }
            for name, data in waves.items()
        },
        "monitor_flux_checks": flux_checks,
        "scattered_waves": scattered_waves,
    }
    return SParameterResult(s_matrix, frequencies, diagnostics)


def _resample_real_vector(freq_src, values_src, freq_dst):
    freq_src = np.atleast_1d(np.asarray(freq_src, dtype=float))
    values = np.atleast_1d(np.asarray(values_src, dtype=float))
    freq_dst = np.atleast_1d(np.asarray(freq_dst, dtype=float))
    if freq_src.size == 0 or values.size == 0:
        return np.full(freq_dst.shape, np.nan, dtype=float)
    n = min(freq_src.size, values.size)
    freq_src = freq_src[:n]
    values = values[:n]
    if n == freq_dst.size and np.allclose(freq_src, freq_dst, rtol=1e-9, atol=0.0):
        return values.astype(float, copy=True)
    return np.interp(freq_dst, freq_src, values, left=np.nan, right=np.nan)


def _modal_dft_flux_diagnostics(inputs, port_map, waves, frequencies):
    """Compare raw DFT flux monitors with selector-aware modal overlap power."""

    freqs = np.atleast_1d(np.asarray(frequencies, dtype=float))
    diagnostics = {}
    for name, spec in port_map.items():
        wave = waves.get(name, {})

        powers = {}
        for side in ("plus", "minus"):
            power = wave.get("P_" + side)
            if power is None:
                power = (
                    np.abs(np.asarray(wave.get("a_" + side, ()), dtype=complex)) ** 2
                )
            powers[side] = np.asarray(power, dtype=float)
        p_plus, p_minus = powers["plus"], powers["minus"]
        modal_sum, modal_net = p_plus + p_minus, p_plus - p_minus
        data = inputs.get(spec.monitor_name)
        incident, scattered = _wave_selectors(spec, is_3d=bool(data and data.is_3d))
        selected_modal_net = powers[scattered] - powers[incident]
        monitor_flux = (
            _resample_real_vector(data.frequencies, data.fields["flux"], freqs)
            if data is not None and "flux" in data.fields
            else np.full(freqs.shape, np.nan)
        )
        diagnostics[name] = {
            "monitor": spec.monitor_name,
            "monitor_flux": monitor_flux,
            "incident_wave": incident,
            "scattered_wave": scattered,
            "P_plus": p_plus,
            "P_minus": p_minus,
            "P_modal_sum": modal_sum,
            "P_modal_net": modal_net,
            "P_selected": powers[scattered],
            "P_rejected": powers[incident],
            "P_selected_modal_net": selected_modal_net,
            "flux_minus_modal_net": monitor_flux - modal_net,
            "flux_minus_selected_modal_net": monitor_flux - selected_modal_net,
            "abs_flux_minus_modal_sum": np.abs(monitor_flux) - modal_sum,
        }
    return diagnostics
