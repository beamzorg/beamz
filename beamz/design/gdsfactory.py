"""Transparent GDSFactory-to-BeamZ simulation preparation.

This module is deliberately part of :mod:`beamz.design`: it converts a
GDSFactory component into ordinary BeamZ geometry and devices without adding a
solver-integration dependency.  The returned setup exposes the native
:class:`~beamz.design.core.Design`, :class:`~beamz.devices.ports.Port`, and
:class:`~beamz.simulation.api.Simulation` values so applications can inspect or
modify every numerical choice before execution.

Install the optional layout dependency with ``pip install 'beamz[gds]'``.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from beamz.analysis import SParameterResult, s_parameters
from beamz.const import LIGHT_SPEED, µm
from beamz.design.gds import ImportedComponent, _render_import, import_component
from beamz.design.grid_spec import GridSpec
from beamz.design.materials import Material
from beamz.devices.boundaries import PML
from beamz.devices.modes import ModeSpec
from beamz.devices.ports import Port
from beamz.simulation import AutoTermination, Simulation, SimulationResults

Layer = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Settings:
    """Numerical policy for a GDSFactory component simulation.

    All lengths are in metres and wavelengths are vacuum wavelengths in metres.
    The policy intentionally exposes domain padding, PML, grid, and run duration;
    :func:`prepare` does not silently select these values from a PDK.
    """

    layer: Layer = (1, 0)
    wavelengths: tuple[float, float] = (1.50 * µm, 1.60 * µm)
    wavelength_points: int = 21
    n_core: float = 3.47
    n_clad: float = 1.44
    core_thickness: float = 0.22 * µm
    clad_below: float = 1.0 * µm
    clad_above: float = 1.0 * µm
    xy_padding: float = 3.0 * µm
    z_padding: float = 1.0 * µm
    pml_thickness: float = 1.0 * µm
    port_overlap: float = 0.0
    run_time: float = 2.0e-12
    grid_spec: GridSpec | None = None
    mode_spec: ModeSpec = field(
        default_factory=lambda: ModeSpec(num_modes=1, mode_index=0, polarization="te")
    )

    def __post_init__(self) -> None:
        layer = tuple(map(int, self.layer))
        if len(layer) != 2:
            raise ValueError("layer must be a (layer, datatype) pair.")
        wavelengths = tuple(map(float, self.wavelengths))
        if len(wavelengths) != 2:
            raise ValueError("wavelengths must contain exactly (start, stop).")
        if not all(np.isfinite(value) and value > 0.0 for value in wavelengths):
            raise ValueError("wavelengths must be finite and positive.")
        if wavelengths[0] >= wavelengths[1]:
            raise ValueError("wavelengths must be strictly increasing.")
        if int(self.wavelength_points) < 1:
            raise ValueError("wavelength_points must be at least one.")
        for name in (
            "n_core",
            "n_clad",
            "core_thickness",
            "clad_below",
            "clad_above",
            "pml_thickness",
            "run_time",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        for name in ("xy_padding", "z_padding", "port_overlap"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if self.grid_spec is not None and not isinstance(self.grid_spec, GridSpec):
            raise TypeError("grid_spec must be a GridSpec or None.")
        if not isinstance(self.mode_spec, ModeSpec):
            raise TypeError("mode_spec must be a ModeSpec.")
        object.__setattr__(self, "layer", layer)
        object.__setattr__(self, "wavelengths", wavelengths)
        object.__setattr__(self, "wavelength_points", int(self.wavelength_points))

    @property
    def frequencies(self) -> np.ndarray:
        """Return ascending frequency samples shared by mode monitors."""
        wl = np.linspace(*self.wavelengths, self.wavelength_points, dtype=float)
        return np.sort(LIGHT_SPEED / wl)

    @property
    def center_frequency(self) -> float:
        """Return the arithmetic center frequency in hertz."""
        return float(np.mean(self.frequencies))

    @property
    def frequency_width(self) -> float:
        """Return a Gaussian bandwidth that covers the requested samples."""
        freqs = self.frequencies
        return max(float(freqs[-1] - freqs[0]), 0.05 * float(np.mean(freqs)))

    def resolved_grid_spec(self) -> GridSpec:
        """Return the requested grid or a wavelength-aware default policy."""
        return self.grid_spec or GridSpec.auto(
            wavelength=float(np.mean(self.wavelengths)), min_steps_per_wvl=12.0
        )

    def updated_copy(self, **changes: Any) -> Settings:
        """Return a new validated settings value with selected fields replaced."""
        return replace(self, **changes)


@dataclass(frozen=True, slots=True)
class PortMetadata:
    """Trace one native BeamZ port back to a GDSFactory port datum.

    ``outward_direction`` is the direction from the component to the external
    circuit; ``port.direction`` is the opposite, inward direction used to launch
    a BeamZ mode.  Sources and monitors share ``datum_center`` in the first
    release, while the appended waveguide segment keeps that plane clear of PML.
    """

    name: str
    datum_center: tuple[float, float, float]
    outward_direction: str
    inward_direction: str
    axis: str
    size: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class PreparedComponent:
    """An inspectable GDSFactory component translated to native BeamZ values.

    The object owns no runtime state.  :meth:`simulation_for` returns a new
    immutable :class:`~beamz.Simulation` for a selected source port and leaves
    this setup unchanged.
    """

    imported: ImportedComponent
    settings: Settings
    component: Any = field(repr=False, compare=False)
    layer_stack: Any | None = field(default=None, repr=False, compare=False)
    material_map: Mapping[str, Material | float] | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def design(self):
        """Return the native BeamZ geometry used by every derived simulation."""
        return self.imported.design

    @property
    def ports(self) -> tuple[Port, ...]:
        """Return native modal ports at the named GDSFactory port datums."""
        return self.imported.ports

    @property
    def port_metadata(self) -> tuple[PortMetadata, ...]:
        """Return the documented source/monitor and port-direction convention."""
        return tuple(
            PortMetadata(
                p.name,
                p.center,
                ("-" if p.direction == "+" else "+") + p.axis,
                p.signed_direction,
                p.axis,
                p.size,
            )
            for p in self.ports
        )

    @property
    def component_name(self) -> str:
        """Return the resolved GDSFactory component name."""
        return self.imported.component_name

    def port(self, name: str) -> Port:
        """Return a native port by its stable GDSFactory name."""
        return self.imported.port(name)

    def simulation_template(self) -> Simulation:
        """Build a source-free native BeamZ simulation with all modal monitors."""
        settings = self.settings
        freqs = settings.frequencies
        return Simulation(
            design=self.design,
            monitors=tuple(port.to_monitor(freqs) for port in self.ports),
            boundaries=(PML(thickness=settings.pml_thickness, formulation="cpml"),),
            grid_spec=settings.resolved_grid_spec(),
            run_time=settings.run_time,
            normalize_source=0,
        )

    def simulation_for(self, source_port: str) -> Simulation:
        """Return a native BeamZ simulation excited through ``source_port``.

        The source and every modal monitor are ordinary BeamZ device objects.
        Call ``updated_copy`` on the returned simulation to alter any numerical
        control before execution.
        """
        port = self.port(source_port)
        source = port.to_source(
            self.settings.center_frequency, self.settings.frequency_width
        )
        return self.simulation_template().updated_copy(sources=(source,))

    def estimate_resources(self, source_port: str | None = None) -> dict[str, Any]:
        """Return a pre-run cell and memory estimate.

        The lightweight estimate is available before native raster/compile support
        is loaded.  ``compiled_estimate`` is included when the optional native
        raster extension is available and offers BeamZ's more detailed allocation
        report.
        """
        port = self.ports[0].name if source_port is None else source_port
        simulation = self.simulation_for(port)
        shape = tuple(int(value) for value in simulation.grid.shape)
        cells = int(np.prod(shape))
        memory = cells * 12 * np.dtype(np.float32).itemsize
        # Six E/H fields plus common material and boundary work arrays.  This is a
        # deliberately conservative planning figure, not a backend allocation claim.
        estimate: dict[str, Any] = {
            "grid_shape": shape,
            "grid_cells": cells,
            "estimated_memory_bytes": memory,
            "estimated_memory_gb": memory / 1e9,
            "n_simulations": len(self.ports),
            "compiled_estimate": None,
        }
        # A source checkout without the maturin extension can still display a
        # useful setup preview; built wheels provide the detailed estimate.
        with suppress(ImportError):
            estimate["compiled_estimate"] = simulation.memory_estimate()
        return estimate

    def preview(self, source_port: str | None = None, **kwargs: Any):
        """Plot geometry, PML, source, and modal-monitor placement before a run."""
        port = self.ports[0].name if source_port is None else source_port
        return self.simulation_for(port).plot(**kwargs)

    def run_sparameters(
        self,
        excitations: str | Sequence[str] = "all",
        *,
        termination: AutoTermination | None = None,
        progress: bool = False,
        sharding: Any = None,
        min_incident_db: float = -40.0,
        mode_strategy: str = "per_frequency",
    ) -> ComponentSimulationResults:
        """Run one local BeamZ simulation per requested input port.

        This is a convenience over :meth:`simulation_for`, not a distinct solver
        API: every run uses ordinary BeamZ sources, monitors, and detached
        ``SimulationResults``.  ``excitations='all'`` returns the full named
        S-matrix; a sequence, or one port name, computes selected columns.
        """
        import beamz

        order = tuple(p.name for p in self.ports)
        if isinstance(excitations, str):
            source_names = order if excitations == "all" else (excitations,)
        else:
            source_names = tuple(map(str, excitations))
        if not source_names:
            raise ValueError("excitations must select at least one source port.")
        if len(set(source_names)) != len(source_names):
            raise ValueError("excitations must not contain duplicate port names.")
        unknown = sorted(set(source_names).difference(order))
        if unknown:
            raise ValueError(f"excitations contains unknown port(s): {unknown}.")

        native_results, extracted, combined = {}, {}, {}
        frequencies = self.settings.frequencies
        for source_name in source_names:
            native_results[source_name] = self.simulation_for(source_name).run(
                termination=termination,
                progress=progress,
                sharding=sharding,
            )
            column = extracted[source_name] = s_parameters(
                native_results[source_name],
                source_port=source_name,
                ports=self.ports,
                frequencies=frequencies,
                min_incident_db=min_incident_db,
                mode_strategy=mode_strategy,
            )
            combined.update(column.s_matrix)

        s_matrix = SParameterResult(
            s_matrix=combined,
            frequencies=frequencies,
            diagnostics={
                "source_columns": {k: v.diagnostics for k, v in extracted.items()},
                "port_order": order,
                "normalization": "modal incident amplitude at source port datum",
                "mode_strategy": str(mode_strategy).lower(),
            },
        )
        return ComponentSimulationResults(
            setup=self,
            sparameters=s_matrix,
            native_results=native_results,
            source_columns=extracted,
            provenance={
                "beamz_version": beamz.__version__,
                "component_name": self.component_name,
                "source_ports": source_names,
                "port_order": order,
                "frequencies_hz": tuple(map(float, frequencies)),
                "wavelengths_m": self.settings.wavelengths,
                "layer": self.settings.layer,
                "source_origin_m": self.imported.source_origin,
                "import_levels": tuple(map(dict, self.imported.report)),
                "pml_thickness_m": self.settings.pml_thickness,
                "run_time_s": self.settings.run_time,
                "normalization": "S[out, in] = outgoing/outgoing modal amplitude at port datums",
            },
        )


@dataclass(frozen=True, slots=True)
class ComponentSimulationResults:
    """Detached GDSFactory-component results with native BeamZ provenance.

    The result owns named S-parameters plus the native BeamZ results for each
    excitation.  It never retains mutable simulation state.
    """

    setup: PreparedComponent
    sparameters: SParameterResult
    native_results: Mapping[str, SimulationResults]
    source_columns: Mapping[str, SParameterResult]
    provenance: Mapping[str, object]

    def __post_init__(self) -> None:
        if not isinstance(self.setup, PreparedComponent):
            raise TypeError("setup must be a PreparedComponent.")
        if not isinstance(self.sparameters, SParameterResult):
            raise TypeError("sparameters must be an SParameterResult.")
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))
        for name in ("native_results", "source_columns"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def plot_sparameters(self, *, ax: Any = None, db: bool = True):
        """Plot the named S-matrix columns against vacuum wavelength."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        wavelength_um = LIGHT_SPEED / self.sparameters.frequencies / µm
        for (output, source), values in self.sparameters.s_matrix.items():
            magnitude = np.abs(np.asarray(values))
            data = 20.0 * np.log10(np.maximum(magnitude, 1e-15)) if db else magnitude
            ax.plot(wavelength_um, data, label=f"S{output},{source}")
        ax.set_xlabel("Wavelength (um)")
        ax.set_ylabel("Magnitude (dB)" if db else "Magnitude")
        ax.legend()
        return ax.figure, ax

    def plot_field(self, excitation: str, *args: Any, **kwargs: Any):
        """Plot a field from one result-owned native BeamZ execution."""
        return self.native_results[str(excitation)].plot_field(*args, **kwargs)

    def check_reciprocity(self) -> Mapping[str, object]:
        """Return pairwise reciprocal-column residuals for available S entries."""
        residuals: dict[tuple[str, str], float] = {}
        matrix = self.sparameters.s_matrix
        for (output, source), values in matrix.items():
            reverse = matrix.get((source, output))
            if reverse is not None and source <= output:
                residuals[(output, source)] = float(
                    np.max(np.abs(np.asarray(values) - np.asarray(reverse)))
                )
        return MappingProxyType(
            {
                "pairwise_max_abs_error": MappingProxyType(residuals),
                "max_abs_error": max(residuals.values(), default=float("nan")),
                "complete": len(residuals) > 0,
            }
        )

    def check_passivity(self) -> Mapping[str, np.ndarray]:
        """Return guided-output power sums for each available source column."""
        frequencies = self.sparameters.frequencies
        values: dict[str, np.ndarray] = {}
        for source in self.source_columns:
            total = np.zeros(frequencies.shape, dtype=float)
            for port in self.setup.ports:
                coefficient = self.sparameters.s_matrix.get((port.name, source))
                if coefficient is not None:
                    total += np.abs(np.asarray(coefficient)) ** 2
            total.setflags(write=False)
            values[source] = total
        return MappingProxyType(values)


def prepare(
    component: Any = "mmi1x2",
    *,
    layer_stack: Any | None = None,
    settings: Settings | None = None,
    material_map: Mapping[str, Material | float] | None = None,
    component_settings: Mapping[str, Any] | None = None,
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    fill_levels: Sequence[str] = (),
    port_levels: Mapping[str, str] | None = None,
) -> PreparedComponent:
    """Prepare a GDSFactory component for explicit, local BeamZ simulation.

    The function converts component geometry, adds port extensions to the domain
    boundary, and returns native BeamZ geometry and ports.  It does not compile or
    execute a simulation.  Pass an explicit ``layer_stack`` and ``material_map``
    for PDK-aware vertical geometry; otherwise the settings' simple core/cladding
    model is used. bounds, fill_levels and port_levels are forwarded to the
    canonical importer. Both raw and imported components receive padding and
    port extensions here. Imported masks and process values are cached: changing
    numerical settings derives a new Design without modifying the physical import
    or reading the layout again. Explicit bounds require zero padding.
    """
    resolved = Settings() if settings is None else settings
    if not isinstance(resolved, Settings):
        raise TypeError("settings must be beamz.design.gdsfactory.Settings or None.")
    if bounds is not None and (resolved.xy_padding or resolved.z_padding):
        raise ValueError(
            "Choose bounds or padding, not both; use zero padding with explicit bounds."
        )
    if isinstance(component, ImportedComponent):
        if (
            layer_stack is not None
            or material_map is not None
            or component_settings is not None
            or fill_levels
            or port_levels
        ):
            raise ValueError(
                "ImportedComponent already resolves geometry; do not pass import options to prepare."
            )
        imported = component
    else:
        # Simple core/cladding extrusion can include the port extensions on
        # first import. Process stacks also check port bounds before padding.
        simple = layer_stack is None
        imported = import_component(
            component,
            layer=resolved.layer,
            n_core=resolved.n_core,
            n_clad=resolved.n_clad,
            core_thickness=resolved.core_thickness,
            clad_below=resolved.clad_below,
            clad_above=resolved.clad_above,
            settings=component_settings,
            layer_stack=layer_stack,
            material_map=material_map,
            bounds=bounds,
            fill_levels=fill_levels,
            port_levels=port_levels,
            extend_ports=simple,
            xy_padding=resolved.xy_padding if simple else 0.0,
            z_padding=resolved.z_padding if simple else 0.0,
            port_overlap=resolved.port_overlap if simple else 0.0,
        )
    if isinstance(component, ImportedComponent) or layer_stack is not None:
        source = imported._source
        if source is None or imported.design is not source.design:
            raise ValueError(
                "Imported geometry was edited or has no cached source; use a native Simulation."
            )
        imported = _render_import(
            source.render,
            xy_padding=resolved.xy_padding,
            z_padding=resolved.z_padding,
            overlap=resolved.port_overlap,
            bounds=source.bounds if bounds is None else bounds,
        )
    if not imported.ports:
        raise ValueError("GDSFactory component has no optical ports to simulate.")
    ports = tuple(p.updated_copy(mode_spec=resolved.mode_spec) for p in imported.ports)
    return PreparedComponent(
        replace(imported, ports=ports), resolved, component, layer_stack, material_map
    )


prepare_component = prepare


__all__ = [
    "ComponentSimulationResults",
    "PortMetadata",
    "PreparedComponent",
    "Settings",
    "prepare",
    "prepare_component",
]
