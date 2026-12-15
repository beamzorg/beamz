"""Account for the storage retained by a compiled program."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields as dataclass_fields
from types import SimpleNamespace

import numpy as np

from beamz.lattice import _FIELD_COMPONENTS
from beamz.simulation.model import UpdateCoefficients
from beamz.simulation.results.observe import MONITOR_FIELDS, _monitor_layout

_FIELD_GROUPS = {
    "yee_fields": _FIELD_COMPONENTS,
    "material_center_grids": (
        "permittivity",
        "conductivity",
        "permeability",
        "total_conductivity",
    ),
    "component_material_grids": tuple(
        prefix + axis for prefix in ("eps_", "sig_", "sigma_m_h") for axis in "xyz"
    ),
    "field_masks": (
        "tm_ez_mask",
        "tm_hx_mask",
        "tm_hy_mask",
        *(c.lower() + "_metal_mask" for c in _FIELD_COMPONENTS),
    ),
}

_REFERENCED_COEFFICIENTS = {
    name
    for name in UpdateCoefficients._fields
    if name.startswith(
        ("h_sigma_m_", "e_conductivity_", "e_permittivity_", "e_inverse_")
    )
}


def _add_memory_arrays(entries, name, value, category, residency="persistent"):
    """Flatten array tuples into stable allocation-report entries."""
    from beamz.simulation.compile.arrays.material_blocks import MaterialBlocks
    from beamz.simulation.compile.arrays.tensor_regions import TensorRegion

    if isinstance(value, (MaterialBlocks, TensorRegion)):
        _add_memory_arrays(entries, name + ".values", value.values, category, residency)
        if isinstance(value, MaterialBlocks):
            _add_memory_arrays(
                entries, name + ".headers", value.headers, category, residency
            )
        return
    if not hasattr(value, "shape") or not hasattr(value, "dtype"):
        if isinstance(value, tuple):
            for index, item in enumerate(value):
                _add_memory_arrays(
                    entries, f"{name}[{index}]", item, category, residency
                )
        return
    shape, dtype = tuple(map(int, value.shape)), np.dtype(value.dtype)
    entries.append(
        {
            "name": str(name),
            "category": str(category),
            "residency": str(residency),
            "shape": list(shape),
            "dtype": str(dtype),
            "bytes": int(np.prod(shape, dtype=np.int64) * dtype.itemsize),
        }
    )


def _memory_summary(entries):
    categories, residencies = {}, {}
    for entry in entries:
        size = int(entry["bytes"])
        category, residency = entry["category"], entry["residency"]
        categories[category] = categories.get(category, 0) + size
        residencies[residency] = residencies.get(residency, 0) + size
    total = sum(int(entry["bytes"]) for entry in entries)
    return {
        "total_bytes": total,
        "total_gib": total / 1024**3,
        "totals_by_category": categories,
        "totals_by_residency": residencies,
        "entries": entries,
    }


def _compiled_memory_entries(program):
    from beamz.simulation.compile.arrays.material_blocks import MaterialBlocks

    owned, referenced = [], []
    for name, value in program.coefficients._asdict().items():
        if name in _REFERENCED_COEFFICIENTS and not isinstance(value, MaterialBlocks):
            _add_memory_arrays(
                referenced, name, value, "compiled_referenced_inputs", "reference"
            )
        else:
            _add_memory_arrays(owned, name, value, "compiled_update_coefficients")

    def add_fields(item, prefix, category, names=None):
        if names is None:
            names = (field.name for field in dataclass_fields(item))
        for name in names:
            _add_memory_arrays(owned, f"{prefix}.{name}", getattr(item, name), category)

    dispersion = getattr(program, "dispersion", None)
    if dispersion is not None:
        category = "dispersion_coefficients"
        for items, prefix, state in (
            (dispersion.regions, "dispersion", "polarization"),
            (dispersion.interfaces, "interface", "interface_polarization"),
        ):
            for index, item in enumerate(items):
                add_fields(item, f"{prefix}[{index}]", category)
                shape = SimpleNamespace(shape=item.shape, dtype=np.complex64)
                _add_memory_arrays(
                    owned, f"{state}[{index}]", shape, "polarization_state", "runtime"
                )
        for component, *arrays in dispersion.coefficients:
            for name, value in zip(
                ("ratio", "inverse", "response"), arrays, strict=True
            ):
                _add_memory_arrays(
                    owned, f"dispersion.{component}.{name}", value, category
                )

    cpml, metallic = program.boundary.cpml, program.boundary.metallic
    for phase, terms in (("h", cpml.h_terms), ("e", cpml.e_terms)):
        for index, term in enumerate(terms):
            add_fields(term, f"cpml_{phase}[{index}]", "compiled_static_terms")
    for field in dataclass_fields(metallic):
        name = field.name.replace("_mask", "_metal_mask")
        _add_memory_arrays(
            owned, name, getattr(metallic, field.name), "compiled_static_terms"
        )
    for index, source in enumerate(program.sources):
        add_fields(source, f"sources[{index}]", "sources", ("coeff", "waveform"))
    for index, monitor in enumerate(program.monitors):
        add_fields(monitor, f"monitors[{index}]", "monitors")
    return owned, referenced


def _compiled_memory_report(program):
    owned, referenced = _compiled_memory_entries(program)
    runtime = _monitor_layout(program)
    for name in MONITOR_FIELDS:
        _add_memory_arrays(
            owned, f"monitor_state.{name}", runtime[name], "monitor_state", "runtime"
        )

    layout, config = program.sharding.layout, program.config
    report = _memory_summary(owned)
    report["referenced_inputs"] = _memory_summary(referenced)
    report["config"] = {
        "num_steps": int(config.num_steps),
        "is_3d": bool(config.is_3d),
        "loop_kind": config.loop_kind,
        "use_cpml_3d": bool(config.is_3d and program.boundary.cpml.enabled),
        "sharding": {
            "enabled": bool(layout.enabled),
            "axis": layout.axis_name,
            "num_devices": int(layout.num_devices),
            "backend": layout.backend,
            "logical_shapes": {k: list(v) for k, v in layout.logical_shapes.items()},
            "padded_shapes": {k: list(v) for k, v in layout.padded_shapes.items()},
        },
    }
    if layout.enabled:
        report["per_device_total_bytes"] = int(
            np.ceil(report["total_bytes"] / layout.num_devices)
        )
        report["per_device_total_gib"] = report["per_device_total_bytes"] / 1024**3
    return report


def simulation_memory_estimate(
    simulation,
    *,
    include_compiled: bool = True,
    num_steps: int | None = None,
    sharding=None,
) -> dict:
    """Return deterministic array storage derived from a compiled program."""
    program = simulation.compile(num_steps=num_steps, sharding=sharding)
    fields, entries = program.grid, []
    for category, names in _FIELD_GROUPS.items():
        for name in names:
            if hasattr(fields, name):
                _add_memory_arrays(
                    entries, f"fields.{name}", getattr(fields, name), category
                )
    pml_data = getattr(fields, "pml_data", None)
    if isinstance(pml_data, Mapping):
        for name, value in pml_data.items():
            _add_memory_arrays(entries, f"pml_data.{name}", value, "pml_data")

    report = _memory_summary(entries)
    report.update(
        grid_shape_zyx=[int(v) for v in fields.permittivity.shape],
        is_3d=bool(simulation.is_3d),
    )
    if include_compiled:
        compiled = _compiled_memory_report(program)
        report["compiled"] = compiled
        report["total_with_compiled_bytes"] = (
            report["total_bytes"] + compiled["total_bytes"]
        )
        report["total_with_compiled_gib"] = (
            report["total_with_compiled_bytes"] / 1024**3
        )
    return report
