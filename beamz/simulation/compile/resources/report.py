"""Account for the storage retained by a compiled program."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields as dataclass_fields

import jax
import numpy as np

from beamz.lattice import _FIELD_COMPONENTS

from ...model import UpdateCoefficients
from ...results.observe import MONITOR_FIELDS, _monitor_layout
from ..arrays.material_blocks import MaterialBlocks as _MaterialBlocks
from ..arrays.tensor_regions import TensorRegion as _TensorRegion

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
    if isinstance(value, (_MaterialBlocks, _TensorRegion)):
        _add_memory_arrays(entries, name + ".values", value.values, category, residency)
        if isinstance(value, _MaterialBlocks):
            _add_memory_arrays(
                entries, name + ".headers", value.headers, category, residency
            )
    elif hasattr(value, "shape") and hasattr(value, "dtype"):
        shape, dtype = tuple(map(int, value.shape)), np.dtype(value.dtype)
        entries.append(
            {
                "name": str(name),
                "category": str(category),
                "residency": str(residency),
                "shape": list(shape),
                "dtype": str(dtype),
                "bytes": math.prod(shape) * dtype.itemsize,
            }
        )
    elif isinstance(value, tuple):
        for index, item in enumerate(value):
            _add_memory_arrays(entries, f"{name}[{index}]", item, category, residency)


def _memory_summary(entries):
    categories, residencies = {}, {}
    for entry in entries:
        size = int(entry["bytes"])
        category, residency = entry["category"], entry["residency"]
        categories[category] = categories.get(category, 0) + size
        residencies[residency] = residencies.get(residency, 0) + size
    total = sum(categories.values())
    return {
        "total_bytes": total,
        "total_gib": total / 1024**3,
        "totals_by_category": categories,
        "totals_by_residency": residencies,
        "entries": entries,
    }


def _compiled_memory_entries(program):
    owned, referenced = [], []
    for name, value in program.coefficients._asdict().items():
        if name in _REFERENCED_COEFFICIENTS and not isinstance(value, _MaterialBlocks):
            _add_memory_arrays(
                referenced, name, value, "compiled_referenced_inputs", "reference"
            )
        else:
            _add_memory_arrays(owned, name, value, "compiled_update_coefficients")

    def group(items, prefix, category, *, names=None, state=None):
        for index, item in enumerate(items):
            keys = names or (f.name for f in dataclass_fields(item))
            for key in keys:
                _add_memory_arrays(
                    owned, f"{prefix}[{index}].{key}", getattr(item, key), category
                )
            if state:
                buffer = jax.ShapeDtypeStruct(item.shape, np.complex64)
                _add_memory_arrays(
                    owned, f"{state}[{index}]", buffer, "polarization_state", "runtime"
                )

    dispersion = getattr(program, "dispersion", None)
    if dispersion is not None:
        category = "dispersion_coefficients"
        group(dispersion.regions, "dispersion", category, state="polarization")
        group(
            dispersion.interfaces, "interface", category, state="interface_polarization"
        )
        for component, *arrays in dispersion.coefficients:
            for name, value in zip(
                ("ratio", "inverse", "response"), arrays, strict=True
            ):
                _add_memory_arrays(
                    owned, f"dispersion.{component}.{name}", value, category
                )

    cpml, metallic = program.boundary.cpml, program.boundary.metallic
    group(cpml.h_terms, "cpml_h", "compiled_static_terms")
    group(cpml.e_terms, "cpml_e", "compiled_static_terms")
    for field in dataclass_fields(metallic):
        name = field.name.replace("_mask", "_metal_mask")
        _add_memory_arrays(
            owned, name, getattr(metallic, field.name), "compiled_static_terms"
        )
    group(program.sources, "sources", "sources", names=("coeff", "waveform"))
    group(program.monitors, "monitors", "monitors")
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
            _add_memory_arrays(
                entries, f"fields.{name}", getattr(fields, name, None), category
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
