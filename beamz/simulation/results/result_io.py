"""Versioned, non-pickle archives for detached simulation results.

Only explicitly registered immutable value classes can be reconstructed. Array
payloads retain their dtype, including complex DFTs and packed Yee tensors.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import fields
from typing import Any

import numpy as np

from beamz.simulation import results

FORMAT = "beamz.simulation.results/1"


def _classes():
    from beamz.design.grid import RectilinearGrid
    from beamz.design.material_views import DispersionFolding
    from beamz.devices._placement import SnappedInterval, SnappedRegion
    from beamz.devices.modes.specs import ModeSpec
    from beamz.devices.monitors.monitors import FieldMonitor, FluxMonitor, ModeMonitor
    from beamz.devices.sources import CANONICAL_SOURCE_TYPES, time

    types = (
        RectilinearGrid,
        SnappedInterval,
        SnappedRegion,
        ModeSpec,
        FieldMonitor,
        FluxMonitor,
        ModeMonitor,
        *CANONICAL_SOURCE_TYPES,
        time.GaussianBandPulse,
        time.GaussianPulse,
        time.SampledSignal,
        results.FieldMetadata,
        results.MaterialRegion,
        DispersionFolding,
        results.MonitorResults,
        results.RunTermination,
        results.SimulationMetadata,
        results.SimulationPerformance,
        results.SimulationResults,
    )
    return {cls.__name__: cls for cls in types}


def save_results(result, path):
    if not isinstance(result, results.SimulationResults):
        raise TypeError("Expected SimulationResults")
    registry = _classes()
    arrays, keys = {}, {}

    def encode(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise TypeError("Result archives cannot contain object arrays")
            key = keys.setdefault(id(value), f"array_{len(arrays)}")
            arrays[key] = value
            return {"array": key}
        if isinstance(value, np.generic):
            return encode(value.item())
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            return value if np.isfinite(value) else {"float": str(value)}
        if isinstance(value, complex):
            return {"complex": [encode(value.real), encode(value.imag)]}
        if isinstance(value, slice):
            return {"slice": [encode(v) for v in (value.start, value.stop, value.step)]}
        if isinstance(value, Mapping):
            return {"mapping": [[encode(k), encode(v)] for k, v in value.items()]}
        if isinstance(value, (tuple, list, frozenset)):
            tag = "frozenset" if isinstance(value, frozenset) else "tuple"
            return {tag: list(map(encode, value))}
        name = type(value).__name__
        if registry.get(name) is not type(value):
            raise TypeError(f"Unsupported result archive value: {name}")
        members = {
            item.name: getattr(value, item.name) for item in fields(value) if item.init
        }
        if isinstance(value, results.MonitorResults):
            for key in ("dft_fields", "power_spectrum"):
                if members["_raw_" + key] is members[key]:
                    del members["_raw_" + key]
        return {
            "class": name,
            "fields": {key: encode(item) for key, item in members.items()},
        }

    manifest = {"format": FORMAT, "result": encode(result)}
    # Opening explicitly prevents numpy from silently appending another suffix.
    with open(path, "wb") as stream:
        np.savez_compressed(
            stream, manifest=np.asarray(json.dumps(manifest, allow_nan=False)), **arrays
        )


def load_results(path):
    registry = _classes()
    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive["manifest"]))
        if manifest.get("format") != FORMAT:
            raise ValueError("Unsupported BeamZ result archive version")

        def decode(value: Any) -> Any:
            if not isinstance(value, dict):
                return value
            if "array" in value:
                return archive[value["array"]]
            if "float" in value:
                return float(value["float"])
            if "complex" in value:
                return complex(*map(decode, value["complex"]))
            if "slice" in value:
                return slice(*map(decode, value["slice"]))
            if "mapping" in value:
                return {decode(k): decode(v) for k, v in value["mapping"]}
            if "tuple" in value:
                return tuple(map(decode, value["tuple"]))
            if "frozenset" in value:
                return frozenset(map(decode, value["frozenset"]))
            if "class" in value:
                name = value["class"]
                if name not in registry:
                    raise ValueError(f"Unsupported result archive class: {name}")
                return registry[name](
                    **{k: decode(v) for k, v in value["fields"].items()}
                )
            raise ValueError("Invalid result archive record")

        result = decode(manifest["result"])
    if not isinstance(result, results.SimulationResults):
        raise ValueError("Archive does not contain SimulationResults")
    return result
