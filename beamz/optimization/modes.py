"""Fixed modal projections for objectives built from differentiable DFT fields."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from beamz.analysis.data import AnalysisData, analysis_data
from beamz.analysis.mode_projection import (
    _build_port_projection,
    _modal_coefficient_rows_3d,
    _monitor_ports,
)
from beamz.analysis.sparameters import _wave_selectors
from beamz.devices.modes.specs import ModeSpec
from beamz.devices.monitors.monitors import ModeMonitor
from beamz.devices.ports import Port
from beamz.lattice import _FIELD_COMPONENTS


def _coupled_rows(
    data: AnalysisData,
    ports: tuple[Port, ...],
    frequency: float,
    points: int,
    cache: dict,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Freeze a joint projection in (mode, physical direction, sample) order.

    ModeMonitor already gathers all four tangential fields at common analysis
    coordinates. Its adjoint needs the overlap rows directly on those samples.
    """
    key = ("coupled_rows", ports[0].monitor_name, frequency)
    if key not in cache:
        projections = [
            _build_port_projection(data, p, data.monitor_geometry, frequency, cache)
            for p in ports
        ]
        rows = _modal_coefficient_rows_3d(projections)
        if rows.shape[1] != len(projections[0]["components"]) * points:
            raise ValueError("3D modal projection and monitor sampling shapes differ.")
        rows = rows.reshape(len(ports), 2, -1)
        if _wave_selectors(ports[0], is_3d=True)[0] == "minus":
            rows = rows[:, ::-1]
        cache[key] = projections, rows
    return cache[key]


def build_mode_projector(results, monitor):
    """Freeze a 3D port basis and return a differentiable modal projection.

    Build once from ordinary, unnormalized ``SimulationResults`` containing a
    ``ModeMonitor``. The returned function accepts common-time phasors from
    ``DifferentiableSimulation.monitor_fields`` with shape ``(6, nf, points)``
    and returns amplitudes with shape ``(nf, 2, num_modes)``. Direction indices
    0 and 1 mean propagation along the positive and negative Cartesian axis,
    respectively, matching ``results.mode(name).amps``.

    Mode solving, normalization, transverse interpolation, and the coupled
    forward/backward overlap system use the same contract as ordinary analysis.
    Their linear weights are frozen; only the measured fields are differentiated.
    The monitor geometry, frequencies, grid, and port materials must therefore
    remain unchanged. This helper currently requires a 3D mode monitor.
    """
    data = analysis_data(results, monitor)
    geometry = data.monitor_geometry
    if not data.is_3d or not isinstance(geometry, ModeMonitor):
        raise ValueError("A fixed modal projector requires a 3D ModeMonitor")
    points = data.field("Ex").shape[-1]
    mode = ModeSpec(
        num_modes=geometry.mode_spec.num_modes or 1,
        polarization=geometry.mode_spec.polarization or "te",
        target_neff=geometry.mode_spec.target_neff,
    )
    ports = _monitor_ports(geometry, monitor, mode)
    nf, count = len(data.frequencies), len(ports)
    matrices = np.zeros((nf, 2, count, 6, points), dtype=np.complex128)
    for i, frequency in enumerate(data.frequencies):
        projections, rows = _coupled_rows(data, ports, float(frequency), points, {})
        names = projections[0]["components"]
        indices = [_FIELD_COMPONENTS.index(c) for c in names]
        matrices[i][:, :, indices] = rows.transpose(1, 0, 2).reshape(
            2, count, len(names), points
        )
    weights = jnp.asarray(matrices)
    expected = (6, nf, points)

    @jax.jit
    def project(fields):
        if fields.shape != expected:
            raise ValueError(f"Modal fields must have shape {expected}")
        return jnp.einsum("fdmcp,cfp->fdm", weights, fields)

    return project
