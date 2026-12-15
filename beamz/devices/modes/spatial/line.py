"""Shared cell-material preparation and selection for all 2D port consumers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np

from beamz.devices._placement import SnappedRegion, _snap_launch
from beamz.devices._placement import snap_mode_source_region as snap_mode_source_region
from beamz.devices._placement import (
    snap_mode_source_region_grid as snap_mode_source_region_grid,
)

from ..support.policy import (
    candidate_counts,
    ranked_candidates,
    requested_modes,
    solve_interval,
)
from ..support.policy import candidate_rank as candidate_rank


@dataclass(frozen=True)
class ModeLineContext:
    eps: np.ndarray
    crop: slice
    aperture: slice
    edges: np.ndarray
    snapped: SnappedRegion | None
    transverse_axis: str
    # Diagonal relative permeability (xx, yy, zz) per profile cell, or None
    # for nonmagnetic lines.
    mu: np.ndarray | None = None

    def _aperture_widths(self):
        return np.diff(self.edges[self.aperture.start : self.aperture.stop + 1])


def cell_permeability(material_grid):
    """Packed cell permeability of a magnetic grid or region, else ``None``."""
    if not getattr(material_grid, "magnetic_tensors", None):
        return None
    tensors = getattr(material_grid, "tensors", None)
    if tensors is None:
        tensors = getattr(material_grid, "material_tensors", {})
    return np.asarray(tensors["mu"]) if "mu" in tensors else None


def metric_grid(grid):
    if grid is not None and grid.metric_kind_for(("x", "y")) != "isotropic_uniform":
        return grid
    return None


def prepare_mode_line(
    *,
    permittivity,
    center,
    size,
    axis,
    spec,
    resolution,
    grid=None,
    origin=(0, 0),
    full_shape=None,
    snapped=None,
    permeability=None,
):
    """Extract the same finite, explicitly padded cell profile for every consumer.

    ``permeability`` is an optional packed ``(1|3|6, y, x)`` cell tensor in the
    same local frame as ``permittivity``. Its diagonal joins the line solve; a
    line cannot represent in-plane (xy) magnetic coupling, which is rejected.
    """
    permittivity = np.asarray(permittivity)
    if permittivity.ndim != 2 or axis not in {"x", "y"}:
        raise ValueError("2D mode ports require an x- or y-normal line in an xy grid")
    shape = permittivity.shape if full_shape is None else full_shape
    normal_dim, transverse_dim = (1, 0) if axis == "x" else (0, 1)
    transverse = "xy"[normal_dim]
    width = size[normal_dim]
    if snapped is None:
        snapped = _snap_launch(
            center=center,
            width=width,
            height=None,
            axis=axis,
            direction_sign=1.0,
            is_3d=False,
            grid=metric_grid(grid),
            grid_shape=shape,
            resolution=resolution,
        )
    interval = snapped.axis_interval(transverse)
    if interval is None:
        raise ValueError("A 2D mode port requires a transverse aperture")
    normal = int(snapped.plane_index) - int(origin[normal_dim])
    pad = (spec.solver_padding_cells or (0, 0))[0]
    lo, hi = solve_interval(interval.start, interval.stop, shape[transverse_dim], pad)
    local_lo, local_hi = lo - origin[transverse_dim], hi - origin[transverse_dim]
    if not (
        0 <= normal < permittivity.shape[normal_dim]
        and 0 <= local_lo < local_hi <= permittivity.shape[transverse_dim]
    ):
        raise ValueError(
            "Stored modal materials do not contain the requested solve bounds"
        )
    span = slice(local_lo, local_hi)
    selection = (span, normal) if axis == "x" else (normal, span)
    edges = (
        np.asarray(grid.axis_edges(transverse))[lo : hi + 1]
        if grid is not None
        else np.arange(lo, hi + 1) * resolution
    )
    mu = None
    if permeability is not None:
        tensor = np.asarray(permeability)
        if tensor.shape[1:] != permittivity.shape or tensor.shape[0] not in (1, 3, 6):
            raise ValueError("2D port permeability must be a packed cell tensor")
        line = tensor[(slice(None), *selection)]
        if tensor.shape[0] == 6 and np.any(np.abs(line[3:]) > 1e-10):
            raise ValueError(
                "2D mode ports cannot yet reproduce off-diagonal permeability; "
                "use a diagonal permeability tensor at the port."
            )
        mu = np.asarray(np.broadcast_to(line[:3], (3, line.shape[1])), dtype=float)
    return ModeLineContext(
        permittivity[selection],
        slice(lo, hi),
        slice(int(interval.start) - lo, int(interval.stop) - lo),
        edges,
        snapped,
        transverse,
        mu,
    )


def profile_solver(solver, spec, resolution, direction, polarization):
    """Apply one spectral solve policy to raw lines and material planes."""
    return partial(
        solver,
        dL=resolution,
        direction=direction,
        filter_pol=polarization,
        target_neff=spec.target_neff,
        force_symmetry=spec.force_symmetry,
        return_fields=True,
    )


def solve_mode_line(
    context,
    *,
    spec,
    frequency,
    resolution,
    direction,
    polarization,
    solver,
    diagnostics=None,
    use_grid_edges=True,
):
    """Use a common search target, candidate count, ordering and confinement policy."""
    requested = requested_modes(spec)
    minimum = spec.min_aperture_fraction
    weights = np.diff(context.edges)
    transverse = "xyz".index(context.transverse_axis)
    solve = profile_solver(solver, spec, resolution, direction, polarization)
    permeability = {}
    if context.mu is not None:
        permeability = dict(zip(("mu_xx", "mu_yy", "mu_zz"), context.mu, strict=True))
    for count in candidate_counts(requested, context.eps.size, minimum is not None):
        neffs, electric, magnetic, _ = solve(
            eps=context.eps,
            omega=2 * np.pi * frequency,
            m=count,
            grid_edges=(context.edges,) if use_grid_edges else None,
            **permeability,
        )
        electric, magnetic = np.asarray(electric), np.asarray(magnetic)
        order, fractions, qualifying = ranked_candidates(
            zip(neffs, electric[:, transverse], electric[:, 2], strict=True),
            polarization,
            weights,
            context.aperture,
            minimum,
        )
        if minimum is None or qualifying >= requested:
            break
    if spec.mode_index >= len(order):
        raise ValueError(
            f"Requested mode_index={spec.mode_index}, but only {len(order)} modes are available"
        )
    if minimum is not None and qualifying < requested:
        raise ValueError(
            "No requested mode meets min_aperture_fraction in the candidate pool"
        )
    order = order[:requested]
    if diagnostics is not None:
        diagnostics.update(
            solve_bounds=(float(context.edges[0]), float(context.edges[-1])),
            solver_padding_cells=spec.solver_padding_cells,
            candidate_count=count,
            target_neff=spec.target_neff,
            aperture_fractions=fractions[:requested],
            field_representation="solver",
            processing_stage="solver_fields_before_yee_conversion",
        )
    return np.asarray(neffs)[order], electric[order], magnetic[order]
