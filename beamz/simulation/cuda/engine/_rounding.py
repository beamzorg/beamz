"""Round lossless Yee drives together, before partitioning a uniform grid."""

from dataclasses import dataclass, replace

import numpy as np

from beamz._region_array import _material_tiles
from beamz.const import EPS_0, MU_0


@dataclass(frozen=True)
class PairedDrive:
    magnetic: np.float32
    electric: float

    def __call__(self, epsilon, dt=None, eps0=None):
        # The table API also passes rounded dt and eps0. The numerator
        # already incorporates their original precision and the chosen H.
        return np.divide(
            self.electric, epsilon, dtype=np.float64, out=np.empty_like(epsilon)
        )


def _choose_drive(dt, resolution, epsilon, table):
    """Minimize the worst propagation error without trading materials off."""
    magnetic = dt / MU_0
    nearest = np.float32(magnetic)
    if not np.isfinite(nearest) or nearest < np.finfo(np.float32).tiny:
        return None
    # The second-order wave equation contains the product of the two
    # staggered drives and both rounded derivative scales. Rounding them
    # independently can leave a systematic phase drift over long distances.
    scale = float(np.float32(1) / np.float32(resolution)) * resolution
    product = dt**2 / (EPS_0 * MU_0 * scale**2)
    target = product / epsilon.astype(float)
    old = table(epsilon, np.float32(dt), np.float32(EPS_0))
    baseline = np.abs(old.astype(float) * float(nearest) / target - 1)
    best = None
    error = baseline.max()
    for h in (
        nearest,
        np.nextafter(nearest, np.float32(0)),
        np.nextafter(nearest, np.float32(np.inf)),
    ):
        candidate = PairedDrive(h, product / float(h))
        electric = candidate(epsilon).astype(float)
        residual = np.abs(electric * float(h) / target - 1)
        # Limit the impedance change as well as the dispersion error.
        impedance = np.sqrt(
            (electric / float(h)) * (EPS_0 / MU_0) * epsilon.astype(float)
        )
        if (
            residual.max() < error
            and np.all(residual <= baseline)
            and np.max(np.abs(impedance - 1)) <= 2 * np.finfo(np.float32).eps
        ):
            best, error = candidate, residual.max()
    return best


def paired_coefficients(program, table):
    """Choose one table for the entire lossless, nonmagnetic domain."""
    grid, coeffs = program.grid, program.coefficients
    if program.config.metric_kind != "isotropic_uniform":
        return program, table
    dt = float(program.config.dt)
    for axis in "xyz":
        decay = getattr(coeffs, "h_decay_" + axis)
        source = getattr(coeffs, "h_source_" + axis)
        if (
            decay.ndim
            or source.ndim
            or float(decay) != 1
            or float(source) != np.float32(dt / MU_0)
        ):
            return program, table

    # A small codebook bounds candidate evaluation and can be found without
    # expanding repeated rows, planes or a region-backed material volume.
    palette = np.empty(0, np.float32)
    for axis in "xyz":
        for tile in _material_tiles(getattr(grid, "eps_" + axis)):
            palette = np.union1d(palette, np.unique(tile))
            if palette.size > 256:
                return program, table
    if not palette.size or not np.all(np.isfinite(palette) & (palette > 0)):
        return program, table
    drive = _choose_drive(dt, float(program.config.resolution), palette, table)
    if drive is None:
        return program, table
    changes = {f"h_source_{a}": np.asarray(drive.magnetic) for a in "xyz"}
    return replace(program, coefficients=coeffs._replace(**changes)), drive
