"""Validation shared by density APIs and optimizer continuation."""

from numbers import Integral

import numpy as np


def _readonly_array(value, dtype=None):
    array = np.array(value, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


def _density_shape(shape, count):
    return shape if count == 2 else (count - 1, *shape)


def step_count(value, name="step", *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        bound = "positive" if minimum == 1 else "nonnegative"
        raise ValueError(f"{name} must be a {bound} integer.")
    return int(value)


def check_density(values, shape, name="Density"):
    values = np.asarray(values)
    if (
        values.shape != shape
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
    ):
        raise ValueError(f"{name} must match shape {shape} and be finite in [0, 1].")


def _pin_density(values, solid, void, xp):
    """Use the same solid and void assignments on traced and exported densities."""
    if solid is not None:
        values = xp.where(solid, 1.0, values)
    if void is not None:
        values = xp.where(void, 0.0, values)
    return values


def fixed_density_masks(solid, void, shape):
    """Copy optional, disjoint boolean constraints on physical density cells."""

    def checked(value, name):
        if value is None:
            return None
        mask = _readonly_array(value)
        if mask.shape != shape or mask.dtype != np.bool_:
            raise ValueError(f"{name} must be a boolean array with shape {shape}.")
        return mask

    solid, void = checked(solid, "fixed_solid"), checked(void, "fixed_void")
    if solid is not None and void is not None and np.any(solid & void):
        raise ValueError("fixed_solid and fixed_void must not overlap.")
    return solid, void
