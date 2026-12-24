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


def check_density(values, shape, name="Density", *, bounds=(0.0, 1.0)):
    values = np.asarray(values)
    low, high = bounds
    if (
        values.shape != shape
        or not np.isfinite(values).all()
        or np.any((values < low) | (values > high))
    ):
        raise ValueError(
            f"{name} must match shape {shape} and be finite in [{low:g}, {high:g}]."
        )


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
