"""Projection methods for topology optimization densities."""

from functools import partial
from typing import cast

import jax
import jax.numpy as jnp

VALID_PROJECTION_TYPES = ("heaviside", "ssp", "identity")


def validate_projection_options(
    projection_type: str, ssp_smoothing_radius: float = 0.55
) -> None:
    """Validate projection configuration shared by transform and manager APIs."""
    if projection_type not in VALID_PROJECTION_TYPES:
        allowed = "', '".join(VALID_PROJECTION_TYPES)
        raise ValueError(
            f"Unknown projection_type: {projection_type}. Use '{allowed}'."
        )

    if ssp_smoothing_radius <= 0:
        raise ValueError(
            f"ssp_smoothing_radius must be positive, got {ssp_smoothing_radius!r}."
        )


@jax.jit
def smoothed_heaviside(value, beta, eta):
    """Smoothed Heaviside projection using tanh."""
    beta = jnp.asarray(beta)
    beta_is_inf = jnp.isinf(beta)
    finite_beta = jnp.where(beta_is_inf, 1.0, jnp.maximum(beta, 1e-6))

    baseline = jnp.tanh(finite_beta * eta)
    num = baseline + jnp.tanh(finite_beta * (value - eta))
    den = baseline + jnp.tanh(finite_beta * (1.0 - eta))
    projected = num / den

    hard_threshold = jnp.where(value > eta, 1.0, 0.0)
    return jnp.where(beta_is_inf, hard_threshold, projected)


def subpixel_smoothed_projection(value, beta, eta, ssp_smoothing_radius: float = 0.55):
    """Apply Hammond SSP1 projection to a smooth 2D density field.

    The input should already be smooth or filtered. The smoothing radius is in
    density-grid cell units.
    """
    value = jnp.asarray(value)
    if value.ndim != 2:
        raise ValueError(
            f"subpixel_smoothed_projection expects a 2D array, got shape {value.shape}."
        )
    validate_projection_options("ssp", ssp_smoothing_radius)
    return _subpixel_smoothed_projection_jit(
        value, beta, eta, float(ssp_smoothing_radius)
    )


@partial(jax.jit, static_argnames=["ssp_smoothing_radius"])
def _subpixel_smoothed_projection_jit(value, beta, eta, ssp_smoothing_radius: float):
    projected = smoothed_heaviside(value, beta, eta)

    grad_y, grad_x = cast(tuple[jax.Array, jax.Array], jnp.gradient(value))
    grad_norm_squared = grad_y**2 + grad_x**2
    nonzero_norm = jnp.abs(grad_norm_squared) > 1e-12

    norm = jnp.sqrt(jnp.where(nonzero_norm, grad_norm_squared, 1.0))
    distance = (eta - value) / norm
    smooth = nonzero_norm & (jnp.abs(distance) < ssp_smoothing_radius)
    x = cast(jax.Array, jnp.where(smooth, distance / ssp_smoothing_radius, 0.0))

    # Keep both polynomials separate. Factoring common terms changes the
    # reduction order in the density gradient.
    fill = jnp.where(smooth, 0.5 - 15 / 16 * x + 5 / 8 * x**3 - 3 / 16 * x**5, 1.0)
    complement = jnp.where(
        smooth, 0.5 + 15 / 16 * x - 5 / 8 * x**3 + 3 / 16 * x**5, 1.0
    )
    lower = value - ssp_smoothing_radius * norm * fill
    upper = value + ssp_smoothing_radius * norm * complement

    lower_projected = smoothed_heaviside(lower, beta, eta)
    upper_projected = smoothed_heaviside(upper, beta, eta)

    smoothed = (1.0 - fill) * lower_projected + fill * upper_projected
    binary = jnp.all((value == 0.0) | (value == 1.0))
    return jnp.where(smooth & ~binary, smoothed, projected)


def project_density(
    value,
    beta,
    eta,
    projection_type: str = "heaviside",
    ssp_smoothing_radius: float = 0.55,
):
    """Project a filtered density using the selected projection method.

    ``identity`` leaves the filtered density unchanged. With a zero filter radius,
    this lets external differentiable parameterizations supply physical densities
    without applying a second projection.
    """
    validate_projection_options(projection_type, ssp_smoothing_radius)

    if projection_type == "identity":
        return jnp.asarray(value)
    if projection_type == "heaviside":
        return smoothed_heaviside(value, beta, eta)
    return subpixel_smoothed_projection(
        value, beta, eta, ssp_smoothing_radius=ssp_smoothing_radius
    )
