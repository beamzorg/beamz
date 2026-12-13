"""JAX-based autodifferentiation helpers for topology optimization."""

from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.signal import convolve2d

from .projections import project_density, smoothed_heaviside  # noqa: F401

_TRANSFORM_STATIC_ARGS = (
    "radius",
    "filter_type",
    "morphology_operation",
    "projection_type",
    "ssp_smoothing_radius",
)


def _conic_kernel(radius, ndim, xp):
    # Sum sparse axes so a 3D filter only materializes the final distance grid.
    axes = xp.ogrid[(slice(-radius, radius + 1),) * ndim]
    if xp is jnp:
        axes = reversed(axes)
    distance = xp.sqrt(sum(axis**2 for axis in axes))
    weights = xp.maximum(0.0, 1.0 - distance / radius)
    return weights / xp.sum(weights)


@partial(jax.jit, static_argnames=["radius"])
def generate_conic_kernel(radius: int):
    """
    Generate a 2D conic kernel (linear decay).
    w(r) = max(0, 1 - r/R)
    """
    return _conic_kernel(int(max(1, radius)), 2, jnp)


@partial(jax.jit, static_argnames=["radius"])
def masked_conic_filter(values, mask, radius: int, fixed_structure_mask=None):
    """
    Apply conic filter with hard mask boundaries (literature-standard).
    Smoothness comes ONLY from the filter kernel radius.

    This follows standard topology optimization practice (Bendsøe, Sigmund, Hammond):
    - Hard boolean mask defines optimization region
    - Filter kernel radius controls minimum feature size
    - No soft boundary blending or protection zones
    """
    radius = int(max(0, radius))
    if radius:
        # Fixed waveguides supply context without extending the design mask.
        context = apply_fixed_density(values, fixed_structure_mask)
        padded = jnp.pad(context, radius, mode="edge")
        values = convolve2d(padded, generate_conic_kernel(radius), mode="valid")
    return jnp.where(mask, values, 0.0), jnp.ones_like(mask)


@partial(jax.jit, static_argnames=["axis"])
def smooth_max(x, axis=None, tau=0.1):
    """
    Smooth maximum approximation: tau * log(sum(exp(x/tau)))
    Also known as LogSumExp.
    """
    return tau * jax.scipy.special.logsumexp(x / tau, axis=axis)


@partial(jax.jit, static_argnames=["axis"])
def smooth_min(x, axis=None, tau=0.1):
    """
    Smooth minimum approximation: -smooth_max(-x)
    """
    return -smooth_max(-x, axis=axis, tau=tau)


@partial(jax.jit, static_argnames=["radius"])
def grayscale_erosion(values, radius, tau=0.05):
    """
    Grayscale erosion using smooth minimum filter with a disk structuring element.
    Uses 2D shifts to implement isotropic erosion.
    """
    radius = int(max(0, radius))
    if radius <= 0:
        return values

    # One halo handles every disk offset, including radii larger than the array.
    padded = jnp.pad(values, radius, mode="edge")
    ny, nx = values.shape
    neighbors = [
        padded[radius - dy : radius - dy + ny, radius - dx : radius - dx + nx]
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dy * dy + dx * dx <= radius * radius
    ]
    return smooth_min(jnp.stack(neighbors), axis=0, tau=tau)


@partial(jax.jit, static_argnames=["radius"])
def grayscale_dilation(values, radius, tau=0.05):
    """Disk dilation, the dual of erosion under sign reversal."""
    return -grayscale_erosion(-values, radius, tau)


@partial(jax.jit, static_argnames=["radius"])
def grayscale_opening(values, radius, tau=0.05):
    """Opening: Erosion followed by Dilation."""
    return grayscale_dilation(grayscale_erosion(values, radius, tau), radius, tau)


@partial(jax.jit, static_argnames=["radius"])
def grayscale_closing(values, radius, tau=0.05):
    """Closing: Dilation followed by Erosion."""
    return grayscale_erosion(grayscale_dilation(values, radius, tau), radius, tau)


@partial(jax.jit, static_argnames=["radius", "operation"])
def masked_morphological_filter(
    values, mask, radius, operation="openclose", tau=0.05, fixed_structure_mask=None
):
    """
    Apply masked morphological filtering with hard boundaries (literature-standard).

    Args:
        values: Density field
        mask: Design region mask (hard boolean boundary)
        radius: Filter radius in cells
        operation: 'erosion', 'dilation', 'opening', 'closing', 'openclose' (opening then closing)
        tau: Smoothness temperature for differentiable min/max
        fixed_structure_mask: Optional boolean mask of fixed solid structures (e.g. waveguides)
                              used to provide context for filtering without forcing values.
    """
    filtered = apply_fixed_density(values, fixed_structure_mask)
    operations = {
        "erosion": (grayscale_erosion,),
        "dilation": (grayscale_dilation,),
        "opening": (grayscale_opening,),
        "closing": (grayscale_closing,),
        "openclose": (grayscale_opening, grayscale_closing),
    }
    for apply in operations.get(operation, ()):
        filtered = apply(filtered, radius, tau)
    return jnp.where(mask, filtered, 0.0)


def apply_fixed_density(density, fixed_solid=None, fixed_void=None):
    """Apply hard material constraints with zero gradients at fixed cells."""
    density = jnp.asarray(density)
    if fixed_solid is not None:
        density = jnp.where(fixed_solid, 1.0, density)
    if fixed_void is not None:
        density = jnp.where(fixed_void, 0.0, density)
    return density


@partial(jax.jit, static_argnames=_TRANSFORM_STATIC_ARGS)
def transform_density(
    density,
    mask,
    beta,
    eta,
    radius,
    filter_type="conic",
    morphology_operation="openclose",
    morphology_tau=0.05,
    fixed_structure_mask=None,
    projection_type="heaviside",
    ssp_smoothing_radius=0.55,
    fixed_solid=None,
    fixed_void=None,
):
    """
    Full density transform: Filter -> Project (literature-standard).
    Returns the physical density [0, 1] with hard boundary masking.

    Args:
        filter_type: 'morphological' or 'conic' (recommended)
        morphology_operation: 'opening', 'closing', 'openclose'
        fixed_structure_mask: Optional mask for fixed structures
        projection_type: 'heaviside' (default) or 'ssp'
        ssp_smoothing_radius: SSP smoothing radius in grid-cell units
    """
    density = apply_fixed_density(density, fixed_solid, fixed_void)
    if filter_type == "morphological":
        filtered = masked_morphological_filter(
            density,
            mask,
            radius,
            morphology_operation,
            morphology_tau,
            fixed_structure_mask,
        )
    elif filter_type == "conic":
        filtered, _ = masked_conic_filter(density, mask, radius, fixed_structure_mask)
    else:
        raise ValueError(
            f"Unknown filter_type: {filter_type}. Use 'conic' or 'morphological'."
        )

    physical = project_density(
        filtered,
        beta,
        eta,
        projection_type=projection_type,
        ssp_smoothing_radius=ssp_smoothing_radius,
    )

    return apply_fixed_density(physical, fixed_solid, fixed_void)


@partial(jax.jit, static_argnames=_TRANSFORM_STATIC_ARGS)
def compute_parameter_gradient_vjp(
    density,
    grad_physical,
    mask,
    beta,
    eta,
    radius,
    filter_type="conic",
    morphology_operation="openclose",
    morphology_tau=0.05,
    fixed_structure_mask=None,
    projection_type="heaviside",
    ssp_smoothing_radius=0.55,
    fixed_solid=None,
    fixed_void=None,
):
    """
    Compute gradient w.r.t. design density using VJP.
    Supports both morphological and conic filters with hard boundary masking (literature-standard).
    """

    transform = partial(
        transform_density,
        mask=mask,
        beta=beta,
        eta=eta,
        radius=radius,
        filter_type=filter_type,
        morphology_operation=morphology_operation,
        morphology_tau=morphology_tau,
        fixed_structure_mask=fixed_structure_mask,
        projection_type=projection_type,
        ssp_smoothing_radius=ssp_smoothing_radius,
        fixed_solid=fixed_solid,
        fixed_void=fixed_void,
    )
    _, pullback = jax.vjp(transform, density)
    return pullback(grad_physical)[0]
