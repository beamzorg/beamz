"""Topology design regions, initialization, and transforms in metre units."""

from dataclasses import dataclass, field, replace
from numbers import Real
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.signal import convolve

from ._validation import check_density, fixed_density_masks
from .autodiff import apply_fixed_density
from .projections import smoothed_heaviside


@dataclass(frozen=True)
class Specification:
    def updated_copy(self, **changes):
        return replace(self, **changes)


@dataclass(frozen=True)
class UniformInitializationSpec(Specification):
    value: float = 0.5

    def __post_init__(self):
        if not np.isfinite(self.value) or not 0 <= self.value <= 1:
            raise ValueError("Initialization value must be finite and in [0, 1].")

    def create_parameters(self, shape):
        return np.full(shape, self.value, dtype=np.float32)


@dataclass(frozen=True)
class RandomInitializationSpec(Specification):
    min_value: float = 0.0
    max_value: float = 1.0
    seed: int | None = None

    def __post_init__(self):
        if not 0 <= self.min_value <= self.max_value <= 1:
            raise ValueError("Require 0 <= min_value <= max_value <= 1.")
        if self.seed is None:
            object.__setattr__(
                self, "seed", int(np.random.SeedSequence().generate_state(1)[0])
            )

    def create_parameters(self, shape):
        return (
            np.random.default_rng(self.seed)
            .uniform(self.min_value, self.max_value, shape)
            .astype(np.float32)
        )


@dataclass(frozen=True)
class FilterProject(Specification):
    """Conic filter with a radius rounded up to cells, then tanh projection.

    Radius is in metres. Reflection padding is local to the design region. This is a
    smooth transformation, not a minimum-feature-size guarantee.
    """

    radius: float
    beta: float = 1.0
    eta: float = 0.5
    padding: str = "reflect"

    def __post_init__(self):
        if (
            not np.isfinite([self.radius, self.beta, self.eta]).all()
            or self.radius < 0
            or self.beta <= 0
            or not 0 < self.eta < 1
        ):
            raise ValueError(
                "Require radius >= 0, beta > 0, and 0 < eta < 1, all finite."
            )
        if self.padding not in ("reflect", "edge"):
            raise ValueError("padding must be 'reflect' or 'edge'.")

    def evaluate(self, spatial_data, design_region_dl, *, beta=None):
        radius = self.radius / design_region_dl
        if radius > 0:
            pad = int(np.ceil(radius))
            if spatial_data.ndim not in (2, 3):
                raise ValueError("FilterProject requires a 2D or 3D density array.")
            coordinates = np.meshgrid(
                *([np.arange(-pad, pad + 1)] * spatial_data.ndim), indexing="ij"
            )
            distance = np.sqrt(sum(axis**2 for axis in coordinates))
            kernel = np.maximum(0, 1 - distance / pad)
            kernel /= kernel.sum()
            spatial_data = convolve(
                jnp.pad(spatial_data, pad, mode=self.padding),
                jnp.asarray(kernel),
                mode="valid",
                method="fft" if spatial_data.ndim == 3 else "direct",
            )
        # Convolution/projection can overshoot by one float32 ulp at a constant
        # zero/one region. Preserve the transformation's declared density range.
        return jnp.clip(
            smoothed_heaviside(
                spatial_data, self.beta if beta is None else beta, self.eta
            ),
            0,
            1,
        )

    __call__ = evaluate


@dataclass(frozen=True, eq=False)
class CustomInitializationSpec(Specification):
    params: Any

    def __post_init__(self):
        params = np.array(self.params, dtype=np.float32, copy=True)
        if not np.isfinite(params).all() or np.any((params < 0) | (params > 1)):
            raise ValueError("Initialization parameters must be finite in [0, 1].")
        params.setflags(write=False)
        object.__setattr__(self, "params", params)

    def create_parameters(self, shape):
        if self.params.shape != shape:
            raise ValueError("Custom initialization must match params_shape.")
        return self.params.copy()


@dataclass(frozen=True)
class ErosionDilationPenalty(Specification):
    """Weighted RMS difference of filtered closing and opening.

    Lengths are metres. The norm has 1e-12 smoothing at zero to give a finite
    zero subgradient. This is a soft penalty, not a fabrication constraint.
    """

    length_scale: float
    weight: float = 1.0
    beta: float = 100.0
    delta_eta: float = 0.01

    def __post_init__(self):
        if (
            not np.isfinite(
                [self.length_scale, self.weight, self.beta, self.delta_eta]
            ).all()
            or self.length_scale <= 0
            or self.weight < 0
            or self.beta <= 0
            or not 0 < self.delta_eta < 0.5
        ):
            raise ValueError(
                "Invalid erosion/dilation length, weight, beta, or threshold."
            )

    def evaluate(self, density, pixel_size):
        dilate = FilterProject(self.length_scale, self.beta, self.delta_eta)
        erode = FilterProject(self.length_scale, self.beta, 1 - self.delta_eta)
        opened = dilate(erode(density, pixel_size), pixel_size)
        closed = erode(dilate(density, pixel_size), pixel_size)
        return self.weight * (
            jnp.sqrt(jnp.mean((closed - opened) ** 2) + 1e-24) - 1e-12
        )

    __call__ = evaluate


@dataclass(frozen=True)
class EtchRobustness(Specification):
    """Lateral losses and gains per edge in metres, with optional soft worst case."""

    over_etch: float
    under_etch: float
    temperature: float = 0.0

    def __post_init__(self):
        for name in ("over_etch", "under_etch", "temperature"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(float(value))
                or value < 0
            ):
                raise ValueError(
                    "Etch magnitudes and temperature must be finite nonnegative scalars."
                )
            object.__setattr__(self, name, float(value))
        if self.over_etch == self.under_etch == 0:
            raise ValueError("Specify at least one positive etch magnitude.")

    @property
    def biases(self):
        cases = {"nominal": 0.0}
        if self.over_etch:
            cases["over_etch"] = -self.over_etch
        if self.under_etch:
            cases["under_etch"] = self.under_etch
        return cases

    def aggregate(self, scores, *, maximize):
        """Return the worst objective or its normalized log-sum-exp approximation."""
        signed = jnp.stack(tuple(scores.values()))
        if not maximize:
            signed = -signed
        worst = jnp.min(signed)
        if self.temperature:
            t = self.temperature
            worst = worst - t * jnp.log1p(jnp.mean(jnp.expm1((worst - signed) / t)))
        return worst if maximize else -worst


def _extreme(values, axis, size, pad, maximum):
    window = [1] * values.ndim
    window[axis] = size
    padding = [(0, 0)] * values.ndim
    padding[axis] = (pad, pad)
    initial, reduce = (-np.inf, lax.max) if maximum else (np.inf, lax.min)
    return lax.reduce_window(
        values, initial, reduce, tuple(window), (1,) * values.ndim, padding
    )


def _etch(density, radius, grow):
    # Separable square dilation/erosion. At each edge interpolate between
    # adjacent integer radii, keeping the exterior out of the reduction.
    values = jnp.asarray(density, dtype=jnp.result_type(density, jnp.float32))
    for axis in (-1, -2):
        reach = min(radius, values.shape[axis] - 1)
        n = int(reach)
        fraction = reach - n
        inner = _extreme(values, axis, 2 * n + 1, n, grow) if n else values
        if fraction:
            outer = _extreme(values, axis, 2 * n + 3, n + 1, grow)
            inner = inner + fraction * (outer - inner)
        values = inner
    return values


def _uncovered(density, length, pixel_size):
    """Residual of opening by every in-bounds square, including even sizes."""
    ratio = length / pixel_size
    # Avoid rounding an exact SI multiple up by a whole pixel due to float noise.
    n = int(np.ceil(np.nextafter(ratio, -np.inf)))
    if n <= 1:
        return jnp.zeros_like(density)
    if n > min(density.shape[-2:]):
        return density
    # First find the weakest pixel of each square, then the strongest square
    # covering each pixel. Full dilation aligns the result without an anchor.
    values = density
    for maximum, pad in ((False, 0), (True, n - 1)):
        for axis in (-1, -2):
            values = _extreme(values, axis, n, pad, maximum)
    return density - values


@dataclass(frozen=True)
class MinimumFeaturePenalty(Specification):
    """Penalize solid and void pixels uncovered by full squares of their phase.

    Width and spacing are in metres, rounded up to design pixels. Zero disables
    a rule. Squares must fit inside the region. Each z layer is independent.
    The squared grayscale residual is piecewise differentiable. On binary
    inputs the penalty is the weighted fraction of violating pixels.
    """

    min_width: float = 0.0
    min_spacing: float = 0.0
    weight: float = 1.0

    def __post_init__(self):
        values = (self.min_width, self.min_spacing, self.weight)
        if not np.isfinite(values).all() or min(values) < 0:
            raise ValueError(
                "Width, spacing and weight must be finite and nonnegative."
            )
        if self.min_width == self.min_spacing == 0:
            raise ValueError("Specify a positive min_width or min_spacing.")

    def _residuals(self, density, pixel_size):
        if not np.isfinite(pixel_size) or pixel_size <= 0:
            raise ValueError("pixel_size must be finite and positive.")
        density = jnp.asarray(density, dtype=jnp.result_type(density, jnp.float32))
        if density.ndim not in (2, 3) or not density.size:
            raise ValueError("Expected a nonempty 2D or 3D density array.")
        return (
            _uncovered(density, self.min_width, pixel_size),
            _uncovered(1 - density, self.min_spacing, pixel_size),
        )

    def evaluate(self, density, pixel_size):
        width, spacing = self._residuals(density, pixel_size)
        return self.weight * jnp.mean(width**2 + spacing**2)

    __call__ = evaluate

    def violations(self, density, pixel_size, *, threshold=0.5):
        """Return boolean width and spacing masks at the pixel_exact threshold."""
        if not 0 < threshold < 1:
            raise ValueError("threshold must lie strictly between zero and one.")
        density = np.asarray(density)
        check_density(density, density.shape)
        width, spacing = self._residuals(density > threshold, pixel_size)
        return {"width": np.asarray(width, bool), "spacing": np.asarray(spacing, bool)}

    def layout_violations(self, design, material, *, grid_size=1e-9):
        """Check the painted material on a KLayout grid, returning edge pairs.

        Each record has rule, first and second edge endpoints, and z_range.
        All coordinates are in metres. An empty tuple means no violations.
        """
        from ._layout import layout_violations

        return layout_violations(design, material, self, grid_size)


@dataclass(frozen=True)
class TopologyDesignRegion(Specification):
    """Planar or volumetric density region in public simulation coordinates.

    All lengths are metres. ``parameterization="planar"`` (default) uses (y, x)
    parameters extruded through z. ``"volumetric"`` uses independent (z, y, x)
    voxels. The default cell mapping requires grid-aligned bounds and linearly
    samples density at FDTD cell centers. With subpixel mapping, planar pixels
    are piecewise constant and integrated over each electric support in 3D.
    Optional boolean ``fixed_solid`` / ``fixed_void`` masks have ``params_shape`` and pin physical
    density to 1 / 0 before and after every transform, with zero parameter
    gradients at those cells. Export preserves their exact cell footprints.
    """

    size: tuple[float, float, float]
    center: tuple[float, float, float]
    eps_bounds: tuple[float, float]
    pixel_size: float
    transformations: tuple = ()
    penalties: tuple = ()
    initialization_spec: Any = UniformInitializationSpec()
    penalty_input: str = field(default="density", metadata={"beamz_cache": False})
    fixed_solid: Any = field(default=None, repr=False, compare=False)
    fixed_void: Any = field(default=None, repr=False, compare=False)
    parameterization: str = "planar"

    def __post_init__(self):
        if self.parameterization not in ("planar", "volumetric"):
            raise ValueError("parameterization must be planar or volumetric.")
        if self.penalty_input not in ("density", "parameters"):
            raise ValueError("penalty_input must be density or parameters.")
        for name in ("size", "center", "eps_bounds", "transformations", "penalties"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if (
            len(self.size) != 3
            or len(self.center) != 3
            or not np.isfinite(self.center).all()
        ):
            raise ValueError("size and center must be xyz triples, with finite center.")
        if (
            not np.isfinite(self.size[:2]).all()
            or min(self.size[:2]) <= 0
            or np.isnan(self.size[2])
            or self.size[2] < 0
        ):
            raise ValueError(
                "Require finite positive x/y sizes and nonnegative z size."
            )
        if not np.isfinite(self.pixel_size) or self.pixel_size <= 0:
            raise ValueError("pixel_size must be finite and positive.")
        if (
            len(self.eps_bounds) != 2
            or not np.isfinite(self.eps_bounds).all()
            or not 0 < self.eps_bounds[0] < self.eps_bounds[1]
        ):
            raise ValueError("Require finite 0 < eps_bounds[0] < eps_bounds[1].")
        if self.parameterization == "volumetric" and (
            not np.isfinite(self.size[2]) or self.size[2] <= 0
        ):
            raise ValueError("Volumetric regions require finite positive z size.")
        sizes = self.size if self.parameterization == "volumetric" else self.size[:2]
        cells = np.asarray(sizes) / self.pixel_size
        if np.any(np.round(cells) < 1) or not np.allclose(
            cells, np.round(cells), rtol=0, atol=1e-6
        ):
            raise ValueError(
                "Design-region sizes must be integer multiples of pixel_size."
            )
        if not hasattr(self.initialization_spec, "create_parameters"):
            raise TypeError(
                "initialization_spec must provide create_parameters(shape)."
            )
        if any(not callable(t) for t in self.transformations + self.penalties):
            raise TypeError("Transformations and penalties must be callable.")

        solid, void = fixed_density_masks(
            self.fixed_solid, self.fixed_void, self.density_shape
        )
        object.__setattr__(self, "fixed_solid", solid)
        object.__setattr__(self, "fixed_void", void)

    @property
    def params_shape(self):
        return self.density_shape

    @property
    def density_shape(self):
        sizes = self.size if self.parameterization == "volumetric" else self.size[:2]
        return tuple(int(round(size / self.pixel_size)) for size in sizes[::-1])

    @property
    def initial_parameters(self):
        params = np.asarray(
            self.initialization_spec.create_parameters(self.params_shape),
            dtype=np.float32,
        )
        self.check_params(params)
        return params

    def check_params(self, params):
        check_density(params, self.params_shape, "Parameters")

    def _parameter_density(self, params):
        return params

    def material_density(self, params, *, beta=None, etch_bias=0.0):
        """Apply a signed lateral bias in metres after transforms. Positive grows solid."""
        params = jnp.asarray(params)
        if params.shape != self.params_shape:
            raise ValueError("Parameters must match design_region.params_shape.")
        if beta is not None and not any(
            isinstance(t, FilterProject) for t in self.transformations
        ):
            raise ValueError("A beta override requires a FilterProject transformation.")
        params = apply_fixed_density(
            self._parameter_density(params), self.fixed_solid, self.fixed_void
        )
        for transform in self.transformations:
            params = (
                transform.evaluate(params, self.pixel_size, beta=beta)
                if isinstance(transform, FilterProject)
                else transform(params, self.pixel_size)
            )
            params = apply_fixed_density(params, self.fixed_solid, self.fixed_void)
        if not np.isfinite(etch_bias):
            raise ValueError("etch_bias must be finite.")
        if etch_bias:
            params = _etch(params, abs(etch_bias) / self.pixel_size, etch_bias > 0)
            params = apply_fixed_density(params, self.fixed_solid, self.fixed_void)
        return params

    def eps_values(self, params, *, beta=None):
        low, high = self.eps_bounds
        return low + (high - low) * self.material_density(params, beta=beta)

    def penalty_value(self, params, *, beta=None):
        if not self.penalties:
            return 0.0
        density = (
            jnp.asarray(params)
            if self.penalty_input == "parameters"
            else self.material_density(params, beta=beta)
        )
        return sum(penalty(density, self.pixel_size) for penalty in self.penalties)
