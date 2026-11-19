"""Immutable topology-optimization configuration, state, and helpers."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

import numpy as np

from beamz._cache_tokens import cache_token

# Defer imports to avoid circular dependencies if any,
# or import at top level if safe. design shouldn't depend on optimization.
from beamz.design.core import Design
from beamz.design.materials import Material
from beamz.design.structures import Structure

from ._validation import _density_shape, _readonly_array, fixed_density_masks
from .autodiff import compute_parameter_gradient_vjp, transform_density
from .projections import validate_projection_options


@dataclass(frozen=True, slots=True, eq=False)
class TopologyState:
    """Store explicit evolving values for a topology-optimization run.

    Parameters
    ----------
    density : array-like
        Latent design density in ``(y, x)`` array order.
    optimizer_state : object, optional
        Backend-specific immutable optimizer state.
    objective_history : tuple of float, optional
        Objective values from completed optimization steps.
    """

    density: np.ndarray
    optimizer_state: Any = field(default=None, repr=False, compare=False)
    objective_history: tuple[float, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "density", _readonly_array(self.density, float))
        object.__setattr__(
            self, "objective_history", tuple(map(float, self.objective_history))
        )

    def with_objective(self, value: float) -> "TopologyState":
        """Return state with one objective value appended to its history.

        Parameters
        ----------
        value : float
            Scalar objective value for the completed iteration.
        """
        return replace(self, objective_history=(*self.objective_history, float(value)))

    def canonical_spec(self):
        """Return evolving values included in state cache identity."""
        return self.density, self.objective_history

    def __eq__(self, other):
        if not isinstance(other, TopologyState):
            return NotImplemented
        return cache_token(self.canonical_spec()) == cache_token(other.canonical_spec())

    def __hash__(self):
        return hash(cache_token(self.canonical_spec()))


@dataclass(frozen=True, slots=True, eq=False)
class TopologySpec:
    """Configure immutable density-based topology optimization.

    Parameters
    ----------
    design : Design
        Base design containing fixed geometry and background material.
    region_mask : array-like of bool
        Cells that optimization may modify, in ``(y, x)`` order.
    optimizer : {"adam", "sgd"}, default="adam"
        Gradient-ascent optimizer.
    learning_rate : float, default=0.1
        Optimizer step size in latent-density units.
    filter_radius : float, default=0
        Physical density-filter radius in metres.
    projection_eta : float, default=0.5
        Threshold of the smooth Heaviside projection.
    projection_type : {"heaviside", "ssp", "identity"}, default="heaviside"
        Density projection applied after filtering. Use ``identity`` with a zero
        filter radius when supplying externally mapped physical densities.
    ssp_smoothing_radius : float, default=0.55
        Hammond SSP smoothing radius in density-grid cell units.
    beta_schedule : tuple, default=(1.0, 20.0)
        Initial and final projection sharpness.
    eps_min : float, default=1.0
        Relative permittivity represented by zero physical density.
    eps_max : float, default=12.0
        Relative permittivity represented by unit physical density.
    resolution : float
        Design-grid cell size in metres; required explicitly.
    fixed_structure_mask : array-like, optional
        Fixed high-permittivity context mask matching ``region_mask``. Supply it
        when the design raster is not on the simulation's uniform resolution.
    filter_type : str, default="conic"
        Spatial density-filter implementation.
    morphology_operation : str, default="openclose"
        Optional smooth morphology applied after filtering.
    morphology_smooth_tau : float, default=0.01
        Smooth min/max temperature used by morphology.
    material_min, material_max : Material or AnisotropicMedium, optional
        Design materials at zero and unit physical density. Either may be an
        anisotropic, dispersive medium (e.g. a tilted LiNbO3 crystal): its
        high-frequency tensor blends linearly with density and its poles fill
        the cell with volume fraction ``rho`` (or ``1 - rho``). When given,
        they replace ``eps_min``/``eps_max``, which are then set to each
        material's mean principal permittivity for fixed-structure detection
        and export. Design materials must be nonmagnetic and lossless apart
        from their poles; gradients use the autodiff backend on JAX.
    materials : sequence of Material or AnisotropicMedium, optional
        ``K >= 2`` design materials ``(m_0, ..., m_{K-1})``; the region picks
        one per cell. The density then has ``K - 1`` nested channels, shape
        ``(K - 1, *region_mask.shape)``. Channel ``k`` (1-based) is the share
        of material ``k`` or a later one among cells already past material
        ``k - 1``, so material ``k`` has volume fraction
        ``w_k = c_1 ... c_k (1 - c_{k+1})``. Each channel uses the same
        filter and projection, which drives every cell to one material.
        ``materials=(a, b)`` is identical to ``material_min=a,
        material_max=b``; pass one form or the other. ``m_0`` is the void
        (``fixed_void``, and the region background on export) and ``m_{K-1}``
        the solid (``fixed_solid``, and the filter context of fixed structures
        outside the region); ``eps_min``/``eps_max`` take their mean principal
        permittivities.

    Notes
    -----
    Optional ``fixed_solid`` and ``fixed_void`` boolean masks pin cells inside
    ``region_mask`` to physical density 1 and 0, including during export.
    With ``K > 2`` materials they pin every channel, selecting the last and the
    first material respectively.
    The region and fixed-structure masks are copied and made read-only. Evolving
    density and optimizer values live in :class:`TopologyState`.
    """

    design: Design
    region_mask: np.ndarray
    optimizer: str = "adam"
    learning_rate: float = 0.1
    filter_radius: float = 0.0
    projection_eta: float = 0.5
    projection_type: str = "heaviside"
    ssp_smoothing_radius: float = 0.55
    beta_schedule: tuple[float, float] = (1.0, 20.0)
    eps_min: float = 1.0
    eps_max: float = 12.0
    resolution: float | None = None
    filter_type: str = "conic"
    morphology_operation: str = "openclose"
    morphology_smooth_tau: float = 0.01
    material_min: Any = field(default=None, repr=False)
    material_max: Any = field(default=None, repr=False)
    materials: Any = field(default=None, repr=False)
    fixed_solid: Any = field(default=None, repr=False, compare=False)
    fixed_void: Any = field(default=None, repr=False, compare=False)
    fixed_structure_mask: Any = field(default=None, repr=False, compare=False)
    filter_radius_cells: int = field(init=False)

    def __post_init__(self):
        if self.resolution is None:
            raise ValueError("TopologySpec requires explicit `resolution` (meters).")
        resolution = float(self.resolution)
        if resolution <= 0:
            raise ValueError(f"resolution must be positive, got {resolution!r}")
        optimizer = str(self.optimizer).lower()
        if optimizer not in {"adam", "sgd"}:
            raise ValueError(
                f"Unknown optimizer {self.optimizer!r}. Supported: 'adam', 'sgd'"
            )
        projection_type = str(self.projection_type).lower()
        ssp_smoothing_radius = float(self.ssp_smoothing_radius)
        validate_projection_options(projection_type, ssp_smoothing_radius)
        mask = _readonly_array(self.region_mask, bool)
        solid, void = fixed_density_masks(self.fixed_solid, self.fixed_void, mask.shape)
        for pinned in (solid, void):
            if pinned is not None and np.any(pinned & ~mask):
                raise ValueError("Fixed density cells must lie inside region_mask.")
        object.__setattr__(self, "fixed_solid", solid)
        object.__setattr__(self, "fixed_void", void)
        materials = self.materials
        if materials is not None:
            materials = tuple(materials)
            if len(materials) < 2:
                raise ValueError("materials needs at least two design materials.")
            # dataclasses.replace() passes back the endpoints set below.
            endpoints = (
                (self.material_min, materials[0]),
                (self.material_max, materials[-1]),
            )
            if any(given is not None and given is not end for given, end in endpoints):
                raise ValueError(
                    "Pass materials or material_min/material_max, not both."
                )
        elif self.material_min is not None or self.material_max is not None:
            materials = (
                self.material_min or Material(float(self.eps_min)),
                self.material_max or Material(float(self.eps_max)),
            )
        if materials is not None:
            low, high = materials[0], materials[-1]
            object.__setattr__(self, "materials", materials)
            object.__setattr__(self, "material_min", low)
            object.__setattr__(self, "material_max", high)
            object.__setattr__(self, "eps_min", float(np.mean(low.epsilon_r[:3])))
            object.__setattr__(self, "eps_max", float(np.mean(high.epsilon_r[:3])))
        if self.fixed_structure_mask is None:
            background_eps = np.asarray(self.design.background.permittivity)
            if not self.design.structures and background_eps.ndim == 0:
                threshold = float(self.eps_min) + 0.9 * (
                    float(self.eps_max) - float(self.eps_min)
                )
                background_is_solid = float(background_eps) >= threshold
                fixed = np.full(mask.shape, background_is_solid, dtype=bool) & ~mask
            else:
                base_grid = self.design.rasterize(resolution)
                fixed = get_fixed_structure_mask(
                    base_grid, float(self.eps_min), float(self.eps_max), mask
                )
            if fixed.shape != mask.shape:
                raise ValueError(
                    "TopologySpec's design raster does not match region_mask; "
                    "provide fixed_structure_mask for a nonuniform simulation grid."
                )
        else:
            fixed = np.asarray(self.fixed_structure_mask, dtype=bool)
            if fixed.shape != mask.shape:
                raise ValueError("fixed_structure_mask must match region_mask shape.")
        object.__setattr__(self, "region_mask", mask)
        object.__setattr__(self, "optimizer", optimizer)
        object.__setattr__(self, "projection_type", projection_type)
        object.__setattr__(self, "ssp_smoothing_radius", ssp_smoothing_radius)
        object.__setattr__(self, "resolution", resolution)
        object.__setattr__(self, "beta_schedule", tuple(map(float, self.beta_schedule)))
        object.__setattr__(self, "fixed_structure_mask", _readonly_array(fixed, bool))
        object.__setattr__(
            self,
            "filter_radius_cells",
            int(round(float(self.filter_radius) / resolution)),
        )

    def initial_state(self, density: np.ndarray | None = None) -> TopologyState:
        """Create independent optimization state for this specification.

        Parameters
        ----------
        density : array-like, optional
            Initial latent density with shape :attr:`density_shape`. By
            default, optimizable cells start at 0.5 and other cells at zero.
        """
        if density is None:
            density = np.zeros(self.density_shape, dtype=float)
            density[..., self.region_mask] = 0.5
        elif np.shape(density) != self.density_shape:
            raise ValueError(
                f"density shape {np.shape(density)} does not match mask "
                f"shape {self.density_shape}"
            )
        return TopologyState(density)

    @property
    def num_materials(self) -> int:
        """Number of materials a design cell chooses among."""
        return 2 if self.materials is None else len(self.materials)

    @property
    def density_shape(self) -> tuple[int, ...]:
        """Latent and physical density shape.

        The region mask shape for two materials, otherwise ``K - 1`` nested
        channels ``(K - 1, *region_mask.shape)``.
        """
        return _density_shape(self.region_mask.shape, self.num_materials)

    def _transform(self, density, beta, *, options: dict | None = None):
        """Filter and project latent density into traced physical density.

        Every channel of a multi-material density uses the same transform.
        """
        import jax

        settings = self._transform_options if options is None else options
        transform = partial(transform_density, beta=beta, **settings)
        if self.num_materials > 2:
            return jax.vmap(transform)(density)
        return transform(density)

    def beta(self, step: int, total_steps: int) -> float:
        """Return the projection strength for a continuation step.

        Parameters
        ----------
        step : int
            Zero-based optimization step.
        total_steps : int
            Total number of continuation steps.
        """
        start, end = self.beta_schedule
        if total_steps <= 1:
            return end
        return start + step / (total_steps - 1) * (end - start)

    def physical_density(self, state: TopologyState, beta: float) -> np.ndarray:
        """Transform latent density into a detached physical density.

        Parameters
        ----------
        state : TopologyState
            Latent design density and optimizer state.
        beta : float
            Projection strength.
        """
        import jax.numpy as jnp

        density = self._transform(jnp.asarray(state.density), beta)
        return _readonly_array(density, float)

    @property
    def _transform_options(self) -> dict[str, Any]:
        """Use identical filter/projection settings for forward maps and VJPs."""
        return dict(
            mask=self.region_mask,
            eta=self.projection_eta,
            radius=self.filter_radius_cells,
            filter_type=self.filter_type,
            morphology_operation=self.morphology_operation,
            morphology_tau=self.morphology_smooth_tau,
            fixed_structure_mask=self.fixed_structure_mask,
            projection_type=self.projection_type,
            ssp_smoothing_radius=self.ssp_smoothing_radius,
            fixed_solid=self.fixed_solid,
            fixed_void=self.fixed_void,
        )

    def density_for_step(
        self, state: TopologyState, step: int, total_steps: int
    ) -> tuple[float, np.ndarray]:
        """Return continuation beta and physical density for an iteration.

        Parameters
        ----------
        state : TopologyState
            Current latent design state.
        step : int
            Zero-based optimization step.
        total_steps : int
            Total number of continuation steps.
        """
        beta = self.beta(step, total_steps)
        return beta, self.physical_density(state, beta)

    def apply_gradient(
        self, state: TopologyState, grad_eps: np.ndarray, beta: float
    ) -> tuple[TopologyState, float]:
        """Return state advanced by one gradient-ascent optimizer step.

        Parameters
        ----------
        state : TopologyState
            Current latent density and backend optimizer state.
        grad_eps : array-like
            Objective gradient with respect to field-grid permittivity.
        beta : float
            Projection strength used for the current physical density.
        """
        import jax.numpy as jnp

        if self.num_materials > 2:
            raise ValueError(
                "apply_gradient maps a scalar permittivity gradient; use "
                "apply_parameter_gradient for multi-material designs."
            )
        grad_eps = self.gradient_to_design_grid(grad_eps)
        grad_physical = grad_eps * (self.eps_max - self.eps_min)
        grad_param = compute_parameter_gradient_vjp(
            jnp.asarray(state.density),
            jnp.asarray(grad_physical),
            beta=beta,
            **self._transform_options,
        )
        return self.apply_parameter_gradient(state, grad_param)

    def apply_parameter_gradient(self, state: TopologyState, gradient):
        """Advance using a gradient already differentiated to latent density."""
        density, opt_state, change = self._update_parameters(
            self._optimizer(), state.density, state.optimizer_state, gradient
        )
        return replace(state, density=density, optimizer_state=opt_state), change

    def _update_parameters(self, optimizer, density, opt_state, gradient):
        import jax.numpy as jnp

        grad_param = jnp.asarray(gradient)
        if grad_param.shape != density.shape:
            raise ValueError("Parameter gradient must match the density shape.")
        grad_param = jnp.where(self.region_mask, grad_param, 0.0)
        if opt_state is None:
            opt_state = optimizer.init(jnp.asarray(density))
        updates, opt_state = optimizer.update(-grad_param, opt_state)
        update = np.asarray(updates)
        density = np.array(density, dtype=float, copy=True)
        np.add(density, update, where=self.region_mask, out=density)
        np.clip(density, 0.0, 1.0, out=density)
        return density, opt_state, float(np.max(np.abs(update)))

    def gradient_to_design_grid(self, grad_eps: np.ndarray) -> np.ndarray:
        """Collocate a field-grid permittivity gradient onto design cells.

        Parameters
        ----------
        grad_eps : array-like
            Permittivity gradient on the Yee/material field grid.
        """
        return fold_high_side_yee_padding_to_shape(grad_eps, self.region_mask.shape)

    def _optimizer(self):
        try:
            import optax
        except ImportError as exc:
            raise ImportError(
                "optax is required for optimization. Install with: pip install optax"
            ) from exc
        factory = optax.adam if self.optimizer == "adam" else optax.sgd
        return factory(learning_rate=self.learning_rate)


def compute_overlap_gradient(
    forward_fields_history,
    adjoint_fields_history,
    field_key="Ez",
    forward_start=0,
    adjoint_start=0,
):
    """
    Compute the gradient of the overlap integral with respect to epsilon.
    Gradient = Re(E_fwd * E_adj) integrated over time.
    """
    if len(forward_fields_history) == 0 or len(adjoint_fields_history) == 0:
        raise ValueError("Field histories must be non-empty.")

    fwd_hist = forward_fields_history[max(int(forward_start), 0) :]
    adj_hist = adjoint_fields_history[max(int(adjoint_start), 0) :]
    grad = np.zeros_like(forward_fields_history[0], dtype=float)
    reverse = reversed(adj_hist[: len(fwd_hist)])
    for forward, adjoint in zip(fwd_hist, reverse, strict=False):
        grad += forward * adjoint

    return grad


def fold_high_side_yee_padding_to_shape(
    grad: np.ndarray,
    target_shape: tuple[int, ...],
) -> np.ndarray:
    """Fold high-side Yee padding planes back onto a material-grid shape.

    Some full-Yee field components include the high boundary sample explicitly,
    so their field-derived gradients can be one element larger than the
    cell-centered material grid. Material sampling clips those high-side samples
    to the last material cell; this helper applies the corresponding adjoint by
    accumulating the high-side plane into the last target index.
    """

    out = np.asarray(grad, dtype=float)
    target_shape = tuple(map(int, target_shape))
    if out.ndim != len(target_shape):
        raise ValueError(
            f"Gradient ndim {out.ndim} does not match target ndim {len(target_shape)}."
        )

    for axis, target in enumerate(target_shape):
        size = out.shape[axis]
        if size == target:
            continue
        if size != target + 1:
            raise ValueError(
                "Cannot align gradient shape "
                f"{out.shape} to target shape {target_shape}: axis {axis} has "
                f"size {size}, expected {target} or {target + 1}."
            )

        planes = np.moveaxis(out, axis, 0)
        folded = planes[:target].copy()
        folded[-1] += planes[target]
        out = np.moveaxis(folded, 0, axis)

    return out


def create_optimization_mask(grid, region_structure):
    """
    Helper to create a boolean mask from a structure on a grid.
    Uses rasterization to ensure exact alignment with how structures are mapped to the grid.
    """
    # Create temp design to rasterize mask exactly as grid does
    temp_design = Design(
        width=grid.width, height=grid.height, material=Material(permittivity=1.0)
    )

    # Set to a distinct permittivity to detect it without mutating the input.
    marker = Material(permittivity=2.0)
    if not isinstance(region_structure, Structure):
        raise TypeError("Optimization regions must be canonical Structure objects.")
    temp_design += region_structure.with_material(marker)

    # Use the production Rust rasterizer so optimization masks follow the same
    # geometry classification as the solver material grid.
    temp_grid = temp_design.rasterize(resolution=grid.dx)

    # Mask is where permittivity > background
    # Use a safe threshold to include any partial fill
    return temp_grid.permittivity > 1.001


def get_fixed_structure_mask(grid, eps_min, eps_max, design_mask):
    """
    Identify fixed structures (waveguides) from the base permittivity grid.
    Returns boolean mask where fixed solid material exists outside design region.
    """
    threshold = eps_min + 0.9 * (eps_max - eps_min)
    return (grid.permittivity >= threshold) & ~design_mask
