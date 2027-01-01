"""Compile source specs into static packed source update specs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import singledispatch
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from beamz._region_array import RegionArray
from beamz.const import EPS_0, LIGHT_SPEED, MU_0
from beamz.constitutive import _fit_shape
from beamz.design.grid import RectilinearGrid
from beamz.devices._placement import _aperture_slice
from beamz.devices.modes.fields import AXES as _AXES
from beamz.devices.modes.fields import CYCLIC_AXES as _TRANSVERSE_AXES
from beamz.devices.modes.fields import SIGNED_AXES, _direction_sign
from beamz.lattice import (
    _FIELD_COMPONENTS,
    _TENSOR,
    _axis_index,
    canonical_component_2d,
    component_axis_offsets_3d,
    component_material_at,
    plane_axes_3d,
    public_component_2d,
)

from .mode_launch import (
    Mode2DLaunchPlan,
    Mode3DLaunchPlan,
    ModeLaunchPlan,
    _launch_amplitude_scale,
    plan_mode_source_launch,
)
from .planar_tfsf import compute_discrete_3d_phasor_residuals
from .specs import (
    CustomSource,
    Direction3D,
    FieldAxis3D,
    FieldProfile3D,
    GaussianBeamSource,
    GaussianSource,
    ModeSource,
    PlaneWaveSource,
)
from .time import (
    GaussianPulse,
    analytic_subband_waveforms,
    band_taper_weights,
    interpolate_time_signal,
    sample_source_waveforms,
    sample_tapered_mode_waveform,
    sample_waveform,
)

_analytic_subband_waveforms = analytic_subband_waveforms
_sample_waveform = sample_waveform


@dataclass(frozen=True)
class BatchedSlabGroup:
    """Stacked slab sources for a single (timing, component) group.

    Enables fori_loop-based application that keeps HLO size constant
    regardless of source count.
    """

    waveforms: jnp.ndarray | np.ndarray  # (n, total_steps)
    coeffs: jnp.ndarray | np.ndarray  # (n, *max_sizes)
    starts: jnp.ndarray | np.ndarray  # (n, ndim) int32
    starts_tuple: tuple[tuple[int, ...], ...]  # static starts for tiny-n fast paths
    max_sizes: tuple[int, ...]  # static — used for dynamic_slice
    n: int  # static — number of specs


def batch_slab_specs(
    specs: tuple[CompiledSourceSpec, ...],
    *,
    host: bool = False,
) -> tuple[BatchedSlabGroup | None, tuple[CompiledSourceSpec, ...]]:
    """Batch one exact slab shape and leave incompatible specs on the general path."""
    # Padded batch shapes would change JAX's clamped origin at domain edges.
    # Keep the largest group of one exact shape, breaking ties in source order.
    groups: dict[tuple[int, ...], list[CompiledSourceSpec]] = {}
    for spec in specs:
        if (
            spec.is_slab
            and spec.slab_starts is not None
            and spec.slab_sizes is not None
        ):
            groups.setdefault(spec.slab_sizes, []).append(spec)
    if not groups:
        return None, specs
    sizes, batch = max(groups.items(), key=lambda entry: len(entry[1]))
    selected = set(map(id, batch))
    starts = tuple(
        tuple(map(int, s.slab_starts)) for s in batch if s.slab_starts is not None
    )
    # Native sessions consume host buffers. Avoid compiling a device stack
    # for every slab shape only to immediately read the result back.
    xp = np if host else jnp
    group = BatchedSlabGroup(
        waveforms=xp.stack([s.waveform for s in batch]),
        coeffs=xp.stack([s.coeff for s in batch]),
        starts=xp.asarray(starts, dtype=xp.int32),
        starts_tuple=starts,
        max_sizes=sizes,
        n=len(batch),
    )
    return group, tuple(s for s in specs if id(s) not in selected)


@dataclass(frozen=True)
class CompiledSourceSpec:
    """Single packed source term consumed by compiled step kernels."""

    component: str
    timing: str  # "pre_e", "e", "h"
    index: tuple[Any, ...]
    coeff: jnp.ndarray
    waveform: jnp.ndarray
    is_slab: bool = False
    slab_starts: tuple[int, ...] | None = None
    slab_sizes: tuple[int, ...] | None = None
    source_index: int = -1
    launched_power: float | None = None


@dataclass(frozen=True, slots=True)
class SpatialFieldProfile:
    """One component of a lowered source, in field-update units."""

    component: str
    timing: str
    values: np.ndarray


@dataclass(frozen=True, slots=True)
class TemporalWaveform:
    """Sampled real drive and its optional analytic quadrature."""

    values: jnp.ndarray
    quadrature: jnp.ndarray | None = None


@dataclass(frozen=True, slots=True)
class SourceSupport:
    """Target cells for a spatial field profile."""

    index: tuple[Any, ...]
    target_shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class InjectionPlanEntry:
    """Normalized profile, waveform, and support for one field component."""

    profile: SpatialFieldProfile
    waveform: TemporalWaveform
    support: SourceSupport
    launched_power: float | None = None


@dataclass(frozen=True, slots=True)
class CompiledInjectionPlan:
    """Source-independent injection plan produced by every source lowerer."""

    entries: tuple[InjectionPlanEntry, ...]


@dataclass(frozen=True, slots=True)
class SourceLoweringContext:
    fields: Any
    resolution: float
    dt: float
    t0: float
    num_steps: int
    total_steps: int
    domain: Any | None = None
    grid: Any | None = None

    def waveform(
        self, source, offset=0.0, *, taper=None, analytic=True, dtype=jnp.float32
    ):
        """Use the segment clock and full program length for every drive."""
        clock: dict[str, Any] = dict(t0=self.t0, dt=self.dt, num_steps=self.total_steps)
        if taper is None:
            shift = (lambda time, _dt: time + offset) if offset else None
            values, quadrature = sample_source_waveforms(
                source, offset_fn=shift, **clock
            )
        else:
            _, values, quadrature = sample_tapered_mode_waveform(
                source, taper, half_step=bool(offset), **clock
            )
        return TemporalWaveform(
            jnp.asarray(values, dtype),
            jnp.asarray(quadrature, dtype) if analytic else None,
        )

    def entry(
        self,
        component,
        timing,
        index,
        values,
        waveform,
        power=None,
        *,
        target_shape=None,
    ):
        if target_shape is None:
            target_shape = tuple(getattr(self.fields, component).shape)
        return InjectionPlanEntry(
            SpatialFieldProfile(component, timing, np.asarray(values)),
            waveform,
            SourceSupport(index, target_shape),
            power,
        )

    def current(
        self,
        component,
        timing,
        index,
        density,
        waveform,
        *,
        spacing=1.0,
        material=None,
        power=None,
    ):
        """Convert volume or surface current to the matching Yee update units."""
        if material is None:
            material = component_material_at(self.fields, component, index)
        constant = MU_0 if component.startswith("H") else EPS_0
        values = (
            np.asarray(density) * self.dt / (constant * np.asarray(material) * spacing)
        )
        return self.entry(component, timing, index, values, waveform, power)


@singledispatch
def lower_source(source: object, ctx: SourceLoweringContext) -> CompiledInjectionPlan:
    del ctx
    raise TypeError(
        f"Unsupported source object {type(source).__name__!s}. "
        "Pass a built-in source or CustomSource."
    )


@lower_source.register
def _lower_custom_source(
    source: CustomSource, ctx: SourceLoweringContext
) -> CompiledInjectionPlan:
    component = source.component
    coeff = source.coeff
    target_shape = source.target_shape
    if ctx.domain is not None and not bool(ctx.domain.is_3d):
        polarization = ctx.domain.polarization_2d
        canonical = canonical_component_2d(component, ctx.domain.plane_2d, polarization)
        if canonical is None:
            raise ValueError(
                f"2D plane {ctx.domain.plane_2d!r} does not support {component!r}; "
                f"only {polarization.upper()}z components are active."
            )
        _, sign = public_component_2d(canonical, ctx.domain.plane_2d, polarization)
        component = canonical
        coeff = sign * np.asarray(coeff)
        target_shape = tuple(getattr(ctx.fields, canonical).shape)
    dtype = jnp.complex64 if np.iscomplexobj(source.waveform) else jnp.float32
    wave = TemporalWaveform(jnp.asarray(source.waveform, dtype=dtype))
    entry = ctx.entry(
        component, source.timing, source.index, coeff, wave, target_shape=target_shape
    )
    return CompiledInjectionPlan((entry,))


def _as_slab_spec(
    entry: InjectionPlanEntry, coeff: Any, waveform: jnp.ndarray, source_index: int
) -> CompiledSourceSpec:
    index = entry.support.index
    shape = entry.support.target_shape
    profile = entry.profile
    values = np.asarray(
        coeff, dtype=np.complex64 if np.iscomplexobj(coeff) else np.float32
    )
    starts, sizes = [], []
    if len(index) == len(shape):
        for size, key in zip(shape, index, strict=True):
            if isinstance(key, slice):
                lo, hi, step = key.indices(size)
                if step != 1:
                    break
            elif isinstance(key, (int, np.integer)) and -size <= int(key) < size:
                lo = int(key) % size
                hi = lo + 1
            else:
                break
            starts.append(lo)
            sizes.append(hi - lo)
    slab = len(starts) == len(shape) == len(index) and values.size == int(
        np.prod(sizes)
    )
    return CompiledSourceSpec(
        profile.component,
        profile.timing,
        index,
        jax.device_put(values.reshape(sizes) if slab else values),
        waveform,
        is_slab=slab,
        slab_starts=tuple(starts) if slab else None,
        slab_sizes=tuple(sizes) if slab else None,
        source_index=source_index,
        launched_power=entry.launched_power,
    )


def _compile_injection_plan(
    plan: CompiledInjectionPlan,
    *,
    source_index: int = -1,
    imag_tol: float = 1e-30,
    complex_fields: bool = False,
) -> tuple[CompiledSourceSpec, ...]:
    specs = []
    for entry in plan.entries:
        values = np.asarray(entry.profile.values, dtype=np.complex128)
        wave = entry.waveform.values
        quad = entry.waveform.quadrature
        if complex_fields:
            combined = wave if quad is None else wave - 1j * quad
            specs.append(_as_slab_spec(entry, values, combined, source_index))
        else:
            specs.append(_as_slab_spec(entry, values.real, wave, source_index))
            if quad is not None and np.max(np.abs(values.imag), initial=0) > float(
                imag_tol
            ):
                specs.append(_as_slab_spec(entry, -values.imag, quad, source_index))
    return tuple(specs)


def _match_shape(profile: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    profile = np.asarray(profile)
    if profile.ndim != len(target_shape):
        return np.zeros(target_shape, dtype=profile.dtype)
    return _fit_shape(profile, target_shape, np, 0)


def compile_source_specs(
    source_specs: tuple[object, ...],
    fields,
    dt: float,
    resolution: float,
    num_steps: int,
    t0: float,
    total_steps: int,
    domain=None,
    grid=None,
) -> tuple[CompiledSourceSpec, ...]:
    """Compile immutable source request objects into packed update specs."""
    ctx = SourceLoweringContext(
        fields, resolution, dt, t0, num_steps, total_steps, domain, grid
    )
    return tuple(
        spec
        for i, source in enumerate(source_specs)
        for spec in _compile_injection_plan(
            lower_source(source, ctx),
            source_index=i,
            complex_fields=jnp.iscomplexobj(fields.Ex),
        )
    )


def _validate_plane_wave_background(source, ctx, component, index, *, active=None):
    """Check the material on the active Yee support of a plane-wave current."""
    target = getattr(ctx.fields, component)
    if active is None:
        active = np.ones(target[index].shape, dtype=bool)
    elif not np.any(active):
        return

    def selected(value):
        # Slice lazy Yee material before converting the active sheet to NumPy.
        if not isinstance(value, RegionArray):
            value = np.asarray(value)
        return np.broadcast_to(
            value if value.ndim == 0 else value[index], active.shape
        )[active]

    if component.startswith("E"):
        conductivity = selected(getattr(ctx.fields, "sig_" + component[-1]))
        dispersive = any(
            component in supports and np.any(selected(supports[component]) > 1e-7)
            for _, supports in ctx.fields.material_grid.dispersion
        )
        for interface in ctx.fields.material_grid.dispersion_interfaces:
            if interface.component != component:
                continue
            coordinates = np.unravel_index(interface.indices, target.shape)
            inside = np.ones(len(interface.indices), dtype=bool)
            local = []
            for coordinate, item, size in zip(
                coordinates, index, target.shape, strict=True
            ):
                start, stop, step = item.indices(size)
                position, remainder = np.divmod(coordinate - start, step)
                inside &= (position >= 0) & (coordinate < stop) & (remainder == 0)
                local.append(position)
            if np.any(active[tuple(position[inside] for position in local)]):
                dispersive = True
                break
        if np.any(conductivity != 0) or dispersive:
            raise ValueError(
                "Plane-wave injection sheet must be in a lossless nondispersive background."
            )
    material = np.asarray(component_material_at(ctx.fields, component, index))
    expected = 1.0 if component.startswith("H") else source.background_index**2
    if not np.allclose(
        np.broadcast_to(material, active.shape)[active], expected, rtol=1e-5, atol=1e-6
    ):
        raise ValueError(
            "Plane-wave injection sheet must be in the homogeneous background."
        )
    return material


@lower_source.register
def _lower_plane_wave_source(source: PlaneWaveSource, ctx: SourceLoweringContext):
    """Normal-incidence TF/SF sheet with physical primal/dual spacings.

    On rectilinear meshes the aperture must span the transverse domain. The
    incident E and H waveforms are evaluated at their own Yee positions and
    times; no single-frequency phase approximation is used.
    """
    oblique = any(source.transverse_wavevector)
    if not oblique and not _source_requires_rectilinear_operator(ctx):
        plan = _lower_gaussian_beam_source(source, ctx)
        for entry in plan.entries:
            _validate_plane_wave_background(
                source,
                ctx,
                entry.profile.component,
                entry.support.index,
                active=np.abs(entry.profile.values) > 1e-30,
            )
        return plan
    from .bloch import lower_bloch_plane_wave

    return lower_bloch_plane_wave(source, ctx)


@lower_source.register
def _lower_gaussian_beam_source(
    source: GaussianBeamSource, ctx: SourceLoweringContext
) -> CompiledInjectionPlan:
    grid = ctx.grid if _source_requires_rectilinear_operator(ctx) else None
    waveform = ctx.waveform(source.source_time)
    profile = gaussian_beam_field_profile(
        source, ctx.fields, resolution=ctx.resolution, grid=grid
    )
    return _field_profile_injection_plan(
        profile,
        waveform,
        ctx,
        max_shift=source.max_shift,
        launched_power=float(source.power),
    )


@lower_source.register
def _lower_gaussian_source(
    source: GaussianSource, ctx: SourceLoweringContext
) -> CompiledInjectionPlan:
    is_3d = ctx.fields.permittivity.ndim == 3
    is_te = not is_3d and ctx.domain is not None and ctx.domain.polarization_2d == "te"
    component = "Hz" if is_te else "Ez"
    target = getattr(ctx.fields, component)
    index, profile = gaussian_spatial_profile(
        source,
        ez_shape=target.shape,
        resolution=ctx.resolution,
        is_3d=is_3d,
        plane_2d=getattr(ctx.fields, "plane_2d", None),
        component=component,
        grid=ctx.grid,
    )
    times = ctx.t0 + np.arange(ctx.total_steps) * ctx.dt + 0.5 * ctx.dt
    signal = () if source.signal is None else source.signal
    samples = interpolate_time_signal(signal, times, ctx.dt)
    waveform = TemporalWaveform(jnp.asarray(samples, dtype=jnp.float32))
    timing = "h" if is_te else "pre_e"
    entry = ctx.current(component, timing, index, -np.asarray(profile), waveform)
    return CompiledInjectionPlan((entry,))


@lower_source.register
def _lower_mode_source(
    source: ModeSource, ctx: SourceLoweringContext
) -> CompiledInjectionPlan:
    from beamz.design.material_views import fields_at_frequency

    options = {"grid": ctx.grid} if ctx.grid is not None else {}

    def launch(profile: ModeSource) -> ModeLaunchPlan:
        fields = fields_at_frequency(ctx.fields, profile.frequency, source)
        return plan_mode_source_launch(
            profile, fields, resolution=ctx.resolution, dt=ctx.dt, **options
        )

    frequencies = (
        source.profile_frequencies() if ctx.fields.permittivity.ndim == 3 else ()
    )
    if len(frequencies) <= 1:
        plan = launch(source)
        offset = 0.0 if hasattr(plan, "residuals") else 0.5 * ctx.dt
        waveform = ctx.waveform(source.source_time, offset, taper=source.band_taper)
        return _mode_launch_injection_plan(plan, waveform, ctx)

    # Partition the analytic signal across independently solved profile frequencies.
    sampled = ctx.waveform(source.source_time)
    analytic = np.asarray(sampled.values, float) + 1j * np.asarray(
        sampled.quadrature, float
    )
    taper = None
    if source.band_taper is not None:
        times = ctx.t0 + np.arange(analytic.size, dtype=np.float64) * ctx.dt
        taper = band_taper_weights(times, source.band_taper)
    nodes, subbands = analytic_subband_waveforms(
        analytic,
        dt=ctx.dt,
        profile_frequencies=frequencies,
        taper=taper,
        finite_pulse=isinstance(source.source_time, GaussianPulse),
    )
    entries = []
    single_mode = replace(source.mode_spec, num_freqs=1)
    for frequency, signal in zip(nodes, subbands, strict=True):
        profile = source.updated_copy(
            source_time=replace(source.source_time, freq0=float(frequency)),
            mode_spec=single_mode,
            band_taper=None,
        )
        plan = launch(profile)
        if isinstance(plan, Mode3DLaunchPlan):
            scale = _profile_launch_scale(plan)
            if scale != plan.launch_amplitude_scale:
                plan = replace(plan, launch_amplitude_scale=scale)
        temporal = TemporalWaveform(
            jnp.asarray(signal.real, jnp.float32), jnp.asarray(signal.imag, jnp.float32)
        )
        entries.extend(_mode_launch_injection_plan(plan, temporal, ctx).entries)
    return CompiledInjectionPlan(tuple(entries))


def _profile_launch_scale(plan, normalize=True):
    scale = float(getattr(plan, "launch_amplitude_scale", 1.0) or 1.0)
    ratio = getattr(plan, "launch_power_ratio", None) if normalize else None
    return _launch_amplitude_scale(ratio, fallback=scale)


def _mode_launch_injection_plan(
    plan: ModeLaunchPlan,
    waveform: TemporalWaveform,
    ctx: SourceLoweringContext,
) -> CompiledInjectionPlan:
    if not isinstance(plan, Mode2DLaunchPlan):
        if not hasattr(plan, "residuals"):
            raise TypeError(f"Unsupported mode launch plan {type(plan).__name__}.")
        launch_scale = _profile_launch_scale(plan, normalize=False)
        power = getattr(plan, "launched_power", None)
        return _residual_injections(plan.residuals, waveform, ctx, power, launch_scale)

    spacing = float(plan.normal_spacing or ctx.resolution)
    materials = getattr(ctx.fields, "material_grid", None)
    magnetic = getattr(materials, "magnetic_tensors", None)

    def current(entry):
        component, index = entry.component, entry.index
        material = None
        if magnetic and component.startswith("H"):
            # Propagation maps H increments through the packed support
            # tensor, not the scalar-mean permeability. Ports reject
            # in-plane coupling, so its diagonal is the local inverse.
            tensor = np.asarray(magnetic[_TENSOR[component]])
            material = tensor[min(_axis_index(component), tensor.shape[0] - 1)][index]
        shape = np.shape(getattr(ctx.fields, component)[index])
        density = _match_shape(entry.profile, shape)
        return ctx.current(
            component,
            entry.timing,
            index,
            density,
            waveform,
            spacing=spacing,
            material=material,
        )

    return CompiledInjectionPlan(tuple(map(current, plan.entries)))


def _residual_injections(
    residuals: tuple,
    waveform: TemporalWaveform,
    ctx: SourceLoweringContext,
    power: float | None,
    scale: float | None = None,
) -> CompiledInjectionPlan:
    """Bind mode and field-profile residuals to their actual Yee supports."""
    entries = []
    for item in residuals:
        values = np.asarray(item.residual, dtype=np.complex128)
        if scale is not None:
            values = values * scale
        entries.append(
            ctx.entry(item.component, item.timing, item.index, values, waveform, power)
        )
    return CompiledInjectionPlan(tuple(entries))


def gaussian_spatial_profile(
    source,
    *,
    ez_shape,
    resolution: float,
    is_3d: bool,
    plane_2d=None,
    component: str = "Ez",
    grid=None,
):
    """Compute a Gaussian source profile from semantic source data."""
    axes = "zyx" if is_3d else "yx"
    positions = source.position if is_3d else source.position[:2]
    slices, squared = [], []
    # Each squared distance is separable. Keep vectors sparse until the sum,
    # in the original x-first (uniform) or storage (rectilinear) order.
    if grid is None:
        radius = int(np.ceil(4 * (source.width / resolution)))
        offset = 0.0 if not is_3d and plane_2d == "xy" else 0.5
    else:
        offsets = component_axis_offsets_3d(component)
    for d, (axis, center) in enumerate(zip(axes, reversed(positions), strict=True)):
        if grid is None:
            size = ez_shape[d]
            cell = int(round(center / resolution))
            start, stop = max(0, cell - radius), min(size, cell + radius + 1)
            samples = (jnp.arange(start, stop) + offset) * resolution
        else:
            values = _sample_axis(grid, axis, offsets[axis], slice(None), resolution)
            distance = np.abs(np.asarray(values) - center)
            active = np.flatnonzero(distance <= 4.0 * source.width)
            if active.size:
                start, stop = int(active[0]), int(active[-1] + 1)
            else:
                start = int(np.argmin(distance))
                stop = start + 1
            samples = jnp.asarray(values[start:stop])
        slices.append(slice(start, stop))
        squared.append((samples - center) ** 2)
    distances = jnp.meshgrid(*squared, indexing="ij", sparse=True)
    distance_sq = sum(reversed(distances) if grid is None else distances)
    return tuple(slices), jnp.exp(-distance_sq / (2 * source.width**2))


def _source_requires_rectilinear_operator(ctx: SourceLoweringContext) -> bool:
    if ctx.grid is None:
        return False
    axes = _AXES if ctx.fields.permittivity.ndim == 3 else _AXES[:2]
    return ctx.grid.metric_kind_for(axes) != "isotropic_uniform"


_BEAM_BASIS = {
    normal: np.eye(3)[["xyz".index(axis) for axis in (normal, *axes)]]
    for normal, axes in _TRANSVERSE_AXES.items()
}


def gaussian_beam_wavelength(source) -> float:
    if source.wavelength is not None:
        return float(source.wavelength)
    freq0 = getattr(source.source_time, "freq0", None)
    if freq0 is None or not np.isfinite(float(freq0)) or float(freq0) <= 0.0:
        raise ValueError(
            "GaussianBeamSource requires wavelength=... or a positive source_time.freq0."
        )
    return float(LIGHT_SPEED / float(freq0))


def gaussian_beam_waist_radius(source) -> float:
    if source.waist_radius is not None:
        return float(source.waist_radius)
    values = np.asarray(source.size, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("GaussianBeamSource size must not be empty.")
    # A 3D plane has a zero normal extent. Only its transverse spans set the waist.
    if values.size == 3 and np.count_nonzero(values) == 2:
        values = values[values != 0]
    return 0.25 * float(np.min(values))


def gaussian_beam_field_profile(
    source, fields, *, resolution: float, grid: RectilinearGrid | None = None
) -> FieldProfile3D:
    shape = fields.permittivity.shape
    if len(shape) != 3:
        raise ValueError("GaussianBeamSource currently supports 3D simulations only.")
    return GaussianBeamProfile(
        center=source.center,
        size=source.size,
        direction=source.direction,
        angle_theta=source.angle_theta,
        angle_phi=source.angle_phi,
        pol_angle=source.pol_angle,
        waist_radius=gaussian_beam_waist_radius(source),
        waist_distance=source.waist_distance,
        wavelength=gaussian_beam_wavelength(source),
        background_index=source.background_index,
        power=source.power,
    ).field_profile(
        resolution=float(resolution), grid_shape=tuple(map(int, shape)), grid=grid
    )


def _parse_direction(direction: str) -> tuple[FieldAxis3D, float]:
    if direction not in SIGNED_AXES:
        raise ValueError(f"Unsupported Gaussian beam direction {direction!r}.")
    return cast(FieldAxis3D, direction[1]), _direction_sign(direction)


def _normalize(vector: np.ndarray, *, name: str) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if not 1e-30 < norm < np.inf:
        raise ValueError(f"{name} must have non-zero finite norm.")
    return vector / norm


def _sample_axis(grid, axis, offset, index, resolution) -> np.ndarray:
    """Select physical Yee samples without allocating a uniform domain axis."""
    if grid is not None:
        return (grid.centers(axis) if offset else grid.axis_edges(axis))[index]
    points = np.arange(index.start, index.stop) if isinstance(index, slice) else index
    return np.asarray((points + offset) * resolution)


def _beam_distance_squared(displacement, direction):
    """Squared distance from the beam axis, using sparse Cartesian coordinates."""
    return sum(
        (
            direction[first] * displacement[second]
            - direction[second] * displacement[first]
        )
        ** 2
        for first, second in ((0, 1), (1, 2), (2, 0))
    )


@dataclass(frozen=True)
class GaussianBeamProfile:
    """Generate a Gaussian beam as a prepared planar ``FieldProfile3D``."""

    center: tuple[float, float, float]
    size: float | tuple[float, float] | tuple[float, float, float]
    direction: Direction3D
    angle_theta: float
    angle_phi: float
    pol_angle: float
    waist_radius: float
    waist_distance: float
    wavelength: float
    background_index: float = 1.0
    power: float = 1.0

    def __post_init__(self):
        self._center_xyz()
        for name in (
            "angle_theta",
            "angle_phi",
            "pol_angle",
            "waist_distance",
            "wavelength",
            "background_index",
            "power",
            "waist_radius",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) and not (
                name == "waist_radius" and value == np.inf
            ):
                raise ValueError(f"{name} must be finite.")
            if (
                name in ("waist_radius", "wavelength", "background_index")
                and value <= 0
            ):
                raise ValueError(f"{name} must be positive.")
        if float(self.power) < 0.0:
            raise ValueError("power must be non-negative.")
        _parse_direction(self.direction)
        self._transverse_extents()

    def _center_xyz(self) -> dict[FieldAxis3D, float]:
        values = np.asarray(self.center, dtype=float).reshape(-1)
        if values.size != 3:
            raise ValueError("center must contain exactly three values.")
        if not np.all(np.isfinite(values)):
            raise ValueError("center must contain finite values.")
        return dict(zip(_AXES, map(float, values), strict=True))

    @property
    def axis(self) -> FieldAxis3D:
        return _parse_direction(self.direction)[0]

    @property
    def direction_sign(self) -> float:
        return _parse_direction(self.direction)[1]

    @property
    def omega(self) -> float:
        return float(2.0 * np.pi * LIGHT_SPEED / float(self.wavelength))

    @property
    def medium_wavenumber(self) -> float:
        return float(2.0 * np.pi * float(self.background_index) / self.wavelength)

    def propagation_unit_vector(self) -> np.ndarray:
        normal, t1, t2 = _BEAM_BASIS[self.axis]
        normal = self.direction_sign * normal
        theta = float(self.angle_theta)
        phi = float(self.angle_phi)
        return _normalize(
            np.cos(theta) * normal
            + np.sin(theta) * (np.cos(phi) * t1 + np.sin(phi) * t2),
            name="propagation direction",
        )

    def propagation_vector(self) -> np.ndarray:
        return self.medium_wavenumber * self.propagation_unit_vector()

    def electric_unit_vector(self) -> np.ndarray:
        _, t1, t2 = _BEAM_BASIS[self.axis]
        seed = np.cos(float(self.pol_angle)) * t1 + np.sin(float(self.pol_angle)) * t2
        k_hat = self.propagation_unit_vector()
        projected = seed - float(np.dot(seed, k_hat)) * k_hat
        if float(np.linalg.norm(projected)) <= 1e-12:
            projected = np.cross(k_hat, t1)
        return _normalize(projected, name="electric polarization")

    def magnetic_unit_vector(self) -> np.ndarray:
        return _normalize(
            np.cross(self.propagation_unit_vector(), self.electric_unit_vector()),
            name="magnetic polarization",
        )

    def field_profile(
        self,
        *,
        resolution: float,
        grid_shape: tuple[int, ...],
        grid: RectilinearGrid | None = None,
    ) -> FieldProfile3D:
        """Sample the Gaussian beam on a Yee source plane."""
        resolution = float(resolution)
        if not np.isfinite(resolution) or resolution <= 0.0:
            raise ValueError("resolution must be positive and finite.")
        if len(tuple(grid_shape)) != 3:
            raise ValueError("grid_shape must be a 3D cell shape in (z, y, x) order.")
        grid_shape = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
        if any(v <= 1 for v in grid_shape):
            raise ValueError("grid_shape dimensions must be greater than one.")
        if grid is not None and grid.shape_zyx != grid_shape:
            raise ValueError("Gaussian beam grid and field shape must match.")

        axis = self.axis
        center = self._center_xyz()
        aperture = self._transverse_slices(resolution, grid_shape, grid=grid)
        normal = _AXES.index(axis)
        k_hat = self.propagation_unit_vector()
        normal_cosine = float(k_hat[normal])
        electric = self.electric_unit_vector()
        transverse = np.cross(k_hat, electric)
        magnetic = float(self.background_index) / np.sqrt(MU_0 / EPS_0) * transverse
        envelope = self._envelope(k_hat)
        amplitude = self._power_amplitude_scale(
            resolution, aperture, grid=grid, k_normal_abs=abs(normal_cosine)
        )

        # Every Yee component uses one of two sample locations per axis.
        row, _ = plane_axes_3d(axis)
        samples = {}
        for name, count in zip(_AXES[::-1], grid_shape, strict=True):
            for offset in (0.0, 0.5):
                last = count - int(bool(offset))
                if name != axis:
                    index = aperture[name]
                    if self.waist_radius == np.inf and index.stop == count:
                        index = slice(index.start, last + 1)
                elif grid is None:
                    nearest = round(center[name] / resolution - offset)
                    index = max(0, min(nearest, last))
                else:
                    coordinates = _sample_axis(
                        grid, name, offset, slice(None), resolution
                    )
                    index = int(np.argmin(abs(coordinates - center[name])))
                points = _sample_axis(grid, name, offset, index, resolution)
                if name == row:
                    points = points[:, None]
                samples[name, offset] = index, points - center[name]

        components, indices = {}, {}
        factors = (*electric, *magnetic)
        for component, factor in zip(_FIELD_COMPONENTS, factors, strict=True):
            offsets = component_axis_offsets_3d(component)
            x, y, z = (samples[a, offsets[a]] for a in _AXES)
            indices[component] = (z[0], y[0], x[0])
            if self.angle_theta == 0.0 and self.waist_radius == np.inf:
                # A normally incident plane wave is constant over the aperture.
                shape = np.broadcast_shapes(x[1].shape, y[1].shape, z[1].shape)
                value = np.ones((), dtype=np.complex128) * (amplitude * float(factor))
                components[component] = np.broadcast_to(value, shape)
            else:
                values = envelope([x[1], y[1], z[1]])
                values *= amplitude * float(factor)
                components[component] = values

        return FieldProfile3D(
            components,
            indices,
            axis,
            self.direction_sign,
            self.omega,
            self.medium_wavenumber * normal_cosine,
            center[axis],
            center[axis],
            grid,
        )

    def _transverse_extents(self) -> tuple[float, float]:
        values = np.asarray(self.size, dtype=np.float64).reshape(-1)
        if values.size == 3:
            values = values[["xyz".index(axis) for axis in _TRANSVERSE_AXES[self.axis]]]
        if values.size not in (1, 2):
            raise ValueError("size must be a scalar, 2-tuple, or 3-tuple.")
        out = float(values[0]), float(values[-1])
        if any((not np.isfinite(v)) or v <= 0.0 for v in out):
            raise ValueError("size extents must be positive finite values.")
        return out

    def _transverse_slices(
        self,
        resolution: float,
        grid_shape: tuple[int, int, int],
        *,
        grid: RectilinearGrid | None = None,
    ) -> dict[FieldAxis3D, slice]:
        center = self._center_xyz()
        axes = _TRANSVERSE_AXES[self.axis]
        return {
            a: _aperture_slice(
                center[a],
                span,
                grid_shape["zyx".index(a)],
                resolution,
                None if grid is None else grid.axis_edges(a),
            )
            for a, span in zip(axes, self._transverse_extents(), strict=True)
        }

    def _envelope(
        self, direction: np.ndarray
    ) -> Callable[[list[np.ndarray]], np.ndarray]:
        """Resolve the beam frame once for all six staggered component grids."""
        first, second = map(_AXES.index, _TRANSVERSE_AXES[self.axis])
        radius, curvature, gouy = self._beam_radius_curvature_gouy()
        coefficient = complex(
            -1.0 / max(radius**2, 1e-300), -self.medium_wavenumber / (2 * curvature)
        )
        if self.angle_theta == 0.0:
            # At normal incidence the two transverse exponentials are separable.
            return lambda points: (
                np.exp(coefficient * points[first] ** 2 + 1j * gouy)
                * np.exp(coefficient * points[second] ** 2)
            )

        wave = self.medium_wavenumber * direction

        def oblique(points):
            rho2 = _beam_distance_squared(points, direction)
            # Axial phase is applied later, when the sheet is extended.
            phase = gouy - wave[first] * points[first] - wave[second] * points[second]
            return np.exp(coefficient * rho2 + 1j * phase)

        return oblique

    def _beam_radius_curvature_gouy(self) -> tuple[float, float, float]:
        waist = float(self.waist_radius)
        if waist == np.inf:
            return np.inf, np.inf, 0.0
        wavelength_medium = float(self.wavelength) / float(self.background_index)
        rayleigh = np.pi * waist**2 / wavelength_medium
        z = float(self.waist_distance)
        radius = waist * np.sqrt(1.0 + (z / rayleigh) ** 2)
        curvature = np.inf if abs(z) <= 1e-30 else z * (1.0 + (rayleigh / z) ** 2)
        gouy = float(np.arctan2(z, rayleigh))
        return float(radius), float(curvature), gouy

    def _power_amplitude_scale(
        self,
        resolution: float,
        transverse_slices: Mapping[FieldAxis3D, slice],
        *,
        k_normal_abs: float,
        grid: RectilinearGrid | None = None,
    ) -> float:
        if float(self.power) == 0.0:
            return 0.0
        center = self._center_xyz()
        points = [np.asarray(0.0)] * 3
        area = resolution**2
        for dimension, axis in enumerate(_TRANSVERSE_AXES[self.axis]):
            span = transverse_slices[axis]
            offsets = _sample_axis(grid, axis, 0.5, span, resolution) - center[axis]
            points[_AXES.index(axis)] = offsets[:, None] if dimension == 0 else offsets
            if grid is not None:
                widths = grid.cell_widths(axis)[span]
                area = widths[:, None] if dimension == 0 else area * widths
        rho2 = _beam_distance_squared(points, self.propagation_unit_vector())
        radius, _, _ = self._beam_radius_curvature_gouy()
        envelope2 = np.exp(-2.0 * rho2 / max(radius**2, 1e-300))
        impedance = np.sqrt(MU_0 / EPS_0) / float(self.background_index)
        flux = 0.5 * max(k_normal_abs, 1e-30) / impedance * np.sum(envelope2 * area)
        if not 1e-300 < flux < np.inf:
            return 0.0
        return float(np.sqrt(float(self.power) / flux))


def scale_field_profile(profile: FieldProfile3D, power: float) -> FieldProfile3D:
    if not isinstance(profile, FieldProfile3D):
        raise TypeError("profile must be a FieldProfile3D instance")
    power = float(power)
    if not np.isfinite(power) or power < 0.0:
        raise ValueError(
            f"Custom field profile source power must be non-negative, got {power!r}."
        )
    if power == 1.0:
        return profile
    scale = float(np.sqrt(power))
    return replace(
        profile,
        components={
            name: np.asarray(value, dtype=np.complex128) * scale
            for name, value in profile.components.items()
        },
    )


def field_profile_phasor_residuals(
    profile: FieldProfile3D,
    fields,
    *,
    dt: float,
    resolution: float,
    max_shift: int = 1,
):
    return compute_discrete_3d_phasor_residuals(
        profile,
        fields,
        resolution=float(resolution),
        max_shift=max(1, int(max_shift)),
        dt=float(dt),
    )


def _field_profile_injection_plan(
    profile: FieldProfile3D,
    waveform: TemporalWaveform,
    ctx: SourceLoweringContext,
    *,
    max_shift: int = 1,
    power: float = 1.0,
    launched_power: float | None = None,
) -> CompiledInjectionPlan:
    residuals = field_profile_phasor_residuals(
        scale_field_profile(profile, power),
        ctx.fields,
        dt=ctx.dt,
        resolution=ctx.resolution,
        max_shift=max_shift,
    )
    return _residual_injections(residuals, waveform, ctx, launched_power)
