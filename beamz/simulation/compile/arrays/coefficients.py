"""Build and compact Yee update coefficients for the selected material grid."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

import beamz.simulation.compile.physics.kernels as ops
from beamz import _region_array
from beamz.design.discretization import MaterialGrid
from beamz.simulation.compile.arrays import region_materials
from beamz.simulation.model import (
    CompiledGrid,
    RunConfig,
    SimulationRequest,
    UpdateCoefficients,
)


def _elide_zero_conductivity_grid(value):
    """Return a scalar zero when a conductivity-like grid is identically zero."""

    # Zero padding/disabled state explicitly so non-physical cells cannot inject
    # energy.
    if (
        isinstance(value, _region_array.RegionArray) or np.size(value)
    ) and not _region_array.any_nonzero(value):
        return jnp.asarray(0, dtype=getattr(value, "dtype", jnp.float32))
    return value


def _elide_uniform_grid(value, *, compact=False):
    """Represent an exactly uniform CUDA coefficient with one scalar value."""

    first = _region_array.uniform_value(value)
    if first is None:
        return (
            _region_array.broadcast_base(value)
            if compact and isinstance(value, np.ndarray)
            else value
        )
    return jnp.asarray(first, dtype=value.dtype)


def _permeable_h_coefficients(
    sigma: Any = "",
    mu: Any = "",
    dt: float = 0.0,
    precompute: Any = ops.precompute_h_update_coefficients,
) -> tuple[Any, Any]:
    mu = _elide_uniform_grid(mu)
    if mu.ndim == 0 and float(np.asarray(mu)) == 1:
        return precompute(sigma, dt)
    if (
        isinstance(mu, _region_array.RegionArray)
        or isinstance(sigma, _region_array.RegionArray)
        or isinstance(mu, np.ndarray)
        and 0 in mu.strides
    ):
        shape = mu.shape if mu.ndim else sigma.shape
        base = np.asarray(ops.precompute_h_update_coefficients(np.float32(0), dt)[1])

        def alpha(a: Any, b: Any) -> Any:
            # The tiled H operator rounds the loss once before both updates.
            loss = a / b * np.float32(dt) / np.float32(2 * ops.MU_0)
            return np.asarray(loss, dtype=np.float32)

        def drive(a: Any, b: Any) -> Any:
            return base / b / (np.float32(1) + alpha(a, b))

        return region_materials._lossy_pair(shape, alpha, drive, sigma, mu)
    decay, source = precompute(sigma / mu, dt)
    return decay, source / mu


_CUDA_CODEBOOK_CHUNK_CELLS = 1 << 20


def _pack_cuda_coefficient_ids(value, *, max_values: int = 256):
    """Pack four low-cardinality FP32 coefficient IDs into each int32 word.

    The CUDA streamed kernel recognizes the resulting one-dimensional S32 array
    and uses the returned exact FP32 table for lookup.  Keeping this transform at
    compile time avoids carrying three dense material coefficient grids through
    DRAM on every electric update.
    """

    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 3 or array.size == 0:
        return None
    # Discover the small sorted table without full-volume int64 inverse/sort
    # arrays. A second bounded pass writes directly into the final packed buffer.
    # This is setup-only chunking; the time-stepping executable is unchanged.
    flat = array.ravel()
    chunk = _CUDA_CODEBOOK_CHUNK_CELLS
    table = np.empty(0, dtype=np.float32)
    for start in range(0, flat.size, chunk):
        table = np.union1d(table, np.unique(flat[start : start + chunk]))
        if table.size > min(max_values, 256):
            return None
    # CUDA reads byte IDs from the low to high byte of each int32.
    ids = np.empty((flat.size + 3) & ~3, dtype=np.uint8)
    ids[flat.size :] = 0
    for start in range(0, flat.size, chunk):
        block = flat[start : start + chunk]
        ids[start : start + block.size] = np.searchsorted(table, block)
    words = ids.view("<i4").astype(np.int32, copy=False)
    return jnp.asarray(table), jnp.asarray(words)


def _pack_below_byte_bound(sources):
    from beamz.simulation.cuda.storage.material_blocks import pack_material_blocks

    # A byte encoding needs at least one four-byte table entry plus one
    # byte per sample, rounded to int32 words. If blocks beat even this
    # lower bound, their selection is already certain: avoid constructing
    # and then discarding three domain-sized byte-ID buffers.
    byte_lower_bound = sum(4 + 4 * ((value.size + 3) // 4) for value in sources)
    return pack_material_blocks(sources, max_bytes=0.75 * byte_lower_bound)


def _pack_cuda_lossless_e_coefficients(decays, sources, *, blocks=False):
    """Return table/ID material buffers for a lossless low-cardinality E update."""

    if not all(np.ndim(d) == 0 and np.float32(d) == 1 for d in decays):
        return None
    if blocks and (tiled := _pack_below_byte_bound(sources)) is not None:
        return tiled

    # A CUDA launch uses a single encoding. Stop building codebooks as soon
    # as a stagger cannot be encoded and compare blocks with dense storage.
    encoded = []
    for source in sources:
        pair = _pack_cuda_coefficient_ids(source)
        if pair is None:
            encoded.clear()
            break
        encoded.append(pair)
    if blocks:
        from beamz.simulation.cuda.storage.material_blocks import pack_material_blocks

        buffers = (v for pair in encoded for v in pair) if encoded else sources
        budget = 0.75 * sum(v.nbytes for v in buffers)
        if (tiled := pack_material_blocks(sources, max_bytes=budget)) is not None:
            return tiled
    return tuple(zip(*encoded, strict=True)) if encoded else None


def _magnetic_kernel_permeability(materials, fields):
    if materials.requires_magnetic_tensor_update:
        return (np.float32(1),) * 3
    return fields.mu_hx, fields.mu_hy, fields.mu_hz


def _electric_pairs(
    fields: CompiledGrid,
    config: RunConfig,
    *,
    region_setup: bool,
    compact: bool,
    full_tensor: bool,
):
    """Prepare one stagger at a time, then enforce a common CUDA encoding."""
    pack = compact and not config.sharding.enabled and not full_tensor
    blocks = (
        pack
        and config.backend == "cuda_streamed"
        and config.cuda_storage_axes == (0, 1, 2)
    )

    def component(
        shape: tuple, sigma: Any, epsilon: Any, region: Any
    ) -> tuple[Any, Any]:
        dt = config.dt
        if region_setup:
            pair = region_materials.electric_coefficients(shape, sigma, epsilon, dt)
        else:
            pair = ops.precompute_e_update_coefficients(
                shape, sigma, epsilon, dt, region
            )
        if not compact:
            return pair
        decay, source = map(_elide_uniform_grid, pair)
        if blocks and source.ndim == 3 and decay.ndim == 0 and float(decay) == 1:
            packed = _pack_below_byte_bound((source,))
            if packed is not None:
                return packed[0][0], packed[1][0]
        return decay, source

    pairs = [
        component(fields.Ex.shape, fields.sig_x, fields.eps_x, fields.region_x),
        component(fields.Ey.shape, fields.sig_y, fields.eps_y, fields.region_y),
        component(fields.Ez.shape, fields.sig_z, fields.eps_z, fields.region_z),
    ]
    if not pack:
        return pairs
    blocked = [source.dtype == jnp.int32 and source.ndim == 2 for _, source in pairs]
    if all(blocked):
        return pairs
    if any(blocked):
        from beamz.simulation.cuda.storage.material_blocks import unpack_material_blocks

        for index, axis in enumerate("xyz"):
            if blocked[index]:
                shape = fields.component_shapes["E" + axis]
                source = unpack_material_blocks(*pairs[index], shape)
                pairs[index] = jnp.asarray(1, jnp.float32), jnp.asarray(source)
    decays, sources = zip(*pairs, strict=True)
    packed = _pack_cuda_lossless_e_coefficients(decays, sources, blocks=blocks)
    return pairs if packed is None else list(zip(*packed, strict=True))


def _compile_coefficients(
    request: SimulationRequest,
    fields: CompiledGrid,
    config: RunConfig,
    tensors,
    periodic_axes,
    *,
    region_setup: bool,
    full_tensor: bool,
):
    """Assemble and compact each Yee coefficient before freezing the program."""
    media = request.materials
    dt = config.dt
    native = request._native_preparation
    cuda = config.backend in {"cuda_streamed", "cuda_mstep"}
    use_material_grids = config.is_3d and not cuda
    empty = jnp.zeros((0, 0, 0), dtype=jnp.float32)
    compute_h = (
        not use_material_grids
        or _region_array.uniform_value(media.permeability) != 1
        or any(
            _region_array.uniform_value(value) != 1
            for name, value in media.yee_materials.items()
            if name.startswith("mu_h")
        )
    )
    precompute_h = (
        region_materials.magnetic_coefficients
        if region_setup and not native
        else ops.precompute_h_update_coefficients
    )

    # Disabled volume coefficients have rank three. The inverse operator
    # uses rank-one sentinels. Both sets of empty arrays are immutable.
    empty_inverse = jnp.zeros((0,), dtype=jnp.float32)
    data: dict[str, Any] = {
        name: empty_inverse if name.startswith("e_inverse_") else empty
        for name in UpdateCoefficients._fields
    }
    permeability = _magnetic_kernel_permeability(media, fields)
    for axis, mu in zip("xyz", permeability, strict=True):
        sigma = getattr(fields, "sigma_m_h" + axis)
        if compute_h:
            decay, source = _permeable_h_coefficients(sigma, mu, dt, precompute_h)
            if config.is_3d:
                decay = _elide_uniform_grid(decay, compact=native)
                source = _elide_uniform_grid(source, compact=native)
            data["h_decay_" + axis] = decay
            data["h_source_" + axis] = source
        if use_material_grids:
            data["h_sigma_m_" + axis] = _elide_zero_conductivity_grid(sigma)
            data["e_permittivity_" + axis] = getattr(fields, "eps_" + axis)
        if use_material_grids or (full_tensor and not cuda):
            loss = getattr(fields, "sig_" + axis)
            data["e_conductivity_" + axis] = _elide_zero_conductivity_grid(loss)

    if not use_material_grids:
        pairs = _electric_pairs(
            fields,
            config,
            region_setup=region_setup,
            compact=config.is_3d and not native,
            full_tensor=full_tensor,
        )
        for axis, pair in zip("xyz", pairs, strict=True):
            data["e_decay_" + axis], data["e_source_" + axis] = pair

    electric_inverse = None
    if full_tensor:
        lossy = any(
            np.any(np.asarray(value) != 0.0)
            for value in (fields.sig_x, fields.sig_y, fields.sig_z)
        )
        if lossy and request.run.backend != "jax":
            raise ValueError(
                "Full-tensor permittivity with conductive or sponge-PML loss "
                "requires backend='jax'; native CUDA updates are lossless."
            )
        from beamz.simulation.compile.physics.anisotropic import (
            _seam_phases,
            _tensor_inverse,
        )
        from beamz.simulation.compile.physics.ccpr import electric_kernel_tensors

        # CCPR poles fold their implicit E' coupling into the kernel tensors,
        # on top of any vacuum box owned by the static tensor plan.
        phases = _seam_phases(fields, periodic_axes)
        support = electric_kernel_tensors(fields, dt, phases, base=tensors) or tensors
        components = tuple("E" + a for a in "xyz" if "eps_" + a in support)
        # Conductive loss enters as the semi-implicit (eps + sigma dt / 2 eps0)^-1.
        diagonal, cross = _tensor_inverse(fields, components, dt, support, lossy=lossy)
        if support is media.yee_tensors:
            electric_inverse = diagonal, cross
        for name, value in diagonal.items():
            data["e_inverse_diagonal_" + name[-1]] = jnp.asarray(value)
        data["e_inverse_offdiagonal"] = jnp.asarray(cross)
    if not config.sharding.enabled:
        _compact_electric(data, config, media, periodic_axes)
    return UpdateCoefficients(**data), electric_inverse


def _compact_electric(
    data: dict[str, Any],
    config: RunConfig,
    media: MaterialGrid,
    periodic_axes: frozenset[int],
) -> None:
    """Select storage once, before the coefficient tuple owns any arrays."""
    diagonal = tuple("e_inverse_diagonal_" + a for a in "xyz")
    cross = data["e_inverse_offdiagonal"]
    # Periodic seams average across the domain and need full-span coefficients.
    if config.backend in {"jax", "cuda_streamed"} and cross.size and not periodic_axes:
        from beamz.simulation.compile.arrays.tensor_regions import compact_tensor_region

        data["e_inverse_offdiagonal"] = compact_tensor_region(cross)
        if config.backend == "cuda_streamed":
            from beamz.simulation.cuda.storage.material_blocks import (
                pack_material_blocks,
            )

            inverse = tuple(_elide_uniform_grid(data[key]) for key in diagonal)
            packed = pack_material_blocks(
                inverse, max_bytes=0.75 * sum(v.nbytes for v in inverse)
            )
            if packed:
                inverse, sources = packed
                data.update(zip(("e_source_" + a for a in "xyz"), sources, strict=True))
            data.update(zip(diagonal, inverse, strict=True))
    if (
        config.backend == "jax"
        and config.is_3d
        and not media.dispersion
        and not media.dispersion_interfaces
    ):
        from beamz.simulation.compile.arrays.material_blocks import compact_material

        for key in (*diagonal, *("e_permittivity_" + a for a in "xyz")):
            data[key] = compact_material(data[key])
