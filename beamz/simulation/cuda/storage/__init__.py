"""Cyclic storage transforms around the existing native graph.

No simulation is rebuilt and no mode is solved again. Sources and monitor
sample order stay physically identical. Only right-handed cyclic axis orders
are supported. All transposes and coefficient repacking are inside the timed
compiled invocation, not silently excluded from its cost.
"""

import math
from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from beamz.simulation.cuda.engine._contracts import _FIELDS


class _Rotation:
    """Right-handed storage order shared by planning, full graphs and local phases."""

    def __init__(self, axes):
        self.axes = tuple(axes)
        if self.axes not in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            raise ValueError(
                "CUDA storage axes must be a right-handed cyclic permutation"
            )
        self.components = tuple(2 - axis for axis in reversed(self.axes))
        self.lanes = (*self.components, *(3 + old for old in self.components))
        self.pairs = tuple(2 * old + side for old in self.components for side in (0, 1))

    def inverse(self):
        return _Rotation(self.axes.index(axis) for axis in range(3))

    def spatial(self, values):
        return tuple(values[axis] for axis in self.axes)

    def by_component(self, values):
        return {
            name: getattr(
                values, name[:-1] + "xyz"[self.components["xyz".index(name[-1])]]
            )
            for name in values._fields
            if name.endswith(("_x", "_y", "_z"))
        }

    def transpose(self, value):
        if getattr(value, "ndim", 0) == 3:
            return jnp.transpose(value, self.axes)
        return value

    def arrays(self, values, order):
        return tuple(self.transpose(values[old]) for old in order) if values else ()

    def edges(self, metallic):
        faces = (("front", "back"), ("bottom", "top"), ("left", "right"))
        return frozenset(
            faces[new][side]
            for new, old in enumerate(self.axes)
            for side in (0, 1)
            if faces[old][side] in metallic
        )

    def terms(self, terms, *, metadata_only=False):
        if not terms:
            return ()
        rotated = []
        for new, old in enumerate(self.pairs):
            term = terms[old]
            axis = self.axes.index(term.axis)
            profiles = {}
            if not metadata_only:
                if axis != (1, 0, 0, 2, 2, 1)[new] or term.sign != (1, -1)[new % 2]:
                    raise ValueError(
                        "Cyclic storage requires canonical 3D CPML curl terms"
                    )
                profiles = {
                    name: self.transpose(getattr(term, name))
                    for name in ("a", "b", "inv_kappa")
                }
            rotated.append(
                replace(
                    term,
                    component=term.component[0] + "xyz"[new // 2],
                    axis=axis,
                    slab=term.slab._replace(
                        axis=axis, shape=self.spatial(term.slab.shape)
                    ),
                    **profiles,
                )
            )
        return tuple(rotated)

    def groups(self, groups, *, metadata_only=False):
        from types import SimpleNamespace

        def rotate(group):
            if group is None:
                return None
            if metadata_only:
                count, *shape = group.coeffs.shape
                return SimpleNamespace(
                    coeffs=SimpleNamespace(shape=(count, *self.spatial(shape))),
                    starts=np.asarray(group.starts)[:, self.axes],
                )
            return replace(
                group,
                coeffs=group.coeffs.transpose((0, *(1 + axis for axis in self.axes))),
                starts=group.starts[:, self.axes],
                starts_tuple=tuple(map(self.spatial, group.starts_tuple)),
                max_sizes=self.spatial(group.max_sizes),
            )

        return tuple(
            rotate(groups[base + old]) for base in (0, 3, 6) for old in self.components
        )

    def monitor_indices(self, indices, shapes, xp):
        """Map E,H monitor lanes against H,E field banks, retaining invalid sentinels."""
        rows = []
        for old in self.lanes:
            shape = shapes[(old + 3) % 6]
            flat = indices[:, old]
            coords = (
                flat // (shape[1] * shape[2]),
                (flat // shape[2]) % shape[1],
                flat % shape[2],
            )
            plane, row, column = self.spatial(coords)
            _, height, width = self.spatial(shape)
            remapped = (plane * height + row) * width + column
            rows.append(xp.where((flat >= 0) & (flat < math.prod(shape)), remapped, -1))
        return xp.stack(rows, axis=1)

    def state(self, state, counts):
        return state._replace(
            **{
                name: self.transpose(getattr(state, _FIELDS[old]))
                for name, old in zip(_FIELDS, self.lanes, strict=True)
            },
            cpml_psi_h_terms=self.arrays(state.cpml_psi_h_terms, self.pairs),
            cpml_psi_e_terms=self.arrays(state.cpml_psi_e_terms, self.pairs),
            dft_vec_re=_permute_monitor_arena(state.dft_vec_re, counts, self.lanes),
            dft_vec_im=_permute_monitor_arena(state.dft_vec_im, counts, self.lanes),
        )


def mstep_plan_inputs(program, groups, monitors):
    """Rotate only dependency metadata; the executable shares the full transform."""
    axes = program.config.cuda_storage_axes
    shapes = tuple(
        program.boundary.logical_component_shapes[name.capitalize()] for name in _FIELDS
    )
    cpml = program.boundary.cpml
    indices = None if monitors is None else monitors[0]
    if axes == (0, 1, 2):
        return shapes, cpml, groups, indices
    rotation = _Rotation(axes)
    if indices is not None:
        indices = rotation.monitor_indices(np.asarray(indices), shapes, np)
    return (
        tuple(rotation.spatial(shapes[old]) for old in rotation.lanes),
        replace(
            cpml,
            h_terms=rotation.terms(cpml.h_terms, metadata_only=True),
            e_terms=rotation.terms(cpml.e_terms, metadata_only=True),
        ),
        rotation.groups(groups, metadata_only=True),
        indices,
    )


def _permute_monitor_arena(values, counts, components):
    """Move six component blocks without materializing a per-value index table."""
    if not counts.size:
        return values
    pieces = []
    cursor = 0
    order = np.asarray(components, dtype=np.int32)
    for frequencies, points, _, offset, _ in sorted(
        counts, key=lambda row: int(row[3])
    ):
        offset = int(offset)
        end = offset + 6 * int(frequencies) * int(points)
        if cursor < offset:
            pieces.append(values[cursor:offset])
        block = values[offset:end].reshape(6, -1)
        pieces.append(block[order].reshape(-1))
        cursor = end
    if cursor < values.size:
        pieces.append(values[cursor:])
    return jnp.concatenate(pieces)


def wrap_program_call(original, axes):
    rotation = _Rotation(axes)
    axes = rotation.axes
    inverse = rotation.inverse()
    components = rotation.components

    def repack(value, shape):
        # Four unsigned byte IDs per little-endian int32. Keep the lookup table
        # unchanged and remove old tail bytes before transposing logical cells.
        raw = value.astype(jnp.uint32)
        unpacked = (
            (raw[:, None] >> (8 * jnp.arange(4, dtype=jnp.uint32))) & 255
        ).reshape(-1)
        unpacked = (
            unpacked[: math.prod(shape)].reshape(shape).transpose(axes).reshape(-1)
        )
        padded = jnp.pad(unpacked, (0, -unpacked.size % 4)).reshape(-1, 4)
        return (
            padded[:, 0]
            | (padded[:, 1] << 8)
            | (padded[:, 2] << 16)
            | (padded[:, 3] << 24)
        ).astype(jnp.int32)

    def call(state, ctx, coeffs, groups, monitors, nsteps, **clock):
        if axes == (0, 1, 2):
            return original(state, ctx, coeffs, groups, monitors, nsteps, **clock)
        if not (
            ctx.is_3d
            and ctx.config.metric_kind == "isotropic_uniform"
            and coeffs.e_inverse_offdiagonal.size == 0
        ):
            raise ValueError(
                "Cyclic CUDA storage requires uniform 3D and diagonal materials"
            )
        # Monitor arenas are ragged in point/frequency count. Preserve their
        # canonical offsets and spatial sample order; only component lanes move.
        counts = (
            np.asarray(monitors[4])
            if monitors is not None
            else np.empty((0, 5), dtype=np.int32)
        )
        new_state = rotation.state(state, counts)
        boundary = ctx.boundary.cpml
        cpml = replace(
            boundary,
            metallic_edges=rotation.edges(boundary.metallic_edges),
            h_terms=rotation.terms(boundary.h_terms),
            e_terms=rotation.terms(boundary.e_terms),
        )
        new_ctx = replace(
            ctx,
            boundary=replace(ctx.boundary, cpml=cpml),
            metrics=ctx.metrics._replace(**rotation.by_component(ctx.metrics)),
        )
        updates = {
            name: rotation.transpose(value)
            for name, value in rotation.by_component(coeffs).items()
        }
        for phase in ("h", "e"):
            for component, old in zip("xyz", components, strict=True):
                source = getattr(coeffs, f"{phase}_source_{'xyz'[old]}")
                decay = getattr(coeffs, f"{phase}_decay_{'xyz'[old]}")
                if phase == "e" and source.dtype == jnp.int32 and source.ndim == 2:
                    # Headers describe runs in the OLD component's flat order,
                    # not a spatial tensor that can itself be transposed. A
                    # shared preparation cache can supply this encoding even
                    # when the rotated request normally prefers byte IDs.
                    # Expand exactly on device and keep the transposition inside
                    # the timed invocation. The generic dense core is valid;
                    # retaining the old pool as decay would change the physics.
                    shape = getattr(state, "e" + "xyz"[old]).shape
                    linear = jnp.arange(math.prod(shape), dtype=jnp.int32)
                    headers = source.reshape(-1)[linear >> 5]
                    indices = jnp.where(headers < 0, ~headers, headers + (linear & 31))
                    source = decay[indices].reshape(shape).transpose(axes)
                    decay = jnp.float32(1)
                elif phase == "e" and source.dtype == jnp.int32 and source.ndim == 1:
                    source = repack(source, getattr(state, "e" + "xyz"[old]).shape)
                else:
                    source = rotation.transpose(source)
                updates[f"{phase}_source_{component}"] = source
                updates[f"{phase}_decay_{component}"] = rotation.transpose(decay)
        new_groups = rotation.groups(groups)
        if monitors is not None:
            shapes = tuple(getattr(state, name).shape for name in _FIELDS)
            monitors = (
                rotation.monitor_indices(monitors[0], shapes, jnp),
                monitors[1][:, rotation.lanes],
                monitors[2],
                monitors[3][:, rotation.lanes],
                *monitors[4:],
            )
        result = original(
            new_state,
            new_ctx,
            coeffs._replace(**updates),
            new_groups,
            monitors,
            nsteps,
            **clock,
        )
        return inverse.state(result, counts)

    return call


def wrap_native_calls(run_steps, run_program_steps, run_source_group_steps, axes):
    """Wrap each native graph entry once, before tracing a compiled scan."""
    program = wrap_program_call(run_program_steps, axes)
    source = wrap_program_call(
        lambda state, ctx, coeffs, groups, _monitors, nsteps: run_source_group_steps(
            state, ctx, coeffs, groups, nsteps
        ),
        axes,
    )
    plain = wrap_program_call(
        lambda state, ctx, coeffs, _groups, _monitors, nsteps: run_steps(
            state, ctx, coeffs, nsteps
        ),
        axes,
    )

    def source_call(state, ctx, coeffs, groups, nsteps):
        return source(state, ctx, coeffs, groups, None, nsteps)

    def plain_call(state, ctx, coeffs, nsteps):
        return plain(state, ctx, coeffs, (None,) * 9, None, nsteps)

    return plain_call, program, source_call


def wrap_sharded_phase(original, axes):
    """Rotate a local phase and its faces without changing physical ownership."""
    rotation = _Rotation(axes)
    if rotation.axes == (0, 1, 2):
        return original
    inverse = rotation.inverse()

    def call(target, phase, targets, sources, materials, terms, psi, metrics, **kwargs):
        rotated_terms = rotation.terms(terms)
        kwargs["metallic_edges"] = rotation.edges(kwargs["metallic_edges"])
        geometry = kwargs["shard_geometry"]
        # Origin and return-curl mode are unchanged. Axis and component shapes
        # rotate with the fields; normal-first storage makes the new axis zero.
        new_axis = jnp.asarray(inverse.axes, dtype=jnp.int32)[geometry[0, 0]]
        header = geometry[:1].at[0, 0].set(new_axis)
        rows = jnp.asarray(tuple(1 + old for old in rotation.lanes))
        kwargs["shard_geometry"] = jnp.concatenate(
            (header, geometry[rows][:, jnp.asarray(rotation.axes)])
        )
        kwargs["shard_halos"] = rotation.arrays(kwargs["shard_halos"], rotation.pairs)
        outputs = original(
            target,
            phase,
            rotation.arrays(targets, rotation.components),
            rotation.arrays(sources, rotation.components),
            rotation.arrays(materials, rotation.lanes),
            rotated_terms,
            rotation.arrays(psi, rotation.pairs),
            rotation.spatial(metrics),
            **kwargs,
        )
        return (
            *inverse.arrays(outputs[:3], inverse.components),
            *inverse.arrays(outputs[3:], inverse.pairs),
        )

    return call
