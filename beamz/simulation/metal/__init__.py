"""Single-device Metal execution of fixed-length 3D Yee programs."""

import os
from dataclasses import replace
from math import prod
from time import perf_counter
from typing import Any

import jax.numpy as jnp
import numpy as np

from beamz.const import EPS_0, MU_0
from beamz.devices.monitors.compiler import dft_sizes, vector_dft_only
from beamz.lattice import _FIELD_COMPONENTS
from beamz.simulation.model import CompiledProgram, SimulationState

from .driver import Session, Shape
from .schedule import Dispatch

_Defines = dict[str, int | str]


def _region(shape: Shape) -> tuple[slice, ...]:
    return tuple(slice(n) for n in shape)


def _literal(value: float | np.floating) -> str:
    return f"{np.float32(value):.9e}f"


def _geometry(program: CompiledProgram, shape: Shape) -> _Defines:
    cfg = program.config
    nz, ny, nx = shape
    defs: _Defines = dict(
        NZ=nz - 1,
        NY=ny - 1,
        NX=nx - 1,
        INV=_literal(1 / np.float32(cfg.resolution)),
        HM=_literal(np.float32(cfg.dt) / np.float32(MU_0)),
        DT=_literal(cfg.dt),
        T0=_literal(cfg.t0),
    )
    edges = program.boundary.cpml.metallic_edges
    for axis, pair in zip(
        "XYZ", (("left", "right"), ("bottom", "top"), ("front", "back")), strict=True
    ):
        defs["PEC_" + axis] = ",".join(str(int(edge in edges)) for edge in pair)
    for name in _FIELD_COMPONENTS:
        mask = getattr(program.boundary.metallic, name.lower() + "_mask")
        clauses = []
        if mask is not None:
            for axis, profile in zip("zyx", mask.profiles, strict=True):
                clauses.extend(f"p.{axis}=={i}" for i in np.flatnonzero(profile))
        defs["MASK_" + name.upper()] = " || ".join(clauses) or "false"
    return defs


# Transverse pairs in BeamZ's signed curl order, indexed by derivative axis z,y,x.
_PAIRS = ((2, 1), (0, 5), (4, 3))


def _slabs(
    program: CompiledProgram, shape: Shape, defs: _Defines
) -> tuple[list[tuple[int, Shape]], int, np.ndarray]:
    cpml = program.boundary.cpml
    profiles = []
    layouts = []
    offset = 0
    for phase, terms in (("H", cpml.h_terms), ("E", cpml.e_terms)):
        for axis, (a, b) in enumerate(_PAIRS):
            length = shape[axis] - int(phase == "H")
            low = high = 0
            start = len(profiles)
            if cpml.enabled and (terms[a].slab.low or terms[a].slab.high):
                first, second = terms[a], terms[b]
                low, high = first.slab.low, first.slab.high
                if any(
                    (t.axis, t.slab.low, t.slab.high, t.slab.logical_stop)
                    != (axis, low, high, length)
                    for t in (first, second)
                ):
                    raise ValueError("Metal requires matched transverse CPML slabs")
                for key in ("a", "b", "inv_kappa"):
                    if not np.array_equal(getattr(first, key), getattr(second, key)):
                        raise ValueError("Metal requires separable CPML profiles")
                columns = first.a, first.b, first.inv_kappa, np.zeros(low + high)
                profiles.extend(zip(*map(np.ravel, columns), strict=True))
            dims = list(shape)
            dims[axis] = low + high
            defs[phase + "ZYX"[axis]] = (
                f"{2 - axis},{low},{high},{length},{offset},{start}"
            )
            layouts.append((offset, tuple(dims)))
            offset += prod(dims)
    return layouts, offset, np.asarray(profiles, np.float32)


def _materials(
    program: CompiledProgram, shape: Shape, defs: _Defines, scales: tuple | None = None
) -> np.ndarray:
    cfg, coeff = program.config, program.coefficients
    if any(
        getattr(coeff, "h_source_" + axis).size
        or np.any(getattr(coeff, "e_conductivity_" + axis))
        or np.any(getattr(coeff, "h_sigma_m_" + axis))
        for axis in "xyz"
    ):
        raise ValueError(
            "Metal supports lossless dielectrics with unit relative permeability and CPML or PEC walls"
        )
    eps = (
        scales
        if scales is not None
        else [np.asarray(getattr(coeff, "e_permittivity_" + a)) for a in "xyz"]
    )
    if "MAT_ORIGIN" in defs:
        # Topology inputs are already cropped to the same material box in JAX.
        dims = tuple(max(s) for s in zip(*(v.shape for v in eps), strict=True))
        defs["MAT_SIZE"] = ",".join(map(str, dims[::-1]))
        material = np.zeros((*dims, 3), np.float32)
        for i, v in enumerate(eps):
            material[_region(v.shape) + (i,)] = v
        return material
    # Straight guides only need one cross section. Check all three Yee supports.
    uniform_x = all(np.all(v == v[..., :1]) for v in map(np.asarray, eps))
    dims = (*shape[:2], 1) if uniform_x else shape
    defs.update(
        MATERIAL_INDEX="p.y + (NY+1)*p.z" if uniform_x else "i",
        MATERIAL_SIZE=prod(dims),
    )
    material = np.zeros((3, *dims), np.float32)
    scale = np.float32(cfg.dt) / np.float32(EPS_0)
    for dest, values in zip(material, eps, strict=True):
        v = values[..., :1] if uniform_x else values
        dest[_region(v.shape)] = v if scales is not None else scale * np.reciprocal(v)
    return material


def _addresses(
    component: int, coords: tuple[np.ndarray, ...], shape: Shape, sites: list[Shape]
) -> np.ndarray:
    # Bound the same source sites and nonzero taps that the shader can read.
    if coords[0].size:
        sites.append(tuple(int(axis.min()) for axis in coords))
        sites.append(tuple(int(axis.max()) for axis in coords))
    phase, lane = divmod(component, 3)
    return 3 * (phase * prod(shape) + np.ravel_multi_index(coords, shape)) + lane


def _sources(program: CompiledProgram, shape: Shape, stop: int):
    """Prepare fixed source data once per scan horizon."""
    groups, terms, waves = [], [], []
    sites: list[Shape] = []
    ops = []
    nz, ny, nx = shape
    ty = 2 if nx % 32 == 0 else 1
    # Append each injection immediately after its field update. Pre-E
    # sources precede both updates and require a global step.
    for index, phase in enumerate(("pre_e", "h", "e")):
        if index:
            ops.append(Dispatch(index - 1, nx, ny, nz, 32, ty, 1))
        contributions = {}
        for spec in program.sources:
            if spec.timing != phase:
                continue
            if not spec.is_slab or spec.slab_starts is None:
                raise ValueError("Metal requires slab sources")
            if np.iscomplexobj(spec.waveform) or np.iscomplexobj(spec.coeff):
                raise ValueError("Metal requires real source profiles and waveforms")
            component = _FIELD_COMPONENTS.index(spec.component)
            coords = np.indices(spec.coeff.shape).reshape(3, -1)
            coords += np.asarray(spec.slab_starts)[:, None]
            addresses = _addresses(component, tuple(coords), shape, sites)
            mask = getattr(program.boundary.metallic, spec.component.lower() + "_mask")
            active = np.ones(addresses.size, bool)
            if mask is not None and phase != "pre_e":
                for profile, coord in zip(mask.profiles, coords, strict=True):
                    active &= ~profile[coord]
            offset = len(waves) * stop
            waveform = np.asarray(spec.waveform)
            waves.append(waveform.take(np.arange(stop), axis=0, mode="clip"))
            bits = np.asarray(spec.coeff, np.float32).ravel().view(np.uint32)
            for i, value in zip(addresses[active], bits[active], strict=True):
                contributions.setdefault(i, []).append((value, offset))
        if contributions:
            ops.append(Dispatch(2, len(contributions), 1, 1, 128, 1, 1, len(groups)))
        for address, entries in contributions.items():
            groups.append((address, len(terms), len(terms) + len(entries), 0))
            terms.extend(entries)
    return (
        ops,
        sites,
        np.asarray(groups, np.uint32),
        np.asarray(terms, np.uint32),
        np.asarray(waves, np.float32),
    )


def _monitors(
    program: CompiledProgram,
    state: SimulationState,
    padded: Shape,
    sites: list[Shape],
):
    points, samples, bands = [], [], []
    sample_count = 0
    omega = np.zeros(state.dft_weight_sum.size, np.float32)
    for m in program.monitors:
        if (
            not vector_dft_only(m)
            or m.dft_packed_components is not None
            or m.dft_record_interval != 1
            or m.dft_t_start != 0
            or not np.isposinf(m.dft_t_end)
            or m.dft_normalization_code
            or m.dft_window_code
        ):
            raise ValueError(
                "Metal requires full-time, unwindowed DFT mode or field monitors"
            )
        omega[m.dft_weight_slice] = np.float32(2 * np.pi) * np.asarray(
            m.freq_hz, np.float32
        )
        for c, (indices, weights, enabled) in enumerate(
            zip(m.dft_flat_idx, m.dft_weights, m.dft_component_mask, strict=True)
        ):
            if not enabled:
                continue
            # Keep interpolation order within each point, including empty rows.
            # Only nonzero taps constrain the moving strip or read a field.
            w = np.asarray(weights, np.float32)
            take = w != 0
            shape = program.grid.component_shapes[_FIELD_COMPONENTS[c]]
            coords = np.unravel_index(np.asarray(indices)[take], shape)
            addresses = _addresses(c, coords, padded, sites)
            samples.append(
                np.column_stack((addresses.astype(np.uint32), w[take].view(np.uint32)))
            )
            counts = np.count_nonzero(take, axis=1)
            ends = sample_count + np.cumsum(counts)
            sample_count += addresses.size
            rows = np.empty((len(w), 4), np.uint32)
            rows[:, 0] = ends - counts
            rows[:, 1] = ends
            start = m.dft_value_offset + c * m.freq_count * m.dft_point_count
            rows[:, 2] = start + np.arange(len(w))
            rows[:, 3] = m.dft_weight_offset
            points.append(rows)
            bands.append(
                np.broadcast_to((m.freq_count, m.dft_point_count), (len(w), 2))
            )

    def rows_of(parts):
        return np.asarray(np.concatenate(parts) if parts else (), np.uint32)

    return rows_of(points), rows_of(samples), omega, rows_of(bands)


def _zero_fields(state: SimulationState) -> bool:
    return not any(
        np.asarray(v).view(np.uint32).any()
        for v in (*state[:6], *state.cpml_psi_h_terms, *state.cpml_psi_e_terms)
    )


def _validate_state(program: CompiledProgram, state: SimulationState) -> None:
    # All buffer addresses are baked into the schedule before dispatch.
    shapes = program.grid.component_shapes
    for name, value in zip(_FIELD_COMPONENTS, state[:6], strict=True):
        if value.shape != shapes[name] or value.dtype != np.float32:
            raise ValueError("Metal requires matching real FP32 Yee fields")
    cpml = program.boundary.cpml
    for terms, memories in (
        (cpml.h_terms, state.cpml_psi_h_terms),
        (cpml.e_terms, state.cpml_psi_e_terms),
    ):
        if len(terms) != len(memories) or any(
            v.shape != t.slab.shape or v.dtype != np.float32
            for v, t in zip(memories, terms, strict=True)
        ):
            raise ValueError("Metal requires matching FP32 CPML memories")
    size, weights = dft_sizes(program.monitors)
    for array, n in (
        (state.dft_vec_re, size),
        (state.dft_vec_im, size),
        (state.dft_weight_sum, weights),
    ):
        if array.shape != (n,) or (n and array.dtype != np.float32):
            raise ValueError("Metal requires matching FP32 monitor state")
    if (
        state.polarization
        or getattr(program.dispersion, "anisotropic", None) is not None
    ):
        raise ValueError("Metal does not support dispersive media")


class MetalStepper:
    """Own Metal buffers across progress chunks and detach requested snapshots."""

    def __init__(
        self,
        program: CompiledProgram,
        state: SimulationState,
        *,
        scales: tuple | None = None,
        defines: _Defines | None = None,
        sweep: str = "forward",
        zero_seed: bool = False,
        source_plan=None,
        reverse: "MetalStepper | None" = None,
    ) -> None:
        _validate_state(program, state)
        self.program = program
        self.initial = state
        self._completed = int(state.current_step)
        self._stop = self._completed + program.config.num_steps
        if not 0 <= self._completed < self._stop < 2**31:
            raise ValueError("Metal requires a valid int32 step range")
        shape = tuple(n + 1 for n in program.grid.permittivity.shape)
        if 6 * prod(shape) >= 2**32:
            raise ValueError("Metal field addresses exceed 32 bits")
        defs = _geometry(program, shape)
        layouts, size, profiles = _slabs(program, shape, defs)
        if defines:
            defs.update(defines, TAPE_STOP=self._stop)
        self.empty = zero_seed or _zero_fields(state)
        sites: list[Shape] = []
        if sweep == "replay":
            program = replace(program, monitors=())
        elif sweep == "reverse":
            # Ignore unseeded outputs, including their spatial scheduling bounds.
            re, im = np.asarray(state.dft_vec_re), np.asarray(state.dft_vec_im)
            program = replace(
                program,
                monitors=tuple(
                    m
                    for m in program.monitors
                    if re[m.dft_value_slice].any() or im[m.dft_value_slice].any()
                ),
            )
        self.points, self.samples, omega, bands = _monitors(
            program, state, shape, sites
        )
        if sweep == "reverse" and sites:
            # Inject before H. Its +axis read needs a one-site low halo.
            sites.append(tuple(max(0, int(i) - 1) for i in np.min(sites, axis=0)))
            if self.empty and os.getenv("BEAMZ_METAL_SCHEDULE") != "dense":
                defs.update(
                    MONITOR_MIN=",".join(map(str, np.min(sites, axis=0)[::-1])),
                    MONITOR_MAX=",".join(map(str, np.max(sites, axis=0)[::-1])),
                )
                # Once most of a long run spans the grid, per-site checks
                # cost more than they save. Keep the coarser tile bounds.
                steps = program.config.num_steps
                if "SOURCE_MIN" in defs and int(defs["TAPE_STEPS"]) < steps < sum(
                    shape
                ):
                    defs["PRUNE_SITES"] = 1
        if reverse is None:
            material = _materials(program, shape, defs, scales)
        else:
            # Replay reads the same coefficients and uses the same causal bounds.
            defs = reverse.defines
        self.defines = defs
        self.session = session = Session(
            "".join(f"#define {k} {v}\n" for k, v in defs.items()), shape
        )
        self.packed = packed = session.allocate((2, *shape, 3))
        # Bind the physical (unpadded) views once for upload and checkpoints.
        self.fields = tuple(
            packed[(i // 3, *_region(v.shape), i % 3)] for i, v in enumerate(state[:6])
        )
        # Fresh buffers are zeroed. Replay restores a checkpoint before
        # its first step and only needs the initial fields in the last chunk.
        upload = not self.empty and reverse is None
        if upload:
            for field, value in zip(self.fields, state[:6], strict=True):
                field[...] = value
        self.memory = memory = session.allocate((size, 2))
        self.memories = []
        for phase, values in enumerate(
            (state.cpml_psi_h_terms, state.cpml_psi_e_terms)
        ):
            views: list[np.ndarray | None] = [None] * len(values)
            for axis, pair in enumerate(_PAIRS if values else ()):
                start, dims = layouts[3 * phase + axis]
                slab = memory[start : start + prod(dims)].reshape(*dims, 2)
                for lane, index in enumerate(pair):
                    view = slab[_region(values[index].shape) + (lane,)]
                    if upload:
                        view[...] = values[index]
                    views[index] = view
            self.memories.append(views)
        if reverse is None:
            session.upload(profiles)
            session.upload(material)
        else:
            session.buffers.extend(reverse.session.buffers[2:4])
        ops, sources, groups, terms, waves = (
            _sources(program, shape, self._stop)
            if source_plan is None
            else source_plan(self._stop)
        )
        session.ops.extend(ops)
        session.upload(groups)
        session.upload(terms)
        session.upload(waves)
        session.upload(self.points)
        session.upload(self.samples)
        session.upload(omega)
        self.dft = session.upload(
            np.stack((state.dft_vec_re, state.dft_vec_im), axis=-1), np.float32
        )
        self.weights = session.upload(state.dft_weight_sum, np.float32)
        session.upload(bands)
        if len(self.points):
            observe = Dispatch(3, len(self.points), 1, 1, 128, 1, 1, omega.size)
            if sweep != "reverse":
                session.ops.append(observe)
            elif sites:
                session.ops.insert(0, observe)
        # Reused tape slots require the same source guard in the transpose.
        launch = ()
        if self.empty:
            if sweep == "reverse":
                launch = tuple(sites)
            elif not self._completed and (reverse is None or "SOURCE_MIN" in defs):
                launch = tuple(sources)
        session.prepare(
            sources + sites,
            ops[0].pipeline == 2,
            launch,
            bounded="PRUNE_SITES" in defs
            or (sweep == "reverse" and "MAT_ORIGIN" in defs),
        )

    def _clock_state(self) -> SimulationState:
        cfg = self.program.config
        return self.initial._replace(
            current_step=jnp.int32(self._completed),
            t=jnp.float32(cfg.t0 + self._completed * cfg.dt),
        )

    def _advance(
        self, steps: int, *, snapshot: bool = True
    ) -> tuple[SimulationState | None, float]:
        if steps <= 0 or self._completed + steps > self._stop:
            raise ValueError("Step range exceeds compiled Metal source schedule")
        start = perf_counter()
        self.session.run(self._completed, steps)
        elapsed = perf_counter() - start
        self._completed += steps
        return self.collect() if snapshot else None, elapsed

    def _recording_result_options(self, *, checkpoint: bool) -> dict[str, Any]:
        return {}

    def collect(self, fields: bool = True) -> SimulationState:
        """Detach monitor data and, for checkpoints, all fields and histories."""

        def detach(v: np.ndarray) -> jnp.ndarray:
            return jnp.asarray(v.copy())

        values = {}
        if fields:
            values.update(
                zip(self.initial._fields[:6], map(detach, self.fields), strict=True)
            )
            values["cpml_psi_h_terms"], values["cpml_psi_e_terms"] = (
                tuple(map(detach, phase)) for phase in self.memories
            )
        return self._clock_state()._replace(
            **values,
            dft_vec_re=detach(self.dft[:, 0]),
            dft_vec_im=detach(self.dft[:, 1]),
            dft_weight_sum=detach(self.weights),
        )
