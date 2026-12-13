"""Lower immutable boundary specifications into grid-aligned numerical arrays."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from beamz._plane_array import mapped_planes, plane_dictionary
from beamz._region_array import (
    RegionArray,
    SeparableMask,
    broadcast_base,
    tiles,
    uniform_value,
)
from beamz.const import EPS_0, LIGHT_SPEED, MU_0
from beamz.design.discretization import MaterialGrid
from beamz.devices.boundaries import (
    _AXIS_FACES,
    PEC,
    PML,
    Absorber,
    Periodic,
    edges_for_dimension,
    normalize_boundaries,
    periodic_storage_axes,
)
from beamz.lattice import _FIELD_COMPONENTS, yee_curl_terms

_FACE_AXES = {
    edge: (axis, side)
    for axis, faces in _AXIS_FACES.items()
    for edge, side in zip(faces, ("low", "high"), strict=True)
}


def _rectilinear_geometry(fields):
    geometry = getattr(fields, "geometry", None)
    if geometry is None:
        return None
    axes = ("x", "y", "z") if fields.permittivity.ndim == 3 else ("x", "y")
    return geometry if geometry.metric_kind_for(axes) != "isotropic_uniform" else None


@dataclass(frozen=True, slots=True)
class BoundaryData:
    """Numerical material, absorber, and PEC data produced by boundary lowering."""

    permittivity: Any
    conductivity: Any
    permeability: Any
    yee_materials: Mapping[str, Any]
    profiles: Mapping[str, Any] | None
    masks: Mapping[str, Any]
    metallic_edges: frozenset[str]
    periodic_axes: frozenset[int]


def _scalar_constants_allowed(material_grid, boundaries) -> bool:
    """Return whether uniform loss and permeability may be stored as scalars."""
    # Deliberately conservative scope: CPML keeps its damping in psi state and its
    # material extrusion leaves uniform arrays unchanged, so the scalar form is
    # safe here. Sponge layers, metallic walls and 2D programs would likely work
    # too, but keep their established arrays until they are measured.
    return len(material_grid.shape) == 3 and all(
        isinstance(boundary, PML) and boundary.formulation == "cpml"
        for boundary in boundaries
    )


class _BoundaryGrid:
    """Mutable material workspace without allocating solver field arrays."""

    def __init__(
        self,
        material_grid,
        component_shapes,
        *,
        region_setup=False,
        scalar_constants=False,
    ) -> None:
        self.region_setup = region_setup

        def array(value, *, constant=False):
            # A uniform array is stored as its one value; broadcasting reproduces it
            # and avoids volume-sized copies through upload.
            if scalar_constants and constant:
                uniform = uniform_value(value)
                if uniform is not None:
                    value = uniform
            if not region_setup:
                return jnp.asarray(value)
            source = np.asarray(value)
            dtype = jax.dtypes.canonicalize_dtype(source.dtype)
            if dtype == source.dtype:
                return source
            base = np.asarray(broadcast_base(source), dtype=dtype)
            return np.broadcast_to(base, source.shape)

        self.permittivity = (np if region_setup else jnp).broadcast_to(
            array(material_grid.permittivity), material_grid.shape
        )
        self.conductivity = array(material_grid.conductivity, constant=True)
        self.permeability = array(material_grid.permeability, constant=True)
        self.polarization_2d = material_grid.polarization or "tm"
        # Preserve the established uniform profile algebra exactly; stretched grids
        # opt into physical-coordinate grading.
        self.geometry = (
            material_grid.grid
            if material_grid.metric_kind != "isotropic_uniform"
            else None
        )
        self.yee_materials = {
            name: array(value, constant=name.startswith(("sig_", "mu_")))
            for name, value in material_grid.yee_materials.items()
        }
        for component, shape in component_shapes.items():
            setattr(
                self, component, SimpleNamespace(shape=tuple(int(v) for v in shape))
            )


def resolve_metallic_edges(boundaries, is_3d: bool) -> frozenset[str]:
    """Apply boundary precedence and return walls that remain metallic."""
    metallic: set[str] = set()
    for boundary in normalize_boundaries(boundaries):
        if isinstance(boundary, Periodic):
            continue
        edges = edges_for_dimension(boundary.edges, bool(is_3d))
        if isinstance(boundary, PEC):
            metallic.update(edges)
        else:
            metallic.difference_update(edges)
    return frozenset(metallic)


def compile_metallic_masks(
    component_shapes,
    material_shape,
    boundaries,
    *,
    polarization_2d: str = "tm",
    region_setup=False,
) -> dict[str, jnp.ndarray | SeparableMask]:
    """Compile PEC walls as component-aligned axis profiles without volume masks."""
    is_3d = len(material_shape) == 3
    metallic_edges = resolve_metallic_edges(boundaries, is_3d)
    # A perfect conductor suppresses tangential E and normal H. The 2D
    # reduction retains only the three components of its polarization.
    active = (
        _FIELD_COMPONENTS
        if is_3d
        else (("Ez", "Hx", "Hy") if polarization_2d == "tm" else ("Ex", "Ey", "Hz"))
    )
    profiles = {
        name: [np.zeros(n, bool) for n in component_shapes[name]]
        for name in _FIELD_COMPONENTS
    }
    for edge in metallic_edges:
        normal, side = _FACE_AXES[edge]
        axis = len(material_shape) - 1 - "xyz".index(normal)
        for component in active:
            if (component[0] == "H") == (component[1] == normal):
                profiles[component][axis][0 if side == "low" else -1] = True
    return {name: SeparableMask(values) for name, values in profiles.items()}


def _merge_profiles(lhs, rhs, *, key: str | None = None):
    """Merge contributions using the physical operation for each coefficient family."""
    if isinstance(lhs, Mapping) and isinstance(rhs, Mapping):
        merged = dict(lhs)
        for child_key, child_value in rhs.items():
            merged[child_key] = (
                _merge_profiles(merged[child_key], child_value, key=child_key)
                if child_key in merged
                else child_value
            )
        return merged
    key = "" if key is None else str(key)
    if key == "formulation":
        if str(lhs).lower() != str(rhs).lower():
            raise ValueError(
                "Cannot merge boundary profiles with different formulations: "
                f"{lhs!r} != {rhs!r}."
            )
        return str(lhs).lower()
    lhs_arr, rhs_arr = jnp.asarray(lhs), jnp.asarray(rhs)
    if key == "mask":
        return lhs_arr.astype(bool) | rhs_arr.astype(bool)
    if "kappa" in key or "alpha" in key:
        return jnp.maximum(lhs_arr, rhs_arr)
    return lhs_arr + rhs_arr


def _edge_regions(shape, axis, side, count):
    slab = [slice(None)] * len(shape)
    reference = slab.copy()
    start = 0 if side == "low" else shape[axis] - count
    cell = count if side == "low" else start - 1
    slab[axis] = slice(start, start + count)
    reference[axis] = slice(cell, cell + 1)
    return tuple(slab), tuple(reference)


class _AbsorberCompiler:
    """Lower one immutable Device specification into grid-aware solver arrays."""

    def __init__(self, spec: PML | Absorber, *, cell_thickness: int | None = None):
        self.spec = spec
        self.cell_thickness = cell_thickness

    def _physical_thickness(self) -> float:
        thickness = self.spec.thickness
        if thickness is None:
            raise ValueError("PML thickness must be resolved before profile sampling.")
        return float(thickness)

    def compile_absorber_regions(self, fields, domain_size, resolution, dt):
        """Create grid-aligned masks and graded conductivity profiles."""
        profile = self._resolved_profile_boundary(fields, resolution, dt)
        out = profile._create_profiles(fields, domain_size)
        if self.spec.formulation == "cpml":
            self._extend_cpml_materials_to_absorber(fields, out)
        else:
            self._warn_if_material_not_extruded(fields, out)
        return out

    def _resolved_profile_boundary(self, fields, resolution, dt):
        # Build this profile on its exact staggered support to avoid interpolation
        # inside timestep kernels.
        cell_thickness = (
            self.spec.DEFAULT_CELLS
            if isinstance(self.spec, PML) and self.spec.thickness is None
            else None
        )
        spec = (
            self.spec.updated_copy(thickness=cell_thickness * float(resolution))
            if cell_thickness is not None
            else self.spec
        )
        profile = type(self)(spec, cell_thickness=cell_thickness)
        sigma_max, alpha_max = profile._resolved_profile_params(fields, resolution, dt)
        changes: dict[str, float | None] = {"sigma_max": sigma_max}
        if isinstance(spec, PML):
            changes["alpha_max"] = alpha_max
        return type(self)(spec.updated_copy(**changes), cell_thickness=cell_thickness)

    def _resolved_profile_params(self, fields, resolution, dt):
        sigma_max = self.spec.sigma_max
        if sigma_max is None:
            eta = np.sqrt(MU_0 / (EPS_0 * 1.0))
            thickness = max(self._physical_thickness(), float(resolution))
            sigma_max = (
                -(self.spec.m + 1)
                * np.log(max(self.spec.target_reflection, 1e-16))
                / (2.0 * eta * thickness)
            )
        alpha_max = self.spec.alpha_max
        if self.spec.formulation == "cpml" and alpha_max is None:
            # Use the physical layer transit time so mesh/timestep refinement
            # preserves the shift. Zero-thickness layers have no active samples.
            thickness = self._physical_thickness() or float(resolution)
            alpha_max = 0.1 * EPS_0 * LIGHT_SPEED / thickness
        return float(sigma_max), None if alpha_max is None else float(alpha_max)

    def _pml_material_variation_edges(self, fields, pml_data):
        """Return edges where material changes along the PML normal."""
        # Map storage axes to named physical walls once so every boundary path uses
        # the same convention.
        material = np.asarray(fields.permittivity)
        if material.size == 0:
            return []
        return [
            edge
            for edge, axis, side, count in self._pml_material_edge_counts(
                material, pml_data
            )
            if 0 < count < material.shape[axis]
            and self._pml_edge_material_varies(material, axis, side, count)
        ]

    def _pml_material_edge_counts(self, material, pml_data):
        """Return active absorber-cell counts for material extrusion checks."""
        # 1. Map public wall names to storage axes for the current dimensionality; 2D
        # planes omit one physical axis and therefore need a plane-specific mapping.
        mat = np.asarray(material)
        is_3d = mat.ndim == 3
        storage = "zyx" if is_3d else "yx"
        edge_counts = []
        for edge in edges_for_dimension(self.spec.edges, is_3d):
            axis_name, side = _FACE_AXES[edge]
            sigma = pml_data.get(f"sigma_{axis_name}")
            if sigma is None:
                continue
            axis = storage.index(axis_name)
            active_1d = np.any(
                np.asarray(sigma) > 0.0,
                axis=tuple(i for i in range(material.ndim) if i != axis),
            )
            inward = active_1d if side == "low" else active_1d[::-1]
            count = int(np.argmax(~inward)) if np.any(~inward) else 0
            edge_counts.append((edge, axis, side, count))
        return edge_counts

    def _warn_if_material_not_extruded(self, fields, pml_data):
        """Warn when material changes along the PML normal inside the absorber."""
        # Diagnose impedance changes inside the absorber because they create avoidable reflection.
        bad_edges = self._pml_material_variation_edges(fields, pml_data)
        if bad_edges:
            warnings.warn(
                f"{type(self.spec).__name__} material varies along the absorber normal on edges "
                f"{bad_edges}. For lower reflection, extrude the boundary material "
                "profile through the PML or keep geometry clear of the absorber.",
                RuntimeWarning,
                stacklevel=3,
            )

    def _extend_cpml_materials_to_absorber(self, fields, pml_data):
        """Copy first-interior material values through active CPML slabs."""
        counts = self._pml_material_edge_counts(fields.permittivity, pml_data)
        host = getattr(fields, "region_setup", False)
        yee_materials = getattr(fields, "yee_materials", {})
        materials = {
            name: getattr(fields, name)
            for name in ("permittivity", "conductivity", "permeability")
        } | yee_materials
        for name, source in materials.items():
            if not isinstance(source, RegionArray):
                source = np.asarray(source)
            dictionary = plane_dictionary(source) if host else None
            if dictionary is not None:
                bank, ids = dictionary
                ids = ids.copy()
                rows = []
                changed = False
                for plane in bank:
                    row = plane
                    for _edge, axis, side, count in counts:
                        if axis and 0 < count < source.shape[axis]:
                            dest, ref = _edge_regions(row.shape, axis - 1, side, count)
                            if not np.array_equal(
                                row[dest], np.broadcast_to(row[ref], row[dest].shape)
                            ):
                                if row is plane:
                                    row = plane.copy()
                                row[dest] = row[ref]
                                changed = True
                    rows.append(row)
                for _edge, axis, side, count in counts:
                    if axis == 0 and 0 < count < ids.size:
                        dest, ref = _edge_regions(ids.shape, 0, side, count)
                        ids[dest] = ids[ref]
                if changed or not np.array_equal(ids, dictionary[1]):
                    value = mapped_planes(rows, ids[None, :])[0]
                    if name in yee_materials:
                        yee_materials[name] = value
                    else:
                        setattr(fields, name, value)
                continue
            if source.ndim == 0 or (
                host and not _extrusion_changes_material(source, counts)
            ):
                continue
            if host and name in yee_materials:
                yee_materials[name] = _extruded_yee_material(source, counts)
                continue
            # CPML extrusion maps each axis independently. An axis that repeats
            # a single sample still repeats that sample after its boundary copy.
            material = np.array(broadcast_base(source) if host else source, copy=True)
            for _edge, axis, side, count in counts:
                if count <= 0 or count >= material.shape[axis]:
                    continue
                destination, reference = _edge_regions(
                    material.shape, axis, side, count
                )
                material[destination] = material[reference]
            value = (
                np.broadcast_to(material, source.shape)
                if host
                else jnp.asarray(material, dtype=source.dtype)
            )
            if name in yee_materials:
                yee_materials[name] = value
            else:
                setattr(fields, name, value)

    @staticmethod
    def _pml_edge_material_varies(material, axis: int, side: str, count: int) -> bool:
        # Map storage axes to named physical walls once so every boundary path uses
        # the same convention.
        mat = np.asarray(material)
        slab, reference = _edge_regions(mat.shape, axis, side, count)
        return bool(np.any(np.abs(mat[slab] - mat[reference]) > 1e-9))

    def _compute_1d_profile(self, coords, length, low_active, high_active):
        """Compute 1D graded-sigma profile along an axis."""
        # Build this profile on its exact staggered support to avoid interpolation
        # inside timestep kernels.
        sigma = jnp.zeros_like(coords)
        thickness = self._physical_thickness()
        if self.spec.sigma_max is None:
            raise ValueError("PML profile parameters must be resolved before sampling.")

        for active, distance in (
            (low_active, thickness - coords),
            (high_active, coords - (length - thickness)),
        ):
            if active:
                sigma = (
                    sigma
                    + self.spec.sigma_max
                    * (jnp.clip(distance, 0.0, None) / thickness) ** self.spec.m
                )

        return sigma

    def _compute_1d_cpml_profile(self, coords, length, low_active, high_active):
        """Compute 1D CPML sigma/kappa/alpha profiles."""
        coords = np.asarray(coords, dtype=jax.dtypes.canonicalize_dtype(coords.dtype))
        if self.cell_thickness is not None:
            length = float(coords.size)
            coords = np.arange(coords.size, dtype=np.float32) + 0.5
            thickness = max(float(self.cell_thickness), 1e-30)
        else:
            thickness = max(self._physical_thickness(), 1e-30)
        if self.spec.sigma_max is None or self.spec.alpha_max is None:
            raise ValueError(
                "CPML profile parameters must be resolved before sampling."
            )
        sigma, kappa, alpha = (
            np.zeros_like(coords),
            np.ones_like(coords),
            np.zeros_like(coords),
        )
        for active, dist in (
            (low_active, thickness - coords),
            (high_active, coords - (length - thickness)),
        ):
            if active:
                graded = np.clip(np.clip(dist, 0.0, None) / thickness, 0.0, 1.0)
                ramp = graded**self.spec.m
                sigma = sigma + self.spec.sigma_max * ramp
                kappa = np.where(
                    dist > 0, 1.0 + (self.spec.kappa_max - 1.0) * ramp, kappa
                )
                alpha = np.where(dist > 0, self.spec.alpha_max * (1.0 - graded), alpha)
        return sigma, kappa, alpha

    def _compute_fdtdx_staggered_profile_1d(
        self,
        total_samples,
        spacing,
        low_active,
        high_active,
        *,
        sample_kind,
        domain_cells=None,
        sigma_order=None,
        kappa_order=None,
        alpha_order=None,
        sample_coordinates=None,
        domain_bounds=None,
    ):
        """Compute a 1D CPML profile using FDTDX-style discrete Yee offsets."""

        # 1. Start from vacuum CPML values and convert the physical thickness to an integer
        # cell count used by FDTDX's discrete grading convention.
        if sample_kind not in ("E", "H"):
            raise ValueError(f"Unsupported CPML sample kind {sample_kind!r}")
        samples = int(total_samples)
        cells = (
            samples - (sample_kind == "E")
            if domain_cells is None
            else int(domain_cells)
        )
        if cells <= 0:
            raise ValueError("CPML domain_cells must be positive.")

        # Explicit distances grade a stretched grid in metres. Uniform and default
        # cell-count layers use the same normalized distances in cell coordinates.
        if sample_coordinates is not None and self.cell_thickness is None:
            if domain_bounds is None:
                raise ValueError(
                    "Physical CPML sample coordinates require domain_bounds."
                )
            lo, hi = map(float, domain_bounds)
            coords = np.asarray(sample_coordinates, dtype=np.float32)
            width = self._physical_thickness()
        else:
            lo, hi = 0.0, float(cells)
            coords = np.arange(samples, dtype=np.float32) + np.float32(
                0.5 if sample_kind == "H" else 0
            )
            count = self.cell_thickness
            if count is None:
                count = round(self._physical_thickness() / max(float(spacing), 1e-30))
            width = float(max(int(count), 1))

        sigma_order = float(self.spec.m if sigma_order is None else sigma_order)
        kappa_order = float(self.spec.m if kappa_order is None else kappa_order)
        alpha_order = float(1.0 if alpha_order is None else alpha_order)
        sigma = np.zeros(samples, dtype=np.float32)
        kappa, alpha = np.ones_like(sigma), np.zeros_like(sigma)
        one = np.float32(1)
        for active, distance in (
            (low_active, width - (coords - lo)),
            (high_active, coords - (hi - width)),
        ):
            if not active:
                continue
            depth = np.clip(distance, 0.0, width)
            mask = depth > 0.0
            u = np.clip(
                np.asarray(depth / max(width, 1e-30), dtype=np.float32), 0.0, 1.0
            )
            s = np.asarray(self.spec.sigma_max, dtype=np.float32) * np.power(
                u, sigma_order
            )
            k = one + (
                np.asarray(self.spec.kappa_max, dtype=np.float32) - one
            ) * np.power(u, kappa_order)
            a = np.asarray(self.spec.alpha_max, dtype=np.float32) * np.power(
                one - u, alpha_order
            )
            # Opposite slabs may overlap in a short domain.
            sigma = np.where(mask, np.maximum(sigma, s), sigma)
            kappa = np.where(mask, np.maximum(kappa, k), kappa)
            alpha = np.where(mask, np.maximum(alpha, a), alpha)
        return sigma, kappa, alpha

    def _create_profiles(self, fields: Any, domain_size: tuple) -> dict[str, Any]:
        shape = fields.permittivity.shape
        dims = len(shape)
        is_3d = dims == 3
        edges = set(edges_for_dimension(self.spec.edges, is_3d))
        geometry = _rectilinear_geometry(fields)
        cpml = self.spec.formulation == "cpml"
        families = ("sigma", "kappa", "alpha")
        out: dict[str, Any] = {"formulation": self.spec.formulation}
        if not cpml:
            out.update({f"sigma_{name}": jnp.zeros(shape) for name in "xyz"})
            out["mask"] = jnp.zeros(shape, dtype=bool)

        axes = {}
        for i, name in enumerate("xyz"[:dims]):
            axis = dims - 1 - i
            cells, length = shape[axis], domain_size[i]
            low, high = (face in edges for face in _AXIS_FACES[name])
            axes[name] = cells, length, low, high
            if geometry is None:
                coords = (np if cpml else jnp).linspace(0, length, cells)
            else:
                coords = geometry.centers(name) - geometry.axis_edges(name)[0]
            support = [1] * dims
            support[axis] = cells
            if cpml:
                values = self._compute_1d_cpml_profile(coords, length, low, high)
                for family, value in zip(families, values, strict=True):
                    out[f"{family}_{name}"] = value.reshape(support)
            else:
                sigma = self._compute_1d_profile(jnp.asarray(coords), length, low, high)
                grid = jnp.broadcast_to(sigma.reshape(support), shape)
                out[f"sigma_{name}"] = grid
                out["mask"] |= grid > 0
        if not cpml:
            return out

        polarization = "tm" if is_3d else fields.polarization_2d
        staggered = out
        if not is_3d:
            out.update(
                sigma_z=np.zeros((1, 1)),
                kappa_z=np.ones((1, 1)),
                alpha_z=np.zeros((1, 1)),
            )
            out["mask"] = (out["sigma_x"] > 0) | (out["sigma_y"] > 0)
            staggered = {}
            out[f"{polarization}_xy_cpml"] = staggered
        for kind in ("H", "E"):
            for term in yee_curl_terms(kind, is_3d, polarization):
                name = term.direction
                cells, length, low, high = axes[name]
                samples = getattr(fields, term.target).shape[term.axis]
                coordinates = bounds = None
                if geometry is not None:
                    walls = geometry.axis_edges(name)
                    coordinates = walls if kind == "E" else geometry.centers(name)
                    bounds = walls[0], walls[-1]
                values = self._compute_fdtdx_staggered_profile_1d(
                    samples,
                    float(length) / max(cells, 1),
                    low,
                    high,
                    sample_kind=kind,
                    domain_cells=cells,
                    sample_coordinates=coordinates,
                    domain_bounds=bounds,
                )
                support = [1] * dims
                support[term.axis] = samples
                for family, value in zip(families, values, strict=True):
                    staggered[f"{term.profile}_{family}"] = value.reshape(support)
        return out


def compile_absorber_regions(
    spec, fields, domain_size, resolution, dt
) -> Mapping[str, Any]:
    """Compile an absorbing Device boundary for one discretized field grid."""
    return _AbsorberCompiler(spec).compile_absorber_regions(
        fields, domain_size, resolution, dt
    )


def _extrusion_changes_material(material, edge_counts):
    """Check exact CPML extension without a full-volume copy or slab scratch."""
    if isinstance(material, np.ndarray):
        material = broadcast_base(material)
    for _edge, axis, side, count in edge_counts:
        if count <= 0 or count >= material.shape[axis]:
            continue
        slab, reference = _edge_regions(material.shape, axis, side, count)
        shape = list(material.shape)
        shape[axis] = count
        for tile in tiles(shape, material.dtype):
            start = slab[axis].start
            k = tile[axis]
            values = (
                *tile[:axis],
                slice(start + k.start, start + k.stop),
                *tile[axis + 1 :],
            )
            ref = (*tile[:axis], reference[axis], *tile[axis + 1 :])
            a = material[values]
            b = np.broadcast_to(material[ref], a.shape)
            if not np.array_equal(a, b) and not np.array_equal(a, b, equal_nan=True):
                return True
    return False


def _extruded_yee_material(material, edge_counts):
    """Apply CPML copies as coordinate maps over the original Yee storage."""
    coordinates = tuple(np.arange(n) for n in material.shape)
    for _, axis, side, count in edge_counts:
        if 0 < count < material.shape[axis]:
            slab, reference = _edge_regions(material.shape, axis, side, count)
            indices = coordinates[axis]
            indices[slab[axis]] = indices[reference[axis]]

    def read(region):
        indices = tuple(
            values[key] for key, values in zip(region, coordinates, strict=True)
        )
        # Maps are monotone and each increment is 0 or 1. Interior tiles can
        # keep their strided views into the raster without a gather.
        if all(v.size and v[-1] - v[0] + 1 == v.size for v in indices):
            return material[tuple(slice(v[0], v[-1] + 1) for v in indices)]
        return material[np.ix_(*indices)]

    return RegionArray(material.shape, material.dtype, read)


def lower_boundaries(
    material_grid: MaterialGrid,
    component_shapes,
    boundaries,
    domain_size,
    dt: float,
    *,
    polarization_2d: str = "tm",
    plane_2d: str = "xy",
    region_setup=False,
) -> BoundaryData:
    """Lower the complete boundary tuple once for Simulation compilation."""
    boundaries = normalize_boundaries(boundaries)
    workspace = _BoundaryGrid(
        material_grid,
        component_shapes,
        region_setup=region_setup,
        scalar_constants=_scalar_constants_allowed(material_grid, boundaries),
    )
    profiles: Mapping[str, Any] | None = None
    for boundary in boundaries:
        if not isinstance(boundary, (PML, Absorber)):
            continue
        contribution = compile_absorber_regions(
            boundary,
            workspace,
            tuple(float(value) for value in domain_size),
            material_grid.resolution,
            dt,
        )
        profiles = (
            dict(contribution)
            if profiles is None
            else cast(Mapping[str, Any], _merge_profiles(profiles, contribution))
        )
    return BoundaryData(
        workspace.permittivity,
        workspace.conductivity,
        workspace.permeability,
        workspace.yee_materials,
        profiles,
        compile_metallic_masks(
            component_shapes,
            material_grid.shape,
            boundaries,
            polarization_2d=polarization_2d,
            region_setup=region_setup,
        ),
        resolve_metallic_edges(boundaries, len(material_grid.shape) == 3),
        periodic_storage_axes(
            boundaries,
            is_3d=len(material_grid.shape) == 3,
            plane_2d=plane_2d,
        ),
    )
