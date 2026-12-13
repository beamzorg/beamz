from __future__ import annotations

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from beamz._cache_tokens import HashToken, dataclass_cache_spec
from beamz._plane_array import material_planes, mean_diagonal, plane_owner
from beamz._region_array import broadcast_base, tiles
from beamz.design.grid import RectilinearGrid
from beamz.devices._immutable import readonly_array
from beamz.lattice import (
    _ACTIVE_2D,
    _MATERIAL_SUPPORTS,
    component_shapes,
    normalize_polarization_2d,
)

_SUPPORTS = {
    None: _MATERIAL_SUPPORTS,
    **{
        pol: {k: s for k, s in _MATERIAL_SUPPORTS.items() if s.component in active}
        for pol, active in _ACTIVE_2D.items()
    },
}


def _tensor_diagonal(values) -> np.ndarray:
    tensor = np.asarray(values)
    if tensor.shape[0] == 1:
        return np.broadcast_to(tensor, (3, *tensor.shape[1:]))
    return tensor[:3]


def _tensor_off_diagonal(values) -> np.ndarray:
    tensor = np.asarray(values)
    return tensor[3:] if tensor.shape[0] == 6 else np.zeros((0,), dtype=tensor.dtype)


def _support_diagonal(values, axis: int) -> np.ndarray:
    tensor = np.asarray(values)
    if tensor.ndim < 2 or tensor.shape[0] not in (1, 3, 6):
        raise ValueError(f"Yee tensor has invalid compact shape {tensor.shape}.")
    return tensor[0 if tensor.shape[0] == 1 else axis]


def _allclose_bounded(
    values: Any = "", target: Any = "", *, rtol: float = 1e-5, atol: float = 1e-8
) -> bool:
    array = np.asarray(values)
    if not array.size:
        return True
    source_planes = material_planes(array, unique=True)
    if source_planes is not None and np.ndim(target) == 0:
        return all(
            np.allclose(plane, target, rtol=rtol, atol=atol) for plane in source_planes
        )
    array, reference = np.broadcast_arrays(array, np.asarray(target))
    # An axis repeated in both operands contributes a single comparison.
    compact = tuple(
        slice(0, 1) if left == right == 0 else slice(None)
        for left, right in zip(array.strides, reference.strides, strict=True)
    )
    array, reference = array[compact], reference[compact]
    chunks = np.nditer(
        (array, reference),
        flags=["external_loop", "buffered"],
        op_flags=[["readonly"], ["readonly"]],
        buffersize=262144,
        order="K",
    )
    return all(
        np.allclose(chunk, expected, rtol=rtol, atol=atol) for chunk, expected in chunks
    )


def _validate_permeability(values) -> None:
    array = np.asarray(values)
    physical = material_planes(array, unique=True)
    checks = (broadcast_base(array),) if physical is None else physical
    if any(
        not np.all(np.isfinite(check[part]) & (check[part] > 0))
        for check in checks
        for part in tiles(check.shape, check.dtype)
    ):
        raise ValueError("MaterialGrid permeability must be finite and positive.")


def _material_snapshot(value, *, owned=False) -> np.ndarray:
    """Own an exact snapshot, storing large bitwise-constant arrays once."""
    array = np.asarray(value)
    if plane_owner(array) is not None:
        return array
    base = broadcast_base(array)
    if base.size < array.size:
        # Copy the independent values just as for dense input. Keep the logical
        # shape of layered/constant media without expanding references into voxels.
        return np.broadcast_to(_material_snapshot(base, owned=owned), array.shape)
    if array.nbytes >= 1 << 20 and array.dtype.kind in "biufc" and array.size:
        scalar = np.array(array.flat[0], dtype=array.dtype)
        itemsize = array.dtype.itemsize
        bit_type = np.dtype(f"u{itemsize}" if itemsize <= 8 else f"V{itemsize}")
        bits = scalar.reshape(1).view(bit_type)[0]
        chunks = np.nditer(
            array,
            flags=["external_loop", "buffered"],
            op_flags=["readonly"],
            buffersize=262144,
            order="K",
        )
        if all(
            np.all(np.ascontiguousarray(chunk).view(bit_type) == bits)
            for chunk in chunks
        ):
            scalar.setflags(write=False)
            return np.broadcast_to(scalar, array.shape)
    if owned:
        root = array
        while isinstance(root.base, np.ndarray):
            root = root.base
        # Reusing a sliced diagonal must not retain discarded tensor components.
        if root.nbytes == array.nbytes:
            array.setflags(write=False)
            return array
    return readonly_array(array)


@dataclass(frozen=True, slots=True, eq=False)
class MaterialGrid:
    """Store immutable cell summaries and optional direct Yee coefficients.

    Parameters
    ----------
    permittivity : array-like
        Relative-permittivity samples in ``(y, x)`` or ``(z, y, x)`` order.
    conductivity : array-like
        Electrical-conductivity samples in siemens per metre.
    permeability : array-like
        Relative-permeability samples matching ``permittivity``.
    resolution : float
        Legacy representative cell size in metres. Numerical consumers use
        ``grid``; for rectilinear grids this is the smallest active-axis spacing.
    shape : tuple of int
        Material array shape. It must follow array storage order, not public
        coordinate order.
    yee_materials : mapping, optional
        Componentwise material arrays already sampled at Yee supports.
    tensors : mapping, optional
        Packed symmetric cell tensors retained for compatible mode solving.
    yee_tensors : mapping, optional
        Full symmetric permittivity tensors sampled at electric Yee supports and,
        for cross coupling, at the shared grid nodes.
    smoothing : str, default="volume"
        Raster smoothing policy that produced the coefficients.
    origin : tuple of float, default=(0, 0, 0)
        Physical coordinate of the first x, y, and z grid edges.
    polarization : {"tm", "te"}, optional
        Active component family for a two-dimensional solver grid. Three-dimensional
        grids leave this unset.
    magnetic_tensors : mapping, optional
        Packed symmetric relative-permeability tensors at the magnetic Yee
        supports (``mu_hx``, ``mu_hy``, ``mu_hz``) and at cell centers
        (``mu_cell``), the shared location of magnetic cross coupling. Present
        only when some permeability differs from one.
    tensor_dispersion : tuple, optional
        ``(AnisotropicMedium, cell_fraction)`` pairs for media with tensor
        poles; ``cell_fraction`` is the medium's volume fraction per cell.
    grid : RectilinearGrid, optional
        Realized physical cell edges. When omitted, a uniform grid is constructed
        from ``shape``, ``resolution``, and ``origin``.

    Notes
    -----
    Input arrays are copied and made read-only. Content fingerprints are computed
    once when value comparison or an explicit canonical specification needs them.
    """

    permittivity: npt.ArrayLike
    conductivity: npt.ArrayLike
    permeability: npt.ArrayLike
    resolution: float
    shape: tuple[int, ...]
    yee_materials: Mapping[str, npt.ArrayLike] = field(default_factory=dict)
    tensors: Mapping[str, npt.ArrayLike] = field(default_factory=dict)
    smoothing: str = "volume"
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    polarization: Literal["tm", "te"] | None = None
    yee_tensors: Mapping[str, npt.ArrayLike] = field(default_factory=dict)
    grid: RectilinearGrid | None = None
    dispersion: tuple = ()
    dispersion_interfaces: tuple = ()
    magnetic_tensors: Mapping[str, npt.ArrayLike] = field(default_factory=dict)
    tensor_dispersion: tuple = ()
    _owned_raster_arrays: InitVar[bool] = False
    _cache_spec: HashToken = field(default=None, init=False, repr=False)

    def __post_init__(self, _owned_raster_arrays: bool) -> None:
        resolution = float(self.resolution)
        if not np.isfinite(resolution) or resolution <= 0.0:
            raise ValueError("MaterialGrid resolution must be finite and positive.")
        object.__setattr__(self, "resolution", resolution)
        shape = tuple(int(v) for v in self.shape)
        if len(shape) not in (2, 3) or any(value <= 0 for value in shape):
            raise ValueError(
                "MaterialGrid shape must contain two or three positive counts."
            )
        object.__setattr__(self, "shape", shape)
        polarization = self.polarization
        if len(shape) == 2:
            polarization = normalize_polarization_2d(polarization or "tm")
        elif polarization is not None:
            raise ValueError("MaterialGrid polarization applies only to 2D grids.")
        object.__setattr__(self, "polarization", polarization)
        for name in ("permittivity", "conductivity", "permeability"):
            values = _material_snapshot(getattr(self, name), owned=_owned_raster_arrays)
            object.__setattr__(self, name, values)
            actual = values.shape
            if name == "permeability":
                _validate_permeability(values)
            if actual == ():
                continue
            if actual != shape:
                raise ValueError(f"{name} has shape {actual}, expected {shape}.")
        for name in ("yee_materials", "tensors", "yee_tensors", "magnetic_tensors"):
            values = {
                str(key): _material_snapshot(value, owned=_owned_raster_arrays)
                for key, value in dict(getattr(self, name)).items()
            }
            object.__setattr__(self, name, MappingProxyType(values))
        shapes = component_shapes(self.shape, self.polarization or "tm")
        self._validate_dispersion()
        smoothing = str(self.smoothing).strip().lower()
        if self.dispersion_interfaces and smoothing != "farjadpour_diagonal":
            raise ValueError(
                "Dispersive interfaces require diagonal Farjadpour smoothing."
            )
        if self.dispersion and smoothing == "farjadpour_full":
            raise ValueError(
                "Dispersive material grids support volume or diagonal Farjadpour coefficients."
            )
        if smoothing not in {"volume", "farjadpour_diagonal", "farjadpour_full"}:
            raise ValueError("Unknown material-grid smoothing mode.")
        object.__setattr__(self, "smoothing", smoothing)
        origin = tuple(float(value) for value in self.origin)
        if len(origin) != 3 or not np.all(np.isfinite(origin)):
            raise ValueError("MaterialGrid origin must contain three finite values.")
        grid = self.grid
        if grid is None:
            xyz_shape = (shape[-1], shape[-2], shape[0] if len(shape) == 3 else 1)
            grid = RectilinearGrid.from_spacing(xyz_shape, resolution, origin=origin)
        elif not isinstance(grid, RectilinearGrid):
            raise TypeError("MaterialGrid grid must be a RectilinearGrid or None.")
        expected_shape = grid.shape_zyx[-len(shape) :]
        if shape != expected_shape or (len(shape) == 2 and grid.shape[2] != 1):
            raise ValueError(
                f"MaterialGrid grid has storage shape {expected_shape}, expected {shape}."
            )
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "origin", grid.origin)
        realized_resolution = min(grid.min_spacings[: len(shape)])
        if self.metric_kind == "isotropic_uniform" and np.isclose(
            resolution, realized_resolution, rtol=1e-12, atol=0.0
        ):
            # Preserve the caller's exact scalar on the legacy uniform path. Edge
            # differencing may differ from it by a few floating-point ulps.
            realized_resolution = resolution
        object.__setattr__(self, "resolution", realized_resolution)
        unknown_yee = self.yee_materials.keys() - _MATERIAL_SUPPORTS.keys()
        if unknown_yee:
            raise ValueError(
                f"Unknown Yee material fields: {', '.join(sorted(unknown_yee))}."
            )
        for name, values in self.yee_materials.items():
            support = _MATERIAL_SUPPORTS[name]
            if support.cell == "permeability":
                _validate_permeability(values)
            expected = shapes[support.component]
            actual = np.asarray(values).shape
            if actual != expected:
                raise ValueError(f"{name} has shape {actual}, expected {expected}.")
        if self.metric_kind != "isotropic_uniform":
            required = set()
            for cell_name in ("permittivity", "conductivity", "permeability"):
                values = np.asarray(getattr(self, cell_name))
                if (
                    values.ndim
                    and values.size > 1
                    and not _allclose_bounded(values, values.flat[0], rtol=0, atol=0)
                ):
                    required.update(
                        k
                        for k, s in _SUPPORTS[polarization].items()
                        if s.cell == cell_name
                    )
            missing = required - set(self.yee_materials)
            if missing:
                raise ValueError(
                    "Heterogeneous rectilinear MaterialGrid values require direct "
                    "Yee-support materials. Missing: "
                    f"{', '.join(sorted(missing))}. Construct the grid with "
                    "MaterialGrid.from_raster_result() or provide yee_materials."
                )
        unknown_tensors = set(self.tensors) - {"epsilon", "mu", "conductivity"}
        if unknown_tensors:
            raise ValueError(
                f"Unknown cell tensors: {', '.join(sorted(unknown_tensors))}."
            )
        for name, values in self.tensors.items():
            actual = np.asarray(values).shape
            if actual[:1] not in ((1,), (3,), (6,)) or actual[1:] != shape:
                raise ValueError(f"{name} tensor has invalid compact shape {actual}.")
            if name == "mu":
                _validate_permeability(_tensor_diagonal(values))
        self._validate_support_tensors(shapes)
        self._validate_tensor_dispersion()

    def _validate_support_tensors(self, shapes: dict[str, tuple[int, ...]]) -> None:
        cell_tensor = self.tensors.get("mu")
        if (
            not self.magnetic_tensors
            and cell_tensor is not None
            and not _allclose_bounded(
                _tensor_off_diagonal(cell_tensor), 0, rtol=0, atol=1e-10
            )
        ):
            raise ValueError(
                "Off-diagonal magnetic coupling requires magnetic_tensors."
            )
        for label, tensors, cell, extra, shape in (
            (
                "Yee permittivity",
                self.yee_tensors,
                "permittivity",
                "eps_node",
                tuple(n + 1 for n in self.shape),
            ),
            ("magnetic", self.magnetic_tensors, "permeability", "mu_cell", self.shape),
        ):
            if not tensors:
                continue
            expected_shapes = {
                k: shapes[s.component]
                for k, s in _MATERIAL_SUPPORTS.items()
                if s.cell == cell
            }
            expected_shapes[extra] = shape
            unknown = tensors.keys() - expected_shapes.keys()
            if unknown:
                raise ValueError(
                    f"Unknown {label} tensors: {', '.join(sorted(unknown))}."
                )
            if cell == "permeability" and "mu_cell" not in tensors:
                raise ValueError(
                    "Magnetic tensors require the cell-centered mu_cell tensor."
                )
            for name, values in tensors.items():
                actual = np.asarray(values).shape
                expected = expected_shapes[name]
                if actual[:1] not in ((1,), (3,), (6,)) or actual[1:] != expected:
                    raise ValueError(
                        f"{name} tensor has shape {actual}, expected compact "
                        f"(1|3|6, {', '.join(map(str, expected))})."
                    )
                if cell == "permeability":
                    _validate_permeability(_tensor_diagonal(values))
                    if len(self.shape) == 2 and not _allclose_bounded(
                        _tensor_off_diagonal(values)[1:], 0, rtol=0, atol=1e-10
                    ):
                        raise ValueError(
                            "A 2D simulation requires permeability without xz or yz coupling."
                        )

    def _validate_tensor_dispersion(self):
        from beamz.design.anisotropic import AnisotropicMedium

        entries = []
        for medium, fraction in self.tensor_dispersion:
            if not isinstance(medium, AnisotropicMedium) or not (
                medium.is_dispersive or medium.requires_static_correction
            ):
                raise TypeError(
                    "Tensor dispersion entries require dispersive AnisotropicMedium values."
                )
            fraction = np.asarray(fraction, dtype=np.float64)
            if (
                fraction.shape != tuple(self.shape)
                or not np.isfinite(fraction).all()
                or np.any((fraction < 0) | (fraction > 1 + 1e-6))
            ):
                raise ValueError(
                    "Tensor dispersion fractions must be finite cell fractions in [0,1]."
                )
            entries.append((medium, readonly_array(np.clip(fraction, 0.0, 1.0))))
        object.__setattr__(self, "tensor_dispersion", tuple(entries))

    def _validate_dispersion(self):
        from beamz.design.dispersion import PoleResidue

        shapes = component_shapes(self.shape, self.polarization or "tm")
        dispersion = []
        for medium, supports in self.dispersion:
            if not isinstance(medium, PoleResidue):
                raise TypeError(
                    "Dispersive grid entries require PoleResidue materials."
                )
            weights = {}
            for name, value in supports.items():
                value = np.asarray(value)
                if (
                    name not in {"Ex", "Ey", "Ez"}
                    or value.shape != shapes[name]
                    or not np.isfinite(value).all()
                    or np.any((value < 0) | (value > 1))
                ):
                    raise ValueError(
                        "Dispersive weights must be finite Yee-support fractions in [0,1]."
                    )
                weights[name] = readonly_array(value)
            dispersion.append((medium, MappingProxyType(weights)))
        object.__setattr__(self, "dispersion", tuple(dispersion))
        from beamz.design.dispersive_interfaces import DispersiveInterface

        for interface in self.dispersion_interfaces:
            if not isinstance(interface, DispersiveInterface):
                raise TypeError("Expected immutable dispersive interface data.")
            if not self.dispersion or np.any(
                interface.indices >= np.prod(shapes[interface.component])
            ):
                raise ValueError(
                    "Interface indices must belong to a dispersive Yee grid."
                )
        object.__setattr__(
            self, "dispersion_interfaces", tuple(self.dispersion_interfaces)
        )

    @classmethod
    def from_raster_result(
        cls,
        result: Any,
        *,
        dimensions: Literal[2, 3] | None = None,
        polarization: Literal["tm", "te"] = "tm",
        resolution: float | None = None,
        _owned_raster_arrays: bool = False,
    ) -> MaterialGrid:
        """Convert a uniform raster result into the current 2D or 3D solver grid.

        Reduced TMz/TEz output identifies a 2D result automatically. Full output
        remains 3D, including a legitimate one-cell-thick 3D raster; pass
        ``dimensions=2`` explicitly when repurposing full output for 2D.
        """

        support_tensors = dict(getattr(result, "yee_tensors", {}))
        edges = getattr(result, "grid_edges", None)
        if edges is None or len(edges) != 3:
            raise ValueError("RasterResult must retain x, y, and z grid edges.")
        if dimensions is None:
            tm, te = ({s.raster for s in _SUPPORTS[p].values()} for p in ("tm", "te"))
            available = set(support_tensors) & (tm | te)
            if available == tm | te:
                dimensions = 3
            elif available in (tm, te):
                dimensions = 2
            else:
                raise ValueError(
                    "Cannot infer RasterResult dimensionality from its Yee "
                    "components; pass dimensions=2 or dimensions=3 explicitly."
                )
        if dimensions not in (2, 3):
            raise ValueError("dimensions must be 2 or 3.")
        polarization = normalize_polarization_2d(polarization)
        supports = _SUPPORTS[None if dimensions == 3 else polarization]
        missing = {s.raster for s in supports.values()} - set(support_tensors)
        if missing:
            raise ValueError(
                f"RasterResult omits solver components: {', '.join(sorted(missing))}."
            )
        grid = RectilinearGrid(*(np.asarray(axis, dtype=float) for axis in edges))
        representative_resolution = (
            grid.minimum_spacing if resolution is None else float(resolution)
        )
        smoothing = str(getattr(result, "smoothing", "volume"))
        materials = {
            k: _support_diagonal(support_tensors[s.raster], s.diagonal)
            for k, s in supports.items()
        }
        yee_tensors = {
            k: np.asarray(support_tensors[s.raster])
            for k, s in supports.items()
            if s.cell == "permittivity"
        }
        tensors = dict(getattr(result, "tensors", {}))
        missing_tensors = {"epsilon", "mu", "conductivity"} - set(tensors)
        if missing_tensors:
            raise ValueError(
                "RasterResult omits cell tensors: "
                f"{', '.join(sorted(missing_tensors))}."
            )
        epsilon_tensor = np.asarray(tensors["epsilon"])
        mu_tensor = np.asarray(tensors["mu"])
        conductivity_tensor = np.asarray(tensors["conductivity"])
        if np.any(np.abs(_tensor_off_diagonal(conductivity_tensor)) > 1e-10):
            raise ValueError(
                "BeamZ's full-tensor update does not support off-diagonal "
                "conductivity. Use diagonal conductivity coefficients."
            )
        if (
            dimensions == 2
            and epsilon_tensor.shape[0] == 6
            and np.any(np.abs(epsilon_tensor[[4, 5]]) > 1e-10)
        ):
            raise ValueError(
                "A 2D simulation requires permittivity without xz or yz coupling."
            )
        has_full_permittivity = dimensions == 3 or polarization == "te"
        has_full_permittivity = has_full_permittivity and any(
            np.any(np.abs(np.asarray(values)[3:]) > 1e-10)
            for values in yee_tensors.values()
        )
        if has_full_permittivity:
            if "epsilon_node" not in support_tensors:
                raise ValueError(
                    "Full-tensor permittivity requires the node-centered "
                    "off-diagonal raster tensor; rasterize with "
                    "smoothing='farjadpour_full'."
                )
            yee_tensors["eps_node"] = np.asarray(support_tensors["epsilon_node"])
        else:
            yee_tensors = {}
        mu_supports = {
            k: np.asarray(support_tensors[s.raster])
            for k, s in supports.items()
            if s.cell == "permeability"
        }
        unit_mu = all(
            _allclose_bounded(_tensor_diagonal(values), 1.0, rtol=1e-10, atol=1e-12)
            and _allclose_bounded(_tensor_off_diagonal(values), 0.0, rtol=0, atol=1e-12)
            for values in (mu_tensor, *mu_supports.values())
        )
        magnetic_tensors = {} if unit_mu else {**mu_supports, "mu_cell": mu_tensor}
        if dimensions == 2 and epsilon_tensor.shape[1] != 1:
            raise ValueError("A 2D MaterialGrid requires exactly one z cell.")

        def cell_mean(tensor: np.ndarray, family: str) -> np.ndarray:
            diagonal = _tensor_diagonal(tensor)
            if dimensions == 2:
                if family + "z" in _ACTIVE_2D[polarization]:
                    return diagonal[2, 0]
                return 0.5 * (diagonal[0, 0] + diagonal[1, 0])
            if plane_owner(diagonal) is not None:
                shared = mean_diagonal(diagonal)
                if shared is not None:
                    return shared
            # Preserve the three-term reduction on every physical sample.
            spatial = tuple(
                slice(0, 1) if stride == 0 else slice(None)
                for stride in diagonal.strides[1:]
            )
            mean = np.mean(diagonal[(slice(None), *spatial)], axis=0)
            return np.broadcast_to(mean, diagonal.shape[1:])

        epsilon = cell_mean(epsilon_tensor, "E")
        if dimensions == 2:
            materials = {name: value[0] for name, value in materials.items()}
            for fields in (tensors, yee_tensors, magnetic_tensors):
                for name, value in fields.items():
                    fields[name] = np.asarray(value)[:, 0]
        return cls(
            epsilon,
            cell_mean(conductivity_tensor, "E"),
            cell_mean(mu_tensor, "H"),
            representative_resolution,
            tuple(int(value) for value in epsilon.shape),
            materials,
            tensors,
            smoothing,
            grid.origin,
            polarization if dimensions == 2 else None,
            yee_tensors=yee_tensors,
            grid=grid,
            magnetic_tensors=magnetic_tensors,
            _owned_raster_arrays=_owned_raster_arrays,
        )

    def field_arrays(self) -> tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike]:
        """Return permittivity, conductivity, and permeability arrays."""
        return self.permittivity, self.conductivity, self.permeability

    @property
    def metric_kind(
        self,
    ) -> Literal["isotropic_uniform", "axis_uniform", "rectilinear"]:
        """Return the derivative specialization required by active solver axes."""
        assert self.grid is not None
        active_axes = ("x", "y", "z") if len(self.shape) == 3 else ("x", "y")
        return self.grid.metric_kind_for(active_axes)

    @property
    def uses_direct_yee_materials(self) -> bool:
        """Return whether propagation must consume the retained Yee arrays."""

        if not self.yee_materials:
            return False
        if self.dispersion or self.metric_kind != "isotropic_uniform":
            return True
        # Isotropic cells can still have mixed-material native interface samples.
        if (
            self.smoothing in {"farjadpour_diagonal", "farjadpour_full"}
            or self.uses_full_permittivity
        ):
            return True
        for name in ("epsilon", "mu", "conductivity"):
            if name not in self.tensors:
                continue
            diagonal = _tensor_diagonal(self.tensors[name])
            if not (
                _allclose_bounded(diagonal[0], diagonal[1], rtol=1e-10, atol=1e-12)
                and _allclose_bounded(diagonal[0], diagonal[2], rtol=1e-10, atol=1e-12)
            ):
                return True
        return False

    @property
    def uses_full_permittivity(self) -> bool:
        """Return whether propagation needs off-diagonal electric coupling."""

        return any(
            np.any(np.abs(np.asarray(values)[3:]) > 1e-10)
            for values in self.yee_tensors.values()
        )

    @property
    def uses_magnetic_tensors(self) -> bool:
        """Return whether the grid stores packed magnetic tensors."""

        return bool(self.magnetic_tensors)

    @property
    def requires_magnetic_tensor_update(self) -> bool:
        """Return whether the diagonal Yee coefficients cannot handle the update."""
        for medium, _ in self.tensor_dispersion:
            permeability = medium.permeability_matrix
            if np.any(permeability != permeability.T) or np.any(
                medium.magnetic_conductivity_matrix
            ):
                return True
        return self.uses_magnetic_tensors and (
            # Magnetic CCPR uses the tensor plan to map the vacuum H increment
            # through the static permeability before applying the pole correction.
            any(
                getattr(pole, "has_edot", False)
                for medium, _ in self.tensor_dispersion
                for pole in medium.magnetic_poles
            )
            or not (self.magnetic_tensors.keys() - {"mu_cell"})
            <= self.yee_materials.keys()
            or any(
                not _allclose_bounded(
                    _tensor_off_diagonal(values), 0.0, rtol=0, atol=1e-10
                )
                for values in self.magnetic_tensors.values()
            )
        )

    def canonical_spec(self):
        """Return the fingerprint of the owned immutable material snapshot."""
        if self._cache_spec is None:
            object.__setattr__(self, "_cache_spec", dataclass_cache_spec(self))
        return self._cache_spec

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MaterialGrid):
            return NotImplemented
        if self is other:
            return True
        if (self.shape, self.smoothing, self.polarization) != (
            other.shape,
            other.smoothing,
            other.polarization,
        ):
            return False
        return self.canonical_spec() == other.canonical_spec()

    def __hash__(self):
        # Equal snapshots necessarily share these metadata. Hash collisions compare
        # content lazily; ordinary reuse of the same snapshot never scans arrays.
        return hash((self.shape, self.smoothing, self.polarization))


def build_material_grid(
    design,
    resolution,
    *,
    grid_type: str = "auto",
    force_recompute: bool = False,
    progress: bool = False,
    **kwargs,
) -> MaterialGrid:
    """Discretize a design into the immutable solver material grid.

    Parameters
    ----------
    design : Design
        Immutable geometry and material specification to rasterize.
    resolution : float or RectilinearGrid
        Uniform spatial cell size or explicit physical cell edges.
    grid_type : str, default="auto"
        Dimensionality policy: ``"auto"``, ``"2d"``, or ``"3d"``.
    force_recompute : bool, default=False
        Rebuild the grid even when a matching cached discretization exists.
    progress : bool, default=False
        Emit rasterization progress when the design supports it.
    **kwargs
        Additional rasterizer-specific options.

    Returns
    -------
    MaterialGrid
        Read-only cell summaries and compatible direct Yee coefficients.

    """
    return design.rasterize(
        resolution,
        grid_type=grid_type,
        force_recompute=force_recompute,
        progress=progress,
        **kwargs,
    )
