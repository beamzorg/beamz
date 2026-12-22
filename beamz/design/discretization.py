from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import InitVar, dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from beamz import lattice
from beamz._cache_tokens import HashToken, dataclass_cache_spec
from beamz._plane_array import mapped_planes, mean_diagonal, plane_owner
from beamz._region_array import (
    TILE_BYTES,
    _material_tiles,
    broadcast_base,
    tiles,
    uniform_value,
)
from beamz.design.anisotropic import _needs_fraction
from beamz.design.grid import _AXES, RectilinearGrid, _coordinates
from beamz.devices._immutable import readonly_array

_TENSORS = ("epsilon", "mu", "conductivity")
_CELL_FIELDS = {
    spec.raster.partition("_")[0]: spec.cell
    for spec in lattice._MATERIAL_SUPPORTS.values()
}
_SMOOTHING = frozenset(("volume", "farjadpour_diagonal", "farjadpour_full"))
_SUPPORTS = {
    None: lattice._MATERIAL_SUPPORTS,
    **{
        pol: {
            k: s for k, s in lattice._MATERIAL_SUPPORTS.items() if s.component in active
        }
        for pol, active in lattice._ACTIVE_2D.items()
    },
}
_RASTER_FIELDS = {
    plane: {support.raster for support in supports.values()}
    for plane, supports in _SUPPORTS.items()
}


def _checked_tensor(name, values, shape):
    tensor = np.asarray(values)
    if tensor.shape[:1] not in ((1,), (3,), (6,)) or tensor.shape[1:] != shape:
        raise ValueError(
            f"{name} tensor has shape {tensor.shape}, expected compact "
            f"(1|3|6, {', '.join(map(str, shape))})."
        )
    return tensor


def _check_names(values: Mapping, allowed: Any, label: str) -> None:
    unknown = values.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown {label}: {', '.join(sorted(unknown))}.")


def _valid_fraction(
    values: np.ndarray, shape: tuple | None, limit: float = 1.0
) -> bool:
    return (
        values.shape == shape
        and bool(np.isfinite(values).all())
        and not np.any((values < 0) | (values > limit))
    )


def _tensor_diagonal(values) -> np.ndarray:
    tensor = np.asarray(values)
    if tensor.shape[0] == 1:
        return np.broadcast_to(tensor, (3, *tensor.shape[1:]))
    return tensor[:3]


def _tensor_off_diagonal(values) -> np.ndarray:
    tensor = np.asarray(values)
    return tensor[3:] if tensor.shape[0] == 6 else np.zeros((0,), dtype=tensor.dtype)


def _support_diagonal(values, axis: int, plane=None) -> np.ndarray:
    tensor = np.asarray(values)
    if tensor.ndim < 2 or tensor.shape[0] not in (1, 3, 6):
        raise ValueError(f"Yee tensor has invalid compact shape {tensor.shape}.")
    diagonal = tensor[0 if tensor.shape[0] == 1 else axis]
    return diagonal if plane is None else diagonal[0]


def _cell_mean(tensor: np.ndarray, family: str, plane: str | None) -> np.ndarray:
    diagonal = _tensor_diagonal(tensor)
    if plane is not None:
        if family + "z" in lattice._ACTIVE_2D[plane]:
            return diagonal[2, 0]
        return 0.5 * (diagonal[0, 0] + diagonal[1, 0])
    if plane_owner(diagonal) is not None:
        shared = mean_diagonal(diagonal)
        if shared is not None:
            return shared
    # Preserve the three-term reduction on every physical sample.
    mean = np.mean(_tensor_diagonal(broadcast_base(diagonal)), axis=0)
    return np.broadcast_to(mean, diagonal.shape[1:])


def _has_cross_terms(tensors: Iterable[Any], *, dtype: Any = None) -> bool:
    """Check only the packed cross terms, without expanding diagonal tensors."""
    return any(
        np.any(np.abs(np.asarray(block, dtype=dtype)) > 1e-10)
        for tensor in tensors
        for block in _material_tiles(_tensor_off_diagonal(tensor))
    )


def _allclose_bounded(
    values: Any = "", target: Any = "", *, rtol: float = 1e-5, atol: float = 1e-8
) -> bool:
    if np.ndim(target) == 0:
        # Match the dtype promotion of the broadcast comparison. Mapped
        # planes historically compare directly to the supplied scalar.
        if plane_owner(values) is None:
            target = np.asarray(target)
        return all(
            np.allclose(block, target, rtol=rtol, atol=atol)
            for block in _material_tiles(values)
        )
    array = np.asarray(values)
    if not array.size:
        return True
    array, reference = np.broadcast_arrays(array, np.asarray(target))
    # An axis repeated in both operands contributes a single comparison.
    shape = tuple(
        1 if left == right == 0 else length
        for length, left, right in zip(
            array.shape, array.strides, reference.strides, strict=True
        )
    )
    return all(
        np.allclose(array[part], reference[part], rtol=rtol, atol=atol)
        for part in tiles(shape, array.dtype, 262144 * array.itemsize)
    )


def _validate_permeability(values) -> None:
    for block in _material_tiles(values):
        if not np.all(np.isfinite(block) & (block > 0)):
            raise ValueError("MaterialGrid permeability must be finite and positive.")


def _magnetic_coupling(tensor, start=0):
    cross = _tensor_off_diagonal(tensor)[start:]
    return not _allclose_bounded(cross, 0, rtol=0, atol=1e-10)


def _layered_snapshot(array):
    """Own repeated float32 planes once, retaining the exact input bits."""
    if not (
        array.ndim == 3
        and 4 <= len(array) <= 128
        and array.dtype == np.float32
        and array.flags.c_contiguous
        and array.nbytes >= TILE_BYTES
        and array[0].size <= TILE_BYTES
    ):
        return None
    bits = array.view(np.uint32)
    starts = [0]
    for z in range(1, len(bits)):
        if not np.array_equal(bits[z], bits[z - 1]):
            starts.append(z)
            if 4 * len(starts) > len(array):
                return None
    ids = np.searchsorted(starts, np.arange(len(array)), side="right") - 1
    try:
        return mapped_planes(array[starts], ids[None, :])[0]
    except (ImportError, AttributeError):
        return None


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
        size = array.itemsize
        bits = array.view(f"u{size}" if size <= 8 else f"V{size}")
        if uniform_value(bits) is not None:
            scalar = np.array(array.flat[0], dtype=array.dtype)
            scalar.setflags(write=False)
            return np.broadcast_to(scalar, array.shape)
    if not owned:
        layered = _layered_snapshot(array)
        if layered is not None:
            return layered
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
        if not 0 < resolution < np.inf:
            raise ValueError("MaterialGrid resolution must be finite and positive.")
        shape = tuple(map(int, self.shape))
        if len(shape) not in (2, 3) or any(value <= 0 for value in shape):
            raise ValueError(
                "MaterialGrid shape must contain two or three positive counts."
            )
        object.__setattr__(self, "shape", shape)
        polarization = self.polarization
        if len(shape) == 2:
            polarization = lattice.normalize_polarization_2d(polarization or "tm")
        elif polarization is not None:
            raise ValueError("MaterialGrid polarization applies only to 2D grids.")
        object.__setattr__(self, "polarization", polarization)
        for name in _CELL_FIELDS.values():
            values = _material_snapshot(getattr(self, name), owned=_owned_raster_arrays)
            object.__setattr__(self, name, values)
            if name == "permeability":
                _validate_permeability(values)
            if values.shape and values.shape != shape:
                raise ValueError(f"{name} has shape {values.shape}, expected {shape}.")
        for name in ("yee_materials", "tensors", "yee_tensors", "magnetic_tensors"):
            values = {
                str(key): _material_snapshot(value, owned=_owned_raster_arrays)
                for key, value in dict(getattr(self, name)).items()
            }
            object.__setattr__(self, name, MappingProxyType(values))
        shapes = lattice.component_shapes(self.shape, self.polarization or "tm")
        self._validate_dispersion(shapes)
        origin = _coordinates(self.origin, "origin")
        xyz_shape = (shape[-1], shape[-2], shape[0] if len(shape) == 3 else 1)
        grid = self.grid
        if grid is None:
            grid = RectilinearGrid.from_spacing(xyz_shape, resolution, origin=origin)
        elif not isinstance(grid, RectilinearGrid):
            raise TypeError("MaterialGrid grid must be a RectilinearGrid or None.")
        if grid.shape != xyz_shape:
            raise ValueError(
                f"MaterialGrid grid has storage shape {grid.shape_zyx}, expected {shape}."
            )
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "origin", grid.origin)
        realized = min(grid.min_spacings[: len(shape)])
        isotropic = self.metric_kind == "isotropic_uniform"
        if isotropic and np.isclose(resolution, realized, rtol=1e-12, atol=0.0):
            # Preserve the caller's exact scalar on the legacy uniform path. Edge
            # differencing may differ from it by a few floating-point ulps.
            realized = resolution
        object.__setattr__(self, "resolution", realized)
        supports = lattice._MATERIAL_SUPPORTS
        _check_names(self.yee_materials, supports, "Yee material fields")
        for name, values in self.yee_materials.items():
            support = supports[name]
            if support.cell == "permeability":
                _validate_permeability(values)
            expected = shapes[support.component]
            actual = np.asarray(values).shape
            if actual != expected:
                raise ValueError(f"{name} has shape {actual}, expected {expected}.")
        if not isotropic:
            varying = {
                name
                for name in _CELL_FIELDS.values()
                if (values := np.asarray(getattr(self, name))).size > 1
                and uniform_value(values) is None
            }
            active = _SUPPORTS[polarization]
            missing = {
                key for key, spec in active.items() if spec.cell in varying
            } - self.yee_materials.keys()
            if missing:
                raise ValueError(
                    "Heterogeneous rectilinear MaterialGrid values require direct "
                    "Yee-support materials. Missing: "
                    f"{', '.join(sorted(missing))}. Construct the grid with "
                    "MaterialGrid.from_raster_result() or provide yee_materials."
                )
        _check_names(self.tensors, _TENSORS, "cell tensors")
        for name, values in self.tensors.items():
            _checked_tensor(name, values, shape)
            if name == "mu":
                _validate_permeability(_tensor_diagonal(values))
        self._validate_support_tensors(shapes)
        self._validate_tensor_dispersion()

    def _validate_support_tensors(self, shapes: dict[str, tuple[int, ...]]) -> None:
        cell = self.tensors.get("mu")
        if not self.magnetic_tensors and cell is not None and _magnetic_coupling(cell):
            raise ValueError(
                "Off-diagonal magnetic coupling requires magnetic_tensors."
            )
        nodes = tuple(n + 1 for n in self.shape)
        for label, tensors, cell, extra, shape in (
            ("Yee permittivity", self.yee_tensors, "permittivity", "eps_node", nodes),
            ("magnetic", self.magnetic_tensors, "permeability", "mu_cell", self.shape),
        ):
            if not tensors:
                continue
            expected_shapes = {
                k: shapes[s.component]
                for k, s in lattice._MATERIAL_SUPPORTS.items()
                if s.cell == cell
            }
            expected_shapes[extra] = shape
            _check_names(tensors, expected_shapes, f"{label} tensors")
            if cell == "permeability" and "mu_cell" not in tensors:
                raise ValueError(
                    "Magnetic tensors require the cell-centered mu_cell tensor."
                )
            for name, values in tensors.items():
                _checked_tensor(name, values, expected_shapes[name])
                if cell == "permeability":
                    _validate_permeability(_tensor_diagonal(values))
                    if len(self.shape) == 2 and _magnetic_coupling(values, start=1):
                        raise ValueError(
                            "A 2D simulation requires permeability without xz or yz coupling."
                        )

    def _validate_tensor_dispersion(self):
        entries = []
        for medium, fraction in self.tensor_dispersion:
            if not _needs_fraction(medium):
                raise TypeError(
                    "Tensor dispersion entries require dispersive AnisotropicMedium values."
                )
            fraction = np.asarray(fraction, dtype=np.float64)
            if not _valid_fraction(fraction, self.shape, 1 + 1e-6):
                raise ValueError(
                    "Tensor dispersion fractions must be finite cell fractions in [0,1]."
                )
            entries.append((medium, readonly_array(np.clip(fraction, 0.0, 1.0))))
        object.__setattr__(self, "tensor_dispersion", tuple(entries))

    def _validate_dispersion(self, shapes: dict[str, tuple[int, ...]]) -> None:
        from beamz.design.dispersion import PoleResidue

        dispersion = []
        for medium, supports in self.dispersion:
            if not isinstance(medium, PoleResidue):
                raise TypeError(
                    "Dispersive grid entries require PoleResidue materials."
                )
            weights = {}
            for name, value in supports.items():
                value = np.asarray(value)
                expected = shapes[name] if name in {"Ex", "Ey", "Ez"} else None
                if not _valid_fraction(value, expected):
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
        smoothing = str(self.smoothing).strip().lower()
        if self.dispersion_interfaces and smoothing != "farjadpour_diagonal":
            raise ValueError(
                "Dispersive interfaces require diagonal Farjadpour smoothing."
            )
        if self.dispersion and smoothing == "farjadpour_full":
            raise ValueError(
                "Dispersive material grids support volume or diagonal Farjadpour coefficients."
            )
        if smoothing not in _SMOOTHING:
            raise ValueError("Unknown material-grid smoothing mode.")
        object.__setattr__(self, "smoothing", smoothing)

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

        return cls(
            **cls._raster_fields(result, dimensions, polarization, resolution),
            _owned_raster_arrays=_owned_raster_arrays,
        )

    @staticmethod
    def _raster_fields(result, dimensions, polarization, resolution) -> dict[str, Any]:
        """Select physical coefficients before freezing the complete solver grid."""
        support_tensors = getattr(result, "yee_tensors", {})
        edges = getattr(result, "grid_edges", None)
        if edges is None or len(edges) != 3:
            raise ValueError("RasterResult must retain x, y, and z grid edges.")
        if dimensions is None:
            available = set(support_tensors) & _RASTER_FIELDS[None]
            if available not in _RASTER_FIELDS.values():
                raise ValueError(
                    "Cannot infer RasterResult dimensionality from its Yee "
                    "components; pass dimensions=2 or dimensions=3 explicitly."
                )
            dimensions = 3 if available == _RASTER_FIELDS[None] else 2
        if dimensions not in (2, 3):
            raise ValueError("dimensions must be 2 or 3.")
        polarization = lattice.normalize_polarization_2d(polarization)
        plane = None if dimensions == 3 else polarization
        missing = _RASTER_FIELDS[plane] - set(support_tensors)
        if missing:
            raise ValueError(
                f"RasterResult omits solver components: {', '.join(sorted(missing))}."
            )
        grid = RectilinearGrid(*edges)
        materials, yee_tensors, magnetic_tensors = {}, {}, {}
        for name, support in _SUPPORTS[plane].items():
            tensor = np.asarray(support_tensors[support.raster])
            materials[name] = _support_diagonal(tensor, support.diagonal, plane)
            if support.cell == "permittivity":
                yee_tensors[name] = tensor
            elif support.cell == "permeability":
                magnetic_tensors[name] = tensor
        tensors = {
            name: np.asarray(value)
            for name, value in getattr(result, "tensors", {}).items()
        }
        missing_tensors = set(_TENSORS) - tensors.keys()
        if missing_tensors:
            raise ValueError(
                "RasterResult omits cell tensors: "
                f"{', '.join(sorted(missing_tensors))}."
            )
        epsilon_tensor, mu_tensor, conductivity_tensor = (
            tensors[name] for name in _TENSORS
        )
        if _has_cross_terms((conductivity_tensor,)):
            raise ValueError(
                "BeamZ's full-tensor update does not support off-diagonal "
                "conductivity. Use diagonal conductivity coefficients."
            )
        if dimensions == 2 and np.any(
            np.abs(_tensor_off_diagonal(epsilon_tensor)[1:]) > 1e-10
        ):
            raise ValueError(
                "A 2D simulation requires permittivity without xz or yz coupling."
            )
        if plane != "tm" and _has_cross_terms(yee_tensors.values()):
            if "epsilon_node" not in support_tensors:
                raise ValueError(
                    "Full-tensor permittivity requires the node-centered "
                    "off-diagonal raster tensor; rasterize with "
                    "smoothing='farjadpour_full'."
                )
            yee_tensors["eps_node"] = np.asarray(support_tensors["epsilon_node"])
        else:
            yee_tensors = {}
        magnetic_tensors["mu_cell"] = mu_tensor
        if all(
            _allclose_bounded(_tensor_diagonal(values), 1.0, rtol=1e-10, atol=1e-12)
            and _allclose_bounded(_tensor_off_diagonal(values), 0.0, rtol=0, atol=1e-12)
            for values in magnetic_tensors.values()
        ):
            magnetic_tensors.clear()
        if dimensions == 2:
            if epsilon_tensor.shape[1] != 1:
                raise ValueError("A 2D MaterialGrid requires exactly one z cell.")
            for fields in (tensors, yee_tensors, magnetic_tensors):
                for name, value in fields.items():
                    fields[name] = value[:, 0]
        epsilon = _cell_mean(epsilon_tensor, "E", plane)
        return dict(
            permittivity=epsilon,
            conductivity=_cell_mean(conductivity_tensor, "E", plane),
            permeability=_cell_mean(mu_tensor, "H", plane),
            resolution=grid.minimum_spacing if resolution is None else resolution,
            shape=epsilon.shape,
            yee_materials=materials,
            tensors=tensors,
            smoothing=getattr(result, "smoothing", "volume"),
            polarization=plane,
            yee_tensors=yee_tensors,
            grid=grid,
            magnetic_tensors=magnetic_tensors,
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
        return self.grid.metric_kind_for(_AXES[: len(self.shape)])

    @property
    def uses_direct_yee_materials(self) -> bool:
        """Return whether propagation must consume the retained Yee arrays."""

        # Smoothed isotropic cells may still have mixed-material interface samples.
        return bool(self.yee_materials) and (
            bool(self.dispersion)
            or self.metric_kind != "isotropic_uniform"
            or self.smoothing != "volume"
            or self.uses_full_permittivity
            or any(
                not _allclose_bounded(tensor[0], axis, rtol=1e-10, atol=1e-12)
                for tensor in map(np.asarray, self.tensors.values())
                for axis in tensor[1:3]
            )
        )

    @property
    def uses_full_permittivity(self) -> bool:
        """Return whether propagation needs off-diagonal electric coupling."""

        return _has_cross_terms(self.yee_tensors.values())

    @property
    def uses_magnetic_tensors(self) -> bool:
        """Return whether the grid stores packed magnetic tensors."""

        return bool(self.magnetic_tensors)

    @property
    def requires_magnetic_tensor_update(self) -> bool:
        """Return whether the diagonal Yee coefficients cannot handle the update."""
        for medium, _ in self.tensor_dispersion:
            mu = medium.permeability_matrix
            if np.any(mu != mu.T) or np.any(medium.magnetic_conductivity_matrix):
                return True
            # Magnetic CCPR maps the vacuum H increment through static permeability.
            if self.magnetic_tensors and any(
                getattr(p, "has_edot", False) for p in medium.magnetic_poles
            ):
                return True
        missing = self.magnetic_tensors.keys() - {"mu_cell"} - self.yee_materials.keys()
        return bool(missing) or any(
            map(_magnetic_coupling, self.magnetic_tensors.values())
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
        if self._identity_metadata() != other._identity_metadata():
            return False
        return self.canonical_spec() == other.canonical_spec()

    def __hash__(self):
        # Equal snapshots necessarily share these metadata. Hash collisions compare
        # content lazily; ordinary reuse of the same snapshot never scans arrays.
        return hash(self._identity_metadata())

    def _identity_metadata(self) -> tuple:
        return self.shape, self.smoothing, self.polarization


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
