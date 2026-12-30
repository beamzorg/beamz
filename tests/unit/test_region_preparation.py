"""Region preparation must preserve global interpolation and bounded reads."""

from types import SimpleNamespace

import jax
import numpy as np
import pytest

from beamz._region_array import RegionArray, place_region_array, tiles
from beamz.lattice import component_shapes, sample_voxel_grid_at_component_3d
from beamz.simulation.kernels import precompute_e_update_coefficients
from beamz.simulation.region_materials import electric_coefficients, sample_material
from tests.cpu_devices import run_on_cpu_devices


@pytest.mark.parametrize("component", ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"])
def test_sample_matches_global_at_boundaries_and_regions(component):
    grid = np.random.default_rng(8).uniform(1, 12, (9, 7, 11)).astype(np.float32)
    shape = component_shapes(grid.shape)[component]
    recipe = sample_material(grid, component, shape)
    reference = np.asarray(sample_voxel_grid_at_component_3d(grid, component))
    np.testing.assert_array_equal(np.asarray(recipe), reference)
    for region in tiles(shape, np.float32, budget=64):
        np.testing.assert_array_equal(recipe[region], reference[region])
    np.testing.assert_array_equal(recipe[1, :, 2:6], reference[1, :, 2:6])
    np.testing.assert_array_equal(
        recipe[(np.array([0, 3]), np.array([2, 5]), 1)],
        reference[(np.array([0, 3]), np.array([2, 5]), 1)],
    )


def test_high_padding_reads_the_last_cell_without_a_spurious_lower_neighbor():
    shape = (5, 4, 3)
    reads = []

    def read(index):
        reads.append(index)
        return np.full((1, 1, 1), 12, dtype=np.float32)

    grid = RegionArray(shape, np.dtype(np.float32), read)
    recipe = sample_material(grid, "Ex", (8, 7, 3))
    np.testing.assert_array_equal(recipe[-2:, -2:, -1], np.full((2, 2), 12))
    assert reads == [(slice(4, 5), slice(3, 4), slice(2, 3))]


@pytest.mark.parametrize("lossy", [False, True])
def test_coefficient_recipe_matches_eager(lossy):
    rng = np.random.default_rng(9)
    eps = rng.uniform(1, 12, (9, 7, 11)).astype(np.float32)
    sigma = (
        rng.uniform(0, 100, eps.shape).astype(np.float32)
        if lossy
        else np.array(0, np.float32)
    )
    shape = component_shapes(eps.shape)["Ex"]
    epsilon = sample_material(eps, "Ex", shape)
    conductivity = sample_material(sigma, "Ex", shape)
    actual = electric_coefficients(shape, conductivity, epsilon, 1e-16)
    expected = precompute_e_update_coefficients(
        shape, np.asarray(conductivity), np.asarray(epsilon), 1e-16, (slice(None),) * 3
    )
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(np.broadcast_to(np.asarray(a), shape), b, rtol=2e-7)


def test_placement_never_materializes_recipe(monkeypatch):
    monkeypatch.setattr("beamz._region_array.TILE_BYTES", 256)
    shape = (17, 12, 9)
    source = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    reads = []

    def read(region):
        value = source[region]
        reads.append(value.size)
        return value

    recipe = RegionArray(shape, np.float32, read).padded((18, 12, 10), fill=1)

    def no_array(*args, **kwargs):
        raise AssertionError("Full materialization")

    monkeypatch.setattr(RegionArray, "__array__", no_array)
    target = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    actual = np.asarray(place_region_array(recipe, target))
    np.testing.assert_array_equal(actual[:17, :, :9], source)
    assert np.all(actual[17] == 1)
    assert np.all(actual[:, :, 9] == 1)
    assert reads and max(reads) * 4 <= 256


@pytest.mark.parametrize("region_setup", [False, True])
@pytest.mark.parametrize(
    "shape,polarization,edge,axis,index,active",
    [
        ((4, 5, 6), "tm", "front", 0, 0, ("Ex", "Ey", "Hz")),
        ((4, 5), "tm", "right", 1, -1, ("Ez", "Hx")),
        ((4, 5), "te", "right", 1, -1, ("Ey",)),
    ],
)
def test_wall_profiles_preserve_yee_faces(
    region_setup: bool,
    shape: tuple[int, ...],
    polarization: str,
    edge: str,
    axis: int,
    index: int,
    active: tuple[str, ...],
) -> None:
    from beamz.devices._boundary_compile import compile_metallic_masks
    from beamz.devices.boundaries import PEC
    from beamz.simulation.kernels import apply_zero_mask

    shapes = component_shapes(shape, polarization)
    masks = compile_metallic_masks(
        shapes,
        shape,
        (PEC(edges=(edge,)),),
        polarization_2d=polarization,
        region_setup=region_setup,
    )
    for name, mask in masks.items():
        expected = np.zeros(shapes[name], bool)
        if name in active:
            selection = [slice(None)] * len(shape)
            selection[axis] = index
            expected[tuple(selection)] = True
        np.testing.assert_array_equal(np.asarray(mask), expected)
        field = np.arange(np.prod(shapes[name]), dtype=np.float32).reshape(shapes[name])
        np.testing.assert_array_equal(
            apply_zero_mask(field, mask), np.where(expected, 0, field)
        )


def test_empty_wall_masks_use_axis_storage_without_volume_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from beamz.devices._boundary_compile import compile_metallic_masks
    from beamz.devices.boundaries import PML
    from beamz.simulation.boundary_masks import compact_mask

    def no_array(*args: object, **kwargs: object) -> None:
        raise AssertionError("Empty PEC preparation materialized a full volume")

    monkeypatch.setattr(RegionArray, "__array__", no_array)
    shapes = component_shapes((512, 512, 512))
    masks = compile_metallic_masks(shapes, (512, 512, 512), (PML(),))
    assert sum(p.nbytes for mask in masks.values() for p in mask.profiles) < 10_000
    assert all(
        mask.shape == shapes[name] and compact_mask(mask) is None
        for name, mask in masks.items()
    )


def test_public_partitioned_pipeline_without_recipe_materialization():

    run_on_cpu_devices(
        2,
        """
import jax
import numpy as np
from unittest.mock import patch
from beamz._region_array import RegionArray, SeparableMask
from beamz.simulation.execute import initial_program_state
from tests.cuda_cases import mode_simulation, assert_sharded_state_close
from tests.unit.cuda_host_contract import native_cpu_backend
sim = mode_simulation()
reference = sim.advance(num_steps=12, backend="jax", performance=False).state
with native_cpu_backend():
    for backend in ("jax", "cuda_streamed"):
        for axis in ("x", "z"):
            cfg = dict(axis=axis, num_devices=2, backend="cpu")
            with patch.object(RegionArray, "__array__", side_effect=AssertionError("global materialization")):
                program = sim.compile(num_steps=6, backend=backend, sharding=cfg)
                other = sim.compile(num_steps=5, backend=backend, sharding=cfg)
                assert other.coefficients is program.coefficients
                assert other.grid is program.grid
                assert other.config.num_steps == 5
                assert isinstance(program.grid.eps_x, RegionArray)
                assert isinstance(program.boundary.metallic.ex_mask, SeparableMask)
                initial = initial_program_state(program, t=0, current_step=0)
                assert not initial.ex.sharding.is_fully_replicated
                assert all(isinstance(v, jax.Array) for v in program.coefficients)
                first = sim.advance(num_steps=6, backend=backend, sharding=cfg, performance=False)
                final = sim.advance(state=first.state, num_steps=6, backend=backend, sharding=cfg, performance=False)
            assert_sharded_state_close(reference, final.state)
print("public mode source/monitor preparation and continuation passed")

# With PEC even the zero loss is a lazy sample recipe. Neither validating
# reverse mode nor placing its fixed electric coefficients may expand it.
from tests.integration.test_differentiable_simulation import make_simulation, _with_conductivity
sim, eps = make_simulation(cpml=False, monitors=True, sources=True)
sim = _with_conductivity(sim, 0)
cfg = dict(axis="x", num_devices=2, backend="cpu")
with patch.object(RegionArray, "__array__", side_effect=AssertionError("global materialization")):
    solver = sim.differentiable(backend="jax", checkpoint_interval=3, sharding=cfg)
    assert isinstance(solver.program.grid.sig_x, RegionArray)
    fixed = solver.coefficients()
    bound = solver.coefficients(solver.prepare_permittivity(eps))
    for axis in "xyz":
        key = "e_permittivity_" + axis
        np.testing.assert_array_equal(getattr(fixed, key), getattr(bound, key))
""",
        timeout=180,
    )


def test_boundary_extrusion_copy_only_when_required():
    from beamz.devices._boundary_compile import _extrusion_changes_material

    material = np.ones((9, 11, 13), np.float32)
    edges = [("front", 0, "low", 2), ("right", 2, "high", 2)]
    assert not _extrusion_changes_material(material, edges)
    material[0, 3, 4] = 2
    assert _extrusion_changes_material(material, edges)


def test_region_yee_extrusion_preserves_copy_order_without_dense_materialization(
    monkeypatch,
):
    from beamz.devices._boundary_compile import _edge_regions, _extruded_yee_material

    values = np.arange(9 * 7 * 11, dtype=np.float32).reshape(9, 7, 11)
    recipe = RegionArray(values.shape, values.dtype, values.__getitem__)
    passes = (
        (("front", 0, "low", 5), ("right", 2, "high", 2)),
        (("back", 0, "high", 5), ("bottom", 1, "low", 2)),
    )

    def no_array(*args, **kwargs):
        raise AssertionError("CPML preparation materialized the Yee support")

    monkeypatch.setattr(RegionArray, "__array__", no_array)
    expected = values.copy()
    for edges in passes:
        recipe = _extruded_yee_material(recipe, edges)
        for _, axis, side, count in edges:
            slab, reference = _edge_regions(values.shape, axis, side, count)
            expected[slab] = expected[reference]
    for tile in tiles(values.shape, values.dtype, budget=128):
        np.testing.assert_array_equal(recipe[tile], expected[tile])
    np.testing.assert_array_equal(values[0, 0], np.arange(11, dtype=np.float32))


def test_native_energy_material_runs_join_across_bounded_reads(monkeypatch):
    from beamz._region_array import flat_tiles
    from beamz.simulation.cuda.engine._prepare import _encode_diagnostic_material

    data = np.repeat(np.array([1, 3, 5], np.float32), (23, 13, 24)).reshape(3, 4, 5)
    recipe = RegionArray(data.shape, data.dtype, data.__getitem__)
    monkeypatch.setattr(
        "beamz._region_array.flat_tiles",
        lambda shape, dtype, **_: flat_tiles(shape, dtype, budget=28),
    )
    dense = np.arange(data.size, dtype=np.float32).reshape(data.shape)
    np.testing.assert_array_equal(
        _encode_diagnostic_material(dense)["values"], dense.ravel()
    )

    def no_array(*args, **kwargs):
        raise AssertionError("Energy diagnostics materialized a compressible material")

    monkeypatch.setattr(RegionArray, "__array__", no_array)
    packed = _encode_diagnostic_material(recipe)
    np.testing.assert_array_equal(packed["values"], [1, 3, 5])
    np.testing.assert_array_equal(packed["ends"], [23, 36, 60])
    assert packed["ends"].dtype == np.int32


def test_material_comparisons_keep_scalar_precision_and_bound_recipe_reads(monkeypatch):
    from beamz.design.discretization import _allclose_bounded, _has_cross_terms

    monkeypatch.setattr("beamz._region_array.TILE_BYTES", 64)
    values = np.ones((5, 6, 8), np.float32)

    def read(index):
        block = values[index]
        assert block.nbytes <= 64
        return block

    samples = RegionArray(values.shape, values.dtype, read)
    for target in (1.00001, np.float32(1.00001), 1.01):
        expected = np.allclose(values, np.asarray(target))
        assert _allclose_bounded(samples, target) == expected
    tensor = np.zeros((6, *values.shape), np.float32)
    tensor[-1, -1, -1, -1] = 1e-10
    assert not _has_cross_terms((tensor,))
    assert _has_cross_terms((tensor,), dtype=np.float64)


def test_region_basic_negative_and_strided_slices():
    value = np.arange(9 * 7 * 11).reshape(9, 7, 11)
    recipe = RegionArray(value.shape, value.dtype, value.__getitem__)
    for key in [
        (slice(None, None, -1), slice(None, None, 2), slice(None)),
        (slice(7, 1, -2), 3, slice(None, None, -2)),
        (slice(1, 0), slice(None), slice(None)),
    ]:
        np.testing.assert_array_equal(recipe[key], value[key])


@pytest.mark.parametrize("scalar", [False, True])
def test_region_physical_conductivity_keeps_magnetic_update_lossless(scalar):

    from beamz.lattice import build_material_coefficients
    from beamz.simulation.region_materials import build_region_materials

    shape = (3, 4, 5)
    sigma = np.asarray(100, np.float32) if scalar else np.full(shape, 100, np.float32)
    fields = SimpleNamespace(
        permittivity=np.full(shape, 2, np.float32),
        conductivity=sigma,
        permeability=np.ones(shape, np.float32),
        has_pml=True,
        has_cpml=True,
        **{c: np.zeros(s, np.float32) for c, s in component_shapes(shape).items()},
    )
    eager = build_material_coefficients(fields)
    regional = build_region_materials(fields)
    for axis in "xyz":
        np.testing.assert_array_equal(getattr(regional, "sigma_m_h" + axis), 0)
        np.testing.assert_array_equal(getattr(eager, "sigma_m_h" + axis), 0)
        np.testing.assert_allclose(
            np.asarray(getattr(regional, "sig_" + axis)),
            np.asarray(getattr(eager, "sig_" + axis)),
        )


@pytest.mark.parametrize("component", ["Ex", "Ey", "Ez"])
def test_layered_material_packet_matches_dense_at_every_yee_interface(
    monkeypatch, component
):
    from beamz import _plane_array
    from beamz.design.raster import _native
    from beamz.simulation import region_materials

    if not hasattr(_native, "map_planes"):
        # Verify the full dictionary and staggered indexing on non-Linux hosts.
        monkeypatch.setattr(_plane_array, "mapped_planes", lambda bank, ids: bank[ids])
    monkeypatch.setattr(region_materials, "TILE_BYTES", 4096)
    monkeypatch.setattr("beamz._region_array.TILE_BYTES", 512)
    # A single changed sample splits both staggered targets on averaged axes.
    eps = np.full((30, 17, 19), 2.5, np.float32)
    eps[5:19, 3:14, 2:9] = 4
    eps[8, 8, 7] = np.nextafter(np.float32(4), np.float32(0))
    sigma = np.zeros_like(eps)
    sigma[22:26] = np.float32(1e6)
    sigma[25, 4, 1] = 0
    eps.setflags(write=False)
    sigma.setflags(write=False)
    shape = component_shapes(eps.shape)[component]
    coefficients = electric_coefficients(
        shape,
        sample_material(sigma, component, shape),
        sample_material(eps, component, shape),
        1e-16,
    )
    cache = {}
    for coefficient in coefficients:
        mapped = coefficient.mapped_planes(cache)
        assert mapped is not None
        np.testing.assert_array_equal(
            mapped.view(np.uint32), np.asarray(coefficient).view(np.uint32)
        )


def test_layered_material_skips_unrepeated_or_mutable_input(monkeypatch):
    from beamz.simulation import region_materials

    monkeypatch.setattr(region_materials, "TILE_BYTES", 1024)
    grid = np.arange(30 * 7 * 9, dtype=np.float32).reshape(30, 7, 9)
    shape = component_shapes(grid.shape)["Ez"]
    assert not hasattr(sample_material(grid, "Ez", shape), "mapped_planes")
    grid.setflags(write=False)
    assert sample_material(grid, "Ez", shape).mapped_planes({}) is None


def test_layered_snapshot_keeps_signed_zero_and_owns_input(monkeypatch):
    from beamz.design import discretization

    monkeypatch.setattr(discretization, "TILE_BYTES", 128)
    grid = np.zeros((12, 4, 5), np.float32)
    grid[4:8, 0, 0] = -0.0
    expected = grid.copy()

    def map_planes(bank, ids):
        assert len(bank) == 3
        return bank[ids]

    monkeypatch.setattr(discretization, "mapped_planes", map_planes)
    saved = discretization._layered_snapshot(grid)
    grid.fill(1)
    np.testing.assert_array_equal(saved.view(np.uint32), expected.view(np.uint32))
    grid[:, 0, 0] = np.arange(len(grid))
    assert discretization._layered_snapshot(grid) is None


@pytest.mark.parametrize("component", ["Ex", "Ey", "Ez"])
def test_mapped_uniform_columns_preserve_yee_halo_and_last_edge(monkeypatch, component):
    from beamz._plane_array import mapped_planes, plane_dictionary
    from beamz.simulation import region_materials

    monkeypatch.setattr(region_materials, "TILE_BYTES", 1024)
    bank = np.zeros((3, 11, 13), np.float32)
    bank[0] = 2.5
    bank[1, 4, 5] = 1.0
    bank[2, 5:8, 7:10] = -0.0
    ids = np.array([[0, 0, 1, 0, 2, 2, 0, 0]], np.int32)
    try:
        grid = mapped_planes(bank, ids)[0]
    except (ImportError, AttributeError):
        grid = bank[ids[0]]
        grid.setflags(write=False)
    if plane_dictionary(grid) is None:
        # Exercise the same physical plane lookup without Linux virtual mappings.
        monkeypatch.setattr(
            region_materials,
            "plane_dictionary",
            lambda value: (bank, ids[0]) if value is grid else None,
        )
    shape = component_shapes(grid.shape)[component]
    actual = sample_material(grid, component, shape)
    dense = sample_material(grid.copy(), component, shape)

    def supports(sigma):
        return sigma, *electric_coefficients(shape, sigma, np.float32(2), 1e-16)

    for compact, reference in zip(supports(actual), supports(dense), strict=True):
        assert compact[:2].strides[1:] == (0, 0)
        for z in range(shape[0]):
            np.testing.assert_array_equal(
                compact[z].view("u4"), reference[z].view("u4")
            )
