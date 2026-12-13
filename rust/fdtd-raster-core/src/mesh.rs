use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use parry3d_f64::{
    math::{Pose, Vector},
    query::intersection_test,
    shape::Triangle,
};
use serde::{Deserialize, Serialize};

use crate::geometry::{
    InterfaceEvidence, PlanarPatch, clip_face, cross, dot3 as dot, normalize, sub, triangles, unit,
};
use crate::spatial::{Bvh, Lattice};
use crate::{Aabb, RasterError, Result, Vec3};

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct MeshReport {
    pub vertices: usize,
    pub triangles: usize,
    pub connected_components: usize,
    pub boundary_edges: usize,
    pub nonmanifold_edges: usize,
    pub inconsistent_edges: usize,
    pub degenerate_triangles: usize,
    pub self_intersections: usize,
    pub signed_volume: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TriangleMesh {
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    bounds: Aabb,
    #[serde(skip)]
    acceleration: Arc<OnceLock<MeshBvh>>,
}

impl PartialEq for TriangleMesh {
    fn eq(&self, other: &Self) -> bool {
        self.vertices == other.vertices
            && self.triangles == other.triangles
            && self.bounds == other.bounds
    }
}

impl TriangleMesh {
    pub fn new(vertices: Vec<Vec3>, mut triangles: Vec<[u32; 3]>) -> Result<Self> {
        let (report, bounds) = validate_closed(&vertices, &triangles, None)?;
        if report.signed_volume < 0.0 {
            for triangle in &mut triangles {
                triangle.swap(1, 2);
            }
        }
        Ok(Self {
            vertices,
            triangles,
            bounds,
            acceleration: Arc::default(),
        })
    }

    pub fn inspect(vertices: &[Vec3], triangles: &[[u32; 3]]) -> Result<MeshReport> {
        inspect_mesh(vertices, triangles).map(|(report, ..)| report)
    }

    pub fn validate(&self) -> Result<()> {
        validate_closed(&self.vertices, &self.triangles, Some(self.bounds)).map(drop)
    }

    pub fn bounds(&self) -> Aabb {
        self.bounds
    }

    pub fn contains(&self, point: Vec3) -> bool {
        if !self.bounds.contains_half_open(point) {
            return false;
        }
        let acceleration = self.acceleration();
        acceleration
            .occupancy
            .as_ref()
            .and_then(|bins| bins.states[bins.bin_of(point)?])
            .unwrap_or_else(|| acceleration.ray_parity(&self.vertices, &self.triangles, point))
    }

    fn faces(&self, volume: &Aabb) -> impl Iterator<Item = [Vec3; 3]> {
        self.acceleration()
            .tree
            .query(volume)
            .map(|index| self.triangles[index].map(|vertex| self.vertices[vertex as usize]))
    }

    pub fn surface_may_intersect(&self, volume: &Aabb) -> bool {
        self.bounds.intersects(volume)
            && !self
                .acceleration()
                .occupancy
                .as_ref()
                .is_some_and(|bins| bins.clear_around(volume))
            && self
                .faces(volume)
                .any(|face| Aabb::around(&face).intersects(volume))
    }

    /// Integrate a closed, connected polyhedral surface exactly (up to
    /// floating-point clipping error), without sampling mesh occupancy.
    pub fn exact_overlap_volume(&self, volume: &Aabb) -> Option<f64> {
        let acceleration = self.acceleration();
        // Disconnected/nested shells currently use parity containment. Their
        // independently chosen windings need not define the same signed solid,
        // so retain adaptive integration for those meshes.
        if !acceleration.single_component {
            return None;
        }
        if !self.bounds.intersects(volume) {
            return Some(0.0);
        }
        // Divergence theorem with F=(0,0,clamp(z-z_min,0,height)) inside the
        // support's XY rectangle. Side faces contribute zero flux; original
        // mesh faces above z_max contribute their projected area times height.
        // Query the whole upward column, including faces outside the support.
        let column = Aabb {
            min: volume.min,
            max: [volume.max[0], volume.max[1], self.bounds.max[2]],
        };
        let height = volume.max[2] - volume.min[2];
        let mut total = 0.0;
        let mut correction = 0.0;
        for triangle in self.faces(&column) {
            // Work relative to the support to avoid subtracting large world
            // coordinates in the area/volume sum.
            let mut polygon = triangle.map(|point| sub(point, volume.min)).to_vec();
            for axis in 0..2 {
                polygon = clip_polygon(&polygon, axis, 0.0, true);
                polygon = clip_polygon(&polygon, axis, volume.max[axis] - volume.min[axis], false);
            }
            polygon = clip_polygon(&polygon, 2, 0.0, true);
            let within = clip_polygon(&polygon, 2, height, false);
            let above = clip_polygon(&polygon, 2, height, true);
            // A triangle lying exactly on the top plane belongs to only one
            // piece. Otherwise the inclusive clipping would count it twice.
            let upper_flux = if polygon.iter().any(|point| point[2] > height) {
                projected_flux(&above, Some(height))
            } else {
                0.0
            };
            let flux = projected_flux(&within, None) + upper_flux;
            let adjusted = flux - correction;
            let next = total + adjusted;
            correction = (next - total) - adjusted;
            total = next;
        }
        // Both globally inward and outward orientations are accepted by the
        // mesh API. A connected closed surface has a consistent global sign.
        Some(total.abs().min(volume.volume()))
    }

    pub(crate) fn patches(&self, volume: &Aabb) -> impl Iterator<Item = (PlanarPatch, f64)> {
        self.faces(volume).filter_map(move |face| {
            if !Aabb::around(&face).intersects(volume) {
                return None;
            }
            let [origin, second, third] = face;
            let area = clipped_triangle_area(origin, second, third, volume);
            let normal = cross(sub(second, origin), sub(third, origin));
            (area > 0.0).then_some((PlanarPatch::new(face, normal), area))
        })
    }

    pub(crate) fn interface_evidence(
        &self,
        volume: &Aabb,
        minimum_alignment: f64,
    ) -> InterfaceEvidence {
        let mut evidence = InterfaceEvidence::new(minimum_alignment);
        for (patch, area) in self.patches(volume) {
            evidence.add(patch.normal, area);
        }
        evidence
    }

    fn acceleration(&self) -> &MeshBvh {
        self.acceleration.get_or_init(|| {
            let count = topology(&self.triangles).0.connected_components;
            let mut index = MeshBvh::build(&self.vertices, &self.triangles, count);
            index.occupancy = Occupancy::build(&index, &self.vertices, &self.triangles);
            index
        })
    }
}

#[derive(Debug)]
struct MeshBvh {
    tree: Bvh,
    single_component: bool,
    occupancy: Option<Occupancy>,
}

impl MeshBvh {
    fn build(vertices: &[Vec3], triangles: &[[u32; 3]], components: usize) -> Self {
        let face = |index: usize| triangles[index].map(|vertex| vertices[vertex as usize]);
        let tree = Bvh::build(triangles.len(), face);
        Self {
            tree,
            single_component: components == 1,
            occupancy: None,
        }
    }

    /// Parity of a ray cast from `point`: whether it lies inside the closed surface.
    fn ray_parity(&self, vertices: &[Vec3], triangles: &[[u32; 3]], point: Vec3) -> bool {
        // A nearly axis-aligned ray keeps BVH traversal narrow while the two
        // irrational perturbations avoid systematic vertex/edge coincidences.
        let direction = normalize([1.0, 1.234_567_89e-7, 9.876_543_21e-8]);
        let minimum_distance = 256.0 * f64::EPSILON * diagonal(&self.tree.bounds());
        let inverse = direction.map(f64::recip);
        let ray = |bounds: &Aabb| {
            let mut near = 0.0_f64;
            let mut far = f64::INFINITY;
            for axis in 0..3 {
                near = near.max((bounds.min[axis] - point[axis]) * inverse[axis]);
                far = far.min((bounds.max[axis] - point[axis]) * inverse[axis]);
            }
            far > 0.0 && near <= far
        };
        let hits = self
            .tree
            .candidates(ray)
            .filter(|&index| {
                let face = triangles[index].map(|vertex| vertices[vertex as usize]);
                ray_hits(point, direction, face, minimum_distance)
            })
            .count();
        hits % 2 == 1
    }
}

/// Inside/outside state of a coarse grid of bins over the mesh bounds. A bin
/// that no triangle touches lies entirely inside or outside the surface, so
/// point and surface queries within it need no ray cast or triangle test;
/// bins the surface touches are `None` and keep the exact queries.
#[derive(Debug)]
struct Occupancy {
    grid: Lattice,
    states: Vec<Option<bool>>,
}

impl Occupancy {
    /// Target bin count; bins are roughly cubes, at most 128 per axis.
    const BINS: usize = 32_768;

    fn build(bvh: &MeshBvh, vertices: &[Vec3], triangles: &[[u32; 3]]) -> Option<Self> {
        let bounds = bvh.tree.bounds();
        let extent = bounds.extents();
        let side = (extent.iter().product::<f64>() / Self::BINS as f64).cbrt();
        if side.is_nan() || side <= 0.0 {
            return None;
        }
        let shape = extent.map(|length| ((length / side).ceil() as usize).clamp(1, 128));
        let grid = Lattice {
            domain: bounds,
            shape,
        };
        // Enlarge each bin slightly so roundoff in the separating-axis test
        // cannot mark a bin clear when a triangle touches its boundary.
        let margin = 1024.0 * f64::EPSILON * diagonal(&bounds);
        let states = (0..shape.iter().product())
            .map(|flat| {
                let bin = grid.cell(flat);
                let touched = Aabb {
                    min: bin.min.map(|value| value - margin),
                    max: bin.max.map(|value| value + margin),
                };
                let clear = bvh.tree.query(&touched).all(|index| {
                    let [a, b, c] = triangles[index].map(|vertex| vertices[vertex as usize]);
                    !triangle_box_intersects(a, b, c, &touched)
                });
                clear.then(|| bvh.ray_parity(vertices, triangles, bin.center()))
            })
            .collect();
        Some(Self { grid, states })
    }

    /// The bin whose closed bounds contain `point`, if there is one.
    fn bin_of(&self, point: Vec3) -> Option<usize> {
        let flat = self.grid.flat(self.grid.index(point));
        let bin = self.grid.cell(flat);
        (0..3)
            .all(|axis| bin.min[axis] <= point[axis] && point[axis] <= bin.max[axis])
            .then_some(flat)
    }

    /// Whether `volume` lies within one bin that no triangle touches.
    fn clear_around(&self, volume: &Aabb) -> bool {
        match (self.bin_of(volume.min), self.bin_of(volume.max)) {
            (Some(low), Some(high)) => low == high && self.states[low].is_some(),
            _ => false,
        }
    }
}

fn validate_closed(
    vertices: &[Vec3],
    triangles: &[[u32; 3]],
    expected: Option<Aabb>,
) -> Result<(MeshReport, Aabb)> {
    if vertices.len() < 4 || triangles.len() < 4 {
        return Err(RasterError::InvalidMesh(
            "a closed triangle mesh requires at least four vertices and triangles".into(),
        ));
    }
    let (report, bounds, labels) = inspect_mesh(vertices, triangles)?;
    if expected.is_some_and(|stored| stored != bounds) {
        return Err(RasterError::InvalidMesh(
            "serialized mesh bounds do not match its vertices".into(),
        ));
    }
    if !report.is_manifold() || report.self_intersections != 0 {
        return Err(RasterError::InvalidMesh(format!(
            "mesh is not a consistently oriented watertight manifold: {report:?}"
        )));
    }
    if !resolved_component_volumes(vertices, triangles, &report, bounds, labels) {
        return Err(RasterError::InvalidMesh(
            "mesh has zero enclosed volume".into(),
        ));
    }
    Ok((report, bounds))
}

impl MeshReport {
    fn is_manifold(&self) -> bool {
        self.boundary_edges == 0
            && self.nonmanifold_edges == 0
            && self.inconsistent_edges == 0
            && self.degenerate_triangles == 0
    }
}

fn inspect_mesh(
    vertices: &[Vec3],
    triangles: &[[u32; 3]],
) -> Result<(MeshReport, Aabb, Vec<usize>)> {
    if vertices.iter().flatten().any(|value| !value.is_finite()) {
        return Err(RasterError::InvalidMesh(
            "mesh vertices must be finite".into(),
        ));
    }
    let Aabb { min, max } = Aabb::around(vertices);
    let bounds = Aabb::new(min, max)?;
    if triangles
        .iter()
        .flatten()
        .any(|&index| index as usize >= vertices.len())
    {
        return Err(RasterError::InvalidMesh(
            "triangle index is out of range".into(),
        ));
    }
    let (mut report, labels) = topology(triangles);
    report.vertices = vertices.len();
    let mut volume6 = 0.0;
    for &triangle in triangles {
        if repeated_vertex(triangle) {
            report.degenerate_triangles += 1;
            continue;
        }
        let [a, b, c] = triangle.map(|i| vertices[i as usize]);
        let ab = sub(b, a);
        let ac = sub(c, a);
        let bc = sub(c, b);
        let normal = cross(ab, ac);
        let edge_scale2 = dot(ab, ab).max(dot(ac, ac)).max(dot(bc, bc));
        let relative_tolerance = 128.0 * f64::EPSILON;
        if dot(normal, normal) <= relative_tolerance.powi(2) * edge_scale2.powi(2) {
            report.degenerate_triangles += 1;
        }
        volume6 += volume_term([a, b, c], bounds.min);
    }
    report.signed_volume = volume6 / 6.0;
    if report.is_manifold() && !triangles.is_empty() {
        // Intersection testing only needs the BVH, not the occupancy grid.
        let index = MeshBvh::build(vertices, triangles, report.connected_components);
        report.self_intersections = count_self_intersections(vertices, triangles, &index);
    }
    Ok((report, bounds, labels))
}

fn count_self_intersections(
    vertices: &[Vec3],
    triangles: &[[u32; 3]],
    acceleration: &MeshBvh,
) -> usize {
    let pose = Pose::IDENTITY;
    let mut intersections = 0;
    for (left_index, left) in triangles.iter().enumerate() {
        let left_bounds = Aabb::around(&left.map(|i| vertices[i as usize]));
        for right_index in acceleration.tree.query(&left_bounds) {
            if right_index <= left_index {
                continue;
            }
            let right = triangles[right_index];
            if left.iter().any(|vertex| right.contains(vertex)) {
                continue;
            }
            // Parry's GJK tolerances are absolute. Recenter and scale each
            // candidate pair so nanometer geometry is not treated as touching
            // merely because it is smaller than the solver's distance tolerance.
            let origin = vertices[left[0] as usize];
            let scale = left
                .iter()
                .chain(right.iter())
                .flat_map(|&index| sub(vertices[index as usize], origin))
                .map(f64::abs)
                .fold(0.0_f64, f64::max);
            let left_shape = parry_triangle(vertices, *left, origin, scale);
            let right_shape = parry_triangle(vertices, right, origin, scale);
            if intersection_test(&pose, &left_shape, &pose, &right_shape)
                .map(|result| result.intersecting)
                .unwrap_or(false)
            {
                intersections += 1;
            }
        }
    }
    intersections
}

fn parry_triangle(vertices: &[Vec3], triangle: [u32; 3], origin: Vec3, scale: f64) -> Triangle {
    let point = |index: u32| {
        Vector::from_array(sub(vertices[index as usize], origin).map(|value| value / scale))
    };
    Triangle::new(point(triangle[0]), point(triangle[1]), point(triangle[2]))
}

fn resolved_component_volumes(
    vertices: &[Vec3],
    triangles: &[[u32; 3]],
    report: &MeshReport,
    bounds: Aabb,
    labels: Vec<usize>,
) -> bool {
    if report.connected_components == 1 {
        return report.signed_volume.is_finite()
            && report.signed_volume.abs() > 128.0 * f64::EPSILON * bounds.volume();
    }
    // Independent shell orientations may cancel in the global signed sum.
    // Validate each shell relative to its own origin and bounds instead.
    let count = report.connected_components;
    let mut origins = vec![None; count];
    let mut shells = vec![
        Aabb {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3]
        };
        count
    ];
    let mut sums = vec![0.0; count];
    let mut corrections = vec![0.0; count];
    for (triangle, label) in triangles.iter().zip(labels) {
        let [a, b, c] = triangle.map(|i| vertices[i as usize]);
        let origin = *origins[label].get_or_insert(a);
        shells[label] = shells[label].union(Aabb::around(&[a, b, c]));
        let term = volume_term([a, b, c], origin);
        let adjusted = term - corrections[label];
        let next = sums[label] + adjusted;
        corrections[label] = (next - sums[label]) - adjusted;
        sums[label] = next;
    }
    (0..count).all(|index| {
        let volume = shells[index].volume();
        sums[index].is_finite() && sums[index].abs() > 6.0 * 128.0 * f64::EPSILON * volume
    })
}

fn volume_term(face: [Vec3; 3], origin: Vec3) -> f64 {
    let [first, second, third] = face.map(|point| sub(point, origin));
    dot(first, cross(second, third))
}

fn repeated_vertex([first, second, third]: [u32; 3]) -> bool {
    first == second || first == third || second == third
}

fn topology(triangles: &[[u32; 3]]) -> (MeshReport, Vec<usize>) {
    // Surface shells are connected through edges. Two solids meeting at just
    // one vertex may have independent winding and must not share a signed
    // volume integral. Link roots to the current face so a reverse pass can
    // assign shell labels from the same edge table used for manifold checks.
    let mut report = MeshReport {
        triangles: triangles.len(),
        ..MeshReport::default()
    };
    let mut edges = HashMap::new();
    let mut parents: Vec<_> = (0..triangles.len()).collect();
    for (index, &face) in triangles.iter().enumerate() {
        let [first, second, third] = face;
        for (from, to) in [(first, second), (second, third), (third, first)] {
            let key = (from.min(to), from.max(to));
            let (root, count, balance) = edges.entry(key).or_insert((index, 0usize, 0i32));
            while *root != parents[*root] {
                parents[*root] = parents[parents[*root]];
                *root = parents[*root];
            }
            parents[*root] = index;
            if !repeated_vertex(face) {
                *count += 1;
                *balance += if from < to { 1 } else { -1 };
            }
        }
    }
    for (_, count, balance) in edges.into_values() {
        match (count, balance) {
            (0, _) | (2, 0) => {}
            (1, _) => report.boundary_edges += 1,
            (2, _) => report.inconsistent_edges += 1,
            _ => report.nonmanifold_edges += 1,
        }
    }
    for index in (0..parents.len()).rev() {
        if parents[index] == index {
            parents[index] = report.connected_components;
            report.connected_components += 1;
        } else {
            parents[index] = parents[parents[index]];
        }
    }
    (report, parents)
}

fn diagonal(bounds: &Aabb) -> f64 {
    let size = bounds.extents();
    dot(size, size).sqrt()
}

fn triangle_box_intersects(a: Vec3, b: Vec3, c: Vec3, bounds: &Aabb) -> bool {
    let center = bounds.center();
    let extent = bounds.extents().map(|width| 0.5 * width);
    let vertices = [sub(a, center), sub(b, center), sub(c, center)];
    let edges = [
        sub(vertices[1], vertices[0]),
        sub(vertices[2], vertices[1]),
        sub(vertices[0], vertices[2]),
    ];
    // Check face normals before computing the nine edge cross products.
    let basis = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let normal = cross(edges[0], edges[1]);
    let axes = edges
        .into_iter()
        .flat_map(|edge| basis.map(|axis| cross(edge, axis)));
    basis.into_iter().chain([normal]).chain(axes).all(|axis| {
        let Some(axis) = unit(axis) else { return true };
        let projections = vertices.map(|v| dot(v, axis));
        let min = projections[0].min(projections[1]).min(projections[2]);
        let max = projections[0].max(projections[1]).max(projections[2]);
        let radius = dot(extent, axis.map(f64::abs));
        max >= -radius && min <= radius
    })
}

fn projected_flux(polygon: &[Vec3], constant_height: Option<f64>) -> f64 {
    triangles(polygon)
        .map(|[origin, second, third]| {
            let area = 0.5 * cross(sub(second, origin), sub(third, origin))[2];
            area * constant_height.unwrap_or((origin[2] + second[2] + third[2]) / 3.0)
        })
        .sum()
}

fn ray_hits(origin: Vec3, direction: Vec3, [a, b, c]: [Vec3; 3], minimum_distance: f64) -> bool {
    let edge1 = sub(b, a);
    let edge2 = sub(c, a);
    let p = cross(direction, edge2);
    let determinant = dot(edge1, p);
    let determinant_scale = dot(edge1, edge1).sqrt() * dot(edge2, edge2).sqrt();
    if determinant.abs() <= 64.0 * f64::EPSILON * determinant_scale {
        return false;
    }
    let inverse = 1.0 / determinant;
    let relative = sub(origin, a);
    let first = dot(relative, p) * inverse;
    if !(0.0..1.0).contains(&first) {
        return false;
    }
    let transverse = cross(relative, edge1);
    let second = dot(direction, transverse) * inverse;
    second >= 0.0 && first + second < 1.0 && dot(edge2, transverse) * inverse > minimum_distance
}

fn clipped_triangle_area(a: Vec3, b: Vec3, c: Vec3, bounds: &Aabb) -> f64 {
    let mut polygon = vec![a, b, c];
    for axis in 0..3 {
        polygon = clip_polygon(&polygon, axis, bounds.min[axis], true);
        polygon = clip_polygon(&polygon, axis, bounds.max[axis], false);
        if polygon.len() < 3 {
            return 0.0;
        }
    }
    triangles(&polygon)
        .map(|[origin, second, third]| {
            let area_vector = cross(sub(second, origin), sub(third, origin));
            0.5 * dot(area_vector, area_vector).sqrt()
        })
        .sum()
}

fn clip_polygon(points: &[Vec3], axis: usize, bound: f64, keep_above: bool) -> Vec<Vec3> {
    clip_face(
        points,
        |point| point[axis],
        |value| match keep_above {
            true => value >= bound,
            false => value <= bound,
        },
        |previous, current| (bound - previous) / (current - previous),
        |_| {},
    )
}

#[cfg(test)]
mod tests {
    use crate::geometry::InterfaceAssessment;

    use super::*;

    fn tetrahedron() -> TriangleMesh {
        TriangleMesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        )
        .unwrap()
    }

    #[test]
    fn validates_and_classifies_tetrahedron() {
        let mesh = tetrahedron();
        assert!(mesh.contains([0.1, 0.1, 0.1]));
        assert!(!mesh.contains([0.8, 0.8, 0.8]));
    }

    #[test]
    fn exact_tetrahedron_clipping_matches_analytic_integral() {
        // Inclusion/exclusion of the simplex x+y+z <= 1, independently of
        // the surface-flux implementation. Exercise caps above the support,
        // partial XY clipping, exterior cells, translations, scales, windings.
        let edges: [f64; 8] = [-0.2, 0.0, 0.13, 0.37, 0.5, 0.79, 1.0, 1.2];
        for scale in [1e-9, 1.0, 1e9] {
            for reverse in [false, true] {
                let offset = [7.0 * scale, -3.0 * scale, 11.0 * scale];
                let mut mesh = tetrahedron();
                mesh.vertices = mesh
                    .vertices
                    .iter()
                    .map(|point| std::array::from_fn(|axis| offset[axis] + point[axis] * scale))
                    .collect();
                mesh.bounds = Aabb::new(offset, offset.map(|value| value + scale)).unwrap();
                if reverse {
                    mesh.triangles.iter_mut().for_each(|face| face.swap(1, 2));
                }
                for x in edges.windows(2) {
                    for y in edges.windows(2) {
                        for z in edges.windows(2) {
                            let intervals = [x, y, z];
                            let support = Aabb::new(
                                std::array::from_fn(|axis| {
                                    offset[axis] + scale * intervals[axis][0]
                                }),
                                std::array::from_fn(|axis| {
                                    offset[axis] + scale * intervals[axis][1]
                                }),
                            )
                            .unwrap();
                            let mut expected = 0.0;
                            if intervals.iter().all(|interval| interval[1] > 0.0) {
                                for corner in 0u32..8 {
                                    let remaining = 1.0
                                        - (0..3)
                                            .map(|axis| {
                                                intervals[axis][((corner >> axis) & 1) as usize]
                                                    .max(0.0)
                                            })
                                            .sum::<f64>();
                                    expected += if corner.count_ones() % 2 == 0 {
                                        1.0
                                    } else {
                                        -1.0
                                    } * remaining.max(0.0).powi(3)
                                        / 6.0;
                                }
                            }
                            let actual =
                                mesh.exact_overlap_volume(&support).unwrap() / scale.powi(3);
                            assert!(
                                (actual - expected).abs() < 2e-14,
                                "{intervals:?}: {actual} != {expected} at scale {scale}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn disconnected_shells_retain_parity_integration() {
        let base = tetrahedron();
        let mut vertices = base.vertices.clone();
        vertices.extend(base.vertices.iter().map(|point| point.map(|v| v + 2.0)));
        let mut triangles = base.triangles.clone();
        triangles.extend(base.triangles.iter().map(|face| face.map(|v| v + 4)));
        let mesh = TriangleMesh::new(vertices, triangles).unwrap();
        assert!(
            mesh.exact_overlap_volume(&Aabb::new([0.0; 3], [3.0; 3]).unwrap())
                .is_none()
        );
        assert!(mesh.contains([0.1; 3]));
        assert!(mesh.contains([2.1; 3]));
        assert!(!mesh.contains([1.5; 3]));
    }

    #[test]
    fn vertex_touching_shells_do_not_combine_independent_windings() {
        let mut vertices = tetrahedron().vertices;
        vertices.extend([[-0.5, 0.0, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, -0.5]]);
        let mut triangles = tetrahedron().triangles;
        triangles.extend([[0, 5, 4], [0, 4, 6], [4, 5, 6], [5, 0, 6]]);
        let mesh = TriangleMesh::new(vertices, triangles).unwrap();
        assert!(
            mesh.exact_overlap_volume(&Aabb::new([-1.0; 3], [1.0; 3]).unwrap())
                .is_none()
        );
    }

    #[test]
    fn nested_shells_retain_parity_independent_of_winding() {
        for reverse in [false, true] {
            let base = tetrahedron();
            let mut vertices = base.vertices.clone();
            vertices.extend(base.vertices.iter().map(|p| p.map(|v| 0.1 + 0.2 * v)));
            let mut triangles = base.triangles.clone();
            triangles.extend(base.triangles.iter().map(|face| {
                let mut face = face.map(|v| v + 4);
                if reverse {
                    face.swap(1, 2);
                }
                face
            }));
            let mesh = TriangleMesh::new(vertices, triangles).unwrap();
            assert!(
                mesh.exact_overlap_volume(&Aabb::new([0.0; 3], [1.0; 3]).unwrap())
                    .is_none()
            );
            assert!(mesh.contains([0.05; 3]));
            assert!(!mesh.contains([0.12; 3]));
        }
    }

    #[test]
    fn containment_is_scale_invariant() {
        for scale in [1e-9, 1.0, 1e9] {
            let mesh = TriangleMesh::new(
                vec![
                    [0.0, 0.0, 0.0],
                    [scale, 0.0, 0.0],
                    [0.0, scale, 0.0],
                    [0.0, 0.0, scale],
                ],
                vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
            )
            .unwrap();
            assert!(mesh.contains([0.1 * scale; 3]));
            assert!(!mesh.contains([0.8 * scale; 3]));
        }
    }

    #[test]
    fn noncoplanar_mesh_patches_are_not_averaged() {
        for scale in [1e-9, 1.0, 1e9] {
            let mesh = TriangleMesh::new(
                tetrahedron()
                    .vertices
                    .into_iter()
                    .map(|point| point.map(|value| value * scale))
                    .collect(),
                tetrahedron().triangles,
            )
            .unwrap();
            let support = Aabb::new([-0.1 * scale; 3], [0.6 * scale; 3]).unwrap();
            assert_eq!(
                mesh.interface_evidence(&support, 0.995).assess(),
                InterfaceAssessment::MultipleOrientations
            );
        }
    }

    #[test]
    fn rejects_open_mesh() {
        let vertices = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        assert!(TriangleMesh::new(vertices, vec![[0, 2, 1], [0, 1, 3], [1, 2, 3]]).is_err());
    }

    #[test]
    fn triangle_box_sat_rejects_bbox_only_overlap() {
        for scale in [1e-9, 1.0, 1e9] {
            let bounds =
                Aabb::new([0.8 * scale, 0.8 * scale, 0.0], [scale, scale, 0.2 * scale]).unwrap();
            assert!(!triangle_box_intersects(
                [0.0, 0.0, 0.1 * scale],
                [scale, 0.0, 0.1 * scale],
                [0.0, scale, 0.1 * scale],
                &bounds
            ));
        }
    }

    #[test]
    fn interface_weights_use_triangle_area_inside_the_support() {
        let bounds = Aabb::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]).unwrap();
        let area = clipped_triangle_area(
            [-10.0, -10.0, 0.5],
            [10.0, -10.0, 0.5],
            [0.0, 10.0, 0.5],
            &bounds,
        );
        assert!((area - 1.0).abs() < 1e-12);
    }

    #[test]
    fn triangle_intersection_is_invariant_to_scale_and_translation() {
        for scale in [1e-9, 1.0, 1e6] {
            for offset in [-7.0, 0.0, 7.0] {
                for (shift, expected) in [(0.8, 0), (0.2, 1)] {
                    // Overlapping bounding boxes alone do not imply that the
                    // coplanar triangles intersect. The second shift does.
                    let vertices = [
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [shift, shift, 0.0],
                        [shift + 1.0, shift, 0.0],
                        [shift, shift + 1.0, 0.0],
                    ]
                    .map(|point| point.map(|value| (value + offset) * scale));
                    let faces = [[0, 1, 2], [3, 4, 5]];
                    let index = MeshBvh::build(&vertices, &faces, 2);
                    assert_eq!(
                        count_self_intersections(&vertices, &faces, &index),
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_intersecting_closed_components() {
        let vertices = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.2, 0.2, 0.2],
            [1.2, 0.2, 0.2],
            [0.2, 1.2, 0.2],
            [0.2, 0.2, 1.2],
        ];
        let mut triangles = vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
        triangles.extend([[4, 6, 5], [4, 5, 7], [5, 6, 7], [6, 4, 7]]);
        for scale in [1e-9, 1.0, 1e6] {
            let scaled = vertices
                .iter()
                .map(|point| point.map(|value| (value + 7.0) * scale))
                .collect();
            assert!(TriangleMesh::new(scaled, triangles.clone()).is_err());
        }
    }
}
