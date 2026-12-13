use std::array::from_fn;

use geo::{Area, BooleanOps, LineString, Polygon as GeoPolygon, Rect};
use serde::{Deserialize, Serialize};

use crate::spatial::Bvh;
use crate::{RasterError, Result, TriangleMesh};

pub type Vec3 = [f64; 3];
type Point2 = [f64; 2];

/// A plane containing a positive-area surface patch inside a raster support.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlanarPatch {
    pub point: Vec3,
    pub normal: Vec3,
    pub plane_points: [Vec3; 3],
}

impl PlanarPatch {
    pub(crate) fn new(plane_points: [Vec3; 3], normal: Vec3) -> Self {
        Self {
            point: plane_points[0],
            normal,
            plane_points,
        }
    }

    pub(crate) fn coplanar_with(&self, other: &Self) -> bool {
        let coord = |p: Vec3| robust::Coord3D {
            x: p[0],
            y: p[1],
            z: p[2],
        };
        let [a, b, c] = self.plane_points.map(coord);
        other
            .plane_points
            .iter()
            .all(|point| robust::orient3d(a, b, c, coord(*point)) == 0.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum InterfaceAssessment {
    Missing,
    Laminar(Vec3),
    MultipleOrientations,
}

/// Sign-invariant evidence about the surface patches crossing one support.
///
/// Interface normals are axes for constitutive homogenization: `n` and `-n`
/// describe the same lamination. Patches are aligned to the first reliable
/// normal before accumulation. Every distinct direction is checked against
/// every earlier one so a broad fan cannot be hidden by a central first patch.
#[derive(Clone, Debug, Default)]
pub(crate) struct InterfaceEvidence {
    directions: Vec<Vec3>,
    aligned_sum: Vec3,
    minimum_alignment: f64,
    ambiguous: bool,
}

impl InterfaceEvidence {
    pub(crate) fn new(minimum_alignment: f64) -> Self {
        Self {
            minimum_alignment,
            ..Self::default()
        }
    }

    pub(crate) fn add(&mut self, normal: Vec3, weight: f64) {
        if self.ambiguous {
            return;
        }
        let Some(mut unit) = unit(normal) else { return };
        if !weight.is_finite() || weight <= 0.0 {
            return;
        }
        if self
            .directions
            .first()
            .is_some_and(|&first| dot3(first, unit) < 0.0)
        {
            unit = unit.map(|value| -value);
        }
        let mut distinct = true;
        for &earlier in &self.directions {
            let alignment = dot3(earlier, unit).abs();
            if alignment < self.minimum_alignment {
                self.ambiguous = true;
                return;
            }
            distinct &= alignment < 1.0 - 64.0 * f64::EPSILON;
        }
        if distinct {
            self.directions.push(unit);
        }
        for (target, value) in self.aligned_sum.iter_mut().zip(unit) {
            *target += weight * value;
        }
    }

    fn faces(&mut self, volume: &Aabb, axis: usize, limits: [f64; 2], area: f64) {
        for (coordinate, sign) in limits.into_iter().zip([-1.0, 1.0]) {
            if strictly_inside(coordinate, volume.min[axis], volume.max[axis]) {
                let mut normal = [0.0; 3];
                normal[axis] = sign;
                self.add(normal, area);
            }
        }
    }

    pub(crate) fn assess(self) -> InterfaceAssessment {
        if self.ambiguous {
            return InterfaceAssessment::MultipleOrientations;
        }
        unit(self.aligned_sum).map_or(InterfaceAssessment::Missing, InterfaceAssessment::Laminar)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

fn point_bounds<const N: usize>(points: &[[f64; N]]) -> [[f64; N]; 2] {
    let mut min = [f64::INFINITY; N];
    let mut max = [f64::NEG_INFINITY; N];
    for point in points {
        for axis in 0..N {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    [min, max]
}

impl Aabb {
    pub(crate) fn around(points: &[Vec3]) -> Self {
        let [min, max] = point_bounds(points);
        Self { min, max }
    }

    fn from_xy(min: Point2, max: Point2, heights: [f64; 2]) -> Self {
        Self {
            min: [min[0], min[1], heights[0]],
            max: [max[0], max[1], heights[1]],
        }
    }

    pub(crate) fn xy_rect(&self) -> Rect<f64> {
        Rect::new((self.min[0], self.min[1]), (self.max[0], self.max[1]))
    }

    pub fn new(min: Vec3, max: Vec3) -> Result<Self> {
        if min.iter().chain(max.iter()).any(|v| !v.is_finite())
            || (0..3).any(|axis| max[axis] < min[axis])
        {
            return Err(RasterError::InvalidScene(format!(
                "invalid bounds {min:?}..{max:?}"
            )));
        }
        Ok(Self { min, max })
    }

    pub fn volume(&self) -> f64 {
        self.extents().into_iter().product()
    }

    pub fn intersects(&self, other: &Self) -> bool {
        (0..3).all(|axis| self.max[axis] > other.min[axis] && other.max[axis] > self.min[axis])
    }

    pub fn contains_half_open(&self, point: Vec3) -> bool {
        (0..3).all(|axis| point[axis] >= self.min[axis] && point[axis] < self.max[axis])
    }

    pub(crate) fn encloses(&self, other: &Self) -> bool {
        (0..3).all(|axis| self.min[axis] <= other.min[axis] && other.max[axis] <= self.max[axis])
    }

    pub fn intersection(&self, other: &Self) -> Option<Self> {
        let min: Vec3 = from_fn(|i| self.min[i].max(other.min[i]));
        let max: Vec3 = from_fn(|i| self.max[i].min(other.max[i]));
        (0..3)
            .all(|axis| max[axis] > min[axis])
            .then_some(Self { min, max })
    }

    pub(crate) fn union(self, other: Self) -> Self {
        Self {
            min: from_fn(|i| self.min[i].min(other.min[i])),
            max: from_fn(|i| self.max[i].max(other.max[i])),
        }
    }

    pub(crate) fn extents(&self) -> Vec3 {
        from_fn(|i| self.max[i] - self.min[i])
    }

    fn height_in(&self, low: f64, high: f64) -> f64 {
        (high.min(self.max[2]) - low.max(self.min[2])).max(0.0)
    }

    fn squared_distances<const N: usize>(&self, point: [f64; N]) -> [f64; 2] {
        let mut nearest = 0.0;
        let mut farthest = 0.0;
        for (axis, coordinate) in point.into_iter().enumerate() {
            let lower = self.min[axis] - coordinate;
            let upper = coordinate - self.max[axis];
            nearest += lower.max(upper).max(0.0).powi(2);
            farthest += lower.abs().max(upper.abs()).powi(2);
        }
        [nearest, farthest]
    }

    fn crosses_radius<const N: usize>(&self, center: [f64; N], radius: f64) -> bool {
        let [near, far] = self.squared_distances(center);
        near < radius * radius && far >= radius * radius
    }

    pub fn center(&self) -> Vec3 {
        from_fn(|i| 0.5 * (self.min[i] + self.max[i]))
    }

    fn corner(min: Vec3, max: Vec3, index: usize) -> Vec3 {
        from_fn(|axis| [min[axis], max[axis]][(index >> axis) & 1])
    }

    pub fn corners(&self) -> [Vec3; 8] {
        from_fn(|i| Self::corner(self.min, self.max, i))
    }

    pub fn child(&self, index: usize) -> Self {
        let mid = self.center();
        Self {
            min: Self::corner(self.min, mid, index),
            max: Self::corner(mid, self.max, index),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Polygon2 {
    pub exterior: Vec<[f64; 2]>,
    #[serde(default)]
    pub holes: Vec<Vec<[f64; 2]>>,
    #[serde(skip)]
    pub(crate) cache: PolygonCache,
}

/// Bounds and, for polygons with many edges, a hierarchy of edge bounds,
/// built on first use. Queries visit candidate edges in ring order, so every
/// indexed scan visits the edges the full scan would act on, in its order.
#[derive(Clone, Default)]
pub struct PolygonCache(std::sync::OnceLock<std::sync::Arc<PolygonIndex>>);

impl PartialEq for PolygonCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for PolygonCache {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("PolygonCache")
    }
}

/// Polygons with fewer edges keep the plain scans.
const EDGE_INDEX_MIN_EDGES: usize = 64;

pub struct PolygonIndex {
    bounds: [Point2; 2],
    rectangular: bool,
    edges: Option<IndexedEdges>,
}

type Edge = (usize, Point2, Point2);

struct IndexedEdges {
    tree: Bvh,
    segments: Vec<Edge>,
    /// +1 where a ring has the orientation its role expects (exterior
    /// counter-clockwise, holes clockwise), else -1.
    orientation: Vec<f64>,
}

impl IndexedEdges {
    /// Each segment occurs once, even when it spans the entire scan line.
    fn scan(&self, axis: usize, coordinate: f64) -> impl Iterator<Item = Edge> {
        self.tree
            .candidates(move |bounds| {
                bounds.min[axis] <= coordinate && coordinate <= bounds.max[axis]
            })
            .map(|index| self.segments[index])
    }
}

fn ring_edges(ring: &[Point2]) -> impl Iterator<Item = (Point2, Point2)> {
    (0..ring.len()).map(|index| (ring[index], ring[(index + 1) % ring.len()]))
}

impl Polygon2 {
    fn rings(&self) -> impl Iterator<Item = &Vec<Point2>> {
        std::iter::once(&self.exterior).chain(&self.holes)
    }

    fn segments(&self) -> impl Iterator<Item = Edge> {
        self.rings().enumerate().flat_map(|(ring, points)| {
            ring_edges(points).map(move |(start, end)| (ring, start, end))
        })
    }

    fn index(&self) -> &PolygonIndex {
        self.cache
            .0
            .get_or_init(|| std::sync::Arc::new(self.build_index()))
    }

    fn build_index(&self) -> PolygonIndex {
        let [min, max] = point_bounds(&self.exterior);
        // Keep the analytic box path after material unions turn boxes into
        // polygons. Overlay quantization on an already rectangular clipping
        // problem can otherwise perturb aligned, mirror-symmetric Yee slices.
        let rectangular = self.holes.is_empty()
            && ring_edges(&self.exterior).all(|(start, end)| {
                (0..2).any(|axis| {
                    start[axis] == end[axis] && [min[axis], max[axis]].contains(&start[axis])
                })
            });
        let count = self.rings().map(Vec::len).sum::<usize>();
        let edges = (count >= EDGE_INDEX_MIN_EDGES && (0..2).all(|axis| max[axis] > min[axis]))
            .then(|| {
                let segments: Vec<_> = self.segments().collect();
                let tree = Bvh::build(count, |index| {
                    let (_, start, end) = segments[index];
                    [start, end].map(|[horizontal, vertical]| [horizontal, vertical, 0.0])
                });
                let orientation = self
                    .rings()
                    .enumerate()
                    .map(|(ring, points)| {
                        if (signed_area(points) > 0.0) == (ring == 0) {
                            1.0
                        } else {
                            -1.0
                        }
                    })
                    .collect();
                IndexedEdges {
                    tree,
                    segments,
                    orientation,
                }
            });
        PolygonIndex {
            bounds: [min, max],
            rectangular,
            edges,
        }
    }

    /// Visit, in ring order, each edge whose bounding box may meet the closed
    /// box, as (ring, start, end), until ``visit`` returns true.
    pub(crate) fn for_each_edge_near(
        &self,
        min: [f64; 2],
        max: [f64; 2],
        mut visit: impl FnMut(usize, [f64; 2], [f64; 2]) -> bool,
    ) -> bool {
        let Some(edges) = &self.index().edges else {
            return self
                .segments()
                .any(|(ring, start, end)| visit(ring, start, end));
        };
        let bounds = Aabb::from_xy(min, max, [0.0; 2]);
        let mut ids: Vec<_> = edges.tree.query(&bounds).collect();
        ids.sort_unstable();
        ids.into_iter().any(|index| {
            let (ring, start, end) = edges.segments[index];
            visit(ring, start, end)
        })
    }

    fn clipped_edges(
        &self,
        rect: &Aabb,
        mut visit: impl FnMut(Point2, Point2, f64) -> bool,
    ) -> bool {
        self.for_each_edge_near(
            [rect.min[0], rect.min[1]],
            [rect.max[0], rect.max[1]],
            |_, start, end| {
                clipped_segment_length(start, end, rect)
                    .is_some_and(|length| visit(start, end, length))
            },
        )
    }

    /// Exact area of the polygon inside ``rect`` from the edges near it: the
    /// boundary integral of (x - x_min) dy over the polygon's edges inside the
    /// open rectangle, plus the rectangle's right side where the polygon lies
    /// just inside it. The other sides add nothing to that integral.
    fn local_intersection_area(&self, edges: &IndexedEdges, rect: &Aabb) -> f64 {
        let [x0, y0, _] = rect.min;
        let [x1, y1, _] = rect.max;
        let mut integral = 0.0;
        self.for_each_edge_near([x0, y0], [x1, y1], |ring, start, end| {
            if let Some([low, high]) = clipped_interval(start, end, rect, 0.0) {
                let point = |fraction| {
                    [
                        start[0] + fraction * (end[0] - start[0]) - x0,
                        start[1] + fraction * (end[1] - start[1]),
                    ]
                };
                let [lower, upper] = [low, high].map(point);
                integral +=
                    edges.orientation[ring] * (upper[1] - lower[1]) * 0.5 * (lower[0] + upper[0]);
            }
            false
        });
        // Heights where the vertical line just left of x1 crosses the boundary.
        // Crossings below y0 determine the initial parity, including at a vertex.
        let mut crossings = Vec::new();
        let mut inside = false;
        for (_, start, end) in edges.scan(0, x1) {
            if (start[0] < x1) == (end[0] < x1) {
                continue;
            }
            let height = if start[0] == x1 {
                start[1]
            } else if end[0] == x1 {
                end[1]
            } else {
                start[1] + (x1 - start[0]) * (end[1] - start[1]) / (end[0] - start[0])
            };
            if height <= y0 {
                inside = !inside;
            } else if height < y1 {
                crossings.push(height);
            }
        }
        crossings.sort_unstable_by(f64::total_cmp);
        let mut from = y0;
        let mut length = 0.0;
        for height in crossings.into_iter().chain([y1]) {
            if inside {
                length += height - from;
            }
            inside = !inside;
            from = height;
        }
        (integral + (x1 - x0) * length).clamp(0.0, (x1 - x0) * (y1 - y0))
    }

    pub fn new(exterior: Vec<[f64; 2]>, holes: Vec<Vec<[f64; 2]>>) -> Result<Self> {
        let exterior = normalize_ring(exterior, true, "exterior")?;
        let holes = holes
            .into_iter()
            .enumerate()
            .map(|(index, hole)| normalize_ring(hole, false, &format!("hole {index}")))
            .collect::<Result<Vec<_>>>()?;
        if holes.iter().any(|hole| !point_in_ring(hole[0], &exterior)) {
            return Err(RasterError::InvalidPolygon(
                "every hole must lie inside the exterior ring".into(),
            ));
        }
        Ok(Self {
            exterior,
            holes,
            cache: PolygonCache::default(),
        })
    }

    fn validate(&self) -> Result<()> {
        Self::new(self.exterior.clone(), self.holes.clone()).map(drop)
    }

    pub fn quantized(mut self, database_unit: f64) -> Result<Self> {
        if !database_unit.is_finite() || database_unit <= 0.0 {
            return Err(RasterError::InvalidPolygon(
                "database unit must be finite and positive".into(),
            ));
        }
        for point in self
            .exterior
            .iter_mut()
            .chain(self.holes.iter_mut().flatten())
        {
            point[0] = (point[0] / database_unit).round() * database_unit;
            point[1] = (point[1] / database_unit).round() * database_unit;
        }
        Self::new(self.exterior, self.holes)
    }

    pub fn bounds(&self) -> [[f64; 2]; 2] {
        self.index().bounds
    }

    pub fn contains_half_open(&self, point: [f64; 2]) -> bool {
        let Some(edges) = &self.index().edges else {
            return point_in_ring(point, &self.exterior)
                && !self.holes.iter().any(|hole| point_in_ring(point, hole));
        };
        // point_in_ring's rightward ray toggles on edges spanning the point's
        // y with their crossing to its right. Exterior and holes keep separate parities.
        let (mut exterior, mut holes) = (false, Vec::new());
        for (ring, start, end) in edges.scan(1, point[1]) {
            if crosses_ray(point, start, end) {
                if ring == 0 {
                    exterior = !exterior;
                } else {
                    holes.push(ring);
                }
            }
        }
        if !exterior {
            return false;
        }
        holes.sort_unstable();
        // Inside a hole when its ring was crossed an odd number of times.
        !holes.chunk_by(|a, b| a == b).any(|run| run.len() % 2 == 1)
    }

    pub fn intersection_area(&self, rect: &Aabb) -> f64 {
        let [minimum, maximum] = self.bounds();
        if (0..2).any(|axis| rect.max[axis] <= minimum[axis] || rect.min[axis] >= maximum[axis]) {
            return 0.0;
        }
        if self.index().rectangular {
            return (rect.max[0].min(maximum[0]) - rect.min[0].max(minimum[0]))
                * (rect.max[1].min(maximum[1]) - rect.min[1].max(minimum[1]));
        }
        if (0..2).all(|axis| rect.min[axis] <= minimum[axis] && rect.max[axis] >= maximum[axis]) {
            return self.area();
        }
        if !self.clipped_edges(rect, |_, _, _| true) {
            let center = rect.center();
            return if self.contains_half_open([center[0], center[1]]) {
                (rect.max[0] - rect.min[0]) * (rect.max[1] - rect.min[1])
            } else {
                0.0
            };
        }
        if let Some(edges) = &self.index().edges {
            return self.local_intersection_area(edges, rect);
        }
        self.to_geo()
            .intersection(&rect.xy_rect().to_polygon())
            .unsigned_area()
    }

    pub fn area(&self) -> f64 {
        signed_area(&self.exterior).abs()
            - self
                .holes
                .iter()
                .map(|hole| signed_area(hole).abs())
                .sum::<f64>()
    }

    fn signed_distance(&self, point: [f64; 2]) -> f64 {
        let distance = self
            .segments()
            .map(|(_, start, end)| point_segment_distance(point, start, end))
            .fold(f64::INFINITY, f64::min);
        if self.contains_half_open(point) {
            -distance
        } else {
            distance
        }
    }

    fn boundary_may_intersect_rect(&self, rect: &Aabb, padding: f64) -> bool {
        self.for_each_edge_near(
            [rect.min[0] - padding, rect.min[1] - padding],
            [rect.max[0] + padding, rect.max[1] + padding],
            |_, start, end| {
                (0..2).all(|axis| {
                    start[axis].max(end[axis]) + padding > rect.min[axis]
                        && start[axis].min(end[axis]) - padding < rect.max[axis]
                })
            },
        )
    }

    pub(crate) fn to_geo(&self) -> GeoPolygon<f64> {
        let mut lines = self.rings().map(|points| LineString::from(points.clone()));
        GeoPolygon::new(lines.next().unwrap(), lines.collect())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ExtrudedPolygon {
    pub polygon: Polygon2,
    pub z_min: f64,
    pub z_max: f64,
}

fn valid_radius(center: &[f64], radius: f64) -> bool {
    center.iter().all(|coordinate| coordinate.is_finite()) && radius.is_finite() && radius > 0.0
}

fn valid_height(low: f64, high: f64) -> bool {
    low.is_finite() && high.is_finite() && low < high
}

fn validate_height(z_min: f64, z_max: f64) -> Result<()> {
    if !valid_height(z_min, z_max) {
        return Err(RasterError::InvalidPolygon(
            "extrusion z bounds must be finite and increasing".into(),
        ));
    }
    Ok(())
}

impl ExtrudedPolygon {
    pub fn new(polygon: Polygon2, z_min: f64, z_max: f64) -> Result<Self> {
        validate_height(z_min, z_max)?;
        Ok(Self {
            polygon,
            z_min,
            z_max,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TaperedExtrudedPolygon {
    pub polygon: Polygon2,
    pub z_min: f64,
    pub z_max: f64,
    pub sidewall_angle_degrees: f64,
    pub width_to_z: f64,
}

impl TaperedExtrudedPolygon {
    pub fn new(
        polygon: Polygon2,
        z_min: f64,
        z_max: f64,
        sidewall_angle_degrees: f64,
        width_to_z: f64,
    ) -> Result<Self> {
        let extrusion = Self {
            polygon,
            z_min,
            z_max,
            sidewall_angle_degrees,
            width_to_z,
        };
        extrusion.validate_profile()?;
        Ok(extrusion)
    }

    fn validate_profile(&self) -> Result<()> {
        validate_height(self.z_min, self.z_max)?;
        if !self.sidewall_angle_degrees.is_finite()
            || self.sidewall_angle_degrees.abs() >= 89.0
            || !(0.0..=1.0).contains(&self.width_to_z)
        {
            return Err(RasterError::InvalidPolygon(
                "sidewall angle must be finite with magnitude below 89 degrees and width_to_z must lie in [0, 1]".into(),
            ));
        }
        Ok(())
    }

    fn padding(&self, volume: &Aabb) -> f64 {
        self.offset_at(volume.min[2])
            .abs()
            .max(self.offset_at(volume.max[2]).abs())
    }

    fn offset_at(&self, z: f64) -> f64 {
        let reference = self.z_min + self.width_to_z * (self.z_max - self.z_min);
        -(z - reference) * self.sidewall_angle_degrees.to_radians().tan()
    }

    fn contains_half_open(&self, point: Vec3) -> bool {
        if point[2] < self.z_min || point[2] >= self.z_max {
            return false;
        }
        self.polygon.signed_distance([point[0], point[1]]) <= self.offset_at(point[2])
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Geometry {
    Box {
        bounds: Aabb,
    },
    Sphere {
        center: Vec3,
        radius: f64,
    },
    Cylinder {
        center: [f64; 2],
        radius: f64,
        z_min: f64,
        z_max: f64,
    },
    ExtrudedPolygon(ExtrudedPolygon),
    TaperedExtrudedPolygon(TaperedExtrudedPolygon),
    TriangleMesh(TriangleMesh),
}

impl Geometry {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Box { bounds } => {
                Aabb::new(bounds.min, bounds.max)?;
            }
            Self::Sphere { center, radius } if !valid_radius(center, *radius) => {
                return Err(RasterError::InvalidScene(
                    "sphere center must be finite and radius positive".into(),
                ));
            }
            Self::Cylinder {
                center,
                radius,
                z_min,
                z_max,
            } if !valid_radius(center, *radius) || !valid_height(*z_min, *z_max) => {
                return Err(RasterError::InvalidScene(
                    "cylinder parameters must be finite with positive radius and height".into(),
                ));
            }
            Self::Cylinder { .. } | Self::Sphere { .. } => {}
            Self::ExtrudedPolygon(extrusion) => {
                extrusion.polygon.validate()?;
                validate_height(extrusion.z_min, extrusion.z_max)?;
            }
            Self::TaperedExtrudedPolygon(extrusion) => {
                extrusion.polygon.validate()?;
                extrusion.validate_profile()?;
            }
            Self::TriangleMesh(mesh) => mesh.validate()?,
        }
        Ok(())
    }

    pub fn bounds(&self) -> Aabb {
        match self {
            Self::Box { bounds } => *bounds,
            Self::Sphere { center, radius } => Aabb {
                min: center.map(|v| v - radius),
                max: center.map(|v| v + radius),
            },
            Self::Cylinder {
                center,
                radius,
                z_min,
                z_max,
            } => Aabb {
                min: [center[0] - radius, center[1] - radius, *z_min],
                max: [center[0] + radius, center[1] + radius, *z_max],
            },
            Self::ExtrudedPolygon(extrusion) => {
                let [min, max] = extrusion.polygon.bounds();
                Aabb::from_xy(min, max, [extrusion.z_min, extrusion.z_max])
            }
            Self::TaperedExtrudedPolygon(extrusion) => {
                let [min, max] = extrusion.polygon.bounds();
                let expansion = extrusion
                    .offset_at(extrusion.z_min)
                    .max(extrusion.offset_at(extrusion.z_max))
                    .max(0.0);
                Aabb {
                    min: [min[0] - expansion, min[1] - expansion, extrusion.z_min],
                    max: [max[0] + expansion, max[1] + expansion, extrusion.z_max],
                }
            }
            Self::TriangleMesh(mesh) => mesh.bounds(),
        }
    }

    pub fn contains_half_open(&self, point: Vec3) -> bool {
        match self {
            Self::Box { bounds } => bounds.contains_half_open(point),
            Self::Sphere { center, radius } => squared_distance(point, *center) < radius * radius,
            Self::Cylinder {
                center,
                radius,
                z_min,
                z_max,
            } => {
                point[2] >= *z_min
                    && point[2] < *z_max
                    && squared_distance([point[0], point[1]], *center) < radius * radius
            }
            Self::ExtrudedPolygon(extrusion) => {
                point[2] >= extrusion.z_min
                    && point[2] < extrusion.z_max
                    && extrusion.polygon.contains_half_open([point[0], point[1]])
            }
            Self::TaperedExtrudedPolygon(extrusion) => extrusion.contains_half_open(point),
            Self::TriangleMesh(mesh) => mesh.contains(point),
        }
    }

    pub fn exact_overlap_volume(&self, volume: &Aabb) -> Option<f64> {
        match self {
            Self::Box { bounds } => Some(
                bounds
                    .intersection(volume)
                    .map_or(0.0, |intersection| intersection.volume()),
            ),
            Self::ExtrudedPolygon(extrusion) => Some(
                extrusion.polygon.intersection_area(volume)
                    * volume.height_in(extrusion.z_min, extrusion.z_max),
            ),
            Self::TriangleMesh(mesh) => mesh.exact_overlap_volume(volume),
            Self::Sphere { .. } | Self::Cylinder { .. } | Self::TaperedExtrudedPolygon(_) => None,
        }
    }

    pub fn surface_may_intersect(&self, volume: &Aabb) -> bool {
        if !self.bounds().intersects(volume) {
            return false;
        }
        match self {
            Self::Box { .. } | Self::ExtrudedPolygon(_) => {
                let overlap = self.exact_overlap_volume(volume).unwrap_or(0.0);
                overlap > 0.0 && overlap < volume.volume()
            }
            Self::Sphere { center, radius } => volume.crosses_radius(*center, *radius),
            Self::Cylinder {
                center,
                radius,
                z_min,
                z_max,
            } => {
                // The bounds check has already established axial overlap.
                volume.crosses_radius(*center, *radius)
                    || [*z_min, *z_max]
                        .into_iter()
                        .any(|z| volume.min[2] < z && z < volume.max[2])
            }
            Self::TaperedExtrudedPolygon(extrusion) => {
                !volume
                    .corners()
                    .into_iter()
                    .all(|p| self.contains_half_open(p))
                    || extrusion
                        .polygon
                        .boundary_may_intersect_rect(volume, extrusion.padding(volume))
            }
            Self::TriangleMesh(mesh) => mesh.surface_may_intersect(volume),
        }
    }

    pub(crate) fn planar_patches(&self, volume: &Aabb) -> Option<Vec<PlanarPatch>> {
        if !self.surface_may_intersect(volume) {
            return Some(Vec::new());
        }
        let mut patches = Vec::new();
        let mut faces = |axis: usize, low: f64, high: f64| {
            let mut normal = [0.0; 3];
            normal[axis] = 1.0;
            for coordinate in [low, high] {
                if volume.min[axis] < coordinate && coordinate < volume.max[axis] {
                    let mut point = volume.min;
                    point[axis] = coordinate;
                    let mut plane_points = [point; 3];
                    for (i, p) in plane_points.iter_mut().enumerate().skip(1) {
                        let j = (axis + i) % 3;
                        p[j] = volume.max[j];
                    }
                    patches.push(PlanarPatch::new(plane_points, normal));
                }
            }
        };
        match self {
            Self::Box { bounds } => {
                for axis in 0..3 {
                    faces(axis, bounds.min[axis], bounds.max[axis]);
                }
            }
            Self::ExtrudedPolygon(extrusion) => {
                if extrusion.polygon.intersection_area(volume) > 0.0 {
                    faces(2, extrusion.z_min, extrusion.z_max);
                }
                extrusion.polygon.clipped_edges(volume, |start, end, _| {
                    let lower = volume.min[2];
                    let vertices = [
                        [start[0], start[1], lower],
                        [end[0], end[1], lower],
                        [start[0], start[1], volume.max[2]],
                    ];
                    let normal = [end[1] - start[1], start[0] - end[0], 0.0];
                    patches.push(PlanarPatch::new(vertices, normal));
                    false
                });
            }
            Self::TriangleMesh(mesh) => {
                patches.extend(mesh.patches(volume).map(|(patch, _)| patch))
            }
            // Curved or tapered geometry retains the adaptive path. Its
            // averaged interface normal cannot certify an exact partition.
            _ => return None,
        }
        Some(patches)
    }

    pub(crate) fn interface_evidence(
        &self,
        volume: &Aabb,
        minimum_alignment: f64,
    ) -> InterfaceEvidence {
        let mut evidence = InterfaceEvidence::new(minimum_alignment);
        let point = volume.center();
        let [dx, dy, _] = volume.extents();
        match self {
            Self::Box { bounds } => {
                let overlap: Vec3 = from_fn(|axis| {
                    (bounds.max[axis].min(volume.max[axis])
                        - bounds.min[axis].max(volume.min[axis]))
                    .max(0.0)
                });
                for axis in 0..3 {
                    let area = overlap[(axis + 1) % 3] * overlap[(axis + 2) % 3];
                    evidence.faces(volume, axis, [bounds.min[axis], bounds.max[axis]], area);
                }
            }
            Self::Sphere { center, radius } => {
                evidence.add(sub(point, *center), 1.0);
                let half_diagonal = 0.5 * squared_distance(volume.max, volume.min).sqrt();
                evidence.ambiguous |= half_diagonal / radius > 0.15;
            }
            Self::Cylinder {
                center,
                radius,
                z_min,
                z_max,
            } => {
                let [near, far] = volume.squared_distances(*center);
                if near >= radius * radius {
                    return evidence;
                }
                for (z, sign) in [(*z_min, -1.0), (*z_max, 1.0)] {
                    if volume.min[2] < z && z < volume.max[2] {
                        evidence.add([0.0, 0.0, sign], dx * dy);
                    }
                }
                if far >= radius * radius {
                    let radial = [point[0] - center[0], point[1] - center[1], 0.0];
                    evidence.add(radial, volume.height_in(*z_min, *z_max) * dx.max(dy));
                    let half_diagonal_xy = 0.5 * (dx.powi(2) + dy.powi(2)).sqrt();
                    evidence.ambiguous |= half_diagonal_xy / radius > 0.15;
                }
            }
            Self::ExtrudedPolygon(e) => add_extrusion_evidence(
                &mut evidence,
                &e.polygon,
                [e.z_min, e.z_max],
                0.0,
                0.0,
                volume,
            ),
            Self::TaperedExtrudedPolygon(e) => add_extrusion_evidence(
                &mut evidence,
                &e.polygon,
                [e.z_min, e.z_max],
                e.sidewall_angle_degrees.to_radians().tan(),
                e.padding(volume),
                volume,
            ),
            Self::TriangleMesh(mesh) => {
                return mesh.interface_evidence(volume, minimum_alignment);
            }
        }
        evidence
    }
}

fn add_extrusion_evidence(
    evidence: &mut InterfaceEvidence,
    polygon: &Polygon2,
    heights: [f64; 2],
    slope: f64,
    padding: f64,
    volume: &Aabb,
) {
    evidence.faces(volume, 2, heights, polygon.intersection_area(volume));
    add_extrusion_side_evidence(evidence, polygon, heights, slope, padding, volume);
}

pub(crate) fn add_extrusion_side_evidence(
    evidence: &mut InterfaceEvidence,
    polygon: &Polygon2,
    [low, high]: [f64; 2],
    slope: f64,
    padding: f64,
    volume: &Aabb,
) {
    let z_overlap = volume.height_in(low, high);
    if z_overlap <= 0.0 {
        return;
    }
    let mut rect = *volume;
    for i in 0..2 {
        rect.min[i] -= padding;
        rect.max[i] += padding;
    }
    polygon.clipped_edges(&rect, |start, end, length| {
        let edge = [end[0] - start[0], end[1] - start[1]];
        evidence.add(sidewall_normal(edge, slope), length * z_overlap);
        false
    });
}

pub(crate) fn strictly_inside(value: f64, minimum: f64, maximum: f64) -> bool {
    let tolerance = 64.0 * f64::EPSILON * value.abs().max(minimum.abs()).max(maximum.abs());
    value > minimum + tolerance && value < maximum - tolerance
}

fn clipped_segment_length(a: Point2, b: Point2, rect: &Aabb) -> Option<f64> {
    let tolerance = 64.0
        * f64::EPSILON
        * a.iter()
            .chain(b.iter())
            .chain(rect.min[..2].iter())
            .chain(rect.max[..2].iter())
            .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    let [low, high] = clipped_interval(a, b, rect, tolerance)?;
    let length = (high - low) * squared_distance(a, b).sqrt();
    (length > tolerance).then_some(length)
}

fn clipped_interval(a: Point2, b: Point2, rect: &Aabb, tolerance: f64) -> Option<[f64; 2]> {
    // A sidewall on a support boundary does not divide its interior. Match
    // the strict face test used for boxes and extrusion caps.
    if (0..2).any(|axis| {
        a[axis].max(b[axis]) <= rect.min[axis] || a[axis].min(b[axis]) >= rect.max[axis]
    }) {
        return None;
    }
    let delta = [b[0] - a[0], b[1] - a[1]];
    let mut low: f64 = 0.0;
    let mut high: f64 = 1.0;
    for (p, q) in [
        (-delta[0], a[0] - rect.min[0]),
        (delta[0], rect.max[0] - a[0]),
        (-delta[1], a[1] - rect.min[1]),
        (delta[1], rect.max[1] - a[1]),
    ] {
        if p == 0.0 {
            if q <= tolerance {
                return None;
            }
            continue;
        }
        let ratio = q / p;
        if p < 0.0 {
            low = low.max(ratio);
        } else {
            high = high.min(ratio);
        }
        if low >= high {
            return None;
        }
    }
    Some([low, high])
}

fn sidewall_normal(edge: [f64; 2], slope: f64) -> Vec3 {
    normalize([edge[1], -edge[0], slope * edge[0].hypot(edge[1])])
}

fn squared_distance<const N: usize>(left: [f64; N], right: [f64; N]) -> f64 {
    (0..N).map(|i| (left[i] - right[i]).powi(2)).sum()
}

pub(crate) fn triangles(points: &[Vec3]) -> impl Iterator<Item = [Vec3; 3]> {
    points
        .windows(2)
        .skip(1)
        .map(|edge| [points[0], edge[0], edge[1]])
}

pub(crate) fn clip_face(
    points: &[Vec3],
    coordinate: impl Fn(Vec3) -> f64,
    inside: impl Fn(f64) -> bool,
    fraction: impl Fn(f64, f64) -> f64,
    mut crossing: impl FnMut(Vec3),
) -> Vec<Vec3> {
    let Some(mut previous) = points.last().copied() else {
        return Vec::new();
    };
    let mut value = coordinate(previous);
    let mut output = Vec::with_capacity(points.len() + 1);
    for &current in points {
        let next = coordinate(current);
        if inside(value) != inside(next) {
            let ratio = fraction(value, next);
            let hit = from_fn(|axis| previous[axis] + ratio * (current[axis] - previous[axis]));
            output.push(hit);
            crossing(hit);
        }
        if inside(next) {
            output.push(current);
        }
        previous = current;
        value = next;
    }
    output
}

pub(crate) fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn dot3(left: Vec3, right: Vec3) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

pub(crate) fn unit(value: Vec3) -> Option<Vec3> {
    let length = dot3(value, value).sqrt();
    (length.is_finite() && length > 0.0).then(|| value.map(|component| component / length))
}

pub(crate) fn normalize(value: Vec3) -> Vec3 {
    let length = dot3(value, value).sqrt();
    if length == 0.0 {
        value
    } else {
        value.map(|v| v / length)
    }
}

fn normalize_ring(mut ring: Vec<[f64; 2]>, ccw: bool, name: &str) -> Result<Vec<[f64; 2]>> {
    if ring.iter().flatten().any(|value| !value.is_finite()) {
        return Err(RasterError::InvalidPolygon(format!(
            "{name} coordinates must be finite"
        )));
    }
    if ring.first() == ring.last() {
        ring.pop();
    }
    ring.dedup();
    while ring.len() >= 3 {
        let collinear = (0..ring.len()).find(|&index| {
            let previous = ring[(index + ring.len() - 1) % ring.len()];
            let point = ring[index];
            let next = ring[(index + 1) % ring.len()];
            let incoming = [point[0] - previous[0], point[1] - previous[1]];
            let outgoing = [next[0] - point[0], next[1] - point[1]];
            let cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0];
            let scale = incoming[0].hypot(incoming[1]) * outgoing[0].hypot(outgoing[1]);
            cross.abs() <= f64::EPSILON * scale
        });
        let Some(index) = collinear else { break };
        ring.remove(index);
    }
    if ring.len() < 3 {
        return Err(RasterError::InvalidPolygon(format!(
            "{name} requires at least three non-collinear points"
        )));
    }
    if ring_self_intersects(&ring) {
        return Err(RasterError::InvalidPolygon(format!(
            "{name} is self-intersecting"
        )));
    }
    let area = signed_area(&ring);
    if area == 0.0 {
        return Err(RasterError::InvalidPolygon(format!("{name} has zero area")));
    }
    if (area > 0.0) != ccw {
        ring.reverse();
    }
    Ok(ring)
}

fn signed_area(ring: &[[f64; 2]]) -> f64 {
    let origin = ring[0];
    0.5 * ring_edges(ring)
        .map(|(start, end)| orient(origin, start, end))
        .sum::<f64>()
}

fn crosses_ray(point: Point2, start: Point2, end: Point2) -> bool {
    (start[1] > point[1]) != (end[1] > point[1])
        && point[0] < start[0] + (point[1] - start[1]) * (end[0] - start[0]) / (end[1] - start[1])
}

fn point_in_ring(point: Point2, ring: &[Point2]) -> bool {
    ring_edges(ring).fold(false, |inside, (start, end)| {
        inside != crosses_ray(point, start, end)
    })
}

fn point_segment_distance(point: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let edge = [b[0] - a[0], b[1] - a[1]];
    let length2 = edge[0] * edge[0] + edge[1] * edge[1];
    if length2 == 0.0 {
        return squared_distance(point, a).sqrt();
    }
    let t = (((point[0] - a[0]) * edge[0] + (point[1] - a[1]) * edge[1]) / length2).clamp(0.0, 1.0);
    let closest = [a[0] + t * edge[0], a[1] + t * edge[1]];
    squared_distance(point, closest).sqrt()
}

fn orient(origin: Point2, first: Point2, second: Point2) -> f64 {
    (first[0] - origin[0]) * (second[1] - origin[1])
        - (first[1] - origin[1]) * (second[0] - origin[0])
}

fn ring_self_intersects(ring: &[Point2]) -> bool {
    ring_edges(ring).enumerate().any(|(index, (start, end))| {
        ring_edges(ring).skip(index + 2).any(|(left, right)| {
            orient(start, end, left) * orient(start, end, right) < 0.0
                && orient(left, right, start) * orient(left, right, end) < 0.0
        })
    })
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;

    use super::*;

    /// A sawtooth-topped slab with square and triangular holes: enough edges
    /// for the edge index, with vertices on the sample lattice below.
    fn indexed_polygon() -> Polygon2 {
        let teeth = 40;
        let mut exterior = vec![[0.0, 0.0], [teeth as f64, 0.0]];
        for tooth in (0..teeth).rev() {
            let x = tooth as f64;
            exterior.push([x + 1.0, 1.0]);
            exterior.push([x + 0.5, 1.0 + 0.25 * (1 + tooth % 3) as f64]);
        }
        exterior.push([0.0, 1.0]);
        let mut holes = Vec::new();
        for index in 0..teeth / 2 {
            let x = 2.0 * index as f64;
            holes.push(vec![
                [x + 0.25, 0.25],
                [x + 0.25, 0.5],
                [x + 0.75, 0.5],
                [x + 0.75, 0.25],
            ]);
            holes.push(vec![[x + 1.25, 0.25], [x + 1.5, 0.75], [x + 1.75, 0.25]]);
        }
        let polygon = Polygon2::new(exterior, holes).unwrap();
        assert!(polygon.index().edges.is_some());
        polygon
    }

    fn reference_area(ring: &[[f64; 2]], rect: &Aabb) -> f64 {
        // Sutherland-Hodgman against the rectangle, then the shoelace formula.
        let mut points = ring.to_vec();
        for (axis, value, keep_above) in [
            (0, rect.min[0], true),
            (0, rect.max[0], false),
            (1, rect.min[1], true),
            (1, rect.max[1], false),
        ] {
            let inside =
                |point: &[f64; 2]| (point[axis] >= value) == keep_above || point[axis] == value;
            let mut clipped = Vec::new();
            for index in 0..points.len() {
                let (a, b) = (points[index], points[(index + 1) % points.len()]);
                if inside(&a) {
                    clipped.push(a);
                }
                if inside(&a) != inside(&b) {
                    let t = (value - a[axis]) / (b[axis] - a[axis]);
                    let mut point = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                    point[axis] = value;
                    clipped.push(point);
                }
            }
            points = clipped;
            if points.is_empty() {
                return 0.0;
            }
        }
        signed_area(&points).abs()
    }

    #[test]
    fn indexed_containment_matches_the_full_scan_on_and_off_edges() {
        let polygon = indexed_polygon();
        for i in -4..=168 {
            for j in -4..=72 {
                // Quarter steps land on vertices, edges and hole sides.
                let point = [i as f64 * 0.25, j as f64 * 0.025];
                let expected = point_in_ring(point, &polygon.exterior)
                    && !polygon.holes.iter().any(|hole| point_in_ring(point, hole));
                assert_eq!(polygon.contains_half_open(point), expected, "{point:?}");
            }
        }
    }

    #[test]
    fn indexed_area_matches_clipping_and_edge_queries_match_the_full_scan() {
        let polygon = indexed_polygon();
        let rings: Vec<&Vec<[f64; 2]>> = std::iter::once(&polygon.exterior)
            .chain(&polygon.holes)
            .collect();
        for i in -2..=82 {
            for j in -2..=34 {
                for size in [0.05, 0.25, 0.5, 3.0] {
                    // Cells on the lattice and offset from it.
                    for offset in [0.0, 0.0137] {
                        let min = [i as f64 * 0.5 + offset, j as f64 * 0.05 - offset];
                        let rect = Aabb {
                            min: [min[0], min[1], 0.0],
                            max: [min[0] + size, min[1] + size, 1.0],
                        };
                        let expected = reference_area(&polygon.exterior, &rect)
                            - polygon
                                .holes
                                .iter()
                                .map(|hole| reference_area(hole, &rect))
                                .sum::<f64>();
                        assert_abs_diff_eq!(
                            polygon.intersection_area(&rect),
                            expected,
                            epsilon = 1e-12
                        );

                        let mut scanned = Vec::new();
                        for (ring, points) in rings.iter().enumerate() {
                            for index in 0..points.len() {
                                let (a, b) = (points[index], points[(index + 1) % points.len()]);
                                if clipped_segment_length(a, b, &rect).is_some() {
                                    scanned.push((ring, a, b));
                                }
                            }
                        }
                        let mut indexed = Vec::new();
                        polygon.for_each_edge_near(
                            min,
                            [rect.max[0], rect.max[1]],
                            |ring, a, b| {
                                if clipped_segment_length(a, b, &rect).is_some() {
                                    indexed.push((ring, a, b));
                                }
                                false
                            },
                        );
                        assert_eq!(indexed, scanned, "{rect:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn coplanarity_is_exact_even_for_nearby_interfaces() {
        for scale in [1e-9, 1.0, 1e6] {
            let a = [0.0, 0.0, 0.12922938711858142 * scale];
            let b = [0.38 * scale, a[1], a[2]];
            let c = [
                0.0,
                0.10917430392031627 * scale,
                0.16249274769930494 * scale,
            ];
            let d = [b[0], c[1], c[2]];
            let first = PlanarPatch {
                point: a,
                normal: [0.0, -0.3, 1.0],
                plane_points: [a, b, c],
            };
            let mut second = PlanarPatch {
                point: d,
                normal: [0.0, 0.3, -1.0],
                plane_points: [d, c, b],
            };
            assert!(first.coplanar_with(&second));
            assert!(second.coplanar_with(&first));
            // Moving just one coordinate by one representable step makes a
            // distinct plane. No distance/angle tolerance may merge it back.
            second.plane_points[0][2] = f64::from_bits(d[2].to_bits() + 1);
            assert!(!first.coplanar_with(&second));
        }
    }

    #[test]
    fn normalizes_winding_and_removes_collinear_points() {
        let polygon = Polygon2::new(
            vec![[0.0, 0.0], [0.0, 1.0], [0.5, 1.0], [1.0, 1.0], [1.0, 0.0]],
            vec![],
        )
        .unwrap();
        assert_eq!(polygon.exterior.len(), 4);
        assert!(signed_area(&polygon.exterior) > 0.0);
    }

    #[test]
    fn polygon_normalization_preserves_nanometre_features() {
        for scale in [1.0_f64, 1e-6, 1e-9] {
            let x = 1.7e-6;
            let y = 3.55e-6;
            let polygon = Polygon2::new(
                vec![
                    [x, y],
                    [x + scale, y],
                    [x + scale, y + scale],
                    [x, y + scale],
                ],
                vec![],
            )
            .unwrap();
            assert_eq!(polygon.exterior.len(), 4);
            assert_abs_diff_eq!(
                polygon.area(),
                scale * scale,
                epsilon = scale * scale * 1e-8
            );
        }
    }

    #[test]
    fn exact_overlap_respects_holes() {
        let polygon = Polygon2::new(
            vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]],
            vec![vec![[0.5, 0.5], [0.5, 1.5], [1.5, 1.5], [1.5, 0.5]]],
        )
        .unwrap();
        let bounds = Aabb {
            min: [0.0, 0.0, 0.0],
            max: [2.0, 2.0, 1.0],
        };
        assert_abs_diff_eq!(polygon.intersection_area(&bounds), 3.0, epsilon = 1e-12);
    }

    #[test]
    fn interface_evidence_accepts_one_planar_face() {
        let geometry = Geometry::Box {
            bounds: Aabb::new([0.0, -1.0, -1.0], [0.5, 2.0, 2.0]).unwrap(),
        };
        let support = Aabb::new([0.0; 3], [1.0; 3]).unwrap();
        assert!(matches!(
            geometry.interface_evidence(&support, 0.995).assess(),
            InterfaceAssessment::Laminar(normal) if normal[0].abs() == 1.0
        ));
    }

    #[test]
    fn antiparallel_faces_form_one_lamination_axis() {
        let geometry = Geometry::Box {
            bounds: Aabb::new([0.25, -1.0, -1.0], [0.75, 2.0, 2.0]).unwrap(),
        };
        let support = Aabb::new([0.0; 3], [1.0; 3]).unwrap();
        assert!(matches!(
            geometry.interface_evidence(&support, 0.995).assess(),
            InterfaceAssessment::Laminar(normal) if normal[0].abs() == 1.0
        ));
    }

    #[test]
    fn box_corner_is_not_reduced_to_an_average_normal() {
        let geometry = Geometry::Box {
            bounds: Aabb::new([0.0, 0.0, -1.0], [0.5, 0.5, 2.0]).unwrap(),
        };
        let support = Aabb::new([0.0; 3], [1.0; 3]).unwrap();
        assert_eq!(
            geometry.interface_evidence(&support, 0.995).assess(),
            InterfaceAssessment::MultipleOrientations
        );
    }

    #[test]
    fn interface_evidence_checks_every_pair_of_directions() {
        let mut evidence = InterfaceEvidence::new(3.0_f64.to_radians().cos());
        for angle in [0.0_f64, 2.0, -2.0] {
            let radians = angle.to_radians();
            evidence.add([radians.cos(), radians.sin(), 0.0], 1.0);
        }
        assert_eq!(evidence.assess(), InterfaceAssessment::MultipleOrientations);
    }

    #[test]
    fn tapered_sidewall_normal_is_scale_invariant() {
        let slope = 30.0_f64.to_radians().tan();
        let base = sidewall_normal([0.6, 0.8], slope);
        let micrometres = sidewall_normal([0.6e-6, 0.8e-6], slope);
        for axis in 0..3 {
            assert_abs_diff_eq!(base[axis], micrometres[axis], epsilon = 1e-12);
        }
    }

    #[test]
    fn curved_surface_requires_a_locally_planar_support() {
        let geometry = Geometry::Sphere {
            center: [0.5; 3],
            radius: 0.4,
        };
        let coarse = Aabb::new([0.0; 3], [1.0; 3]).unwrap();
        let fine = Aabb::new([0.49, 0.49, 0.89], [0.51, 0.51, 0.91]).unwrap();
        assert_eq!(
            geometry.interface_evidence(&coarse, 0.995).assess(),
            InterfaceAssessment::MultipleOrientations
        );
        assert!(matches!(
            geometry.interface_evidence(&fine, 0.995).assess(),
            InterfaceAssessment::Laminar(normal) if normal[2] > 0.99
        ));
    }

    #[test]
    fn rejects_bow_tie() {
        assert!(
            Polygon2::new(vec![[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]], vec![]).is_err()
        );
    }

    proptest! {
        #[test]
        fn rectangle_overlap_is_translation_invariant(
            x in -1e3f64..1e3,
            y in -1e3f64..1e3,
            width in 1e-6f64..10.0,
            height in 1e-6f64..10.0,
        ) {
            let polygon = Polygon2::new(
                vec![
                    [x, y],
                    [x + width, y],
                    [x + width, y + height],
                    [x, y + height],
                ],
                vec![],
            ).unwrap();
            let bounds = Aabb {
                min: [x, y, 0.0],
                max: [x + width, y + height, 1.0],
            };
            prop_assert!((polygon.intersection_area(&bounds) - width * height).abs()
                <= 1e-8 * (width * height).max(1.0));
        }
    }
}
