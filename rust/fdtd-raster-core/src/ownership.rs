//! Exact material ownership for scenes made from rectilinear extrusions.
//!
//! Resolve priority in XY between consecutive object heights, then union by
//! material. The resulting prisms have disjoint interiors. Caps only retain
//! the area not occupied by the same material on the other side of the plane.
use geo::{BooleanOps, CoordsIter, MapCoords, MultiPolygon, Polygon as GeoPolygon};

use crate::geometry::{
    InterfaceAssessment, InterfaceEvidence, add_extrusion_side_evidence, strictly_inside,
};
use crate::{Aabb, ExtrudedPolygon, Geometry, Object, Polygon2, Scene};

pub(crate) struct ResolvedExtrusions {
    pub(crate) scene: Scene,
    caps: Vec<[Vec<Polygon2>; 2]>,
}

impl ResolvedExtrusions {
    #[cfg(test)]
    pub(crate) fn build(scene: &Scene) -> Option<Self> {
        Self::build_with_identity(scene, false)
    }

    pub(crate) fn build_with_identity(scene: &Scene, preserve: bool) -> Option<Self> {
        Self::resolve(scene, &scene.objects, preserve)
    }

    pub(crate) fn resolve<'a>(
        scene: &Scene,
        objects: impl IntoIterator<Item = &'a Object>,
        preserve: bool,
    ) -> Option<Self> {
        // Material table aliases do not introduce physical boundaries.
        let material = |id: usize| {
            if preserve {
                id
            } else {
                scene
                    .materials
                    .iter()
                    .position(|value| *value == scene.materials[id])
                    .unwrap()
            }
        };
        let mut inputs = Vec::new();
        let mut heights = Vec::new();
        for object in objects {
            let bounds = object.geometry.bounds();
            let polygon = match &object.geometry {
                Geometry::Box { .. } => bounds.xy_rect().to_polygon(),
                Geometry::ExtrudedPolygon(extrusion) => extrusion.polygon.to_geo(),
                _ => return None,
            };
            let height = bounds.min[2]..bounds.max[2];
            if height.is_empty() || bounds.volume() == 0.0 {
                continue;
            }
            heights.extend([height.start, height.end]);
            let region = MultiPolygon(vec![polygon]);
            inputs.push((object, region, height, material(object.material_id)));
        }
        let coordinates = CoordinateRestore::new(
            inputs
                .iter()
                .flat_map(|(_, polygon, ..)| polygon.coords_iter()),
        );
        // The overlay lattice cannot distinguish arbitrarily close input
        // coordinates. Preserve thin layers through the original exact planar
        // partition path instead of silently deleting them during Boolean ops.
        if coordinates.axes.iter().any(|axis| {
            axis.windows(2)
                .any(|pair| pair[1] - pair[0] <= 2.0 * coordinates.tolerance)
        }) {
            return None;
        }
        inputs.sort_by_key(|(object, ..)| (object.priority, object.id));
        heights.sort_by(f64::total_cmp);
        heights.dedup();
        let background = material(scene.background_material);
        let empty = MultiPolygon::<f64>(vec![]);
        let mut layers = Vec::new();
        for height in heights.windows(2) {
            let mut covered = empty.clone();
            let mut materials = vec![empty.clone(); scene.materials.len()];
            // The highest (priority, ID) owns overlaps, even when it explicitly
            // paints background material. Only discard background after masking.
            for (_, polygon, span, material_id) in inputs.iter().rev() {
                if span.start >= height[1] || span.end <= height[0] {
                    continue;
                }
                let visible = coordinates.restore(polygon.difference(&covered));
                if *material_id != background {
                    materials[*material_id] =
                        coordinates.restore(materials[*material_id].union(&visible));
                }
                covered = coordinates.restore(covered.union(polygon));
            }
            layers.push(materials);
        }
        let mut result = Self {
            scene: Scene {
                materials: scene.materials.clone(),
                objects: vec![],
                background_material: background,
            },
            caps: vec![],
        };
        for (layer_index, layer) in layers.iter().enumerate() {
            for (material_id, region) in layer.iter().enumerate() {
                for polygon in &region.0 {
                    let caps =
                        [layer_index.checked_sub(1), Some(layer_index + 1)].map(|neighbor| {
                            let adjacent = neighbor
                                .and_then(|i| layers.get(i))
                                .map_or(&empty, |layer| &layer[material_id]);
                            coordinates
                                .restore(MultiPolygon(vec![polygon.clone()]).difference(adjacent))
                                .0
                                .iter()
                                .map(from_geo)
                                .collect()
                        });
                    result.caps.push(caps);
                    result.scene.objects.push(Object {
                        id: result.scene.objects.len() as u64,
                        material_id,
                        priority: 0,
                        geometry: Geometry::ExtrudedPolygon(ExtrudedPolygon {
                            polygon: from_geo(polygon),
                            z_min: heights[layer_index],
                            z_max: heights[layer_index + 1],
                        }),
                    });
                }
            }
        }
        Some(result)
    }

    pub(crate) fn interface(
        &self,
        volume: &Aabb,
        candidates: &[usize],
        minimum_alignment: f64,
    ) -> InterfaceAssessment {
        let mut evidence = InterfaceEvidence::new(minimum_alignment);
        for &index in candidates {
            let Geometry::ExtrudedPolygon(extrusion) = &self.scene.objects[index].geometry else {
                unreachable!("resolved ownership only contains extrusions");
            };
            add_extrusion_side_evidence(
                &mut evidence,
                &extrusion.polygon,
                [extrusion.z_min, extrusion.z_max],
                0.0,
                0.0,
                volume,
            );
            for (height, polygons) in [extrusion.z_min, extrusion.z_max]
                .into_iter()
                .zip(&self.caps[index])
            {
                if strictly_inside(height, volume.min[2], volume.max[2]) {
                    let area = polygons
                        .iter()
                        .map(|polygon| polygon.intersection_area(volume))
                        .sum();
                    evidence.add([0.0, 0.0, 1.0], area);
                }
            }
        }
        evidence.assess()
    }
}

fn from_geo(polygon: &GeoPolygon<f64>) -> Polygon2 {
    let ring = |line: &geo::LineString<f64>| {
        line.0[..line.0.len() - 1]
            .iter()
            .map(|point| [point.x, point.y])
            .collect()
    };
    Polygon2 {
        exterior: ring(polygon.exterior()),
        holes: polygon.interiors().iter().map(ring).collect(),
        cache: Default::default(),
    }
}

/// `geo` overlays quantize XY to an integer lattice with roughly 29 bits per
/// half-extent. Restore original axis coordinates within a rounding tolerance
/// derived from the scene extent after each operation, so quantization cannot
/// move an input-aligned face
/// just inside a support and turn a laminar layer into a spurious corner.
struct CoordinateRestore {
    axes: [Vec<f64>; 2],
    tolerance: f64,
}

impl CoordinateRestore {
    fn new(points: impl Iterator<Item = geo::Coord<f64>>) -> Self {
        let mut axes = [vec![], vec![]];
        for point in points {
            axes[0].push(point.x);
            axes[1].push(point.y);
        }
        let mut extent = 0.0_f64;
        let mut magnitude = 0.0_f64;
        for axis in &mut axes {
            axis.sort_by(f64::total_cmp);
            axis.dedup();
            if let (Some(first), Some(last)) = (axis.first(), axis.last()) {
                extent = extent.max(last - first);
                magnitude = magnitude.max(first.abs()).max(last.abs());
            }
        }
        let lattice_step = if extent > 0.0 {
            2.0_f64.powf((extent * 0.5).log2().trunc() - 29.0)
        } else {
            0.0
        };
        Self {
            axes,
            tolerance: 2.0 * lattice_step + 16.0 * f64::EPSILON * magnitude,
        }
    }

    fn restore(&self, polygons: MultiPolygon<f64>) -> MultiPolygon<f64> {
        polygons.map_coords(|point| {
            let snap = |value: f64, axis: usize| {
                let values = &self.axes[axis];
                let i = values.partition_point(|v| *v < value);
                [i.checked_sub(1), Some(i)]
                    .into_iter()
                    .flatten()
                    .filter_map(|i| values.get(i))
                    .copied()
                    .filter(|v| (*v - value).abs() <= self.tolerance)
                    .min_by(|a, b| (a - value).abs().total_cmp(&(b - value).abs()))
                    .unwrap_or(value)
            };
            geo::Coord {
                x: snap(point.x, 0),
                y: snap(point.y, 1),
            }
        })
    }
}
