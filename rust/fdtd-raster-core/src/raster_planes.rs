use std::collections::HashMap;

use super::{DiagnosticSummary, IntegrationOptions, TensorArray};
use crate::{Geometry, Grid, Scene, grid::SupportSpec};

/// The bounding slab and active object set certify z translation for boxes
/// and extruded polygons. A sloped/curved object or a crossed z face forces
/// that layer to be integrated independently. Empty slabs are always equal.
pub(super) fn schedule(
    scene: &Scene,
    grid: &Grid,
    support: SupportSpec,
    options: &IntegrationOptions,
) -> Option<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    if options.periodic_axes[2] {
        return None;
    }
    let nz = support.logical_shape(grid)[2];
    let bounds = scene.objects.iter().map(|object| {
        let geometry = &object.geometry;
        let fixed = matches!(
            geometry,
            Geometry::Box { .. } | Geometry::ExtrudedPolygon(_)
        );
        (geometry.bounds(), usize::from(!fixed))
    });
    let (mut starts, mut ends): (Vec<_>, Vec<_>) = bounds
        .map(|(b, changing)| ((b.min[2], changing), (b.max[2], changing)))
        .unzip();
    starts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    ends.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let (mut entered, mut left, mut changing) = (0, 0, 0);
    let mut known = HashMap::new();
    let mut layers = Vec::new();
    let mut ids = Vec::with_capacity(nz);
    let mut counts = Vec::new();
    for z in 0..nz {
        let slab = support.volume(grid, [0, 0, z]);
        let (lo, hi) = (slab.min[2], slab.max[2]);
        while entered < starts.len() && starts[entered].0 <= hi {
            changing += starts[entered].1;
            entered += 1;
        }
        while left < ends.len() && ends[left].0 < lo {
            changing -= ends[left].1;
            left += 1;
        }
        let empty = entered == left;
        let interior = !empty && changing == 0 && starts[entered - 1].0 < lo && ends[left].0 > hi;
        let next = layers.len();
        let id = if empty || interior {
            // The sweep's event count identifies the active-object set until
            // its next change. Empty strata share a single background plane.
            let key = if empty {
                (0, 0)
            } else {
                (entered + left, (hi - lo).to_bits())
            };
            *known.entry(key).or_insert(next)
        } else {
            next
        };
        if id == next {
            layers.push(z);
            counts.push(0);
        }
        ids.push(id);
        counts[id] += 1;
    }
    (layers.len() * 2 <= nz).then_some((layers, ids, counts))
}

#[derive(Default)]
pub(super) struct Bank {
    physical: HashMap<Box<[u32]>, usize>,
    layers: Vec<Vec<usize>>,
}

impl Bank {
    pub(super) fn add(&mut self, tensor: TensorArray) {
        let [_, _, ny, nx] = tensor.shape;
        let mut layer = Vec::new();
        for plane in tensor.values.chunks(nx * ny) {
            let bits: &[u32] = bytemuck::cast_slice(plane);
            let key = if bits.iter().all(|&value| value == bits[0]) {
                &bits[..1]
            } else {
                bits
            };
            let id = self.physical.get(key).copied().unwrap_or_else(|| {
                let next = self.physical.len();
                self.physical.insert(key.into(), next);
                next
            });
            layer.push(id);
        }
        self.layers.push(layer);
    }

    pub(super) fn finish(self, spatial: [usize; 3], indices: &[usize]) -> TensorArray {
        let [nz, ny, nx] = spatial;
        let components = self.layers.iter().map(Vec::len).max().unwrap();
        if self.physical.len() == 1 {
            let plane = self.physical.keys().next().unwrap();
            if let [single] = &**plane {
                let value = f32::from_bits(*single);
                return TensorArray::dense([nx, ny, nz], components, vec![value]);
            }
        }
        let mut plane_ids = Vec::with_capacity(components * nz);
        for component in 0..components {
            for &layer in indices {
                let row = &self.layers[layer];
                // The compact-plane path is restricted to diagonal constitutive tensors.
                plane_ids.push(row[component.min(row.len() - 1)]);
            }
        }
        let size = nx * ny;
        let count = self.physical.len();
        let mut values = vec![0.0; count * size];
        for (bits, index) in self.physical {
            let plane = &mut values[index * size..(index + 1) * size];
            if let [single] = &*bits {
                plane.fill(f32::from_bits(*single));
            } else {
                plane.copy_from_slice(bytemuck::cast_slice(&bits));
            }
        }
        TensorArray {
            shape: [components, nz, ny, nx],
            values,
            plane_ids,
        }
    }
}

pub(super) fn accumulate(out: &mut DiagnosticSummary, layer: &DiagnosticSummary, n: usize) {
    macro_rules! sum {
        ($($field:ident),+) => { $(out.$field += layer.$field * n;)+ };
    }
    sum!(
        samples,
        background_samples,
        uniform_samples,
        exact_samples,
        adaptive_samples,
        unresolved_samples,
        smoothed_samples,
        ambiguous_interface_samples,
        fallback_multiple_orientations,
        fallback_multiple_objects,
        fallback_unresolved_geometry,
        fallback_missing_surface_evidence
    );
    out.candidate_object_tests += layer.candidate_object_tests * n as u64;
    out.estimated_fraction_error_sum += layer.estimated_fraction_error_sum * n as f64;
    out.maximum_estimated_fraction_error = out
        .maximum_estimated_fraction_error
        .max(layer.maximum_estimated_fraction_error);
}
