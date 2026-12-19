use std::array::from_fn;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::Instant;

#[path = "raster_planes.rs"]
mod planes;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::geometry::{InterfaceAssessment, cross, dot3, normalize};
use crate::grid::SupportSpec;
use crate::ownership::ResolvedExtrusions;
use crate::spatial::{Lattice, xyz};
use crate::{Aabb, Grid, Material, Result, Scene, SymmetricTensor, Vec3};

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Quality {
    Fast,
    #[default]
    Balanced,
    Reference,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SmoothingMode {
    #[default]
    Volume,
    FarjadpourDiagonal,
    FarjadpourFull,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OutputComponents {
    #[default]
    All,
    TwoDimensionalTm,
    TwoDimensionalTe,
}

#[derive(Clone, Debug)]
pub struct IntegrationOptions {
    pub smoothing: SmoothingMode,
    pub output_components: OutputComponents,
    /// Keep an exactly uniform scalar tensor as one value with its full logical shape.
    pub broadcast_uniform: bool,
    /// Emit the diagonal consumed by each Yee component for diagonal solver material grids.
    pub project_yee_diagonal: bool,
    /// Allow an immutable plane dictionary for large solver rasters.
    pub compact_planes: bool,
    /// Material IDs whose mixed supports use point ownership.
    pub staircase_materials: Vec<usize>,
    /// Complete electric/magnetic dual supports across these physical axes.
    pub periodic_axes: [bool; 3],
    minimum_depth: u8,
    max_depth: u8,
    fraction_error_tolerance: f64,
    minimum_normal_alignment: f64,
}

impl Default for IntegrationOptions {
    fn default() -> Self {
        Self::for_quality(Quality::Balanced)
    }
}

impl IntegrationOptions {
    fn includes(&self, support: SupportSpec) -> bool {
        use OutputComponents::{TwoDimensionalTe, TwoDimensionalTm};
        match support {
            SupportSpec::CELL => true,
            SupportSpec::NODE => {
                self.smoothing == SmoothingMode::FarjadpourFull
                    && self.output_components != TwoDimensionalTm
            }
            SupportSpec::EZ | SupportSpec::HX | SupportSpec::HY => {
                self.output_components != TwoDimensionalTe
            }
            SupportSpec::EX | SupportSpec::EY | SupportSpec::HZ => {
                self.output_components != TwoDimensionalTm
            }
        }
    }

    pub fn for_quality(quality: Quality) -> Self {
        let (minimum_depth, max_depth, fraction_error_tolerance, minimum_normal_alignment) =
            match quality {
                Quality::Fast => (0, 0, 1.25e-1, 0.98),
                Quality::Balanced => (1, 2, 1e-2, 0.995),
                Quality::Reference => (3, 5, 1e-4, 0.999),
            };
        Self {
            smoothing: SmoothingMode::Volume,
            output_components: OutputComponents::All,
            broadcast_uniform: false,
            project_yee_diagonal: false,
            compact_planes: false,
            staircase_materials: Vec::new(),
            periodic_axes: [false; 3],
            minimum_depth,
            max_depth,
            fraction_error_tolerance,
            minimum_normal_alignment,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TensorArray {
    /// Compact constitutive components followed by storage order `(c, z, y, x)`.
    /// `c=1` is isotropic, `c=3` diagonal, and `c=6` symmetric packed.
    pub shape: [usize; 4],
    /// Component-major dense data, one broadcast scalar, or unique xy planes when `plane_ids` is populated.
    pub values: Vec<f32>,
    /// When present, index one physical xy plane per logical (component, z).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plane_ids: Vec<usize>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct DiagnosticSummary {
    pub samples: usize,
    pub background_samples: usize,
    pub uniform_samples: usize,
    pub exact_samples: usize,
    pub adaptive_samples: usize,
    pub unresolved_samples: usize,
    pub estimated_fraction_error_sum: f64,
    pub maximum_estimated_fraction_error: f64,
    pub smoothed_samples: usize,
    pub ambiguous_interface_samples: usize,
    pub fallback_multiple_orientations: usize,
    pub fallback_multiple_objects: usize,
    pub fallback_unresolved_geometry: usize,
    pub fallback_missing_surface_evidence: usize,
    pub candidate_object_tests: u64,
    pub validation_seconds: f64,
    pub indexing_seconds: f64,
    pub integration_seconds: f64,
    pub hashing_seconds: f64,
    pub elapsed_seconds: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RasterResult {
    /// Compact epsilon tensors at Ex, Ey, and Ez supports.
    pub epsilon: [TensorArray; 3],
    /// Compact epsilon tensor on the dual-cell centers shared by cross terms.
    pub node_epsilon: TensorArray,
    /// Compact mu tensors at Hx, Hy, and Hz supports.
    pub mu: [TensorArray; 3],
    /// Compact electric-conductivity tensors at Ex, Ey, and Ez supports.
    pub conductivity: [TensorArray; 3],
    /// Authoritative compact cell tensors with 1, 3, or 6 leading components.
    pub cell_epsilon: TensorArray,
    pub cell_mu: TensorArray,
    pub cell_conductivity: TensorArray,
    pub diagnostics: DiagnosticSummary,
    pub scene_hash: String,
}

#[derive(Clone, Copy)]
struct RasterDomain<'a> {
    scene: &'a Scene,
    index: &'a ObjectIndex,
    grid: &'a Grid,
    options: &'a IntegrationOptions,
}

struct ObjectIndex {
    lattice: Lattice,
    bins: Vec<Vec<usize>>,
    object_bounds: Vec<Aabb>,
    resolved: Option<ResolvedExtrusions>,
    local_resolutions: LocalResolutions,
}

struct CandidateSet {
    indices: Vec<usize>,
    resolved: Option<ResolvedExtrusions>,
}

/// Exact ownership of the supports whose candidates are all extrusions, when
/// the whole scene cannot be resolved at once (for example because it also
/// contains a curved object). The resolution depends only on the candidate
/// set, and a scene has far fewer distinct candidate sets than supports, so
/// each set is resolved once per rasterization and shared across threads.
#[derive(Default)]
struct LocalResolutions {
    preserve: bool,
    cache: RwLock<HashMap<Vec<usize>, Arc<CandidateSet>>>,
}

impl LocalResolutions {
    fn get_or_build(&self, scene: &Scene, candidates: &[usize]) -> Arc<CandidateSet> {
        if let Some(found) = self.cache.read().unwrap().get(candidates) {
            return found.clone();
        }
        // Identical geometry is entirely owned by the highest (priority, ID),
        // including curved/mesh primitives on the adaptive path.
        let mut indices = candidates.to_vec();
        indices.retain(|&index| {
            let object = &scene.objects[index];
            !candidates.iter().any(|&other| {
                let other = &scene.objects[other];
                (other.priority, other.id) > (object.priority, object.id)
                    && other.geometry == object.geometry
            })
        });
        // An unrelated curved object elsewhere in the scene must not disable
        // exact ownership in supports containing only supported extrusions.
        let resolved = if indices.len() > 1 {
            let objects = indices.iter().map(|&index| &scene.objects[index]);
            ResolvedExtrusions::resolve(scene, objects, self.preserve)
        } else {
            None
        };
        if let Some(local) = &resolved {
            indices = (0..local.scene.objects.len()).collect();
        }
        let built = Arc::new(CandidateSet { indices, resolved });
        self.cache
            .write()
            .unwrap()
            .entry(candidates.to_vec())
            .or_insert(built)
            .clone()
    }
}

impl ObjectIndex {
    fn for_scene(scene: &Scene, grid: &Grid, preserve: bool) -> Self {
        let resolved = ResolvedExtrusions::build_with_identity(scene, preserve);
        let mut index = Self::build(resolved.as_ref().map_or(scene, |value| &value.scene), grid);
        index.local_resolutions.preserve = preserve;
        index.resolved = resolved;
        index
    }

    fn domain<'a>(
        &'a self,
        scene: &'a Scene,
        grid: &'a Grid,
        options: &'a IntegrationOptions,
    ) -> RasterDomain<'a> {
        RasterDomain {
            scene: self.resolved.as_ref().map_or(scene, |value| &value.scene),
            index: self,
            grid,
            options,
        }
    }

    fn build(scene: &Scene, grid: &Grid) -> Self {
        let shape = grid.shape().map(|count| count.div_ceil(8).clamp(1, 64));
        let ranges = grid.domain();
        let domain = Aabb {
            min: ranges.map(|range| range[0]),
            max: ranges.map(|range| range[1]),
        };
        let lattice = Lattice { domain, shape };
        let mut bins = vec![Vec::new(); shape.iter().product()];
        let object_bounds: Vec<_> = scene
            .objects
            .iter()
            .map(|object| object.geometry.bounds())
            .collect();
        for (index, bounds) in object_bounds.iter().enumerate() {
            if let Some(clipped) = bounds.intersection(&domain) {
                for bin in lattice.bins(&clipped) {
                    bins[bin].push(index);
                }
            }
        }
        Self {
            lattice,
            bins,
            object_bounds,
            resolved: None,
            local_resolutions: LocalResolutions::default(),
        }
    }

    fn query(&self, bounds: &Aabb) -> Vec<usize> {
        let Some(clipped) = bounds.intersection(&self.lattice.domain) else {
            return Vec::new();
        };
        let mut result = Vec::new();
        for bin in self.lattice.bins(&clipped) {
            result.extend_from_slice(&self.bins[bin]);
        }
        result.sort_unstable();
        result.dedup();
        result
    }

    fn intersecting(&self, bounds: &Aabb) -> Vec<usize> {
        let mut result = self.query(bounds);
        result.retain(|&index| self.object_bounds[index].intersects(bounds));
        result
    }
}

#[derive(Clone, Copy)]
struct Sample<T> {
    values: T,
    meta: SampleMeta,
}
type CellSample = Sample<Material>;

#[derive(Clone, Copy)]
enum Property {
    Epsilon,
    Mu,
    Conductivity,
}

impl Property {
    fn tensor(self, material: &Material) -> SymmetricTensor {
        match self {
            Self::Epsilon => material.epsilon_r,
            Self::Mu => material.mu_r,
            Self::Conductivity => material.conductivity,
        }
    }
}

#[derive(Clone, Copy)]
struct SampleMeta {
    error: f32,
    path: SamplePath,
    candidate_tests: u64,
    smoothed: bool,
    fallback: Option<FallbackReason>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FallbackReason {
    MultipleOrientations,
    MultipleObjects,
    UnresolvedGeometry,
    MissingSurfaceEvidence,
}

#[derive(Clone, Copy, Debug)]
enum InterfaceClass {
    None,
    Laminar([f64; 3]),
    Ambiguous(FallbackReason),
}

#[derive(Clone, Copy)]
enum SamplePath {
    Background,
    Uniform,
    Exact,
    Adaptive,
}

pub fn rasterize(scene: &Scene, grid: &Grid, options: &IntegrationOptions) -> Result<RasterResult> {
    let start = Instant::now();
    scene.validate()?;
    grid.validate()?;
    let validation_seconds = start.elapsed().as_secs_f64();
    rasterize_impl(scene, grid, options, start, validation_seconds)
}

/// Rasterize a scene whose caller has already run [`Scene::validate`].
///
/// This entry point is intended for compiled language bindings that retain a
/// validated scene between grid sweeps.
pub fn rasterize_prevalidated(
    scene: &Scene,
    grid: &Grid,
    options: &IntegrationOptions,
) -> Result<RasterResult> {
    let start = Instant::now();
    grid.validate()?;
    rasterize_impl(scene, grid, options, start, 0.0)
}

fn rasterize_impl(
    scene: &Scene,
    grid: &Grid,
    options: &IntegrationOptions,
    start: Instant,
    validation_seconds: f64,
) -> Result<RasterResult> {
    if options.output_components != OutputComponents::All && grid.shape()[2] != 1 {
        return Err(crate::RasterError::InvalidGrid(
            "two-dimensional output requires exactly one z cell".into(),
        ));
    }
    let index_start = Instant::now();
    let original_scene = scene;
    let index = ObjectIndex::for_scene(scene, grid, !options.staircase_materials.is_empty());
    let domain = index.domain(scene, grid, options);
    let scene = domain.scene;
    let indexing_seconds = index_start.elapsed().as_secs_f64();
    let integration_start = Instant::now();
    let mut diagnostics = DiagnosticSummary::default();
    use Property::{Conductivity, Epsilon, Mu};
    let tensors = scene
        .materials
        .iter()
        .flat_map(|material| [material.epsilon_r, material.mu_r, material.conductivity]);
    let scalar_volume = options.smoothing == SmoothingMode::Volume
        && tensors
            .clone()
            .all(|tensor| tensor == SymmetricTensor::isotropic(tensor.0[0]));
    if options.smoothing == SmoothingMode::FarjadpourDiagonal
        && tensors
            .into_iter()
            .any(|tensor| tensor.0[3..].iter().any(|&value| value != 0.0))
    {
        return Err(crate::RasterError::InvalidMaterial(
            "farjadpour_diagonal cannot preserve intrinsic off-diagonal material coefficients; \
             use farjadpour_full or volume smoothing"
                .into(),
        ));
    }
    let constant_unit_mu = !scene.materials.is_empty()
        && scene
            .materials
            .iter()
            .all(|material| material.mu_r == SymmetricTensor::isotropic(1.0));
    let [[ex, sx], [ey, sy], [ez, sz]] = SupportSpec::ELECTRIC.map(|support| {
        domain.tensors(
            support,
            &mut diagnostics,
            scalar_volume,
            [Epsilon, Conductivity],
        )
    });
    let mu = SupportSpec::MAGNETIC.map(|support| {
        if constant_unit_mu && options.includes(support) {
            return constant_unit_tensor(support, grid, options.broadcast_uniform);
        }
        let [field] = domain.tensors(support, &mut diagnostics, scalar_volume, [Mu]);
        field
    });
    let [node_epsilon] = domain.tensors(SupportSpec::NODE, &mut diagnostics, false, [Epsilon]);
    let [cell_epsilon, cell_mu, cell_conductivity] = domain.tensors(
        SupportSpec::CELL,
        &mut diagnostics,
        scalar_volume,
        [Epsilon, Mu, Conductivity],
    );
    diagnostics.validation_seconds = validation_seconds;
    diagnostics.indexing_seconds = indexing_seconds;
    diagnostics.integration_seconds = integration_start.elapsed().as_secs_f64();
    let hash_start = Instant::now();
    let scene_hash = original_scene.stable_hash()?;
    diagnostics.hashing_seconds = hash_start.elapsed().as_secs_f64();
    diagnostics.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(RasterResult {
        epsilon: [ex, ey, ez],
        node_epsilon,
        mu,
        conductivity: [sx, sy, sz],
        cell_epsilon,
        cell_mu,
        cell_conductivity,
        diagnostics,
        scene_hash,
    })
}

fn record_diagnostics<T>(diagnostics: &mut DiagnosticSummary, samples: &[Sample<T>], sites: usize) {
    diagnostics.samples += sites;
    // A certified background batch stores only its first representative.
    diagnostics.background_samples += sites - samples.len();
    for sample in samples {
        let meta = sample.meta;
        diagnostics.candidate_object_tests += meta.candidate_tests;
        match meta.path {
            SamplePath::Background => diagnostics.background_samples += 1,
            SamplePath::Uniform => diagnostics.uniform_samples += 1,
            SamplePath::Exact => diagnostics.exact_samples += 1,
            SamplePath::Adaptive => diagnostics.adaptive_samples += 1,
        }
        let estimated_error = f64::from(meta.error);
        diagnostics.unresolved_samples += usize::from(estimated_error > 0.0);
        diagnostics.estimated_fraction_error_sum += estimated_error;
        diagnostics.maximum_estimated_fraction_error = diagnostics
            .maximum_estimated_fraction_error
            .max(estimated_error);
        diagnostics.smoothed_samples += usize::from(meta.smoothed);
        if let Some(reason) = meta.fallback {
            diagnostics.ambiguous_interface_samples += 1;
            match reason {
                FallbackReason::MultipleOrientations => {
                    diagnostics.fallback_multiple_orientations += 1;
                }
                FallbackReason::MultipleObjects => {
                    diagnostics.fallback_multiple_objects += 1;
                }
                FallbackReason::UnresolvedGeometry => {
                    diagnostics.fallback_unresolved_geometry += 1;
                }
                FallbackReason::MissingSurfaceEvidence => {
                    diagnostics.fallback_missing_surface_evidence += 1;
                }
            }
        }
    }
}

impl TensorArray {
    fn dense([nx, ny, nz]: [usize; 3], count: usize, values: Vec<f32>) -> Self {
        Self {
            shape: [count, nz, ny, nx],
            values,
            plane_ids: Vec::new(),
        }
    }
}

fn omitted_tensor(component: SupportSpec, grid: &Grid) -> TensorArray {
    TensorArray::dense(component.logical_shape(grid), 0, Vec::new())
}

fn constant_unit_tensor(component: SupportSpec, grid: &Grid, broadcast: bool) -> TensorArray {
    let shape = component.logical_shape(grid);
    let count = if broadcast { 1 } else { shape.iter().product() };
    TensorArray::dense(shape, 1, vec![1.0; count])
}

fn compact_component_count<T>(
    samples: &[Sample<T>],
    property: impl Fn(&Sample<T>) -> SymmetricTensor,
    maximum_components: usize,
) -> usize {
    let mut components = 1;
    for sample in samples {
        let tensor = property(sample).0;
        let scale = tensor
            .iter()
            .fold(1.0_f64, |current, value| current.max(value.abs()));
        let tolerance = 256.0 * f64::EPSILON * scale;
        if maximum_components == 6 && tensor[3..].iter().any(|value| value.abs() > tolerance) {
            components = 6;
            break;
        }
        if (tensor[0] - tensor[1]).abs() > tolerance || (tensor[0] - tensor[2]).abs() > tolerance {
            components = 3;
        }
    }
    components
}

#[cfg(test)]
fn tensor_from_samples(
    shape: [usize; 3],
    samples: &[CellSample],
    property: impl Fn(&CellSample) -> SymmetricTensor,
    maximum_components: usize,
) -> TensorArray {
    let components = compact_component_count(samples, &property, maximum_components);
    let mut values = Vec::with_capacity(components * samples.len());
    for component in 0..components {
        values.extend(
            samples
                .iter()
                .map(|sample| property(sample).0[component] as f32),
        );
    }
    TensorArray {
        plane_ids: Vec::new(),
        shape: [components, shape[0], shape[1], shape[2]],
        values,
    }
}

/// Sparse laminar mixtures on electric supports, using the same geometry
/// integration and ambiguity classification as the static Farjadpour path.
pub struct InterfaceSamples {
    pub component: &'static str,
    pub indices: Vec<usize>,
    pub fractions: Vec<f64>,
    pub normal_squared: Vec<f64>,
}

pub fn interface_samples(
    scene: &Scene,
    grid: &Grid,
    options: &IntegrationOptions,
) -> Vec<InterfaceSamples> {
    // Geometry ownership must distinguish media with identical static epsilon
    // but different dispersion, including locally resolved extrusion sets.
    let index = ObjectIndex::for_scene(scene, grid, true);
    let domain = index.domain(scene, grid, options);
    let mut output = Vec::new();
    for (axis, component) in SupportSpec::ELECTRIC.into_iter().enumerate() {
        if !options.includes(component) {
            continue;
        }
        let (_, samples) = raster_support(domain, component, |volume, candidates, point| {
            let mixture = integrate_support_mixture(domain, volume, candidates, point);
            let InterfaceClass::Laminar(normal) = mixture.interface else {
                return None;
            };
            let weight = normal[axis] * normal[axis] / dot3(normal, normal);
            (weight > 1e-12).then_some((mixture.fractions?, weight))
        });
        let mut result = InterfaceSamples {
            component: ["Ex", "Ey", "Ez"][axis],
            indices: Vec::new(),
            fractions: Vec::new(),
            normal_squared: Vec::new(),
        };
        for (flat, sample) in samples.into_iter().enumerate() {
            if let Some((fractions, weight)) = sample {
                result.indices.push(flat);
                result.fractions.extend(fractions);
                result.normal_squared.push(weight);
            }
        }
        output.push(result);
    }
    output
}

impl RasterDomain<'_> {
    /// Each support is sampled once, regardless of the number of requested properties.
    fn tensors<const N: usize>(
        self,
        component: SupportSpec,
        diagnostics: &mut DiagnosticSummary,
        scalar_volume: bool,
        properties: [Property; N],
    ) -> [TensorArray; N] {
        if !self.options.includes(component) {
            return from_fn(|_| omitted_tensor(component, self.grid));
        }
        let options = self.options;
        let diagonal = options.smoothing == SmoothingMode::FarjadpourDiagonal;
        let axis = if scalar_volume {
            Some(0)
        } else if diagonal && options.project_yee_diagonal {
            SupportSpec::ELECTRIC
                .into_iter()
                .zip(SupportSpec::MAGNETIC)
                .position(|(electric, magnetic)| component == electric || component == magnetic)
        } else {
            None
        };
        let sample = |volume: &Aabb, candidates: &[usize], point| {
            let Sample { values, meta } = integrate_material(self, volume, candidates, point);
            let values = properties.map(|kind| kind.tensor(&values));
            Sample { values, meta }
        };
        let render = |diagnostics: &mut DiagnosticSummary, layer| {
            // Both volume averages and projected Yee samples use the selected diagonal.
            if let Some(axis) = axis {
                let project = |volume: &Aabb, candidates: &[usize], point| {
                    let Sample { values, meta } = sample(volume, candidates, point);
                    let values = values.map(|tensor| tensor.diagonal(axis) as f32);
                    Sample { values, meta }
                };
                return self.collect(diagnostics, component, layer, 1, project, |value| {
                    SymmetricTensor::isotropic(value.into())
                });
            }
            let width = if diagonal { 3 } else { 6 };
            self.collect(
                diagnostics,
                component,
                layer,
                width,
                sample,
                std::convert::identity,
            )
        };
        let [nx, ny, nz] = component.logical_shape(self.grid);
        let schedule = (options.compact_planes
            && options.project_yee_diagonal
            && options.smoothing == SmoothingMode::FarjadpourDiagonal
            && nz >= 8)
            .then(|| planes::schedule(self.scene, self.grid, component, options))
            .flatten();
        if let Some((layers, ids, counts)) = schedule {
            let mut banks = properties.map(|_| planes::Bank::default());
            let mut summary = DiagnosticSummary::default();
            for (representative, times) in layers.into_iter().zip(counts) {
                let mut layer_diagnostics = DiagnosticSummary::default();
                // A globally promoted tensor can expose bits locally below the
                // isotropy tolerance. Evaluate the original pass in that case.
                let Some(tensors) = render(&mut layer_diagnostics, Some(representative)) else {
                    return render(diagnostics, None).unwrap();
                };
                planes::accumulate(&mut summary, &layer_diagnostics, times);
                for (bank, tensor) in banks.iter_mut().zip(tensors) {
                    bank.add(tensor);
                }
            }
            planes::accumulate(diagnostics, &summary, 1);
            return banks.map(|bank| bank.finish([nz, ny, nx], &ids));
        }
        render(diagnostics, None).unwrap()
    }

    // Promotion replays deferred exceptions only if a later batch needs more planes.
    // The sample type stays compact for scalar volumes and projected Yee sites.
    fn collect<T: Send + Copy, const N: usize>(
        self,
        diagnostics: &mut DiagnosticSummary,
        component: SupportSpec,
        layer: Option<usize>,
        width: usize,
        sample: impl Fn(&Aabb, &[usize], Vec3) -> Sample<[T; N]> + Sync,
        tensor: impl Fn(T) -> SymmetricTensor,
    ) -> Option<[TensorArray; N]> {
        let mut logical = component.logical_shape(self.grid);
        let plane_size = logical[0] * logical[1];
        let offset = layer.unwrap_or(0) * plane_size;
        if layer.is_some() {
            logical[2] = 1;
        }
        let length: usize = logical.iter().product();
        let initial = if self.options.broadcast_uniform {
            0
        } else {
            length
        };
        let mut fields: [_; N] = from_fn(|_| vec![0.0; initial]);
        let mut deferred: [_; N] = from_fn(|_| vec![Vec::<(usize, f32)>::new(); width]);
        for begin in (0..length).step_by(65536) {
            let end = (begin + 65536).min(length);
            let samples =
                raster_support_range(self, component, &sample, begin + offset, end + offset);
            let repeated = end - begin - samples.len();
            record_diagnostics(diagnostics, &samples, end - begin);
            for (field, (values, missing)) in fields.iter_mut().zip(&mut deferred).enumerate() {
                let property = |sample: &Sample<[T; N]>| tensor(sample.values[field]);
                // Defer allocating a volume while this property remains spatially constant.
                // Compare discarded components too: a later heterogeneous batch may promote
                // this compact tensor to three or six planes, including signed zero bits.
                if values.len() < length {
                    if values.is_empty() {
                        values.push(property(&samples[0]).0[0] as f32);
                    }
                    let first = values[0];
                    if samples.iter().map(property).all(|packed| {
                        let raw = packed.0;
                        let uniform = SymmetricTensor::isotropic(raw[0]);
                        (raw[0] as f32).to_bits() == first.to_bits()
                            && raw[1..width]
                                .iter()
                                .zip(&uniform.0[1..width])
                                .all(|(actual, default)| actual.to_bits() == default.to_bits())
                    }) {
                        continue;
                    }
                    values.resize(length, first);
                }
                let previous = values.len() / length;
                let mut components = previous;
                if previous < width {
                    components = previous.max(compact_component_count(&samples, property, width));
                    values.resize(components * length, 0.0);
                }
                for (axis, exceptions) in missing.iter_mut().enumerate() {
                    let base = axis * length;
                    if (previous..components).contains(&axis) {
                        if axis < 3 {
                            values.copy_within(..begin, base);
                        }
                        for (index, value) in exceptions.drain(..) {
                            values[base + index] = value;
                        }
                    }
                    // Keep actual rounded values for already-promoted components, even
                    // when this batch alone would pass the compact/isotropic tolerance.
                    // Preserve exceptional discarded bits for a possible later promotion.
                    // Usually these lists are empty, including signed-zero-free isotropy.
                    for (offset, packed) in samples.iter().map(property).enumerate() {
                        let index = begin + offset;
                        let value = packed.0[axis] as f32;
                        if axis < components {
                            values[base + index..=base + index + repeated].fill(value);
                        } else {
                            let default = if axis < 3 { packed.0[0] as f32 } else { 0.0 };
                            if value.to_bits() != default.to_bits() {
                                exceptions
                                    .extend((index..=index + repeated).map(|site| (site, value)));
                            }
                        }
                    }
                }
            }
        }
        let lost_bits =
            layer.is_some() && deferred.iter().flatten().any(|entries| !entries.is_empty());
        (!lost_bits).then(|| {
            fields.map(|values| TensorArray::dense(logical, (values.len() / length).max(1), values))
        })
    }
}

fn raster_support<T: Send + Clone>(
    domain: RasterDomain<'_>,
    component: SupportSpec,
    integrate: impl Fn(&Aabb, &[usize], [f64; 3]) -> T + Sync,
) -> ([usize; 3], Vec<T>) {
    let [nx, ny, nz] = component.logical_shape(domain.grid);
    let length = nx * ny * nz;
    let mut samples = raster_support_range(domain, component, integrate, 0, length);
    if samples.len() < length {
        samples.resize(length, samples[0].clone());
    }
    ([nz, ny, nx], samples)
}

fn raster_support_range<T: Send + Clone>(
    domain: RasterDomain<'_>,
    support: SupportSpec,
    integrate: impl Fn(&Aabb, &[usize], Vec3) -> T + Sync,
    begin: usize,
    end: usize,
) -> Vec<T> {
    let RasterDomain {
        index,
        grid,
        options,
        ..
    } = domain;
    let shape = support.logical_shape(grid);
    let periodic = options.periodic_axes;
    let volume = |site| support.periodic_volume(grid, site, periodic);
    let point = |site| support.periodic_point(grid, site, periodic);
    // When a flat interval crosses a row or a plane, the enclosing box
    // spans the entire faster axis.
    let extent = |mut low: [usize; 3], mut high: [usize; 3]| {
        for axis in 0..2 {
            if low[axis + 1..] != high[axis + 1..] {
                low[axis] = 0;
                high[axis] = shape[axis] - 1;
            }
        }
        Aabb {
            min: volume(low).min,
            max: volume(high).max,
        }
    };
    let wrapped = periodic.contains(&true);
    let first = xyz(begin, shape);
    if !wrapped
        && index
            .intersecting(&extent(first, xyz(end - 1, shape)))
            .is_empty()
    {
        return vec![integrate(&volume(first), &[], point(first))];
    }
    // A wrapped high-face dual volume is expressed across the opposite seam.
    // Single-sample spans keep the search valid there as well.
    let span = if wrapped { 1 } else { 64 };
    (begin..end)
        .into_par_iter()
        .with_min_len(64)
        .map_init(
            || (usize::MAX, Vec::new(), Vec::new(), false, [None::<T>, None]),
            |(previous, possible, candidates, uniform, cache), flat| {
                let site @ [column, row, layer] = xyz(flat, shape);
                let offset = column % span;
                if *previous != flat - offset {
                    *previous = flat - offset;
                    let start = column - offset;
                    let last = (start + span).min(shape[0]) - 1;
                    let region = extent([start, row, layer], [last, row, layer]);
                    *possible = index.intersecting(&region);
                    // Every Yee support sees identical ownership and diagnostics when the
                    // entire span misses every surface and retains the same candidates.
                    *uniform = !wrapped
                        && (possible.is_empty()
                            || index.resolved.as_ref().is_some_and(|resolved| {
                                possible.iter().all(|&id| {
                                    index.object_bounds[id].encloses(&region)
                                        && !resolved.scene.objects[id]
                                            .geometry
                                            .surface_may_intersect(&region)
                                })
                            }));
                    // Keep the background across spans. Occupied spans can have a
                    // different material even when each one is homogeneous.
                    cache[1] = None;
                }
                let cached = &mut cache[usize::from(!possible.is_empty())];
                if let Some(value) = cached.as_ref() {
                    return value.clone();
                }
                let bounds = volume(site);
                candidates.clear();
                candidates.extend(
                    possible
                        .iter()
                        .copied()
                        .filter(|&id| index.object_bounds[id].intersects(&bounds)),
                );
                let sample = integrate(&bounds, candidates, point(site));
                if *uniform {
                    *cached = Some(sample.clone());
                }
                sample
            },
        )
        .collect()
}

fn integrate_material(
    domain: RasterDomain<'_>,
    volume: &Aabb,
    candidates: &[usize],
    point: [f64; 3],
) -> CellSample {
    let scene = domain.scene;
    let mixture = integrate_support_mixture(domain, volume, candidates, point);
    let (material, smoothed, fallback) = if let Some(owner) = mixture.uniform_owner {
        (scene.materials[owner], false, None)
    } else {
        effective_material(
            scene,
            mixture.fractions.as_ref().unwrap(),
            domain.options.smoothing,
            mixture.interface,
        )
    };
    CellSample {
        values: material,
        meta: SampleMeta {
            error: mixture.error as f32,
            path: mixture.path,
            candidate_tests: mixture.candidate_tests,
            smoothed,
            fallback,
        },
    }
}

/// Geometry-only integration result consumed by every constitutive rule.
struct Mixture {
    fractions: Option<Vec<f64>>,
    interface: InterfaceClass,
    error: f64,
    path: SamplePath,
    candidate_tests: u64,
    uniform_owner: Option<usize>,
}

fn uniform_mixture(owner: usize, path: SamplePath, candidate_tests: u64) -> Mixture {
    Mixture {
        fractions: None,
        interface: InterfaceClass::None,
        error: 0.0,
        path,
        candidate_tests,
        uniform_owner: Some(owner),
    }
}

/// Assemble material fractions before applying a nonlinear interface law.
/// Averaging already-smoothed half supports is not harmonic averaging of the
/// complete periodic support. Static and dispersive paths share this assembly.
fn integrate_support_mixture(
    domain: RasterDomain<'_>,
    volume: &Aabb,
    candidates: &[usize],
    point: [f64; 3],
) -> Mixture {
    let RasterDomain {
        scene,
        index,
        grid,
        options,
    } = domain;
    let edges = grid.axes();
    let integrate = |piece: &Aabb, objects: &[usize]| {
        integrate_mixture(
            scene,
            piece,
            objects,
            options,
            index.resolved.as_ref(),
            Some(&index.local_resolutions),
        )
    };
    let seams = (0..3)
        .rev()
        .filter(|&axis| options.periodic_axes[axis] && volume.min[axis] < edges[axis][0]);
    let pieces = 1usize << seams.clone().count();
    if pieces == 1 {
        return staircase_mixture(
            scene,
            candidates,
            point,
            options,
            integrate(volume, candidates),
        );
    }
    let mut fractions = vec![0.0; scene.materials.len()];
    let mut error = 0.0;
    let mut candidate_tests = 0;
    let mut normal = None;
    let mut ambiguous = None;
    let mut path = SamplePath::Exact;
    for mask in 0..pieces {
        let mut piece = *volume;
        let mut shift = [0.0; 3];
        for (bit, axis) in seams.clone().enumerate() {
            let axis_edges = edges[axis];
            if mask & (1 << bit) == 0 {
                let upper = *axis_edges.last().unwrap();
                shift[axis] = upper - axis_edges[0];
                piece.min[axis] += shift[axis];
                piece.max[axis] = upper;
            } else {
                piece.min[axis] = axis_edges[0];
            }
        }
        let candidates = index.intersecting(&piece);
        let mixture = integrate(&piece, &candidates);
        let weight = piece.volume() / volume.volume();
        if let Some(owner) = mixture.uniform_owner {
            fractions[owner] += weight;
        } else if let Some(f) = mixture.fractions {
            for (target, value) in fractions.iter_mut().zip(f) {
                *target += weight * value;
            }
        }
        error += weight * mixture.error;
        candidate_tests += mixture.candidate_tests;
        if matches!(mixture.path, SamplePath::Adaptive) {
            path = SamplePath::Adaptive;
        }
        // Curvature gates and representative normals must use the complete
        // support, not a narrower half whose artificial cut looks flatter.
        let assessment = if candidates.len() == 1
            && matches!(
                scene.objects[candidates[0]].geometry,
                crate::Geometry::Sphere { .. } | crate::Geometry::Cylinder { .. }
            )
            && matches!(mixture.interface, InterfaceClass::Laminar(_))
        {
            let whole = Aabb {
                min: from_fn(|axis| volume.min[axis] + shift[axis]),
                max: from_fn(|axis| volume.max[axis] + shift[axis]),
            };
            classify_interface(scene, &whole, &candidates, options, mixture.error, None)
        } else {
            mixture.interface
        };
        match assessment {
            InterfaceClass::Laminar(direction) => {
                let direction = normalize(direction);
                let first = *normal.get_or_insert(direction);
                if dot3(first, direction).abs() < options.minimum_normal_alignment {
                    ambiguous = Some(FallbackReason::MultipleOrientations);
                }
            }
            InterfaceClass::Ambiguous(reason) => ambiguous = Some(reason),
            InterfaceClass::None => {}
        }
    }
    let total: f64 = fractions.iter().sum();
    for fraction in &mut fractions {
        *fraction /= total;
    }
    let interface = match (options.smoothing, ambiguous, normal) {
        (SmoothingMode::Volume, ..) => InterfaceClass::None,
        (_, None, Some(direction)) => InterfaceClass::Laminar(direction),
        _ => InterfaceClass::Ambiguous(ambiguous.unwrap_or(FallbackReason::MissingSurfaceEvidence)),
    };
    let mixture = Mixture {
        fractions: Some(fractions),
        interface,
        error,
        path,
        candidate_tests,
        uniform_owner: None,
    };
    if options.staircase_materials.is_empty() {
        return mixture;
    }
    // The seam point is canonicalized to the low face in every duplicate.
    // Query a finite interior neighborhood so boxes ending at the high face
    // cannot donate their exterior ownership to this point.
    let local = Aabb {
        min: point,
        max: from_fn(|axis| point[axis] + (edges[axis][1] - edges[axis][0]) * 1e-6),
    };
    staircase_mixture(scene, &index.query(&local), point, options, mixture)
}

/// A mixed support touching a designated metal uses one whole material at its
/// Yee location, for every coefficient and every constituent indicator raster.
fn staircase_mixture(
    scene: &Scene,
    candidates: &[usize],
    point: [f64; 3],
    options: &IntegrationOptions,
    mixture: Mixture,
) -> Mixture {
    if options.staircase_materials.is_empty() {
        return mixture;
    }
    // Always check the actual point, even when adaptive volume integration
    // misses a very small metal feature containing that Yee sample.
    let owner = scene.owner_among(candidates.iter().copied(), point);
    let touches_metal = options.staircase_materials.iter().any(|&id| {
        owner == id
            || mixture.uniform_owner == Some(id)
            || mixture.fractions.as_ref().is_some_and(|f| f[id] > 1e-12)
    });
    if touches_metal {
        uniform_mixture(
            owner,
            mixture.path,
            mixture.candidate_tests + candidates.len() as u64,
        )
    } else {
        mixture
    }
}

fn integrate_mixture(
    scene: &Scene,
    volume: &Aabb,
    candidates: &[usize],
    options: &IntegrationOptions,
    resolved: Option<&ResolvedExtrusions>,
    local_resolutions: Option<&LocalResolutions>,
) -> Mixture {
    let local = (resolved.is_none() && candidates.len() > 1).then(|| match local_resolutions {
        Some(cache) => cache.get_or_build(scene, candidates),
        None => LocalResolutions {
            preserve: !options.staircase_materials.is_empty(),
            ..LocalResolutions::default()
        }
        .get_or_build(scene, candidates),
    });
    let candidates = local.as_ref().map_or(candidates, |set| &set.indices);
    let resolved = resolved.or_else(|| local.as_ref()?.resolved.as_ref());
    let scene = resolved.map_or(scene, |ownership| &ownership.scene);
    if candidates.is_empty() {
        return uniform_mixture(scene.background_material, SamplePath::Background, 0);
    }
    let candidate_tests = candidates.len() as u64;
    let surfaces = candidates
        .iter()
        .any(|index| scene.objects[*index].geometry.surface_may_intersect(volume));
    if !surfaces {
        let owner = scene.owner_among(candidates.iter().copied(), volume.center());
        return uniform_mixture(owner, SamplePath::Uniform, candidate_tests);
    }
    let total = volume.volume();
    let direct = || {
        if resolved.is_none() && candidates.len() != 1 {
            return None;
        }
        let mut fractions = vec![0.0; scene.materials.len()];
        for &index in candidates {
            let object = &scene.objects[index];
            let overlap = object.geometry.exact_overlap_volume(volume)?;
            fractions[object.material_id] += (overlap / total).clamp(0.0, 1.0);
        }
        let occupied: f64 = fractions.iter().sum();
        // Boolean clipping has floating-point roundoff; keep a normalized
        // partition even at supports filled by several adjacent prisms.
        if occupied > 1.0 {
            for fraction in &mut fractions {
                *fraction /= occupied;
            }
        } else {
            fractions[scene.background_material] += 1.0 - occupied;
        }
        Some((fractions, 0))
    };
    let exact = direct().or_else(|| crate::laminar::integrate(scene, volume, candidates));
    let (fractions, path, error, candidate_tests) = if let Some((fractions, tests)) = exact {
        (fractions, SamplePath::Exact, 0.0, candidate_tests + tests)
    } else {
        let mut integral = AdaptiveIntegral {
            scene,
            options,
            total,
            volumes: vec![0.0; scene.materials.len()],
            error: 0.0,
            candidate_tests,
        };
        integral.integrate(volume, candidates, 0);
        for amount in &mut integral.volumes {
            *amount /= total;
        }
        (
            integral.volumes,
            SamplePath::Adaptive,
            (integral.error / total).min(1.0),
            integral.candidate_tests,
        )
    };
    Mixture {
        fractions: Some(fractions),
        interface: classify_interface(scene, volume, candidates, options, error, resolved),
        error,
        path,
        candidate_tests,
        uniform_owner: None,
    }
}

fn classify_interface(
    scene: &Scene,
    volume: &Aabb,
    candidates: &[usize],
    options: &IntegrationOptions,
    unresolved_fraction: f64,
    resolved: Option<&ResolvedExtrusions>,
) -> InterfaceClass {
    if options.smoothing == SmoothingMode::Volume {
        return InterfaceClass::None;
    }
    if let Some(extrusions) = resolved {
        return interface_class(extrusions.interface(
            volume,
            candidates,
            options.minimum_normal_alignment,
        ));
    }
    // The coarse/fine fraction disagreement is an a-posteriori estimate, not a
    // strict mathematical bound. Only reject smoothing when it says most of
    // the support remains unresolved.
    // The estimator is assembled from recursively scaled volumes.  Values at
    // exactly one half can land one ulp above or below the threshold when the
    // same geometry is expressed in another length unit.  Treat that boundary
    // consistently; only a materially larger unresolved share disables the
    // interface model.
    if unresolved_fraction > 0.5 + 256.0 * f64::EPSILON {
        return InterfaceClass::Ambiguous(FallbackReason::UnresolvedGeometry);
    }
    // Only the evidence query is inset: integration bounds and partition
    // planes remain exact. Include coordinate magnitude so the inset remains
    // representable after translation, and use each axis independently.
    let mut evidence_volume = *volume;
    for axis in 0..3 {
        let width = volume.max[axis] - volume.min[axis];
        let inset = 8.0
            * f64::EPSILON
            * width
                .max(volume.min[axis].abs())
                .max(volume.max[axis].abs());
        let lower = volume.min[axis] + inset;
        let upper = volume.max[axis] - inset;
        // Do not collapse a support whose width is itself only a few ULPs.
        if lower < upper {
            evidence_volume.min[axis] = lower;
            evidence_volume.max[axis] = upper;
        }
    }
    if candidates.len() != 1 {
        return match crate::laminar::classify(scene, &evidence_volume, candidates, None) {
            Some(InterfaceAssessment::Laminar(normal)) => InterfaceClass::Laminar(normal),
            Some(_) => InterfaceClass::Ambiguous(FallbackReason::MultipleOrientations),
            None => InterfaceClass::Ambiguous(FallbackReason::MultipleObjects),
        };
    }
    interface_class(
        scene.objects[candidates[0]]
            .geometry
            .interface_evidence(&evidence_volume, options.minimum_normal_alignment)
            .assess(),
    )
}

fn interface_class(assessment: InterfaceAssessment) -> InterfaceClass {
    match assessment {
        InterfaceAssessment::Laminar(normal) => InterfaceClass::Laminar(normal),
        InterfaceAssessment::MultipleOrientations => {
            InterfaceClass::Ambiguous(FallbackReason::MultipleOrientations)
        }
        InterfaceAssessment::Missing => {
            InterfaceClass::Ambiguous(FallbackReason::MissingSurfaceEvidence)
        }
    }
}

struct AdaptiveIntegral<'a> {
    scene: &'a Scene,
    options: &'a IntegrationOptions,
    total: f64,
    volumes: Vec<f64>,
    error: f64,
    candidate_tests: u64,
}

impl AdaptiveIntegral<'_> {
    fn integrate(&mut self, volume: &Aabb, candidates: &[usize], depth: u8) {
        let scene = self.scene;
        let intersecting: Vec<_> = candidates
            .iter()
            .copied()
            .filter(|&i| scene.objects[i].geometry.bounds().intersects(volume))
            .collect();
        let size = volume.volume();
        let mut owner = |point| {
            self.candidate_tests += intersecting.len() as u64;
            scene.owner_among(intersecting.iter().copied(), point)
        };
        let center = owner(volume.center());
        if !intersecting
            .iter()
            .any(|&i| scene.objects[i].geometry.surface_may_intersect(volume))
        {
            self.volumes[center] += size;
            return;
        }

        let mut fine = vec![0.0; self.volumes.len()];
        for child in 0..8 {
            fine[owner(volume.child(child).center())] += size / 8.0;
        }
        let limit = depth >= self.options.max_depth;
        let uniform = |histogram: &[f64]| {
            histogram
                .iter()
                .filter(|&&v| v > 32.0 * f64::EPSILON * size)
                .nth(1)
                .is_none()
        };
        let mut error = center_error(&fine, center, size);
        // A single owner despite a crossing surface can indicate aliasing.
        // Force refinement on agreement, and resample only at the depth limit.
        if uniform(&fine) {
            if limit {
                fine.fill(0.0);
                let count = if depth == 0 { 9 } else { 27 };
                // The fast preset uses a Latin pattern covering all three strata
                // along each axis, while deeper presets use the full 3x3x3 grid.
                for i in 0..count {
                    let x = i % 3;
                    let y = i / 3 % 3;
                    let z = if count == 9 { (x + y) % 3 } else { i / 9 };
                    let point = from_fn(|a| {
                        let width = volume.max[a] - volume.min[a];
                        volume.min[a] + ([x, y, z][a] as f64 + 0.5) * width / 3.0
                    });
                    fine[owner(point)] += size / count as f64;
                }
                error = if uniform(&fine) {
                    size
                } else {
                    center_error(&fine, center, size)
                };
            } else if error <= 256.0 * f64::EPSILON * size {
                error = size;
            }
        }
        if limit
            || (depth >= self.options.minimum_depth
                && error / self.total <= self.options.fraction_error_tolerance)
        {
            for (target, amount) in self.volumes.iter_mut().zip(fine) {
                *target += amount;
            }
            self.error += error;
            return;
        }
        for child in 0..8 {
            self.integrate(&volume.child(child), &intersecting, depth + 1);
        }
    }
}

// A checkerboard subset aliases axis-invariant geometry. Compare with the
// independent center estimate, a histogram with one nonzero entry.
fn center_error(fine: &[f64], center: usize, size: f64) -> f64 {
    0.5 * fine
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let coarse = if i == center { size } else { 0.0 };
            (coarse - v).abs()
        })
        .sum::<f64>()
}

fn effective_material(
    scene: &Scene,
    fractions: &[f64],
    smoothing: SmoothingMode,
    interface: InterfaceClass,
) -> (Material, bool, Option<FallbackReason>) {
    let mixed = smoothing != SmoothingMode::Volume
        && fractions
            .iter()
            .filter(|&&fraction| fraction > 32.0 * f64::EPSILON)
            .nth(1)
            .is_some();
    let (normal, fallback) = match (mixed, interface) {
        (false, _) => (None, None),
        (true, InterfaceClass::Laminar(normal)) => (Some(normal), None),
        (true, InterfaceClass::Ambiguous(reason)) => (None, Some(reason)),
        (true, InterfaceClass::None) => (None, Some(FallbackReason::MissingSurfaceEvidence)),
    };
    let average = |property: Property| {
        if let Some(direction) = normal.filter(|_| !matches!(property, Property::Conductivity)) {
            return farjadpour_average(scene, fractions, direction, |material| {
                property.tensor(material)
            });
        }
        let mut result = SymmetricTensor([0.0; 6]);
        for (material, &fraction) in scene.materials.iter().zip(fractions) {
            result.scaled_add(property.tensor(material), fraction);
        }
        result
    };
    let material = Material {
        epsilon_r: average(Property::Epsilon),
        mu_r: average(Property::Mu),
        conductivity: average(Property::Conductivity),
    };
    (material, normal.is_some(), fallback)
}

fn farjadpour_average(
    scene: &Scene,
    fractions: &[f64],
    normal: [f64; 3],
    property: impl Fn(&Material) -> SymmetricTensor,
) -> SymmetricTensor {
    let mut participating = scene
        .materials
        .iter()
        .zip(fractions)
        .filter(|(_, fraction)| **fraction > 32.0 * f64::EPSILON)
        .map(|(material, _)| property(material));
    if let Some(first) = participating.next()
        && participating.all(|value| value == first)
    {
        return first;
    }
    let basis = interface_basis(normal);
    let mut averaged_tau = [[0.0; 3]; 3];
    for (material, fraction) in scene.materials.iter().zip(fractions) {
        if *fraction == 0.0 {
            continue;
        }
        let local = rotate(property(material).matrix(), basis);
        let tau = tau_transform(local);
        for row in 0..3 {
            for col in 0..3 {
                averaged_tau[row][col] += fraction * tau[row][col];
            }
        }
    }
    let local = inverse_tau_transform(averaged_tau);
    SymmetricTensor::from_matrix(rotate(local, transpose(basis)))
}

type Matrix = [Vec3; 3];

fn interface_basis(normal: Vec3) -> Matrix {
    let normal = normalize(normal);
    let axis = (0..3)
        .min_by(|&left, &right| normal[left].abs().total_cmp(&normal[right].abs()))
        .unwrap();
    let mut reference = [0.0; 3];
    reference[axis] = 1.0;
    let tangent = normalize(cross(reference, normal));
    [normal, tangent, cross(normal, tangent)]
}

fn rotate(value: Matrix, basis: Matrix) -> Matrix {
    // Basis vectors are rows, so local = B * global * B^T.
    multiply(multiply(basis, value), transpose(basis))
}

fn transpose(value: Matrix) -> Matrix {
    from_fn(|row| from_fn(|col| value[col][row]))
}

fn multiply(lhs: Matrix, rhs: Matrix) -> Matrix {
    from_fn(|row| from_fn(|col| (0..3).map(|inner| lhs[row][inner] * rhs[inner][col]).sum()))
}

fn tau_transform(epsilon: Matrix) -> Matrix {
    let pivot = epsilon[0][0];
    let mut tau = [[0.0; 3]; 3];
    tau[0][0] = -1.0 / pivot;
    for tangent in 1..3 {
        tau[0][tangent] = epsilon[0][tangent] / pivot;
        tau[tangent][0] = epsilon[tangent][0] / pivot;
    }
    for row in 1..3 {
        for col in 1..3 {
            tau[row][col] = epsilon[row][col] - epsilon[row][0] * epsilon[0][col] / pivot;
        }
    }
    tau
}

fn inverse_tau_transform(tau: Matrix) -> Matrix {
    let mut inverse = tau_transform(tau);
    for tangent in [1, 2] {
        inverse[0][tangent] = -inverse[0][tangent];
        inverse[tangent][0] = -inverse[tangent][0];
    }
    inverse
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use crate::{Geometry, Material, Object, Polygon2, UniformGrid};

    use super::*;

    fn unit_grid(shape: [usize; 3]) -> Grid {
        UniformGrid {
            min: [0.0; 3],
            max: [1.0; 3],
            shape,
        }
        .build()
        .unwrap()
    }

    fn single_object(geometry: Geometry, material: Material) -> Scene {
        let object = Object {
            id: 1,
            material_id: 1,
            priority: 0,
            geometry,
        };
        Scene::new(vec![Material::default(), material], vec![object], 0).unwrap()
    }

    fn box_scene(bounds: Aabb, epsilon: f64) -> Scene {
        single_object(
            Geometry::Box { bounds },
            Material::new(epsilon, 1.0, 0.0).unwrap(),
        )
    }

    fn material_arrays(result: &RasterResult) -> impl Iterator<Item = &TensorArray> {
        result
            .epsilon
            .iter()
            .chain(&result.mu)
            .chain(&result.conductivity)
            .chain([
                &result.cell_epsilon,
                &result.cell_mu,
                &result.cell_conductivity,
            ])
    }

    #[test]
    fn plane_dictionary_preserves_rectilinear_material_and_mixed_geometry() {
        let mut scene = box_scene(
            Aabb::new([0.14, 0.19, 0.05], [0.93, 0.86, 0.91]).unwrap(),
            3.25,
        );
        scene.materials[1].mu_r = SymmetricTensor::isotropic(1.25);
        scene.objects.push(Object {
            id: 2,
            material_id: 1,
            priority: 2,
            geometry: Geometry::Sphere {
                center: [0.09, 0.11, 0.72],
                radius: 0.07,
            },
        });
        let grid = Grid::new(
            vec![0., 0.05, 0.1, 0.31, 0.56, 0.73, 0.87, 1.],
            vec![0., 0.1, 0.22, 0.43, 0.51, 0.77, 1.],
            (0..=64).map(|i| f64::from(i) / 64.).collect(),
        )
        .unwrap();
        let mut options = IntegrationOptions::for_quality(Quality::Balanced);
        options.project_yee_diagonal = true;
        options.smoothing = SmoothingMode::FarjadpourDiagonal;
        options.periodic_axes = [true, false, false];
        let reference = rasterize(&scene, &grid, &options).unwrap();
        options.compact_planes = true;
        let compact = rasterize(&scene, &grid, &options).unwrap();
        assert!(!compact.epsilon[0].plane_ids.is_empty());
        for (expected, got) in material_arrays(&reference).zip(material_arrays(&compact)) {
            assert_eq!(got.shape, expected.shape);
            let plane = got.shape[2] * got.shape[3];
            for (i, &value) in expected.values.iter().enumerate() {
                let j = if got.values.len() == 1 {
                    0
                } else if got.plane_ids.is_empty() {
                    i
                } else {
                    got.plane_ids[i / plane] * plane + i % plane
                };
                assert_eq!(value.to_bits(), got.values[j].to_bits());
            }
        }
        assert_eq!(compact.diagnostics.samples, reference.diagnostics.samples);
        options.periodic_axes[2] = true;
        assert!(
            rasterize(&scene, &grid, &options)
                .unwrap()
                .epsilon
                .iter()
                .all(|t| t.plane_ids.is_empty())
        );
    }

    #[test]
    fn batched_tensor_promotion_matches_full_support_bits() {
        let mut scene = box_scene(Aabb::new([0.0, 0.0, 0.85], [1.0; 3]).unwrap(), 4.0);
        // First batch passes isotropic tolerance but has nonzero low-bit cross
        // terms. A later full tensor must restore those earlier values exactly.
        scene.materials[0].epsilon_r = SymmetricTensor([1.0, 1.0, 1.0, 1e-15, -0.0, 2e-15]);
        scene.materials[1].epsilon_r = SymmetricTensor([4.0, 5.0, 6.0, 0.1, 0.2, 0.3]);
        let grid = unit_grid([73, 41, 31]);
        let index = ObjectIndex::build(&scene, &grid);
        let options = IntegrationOptions::default();
        let mut diagnostics = DiagnosticSummary::default();
        let domain = RasterDomain {
            scene: &scene,
            index: &index,
            grid: &grid,
            options: &options,
        };
        let [actual] = domain.tensors(
            SupportSpec::CELL,
            &mut diagnostics,
            false,
            [Property::Epsilon],
        );
        let (shape, samples) =
            raster_support(domain, SupportSpec::CELL, |volume, candidates, point| {
                integrate_material(domain, volume, candidates, point)
            });
        let expected = tensor_from_samples(shape, &samples, |s| s.values.epsilon_r, 6);
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(
            actual
                .values
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected
                .values
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        let mut reference_diagnostics = DiagnosticSummary::default();
        record_diagnostics(&mut reference_diagnostics, &samples, samples.len());
        assert_eq!(diagnostics, reference_diagnostics);
    }

    #[test]
    fn yee_shapes_are_component_specific() {
        let scene = box_scene(Aabb::new([0.0; 3], [1.0; 3]).unwrap(), 4.0);
        let grid = unit_grid([2, 3, 4]);
        let result = rasterize(&scene, &grid, &IntegrationOptions::default()).unwrap();
        assert_eq!(result.epsilon[0].shape, [1, 5, 4, 2]);
        assert_eq!(result.epsilon[1].shape, [1, 5, 3, 3]);
        assert_eq!(result.epsilon[2].shape, [1, 4, 4, 3]);
        assert_eq!(result.mu[0].shape, [1, 4, 3, 3]);
        assert_eq!(result.mu[1].shape, [1, 4, 4, 2]);
        assert_eq!(result.mu[2].shape, [1, 5, 3, 2]);
        assert!(result.epsilon[0].values.iter().all(|value| *value == 4.0));
        assert!(
            result
                .mu
                .iter()
                .all(|tensor| tensor.values.iter().all(|value| *value == 1.0))
        );
    }

    #[test]
    fn nonunit_mu_keeps_material_integration() {
        let scene = Scene::new(
            vec![Material::default(), Material::new(4.0, 2.0, 0.0).unwrap()],
            vec![Object {
                id: 1,
                material_id: 1,
                priority: 0,
                geometry: Geometry::Box {
                    bounds: Aabb::new([0.0; 3], [1.0; 3]).unwrap(),
                },
            }],
            0,
        )
        .unwrap();
        let grid = unit_grid([2, 3, 4]);
        let result = rasterize(&scene, &grid, &IntegrationOptions::default()).unwrap();
        assert!(
            result
                .mu
                .iter()
                .all(|tensor| tensor.values.iter().all(|value| *value == 2.0))
        );
    }

    #[test]
    fn exact_box_fraction_is_volume_weighted() {
        let scene = box_scene(Aabb::new([0.25, 0.0, 0.0], [0.75, 1.0, 1.0]).unwrap(), 5.0);
        let grid = unit_grid([1; 3]);
        let result = rasterize(&scene, &grid, &IntegrationOptions::default()).unwrap();
        assert_abs_diff_eq!(result.epsilon[1].values[0], 3.0, epsilon = 1e-6);
    }

    #[test]
    fn adaptive_estimator_detects_axis_invariant_interfaces() {
        for axis in 0..3 {
            let mut upper = [2.0; 3];
            upper[axis] = 0.37;
            let scene = box_scene(Aabb::new([-1.0; 3], upper).unwrap(), 4.0);
            let options = IntegrationOptions::for_quality(Quality::Fast);
            let mut integral = AdaptiveIntegral {
                scene: &scene,
                options: &options,
                total: 1.0,
                volumes: vec![0.0; 2],
                error: 0.0,
                candidate_tests: 0,
            };
            integral.integrate(&Aabb::new([0.0; 3], [1.0; 3]).unwrap(), &[0], 0);
            assert_abs_diff_eq!(integral.volumes[1], 0.5, epsilon = 1e-15);
            assert_abs_diff_eq!(integral.error, 0.5, epsilon = 1e-15);
            assert_eq!(integral.candidate_tests, 9);
        }
    }

    #[test]
    fn curved_fraction_quality_is_estimate_driven_and_never_disappears() {
        let scene = single_object(
            Geometry::Sphere {
                center: [0.5; 3],
                radius: 0.4,
            },
            Material::new(2.0, 1.0, 0.0).unwrap(),
        );
        let grid = unit_grid([1; 3]);
        let exact_fraction = 4.0 * std::f64::consts::PI * 0.4_f64.powi(3) / 3.0;
        let fast_options = IntegrationOptions::for_quality(Quality::Fast);
        let fast_mixture = integrate_mixture(
            &scene,
            &Aabb::new([0.0; 3], [1.0; 3]).unwrap(),
            &[0],
            &fast_options,
            None,
            None,
        );
        // One candidate lookup, eight octants, one alias check, and the
        // nine-point depth-limit fallback. This deterministic work budget guards
        // the fast preset against accidental sampling explosions in CI.
        assert_eq!(fast_mixture.candidate_tests, 19);
        let fast = rasterize(&scene, &grid, &fast_options).unwrap();
        let reference = rasterize(
            &scene,
            &grid,
            &IntegrationOptions::for_quality(Quality::Reference),
        )
        .unwrap();
        let fast_fraction = f64::from(fast.cell_epsilon.values[0] - 1.0);
        let reference_fraction = f64::from(reference.cell_epsilon.values[0] - 1.0);
        assert!(fast_fraction > 0.2);
        assert!(
            (reference_fraction - exact_fraction).abs() < (fast_fraction - exact_fraction).abs()
        );
        assert!(
            reference.diagnostics.maximum_estimated_fraction_error
                < fast.diagnostics.maximum_estimated_fraction_error
        );
    }

    #[test]
    fn tapered_mixture_is_scale_invariant() {
        fn scene(scale: f64) -> Scene {
            let polygon = Polygon2::new(
                vec![
                    [0.173 * scale, 0.193 * scale],
                    [0.817 * scale, 0.223 * scale],
                    [0.791 * scale, 0.843 * scale],
                    [0.201 * scale, 0.779 * scale],
                ],
                vec![],
            )
            .unwrap();
            single_object(
                Geometry::TaperedExtrudedPolygon(
                    crate::TaperedExtrudedPolygon::new(
                        polygon,
                        0.041 * scale,
                        0.937 * scale,
                        17.3,
                        0.37,
                    )
                    .unwrap(),
                ),
                Material::new(4.0, 1.0, 0.0).unwrap(),
            )
        }
        let volume = Aabb::new([0.4, 4.0 / 6.0, 4.0 / 7.0], [0.6, 5.0 / 6.0, 5.0 / 7.0]).unwrap();
        let scaled = Aabb::new(
            volume.min.map(|value| value * 1e-6),
            volume.max.map(|value| value * 1e-6),
        )
        .unwrap();
        let options = IntegrationOptions {
            smoothing: SmoothingMode::FarjadpourFull,
            ..IntegrationOptions::for_quality(Quality::Reference)
        };
        let unit_scene = scene(1.0);
        let micro_scene = scene(1e-6);
        let unit = integrate_mixture(&unit_scene, &volume, &[0], &options, None, None);
        let micro = integrate_mixture(&micro_scene, &scaled, &[0], &options, None, None);
        assert_abs_diff_eq!(unit.error, micro.error, epsilon = 1e-12);
        assert_abs_diff_eq!(
            unit.fractions.as_ref().unwrap()[1],
            micro.fractions.as_ref().unwrap()[1],
            epsilon = 1e-12
        );
        assert!(matches!(
            unit.interface,
            InterfaceClass::Ambiguous(FallbackReason::UnresolvedGeometry)
        ));
        assert!(matches!(
            micro.interface,
            InterfaceClass::Ambiguous(FallbackReason::UnresolvedGeometry)
        ));
    }

    #[test]
    fn fast_quality_does_not_erase_a_thin_tapered_layer() {
        let polygon =
            Polygon2::new(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], vec![]).unwrap();
        let scene = single_object(
            Geometry::TaperedExtrudedPolygon(
                crate::TaperedExtrudedPolygon::new(polygon, 0.0, 0.22, 10.0, 0.0).unwrap(),
            ),
            Material::new(4.0, 1.0, 0.0).unwrap(),
        );
        let grid = unit_grid([1; 3]);
        let result = rasterize(
            &scene,
            &grid,
            &IntegrationOptions::for_quality(Quality::Fast),
        )
        .unwrap();

        assert!(result.cell_epsilon.values[0] > 1.0);
    }

    #[test]
    fn extruded_polygon_overlap_is_exact() {
        let polygon =
            Polygon2::new(vec![[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]], vec![]).unwrap();
        let scene = single_object(
            Geometry::ExtrudedPolygon(crate::ExtrudedPolygon::new(polygon, 0.0, 1.0).unwrap()),
            Material::new(9.0, 1.0, 0.0).unwrap(),
        );
        let grid = unit_grid([1; 3]);
        let result = rasterize(&scene, &grid, &IntegrationOptions::default()).unwrap();
        assert_abs_diff_eq!(result.cell_epsilon.values[0], 5.0, epsilon = 1e-6);
    }

    fn raster_2d(output_components: OutputComponents) -> RasterResult {
        let scene = box_scene(Aabb::new([0.2, 0.2, 0.0], [0.8, 0.8, 1.0]).unwrap(), 12.0);
        let grid = unit_grid([12, 11, 1]);
        let options = IntegrationOptions {
            output_components,
            ..IntegrationOptions::default()
        };
        rasterize(&scene, &grid, &options).unwrap()
    }

    #[test]
    fn two_dimensional_tm_only_emits_solver_components() {
        let result = raster_2d(OutputComponents::TwoDimensionalTm);
        assert!(result.epsilon[0].values.is_empty());
        assert!(result.epsilon[1].values.is_empty());
        assert!(!result.epsilon[2].values.is_empty());
        assert!(!result.mu[0].values.is_empty());
        assert!(!result.mu[1].values.is_empty());
        assert!(result.mu[2].values.is_empty());
        assert!(!result.cell_epsilon.values.is_empty());
    }

    #[test]
    fn two_dimensional_te_only_emits_solver_components() {
        let result = raster_2d(OutputComponents::TwoDimensionalTe);
        assert!(!result.epsilon[0].values.is_empty());
        assert!(!result.epsilon[1].values.is_empty());
        assert!(result.epsilon[2].values.is_empty());
        assert!(result.mu[0].values.is_empty());
        assert!(result.mu[1].values.is_empty());
        assert!(!result.mu[2].values.is_empty());
        assert!(result.node_epsilon.values.is_empty());
        assert!(!result.cell_epsilon.values.is_empty());
    }

    #[test]
    fn diagonal_mode_is_harmonic_normal_to_axis_aligned_interface() {
        let scene = box_scene(Aabb::new([0.0, 0.0, 0.0], [0.5, 1.0, 1.0]).unwrap(), 4.0);
        let grid = unit_grid([1; 3]);
        let options = IntegrationOptions {
            smoothing: SmoothingMode::FarjadpourDiagonal,
            ..IntegrationOptions::default()
        };
        let result = rasterize(&scene, &grid, &options).unwrap();
        assert_abs_diff_eq!(result.epsilon[0].values[0], 1.6, epsilon = 1e-6);
        let effective = farjadpour_average(&scene, &[0.5, 0.5], [1.0, 0.0, 0.0], |m| m.epsilon_r);
        assert_abs_diff_eq!(effective.0[0], 1.6, epsilon = 1e-12);
        assert_abs_diff_eq!(effective.0[1], 2.5, epsilon = 1e-12);
    }

    #[test]
    fn tau_transform_round_trips_symmetric_tensor() {
        let tensor = [[4.0, 0.2, -0.1], [0.2, 3.0, 0.3], [-0.1, 0.3, 2.0]];
        let recovered = inverse_tau_transform(tau_transform(tensor));
        for row in 0..3 {
            for col in 0..3 {
                assert_abs_diff_eq!(recovered[row][col], tensor[row][col], epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn farjadpour_is_rotation_covariant_for_isotropic_media() {
        let scene = Scene::new(
            vec![Material::default(), Material::new(4.0, 1.0, 0.0).unwrap()],
            vec![],
            0,
        )
        .unwrap();
        let fractions = [0.5, 0.5];
        let effective = farjadpour_average(&scene, &fractions, [1.0, 1.0, 0.0], |m| m.epsilon_r);
        assert_abs_diff_eq!(effective.0[0], 2.05, epsilon = 1e-12);
        assert_abs_diff_eq!(effective.0[1], 2.05, epsilon = 1e-12);
        assert_abs_diff_eq!(effective.0[3], -0.45, epsilon = 1e-12);
        assert_abs_diff_eq!(effective.0[2], 2.5, epsilon = 1e-12);
    }

    #[test]
    fn full_tensors_are_integrated_independently_at_each_constitutive_support() {
        let polygon = Polygon2::new(vec![[-1.0, -1.0], [2.0, -1.0], [-1.0, 2.0]], vec![]).unwrap();
        let geometry =
            Geometry::ExtrudedPolygon(crate::ExtrudedPolygon::new(polygon, -1.0, 2.0).unwrap());
        let scene = single_object(geometry.clone(), Material::new(4.0, 1.0, 0.0).unwrap());
        let grid = unit_grid([1; 3]);
        let result = full_tensor_raster(&scene, &grid);

        for (component, tensor) in [
            SupportSpec::EX,
            SupportSpec::EY,
            SupportSpec::EZ,
            SupportSpec::NODE,
        ]
        .into_iter()
        .zip(result.epsilon.iter().chain([&result.node_epsilon]))
        {
            assert_eq!(tensor.shape[0], 6);
            let logical_shape = component.logical_shape(&grid);
            let sample_count: usize = logical_shape.iter().product();
            for flat in 0..sample_count {
                let x = flat % logical_shape[0];
                let rest = flat / logical_shape[0];
                let y = rest % logical_shape[1];
                let z = rest / logical_shape[1];
                let support = component.volume(&grid, [x, y, z]);
                let fraction = geometry.exact_overlap_volume(&support).unwrap() / support.volume();
                let arithmetic = 1.0 + 3.0 * fraction;
                let harmonic = 1.0 / (1.0 - fraction + fraction / 4.0);
                let expected = [
                    0.5 * (arithmetic + harmonic),
                    0.5 * (arithmetic + harmonic),
                    arithmetic,
                    0.5 * (harmonic - arithmetic),
                    0.0,
                    0.0,
                ];
                for (axis, value) in expected.into_iter().enumerate() {
                    assert_abs_diff_eq!(
                        tensor.values[axis * sample_count + flat],
                        value as f32,
                        epsilon = 2e-6
                    );
                }
            }
        }
        assert!(result.mu.iter().all(|tensor| tensor.shape[0] == 1));
        assert!(
            result
                .conductivity
                .iter()
                .all(|tensor| tensor.shape[0] == 1)
        );
    }

    #[test]
    fn interface_geometry_preserves_equal_epsilon_material_identity() {
        let scene = box_scene(Aabb::new([0.0, -1.0, -1.0], [0.5, 3.0, 5.0]).unwrap(), 1.0);
        let grid = Grid::new(vec![0.0, 1.0, 3.0], vec![0.0, 2.0], vec![0.0, 4.0]).unwrap();
        let options = IntegrationOptions {
            smoothing: SmoothingMode::FarjadpourDiagonal,
            ..IntegrationOptions::default()
        };
        let samples = interface_samples(&scene, &grid, &options);
        assert!(!samples[0].indices.is_empty());
        assert!(samples[1].indices.is_empty());
        assert!(samples[2].indices.is_empty());
        let (pairs, remainder) = samples[0].fractions.as_chunks::<2>();
        assert!(remainder.is_empty());
        for fractions in pairs {
            assert_abs_diff_eq!(fractions[0], 0.5, epsilon = 1e-12);
            assert_abs_diff_eq!(fractions[1], 0.5, epsilon = 1e-12);
        }
        assert!(samples[0].normal_squared.iter().all(|v| *v == 1.0));
    }

    #[test]
    fn nonuniform_dual_volume_controls_support_tensor_fraction() {
        let scene = box_scene(Aabb::new([0.0, -1.0, -1.0], [1.0, 3.0, 5.0]).unwrap(), 4.0);
        let grid = Grid::new(vec![0.0, 1.0, 3.0], vec![0.0, 2.0], vec![0.0, 4.0]).unwrap();
        let result = full_tensor_raster(&scene, &grid);

        // Ey at x-edge 1 owns the nonuniform dual interval [0.5, 2.0]. The
        // high-index material occupies one third of it, so epsilon normal to
        // the interface is harmonic and the tangential value is arithmetic.
        let tensor = &result.epsilon[1];
        let samples = tensor.shape[1..].iter().product::<usize>();
        let flat = 1;
        assert_abs_diff_eq!(tensor.values[flat], 4.0 / 3.0, epsilon = 2e-6);
        assert_abs_diff_eq!(tensor.values[samples + flat], 2.0, epsilon = 2e-6);
    }

    #[test]
    fn planar_and_parallel_interfaces_are_smoothed() {
        for bounds in [
            Aabb::new([0.0, -1.0, -1.0], [0.5, 2.0, 2.0]).unwrap(),
            Aabb::new([0.25, -1.0, -1.0], [0.75, 2.0, 2.0]).unwrap(),
        ] {
            let scene = box_scene(bounds, 4.0);
            let grid = unit_grid([1; 3]);
            let result = full_tensor_raster(&scene, &grid);
            assert!(result.diagnostics.smoothed_samples > 0);
            assert_eq!(result.diagnostics.ambiguous_interface_samples, 0);
        }
    }

    #[test]
    fn multi_orientation_support_falls_back_to_volume_average() {
        let scene = box_scene(Aabb::new([0.0, 0.0, -1.0], [0.5, 0.5, 2.0]).unwrap(), 4.0);
        let grid = unit_grid([1; 3]);
        let result = full_tensor_raster(&scene, &grid);
        assert_abs_diff_eq!(result.cell_epsilon.values[0], 1.75, epsilon = 1e-6);
        assert!(result.diagnostics.fallback_multiple_orientations > 0);
    }

    #[test]
    fn overlapping_parallel_objects_respect_painter_order_and_smooth() {
        let scene = Scene::new(
            vec![
                Material::default(),
                Material::new(2.0, 1.0, 0.0).unwrap(),
                Material::new(4.0, 1.0, 0.0).unwrap(),
            ],
            vec![
                Object {
                    id: 1,
                    material_id: 1,
                    priority: 0,
                    geometry: Geometry::Box {
                        bounds: Aabb::new([0.0, -1.0, -1.0], [0.6, 2.0, 2.0]).unwrap(),
                    },
                },
                Object {
                    id: 2,
                    material_id: 2,
                    priority: 1,
                    geometry: Geometry::Box {
                        bounds: Aabb::new([0.4, -1.0, -1.0], [1.0, 2.0, 2.0]).unwrap(),
                    },
                },
            ],
            0,
        )
        .unwrap();
        let grid = unit_grid([1; 3]);
        let result = full_tensor_raster(&scene, &grid);
        assert_eq!(result.diagnostics.fallback_multiple_objects, 0);
        assert!(result.diagnostics.smoothed_samples > 0);
        // The higher-priority object wins the overlap [0.4, 0.6].
        assert_abs_diff_eq!(
            result.cell_epsilon.values[0],
            1.0 / (0.4 / 2.0 + 0.6 / 4.0),
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(
            result.cell_epsilon.values[1],
            0.4 * 2.0 + 0.6 * 4.0,
            epsilon = 1e-6
        );
    }

    #[test]
    fn undefined_interface_normal_falls_back_without_nan() {
        let scene = single_object(
            Geometry::Sphere {
                center: [0.5; 3],
                radius: 0.4,
            },
            Material::new(4.0, 1.0, 0.0).unwrap(),
        );
        let grid = unit_grid([1; 3]);
        let result = full_tensor_raster(&scene, &grid);
        assert!(
            result
                .cell_epsilon
                .values
                .iter()
                .all(|value| value.is_finite())
        );
        assert!(result.diagnostics.ambiguous_interface_samples > 0);
    }

    fn full_tensor_raster(scene: &Scene, grid: &Grid) -> RasterResult {
        let options = IntegrationOptions {
            smoothing: SmoothingMode::FarjadpourFull,
            ..IntegrationOptions::default()
        };
        rasterize(scene, grid, &options).unwrap()
    }

    fn diagonal_smoothing() -> IntegrationOptions {
        IntegrationOptions {
            smoothing: SmoothingMode::FarjadpourDiagonal,
            ..IntegrationOptions::default()
        }
    }

    #[test]
    fn compact_material_support_counts_every_sample_and_keeps_interface_values() {
        // The x = 0.55 face crosses one column of cells, so the grid holds
        // background, fully filled and interface cells.
        let scene = box_scene(Aabb::new([0.0; 3], [0.55, 1.0, 1.0]).unwrap(), 4.0);
        let grid = unit_grid([10, 3, 2]);
        let result = rasterize(&scene, &grid, &diagonal_smoothing()).unwrap();
        let summary = &result.diagnostics;
        let expected: usize = [
            SupportSpec::EX,
            SupportSpec::EY,
            SupportSpec::EZ,
            SupportSpec::CELL,
        ]
        .iter()
        .map(|component| component.logical_shape(&grid).iter().product::<usize>())
        .sum();
        assert_eq!(summary.samples, expected);
        assert_eq!(
            summary.samples,
            summary.background_samples
                + summary.uniform_samples
                + summary.exact_samples
                + summary.adaptive_samples
        );
        let values = &result.epsilon[0].values;
        assert!(values.contains(&1.0) && values.contains(&4.0));
        assert!(values.iter().any(|value| *value > 1.0 && *value < 4.0));
    }

    #[test]
    fn tensor_components_follow_only_materials_present_in_the_grid() {
        let anisotropic = Material {
            epsilon_r: SymmetricTensor([2.0, 3.0, 4.0, 0.0, 0.0, 0.0]),
            mu_r: SymmetricTensor::isotropic(1.0),
            conductivity: SymmetricTensor::isotropic(0.0),
        };
        let scene = |bounds| single_object(Geometry::Box { bounds }, anisotropic);
        let grid = unit_grid([4, 4, 4]);
        let inside = scene(Aabb::new([0.25; 3], [0.75; 3]).unwrap());
        let outside = scene(Aabb::new([2.0; 3], [3.0; 3]).unwrap());
        let options = diagonal_smoothing();
        assert_eq!(
            rasterize(&inside, &grid, &options).unwrap().epsilon[0].shape[0],
            3
        );
        assert_eq!(
            rasterize(&outside, &grid, &options).unwrap().epsilon[0].shape[0],
            1
        );
    }
}

#[cfg(test)]
mod diagnostics;
