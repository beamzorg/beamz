use std::array::from_fn;

use serde::{Deserialize, Serialize};

use crate::{Aabb, RasterError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AxisLocation {
    Center,
    Edge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SupportSpec {
    axes: [AxisLocation; 3],
}

use AxisLocation::{Center, Edge};

impl SupportSpec {
    pub(crate) const CELL: Self = Self::new([Center; 3]);
    pub(crate) const NODE: Self = Self::new([Edge; 3]);
    pub(crate) const EX: Self = Self::new([Center, Edge, Edge]);
    pub(crate) const EY: Self = Self::new([Edge, Center, Edge]);
    pub(crate) const EZ: Self = Self::new([Edge, Edge, Center]);
    pub(crate) const HX: Self = Self::new([Edge, Center, Center]);
    pub(crate) const HY: Self = Self::new([Center, Edge, Center]);
    pub(crate) const HZ: Self = Self::new([Center, Center, Edge]);
    pub(crate) const ELECTRIC: [Self; 3] = [Self::EX, Self::EY, Self::EZ];
    pub(crate) const MAGNETIC: [Self; 3] = [Self::HX, Self::HY, Self::HZ];

    const fn new(axes: [AxisLocation; 3]) -> Self {
        Self { axes }
    }

    pub(crate) fn logical_shape(self, grid: &Grid) -> [usize; 3] {
        let cells = grid.shape();
        from_fn(|axis| cells[axis] + usize::from(self.axes[axis] == Edge))
    }

    /// Actual staggered sample location, not the midpoint of a clipped dual volume.
    pub(crate) fn periodic_point(
        self,
        grid: &Grid,
        index: [usize; 3],
        periodic: [bool; 3],
    ) -> [f64; 3] {
        let axes = grid.axes();
        from_fn(|axis| {
            let edges = axes[axis];
            let position = index[axis];
            let value = edges[position];
            match self.axes[axis] {
                Center => 0.5 * (value + edges[position + 1]),
                Edge if position + 1 < edges.len() => value,
                Edge if periodic[axis] => edges[0],
                // The domain's final face owns its interior limit. Otherwise
                // a box clipped to the domain would acquire an exterior-air
                // sample and contaminate the joined periodic half supports.
                Edge if value == 0.0 => -f64::from_bits(1),
                Edge if value > 0.0 => f64::from_bits(value.to_bits() - 1),
                Edge => f64::from_bits(value.to_bits() + 1),
            }
        })
    }

    pub(crate) fn volume(self, grid: &Grid, index: [usize; 3]) -> Aabb {
        self.periodic_volume(grid, index, [false; 3])
    }

    /// Complete dual volumes at periodic faces, expressed across the low seam.
    pub(crate) fn periodic_volume(
        self,
        grid: &Grid,
        index: [usize; 3],
        periodic: [bool; 3],
    ) -> Aabb {
        let axes = grid.axes();
        let bounds: [[f64; 2]; 3] = from_fn(|axis| {
            let edges = axes[axis];
            let last = edges.len() - 1;
            let position = index[axis];
            let midpoint = |lower: usize| edges[lower] + 0.5 * (edges[lower + 1] - edges[lower]);
            match self.axes[axis] {
                Center => [edges[position], edges[position + 1]],
                Edge if periodic[axis] && (position == 0 || position == last) => [
                    edges[0] - 0.5 * (edges[last] - edges[last - 1]),
                    midpoint(0),
                ],
                Edge => [
                    if position == 0 {
                        edges[0]
                    } else {
                        midpoint(position - 1)
                    },
                    if position == last {
                        edges[last]
                    } else {
                        midpoint(position)
                    },
                ],
            }
        });
        Aabb {
            min: bounds.map(|pair| pair[0]),
            max: bounds.map(|pair| pair[1]),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Grid {
    pub x_edges: Vec<f64>,
    pub y_edges: Vec<f64>,
    pub z_edges: Vec<f64>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct UniformGrid {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub shape: [usize; 3],
}

impl UniformGrid {
    pub fn build(self) -> Result<Grid> {
        if self.shape.contains(&0) {
            return Err(RasterError::InvalidGrid(
                "all uniform-grid dimensions must be nonzero".into(),
            ));
        }
        let mut axes = [Vec::new(), Vec::new(), Vec::new()];
        for (axis, axis_edges) in axes.iter_mut().enumerate() {
            let lo = self.min[axis];
            let hi = self.max[axis];
            if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                return Err(RasterError::InvalidGrid(format!(
                    "axis {axis} bounds must be finite and increasing"
                )));
            }
            let n = self.shape[axis];
            *axis_edges = (0..=n)
                .map(|i| lo + (hi - lo) * (i as f64) / (n as f64))
                .collect();
        }
        let [x_edges, y_edges, z_edges] = axes;
        Grid::new(x_edges, y_edges, z_edges)
    }
}

impl Grid {
    pub fn new(x_edges: Vec<f64>, y_edges: Vec<f64>, z_edges: Vec<f64>) -> Result<Self> {
        let result = Self {
            x_edges,
            y_edges,
            z_edges,
        };
        result.validate()?;
        Ok(result)
    }

    pub fn validate(&self) -> Result<()> {
        validate_axis("x", &self.x_edges)?;
        validate_axis("y", &self.y_edges)?;
        validate_axis("z", &self.z_edges)?;
        Ok(())
    }

    pub(crate) fn axes(&self) -> [&[f64]; 3] {
        [&self.x_edges, &self.y_edges, &self.z_edges]
    }

    pub fn shape(&self) -> [usize; 3] {
        self.axes().map(|edges| edges.len() - 1)
    }

    pub fn centers(edges: &[f64]) -> Vec<f64> {
        edges
            .windows(2)
            .map(|w| w[0] + 0.5 * (w[1] - w[0]))
            .collect()
    }

    pub fn domain(&self) -> [[f64; 2]; 3] {
        self.axes().map(|edges| [edges[0], *edges.last().unwrap()])
    }
}

fn validate_axis(name: &str, edges: &[f64]) -> Result<()> {
    if edges.len() < 2 {
        return Err(RasterError::InvalidGrid(format!(
            "{name} axis requires at least two edges"
        )));
    }
    if edges.iter().any(|v| !v.is_finite()) {
        return Err(RasterError::InvalidGrid(format!(
            "{name} edges must be finite"
        )));
    }
    if edges.windows(2).any(|w| w[1] <= w[0]) {
        return Err(RasterError::InvalidGrid(format!(
            "{name} edges must be strictly increasing"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn periodic_dual_volume_joins_nonuniform_end_cells_and_canonicalizes_point() {
        let grid = super::Grid::new(vec![0.0, 1.0, 3.0], vec![0.0, 2.0], vec![0.0, 1.0]).unwrap();
        let support = super::SupportSpec::EY;
        let periodic = [true, false, false];
        let low = support.periodic_volume(&grid, [0, 0, 0], periodic);
        let high = support.periodic_volume(&grid, [2, 0, 0], periodic);
        assert_eq!(low, high);
        assert_eq!(low.min[0], -1.0);
        assert_eq!(low.max[0], 0.5);
        assert_eq!(support.periodic_point(&grid, [0, 0, 0], periodic)[0], 0.0);
        assert_eq!(support.periodic_point(&grid, [2, 0, 0], periodic)[0], 0.0);
    }

    use super::*;

    #[test]
    fn uniform_grid_has_exact_requested_bounds() {
        let grid = UniformGrid {
            min: [-1.0, 0.0, 2.0],
            max: [1.0, 3.0, 6.0],
            shape: [4, 3, 2],
        }
        .build()
        .unwrap();
        assert_eq!(grid.shape(), [4, 3, 2]);
        assert_eq!(grid.domain(), [[-1.0, 1.0], [0.0, 3.0], [2.0, 6.0]]);
    }

    #[test]
    fn rejects_non_monotonic_edges() {
        assert!(Grid::new(vec![0.0, 1.0, 1.0], vec![0.0, 1.0], vec![0.0, 1.0]).is_err());
    }

    #[test]
    fn validates_deserialized_grid_values() {
        let grid = Grid {
            x_edges: vec![],
            y_edges: vec![0.0, 1.0],
            z_edges: vec![0.0, 1.0],
        };
        assert!(grid.validate().is_err());
    }

    #[test]
    fn electric_and_magnetic_supports_match_the_beamz_yee_lattice() {
        let grid = UniformGrid {
            min: [0.0; 3],
            max: [4.0, 3.0, 2.0],
            shape: [4, 3, 2],
        }
        .build()
        .unwrap();
        assert_eq!(SupportSpec::EX.logical_shape(&grid), [4, 4, 3]);
        assert_eq!(SupportSpec::EY.logical_shape(&grid), [5, 3, 3]);
        assert_eq!(SupportSpec::EZ.logical_shape(&grid), [5, 4, 2]);
        assert_eq!(SupportSpec::NODE.logical_shape(&grid), [5, 4, 3]);
        let hx = SupportSpec::new([
            AxisLocation::Edge,
            AxisLocation::Center,
            AxisLocation::Center,
        ]);
        let hy = SupportSpec::new([
            AxisLocation::Center,
            AxisLocation::Edge,
            AxisLocation::Center,
        ]);
        let hz = SupportSpec::new([
            AxisLocation::Center,
            AxisLocation::Center,
            AxisLocation::Edge,
        ]);
        assert_eq!(hx.logical_shape(&grid), [5, 3, 2]);
        assert_eq!(hy.logical_shape(&grid), [4, 4, 2]);
        assert_eq!(hz.logical_shape(&grid), [4, 3, 3]);
    }

    #[test]
    fn nonuniform_edge_supports_are_clipped_between_neighboring_centers() {
        let grid = Grid::new(vec![0.0, 1.0, 3.0], vec![0.0, 2.0], vec![0.0, 4.0]).unwrap();
        let hx = SupportSpec::new([
            AxisLocation::Edge,
            AxisLocation::Center,
            AxisLocation::Center,
        ]);
        assert_eq!(
            hx.volume(&grid, [0, 0, 0]),
            Aabb::new([0.0, 0.0, 0.0], [0.5, 2.0, 4.0]).unwrap()
        );
        assert_eq!(
            hx.volume(&grid, [1, 0, 0]),
            Aabb::new([0.5, 0.0, 0.0], [2.0, 2.0, 4.0]).unwrap()
        );
        assert_eq!(
            hx.volume(&grid, [2, 0, 0]),
            Aabb::new([2.0, 0.0, 0.0], [3.0, 2.0, 4.0]).unwrap()
        );
    }
}
