use std::array::from_fn;
use std::ops::Range;

use crate::{Aabb, Vec3};

#[derive(Debug)]
pub(crate) struct Bvh {
    nodes: Vec<Node>,
    indices: Vec<usize>,
}

#[derive(Debug)]
struct Node {
    bounds: Aabb,
    leaves: Range<usize>,
    skip: usize,
}

impl Bvh {
    pub(crate) fn build<const N: usize>(
        count: usize,
        vertices: impl Fn(usize) -> [Vec3; N],
    ) -> Self {
        let mut tree = Self {
            nodes: Vec::new(),
            indices: (0..count).collect(),
        };
        tree.split(0..count, &vertices);
        tree
    }

    fn split<const N: usize>(
        &mut self,
        range: Range<usize>,
        vertices: &impl Fn(usize) -> [Vec3; N],
    ) {
        let indices = &mut self.indices[range.clone()];
        let bounds = indices
            .iter()
            .map(|&index| Aabb::around(&vertices(index)))
            .reduce(Aabb::union)
            .expect("BVH nodes are never empty");
        let next = self.nodes.len();
        self.nodes.push(Node {
            bounds,
            leaves: 0..0,
            skip: next + 1,
        });
        if indices.len() <= 8 {
            self.nodes[next].leaves = range;
            return;
        }
        let extents = bounds.extents();
        let axis = (0..3)
            .max_by(|&left, &right| extents[left].total_cmp(&extents[right]))
            .unwrap();
        let centroid = |index| {
            let points = vertices(index);
            points[1..]
                .iter()
                .fold(points[0][axis], |sum, point| sum + point[axis])
                / N as f64
        };
        indices.sort_unstable_by(|&left, &right| centroid(left).total_cmp(&centroid(right)));
        let middle = range.start + indices.len() / 2;
        self.split(middle..range.end, vertices);
        self.split(range.start..middle, vertices);
        self.nodes[next].skip = self.nodes.len();
    }

    pub(crate) fn bounds(&self) -> Aabb {
        self.nodes[0].bounds
    }

    // BVH bounds can be flat (e.g. a leaf containing only a mesh cap).
    // Use closed intersection here; callers decide whether touching
    // a support boundary contributes area, flux, or neither.
    pub(crate) fn query(&self, query: &Aabb) -> impl Iterator<Item = usize> + '_ {
        let query = *query;
        self.candidates(move |bounds| {
            (0..3).all(|axis| {
                bounds.max[axis] >= query.min[axis] && bounds.min[axis] <= query.max[axis]
            })
        })
    }

    /// Leaf indices of the nodes `visit` accepts, depth first, without allocating.
    pub(crate) fn candidates<'a>(
        &'a self,
        visit: impl Fn(&Aabb) -> bool + 'a,
    ) -> impl Iterator<Item = usize> + 'a {
        let mut cursor = 0;
        std::iter::from_fn(move || {
            loop {
                let node = self.nodes.get(cursor)?;
                if visit(&node.bounds) {
                    cursor += 1;
                    if !node.leaves.is_empty() {
                        return Some(&self.indices[node.leaves.clone()]);
                    }
                } else {
                    cursor = node.skip;
                }
            }
        })
        .flatten()
        .copied()
    }
}

pub(crate) fn xyz(flat: usize, [nx, ny, _]: [usize; 3]) -> [usize; 3] {
    [flat % nx, flat / nx % ny, flat / (nx * ny)]
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Lattice {
    pub domain: Aabb,
    pub shape: [usize; 3],
}

impl Lattice {
    pub fn index(self, point: Vec3) -> [usize; 3] {
        let extent = self.domain.extents();
        from_fn(|axis| {
            let fraction = (point[axis] - self.domain.min[axis]) / extent[axis];
            let count = self.shape[axis];
            ((fraction * count as f64) as usize).min(count - 1)
        })
    }

    pub fn flat(self, [column, row, layer]: [usize; 3]) -> usize {
        column + self.shape[0] * (row + self.shape[1] * layer)
    }

    pub fn cell(self, flat: usize) -> Aabb {
        let index = xyz(flat, self.shape);
        let extent = self.domain.extents();
        let edge = |axis: usize, offset| {
            self.domain.min[axis]
                + extent[axis] * (index[axis] + offset) as f64 / self.shape[axis] as f64
        };
        Aabb {
            min: from_fn(|axis| edge(axis, 0)),
            max: from_fn(|axis| edge(axis, 1)),
        }
    }

    pub fn bins(self, bounds: &Aabb) -> impl Iterator<Item = usize> + use<> {
        let low = self.index(bounds.min);
        let high = self.index(bounds.max);
        (low[2]..=high[2]).flat_map(move |layer| {
            (low[1]..=high[1]).flat_map(move |row| {
                self.flat([low[0], row, layer])..=self.flat([high[0], row, layer])
            })
        })
    }
}
