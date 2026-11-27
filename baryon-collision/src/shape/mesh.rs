use super::{
    is_convex_dihedral, Triangle, ACTIVE_EDGES_ALL, ACTIVE_EDGE_01, ACTIVE_EDGE_12,
    ACTIVE_EDGE_20,
};
use crate::aabb::Aabb;
use baryon_core::{try_normalize_vec3, PhysicsError};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

type QuantizedEdgeKey = ([i64; 3], [i64; 3]);
type EdgeAdjacencyMap = BTreeMap<QuantizedEdgeKey, Vec<(usize, Vec3)>>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct MeshTriangleData {
    tri: Triangle,
    bounds: Aabb,
    centroid: Vec3,
    active_edges: u8,
}

/// Quantized vertex key for topological edge welding when computing active edges.
#[inline]
fn quantize_vertex(v: Vec3) -> [i64; 3] {
    [
        (v.x * 10_000.0).round() as i64,
        (v.y * 10_000.0).round() as i64,
        (v.z * 10_000.0).round() as i64,
    ]
}

#[inline]
fn edge_key(a: [i64; 3], b: [i64; 3]) -> ([i64; 3], [i64; 3]) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct MeshBvhNode {
    bounds: Aabb,
    left_first: u32,
    tri_count: u32,
}

/// Static triangle mesh with an 8-bin SAH bounding volume hierarchy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StaticMeshData {
    triangles: Vec<MeshTriangleData>,
    nodes: Vec<MeshBvhNode>,
    bounds: Aabb,
}

impl StaticMeshData {
    /// Builds a static mesh and SAH BVH from vertex and index buffers.
    pub fn new(vertices: &[Vec3], indices: &[u32]) -> Result<Self, PhysicsError> {
        if vertices.iter().any(|v| !v.is_finite()) {
            return Err(PhysicsError::DegenerateGeometry);
        }
        let mut triangles = Vec::with_capacity(indices.len() / 3);
        let mut min_b = Vec3::splat(1e10);
        let mut max_b = Vec3::splat(-1e10);

        for &[c0, c1, c2] in indices.as_chunks::<3>().0 {
            let (i0, i1, i2) = (c0 as usize, c1 as usize, c2 as usize);
            let (&v0, &v1, &v2) = match (vertices.get(i0), vertices.get(i1), vertices.get(i2)) {
                (Some(a), Some(b), Some(c)) => (a, b, c),
                _ => return Err(PhysicsError::InvalidValue("mesh index out of bounds")),
            };
            let tri = Triangle::new(v0, v1, v2);
            let tb = tri.bounds();
            let centroid = (v0 + v1 + v2) * (1.0 / 3.0);
            min_b = min_b.min(tb.min);
            max_b = max_b.max(tb.max);
            triangles.push(MeshTriangleData {
                tri,
                bounds: tb,
                centroid,
                active_edges: ACTIVE_EDGES_ALL,
            });
        }

        if triangles.is_empty() {
            return Ok(Self {
                triangles,
                nodes: Vec::new(),
                bounds: Aabb::default(),
            });
        }

        // Precompute active-edge bitmasks from deterministic edge adjacency (BTreeMap).
        // Inactive edges (flat or concave internal seams) suppress ghost collisions.
        let mut edge_map: EdgeAdjacencyMap = BTreeMap::new();
        let mut face_normals: Vec<Option<Vec3>> = Vec::with_capacity(triangles.len());
        for (t_idx, td) in triangles.iter().enumerate() {
            let n = try_normalize_vec3((td.tri.v1 - td.tri.v0).cross(td.tri.v2 - td.tri.v0));
            face_normals.push(n);
            if let Some(normal) = n {
                let q0 = quantize_vertex(td.tri.v0);
                let q1 = quantize_vertex(td.tri.v1);
                let q2 = quantize_vertex(td.tri.v2);
                edge_map.entry(edge_key(q0, q1)).or_default().push((t_idx, normal));
                edge_map.entry(edge_key(q1, q2)).or_default().push((t_idx, normal));
                edge_map.entry(edge_key(q2, q0)).or_default().push((t_idx, normal));
            }
        }
        for (t_idx, td) in triangles.iter_mut().enumerate() {
            let Some(n_self) = face_normals[t_idx] else {
                td.active_edges = 0;
                continue;
            };
            let q = [
                quantize_vertex(td.tri.v0),
                quantize_vertex(td.tri.v1),
                quantize_vertex(td.tri.v2),
            ];
            let edges = [
                (td.tri.v0, td.tri.v1, edge_key(q[0], q[1]), ACTIVE_EDGE_01),
                (td.tri.v1, td.tri.v2, edge_key(q[1], q[2]), ACTIVE_EDGE_12),
                (td.tri.v2, td.tri.v0, edge_key(q[2], q[0]), ACTIVE_EDGE_20),
            ];
            let mut mask = 0u8;
            for (vs, ve, key, bit) in edges {
                let Some(neighbors) = edge_map.get(&key) else {
                    mask |= bit;
                    continue;
                };
                let mut has_neighbor = false;
                let mut any_convex = false;
                for &(n_idx, n_adj) in neighbors {
                    if n_idx == t_idx {
                        continue;
                    }
                    has_neighbor = true;
                    if is_convex_dihedral(vs, ve, n_self, n_adj) {
                        any_convex = true;
                    }
                }
                if !has_neighbor || any_convex {
                    mask |= bit;
                }
            }
            td.active_edges = mask;
        }

        let bounds = Aabb::new(min_b, max_b);
        let mut nodes = Vec::with_capacity(triangles.len() * 2);
        nodes.push(MeshBvhNode {
            bounds,
            left_first: 0,
            tri_count: triangles.len() as u32,
        });

        let mut mesh = Self {
            triangles,
            nodes,
            bounds,
        };
        mesh.subdivide(0);
        Ok(mesh)
    }

    #[inline]
    #[must_use]
    pub fn bounds(&self) -> Aabb {
        self.bounds
    }

    #[inline]
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    pub fn query_triangles(&self, target_aabb: &Aabb, mut callback: impl FnMut(&Triangle)) {
        self.query_triangles_with_edges(target_aabb, |tri, _| callback(tri));
    }

    pub fn query_triangles_with_edges(
        &self,
        target_aabb: &Aabb,
        mut callback: impl FnMut(&Triangle, u8),
    ) {
        if self.nodes.is_empty() || !self.bounds.intersects(target_aabb) {
            return;
        }
        let mut stack = [0u32; 128];
        let mut sp = 1usize;
        stack[0] = 0u32;
        while sp > 0 {
            sp -= 1;
            let node_idx = stack[sp];
            let node = &self.nodes[node_idx as usize];
            if !node.bounds.intersects(target_aabb) {
                continue;
            }
            if node.tri_count > 0 {
                let start = node.left_first as usize;
                let end = start + node.tri_count as usize;
                for td in &self.triangles[start..end] {
                    if td.bounds.intersects(target_aabb) {
                        callback(&td.tri, td.active_edges);
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.left_first;
                stack[sp + 1] = node.left_first + 1;
                sp += 2;
            }
        }
    }

    fn update_node_bounds(&mut self, node_idx: usize) {
        let first = self.nodes[node_idx].left_first as usize;
        let count = self.nodes[node_idx].tri_count as usize;
        let mut min_b = Vec3::splat(1e10);
        let mut max_b = Vec3::splat(-1e10);
        for td in &self.triangles[first..first + count] {
            min_b = min_b.min(td.bounds.min);
            max_b = max_b.max(td.bounds.max);
        }
        self.nodes[node_idx].bounds = Aabb::new(min_b, max_b);
    }

    fn subdivide(&mut self, node_idx: usize) {
        let first = self.nodes[node_idx].left_first as usize;
        let count = self.nodes[node_idx].tri_count as usize;
        if count <= 4 {
            return;
        }

        let mut c_min = Vec3::splat(1e10);
        let mut c_max = Vec3::splat(-1e10);
        for td in &self.triangles[first..first + count] {
            c_min = c_min.min(td.centroid);
            c_max = c_max.max(td.centroid);
        }

        let extent = c_max - c_min;
        let mut axis = 0usize;
        if extent.y > extent.x {
            axis = 1;
        }
        if extent.z > extent[axis] {
            axis = 2;
        }

        let axis_min = c_min[axis];
        let axis_extent = extent[axis];
        if axis_extent < 1e-6 {
            return;
        }

        const K_BINS: usize = 8;
        #[derive(Clone, Copy)]
        struct Bin {
            bounds: Aabb,
            count: u32,
        }
        let mut bins = [Bin {
            bounds: Aabb::EMPTY,
            count: 0,
        }; K_BINS];

        let inv_extent = K_BINS as f32 / axis_extent;
        for td in &self.triangles[first..first + count] {
            let b = (((td.centroid[axis] - axis_min) * inv_extent) as isize)
                .clamp(0, (K_BINS - 1) as isize) as usize;
            bins[b].count += 1;
            bins[b].bounds.merge(&td.bounds);
        }

        let mut left_area = [0.0_f32; K_BINS - 1];
        let mut left_count = [0_u32; K_BINS - 1];
        let mut acc_l = Aabb::EMPTY;
        let mut sum_l = 0_u32;
        for i in 0..(K_BINS - 1) {
            if bins[i].count > 0 {
                acc_l.merge(&bins[i].bounds);
                sum_l += bins[i].count;
            }
            left_count[i] = sum_l;
            left_area[i] = if sum_l > 0 { acc_l.surface_area() } else { 0.0 };
        }

        let mut best_cost = 1e30_f32;
        let mut best_split = -1_isize;
        let mut acc_r = Aabb::EMPTY;
        let mut sum_r = 0_u32;
        for i in (1..K_BINS).rev() {
            if bins[i].count > 0 {
                acc_r.merge(&bins[i].bounds);
                sum_r += bins[i].count;
            }
            let lc = left_count[i - 1];
            if lc > 0 && sum_r > 0 {
                let cost = (lc as f32) * left_area[i - 1] + (sum_r as f32) * acc_r.surface_area();
                if cost < best_cost {
                    best_cost = cost;
                    best_split = i as isize;
                }
            }
        }

        let split_pos = if best_split > 0 {
            axis_min + (best_split as f32) * axis_extent / (K_BINS as f32)
        } else {
            axis_min + axis_extent * 0.5
        };

        let mut i = first;
        let mut j = first + count - 1;
        while i <= j {
            if self.triangles[i].centroid[axis] < split_pos {
                i += 1;
            } else {
                self.triangles.swap(i, j);
                if j == 0 {
                    break;
                }
                j -= 1;
            }
        }

        let mut left_cnt = i - first;
        if left_cnt == 0 || left_cnt == count {
            left_cnt = count / 2;
        }

        let left_child_idx = self.nodes.len() as u32;
        self.nodes.push(MeshBvhNode {
            bounds: Aabb::default(),
            left_first: first as u32,
            tri_count: left_cnt as u32,
        });
        self.nodes.push(MeshBvhNode {
            bounds: Aabb::default(),
            left_first: (first + left_cnt) as u32,
            tri_count: (count - left_cnt) as u32,
        });

        self.nodes[node_idx].left_first = left_child_idx;
        self.nodes[node_idx].tri_count = 0;

        self.update_node_bounds(left_child_idx as usize);
        self.update_node_bounds(left_child_idx as usize + 1);
        self.subdivide(left_child_idx as usize);
        self.subdivide(left_child_idx as usize + 1);
    }
}
