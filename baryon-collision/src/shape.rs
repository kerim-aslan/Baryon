use crate::aabb::Aabb;
use baryon_core::{try_normalize_vec3, PhysicsError, Pose};
use glam::{Mat3, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f32::consts::{FRAC_1_SQRT_2, PI, TAU};
use std::sync::Arc;

type QuantizedEdgeKey = ([i64; 3], [i64; 3]);
type EdgeAdjacencyMap = BTreeMap<QuantizedEdgeKey, Vec<(usize, Vec3)>>;

/// Bitmask flags indicating which edges of a triangle are convex/boundary (active).
/// Inactive (flat or concave internal) edges suppress ghost collisions.
pub const ACTIVE_EDGE_01: u8 = 0b001;
pub const ACTIVE_EDGE_12: u8 = 0b010;
pub const ACTIVE_EDGE_20: u8 = 0b100;
pub const ACTIVE_EDGES_ALL: u8 = 0b111;

/// Maximum vertices in a stack-allocated supporting face polygon.
pub const MAX_SUPPORTING_FACE_VERTS: usize = 16;

/// Stack-allocated supporting face (point, segment, or convex CCW polygon) in world space.
#[derive(Debug, Clone, Copy)]
pub struct SupportingFace {
    pub vertices: [Vec3; MAX_SUPPORTING_FACE_VERTS],
    pub count: usize,
    pub face_id: u32,
}

impl Default for SupportingFace {
    fn default() -> Self {
        Self {
            vertices: [Vec3::ZERO; MAX_SUPPORTING_FACE_VERTS],
            count: 0,
            face_id: 0,
        }
    }
}

impl SupportingFace {
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[Vec3] {
        &self.vertices[..self.count]
    }

    #[inline]
    pub fn push(&mut self, v: Vec3) {
        if self.count < MAX_SUPPORTING_FACE_VERTS {
            self.vertices[self.count] = v;
            self.count += 1;
        }
    }
}

/// Triangle primitive in local coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Triangle {
    pub v0: Vec3,
    pub v1: Vec3,
    pub v2: Vec3,
}

impl Triangle {
    #[inline]
    #[must_use]
    pub const fn new(v0: Vec3, v1: Vec3, v2: Vec3) -> Self {
        Self { v0, v1, v2 }
    }

    #[inline]
    #[must_use]
    pub fn bounds(&self) -> Aabb {
        Aabb::new(
            self.v0.min(self.v1).min(self.v2),
            self.v0.max(self.v1).max(self.v2),
        )
    }
}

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

/// Determines whether edge `(v_start -> v_end)` of a triangle with outward unit normal `n_self`
/// forms a convex ridge with an adjacent triangle whose unit normal is `n_adj`.
#[inline]
fn is_convex_dihedral(v_start: Vec3, v_end: Vec3, n_self: Vec3, n_adj: Vec3) -> bool {
    let edge_vec = v_end - v_start;
    let outward_in_plane = edge_vec.cross(n_self);
    let len_sq = outward_in_plane.length_squared();
    if len_sq <= 1e-12 {
        return false;
    }
    let outward_unit = outward_in_plane * len_sq.sqrt().recip();
    // Positive dot means n_adj tilts *away* from the plane (convex ridge > ~1 deg).
    // Near-zero (flat) or negative (concave valley) is an inactive internal edge.
    n_adj.dot(outward_unit) > 0.0175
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

/// Grid-sampled heightfield terrain shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeightfieldData {
    width_samples: usize,
    length_samples: usize,
    cell_size: f32,
    heights: Vec<f32>,
    bounds: Aabb,
    centered: bool,
}

impl HeightfieldData {
    #[must_use]
    pub fn new(
        nx: usize,
        nz: usize,
        cell_size: f32,
        mut heights: Vec<f32>,
        centered: bool,
    ) -> Self {
        let width_samples = nx.max(2);
        let length_samples = nz.max(2);
        let cell_size = if cell_size.is_finite() && cell_size > 1e-4 {
            cell_size
        } else {
            1.0
        };
        let required = width_samples * length_samples;
        if heights.len() < required {
            heights.resize(required, 0.0);
        }
        for h in &mut heights {
            if !h.is_finite() {
                *h = 0.0;
            }
        }

        let mut min_h = 1e10_f32;
        let mut max_h = -1e10_f32;
        for &h in &heights {
            min_h = min_h.min(h);
            max_h = max_h.max(h);
        }
        if min_h > max_h {
            min_h = 0.0;
            max_h = 0.0;
        }

        let total_w = (width_samples - 1) as f32 * cell_size;
        let total_l = (length_samples - 1) as f32 * cell_size;
        let bounds = if centered {
            let hw = total_w * 0.5;
            let hl = total_l * 0.5;
            Aabb::new(Vec3::new(-hw, min_h, -hl), Vec3::new(hw, max_h, hl))
        } else {
            Aabb::new(Vec3::new(0.0, min_h, 0.0), Vec3::new(total_w, max_h, total_l))
        };

        Self {
            width_samples,
            length_samples,
            cell_size,
            heights,
            bounds,
            centered,
        }
    }

    #[inline]
    #[must_use]
    pub fn bounds(&self) -> Aabb {
        self.bounds
    }

    #[inline]
    #[must_use]
    pub fn width_samples(&self) -> usize {
        self.width_samples
    }

    #[inline]
    #[must_use]
    pub fn length_samples(&self) -> usize {
        self.length_samples
    }

    #[inline]
    #[must_use]
    pub fn cell_size(&self) -> f32 {
        self.cell_size
    }

    #[inline]
    #[must_use]
    pub fn is_centered(&self) -> bool {
        self.centered
    }

    #[inline]
    #[must_use]
    pub fn get_height(&self, x: usize, z: usize) -> f32 {
        let cx = x.min(self.width_samples - 1);
        let cz = z.min(self.length_samples - 1);
        self.heights[cz * self.width_samples + cx]
    }

    #[inline]
    #[must_use]
    pub fn get_vertex(&self, x: usize, z: usize) -> Vec3 {
        let h = self.get_height(x, z);
        let total_w = (self.width_samples - 1) as f32 * self.cell_size;
        let total_l = (self.length_samples - 1) as f32 * self.cell_size;
        let mut vx = x as f32 * self.cell_size;
        let mut vz = z as f32 * self.cell_size;
        if self.centered {
            vx -= total_w * 0.5;
            vz -= total_l * 0.5;
        }
        Vec3::new(vx, h, vz)
    }

    pub fn query_triangles(&self, target_aabb: &Aabb, mut callback: impl FnMut(&Triangle)) {
        self.query_triangles_with_edges(target_aabb, |tri, _| callback(tri));
    }

    pub fn query_triangles_with_edges(
        &self,
        target_aabb: &Aabb,
        mut callback: impl FnMut(&Triangle, u8),
    ) {
        if !self.bounds.intersects(target_aabb) {
            return;
        }
        let total_w = (self.width_samples - 1) as f32 * self.cell_size;
        let total_l = (self.length_samples - 1) as f32 * self.cell_size;
        let offset_x = if self.centered { total_w * 0.5 } else { 0.0 };
        let offset_z = if self.centered { total_l * 0.5 } else { 0.0 };

        let max_i = (self.width_samples - 2) as isize;
        let max_j = (self.length_samples - 2) as isize;

        let i0 = (((target_aabb.min.x + offset_x) / self.cell_size).floor() as isize).clamp(0, max_i)
            as usize;
        let i1 = (((target_aabb.max.x + offset_x) / self.cell_size).floor() as isize).clamp(0, max_i)
            as usize;
        let j0 = (((target_aabb.min.z + offset_z) / self.cell_size).floor() as isize).clamp(0, max_j)
            as usize;
        let j1 = (((target_aabb.max.z + offset_z) / self.cell_size).floor() as isize).clamp(0, max_j)
            as usize;

        let cell_normals = |ci: usize, cj: usize| -> (Option<Vec3>, Option<Vec3>) {
            let v00 = self.get_vertex(ci, cj);
            let v10 = self.get_vertex(ci + 1, cj);
            let v01 = self.get_vertex(ci, cj + 1);
            let v11 = self.get_vertex(ci + 1, cj + 1);
            let n1 = try_normalize_vec3((v01 - v00).cross(v11 - v00));
            let n2 = try_normalize_vec3((v11 - v00).cross(v10 - v00));
            (n1, n2)
        };

        for j in j0..=j1 {
            for i in i0..=i1 {
                let p00 = self.get_vertex(i, j);
                let p10 = self.get_vertex(i + 1, j);
                let p01 = self.get_vertex(i, j + 1);
                let p11 = self.get_vertex(i + 1, j + 1);

                let tri1 = Triangle::new(p00, p01, p11);
                let tri2 = Triangle::new(p00, p11, p10);
                let n1_opt = try_normalize_vec3((p01 - p00).cross(p11 - p00));
                let n2_opt = try_normalize_vec3((p11 - p00).cross(p10 - p00));

                if target_aabb.intersects(&tri1.bounds()) {
                    let mut mask = 0u8;
                    if let Some(n1) = n1_opt {
                        // Edge 01: p00 -> p01 (shared with cell (i-1, j) tri2)
                        if i == 0
                            || cell_normals(i - 1, j)
                                .1
                                .is_none_or(|na| is_convex_dihedral(p00, p01, n1, na))
                        {
                            mask |= ACTIVE_EDGE_01;
                        }
                        // Edge 12: p01 -> p11 (shared with cell (i, j+1) tri2)
                        if j + 1 >= self.length_samples - 1
                            || cell_normals(i, j + 1)
                                .1
                                .is_none_or(|na| is_convex_dihedral(p01, p11, n1, na))
                        {
                            mask |= ACTIVE_EDGE_12;
                        }
                        // Edge 20: p11 -> p00 (diagonal shared with tri2 in same cell)
                        if n2_opt.is_none_or(|na| is_convex_dihedral(p11, p00, n1, na)) {
                            mask |= ACTIVE_EDGE_20;
                        }
                    }
                    callback(&tri1, mask);
                }

                if target_aabb.intersects(&tri2.bounds()) {
                    let mut mask = 0u8;
                    if let Some(n2) = n2_opt {
                        // Edge 01: p00 -> p11 (diagonal shared with tri1)
                        if n1_opt.is_none_or(|na| is_convex_dihedral(p00, p11, n2, na)) {
                            mask |= ACTIVE_EDGE_01;
                        }
                        // Edge 12: p11 -> p10 (shared with cell (i+1, j) tri1)
                        if i + 1 >= self.width_samples - 1
                            || cell_normals(i + 1, j)
                                .0
                                .is_none_or(|na| is_convex_dihedral(p11, p10, n2, na))
                        {
                            mask |= ACTIVE_EDGE_12;
                        }
                        // Edge 20: p10 -> p00 (shared with cell (i, j-1) tri1)
                        if j == 0
                            || cell_normals(i, j - 1)
                                .0
                                .is_none_or(|na| is_convex_dihedral(p10, p00, n2, na))
                        {
                            mask |= ACTIVE_EDGE_20;
                        }
                    }
                    callback(&tri2, mask);
                }
            }
        }
    }
}

/// Child entry inside a `Shape::Compound`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompoundChild {
    pub shape: Box<Shape>,
    pub local_pose: Pose,
}

impl CompoundChild {
    #[must_use]
    pub fn new(shape: Shape, local_pose: Pose) -> Self {
        Self {
            shape: Box::new(shape),
            local_pose,
        }
    }
}

/// Exhaustive collision shape representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Shape {
    Sphere { radius: f32 },
    Box { half_extents: Vec3 },
    Capsule { radius: f32, height: f32 },
    Cylinder { radius: f32, half_height: f32 },
    Cone { radius: f32, height: f32 },
    ConvexHull { vertices: Vec<Vec3> },
    Triangle(Triangle),
    StaticMesh(Arc<StaticMeshData>),
    Heightfield(Arc<HeightfieldData>),
    Compound(Vec<CompoundChild>),
}

impl Shape {
    #[inline]
    #[must_use]
    pub const fn cone_base_y(height: f32) -> f32 {
        -0.25 * height
    }

    #[inline]
    #[must_use]
    pub const fn cone_apex_y(height: f32) -> f32 {
        0.75 * height
    }

    pub fn validate(&self) -> Result<(), PhysicsError> {
        match self {
            Self::Sphere { radius } => {
                if !radius.is_finite() || *radius <= 0.0 {
                    return Err(PhysicsError::DegenerateGeometry);
                }
            }
            Self::Box { half_extents } => {
                if !half_extents.is_finite()
                    || half_extents.x <= 0.0
                    || half_extents.y <= 0.0
                    || half_extents.z <= 0.0
                {
                    return Err(PhysicsError::DegenerateGeometry);
                }
            }
            Self::Capsule { radius, height } => {
                if !radius.is_finite() || !height.is_finite() || *radius <= 0.0 || *height < 0.0 {
                    return Err(PhysicsError::DegenerateGeometry);
                }
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                if !radius.is_finite()
                    || !half_height.is_finite()
                    || *radius <= 0.0
                    || *half_height <= 0.0
                {
                    return Err(PhysicsError::DegenerateGeometry);
                }
            }
            Self::Cone { radius, height } => {
                if !radius.is_finite() || !height.is_finite() || *radius <= 0.0 || *height <= 0.0 {
                    return Err(PhysicsError::DegenerateGeometry);
                }
            }
            Self::ConvexHull { vertices } => {
                if vertices.is_empty() || vertices.iter().any(|v| !v.is_finite()) {
                    return Err(PhysicsError::DegenerateGeometry);
                }
            }
            Self::Triangle(t) => {
                if !t.v0.is_finite() || !t.v1.is_finite() || !t.v2.is_finite() {
                    return Err(PhysicsError::DegenerateGeometry);
                }
            }
            Self::StaticMesh(_) | Self::Heightfield(_) => {}
            Self::Compound(children) => {
                if children.is_empty() {
                    return Err(PhysicsError::DegenerateGeometry);
                }
                for c in children {
                    if !c.local_pose.is_finite() {
                        return Err(PhysicsError::DegenerateGeometry);
                    }
                    c.shape.validate()?;
                }
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn compute_local_aabb(&self) -> Aabb {
        match self {
            Self::Sphere { radius } => Aabb::new(Vec3::splat(-*radius), Vec3::splat(*radius)),
            Self::Box { half_extents } => Aabb::new(-*half_extents, *half_extents),
            Self::Capsule { radius, height } => {
                let r = Vec3::new(*radius, *radius + (*height * 0.5), *radius);
                Aabb::new(-r, r)
            }
            Self::Cylinder {
                radius,
                half_height,
            } => Aabb::new(
                Vec3::new(-*radius, -*half_height, -*radius),
                Vec3::new(*radius, *half_height, *radius),
            ),
            Self::Cone { radius, height } => Aabb::new(
                Vec3::new(-*radius, Self::cone_base_y(*height), -*radius),
                Vec3::new(*radius, Self::cone_apex_y(*height), *radius),
            ),
            Self::ConvexHull { vertices } => {
                if vertices.is_empty() {
                    return Aabb::default();
                }
                let mut min_b = vertices[0];
                let mut max_b = vertices[0];
                for &v in vertices {
                    min_b = min_b.min(v);
                    max_b = max_b.max(v);
                }
                Aabb::new(min_b, max_b)
            }
            Self::Triangle(tri) => tri.bounds(),
            Self::StaticMesh(mesh) => mesh.bounds(),
            Self::Heightfield(hf) => hf.bounds(),
            Self::Compound(children) => {
                if children.is_empty() {
                    return Aabb::default();
                }
                let mut out = Aabb::EMPTY;
                for child in children {
                    let child_aabb = child
                        .shape
                        .compute_local_aabb()
                        .transform_by_pose(&child.local_pose);
                    out.merge(&child_aabb);
                }
                out
            }
        }
    }

    #[must_use]
    pub fn volume_estimate(&self) -> f32 {
        match self {
            Self::Sphere { radius } => (4.0 / 3.0) * PI * radius * radius * radius,
            Self::Box { half_extents } => {
                let size = *half_extents * 2.0;
                size.x * size.y * size.z
            }
            Self::Capsule { radius, height } => {
                PI * radius * radius * height + (4.0 / 3.0) * PI * radius * radius * radius
            }
            Self::Cylinder {
                radius,
                half_height,
            } => PI * radius * radius * (half_height * 2.0),
            Self::Cone { radius, height } => (1.0 / 3.0) * PI * radius * radius * height,
            Self::Heightfield(_) | Self::StaticMesh(_) => 0.0,
            _ => 1.0,
        }
    }

    #[must_use]
    pub fn compute_inertia_tensor(&self, mass: f32) -> Mat3 {
        if !mass.is_finite() || mass <= 0.0 {
            return Mat3::IDENTITY;
        }
        match self {
            Self::Sphere { radius } => {
                let val = (0.4 * mass * radius * radius).max(1e-4);
                Mat3::from_diagonal(Vec3::splat(val))
            }
            Self::Box { half_extents } => {
                let size = *half_extents * 2.0;
                let ix = ((1.0 / 12.0) * mass * (size.y * size.y + size.z * size.z)).max(1e-6);
                let iy = ((1.0 / 12.0) * mass * (size.x * size.x + size.z * size.z)).max(1e-6);
                let iz = ((1.0 / 12.0) * mass * (size.x * size.x + size.y * size.y)).max(1e-6);
                Mat3::from_diagonal(Vec3::new(ix, iy, iz))
            }
            Self::Capsule { radius, height } => {
                let r = *radius;
                let h = *height;
                let cyl_mass = mass * (h / (h + (4.0 / 3.0) * r));
                let cap_mass = mass - cyl_mass;
                let ix = cyl_mass * ((1.0 / 12.0) * h * h + 0.25 * r * r)
                    + cap_mass * (0.4 * r * r + (3.0 / 8.0) * h * r + 0.25 * h * h);
                let iy = 0.5 * cyl_mass * r * r + 0.4 * cap_mass * r * r;
                Mat3::from_diagonal(Vec3::new(ix.max(1e-4), iy.max(1e-4), ix.max(1e-4)))
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let r = *radius;
                let h = half_height * 2.0;
                let mut ixz = (1.0 / 12.0) * mass * (3.0 * r * r + h * h);
                let mut iy = 0.5 * mass * r * r;
                if ixz < 1e-4 {
                    ixz = 1.0;
                }
                if iy < 1e-4 {
                    iy = 1.0;
                }
                Mat3::from_diagonal(Vec3::new(ixz, iy, ixz))
            }
            Self::Cone { radius, height } => {
                let r = *radius;
                let h = *height;
                let mut ixz = (3.0 / 20.0) * mass * (r * r + 0.25 * h * h);
                let mut iy = 0.3 * mass * r * r;
                if ixz < 1e-4 {
                    ixz = 1.0;
                }
                if iy < 1e-4 {
                    iy = 1.0;
                }
                Mat3::from_diagonal(Vec3::new(ixz, iy, ixz))
            }
            Self::Heightfield(_) | Self::StaticMesh(_) => Mat3::IDENTITY,
            Self::Compound(children) => compute_compound_inertia(children, mass),
            _ => {
                let local_aabb = self.compute_local_aabb();
                let size = local_aabb.max - local_aabb.min;
                let ix = ((1.0 / 12.0) * mass * (size.y * size.y + size.z * size.z)).max(1e-4);
                let iy = ((1.0 / 12.0) * mass * (size.x * size.x + size.z * size.z)).max(1e-4);
                let iz = ((1.0 / 12.0) * mass * (size.x * size.x + size.y * size.y)).max(1e-4);
                Mat3::from_diagonal(Vec3::new(ix, iy, iz))
            }
        }
    }

    #[must_use]
    pub fn support_point(&self, pose: &Pose, world_dir: Vec3) -> Vec3 {
        match self {
            Self::Sphere { radius } => {
                let dir_norm = try_normalize_vec3(world_dir).unwrap_or(Vec3::X);
                pose.position + dir_norm * *radius
            }
            Self::Box { half_extents } => {
                let local_dir = pose.orientation.conjugate() * world_dir;
                let local_res = Vec3::new(
                    if local_dir.x >= 0.0 {
                        half_extents.x
                    } else {
                        -half_extents.x
                    },
                    if local_dir.y >= 0.0 {
                        half_extents.y
                    } else {
                        -half_extents.y
                    },
                    if local_dir.z >= 0.0 {
                        half_extents.z
                    } else {
                        -half_extents.z
                    },
                );
                pose.transform_point(local_res)
            }
            Self::Capsule { radius, height } => {
                let local_dir = pose.orientation.conjugate() * world_dir;
                let half_h = *height * 0.5;
                let top = Vec3::new(0.0, half_h, 0.0);
                let bottom = Vec3::new(0.0, -half_h, 0.0);
                let cap_center = if local_dir.dot(top) > local_dir.dot(bottom) {
                    top
                } else {
                    bottom
                };
                let norm_dir = try_normalize_vec3(local_dir).unwrap_or(Vec3::X);
                pose.transform_point(cap_center + norm_dir * *radius)
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let local_dir = pose.orientation.conjugate() * world_dir;
                let y = if local_dir.y >= 0.0 {
                    *half_height
                } else {
                    -*half_height
                };
                let r_xz = (local_dir.x * local_dir.x + local_dir.z * local_dir.z).sqrt();
                let (x, z) = if r_xz > 1e-12 {
                    (*radius * (local_dir.x / r_xz), *radius * (local_dir.z / r_xz))
                } else {
                    (0.0, 0.0)
                };
                pose.transform_point(Vec3::new(x, y, z))
            }
            Self::Cone { radius, height } => {
                let local_dir = pose.orientation.conjugate() * world_dir;
                let apex = Vec3::new(0.0, Self::cone_apex_y(*height), 0.0);
                let r_xz = (local_dir.x * local_dir.x + local_dir.z * local_dir.z).sqrt();
                let (bx, bz) = if r_xz > 1e-12 {
                    (*radius * (local_dir.x / r_xz), *radius * (local_dir.z / r_xz))
                } else {
                    (0.0, 0.0)
                };
                let base_pt = Vec3::new(bx, Self::cone_base_y(*height), bz);
                let local_res = if local_dir.dot(apex) >= local_dir.dot(base_pt) {
                    apex
                } else {
                    base_pt
                };
                pose.transform_point(local_res)
            }
            Self::ConvexHull { vertices } => {
                if vertices.is_empty() {
                    return pose.position;
                }
                let local_dir = pose.orientation.conjugate() * world_dir;
                let mut max_dot = -1e30_f32;
                let mut best = vertices[0];
                for &v in vertices {
                    let d = v.dot(local_dir);
                    if d > max_dot {
                        max_dot = d;
                        best = v;
                    }
                }
                pose.transform_point(best)
            }
            Self::Triangle(tri) => {
                let local_dir = pose.orientation.conjugate() * world_dir;
                let d0 = tri.v0.dot(local_dir);
                let d1 = tri.v1.dot(local_dir);
                let d2 = tri.v2.dot(local_dir);
                let mut best = tri.v0;
                let mut max_d = d0;
                if d1 > max_d {
                    max_d = d1;
                    best = tri.v1;
                }
                if d2 > max_d {
                    best = tri.v2;
                }
                pose.transform_point(best)
            }
            Self::Compound(children) => {
                if children.is_empty() {
                    return pose.position;
                }
                let mut max_d = -1e30_f32;
                let mut best_pt = pose.position;
                for child in children {
                    let child_pose = pose.compose(&child.local_pose);
                    let pt = child.shape.support_point(&child_pose, world_dir);
                    let d = pt.dot(world_dir);
                    if d > max_d {
                        max_d = d;
                        best_pt = pt;
                    }
                }
                best_pt
            }
            Self::StaticMesh(_) | Self::Heightfield(_) => pose.position,
        }
    }

    /// Extracts the supporting face (1-point, 2-vertex segment, or convex CCW polygon)
    /// in world space for the outward direction `world_dir`.
    ///
    /// Used by Sutherland-Hodgman polygon clipping to produce physically exact multi-point
    /// contact manifolds with individual per-point penetration depths and persistent Feature IDs.
    #[must_use]
    pub fn supporting_face(&self, pose: &Pose, world_dir: Vec3) -> SupportingFace {
        let mut face = SupportingFace::default();
        let Some(dir) = try_normalize_vec3(world_dir) else {
            return face;
        };
        let local_dir = pose.orientation.conjugate() * dir;

        match self {
            Self::Sphere { radius } => {
                face.face_id = 1;
                face.push(pose.position + dir * *radius);
            }
            Self::Box { half_extents: h } => {
                let ax = local_dir.x.abs();
                let ay = local_dir.y.abs();
                let az = local_dir.z.abs();
                let (verts, fid) = if ax >= ay && ax >= az {
                    if local_dir.x >= 0.0 {
                        (
                            [
                                Vec3::new(h.x, -h.y, -h.z),
                                Vec3::new(h.x, h.y, -h.z),
                                Vec3::new(h.x, h.y, h.z),
                                Vec3::new(h.x, -h.y, h.z),
                            ],
                            1u32,
                        )
                    } else {
                        (
                            [
                                Vec3::new(-h.x, -h.y, h.z),
                                Vec3::new(-h.x, h.y, h.z),
                                Vec3::new(-h.x, h.y, -h.z),
                                Vec3::new(-h.x, -h.y, -h.z),
                            ],
                            2u32,
                        )
                    }
                } else if ay >= az {
                    if local_dir.y >= 0.0 {
                        (
                            [
                                Vec3::new(-h.x, h.y, h.z),
                                Vec3::new(h.x, h.y, h.z),
                                Vec3::new(h.x, h.y, -h.z),
                                Vec3::new(-h.x, h.y, -h.z),
                            ],
                            3u32,
                        )
                    } else {
                        (
                            [
                                Vec3::new(-h.x, -h.y, -h.z),
                                Vec3::new(h.x, -h.y, -h.z),
                                Vec3::new(h.x, -h.y, h.z),
                                Vec3::new(-h.x, -h.y, h.z),
                            ],
                            4u32,
                        )
                    }
                } else if local_dir.z >= 0.0 {
                    (
                        [
                            Vec3::new(-h.x, -h.y, h.z),
                            Vec3::new(h.x, -h.y, h.z),
                            Vec3::new(h.x, h.y, h.z),
                            Vec3::new(-h.x, h.y, h.z),
                        ],
                        5u32,
                    )
                } else {
                    (
                        [
                            Vec3::new(h.x, -h.y, -h.z),
                            Vec3::new(-h.x, -h.y, -h.z),
                            Vec3::new(-h.x, h.y, -h.z),
                            Vec3::new(h.x, h.y, -h.z),
                        ],
                        6u32,
                    )
                };
                face.face_id = fid;
                for v in verts {
                    face.push(pose.transform_point(v));
                }
            }
            Self::Capsule { radius, height } => {
                let half_h = *height * 0.5;
                if local_dir.y.abs() < 0.25 && half_h > 1e-5 {
                    let radial = try_normalize_vec3(Vec3::new(local_dir.x, 0.0, local_dir.z))
                        .unwrap_or(Vec3::X);
                    face.face_id = 1;
                    face.push(pose.transform_point(Vec3::new(0.0, half_h, 0.0) + radial * *radius));
                    face.push(pose.transform_point(Vec3::new(0.0, -half_h, 0.0) + radial * *radius));
                } else {
                    face.face_id = if local_dir.y >= 0.0 { 2 } else { 3 };
                    face.push(self.support_point(pose, dir));
                }
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                if local_dir.y.abs() > FRAC_1_SQRT_2 {
                    let sign = if local_dir.y >= 0.0 { 1.0 } else { -1.0 };
                    let cap_y = sign * *half_height;
                    face.face_id = if sign > 0.0 { 1 } else { 2 };
                    const RING: usize = 8;
                    for k in 0..RING {
                        // CCW when viewed along outward cap normal (+Y or -Y).
                        let idx = if sign > 0.0 { RING - 1 - k } else { k };
                        let ang = (idx as f32 / RING as f32) * TAU;
                        face.push(pose.transform_point(Vec3::new(
                            ang.cos() * *radius,
                            cap_y,
                            ang.sin() * *radius,
                        )));
                    }
                } else {
                    let radial = try_normalize_vec3(Vec3::new(local_dir.x, 0.0, local_dir.z))
                        .unwrap_or(Vec3::X);
                    face.face_id = 3;
                    face.push(pose.transform_point(Vec3::new(
                        radial.x * *radius,
                        *half_height,
                        radial.z * *radius,
                    )));
                    face.push(pose.transform_point(Vec3::new(
                        radial.x * *radius,
                        -*half_height,
                        radial.z * *radius,
                    )));
                }
            }
            Self::Cone { radius, height } => {
                if local_dir.y < -0.5 {
                    let base_y = Self::cone_base_y(*height);
                    face.face_id = 1;
                    const RING: usize = 8;
                    for k in 0..RING {
                        let ang = (k as f32 / RING as f32) * TAU;
                        face.push(pose.transform_point(Vec3::new(
                            ang.cos() * *radius,
                            base_y,
                            ang.sin() * *radius,
                        )));
                    }
                } else if local_dir.y > 0.75 {
                    face.face_id = 2;
                    face.push(pose.transform_point(Vec3::new(0.0, Self::cone_apex_y(*height), 0.0)));
                } else {
                    let radial = try_normalize_vec3(Vec3::new(local_dir.x, 0.0, local_dir.z))
                        .unwrap_or(Vec3::X);
                    face.face_id = 3;
                    face.push(pose.transform_point(Vec3::new(
                        radial.x * *radius,
                        Self::cone_base_y(*height),
                        radial.z * *radius,
                    )));
                    face.push(pose.transform_point(Vec3::new(0.0, Self::cone_apex_y(*height), 0.0)));
                }
            }
            Self::Triangle(tri) => {
                let v0 = pose.transform_point(tri.v0);
                let v1 = pose.transform_point(tri.v1);
                let v2 = pose.transform_point(tri.v2);
                let tri_n = (v1 - v0).cross(v2 - v0);
                face.face_id = 1;
                if tri_n.dot(dir) >= 0.0 {
                    face.push(v0);
                    face.push(v1);
                    face.push(v2);
                } else {
                    face.push(v0);
                    face.push(v2);
                    face.push(v1);
                }
            }
            Self::ConvexHull { vertices } => {
                if vertices.is_empty() {
                    return face;
                }
                let mut max_proj = -1e30_f32;
                let mut min_proj = 1e30_f32;
                for &v in vertices {
                    let d = v.dot(local_dir);
                    max_proj = max_proj.max(d);
                    min_proj = min_proj.min(d);
                }
                let tol = ((max_proj - min_proj) * 0.01).clamp(1e-4, 0.015);
                let mut coplanar = Vec::new();
                for &v in vertices {
                    if v.dot(local_dir) >= max_proj - tol {
                        coplanar.push(pose.transform_point(v));
                    }
                }
                // Deterministic face_id from quantized local direction.
                let qx = (local_dir.x * 16.0).round() as i32;
                let qy = (local_dir.y * 16.0).round() as i32;
                let qz = (local_dir.z * 16.0).round() as i32;
                face.face_id = ((qx as u32).wrapping_mul(73_856_093)
                    ^ (qy as u32).wrapping_mul(19_349_663)
                    ^ (qz as u32).wrapping_mul(83_492_791))
                    .max(1);

                if coplanar.len() <= 2 {
                    for p in coplanar {
                        face.push(p);
                    }
                } else {
                    // Project onto 2D plane perpendicular to `dir` and compute CCW 2D convex hull.
                    let t1 = if dir.x.abs() >= 0.57735 {
                        Vec3::new(dir.y, -dir.x, 0.0).normalize()
                    } else {
                        Vec3::new(0.0, dir.z, -dir.y).normalize()
                    };
                    let t2 = dir.cross(t1);
                    let mut pts2: Vec<(f32, f32, Vec3)> = coplanar
                        .into_iter()
                        .map(|p| (p.dot(t1), p.dot(t2), p))
                        .collect();
                    pts2.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
                    let cross2 = |o: (f32, f32), a: (f32, f32), b: (f32, f32)| -> f32 {
                        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
                    };
                    let mut hull: Vec<(f32, f32, Vec3)> = Vec::with_capacity(pts2.len() * 2);
                    for &pt in &pts2 {
                        while hull.len() >= 2 {
                            let o = hull[hull.len() - 2];
                            let a = hull[hull.len() - 1];
                            if cross2((o.0, o.1), (a.0, a.1), (pt.0, pt.1)) <= 1e-6 {
                                hull.pop();
                            } else {
                                break;
                            }
                        }
                        hull.push(pt);
                    }
                    let lower_len = hull.len();
                    for &pt in pts2.iter().rev().skip(1) {
                        while hull.len() > lower_len {
                            let o = hull[hull.len() - 2];
                            let a = hull[hull.len() - 1];
                            if cross2((o.0, o.1), (a.0, a.1), (pt.0, pt.1)) <= 1e-6 {
                                hull.pop();
                            } else {
                                break;
                            }
                        }
                        hull.push(pt);
                    }
                    if hull.len() > 1 {
                        hull.pop();
                    }
                    for (_, _, wp) in hull.into_iter().take(MAX_SUPPORTING_FACE_VERTS) {
                        face.push(wp);
                    }
                }
            }
            Self::Compound(_) | Self::StaticMesh(_) | Self::Heightfield(_) => {
                face.face_id = 1;
                face.push(self.support_point(pose, dir));
            }
        }
        face
    }
}

fn compute_compound_inertia(children: &[CompoundChild], total_mass: f32) -> Mat3 {
    if children.is_empty() || total_mass <= 0.0 {
        return Mat3::IDENTITY;
    }

    let mut total_vol = 0.0_f32;
    let mut weighted_sum = Vec3::ZERO;
    let mut volumes = Vec::with_capacity(children.len());
    for child in children {
        let vol = child.shape.volume_estimate();
        volumes.push(vol);
        total_vol += vol;
        weighted_sum += child.local_pose.position * vol;
    }

    let com = if total_vol > 1e-8 {
        weighted_sum / total_vol
    } else {
        Vec3::ZERO
    };

    let mut total_i = Mat3::ZERO;
    for (i, child) in children.iter().enumerate() {
        let m_i = if total_vol > 1e-8 {
            total_mass * (volumes[i] / total_vol)
        } else {
            total_mass / (children.len() as f32)
        };
        let i_local = child.shape.compute_inertia_tensor(m_i);
        let r = child.local_pose.orientation_matrix();
        let i_rot = r * i_local * r.transpose();

        let d = child.local_pose.position - com;
        let parallel_axis = Mat3::from_cols(
            Vec3::new(
                m_i * (d.y * d.y + d.z * d.z),
                -m_i * d.x * d.y,
                -m_i * d.x * d.z,
            ),
            Vec3::new(
                -m_i * d.x * d.y,
                m_i * (d.x * d.x + d.z * d.z),
                -m_i * d.y * d.z,
            ),
            Vec3::new(
                -m_i * d.x * d.z,
                -m_i * d.y * d.z,
                m_i * (d.x * d.x + d.y * d.y),
            ),
        );
        total_i += i_rot + parallel_axis;
    }
    total_i
}
