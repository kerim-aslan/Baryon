mod geometry;
mod heightfield;
mod mesh;

pub use heightfield::HeightfieldData;
pub use mesh::StaticMeshData;

use crate::aabb::Aabb;
use baryon_core::Pose;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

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

/// Determines whether edge `(v_start -> v_end)` of a triangle with outward unit normal `n_self`
/// forms a convex ridge with an adjacent triangle whose unit normal is `n_adj`.
#[inline]
pub(super) fn is_convex_dihedral(v_start: Vec3, v_end: Vec3, n_self: Vec3, n_adj: Vec3) -> bool {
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
