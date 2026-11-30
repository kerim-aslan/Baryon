// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

mod compound;
mod convex_hull;
mod heightfield;
mod mesh;
mod primitive;

pub use heightfield::HeightfieldData;
pub use mesh::StaticMeshData;

use baryon_core::PhysicsError;
use baryon_math::{Aabb, Pose, Vec3};
use std::sync::Arc;

/// Active-edge bitmask for triangle edge `(v0 -> v1)`.
pub const ACTIVE_EDGE_01: u8 = 0b001;
/// Active-edge bitmask for triangle edge `(v1 -> v2)`.
pub const ACTIVE_EDGE_12: u8 = 0b010;
/// Active-edge bitmask for triangle edge `(v2 -> v0)`.
pub const ACTIVE_EDGE_20: u8 = 0b100;
/// Active-edge bitmask with all three triangle edges marked active.
pub const ACTIVE_EDGES_ALL: u8 = 0b111;

/// Maximum vertices in a stack-allocated supporting face polygon.
pub const MAX_SUPPORTING_FACE_VERTS: usize = 16;

/// Stack-allocated supporting face (point, segment, or convex CCW polygon) in world space.
#[derive(Debug, Clone, Copy)]
pub struct SupportingFace {
	/// World-space face vertices (`[..count]` are valid).
	pub vertices: [Vec3; MAX_SUPPORTING_FACE_VERTS],
	/// Number of valid vertices in `vertices`.
	pub count: usize,
	/// Deterministic local geometric face identifier for manifold warm-starting.
	pub face_id: u32,
}

impl Default for SupportingFace {
	#[inline]
	fn default() -> Self {
		Self {
			vertices: [Vec3::ZERO; MAX_SUPPORTING_FACE_VERTS],
			count: 0,
			face_id: 0,
		}
	}
}

impl SupportingFace {
	/// Returns a slice of the valid face vertices.
	#[inline]
	#[must_use]
	pub fn as_slice(&self) -> &[Vec3] {
		&self.vertices[..self.count]
	}

	/// Appends a vertex if capacity (`MAX_SUPPORTING_FACE_VERTS`) allows.
	#[inline]
	pub fn push(&mut self, v: Vec3) {
		if self.count < MAX_SUPPORTING_FACE_VERTS {
			self.vertices[self.count] = v;
			self.count += 1;
		}
	}
}

/// Triangle primitive in local coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Triangle {
	/// First vertex.
	pub v0: Vec3,
	/// Second vertex.
	pub v1: Vec3,
	/// Third vertex.
	pub v2: Vec3,
}

impl Triangle {
	/// Constructs a triangle from three vertices `(v0, v1, v2)`.
	#[inline]
	#[must_use]
	pub const fn new(v0: Vec3, v1: Vec3, v2: Vec3) -> Self {
		Self { v0, v1, v2 }
	}

	/// Returns the local AABB enclosing this triangle.
	#[inline]
	#[must_use]
	pub fn bounds(&self) -> Aabb {
		Aabb::new(self.v0.min(self.v1).min(self.v2), self.v0.max(self.v1).max(self.v2))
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
	n_adj.dot(outward_unit) > 0.0175
}

/// Child entry inside a [`Shape::Compound`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CompoundChild {
	/// Child collision shape.
	pub shape: Shape,
	/// Child transform relative to the parent compound body.
	pub local_pose: Pose,
}

impl CompoundChild {
	/// Creates a new compound child with `shape` placed at `local_pose`.
	#[must_use]
	pub const fn new(shape: Shape, local_pose: Pose) -> Self {
		Self { shape, local_pose }
	}
}

/// Exhaustive collision shape representation with O(1) shared immutable data for
/// hulls, compounds, static meshes, and heightfields.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Shape {
	/// Sphere defined by `radius`.
	Sphere {
		/// Sphere radius (meters).
		radius: f32,
	},
	/// Axis-aligned box centered at origin with `half_extents`.
	Box {
		/// Half-extents along local X, Y, Z axes (meters).
		half_extents: Vec3,
	},
	/// Y-aligned capsule with hemispherical caps of `radius` and cylinder shaft `height`.
	Capsule {
		/// Cap and shaft radius (meters).
		radius: f32,
		/// Distance between hemisphere centers (meters).
		height: f32,
	},
	/// Y-aligned cylinder with `radius` and `half_height`.
	Cylinder {
		/// Cylinder radius (meters).
		radius: f32,
		/// Half-height along local Y (meters).
		half_height: f32,
	},
	/// Y-aligned cone centered at its center of mass (`base_y = -0.25*h`, `apex_y = 0.75*h`).
	Cone {
		/// Base radius (meters).
		radius: f32,
		/// Total height along local Y (meters).
		height: f32,
	},
	/// Convex polyhedron defined by shared vertex slice.
	ConvexHull {
		/// Shared convex hull vertices in local space.
		vertices: Arc<[Vec3]>,
	},
	/// Single triangle primitive.
	Triangle(Triangle),
	/// Shared static triangle mesh with SAH BVH acceleration.
	StaticMesh(Arc<StaticMeshData>),
	/// Shared grid heightfield terrain.
	Heightfield(Arc<HeightfieldData>),
	/// Shared hierarchical compound of child shapes.
	Compound(Arc<[CompoundChild]>),
}

impl Shape {
	/// Constructs a shared `ConvexHull` shape in O(1) from a `Vec<Vec3>`, slice, or `Arc<[Vec3]>`.
	#[must_use]
	pub fn convex_hull(vertices: impl Into<Arc<[Vec3]>>) -> Self {
		Self::ConvexHull {
			vertices: vertices.into(),
		}
	}

	/// Constructs a shared `Compound` shape in O(1) from a `Vec<CompoundChild>`, slice, or `Arc<[CompoundChild]>`.
	#[must_use]
	pub fn compound(children: impl Into<Arc<[CompoundChild]>>) -> Self {
		Self::Compound(children.into())
	}

	/// Validates shape parameters and nested children.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::DegenerateGeometry`] if dimensions are non-positive,
	/// non-finite, or a hull/compound is empty.
	pub fn validate(&self) -> Result<(), PhysicsError> {
		primitive::validate_shape(self)
	}
}
