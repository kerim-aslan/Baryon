// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

mod compound;
mod convex_hull;
mod heightfield;
mod mesh;
mod primitive;

pub use convex_hull::ConvexHullData;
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

	/// Returns the closest point on this triangle to `p`.
	#[must_use]
	pub fn closest_point(&self, p: Vec3) -> Vec3 {
		let a = self.v0;
		let b = self.v1;
		let c = self.v2;

		let ab = b - a;
		let ac = c - a;
		let ap = p - a;

		let d1 = ab.dot(ap);
		let d2 = ac.dot(ap);
		if d1 <= 0.0 && d2 <= 0.0 {
			return a;
		}

		let bp = p - b;
		let d3 = ab.dot(bp);
		let d4 = ac.dot(bp);
		if d3 >= 0.0 && d4 <= d3 {
			return b;
		}

		let vc = d1 * d4 - d3 * d2;
		if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
			let denom = d1 - d3;
			let v = if denom > 1e-20 { d1 / denom } else { 0.0 };
			return a + ab * v;
		}

		let cp = p - c;
		let d5 = ab.dot(cp);
		let d6 = ac.dot(cp);
		if d6 >= 0.0 && d5 <= d6 {
			return c;
		}

		let vb = d5 * d2 - d1 * d6;
		if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
			let denom = d2 - d6;
			let w = if denom > 1e-20 { d2 / denom } else { 0.0 };
			return a + ac * w;
		}

		let va = d3 * d6 - d5 * d4;
		if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
			let denom = (d4 - d3) + (d5 - d6);
			let w = if denom > 1e-20 { (d4 - d3) / denom } else { 0.0 };
			return b + (c - b) * w;
		}

		let denom_sum = va + vb + vc;
		if denom_sum.abs() <= 1e-20 {
			let closest_on_seg = |s0: Vec3, s1: Vec3| -> Vec3 {
				let d = s1 - s0;
				let l2 = d.length_squared();
				if l2 <= 1e-20 {
					s0
				} else {
					s0 + d * ((p - s0).dot(d) / l2).clamp(0.0, 1.0)
				}
			};
			let q0 = closest_on_seg(a, b);
			let q1 = closest_on_seg(b, c);
			let q2 = closest_on_seg(c, a);
			let d0 = (p - q0).length_squared();
			let d1_sq = (p - q1).length_squared();
			let d2_sq = (p - q2).length_squared();
			return if d0 <= d1_sq && d0 <= d2_sq {
				q0
			} else if d1_sq <= d2_sq {
				q1
			} else {
				q2
			};
		}

		let denom = 1.0 / denom_sum;
		let v = vb * denom;
		let w = vc * denom;
		a + ab * v + ac * w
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
	/// Convex polyhedron with precomputed B-rep, SIMD SoA vertices, and CSR adjacency.
	ConvexHull(Arc<ConvexHullData>),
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
	/// Constructs a shared `ConvexHull` shape with precomputed B-rep and SIMD data from a `Vec<Vec3>`, slice, or `Arc<[Vec3]>`.
	#[must_use]
	pub fn convex_hull(vertices: impl Into<Arc<[Vec3]>>) -> Self {
		Self::ConvexHull(Arc::new(ConvexHullData::new(vertices)))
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
