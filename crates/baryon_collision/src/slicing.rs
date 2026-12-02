// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Deterministic 3D convex polyhedron plane slicing with exact volumetric
//! mass properties (Mirtich signed-tetrahedron integration).

use crate::shape::{CompoundChild, Shape};
use baryon_math::{DMat3, DVec3, Mat3, Plane, Pose, Vec3, try_inverse_mat3, try_normalize_vec3};
use core::f32::consts::{PI, TAU};

/// Geometric safety thresholds used when slicing a [`Shape`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SliceGeometryLimits {
	/// Minimum acceptable piece volume in cubic meters (`>= 0`).
	pub min_volume: f32,
	/// Minimum acceptable piece thickness along the cutting plane normal in meters (`>= 0`).
	pub min_thickness: f32,
}

impl Default for SliceGeometryLimits {
	fn default() -> Self {
		Self {
			min_volume: 1e-5,
			min_thickness: 1e-3,
		}
	}
}

/// One resulting half of a sliced [`Shape`], centered at its true volumetric center of mass.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SlicePiece {
	/// Resulting collision shape, centered at its own center of mass.
	pub shape: Shape,
	/// Offset of this piece's center of mass in the original shape's local space.
	pub local_offset: Vec3,
	/// Exact enclosed volume of this piece in cubic meters.
	pub volume: f32,
	/// Exact 3x3 inertia tensor per unit mass (multiply by piece mass to obtain inertia tensor).
	pub unit_inertia: Mat3,
	/// Triangulated closed surface mesh vertices in this piece's local (CoM-centered) frame.
	pub mesh_vertices: Vec<Vec3>,
	/// Counter-clockwise triangle indices into `mesh_vertices` (length is a multiple of 3).
	pub mesh_indices: Vec<u32>,
}

/// Pair of pieces produced by slicing a [`Shape`] with a plane.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SliceShapesResult {
	/// Half lying on the positive (`signed_distance >= 0`) side of the cutting plane.
	pub positive: SlicePiece,
	/// Half lying on the negative (`signed_distance <= 0`) side of the cutting plane.
	pub negative: SlicePiece,
}

/// Internal convex polyhedron represented as vertices and outward-facing CCW polygon faces.
#[derive(Debug, Clone)]
pub(crate) struct Polyhedron {
	pub(crate) vertices: Vec<Vec3>,
	pub(crate) faces: Vec<Vec<usize>>,
}

/// Result of clipping a convex [`Polyhedron`] against a half-space (`signed_distance <= 0`).
#[derive(Debug, Clone)]
pub(crate) enum HalfspaceClipResult {
	/// Entire polyhedron already lies inside the half-space.
	Unchanged,
	/// Entire polyhedron lies outside the half-space (or clipped result is degenerate).
	Empty,
	/// Polyhedron was clipped and capped cleanly along the plane.
	Clipped(Polyhedron),
}

#[derive(Debug, Clone, Copy)]
struct PolyMassProps {
	volume: f32,
	com: Vec3,
	unit_inertia: Mat3,
}

/// Slices `shape` by `local_plane` (expressed in `shape`'s local coordinate frame).
///
/// Returns `None` if `shape` is non-volumetric (`StaticMesh`, `Heightfield`, `Triangle`),
/// if `local_plane` does not intersect the interior of `shape`, or if either half violates
/// `limits`.
#[must_use]
pub fn slice_shape(shape: &Shape, local_plane: Plane, limits: SliceGeometryLimits) -> Option<SliceShapesResult> {
	let normal = try_normalize_vec3(local_plane.normal)?;
	if !local_plane.distance.is_finite() {
		return None;
	}
	let plane = Plane {
		normal,
		distance: local_plane.distance,
	};
	let min_vol = if limits.min_volume.is_finite() {
		limits.min_volume.max(1e-9)
	} else {
		1e-5
	};
	let min_thick = if limits.min_thickness.is_finite() {
		limits.min_thickness.max(1e-6)
	} else {
		1e-3
	};

	match shape {
		Shape::StaticMesh(_) | Shape::Heightfield(_) | Shape::Triangle(_) => None,
		Shape::Box { half_extents } => slice_box(*half_extents, plane, min_vol, min_thick),
		Shape::Compound(children) => slice_compound(children, plane, min_vol, min_thick),
		_ => {
			let poly = shape_to_polyhedron(shape)?;
			slice_polyhedron(&poly, plane, min_vol, min_thick)
		}
	}
}

fn slice_box(half_extents: Vec3, plane: Plane, min_vol: f32, min_thick: f32) -> Option<SliceShapesResult> {
	if !half_extents.is_finite() || half_extents.x <= 0.0 || half_extents.y <= 0.0 || half_extents.z <= 0.0 {
		return None;
	}

	// Fast path: axis-aligned cut keeps both halves as exact Shape::Box!
	let abs_n = plane.normal.abs();
	let axis = if abs_n.x > 1.0 - 1e-5 {
		Some((0usize, plane.normal.x.signum()))
	} else if abs_n.y > 1.0 - 1e-5 {
		Some((1usize, plane.normal.y.signum()))
	} else if abs_n.z > 1.0 - 1e-5 {
		Some((2usize, plane.normal.z.signum()))
	} else {
		None
	};

	if let Some((ax, sign)) = axis {
		// Plane equation: sign * x_ax + distance = 0 => cut coordinate c = -distance * sign.
		let cut = -plane.distance * sign;
		let he_arr = half_extents.to_array();
		let h = he_arr[ax];
		let len_hi = h - cut;
		let len_lo = cut - (-h);
		if len_hi < min_thick || len_lo < min_thick {
			return None;
		}

		let mut he_hi = he_arr;
		he_hi[ax] = len_hi * 0.5;
		let mut he_lo = he_arr;
		he_lo[ax] = len_lo * 0.5;

		let mut off_hi = [0.0_f32; 3];
		off_hi[ax] = cut + len_hi * 0.5;
		let mut off_lo = [0.0_f32; 3];
		off_lo[ax] = -h + len_lo * 0.5;

		let he_hi_v = Vec3::from_array(he_hi);
		let he_lo_v = Vec3::from_array(he_lo);
		let vol_hi = 8.0 * he_hi_v.x * he_hi_v.y * he_hi_v.z;
		let vol_lo = 8.0 * he_lo_v.x * he_lo_v.y * he_lo_v.z;
		if vol_hi < min_vol || vol_lo < min_vol {
			return None;
		}

		let piece_hi = build_box_piece(he_hi_v, Vec3::from_array(off_hi), vol_hi);
		let piece_lo = build_box_piece(he_lo_v, Vec3::from_array(off_lo), vol_lo);

		return Some(if sign > 0.0 {
			SliceShapesResult {
				positive: piece_hi,
				negative: piece_lo,
			}
		} else {
			SliceShapesResult {
				positive: piece_lo,
				negative: piece_hi,
			}
		});
	}

	let poly = box_polyhedron(half_extents);
	slice_polyhedron(&poly, plane, min_vol, min_thick)
}

fn build_box_piece(half_extents: Vec3, local_offset: Vec3, volume: f32) -> SlicePiece {
	let sx = half_extents.x * 2.0;
	let sy = half_extents.y * 2.0;
	let sz = half_extents.z * 2.0;
	let unit_inertia = Mat3::from_diagonal(Vec3::new(
		((sy * sy + sz * sz) / 12.0).max(1e-7),
		((sx * sx + sz * sz) / 12.0).max(1e-7),
		((sx * sx + sy * sy) / 12.0).max(1e-7),
	));
	let poly = box_polyhedron(half_extents);
	let (mesh_vertices, mesh_indices) = triangulate_polyhedron(&poly);
	SlicePiece {
		shape: Shape::Box { half_extents },
		local_offset,
		volume,
		unit_inertia,
		mesh_vertices,
		mesh_indices,
	}
}

pub(crate) type CompoundSliceEntry = (CompoundChild, f32, Mat3, Vec<Vec3>, Vec<u32>);

fn slice_compound(children: &[CompoundChild], plane: Plane, min_vol: f32, min_thick: f32) -> Option<SliceShapesResult> {
	if children.is_empty() {
		return None;
	}

	let mut pos_entries: Vec<CompoundSliceEntry> = Vec::new();
	let mut neg_entries: Vec<CompoundSliceEntry> = Vec::new();

	for child in children {
		let inv_rot = child.local_pose.orientation.conjugate();
		let n_child = try_normalize_vec3(inv_rot * plane.normal)?;
		let p_parent = -plane.normal * plane.distance;
		let p_child = inv_rot * (p_parent - child.local_pose.position);
		let child_plane = Plane::try_from_point_normal(p_child, n_child)?;

		if let Some(sub) = slice_shape(
			&child.shape,
			child_plane,
			SliceGeometryLimits {
				min_volume: min_vol * 0.25,
				min_thickness: min_thick * 0.5,
			},
		) {
			let pos_pose = Pose::new(
				child.local_pose.transform_point(sub.positive.local_offset),
				child.local_pose.orientation,
			);
			let neg_pose = Pose::new(
				child.local_pose.transform_point(sub.negative.local_offset),
				child.local_pose.orientation,
			);
			pos_entries.push((
				CompoundChild::new(sub.positive.shape, pos_pose),
				sub.positive.volume,
				sub.positive.unit_inertia,
				sub.positive.mesh_vertices,
				sub.positive.mesh_indices,
			));
			neg_entries.push((
				CompoundChild::new(sub.negative.shape, neg_pose),
				sub.negative.volume,
				sub.negative.unit_inertia,
				sub.negative.mesh_vertices,
				sub.negative.mesh_indices,
			));
		} else {
			// Wholly on one side of the plane (classify by transformed AABB center).
			let child_center = child
				.local_pose
				.transform_point(child.shape.compute_local_aabb().center());
			let d = plane.signed_distance(child_center);
			let vol = child.shape.volume_estimate().max(1e-6);
			let unit_i = child.shape.compute_inertia_tensor(1.0);
			let (mv, mi) = shape_to_polyhedron(&child.shape)
				.map(|p| triangulate_polyhedron(&p))
				.unwrap_or_default();
			if d >= 0.0 {
				pos_entries.push((child.clone(), vol, unit_i, mv, mi));
			} else {
				neg_entries.push((child.clone(), vol, unit_i, mv, mi));
			}
		}
	}

	if pos_entries.is_empty() || neg_entries.is_empty() {
		return None;
	}

	let positive = assemble_compound_piece(pos_entries, min_vol)?;
	let negative = assemble_compound_piece(neg_entries, min_vol)?;
	Some(SliceShapesResult { positive, negative })
}

pub(crate) fn assemble_compound_piece(entries: Vec<CompoundSliceEntry>, min_vol: f32) -> Option<SlicePiece> {
	let total_vol: f32 = entries.iter().map(|e| e.1).sum();
	if !total_vol.is_finite() || total_vol < min_vol {
		return None;
	}

	let mut com = Vec3::ZERO;
	for (child, vol, _, _, _) in &entries {
		com += child.local_pose.position * (*vol / total_vol);
	}

	// Single child with identity rotation can be unwrapped directly without an extra Compound layer.
	if entries.len() == 1
		&& entries[0]
			.0
			.local_pose
			.orientation
			.abs_diff_eq(baryon_math::Quat::IDENTITY, 1e-5)
	{
		let (child, vol, unit_i, mv, mi) = entries.into_iter().next()?;
		return Some(SlicePiece {
			shape: child.shape,
			local_offset: child.local_pose.position,
			volume: vol,
			unit_inertia: unit_i,
			mesh_vertices: mv,
			mesh_indices: mi,
		});
	}

	let mut new_children = Vec::with_capacity(entries.len());
	let mut total_unit_i = Mat3::ZERO;
	let mut mesh_vertices = Vec::new();
	let mut mesh_indices = Vec::new();

	for (mut child, vol, unit_i, mv, mi) in entries {
		let rel_pos = child.local_pose.position - com;
		let weight = vol / total_vol;
		let rot = Mat3::from_quat(child.local_pose.orientation);
		let rot_i = rot * unit_i * rot.transpose();
		let r_sq = rel_pos.length_squared();
		let parallel_shift = Mat3::from_cols(
			Vec3::new(
				r_sq - rel_pos.x * rel_pos.x,
				-rel_pos.x * rel_pos.y,
				-rel_pos.x * rel_pos.z,
			),
			Vec3::new(
				-rel_pos.y * rel_pos.x,
				r_sq - rel_pos.y * rel_pos.y,
				-rel_pos.y * rel_pos.z,
			),
			Vec3::new(
				-rel_pos.z * rel_pos.x,
				-rel_pos.z * rel_pos.y,
				r_sq - rel_pos.z * rel_pos.z,
			),
		);
		total_unit_i = total_unit_i + (rot_i + parallel_shift) * weight;

		child.local_pose.position = rel_pos;
		let base = mesh_vertices.len() as u32;
		for v in mv {
			mesh_vertices.push(child.local_pose.transform_point(v));
		}
		for idx in mi {
			mesh_indices.push(base + idx);
		}
		new_children.push(child);
	}

	let safe_unit_i = if try_inverse_mat3(total_unit_i).is_some() {
		total_unit_i
	} else {
		Mat3::from_diagonal(Vec3::splat(1e-4))
	};

	Some(SlicePiece {
		shape: Shape::compound(new_children),
		local_offset: com,
		volume: total_vol,
		unit_inertia: safe_unit_i,
		mesh_vertices,
		mesh_indices,
	})
}

fn slice_polyhedron(poly: &Polyhedron, plane: Plane, min_vol: f32, min_thick: f32) -> Option<SliceShapesResult> {
	if poly.vertices.len() < 4 || poly.faces.len() < 4 {
		return None;
	}

	let mut max_d = -f32::INFINITY;
	let mut min_d = f32::INFINITY;
	for &v in &poly.vertices {
		let d = plane.signed_distance(v);
		max_d = max_d.max(d);
		min_d = min_d.min(d);
	}
	if max_d < min_thick || -min_d < min_thick {
		return None;
	}

	const EPS: f32 = 1e-6;
	let mut pos_poly = Polyhedron {
		vertices: Vec::new(),
		faces: Vec::new(),
	};
	let mut neg_poly = Polyhedron {
		vertices: Vec::new(),
		faces: Vec::new(),
	};
	let mut cap_points: Vec<Vec3> = Vec::new();

	for face in &poly.faces {
		let m = face.len();
		if m < 3 {
			continue;
		}
		let mut pos_face: Vec<Vec3> = Vec::with_capacity(m + 1);
		let mut neg_face: Vec<Vec3> = Vec::with_capacity(m + 1);

		for i in 0..m {
			let a = poly.vertices[face[i]];
			let b = poly.vertices[face[(i + 1) % m]];
			let da = plane.signed_distance(a);
			let db = plane.signed_distance(b);

			if da >= -EPS {
				push_unique_seq(&mut pos_face, a);
			}
			if da <= EPS {
				push_unique_seq(&mut neg_face, a);
			}
			if da.abs() <= EPS {
				push_unique_point(&mut cap_points, a, 1e-5);
			}

			// Edge strictly crosses the plane.
			if (da > EPS && db < -EPS) || (da < -EPS && db > EPS) {
				let t = (da / (da - db)).clamp(0.0, 1.0);
				let inter = a + (b - a) * t;
				push_unique_seq(&mut pos_face, inter);
				push_unique_seq(&mut neg_face, inter);
				push_unique_point(&mut cap_points, inter, 1e-5);
			}
		}

		// Close wrap-around duplicate.
		if pos_face.len() >= 2 && (pos_face[0] - *pos_face.last().unwrap()).length_squared() <= 1e-10 {
			pos_face.pop();
		}
		if neg_face.len() >= 2 && (neg_face[0] - *neg_face.last().unwrap()).length_squared() <= 1e-10 {
			neg_face.pop();
		}

		if pos_face.len() >= 3 {
			add_face_to_poly(&mut pos_poly, &pos_face);
		}
		if neg_face.len() >= 3 {
			add_face_to_poly(&mut neg_poly, &neg_face);
		}
	}

	// Reconstruct the convex cap polygon on the cut plane.
	if cap_points.len() >= 3 {
		let cap_ccw = order_convex_polygon_ccw(&cap_points, plane.normal);
		if cap_ccw.len() >= 3 {
			// For the positive half, the outward normal of the cut face is -plane.normal (CW wrt +normal).
			let mut cap_pos = cap_ccw.clone();
			cap_pos.reverse();
			add_face_to_poly(&mut pos_poly, &cap_pos);
			// For the negative half, the outward normal of the cut face is +plane.normal (CCW wrt +normal).
			add_face_to_poly(&mut neg_poly, &cap_ccw);
		}
	}

	let positive = finalize_poly_piece(&pos_poly, min_vol)?;
	let negative = finalize_poly_piece(&neg_poly, min_vol)?;
	Some(SliceShapesResult { positive, negative })
}

pub(crate) fn clip_polyhedron_halfspace(poly: &Polyhedron, plane: Plane) -> HalfspaceClipResult {
	if poly.vertices.len() < 4 || poly.faces.len() < 4 {
		return HalfspaceClipResult::Empty;
	}

	const EPS: f32 = 1e-6;
	let mut max_d = -f32::INFINITY;
	let mut min_d = f32::INFINITY;
	for &v in &poly.vertices {
		let d = plane.signed_distance(v);
		max_d = max_d.max(d);
		min_d = min_d.min(d);
	}
	if max_d <= EPS {
		return HalfspaceClipResult::Unchanged;
	}
	if min_d >= -EPS {
		return HalfspaceClipResult::Empty;
	}

	let mut neg_poly = Polyhedron {
		vertices: Vec::new(),
		faces: Vec::new(),
	};
	let mut cap_points: Vec<Vec3> = Vec::new();

	for face in &poly.faces {
		let m = face.len();
		if m < 3 {
			continue;
		}
		let mut neg_face: Vec<Vec3> = Vec::with_capacity(m + 1);

		for i in 0..m {
			let a = poly.vertices[face[i]];
			let b = poly.vertices[face[(i + 1) % m]];
			let da = plane.signed_distance(a);
			let db = plane.signed_distance(b);

			if da <= EPS {
				push_unique_seq(&mut neg_face, a);
			}
			if da.abs() <= EPS {
				push_unique_point(&mut cap_points, a, 1e-5);
			}

			// Edge strictly crosses the plane.
			if (da > EPS && db < -EPS) || (da < -EPS && db > EPS) {
				let t = (da / (da - db)).clamp(0.0, 1.0);
				let inter = a + (b - a) * t;
				push_unique_seq(&mut neg_face, inter);
				push_unique_point(&mut cap_points, inter, 1e-5);
			}
		}

		if neg_face.len() >= 2 && (neg_face[0] - *neg_face.last().unwrap()).length_squared() <= 1e-10 {
			neg_face.pop();
		}

		if neg_face.len() >= 3 {
			add_face_to_poly(&mut neg_poly, &neg_face);
		}
	}

	if cap_points.len() >= 3 {
		let cap_ccw = order_convex_polygon_ccw(&cap_points, plane.normal);
		if cap_ccw.len() >= 3 {
			add_face_to_poly(&mut neg_poly, &cap_ccw);
		}
	}

	if neg_poly.vertices.len() < 4 || neg_poly.faces.len() < 4 {
		HalfspaceClipResult::Empty
	} else {
		HalfspaceClipResult::Clipped(neg_poly)
	}
}

pub(crate) fn polyhedron_min_thickness(poly: &Polyhedron) -> f32 {
	if poly.vertices.len() < 4 || poly.faces.is_empty() {
		return 0.0;
	}
	let mut min_span = f32::INFINITY;
	for face in &poly.faces {
		if face.len() < 3 {
			continue;
		}
		let v0 = poly.vertices[face[0]];
		let v1 = poly.vertices[face[1]];
		let v2 = poly.vertices[face[2]];
		let Some(n) = try_normalize_vec3((v1 - v0).cross(v2 - v0)) else {
			continue;
		};
		let mut min_proj = f32::INFINITY;
		let mut max_proj = -f32::INFINITY;
		for &v in &poly.vertices {
			let p = v.dot(n);
			min_proj = min_proj.min(p);
			max_proj = max_proj.max(p);
		}
		min_span = min_span.min(max_proj - min_proj);
	}
	if min_span.is_finite() { min_span } else { 0.0 }
}

pub(crate) fn polyhedron_aabb(poly: &Polyhedron) -> (Vec3, Vec3) {
	let mut min_v = Vec3::splat(f32::INFINITY);
	let mut max_v = Vec3::splat(f32::NEG_INFINITY);
	for &v in &poly.vertices {
		min_v = min_v.min(v);
		max_v = max_v.max(v);
	}
	(min_v, max_v)
}

pub(crate) fn polyhedron_face_planes(poly: &Polyhedron) -> Vec<(Vec3, f32)> {
	let mut planes = Vec::with_capacity(poly.faces.len());
	for face in &poly.faces {
		if face.len() < 3 {
			continue;
		}
		let v0 = poly.vertices[face[0]];
		let v1 = poly.vertices[face[1]];
		let v2 = poly.vertices[face[2]];
		if let Some(n) = try_normalize_vec3((v1 - v0).cross(v2 - v0)) {
			planes.push((n, -n.dot(v0)));
		}
	}
	planes
}

pub(crate) fn polyhedron_contains_point(planes: &[(Vec3, f32)], p: Vec3) -> bool {
	!planes.is_empty() && planes.iter().all(|&(n, d)| n.dot(p) + d <= 1e-5)
}

pub(crate) fn finalize_poly_piece(poly: &Polyhedron, min_vol: f32) -> Option<SlicePiece> {
	let props = compute_polyhedron_mass_props(poly)?;
	if !props.volume.is_finite() || props.volume < min_vol {
		return None;
	}

	let shifted_verts: Vec<Vec3> = poly.vertices.iter().map(|&v| v - props.com).collect();
	let shifted_poly = Polyhedron {
		vertices: shifted_verts.clone(),
		faces: poly.faces.clone(),
	};
	let (mesh_vertices, mesh_indices) = triangulate_polyhedron(&shifted_poly);
	if mesh_indices.len() < 12 {
		return None;
	}

	let shape = Shape::convex_hull(shifted_verts);
	if shape.validate().is_err() {
		return None;
	}

	Some(SlicePiece {
		shape,
		local_offset: props.com,
		volume: props.volume,
		unit_inertia: props.unit_inertia,
		mesh_vertices,
		mesh_indices,
	})
}

/// Exact volumetric volume and center of mass using signed-tetrahedron integration in `f64`.
pub(crate) fn compute_polyhedron_volume_and_com(poly: &Polyhedron) -> Option<(f32, Vec3)> {
	if poly.vertices.len() < 4 || poly.faces.len() < 4 {
		return None;
	}

	let mut ref_pt = DVec3::ZERO;
	for &v in &poly.vertices {
		ref_pt += v.as_dvec3();
	}
	ref_pt /= poly.vertices.len() as f64;

	let mut vol6 = 0.0_f64;
	let mut com_num = DVec3::ZERO;

	for face in &poly.faces {
		if face.len() < 3 {
			continue;
		}
		let v0 = poly.vertices[face[0]].as_dvec3() - ref_pt;
		for k in 1..(face.len() - 1) {
			let v1 = poly.vertices[face[k]].as_dvec3() - ref_pt;
			let v2 = poly.vertices[face[k + 1]].as_dvec3() - ref_pt;

			let det = v0.dot(v1.cross(v2));
			vol6 += det;
			com_num += (v0 + v1 + v2) * det;
		}
	}

	let volume = vol6 / 6.0;
	if !volume.is_finite() || volume <= 1e-12 {
		return None;
	}

	let com = ref_pt + com_num / (4.0 * vol6);
	Some((volume as f32, com.as_vec3()))
}

/// Exact volumetric mass properties using signed-tetrahedron integration (Mirtich / Tonon) in `f64`.
fn compute_polyhedron_mass_props(poly: &Polyhedron) -> Option<PolyMassProps> {
	if poly.vertices.len() < 4 || poly.faces.len() < 4 {
		return None;
	}

	// Use vertex average as an internal reference point to avoid catastrophic cancellation
	// when the polyhedron is far from the origin.
	let mut ref_pt = DVec3::ZERO;
	for &v in &poly.vertices {
		ref_pt += v.as_dvec3();
	}
	ref_pt /= poly.vertices.len() as f64;

	let mut vol6 = 0.0_f64;
	let mut com_num = DVec3::ZERO;
	let mut cov_x = DVec3::ZERO;
	let mut cov_y = DVec3::ZERO;
	let mut cov_z = DVec3::ZERO;

	// Canonical covariance of unit simplex (0,0,0), (1,0,0), (0,1,0), (0,0,1) integrated over tet:
	// int_tet x_i x_j dV = det(J) * C_ij where C_ii = 1/60, C_ij = 1/120 (i != j).
	const C_DIAG: f64 = 1.0 / 60.0;
	const C_OFF: f64 = 1.0 / 120.0;
	let c_canon = DMat3::from_cols(
		DVec3::new(C_DIAG, C_OFF, C_OFF),
		DVec3::new(C_OFF, C_DIAG, C_OFF),
		DVec3::new(C_OFF, C_OFF, C_DIAG),
	);

	for face in &poly.faces {
		if face.len() < 3 {
			continue;
		}
		let v0 = poly.vertices[face[0]].as_dvec3() - ref_pt;
		for k in 1..(face.len() - 1) {
			let v1 = poly.vertices[face[k]].as_dvec3() - ref_pt;
			let v2 = poly.vertices[face[k + 1]].as_dvec3() - ref_pt;

			let det = v0.dot(v1.cross(v2));
			vol6 += det;
			com_num += (v0 + v1 + v2) * det;

			let a = DMat3::from_cols(v0, v1, v2);
			let tet_cov = a * c_canon * a.transpose() * det;
			cov_x += tet_cov.x_axis;
			cov_y += tet_cov.y_axis;
			cov_z += tet_cov.z_axis;
		}
	}

	let volume = vol6 / 6.0;
	if !volume.is_finite() || volume <= 1e-12 {
		return None;
	}

	let com_rel = com_num / (4.0 * vol6);
	let com = ref_pt + com_rel;

	// Shift covariance tensor from ref_pt to com: C_com = C_ref - V * (com_rel * com_rel^T).
	let cov_com = DMat3::from_cols(
		cov_x - com_rel * (com_rel.x * volume),
		cov_y - com_rel * (com_rel.y * volume),
		cov_z - com_rel * (com_rel.z * volume),
	);

	// Unit-mass inertia tensor: I_unit = (tr(C_com) * I - C_com) / volume.
	let trace = cov_com.x_axis.x + cov_com.y_axis.y + cov_com.z_axis.z;
	let i_xx = ((trace - cov_com.x_axis.x) / volume).max(1e-7) as f32;
	let i_yy = ((trace - cov_com.y_axis.y) / volume).max(1e-7) as f32;
	let i_zz = ((trace - cov_com.z_axis.z) / volume).max(1e-7) as f32;
	let i_xy = (-cov_com.x_axis.y / volume) as f32;
	let i_xz = (-cov_com.x_axis.z / volume) as f32;
	let i_yz = (-cov_com.y_axis.z / volume) as f32;

	let unit_inertia = Mat3::from_cols(
		Vec3::new(i_xx, i_xy, i_xz),
		Vec3::new(i_xy, i_yy, i_yz),
		Vec3::new(i_xz, i_yz, i_zz),
	);
	try_inverse_mat3(unit_inertia)?;

	Some(PolyMassProps {
		volume: volume as f32,
		com: com.as_vec3(),
		unit_inertia,
	})
}

fn push_unique_seq(list: &mut Vec<Vec3>, p: Vec3) {
	if list.last().is_none_or(|&prev| (prev - p).length_squared() > 1e-10) {
		list.push(p);
	}
}

fn push_unique_point(list: &mut Vec<Vec3>, p: Vec3, tol: f32) {
	let tol_sq = tol * tol;
	if !list.iter().any(|&q| (q - p).length_squared() <= tol_sq) {
		list.push(p);
	}
}

fn get_or_add_vertex(verts: &mut Vec<Vec3>, p: Vec3) -> usize {
	const WELD_SQ: f32 = 1e-10;
	for (i, &v) in verts.iter().enumerate() {
		if (v - p).length_squared() <= WELD_SQ {
			return i;
		}
	}
	let idx = verts.len();
	verts.push(p);
	idx
}

fn add_face_to_poly(poly: &mut Polyhedron, pts: &[Vec3]) {
	let mut face_idx = Vec::with_capacity(pts.len());
	for &p in pts {
		let idx = get_or_add_vertex(&mut poly.vertices, p);
		if face_idx.last().copied() != Some(idx) {
			face_idx.push(idx);
		}
	}
	if face_idx.len() >= 2 && face_idx[0] == *face_idx.last().unwrap() {
		face_idx.pop();
	}
	if face_idx.len() >= 3 {
		poly.faces.push(face_idx);
	}
}

fn order_convex_polygon_ccw(points: &[Vec3], normal: Vec3) -> Vec<Vec3> {
	let n = points.len();
	if n < 3 {
		return Vec::new();
	}
	let mut centroid = Vec3::ZERO;
	for &p in points {
		centroid += p;
	}
	centroid /= n as f32;

	let (t1, t2) = normal.any_orthonormal_pair();
	let mut angled: Vec<(f32, usize)> = points
		.iter()
		.enumerate()
		.map(|(i, &p)| {
			let d = p - centroid;
			let angle = d.dot(t2).atan2(d.dot(t1));
			(angle, i)
		})
		.collect();
	angled.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
	angled.into_iter().map(|(_, i)| points[i]).collect()
}

fn triangulate_polyhedron(poly: &Polyhedron) -> (Vec<Vec3>, Vec<u32>) {
	let mut indices = Vec::new();
	for face in &poly.faces {
		if face.len() < 3 {
			continue;
		}
		let i0 = face[0] as u32;
		for k in 1..(face.len() - 1) {
			indices.push(i0);
			indices.push(face[k] as u32);
			indices.push(face[k + 1] as u32);
		}
	}
	(poly.vertices.clone(), indices)
}

pub(crate) fn shape_to_polyhedron(shape: &Shape) -> Option<Polyhedron> {
	match shape {
		Shape::Box { half_extents } => Some(box_polyhedron(*half_extents)),
		Shape::ConvexHull { vertices } => build_convex_hull_polyhedron(vertices),
		Shape::Sphere { radius } => Some(sphere_polyhedron(*radius)),
		Shape::Capsule { radius, height } => Some(capsule_polyhedron(*radius, *height)),
		Shape::Cylinder { radius, half_height } => Some(cylinder_polyhedron(*radius, *half_height)),
		Shape::Cone { radius, height } => Some(cone_polyhedron(*radius, *height)),
		Shape::StaticMesh(_) | Shape::Heightfield(_) | Shape::Triangle(_) | Shape::Compound(_) => None,
	}
}

fn box_polyhedron(he: Vec3) -> Polyhedron {
	let x = he.x;
	let y = he.y;
	let z = he.z;
	let vertices = vec![
		Vec3::new(-x, -y, -z), // 0
		Vec3::new(x, -y, -z),  // 1
		Vec3::new(x, y, -z),   // 2
		Vec3::new(-x, y, -z),  // 3
		Vec3::new(-x, -y, z),  // 4
		Vec3::new(x, -y, z),   // 5
		Vec3::new(x, y, z),    // 6
		Vec3::new(-x, y, z),   // 7
	];
	// Outward-facing CCW quads.
	let faces = vec![
		vec![0, 3, 2, 1], // -Z
		vec![4, 5, 6, 7], // +Z
		vec![0, 4, 7, 3], // -X
		vec![1, 2, 6, 5], // +X
		vec![0, 1, 5, 4], // -Y
		vec![3, 7, 6, 2], // +Y
	];
	Polyhedron { vertices, faces }
}

fn cylinder_polyhedron(radius: f32, half_height: f32) -> Polyhedron {
	const SEGMENTS: usize = 16;
	let mut vertices = Vec::with_capacity(SEGMENTS * 2);
	for i in 0..SEGMENTS {
		let a = (i as f32) * (TAU / SEGMENTS as f32);
		let (s, c) = a.sin_cos();
		vertices.push(Vec3::new(radius * c, -half_height, radius * s));
	}
	for i in 0..SEGMENTS {
		let a = (i as f32) * (TAU / SEGMENTS as f32);
		let (s, c) = a.sin_cos();
		vertices.push(Vec3::new(radius * c, half_height, radius * s));
	}

	let mut faces = Vec::with_capacity(SEGMENTS + 2);
	// Bottom cap (-Y outward normal -> CW when viewed from +Y, i.e., 0, 1, 2... in XZ has +Y cross -> wait:
	// v0=(r, -h, 0), v1=(r cos, -h, r sin): (v1-v0)x(v2-v0) has y = (dx1*dz2 - dz1*dx2) < 0?
	// Let's check: (0,0,+1) x (-1,0,0) = (0, -1, 0) = -Y! So 0,1,2,... is outward -Y!
	faces.push((0..SEGMENTS).collect());
	// Top cap (+Y outward normal): reverse order.
	faces.push((0..SEGMENTS).rev().map(|i| SEGMENTS + i).collect());
	// Side quads (outward radial normal):
	for i in 0..SEGMENTS {
		let next = (i + 1) % SEGMENTS;
		faces.push(vec![i, SEGMENTS + i, SEGMENTS + next, next]);
	}
	Polyhedron { vertices, faces }
}

fn cone_polyhedron(radius: f32, height: f32) -> Polyhedron {
	const SEGMENTS: usize = 16;
	let base_y = Shape::cone_base_y(height);
	let apex_y = Shape::cone_apex_y(height);
	let mut vertices = Vec::with_capacity(SEGMENTS + 1);
	for i in 0..SEGMENTS {
		let a = (i as f32) * (TAU / SEGMENTS as f32);
		let (s, c) = a.sin_cos();
		vertices.push(Vec3::new(radius * c, base_y, radius * s));
	}
	let apex_idx = vertices.len();
	vertices.push(Vec3::new(0.0, apex_y, 0.0));

	let mut faces = Vec::with_capacity(SEGMENTS + 1);
	faces.push((0..SEGMENTS).collect()); // Bottom (-Y)
	for i in 0..SEGMENTS {
		let next = (i + 1) % SEGMENTS;
		faces.push(vec![i, apex_idx, next]);
	}
	Polyhedron { vertices, faces }
}

fn sphere_polyhedron(radius: f32) -> Polyhedron {
	// UV sphere with 10 longitudinal segments x 6 latitudinal bands (clean closed convex polyhedron).
	const LON: usize = 10;
	const LAT: usize = 6;
	let mut vertices = Vec::with_capacity(2 + LON * (LAT - 1));
	let south = 0usize;
	vertices.push(Vec3::new(0.0, -radius, 0.0));
	for j in 1..LAT {
		let phi = -PI * 0.5 + PI * (j as f32 / LAT as f32);
		let (sp, cp) = phi.sin_cos();
		for i in 0..LON {
			let theta = TAU * (i as f32 / LON as f32);
			let (st, ct) = theta.sin_cos();
			vertices.push(Vec3::new(radius * cp * ct, radius * sp, radius * cp * st));
		}
	}
	let north = vertices.len();
	vertices.push(Vec3::new(0.0, radius, 0.0));

	let ring = |j: usize, i: usize| 1 + j * LON + (i % LON);
	let mut faces = Vec::new();
	for i in 0..LON {
		let next = (i + 1) % LON;
		faces.push(vec![south, ring(0, i), ring(0, next)]);
	}
	for j in 0..(LAT - 2) {
		for i in 0..LON {
			let next = (i + 1) % LON;
			faces.push(vec![ring(j, i), ring(j + 1, i), ring(j + 1, next), ring(j, next)]);
		}
	}
	let top_ring = LAT - 2;
	for i in 0..LON {
		let next = (i + 1) % LON;
		faces.push(vec![ring(top_ring, i), north, ring(top_ring, next)]);
	}
	Polyhedron { vertices, faces }
}

fn capsule_polyhedron(radius: f32, height: f32) -> Polyhedron {
	if height <= 1e-6 {
		return sphere_polyhedron(radius);
	}
	const LON: usize = 12;
	const HEMI_RINGS: usize = 3;
	let half_h = height * 0.5;
	let mut vertices = Vec::new();
	let south = 0usize;
	vertices.push(Vec3::new(0.0, -(half_h + radius), 0.0));

	// Bottom hemisphere rings (including equator at -half_h)
	for j in 1..=HEMI_RINGS {
		let phi = -PI * 0.5 + (PI * 0.5) * (j as f32 / HEMI_RINGS as f32);
		let (sp, cp) = phi.sin_cos();
		for i in 0..LON {
			let theta = TAU * (i as f32 / LON as f32);
			let (st, ct) = theta.sin_cos();
			vertices.push(Vec3::new(radius * cp * ct, -half_h + radius * sp, radius * cp * st));
		}
	}
	// Top hemisphere rings (starting at equator +half_h)
	for j in 0..HEMI_RINGS {
		let phi = (PI * 0.5) * (j as f32 / HEMI_RINGS as f32);
		let (sp, cp) = phi.sin_cos();
		for i in 0..LON {
			let theta = TAU * (i as f32 / LON as f32);
			let (st, ct) = theta.sin_cos();
			vertices.push(Vec3::new(radius * cp * ct, half_h + radius * sp, radius * cp * st));
		}
	}
	let north = vertices.len();
	vertices.push(Vec3::new(0.0, half_h + radius, 0.0));

	let total_rings = HEMI_RINGS * 2;
	let ring = |j: usize, i: usize| 1 + j * LON + (i % LON);
	let mut faces = Vec::new();
	for i in 0..LON {
		let next = (i + 1) % LON;
		faces.push(vec![south, ring(0, i), ring(0, next)]);
	}
	for j in 0..(total_rings - 1) {
		for i in 0..LON {
			let next = (i + 1) % LON;
			faces.push(vec![ring(j, i), ring(j + 1, i), ring(j + 1, next), ring(j, next)]);
		}
	}
	let top_ring = total_rings - 1;
	for i in 0..LON {
		let next = (i + 1) % LON;
		faces.push(vec![ring(top_ring, i), north, ring(top_ring, next)]);
	}
	Polyhedron { vertices, faces }
}

/// Deterministic `f64` Quickhull-ordered 3D convex hull builder with manifold & Euler guarantees.
fn build_convex_hull_polyhedron(raw_vertices: &[Vec3]) -> Option<Polyhedron> {
	let mut min_v = Vec3::splat(f32::INFINITY);
	let mut max_v = Vec3::splat(f32::NEG_INFINITY);
	for &v in raw_vertices {
		if v.is_finite() {
			min_v = min_v.min(v);
			max_v = max_v.max(v);
		}
	}
	let scale = (max_v - min_v).max_element();
	if !scale.is_finite() || scale <= 1e-5 {
		return None;
	}
	let weld_tol = (scale * 1e-4).max(1e-5);

	let mut pts: Vec<Vec3> = Vec::with_capacity(raw_vertices.len());
	for &v in raw_vertices {
		if v.is_finite() {
			push_unique_point(&mut pts, v, weld_tol);
		}
	}
	if pts.len() < 4 {
		return None;
	}
	let pts64: Vec<DVec3> = pts.iter().map(|v| v.as_dvec3()).collect();
	let scale64 = f64::from(scale);
	let eps_vis = 1e-6 * scale64;

	// 1. Find initial non-degenerate tetrahedron deterministically in f64.
	let mut i0 = 0usize;
	let mut i1 = 0usize;
	for (i, &p) in pts64.iter().enumerate() {
		if p.x < pts64[i0].x || (p.x == pts64[i0].x && p.y < pts64[i0].y) {
			i0 = i;
		}
		if p.x > pts64[i1].x || (p.x == pts64[i1].x && p.y > pts64[i1].y) {
			i1 = i;
		}
	}
	if i0 == i1 {
		i1 = 1;
	}
	let e01 = pts64[i1] - pts64[i0];
	if e01.length_squared() <= 1e-18 * scale64 * scale64 {
		return None;
	}

	let mut i2 = usize::MAX;
	let mut max_line_dist_sq = 0.0_f64;
	for (i, &p) in pts64.iter().enumerate() {
		if i == i0 || i == i1 {
			continue;
		}
		let cross_sq = e01.cross(p - pts64[i0]).length_squared();
		if cross_sq > max_line_dist_sq {
			max_line_dist_sq = cross_sq;
			i2 = i;
		}
	}
	if i2 == usize::MAX || max_line_dist_sq <= 1e-18 * scale64 * scale64 * scale64 * scale64 {
		return None;
	}

	let tri_n = (pts64[i1] - pts64[i0]).cross(pts64[i2] - pts64[i0]).normalize();
	let mut i3 = usize::MAX;
	let mut max_plane_dist = 0.0_f64;
	for (i, &p) in pts64.iter().enumerate() {
		if i == i0 || i == i1 || i == i2 {
			continue;
		}
		let d = (p - pts64[i0]).dot(tri_n).abs();
		if d > max_plane_dist {
			max_plane_dist = d;
			i3 = i;
		}
	}
	if i3 == usize::MAX || max_plane_dist <= 1e-6 * scale64 {
		return None;
	}

	// Orient initial tetrahedron faces strictly outward from interior point `tet_center`.
	let tet_center = (pts64[i0] + pts64[i1] + pts64[i2] + pts64[i3]) * 0.25;
	let make_tri = |a: usize, b: usize, c: usize| -> ([usize; 3], DVec3) {
		let n = (pts64[b] - pts64[a]).cross(pts64[c] - pts64[a]);
		if n.dot(pts64[a] - tet_center) < 0.0 {
			([a, c, b], (-n).normalize())
		} else {
			([a, b, c], n.normalize())
		}
	};

	let mut faces: Vec<([usize; 3], DVec3)> = vec![
		make_tri(i0, i1, i2),
		make_tri(i0, i1, i3),
		make_tri(i1, i2, i3),
		make_tri(i2, i0, i3),
	];

	let mut used = vec![false; pts64.len()];
	used[i0] = true;
	used[i1] = true;
	used[i2] = true;
	used[i3] = true;

	// Euler's formula for a convex simplicial polyhedron: F <= 2*V - 4.
	let max_faces = (pts64.len() * 2).max(8);

	// 2. Quickhull-ordered insertion: always pick the globally furthest outside point first.
	loop {
		let mut best_idx = usize::MAX;
		let mut best_dist = eps_vis;
		for (idx, &p) in pts64.iter().enumerate() {
			if used[idx] {
				continue;
			}
			let mut max_d = 0.0_f64;
			for &([a, _, _], n) in &faces {
				let d = (p - pts64[a]).dot(n);
				if d > max_d {
					max_d = d;
				}
			}
			if max_d > best_dist {
				best_dist = max_d;
				best_idx = idx;
			}
		}
		if best_idx == usize::MAX {
			break;
		}
		used[best_idx] = true;
		let p = pts64[best_idx];

		let mut visible = Vec::new();
		for (fi, &([a, _, _], n)) in faces.iter().enumerate() {
			if (p - pts64[a]).dot(n) > eps_vis * 0.25 {
				visible.push(fi);
			}
		}
		if visible.is_empty() {
			continue;
		}

		// Collect directed edges of visible faces; interior edges cancel with their reverse.
		let mut visible_edges: Vec<(usize, usize)> = Vec::with_capacity(visible.len() * 3);
		for &fi in &visible {
			let [a, b, c] = faces[fi].0;
			visible_edges.push((a, b));
			visible_edges.push((b, c));
			visible_edges.push((c, a));
		}
		let mut horizon: Vec<(usize, usize)> = Vec::new();
		for &(u, v) in &visible_edges {
			if !visible_edges.contains(&(v, u)) {
				horizon.push((u, v));
			}
		}

		// Validate that the horizon forms a proper closed 1-manifold before mutating faces.
		if horizon.len() < 3 || faces.len() - visible.len() + horizon.len() > max_faces {
			continue;
		}
		let mut manifold_ok = true;
		for &(u, v) in &horizon {
			let out_deg = horizon.iter().filter(|&&(a, _)| a == u).count();
			let in_deg = horizon.iter().filter(|&&(_, b)| b == v).count();
			if out_deg != 1 || in_deg != 1 {
				manifold_ok = false;
				break;
			}
		}
		if !manifold_ok {
			continue;
		}

		// Build new candidate triangles and verify every one has a valid outward normal.
		let mut new_faces: Vec<([usize; 3], DVec3)> = Vec::with_capacity(horizon.len());
		let mut all_valid = true;
		for &(u, v) in &horizon {
			let raw_n = (pts64[v] - pts64[u]).cross(p - pts64[u]);
			let len_sq = raw_n.length_squared();
			if len_sq <= 1e-24 * scale64 * scale64 * scale64 * scale64 {
				all_valid = false;
				break;
			}
			let n = raw_n / len_sq.sqrt();
			if n.dot(pts64[u] - tet_center) <= 0.0 {
				all_valid = false;
				break;
			}
			new_faces.push(([u, v, best_idx], n));
		}
		if !all_valid {
			continue;
		}

		for &fi in visible.iter().rev() {
			faces.swap_remove(fi);
		}
		faces.extend(new_faces);
	}

	// Compact only vertices referenced by the final hull faces.
	let mut remap = vec![usize::MAX; pts.len()];
	let mut out_verts = Vec::new();
	let mut out_faces = Vec::with_capacity(faces.len());
	for ([a, b, c], _) in faces {
		let mut f = Vec::with_capacity(3);
		for orig in [a, b, c] {
			if remap[orig] == usize::MAX {
				remap[orig] = out_verts.len();
				out_verts.push(pts[orig]);
			}
			f.push(remap[orig]);
		}
		out_faces.push(f);
	}

	if out_verts.len() < 4 || out_faces.len() < 4 {
		return None;
	}
	Some(Polyhedron {
		vertices: out_verts,
		faces: out_faces,
	})
}
