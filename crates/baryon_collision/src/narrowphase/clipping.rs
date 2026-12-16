// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{NarrowPhase, closest_point_on_segment, closest_points_segments, make_surface_contact};
use crate::manifold::ContactManifold;
use crate::shape::{
	ACTIVE_EDGE_01, ACTIVE_EDGE_12, ACTIVE_EDGE_20, MAX_SUPPORTING_FACE_VERTS, Shape, SupportingFace, Triangle,
};
use baryon_math::{Pose, Vec3, try_normalize_vec3};

/// Context for building a clipped contact manifold between two convex shapes.
#[derive(Debug, Clone, Copy)]
pub struct ClippedManifoldQuery<'a> {
	/// First shape.
	pub shape_a: &'a Shape,
	/// World pose of `shape_a`.
	pub pose_a: &'a Pose,
	/// Second shape.
	pub shape_b: &'a Shape,
	/// World pose of `shape_b`.
	pub pose_b: &'a Pose,
	/// Contact normal pointing from `shape_b` toward `shape_a` (`B -> A`).
	pub normal_b_to_a: Vec3,
	/// Fallback world-space contact position if clipping yields zero candidates.
	pub fallback_point: Vec3,
	/// Fallback penetration depth used for single-point or fallback contacts.
	pub fallback_penetration: f32,
}

pub(super) struct BoxFaceClipInput<'a> {
	pub ext_a: Vec3,
	pub pose_a: &'a Pose,
	pub ext_b: Vec3,
	pub pose_b: &'a Pose,
	pub axes_a: &'a [Vec3; 3],
	pub axes_b: &'a [Vec3; 3],
	pub best_axis: Vec3,
	pub best_axis_index: usize,
}

impl NarrowPhase {
	/// Builds a multi-point contact manifold by extracting supporting faces from both
	/// convex shapes along `normal_b_to_a` and clipping them with Sutherland-Hodgman.
	pub fn build_clipped_manifold(query: ClippedManifoldQuery<'_>, out_manifold: &mut ContactManifold) {
		let Some(normal) = try_normalize_vec3(query.normal_b_to_a) else {
			return;
		};
		let pose_a = query.pose_a;
		let pose_b = query.pose_b;
		let face_a = query.shape_a.supporting_face(pose_a, -normal);
		let face_b = query.shape_b.supporting_face(pose_b, normal);

		if face_a.count < 2 || face_b.count < 2 {
			let fid = ((face_a.face_id as u64) << 32) | ((face_b.face_id as u64) << 16);
			let pen = query.fallback_penetration.max(0.0);
			let contact_pt = if face_a.count == 1 && face_b.count >= 2 {
				face_a.vertices[0] + normal * (pen * 0.5)
			} else if face_b.count == 1 && face_a.count >= 2 {
				face_b.vertices[0] - normal * (pen * 0.5)
			} else if face_a.count == 1 && face_b.count == 1 {
				(face_a.vertices[0] + face_b.vertices[0]) * 0.5
			} else {
				query.fallback_point
			};
			out_manifold.add_contact(make_surface_contact(contact_pt, normal, pen, pose_a, pose_b, fid));
			return;
		}

		if face_a.count == 2 && face_b.count == 2 {
			let a0 = face_a.vertices[0];
			let a1 = face_a.vertices[1];
			let b0 = face_b.vertices[0];
			let b1 = face_b.vertices[1];
			let dir_a = a1 - a0;
			let dir_b = b1 - b0;
			let len_a_sq = dir_a.length_squared();
			let len_b_sq = dir_b.length_squared();

			if len_a_sq > 1e-8 && len_b_sq > 1e-8 {
				let ua = dir_a * len_a_sq.sqrt().recip();
				let ub = dir_b * len_b_sq.sqrt().recip();
				if ua.dot(ub).abs() > 0.96 {
					let t_b0 = (b0 - a0).dot(ua);
					let t_b1 = (b1 - a0).dot(ua);
					let len_a = len_a_sq.sqrt();
					let t_min = t_b0.min(t_b1).max(0.0);
					let t_max = t_b0.max(t_b1).min(len_a);
					if t_max > t_min + 1e-4 {
						let base_fid = ((face_a.face_id as u64) << 32) | ((face_b.face_id as u64) << 16);
						for (idx, t) in [t_min, t_max].into_iter().enumerate() {
							let pa = a0 + ua * t;
							let pb = closest_point_on_segment(b0, b1, pa);
							let pen = (pb - pa).dot(normal).max(0.0);
							let wp = (pa + pb) * 0.5;
							out_manifold.add_contact(make_surface_contact(
								wp,
								normal,
								pen,
								pose_a,
								pose_b,
								base_fid | (idx as u64 + 1),
							));
						}
						return;
					}
				}
			}

			let (pa, pb) = closest_points_segments(a0, a1, b0, b1);
			let pen = (pb - pa).dot(normal).max(query.fallback_penetration);
			let wp = (pa + pb) * 0.5;
			let fid = ((face_a.face_id as u64) << 32) | ((face_b.face_id as u64) << 16) | 1;
			out_manifold.add_contact(make_surface_contact(wp, normal, pen, pose_a, pose_b, fid));
			return;
		}

		let face_normal_a = compute_polygon_normal(&face_a);
		let face_normal_b = compute_polygon_normal(&face_b);

		let a_is_ref = if face_a.count >= 3 && face_b.count >= 3 {
			let align_a = face_normal_a.map_or(0.0, |n| n.dot(-normal).abs());
			let align_b = face_normal_b.map_or(0.0, |n| n.dot(normal).abs());
			align_a >= align_b
		} else {
			face_a.count >= 3
		};

		let (ref_face, inc_face, ref_n_raw) = if a_is_ref {
			(&face_a, &face_b, face_normal_a.unwrap_or(-normal))
		} else {
			(&face_b, &face_a, face_normal_b.unwrap_or(normal))
		};

		let desired_ref_dir = if a_is_ref { -normal } else { normal };
		let ref_n = if ref_n_raw.dot(desired_ref_dir) >= 0.0 {
			ref_n_raw
		} else {
			-ref_n_raw
		};

		let mut ref_centroid = Vec3::ZERO;
		for &rv in ref_face.as_slice() {
			ref_centroid += rv;
		}
		ref_centroid /= ref_face.count as f32;

		let mut buf_a = [Vec3::ZERO; MAX_SUPPORTING_FACE_VERTS * 2];
		let mut ids_a = [0u16; MAX_SUPPORTING_FACE_VERTS * 2];
		let mut clipped_count = inc_face.count.min(buf_a.len());
		for i in 0..clipped_count {
			buf_a[i] = inc_face.vertices[i];
			ids_a[i] = (i as u16) + 1;
		}

		let mut buf_b = [Vec3::ZERO; MAX_SUPPORTING_FACE_VERTS * 2];
		let mut ids_b = [0u16; MAX_SUPPORTING_FACE_VERTS * 2];
		let mut use_a = true;

		for e in 0..ref_face.count {
			if clipped_count == 0 {
				break;
			}
			let v0 = ref_face.vertices[e];
			let v1 = ref_face.vertices[(e + 1) % ref_face.count];
			let edge = v1 - v0;
			let Some(side_inward) = try_normalize_vec3(ref_n.cross(edge)) else {
				continue;
			};
			let plane_n = if (ref_centroid - v0).dot(side_inward) >= 0.0 {
				side_inward
			} else {
				-side_inward
			};
			let plane_d = v0.dot(plane_n);

			let (src_v, src_ids, dst_v, dst_ids) = if use_a {
				(&buf_a[..clipped_count], &ids_a[..clipped_count], &mut buf_b, &mut ids_b)
			} else {
				(&buf_b[..clipped_count], &ids_b[..clipped_count], &mut buf_a, &mut ids_a)
			};

			let mut out_n = 0usize;
			for i in 0..clipped_count {
				let cur = src_v[i];
				let prev = src_v[(i + clipped_count - 1) % clipped_count];
				let cur_id = src_ids[i];
				let d_cur = cur.dot(plane_n) - plane_d;
				let d_prev = prev.dot(plane_n) - plane_d;
				let cur_in = d_cur >= -1e-4;
				let prev_in = d_prev >= -1e-4;

				if cur_in != prev_in {
					let denom = d_prev - d_cur;
					let t = if denom.abs() > 1e-8 {
						(d_prev / denom).clamp(0.0, 1.0)
					} else {
						0.5
					};
					if out_n < dst_v.len() {
						dst_v[out_n] = prev + (cur - prev) * t;
						dst_ids[out_n] = ((e as u16 + 1) << 8) | cur_id;
						out_n += 1;
					}
				}
				if cur_in && out_n < dst_v.len() {
					dst_v[out_n] = cur;
					dst_ids[out_n] = cur_id;
					out_n += 1;
				}
			}
			clipped_count = out_n;
			use_a = !use_a;
		}

		let (clipped, clipped_ids) = if use_a {
			(&buf_a[..clipped_count], &ids_a[..clipped_count])
		} else {
			(&buf_b[..clipped_count], &ids_b[..clipped_count])
		};

		let mut ref_max_d = f32::NEG_INFINITY;
		for &rv in ref_face.as_slice() {
			ref_max_d = ref_max_d.max(rv.dot(ref_n));
		}
		let base_fid = ((face_a.face_id as u64) << 32) | ((face_b.face_id as u64) << 16);
		let mut raw_cands = [RawClipCandidate::default(); MAX_SUPPORTING_FACE_VERTS * 2];
		let mut cand_count = 0usize;

		for i in 0..clipped_count {
			let v = clipped[i];
			let pen = ref_max_d - v.dot(ref_n);
			if pen >= -2e-3 {
				let clamped_pen = pen.max(0.0);
				let wp = v + ref_n * (clamped_pen * 0.5);
				raw_cands[cand_count] = RawClipCandidate {
					world_pos: wp,
					pen: clamped_pen,
					fid: base_fid | (clipped_ids[i] as u64),
				};
				cand_count += 1;
			}
		}

		if cand_count == 0 {
			let pen = query.fallback_penetration.max(0.0);
			let best_inc = inc_face
				.as_slice()
				.iter()
				.copied()
				.min_by(|a, b| a.dot(ref_n).total_cmp(&b.dot(ref_n)));
			let contact_pt = if let Some(v) = best_inc {
				v + ref_n * (pen * 0.5)
			} else {
				query.fallback_point
			};
			out_manifold.add_contact(make_surface_contact(contact_pt, normal, pen, pose_a, pose_b, base_fid));
		} else if out_manifold.contact_count == 0 && cand_count > 4 {
			let selected = select_4_spread_candidates(&raw_cands[..cand_count], normal);
			for idx in selected {
				let c = raw_cands[idx];
				out_manifold.add_contact(make_surface_contact(c.world_pos, normal, c.pen, pose_a, pose_b, c.fid));
			}
		} else {
			for &c in &raw_cands[..cand_count] {
				out_manifold.add_contact(make_surface_contact(c.world_pos, normal, c.pen, pose_a, pose_b, c.fid));
			}
		}
	}

	/// Filters a triangle contact normal using the triangle's precomputed `active_edges` bitmask
	/// (Voronoi-region internal edge filtering) to suppress ghost collisions on flat or concave
	/// mesh/heightfield seams.
	#[must_use]
	pub fn filter_triangle_contact_normal(
		tri: &Triangle,
		pose_tri: &Pose,
		active_edges: u8,
		contact_world_pt: Vec3,
		raw_normal_tri_to_body: Vec3,
	) -> Vec3 {
		let v0 = pose_tri.transform_point(tri.v0);
		let v1 = pose_tri.transform_point(tri.v1);
		let v2 = pose_tri.transform_point(tri.v2);
		let Some(mut face_n) = try_normalize_vec3((v1 - v0).cross(v2 - v0)) else {
			return raw_normal_tri_to_body;
		};
		if face_n.dot(raw_normal_tri_to_body) < 0.0 {
			face_n = -face_n;
		}
		if raw_normal_tri_to_body.dot(face_n) >= 0.999 {
			return face_n;
		}

		let p = contact_world_pt;
		let n01 = (v1 - v0).cross(face_n);
		let n12 = (v2 - v1).cross(face_n);
		let n20 = (v0 - v2).cross(face_n);

		const EDGE_EPS: f32 = -1e-3;
		let near_01 = (p - v0).dot(n01) >= EDGE_EPS;
		let near_12 = (p - v1).dot(n12) >= EDGE_EPS;
		let near_20 = (p - v2).dot(n20) >= EDGE_EPS;

		if !near_01 && !near_12 && !near_20 {
			return face_n;
		}

		let hits_active = (near_01 && (active_edges & ACTIVE_EDGE_01) != 0)
			|| (near_12 && (active_edges & ACTIVE_EDGE_12) != 0)
			|| (near_20 && (active_edges & ACTIVE_EDGE_20) != 0);

		if hits_active { raw_normal_tri_to_body } else { face_n }
	}
}

#[derive(Debug, Clone, Copy, Default)]
struct RawClipCandidate {
	world_pos: Vec3,
	pen: f32,
	fid: u64,
}

fn select_4_spread_candidates(cands: &[RawClipCandidate], normal: Vec3) -> [usize; 4] {
	let n = cands.len();
	let mut i0 = 0usize;
	let mut max_pen = cands[0].pen;
	for (i, c) in cands.iter().enumerate().skip(1) {
		if c.pen > max_pen {
			max_pen = c.pen;
			i0 = i;
		}
	}

	let p0 = cands[i0].world_pos;
	let mut i1 = (i0 + 1) % n;
	let mut max_d2 = -1.0_f32;
	for (i, c) in cands.iter().enumerate() {
		if i == i0 {
			continue;
		}
		let d2 = (c.world_pos - p0).length_squared();
		if d2 > max_d2 {
			max_d2 = d2;
			i1 = i;
		}
	}

	let p1 = cands[i1].world_pos;
	let e01 = p1 - p0;
	let mut i2 = 0usize;
	let mut max_pos_area = -1.0_f32;
	let mut i2_neg = 0usize;
	let mut max_neg_area = -1.0_f32;
	for (i, c) in cands.iter().enumerate() {
		if i == i0 || i == i1 {
			continue;
		}
		let area = (c.world_pos - p0).cross(e01).dot(normal);
		if area > max_pos_area {
			max_pos_area = area;
			i2 = i;
		}
		if -area > max_neg_area {
			max_neg_area = -area;
			i2_neg = i;
		}
	}

	let (pick_2, pick_3_cand) = if max_pos_area >= max_neg_area {
		(i2, (max_neg_area > 1e-6).then_some(i2_neg))
	} else {
		(i2_neg, (max_pos_area > 1e-6).then_some(i2))
	};
	let p2 = cands[pick_2].world_pos;
	let mut i3 = pick_3_cand.unwrap_or(0);
	if pick_3_cand.is_none() || i3 == i0 || i3 == i1 || i3 == pick_2 {
		let mut best_spread = -1.0_f32;
		for (i, c) in cands.iter().enumerate() {
			if i == i0 || i == i1 || i == pick_2 {
				continue;
			}
			let s = (c.world_pos - p0)
				.length_squared()
				.min((c.world_pos - p1).length_squared())
				.min((c.world_pos - p2).length_squared());
			if s > best_spread {
				best_spread = s;
				i3 = i;
			}
		}
	}
	[i0, i1, pick_2, i3]
}

#[derive(Debug, Clone, Copy)]
struct ClipVertex {
	point: Vec3,
}

fn clip_polygon_with_plane(
	in_verts: &[ClipVertex],
	plane_origin: Vec3,
	plane_normal: Vec3,
	out_verts: &mut [ClipVertex; 8],
) -> usize {
	let mut out_count = 0usize;
	let n = in_verts.len();
	if n == 0 {
		return 0;
	}
	for i in 0..n {
		let v1 = in_verts[i];
		let v2 = in_verts[(i + 1) % n];
		let d1 = (v1.point - plane_origin).dot(plane_normal);
		let d2 = (v2.point - plane_origin).dot(plane_normal);

		if d1 <= 0.0 && out_count < 8 {
			out_verts[out_count] = v1;
			out_count += 1;
		}
		if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0)) && out_count < 8 {
			let t = d1 / (d1 - d2);
			out_verts[out_count] = ClipVertex {
				point: v1.point + (v2.point - v1.point) * t,
			};
			out_count += 1;
		}
	}
	out_count
}

#[derive(Debug, Clone, Copy)]
struct BoxCandidate {
	point: Vec3,
	depth: f32,
	u: f32,
	v: f32,
	feature_id: u64,
}

fn select_quadrant_contacts(
	candidates: &[BoxCandidate],
	pose_a: &Pose,
	pose_b: &Pose,
	normal_b_to_a: Vec3,
	out_manifold: &mut ContactManifold,
) {
	if candidates.len() <= 4 {
		for cand in candidates {
			out_manifold.add_contact(make_surface_contact(
				cand.point,
				normal_b_to_a,
				cand.depth,
				pose_a,
				pose_b,
				cand.feature_id,
			));
		}
		return;
	}

	let mut chosen = [usize::MAX; 4];
	let mut chosen_count = 0usize;
	for q in 0..4 {
		let mut max_val = -1e30_f32;
		let mut best_cand: Option<usize> = None;
		for (i, c) in candidates.iter().enumerate() {
			let val = match q {
				0 => c.u + c.v,
				1 => -c.u + c.v,
				2 => -c.u - c.v,
				_ => c.u - c.v,
			};
			if val > max_val {
				max_val = val;
				best_cand = Some(i);
			}
		}
		if let Some(bc) = best_cand
			&& !chosen[..chosen_count].contains(&bc)
		{
			chosen[chosen_count] = bc;
			chosen_count += 1;
		}
	}

	for i in 0..candidates.len() {
		if chosen_count >= 4 {
			break;
		}
		if !chosen[..chosen_count].contains(&i) {
			chosen[chosen_count] = i;
			chosen_count += 1;
		}
	}

	for &idx in &chosen[..chosen_count] {
		let cand = candidates[idx];
		out_manifold.add_contact(make_surface_contact(
			cand.point,
			normal_b_to_a,
			cand.depth,
			pose_a,
			pose_b,
			cand.feature_id,
		));
	}
}

const fn get_box_face_tangents(axis_idx: usize, axes: &[Vec3; 3], ext: Vec3) -> (Vec3, Vec3, f32, f32) {
	match axis_idx {
		0 => (axes[1], axes[2], ext.y, ext.z),
		1 => (axes[0], axes[2], ext.x, ext.z),
		_ => (axes[0], axes[1], ext.x, ext.y),
	}
}

pub(super) fn clip_box_box_faces(input: &BoxFaceClipInput<'_>, out_manifold: &mut ContactManifold) {
	let ref_is_a = input.best_axis_index < 3;
	let (ref_pose, inc_pose, ref_ext, inc_ext, ref_axes, inc_axes) = if ref_is_a {
		(
			input.pose_a,
			input.pose_b,
			input.ext_a,
			input.ext_b,
			input.axes_a,
			input.axes_b,
		)
	} else {
		(
			input.pose_b,
			input.pose_a,
			input.ext_b,
			input.ext_a,
			input.axes_b,
			input.axes_a,
		)
	};

	let mut ref_face_normal = if ref_is_a { -input.best_axis } else { input.best_axis };
	let ref_face_axis_idx = if ref_is_a {
		input.best_axis_index
	} else {
		input.best_axis_index - 3
	};
	let mut ref_axis = ref_axes[ref_face_axis_idx];
	if ref_axis.dot(ref_face_normal) < 0.0 {
		ref_axis = -ref_axis;
	}
	ref_face_normal = ref_axis;

	let mut inc_face_axis_idx = 0usize;
	let mut min_dot = 1e30_f32;
	for (i, &ax) in inc_axes.iter().enumerate() {
		let d1 = ax.dot(ref_face_normal);
		let d2 = (-ax).dot(ref_face_normal);
		if d1 < min_dot {
			min_dot = d1;
			inc_face_axis_idx = i;
		}
		if d2 < min_dot {
			min_dot = d2;
			inc_face_axis_idx = i;
		}
	}
	let mut inc_face_normal = inc_axes[inc_face_axis_idx];
	if inc_face_normal.dot(ref_face_normal) > 0.0 {
		inc_face_normal = -inc_face_normal;
	}

	let (inc_u_axis, inc_v_axis, inc_half_u, inc_half_v) = get_box_face_tangents(inc_face_axis_idx, inc_axes, inc_ext);
	let inc_u = inc_u_axis * inc_half_u;
	let inc_v = inc_v_axis * inc_half_v;
	let inc_dist = inc_ext[inc_face_axis_idx];
	let inc_face_center = inc_pose.position + inc_face_normal * inc_dist;

	let mut poly1 = [ClipVertex { point: Vec3::ZERO }; 8];
	let mut poly2 = [ClipVertex { point: Vec3::ZERO }; 8];
	poly1[0].point = inc_face_center + inc_u + inc_v;
	poly1[1].point = inc_face_center - inc_u + inc_v;
	poly1[2].point = inc_face_center - inc_u - inc_v;
	poly1[3].point = inc_face_center + inc_u - inc_v;
	let mut poly_count = 4usize;

	let (ref_u, ref_v, ref_half_u, ref_half_v) = get_box_face_tangents(ref_face_axis_idx, ref_axes, ref_ext);

	let side_planes = [
		(ref_pose.position + ref_u * ref_half_u, ref_u),
		(ref_pose.position - ref_u * ref_half_u, -ref_u),
		(ref_pose.position + ref_v * ref_half_v, ref_v),
		(ref_pose.position - ref_v * ref_half_v, -ref_v),
	];

	let mut use_poly1 = true;
	for &(origin, normal) in &side_planes {
		if use_poly1 {
			poly_count = clip_polygon_with_plane(&poly1[..poly_count], origin, normal, &mut poly2);
		} else {
			poly_count = clip_polygon_with_plane(&poly2[..poly_count], origin, normal, &mut poly1);
		}
		use_poly1 = !use_poly1;
	}
	let clipped_poly = if use_poly1 {
		&poly1[..poly_count]
	} else {
		&poly2[..poly_count]
	};

	let ref_dist = ref_ext[ref_face_axis_idx];
	let ref_face_center = ref_pose.position + ref_face_normal * ref_dist;

	let mut candidates = [BoxCandidate {
		point: Vec3::ZERO,
		depth: 0.0,
		u: 0.0,
		v: 0.0,
		feature_id: 0,
	}; 8];
	let mut cand_count = 0usize;
	let base_fid = ((input.best_axis_index as u64) << 32) | ((inc_face_axis_idx as u64) << 16);
	for (idx, vert) in clipped_poly.iter().enumerate() {
		let depth = (ref_face_center - vert.point).dot(ref_face_normal);
		if depth >= -0.005 {
			let clamped_depth = depth.max(0.0);
			let world_mid = vert.point + ref_face_normal * (clamped_depth * 0.5);
			let delta = vert.point - ref_face_center;
			candidates[cand_count] = BoxCandidate {
				point: world_mid,
				depth: clamped_depth,
				u: delta.dot(ref_u),
				v: delta.dot(ref_v),
				feature_id: base_fid | ((idx as u64) + 1),
			};
			cand_count += 1;
		}
	}

	select_quadrant_contacts(
		&candidates[..cand_count],
		input.pose_a,
		input.pose_b,
		input.best_axis,
		out_manifold,
	);
}

fn compute_polygon_normal(face: &SupportingFace) -> Option<Vec3> {
	if face.count < 3 {
		return None;
	}
	let mut n = Vec3::ZERO;
	for i in 0..face.count {
		let cur = face.vertices[i];
		let next = face.vertices[(i + 1) % face.count];
		n.x += (cur.y - next.y) * (cur.z + next.z);
		n.y += (cur.z - next.z) * (cur.x + next.x);
		n.z += (cur.x - next.x) * (cur.y + next.y);
	}
	try_normalize_vec3(n)
}

#[cfg(test)]
mod tests {
	use super::*;
	use baryon_core::BodyHandle;
	use baryon_math::Quat;

	#[test]
	fn clipped_manifold_aligned_and_rotated_box_faces() {
		let b = Shape::Box {
			half_extents: Vec3::splat(0.5),
		};
		let pose_b = Pose::from_position(Vec3::ZERO);
		let pose_a = Pose::from_position(Vec3::new(0.0, 0.95, 0.0));
		let mut manifold = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
		manifold.normal = Vec3::Y;

		NarrowPhase::build_clipped_manifold(
			ClippedManifoldQuery {
				shape_a: &b,
				pose_a: &pose_a,
				shape_b: &b,
				pose_b: &pose_b,
				normal_b_to_a: Vec3::Y,
				fallback_point: Vec3::new(0.0, 0.5, 0.0),
				fallback_penetration: 0.05,
			},
			&mut manifold,
		);
		assert_eq!(manifold.contact_count, 4, "aligned stacked boxes should yield 4 contact points");
		for cp in &manifold.contacts[..manifold.contact_count as usize] {
			assert!(cp.world_position.is_finite());
			assert!(cp.penetration >= 0.0 && cp.penetration <= 0.1);
		}

		// 45-degree yaw rotated top box still produces 4 well-spread contact points.
		let pose_rot = Pose::new(Vec3::new(0.0, 0.95, 0.0), Quat::from_rotation_y(core::f32::consts::FRAC_PI_4));
		let mut m_rot = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
		m_rot.normal = Vec3::Y;
		NarrowPhase::build_clipped_manifold(
			ClippedManifoldQuery {
				shape_a: &b,
				pose_a: &pose_rot,
				shape_b: &b,
				pose_b: &pose_b,
				normal_b_to_a: Vec3::Y,
				fallback_point: Vec3::new(0.0, 0.5, 0.0),
				fallback_penetration: 0.05,
			},
			&mut m_rot,
		);
		assert_eq!(m_rot.contact_count, 4);
	}

	#[test]
	fn clipped_manifold_single_point_fallback_and_zero_normal_guard() {
		let sphere = Shape::Sphere { radius: 0.5 };
		let b = Shape::Box {
			half_extents: Vec3::splat(0.5),
		};
		let mut m = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
		m.normal = Vec3::Y;
		NarrowPhase::build_clipped_manifold(
			ClippedManifoldQuery {
				shape_a: &sphere,
				pose_a: &Pose::from_position(Vec3::new(0.0, 0.98, 0.0)),
				shape_b: &b,
				pose_b: &Pose::IDENTITY,
				normal_b_to_a: Vec3::Y,
				fallback_point: Vec3::new(0.0, 0.5, 0.0),
				fallback_penetration: 0.02,
			},
			&mut m,
		);
		assert_eq!(m.contact_count, 1);
		assert!((m.contacts[0].penetration - 0.02).abs() < 1e-4);

		// Zero normal must safely no-op without panicking or inserting NaN.
		let mut m_zero = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
		m_zero.normal = Vec3::Y;
		NarrowPhase::build_clipped_manifold(
			ClippedManifoldQuery {
				shape_a: &b,
				pose_a: &Pose::IDENTITY,
				shape_b: &b,
				pose_b: &Pose::IDENTITY,
				normal_b_to_a: Vec3::ZERO,
				fallback_point: Vec3::ZERO,
				fallback_penetration: 0.1,
			},
			&mut m_zero,
		);
		assert_eq!(m_zero.contact_count, 0);
	}
}
