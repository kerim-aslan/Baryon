// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{CollisionInfo, NarrowPhase, Simplex};
use crate::shape::Shape;
use baryon_math::{Pose, Vec3, try_normalize_vec3};

impl NarrowPhase {
	/// Boolean GJK intersection test returning a witness-carrying [`Simplex`] on overlap.
	#[must_use]
	pub fn gjk(shape_a: &Shape, pose_a: &Pose, shape_b: &Shape, pose_b: &Pose) -> Option<Simplex> {
		let mut direction = pose_b.position - pose_a.position;
		if direction.length_squared() < 1e-4 {
			direction = Vec3::X;
		}
		let mut simplex = Simplex::new();
		let sup_a = shape_a.support_point(pose_a, direction);
		let sup_b = shape_b.support_point(pose_b, -direction);
		let support = sup_a - sup_b;

		simplex.push_front_witness(support, sup_a, sup_b);
		direction = -support;

		for _ in 0..64 {
			let sa = shape_a.support_point(pose_a, direction);
			let sb = shape_b.support_point(pose_b, -direction);
			let sup = sa - sb;
			if sup.dot(direction) < -1e-5 {
				return None;
			}
			simplex.push_front_witness(sup, sa, sb);
			if handle_simplex(&mut simplex, &mut direction) {
				return Some(simplex);
			}
		}
		None
	}

	/// Computes closest distance and world witness points `(distance, pt_a, pt_b)` via GJK.
	#[must_use]
	pub fn gjk_distance(shape_a: &Shape, pose_a: &Pose, shape_b: &Shape, pose_b: &Pose) -> (f32, Vec3, Vec3) {
		gjk_distance_impl(shape_a, pose_a, shape_b, pose_b)
	}

	/// Expanding Polytope Algorithm returning collision normal pointing **`A -> B`**.
	#[must_use]
	pub fn epa(simplex: &Simplex, shape_a: &Shape, pose_a: &Pose, shape_b: &Shape, pose_b: &Pose) -> CollisionInfo {
		let mut vertices = Vec::with_capacity(64);
		build_initial_epa_vertices(simplex, shape_a, pose_a, shape_b, pose_b, &mut vertices);

		let interior_centroid =
			(vertices[0].minkowski + vertices[1].minkowski + vertices[2].minkowski + vertices[3].minkowski) * 0.25;

		let mut faces = Vec::with_capacity(128);
		faces.push(make_epa_face(&vertices, 0, 1, 2, interior_centroid));
		faces.push(make_epa_face(&vertices, 0, 2, 3, interior_centroid));
		faces.push(make_epa_face(&vertices, 0, 3, 1, interior_centroid));
		faces.push(make_epa_face(&vertices, 1, 3, 2, interior_centroid));

		let closest_face = expand_epa_polytope(
			shape_a,
			pose_a,
			shape_b,
			pose_b,
			interior_centroid,
			&mut vertices,
			&mut faces,
		);
		compute_epa_contact_info(&closest_face, &vertices, shape_a, pose_a, shape_b, pose_b)
	}
}

#[derive(Debug, Clone, Copy)]
struct GjkWitness {
	w: Vec3,
	sup_a: Vec3,
	sup_b: Vec3,
}

fn compute_support(shape_a: &Shape, pose_a: &Pose, shape_b: &Shape, pose_b: &Pose, dir: Vec3) -> GjkWitness {
	let sup_a = shape_a.support_point(pose_a, dir);
	let sup_b = shape_b.support_point(pose_b, -dir);
	GjkWitness {
		w: sup_a - sup_b,
		sup_a,
		sup_b,
	}
}

fn closest_point_on_segment_to_origin(a: Vec3, b: Vec3) -> (Vec3, f32, f32) {
	let ab = b - a;
	let denom = ab.length_squared();
	if denom < 1e-20 {
		return (a, 1.0, 0.0);
	}
	let t = (-a.dot(ab) / denom).clamp(0.0, 1.0);
	(a + ab * t, 1.0 - t, t)
}

fn closest_point_on_triangle_to_origin(a: Vec3, b: Vec3, c: Vec3) -> (Vec3, f32, f32, f32) {
	let ab = b - a;
	let ac = c - a;
	let ap = -a;
	let dot64 = |u: Vec3, v: Vec3| -> f64 {
		(u.x as f64) * (v.x as f64) + (u.y as f64) * (v.y as f64) + (u.z as f64) * (v.z as f64)
	};
	let d1 = dot64(ab, ap);
	let d2 = dot64(ac, ap);
	if d1 <= 0.0 && d2 <= 0.0 {
		return (a, 1.0, 0.0, 0.0);
	}

	let bp = -b;
	let d3 = dot64(ab, bp);
	let d4 = dot64(ac, bp);
	if d3 >= 0.0 && d4 <= d3 {
		return (b, 0.0, 1.0, 0.0);
	}

	let vc = d1 * d4 - d3 * d2;
	if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
		let denom = d1 - d3;
		let t = if denom > 1e-20 { (d1 / denom) as f32 } else { 0.0 };
		return (a + ab * t, 1.0 - t, t, 0.0);
	}

	let cp = -c;
	let d5 = dot64(ab, cp);
	let d6 = dot64(ac, cp);
	if d6 >= 0.0 && d5 <= d6 {
		return (c, 0.0, 0.0, 1.0);
	}

	let vb = d5 * d2 - d1 * d6;
	if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
		let denom = d2 - d6;
		let t = if denom > 1e-20 { (d2 / denom) as f32 } else { 0.0 };
		return (a + ac * t, 1.0 - t, 0.0, t);
	}

	let va = d3 * d6 - d5 * d4;
	if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
		let denom = (d4 - d3) + (d5 - d6);
		let t = if denom > 1e-20 { ((d4 - d3) / denom) as f32 } else { 0.0 };
		return (b + (c - b) * t, 0.0, 1.0 - t, t);
	}

	let denom = va + vb + vc;
	if denom.abs() < 1e-20 {
		let third = 1.0 / 3.0;
		return ((a + b + c) * third, third, third, third);
	}
	let rv = (vb / denom) as f32;
	let rw = (vc / denom) as f32;
	let ru = 1.0 - rv - rw;
	(a + ab * rv + ac * rw, ru, rv, rw)
}

fn origin_inside_tetrahedron(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> bool {
	let mut n0 = (b - a).cross(c - a);
	if n0.dot(d - a) > 0.0 {
		n0 = -n0;
	}
	if n0.dot(-a) > 0.0 {
		return false;
	}
	let mut n1 = (c - a).cross(d - a);
	if n1.dot(b - a) > 0.0 {
		n1 = -n1;
	}
	if n1.dot(-a) > 0.0 {
		return false;
	}
	let mut n2 = (d - a).cross(b - a);
	if n2.dot(c - a) > 0.0 {
		n2 = -n2;
	}
	if n2.dot(-a) > 0.0 {
		return false;
	}
	let mut n3 = (d - b).cross(c - b);
	if n3.dot(a - b) > 0.0 {
		n3 = -n3;
	}
	n3.dot(-b) <= 0.0
}

fn closest_point_on_tetrahedron_to_origin(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> (Vec3, f32, f32, f32, f32) {
	if origin_inside_tetrahedron(a, b, c, d) {
		return (Vec3::ZERO, 0.25, 0.25, 0.25, 0.25);
	}
	let mut best_dist_sq = 1e30_f32;
	let mut best = Vec3::ZERO;
	let (mut u, mut v, mut w, mut x) = (1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);

	let triangles = [
		(a, b, c, [true, true, true, false]),
		(a, b, d, [true, true, false, true]),
		(a, c, d, [true, false, true, true]),
		(b, c, d, [false, true, true, true]),
	];
	for (p0, p1, p2, mask) in triangles {
		let (p, bu, bv, bw) = closest_point_on_triangle_to_origin(p0, p1, p2);
		let dsq = p.length_squared();
		if dsq < best_dist_sq {
			best_dist_sq = dsq;
			best = p;
			let vals = [bu, bv, bw];
			let mut vi = 0;
			let mut res = [0.0_f32; 4];
			for idx in 0..4 {
				if mask[idx] {
					res[idx] = vals[vi];
					vi += 1;
				}
			}
			u = res[0];
			v = res[1];
			w = res[2];
			x = res[3];
		}
	}

	let edges = [
		(a, b, 0, 1),
		(a, c, 0, 2),
		(a, d, 0, 3),
		(b, c, 1, 2),
		(b, d, 1, 3),
		(c, d, 2, 3),
	];
	for (p0, p1, i0, i1) in edges {
		let (pe, eu, ev) = closest_point_on_segment_to_origin(p0, p1);
		let dsq = pe.length_squared();
		if dsq < best_dist_sq {
			best_dist_sq = dsq;
			best = pe;
			let mut res = [0.0_f32; 4];
			res[i0] = eu;
			res[i1] = ev;
			u = res[0];
			v = res[1];
			w = res[2];
			x = res[3];
		}
	}

	(best, u, v, w, x)
}

fn gjk_distance_impl(shape_a: &Shape, pose_a: &Pose, shape_b: &Shape, pose_b: &Pose) -> (f32, Vec3, Vec3) {
	// Exact analytical fast-paths for Sphere vs Sphere and Sphere vs Box (avoids GJK simplex cancellation on high-aspect boxes).
	match (shape_a, shape_b) {
		(Shape::Sphere { radius: ra }, Shape::Sphere { radius: rb }) => {
			let diff = pose_a.position - pose_b.position;
			let d = diff.length();
			let sep = (d - (ra + rb)).max(0.0);
			let n = if d > 1e-8 { diff / d } else { Vec3::Y };
			return (sep, pose_a.position - n * *ra, pose_b.position + n * *rb);
		}
		(Shape::Sphere { radius }, Shape::Box { half_extents }) => {
			let rel = pose_b.orientation.inverse() * (pose_a.position - pose_b.position);
			let clamped = rel.clamp(-*half_extents, *half_extents);
			let closest_b = pose_b.position + pose_b.orientation * clamped;
			let diff = pose_a.position - closest_b;
			let d = diff.length();
			let sep = (d - *radius).max(0.0);
			let n = if d > 1e-8 { diff / d } else { Vec3::Y };
			return (sep, pose_a.position - n * *radius, closest_b);
		}
		(Shape::Box { half_extents }, Shape::Sphere { radius }) => {
			let rel = pose_a.orientation.inverse() * (pose_b.position - pose_a.position);
			let clamped = rel.clamp(-*half_extents, *half_extents);
			let closest_a = pose_a.position + pose_a.orientation * clamped;
			let diff = closest_a - pose_b.position;
			let d = diff.length();
			let sep = (d - *radius).max(0.0);
			let n = if d > 1e-8 { diff / d } else { Vec3::Y };
			return (sep, closest_a, pose_b.position + n * *radius);
		}
		// SAT-based Box vs Box: iterative GJK diverges on high-aspect-ratio rotated boxes
		// because the initial simplex vertex lands on a far corner of the Minkowski difference,
		// producing large-magnitude coordinates that cause catastrophic cancellation.
		(Shape::Box { half_extents: ext_a }, Shape::Box { half_extents: ext_b }) => {
			let axes_a = [
				pose_a.orientation * Vec3::X,
				pose_a.orientation * Vec3::Y,
				pose_a.orientation * Vec3::Z,
			];
			let axes_b = [
				pose_b.orientation * Vec3::X,
				pose_b.orientation * Vec3::Y,
				pose_b.orientation * Vec3::Z,
			];
			let d = pose_a.position - pose_b.position;
			let candidates = [
				axes_a[0],
				axes_a[1],
				axes_a[2],
				axes_b[0],
				axes_b[1],
				axes_b[2],
				axes_a[0].cross(axes_b[0]),
				axes_a[0].cross(axes_b[1]),
				axes_a[0].cross(axes_b[2]),
				axes_a[1].cross(axes_b[0]),
				axes_a[1].cross(axes_b[1]),
				axes_a[1].cross(axes_b[2]),
				axes_a[2].cross(axes_b[0]),
				axes_a[2].cross(axes_b[1]),
				axes_a[2].cross(axes_b[2]),
			];
			let mut best_sep = f32::NEG_INFINITY;
			let mut best_l = Vec3::Y;
			for raw in candidates {
				let len_sq = raw.length_squared();
				if len_sq < 1e-6 {
					continue;
				}
				let mut l = raw / len_sq.sqrt();
				if d.dot(l) < 0.0 {
					l = -l;
				}
				let ra = ext_a.x * axes_a[0].dot(l).abs()
					+ ext_a.y * axes_a[1].dot(l).abs()
					+ ext_a.z * axes_a[2].dot(l).abs();
				let rb = ext_b.x * axes_b[0].dot(l).abs()
					+ ext_b.y * axes_b[1].dot(l).abs()
					+ ext_b.z * axes_b[2].dot(l).abs();
				let sep = d.dot(l) - (ra + rb);
				if sep > best_sep {
					best_sep = sep;
					best_l = l;
				}
			}
			// Compute surface witness points from best_l (valid for both separated and
			// penetrating cases). When penetrating, CCD needs a real normal (p_a − p_b)
			// to compute closing velocity — returning body centers gives a degenerate normal.
			let p_a = Shape::Box { half_extents: *ext_a }.support_point(pose_a, -best_l);
			let rel_b = pose_b.orientation.inverse() * (p_a - pose_b.position);
			let p_b = pose_b.position + pose_b.orientation * rel_b.clamp(-*ext_b, *ext_b);
			return (best_sep.max(0.0), p_a, p_b);
		}
		_ => {}
	}

	let mut simplex = [GjkWitness {
		w: Vec3::ZERO,
		sup_a: Vec3::ZERO,
		sup_b: Vec3::ZERO,
	}; 4];

	let init_dir = try_normalize_vec3(pose_a.position - pose_b.position).unwrap_or(Vec3::X);
	simplex[0] = compute_support(shape_a, pose_a, shape_b, pose_b, init_dir);
	let mut n = 1usize;

	const MAX_ITER: usize = 64;
	const CONVERGENCE: f32 = 1e-5;
	const EPSILON: f32 = 1e-8;
	const EPS_R: f32 = 1e-6;

	let mut closest = Vec3::ZERO;
	let (mut bu, mut bv, mut bw, mut bx) = (1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);

	let witness_from_bary = |s: &[GjkWitness; 4], u: f32, v: f32, w: f32, x: f32| -> (Vec3, Vec3) {
		(
			s[0].sup_a * u + s[1].sup_a * v + s[2].sup_a * w + s[3].sup_a * x,
			s[0].sup_b * u + s[1].sup_b * v + s[2].sup_b * w + s[3].sup_b * x,
		)
	};

	for _ in 0..MAX_ITER {
		bu = 1.0;
		bv = 0.0;
		bw = 0.0;
		bx = 0.0;

		match n {
			1 => {
				closest = simplex[0].w;
			}
			2 => {
				let (c, u, v) = closest_point_on_segment_to_origin(simplex[0].w, simplex[1].w);
				closest = c;
				bu = u;
				bv = v;
			}
			3 => {
				let (c, u, v, w) = closest_point_on_triangle_to_origin(simplex[0].w, simplex[1].w, simplex[2].w);
				closest = c;
				bu = u;
				bv = v;
				bw = w;
			}
			_ => {
				if origin_inside_tetrahedron(simplex[0].w, simplex[1].w, simplex[2].w, simplex[3].w) {
					return (0.0, simplex[0].sup_a, simplex[0].sup_b);
				}
				let (c, u, v, w, x) =
					closest_point_on_tetrahedron_to_origin(simplex[0].w, simplex[1].w, simplex[2].w, simplex[3].w);
				closest = c;
				bu = u;
				bv = v;
				bw = w;
				bx = x;
			}
		}

		let dist_sq = closest.length_squared();
		if dist_sq < EPSILON * EPSILON {
			let (pa, pb) = witness_from_bary(&simplex, bu, bv, bw, bx);
			return (0.0, pa, pb);
		}

		let dir = try_normalize_vec3(-closest).unwrap_or(Vec3::X);
		let wnew = compute_support(shape_a, pose_a, shape_b, pose_b, dir);
		let delta = wnew.w.dot(dir) - closest.dot(dir);
		if delta < CONVERGENCE {
			let (pa, pb) = witness_from_bary(&simplex, bu, bv, bw, bx);
			return (dist_sq.sqrt(), pa, pb);
		}

		if simplex[..n].iter().any(|s| (wnew.w - s.w).length_squared() < 1e-10) {
			let (pa, pb) = witness_from_bary(&simplex, bu, bv, bw, bx);
			return (dist_sq.sqrt(), pa, pb);
		}

		simplex[n] = wnew;
		n += 1;

		match n {
			4 => {
				if origin_inside_tetrahedron(simplex[0].w, simplex[1].w, simplex[2].w, simplex[3].w) {
					return (0.0, simplex[0].sup_a, simplex[0].sup_b);
				}
				let (c, u, v, w, x) =
					closest_point_on_tetrahedron_to_origin(simplex[0].w, simplex[1].w, simplex[2].w, simplex[3].w);
				closest = c;
				bu = u;
				bv = v;
				bw = w;
				bx = x;
			}
			3 => {
				let (c, u, v, w) = closest_point_on_triangle_to_origin(simplex[0].w, simplex[1].w, simplex[2].w);
				closest = c;
				bu = u;
				bv = v;
				bw = w;
				bx = 0.0;
			}
			2 => {
				let (c, u, v) = closest_point_on_segment_to_origin(simplex[0].w, simplex[1].w);
				closest = c;
				bu = u;
				bv = v;
				bw = 0.0;
				bx = 0.0;
			}
			_ => {}
		}

		let mut new_s = [wnew; 4];
		let mut k = 0usize;
		if bu > EPS_R {
			new_s[k] = simplex[0];
			k += 1;
		}
		if n >= 2 && bv > EPS_R {
			new_s[k] = simplex[1];
			k += 1;
		}
		if n >= 3 && bw > EPS_R {
			new_s[k] = simplex[2];
			k += 1;
		}
		if n >= 4 && bx > EPS_R {
			new_s[k] = simplex[3];
			k += 1;
		}
		if k == 0 {
			new_s[0] = wnew;
			k = 1;
		}
		simplex[..k].copy_from_slice(&new_s[..k]);
		n = k;
	}

	let (pa, pb) = witness_from_bary(&simplex, bu, bv, bw, bx);
	(closest.length(), pa, pb)
}

fn handle_simplex(simplex: &mut Simplex, direction: &mut Vec3) -> bool {
	match simplex.size {
		2 => {
			let a = simplex.points[0];
			let b = simplex.points[1];
			let ab = b - a;
			let ao = -a;
			let cross = ab.cross(ao);
			if cross.length_squared() < 1e-8 {
				let perp = if ab.x.abs() < 0.85 * ab.length() {
					Vec3::X
				} else {
					Vec3::Y
				};
				*direction = ab.cross(perp);
				if direction.length_squared() < 1e-8 {
					*direction = Vec3::Z;
				}
			} else {
				*direction = cross.cross(ab);
			}
			false
		}
		3 => {
			let a = simplex.points[0];
			let b = simplex.points[1];
			let c = simplex.points[2];
			let ab = b - a;
			let ac = c - a;
			let ao = -a;
			let abc = ab.cross(ac);
			if abc.cross(ac).dot(ao) > 0.0 {
				if ac.dot(ao) > 0.0 {
					simplex.keep_indices(&[0, 2]);
					*direction = ac.cross(ao).cross(ac);
				} else if ab.dot(ao) > 0.0 {
					simplex.keep_indices(&[0, 1]);
					*direction = ab.cross(ao).cross(ab);
				} else {
					simplex.keep_indices(&[0]);
					*direction = ao;
				}
			} else if ab.cross(abc).dot(ao) > 0.0 {
				if ab.dot(ao) > 0.0 {
					simplex.keep_indices(&[0, 1]);
					*direction = ab.cross(ao).cross(ab);
				} else {
					simplex.keep_indices(&[0]);
					*direction = ao;
				}
			} else if abc.dot(ao) > 0.0 {
				*direction = abc;
			} else {
				simplex.keep_indices(&[0, 2, 1]);
				*direction = -abc;
			}
			false
		}
		_ => {
			let a = simplex.points[0];
			let b = simplex.points[1];
			let c = simplex.points[2];
			let d = simplex.points[3];
			let ab = b - a;
			let ac = c - a;
			let ad = d - a;
			let ao = -a;
			let abc = ab.cross(ac);
			let acd = ac.cross(ad);
			let adb = ad.cross(ab);
			if abc.dot(ao) > 0.0 {
				simplex.keep_indices(&[0, 1, 2]);
				return handle_simplex(simplex, direction);
			}
			if acd.dot(ao) > 0.0 {
				simplex.keep_indices(&[0, 2, 3]);
				return handle_simplex(simplex, direction);
			}
			if adb.dot(ao) > 0.0 {
				simplex.keep_indices(&[0, 3, 1]);
				return handle_simplex(simplex, direction);
			}
			true
		}
	}
}

#[derive(Debug, Clone, Copy)]
struct EpaVertex {
	minkowski: Vec3,
	support_a: Vec3,
	support_b: Vec3,
}

#[derive(Debug, Clone, Copy)]
struct EpaFace {
	v1: usize,
	v2: usize,
	v3: usize,
	normal: Vec3,
	distance: f32,
}

fn build_initial_epa_vertices(
	simplex: &Simplex,
	shape_a: &Shape,
	pose_a: &Pose,
	shape_b: &Shape,
	pose_b: &Pose,
	vertices: &mut Vec<EpaVertex>,
) {
	const FALLBACK_AXES: [Vec3; 6] = [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z];

	for i in 0..simplex.size {
		if simplex.has_witness[i] {
			vertices.push(EpaVertex {
				minkowski: simplex.points[i],
				support_a: simplex.support_a[i],
				support_b: simplex.support_b[i],
			});
		} else {
			let p = simplex.points[i];
			let dir = try_normalize_vec3(p).unwrap_or(FALLBACK_AXES[i % 6]);
			vertices.push(EpaVertex {
				minkowski: p,
				support_a: shape_a.support_point(pose_a, dir),
				support_b: shape_b.support_point(pose_b, -dir),
			});
		}
	}

	if vertices.len() < 4 {
		for &axis in &FALLBACK_AXES {
			if vertices.len() >= 4 {
				break;
			}
			let p_a = shape_a.support_point(pose_a, axis);
			let p_b = shape_b.support_point(pose_b, -axis);
			let p = p_a - p_b;
			if vertices.iter().all(|v| (v.minkowski - p).length_squared() >= 1e-6) {
				vertices.push(EpaVertex {
					minkowski: p,
					support_a: p_a,
					support_b: p_b,
				});
			}
		}
		while vertices.len() < 4 {
			let base = vertices.first().map_or(Vec3::ZERO, |v| v.minkowski);
			let p = base + FALLBACK_AXES[vertices.len()] * 0.01;
			vertices.push(EpaVertex {
				minkowski: p,
				support_a: p,
				support_b: Vec3::ZERO,
			});
		}
	}
}

fn make_epa_face(vertices: &[EpaVertex], mut i1: usize, mut i2: usize, i3: usize, interior_centroid: Vec3) -> EpaFace {
	let v1 = vertices[i1].minkowski;
	let v2 = vertices[i2].minkowski;
	let v3 = vertices[i3].minkowski;
	let cross = (v2 - v1).cross(v3 - v1);
	let mut n = if let Some(norm) = try_normalize_vec3(cross) {
		norm
	} else {
		let edge = v2 - v1;
		if edge.length_squared() > 1e-12 {
			let perp = if edge.x.abs() < 0.85 * edge.length() {
				Vec3::X
			} else {
				Vec3::Y
			};
			try_normalize_vec3(edge.cross(perp)).unwrap_or(Vec3::Y)
		} else {
			Vec3::Y
		}
	};
	if n.dot(v1 - interior_centroid) < 0.0 {
		n = -n;
		core::mem::swap(&mut i1, &mut i2);
	}
	let d = n.dot(v1);
	EpaFace {
		v1: i1,
		v2: i2,
		v3: i3,
		normal: n,
		distance: d,
	}
}

fn expand_epa_polytope(
	shape_a: &Shape,
	pose_a: &Pose,
	shape_b: &Shape,
	pose_b: &Pose,
	interior_centroid: Vec3,
	vertices: &mut Vec<EpaVertex>,
	faces: &mut Vec<EpaFace>,
) -> EpaFace {
	let mut closest_face = EpaFace {
		v1: 0,
		v2: 1,
		v3: 2,
		normal: Vec3::Y,
		distance: 0.0,
	};
	let mut edges: Vec<(usize, usize)> = Vec::with_capacity(64);

	for _ in 0..48 {
		if faces.is_empty() {
			break;
		}
		let mut min_dist = 1e10_f32;
		let mut closest_idx = 0usize;
		for (i, f) in faces.iter().enumerate() {
			if f.distance < min_dist {
				min_dist = f.distance;
				closest_idx = i;
			}
		}
		closest_face = faces[closest_idx];
		let search_dir = if closest_face.normal.length_squared() >= 1e-8 {
			closest_face.normal
		} else {
			Vec3::Y
		};

		let p_a = shape_a.support_point(pose_a, search_dir);
		let p_b = shape_b.support_point(pose_b, -search_dir);
		let p = p_a - p_b;

		if p.dot(search_dir) - closest_face.distance < 1e-5 {
			break;
		}
		if vertices.iter().any(|v| (v.minkowski - p).length_squared() < 1e-10) {
			break;
		}

		vertices.push(EpaVertex {
			minkowski: p,
			support_a: p_a,
			support_b: p_b,
		});
		let new_v_idx = vertices.len() - 1;
		edges.clear();

		let add_edge = |edges: &mut Vec<(usize, usize)>, a: usize, b: usize| {
			if let Some(pos) = edges.iter().position(|&(ea, eb)| ea == b && eb == a) {
				edges.swap_remove(pos);
			} else {
				edges.push((a, b));
			}
		};

		let mut i = 0;
		while i < faces.len() {
			if faces[i].normal.dot(p - vertices[faces[i].v1].minkowski) > 0.0 {
				add_edge(&mut edges, faces[i].v1, faces[i].v2);
				add_edge(&mut edges, faces[i].v2, faces[i].v3);
				add_edge(&mut edges, faces[i].v3, faces[i].v1);
				faces.swap_remove(i);
			} else {
				i += 1;
			}
		}

		if edges.is_empty() {
			break;
		}
		for &(ea, eb) in &edges {
			faces.push(make_epa_face(vertices, ea, eb, new_v_idx, interior_centroid));
		}
		if faces.len() > 256 || vertices.len() > 256 {
			break;
		}
	}
	closest_face
}

fn compute_epa_contact_info(
	closest_face: &EpaFace,
	vertices: &[EpaVertex],
	shape_a: &Shape,
	pose_a: &Pose,
	shape_b: &Shape,
	pose_b: &Pose,
) -> CollisionInfo {
	let normal = try_normalize_vec3(closest_face.normal)
		.unwrap_or_else(|| try_normalize_vec3(pose_b.position - pose_a.position).unwrap_or(Vec3::X));

	let penetration = if closest_face.distance.is_finite() && closest_face.distance >= 0.0 {
		closest_face.distance
	} else {
		0.0
	};

	let (p_a, p_b) =
		if closest_face.v1 < vertices.len() && closest_face.v2 < vertices.len() && closest_face.v3 < vertices.len() {
			let v1 = vertices[closest_face.v1];
			let v2 = vertices[closest_face.v2];
			let v3 = vertices[closest_face.v3];
			let (_, bu, bv, bw) = closest_point_on_triangle_to_origin(v1.minkowski, v2.minkowski, v3.minkowski);
			(
				v1.support_a * bu + v2.support_a * bv + v3.support_a * bw,
				v1.support_b * bu + v2.support_b * bv + v3.support_b * bw,
			)
		} else {
			(
				shape_a.support_point(pose_a, normal),
				shape_b.support_point(pose_b, -normal),
			)
		};

	let mut contact_point = (p_a + p_b) * 0.5;
	if !contact_point.is_finite() {
		contact_point = (pose_a.position + pose_b.position) * 0.5;
	}

	CollisionInfo {
		has_collision: true,
		normal,
		penetration,
		contact_point,
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::shape::Triangle;
	use baryon_math::Quat;

	fn unit_box() -> Shape {
		Shape::Box {
			half_extents: Vec3::splat(0.5),
		}
	}

	fn unit_tetrahedron() -> Shape {
		Shape::convex_hull(vec![
			Vec3::new(0.0, 1.0, 0.0),
			Vec3::new(-1.0, -1.0, 1.0),
			Vec3::new(1.0, -1.0, 1.0),
			Vec3::new(0.0, -1.0, -1.0),
		])
	}

	#[test]
	fn gjk_separated_and_overlapping_primitives() {
		let box_a = unit_box();
		let sphere = Shape::Sphere { radius: 0.5 };
		let capsule = Shape::Capsule {
			radius: 0.3,
			height: 1.0,
		};
		let cyl = Shape::Cylinder {
			radius: 0.4,
			half_height: 0.5,
		};
		let cone = Shape::Cone {
			radius: 0.5,
			height: 1.0,
		};
		let hull = unit_tetrahedron();
		let tri = Shape::Triangle(Triangle::new(
			Vec3::new(-1.0, 0.0, -1.0),
			Vec3::new(1.0, 0.0, -1.0),
			Vec3::new(0.0, 0.0, 1.0),
		));

		let origin = Pose::IDENTITY;
		let far = Pose::from_position(Vec3::new(5.0, 0.0, 0.0));
		let near = Pose::from_position(Vec3::new(0.4, 0.0, 0.0));

		for other in [&box_a, &sphere, &capsule, &cyl, &cone, &hull, &tri] {
			assert!(NarrowPhase::gjk(&box_a, &origin, other, &far).is_none());
			assert!(NarrowPhase::gjk(&box_a, &origin, other, &near).is_some());
			assert!(NarrowPhase::gjk(&box_a, &origin, other, &origin).is_some());
		}
	}

	#[test]
	fn gjk_distance_sphere_and_capsule_accuracy() {
		let sa = Shape::Sphere { radius: 0.5 };
		let sb = Shape::Sphere { radius: 1.0 };
		let (dist, pa, pb) = NarrowPhase::gjk_distance(
			&sa,
			&Pose::from_position(Vec3::ZERO),
			&sb,
			&Pose::from_position(Vec3::new(4.0, 0.0, 0.0)),
		);
		assert!((dist - 2.5).abs() < 1e-4, "expected 2.5, got {dist}");
		assert!((pa - Vec3::new(0.5, 0.0, 0.0)).length() < 1e-4);
		assert!((pb - Vec3::new(3.0, 0.0, 0.0)).length() < 1e-4);

		let cap = Shape::Capsule {
			radius: 0.25,
			height: 1.0,
		};
		let tri = Shape::Triangle(Triangle::new(
			Vec3::new(-2.0, 0.0, -2.0),
			Vec3::new(2.0, 0.0, -2.0),
			Vec3::new(0.0, 0.0, 2.0),
		));
		let (d_ct, p_cap, p_tri) = NarrowPhase::gjk_distance(
			&cap,
			&Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
			&tri,
			&Pose::IDENTITY,
		);
		// Bottom hemisphere is at y = 2.0 - 0.5 - 0.25 = 1.25 above plane y = 0.
		assert!((d_ct - 1.25).abs() < 1e-3, "expected 1.25, got {d_ct}");
		assert!(p_cap.is_finite() && p_tri.is_finite());
	}

	#[test]
	fn gjk_distance_sat_box_box_separated_rotated_and_high_aspect() {
		let small = Shape::Box {
			half_extents: Vec3::splat(0.25),
		};
		let wall = Shape::Box {
			half_extents: Vec3::new(0.02, 50.0, 200.0),
		};
		let wall_pose = Pose::new(Vec3::new(5.0, 0.0, 0.0), Quat::from_rotation_y(-0.5));
		let small_pose = Pose::from_position(Vec3::new(-5.0, 0.0, 0.0));

		let (dist, pa, pb) = NarrowPhase::gjk_distance(&small, &small_pose, &wall, &wall_pose);
		assert!(dist > 5.0 && dist.is_finite(), "unexpected high-aspect dist={dist}");
		assert!(pa.is_finite() && pb.is_finite());
		assert!((pa - pb).length() >= dist - 1e-3);

		// Axis-aligned separated boxes: exact distance 2.0.
		let b = unit_box();
		let (d_aa, p1, p2) = NarrowPhase::gjk_distance(
			&b,
			&Pose::IDENTITY,
			&b,
			&Pose::from_position(Vec3::new(3.0, 0.0, 0.0)),
		);
		assert!((d_aa - 2.0).abs() < 1e-4, "expected 2.0, got {d_aa}");
		assert!((p1.x - 0.5).abs() < 1e-4 && (p2.x - 2.5).abs() < 1e-4);

		// Penetrating boxes must return dist == 0.0 and finite witness points.
		let (d_pen, pp_a, pp_b) = NarrowPhase::gjk_distance(
			&b,
			&Pose::IDENTITY,
			&b,
			&Pose::from_position(Vec3::new(0.5, 0.0, 0.0)),
		);
		assert_eq!(d_pen, 0.0);
		assert!(pp_a.is_finite() && pp_b.is_finite());
	}

	#[test]
	fn epa_penetration_depth_and_normal_direction_a_to_b() {
		let b = unit_box();
		let pose_a = Pose::IDENTITY;
		let pose_b = Pose::from_position(Vec3::new(0.7, 0.0, 0.0));
		let simplex = NarrowPhase::gjk(&b, &pose_a, &b, &pose_b).expect("boxes should overlap");
		let info = NarrowPhase::epa(&simplex, &b, &pose_a, &b, &pose_b);
		assert!(info.has_collision);
		assert!((info.penetration - 0.3).abs() < 2e-2, "expected ~0.3, got {}", info.penetration);
		// EPA normal points A -> B (+X).
		assert!(info.normal.x > 0.9, "expected normal A->B (+X), got {:?}", info.normal);
		assert!(info.contact_point.is_finite());

		// Coincident centers (origin on interior) must not produce NaN or zero normal.
		let simplex_coinc = NarrowPhase::gjk(&b, &pose_a, &b, &pose_a).expect("coincident boxes overlap");
		let info_coinc = NarrowPhase::epa(&simplex_coinc, &b, &pose_a, &b, &pose_a);
		assert!(info_coinc.has_collision);
		assert!(info_coinc.normal.is_finite() && (info_coinc.normal.length() - 1.0).abs() < 1e-3);
		assert!(info_coinc.penetration.is_finite() && info_coinc.penetration > 0.5);

		// ConvexHull vs Box overlap.
		let hull = unit_tetrahedron();
		let hull_pose = Pose::from_position(Vec3::new(0.0, 0.6, 0.0));
		let s_hb = NarrowPhase::gjk(&hull, &hull_pose, &b, &pose_a).expect("hull-box should overlap");
		let e_hb = NarrowPhase::epa(&s_hb, &hull, &hull_pose, &b, &pose_a);
		assert!(e_hb.has_collision && e_hb.penetration > 0.0 && e_hb.normal.is_finite());
	}
}
