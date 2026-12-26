// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{MAX_SUPPORTING_FACE_VERTS, SupportingFace};
use baryon_core::PhysicsError;
use baryon_math::{Aabb, F32x8, Mat3, Pose, Ray, Vec3, try_inverse_mat3, try_normalize_vec3};
use baryon_math::hint::unlikely;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Threshold vertex count above which [`ConvexHullData::support_point`] switches from
/// 8-wide SIMD dot-product scan to CSR graph hill-climbing.
const CSR_SUPPORT_VERTEX_THRESHOLD: usize = 48;

/// Precomputed immutable convex hull representation storing padded 8-wide SoA vertices,
/// deterministic CCW B-rep faces/edges, CSR vertex adjacency (`V > 48`), and bounding metadata.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConvexHullData {
	vertices: Arc<[Vec3]>,
	local_aabb: Aabb,
	centroid: Vec3,
	bounding_radius: f32,
	min_half_thickness: f32,
	// 8-wide SIMD padded SoA vertices (`len = vertices.len().next_multiple_of(8)`).
	xs: Vec<f32>,
	ys: Vec<f32>,
	zs: Vec<f32>,
	// CSR vertex adjacency built from B-rep edges when `vertices.len() > 48`.
	adj_offsets: Vec<u32>,
	adj_neighbors: Vec<u32>,
	// Pre-sorted CCW B-rep faces (SoA normals & plane offsets `n · x = d` padded to multiple of 8).
	face_normals_x: Vec<f32>,
	face_normals_y: Vec<f32>,
	face_normals_z: Vec<f32>,
	face_planes_d: Vec<f32>,
	face_count: usize,
	face_ids: Vec<u32>,
	face_vert_offsets: Vec<u32>,
	face_vert_indices: Vec<u32>,
	unique_edges: Vec<(u32, u32)>,
}

impl ConvexHullData {
	/// Builds precomputed B-rep, SIMD SoA, and optional CSR adjacency data from `vertices`.
	///
	/// Invalid (empty or non-finite) inputs produce empty precomputed buffers so
	/// `Shape::validate` continues to report [`PhysicsError::DegenerateGeometry`].
	#[must_use]
	pub fn new(vertices: impl Into<Arc<[Vec3]>>) -> Self {
		let vertices: Arc<[Vec3]> = vertices.into();
		let n = vertices.len();
		if n == 0 || vertices.iter().any(|v| !v.is_finite()) {
			return Self {
				vertices,
				local_aabb: Aabb::ZERO,
				centroid: Vec3::ZERO,
				bounding_radius: 0.0,
				min_half_thickness: 0.0,
				xs: Vec::new(),
				ys: Vec::new(),
				zs: Vec::new(),
				adj_offsets: Vec::new(),
				adj_neighbors: Vec::new(),
				face_normals_x: Vec::new(),
				face_normals_y: Vec::new(),
				face_normals_z: Vec::new(),
				face_planes_d: Vec::new(),
				face_count: 0,
				face_ids: Vec::new(),
				face_vert_offsets: Vec::new(),
				face_vert_indices: Vec::new(),
				unique_edges: Vec::new(),
			};
		}

		let local_aabb = Aabb::from_points(&vertices);
		let mut sum = Vec3::ZERO;
		for &v in vertices.iter() {
			sum += v;
		}
		let centroid = sum / (n as f32);
		let mut max_r2 = 0.0_f32;
		for &v in vertices.iter() {
			max_r2 = max_r2.max((v - centroid).length_squared());
		}
		let bounding_radius = max_r2.sqrt();

		let padded_v = n.next_multiple_of(8);
		let mut xs = Vec::with_capacity(padded_v);
		let mut ys = Vec::with_capacity(padded_v);
		let mut zs = Vec::with_capacity(padded_v);
		for &v in vertices.iter() {
			xs.push(v.x);
			ys.push(v.y);
			zs.push(v.z);
		}
		let pad_v = vertices[0];
		for _ in n..padded_v {
			xs.push(pad_v.x);
			ys.push(pad_v.y);
			zs.push(pad_v.z);
		}

		let brep = build_hull_brep(&vertices, &local_aabb);
		let face_count = brep.faces.len();
		let padded_f = if face_count > 0 {
			face_count.next_multiple_of(8)
		} else {
			0
		};

		let mut face_normals_x = Vec::with_capacity(padded_f);
		let mut face_normals_y = Vec::with_capacity(padded_f);
		let mut face_normals_z = Vec::with_capacity(padded_f);
		let mut face_planes_d = Vec::with_capacity(padded_f);
		let mut face_ids = Vec::with_capacity(face_count);
		let mut face_vert_offsets = Vec::with_capacity(face_count + 1);
		let mut face_vert_indices = Vec::new();
		face_vert_offsets.push(0);

		let mut min_half_thickness = f32::INFINITY;
		for f in &brep.faces {
			face_normals_x.push(f.normal.x);
			face_normals_y.push(f.normal.y);
			face_normals_z.push(f.normal.z);
			face_planes_d.push(f.plane_d);
			face_ids.push(hash_face_normal(f.normal));
			face_vert_indices.extend_from_slice(&f.verts);
			face_vert_offsets.push(face_vert_indices.len() as u32);

			let mut min_proj = f32::INFINITY;
			for &v in vertices.iter() {
				min_proj = min_proj.min(f.normal.dot(v));
			}
			let thick = 0.5 * (f.plane_d - min_proj).max(0.0);
			min_half_thickness = min_half_thickness.min(thick);
		}
		for _ in face_count..padded_f {
			face_normals_x.push(0.0);
			face_normals_y.push(0.0);
			face_normals_z.push(0.0);
			face_planes_d.push(f32::INFINITY);
		}

		if !min_half_thickness.is_finite() {
			let he = (local_aabb.max - local_aabb.min) * 0.5;
			min_half_thickness = he.x.min(he.y).min(he.z);
		}

		let (adj_offsets, adj_neighbors) = if n > CSR_SUPPORT_VERTEX_THRESHOLD && !brep.unique_edges.is_empty() {
			build_csr_adjacency(n, &brep.unique_edges)
		} else {
			(Vec::new(), Vec::new())
		};

		Self {
			vertices,
			local_aabb,
			centroid,
			bounding_radius,
			min_half_thickness,
			xs,
			ys,
			zs,
			adj_offsets,
			adj_neighbors,
			face_normals_x,
			face_normals_y,
			face_normals_z,
			face_planes_d,
			face_count,
			face_ids,
			face_vert_offsets,
			face_vert_indices,
			unique_edges: brep.unique_edges,
		}
	}

	/// Returns the input vertex slice.
	#[inline]
	#[must_use]
	pub fn vertices(&self) -> &[Vec3] {
		&self.vertices
	}

	/// Returns the precomputed local-space axis-aligned bounding box.
	#[inline]
	#[must_use]
	pub const fn local_aabb(&self) -> Aabb {
		self.local_aabb
	}

	/// Returns the vertex centroid in local space.
	#[inline]
	#[must_use]
	pub const fn centroid(&self) -> Vec3 {
		self.centroid
	}

	/// Returns the bounding sphere radius measured from [`Self::centroid`].
	#[inline]
	#[must_use]
	pub const fn bounding_radius(&self) -> f32 {
		self.bounding_radius
	}

	/// Returns the minimum slab half-thickness across all precomputed hull faces.
	#[inline]
	#[must_use]
	pub const fn min_half_thickness(&self) -> f32 {
		self.min_half_thickness
	}

	/// Returns the number of merged CCW B-rep faces.
	#[inline]
	#[must_use]
	pub const fn face_count(&self) -> usize {
		self.face_count
	}

	/// Returns sorted, deduplicated canonical hull edges `(v_min, v_max)`.
	#[inline]
	#[must_use]
	pub fn unique_edges(&self) -> &[(u32, u32)] {
		&self.unique_edges
	}

	/// Returns the unit outward normal of face `face_idx`.
	#[inline]
	#[must_use]
	pub fn face_normal(&self, face_idx: usize) -> Vec3 {
		Vec3::new(
			self.face_normals_x[face_idx],
			self.face_normals_y[face_idx],
			self.face_normals_z[face_idx],
		)
	}

	/// Returns the vertex indices belonging to CCW face `face_idx`.
	#[inline]
	#[must_use]
	pub fn face_vertices(&self, face_idx: usize) -> &[u32] {
		let s = self.face_vert_offsets[face_idx] as usize;
		let e = self.face_vert_offsets[face_idx + 1] as usize;
		&self.face_vert_indices[s..e]
	}

	/// Validates finite non-empty geometry.
	pub(super) fn validate(&self) -> Result<(), PhysicsError> {
		validate(&self.vertices)
	}

	/// Computes the inverse inertia tensor of this hull using vertex point masses.
	#[must_use]
	pub(super) fn compute_inertia(&self, mass: f32, min_i: f32) -> Option<Mat3> {
		compute_inertia(&self.vertices, mass, min_i)
	}

	/// Returns the support point along world direction `world_dir`.
	///
	/// Uses CSR graph hill-climbing when `vertices.len() > 48` and adjacency is populated,
	/// and 8-wide SIMD dot scan otherwise.
	#[must_use]
	pub fn support_point(&self, pose: &Pose, world_dir: Vec3) -> Vec3 {
		if self.vertices.is_empty() {
			return pose.position;
		}
		let local_dir = pose.orientation.conjugate() * world_dir;
		let best_idx = if !self.adj_offsets.is_empty() {
			self.support_index_csr(local_dir)
		} else {
			self.support_index_simd(local_dir)
		};
		pose.transform_point(self.vertices[best_idx])
	}

	#[inline]
	fn support_index_simd(&self, local_dir: Vec3) -> usize {
		let dx = F32x8::splat(local_dir.x);
		let dy = F32x8::splat(local_dir.y);
		let dz = F32x8::splat(local_dir.z);
		let mut best_dot = F32x8::splat(-1e30);
		let mut best_lanes = [0usize; 8];
		let chunks = self.xs.len() / 8;
		for c in 0..chunks {
			let off = c * 8;
			let vx = F32x8::from_slice(&self.xs[off..off + 8]);
			let vy = F32x8::from_slice(&self.ys[off..off + 8]);
			let vz = F32x8::from_slice(&self.zs[off..off + 8]);
			let dot = F32x8::fma(vx, dx, F32x8::fma(vy, dy, vz * dz));
			let mask = dot.cmp_gt_mask(best_dot);
			if unlikely(mask.any()) {
				best_dot = F32x8::select_mask(mask, dot, best_dot);
				let mut bits = mask.bitmask();
				while bits != 0 {
					let lane = bits.trailing_zeros() as usize;
					bits &= bits - 1;
					best_lanes[lane] = off + lane;
				}
			}
		}
		let dots = best_dot.to_array();
		let n = self.vertices.len();
		let mut best_d = -1e30_f32;
		let mut best_idx = 0usize;
		for k in 0..8 {
			let idx = best_lanes[k];
			if idx < n && dots[k] > best_d {
				best_d = dots[k];
				best_idx = idx;
			}
		}
		best_idx
	}

	#[inline]
	fn support_index_csr(&self, local_dir: Vec3) -> usize {
		let mut cur = self.unique_edges[0].0 as usize;
		let mut best_d = self.vertices[cur].dot(local_dir);
		loop {
			let start = self.adj_offsets[cur] as usize;
			let end = self.adj_offsets[cur + 1] as usize;
			let mut next_cur = cur;
			for &nbr_u32 in &self.adj_neighbors[start..end] {
				let nbr = nbr_u32 as usize;
				let d = self.vertices[nbr].dot(local_dir);
				if d > best_d {
					best_d = d;
					next_cur = nbr;
				}
			}
			if next_cur == cur {
				return cur;
			}
			cur = next_cur;
		}
	}

	/// Populates `face` with the CCW world-space supporting face most aligned with `local_dir`.
	///
	/// Uses a zero-allocation 8-wide SIMD face-normal dot scan against precomputed B-rep faces.
	pub fn fill_supporting_face(&self, pose: &Pose, dir: Vec3, local_dir: Vec3, face: &mut SupportingFace) {
		if self.vertices.is_empty() {
			return;
		}
		if unlikely(self.face_count == 0) {
			self.fill_supporting_face_degenerate(pose, local_dir, face);
			return;
		}

		let dx = F32x8::splat(local_dir.x);
		let dy = F32x8::splat(local_dir.y);
		let dz = F32x8::splat(local_dir.z);
		let mut best_dot = F32x8::splat(-1e30);
		let mut best_lanes = [0usize; 8];
		let chunks = self.face_normals_x.len() / 8;
		for c in 0..chunks {
			let off = c * 8;
			let nx = F32x8::from_slice(&self.face_normals_x[off..off + 8]);
			let ny = F32x8::from_slice(&self.face_normals_y[off..off + 8]);
			let nz = F32x8::from_slice(&self.face_normals_z[off..off + 8]);
			let dot = F32x8::fma(nx, dx, F32x8::fma(ny, dy, nz * dz));
			let mask = dot.cmp_gt_mask(best_dot);
			if mask.any() {
				best_dot = F32x8::select_mask(mask, dot, best_dot);
				let mut bits = mask.bitmask();
				while bits != 0 {
					let lane = bits.trailing_zeros() as usize;
					bits &= bits - 1;
					best_lanes[lane] = off + lane;
				}
			}
		}

		let dots = best_dot.to_array();
		let mut best_face = 0usize;
		let mut best_align = -1e30_f32;
		for k in 0..8 {
			let f_idx = best_lanes[k];
			if f_idx < self.face_count && dots[k] > best_align {
				best_align = dots[k];
				best_face = f_idx;
			}
		}

		let _ = dir;
		face.face_id = self.face_ids[best_face];
		let start = self.face_vert_offsets[best_face] as usize;
		let end = self.face_vert_offsets[best_face + 1] as usize;
		let fverts = &self.face_vert_indices[start..end];
		let step = if fverts.len() > MAX_SUPPORTING_FACE_VERTS {
			fverts.len() / MAX_SUPPORTING_FACE_VERTS
		} else {
			1
		};
		for &vi in fverts.iter().step_by(step) {
			if face.count >= MAX_SUPPORTING_FACE_VERTS {
				break;
			}
			face.push(pose.transform_point(self.vertices[vi as usize]));
		}
	}

	#[cold]
	fn fill_supporting_face_degenerate(&self, pose: &Pose, local_dir: Vec3, face: &mut SupportingFace) {
		let mut max_proj = -1e30_f32;
		let mut min_proj = 1e30_f32;
		for &v in self.vertices.iter() {
			let d = v.dot(local_dir);
			max_proj = max_proj.max(d);
			min_proj = min_proj.min(d);
		}
		let extent = (max_proj - min_proj).max(1e-3);
		let tol = (extent * 2e-3).clamp(1e-4, 3e-3);
		face.face_id = hash_face_normal(local_dir);
		for &v in self.vertices.iter() {
			if v.dot(local_dir) >= max_proj - tol {
				face.push(pose.transform_point(v));
			}
		}
	}

	/// Exact O(F) Cyrus-Beck half-space clipping raycast in local space.
	///
	/// Returns `Some((t_enter, local_normal))` for a hit within `[0.0, max_dist]`.
	#[must_use]
	pub fn raycast_local(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<(f32, Vec3)> {
		if unlikely(self.face_count == 0 || !max_dist.is_finite() || max_dist < 0.0) {
			return None;
		}
		if self.face_count > 16 {
			let local_ray = Ray {
				origin,
				direction: dir,
				max_distance: max_dist,
			};
			self.local_aabb.test_ray(&local_ray)?;
		}

		let ox = F32x8::splat(origin.x);
		let oy = F32x8::splat(origin.y);
		let oz = F32x8::splat(origin.z);
		let dx = F32x8::splat(dir.x);
		let dy = F32x8::splat(dir.y);
		let dz = F32x8::splat(dir.z);

		let mut t_enter = 0.0_f32;
		let mut t_exit = max_dist;
		let mut hit_face = usize::MAX;

		let chunks = self.face_normals_x.len() / 8;
		for c in 0..chunks {
			let off = c * 8;
			let nx = F32x8::from_slice(&self.face_normals_x[off..off + 8]);
			let ny = F32x8::from_slice(&self.face_normals_y[off..off + 8]);
			let nz = F32x8::from_slice(&self.face_normals_z[off..off + 8]);
			let pd = F32x8::from_slice(&self.face_planes_d[off..off + 8]);

			let dist_arr = (F32x8::fma(nx, ox, F32x8::fma(ny, oy, nz * oz)) - pd).to_array();
			let denom_arr = F32x8::fma(nx, dx, F32x8::fma(ny, dy, nz * dz)).to_array();
			let valid_len = (self.face_count - off).min(8);

			for lane in 0..valid_len {
				let dist = dist_arr[lane];
				let denom = denom_arr[lane];
				if denom.abs() < 1e-12 {
					if dist > 1e-6 {
						return None;
					}
				} else {
					let t = -dist / denom;
					if denom < 0.0 {
						if t > t_enter {
							t_enter = t;
							hit_face = off + lane;
						}
					} else if t < t_exit {
						t_exit = t;
					}
					if t_enter > t_exit {
						return None;
					}
				}
			}
		}

		if t_enter > t_exit || t_enter > max_dist {
			return None;
		}
		let normal = if hit_face == usize::MAX {
			-dir
		} else {
			self.face_normal(hit_face)
		};
		Some((t_enter, normal))
	}
}

#[inline]
fn hash_face_normal(n: Vec3) -> u32 {
	let qx = (n.x * 16.0).round() as i32;
	let qy = (n.y * 16.0).round() as i32;
	let qz = (n.z * 16.0).round() as i32;
	((qx as u32).wrapping_mul(73_856_093)
		^ (qy as u32).wrapping_mul(19_349_663)
		^ (qz as u32).wrapping_mul(83_492_791))
	.max(1)
}

#[derive(Clone)]
struct HullFaceBrep {
	normal: Vec3,
	plane_d: f32,
	verts: Vec<u32>,
}

struct HullBrep {
	faces: Vec<HullFaceBrep>,
	unique_edges: Vec<(u32, u32)>,
}

#[derive(Clone)]
struct QhTri {
	v: [u32; 3],
	neighbors: [usize; 3],
	normal: Vec3,
	plane_d: f32,
	outside: Vec<u32>,
	alive: bool,
}

#[inline]
fn orient_tri(vertices: &[Vec3], mut v: [u32; 3], interior_pt: Vec3) -> ([u32; 3], Vec3, f32) {
	let p0 = vertices[v[0] as usize];
	let p1 = vertices[v[1] as usize];
	let p2 = vertices[v[2] as usize];
	let mut n = try_normalize_vec3((p1 - p0).cross(p2 - p0)).unwrap_or(Vec3::Y);
	if (interior_pt - p0).dot(n) > 0.0 {
		v.swap(1, 2);
		n = -n;
	}
	let d = n.dot(p0);
	(v, n, d)
}

#[allow(clippy::too_many_lines)]
fn build_hull_brep(vertices: &[Vec3], local_aabb: &Aabb) -> HullBrep {
	let n = vertices.len();
	if n < 4 {
		return HullBrep {
			faces: Vec::new(),
			unique_edges: Vec::new(),
		};
	}

	let diag = (local_aabb.max - local_aabb.min).length().max(1e-4);
	let eps = diag * 1e-5;
	let weld_sq = eps * eps;

	// Deterministic vertex deduplication: exact scan for moderate hulls, quantized map for large hulls.
	let mut rep_indices: Vec<u32> = Vec::with_capacity(n);
	if n <= 256 {
		for i in 0..n {
			let vi = vertices[i];
			let mut dup = false;
			for &r in &rep_indices {
				if (vi - vertices[r as usize]).length_squared() <= weld_sq {
					dup = true;
					break;
				}
			}
			if !dup {
				rep_indices.push(i as u32);
			}
		}
	} else {
		let inv_cell = 1.0 / (diag * 1e-4);
		let mut seen: BTreeMap<[i64; 3], u32> = BTreeMap::new();
		for (i, &v) in vertices.iter().enumerate() {
			let key = [
				(v.x * inv_cell).round() as i64,
				(v.y * inv_cell).round() as i64,
				(v.z * inv_cell).round() as i64,
			];
			seen.entry(key).or_insert_with(|| {
				rep_indices.push(i as u32);
				i as u32
			});
		}
	}

	if rep_indices.len() < 4 {
		return HullBrep {
			faces: Vec::new(),
			unique_edges: Vec::new(),
		};
	}

	// Build non-degenerate initial tetrahedron from 6 axis extremes.
	let mut ext = [rep_indices[0]; 6];
	for &ri in &rep_indices {
		let v = vertices[ri as usize];
		if v.x < vertices[ext[0] as usize].x {
			ext[0] = ri;
		}
		if v.x > vertices[ext[1] as usize].x {
			ext[1] = ri;
		}
		if v.y < vertices[ext[2] as usize].y {
			ext[2] = ri;
		}
		if v.y > vertices[ext[3] as usize].y {
			ext[3] = ri;
		}
		if v.z < vertices[ext[4] as usize].z {
			ext[4] = ri;
		}
		if v.z > vertices[ext[5] as usize].z {
			ext[5] = ri;
		}
	}

	let (mut p0, mut p1) = (ext[0], ext[1]);
	let mut best_d2 = -1.0_f32;
	for a in 0..6 {
		for b in (a + 1)..6 {
			let d2 = (vertices[ext[a] as usize] - vertices[ext[b] as usize]).length_squared();
			if d2 > best_d2 {
				best_d2 = d2;
				p0 = ext[a];
				p1 = ext[b];
			}
		}
	}
	if best_d2 <= weld_sq {
		return HullBrep {
			faces: Vec::new(),
			unique_edges: Vec::new(),
		};
	}

	let edge_dir = vertices[p1 as usize] - vertices[p0 as usize];
	let mut p2 = p0;
	let mut best_tri_sq = -1.0_f32;
	for &ri in &rep_indices {
		let c_sq = (vertices[ri as usize] - vertices[p0 as usize]).cross(edge_dir).length_squared();
		if c_sq > best_tri_sq {
			best_tri_sq = c_sq;
			p2 = ri;
		}
	}
	if best_tri_sq <= weld_sq * edge_dir.length_squared() {
		return HullBrep {
			faces: Vec::new(),
			unique_edges: Vec::new(),
		};
	}

	let tri_n = try_normalize_vec3((vertices[p1 as usize] - vertices[p0 as usize]).cross(vertices[p2 as usize] - vertices[p0 as usize]))
		.unwrap_or(Vec3::Y);
	let mut p3 = p0;
	let mut best_vol = -1.0_f32;
	for &ri in &rep_indices {
		let h = (vertices[ri as usize] - vertices[p0 as usize]).dot(tri_n).abs();
		if h > best_vol {
			best_vol = h;
			p3 = ri;
		}
	}
	if best_vol <= eps {
		return HullBrep {
			faces: Vec::new(),
			unique_edges: Vec::new(),
		};
	}

	let interior_pt = (vertices[p0 as usize] + vertices[p1 as usize] + vertices[p2 as usize] + vertices[p3 as usize]) * 0.25;
	let base_faces = [[p0, p1, p2], [p0, p2, p3], [p0, p3, p1], [p1, p3, p2]];
	let mut tris: Vec<QhTri> = Vec::with_capacity(64);
	for fv in base_faces {
		let (v, normal, plane_d) = orient_tri(vertices, fv, interior_pt);
		tris.push(QhTri {
			v,
			neighbors: [usize::MAX; 3],
			normal,
			plane_d,
			outside: Vec::new(),
			alive: true,
		});
	}
	link_tri_neighbors(&mut tris, &[0, 1, 2, 3]);

	// Assign all other vertices to their most-outside face.
	for &ri in &rep_indices {
		if ri == p0 || ri == p1 || ri == p2 || ri == p3 {
			continue;
		}
		let pt = vertices[ri as usize];
		let mut best_f = usize::MAX;
		let mut best_d = eps;
		for (fi, t) in tris.iter().enumerate() {
			let d = t.normal.dot(pt) - t.plane_d;
			if d > best_d {
				best_d = d;
				best_f = fi;
			}
		}
		if best_f != usize::MAX {
			tris[best_f].outside.push(ri);
		}
	}

	// Quickhull expansion loop.
	let mut active_cursor = 0usize;
	while active_cursor < tris.len() {
		if !tris[active_cursor].alive || tris[active_cursor].outside.is_empty() {
			active_cursor += 1;
			continue;
		}

		// Pick farthest outside vertex.
		let seed_f = active_cursor;
		let mut apex_pos = 0usize;
		let mut apex_d = -1.0_f32;
		for (k, &vi) in tris[seed_f].outside.iter().enumerate() {
			let d = tris[seed_f].normal.dot(vertices[vi as usize]) - tris[seed_f].plane_d;
			if d > apex_d {
				apex_d = d;
				apex_pos = k;
			}
		}
		let apex = tris[seed_f].outside.swap_remove(apex_pos);
		let apex_p = vertices[apex as usize];

		// BFS connected visible triangles from `seed_f`.
		let mut visible_list = Vec::new();
		let mut is_vis = vec![false; tris.len()];
		is_vis[seed_f] = true;
		visible_list.push(seed_f);
		let mut head = 0usize;
		while head < visible_list.len() {
			let f = visible_list[head];
			head += 1;
			for e in 0..3 {
				let nbr = tris[f].neighbors[e];
				if nbr != usize::MAX && tris[nbr].alive && !is_vis[nbr] {
					let d = tris[nbr].normal.dot(apex_p) - tris[nbr].plane_d;
					if d > -eps * 0.25 && d > 0.0 {
						is_vis[nbr] = true;
						visible_list.push(nbr);
					}
				}
			}
		}

		// Collect horizon edges `(u -> v, adj_tri)` where `adj_tri` is alive and not visible.
		let mut horizon_by_u: BTreeMap<u32, (u32, usize)> = BTreeMap::new();
		let mut first_u = u32::MAX;
		let mut valid_horizon = true;
		for &f in &visible_list {
			for e in 0..3 {
				let nbr = tris[f].neighbors[e];
				if nbr == usize::MAX || !tris[nbr].alive || is_vis[nbr] {
					continue;
				}
				let u = tris[f].v[e];
				let v = tris[f].v[(e + 1) % 3];
				if horizon_by_u.insert(u, (v, nbr)).is_some() {
					valid_horizon = false;
				}
				first_u = first_u.min(u);
			}
		}

		let mut ordered_horizon: Vec<(u32, u32, usize)> = Vec::with_capacity(horizon_by_u.len());
		if valid_horizon && !horizon_by_u.is_empty() {
			let mut cur_u = first_u;
			for _ in 0..horizon_by_u.len() {
				let Some(&(next_v, adj_tri)) = horizon_by_u.get(&cur_u) else {
					valid_horizon = false;
					break;
				};
				ordered_horizon.push((cur_u, next_v, adj_tri));
				cur_u = next_v;
			}
			if cur_u != first_u || ordered_horizon.len() != horizon_by_u.len() {
				valid_horizon = false;
			}
		} else {
			valid_horizon = false;
		}

		if !valid_horizon || ordered_horizon.len() < 3 {
			continue;
		}

		// Collect orphaned outside points and mark visible triangles dead.
		let mut orphan_pts = Vec::new();
		for &f in &visible_list {
			tris[f].alive = false;
			orphan_pts.append(&mut tris[f].outside);
		}

		let new_start = tris.len();
		let h_len = ordered_horizon.len();
		let mut new_indices = Vec::with_capacity(h_len);
		for (hi, &(u, v, adj_tri)) in ordered_horizon.iter().enumerate() {
			let (tri_v, normal, plane_d) = orient_tri(vertices, [u, v, apex], interior_pt);
			let new_idx = new_start + hi;
			new_indices.push(new_idx);
			let prev_new = new_start + (hi + h_len - 1) % h_len;
			let next_new = new_start + (hi + 1) % h_len;
			// If `tri_v` kept `[u, v, apex]` order, edges are `u->v` (0), `v->apex` (1), `apex->u` (2).
			// `v->apex` shares with `next_new`'s `apex->next_u` (`v == next_u`).
			let neighbors = if tri_v[1] == v {
				[adj_tri, next_new, prev_new]
			} else {
				[prev_new, next_new, adj_tri]
			};
			tris.push(QhTri {
				v: tri_v,
				neighbors,
				normal,
				plane_d,
				outside: Vec::new(),
				alive: true,
			});
			// Patch `adj_tri`'s neighbor pointing back to this horizon edge `[v -> u]`.
			for ae in 0..3 {
				let anbr = tris[adj_tri].neighbors[ae];
				if anbr < is_vis.len()
					&& is_vis[anbr]
					&& tris[adj_tri].v[ae] == v
					&& tris[adj_tri].v[(ae + 1) % 3] == u
				{
					tris[adj_tri].neighbors[ae] = new_idx;
					break;
				}
			}
		}

		// Reassign orphaned points to new faces.
		for ri in orphan_pts {
			if ri == apex {
				continue;
			}
			let pt = vertices[ri as usize];
			let mut best_f = usize::MAX;
			let mut best_d = eps;
			for &nf in &new_indices {
				let d = tris[nf].normal.dot(pt) - tris[nf].plane_d;
				if d > best_d {
					best_d = d;
					best_f = nf;
				}
			}
			if best_f != usize::MAX {
				tris[best_f].outside.push(ri);
			}
		}
	}

	// Merge coplanar connected components of alive triangles into polygonal B-rep faces.
	let alive_indices: Vec<usize> = (0..tris.len()).filter(|&i| tris[i].alive).collect();
	if alive_indices.is_empty() {
		return HullBrep {
			faces: Vec::new(),
			unique_edges: Vec::new(),
		};
	}

	let plane_tol = (diag * 2e-4).max(1e-5);
	let mut merged_vis = vec![false; tris.len()];
	let mut faces: Vec<HullFaceBrep> = Vec::new();
	let mut comp_verts: Vec<u32> = Vec::new();
	let mut queue: Vec<usize> = Vec::new();

	for &seed in &alive_indices {
		if merged_vis[seed] {
			continue;
		}
		merged_vis[seed] = true;
		queue.clear();
		queue.push(seed);
		comp_verts.clear();
		let seed_n = tris[seed].normal;
		let seed_d = tris[seed].plane_d;
		let mut area_normal = Vec3::ZERO;

		let mut qi = 0usize;
		while qi < queue.len() {
			let f = queue[qi];
			qi += 1;
			let t = &tris[f];
			let cross = (vertices[t.v[1] as usize] - vertices[t.v[0] as usize])
				.cross(vertices[t.v[2] as usize] - vertices[t.v[0] as usize]);
			area_normal += cross;
			comp_verts.extend_from_slice(&t.v);

			for &nbr in &t.neighbors {
				if nbr == usize::MAX || !tris[nbr].alive || merged_vis[nbr] {
					continue;
				}
				if tris[nbr].normal.dot(seed_n) > 1.0 - 1e-4
					&& tris[nbr].v.iter().all(|&vi| (seed_n.dot(vertices[vi as usize]) - seed_d).abs() <= plane_tol)
				{
					merged_vis[nbr] = true;
					queue.push(nbr);
				}
			}
		}

		let mut face_n = try_normalize_vec3(area_normal).unwrap_or(seed_n);
		if (interior_pt - vertices[comp_verts[0] as usize]).dot(face_n) > 0.0 {
			face_n = -face_n;
		}
		comp_verts.sort_unstable();
		comp_verts.dedup();

		let ccw = order_coplanar_ccw(vertices, &comp_verts, face_n, weld_sq.max(1e-12));
		if ccw.len() < 3 {
			continue;
		}
		let mut plane_d = f32::NEG_INFINITY;
		for &v in vertices {
			plane_d = plane_d.max(face_n.dot(v));
		}
		faces.push(HullFaceBrep {
			normal: face_n,
			plane_d,
			verts: ccw,
		});
	}

	faces.sort_by(|a, b| {
		a.normal
			.x
			.total_cmp(&b.normal.x)
			.then_with(|| a.normal.y.total_cmp(&b.normal.y))
			.then_with(|| a.normal.z.total_cmp(&b.normal.z))
			.then_with(|| a.plane_d.total_cmp(&b.plane_d))
	});

	let mut unique_edges: Vec<(u32, u32)> = Vec::new();
	for f in &faces {
		let m = f.verts.len();
		for i in 0..m {
			let a = f.verts[i];
			let b = f.verts[(i + 1) % m];
			let pair = if a < b { (a, b) } else { (b, a) };
			unique_edges.push(pair);
		}
	}
	unique_edges.sort_unstable();
	unique_edges.dedup();

	HullBrep { faces, unique_edges }
}

fn link_tri_neighbors(tris: &mut [QhTri], indices: &[usize]) {
	let mut edge_owner: BTreeMap<(u32, u32), (usize, usize)> = BTreeMap::new();
	for &fi in indices {
		for e in 0..3 {
			let u = tris[fi].v[e];
			let v = tris[fi].v[(e + 1) % 3];
			if let Some(&(other_f, other_e)) = edge_owner.get(&(v, u)) {
				tris[fi].neighbors[e] = other_f;
				tris[other_f].neighbors[other_e] = fi;
			} else {
				edge_owner.insert((u, v), (fi, e));
			}
		}
	}
}

fn order_coplanar_ccw(vertices: &[Vec3], vert_indices: &[u32], normal: Vec3, area_tol: f32) -> Vec<u32> {
	if vert_indices.len() <= 2 {
		return vert_indices.to_vec();
	}
	let t1 = if normal.x.abs() >= 0.57735 {
		try_normalize_vec3(Vec3::new(normal.y, -normal.x, 0.0)).unwrap_or(Vec3::X)
	} else {
		try_normalize_vec3(Vec3::new(0.0, normal.z, -normal.y)).unwrap_or(Vec3::Z)
	};
	// Note `t1.cross(t2) == +normal` when `t2 = normal.cross(t1)`, so 2D CCW == 3D CCW around `+normal`.
	let t2 = normal.cross(t1);
	let mut pts: Vec<(f32, f32, u32)> = vert_indices
		.iter()
		.map(|&vi| {
			let p = vertices[vi as usize];
			(p.dot(t1), p.dot(t2), vi)
		})
		.collect();
	pts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

	let cross2 =
		|o: (f32, f32), a: (f32, f32), b: (f32, f32)| -> f32 { (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0) };
	let mut hull: Vec<(f32, f32, u32)> = Vec::with_capacity(pts.len() * 2);
	for &pt in &pts {
		while hull.len() >= 2 {
			let o = hull[hull.len() - 2];
			let a = hull[hull.len() - 1];
			if cross2((o.0, o.1), (a.0, a.1), (pt.0, pt.1)) <= area_tol {
				hull.pop();
			} else {
				break;
			}
		}
		hull.push(pt);
	}
	let lower_len = hull.len();
	for &pt in pts.iter().rev().skip(1) {
		while hull.len() > lower_len {
			let o = hull[hull.len() - 2];
			let a = hull[hull.len() - 1];
			if cross2((o.0, o.1), (a.0, a.1), (pt.0, pt.1)) <= area_tol {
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
	hull.into_iter().map(|(_, _, vi)| vi).collect()
}

fn build_csr_adjacency(num_verts: usize, unique_edges: &[(u32, u32)]) -> (Vec<u32>, Vec<u32>) {
	let mut deg = vec![0u32; num_verts];
	for &(a, b) in unique_edges {
		deg[a as usize] += 1;
		deg[b as usize] += 1;
	}
	let mut offsets = Vec::with_capacity(num_verts + 1);
	let mut acc = 0u32;
	offsets.push(0);
	for d in deg {
		acc += d;
		offsets.push(acc);
	}
	let mut neighbors = vec![0u32; acc as usize];
	let mut cursor = offsets[..num_verts].to_vec();
	for &(a, b) in unique_edges {
		let ia = cursor[a as usize] as usize;
		neighbors[ia] = b;
		cursor[a as usize] += 1;
		let ib = cursor[b as usize] as usize;
		neighbors[ib] = a;
		cursor[b as usize] += 1;
	}
	for v in 0..num_verts {
		let s = offsets[v] as usize;
		let e = offsets[v + 1] as usize;
		neighbors[s..e].sort_unstable();
	}
	(offsets, neighbors)
}

pub(super) fn validate(vertices: &[Vec3]) -> Result<(), PhysicsError> {
	if vertices.is_empty() || vertices.iter().any(|v| !v.is_finite()) {
		return Err(PhysicsError::DegenerateGeometry);
	}
	Ok(())
}

pub(super) fn compute_inertia(vertices: &[Vec3], mass: f32, min_i: f32) -> Option<Mat3> {
	if vertices.len() < 4 {
		return None;
	}
	let n = vertices.len() as f32;
	let mut sum = Vec3::ZERO;
	for &v in vertices {
		sum += v;
	}
	let centroid = sum / n;
	let m_v = mass / n;
	let mut i_xx = 0.0_f32;
	let mut i_yy = 0.0_f32;
	let mut i_zz = 0.0_f32;
	let mut i_xy = 0.0_f32;
	let mut i_xz = 0.0_f32;
	let mut i_yz = 0.0_f32;
	for &v in vertices {
		let d = v - centroid;
		i_xx += m_v * (d.y * d.y + d.z * d.z);
		i_yy += m_v * (d.x * d.x + d.z * d.z);
		i_zz += m_v * (d.x * d.x + d.y * d.y);
		i_xy += -m_v * d.x * d.y;
		i_xz += -m_v * d.x * d.z;
		i_yz += -m_v * d.y * d.z;
	}
	let mat = Mat3::from_cols(
		Vec3::new(i_xx.max(min_i), i_xy, i_xz),
		Vec3::new(i_xy, i_yy.max(min_i), i_yz),
		Vec3::new(i_xz, i_yz, i_zz.max(min_i)),
	);
	try_inverse_mat3(mat).map(|_| mat)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn box_hull_precomputes_6_ccw_faces_12_edges_and_exact_raycast() {
		let verts = vec![
			Vec3::new(-1.0, -2.0, -3.0),
			Vec3::new(1.0, -2.0, -3.0),
			Vec3::new(1.0, 2.0, -3.0),
			Vec3::new(-1.0, 2.0, -3.0),
			Vec3::new(-1.0, -2.0, 3.0),
			Vec3::new(1.0, -2.0, 3.0),
			Vec3::new(1.0, 2.0, 3.0),
			Vec3::new(-1.0, 2.0, 3.0),
		];
		let data = ConvexHullData::new(verts);
		assert_eq!(data.face_count(), 6);
		assert_eq!(data.unique_edges().len(), 12);
		assert!((data.min_half_thickness() - 1.0).abs() < 1e-5);
		for f in 0..data.face_count() {
			assert_eq!(data.face_vertices(f).len(), 4);
		}
		let mut sf = SupportingFace::default();
		data.fill_supporting_face(&Pose::IDENTITY, Vec3::Y, Vec3::Y, &mut sf);
		assert_eq!(sf.count, 4);
		for p in sf.as_slice() {
			assert!((p.y - 2.0).abs() < 1e-5);
		}
		let (t, n) = data.raycast_local(Vec3::new(-5.0, 0.2, 0.3), Vec3::X, 20.0).unwrap();
		assert!((t - 4.0).abs() < 1e-5);
		assert!((n - Vec3::NEG_X).length() < 1e-5);
	}

	#[test]
	fn csr_support_matches_simd_for_large_hull() {
		// Fibonacci sphere with V = 64 (> CSR_SUPPORT_VERTEX_THRESHOLD = 48)
		let n = 64usize;
		let golden = (1.0 + 5.0_f32.sqrt()) * 0.5;
		let verts: Vec<Vec3> = (0..n)
			.map(|i| {
				let theta = 2.0 * core::f32::consts::PI * (i as f32) / golden;
				let phi = (1.0 - 2.0 * (i as f32 + 0.5) / (n as f32)).acos();
				Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin())
			})
			.collect();
		let data = ConvexHullData::new(verts);
		assert!(!data.adj_offsets.is_empty());
		for i in 0..24 {
			let a = (i as f32) * 0.37;
			let dir = Vec3::new(a.cos(), (a * 1.3).sin(), (a * 0.7).cos() - 0.3).normalize();
			let idx_csr = data.support_index_csr(dir);
			let idx_simd = data.support_index_simd(dir);
			let d_csr = data.vertices[idx_csr].dot(dir);
			let d_simd = data.vertices[idx_simd].dot(dir);
			assert!((d_csr - d_simd).abs() < 1e-5, "dir={dir:?} csr={d_csr} simd={d_simd}");
		}
	}
}
