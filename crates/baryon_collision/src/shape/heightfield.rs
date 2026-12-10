// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{ACTIVE_EDGE_01, ACTIVE_EDGE_12, ACTIVE_EDGE_20, Triangle, is_convex_dihedral};
use baryon_math::{Aabb, Vec3, try_normalize_vec3};

/// Grid-sampled heightfield terrain shape with active-edge filtering across grid seams.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HeightfieldData {
	width_samples: usize,
	length_samples: usize,
	cell_size: f32,
	heights: Vec<f32>,
	bounds: Aabb,
	centered: bool,
}

impl HeightfieldData {
	/// Builds a heightfield from `nx * nz` height samples spaced by `cell_size`.
	#[must_use]
	pub fn new(nx: usize, nz: usize, cell_size: f32, mut heights: Vec<f32>, centered: bool) -> Self {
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

	/// Returns the local bounding box enclosing the terrain.
	#[inline]
	#[must_use]
	pub const fn bounds(&self) -> Aabb {
		self.bounds
	}

	/// Returns the sample count along local X.
	#[inline]
	#[must_use]
	pub const fn width_samples(&self) -> usize {
		self.width_samples
	}

	/// Returns the sample count along local Z.
	#[inline]
	#[must_use]
	pub const fn length_samples(&self) -> usize {
		self.length_samples
	}

	/// Returns the uniform grid cell spacing (meters).
	#[inline]
	#[must_use]
	pub const fn cell_size(&self) -> f32 {
		self.cell_size
	}

	/// Returns `true` if the heightfield grid is centered around `(0, _, 0)`.
	#[inline]
	#[must_use]
	pub const fn is_centered(&self) -> bool {
		self.centered
	}

	/// Returns the clamped height sample at grid coordinates `(x, z)`.
	#[inline]
	#[must_use]
	pub fn get_height(&self, x: usize, z: usize) -> f32 {
		let cx = x.min(self.width_samples - 1);
		let cz = z.min(self.length_samples - 1);
		self.heights[cz * self.width_samples + cx]
	}

	/// Returns the local-space 3D vertex position at grid coordinates `(x, z)`.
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

	/// Visits all terrain triangles intersecting `target_aabb`.
	pub fn query_triangles(&self, target_aabb: &Aabb, mut callback: impl FnMut(&Triangle)) {
		self.query_triangles_with_edges(target_aabb, |tri, _| callback(tri));
	}

	/// Visits all terrain triangles intersecting `target_aabb` along with active-edge masks.
	pub fn query_triangles_with_edges(&self, target_aabb: &Aabb, mut callback: impl FnMut(&Triangle, u8)) {
		if !self.bounds.intersects(target_aabb) {
			return;
		}
		let total_w = (self.width_samples - 1) as f32 * self.cell_size;
		let total_l = (self.length_samples - 1) as f32 * self.cell_size;
		let offset_x = if self.centered { total_w * 0.5 } else { 0.0 };
		let offset_z = if self.centered { total_l * 0.5 } else { 0.0 };

		let max_i = (self.width_samples - 2) as isize;
		let max_j = (self.length_samples - 2) as isize;

		let i0 = (((target_aabb.min.x + offset_x) / self.cell_size).floor() as isize).clamp(0, max_i) as usize;
		let i1 = (((target_aabb.max.x + offset_x) / self.cell_size).floor() as isize).clamp(0, max_i) as usize;
		let j0 = (((target_aabb.min.z + offset_z) / self.cell_size).floor() as isize).clamp(0, max_j) as usize;
		let j1 = (((target_aabb.max.z + offset_z) / self.cell_size).floor() as isize).clamp(0, max_j) as usize;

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
						if i == 0
							|| cell_normals(i - 1, j)
								.1
								.is_none_or(|na| is_convex_dihedral(p00, p01, n1, na))
						{
							mask |= ACTIVE_EDGE_01;
						}
						if j + 1 >= self.length_samples - 1
							|| cell_normals(i, j + 1)
								.1
								.is_none_or(|na| is_convex_dihedral(p01, p11, n1, na))
						{
							mask |= ACTIVE_EDGE_12;
						}
						if n2_opt.is_none_or(|na| is_convex_dihedral(p11, p00, n1, na)) {
							mask |= ACTIVE_EDGE_20;
						}
					}
					callback(&tri1, mask);
				}

				if target_aabb.intersects(&tri2.bounds()) {
					let mut mask = 0u8;
					if let Some(n2) = n2_opt {
						if n1_opt.is_none_or(|na| is_convex_dihedral(p00, p11, n2, na)) {
							mask |= ACTIVE_EDGE_01;
						}
						if i + 1 >= self.width_samples - 1
							|| cell_normals(i + 1, j)
								.0
								.is_none_or(|na| is_convex_dihedral(p11, p10, n2, na))
						{
							mask |= ACTIVE_EDGE_12;
						}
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

	/// Finds the closest point on the heightfield surface to `local_point` within `max_dist_sq`.
	///
	/// Returns `(closest_local_point, outward_unit_normal, euclidean_distance)`.
	#[must_use]
	pub fn closest_point(&self, local_point: Vec3, max_dist_sq: f32) -> Option<(Vec3, Vec3, f32)> {
		if !local_point.is_finite() || max_dist_sq.is_nan() || max_dist_sq < 0.0 {
			return None;
		}
		if self.bounds.distance_squared_to_point(local_point) > max_dist_sq {
			return None;
		}

		let total_w = (self.width_samples - 1) as f32 * self.cell_size;
		let total_l = (self.length_samples - 1) as f32 * self.cell_size;
		let offset_x = if self.centered { total_w * 0.5 } else { 0.0 };
		let offset_z = if self.centered { total_l * 0.5 } else { 0.0 };

		let max_i = (self.width_samples - 2) as isize;
		let max_j = (self.length_samples - 2) as isize;

		let ci = (((local_point.x + offset_x) / self.cell_size).floor() as isize).clamp(0, max_i) as usize;
		let cj = (((local_point.z + offset_z) / self.cell_size).floor() as isize).clamp(0, max_j) as usize;

		let mut best_d2 = max_dist_sq;
		let mut best_pt = Vec3::ZERO;
		let mut best_tri_normal = Vec3::Y;
		let mut found = false;

		// Seed best_d2 from the cell directly beneath/nearest to local_point so the search radius is tight.
		self.test_cell_closest(
			local_point,
			ci,
			cj,
			max_dist_sq,
			&mut best_d2,
			&mut best_pt,
			&mut best_tri_normal,
			&mut found,
		);

		let (i0, i1, j0, j1) = if best_d2.is_finite() {
			let r = best_d2.sqrt();
			let i0 = (((local_point.x - r + offset_x) / self.cell_size).floor() as isize).clamp(0, max_i) as usize;
			let i1 = (((local_point.x + r + offset_x) / self.cell_size).floor() as isize).clamp(0, max_i) as usize;
			let j0 = (((local_point.z - r + offset_z) / self.cell_size).floor() as isize).clamp(0, max_j) as usize;
			let j1 = (((local_point.z + r + offset_z) / self.cell_size).floor() as isize).clamp(0, max_j) as usize;
			(i0, i1, j0, j1)
		} else {
			(0usize, max_i as usize, 0usize, max_j as usize)
		};

		for j in j0..=j1 {
			for i in i0..=i1 {
				if i == ci && j == cj {
					continue;
				}
				self.test_cell_closest(
					local_point,
					i,
					j,
					max_dist_sq,
					&mut best_d2,
					&mut best_pt,
					&mut best_tri_normal,
					&mut found,
				);
			}
		}

		if !found {
			return None;
		}
		let normal = if best_d2 > 1e-12 {
			try_normalize_vec3(local_point - best_pt).unwrap_or(best_tri_normal)
		} else {
			best_tri_normal
		};
		Some((best_pt, normal, best_d2.sqrt()))
	}

	#[allow(clippy::too_many_arguments)]
	fn test_cell_closest(
		&self,
		local_point: Vec3,
		i: usize,
		j: usize,
		max_dist_sq: f32,
		best_d2: &mut f32,
		best_pt: &mut Vec3,
		best_tri_normal: &mut Vec3,
		found: &mut bool,
	) {
		let p00 = self.get_vertex(i, j);
		let p10 = self.get_vertex(i + 1, j);
		let p01 = self.get_vertex(i, j + 1);
		let p11 = self.get_vertex(i + 1, j + 1);
		for tri in [Triangle::new(p00, p01, p11), Triangle::new(p00, p11, p10)] {
			if tri.bounds().distance_squared_to_point(local_point) > *best_d2 {
				continue;
			}
			let q = tri.closest_point(local_point);
			let d2 = (local_point - q).length_squared();
			if (!*found && d2 <= max_dist_sq) || d2 < *best_d2 {
				*best_d2 = d2;
				*best_pt = q;
				*best_tri_normal = try_normalize_vec3((tri.v1 - tri.v0).cross(tri.v2 - tri.v0)).unwrap_or(Vec3::Y);
				*found = true;
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn sample_field(centered: bool) -> HeightfieldData {
		let (nx, nz) = (6, 5);
		let heights = (0..nx * nz).map(|i| ((i * 13) % 7) as f32 * 0.25 - 0.5).collect();
		HeightfieldData::new(nx, nz, 2.0, heights, centered)
	}

	fn all_triangles(hf: &HeightfieldData) -> Vec<Triangle> {
		let mut v = Vec::new();
		let big = hf.bounds().expanded(Vec3::splat(10.0));
		hf.query_triangles(&big, |t| v.push(*t));
		v
	}

	#[test]
	fn construction_sanitizes_and_lays_out_vertices() {
		// Non-finite heights become 0, missing samples are padded, bad cell size falls back to 1.
		let hf = HeightfieldData::new(3, 3, f32::NAN, vec![1.0, f32::INFINITY, 2.0], false);
		assert_eq!(hf.cell_size(), 1.0);
		assert_eq!(hf.get_height(1, 0), 0.0);
		assert_eq!(hf.get_height(2, 2), 0.0);
		assert_eq!(hf.get_vertex(2, 1), Vec3::new(2.0, 0.0, 1.0));
		assert_eq!(hf.bounds().min.y, 0.0);
		assert_eq!(hf.bounds().max.y, 2.0);
		// Out-of-range coordinates clamp instead of panicking.
		assert_eq!(hf.get_height(99, 99), hf.get_height(2, 2));

		let c = sample_field(true);
		let u = sample_field(false);
		assert_eq!(c.get_vertex(0, 0).x, -5.0);
		assert_eq!(c.get_vertex(5, 4), Vec3::new(5.0, c.get_height(5, 4), 4.0));
		assert_eq!(u.get_vertex(0, 0).x, 0.0);
		assert!((c.bounds().center().x).abs() < 1e-6 && (c.bounds().center().z).abs() < 1e-6);

		// Degenerate sample counts are promoted to a 2x2 grid.
		let tiny = HeightfieldData::new(0, 1, 1.0, Vec::new(), false);
		assert_eq!((tiny.width_samples(), tiny.length_samples()), (2, 2));
	}

	#[test]
	fn triangle_query_covers_every_cell_and_respects_aabb() {
		for centered in [false, true] {
			let hf = sample_field(centered);
			let tris = all_triangles(&hf);
			assert_eq!(tris.len(), 2 * 5 * 4, "two triangles per cell");
			for t in &tris {
				let n = (t.v1 - t.v0).cross(t.v2 - t.v0);
				assert!(n.y > 0.0, "terrain triangles must face up (+Y), got {n:?}");
			}
			// A query around one interior vertex returns only nearby triangles.
			let v = hf.get_vertex(2, 2);
			let q = Aabb::new(v - Vec3::new(0.1, 10.0, 0.1), v + Vec3::new(0.1, 10.0, 0.1));
			let mut near = Vec::new();
			hf.query_triangles(&q, |t| near.push(*t));
			assert!(!near.is_empty() && near.len() <= 8, "got {} triangles", near.len());
			assert!(near.iter().all(|t| t.bounds().expanded(Vec3::splat(1e-4)).intersects(&q)));
			// Fully outside query.
			let mut none = 0;
			hf.query_triangles(&Aabb::new(Vec3::splat(100.0), Vec3::splat(101.0)), |_| none += 1);
			assert_eq!(none, 0);
		}
	}

	#[test]
	fn closest_point_matches_brute_force_and_respects_radius() {
		let hf = sample_field(true);
		let tris = all_triangles(&hf);
		let mut s = 3u32;
		let mut rnd = || {
			s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
			(s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
		};
		for _ in 0..150 {
			let p = Vec3::new(rnd() * 6.0, rnd() * 2.0, rnd() * 5.0);
			let brute = tris.iter().map(|t| (t.closest_point(p) - p).length()).fold(f32::MAX, f32::min);
			let (cp, n, d) = hf.closest_point(p, 1e6).expect("must find a point");
			assert!((d - brute).abs() < 1e-4, "hf d={d} brute={brute} at {p:?}");
			assert!(((cp - p).length() - d).abs() < 1e-4);
			assert!((n.length() - 1.0).abs() < 1e-3);
			if brute > 0.05 {
				assert!(hf.closest_point(p, (brute * 0.9) * (brute * 0.9)).is_none());
			}
		}
		assert!(hf.closest_point(Vec3::splat(f32::NAN), 1.0).is_none());
		assert!(hf.closest_point(Vec3::ZERO, -1.0).is_none());
	}
}
