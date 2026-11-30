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
			vx = total_w.mul_add(-0.5, vx);
			vz = total_l.mul_add(-0.5, vz);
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
}
