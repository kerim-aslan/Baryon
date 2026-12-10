// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{ACTIVE_EDGE_01, ACTIVE_EDGE_12, ACTIVE_EDGE_20, ACTIVE_EDGES_ALL, Triangle, is_convex_dihedral};
use baryon_core::PhysicsError;
use baryon_math::{Aabb, Vec3, try_normalize_vec3};
use std::collections::BTreeMap;

type QuantizedEdgeKey = ([i64; 3], [i64; 3]);
type EdgeAdjacencyMap = BTreeMap<QuantizedEdgeKey, Vec<(usize, Vec3)>>;

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct MeshTriangleData {
	tri: Triangle,
	bounds: Aabb,
	centroid: Vec3,
	active_edges: u8,
}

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
	if a <= b { (a, b) } else { (b, a) }
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct MeshBvhNode {
	bounds: Aabb,
	left_first: u32,
	tri_count: u32,
}

/// Static triangle mesh accelerated by an 8-bin SAH bounding volume hierarchy
/// with precomputed active-edge flags to suppress internal seam ghost collisions.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StaticMeshData {
	triangles: Vec<MeshTriangleData>,
	nodes: Vec<MeshBvhNode>,
	bounds: Aabb,
}

impl StaticMeshData {
	/// Builds a static mesh and SAH BVH from vertex and triangle index buffers.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::DegenerateGeometry`] if any vertex has non-finite coordinates,
	/// or [`PhysicsError::InvalidValue`] if an index exceeds `vertices.len()`.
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
				bounds: Aabb::ZERO,
			});
		}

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

	/// Returns the local bounding box enclosing all mesh triangles.
	#[inline]
	#[must_use]
	pub const fn bounds(&self) -> Aabb {
		self.bounds
	}

	/// Returns the total number of triangles in this mesh.
	#[inline]
	#[must_use]
	pub const fn triangle_count(&self) -> usize {
		self.triangles.len()
	}

	/// Visits all triangles whose bounding boxes intersect `target_aabb`.
	pub fn query_triangles(&self, target_aabb: &Aabb, mut callback: impl FnMut(&Triangle)) {
		self.query_triangles_with_edges(target_aabb, |tri, _| callback(tri));
	}

	/// Visits all triangles intersecting `target_aabb`, providing each triangle's active-edge bitmask.
	pub fn query_triangles_with_edges(&self, target_aabb: &Aabb, mut callback: impl FnMut(&Triangle, u8)) {
		if self.nodes.is_empty() || !self.bounds.intersects(target_aabb) {
			return;
		}
		let mut stack = [0u32; 128];
		let mut sp = 1usize;
		stack[0] = 0u32;
		let mut overflow: Vec<u32> = Vec::new();
		while sp > 0 || !overflow.is_empty() {
			let node_idx = if let Some(top) = overflow.pop() {
				top
			} else {
				sp -= 1;
				stack[sp]
			};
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
			} else {
				for child in [node.left_first, node.left_first + 1] {
					if sp < stack.len() && overflow.is_empty() {
						stack[sp] = child;
						sp += 1;
					} else {
						overflow.push(child);
					}
				}
			}
		}
	}

	/// Traverses the BVH front-to-back along a swept ray `(origin, dir)` inflated by `expand`,
	/// pruning nodes and triangles farther than the tightening `best_t` distance bound.
	pub fn query_ray_swept(
		&self,
		origin: Vec3,
		dir: Vec3,
		expand: Vec3,
		max_dist: f32,
		mut callback: impl FnMut(&Triangle, &mut f32),
	) {
		if self.nodes.is_empty() || !origin.is_finite() || !dir.is_finite() || !max_dist.is_finite() || max_dist < 0.0
		{
			return;
		}
		let inv_dir = Vec3::new(
			if dir.x.abs() >= 1e-12 { dir.x.recip() } else { 0.0 },
			if dir.y.abs() >= 1e-12 { dir.y.recip() } else { 0.0 },
			if dir.z.abs() >= 1e-12 { dir.z.recip() } else { 0.0 },
		);
		let root_bounds = &self.nodes[0].bounds;
		if ray_aabb_slab_t(origin, dir, inv_dir, root_bounds.min - expand, root_bounds.max + expand, max_dist)
			.is_none()
		{
			return;
		}

		let mut best_t = max_dist;
		let mut stack = [(0u32, 0.0_f32); 128];
		let mut sp = 1usize;
		stack[0] = (0u32, 0.0_f32);
		let mut overflow: Vec<(u32, f32)> = Vec::new();

		while sp > 0 || !overflow.is_empty() {
			let (node_idx, node_t) = if let Some(top) = overflow.pop() {
				top
			} else {
				sp -= 1;
				stack[sp]
			};
			if node_t > best_t {
				continue;
			}
			let node = &self.nodes[node_idx as usize];
			if node.tri_count > 0 {
				let start = node.left_first as usize;
				let end = start + node.tri_count as usize;
				for td in &self.triangles[start..end] {
					if let Some(tri_t) =
						ray_aabb_slab_t(origin, dir, inv_dir, td.bounds.min - expand, td.bounds.max + expand, best_t)
						&& tri_t <= best_t
					{
						callback(&td.tri, &mut best_t);
					}
				}
			} else {
				let left = node.left_first as usize;
				let right = left + 1;
				let lb = &self.nodes[left].bounds;
				let rb = &self.nodes[right].bounds;
				let t_l = ray_aabb_slab_t(origin, dir, inv_dir, lb.min - expand, lb.max + expand, best_t);
				let t_r = ray_aabb_slab_t(origin, dir, inv_dir, rb.min - expand, rb.max + expand, best_t);
				let mut push_pair = |idx: u32, t: f32| {
					if sp < stack.len() && overflow.is_empty() {
						stack[sp] = (idx, t);
						sp += 1;
					} else {
						overflow.push((idx, t));
					}
				};
				match (t_l, t_r) {
					(Some(tl), Some(tr)) => {
						// Push farther child first so nearer child is popped first and tightens `best_t`.
						if tl <= tr {
							push_pair(right as u32, tr);
							push_pair(left as u32, tl);
						} else {
							push_pair(left as u32, tl);
							push_pair(right as u32, tr);
						}
					}
					(Some(tl), None) => push_pair(left as u32, tl),
					(None, Some(tr)) => push_pair(right as u32, tr),
					(None, None) => {}
				}
			}
		}
	}

	/// Finds the closest point on the mesh surface to `local_point` within `max_dist_sq`.
	///
	/// Returns `(closest_local_point, outward_unit_normal, euclidean_distance)`.
	#[must_use]
	pub fn closest_point(&self, local_point: Vec3, max_dist_sq: f32) -> Option<(Vec3, Vec3, f32)> {
		if self.nodes.is_empty() || !local_point.is_finite() || max_dist_sq.is_nan() || max_dist_sq < 0.0 {
			return None;
		}
		let root_d2 = self.nodes[0].bounds.distance_squared_to_point(local_point);
		if root_d2 > max_dist_sq {
			return None;
		}

		let mut best_d2 = max_dist_sq;
		let mut best_pt = Vec3::ZERO;
		let mut best_tri_normal = Vec3::Y;
		let mut found = false;

		let mut stack = [(0u32, 0.0_f32); 128];
		let mut sp = 1usize;
		stack[0] = (0u32, root_d2);
		let mut overflow: Vec<(u32, f32)> = Vec::new();

		while sp > 0 || !overflow.is_empty() {
			let (node_idx, node_d2) = if let Some(top) = overflow.pop() {
				top
			} else {
				sp -= 1;
				stack[sp]
			};
			if node_d2 > best_d2 {
				continue;
			}
			let node = &self.nodes[node_idx as usize];
			if node.tri_count > 0 {
				let start = node.left_first as usize;
				let end = start + node.tri_count as usize;
				for td in &self.triangles[start..end] {
					if td.bounds.distance_squared_to_point(local_point) > best_d2 {
						continue;
					}
					let q = td.tri.closest_point(local_point);
					let d2 = (local_point - q).length_squared();
					if (!found && d2 <= max_dist_sq) || d2 < best_d2 {
						best_d2 = d2;
						best_pt = q;
						best_tri_normal =
							try_normalize_vec3((td.tri.v1 - td.tri.v0).cross(td.tri.v2 - td.tri.v0)).unwrap_or(Vec3::Y);
						found = true;
					}
				}
			} else {
				let left = node.left_first as usize;
				let right = left + 1;
				let d2_l = self.nodes[left].bounds.distance_squared_to_point(local_point);
				let d2_r = self.nodes[right].bounds.distance_squared_to_point(local_point);
				let push_l = d2_l <= best_d2;
				let push_r = d2_r <= best_d2;
				let mut push_pair = |idx: u32, d2: f32| {
					if sp < stack.len() && overflow.is_empty() {
						stack[sp] = (idx, d2);
						sp += 1;
					} else {
						overflow.push((idx, d2));
					}
				};
				match (push_l, push_r) {
					(true, true) => {
						if d2_l <= d2_r {
							push_pair(right as u32, d2_r);
							push_pair(left as u32, d2_l);
						} else {
							push_pair(left as u32, d2_l);
							push_pair(right as u32, d2_r);
						}
					}
					(true, false) => push_pair(left as u32, d2_l),
					(false, true) => push_pair(right as u32, d2_r),
					(false, false) => {}
				}
			}
		}

		if !found {
			return None;
		}
		let normal = if best_d2 > 1e-12 {
			let n = try_normalize_vec3(local_point - best_pt).unwrap_or(best_tri_normal);
			if n.dot(best_tri_normal) < 0.0 && best_d2 < 1e-6 {
				best_tri_normal
			} else {
				n
			}
		} else {
			best_tri_normal
		};
		Some((best_pt, normal, best_d2.sqrt()))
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
			let b = (((td.centroid[axis] - axis_min) * inv_extent) as isize).clamp(0, (K_BINS - 1) as isize) as usize;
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
			((best_split as f32) * axis_extent / (K_BINS as f32)) + axis_min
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
			bounds: Aabb::ZERO,
			left_first: first as u32,
			tri_count: left_cnt as u32,
		});
		self.nodes.push(MeshBvhNode {
			bounds: Aabb::ZERO,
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

/// Returns the earliest ray entry distance `t >= 0.0` against `[min, max]` within `max_t`,
/// or `None` if the ray misses or enters beyond `max_t`.
#[inline]
fn ray_aabb_slab_t(origin: Vec3, dir: Vec3, inv_dir: Vec3, min: Vec3, max: Vec3, max_t: f32) -> Option<f32> {
	let mut t_min = 0.0_f32;
	let mut t_max = max_t;
	for axis in 0..3 {
		if dir[axis].abs() < 1e-12 {
			if origin[axis] < min[axis] || origin[axis] > max[axis] {
				return None;
			}
		} else {
			let t1 = (min[axis] - origin[axis]) * inv_dir[axis];
			let t2 = (max[axis] - origin[axis]) * inv_dir[axis];
			t_min = t_min.max(t1.min(t2));
			t_max = t_max.min(t1.max(t2));
			if t_min > t_max {
				return None;
			}
		}
	}
	Some(t_min)
}

#[cfg(test)]
mod tests {
	use super::*;

	fn bumpy_grid(g: usize) -> (Vec<Vec3>, Vec<u32>) {
		let mut v = Vec::new();
		for iz in 0..=g {
			for ix in 0..=g {
				let (x, z) = (ix as f32 - g as f32 * 0.5, iz as f32 - g as f32 * 0.5);
				v.push(Vec3::new(x, 0.4 * (x * 0.9).sin() + 0.3 * (z * 0.6).cos(), z));
			}
		}
		let w = (g + 1) as u32;
		let mut idx = Vec::new();
		for iz in 0..g as u32 {
			for ix in 0..g as u32 {
				let i = iz * w + ix;
				idx.extend_from_slice(&[i, i + w, i + 1, i + 1, i + w, i + w + 1]);
			}
		}
		(v, idx)
	}

	fn key(t: &Triangle) -> [i64; 9] {
		let q = |f: f32| (f * 1e4).round() as i64;
		[q(t.v0.x), q(t.v0.y), q(t.v0.z), q(t.v1.x), q(t.v1.y), q(t.v1.z), q(t.v2.x), q(t.v2.y), q(t.v2.z)]
	}

	struct Lcg(u32);
	impl Lcg {
		fn f(&mut self) -> f32 {
			self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
			(self.0 >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
		}
	}

	#[test]
	fn construction_validates_input() {
		let v = [Vec3::ZERO, Vec3::X, Vec3::Z];
		assert!(matches!(StaticMeshData::new(&v, &[0, 1, 3]), Err(PhysicsError::InvalidValue(_))));
		let bad = [Vec3::ZERO, Vec3::new(f32::NAN, 0.0, 0.0), Vec3::Z];
		assert!(matches!(StaticMeshData::new(&bad, &[0, 1, 2]), Err(PhysicsError::DegenerateGeometry)));

		let empty = StaticMeshData::new(&v, &[]).unwrap();
		let mut n = 0;
		empty.query_triangles(&Aabb::new(Vec3::splat(-10.0), Vec3::splat(10.0)), |_| n += 1);
		assert_eq!(n, 0);
		assert!(empty.closest_point(Vec3::ZERO, 100.0).is_none());

		let ok = StaticMeshData::new(&v, &[0, 1, 2]).unwrap();
		assert!((ok.bounds().max - Vec3::new(1.0, 0.0, 1.0)).length() < 1e-6);
	}

	#[test]
	fn bvh_aabb_query_matches_brute_force() {
		let (v, idx) = bumpy_grid(12);
		let mesh = StaticMeshData::new(&v, &idx).unwrap();
		let all: Vec<Triangle> = idx
			.as_chunks::<3>()
			.0
			.iter()
			.map(|&[a, b, c]| Triangle::new(v[a as usize], v[b as usize], v[c as usize]))
			.collect();
		let mut rng = Lcg(7);
		for _ in 0..100 {
			let c = Vec3::new(rng.f() * 7.0, rng.f(), rng.f() * 7.0);
			let he = Vec3::new(rng.f().abs() * 2.0, rng.f().abs(), rng.f().abs() * 2.0);
			let q = Aabb::new(c - he, c + he);
			let mut got: Vec<_> = Vec::new();
			mesh.query_triangles(&q, |t| got.push(key(t)));
			got.sort_unstable();
			let mut expected: Vec<_> = all.iter().filter(|t| t.bounds().intersects(&q)).map(key).collect();
			expected.sort_unstable();
			// The BVH may report a few extra candidates but must never miss one.
			for e in &expected {
				assert!(got.binary_search(e).is_ok(), "BVH missed a triangle overlapping {q:?}");
			}
			got.dedup();
			assert!(got.len() <= expected.len() + 8, "BVH returned far too many candidates");
		}
	}

	#[test]
	fn closest_point_matches_brute_force() {
		let (v, idx) = bumpy_grid(10);
		let mesh = StaticMeshData::new(&v, &idx).unwrap();
		let all: Vec<Triangle> = idx
			.as_chunks::<3>()
			.0
			.iter()
			.map(|&[a, b, c]| Triangle::new(v[a as usize], v[b as usize], v[c as usize]))
			.collect();
		let mut rng = Lcg(99);
		for _ in 0..150 {
			let p = Vec3::new(rng.f() * 6.0, rng.f() * 2.0, rng.f() * 6.0);
			let brute = all.iter().map(|t| (t.closest_point(p) - p).length()).fold(f32::MAX, f32::min);
			let (cp, n, d) = mesh.closest_point(p, 1e6).expect("closest point within huge radius");
			assert!((d - brute).abs() < 1e-4, "mesh d={d} brute={brute} at {p:?}");
			assert!(((cp - p).length() - d).abs() < 1e-4);
			assert!((n.length() - 1.0).abs() < 1e-3);
			// A radius smaller than the true distance must yield nothing.
			if brute > 0.05 {
				assert!(mesh.closest_point(p, (brute * 0.9) * (brute * 0.9)).is_none());
			}
		}
	}
}
