// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{ACTIVE_EDGE_01, ACTIVE_EDGE_12, ACTIVE_EDGE_20, ACTIVE_EDGES_ALL, Triangle, is_convex_dihedral};
use baryon_core::PhysicsError;
use baryon_math::{Aabb, F32x4, Mask32x4, Vec3, Vec3x4, Vec3x8, try_normalize_vec3};
use baryon_math::hint::{likely, unlikely};
use std::collections::BTreeMap;

type QuantizedEdgeKey = ([i64; 3], [i64; 3]);
type EdgeAdjacencyMap = BTreeMap<QuantizedEdgeKey, Vec<(usize, Vec3)>>;

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct MeshTriangleData {
	tri: Triangle,
	bounds: Aabb,
	face_normal: Vec3,
	active_edges: u8,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct BinBvhNode {
	bounds: Aabb,
	left_first: u32,
	tri_count: u32,
}

/// 8-wide flattened SAH BVH internal node storing 8 child AABBs and child/leaf tags.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct MeshBvh8Node {
	min: Vec3x8,
	max: Vec3x8,
	/// Index into `nodes` (when corresponding bit in `leaf_mask` is 0) or `leaves` (when bit is 1).
	children: [u32; 8],
	valid_mask: u8,
	leaf_mask: u8,
}

impl MeshBvh8Node {
	const EMPTY: Self = Self {
		min: Vec3x8::splat(Aabb::EMPTY.min),
		max: Vec3x8::splat(Aabb::EMPTY.max),
		children: [0; 8],
		valid_mask: 0,
		leaf_mask: 0,
	};
}

/// Up to 4 packed triangles laid out in 4-wide SoA for single-instruction Möller–Trumbore ray tests.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct LeafTri4 {
	v0: Vec3x4,
	e1: Vec3x4,
	e2: Vec3x4,
	/// Precomputed unnormalized `e1 × e2`; square root is deferred to the single winning hit.
	normal: Vec3x4,
	tri_start: u32,
	tri_count: u8,
	valid_mask: u8,
}

impl LeafTri4 {
	fn pack(tris: &[MeshTriangleData], tri_start: usize) -> Self {
		let count = tris.len().min(4);
		let mut v0_arr = [Vec3::ZERO; 4];
		let mut e1_arr = [Vec3::ZERO; 4];
		let mut e2_arr = [Vec3::ZERO; 4];
		let mut n_arr = [Vec3::Y; 4];
		let mut valid_mask = 0u8;
		for i in 0..count {
			let t = &tris[i].tri;
			let e1 = t.v1 - t.v0;
			let e2 = t.v2 - t.v0;
			v0_arr[i] = t.v0;
			e1_arr[i] = e1;
			e2_arr[i] = e2;
			n_arr[i] = e1.cross(e2);
			valid_mask |= 1u8 << i;
		}
		Self {
			v0: Vec3x4::from_vecs(v0_arr),
			e1: Vec3x4::from_vecs(e1_arr),
			e2: Vec3x4::from_vecs(e2_arr),
			normal: Vec3x4::from_vecs(n_arr),
			tri_start: tri_start as u32,
			tri_count: count as u8,
			valid_mask,
		}
	}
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

/// Static triangle mesh accelerated by an 8-wide flat SAH BVH, 4-wide SoA leaf triangles,
/// and precomputed active-edge flags to suppress internal seam ghost collisions.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StaticMeshData {
	triangles: Vec<MeshTriangleData>,
	nodes: Vec<MeshBvh8Node>,
	leaves: Vec<LeafTri4>,
	bounds: Aabb,
}

impl StaticMeshData {
	/// Builds a static mesh, flat 8-wide SAH BVH, and 4-wide SoA leaves from vertex and index buffers.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::DegenerateGeometry`] if any vertex has non-finite coordinates,
	/// or [`PhysicsError::InvalidValue`] if an index exceeds `vertices.len()`.
	pub fn new(vertices: &[Vec3], indices: &[u32]) -> Result<Self, PhysicsError> {
		if vertices.iter().any(|v| !v.is_finite()) {
			return Err(PhysicsError::DegenerateGeometry);
		}
		let tri_cap = indices.len() / 3;
		let mut triangles = Vec::with_capacity(tri_cap);
		let mut centroids = Vec::with_capacity(tri_cap);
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
			let face_normal = try_normalize_vec3((v1 - v0).cross(v2 - v0)).unwrap_or(Vec3::Y);
			min_b = min_b.min(tb.min);
			max_b = max_b.max(tb.max);
			centroids.push(centroid);
			triangles.push(MeshTriangleData {
				tri,
				bounds: tb,
				face_normal,
				active_edges: ACTIVE_EDGES_ALL,
			});
		}

		if triangles.is_empty() {
			return Ok(Self {
				triangles,
				nodes: Vec::new(),
				leaves: Vec::new(),
				bounds: Aabb::ZERO,
			});
		}

		let mut edge_map: EdgeAdjacencyMap = BTreeMap::new();
		let mut valid_face_normals: Vec<Option<Vec3>> = Vec::with_capacity(triangles.len());
		for (t_idx, td) in triangles.iter().enumerate() {
			let n = try_normalize_vec3((td.tri.v1 - td.tri.v0).cross(td.tri.v2 - td.tri.v0));
			valid_face_normals.push(n);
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
			let Some(n_self) = valid_face_normals[t_idx] else {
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
		let mut bin_nodes = Vec::with_capacity(triangles.len() * 2);
		bin_nodes.push(BinBvhNode {
			bounds,
			left_first: 0,
			tri_count: triangles.len() as u32,
		});
		subdivide_bin_bvh(&mut triangles, &mut centroids, &mut bin_nodes, 0);

		let mut nodes = Vec::with_capacity((bin_nodes.len() / 4).max(1));
		let mut leaves = Vec::with_capacity((triangles.len() / 2).max(1));
		collapse_bin_to_bvh8(&triangles, &bin_nodes, &mut nodes, &mut leaves);

		Ok(Self {
			triangles,
			nodes,
			leaves,
			bounds,
		})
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

	/// Casts a local-space ray `(origin, dir)` up to `max_dist` against the flat 8-wide BVH
	/// and 4-wide SoA leaf triangles, deferring unit-normal normalization to the winning hit.
	#[must_use]
	pub fn raycast_local(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<(f32, Vec3)> {
		if unlikely(self.nodes.is_empty() || !origin.is_finite() || !dir.is_finite() || !max_dist.is_finite() || max_dist < 0.0) {
			return None;
		}
		let mut parallel_mask = 0u8;
		let mut inv_dir = Vec3::ZERO;
		for axis in 0..3 {
			let d = dir[axis];
			if d.abs() < 1e-12 {
				parallel_mask |= 1 << axis;
			} else {
				inv_dir[axis] = 1.0 / d;
			}
		}

		let root_hit = if likely(parallel_mask == 0) {
			self.bounds.test_ray_inv_fast(origin, inv_dir, max_dist)
		} else {
			self.bounds.test_ray_inv(origin, inv_dir, parallel_mask, max_dist)
		};
		let root_t = root_hit?;

		let mut best_t = max_dist;
		let mut best_raw_normal = Vec3::Y;
		let mut hit_any = false;

		let orig4 = Vec3x4::splat(origin);
		let dir4 = Vec3x4::splat(dir);
		let orig8 = Vec3x8::splat(origin);
		let inv_dir8 = Vec3x8::splat(inv_dir);

		let mut stack = [(0u32, 0.0_f32); 128];
		let mut sp = 1usize;
		stack[0] = (0u32, root_t);
		let mut overflow: Vec<(u32, f32)> = Vec::new();

		while sp > 0 || !overflow.is_empty() {
			let (node_idx, node_t) = if sp > 0 {
				sp -= 1;
				stack[sp]
			} else {
				overflow.pop().unwrap()
			};
			if node_t > best_t {
				continue;
			}

			let node = &self.nodes[node_idx as usize];
			let (t_enters, raw_mask) = if likely(parallel_mask == 0) {
				Vec3x8::ray_slab_8wide(node.min, node.max, orig8, inv_dir8, best_t)
			} else {
				ray_slab_8wide_slow(node, origin, inv_dir, parallel_mask, best_t)
			};

			let hit_mask = raw_mask & node.valid_mask;
			let mut leaf_hits = hit_mask & node.leaf_mask;
			while leaf_hits != 0 {
				let lane = leaf_hits.trailing_zeros() as usize;
				leaf_hits &= leaf_hits - 1;
				if t_enters[lane] <= best_t {
					let leaf = &self.leaves[node.children[lane] as usize];
					if let Some((t, raw_n)) = test_leaf_tri4_ray(leaf, orig4, dir4, best_t, hit_any) {
						best_t = t;
						best_raw_normal = raw_n;
						hit_any = true;
					}
				}
			}

			let mut internal_hits = hit_mask & !node.leaf_mask;
			if internal_hits != 0 {
				let mut children_hits = [(0u32, 0.0_f32); 8];
				let mut count = 0usize;
				while internal_hits != 0 {
					let lane = internal_hits.trailing_zeros() as usize;
					internal_hits &= internal_hits - 1;
					let t_c = t_enters[lane];
					if t_c <= best_t {
						children_hits[count] = (node.children[lane], t_c);
						count += 1;
					}
				}
				// Sort descending so nearest child stays on stack top and tightens `best_t`.
				for i in 1..count {
					let key = children_hits[i];
					let mut j = i;
					while j > 0 && children_hits[j - 1].1 < key.1 {
						children_hits[j] = children_hits[j - 1];
						j -= 1;
					}
					children_hits[j] = key;
				}
				for &(c_idx, c_t) in &children_hits[..count] {
					if sp < stack.len() && overflow.is_empty() {
						stack[sp] = (c_idx, c_t);
						sp += 1;
					} else {
						overflow.push((c_idx, c_t));
					}
				}
			}
		}

		if !hit_any {
			return None;
		}
		let mut n = try_normalize_vec3(best_raw_normal).unwrap_or(Vec3::Y);
		if n.dot(dir) > 0.0 {
			n = -n;
		}
		Some((best_t, n))
	}

	/// Visits all triangles whose bounding boxes intersect `target_aabb`.
	pub fn query_triangles(&self, target_aabb: &Aabb, mut callback: impl FnMut(&Triangle)) {
		self.query_triangles_with_edges(target_aabb, |tri, _| callback(tri));
	}

	/// Returns the triangle and active-edge bitmask at `tri_id`, if valid.
	#[inline]
	#[must_use]
	pub fn triangle_with_edges(&self, tri_id: u32) -> Option<(&Triangle, u8)> {
		self.triangles
			.get(tri_id as usize)
			.map(|td| (&td.tri, td.active_edges))
	}

	/// Returns the triangle, its AABB, and active-edge bitmask at `tri_id`, if valid.
	#[inline]
	#[must_use]
	pub fn triangle_bounds_with_edges(&self, tri_id: u32) -> Option<(&Aabb, &Triangle, u8)> {
		self.triangles
			.get(tri_id as usize)
			.map(|td| (&td.bounds, &td.tri, td.active_edges))
	}

	/// Visits all triangles intersecting `target_aabb`, providing each triangle's active-edge bitmask.
	pub fn query_triangles_with_edges(&self, target_aabb: &Aabb, mut callback: impl FnMut(&Triangle, u8)) {
		self.query_triangles_with_edges_indexed(target_aabb, |_, tri, edges| callback(tri, edges));
	}

	/// Visits all triangles intersecting `target_aabb`, providing each triangle's index and active-edge bitmask.
	pub fn query_triangles_with_edges_indexed(&self, target_aabb: &Aabb, mut callback: impl FnMut(u32, &Triangle, u8)) {
		if self.nodes.is_empty() || !self.bounds.intersects(target_aabb) {
			return;
		}
		let q_min = Vec3x8::splat(target_aabb.min);
		let q_max = Vec3x8::splat(target_aabb.max);

		let mut stack = [0u32; 128];
		let mut sp = 1usize;
		stack[0] = 0u32;
		let mut overflow: Vec<u32> = Vec::new();
		while sp > 0 || !overflow.is_empty() {
			let node_idx = if sp > 0 {
				sp -= 1;
				stack[sp]
			} else {
				overflow.pop().unwrap()
			};
			let node = &self.nodes[node_idx as usize];
			let hit_mask = Vec3x8::aabb_overlap_mask(node.min, node.max, q_min, q_max) & node.valid_mask;
			let mut leaf_hits = hit_mask & node.leaf_mask;
			while leaf_hits != 0 {
				let lane = leaf_hits.trailing_zeros() as usize;
				leaf_hits &= leaf_hits - 1;
				let leaf = &self.leaves[node.children[lane] as usize];
				let start = leaf.tri_start as usize;
				let end = start + leaf.tri_count as usize;
				for idx in start..end {
					let td = &self.triangles[idx];
					if td.bounds.intersects(target_aabb) {
						callback(idx as u32, &td.tri, td.active_edges);
					}
				}
			}

			let mut internal_hits = hit_mask & !node.leaf_mask;
			while internal_hits != 0 {
				let lane = internal_hits.trailing_zeros() as usize;
				internal_hits &= internal_hits - 1;
				let child = node.children[lane];
				if sp < stack.len() && overflow.is_empty() {
					stack[sp] = child;
					sp += 1;
				} else {
					overflow.push(child);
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
		self.query_ray_swept_with_edges(origin, dir, expand, max_dist, |tri, _, best_t| {
			callback(tri, best_t);
		});
	}

	/// Traverses the BVH front-to-back along a swept ray `(origin, dir)` inflated by `expand`,
	/// pruning nodes and triangles farther than `best_t` and providing each triangle's active-edge mask.
	pub fn query_ray_swept_with_edges(
		&self,
		origin: Vec3,
		dir: Vec3,
		expand: Vec3,
		max_dist: f32,
		mut callback: impl FnMut(&Triangle, u8, &mut f32),
	) {
		if self.nodes.is_empty() || !origin.is_finite() || !dir.is_finite() || !max_dist.is_finite() || max_dist < 0.0
		{
			return;
		}
		let mut parallel_mask = 0u8;
		let mut inv_dir = Vec3::ZERO;
		for axis in 0..3 {
			let d = dir[axis];
			if d.abs() < 1e-12 {
				parallel_mask |= 1 << axis;
			} else {
				inv_dir[axis] = d.recip();
			}
		}
		let root_t = if likely(parallel_mask == 0) {
			Aabb::new(self.bounds.min - expand, self.bounds.max + expand).test_ray_inv_fast(origin, inv_dir, max_dist)
		} else {
			Aabb::new(self.bounds.min - expand, self.bounds.max + expand).test_ray_inv(
				origin,
				inv_dir,
				parallel_mask,
				max_dist,
			)
		};
		let Some(root_t) = root_t else {
			return;
		};

		let mut best_t = max_dist;
		let orig8 = Vec3x8::splat(origin);
		let inv_dir8 = Vec3x8::splat(inv_dir);
		let exp8 = Vec3x8::splat(expand);
		let mut stack = [(0u32, 0.0_f32); 128];
		let mut sp = 1usize;
		stack[0] = (0u32, root_t);
		let mut overflow: Vec<(u32, f32)> = Vec::new();

		while sp > 0 || !overflow.is_empty() {
			let (node_idx, node_t) = if sp > 0 {
				sp -= 1;
				stack[sp]
			} else {
				overflow.pop().unwrap()
			};
			if node_t > best_t {
				continue;
			}
			let node = &self.nodes[node_idx as usize];
			let (t_enters, raw_mask) = if likely(parallel_mask == 0) {
				Vec3x8::ray_slab_8wide(node.min - exp8, node.max + exp8, orig8, inv_dir8, best_t)
			} else {
				let mins = (node.min - exp8).to_vecs();
				let maxs = (node.max + exp8).to_vecs();
				let mut t_arr = [f32::INFINITY; 8];
				let mut mask = 0u8;
				for k in 0..8 {
					if (node.valid_mask & (1 << k)) != 0
						&& let Some(t) = Aabb::new(mins[k], maxs[k]).test_ray_inv(origin, inv_dir, parallel_mask, best_t)
					{
						t_arr[k] = t;
						mask |= 1u8 << k;
					}
				}
				(t_arr, mask)
			};

			let hit_mask = raw_mask & node.valid_mask;
			let mut leaf_hits = hit_mask & node.leaf_mask;
			while leaf_hits != 0 {
				let lane = leaf_hits.trailing_zeros() as usize;
				leaf_hits &= leaf_hits - 1;
				if t_enters[lane] <= best_t {
					let leaf = &self.leaves[node.children[lane] as usize];
					let start = leaf.tri_start as usize;
					let end = start + leaf.tri_count as usize;
					for td in &self.triangles[start..end] {
						let tri_hit = if likely(parallel_mask == 0) {
							Aabb::new(td.bounds.min - expand, td.bounds.max + expand)
								.test_ray_inv_fast(origin, inv_dir, best_t)
						} else {
							Aabb::new(td.bounds.min - expand, td.bounds.max + expand).test_ray_inv(
								origin,
								inv_dir,
								parallel_mask,
								best_t,
							)
						};
						if let Some(tri_t) = tri_hit
							&& tri_t <= best_t
						{
							callback(&td.tri, td.active_edges, &mut best_t);
						}
					}
				}
			}

			let mut internal_hits = hit_mask & !node.leaf_mask;
			if internal_hits != 0 {
				let mut children_hits = [(0u32, 0.0_f32); 8];
				let mut count = 0usize;
				while internal_hits != 0 {
					let lane = internal_hits.trailing_zeros() as usize;
					internal_hits &= internal_hits - 1;
					let t_c = t_enters[lane];
					if t_c <= best_t {
						children_hits[count] = (node.children[lane], t_c);
						count += 1;
					}
				}
				for i in 1..count {
					let key = children_hits[i];
					let mut j = i;
					while j > 0 && children_hits[j - 1].1 < key.1 {
						children_hits[j] = children_hits[j - 1];
						j -= 1;
					}
					children_hits[j] = key;
				}
				for &(c_idx, c_t) in &children_hits[..count] {
					if sp < stack.len() && overflow.is_empty() {
						stack[sp] = (c_idx, c_t);
						sp += 1;
					} else {
						overflow.push((c_idx, c_t));
					}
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
		let root_d2 = self.bounds.distance_squared_to_point(local_point);
		if root_d2 > max_dist_sq {
			return None;
		}

		let mut best_d2 = max_dist_sq;
		let mut best_pt = Vec3::ZERO;
		let mut best_tri_normal = Vec3::Y;
		let mut found = false;

		let pt8 = Vec3x8::splat(local_point);
		let mut stack = [(0u32, 0.0_f32); 128];
		let mut sp = 1usize;
		stack[0] = (0u32, root_d2);
		let mut overflow: Vec<(u32, f32)> = Vec::new();

		while sp > 0 || !overflow.is_empty() {
			let (node_idx, node_d2) = if sp > 0 {
				sp -= 1;
				stack[sp]
			} else {
				overflow.pop().unwrap()
			};
			if node_d2 > best_d2 {
				continue;
			}

			let node = &self.nodes[node_idx as usize];
			let d2s = Vec3x8::aabb_distance_squared_8wide(node.min, node.max, pt8);

			let mut leaf_bits = node.valid_mask & node.leaf_mask;
			while leaf_bits != 0 {
				let lane = leaf_bits.trailing_zeros() as usize;
				leaf_bits &= leaf_bits - 1;
				if d2s[lane] > best_d2 {
					continue;
				}
				let leaf = &self.leaves[node.children[lane] as usize];
				let start = leaf.tri_start as usize;
				let end = start + leaf.tri_count as usize;
				for td in &self.triangles[start..end] {
					if td.bounds.distance_squared_to_point(local_point) > best_d2 {
						continue;
					}
					let q = td.tri.closest_point(local_point);
					let d2 = (local_point - q).length_squared();
					if (!found && d2 <= max_dist_sq) || d2 < best_d2 {
						best_d2 = d2;
						best_pt = q;
						best_tri_normal = td.face_normal;
						found = true;
					}
				}
			}

			let mut internal_bits = node.valid_mask & !node.leaf_mask;
			if internal_bits != 0 {
				let mut children_hits = [(0u32, 0.0_f32); 8];
				let mut count = 0usize;
				while internal_bits != 0 {
					let lane = internal_bits.trailing_zeros() as usize;
					internal_bits &= internal_bits - 1;
					let d2 = d2s[lane];
					if d2 <= best_d2 {
						children_hits[count] = (node.children[lane], d2);
						count += 1;
					}
				}
				for i in 1..count {
					let key = children_hits[i];
					let mut j = i;
					while j > 0 && children_hits[j - 1].1 < key.1 {
						children_hits[j] = children_hits[j - 1];
						j -= 1;
					}
					children_hits[j] = key;
				}
				for &(c_idx, c_d2) in &children_hits[..count] {
					if sp < stack.len() && overflow.is_empty() {
						stack[sp] = (c_idx, c_d2);
						sp += 1;
					} else {
						overflow.push((c_idx, c_d2));
					}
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
}

#[inline]
fn test_leaf_tri4_ray(leaf: &LeafTri4, orig4: Vec3x4, dir4: Vec3x4, mut best_t: f32, hit_any: bool) -> Option<(f32, Vec3)> {
	let h = dir4.cross(leaf.e2);
	let a = leaf.e1.dot(h);
	let det_ok = a.abs().cmp_ge_mask(F32x4::splat(1e-7));
	let safe_a = F32x4::select_mask(det_ok, a, F32x4::ONE);
	let f = F32x4::ONE / safe_a;
	let s = orig4 - leaf.v0;
	let u = f * s.dot(h);
	let q = s.cross(leaf.e1);
	let v = f * dir4.dot(q);
	let t = f * leaf.e2.dot(q);

	let hit_mask: Mask32x4 = det_ok
		& u.cmp_ge_mask(F32x4::ZERO)
		& u.cmp_le_mask(F32x4::ONE)
		& v.cmp_ge_mask(F32x4::ZERO)
		& (u + v).cmp_le_mask(F32x4::ONE)
		& t.cmp_ge_mask(F32x4::ZERO)
		& t.cmp_le_mask(F32x4::splat(best_t));

	let mut bits = hit_mask.bitmask() & leaf.valid_mask;
	if bits == 0 {
		return None;
	}
	let t_arr = t.to_array();
	let nx = leaf.normal.x.to_array();
	let ny = leaf.normal.y.to_array();
	let nz = leaf.normal.z.to_array();
	let mut any = false;
	let mut best_n = Vec3::Y;
	while bits != 0 {
		let lane = bits.trailing_zeros() as usize;
		bits &= bits - 1;
		let cand_t = t_arr[lane];
		if (!hit_any && !any) || cand_t < best_t {
			best_t = cand_t;
			best_n = Vec3::new(nx[lane], ny[lane], nz[lane]);
			any = true;
		}
	}
	any.then_some((best_t, best_n))
}

#[cold]
fn ray_slab_8wide_slow(node: &MeshBvh8Node, origin: Vec3, inv_dir: Vec3, parallel_mask: u8, max_t: f32) -> ([f32; 8], u8) {
	let mins = node.min.to_vecs();
	let maxs = node.max.to_vecs();
	let mut t_arr = [f32::INFINITY; 8];
	let mut mask = 0u8;
	for k in 0..8 {
		if (node.valid_mask & (1 << k)) != 0
			&& let Some(t) = Aabb::new(mins[k], maxs[k]).test_ray_inv(origin, inv_dir, parallel_mask, max_t)
		{
			t_arr[k] = t;
			mask |= 1u8 << k;
		}
	}
	(t_arr, mask)
}

fn update_bin_node_bounds(triangles: &[MeshTriangleData], nodes: &mut [BinBvhNode], node_idx: usize) {
	let first = nodes[node_idx].left_first as usize;
	let count = nodes[node_idx].tri_count as usize;
	let mut min_b = Vec3::splat(1e10);
	let mut max_b = Vec3::splat(-1e10);
	for td in &triangles[first..first + count] {
		min_b = min_b.min(td.bounds.min);
		max_b = max_b.max(td.bounds.max);
	}
	nodes[node_idx].bounds = Aabb::new(min_b, max_b);
}

fn subdivide_bin_bvh(
	triangles: &mut [MeshTriangleData],
	centroids: &mut [Vec3],
	nodes: &mut Vec<BinBvhNode>,
	node_idx: usize,
) {
	let first = nodes[node_idx].left_first as usize;
	let count = nodes[node_idx].tri_count as usize;
	if count <= 4 {
		return;
	}

	let mut c_min = Vec3::splat(1e10);
	let mut c_max = Vec3::splat(-1e10);
	for &c in &centroids[first..first + count] {
		c_min = c_min.min(c);
		c_max = c_max.max(c);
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

	let left_cnt = if axis_extent < 1e-6 {
		count / 2
	} else {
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
		for (td, c) in triangles[first..first + count]
			.iter()
			.zip(centroids[first..first + count].iter())
		{
			let b = (((c[axis] - axis_min) * inv_extent) as isize).clamp(0, (K_BINS - 1) as isize) as usize;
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
			if centroids[i][axis] < split_pos {
				i += 1;
			} else {
				triangles.swap(i, j);
				centroids.swap(i, j);
				if j == 0 {
					break;
				}
				j -= 1;
			}
		}

		let lc = i - first;
		if lc == 0 || lc == count {
			count / 2
		} else {
			lc
		}
	};

	let left_child_idx = nodes.len() as u32;
	nodes.push(BinBvhNode {
		bounds: Aabb::ZERO,
		left_first: first as u32,
		tri_count: left_cnt as u32,
	});
	nodes.push(BinBvhNode {
		bounds: Aabb::ZERO,
		left_first: (first + left_cnt) as u32,
		tri_count: (count - left_cnt) as u32,
	});

	nodes[node_idx].left_first = left_child_idx;
	nodes[node_idx].tri_count = 0;

	update_bin_node_bounds(triangles, nodes, left_child_idx as usize);
	update_bin_node_bounds(triangles, nodes, left_child_idx as usize + 1);
	subdivide_bin_bvh(triangles, centroids, nodes, left_child_idx as usize);
	subdivide_bin_bvh(triangles, centroids, nodes, left_child_idx as usize + 1);
}

fn collapse_bin_to_bvh8(
	triangles: &[MeshTriangleData],
	bin_nodes: &[BinBvhNode],
	out_nodes: &mut Vec<MeshBvh8Node>,
	out_leaves: &mut Vec<LeafTri4>,
) {
	if bin_nodes[0].tri_count > 0 {
		let first = bin_nodes[0].left_first as usize;
		let count = bin_nodes[0].tri_count as usize;
		let leaf_idx = out_leaves.len() as u32;
		out_leaves.push(LeafTri4::pack(&triangles[first..first + count], first));
		let mut mins = [Aabb::EMPTY.min; 8];
		let mut maxs = [Aabb::EMPTY.max; 8];
		mins[0] = bin_nodes[0].bounds.min;
		maxs[0] = bin_nodes[0].bounds.max;
		let mut children = [0u32; 8];
		children[0] = leaf_idx;
		out_nodes.push(MeshBvh8Node {
			min: Vec3x8::from_vecs(mins),
			max: Vec3x8::from_vecs(maxs),
			children,
			valid_mask: 1,
			leaf_mask: 1,
		});
		return;
	}

	out_nodes.push(MeshBvh8Node::EMPTY);
	let mut work: Vec<(usize, u32)> = Vec::new();
	work.push((0, 0));

	while let Some((bvh8_idx, bin_idx)) = work.pop() {
		let root_left = bin_nodes[bin_idx as usize].left_first;
		let mut frontier = [0u32; 8];
		frontier[0] = root_left;
		frontier[1] = root_left + 1;
		let mut f_len = 2usize;

		while f_len < 8 {
			let mut best_slot = usize::MAX;
			let mut best_area = -1.0_f32;
			for slot in 0..f_len {
				let bn = &bin_nodes[frontier[slot] as usize];
				if bn.tri_count == 0 {
					let area = bn.bounds.surface_area();
					if area > best_area {
						best_area = area;
						best_slot = slot;
					}
				}
			}
			if best_slot == usize::MAX {
				break;
			}
			let expand_left = bin_nodes[frontier[best_slot] as usize].left_first;
			frontier[best_slot] = expand_left;
			frontier[f_len] = expand_left + 1;
			f_len += 1;
		}

		let mut mins = [Aabb::EMPTY.min; 8];
		let mut maxs = [Aabb::EMPTY.max; 8];
		let mut children = [0u32; 8];
		let mut valid_mask = 0u8;
		let mut leaf_mask = 0u8;

		for lane in 0..f_len {
			let c_bin = frontier[lane] as usize;
			let bn = &bin_nodes[c_bin];
			mins[lane] = bn.bounds.min;
			maxs[lane] = bn.bounds.max;
			valid_mask |= 1u8 << lane;

			if bn.tri_count > 0 {
				let first = bn.left_first as usize;
				let count = bn.tri_count as usize;
				let leaf_idx = out_leaves.len() as u32;
				out_leaves.push(LeafTri4::pack(&triangles[first..first + count], first));
				children[lane] = leaf_idx;
				leaf_mask |= 1u8 << lane;
			} else {
				let child_bvh8_idx = out_nodes.len();
				out_nodes.push(MeshBvh8Node::EMPTY);
				children[lane] = child_bvh8_idx as u32;
				work.push((child_bvh8_idx, c_bin as u32));
			}
		}

		out_nodes[bvh8_idx] = MeshBvh8Node {
			min: Vec3x8::from_vecs(mins),
			max: Vec3x8::from_vecs(maxs),
			children,
			valid_mask,
			leaf_mask,
		};
	}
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
		let h = ok.raycast_local(Vec3::new(0.25, 2.0, 0.25), Vec3::NEG_Y, 10.0).unwrap();
		assert!((h.0 - 2.0).abs() < 1e-5);
		assert!((h.1 - Vec3::Y).length() < 1e-5);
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

	#[test]
	fn bvh8_raycast_matches_brute_force() {
		let (v, idx) = bumpy_grid(10);
		let mesh = StaticMeshData::new(&v, &idx).unwrap();
		let all: Vec<Triangle> = idx
			.as_chunks::<3>()
			.0
			.iter()
			.map(|&[a, b, c]| Triangle::new(v[a as usize], v[b as usize], v[c as usize]))
			.collect();
		let mut rng = Lcg(123);
		for _ in 0..150 {
			let origin = Vec3::new(rng.f() * 6.0, 5.0 + rng.f(), rng.f() * 6.0);
			let target = Vec3::new(rng.f() * 4.0, 0.0, rng.f() * 4.0);
			let dir = (target - origin).normalize();
			let mut expected_t = 30.0_f32;
			let mut expected_any = false;
			for t in &all {
				let e1 = t.v1 - t.v0;
				let e2 = t.v2 - t.v0;
				let h = dir.cross(e2);
				let a = e1.dot(h);
				if a.abs() < 1e-7 {
					continue;
				}
				let f = 1.0 / a;
				let s = origin - t.v0;
				let u = f * s.dot(h);
				if !(0.0..=1.0).contains(&u) {
					continue;
				}
				let q = s.cross(e1);
				let vv = f * dir.dot(q);
				if vv < 0.0 || u + vv > 1.0 {
					continue;
				}
				let cand_t = f * e2.dot(q);
				if cand_t >= 0.0 && cand_t <= expected_t {
					expected_t = cand_t;
					expected_any = true;
				}
			}
			let got = mesh.raycast_local(origin, dir, 30.0);
			match (got, expected_any) {
				(Some((gt, _)), true) => assert!((gt - expected_t).abs() < 1e-4, "got={gt} expected={expected_t}"),
				(None, false) => {}
				(g, e) => panic!("raycast mismatch: got={g:?} expected_any={e}"),
			}
		}
	}
}
