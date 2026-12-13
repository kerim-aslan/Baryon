// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use baryon_math::{Aabb, Ray, Vec3, Vec3x4};

const NONE: u32 = u32::MAX;

#[cfg(feature = "serde")]
mod opt_u32_sentinel {
	use super::NONE;
	use serde::{Deserialize, Deserializer, Serialize, Serializer};

	#[allow(clippy::trivially_copy_pass_by_ref)]
	pub fn serialize<S: Serializer>(val: &u32, s: S) -> Result<S::Ok, S::Error> {
		let opt = if *val == NONE { None } else { Some(*val) };
		opt.serialize(s)
	}

	pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
		let opt = Option::<u32>::deserialize(d)?;
		Ok(opt.unwrap_or(NONE))
	}
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct BvhNode<T: Copy + Eq> {
	aabb: Aabb,
	payload: Option<T>,
	#[cfg_attr(feature = "serde", serde(with = "opt_u32_sentinel"))]
	parent: u32,
	#[cfg_attr(feature = "serde", serde(with = "opt_u32_sentinel"))]
	left: u32,
	#[cfg_attr(feature = "serde", serde(with = "opt_u32_sentinel"))]
	right: u32,
	height: i32,
}

impl<T: Copy + Eq> BvhNode<T> {
	const fn new_empty() -> Self {
		Self {
			aabb: Aabb::ZERO,
			payload: None,
			parent: NONE,
			left: NONE,
			right: NONE,
			height: -1,
		}
	}

	#[inline]
	const fn is_leaf(&self) -> bool {
		self.left == NONE
	}
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct QuadAabb4 {
	min: Vec3x4,
	max: Vec3x4,
	children: [u32; 4],
	valid_mask: u8,
}

impl QuadAabb4 {
	const EMPTY: Self = Self {
		min: Vec3x4::splat(Aabb::EMPTY.min),
		max: Vec3x4::splat(Aabb::EMPTY.max),
		children: [NONE; 4],
		valid_mask: 0,
	};
}

/// Arena-based AVL-balanced dynamic AABB tree using compact `u32` indices.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DynamicBvh<T: Copy + Eq> {
	nodes: Vec<BvhNode<T>>,
	#[cfg_attr(feature = "serde", serde(default))]
	quads: Vec<QuadAabb4>,
	root: Option<u32>,
	free_list: Option<u32>,
	update_leaf_calls: u64,
	#[cfg_attr(feature = "serde", serde(skip))]
	refit_counter: u64,
	#[cfg_attr(feature = "serde", serde(skip))]
	defer_quad_refresh: bool,
	#[cfg_attr(feature = "serde", serde(skip))]
	quads_dirty: bool,
}

impl<T: Copy + Eq> Default for DynamicBvh<T> {
	#[inline]
	fn default() -> Self {
		Self::new()
	}
}

impl<T: Copy + Eq> DynamicBvh<T> {
	/// Default fat-AABB padding applied to dynamic and kinematic BVH leaves.
	pub const DEFAULT_FAT_MARGIN: f32 = 0.03;
	/// Tight fat-AABB padding applied to static BVH leaves.
	pub const STATIC_FAT_MARGIN: f32 = 0.001;

	/// Creates an empty dynamic BVH.
	#[must_use]
	pub fn new() -> Self {
		Self {
			nodes: Vec::with_capacity(256),
			quads: Vec::with_capacity(256),
			root: None,
			free_list: None,
			update_leaf_calls: 0,
			refit_counter: 0,
			defer_quad_refresh: false,
			quads_dirty: false,
		}
	}

	/// Returns `true` if the BVH contains no leaves.
	#[inline]
	#[must_use]
	pub const fn is_empty(&self) -> bool {
		self.root.is_none()
	}

	/// Removes all leaves and resets internal nodes while preserving allocated capacity.
	pub fn clear(&mut self) {
		self.nodes.clear();
		self.quads.clear();
		self.root = None;
		self.free_list = None;
		self.refit_counter = 0;
		self.defer_quad_refresh = false;
		self.quads_dirty = false;
	}

	/// Defers 4-wide quad cache updates until [`Self::end_batch_update`] is called.
	pub fn begin_batch_update(&mut self) {
		self.defer_quad_refresh = true;
	}

	/// Ends a batch update and rebuilds the 4-wide quad cache in a single linear pass if any nodes changed.
	pub fn end_batch_update(&mut self) {
		self.defer_quad_refresh = false;
		if !self.quads_dirty {
			return;
		}
		self.quads_dirty = false;
		if self.quads.len() < self.nodes.len() {
			self.quads.resize(self.nodes.len(), QuadAabb4::EMPTY);
		}
		for i in 0..self.nodes.len() {
			if self.nodes[i].height > 0 {
				self.refresh_quad_node(i as u32);
			} else {
				self.quads[i] = QuadAabb4::EMPTY;
			}
		}
	}

	/// Returns the total number of `update_leaf*` calls executed on this tree.
	#[inline]
	#[must_use]
	pub const fn update_leaf_calls(&self) -> u64 {
		self.update_leaf_calls
	}

	/// Returns the AABB of the tree root, or `None` if the tree is empty.
	#[inline]
	#[must_use]
	pub fn root_aabb(&self) -> Option<Aabb> {
		self.root.map(|r| self.nodes[r as usize].aabb)
	}

	/// Returns the fattened AABB stored at `node_index`, if valid.
	#[inline]
	#[must_use]
	pub fn node_aabb(&self, node_index: u32) -> Option<Aabb> {
		self.nodes.get(node_index as usize).map(|n| n.aabb)
	}

	fn allocate_node(&mut self) -> u32 {
		if let Some(node_idx) = self.free_list {
			let next_free = self.nodes[node_idx as usize].parent;
			self.free_list = if next_free == NONE { None } else { Some(next_free) };
			let node = &mut self.nodes[node_idx as usize];
			node.parent = NONE;
			node.left = NONE;
			node.right = NONE;
			node.payload = None;
			node.height = 0;
			if (node_idx as usize) < self.quads.len() {
				self.quads[node_idx as usize] = QuadAabb4::EMPTY;
			}
			return node_idx;
		}
		let idx = self.nodes.len() as u32;
		self.nodes.push(BvhNode::new_empty());
		if self.quads.len() < self.nodes.len() {
			self.quads.resize(self.nodes.len(), QuadAabb4::EMPTY);
		}
		idx
	}

	fn free_node(&mut self, node_index: u32) {
		let node = &mut self.nodes[node_index as usize];
		node.height = -1;
		node.payload = None;
		node.left = NONE;
		node.right = NONE;
		node.parent = self.free_list.unwrap_or(NONE);
		if (node_index as usize) < self.quads.len() {
			self.quads[node_index as usize] = QuadAabb4::EMPTY;
		}
		self.free_list = Some(node_index);
	}

	fn refresh_quad_node(&mut self, idx: u32) {
		if self.defer_quad_refresh {
			self.quads_dirty = true;
			return;
		}
		if idx == NONE {
			return;
		}
		let i = idx as usize;
		if i >= self.quads.len() {
			self.quads.resize(self.nodes.len(), QuadAabb4::EMPTY);
		}
		let node = self.nodes[i];
		if node.is_leaf() {
			self.quads[i] = QuadAabb4::EMPTY;
			return;
		}

		let mut children = [NONE; 4];
		let mut count = 0usize;

		let l = node.left;
		if l != NONE {
			let ln = self.nodes[l as usize];
			if ln.is_leaf() {
				children[count] = l;
				count += 1;
			} else {
				if ln.left != NONE {
					children[count] = ln.left;
					count += 1;
				}
				if ln.right != NONE {
					children[count] = ln.right;
					count += 1;
				}
			}
		}

		let r = node.right;
		if r != NONE {
			let rn = self.nodes[r as usize];
			if rn.is_leaf() {
				children[count] = r;
				count += 1;
			} else {
				if rn.left != NONE {
					children[count] = rn.left;
					count += 1;
				}
				if rn.right != NONE {
					children[count] = rn.right;
					count += 1;
				}
			}
		}

		let mut mins = [Aabb::EMPTY.min; 4];
		let mut maxs = [Aabb::EMPTY.max; 4];
		let mut valid_mask = 0u8;
		for k in 0..count {
			let c = children[k];
			let aabb = self.nodes[c as usize].aabb;
			mins[k] = aabb.min;
			maxs[k] = aabb.max;
			valid_mask |= 1u8 << k;
		}

		self.quads[i] = QuadAabb4 {
			min: Vec3x4::from_vecs(mins),
			max: Vec3x4::from_vecs(maxs),
			children,
			valid_mask,
		};
	}

	/// Inserts a new leaf carrying `payload` and `aabb` padded by `margin`, returning its node index.
	pub fn insert_leaf_with_margin(&mut self, payload: T, aabb: &Aabb, margin: f32) -> u32 {
		let leaf = self.allocate_node();
		let m = margin.max(0.0);
		self.nodes[leaf as usize].aabb = if m > 0.0 {
			aabb.expanded(Vec3::splat(m))
		} else {
			*aabb
		};
		self.nodes[leaf as usize].payload = Some(payload);
		self.nodes[leaf as usize].height = 0;
		self.insert_leaf_into_tree(leaf);
		leaf
	}

	/// Inserts a new leaf carrying `payload` and fattened `aabb`, returning its node index.
	pub fn insert_leaf(&mut self, payload: T, aabb: &Aabb) -> u32 {
		self.insert_leaf_with_margin(payload, aabb, Self::DEFAULT_FAT_MARGIN)
	}

	/// Removes `leaf` from the tree and recycles its node slot.
	pub fn remove_leaf(&mut self, leaf: u32) {
		if (leaf as usize) >= self.nodes.len() || self.nodes[leaf as usize].height < 0 {
			return;
		}
		self.remove_leaf_from_tree(leaf);
		self.free_node(leaf);
	}

	#[inline]
	fn pad_aabb(aabb: &Aabb, margin: f32) -> Aabb {
		let m = margin.max(0.0);
		if m > 0.0 {
			aabb.expanded(Vec3::splat(m))
		} else {
			*aabb
		}
	}

	#[inline]
	fn expand_with_displacement(new_aabb: &Aabb, displacement: Vec3, margin: f32) -> Aabb {
		let mut expanded = *new_aabb;
		let d = displacement * 2.0;
		if d.x < 0.0 {
			expanded.min.x += d.x;
		} else {
			expanded.max.x += d.x;
		}
		if d.y < 0.0 {
			expanded.min.y += d.y;
		} else {
			expanded.max.y += d.y;
		}
		if d.z < 0.0 {
			expanded.min.z += d.z;
		} else {
			expanded.max.z += d.z;
		}
		Self::pad_aabb(&expanded, margin)
	}

	fn reinsert_leaf_in_place(&mut self, node_index: u32, fat_aabb: Aabb) -> u32 {
		self.remove_leaf_from_tree(node_index);
		let node = &mut self.nodes[node_index as usize];
		node.aabb = fat_aabb;
		node.parent = NONE;
		node.left = NONE;
		node.right = NONE;
		node.height = 0;
		if (node_index as usize) < self.quads.len() {
			self.quads[node_index as usize] = QuadAabb4::EMPTY;
		}
		self.insert_leaf_into_tree(node_index);
		node_index
	}

	/// Updates `node_index`'s AABB in place without removing/reinserting the leaf,
	/// refitting ancestor AABBs and refreshing 4-wide quad caches up to two levels past the last change.
	///
	/// # Panics
	///
	/// Panics if `node_index` does not refer to a leaf carrying a payload.
	pub fn refit_leaf_in_place(&mut self, node_index: u32, fat_aabb: Aabb) -> u32 {
		let _ = self.nodes[node_index as usize]
			.payload
			.expect("leaf must carry payload");
		self.nodes[node_index as usize].aabb = fat_aabb;
		let mut idx = self.nodes[node_index as usize].parent;
		// Track ancestors whose merged AABB did not change; QuadAabb4 caches two levels down,
		// so we must still refresh quad caches up to two unchanged ancestors above the last changed node.
		let mut unchanged_above = 0u32;
		while idx != NONE {
			let left = self.nodes[idx as usize].left;
			let right = self.nodes[idx as usize].right;
			let merged = self.nodes[left as usize].aabb.merged(&self.nodes[right as usize].aabb);
			let changed = merged != self.nodes[idx as usize].aabb;
			if changed {
				self.nodes[idx as usize].aabb = merged;
				unchanged_above = 0;
			} else {
				unchanged_above += 1;
			}
			self.refresh_quad_node(idx);
			if !changed && unchanged_above >= 2 {
				break;
			}
			idx = self.nodes[idx as usize].parent;
		}
		node_index
	}

	#[inline]
	fn apply_refit_or_reinsert(&mut self, node_index: u32, fat_aabb: Aabb) -> u32 {
		self.refit_counter = self.refit_counter.wrapping_add(1);
		let parent = self.nodes[node_index as usize].parent;
		if parent == NONE {
			self.nodes[node_index as usize].aabb = fat_aabb;
			return node_index;
		}
		let parent_node = self.nodes[parent as usize];
		let sibling = if parent_node.left == node_index {
			parent_node.right
		} else {
			parent_node.left
		};
		let sibling_aabb = self.nodes[sibling as usize].aabb;
		let old_parent_area = parent_node.aabb.surface_area();
		let combined_area = fat_aabb.merged(&sibling_aabb).surface_area();
		if combined_area <= old_parent_area * 1.15 && (self.refit_counter & 7) != 0 {
			self.refit_leaf_in_place(node_index, fat_aabb)
		} else {
			self.reinsert_leaf_in_place(node_index, fat_aabb)
		}
	}

	/// Updates `node_index` to enclose `new_aabb`, reinserting in place with `margin` only when escaping fat bounds.
	///
	/// # Panics
	///
	/// Panics if `node_index` does not refer to a leaf carrying a payload.
	pub fn update_leaf_with_margin(&mut self, node_index: u32, new_aabb: &Aabb, margin: f32) -> u32 {
		self.update_leaf_calls += 1;
		if self.nodes[node_index as usize].aabb.contains(new_aabb) {
			return node_index;
		}
		let _ = self.nodes[node_index as usize]
			.payload
			.expect("leaf must carry payload");
		self.reinsert_leaf_in_place(node_index, Self::pad_aabb(new_aabb, margin))
	}

	/// Unconditionally reinserts `node_index` in place with `new_aabb` padded by `margin`.
	///
	/// # Panics
	///
	/// Panics if `node_index` does not refer to a leaf carrying a payload.
	pub fn reinsert_leaf_with_margin(&mut self, node_index: u32, new_aabb: &Aabb, margin: f32) -> u32 {
		self.update_leaf_calls += 1;
		let _ = self.nodes[node_index as usize]
			.payload
			.expect("leaf must carry payload");
		self.reinsert_leaf_in_place(node_index, Self::pad_aabb(new_aabb, margin))
	}

	/// Updates `node_index` to enclose `new_aabb`, reinserting only when escaping fat bounds.
	///
	/// # Panics
	///
	/// Panics if `node_index` does not refer to a leaf carrying a payload.
	pub fn update_leaf(&mut self, node_index: u32, new_aabb: &Aabb) -> u32 {
		self.update_leaf_with_margin(node_index, new_aabb, Self::DEFAULT_FAT_MARGIN)
	}

	/// Updates `node_index` using velocity-predicted `displacement` when escaping fat bounds.
	///
	/// # Panics
	///
	/// Panics if `node_index` does not refer to a leaf carrying a payload.
	pub fn update_leaf_with_displacement(&mut self, node_index: u32, new_aabb: &Aabb, displacement: Vec3) -> u32 {
		self.update_leaf_calls += 1;
		if self.nodes[node_index as usize].aabb.contains(new_aabb) {
			return node_index;
		}
		let _ = self.nodes[node_index as usize]
			.payload
			.expect("leaf must carry payload");
		let fat = Self::expand_with_displacement(new_aabb, displacement, Self::DEFAULT_FAT_MARGIN);
		self.reinsert_leaf_in_place(node_index, fat)
	}

	/// Unconditionally reinserts `node_index` in place with `new_aabb` and velocity-predicted `displacement`.
	///
	/// # Panics
	///
	/// Panics if `node_index` does not refer to a leaf carrying a payload.
	pub fn reinsert_leaf_with_displacement(&mut self, node_index: u32, new_aabb: &Aabb, displacement: Vec3) -> u32 {
		self.update_leaf_calls += 1;
		let _ = self.nodes[node_index as usize]
			.payload
			.expect("leaf must carry payload");
		let fat = Self::expand_with_displacement(new_aabb, displacement, Self::DEFAULT_FAT_MARGIN);
		self.reinsert_leaf_in_place(node_index, fat)
	}

	/// Updates `node_index` using velocity-predicted `displacement` when escaping fat bounds,
	/// preferring in-place ancestor refitting unless SAH degradation or periodic rebalancing triggers reinsertion.
	///
	/// # Panics
	///
	/// Panics if `node_index` does not refer to a leaf carrying a payload.
	pub fn update_leaf_refit_with_displacement(&mut self, node_index: u32, new_aabb: &Aabb, displacement: Vec3) -> u32 {
		self.update_leaf_calls += 1;
		if self.nodes[node_index as usize].aabb.contains(new_aabb) {
			return node_index;
		}
		let _ = self.nodes[node_index as usize]
			.payload
			.expect("leaf must carry payload");
		let fat = Self::expand_with_displacement(new_aabb, displacement, Self::DEFAULT_FAT_MARGIN);
		self.apply_refit_or_reinsert(node_index, fat)
	}

	/// Updates `node_index` unconditionally without re-checking fat-bound containment,
	/// choosing in-place refit or SAH-guided reinsertion based on sibling surface area and periodic cadence.
	///
	/// # Panics
	///
	/// Panics if `node_index` does not refer to a leaf carrying a payload.
	pub fn reinsert_or_refit_leaf_with_displacement(
		&mut self,
		node_index: u32,
		new_aabb: &Aabb,
		displacement: Vec3,
	) -> u32 {
		self.update_leaf_calls += 1;
		let _ = self.nodes[node_index as usize]
			.payload
			.expect("leaf must carry payload");
		let fat = Self::expand_with_displacement(new_aabb, displacement, Self::DEFAULT_FAT_MARGIN);
		self.apply_refit_or_reinsert(node_index, fat)
	}

	/// Visits all leaves whose fattened AABB intersects `query`.
	pub fn query_aabb(&self, query: &Aabb, mut callback: impl FnMut(T)) {
		let Some(root) = self.root else {
			return;
		};
		let mut stack = [0u32; 512];
		let mut sp = 1usize;
		stack[0] = root;
		let mut overflow: Vec<u32> = Vec::new();
		while sp > 0 || !overflow.is_empty() {
			let idx = if let Some(top) = overflow.pop() {
				top
			} else {
				sp -= 1;
				stack[sp]
			};
			let node = &self.nodes[idx as usize];
			if !node.aabb.intersects(query) {
				continue;
			}
			if node.is_leaf() {
				if let Some(payload) = node.payload {
					callback(payload);
				}
			} else {
				let l = node.left;
				if l != NONE {
					if sp < stack.len() && overflow.is_empty() {
						stack[sp] = l;
						sp += 1;
					} else {
						overflow.push(l);
					}
				}
				let r = node.right;
				if r != NONE {
					if sp < stack.len() && overflow.is_empty() {
						stack[sp] = r;
						sp += 1;
					} else {
						overflow.push(r);
					}
				}
			}
		}
	}

	/// Visits all leaves whose fattened AABB intersects `query` using 4-wide SIMD child testing.
	///
	/// Produces the same hit set as [`Self::query_aabb`] (potentially in a different visit order)
	/// while testing up to four 2-level child AABBs simultaneously per internal node.
	pub fn query_aabb_4wide(&self, query: &Aabb, mut callback: impl FnMut(T)) {
		let Some(root) = self.root else {
			return;
		};
		let root_node = &self.nodes[root as usize];
		if !root_node.aabb.intersects(query) {
			return;
		}
		if root_node.is_leaf() {
			if let Some(payload) = root_node.payload {
				callback(payload);
			}
			return;
		}

		let q_min = Vec3x4::splat(query.min);
		let q_max = Vec3x4::splat(query.max);
		let nodes = &self.nodes;
		let quads = &self.quads;

		let mut stack = [0u32; 512];
		let mut sp = 1usize;
		stack[0] = root;
		let mut overflow: Vec<u32> = Vec::new();

		while sp > 0 || !overflow.is_empty() {
			let idx = if let Some(top) = overflow.pop() {
				top
			} else {
				sp -= 1;
				stack[sp]
			};

			if let Some(quad) = quads.get(idx as usize)
				&& quad.valid_mask != 0
			{
				let mut mask = Vec3x4::aabb_overlap_mask(quad.min, quad.max, q_min, q_max) & quad.valid_mask;
				while mask != 0 {
					let lane = mask.trailing_zeros() as usize;
					mask &= mask - 1;
					let child_idx = quad.children[lane];
					let child = &nodes[child_idx as usize];
					if child.is_leaf() {
						if let Some(payload) = child.payload {
							callback(payload);
						}
					} else if sp < stack.len() && overflow.is_empty() {
						stack[sp] = child_idx;
						sp += 1;
					} else {
						overflow.push(child_idx);
					}
				}
			} else {
				// Fallback for nodes lacking a populated quad cache (e.g., deserialized legacy snapshots).
				let node = &nodes[idx as usize];
				for child_idx in [node.left, node.right] {
					if child_idx == NONE {
						continue;
					}
					let child = &nodes[child_idx as usize];
					if !child.aabb.intersects(query) {
						continue;
					}
					if child.is_leaf() {
						if let Some(payload) = child.payload {
							callback(payload);
						}
					} else if sp < stack.len() && overflow.is_empty() {
						stack[sp] = child_idx;
						sp += 1;
					} else {
						overflow.push(child_idx);
					}
				}
			}
		}
	}

	/// Visits all leaves intersected by `ray`.
	pub fn query_ray(&self, ray: &Ray, mut callback: impl FnMut(T)) {
		self.query_ray_pruned(ray, |payload, cur_max| {
			callback(payload);
			cur_max
		});
	}

	/// Front-to-back ray traversal with dynamic `t_max` pruning.
	/// `callback(payload, current_t_max)` returns the updated (tightened) `t_max`.
	pub fn query_ray_pruned(&self, ray: &Ray, mut callback: impl FnMut(T, f32) -> f32) {
		let Some(root) = self.root else {
			return;
		};
		let mut parallel_mask = 0u8;
		let mut inv_dir = Vec3::ZERO;
		for axis in 0..3 {
			let d = ray.direction[axis];
			if d.abs() < 1e-12 {
				parallel_mask |= 1 << axis;
			} else {
				inv_dir[axis] = 1.0 / d;
			}
		}
		let origin = ray.origin;
		let mut t_max = ray.max_distance;
		let nodes = &self.nodes;

		let Some(root_t) = (if parallel_mask == 0 {
			nodes[root as usize].aabb.test_ray_inv_fast(origin, inv_dir, t_max)
		} else {
			nodes[root as usize]
				.aabb
				.test_ray_inv(origin, inv_dir, parallel_mask, t_max)
		}) else {
			return;
		};

		let mut stack = [(0u32, 0.0_f32); 128];
		let mut sp = 1usize;
		stack[0] = (root, root_t);
		let mut overflow: Vec<(u32, f32)> = Vec::new();

		macro_rules! push_node {
			($item:expr) => {
				if sp < 128 {
					stack[sp] = $item;
					sp += 1;
				} else {
					overflow.push($item);
				}
			};
		}

		if parallel_mask == 0 {
			let quads = &self.quads;
			let orig4 = Vec3x4::splat(origin);
			let inv_dir4 = Vec3x4::splat(inv_dir);
			loop {
				let (idx, node_t) = if sp > 0 {
					sp -= 1;
					stack[sp]
				} else if let Some(top) = overflow.pop() {
					top
				} else {
					break;
				};
				if node_t > t_max {
					continue;
				}
				let node = &nodes[idx as usize];
				let l = node.left;
				if l == NONE {
					if let Some(payload) = node.payload {
						let next_max = callback(payload, t_max);
						if next_max < t_max {
							t_max = next_max;
						}
					}
				} else if let Some(quad) = quads.get(idx as usize)
					&& quad.valid_mask != 0
				{
					let (t_enters, raw_mask) = Vec3x4::ray_slab_4wide(quad.min, quad.max, orig4, inv_dir4, t_max);
					let mut mask = raw_mask & quad.valid_mask;
					if mask != 0 {
						let mut hits = [(0u32, 0.0_f32); 4];
						let mut count = 0usize;
						while mask != 0 {
							let lane = mask.trailing_zeros() as usize;
							mask &= mask - 1;
							hits[count] = (quad.children[lane], t_enters[lane]);
							count += 1;
						}
						if count > 1 {
							for i in 1..count {
								let key = hits[i];
								let mut j = i;
								while j > 0 && hits[j - 1].1 < key.1 {
									hits[j] = hits[j - 1];
									j -= 1;
								}
								hits[j] = key;
							}
						}
						for &(c, t) in &hits[..count] {
							push_node!((c, t));
						}
					}
				} else {
					let r = node.right;
					let hit_l = nodes[l as usize].aabb.test_ray_inv_fast(origin, inv_dir, t_max);
					let hit_r = if r == NONE {
						None
					} else {
						nodes[r as usize].aabb.test_ray_inv_fast(origin, inv_dir, t_max)
					};
					match (hit_l, hit_r) {
						(Some(tl), Some(tr)) => {
							if tl <= tr {
								push_node!((r, tr));
								push_node!((l, tl));
							} else {
								push_node!((l, tl));
								push_node!((r, tr));
							}
						}
						(Some(tl), None) => push_node!((l, tl)),
						(None, Some(tr)) => push_node!((r, tr)),
						(None, None) => {}
					}
				}
			}
		} else {
			while sp > 0 || !overflow.is_empty() {
				let (idx, node_t) = if let Some(top) = overflow.pop() {
					top
				} else {
					sp -= 1;
					stack[sp]
				};
				if node_t > t_max {
					continue;
				}
				let node = &nodes[idx as usize];
				let l = node.left;
				if l == NONE {
					if let Some(payload) = node.payload {
						let next_max = callback(payload, t_max);
						if next_max < t_max {
							t_max = next_max;
						}
					}
				} else {
					let r = node.right;
					let hit_l = nodes[l as usize]
						.aabb
						.test_ray_inv(origin, inv_dir, parallel_mask, t_max);
					let hit_r = if r == NONE {
						None
					} else {
						nodes[r as usize]
							.aabb
							.test_ray_inv(origin, inv_dir, parallel_mask, t_max)
					};
					match (hit_l, hit_r) {
						(Some(tl), Some(tr)) => {
							if tl <= tr {
								push_node!((r, tr));
								push_node!((l, tl));
							} else {
								push_node!((l, tl));
								push_node!((r, tr));
							}
						}
						(Some(tl), None) => push_node!((l, tl)),
						(None, Some(tr)) => push_node!((r, tr)),
						(None, None) => {}
					}
				}
			}
		}
	}

	/// Best-first point proximity traversal with dynamic `max_dist_sq` pruning.
	/// `callback(payload, current_max_dist_sq)` returns the updated (tightened) squared distance limit.
	pub fn query_point_pruned(&self, point: Vec3, mut max_dist_sq: f32, mut callback: impl FnMut(T, f32) -> f32) {
		if !point.is_finite() || max_dist_sq.is_nan() || max_dist_sq < 0.0 {
			return;
		}
		let Some(root) = self.root else {
			return;
		};
		let nodes = &self.nodes;
		let root_d2 = nodes[root as usize].aabb.distance_squared_to_point(point);
		if root_d2 > max_dist_sq {
			return;
		}

		let mut stack = [(0u32, 0.0_f32); 128];
		let mut sp = 1usize;
		stack[0] = (root, root_d2);
		let mut overflow: Vec<(u32, f32)> = Vec::new();

		macro_rules! push_node {
			($item:expr) => {
				if sp < 128 {
					stack[sp] = $item;
					sp += 1;
				} else {
					overflow.push($item);
				}
			};
		}

		while sp > 0 || !overflow.is_empty() {
			let (idx, node_d2) = if let Some(top) = overflow.pop() {
				top
			} else {
				sp -= 1;
				stack[sp]
			};
			if node_d2 > max_dist_sq {
				continue;
			}
			let node = &nodes[idx as usize];
			let l = node.left;
			if l == NONE {
				if let Some(payload) = node.payload {
					let next_max = callback(payload, max_dist_sq);
					if !next_max.is_nan() && next_max >= 0.0 && next_max < max_dist_sq {
						max_dist_sq = next_max;
					}
				}
			} else {
				let r = node.right;
				let d2_l = nodes[l as usize].aabb.distance_squared_to_point(point);
				let d2_r = if r == NONE {
					f32::INFINITY
				} else {
					nodes[r as usize].aabb.distance_squared_to_point(point)
				};
				let hit_l = d2_l <= max_dist_sq;
				let hit_r = r != NONE && d2_r <= max_dist_sq;
				match (hit_l, hit_r) {
					(true, true) => {
						if d2_l <= d2_r {
							push_node!((r, d2_r));
							push_node!((l, d2_l));
						} else {
							push_node!((l, d2_l));
							push_node!((r, d2_r));
						}
					}
					(true, false) => push_node!((l, d2_l)),
					(false, true) => push_node!((r, d2_r)),
					(false, false) => {}
				}
			}
		}
	}

	fn insert_leaf_into_tree(&mut self, leaf_idx: u32) {
		let Some(mut search_idx) = self.root else {
			self.root = Some(leaf_idx);
			self.nodes[leaf_idx as usize].parent = NONE;
			return;
		};

		let leaf_aabb = self.nodes[leaf_idx as usize].aabb;
		while !self.nodes[search_idx as usize].is_leaf() {
			let left = self.nodes[search_idx as usize].left;
			let right = self.nodes[search_idx as usize].right;

			let cur_area = self.nodes[search_idx as usize].aabb.surface_area();
			let combined_area = self.nodes[search_idx as usize].aabb.merged(&leaf_aabb).surface_area();

			let cost_node = 2.0 * combined_area;
			let inheritance_cost = 2.0 * (combined_area - cur_area);

			let combined_left_area = self.nodes[left as usize].aabb.merged(&leaf_aabb).surface_area();
			let cost_left = if self.nodes[left as usize].is_leaf() {
				combined_left_area + inheritance_cost
			} else {
				(combined_left_area - self.nodes[left as usize].aabb.surface_area()) + inheritance_cost
			};

			let combined_right_area = self.nodes[right as usize].aabb.merged(&leaf_aabb).surface_area();
			let cost_right = if self.nodes[right as usize].is_leaf() {
				combined_right_area + inheritance_cost
			} else {
				(combined_right_area - self.nodes[right as usize].aabb.surface_area()) + inheritance_cost
			};

			if cost_node < cost_left && cost_node < cost_right {
				break;
			}
			search_idx = if cost_left < cost_right { left } else { right };
		}

		let sibling = search_idx;
		let old_parent = self.nodes[sibling as usize].parent;
		let new_parent = self.allocate_node();
		self.nodes[new_parent as usize].parent = old_parent;
		self.nodes[new_parent as usize].aabb = self.nodes[sibling as usize].aabb.merged(&leaf_aabb);
		self.nodes[new_parent as usize].height = self.nodes[sibling as usize].height + 1;

		if old_parent == NONE {
			self.root = Some(new_parent);
		} else if self.nodes[old_parent as usize].left == sibling {
			self.nodes[old_parent as usize].left = new_parent;
		} else {
			self.nodes[old_parent as usize].right = new_parent;
		}

		self.nodes[new_parent as usize].left = sibling;
		self.nodes[new_parent as usize].right = leaf_idx;
		self.nodes[sibling as usize].parent = new_parent;
		self.nodes[leaf_idx as usize].parent = new_parent;

		self.fix_upwards(new_parent);
	}

	fn remove_leaf_from_tree(&mut self, leaf_idx: u32) {
		if self.root == Some(leaf_idx) {
			self.root = None;
			return;
		}
		let parent = self.nodes[leaf_idx as usize].parent;
		let grandparent = self.nodes[parent as usize].parent;
		let sibling = if self.nodes[parent as usize].left == leaf_idx {
			self.nodes[parent as usize].right
		} else {
			self.nodes[parent as usize].left
		};

		if grandparent == NONE {
			self.root = Some(sibling);
			self.nodes[sibling as usize].parent = NONE;
		} else {
			if self.nodes[grandparent as usize].left == parent {
				self.nodes[grandparent as usize].left = sibling;
			} else {
				self.nodes[grandparent as usize].right = sibling;
			}
			self.nodes[sibling as usize].parent = grandparent;
		}

		self.free_node(parent);
		self.fix_upwards(grandparent);
	}

	fn balance(&mut self, i_a: u32) -> u32 {
		let node_a = self.nodes[i_a as usize];
		if node_a.is_leaf() || node_a.height < 2 {
			return i_a;
		}
		let i_b = node_a.left;
		let i_c = node_a.right;
		let balance_factor = self.nodes[i_c as usize].height - self.nodes[i_b as usize].height;

		if balance_factor > 1 {
			let i_f = self.nodes[i_c as usize].left;
			let i_g = self.nodes[i_c as usize].right;
			let a_parent = self.nodes[i_a as usize].parent;

			self.nodes[i_c as usize].left = i_a;
			self.nodes[i_c as usize].parent = a_parent;
			self.nodes[i_a as usize].parent = i_c;

			if a_parent == NONE {
				self.root = Some(i_c);
			} else if self.nodes[a_parent as usize].left == i_a {
				self.nodes[a_parent as usize].left = i_c;
			} else {
				self.nodes[a_parent as usize].right = i_c;
			}

			let h_f = self.nodes[i_f as usize].height;
			let h_g = self.nodes[i_g as usize].height;
			if h_f > h_g {
				self.nodes[i_c as usize].right = i_f;
				self.nodes[i_a as usize].right = i_g;
				self.nodes[i_g as usize].parent = i_a;
				let aabb_b = self.nodes[i_b as usize].aabb;
				let aabb_g = self.nodes[i_g as usize].aabb;
				let aabb_f = self.nodes[i_f as usize].aabb;
				let aabb_a = aabb_b.merged(&aabb_g);
				self.nodes[i_a as usize].aabb = aabb_a;
				self.nodes[i_c as usize].aabb = aabb_a.merged(&aabb_f);
				let h_b = self.nodes[i_b as usize].height;
				self.nodes[i_a as usize].height = 1 + h_b.max(h_g);
				self.nodes[i_c as usize].height = 1 + self.nodes[i_a as usize].height.max(h_f);
			} else {
				self.nodes[i_c as usize].right = i_g;
				self.nodes[i_a as usize].right = i_f;
				self.nodes[i_f as usize].parent = i_a;
				let aabb_b = self.nodes[i_b as usize].aabb;
				let aabb_f = self.nodes[i_f as usize].aabb;
				let aabb_g = self.nodes[i_g as usize].aabb;
				let aabb_a = aabb_b.merged(&aabb_f);
				self.nodes[i_a as usize].aabb = aabb_a;
				self.nodes[i_c as usize].aabb = aabb_a.merged(&aabb_g);
				let h_b = self.nodes[i_b as usize].height;
				self.nodes[i_a as usize].height = 1 + h_b.max(h_f);
				self.nodes[i_c as usize].height = 1 + self.nodes[i_a as usize].height.max(h_g);
			}
			self.refresh_quad_node(i_a);
			self.refresh_quad_node(i_c);
			return i_c;
		}

		if balance_factor < -1 {
			let i_d = self.nodes[i_b as usize].left;
			let i_e = self.nodes[i_b as usize].right;
			let a_parent = self.nodes[i_a as usize].parent;

			self.nodes[i_b as usize].left = i_a;
			self.nodes[i_b as usize].parent = a_parent;
			self.nodes[i_a as usize].parent = i_b;

			if a_parent == NONE {
				self.root = Some(i_b);
			} else if self.nodes[a_parent as usize].left == i_a {
				self.nodes[a_parent as usize].left = i_b;
			} else {
				self.nodes[a_parent as usize].right = i_b;
			}

			let h_d = self.nodes[i_d as usize].height;
			let h_e = self.nodes[i_e as usize].height;
			if h_d > h_e {
				self.nodes[i_b as usize].right = i_d;
				self.nodes[i_a as usize].left = i_e;
				self.nodes[i_e as usize].parent = i_a;
				let aabb_c = self.nodes[i_c as usize].aabb;
				let aabb_e = self.nodes[i_e as usize].aabb;
				let aabb_d = self.nodes[i_d as usize].aabb;
				let aabb_a = aabb_c.merged(&aabb_e);
				self.nodes[i_a as usize].aabb = aabb_a;
				self.nodes[i_b as usize].aabb = aabb_a.merged(&aabb_d);
				let h_c = self.nodes[i_c as usize].height;
				self.nodes[i_a as usize].height = 1 + h_c.max(h_e);
				self.nodes[i_b as usize].height = 1 + self.nodes[i_a as usize].height.max(h_d);
			} else {
				self.nodes[i_b as usize].right = i_e;
				self.nodes[i_a as usize].left = i_d;
				self.nodes[i_d as usize].parent = i_a;
				let aabb_c = self.nodes[i_c as usize].aabb;
				let aabb_d = self.nodes[i_d as usize].aabb;
				let aabb_e = self.nodes[i_e as usize].aabb;
				let aabb_a = aabb_c.merged(&aabb_d);
				self.nodes[i_a as usize].aabb = aabb_a;
				self.nodes[i_b as usize].aabb = aabb_a.merged(&aabb_e);
				let h_c = self.nodes[i_c as usize].height;
				self.nodes[i_a as usize].height = 1 + h_c.max(h_d);
				self.nodes[i_b as usize].height = 1 + self.nodes[i_a as usize].height.max(h_e);
			}
			self.refresh_quad_node(i_a);
			self.refresh_quad_node(i_b);
			return i_b;
		}

		i_a
	}

	fn fix_upwards(&mut self, mut idx: u32) {
		while idx != NONE {
			idx = self.balance(idx);
			let left = self.nodes[idx as usize].left;
			let right = self.nodes[idx as usize].right;
			self.nodes[idx as usize].height =
				1 + self.nodes[left as usize].height.max(self.nodes[right as usize].height);
			let merged = self.nodes[left as usize].aabb.merged(&self.nodes[right as usize].aabb);
			self.nodes[idx as usize].aabb = merged;
			self.refresh_quad_node(idx);
			idx = self.nodes[idx as usize].parent;
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn deep_tree_overflow_stack_visits_all_leaves() {
		let mut bvh: DynamicBvh<u32> = DynamicBvh::new();
		let depth = 200u32;
		let aabb = Aabb::new(Vec3::splat(-1.0), Vec3::splat(1.0));
		let mut prev_node: Option<u32> = None;
		for i in 0..depth {
			let leaf = bvh.allocate_node();
			bvh.nodes[leaf as usize].aabb = aabb;
			bvh.nodes[leaf as usize].payload = Some(i);
			bvh.nodes[leaf as usize].height = 0;

			if let Some(child) = prev_node {
				let dummy = bvh.allocate_node();
				bvh.nodes[dummy as usize].aabb = Aabb::new(Vec3::splat(100.0), Vec3::splat(101.0));
				bvh.nodes[dummy as usize].payload = Some(1000 + i);
				bvh.nodes[dummy as usize].height = 0;

				let internal = bvh.allocate_node();
				bvh.nodes[internal as usize].aabb = aabb.merged(&bvh.nodes[dummy as usize].aabb);
				bvh.nodes[internal as usize].left = child;
				bvh.nodes[internal as usize].right = dummy;
				bvh.nodes[internal as usize].height = (i as i32) + 1;
				bvh.nodes[child as usize].parent = internal;
				bvh.nodes[dummy as usize].parent = internal;

				let top = bvh.allocate_node();
				bvh.nodes[top as usize].aabb = aabb.merged(&bvh.nodes[internal as usize].aabb);
				bvh.nodes[top as usize].left = leaf;
				bvh.nodes[top as usize].right = internal;
				bvh.nodes[top as usize].height = (i as i32) + 2;
				bvh.nodes[leaf as usize].parent = top;
				bvh.nodes[internal as usize].parent = top;
				prev_node = Some(top);
			} else {
				prev_node = Some(leaf);
			}
		}
		bvh.root = prev_node;

		let mut hits = Vec::new();
		bvh.query_aabb(&aabb, |p| hits.push(p));
		hits.sort_unstable();
		let expected: Vec<u32> = (0..depth).collect();
		assert_eq!(hits, expected);

		let ray = Ray::try_new(Vec3::new(-5.0, 0.0, 0.0), Vec3::X, 20.0).unwrap();
		let mut ray_hits = Vec::new();
		bvh.query_ray(&ray, |p| ray_hits.push(p));
		ray_hits.sort_unstable();
		assert_eq!(ray_hits, expected);

		let mut quad_hits = Vec::new();
		bvh.query_aabb_4wide(&aabb, |p| quad_hits.push(p));
		quad_hits.sort_unstable();
		assert_eq!(quad_hits, expected);
	}

	#[test]
	fn query_aabb_4wide_matches_scalar_across_mutations() {
		let mut bvh: DynamicBvh<u32> = DynamicBvh::new();
		let mut handles = Vec::new();

		for i in 0..240u32 {
			let x = ((i % 12) as f32) * 1.5;
			let y = (((i / 12) % 5) as f32) * 1.5;
			let z = ((i / 60) as f32) * 1.5;
			let aabb = Aabb::from_center_half_extents(Vec3::new(x, y, z), Vec3::splat(0.6));
			handles.push(bvh.insert_leaf(i, &aabb));
		}

		// Trigger updates (both in-place fat-bound hits and reinsertions with AVL rotations).
		for (i, node) in handles.iter_mut().enumerate() {
			if i % 3 == 0 {
				let p = Vec3::new(((i * 7) % 19) as f32 * 0.9, (i % 7) as f32 * 0.8, (i % 5) as f32 * 1.1);
				let new_aabb = Aabb::from_center_half_extents(p, Vec3::splat(0.75));
				*node = bvh.update_leaf_with_displacement(*node, &new_aabb, Vec3::new(0.4, -0.2, 0.3));
			} else if i % 5 == 0 {
				let p = Vec3::new((i % 10) as f32, 2.0, (i % 4) as f32);
				let new_aabb = Aabb::from_center_half_extents(p, Vec3::splat(0.5));
				*node = bvh.update_leaf(*node, &new_aabb);
			}
		}

		// Remove a subset of leaves to exercise remove_leaf + rebalancing.
		for (i, &node) in handles.iter().enumerate() {
			if i % 7 == 0 {
				bvh.remove_leaf(node);
			}
		}

		let queries = [
			Aabb::new(Vec3::new(-10.0, -10.0, -10.0), Vec3::new(-5.0, -5.0, -5.0)),
			Aabb::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(4.0, 3.0, 2.5)),
			Aabb::new(Vec3::new(5.0, 1.0, 1.0), Vec3::new(14.0, 6.0, 6.0)),
			Aabb::new(Vec3::splat(-100.0), Vec3::splat(100.0)),
		];

		for q in &queries {
			let mut scalar = Vec::new();
			bvh.query_aabb(q, |p| scalar.push(p));
			scalar.sort_unstable();

			let mut quad = Vec::new();
			bvh.query_aabb_4wide(q, |p| quad.push(p));
			quad.sort_unstable();

			assert_eq!(quad, scalar, "4-wide traversal mismatch for query {q:?}");
		}

		#[cfg(feature = "serde")]
		{
			let json = serde_json::to_string(&bvh).expect("serialize bvh");
			let restored: DynamicBvh<u32> = serde_json::from_str(&json).expect("deserialize bvh");
			assert_eq!(bvh, restored);
			for q in &queries {
				let mut expected = Vec::new();
				bvh.query_aabb(q, |p| expected.push(p));
				expected.sort_unstable();
				let mut actual = Vec::new();
				restored.query_aabb_4wide(q, |p| actual.push(p));
				actual.sort_unstable();
				assert_eq!(actual, expected);
			}
		}
	}

	#[test]
	fn leaf_updates_preserve_node_index_in_place() {
		// Single-node tree
		let mut single: DynamicBvh<u32> = DynamicBvh::new();
		let a0 = Aabb::from_center_half_extents(Vec3::ZERO, Vec3::splat(0.5));
		let n0 = single.insert_leaf(1, &a0);
		let a1 = Aabb::from_center_half_extents(Vec3::new(10.0, 0.0, 0.0), Vec3::splat(0.5));
		assert_eq!(single.update_leaf(n0, &a1), n0);
		assert_eq!(single.update_leaf_with_margin(n0, &a0, 0.001), n0);
		assert_eq!(
			single.update_leaf_with_displacement(n0, &a1, Vec3::new(2.0, 0.0, 0.0)),
			n0
		);
		assert_eq!(
			single.reinsert_leaf_with_displacement(n0, &a0, Vec3::ZERO),
			n0
		);

		// Multi-node tree
		let mut bvh: DynamicBvh<u32> = DynamicBvh::new();
		let mut nodes = Vec::new();
		for i in 0..32u32 {
			let aabb = Aabb::from_center_half_extents(Vec3::new(i as f32 * 2.0, 0.0, 0.0), Vec3::splat(0.5));
			nodes.push(bvh.insert_leaf(i, &aabb));
		}
		for (i, &node) in nodes.iter().enumerate() {
			let far = Aabb::from_center_half_extents(Vec3::new(i as f32 * 3.0, 5.0, -2.0), Vec3::splat(0.5));
			assert_eq!(bvh.update_leaf(node, &far), node);
			let back = Aabb::from_center_half_extents(Vec3::new(i as f32 * 2.0, -5.0, 2.0), Vec3::splat(0.5));
			assert_eq!(bvh.update_leaf_with_margin(node, &back, DynamicBvh::<u32>::STATIC_FAT_MARGIN), node);
			let moved = Aabb::from_center_half_extents(Vec3::new(i as f32 * 2.0, 10.0, 0.0), Vec3::splat(0.5));
			assert_eq!(bvh.update_leaf_with_displacement(node, &moved, Vec3::new(1.0, 2.0, 0.0)), node);
			assert_eq!(bvh.reinsert_leaf_with_displacement(node, &moved, Vec3::ZERO), node);
			assert!(bvh.node_aabb(node).unwrap().contains(&moved));
		}
	}

	#[test]
	fn batch_update_matches_scalar_query_4wide() {
		let mut bvh: DynamicBvh<u32> = DynamicBvh::new();
		let mut nodes = Vec::new();
		for i in 0..64u32 {
			let x = (i % 8) as f32 * 2.5;
			let z = (i / 8) as f32 * 2.5;
			let aabb = Aabb::from_center_half_extents(Vec3::new(x, 0.0, z), Vec3::splat(0.6));
			nodes.push(bvh.insert_leaf(i, &aabb));
		}

		bvh.begin_batch_update();
		for (i, &node) in nodes.iter().enumerate() {
			let x = ((i + 3) % 8) as f32 * 2.4;
			let y = ((i * 7) % 5) as f32 * 0.5;
			let z = (i / 8) as f32 * 2.5;
			let moved = Aabb::from_center_half_extents(Vec3::new(x, y, z), Vec3::splat(0.6));
			bvh.reinsert_leaf_with_displacement(node, &moved, Vec3::new(0.1, -0.2, 0.05));
		}
		bvh.end_batch_update();

		for i in 0..16u32 {
			let q = Aabb::from_center_half_extents(
				Vec3::new((i % 4) as f32 * 4.0, 0.5, (i / 4) as f32 * 4.0),
				Vec3::splat(3.5),
			);
			let mut expected = Vec::new();
			bvh.query_aabb(&q, |p| expected.push(p));
			expected.sort_unstable();

			let mut actual = Vec::new();
			bvh.query_aabb_4wide(&q, |p| actual.push(p));
			actual.sort_unstable();
			assert_eq!(actual, expected);
		}
	}

	#[test]
	fn refit_leaf_in_place_and_sah_reinsert_keep_quad_cache_exact() {
		let mut bvh: DynamicBvh<u32> = DynamicBvh::new();
		assert!(bvh.is_empty());
		let mut nodes = Vec::new();
		for i in 0..32u32 {
			let x = (i % 8) as f32 * 2.0;
			let z = (i / 8) as f32 * 2.0;
			let aabb = Aabb::from_center_half_extents(Vec3::new(x, 0.0, z), Vec3::splat(0.5));
			nodes.push(bvh.insert_leaf(i, &aabb));
		}
		assert!(!bvh.is_empty());

		// Non-batch incremental in-place refits followed by far moves (triggering SAH reinsert).
		for step in 0..10u32 {
			for (i, &node) in nodes.iter().enumerate() {
				let far_offset = if i == 0 && step == 5 { 120.0 } else { step as f32 * 0.15 };
				let x = (i % 8) as f32 * 2.0 + far_offset;
				let z = (i / 8) as f32 * 2.0 + (step as f32 * 0.08);
				let moved = Aabb::from_center_half_extents(Vec3::new(x, 0.0, z), Vec3::splat(0.5));
				assert_eq!(
					bvh.update_leaf_refit_with_displacement(node, &moved, Vec3::new(0.15, 0.0, 0.08)),
					node
				);
			}
			for qx in [-1.0_f32, 3.0, 7.0, 120.0] {
				let q = Aabb::from_center_half_extents(Vec3::new(qx, 0.0, 2.5), Vec3::splat(3.5));
				let mut expected = Vec::new();
				bvh.query_aabb(&q, |p| expected.push(p));
				expected.sort_unstable();
				let mut actual = Vec::new();
				bvh.query_aabb_4wide(&q, |p| actual.push(p));
				actual.sort_unstable();
				assert_eq!(actual, expected);
			}
		}

		// Batch mode refit + reinsert consistency.
		bvh.begin_batch_update();
		for (i, &node) in nodes.iter().enumerate() {
			let aabb = Aabb::from_center_half_extents(
				Vec3::new((i % 8) as f32 * 2.2, 1.0, (i / 8) as f32 * 2.2),
				Vec3::splat(0.6),
			);
			bvh.reinsert_or_refit_leaf_with_displacement(node, &aabb, Vec3::ZERO);
		}
		bvh.end_batch_update();
		let q = Aabb::from_center_half_extents(Vec3::new(5.0, 1.0, 3.0), Vec3::splat(6.0));
		let mut expected = Vec::new();
		bvh.query_aabb(&q, |p| expected.push(p));
		expected.sort_unstable();
		let mut actual = Vec::new();
		bvh.query_aabb_4wide(&q, |p| actual.push(p));
		actual.sort_unstable();
		assert_eq!(actual, expected);
	}
}
