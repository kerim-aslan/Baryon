// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use baryon_math::{Aabb, Ray, Vec3, Vec3x4, Vec3x8};
use baryon_math::hint::likely;

const NONE: u32 = u32::MAX;
const LEAF_TAG: u32 = 1u32 << 31;

#[derive(Clone, Copy)]
struct PacketStackEntry {
	tagged_idx: u32,
	active_mask: u8,
	min_t: f32,
	lane_t: [f32; 4],
}

impl PacketStackEntry {
	const EMPTY: Self = Self {
		tagged_idx: 0,
		active_mask: 0,
		min_t: f32::INFINITY,
		lane_t: [f32::INFINITY; 4],
	};
}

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

/// Precomputed ray data for fast repeated BVH slab and root-AABB tests.
#[derive(Debug, Clone, Copy)]
pub struct PreparedRay {
	/// Underlying ray origin, direction, and maximum distance.
	pub ray: Ray,
	/// Reciprocal ray direction per axis (`0.0` for parallel axes indicated in `parallel_mask`).
	pub inv_dir: Vec3,
	/// Precomputed `-ray.origin * inv_dir` per axis for FMA slab tests.
	pub neg_orig_inv_dir: Vec3,
	/// Bitmask (`bit 0..=2`) marking axes where `|ray.direction[axis]| < 1e-12`.
	pub parallel_mask: u8,
}

impl PreparedRay {
	/// Precomputes reciprocal directions and `-origin * inv_dir` for `ray`.
	#[inline]
	#[must_use]
	pub fn new(ray: Ray) -> Self {
		let mut parallel_mask = 0u8;
		let mut inv_dir = Vec3::ZERO;
		let mut neg_orig_inv_dir = Vec3::ZERO;
		for axis in 0..3 {
			let d = ray.direction[axis];
			if d.abs() < 1e-12 {
				parallel_mask |= 1 << axis;
			} else {
				let inv = d.recip();
				inv_dir[axis] = inv;
				neg_orig_inv_dir[axis] = -ray.origin[axis] * inv;
			}
		}
		Self {
			ray,
			inv_dir,
			neg_orig_inv_dir,
			parallel_mask,
		}
	}

	/// Returns a copy with `ray.max_distance` replaced without recomputing direction reciprocals.
	#[inline]
	#[must_use]
	pub const fn with_max_distance(mut self, max_distance: f32) -> Self {
		self.ray.max_distance = max_distance;
		self
	}

	/// Tests `aabb` against this prepared ray, returning entry distance `t_enter` in `[0.0, ray.max_distance]`.
	#[inline]
	#[must_use]
	pub fn test_aabb(&self, aabb: &Aabb) -> Option<f32> {
		if likely(self.parallel_mask == 0) {
			let t1 = aabb.min * self.inv_dir + self.neg_orig_inv_dir;
			let t2 = aabb.max * self.inv_dir + self.neg_orig_inv_dir;
			let tmin = t1.min(t2);
			let tmax = t1.max(t2);
			let t_enter = tmin.x.max(tmin.y).max(tmin.z).max(0.0);
			let t_exit = tmax.x.min(tmax.y).min(tmax.z).min(self.ray.max_distance);
			(t_exit >= t_enter).then_some(t_enter)
		} else {
			aabb.test_ray_inv(
				self.ray.origin,
				self.inv_dir,
				self.parallel_mask,
				self.ray.max_distance,
			)
		}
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
	#[cfg_attr(feature = "serde", serde(default))]
	leaf_mask: u8,
	#[cfg_attr(feature = "serde", serde(default))]
	tags_valid: bool,
}

impl QuadAabb4 {
	const EMPTY: Self = Self {
		min: Vec3x4::splat(Aabb::EMPTY.min),
		max: Vec3x4::splat(Aabb::EMPTY.max),
		children: [NONE; 4],
		valid_mask: 0,
		leaf_mask: 0,
		tags_valid: false,
	};
}

/// Flattened 8-wide internal node for static BVH8 acceleration.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct FlatBvh8Node {
	min: Vec3x8,
	max: Vec3x8,
	/// Index into `FlatBvh8::nodes` (when `leaf_mask` bit is 0) or `FlatBvh8::leaves` (when bit is 1).
	children: [u32; 8],
	valid_mask: u8,
	leaf_mask: u8,
}

impl FlatBvh8Node {
	const EMPTY: Self = Self {
		min: Vec3x8::splat(Aabb::EMPTY.min),
		max: Vec3x8::splat(Aabb::EMPTY.max),
		children: [NONE; 8],
		valid_mask: 0,
		leaf_mask: 0,
	};
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct FlatBvh8<T: Copy + Eq> {
	nodes: Vec<FlatBvh8Node>,
	leaves: Vec<T>,
	root_aabb: Aabb,
}

#[derive(Debug, Clone, Default)]
struct QuadBatchScratch {
	dirty_quads: Vec<u32>,
	dirty_marks: Vec<u32>,
	stamp: u32,
}

impl PartialEq for QuadBatchScratch {
	#[inline]
	fn eq(&self, _other: &Self) -> bool {
		true
	}
}

/// Arena-based AVL-balanced dynamic AABB tree using compact `u32` indices.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DynamicBvh<T: Copy + Eq> {
	nodes: Vec<BvhNode<T>>,
	#[cfg_attr(feature = "serde", serde(default))]
	quads: Vec<QuadAabb4>,
	#[cfg_attr(feature = "serde", serde(default))]
	flat8: Option<FlatBvh8<T>>,
	root: Option<u32>,
	free_list: Option<u32>,
	update_leaf_calls: u64,
	#[cfg_attr(feature = "serde", serde(skip))]
	refit_counter: u64,
	#[cfg_attr(feature = "serde", serde(skip))]
	defer_quad_refresh: bool,
	#[cfg_attr(feature = "serde", serde(skip))]
	quads_dirty: bool,
	#[cfg_attr(feature = "serde", serde(skip))]
	batch_scratch: QuadBatchScratch,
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
			flat8: None,
			root: None,
			free_list: None,
			update_leaf_calls: 0,
			refit_counter: 0,
			defer_quad_refresh: false,
			quads_dirty: false,
			batch_scratch: QuadBatchScratch {
				dirty_quads: Vec::new(),
				dirty_marks: Vec::new(),
				stamp: 1,
			},
		}
	}

	/// Returns `true` if a flattened 8-wide BVH snapshot has been built and is up to date.
	#[inline]
	#[must_use]
	pub const fn has_flat_bvh8(&self) -> bool {
		self.flat8.is_some()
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
		self.flat8 = None;
		self.root = None;
		self.free_list = None;
		self.refit_counter = 0;
		self.defer_quad_refresh = false;
		self.quads_dirty = false;
		self.batch_scratch.dirty_quads.clear();
	}

	/// Defers 4-wide quad cache updates until [`Self::end_batch_update`] is called.
	pub fn begin_batch_update(&mut self) {
		self.defer_quad_refresh = true;
		self.batch_scratch.dirty_quads.clear();
		if self.batch_scratch.stamp == 0 {
			self.batch_scratch.stamp = 1;
		}
	}

	/// Ends a batch update and refreshes only internal 4-wide quad nodes touched during the batch.
	pub fn end_batch_update(&mut self) {
		self.defer_quad_refresh = false;
		if !self.quads_dirty {
			return;
		}
		self.quads_dirty = false;
		if self.quads.len() < self.nodes.len() {
			self.quads.resize(self.nodes.len(), QuadAabb4::EMPTY);
		}
		for idx_pos in 0..self.batch_scratch.dirty_quads.len() {
			let idx = self.batch_scratch.dirty_quads[idx_pos];
			let i = idx as usize;
			if i < self.nodes.len() {
				if self.nodes[i].height > 0 {
					self.refresh_quad_node(idx);
				} else {
					self.quads[i] = QuadAabb4::EMPTY;
				}
			}
		}
		self.batch_scratch.dirty_quads.clear();
		let next_stamp = self.batch_scratch.stamp.wrapping_add(1);
		if next_stamp == 0 {
			self.batch_scratch.dirty_marks.fill(0);
			self.batch_scratch.stamp = 1;
		} else {
			self.batch_scratch.stamp = next_stamp;
		}
	}

	/// Builds an immutable flat 8-wide BVH snapshot for static acceleration (automatically invalidated on tree edits).
	pub fn build_flat_bvh8(&mut self) {
		let Some(root) = self.root else {
			self.flat8 = None;
			return;
		};
		let root_node = &self.nodes[root as usize];
		if root_node.is_leaf() {
			let mut leaves = Vec::with_capacity(1);
			if let Some(payload) = root_node.payload {
				leaves.push(payload);
			} else {
				self.flat8 = None;
				return;
			}
			let mut mins = [Aabb::EMPTY.min; 8];
			let mut maxs = [Aabb::EMPTY.max; 8];
			mins[0] = root_node.aabb.min;
			maxs[0] = root_node.aabb.max;
			let mut children = [NONE; 8];
			children[0] = 0;
			self.flat8 = Some(FlatBvh8 {
				nodes: vec![FlatBvh8Node {
					min: Vec3x8::from_vecs(mins),
					max: Vec3x8::from_vecs(maxs),
					children,
					valid_mask: 1,
					leaf_mask: 1,
				}],
				leaves,
				root_aabb: root_node.aabb,
			});
			return;
		}

		let mut out_nodes = Vec::with_capacity((self.nodes.len() / 6).max(4));
		let mut out_leaves = Vec::with_capacity((self.nodes.len() / 2).max(4));
		out_nodes.push(FlatBvh8Node::EMPTY);
		let mut work: Vec<(usize, u32)> = Vec::new();
		work.push((0, root));

		while let Some((flat_idx, src_idx)) = work.pop() {
			let sn = &self.nodes[src_idx as usize];
			let mut frontier = [NONE; 8];
			let mut f_len = 0usize;
			if sn.left != NONE {
				frontier[f_len] = sn.left;
				f_len += 1;
			}
			if sn.right != NONE {
				frontier[f_len] = sn.right;
				f_len += 1;
			}

			while f_len < 8 {
				let mut best_slot = usize::MAX;
				let mut best_area = -1.0_f32;
				for slot in 0..f_len {
					let bn = &self.nodes[frontier[slot] as usize];
					if !bn.is_leaf() {
						let area = bn.aabb.surface_area();
						if area > best_area {
							best_area = area;
							best_slot = slot;
						}
					}
				}
				if best_slot == usize::MAX {
					break;
				}
				let exp = &self.nodes[frontier[best_slot] as usize];
				if exp.left != NONE && exp.right != NONE {
					frontier[best_slot] = exp.left;
					frontier[f_len] = exp.right;
					f_len += 1;
				} else if exp.left != NONE {
					frontier[best_slot] = exp.left;
				} else if exp.right != NONE {
					frontier[best_slot] = exp.right;
				} else {
					break;
				}
			}

			let mut mins = [Aabb::EMPTY.min; 8];
			let mut maxs = [Aabb::EMPTY.max; 8];
			let mut children = [NONE; 8];
			let mut valid_mask = 0u8;
			let mut leaf_mask = 0u8;

			for lane in 0..f_len {
				let c_idx = frontier[lane];
				let cn = &self.nodes[c_idx as usize];
				mins[lane] = cn.aabb.min;
				maxs[lane] = cn.aabb.max;
				if cn.is_leaf() {
					if let Some(payload) = cn.payload {
						let leaf_idx = out_leaves.len() as u32;
						out_leaves.push(payload);
						children[lane] = leaf_idx;
						valid_mask |= 1u8 << lane;
						leaf_mask |= 1u8 << lane;
					}
				} else {
					let next_flat_idx = out_nodes.len();
					out_nodes.push(FlatBvh8Node::EMPTY);
					children[lane] = next_flat_idx as u32;
					valid_mask |= 1u8 << lane;
					work.push((next_flat_idx, c_idx));
				}
			}

			out_nodes[flat_idx] = FlatBvh8Node {
				min: Vec3x8::from_vecs(mins),
				max: Vec3x8::from_vecs(maxs),
				children,
				valid_mask,
				leaf_mask,
			};
		}

		self.flat8 = Some(FlatBvh8 {
			nodes: out_nodes,
			leaves: out_leaves,
			root_aabb: root_node.aabb,
		});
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
			if idx != NONE {
				let i = idx as usize;
				if i >= self.batch_scratch.dirty_marks.len() {
					self.batch_scratch.dirty_marks.resize(self.nodes.len(), 0);
				}
				if self.batch_scratch.stamp == 0 {
					self.batch_scratch.stamp = 1;
				}
				if self.batch_scratch.dirty_marks[i] != self.batch_scratch.stamp {
					self.batch_scratch.dirty_marks[i] = self.batch_scratch.stamp;
					self.batch_scratch.dirty_quads.push(idx);
				}
			}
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
		let mut leaf_mask = 0u8;
		for k in 0..count {
			let c = children[k];
			let cn = &self.nodes[c as usize];
			mins[k] = cn.aabb.min;
			maxs[k] = cn.aabb.max;
			valid_mask |= 1u8 << k;
			if cn.is_leaf() {
				leaf_mask |= 1u8 << k;
			}
		}

		self.quads[i] = QuadAabb4 {
			min: Vec3x4::from_vecs(mins),
			max: Vec3x4::from_vecs(maxs),
			children,
			valid_mask,
			leaf_mask,
			tags_valid: true,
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
		self.flat8 = None;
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
		if let Some(ref flat8) = self.flat8 {
			if flat8.nodes.is_empty() || !flat8.root_aabb.intersects(query) {
				return;
			}
			let q_min = Vec3x8::splat(query.min);
			let q_max = Vec3x8::splat(query.max);
			let mut stack = [0u32; 256];
			let mut sp = 1usize;
			stack[0] = 0u32;
			let mut overflow: Vec<u32> = Vec::new();
			while sp > 0 || !overflow.is_empty() {
				let idx = if let Some(top) = overflow.pop() {
					top
				} else {
					sp -= 1;
					stack[sp]
				};
				let node = &flat8.nodes[idx as usize];
				let hit = Vec3x8::aabb_overlap_mask(node.min, node.max, q_min, q_max) & node.valid_mask;
				let mut leaf_hits = hit & node.leaf_mask;
				while leaf_hits != 0 {
					let lane = leaf_hits.trailing_zeros() as usize;
					leaf_hits &= leaf_hits - 1;
					callback(flat8.leaves[node.children[lane] as usize]);
				}
				let mut internal_hits = hit & !node.leaf_mask;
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
			return;
		}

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
				let hit = Vec3x4::aabb_overlap_mask(quad.min, quad.max, q_min, q_max) & quad.valid_mask;
				if likely(quad.tags_valid) {
					let mut leaf_hits = hit & quad.leaf_mask;
					while leaf_hits != 0 {
						let lane = leaf_hits.trailing_zeros() as usize;
						leaf_hits &= leaf_hits - 1;
						if let Some(payload) = nodes[quad.children[lane] as usize].payload {
							callback(payload);
						}
					}
					let mut internal_hits = hit & !quad.leaf_mask;
					while internal_hits != 0 {
						let lane = internal_hits.trailing_zeros() as usize;
						internal_hits &= internal_hits - 1;
						let child_idx = quad.children[lane];
						if sp < stack.len() && overflow.is_empty() {
							stack[sp] = child_idx;
							sp += 1;
						} else {
							overflow.push(child_idx);
						}
					}
				} else {
					let mut mask = hit;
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
	pub fn query_ray_pruned(&self, ray: &Ray, callback: impl FnMut(T, f32) -> f32) {
		let prepared = PreparedRay::new(*ray);
		self.query_prepared_ray_pruned(&prepared, callback);
	}

	/// Front-to-back traversal using a [`PreparedRay`], dynamically pruning with tightened `t_max`.
	pub fn query_prepared_ray_pruned(&self, prepared: &PreparedRay, callback: impl FnMut(T, f32) -> f32) {
		let Some(root_aabb) = self.root_aabb() else {
			return;
		};
		let Some(root_t) = prepared.test_aabb(&root_aabb) else {
			return;
		};
		self.query_prepared_ray_pruned_with_root_t(prepared, root_t, callback);
	}

	/// Front-to-back traversal using a [`PreparedRay`] and a pre-tested root entry distance `root_t`.
	pub fn query_prepared_ray_pruned_with_root_t(
		&self,
		prepared: &PreparedRay,
		root_t: f32,
		mut callback: impl FnMut(T, f32) -> f32,
	) {
		let Some(root) = self.root else {
			return;
		};
		let origin = prepared.ray.origin;
		let inv_dir = prepared.inv_dir;
		let neg_orig_inv_dir = prepared.neg_orig_inv_dir;
		let parallel_mask = prepared.parallel_mask;
		let mut t_max = prepared.ray.max_distance;
		if root_t > t_max {
			return;
		}
		let nodes = &self.nodes;

		if let Some(ref flat8) = self.flat8 {
			let orig8 = Vec3x8::splat(origin);
			let neg_orig_inv8 = Vec3x8::splat(neg_orig_inv_dir);
			let inv_dir8 = Vec3x8::splat(inv_dir);
			let mut stack = [(0u32, 0.0_f32); 128];
			let mut sp = 1usize;
			stack[0] = (0u32, root_t);
			let mut overflow: Vec<(u32, f32)> = Vec::new();
			while sp > 0 || !overflow.is_empty() {
				let (tagged_idx, node_t) = if sp > 0 {
					sp -= 1;
					stack[sp]
				} else {
					overflow.pop().unwrap()
				};
				if node_t > t_max {
					continue;
				}
				if (tagged_idx & LEAF_TAG) != 0 {
					let leaf_idx = (tagged_idx & !LEAF_TAG) as usize;
					let next_max = callback(flat8.leaves[leaf_idx], t_max);
					if next_max < t_max {
						t_max = next_max;
					}
					continue;
				}
				let fnode = &flat8.nodes[tagged_idx as usize];
				let (t_enters, raw_mask) = if likely(parallel_mask == 0) {
					Vec3x8::ray_slab_8wide_fma(fnode.min, fnode.max, neg_orig_inv8, inv_dir8, t_max)
				} else {
					let mins = fnode.min.to_vecs();
					let maxs = fnode.max.to_vecs();
					let mut t_arr = [f32::INFINITY; 8];
					let mut mask = 0u8;
					for k in 0..8 {
						if (fnode.valid_mask & (1 << k)) != 0
							&& let Some(t) = Aabb::new(mins[k], maxs[k]).test_ray_inv(origin, inv_dir, parallel_mask, t_max)
						{
							t_arr[k] = t;
							mask |= 1u8 << k;
						}
					}
					let _ = orig8;
					(t_arr, mask)
				};
				let mut mask = raw_mask & fnode.valid_mask;
				if mask != 0 {
					let mut hits = [(0u32, 0.0_f32); 8];
					let mut count = 0usize;
					while mask != 0 {
						let lane = mask.trailing_zeros() as usize;
						mask &= mask - 1;
						let tag = if (fnode.leaf_mask & (1 << lane)) != 0 {
							LEAF_TAG
						} else {
							0
						};
						hits[count] = (fnode.children[lane] | tag, t_enters[lane]);
						count += 1;
					}
					for i in 1..count {
						let key = hits[i];
						let mut j = i;
						while j > 0 && hits[j - 1].1 < key.1 {
							hits[j] = hits[j - 1];
							j -= 1;
						}
						hits[j] = key;
					}
					for &(c, t) in &hits[..count] {
						if sp < 128 && overflow.is_empty() {
							stack[sp] = (c, t);
							sp += 1;
						} else {
							overflow.push((c, t));
						}
					}
				}
			}
			return;
		}

		if nodes[root as usize].is_leaf() {
			if let Some(payload) = nodes[root as usize].payload {
				let _ = callback(payload, t_max);
			}
			return;
		}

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

		if likely(parallel_mask == 0) {
			let quads = &self.quads;
			let neg_orig_inv4 = Vec3x4::splat(neg_orig_inv_dir);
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
				if (idx & LEAF_TAG) != 0 {
					let leaf_idx = (idx & !LEAF_TAG) as usize;
					if let Some(payload) = nodes[leaf_idx].payload {
						let next_max = callback(payload, t_max);
						if next_max < t_max {
							t_max = next_max;
						}
					}
					continue;
				}
				if let Some(quad) = quads.get(idx as usize)
					&& quad.valid_mask != 0
				{
					let (t_enters, raw_mask) =
						Vec3x4::ray_slab_4wide_fma(quad.min, quad.max, neg_orig_inv4, inv_dir4, t_max);
					let mut mask = raw_mask & quad.valid_mask;
					if mask != 0 {
						let mut hits = [(0u32, 0.0_f32); 4];
						let mut count = 0usize;
						if likely(quad.tags_valid) {
							while mask != 0 {
								let lane = mask.trailing_zeros() as usize;
								mask &= mask - 1;
								let tag = if (quad.leaf_mask & (1 << lane)) != 0 {
									LEAF_TAG
								} else {
									0
								};
								hits[count] = (quad.children[lane] | tag, t_enters[lane]);
								count += 1;
							}
						} else {
							while mask != 0 {
								let lane = mask.trailing_zeros() as usize;
								mask &= mask - 1;
								let c = quad.children[lane];
								let tag = if nodes[c as usize].is_leaf() { LEAF_TAG } else { 0 };
								hits[count] = (c | tag, t_enters[lane]);
								count += 1;
							}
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

	/// Front-to-back 4-ray packet traversal with independent per-lane dynamic `t_max` pruning.
	///
	/// Invokes `callback(lane, payload, current_t_max)` for each hit leaf and active ray lane `0..=3`,
	/// tightening that lane's `t_max` when the returned value is smaller. Falls back to individual
	/// single-ray queries when rays have near-parallel axes or span different direction octants.
	pub fn query_ray_packet4(&self, rays: &[PreparedRay; 4], mut callback: impl FnMut(usize, T, f32) -> f32) {
		let Some(root) = self.root else {
			return;
		};
		let p_mask = rays[0].parallel_mask | rays[1].parallel_mask | rays[2].parallel_mask | rays[3].parallel_mask;
		let sx0 = rays[0].inv_dir.x >= 0.0;
		let sy0 = rays[0].inv_dir.y >= 0.0;
		let sz0 = rays[0].inv_dir.z >= 0.0;
		let coherent = p_mask == 0
			&& (1..4).all(|i| {
				(rays[i].inv_dir.x >= 0.0) == sx0
					&& (rays[i].inv_dir.y >= 0.0) == sy0
					&& (rays[i].inv_dir.z >= 0.0) == sz0
			});
		if !coherent {
			for (lane, ray) in rays.iter().enumerate() {
				self.query_prepared_ray_pruned(ray, |payload, t_max| callback(lane, payload, t_max));
			}
			return;
		}

		let root_aabb = self
			.flat8
			.as_ref()
			.map_or(self.nodes[root as usize].aabb, |f| f.root_aabb);
		let mut lane_t_max = [
			rays[0].ray.max_distance,
			rays[1].ray.max_distance,
			rays[2].ray.max_distance,
			rays[3].ray.max_distance,
		];
		let mut root_lane_t = [f32::INFINITY; 4];
		let mut active_root_mask = 0u8;
		for lane in 0..4 {
			if let Some(t) = rays[lane].test_aabb(&root_aabb) {
				root_lane_t[lane] = t;
				active_root_mask |= 1u8 << lane;
			}
		}
		if active_root_mask == 0 {
			return;
		}
		if active_root_mask.count_ones() == 1 {
			let lane = active_root_mask.trailing_zeros() as usize;
			self.query_prepared_ray_pruned_with_root_t(&rays[lane], root_lane_t[lane], |payload, t_max| {
				callback(lane, payload, t_max)
			});
			return;
		}
		let root_min_t = root_lane_t[0]
			.min(root_lane_t[1])
			.min(root_lane_t[2])
			.min(root_lane_t[3]);

		if let Some(ref flat8) = self.flat8 {
			if flat8.nodes.is_empty() {
				return;
			}
			let neg_orig_inv8 = [
				Vec3x8::splat(rays[0].neg_orig_inv_dir),
				Vec3x8::splat(rays[1].neg_orig_inv_dir),
				Vec3x8::splat(rays[2].neg_orig_inv_dir),
				Vec3x8::splat(rays[3].neg_orig_inv_dir),
			];
			let inv_dir8 = [
				Vec3x8::splat(rays[0].inv_dir),
				Vec3x8::splat(rays[1].inv_dir),
				Vec3x8::splat(rays[2].inv_dir),
				Vec3x8::splat(rays[3].inv_dir),
			];
			let mut stack = [PacketStackEntry::EMPTY; 128];
			let mut sp = 1usize;
			stack[0] = PacketStackEntry {
				tagged_idx: 0,
				active_mask: active_root_mask,
				min_t: root_min_t,
				lane_t: root_lane_t,
			};
			let mut overflow: Vec<PacketStackEntry> = Vec::new();
			loop {
				let entry = if likely(overflow.is_empty()) {
					if sp == 0 {
						break;
					}
					sp -= 1;
					stack[sp]
				} else if let Some(top) = overflow.pop() {
					top
				} else {
					break;
				};

				let mut active_mask = entry.active_mask;
				let mut tmp = active_mask;
				while tmp != 0 {
					let lane = tmp.trailing_zeros() as usize;
					tmp &= tmp - 1;
					if entry.lane_t[lane] > lane_t_max[lane] {
						active_mask &= !(1u8 << lane);
					}
				}
				if active_mask == 0 {
					continue;
				}

				if (entry.tagged_idx & LEAF_TAG) != 0 {
					let payload = flat8.leaves[(entry.tagged_idx & !LEAF_TAG) as usize];
					let mut lmask = active_mask;
					while lmask != 0 {
						let lane = lmask.trailing_zeros() as usize;
						lmask &= lmask - 1;
						let cur = lane_t_max[lane];
						let next_max = callback(lane, payload, cur);
						if next_max < cur {
							lane_t_max[lane] = next_max;
						}
					}
					continue;
				}

				let fnode = &flat8.nodes[entry.tagged_idx as usize];
				if fnode.valid_mask == 0 {
					continue;
				}
				let mut child_active = [0u8; 8];
				let mut child_lane_t = [[f32::INFINITY; 4]; 8];
				let mut any_child_mask = 0u8;

				let mut lmask = active_mask;
				while lmask != 0 {
					let lane = lmask.trailing_zeros() as usize;
					lmask &= lmask - 1;
					let (t_enters, raw_mask) = Vec3x8::ray_slab_8wide_fma(
						fnode.min,
						fnode.max,
						neg_orig_inv8[lane],
						inv_dir8[lane],
						lane_t_max[lane],
					);
					let mut hit_children = raw_mask & fnode.valid_mask;
					any_child_mask |= hit_children;
					let lane_bit = 1u8 << lane;
					while hit_children != 0 {
						let c = hit_children.trailing_zeros() as usize;
						hit_children &= hit_children - 1;
						child_active[c] |= lane_bit;
						child_lane_t[c][lane] = t_enters[c];
					}
				}

				if any_child_mask != 0 {
					let mut hits = [PacketStackEntry::EMPTY; 8];
					let mut count = 0usize;
					while any_child_mask != 0 {
						let c = any_child_mask.trailing_zeros() as usize;
						any_child_mask &= any_child_mask - 1;
						let lt = child_lane_t[c];
						let min_t = lt[0].min(lt[1]).min(lt[2]).min(lt[3]);
						let tag = if (fnode.leaf_mask & (1 << c)) != 0 { LEAF_TAG } else { 0 };
						hits[count] = PacketStackEntry {
							tagged_idx: fnode.children[c] | tag,
							active_mask: child_active[c],
							min_t,
							lane_t: lt,
						};
						count += 1;
					}
					for i in 1..count {
						let key = hits[i];
						let mut j = i;
						while j > 0 && hits[j - 1].min_t < key.min_t {
							hits[j] = hits[j - 1];
							j -= 1;
						}
						hits[j] = key;
					}
					for &item in &hits[..count] {
						if sp < 128 && overflow.is_empty() {
							stack[sp] = item;
							sp += 1;
						} else {
							overflow.push(item);
						}
					}
				}
			}
			return;
		}

		let nodes = &self.nodes;
		if nodes[root as usize].is_leaf() {
			if let Some(payload) = nodes[root as usize].payload {
				let mut lmask = active_root_mask;
				while lmask != 0 {
					let lane = lmask.trailing_zeros() as usize;
					lmask &= lmask - 1;
					let cur = lane_t_max[lane];
					let next_max = callback(lane, payload, cur);
					if next_max < cur {
						lane_t_max[lane] = next_max;
					}
				}
			}
			return;
		}

		let quads = &self.quads;
		let neg_orig_inv4 = [
			Vec3x4::splat(rays[0].neg_orig_inv_dir),
			Vec3x4::splat(rays[1].neg_orig_inv_dir),
			Vec3x4::splat(rays[2].neg_orig_inv_dir),
			Vec3x4::splat(rays[3].neg_orig_inv_dir),
		];
		let inv_dir4 = [
			Vec3x4::splat(rays[0].inv_dir),
			Vec3x4::splat(rays[1].inv_dir),
			Vec3x4::splat(rays[2].inv_dir),
			Vec3x4::splat(rays[3].inv_dir),
		];
		let mut stack = [PacketStackEntry::EMPTY; 128];
		let mut sp = 1usize;
		stack[0] = PacketStackEntry {
			tagged_idx: root,
			active_mask: active_root_mask,
			min_t: root_min_t,
			lane_t: root_lane_t,
		};
		let mut overflow: Vec<PacketStackEntry> = Vec::new();

		macro_rules! push_entry {
			($item:expr) => {
				if sp < 128 && overflow.is_empty() {
					stack[sp] = $item;
					sp += 1;
				} else {
					overflow.push($item);
				}
			};
		}

		loop {
			let entry = if likely(overflow.is_empty()) {
				if sp == 0 {
					break;
				}
				sp -= 1;
				stack[sp]
			} else if let Some(top) = overflow.pop() {
				top
			} else {
				break;
			};

			let mut active_mask = entry.active_mask;
			let mut tmp = active_mask;
			while tmp != 0 {
				let lane = tmp.trailing_zeros() as usize;
				tmp &= tmp - 1;
				if entry.lane_t[lane] > lane_t_max[lane] {
					active_mask &= !(1u8 << lane);
				}
			}
			if active_mask == 0 {
				continue;
			}

			if (entry.tagged_idx & LEAF_TAG) != 0 {
				let leaf_idx = (entry.tagged_idx & !LEAF_TAG) as usize;
				if let Some(payload) = nodes[leaf_idx].payload {
					let mut lmask = active_mask;
					while lmask != 0 {
						let lane = lmask.trailing_zeros() as usize;
						lmask &= lmask - 1;
						let cur = lane_t_max[lane];
						let next_max = callback(lane, payload, cur);
						if next_max < cur {
							lane_t_max[lane] = next_max;
						}
					}
				}
				continue;
			}

			if let Some(quad) = quads.get(entry.tagged_idx as usize)
				&& quad.valid_mask != 0
			{
				let mut child_active = [0u8; 4];
				let mut child_lane_t = [[f32::INFINITY; 4]; 4];
				let mut any_child_mask = 0u8;

				let mut lmask = active_mask;
				while lmask != 0 {
					let lane = lmask.trailing_zeros() as usize;
					lmask &= lmask - 1;
					let (t_enters, raw_mask) = Vec3x4::ray_slab_4wide_fma(
						quad.min,
						quad.max,
						neg_orig_inv4[lane],
						inv_dir4[lane],
						lane_t_max[lane],
					);
					let mut hit_children = raw_mask & quad.valid_mask;
					any_child_mask |= hit_children;
					let lane_bit = 1u8 << lane;
					while hit_children != 0 {
						let c = hit_children.trailing_zeros() as usize;
						hit_children &= hit_children - 1;
						child_active[c] |= lane_bit;
						child_lane_t[c][lane] = t_enters[c];
					}
				}

				if any_child_mask != 0 {
					let mut hits = [PacketStackEntry::EMPTY; 4];
					let mut count = 0usize;
					while any_child_mask != 0 {
						let c = any_child_mask.trailing_zeros() as usize;
						any_child_mask &= any_child_mask - 1;
						let child_idx = quad.children[c];
						let lt = child_lane_t[c];
						let min_t = lt[0].min(lt[1]).min(lt[2]).min(lt[3]);
						let is_leaf = if likely(quad.tags_valid) {
							(quad.leaf_mask & (1 << c)) != 0
						} else {
							nodes[child_idx as usize].is_leaf()
						};
						let tag = if is_leaf { LEAF_TAG } else { 0 };
						hits[count] = PacketStackEntry {
							tagged_idx: child_idx | tag,
							active_mask: child_active[c],
							min_t,
							lane_t: lt,
						};
						count += 1;
					}
					if count > 1 {
						for i in 1..count {
							let key = hits[i];
							let mut j = i;
							while j > 0 && hits[j - 1].min_t < key.min_t {
								hits[j] = hits[j - 1];
								j -= 1;
							}
							hits[j] = key;
						}
					}
					for &item in &hits[..count] {
						push_entry!(item);
					}
				}
			} else {
				let node = &nodes[entry.tagged_idx as usize];
				let l = node.left;
				if l == NONE {
					if let Some(payload) = node.payload {
						let mut lmask = active_mask;
						while lmask != 0 {
							let lane = lmask.trailing_zeros() as usize;
							lmask &= lmask - 1;
							let cur = lane_t_max[lane];
							let next_max = callback(lane, payload, cur);
							if next_max < cur {
								lane_t_max[lane] = next_max;
							}
						}
					}
				} else {
					let r = node.right;
					let mut l_active = 0u8;
					let mut l_t = [f32::INFINITY; 4];
					let mut r_active = 0u8;
					let mut r_t = [f32::INFINITY; 4];
					let mut lmask = active_mask;
					while lmask != 0 {
						let lane = lmask.trailing_zeros() as usize;
						lmask &= lmask - 1;
						let lane_bit = 1u8 << lane;
						if let Some(tl) = nodes[l as usize].aabb.test_ray_inv_fast(
							rays[lane].ray.origin,
							rays[lane].inv_dir,
							lane_t_max[lane],
						) {
							l_active |= lane_bit;
							l_t[lane] = tl;
						}
						if r != NONE
							&& let Some(tr) = nodes[r as usize].aabb.test_ray_inv_fast(
								rays[lane].ray.origin,
								rays[lane].inv_dir,
								lane_t_max[lane],
							) {
							r_active |= lane_bit;
							r_t[lane] = tr;
						}
					}
					let l_entry = (l_active != 0).then(|| PacketStackEntry {
						tagged_idx: l,
						active_mask: l_active,
						min_t: l_t[0].min(l_t[1]).min(l_t[2]).min(l_t[3]),
						lane_t: l_t,
					});
					let r_entry = (r_active != 0).then(|| PacketStackEntry {
						tagged_idx: r,
						active_mask: r_active,
						min_t: r_t[0].min(r_t[1]).min(r_t[2]).min(r_t[3]),
						lane_t: r_t,
					});
					match (l_entry, r_entry) {
						(Some(le), Some(re)) => {
							if le.min_t <= re.min_t {
								push_entry!(re);
								push_entry!(le);
							} else {
								push_entry!(le);
								push_entry!(re);
							}
						}
						(Some(le), None) => push_entry!(le),
						(None, Some(re)) => push_entry!(re),
						(None, None) => {}
					}
				}
			}
		}
	}

	/// Front-to-back traversal of a swept AABB (origin moved along `dir` by up to `max_dist`, inflated by `expand`),
	/// pruning nodes farther than the tightening `best_t` bound updated via `callback(payload, &mut best_t)`.
	pub fn query_ray_swept(
		&self,
		origin: Vec3,
		dir: Vec3,
		expand: Vec3,
		max_dist: f32,
		mut callback: impl FnMut(T, &mut f32),
	) {
		let Some(root) = self.root else {
			return;
		};
		if !origin.is_finite()
			|| !dir.is_finite()
			|| !expand.is_finite()
			|| !max_dist.is_finite()
			|| max_dist < 0.0
		{
			return;
		}
		let mut parallel_mask = 0u8;
		let mut inv_dir = Vec3::ZERO;
		let mut neg_orig_inv_dir = Vec3::ZERO;
		for axis in 0..3 {
			let d = dir[axis];
			if d.abs() < 1e-12 {
				parallel_mask |= 1 << axis;
			} else {
				let inv = d.recip();
				inv_dir[axis] = inv;
				neg_orig_inv_dir[axis] = -origin[axis] * inv;
			}
		}

		let root_aabb = self
			.flat8
			.as_ref()
			.map_or(self.nodes[root as usize].aabb, |f| f.root_aabb);
		let inflated_root = Aabb::new(root_aabb.min - expand, root_aabb.max + expand);
		let root_t = if likely(parallel_mask == 0) {
			inflated_root.test_ray_inv_fast(origin, inv_dir, max_dist)
		} else {
			inflated_root.test_ray_inv(origin, inv_dir, parallel_mask, max_dist)
		};
		let Some(root_t) = root_t else {
			return;
		};

		let mut best_t = max_dist;
		let nodes = &self.nodes;

		if let Some(ref flat8) = self.flat8 {
			let neg_orig_inv8 = Vec3x8::splat(neg_orig_inv_dir);
			let inv_dir8 = Vec3x8::splat(inv_dir);
			let exp8 = Vec3x8::splat(expand);
			let mut stack = [(0u32, 0.0_f32); 128];
			let mut sp = 1usize;
			stack[0] = (0u32, root_t);
			let mut overflow: Vec<(u32, f32)> = Vec::new();
			while sp > 0 || !overflow.is_empty() {
				let (tagged_idx, node_t) = if sp > 0 {
					sp -= 1;
					stack[sp]
				} else {
					overflow.pop().unwrap()
				};
				if node_t > best_t {
					continue;
				}
				if (tagged_idx & LEAF_TAG) != 0 {
					let leaf_idx = (tagged_idx & !LEAF_TAG) as usize;
					callback(flat8.leaves[leaf_idx], &mut best_t);
					continue;
				}
				let fnode = &flat8.nodes[tagged_idx as usize];
				let (t_enters, raw_mask) = if likely(parallel_mask == 0) {
					Vec3x8::ray_slab_8wide_fma(fnode.min - exp8, fnode.max + exp8, neg_orig_inv8, inv_dir8, best_t)
				} else {
					let mins = (fnode.min - exp8).to_vecs();
					let maxs = (fnode.max + exp8).to_vecs();
					let mut t_arr = [f32::INFINITY; 8];
					let mut mask = 0u8;
					for k in 0..8 {
						if (fnode.valid_mask & (1 << k)) != 0
							&& let Some(t) =
								Aabb::new(mins[k], maxs[k]).test_ray_inv(origin, inv_dir, parallel_mask, best_t)
						{
							t_arr[k] = t;
							mask |= 1u8 << k;
						}
					}
					(t_arr, mask)
				};
				let mut mask = raw_mask & fnode.valid_mask;
				if mask != 0 {
					let mut hits = [(0u32, 0.0_f32); 8];
					let mut count = 0usize;
					while mask != 0 {
						let lane = mask.trailing_zeros() as usize;
						mask &= mask - 1;
						let tag = if (fnode.leaf_mask & (1 << lane)) != 0 {
							LEAF_TAG
						} else {
							0
						};
						hits[count] = (fnode.children[lane] | tag, t_enters[lane]);
						count += 1;
					}
					for i in 1..count {
						let key = hits[i];
						let mut j = i;
						while j > 0 && hits[j - 1].1 < key.1 {
							hits[j] = hits[j - 1];
							j -= 1;
						}
						hits[j] = key;
					}
					for &(c, t) in &hits[..count] {
						if sp < 128 && overflow.is_empty() {
							stack[sp] = (c, t);
							sp += 1;
						} else {
							overflow.push((c, t));
						}
					}
				}
			}
			return;
		}

		if nodes[root as usize].is_leaf() {
			if let Some(payload) = nodes[root as usize].payload {
				callback(payload, &mut best_t);
			}
			return;
		}

		let mut stack = [(0u32, 0.0_f32); 128];
		let mut sp = 1usize;
		stack[0] = (root, root_t);
		let mut overflow: Vec<(u32, f32)> = Vec::new();

		macro_rules! push_node {
			($item:expr) => {
				if sp < 128 && overflow.is_empty() {
					stack[sp] = $item;
					sp += 1;
				} else {
					overflow.push($item);
				}
			};
		}

		if likely(parallel_mask == 0) {
			let quads = &self.quads;
			let neg_orig_inv4 = Vec3x4::splat(neg_orig_inv_dir);
			let inv_dir4 = Vec3x4::splat(inv_dir);
			let exp4 = Vec3x4::splat(expand);
			loop {
				let (idx, node_t) = if sp > 0 {
					sp -= 1;
					stack[sp]
				} else if let Some(top) = overflow.pop() {
					top
				} else {
					break;
				};
				if node_t > best_t {
					continue;
				}
				if (idx & LEAF_TAG) != 0 {
					let leaf_idx = (idx & !LEAF_TAG) as usize;
					if let Some(payload) = nodes[leaf_idx].payload {
						callback(payload, &mut best_t);
					}
					continue;
				}
				if let Some(quad) = quads.get(idx as usize)
					&& quad.valid_mask != 0
				{
					let (t_enters, raw_mask) =
						Vec3x4::ray_slab_4wide_fma(quad.min - exp4, quad.max + exp4, neg_orig_inv4, inv_dir4, best_t);
					let mut mask = raw_mask & quad.valid_mask;
					if mask != 0 {
						let mut hits = [(0u32, 0.0_f32); 4];
						let mut count = 0usize;
						if likely(quad.tags_valid) {
							while mask != 0 {
								let lane = mask.trailing_zeros() as usize;
								mask &= mask - 1;
								let tag = if (quad.leaf_mask & (1 << lane)) != 0 {
									LEAF_TAG
								} else {
									0
								};
								hits[count] = (quad.children[lane] | tag, t_enters[lane]);
								count += 1;
							}
						} else {
							while mask != 0 {
								let lane = mask.trailing_zeros() as usize;
								mask &= mask - 1;
								let c = quad.children[lane];
								let tag = if nodes[c as usize].is_leaf() { LEAF_TAG } else { 0 };
								hits[count] = (c | tag, t_enters[lane]);
								count += 1;
							}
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
					let node = &nodes[idx as usize];
					let l = node.left;
					if l == NONE {
						if let Some(payload) = node.payload {
							callback(payload, &mut best_t);
						}
					} else {
						let r = node.right;
						let la = nodes[l as usize].aabb;
						let hit_l = Aabb::new(la.min - expand, la.max + expand).test_ray_inv_fast(origin, inv_dir, best_t);
						let hit_r = if r == NONE {
							None
						} else {
							let ra = nodes[r as usize].aabb;
							Aabb::new(ra.min - expand, ra.max + expand).test_ray_inv_fast(origin, inv_dir, best_t)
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
		} else {
			while sp > 0 || !overflow.is_empty() {
				let (idx, node_t) = if let Some(top) = overflow.pop() {
					top
				} else {
					sp -= 1;
					stack[sp]
				};
				if node_t > best_t {
					continue;
				}
				let node = &nodes[idx as usize];
				let l = node.left;
				if l == NONE {
					if let Some(payload) = node.payload {
						callback(payload, &mut best_t);
					}
				} else {
					let r = node.right;
					let la = nodes[l as usize].aabb;
					let hit_l = Aabb::new(la.min - expand, la.max + expand).test_ray_inv(
						origin,
						inv_dir,
						parallel_mask,
						best_t,
					);
					let hit_r = if r == NONE {
						None
					} else {
						let ra = nodes[r as usize].aabb;
						Aabb::new(ra.min - expand, ra.max + expand).test_ray_inv(
							origin,
							inv_dir,
							parallel_mask,
							best_t,
						)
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
		self.flat8 = None;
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
		self.flat8 = None;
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

	#[test]
	fn flat_bvh8_matches_scalar_aabb_and_ray_queries() {
		let mut bvh: DynamicBvh<u32> = DynamicBvh::new();
		for i in 0..160u32 {
			let x = (i % 10) as f32 * 1.8;
			let y = ((i / 10) % 4) as f32 * 1.4;
			let z = (i / 40) as f32 * 2.1;
			bvh.insert_leaf_with_margin(i, &Aabb::from_center_half_extents(Vec3::new(x, y, z), Vec3::splat(0.55)), 0.001);
		}
		bvh.build_flat_bvh8();
		assert!(bvh.has_flat_bvh8());

		for k in 0..8u32 {
			let q = Aabb::from_center_half_extents(Vec3::new(k as f32 * 2.0, 2.0, 3.0), Vec3::splat(3.2));
			let mut expected = Vec::new();
			bvh.query_aabb(&q, |p| expected.push(p));
			expected.sort_unstable();
			let mut actual = Vec::new();
			bvh.query_aabb_4wide(&q, |p| actual.push(p));
			actual.sort_unstable();
			assert_eq!(actual, expected);

			let r = Ray::try_new(Vec3::new(-5.0, (k as f32) * 0.6, 2.0), Vec3::new(1.0, 0.05, 0.2), 40.0).unwrap();
			let mut r_expected = Vec::new();
			// Compare flat8 ray query against cloned non-flat8 BVH.
			let mut plain = bvh.clone();
			plain.flat8 = None;
			plain.query_ray(&r, |p| r_expected.push(p));
			r_expected.sort_unstable();
			let mut r_actual = Vec::new();
			bvh.query_ray(&r, |p| r_actual.push(p));
			r_actual.sort_unstable();
			assert_eq!(r_actual, r_expected);
		}

		// Mutation automatically invalidates flat8.
		let extra = bvh.insert_leaf(999, &Aabb::from_center_half_extents(Vec3::splat(1.0), Vec3::splat(0.5)));
		assert!(!bvh.has_flat_bvh8());
		bvh.remove_leaf(extra);
		assert!(!bvh.has_flat_bvh8());
	}

	#[test]
	fn query_ray_packet4_matches_single_ray_pruned_bit_exact() {
		let mut bvh: DynamicBvh<u32> = DynamicBvh::new();
		let mut leaf_aabbs: Vec<Aabb> = Vec::new();
		for i in 0..180u32 {
			let x = (i % 10) as f32 * 1.7;
			let y = ((i / 10) % 4) as f32 * 1.4;
			let z = (i / 40) as f32 * 1.9;
			let aabb = Aabb::from_center_half_extents(Vec3::new(x, y, z), Vec3::splat(0.55));
			leaf_aabbs.push(aabb);
			bvh.insert_leaf_with_margin(i, &aabb, 0.001);
		}
		// Add overlapping leaves to exercise exact distance ties and payload tie-breaking.
		for k in 0..6u32 {
			let aabb = Aabb::from_center_half_extents(Vec3::new(3.4, 1.4, 1.9), Vec3::splat(0.55));
			leaf_aabbs.push(aabb);
			bvh.insert_leaf_with_margin(180 + k, &aabb, 0.001);
		}

		let bundles: [[Ray; 4]; 6] = [
			// Coherent positive octant
			[
				Ray::try_new(Vec3::new(-3.0, 0.2, 0.1), Vec3::new(1.0, 0.15, 0.25), 50.0).unwrap(),
				Ray::try_new(Vec3::new(-3.0, 1.4, 1.9), Vec3::new(1.0, 0.12, 0.22), 50.0).unwrap(),
				Ray::try_new(Vec3::new(-2.5, 2.8, 3.8), Vec3::new(1.0, 0.18, 0.10), 50.0).unwrap(),
				Ray::try_new(Vec3::new(-3.0, 1.5, 2.0), Vec3::new(1.0, 0.08, 0.14), 50.0).unwrap(),
			],
			// Coherent negative octant
			[
				Ray::try_new(Vec3::new(22.0, 7.0, 10.0), Vec3::new(-1.0, -0.2, -0.3), 60.0).unwrap(),
				Ray::try_new(Vec3::new(20.0, 6.0, 9.0), Vec3::new(-0.9, -0.25, -0.2), 60.0).unwrap(),
				Ray::try_new(Vec3::new(24.0, 8.0, 11.0), Vec3::new(-1.0, -0.15, -0.35), 60.0).unwrap(),
				Ray::try_new(Vec3::new(18.0, 5.0, 8.0), Vec3::new(-0.8, -0.3, -0.25), 60.0).unwrap(),
			],
			// Partial hit + single-active-lane + short max_distance
			[
				Ray::try_new(Vec3::new(-50.0, -50.0, -50.0), Vec3::new(1.0, 0.1, 0.1), 5.0).unwrap(),
				Ray::try_new(Vec3::new(-2.0, 1.4, 1.9), Vec3::new(1.0, 0.05, 0.05), 25.0).unwrap(),
				Ray::try_new(Vec3::new(50.0, 50.0, 50.0), Vec3::new(1.0, 0.2, 0.3), 10.0).unwrap(),
				Ray::try_new(Vec3::new(-100.0, 100.0, -100.0), Vec3::new(1.0, 0.3, 0.2), 4.0).unwrap(),
			],
			// All-miss bundle
			[
				Ray::try_new(Vec3::new(-30.0, -30.0, -30.0), Vec3::new(-1.0, -0.2, -0.1), 20.0).unwrap(),
				Ray::try_new(Vec3::new(-31.0, -30.0, -30.0), Vec3::new(-1.0, -0.1, -0.2), 20.0).unwrap(),
				Ray::try_new(Vec3::new(80.0, 80.0, 80.0), Vec3::new(-1.0, -0.1, -0.1), 5.0).unwrap(),
				Ray::try_new(Vec3::new(90.0, 90.0, 90.0), Vec3::new(-1.0, -0.2, -0.2), 5.0).unwrap(),
			],
			// Incoherent / opposite-direction bundle
			[
				Ray::try_new(Vec3::new(-3.0, 1.4, 1.9), Vec3::new(1.0, 0.1, 0.1), 40.0).unwrap(),
				Ray::try_new(Vec3::new(20.0, 1.4, 1.9), Vec3::new(-1.0, 0.1, 0.1), 40.0).unwrap(),
				Ray::try_new(Vec3::new(5.0, -4.0, 2.0), Vec3::new(0.1, 1.0, -0.2), 40.0).unwrap(),
				Ray::try_new(Vec3::new(5.0, 8.0, 9.0), Vec3::new(-0.2, -0.8, -0.4), 40.0).unwrap(),
			],
			// Near-parallel / axis-aligned bundle (parallel_mask != 0)
			[
				Ray::try_new(Vec3::new(-2.0, 1.4, 1.9), Vec3::X, 40.0).unwrap(),
				Ray::try_new(Vec3::new(3.4, -2.0, 1.9), Vec3::Y, 40.0).unwrap(),
				Ray::try_new(Vec3::new(3.4, 1.4, -2.0), Vec3::Z, 40.0).unwrap(),
				Ray::try_new(Vec3::new(3.4, 1.4, 1.9), Vec3::new(1.0, 0.0, 0.2), 40.0).unwrap(),
			],
		];

		let verify_tree = |tree: &DynamicBvh<u32>, label: &str| {
			for (b_idx, bundle) in bundles.iter().enumerate() {
				let prepared = [
					PreparedRay::new(bundle[0]),
					PreparedRay::new(bundle[1]),
					PreparedRay::new(bundle[2]),
					PreparedRay::new(bundle[3]),
				];

				let mut expected_best: [Option<(u32, f32)>; 4] = [None; 4];
				let mut expected_visited: [Vec<u32>; 4] = Default::default();
				for lane in 0..4 {
					tree.query_ray_pruned(&bundle[lane], |payload, cur_t_max| {
						let pre = PreparedRay::new(bundle[lane]).with_max_distance(cur_t_max);
						if let Some(t) = pre.test_aabb(&leaf_aabbs[payload as usize]) {
							let better = expected_best[lane]
								.is_none_or(|(bp, bt)| t < bt || (t == bt && payload < bp));
							if better {
								expected_best[lane] = Some((payload, t));
								return t;
							}
						}
						cur_t_max
					});
					tree.query_ray(&bundle[lane], |payload| expected_visited[lane].push(payload));
					expected_visited[lane].sort_unstable();
				}

				let mut actual_best: [Option<(u32, f32)>; 4] = [None; 4];
				tree.query_ray_packet4(&prepared, |lane, payload, cur_t_max| {
					let pre = prepared[lane].with_max_distance(cur_t_max);
					if let Some(t) = pre.test_aabb(&leaf_aabbs[payload as usize]) {
						let better = actual_best[lane]
							.is_none_or(|(bp, bt)| t < bt || (t == bt && payload < bp));
						if better {
							actual_best[lane] = Some((payload, t));
							return t;
						}
					}
					cur_t_max
				});

				let mut actual_visited: [Vec<u32>; 4] = Default::default();
				tree.query_ray_packet4(&prepared, |lane, payload, cur_t_max| {
					actual_visited[lane].push(payload);
					cur_t_max
				});

				for lane in 0..4 {
					match (actual_best[lane], expected_best[lane]) {
						(Some((ap, at)), Some((ep, et))) => {
							assert_eq!(ap, ep, "{label} bundle {b_idx} lane {lane} payload mismatch");
							assert_eq!(
								at.to_bits(),
								et.to_bits(),
								"{label} bundle {b_idx} lane {lane} t mismatch: {at} vs {et}"
							);
						}
						(None, None) => {}
						(a, e) => panic!("{label} bundle {b_idx} lane {lane} hit mismatch: {a:?} vs {e:?}"),
					}
					actual_visited[lane].sort_unstable();
					assert_eq!(
						actual_visited[lane], expected_visited[lane],
						"{label} bundle {b_idx} lane {lane} unpruned visited set mismatch"
					);
				}
			}
		};

		// 1. Non-flat8 QuadAabb4 tree
		assert!(!bvh.has_flat_bvh8());
		verify_tree(&bvh, "quad");

		// 2. Binary fallback (quad cache cleared)
		let mut no_quads = bvh.clone();
		no_quads.quads.clear();
		verify_tree(&no_quads, "binary");

		// 3. FlatBvh8 tree
		bvh.build_flat_bvh8();
		assert!(bvh.has_flat_bvh8());
		verify_tree(&bvh, "flat8");

		// 4. Single-leaf and empty trees
		let mut single: DynamicBvh<u32> = DynamicBvh::new();
		single.insert_leaf_with_margin(0, &leaf_aabbs[0], 0.001);
		verify_tree(&single, "single_quad");
		single.build_flat_bvh8();
		verify_tree(&single, "single_flat8");

		let empty: DynamicBvh<u32> = DynamicBvh::new();
		verify_tree(&empty, "empty");
	}
}
