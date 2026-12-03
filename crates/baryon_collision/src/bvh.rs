// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use baryon_math::{Aabb, Ray, Vec3};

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

/// Arena-based AVL-balanced dynamic AABB tree using compact `u32` indices.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DynamicBvh<T: Copy + Eq> {
	nodes: Vec<BvhNode<T>>,
	root: Option<u32>,
	free_list: Option<u32>,
	update_leaf_calls: u64,
}

impl<T: Copy + Eq> Default for DynamicBvh<T> {
	#[inline]
	fn default() -> Self {
		Self::new()
	}
}

impl<T: Copy + Eq> DynamicBvh<T> {
	/// Creates an empty dynamic BVH.
	#[must_use]
	pub fn new() -> Self {
		Self {
			nodes: Vec::with_capacity(256),
			root: None,
			free_list: None,
			update_leaf_calls: 0,
		}
	}

	/// Removes all leaves and resets internal nodes while preserving allocated capacity.
	pub fn clear(&mut self) {
		self.nodes.clear();
		self.root = None;
		self.free_list = None;
	}

	/// Returns the total number of `update_leaf*` calls executed on this tree.
	#[inline]
	#[must_use]
	pub const fn update_leaf_calls(&self) -> u64 {
		self.update_leaf_calls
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
			return node_idx;
		}
		let idx = self.nodes.len() as u32;
		self.nodes.push(BvhNode::new_empty());
		idx
	}

	fn free_node(&mut self, node_index: u32) {
		let node = &mut self.nodes[node_index as usize];
		node.height = -1;
		node.payload = None;
		node.left = NONE;
		node.right = NONE;
		node.parent = self.free_list.unwrap_or(NONE);
		self.free_list = Some(node_index);
	}

	/// Inserts a new leaf carrying `payload` and fattened `aabb`, returning its node index.
	pub fn insert_leaf(&mut self, payload: T, aabb: &Aabb) -> u32 {
		let leaf = self.allocate_node();
		let fat = Vec3::splat(0.1);
		self.nodes[leaf as usize].aabb = aabb.expanded(fat);
		self.nodes[leaf as usize].payload = Some(payload);
		self.nodes[leaf as usize].height = 0;
		self.insert_leaf_into_tree(leaf);
		leaf
	}

	/// Removes `leaf` from the tree and recycles its node slot.
	pub fn remove_leaf(&mut self, leaf: u32) {
		if (leaf as usize) >= self.nodes.len() || self.nodes[leaf as usize].height < 0 {
			return;
		}
		self.remove_leaf_from_tree(leaf);
		self.free_node(leaf);
	}

	/// Updates `node_index` to enclose `new_aabb`, reinserting only when escaping fat bounds.
	///
	/// # Panics
	///
	/// Panics if `node_index` does not refer to a leaf carrying a payload.
	pub fn update_leaf(&mut self, node_index: u32, new_aabb: &Aabb) -> u32 {
		self.update_leaf_calls += 1;
		if self.nodes[node_index as usize].aabb.contains(new_aabb) {
			return node_index;
		}
		let payload = self.nodes[node_index as usize]
			.payload
			.expect("leaf must carry payload");
		self.remove_leaf(node_index);
		self.insert_leaf(payload, new_aabb)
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
		let payload = self.nodes[node_index as usize]
			.payload
			.expect("leaf must carry payload");
		self.remove_leaf(node_index);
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
		self.insert_leaf(payload, &expanded)
	}

	/// Visits all leaves whose fattened AABB intersects `query`.
	pub fn query_aabb(&self, query: &Aabb, mut callback: impl FnMut(T)) {
		let Some(root) = self.root else {
			return;
		};
		let mut stack = [0u32; 128];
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

		let mut stack = [(0u32, 0.0_f32); 32];
		let mut sp = 1usize;
		stack[0] = (root, root_t);
		let mut overflow: Vec<(u32, f32)> = Vec::new();

		macro_rules! push_node {
			($item:expr) => {
				if sp < 32 {
					stack[sp] = $item;
					sp += 1;
				} else {
					overflow.push($item);
				}
			};
		}

		if parallel_mask == 0 {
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

		let mut stack = [(0u32, 0.0_f32); 32];
		let mut sp = 1usize;
		stack[0] = (root, root_d2);
		let mut overflow: Vec<(u32, f32)> = Vec::new();

		macro_rules! push_node {
			($item:expr) => {
				if sp < 32 {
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
	}
}
