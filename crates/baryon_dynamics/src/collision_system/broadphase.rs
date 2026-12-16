// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::storage::BodyStorage;
use baryon_collision::DynamicBvh;
#[cfg(feature = "parallel")]
use baryon_core::BodyState;
use baryon_core::{BodyHandle, BodyPairKey, BodyType, CollisionFilter};
use baryon_math::{Aabb, Vec3};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use slotmap::Key;

#[cfg(feature = "parallel")]
const BROADPHASE_EXTRACT_PAR_THRESHOLD: usize = 256;
#[cfg(feature = "parallel")]
const BROADPHASE_QUERY_PAR_THRESHOLD: usize = 128;

const ACTIVE_QUERY_BASE_EPS: f32 = 0.001;
const BLOAT_SHRINK_EXCESS: f32 = 0.25;
const BLOAT_SHRINK_DISP_SQ: f32 = 0.01;

#[derive(Debug, Clone, Copy)]
pub(crate) struct BroadphaseConfig {
	pub velocity_expansion: f32,
	pub sub_dt: f32,
	pub enable_speculative: bool,
	pub max_speculative_distance: f32,
	pub thread_count: usize,
}

#[cfg(feature = "parallel")]
fn has_at_least_awake_non_static(states: &[BodyState], min_awake: usize) -> bool {
	let mut count = 0usize;
	for s in states {
		if s.body_type != BodyType::Static && !s.is_sleeping() {
			count += 1;
			if count >= min_awake {
				return true;
			}
		}
	}
	false
}

#[derive(Debug, Clone, Copy)]
struct SyncBvhBody {
	handle: BodyHandle,
	dense: usize,
	world_aabb: Aabb,
	disp: Vec3,
	needs_bvh_update: bool,
	clear_dirty: bool,
}

/// Synchronizes dirty BVH leaves after out-of-step mutations (CCD / hierarchy / user edits)
/// and wakes neighboring bodies overlapped by their previous leaf bounds.
pub(crate) fn sync_dirty_bodies(
	storage: &mut BodyStorage,
	ordered_handles: &[BodyHandle],
	static_bvh: &mut DynamicBvh<BodyHandle>,
	dynamic_bvh: &mut DynamicBvh<BodyHandle>,
) {
	let mut to_wake: Vec<BodyHandle> = Vec::new();
	for &h in ordered_handles {
		let Some(d) = storage.dense_index(h) else {
			continue;
		};
		let collider = &storage.colliders[d];
		if !collider.aabb_dirty {
			continue;
		}
		let is_static = storage.states[d].body_type == BodyType::Static;
		if let Some(node_idx) = collider.tree_node {
			let old_aabb = if is_static {
				static_bvh.node_aabb(node_idx)
			} else {
				dynamic_bvh.node_aabb(node_idx)
			};
			if let Some(old_aabb) = old_aabb {
				let query = old_aabb.expanded(Vec3::splat(0.05));
				if !dynamic_bvh.is_empty() {
					dynamic_bvh.query_aabb(&query, |other| {
						if other != h {
							to_wake.push(other);
						}
					});
				}
			}
		}
	}

	for wh in to_wake {
		if let Some(d) = storage.dense_index(wh) {
			storage.states[d].wake();
		}
	}

	for &h in ordered_handles {
		let Some(d) = storage.dense_index(h) else {
			continue;
		};
		if !storage.colliders[d].aabb_dirty {
			continue;
		}
		storage.colliders[d].aabb_dirty = false;
		let world_aabb = storage.colliders[d].world_aabb(&storage.poses[d]);
		let is_static = storage.states[d].body_type == BodyType::Static;
		if let Some(node_idx) = storage.colliders[d].tree_node {
			storage.colliders[d].tree_node = Some(if is_static {
				static_bvh.update_leaf_with_margin(node_idx, &world_aabb, DynamicBvh::<BodyHandle>::STATIC_FAT_MARGIN)
			} else {
				dynamic_bvh.update_leaf_refit_with_displacement(node_idx, &world_aabb, Vec3::ZERO)
			});
		} else {
			storage.colliders[d].tree_node = Some(if is_static {
				static_bvh.insert_leaf_with_margin(h, &world_aabb, DynamicBvh::<BodyHandle>::STATIC_FAT_MARGIN)
			} else {
				dynamic_bvh.insert_leaf(h, &world_aabb)
			});
		}
	}
}

/// Refreshes BVH leaf bounds for non-static bodies so spatial queries see up-to-date
/// post-NGS poses without waking sleeping neighbors.
#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
pub(crate) fn sync_bvh_for_queries(
	storage: &mut BodyStorage,
	non_static_handles: &[BodyHandle],
	dynamic_bvh: &mut DynamicBvh<BodyHandle>,
	workspace: &mut BroadphaseWorkspace,
	expansion: f32,
	thread_count: usize,
) {
	if non_static_handles.is_empty() {
		return;
	}

	let check_one = |&h: &BodyHandle| -> Option<SyncBvhBody> {
		let dense = storage.dense_index(h)?;
		let state = &storage.states[dense];
		if state.body_type == BodyType::Static {
			return None;
		}
		let collider = &storage.colliders[dense];
		if state.is_sleeping() && !collider.aabb_dirty && collider.tree_node.is_some() {
			return None;
		}
		let world_aabb = collider.world_aabb(&storage.poses[dense]);
		let contained = collider
			.tree_node
			.and_then(|node_idx| dynamic_bvh.node_aabb(node_idx))
			.is_some_and(|fat| fat.contains(&world_aabb));
		let needs_bvh_update = !contained;
		let clear_dirty = collider.aabb_dirty;
		if !needs_bvh_update && !clear_dirty {
			return None;
		}
		let disp = if state.is_sleeping() {
			Vec3::ZERO
		} else {
			storage.motions_hot[dense].linear_velocity * expansion
		};
		Some(SyncBvhBody {
			handle: h,
			dense,
			world_aabb,
			disp,
			needs_bvh_update,
			clear_dirty,
		})
	};

	workspace.sync_updates.clear();
	#[cfg(feature = "parallel")]
	if thread_count > 1
		&& non_static_handles.len() >= BROADPHASE_EXTRACT_PAR_THRESHOLD
		&& has_at_least_awake_non_static(&storage.states, BROADPHASE_QUERY_PAR_THRESHOLD)
	{
		workspace
			.sync_updates
			.par_extend(non_static_handles.par_iter().filter_map(check_one));
	} else {
		workspace
			.sync_updates
			.extend(non_static_handles.iter().filter_map(check_one));
	}
	#[cfg(not(feature = "parallel"))]
	workspace
		.sync_updates
		.extend(non_static_handles.iter().filter_map(check_one));

	for item in &workspace.sync_updates {
		let collider = &mut storage.colliders[item.dense];
		if item.clear_dirty {
			collider.aabb_dirty = false;
		}
		if item.needs_bvh_update {
			if let Some(node_idx) = collider.tree_node {
				collider.tree_node = Some(dynamic_bvh.update_leaf_refit_with_displacement(
					node_idx,
					&item.world_aabb,
					item.disp,
				));
			} else {
				let expanded = expand_aabb_by_displacement(item.world_aabb, item.disp);
				collider.tree_node = Some(dynamic_bvh.insert_leaf(item.handle, &expanded));
			}
		}
	}
}

/// Lazily refreshes dynamic BVH leaf bounds for `&self` spatial queries without mutating `BodyStorage`.
///
/// Relies on in-place BVH leaf updates preserving every body's `tree_node` index.
pub(crate) fn sync_bvh_for_queries_readonly(
	storage: &BodyStorage,
	non_static_handles: &[BodyHandle],
	handles_dirty: bool,
	dynamic_bvh: &mut DynamicBvh<BodyHandle>,
	expansion: f32,
) {
	let mut temp_handles: Vec<BodyHandle>;
	let handles: &[BodyHandle] = if !handles_dirty {
		non_static_handles
	} else {
		temp_handles = Vec::with_capacity(storage.handles.len());
		for (dense, &h) in storage.handles.iter().enumerate() {
			if storage.states[dense].body_type != BodyType::Static {
				temp_handles.push(h);
			}
		}
		temp_handles.sort_unstable();
		&temp_handles
	};

	for &h in handles {
		let Some(dense) = storage.dense_index(h) else {
			continue;
		};
		let state = &storage.states[dense];
		if state.body_type == BodyType::Static {
			continue;
		}
		let collider = &storage.colliders[dense];
		if state.is_sleeping() && !collider.aabb_dirty && collider.tree_node.is_some() {
			continue;
		}
		let Some(node_idx) = collider.tree_node else {
			continue;
		};
		let world_aabb = collider.world_aabb(&storage.poses[dense]);
		if dynamic_bvh.node_aabb(node_idx).is_some_and(|fat| fat.contains(&world_aabb)) {
			continue;
		}
		let disp = if state.is_sleeping() {
			Vec3::ZERO
		} else {
			storage.motions_hot[dense].linear_velocity * expansion
		};
		dynamic_bvh.update_leaf_refit_with_displacement(node_idx, &world_aabb, disp);
	}
}

#[derive(Debug, Clone, Copy)]
struct BvhDirtyUpdate {
	meta_idx: usize,
	storage_dense: usize,
	handle: BodyHandle,
	clear_dirty: bool,
	needs_bvh_update: bool,
	is_bloated: bool,
	disp: Vec3,
}

#[derive(Debug, Clone, Copy)]
struct StaticBroadphaseMeta {
	handle: BodyHandle,
	filter: CollisionFilter,
	world_aabb: Aabb,
}

#[derive(Debug, Default)]
pub(crate) struct BroadphaseWorkspace {
	slot_to_dense: Vec<u32>,
	static_slot_to_dense: Vec<u32>,
	static_meta: Vec<StaticBroadphaseMeta>,
	pub(crate) static_meta_valid: bool,
	meta: Vec<BroadphaseBodyMeta>,
	dirty_updates: Vec<BvhDirtyUpdate>,
	active_indices: Vec<u32>,
	pair_chunks: Vec<Vec<BodyPairKey>>,
	pairs: Vec<BodyPairKey>,
	sync_updates: Vec<SyncBvhBody>,
	any_speculative: bool,
}

impl BroadphaseWorkspace {
	pub(crate) fn clear(&mut self) {
		self.slot_to_dense.clear();
		self.static_slot_to_dense.clear();
		self.static_meta.clear();
		self.static_meta_valid = false;
		self.meta.clear();
		self.dirty_updates.clear();
		self.active_indices.clear();
		for chunk in &mut self.pair_chunks {
			chunk.clear();
		}
		self.pairs.clear();
		self.sync_updates.clear();
		self.any_speculative = false;
	}

	#[inline]
	pub(crate) fn invalidate_static_meta(&mut self) {
		self.static_meta_valid = false;
	}

	pub(crate) fn ensure_static_meta(&mut self, storage: &BodyStorage) {
		if self.static_meta_valid {
			return;
		}
		self.static_meta.clear();
		self.static_slot_to_dense.clear();
		for (dense, &h) in storage.handles.iter().enumerate() {
			if storage.states[dense].body_type != BodyType::Static {
				continue;
			}
			let col = &storage.colliders[dense];
			let world_aabb = if storage.poses[dense] == baryon_math::Pose::IDENTITY {
				col.local_aabb
			} else {
				col.world_aabb(&storage.poses[dense])
			};
			self.static_meta.push(StaticBroadphaseMeta {
				handle: h,
				filter: col.filter,
				world_aabb,
			});
		}
		if !self.static_meta.is_empty() {
			let max_slot_idx = self
				.static_meta
				.iter()
				.map(|m| (m.handle.data().as_ffi() & 0xFFFF_FFFF) as usize)
				.max()
				.unwrap_or(0);
			if max_slot_idx <= self.static_meta.len().saturating_mul(8).max(4096) {
				self.static_slot_to_dense.resize(max_slot_idx + 1, u32::MAX);
				for (idx, m) in self.static_meta.iter().enumerate() {
					let slot_idx = (m.handle.data().as_ffi() & 0xFFFF_FFFF) as usize;
					self.static_slot_to_dense[slot_idx] = idx as u32;
				}
			}
		}
		self.static_meta_valid = true;
	}

	pub(crate) fn rebuild_slot_map(&mut self, non_static_handles: &[BodyHandle]) {
		self.slot_to_dense.clear();
		self.meta.clear();
		if non_static_handles.is_empty() {
			return;
		}
		let max_slot_idx = non_static_handles
			.iter()
			.map(|h| (h.data().as_ffi() & 0xFFFF_FFFF) as usize)
			.max()
			.unwrap_or(0);
		if max_slot_idx <= non_static_handles.len().saturating_mul(8).max(4096) {
			self.slot_to_dense.resize(max_slot_idx + 1, u32::MAX);
			for (dense_idx, &h) in non_static_handles.iter().enumerate() {
				let slot_idx = (h.data().as_ffi() & 0xFFFF_FFFF) as usize;
				self.slot_to_dense[slot_idx] = dense_idx as u32;
			}
		}
	}

	pub(crate) fn insert_slot_map_entry(
		&mut self,
		handle: BodyHandle,
		pos: usize,
		non_static_handles: &[BodyHandle],
	) {
		let slot_idx = (handle.data().as_ffi() & 0xFFFF_FFFF) as usize;
		if slot_idx <= non_static_handles.len().saturating_mul(8).max(4096) {
			if self.slot_to_dense.is_empty() && non_static_handles.len() > 1 {
				self.rebuild_slot_map(non_static_handles);
				return;
			}
			if slot_idx >= self.slot_to_dense.len() {
				self.slot_to_dense.resize(slot_idx + 1, u32::MAX);
			}
			self.slot_to_dense[slot_idx] = pos as u32;
			for (shifted, &h) in non_static_handles.iter().enumerate().skip(pos + 1) {
				let s_idx = (h.data().as_ffi() & 0xFFFF_FFFF) as usize;
				if s_idx < self.slot_to_dense.len() {
					self.slot_to_dense[s_idx] = shifted as u32;
				}
			}
			if pos < self.meta.len() {
				self.meta.insert(pos, BroadphaseBodyMeta::default());
			}
		} else {
			self.slot_to_dense.clear();
			self.meta.clear();
		}
	}

	pub(crate) fn remove_slot_map_entry(
		&mut self,
		handle: BodyHandle,
		pos: usize,
		non_static_handles: &[BodyHandle],
	) {
		if !self.slot_to_dense.is_empty() {
			let slot_idx = (handle.data().as_ffi() & 0xFFFF_FFFF) as usize;
			if slot_idx < self.slot_to_dense.len() {
				self.slot_to_dense[slot_idx] = u32::MAX;
			}
			for (shifted, &h) in non_static_handles.iter().enumerate().skip(pos) {
				let s_idx = (h.data().as_ffi() & 0xFFFF_FFFF) as usize;
				if s_idx < self.slot_to_dense.len() {
					self.slot_to_dense[s_idx] = shifted as u32;
				}
			}
		}
		if pos < self.meta.len() {
			self.meta.remove(pos);
		}
	}

	#[inline]
	pub(crate) fn pairs(&self) -> &[BodyPairKey] {
		&self.pairs
	}

	#[inline]
	pub(crate) fn pairs_mut(&mut self) -> &mut Vec<BodyPairKey> {
		&mut self.pairs
	}
}

#[derive(Debug, Clone, Copy, Default)]
struct BroadphaseBodyMeta {
	handle: BodyHandle,
	storage_dense: usize,
	is_active_moving: bool,
	is_valid: bool,
	has_node: bool,
	filter: CollisionFilter,
	query_aabb: Aabb,
}

#[inline]
fn resolve_dense_idx(
	other: BodyHandle,
	meta: &[BroadphaseBodyMeta],
	slot_to_dense: &[u32],
	non_static_handles: &[BodyHandle],
) -> Option<usize> {
	if !slot_to_dense.is_empty() {
		let slot_idx = (other.data().as_ffi() & 0xFFFF_FFFF) as usize;
		let &dense = slot_to_dense.get(slot_idx)?;
		if dense == u32::MAX {
			return None;
		}
		let d = dense as usize;
		if meta.get(d).is_some_and(|m| m.handle == other) {
			Some(d)
		} else {
			None
		}
	} else {
		non_static_handles.binary_search(&other).ok()
	}
}

#[inline]
fn compute_active_query_aabb_and_disp(
	world_aabb: Aabb,
	vel: Vec3,
	any_speculative: bool,
	config: BroadphaseConfig,
) -> (Aabb, Vec3) {
	let spec_margin = if any_speculative {
		let speed_sq = vel.length_squared();
		if speed_sq > 1e-4 {
			(speed_sq.sqrt() * config.sub_dt + ACTIVE_QUERY_BASE_EPS)
				.min(config.max_speculative_distance + ACTIVE_QUERY_BASE_EPS)
		} else {
			ACTIVE_QUERY_BASE_EPS
		}
	} else {
		ACTIVE_QUERY_BASE_EPS
	};
	let query_aabb = world_aabb.expanded(Vec3::splat(spec_margin));
	let disp = vel * config.velocity_expansion;
	(query_aabb, disp)
}

#[inline]
fn expand_aabb_by_displacement(world_aabb: Aabb, disp: Vec3) -> Aabb {
	let mut expanded = world_aabb;
	if disp.x > 0.0 {
		expanded.max.x += disp.x;
	} else {
		expanded.min.x += disp.x;
	}
	if disp.y > 0.0 {
		expanded.max.y += disp.y;
	} else {
		expanded.min.y += disp.y;
	}
	if disp.z > 0.0 {
		expanded.max.z += disp.z;
	} else {
		expanded.min.z += disp.z;
	}
	expanded
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn query_broadphase_one(
	dense_a: usize,
	meta: &[BroadphaseBodyMeta],
	slot_to_dense: &[u32],
	static_meta: &[StaticBroadphaseMeta],
	static_slot_to_dense: &[u32],
	non_static_handles: &[BodyHandle],
	storage: &BodyStorage,
	static_bvh: &DynamicBvh<BodyHandle>,
	dynamic_bvh: &DynamicBvh<BodyHandle>,
	out: &mut Vec<BodyPairKey>,
) {
	let ma = &meta[dense_a];
	dynamic_bvh.query_aabb_4wide(&ma.query_aabb, |other| {
		if other == ma.handle {
			return;
		}
		let Some(dense_b) = resolve_dense_idx(other, meta, slot_to_dense, non_static_handles) else {
			return;
		};
		let mb = &meta[dense_b];
		if !mb.is_valid {
			return;
		}
		if mb.is_active_moving && ma.handle > mb.handle {
			return;
		}
		if !ma.filter.collides_with(mb.filter) {
			return;
		}
		if !ma.query_aabb.intersects(&mb.query_aabb) {
			return;
		}
		out.push(BodyPairKey::new(ma.handle, mb.handle));
	});
	if !static_bvh.is_empty() {
		static_bvh.query_aabb_4wide(&ma.query_aabb, |other| {
			if !static_slot_to_dense.is_empty() {
				let slot_idx = (other.data().as_ffi() & 0xFFFF_FFFF) as usize;
				let Some(&idx) = static_slot_to_dense.get(slot_idx) else {
					return;
				};
				if idx == u32::MAX {
					return;
				}
				let sm = &static_meta[idx as usize];
				if sm.handle != other {
					return;
				}
				if !ma.filter.collides_with(sm.filter) || !ma.query_aabb.intersects(&sm.world_aabb) {
					return;
				}
				out.push(BodyPairKey::new(ma.handle, other));
			} else {
				let Some(sd_b) = storage.dense_index(other) else {
					return;
				};
				if storage.states[sd_b].body_type != BodyType::Static {
					return;
				}
				let col_b = &storage.colliders[sd_b];
				if !ma.filter.collides_with(col_b.filter) {
					return;
				}
				let b_aabb = if storage.poses[sd_b] == baryon_math::Pose::IDENTITY {
					col_b.local_aabb
				} else {
					col_b.world_aabb(&storage.poses[sd_b])
				};
				if !ma.query_aabb.intersects(&b_aabb) {
					return;
				}
				out.push(BodyPairKey::new(ma.handle, other));
			}
		});
	}
}

#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
pub(crate) fn prepare_broadphase_dynamic(
	storage: &mut BodyStorage,
	non_static_handles: &[BodyHandle],
	dynamic_bvh: &mut DynamicBvh<BodyHandle>,
	workspace: &mut BroadphaseWorkspace,
	config: BroadphaseConfig,
) {
	workspace.pairs.clear();
	workspace.dirty_updates.clear();
	workspace.active_indices.clear();
	workspace.ensure_static_meta(storage);
	workspace.any_speculative =
		config.enable_speculative || storage.states.iter().any(|s| s.uses_speculative_contacts());
	if non_static_handles.is_empty() {
		workspace.meta.clear();
		return;
	}

	let any_speculative = workspace.any_speculative;
	if workspace.meta.len() != non_static_handles.len() {
		workspace.meta.resize(non_static_handles.len(), BroadphaseBodyMeta::default());
	}

	let update_one = |i: usize, h: BodyHandle, meta_slot: &mut BroadphaseBodyMeta| -> Option<BvhDirtyUpdate> {
		let Some(sd) = storage.dense_index(h) else {
			meta_slot.is_valid = false;
			return None;
		};
		let state = &storage.states[sd];
		if state.body_type == BodyType::Static {
			meta_slot.is_valid = false;
			return None;
		}
		let collider = &storage.colliders[sd];
		let is_active_moving = !state.is_sleeping();
		let clear_dirty = collider.aabb_dirty;
		if !is_active_moving {
			if !clear_dirty && collider.tree_node.is_some() {
				if meta_slot.is_valid && meta_slot.handle == h {
					meta_slot.storage_dense = sd;
					meta_slot.is_active_moving = false;
					meta_slot.has_node = true;
					meta_slot.filter = collider.filter;
				} else {
					let world_aabb = collider.world_aabb(&storage.poses[sd]);
					*meta_slot = BroadphaseBodyMeta {
						handle: h,
						storage_dense: sd,
						is_active_moving: false,
						is_valid: true,
						has_node: true,
						filter: collider.filter,
						query_aabb: world_aabb,
					};
				}
				return None;
			}
			let world_aabb = collider.world_aabb(&storage.poses[sd]);
			let fat = collider.tree_node.and_then(|n| dynamic_bvh.node_aabb(n));
			let needs_bvh_update = fat.is_none_or(|f| !f.contains(&world_aabb));
			*meta_slot = BroadphaseBodyMeta {
				handle: h,
				storage_dense: sd,
				is_active_moving: false,
				is_valid: true,
				has_node: fat.is_some(),
				filter: collider.filter,
				query_aabb: world_aabb,
			};
			return (needs_bvh_update || clear_dirty).then_some(BvhDirtyUpdate {
				meta_idx: i,
				storage_dense: sd,
				handle: h,
				clear_dirty,
				needs_bvh_update,
				is_bloated: false,
				disp: Vec3::ZERO,
			});
		}

		let world_aabb = collider.world_aabb(&storage.poses[sd]);
		let vel = storage.motions_hot[sd].linear_velocity;
		let (query_aabb, disp) = compute_active_query_aabb_and_disp(world_aabb, vel, any_speculative, config);
		let mut needs_bvh_update = true;
		let mut is_bloated = false;
		if let Some(node_idx) = collider.tree_node
			&& let Some(fat) = dynamic_bvh.node_aabb(node_idx)
			&& fat.contains(&query_aabb)
		{
			let bloated = disp.length_squared() < BLOAT_SHRINK_DISP_SQ && {
				let excess = fat.size() - query_aabb.size();
				excess.x > BLOAT_SHRINK_EXCESS
					|| excess.y > BLOAT_SHRINK_EXCESS
					|| excess.z > BLOAT_SHRINK_EXCESS
			};
			if bloated {
				is_bloated = true;
			} else {
				needs_bvh_update = false;
			}
		}

		*meta_slot = BroadphaseBodyMeta {
			handle: h,
			storage_dense: sd,
			is_active_moving: true,
			is_valid: true,
			has_node: collider.tree_node.is_some(),
			filter: collider.filter,
			query_aabb,
		};
		(needs_bvh_update || clear_dirty).then_some(BvhDirtyUpdate {
			meta_idx: i,
			storage_dense: sd,
			handle: h,
			clear_dirty,
			needs_bvh_update,
			is_bloated,
			disp,
		})
	};

	#[cfg(feature = "parallel")]
	let use_par_extract = config.thread_count > 1
		&& non_static_handles.len() >= BROADPHASE_EXTRACT_PAR_THRESHOLD
		&& has_at_least_awake_non_static(&storage.states, BROADPHASE_QUERY_PAR_THRESHOLD);
	#[cfg(not(feature = "parallel"))]
	let use_par_extract = false;

	#[cfg(feature = "parallel")]
	if use_par_extract {
		let dirty_updates = &mut workspace.dirty_updates;
		let meta = &mut workspace.meta;
		dirty_updates.par_extend(
			non_static_handles
				.par_iter()
				.zip(meta.par_iter_mut())
				.enumerate()
				.filter_map(|(i, (&h, slot))| update_one(i, h, slot)),
		);
	}

	if !use_par_extract {
		for (i, (&h, slot)) in non_static_handles.iter().zip(workspace.meta.iter_mut()).enumerate() {
			if let Some(u) = update_one(i, h, slot) {
				workspace.dirty_updates.push(u);
			}
		}
	}

	if !workspace.dirty_updates.is_empty() {
		let use_batch = workspace.dirty_updates.len() >= 64;
		if use_batch {
			dynamic_bvh.begin_batch_update();
		}
		for u in &workspace.dirty_updates {
			let collider = &mut storage.colliders[u.storage_dense];
			if u.clear_dirty {
				collider.aabb_dirty = false;
			}
			if u.needs_bvh_update {
				let meta_entry = &mut workspace.meta[u.meta_idx];
				let new_node = if let Some(node_idx) = collider.tree_node {
					if u.is_bloated {
						dynamic_bvh.reinsert_leaf_with_displacement(node_idx, &meta_entry.query_aabb, u.disp)
					} else if meta_entry.is_active_moving {
						dynamic_bvh.reinsert_or_refit_leaf_with_displacement(node_idx, &meta_entry.query_aabb, u.disp)
					} else {
						dynamic_bvh.reinsert_or_refit_leaf_with_displacement(
							node_idx,
							&meta_entry.query_aabb,
							Vec3::ZERO,
						)
					}
				} else {
					let expanded = expand_aabb_by_displacement(meta_entry.query_aabb, u.disp);
					dynamic_bvh.insert_leaf(u.handle, &expanded)
				};
				collider.tree_node = Some(new_node);
				meta_entry.has_node = true;
			}
		}
		if use_batch {
			dynamic_bvh.end_batch_update();
		}
	}

	for (i, m) in workspace.meta.iter().enumerate() {
		if m.is_valid && m.is_active_moving && m.has_node {
			workspace.active_indices.push(i as u32);
		}
	}
}

pub(crate) fn refresh_broadphase_ccd_bodies(
	storage: &mut BodyStorage,
	non_static_handles: &[BodyHandle],
	ccd_candidates: &[(BodyHandle, usize)],
	dynamic_bvh: &mut DynamicBvh<BodyHandle>,
	workspace: &mut BroadphaseWorkspace,
	config: BroadphaseConfig,
) {
	if ccd_candidates.is_empty() {
		return;
	}
	let dirty_count = ccd_candidates
		.iter()
		.filter(|&&(_, sd)| storage.colliders[sd].aabb_dirty)
		.count();
	if dirty_count == 0 {
		return;
	}
	let use_batch = dirty_count >= 16;
	if use_batch {
		dynamic_bvh.begin_batch_update();
	}
	let any_speculative = workspace.any_speculative;
	for &(h, sd) in ccd_candidates {
		if !storage.colliders[sd].aabb_dirty {
			continue;
		}
		storage.colliders[sd].aabb_dirty = false;
		let Some(meta_idx) = resolve_dense_idx(h, &workspace.meta, &workspace.slot_to_dense, non_static_handles)
		else {
			continue;
		};
		let world_aabb = storage.colliders[sd].world_aabb(&storage.poses[sd]);
		let vel = storage.motions_hot[sd].linear_velocity;
		let (query_aabb, disp) = compute_active_query_aabb_and_disp(world_aabb, vel, any_speculative, config);
		let collider = &mut storage.colliders[sd];
		if let Some(node_idx) = collider.tree_node {
			let mut needs_update = true;
			let mut is_bloated = false;
			if let Some(fat) = dynamic_bvh.node_aabb(node_idx)
				&& fat.contains(&query_aabb)
			{
				let bloated = disp.length_squared() < BLOAT_SHRINK_DISP_SQ && {
					let excess = fat.size() - query_aabb.size();
					excess.x > BLOAT_SHRINK_EXCESS
						|| excess.y > BLOAT_SHRINK_EXCESS
						|| excess.z > BLOAT_SHRINK_EXCESS
				};
				if bloated {
					is_bloated = true;
				} else {
					needs_update = false;
				}
			}
			if needs_update {
				let new_node = if is_bloated {
					dynamic_bvh.reinsert_leaf_with_displacement(node_idx, &query_aabb, disp)
				} else {
					dynamic_bvh.reinsert_or_refit_leaf_with_displacement(node_idx, &query_aabb, disp)
				};
				collider.tree_node = Some(new_node);
			}
		} else {
			let expanded = expand_aabb_by_displacement(query_aabb, disp);
			collider.tree_node = Some(dynamic_bvh.insert_leaf(h, &expanded));
		}
		workspace.meta[meta_idx].query_aabb = query_aabb;
		workspace.meta[meta_idx].has_node = true;
	}
	if use_batch {
		dynamic_bvh.end_batch_update();
	}
}

#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
pub(crate) fn collect_broadphase_pairs(
	storage: &BodyStorage,
	non_static_handles: &[BodyHandle],
	static_bvh: &DynamicBvh<BodyHandle>,
	dynamic_bvh: &DynamicBvh<BodyHandle>,
	workspace: &mut BroadphaseWorkspace,
	thread_count: usize,
) {
	workspace.pairs.clear();
	if workspace.active_indices.is_empty() {
		return;
	}
	workspace.ensure_static_meta(storage);

	#[cfg(feature = "parallel")]
	if thread_count > 1 && workspace.active_indices.len() >= BROADPHASE_QUERY_PAR_THRESHOLD {
		let chunk_size = workspace
			.active_indices
			.len()
			.div_ceil(thread_count.max(1) * 4)
			.clamp(16, 256);
		let num_chunks = workspace.active_indices.len().div_ceil(chunk_size);
		if workspace.pair_chunks.len() < num_chunks {
			workspace.pair_chunks.resize_with(num_chunks, Vec::new);
		}
		let meta = &workspace.meta;
		let slot_to_dense = &workspace.slot_to_dense;
		let static_meta = &workspace.static_meta;
		let static_slot_to_dense = &workspace.static_slot_to_dense;
		let active_indices = &workspace.active_indices;
		active_indices
			.par_chunks(chunk_size)
			.zip(workspace.pair_chunks[..num_chunks].par_iter_mut())
			.for_each(|(chunk, local)| {
				local.clear();
				local.reserve(chunk.len() * 4);
				for &da in chunk {
					query_broadphase_one(
						da as usize,
						meta,
						slot_to_dense,
						static_meta,
						static_slot_to_dense,
						non_static_handles,
						storage,
						static_bvh,
						dynamic_bvh,
						local,
					);
				}
			});
		let total_len: usize = workspace.pair_chunks[..num_chunks].iter().map(Vec::len).sum();
		workspace.pairs.reserve(total_len);
		for chunk in &workspace.pair_chunks[..num_chunks] {
			workspace.pairs.extend_from_slice(chunk);
		}
		if workspace.pairs.len() > 1 {
			if workspace.pairs.len() >= 2048 {
				workspace.pairs.par_sort_unstable();
			} else {
				workspace.pairs.sort_unstable();
			}
		}
		return;
	}

	let meta = &workspace.meta;
	let slot_to_dense = &workspace.slot_to_dense;
	let static_meta = &workspace.static_meta;
	let static_slot_to_dense = &workspace.static_slot_to_dense;
	let active_indices = &workspace.active_indices;
	workspace.pairs.reserve(active_indices.len() * 4);
	for &da in active_indices {
		query_broadphase_one(
			da as usize,
			meta,
			slot_to_dense,
			static_meta,
			static_slot_to_dense,
			non_static_handles,
			storage,
			static_bvh,
			dynamic_bvh,
			&mut workspace.pairs,
		);
	}
	if workspace.pairs.len() > 1 {
		workspace.pairs.sort_unstable();
	}
}

pub(crate) fn update_broadphase(
	storage: &mut BodyStorage,
	non_static_handles: &[BodyHandle],
	static_bvh: &DynamicBvh<BodyHandle>,
	dynamic_bvh: &mut DynamicBvh<BodyHandle>,
	workspace: &mut BroadphaseWorkspace,
	config: BroadphaseConfig,
) {
	prepare_broadphase_dynamic(storage, non_static_handles, dynamic_bvh, workspace, config);
	collect_broadphase_pairs(
		storage,
		non_static_handles,
		static_bvh,
		dynamic_bvh,
		workspace,
		config.thread_count,
	);
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::{BodyDesc, PhysicsWorld};
	use baryon_collision::Shape;
	use baryon_math::Pose;
	use std::collections::BTreeSet;

	/// Deterministic LCG so the scene is reproducible without extra dependencies.
	struct Lcg(u64);
	impl Lcg {
		fn next_f32(&mut self) -> f32 {
			self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
			((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
		}
		fn range(&mut self, lo: f32, hi: f32) -> f32 {
			lo + (hi - lo) * self.next_f32()
		}
	}

	/// Mixed scene: statics, dynamics, filtered-out layers, several shape kinds.
	fn build_world() -> PhysicsWorld {
		let mut w = PhysicsWorld::new();
		w.set_acceleration_field(Vec3::ZERO);
		let mut rng = Lcg(0x5EED);
		for i in 0..220 {
			let pos = Vec3::new(rng.range(-6.0, 6.0), rng.range(-6.0, 6.0), rng.range(-6.0, 6.0));
			let shape = match i % 4 {
				0 => Shape::Sphere {
					radius: rng.range(0.2, 0.8),
				},
				1 => Shape::Box {
					half_extents: Vec3::new(rng.range(0.1, 0.9), rng.range(0.1, 0.9), rng.range(0.1, 0.9)),
				},
				2 => Shape::Capsule {
					radius: rng.range(0.1, 0.4),
					height: rng.range(0.2, 1.2),
				},
				_ => Shape::Cylinder {
					radius: rng.range(0.2, 0.6),
					half_height: rng.range(0.2, 0.6),
				},
			};
			let body_type = if i % 5 == 0 { BodyType::Static } else { BodyType::Dynamic };
			// Every 7th body lives on layer 2 and only collides with layer 2.
			let filter = if i % 7 == 0 {
				CollisionFilter { layer: 0x2, mask: 0x2 }
			} else {
				CollisionFilter::default()
			};
			w.create_body(BodyDesc {
				pose: Pose::from_position(pos),
				shape,
				body_type,
				mass: 1.0,
				filter,
				linear_velocity: Vec3::new(rng.range(-2.0, 2.0), rng.range(-2.0, 2.0), rng.range(-2.0, 2.0)),
				..Default::default()
			})
			.unwrap();
		}
		// One step populates handle caches and BVH leaves.
		w.step(1.0 / 60.0);
		w
	}

	fn run_broadphase(w: &mut PhysicsWorld, threads: usize) -> Vec<BodyPairKey> {
		let mut ws = BroadphaseWorkspace::default();
		ws.rebuild_slot_map(&w.non_static_handles);
		let settings = *w.settings();
		let config = BroadphaseConfig {
			velocity_expansion: settings.broad_phase_velocity_expansion.max(1.0 / 60.0),
			sub_dt: 1.0 / 60.0,
			enable_speculative: settings.speculative_contacts_enabled(),
			max_speculative_distance: settings.max_speculative_distance,
			thread_count: threads,
		};
		let dynamic_bvh = w.dynamic_bvh.get_mut().unwrap();
		update_broadphase(
			&mut w.storage,
			&w.non_static_handles,
			&w.static_bvh,
			dynamic_bvh,
			&mut ws,
			config,
		);
		ws.pairs().to_vec()
	}

	#[test]
	fn broadphase_finds_every_overlapping_pair_and_matches_across_threads() {
		let mut w = build_world();
		let serial = run_broadphase(&mut w, 1);
		let parallel = run_broadphase(&mut w, 4);
		assert_eq!(serial, parallel, "serial and parallel broadphase must produce identical pair lists");

		// Output invariants: sorted, unique, no self pairs, no static-static pairs.
		assert!(serial.windows(2).all(|p| p[0] < p[1]), "pairs must be sorted and deduplicated");
		let reported: BTreeSet<BodyPairKey> = serial.iter().copied().collect();
		for p in &serial {
			assert_ne!(p.0, p.1, "self pair reported");
			let a = w.storage.view(p.0).unwrap();
			let b = w.storage.view(p.1).unwrap();
			assert!(
				a.state.body_type != BodyType::Static || b.state.body_type != BodyType::Static,
				"static-static pair reported"
			);
			assert!(a.collider.filter.collides_with(b.collider.filter), "filtered pair reported");
		}

		// Completeness: every pair whose tight AABBs overlap must be reported (fat AABBs may add more).
		let views: Vec<_> = w.ordered_handles.iter().map(|&h| (h, w.storage.view(h).unwrap())).collect();
		let mut expected = 0usize;
		for i in 0..views.len() {
			for j in (i + 1)..views.len() {
				let (ha, a) = views[i];
				let (hb, b) = views[j];
				if a.state.body_type == BodyType::Static && b.state.body_type == BodyType::Static {
					continue;
				}
				if !a.collider.filter.collides_with(b.collider.filter) {
					continue;
				}
				if a.collider.world_aabb(a.pose).intersects(&b.collider.world_aabb(b.pose)) {
					expected += 1;
					assert!(
						reported.contains(&BodyPairKey::new(ha, hb)),
						"broadphase missed overlapping pair {ha:?}-{hb:?}"
					);
				}
			}
		}
		assert!(expected > 20, "scene should contain plenty of overlaps, got {expected}");
	}

	#[test]
	fn broadphase_empty_world_and_isolated_body_yield_no_pairs() {
		let mut empty = PhysicsWorld::new();
		empty.step(1.0 / 60.0);
		assert!(run_broadphase(&mut empty, 1).is_empty());

		// A lone dynamic body far from everything yields no pairs.
		let mut w = PhysicsWorld::new();
		w.set_acceleration_field(Vec3::ZERO);
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(100.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
		w.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::Box {
				half_extents: Vec3::splat(1.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		w.step(1.0 / 60.0);
		assert!(run_broadphase(&mut w, 1).is_empty());
	}

	#[test]
	fn stacked_boxes_tight_broadphase_ratio_and_determinism() {
		let mut w = PhysicsWorld::new();
		w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(10.0, 0.5, 10.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

		// Build a 4x4 grid of 4-high stacks with 5cm horizontal gaps (smaller than the old 0.1m fat margin).
		for y in 0..4 {
			for x in 0..4 {
				for z in 0..4 {
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(
							(x as f32) * 1.05 - 1.575,
							0.5 + (y as f32) * 1.0,
							(z as f32) * 1.05 - 1.575,
						)),
						shape: Shape::Box {
							half_extents: Vec3::splat(0.5),
						},
						mass: 1.0,
						..Default::default()
					})
					.unwrap();
				}
			}
		}

		for _ in 0..20 {
			w.step(1.0 / 60.0);
		}
		let serial = run_broadphase(&mut w, 1);
		let parallel = run_broadphase(&mut w, 4);
		assert_eq!(serial, parallel);

		// Verify completeness against tight world AABBs and ensure ratio is far below 10x.
		let mut tight_overlaps = 0usize;
		let views: Vec<_> = w.ordered_handles.iter().map(|&h| (h, w.storage.view(h).unwrap())).collect();
		let reported: BTreeSet<BodyPairKey> = serial.iter().copied().collect();
		for i in 0..views.len() {
			for j in (i + 1)..views.len() {
				let (ha, a) = views[i];
				let (hb, b) = views[j];
				if a.state.body_type == BodyType::Static && b.state.body_type == BodyType::Static {
					continue;
				}
				if a.collider.world_aabb(a.pose).intersects(&b.collider.world_aabb(b.pose)) {
					tight_overlaps += 1;
					assert!(reported.contains(&BodyPairKey::new(ha, hb)));
				}
			}
		}
		assert!(tight_overlaps > 0);
		// With tight query_aabb (1mm padding), a 4x4x4 touching grid should stay well under 2x manifolds.
		assert!(
			serial.len() <= tight_overlaps * 2 + 16,
			"expected tight pair count, got {} for {} tight overlaps",
			serial.len(),
			tight_overlaps
		);
	}

	#[test]
	fn speculative_contact_pairs_preserved_for_approaching_bodies() {
		let mut w = PhysicsWorld::new();
		w.set_acceleration_field(Vec3::ZERO);
		let mut settings = *w.settings();
		settings.set_speculative_contacts(true);
		settings.max_speculative_distance = 2.0;
		w.set_settings(settings);

		// Two separated boxes approaching faster than their gap in one step:
		// gap = 0.20m (x in [-0.5, 0.5] and [0.7, 1.7]), v = -24 m/s -> 0.40m in 1/60s.
		let a = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::ZERO),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(1.2, 0.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 1.0,
				linear_velocity: Vec3::new(-24.0, 0.0, 0.0),
				..Default::default()
			})
			.unwrap();

		w.refresh_handle_caches();
		let pairs = run_broadphase(&mut w, 1);
		assert!(
			pairs.contains(&BodyPairKey::new(a, b)),
			"broadphase must emit approaching speculative pair"
		);
	}

	#[test]
	fn lazy_bvh_query_sync_and_determinism() {
		use std::sync::atomic::Ordering;

		let build = || {
			let mut w = PhysicsWorld::new();
			w.set_acceleration_field(Vec3::ZERO);
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, -1.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(10.0, 0.5, 10.0),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
			let moving = w
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, 1.0, 0.0)),
					shape: Shape::Sphere { radius: 0.5 },
					mass: 1.0,
					linear_velocity: Vec3::new(6.0, 0.0, 0.0),
					..Default::default()
				})
				.unwrap();
			(w, moving)
		};

		let (mut w_queries, m_q) = build();
		let (mut w_clean, m_c) = build();

		for step_idx in 0..10 {
			w_queries.step(1.0 / 60.0);
			w_clean.step(1.0 / 60.0);
			assert!(w_queries.bvh_query_dirty.load(Ordering::Acquire));

			let pos = w_queries.body(m_q).unwrap().pose.position;
			// Cast ray at the moved sphere; must sync lazily and hit at its post-step pose.
			let hit = w_queries
				.raycast(pos + Vec3::new(0.0, 3.0, 0.0), Vec3::NEG_Y, 5.0, u32::MAX)
				.expect("raycast must hit moved sphere after lazy BVH sync");
			assert_eq!(hit.body, Some(m_q));
			assert!(!w_queries.bvh_query_dirty.load(Ordering::Acquire));

			if step_idx % 2 == 0 {
				let hits = w_queries.overlap_sphere(pos, 0.6, u32::MAX);
				assert!(hits.contains(&m_q));
				let sweep = w_queries
					.sweep_sphere(pos + Vec3::new(0.0, 3.0, 0.0), 0.2, Vec3::NEG_Y, 5.0, u32::MAX)
					.expect("sweep must hit");
				assert_eq!(sweep.body, Some(m_q));
				let cp = w_queries
					.closest_point(pos + Vec3::new(0.0, 2.0, 0.0), 5.0, Default::default())
					.expect("closest_point must hit");
				assert_eq!(cp.body, Some(m_q));
				let dep = w_queries.depenetrate_shape(&Shape::Sphere { radius: 0.3 }, &Pose::from_position(pos), Default::default(), 4);
				assert!(!dep.hits.is_empty());
			}
		}

		// Spatial queries must not disturb simulation determinism.
		assert_eq!(
			w_queries.body(m_q).unwrap().pose,
			w_clean.body(m_c).unwrap().pose
		);
		assert_eq!(
			w_queries.body(m_q).unwrap().motion.linear_velocity,
			w_clean.body(m_c).unwrap().motion.linear_velocity
		);
	}

	#[test]
	fn set_body_type_migrates_between_static_and_dynamic_bvh() {
		let mut w = PhysicsWorld::new();
		w.set_acceleration_field(Vec3::ZERO);
		let ground = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, -1.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(5.0, 0.5, 5.0),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		let body = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.0, 0.0)),
				shape: Shape::Sphere { radius: 0.75 },
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();

		// Raycast static vs dynamic filter before migration.
		assert!(w
			.raycast_filtered(
				Vec3::new(0.0, 3.0, 0.0),
				Vec3::NEG_Y,
				5.0,
				crate::QueryFilter::default().with_static(false),
			)
			.is_none());
		assert_eq!(
			w.raycast(Vec3::new(0.0, 3.0, 0.0), Vec3::NEG_Y, 5.0, u32::MAX)
				.unwrap()
				.body,
			Some(body)
		);

		// Convert Static -> Dynamic and check raycast & broadphase.
		w.body_mut(body).unwrap().set_body_type(BodyType::Dynamic);
		assert_eq!(
			w.raycast_filtered(
				Vec3::new(0.0, 3.0, 0.0),
				Vec3::NEG_Y,
				5.0,
				crate::QueryFilter::default().with_static(false),
			)
			.unwrap()
			.body,
			Some(body)
		);
		w.refresh_handle_caches();
		let pairs = run_broadphase(&mut w, 1);
		assert!(pairs.contains(&BodyPairKey::new(ground, body)));

		// Convert back Dynamic -> Static and verify dynamic-only filter excludes it while static sees it.
		w.body_mut(body).unwrap().set_body_type(BodyType::Static);
		assert!(w
			.raycast_filtered(
				Vec3::new(0.0, 3.0, 0.0),
				Vec3::NEG_Y,
				5.0,
				crate::QueryFilter::default().with_static(false),
			)
			.is_none());
		assert_eq!(
			w.raycast(Vec3::new(0.0, 3.0, 0.0), Vec3::NEG_Y, 5.0, u32::MAX)
				.unwrap()
				.body,
			Some(body)
		);
	}
}
