// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::storage::BodyStorage;
use baryon_collision::DynamicBvh;
use baryon_core::{BodyHandle, BodyPairKey, BodyType, CollisionFilter};
use baryon_math::{Aabb, Vec3};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use slotmap::Key;

#[derive(Clone, Copy)]
struct SyncBvhBody {
	handle: BodyHandle,
	dense: usize,
	world_aabb: Aabb,
	needs_bvh_update: bool,
	clear_dirty: bool,
}

/// Synchronizes dirty BVH leaves after out-of-step mutations (CCD / hierarchy / user edits)
/// and wakes neighboring bodies overlapped by their previous leaf bounds.
pub(crate) fn sync_dirty_bodies(
	storage: &mut BodyStorage,
	ordered_handles: &[BodyHandle],
	bvh: &mut DynamicBvh<BodyHandle>,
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
		if let Some(node_idx) = collider.tree_node
			&& let Some(old_aabb) = bvh.node_aabb(node_idx)
		{
			let query = old_aabb.expanded(Vec3::splat(0.05));
			bvh.query_aabb(&query, |other| {
				if other != h {
					to_wake.push(other);
				}
			});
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
		if let Some(node_idx) = storage.colliders[d].tree_node {
			storage.colliders[d].tree_node = Some(bvh.update_leaf(node_idx, &world_aabb));
		} else {
			storage.colliders[d].tree_node = Some(bvh.insert_leaf(h, &world_aabb));
		}
	}
}

/// Refreshes BVH leaf bounds for active bodies so `&self` spatial queries see up-to-date
/// post-NGS poses without waking sleeping neighbors.
#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
pub(crate) fn sync_bvh_for_queries(
	storage: &mut BodyStorage,
	non_static_handles: &[BodyHandle],
	bvh: &mut DynamicBvh<BodyHandle>,
	thread_count: usize,
) {
	if non_static_handles.is_empty() {
		return;
	}

	let check_one = |&h: &BodyHandle| -> Option<SyncBvhBody> {
		let dense = storage.dense_index(h)?;
		let state = &storage.states[dense];
		if state.body_type == BodyType::Static || state.is_sleeping() {
			return None;
		}
		let collider = &storage.colliders[dense];
		let world_aabb = collider.world_aabb(&storage.poses[dense]);
		let contained = collider
			.tree_node
			.and_then(|node_idx| bvh.node_aabb(node_idx))
			.is_some_and(|fat| fat.contains(&world_aabb));
		let needs_bvh_update = !contained;
		let clear_dirty = collider.aabb_dirty;
		if !needs_bvh_update && !clear_dirty {
			return None;
		}
		Some(SyncBvhBody {
			handle: h,
			dense,
			world_aabb,
			needs_bvh_update,
			clear_dirty,
		})
	};

	#[cfg(feature = "parallel")]
	let updates: Vec<SyncBvhBody> = if thread_count > 1 && non_static_handles.len() >= 32 {
		non_static_handles.par_iter().filter_map(check_one).collect()
	} else {
		non_static_handles.iter().filter_map(check_one).collect()
	};
	#[cfg(not(feature = "parallel"))]
	let updates: Vec<SyncBvhBody> = non_static_handles.iter().filter_map(check_one).collect();

	for item in updates {
		let collider = &mut storage.colliders[item.dense];
		if item.clear_dirty {
			collider.aabb_dirty = false;
		}
		if item.needs_bvh_update {
			if let Some(node_idx) = collider.tree_node {
				collider.tree_node = Some(bvh.update_leaf(node_idx, &item.world_aabb));
			} else {
				collider.tree_node = Some(bvh.insert_leaf(item.handle, &item.world_aabb));
			}
		}
	}
}

#[derive(Debug, Default)]
pub(crate) struct BroadphaseWorkspace {
	slot_to_dense: Vec<u32>,
	extracted: Vec<ExtractedBroadphaseBody>,
	meta: Vec<BroadphaseBodyMeta>,
	active_indices: Vec<u32>,
	pairs: Vec<BodyPairKey>,
}

impl BroadphaseWorkspace {
	pub(crate) fn clear(&mut self) {
		self.slot_to_dense.clear();
		self.extracted.clear();
		self.meta.clear();
		self.active_indices.clear();
		self.pairs.clear();
	}

	pub(crate) fn rebuild_slot_map(&mut self, ordered_handles: &[BodyHandle]) {
		self.slot_to_dense.clear();
		if ordered_handles.is_empty() {
			return;
		}
		let max_slot_idx = ordered_handles
			.iter()
			.map(|h| (h.data().as_ffi() & 0xFFFF_FFFF) as usize)
			.max()
			.unwrap_or(0);
		if max_slot_idx <= ordered_handles.len().saturating_mul(8).max(4096) {
			self.slot_to_dense.resize(max_slot_idx + 1, u32::MAX);
			for (dense_idx, &h) in ordered_handles.iter().enumerate() {
				let slot_idx = (h.data().as_ffi() & 0xFFFF_FFFF) as usize;
				self.slot_to_dense[slot_idx] = dense_idx as u32;
			}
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

#[derive(Debug, Clone, Copy)]
struct BroadphaseBodyMeta {
	handle: BodyHandle,
	storage_dense: usize,
	is_active_moving: bool,
	is_valid: bool,
	has_node: bool,
	filter: CollisionFilter,
	query_aabb: Aabb,
}

#[derive(Debug, Clone, Copy)]
struct ExtractedBroadphaseBody {
	meta: BroadphaseBodyMeta,
	world_aabb: Aabb,
	disp: Vec3,
	needs_bvh_update: bool,
}

#[inline]
fn resolve_dense_idx(
	other: BodyHandle,
	meta: &[BroadphaseBodyMeta],
	slot_to_dense: &[u32],
	ordered_handles: &[BodyHandle],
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
		ordered_handles.binary_search(&other).ok()
	}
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
fn query_broadphase_one(
	dense_a: usize,
	meta: &[BroadphaseBodyMeta],
	slot_to_dense: &[u32],
	ordered_handles: &[BodyHandle],
	bvh: &DynamicBvh<BodyHandle>,
	out: &mut Vec<BodyPairKey>,
) {
	let ma = &meta[dense_a];
	bvh.query_aabb_4wide(&ma.query_aabb, |other| {
		if other == ma.handle {
			return;
		}
		let Some(dense_b) = resolve_dense_idx(other, meta, slot_to_dense, ordered_handles) else {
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
		out.push(BodyPairKey::new(ma.handle, mb.handle));
	});
}

#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
pub(crate) fn update_broadphase(
	storage: &mut BodyStorage,
	ordered_handles: &[BodyHandle],
	bvh: &mut DynamicBvh<BodyHandle>,
	workspace: &mut BroadphaseWorkspace,
	velocity_expansion: f32,
	thread_count: usize,
) {
	workspace.pairs.clear();
	if ordered_handles.is_empty() {
		return;
	}

	workspace.extracted.clear();
	{
		let extract_one = |&h: &BodyHandle| -> ExtractedBroadphaseBody {
			let invalid = ExtractedBroadphaseBody {
				meta: BroadphaseBodyMeta {
					handle: h,
					storage_dense: usize::MAX,
					is_active_moving: false,
					is_valid: false,
					has_node: false,
					filter: CollisionFilter::default(),
					query_aabb: Aabb::default(),
				},
				world_aabb: Aabb::default(),
				disp: Vec3::ZERO,
				needs_bvh_update: false,
			};
			let Some(sd) = storage.dense_index(h) else {
				return invalid;
			};
			let state = &storage.states[sd];
			let collider = &storage.colliders[sd];
			let is_active_moving = state.body_type != BodyType::Static && !state.is_sleeping();
			if !is_active_moving {
				let fat = collider.tree_node.and_then(|n| bvh.node_aabb(n));
				return ExtractedBroadphaseBody {
					meta: BroadphaseBodyMeta {
						handle: h,
						storage_dense: sd,
						is_active_moving: false,
						is_valid: true,
						has_node: fat.is_some(),
						filter: collider.filter,
						query_aabb: fat.unwrap_or_default(),
					},
					world_aabb: Aabb::default(),
					disp: Vec3::ZERO,
					needs_bvh_update: false,
				};
			}

			let world_aabb = collider.world_aabb(&storage.poses[sd]);
			let disp = storage.motions[sd].linear_velocity * velocity_expansion;
			if let Some(node_idx) = collider.tree_node
				&& let Some(fat) = bvh.node_aabb(node_idx)
				&& fat.contains(&world_aabb)
			{
				return ExtractedBroadphaseBody {
					meta: BroadphaseBodyMeta {
						handle: h,
						storage_dense: sd,
						is_active_moving: true,
						is_valid: true,
						has_node: true,
						filter: collider.filter,
						query_aabb: fat,
					},
					world_aabb,
					disp,
					needs_bvh_update: false,
				};
			}

			ExtractedBroadphaseBody {
				meta: BroadphaseBodyMeta {
					handle: h,
					storage_dense: sd,
					is_active_moving: true,
					is_valid: true,
					has_node: collider.tree_node.is_some(),
					filter: collider.filter,
					query_aabb: Aabb::default(),
				},
				world_aabb,
				disp,
				needs_bvh_update: true,
			}
		};

		#[cfg(feature = "parallel")]
		if thread_count > 1 && ordered_handles.len() >= 32 {
			ordered_handles
				.par_iter()
				.map(extract_one)
				.collect_into_vec(&mut workspace.extracted);
		} else {
			workspace.extracted.reserve(ordered_handles.len());
			for h in ordered_handles {
				workspace.extracted.push(extract_one(h));
			}
		}
		#[cfg(not(feature = "parallel"))]
		{
			workspace.extracted.reserve(ordered_handles.len());
			for h in ordered_handles {
				workspace.extracted.push(extract_one(h));
			}
		}
	}

	let mut any_bvh_update = false;
	workspace.meta.clear();
	workspace.meta.reserve(workspace.extracted.len());
	for ext in &workspace.extracted {
		if ext.needs_bvh_update {
			any_bvh_update = true;
		}
		workspace.meta.push(ext.meta);
	}

	if any_bvh_update {
		for (i, ext) in workspace.extracted.iter().enumerate() {
			if !ext.needs_bvh_update {
				continue;
			}
			let collider = &mut storage.colliders[ext.meta.storage_dense];
			let new_node = if let Some(node_idx) = collider.tree_node {
				bvh.update_leaf_with_displacement(node_idx, &ext.world_aabb, ext.disp)
			} else {
				let expanded = expand_aabb_by_displacement(ext.world_aabb, ext.disp);
				bvh.insert_leaf(ext.meta.handle, &expanded)
			};
			collider.tree_node = Some(new_node);
			workspace.meta[i].has_node = true;
			workspace.meta[i].query_aabb = bvh.node_aabb(new_node).unwrap_or(ext.world_aabb);
		}
	}

	workspace.active_indices.clear();
	for (i, m) in workspace.meta.iter().enumerate() {
		if m.is_valid && m.is_active_moving && m.has_node {
			workspace.active_indices.push(i as u32);
		}
	}
	if workspace.active_indices.is_empty() {
		return;
	}

	let meta = &workspace.meta;
	let slot_to_dense = &workspace.slot_to_dense;
	let active_indices = &workspace.active_indices;

	#[cfg(feature = "parallel")]
	if thread_count > 1 && active_indices.len() >= 32 {
		let chunk_size = active_indices.len().div_ceil(thread_count.max(1) * 4).clamp(16, 256);
		let chunks: Vec<Vec<BodyPairKey>> = active_indices
			.par_chunks(chunk_size)
			.map(|chunk| {
				let mut local = Vec::with_capacity(chunk.len() * 4);
				for &da in chunk {
					query_broadphase_one(da as usize, meta, slot_to_dense, ordered_handles, bvh, &mut local);
				}
				local
			})
			.collect();
		let total_len: usize = chunks.iter().map(Vec::len).sum();
		workspace.pairs.reserve(total_len);
		for chunk in chunks {
			workspace.pairs.extend(chunk);
		}
		workspace.pairs.par_sort_unstable();
		workspace.pairs.dedup();
		return;
	}

	workspace.pairs.reserve(active_indices.len() * 4);
	for &da in active_indices {
		query_broadphase_one(
			da as usize,
			meta,
			slot_to_dense,
			ordered_handles,
			bvh,
			&mut workspace.pairs,
		);
	}
	workspace.pairs.sort_unstable();
	workspace.pairs.dedup();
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
		ws.rebuild_slot_map(&w.ordered_handles);
		update_broadphase(&mut w.storage, &w.ordered_handles, &mut w.bvh, &mut ws, 1.0 / 60.0, threads);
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
}
