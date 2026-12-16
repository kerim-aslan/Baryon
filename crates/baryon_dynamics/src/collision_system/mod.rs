// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

mod broadphase;
mod ccd;
mod manifold_store;
mod pair_narrowphase;
mod speculative;
mod terrain_compound;

pub(crate) use broadphase::{
	BroadphaseConfig, BroadphaseWorkspace, collect_broadphase_pairs, prepare_broadphase_dynamic,
	refresh_broadphase_ccd_bodies, sync_bvh_for_queries, sync_bvh_for_queries_readonly, sync_dirty_bodies,
	update_broadphase,
};
pub(crate) use ccd::{CcdUpdate, apply_ccd_pass_candidates, collect_ccd_candidates};
pub(crate) use manifold_store::ManifoldStore;

use crate::events::CollisionEvent;
use crate::storage::BodyStorage;
use crate::world::{ContactFilter, ContactFilterContext, ContactModify, ContactModifyContext};
use baryon_collision::ContactManifold;
use baryon_core::{BodyHandle, BodyPairKey, BodyType};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(super) trait ManifoldLookup: Sync {
	fn get_manifold(&self, key: &BodyPairKey) -> Option<&ContactManifold>;
}

impl ManifoldLookup for ManifoldStore {
	#[inline]
	fn get_manifold(&self, key: &BodyPairKey) -> Option<&ContactManifold> {
		self.get(key)
	}
}

#[derive(Debug, Clone)]
pub(crate) struct PairContactSlot {
	pub(super) key: BodyPairKey,
	pub(super) manifold: Option<ContactManifold>,
	pub(super) wake_a: Option<BodyHandle>,
	pub(super) wake_b: Option<BodyHandle>,
}

impl PairContactSlot {
	pub(super) fn new(key: BodyPairKey) -> Self {
		Self {
			key,
			manifold: None,
			wake_a: None,
			wake_b: None,
		}
	}

	pub(super) fn mark_wake(&mut self, a: BodyHandle, b: BodyHandle) {
		self.wake_a = Some(a);
		self.wake_b = Some(b);
	}
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
pub(crate) fn step_collision_detection(
	storage: &mut BodyStorage,
	pairs: &[BodyPairKey],
	manifolds: &mut ManifoldStore,
	delta_time: f32,
	enable_speculative: bool,
	max_speculative_distance: f32,
	thread_count: usize,
	contact_filter: Option<&dyn ContactFilter>,
	contact_modify: Option<&dyn ContactModify>,
	slots_buf: &mut Vec<PairContactSlot>,
	slot_chunks_buf: &mut Vec<Vec<PairContactSlot>>,
	exits_buf: &mut Vec<(BodyPairKey, BodyHandle, BodyHandle, bool)>,
	non_static_handles: &[BodyHandle],
	non_static_dense: &[usize],
	out_events: &mut Vec<CollisionEvent>,
) {
	slots_buf.clear();
	exits_buf.clear();
	slots_buf.reserve(pairs.len());
	{
		let storage_ref: &BodyStorage = storage;
		let old_manifolds: &ManifoldStore = manifolds;

		let run_pair = |pair: BodyPairKey| -> PairContactSlot {
			let (Some(body_a), Some(body_b)) = (storage_ref.view(pair.0), storage_ref.view(pair.1)) else {
				return PairContactSlot::new(pair);
			};

			if body_a.state.body_type == BodyType::Static && body_b.state.body_type == BodyType::Static {
				return PairContactSlot::new(pair);
			}
			if !body_a.collider.filter.collides_with(body_b.collider.filter) {
				return PairContactSlot::new(pair);
			}
			if let Some(filter) = contact_filter {
				let ctx = ContactFilterContext {
					body_a: pair.0,
					body_b: pair.1,
					pose_a: body_a.pose,
					pose_b: body_b.pose,
					motion_a: &body_a.motion,
					motion_b: &body_b.motion,
					material_a: body_a.material,
					material_b: body_b.material,
					collider_a: body_a.collider,
					collider_b: body_b.collider,
					state_a: body_a.state,
					state_b: body_b.state,
				};
				if !filter.should_collide(&ctx) {
					return PairContactSlot::new(pair);
				}
			}

			let mut slot = pair_narrowphase::process_single_pair(
				pair,
				body_a,
				body_b,
				old_manifolds,
				delta_time,
				enable_speculative,
				max_speculative_distance,
			);

			if let (Some(modify), Some(manifold)) = (contact_modify, slot.manifold.as_mut()) {
				let (ba, bb) = if manifold.body_a == pair.0 {
					(body_a, body_b)
				} else {
					(body_b, body_a)
				};
				let mut ctx = ContactModifyContext {
					pair,
					manifold,
					pose_a: ba.pose,
					pose_b: bb.pose,
					motion_a: &ba.motion,
					motion_b: &bb.motion,
					material_a: ba.material,
					material_b: bb.material,
					state_a: ba.state,
					state_b: bb.state,
				};
				if !modify.modify_contacts(&mut ctx) {
					return PairContactSlot::new(pair);
				}
			}

			slot
		};

		#[cfg(feature = "parallel")]
		if thread_count > 1 && pairs.len() >= 128 {
			let chunk = pairs.len().div_ceil(thread_count * 4).clamp(16, 128);
			let num_chunks = pairs.len().div_ceil(chunk);
			if slot_chunks_buf.len() < num_chunks {
				slot_chunks_buf.resize_with(num_chunks, Vec::new);
			}
			for local in &mut slot_chunks_buf[..num_chunks] {
				local.clear();
			}
			pairs
				.par_chunks(chunk)
				.zip(slot_chunks_buf[..num_chunks].par_iter_mut())
				.for_each(|(slice, local)| {
					local.reserve(slice.len());
					for &pair in slice {
						let slot = run_pair(pair);
						if slot.manifold.is_some()
							|| slot.wake_a.is_some()
							|| slot.wake_b.is_some()
							|| old_manifolds.get(&pair).is_some()
						{
							local.push(slot);
						}
					}
				});
			for local in &mut slot_chunks_buf[..num_chunks] {
				slots_buf.append(local);
			}
		} else {
			slots_buf.extend(pairs.iter().filter_map(|&pair| {
				let slot = run_pair(pair);
				if slot.manifold.is_some()
					|| slot.wake_a.is_some()
					|| slot.wake_b.is_some()
					|| old_manifolds.get(&pair).is_some()
				{
					Some(slot)
				} else {
					None
				}
			}));
		}
		#[cfg(not(feature = "parallel"))]
		slots_buf.extend(pairs.iter().filter_map(|&pair| {
			let slot = run_pair(pair);
			if slot.manifold.is_some()
				|| slot.wake_a.is_some()
				|| slot.wake_b.is_some()
				|| old_manifolds.get(&pair).is_some()
			{
				Some(slot)
			} else {
				None
			}
		}));
	}

	let stamp = manifolds.next_stamp();

	for slot in slots_buf.drain(..) {
		if let Some(wa) = slot.wake_a
			&& let Some(da) = storage.dense_index(wa)
			&& storage.states[da].is_sleeping()
		{
			storage.states[da].wake();
		}
		if let Some(wb) = slot.wake_b
			&& let Some(db) = storage.dense_index(wb)
			&& storage.states[db].is_sleeping()
		{
			storage.states[db].wake();
		}

		if let Some(manifold) = slot.manifold {
			let is_trigger = manifold.is_trigger_pair;
			let body_a = manifold.body_a;
			let body_b = manifold.body_b;
			if manifolds.upsert_stamped(slot.key, manifold, stamp) {
				if is_trigger {
					out_events.push(CollisionEvent::TriggerEnter { body_a, body_b });
				} else if let Some(stored) = manifolds.get(&slot.key) {
					out_events.push(CollisionEvent::CollisionEnter {
						body_a,
						body_b,
						manifold: Box::new(stored.clone()),
					});
				}
			}
		} else if let Some((meta, _)) = manifolds.remove_by_key(&slot.key) {
			exits_buf.push((meta.key, meta.body_a, meta.body_b, meta.is_trigger_pair));
		}
	}

	if manifolds.has_sleeping() {
		for (&h, &d) in non_static_handles.iter().zip(non_static_dense.iter()) {
			if !storage.states[d].is_sleeping() {
				manifolds.promote_sleeping_for_body(h);
			}
		}
	}

	let mut i = 0usize;
	while i < manifolds.active_len() {
		let meta = manifolds.meta[i];
		if meta.stamp == stamp {
			i += 1;
			continue;
		}
		let keep = storage
			.dense_index(meta.body_a)
			.zip(storage.dense_index(meta.body_b))
			.map(|(da, db)| {
				let sa = &storage.states[da];
				let sb = &storage.states[db];
				let static_or_sleeping_a = sa.body_type == BodyType::Static || sa.is_sleeping();
				let static_or_sleeping_b = sb.body_type == BodyType::Static || sb.is_sleeping();
				(
					static_or_sleeping_a && static_or_sleeping_b,
					sa.body_type != BodyType::Static,
					sb.body_type != BodyType::Static,
				)
			});
		if let Some((true, track_a, track_b)) = keep {
			manifolds.demote_to_sleeping(i, track_a, track_b);
		} else {
			let (removed, _) = manifolds.remove_by_index(i);
			exits_buf.push((removed.key, removed.body_a, removed.body_b, removed.is_trigger_pair));
		}
	}

	if !exits_buf.is_empty() {
		exits_buf.sort_unstable_by_key(|(k, _, _, _)| *k);
		for (_, body_a, body_b, is_trigger) in exits_buf.drain(..) {
			if is_trigger {
				out_events.push(CollisionEvent::TriggerExit { body_a, body_b });
			} else {
				out_events.push(CollisionEvent::CollisionExit { body_a, body_b });
			}
		}
	}
}
