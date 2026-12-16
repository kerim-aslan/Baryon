// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

pub(crate) mod coloring;
mod contact;
mod island_ngs;
mod island_velocity;
mod joints;
mod pcg;
mod types;

use crate::collision_system::ManifoldStore;
use crate::events::{ContactImpulseEvent, JointBreakEvent};
use crate::joint::Joint;
use crate::storage::BodyStorage;
use baryon_collision::ContactManifold;
use baryon_core::{BodyHandle, BodyType, JointHandle, MassPropsCold};
use baryon_math::{Pose, SymMat3};
use coloring::COLORING_THRESHOLD;
use contact::{
	ContactBatch4Pool, ContactBatch8Pool, NgsBatch4, NgsBatch8, NgsManifold, build_ngs_manifold,
	manifold_exceeds_ngs_slop, prestep_contact, solve_contact_velocity_4wide, solve_contact_velocity_8wide,
	solve_ngs_batch4, solve_ngs_batch8, warm_start_contact_core, writeback_contact_batches4_range,
	writeback_contact_batches8_range, writeback_contact_manifold_to_store,
};
use island_ngs::solve_islands_positions_ngs;
use island_velocity::{apply_body_cleanup, solve_single_island_velocities};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use slotmap::SlotMap;
use std::time::Instant;
pub use types::SolverProfile;
use types::{IslandWork, PrecomputedManifold, SolverBody, SolverVel};

#[cfg(feature = "parallel")]
const SOLVER_MULTI_ISLAND_PAR_MIN_CONSTRAINTS: usize = 64;
#[cfg(feature = "parallel")]
const SOLVER_BODY_SYNC_PAR_THRESHOLD: usize = 512;

/// Independent contact-only small islands (< COLORING_THRESHOLD) packed across 4 or 8 islands
/// into unified SIMD batches for velocity and NGS position solving.
#[derive(Debug, Default)]
struct SmallIslandGroup {
	island_count: usize,
	bodies: Vec<SolverBody>,
	vels: Vec<SolverVel>,
	body_sources: Vec<(BodyHandle, usize)>,
	local_map: FxHashMap<BodyHandle, usize>,
	lane_manifolds: [Vec<(usize, usize, usize)>; 8],
	precomputed: Vec<PrecomputedManifold>,
	lane_pre_ranges: [(usize, usize); 8],
	batches8: ContactBatch8Pool,
	batches4: ContactBatch4Pool,
	max_rounds: usize,
	ngs_poses: Vec<Pose>,
	ngs_inv_inertias: Vec<SymMat3>,
	ngs_manifolds: Vec<NgsManifold>,
	ngs_lane_ranges: [(usize, usize); 8],
	ngs_batches8: Vec<NgsBatch8>,
	ngs_batches4: Vec<NgsBatch4>,
	ngs_modified: bool,
}

impl SmallIslandGroup {
	fn clear_for_reuse(&mut self) {
		self.island_count = 0;
		self.bodies.clear();
		self.vels.clear();
		self.body_sources.clear();
		self.local_map.clear();
		for lane in &mut self.lane_manifolds {
			lane.clear();
		}
		self.precomputed.clear();
		self.lane_pre_ranges = [(0, 0); 8];
		self.batches8.clear();
		self.batches4.clear();
		self.max_rounds = 0;
		self.ngs_poses.clear();
		self.ngs_inv_inertias.clear();
		self.ngs_manifolds.clear();
		self.ngs_lane_ranges = [(0, 0); 8];
		self.ngs_batches8.clear();
		self.ngs_batches4.clear();
		self.ngs_modified = false;
	}
}

/// Persistent solver workspace reused across steps to avoid steady-state heap allocations.
#[derive(Debug, Default)]
pub(crate) struct SolverWorkspace {
	island_manifold_ids: Vec<Vec<(f32, usize, usize, usize)>>,
	island_joint_ids: Vec<Vec<JointHandle>>,
	small_island_candidates: Vec<(usize, usize)>,
	is_small_batched: Vec<bool>,
	small_groups: Vec<SmallIslandGroup>,
	small_group_count: usize,
	works: Vec<IslandWork>,
	active_work_count: usize,
	active_constraint_count: usize,
	last_profile: SolverProfile,
}

impl SolverWorkspace {
	pub(crate) fn reset_step_profile(&mut self) {
		self.last_profile = SolverProfile::default();
	}

	pub(crate) const fn last_profile(&self) -> &SolverProfile {
		&self.last_profile
	}

	pub(crate) fn clear(&mut self) {
		for v in &mut self.island_manifold_ids {
			v.clear();
		}
		for v in &mut self.island_joint_ids {
			v.clear();
		}
		self.small_island_candidates.clear();
		self.is_small_batched.clear();
		for g in &mut self.small_groups {
			g.clear_for_reuse();
		}
		self.small_group_count = 0;
		for w in &mut self.works {
			w.clear_for_reuse();
		}
		self.active_work_count = 0;
		self.active_constraint_count = 0;
		self.last_profile = SolverProfile::default();
	}

	#[inline]
	fn sort_island_manifolds(
		ms_ids: &mut [(f32, usize, usize, usize)],
		manifolds: &ManifoldStore,
		inner_threads: usize,
	) {
		if ms_ids.len() <= 1 {
			return;
		}
		let meta_ref = &manifolds.meta;
		let cmp = |&(low_a, idx_a, _, _): &(f32, usize, usize, usize),
		           &(low_b, idx_b, _, _): &(f32, usize, usize, usize)| {
			low_a
				.total_cmp(&low_b)
				.then_with(|| meta_ref[idx_a].body_a.cmp(&meta_ref[idx_b].body_a))
				.then_with(|| meta_ref[idx_a].body_b.cmp(&meta_ref[idx_b].body_b))
		};
		#[cfg(feature = "parallel")]
		if inner_threads > 1 && ms_ids.len() >= 256 {
			ms_ids.par_sort_by(cmp);
		} else {
			ms_ids.sort_by(cmp);
		}
		#[cfg(not(feature = "parallel"))]
		{
			let _ = inner_threads;
			ms_ids.sort_by(cmp);
		}
	}

	#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
	fn prepare_single_island_work(
		work: &mut IslandWork,
		ms_ids: &mut [(f32, usize, usize, usize)],
		js_ids: &[JointHandle],
		storage: &BodyStorage,
		manifolds: &ManifoldStore,
		joints: &SlotMap<JointHandle, Joint>,
		inner_threads: usize,
	) {
		work.clear_for_reuse();
		Self::sort_island_manifolds(ms_ids, manifolds, inner_threads);

		let use_linear = ms_ids.len() + js_ids.len() <= 8;
		let local_map = &mut work.local_map;
		let body_sources = &mut work.body_sources;

		work.manifold_indices.reserve(ms_ids.len());
		work.manifold_store_indices.reserve(ms_ids.len());
		if use_linear {
			let mut get_or_add_known = |h: BodyHandle, d: usize| -> usize {
				if let Some(pos) = body_sources.iter().position(|&(bh, _)| bh == h) {
					return pos;
				}
				let idx = body_sources.len();
				body_sources.push((h, d));
				idx
			};
			for &(_, store_idx, da, db) in ms_ids.iter() {
				let meta = manifolds.meta[store_idx];
				let ia = get_or_add_known(meta.body_a, da);
				let ib = get_or_add_known(meta.body_b, db);
				if ia != ib {
					work.manifold_indices.push((ia, ib));
					work.manifold_store_indices.push(store_idx);
				}
			}
			if !js_ids.is_empty() {
				work.joint_indices.reserve(js_ids.len());
				work.joints.reserve(js_ids.len());
				for &jh in js_ids {
					if let Some(j) = joints.get(jh)
						&& let (Some(da), Some(db)) = (
							storage.dense_index(j.common.body_a),
							storage.dense_index(j.common.body_b),
						) {
						let ia = get_or_add_known(j.common.body_a, da);
						let ib = get_or_add_known(j.common.body_b, db);
						if ia != ib {
							work.joint_indices.push((ia, ib));
							work.joints.push((jh, j.clone()));
						}
					}
				}
			}
		} else {
			let mut get_or_add_known = |h: BodyHandle, d: usize| -> usize {
				if let Some(&idx) = local_map.get(&h) {
					return idx;
				}
				let idx = body_sources.len();
				body_sources.push((h, d));
				local_map.insert(h, idx);
				idx
			};
			for &(_, store_idx, da, db) in ms_ids.iter() {
				let meta = manifolds.meta[store_idx];
				let ia = get_or_add_known(meta.body_a, da);
				let ib = get_or_add_known(meta.body_b, db);
				if ia != ib {
					work.manifold_indices.push((ia, ib));
					work.manifold_store_indices.push(store_idx);
				}
			}
			if !js_ids.is_empty() {
				work.joint_indices.reserve(js_ids.len());
				work.joints.reserve(js_ids.len());
				for &jh in js_ids {
					if let Some(j) = joints.get(jh)
						&& let (Some(da), Some(db)) = (
							storage.dense_index(j.common.body_a),
							storage.dense_index(j.common.body_b),
						) {
						let ia = get_or_add_known(j.common.body_a, da);
						let ib = get_or_add_known(j.common.body_b, db);
						if ia != ib {
							work.joint_indices.push((ia, ib));
							work.joints.push((jh, j.clone()));
						}
					}
				}
			}
		}

		#[cfg(feature = "parallel")]
		if inner_threads > 1 && work.body_sources.len() >= SOLVER_BODY_SYNC_PAR_THRESHOLD {
			work.body_sources
				.par_iter()
				.map(|&(h, d)| {
					SolverBody::from_hot(
						h,
						&storage.poses[d],
						&storage.masses_hot[d],
						&storage.materials[d],
						&storage.states[d],
					)
				})
				.collect_into_vec(&mut work.bodies);
			work.body_sources
				.par_iter()
				.map(|&(_, d)| SolverVel::from_motion_hot(&storage.motions_hot[d]))
				.collect_into_vec(&mut work.vels);
			return;
		}

		work.bodies.reserve(work.body_sources.len());
		work.vels.reserve(work.body_sources.len());
		for &(h, d) in &work.body_sources {
			work.bodies.push(SolverBody::from_hot(
				h,
				&storage.poses[d],
				&storage.masses_hot[d],
				&storage.materials[d],
				&storage.states[d],
			));
			work.vels.push(SolverVel::from_motion_hot(&storage.motions_hot[d]));
		}
	}

	fn prepare_small_group(
		group: &mut SmallIslandGroup,
		group_islands: &[usize],
		island_manifold_ids: &mut [Vec<(f32, usize, usize, usize)>],
		storage: &BodyStorage,
		manifolds: &ManifoldStore,
	) {
		group.clear_for_reuse();
		group.island_count = group_islands.len();
		let store_slice = manifolds.as_slice();

		for (lane_k, &isl) in group_islands.iter().enumerate() {
			let ms_ids = &mut island_manifold_ids[isl];
			Self::sort_island_manifolds(ms_ids, manifolds, 1);

			let lane_body_start = group.body_sources.len();
			let use_linear = ms_ids.len() <= 8;
			if !use_linear {
				group.local_map.clear();
			}

			let lane_vec = &mut group.lane_manifolds[lane_k];
			for &(_, store_idx, da, db) in ms_ids.iter() {
				let m = &store_slice[store_idx];
				if m.is_trigger_pair || m.contact_count == 0 {
					continue;
				}
				let meta = manifolds.meta[store_idx];
				let (ia, ib) = if use_linear {
					let get_or_add = |h: BodyHandle, d: usize, sources: &mut Vec<(BodyHandle, usize)>| -> usize {
						if let Some(pos) = sources[lane_body_start..].iter().position(|&(bh, _)| bh == h) {
							return lane_body_start + pos;
						}
						let idx = sources.len();
						sources.push((h, d));
						idx
					};
					let ia = get_or_add(meta.body_a, da, &mut group.body_sources);
					let ib = get_or_add(meta.body_b, db, &mut group.body_sources);
					(ia, ib)
				} else {
					let get_or_add = |h: BodyHandle,
					                  d: usize,
					                  sources: &mut Vec<(BodyHandle, usize)>,
					                  map: &mut FxHashMap<BodyHandle, usize>|
					 -> usize {
						if let Some(&idx) = map.get(&h) {
							return idx;
						}
						let idx = sources.len();
						sources.push((h, d));
						map.insert(h, idx);
						idx
					};
					let ia = get_or_add(meta.body_a, da, &mut group.body_sources, &mut group.local_map);
					let ib = get_or_add(meta.body_b, db, &mut group.body_sources, &mut group.local_map);
					(ia, ib)
				};
				if ia != ib {
					lane_vec.push((ia, ib, store_idx));
				}
			}
			group.max_rounds = group.max_rounds.max(lane_vec.len());
		}

		group.bodies.reserve(group.body_sources.len());
		group.vels.reserve(group.body_sources.len());
		for &(h, d) in &group.body_sources {
			group.bodies.push(SolverBody::from_hot(
				h,
				&storage.poses[d],
				&storage.masses_hot[d],
				&storage.materials[d],
				&storage.states[d],
			));
			group.vels.push(SolverVel::from_motion_hot(&storage.motions_hot[d]));
		}
	}

	fn solve_small_group_velocities(
		group: &mut SmallIslandGroup,
		store_manifolds: &[ContactManifold],
		delta_time: f32,
		velocity_iterations: usize,
	) {
		if group.max_rounds == 0 {
			return;
		}
		let inv_dt = if delta_time > 1e-6 { delta_time.recip() } else { 0.0 };

		group.precomputed.clear();
		for lane_k in 0..group.island_count {
			let start = group.precomputed.len();
			for &(ia, ib, store_idx) in &group.lane_manifolds[lane_k] {
				let m = &store_manifolds[store_idx];
				group.precomputed.push(prestep_contact(
					m,
					store_idx,
					ia,
					ib,
					&group.bodies[ia],
					&group.bodies[ib],
					&group.vels[ia],
					&group.vels[ib],
					inv_dt,
				));
			}
			group.lane_pre_ranges[lane_k] = (start, group.precomputed.len());
		}

		for pm in &group.precomputed {
			if pm.idx_a == pm.idx_b {
				continue;
			}
			let ba = &group.bodies[pm.idx_a];
			let bb = &group.bodies[pm.idx_b];
			let mut va = group.vels[pm.idx_a].linear;
			let mut wa = group.vels[pm.idx_a].angular;
			let mut vb = group.vels[pm.idx_b].linear;
			let mut wb = group.vels[pm.idx_b].angular;
			warm_start_contact_core(pm, ba, bb, &mut va, &mut wa, &mut vb, &mut wb);
			if ba.is_dynamic {
				group.vels[pm.idx_a].linear = va;
				group.vels[pm.idx_a].angular = wa;
			}
			if bb.is_dynamic {
				group.vels[pm.idx_b].linear = vb;
				group.vels[pm.idx_b].angular = wb;
			}
		}

		let dummy = PrecomputedManifold::default();
		let max_rounds = group.max_rounds;
		if group.island_count == 8 {
			group.batches8.clear();
			for round in 0..max_rounds {
				let pms: [&PrecomputedManifold; 8] = core::array::from_fn(|k| {
					let (s, e) = group.lane_pre_ranges[k];
					if s + round < e {
						&group.precomputed[s + round]
					} else {
						&dummy
					}
				});
				group.batches8.push(pms, &group.bodies);
			}
			for pass in 0..(velocity_iterations + 2) {
				let use_bias = pass < velocity_iterations;
				for b in &mut group.batches8.batches {
					solve_contact_velocity_8wide(
						b,
						&mut group.batches8.points,
						&group.batches8.blocks,
						&mut group.vels,
						use_bias,
					);
				}
			}
		} else {
			group.batches4.clear();
			for round in 0..max_rounds {
				let pms: [&PrecomputedManifold; 4] = core::array::from_fn(|k| {
					if k < group.island_count {
						let (s, e) = group.lane_pre_ranges[k];
						if s + round < e {
							&group.precomputed[s + round]
						} else {
							&dummy
						}
					} else {
						&dummy
					}
				});
				group.batches4.push(pms, &group.bodies);
			}
			for pass in 0..(velocity_iterations + 2) {
				let use_bias = pass < velocity_iterations;
				for b in &mut group.batches4.batches {
					solve_contact_velocity_4wide(
						b,
						&mut group.batches4.points,
						&group.batches4.blocks,
						&mut group.vels,
						use_bias,
					);
				}
			}
		}

		for (sb, v) in group.bodies.iter().zip(group.vels.iter_mut()) {
			apply_body_cleanup(sb, v);
		}
	}

	fn solve_small_group_positions_ngs(
		group: &mut SmallIslandGroup,
		storage: &BodyStorage,
		masses_cold: &[MassPropsCold],
		store_manifolds: &[ContactManifold],
		delta_time: f32,
		position_iterations: usize,
	) {
		group.ngs_modified = false;
		if delta_time <= 0.0 || position_iterations == 0 || group.max_rounds == 0 {
			return;
		}

		for (sb, &(_, d)) in group.bodies.iter_mut().zip(group.body_sources.iter()) {
			sb.pose = storage.poses[d];
			if sb.is_dynamic {
				sb.inv_inertia = storage.masses_hot[d].inverse_inertia_tensor;
			}
		}

		let mut any_exceeds_slop = false;
		for lane_k in 0..group.island_count {
			for &(ia, ib, store_idx) in &group.lane_manifolds[lane_k] {
				if manifold_exceeds_ngs_slop(&store_manifolds[store_idx], &group.bodies[ia], &group.bodies[ib]) {
					any_exceeds_slop = true;
					break;
				}
			}
			if any_exceeds_slop {
				break;
			}
		}
		if !any_exceeds_slop {
			return;
		}

		group.ngs_manifolds.clear();
		let mut max_ngs_rounds = 0usize;
		for lane_k in 0..group.island_count {
			let start = group.ngs_manifolds.len();
			for &(ia, ib, store_idx) in &group.lane_manifolds[lane_k] {
				if let Some(nm) =
					build_ngs_manifold(&store_manifolds[store_idx], ia, ib, &group.bodies[ia], &group.bodies[ib])
				{
					group.ngs_manifolds.push(nm);
				}
			}
			let end = group.ngs_manifolds.len();
			group.ngs_lane_ranges[lane_k] = (start, end);
			max_ngs_rounds = max_ngs_rounds.max(end - start);
		}
		if max_ngs_rounds == 0 {
			return;
		}
		group.ngs_modified = true;

		group.ngs_poses.clear();
		group.ngs_inv_inertias.clear();
		group.ngs_poses.reserve(group.bodies.len());
		group.ngs_inv_inertias.reserve(group.bodies.len());
		for sb in &group.bodies {
			group.ngs_poses.push(sb.pose);
			group.ngs_inv_inertias.push(sb.inv_inertia);
		}

		let dummy = NgsManifold::inactive(0, 0);
		if group.island_count == 8 {
			group.ngs_batches8.clear();
			group.ngs_batches8.reserve(max_ngs_rounds);
			for round in 0..max_ngs_rounds {
				let nms: [&NgsManifold; 8] = core::array::from_fn(|k| {
					let (s, e) = group.ngs_lane_ranges[k];
					if s + round < e {
						&group.ngs_manifolds[s + round]
					} else {
						&dummy
					}
				});
				group
					.ngs_batches8
					.push(NgsBatch8::pack(nms, &group.ngs_inv_inertias));
			}
			for _ in 0..position_iterations {
				let mut changed = false;
				for b in &group.ngs_batches8 {
					changed |= solve_ngs_batch8(b, &mut group.ngs_poses);
				}
				if !changed {
					break;
				}
			}
		} else {
			group.ngs_batches4.clear();
			group.ngs_batches4.reserve(max_ngs_rounds);
			for round in 0..max_ngs_rounds {
				let nms: [&NgsManifold; 4] = core::array::from_fn(|k| {
					if k < group.island_count {
						let (s, e) = group.ngs_lane_ranges[k];
						if s + round < e {
							&group.ngs_manifolds[s + round]
						} else {
							&dummy
						}
					} else {
						&dummy
					}
				});
				group
					.ngs_batches4
					.push(NgsBatch4::pack(nms, &group.ngs_inv_inertias));
			}
			for _ in 0..position_iterations {
				let mut changed = false;
				for b in &group.ngs_batches4 {
					changed |= solve_ngs_batch4(b, &mut group.ngs_poses);
				}
				if !changed {
					break;
				}
			}
		}

		for ((sb, &(_, d)), &pose) in group
			.bodies
			.iter_mut()
			.zip(group.body_sources.iter())
			.zip(group.ngs_poses.iter())
		{
			if sb.is_dynamic && pose.orientation != sb.pose.orientation {
				sb.inv_inertia =
					masses_cold[d].compute_world_inertia(pose.orientation, BodyType::Dynamic, sb.locked_axes);
			}
			sb.pose = pose;
		}
	}

	fn bucket_island_constraints(
		&mut self,
		storage: &BodyStorage,
		island_count: usize,
		dense_to_island: &[usize],
		manifolds: &ManifoldStore,
		joints: &SlotMap<JointHandle, Joint>,
		joint_handles: &[JointHandle],
	) {
		self.active_work_count = 0;
		self.small_group_count = 0;
		self.active_constraint_count = 0;
		if island_count == 0 {
			return;
		}

		if self.island_manifold_ids.len() < island_count {
			self.island_manifold_ids.resize_with(island_count, Vec::new);
		}
		for v in &mut self.island_manifold_ids[..island_count] {
			v.clear();
		}
		for (store_idx, meta) in manifolds.active_meta().iter().enumerate() {
			if meta.is_trigger_pair {
				continue;
			}
			if let (Some(da), Some(db)) = (
				storage.dense_index(meta.body_a),
				storage.dense_index(meta.body_b),
			) {
				let ia_isl = dense_to_island[da];
				let isl = if ia_isl != usize::MAX {
					ia_isl
				} else {
					dense_to_island[db]
				};
				if isl != usize::MAX {
					let ya = storage.poses[da].position.y;
					let yb = storage.poses[db].position.y;
					self.island_manifold_ids[isl].push((ya.min(yb), store_idx, da, db));
				}
			}
		}

		if self.island_joint_ids.len() < island_count {
			self.island_joint_ids.resize_with(island_count, Vec::new);
		}
		for v in &mut self.island_joint_ids[..island_count] {
			v.clear();
		}
		for &jh in joint_handles {
			let Some(joint) = joints.get(jh) else {
				continue;
			};
			if !joint.common.is_enabled || joint.common.is_broken {
				continue;
			}
			let ia_isl = storage
				.dense_index(joint.common.body_a)
				.map_or(usize::MAX, |da| dense_to_island[da]);
			let isl = if ia_isl != usize::MAX {
				ia_isl
			} else {
				storage
					.dense_index(joint.common.body_b)
					.map_or(usize::MAX, |db| dense_to_island[db])
			};
			if isl != usize::MAX {
				self.island_joint_ids[isl].push(jh);
			}
		}

		// Compact non-empty islands in-place while preserving exact ascending island order.
		let mut non_empty_count = 0usize;
		let mut total_constraints = 0usize;
		self.small_island_candidates.clear();
		for read in 0..island_count {
			let mc = self.island_manifold_ids[read].len();
			let jc = self.island_joint_ids[read].len();
			if mc == 0 && jc == 0 {
				continue;
			}
			total_constraints += mc + jc;
			if non_empty_count != read {
				self.island_manifold_ids.swap(non_empty_count, read);
				self.island_joint_ids.swap(non_empty_count, read);
			}
			if jc == 0 && mc > 0 && mc < COLORING_THRESHOLD {
				self.small_island_candidates.push((non_empty_count, mc));
			}
			non_empty_count += 1;
		}
		if non_empty_count == 0 {
			return;
		}

		self.is_small_batched.clear();
		self.is_small_batched.resize(non_empty_count, false);

		// Batch independent contact-only small islands deterministically (stable size sort -> 8-wide then 4-wide).
		let mut group_count = 0usize;
		if self.small_island_candidates.len() >= 4 {
			self.small_island_candidates.sort_by_key(|&(_, mc)| mc);
			let n = self.small_island_candidates.len();
			let full8 = n / 8;
			let rem = n % 8;
			let has4 = usize::from(rem >= 4);
			group_count = full8 + has4;

			if self.small_groups.len() < group_count {
				self.small_groups.resize_with(group_count, SmallIslandGroup::default);
			}
			let mut cursor = 0usize;
			for g_idx in 0..full8 {
				let mut group_isls = [0usize; 8];
				for k in 0..8 {
					let (isl, _) = self.small_island_candidates[cursor + k];
					group_isls[k] = isl;
					self.is_small_batched[isl] = true;
				}
				cursor += 8;
				Self::prepare_small_group(
					&mut self.small_groups[g_idx],
					&group_isls,
					&mut self.island_manifold_ids,
					storage,
					manifolds,
				);
			}
			if has4 == 1 {
				let mut group_isls = [0usize; 4];
				for k in 0..4 {
					let (isl, _) = self.small_island_candidates[cursor + k];
					group_isls[k] = isl;
					self.is_small_batched[isl] = true;
				}
				Self::prepare_small_group(
					&mut self.small_groups[full8],
					&group_isls,
					&mut self.island_manifold_ids,
					storage,
					manifolds,
				);
			}
		}

		// Compact unbatched active islands at the front of island_manifold_ids / island_joint_ids.
		let mut active_count = 0usize;
		for read in 0..non_empty_count {
			if self.is_small_batched[read] {
				continue;
			}
			if active_count != read {
				self.island_manifold_ids.swap(active_count, read);
				self.island_joint_ids.swap(active_count, read);
			}
			active_count += 1;
		}

		if self.works.len() < active_count {
			self.works.resize_with(active_count, IslandWork::default);
		}
		self.small_group_count = group_count;
		self.active_work_count = active_count;
		self.active_constraint_count = total_constraints;
	}

	#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
	#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
	pub(crate) fn solve_velocities(
		&mut self,
		storage: &mut BodyStorage,
		island_count: usize,
		dense_to_island: &[usize],
		manifolds: &mut ManifoldStore,
		joints: &mut SlotMap<JointHandle, Joint>,
		joint_handles: &[JointHandle],
		delta_time: f32,
		velocity_iterations: usize,
		thread_count: usize,
		out_break_events: &mut Vec<JointBreakEvent>,
		mut out_impulse_events: Option<&mut Vec<ContactImpulseEvent>>,
	) {
		let t_prep0 = Instant::now();
		self.bucket_island_constraints(storage, island_count, dense_to_island, manifolds, joints, joint_handles);
		self.last_profile.prepare_ms += t_prep0.elapsed().as_secs_f64() * 1000.0;
		if self.active_work_count == 0 && self.small_group_count == 0 {
			return;
		}

		let t_vel0 = Instant::now();
		let group_count = self.small_group_count;
		let active_count = self.active_work_count;
		let active_constraint_count = self.active_constraint_count;
		let small_groups = &mut self.small_groups[..group_count];
		let active_works = &mut self.works[..active_count];
		let m_ids = &mut self.island_manifold_ids[..active_count];
		let j_ids = &self.island_joint_ids[..active_count];
		let parallel_islands;
		{
			let manifolds_ref: &ManifoldStore = manifolds;
			let store_slice = manifolds_ref.as_slice();
			let joints_ref: &SlotMap<JointHandle, Joint> = joints;

			if group_count > 0 {
				#[cfg(feature = "parallel")]
				if thread_count > 1 && group_count >= 2 {
					let chunk = group_count.div_ceil(thread_count * 2).max(1);
					small_groups.par_chunks_mut(chunk).for_each(|gs| {
						for g in gs {
							Self::solve_small_group_velocities(g, store_slice, delta_time, velocity_iterations);
						}
					});
				} else {
					for g in small_groups.iter_mut() {
						Self::solve_small_group_velocities(g, store_slice, delta_time, velocity_iterations);
					}
				}
				#[cfg(not(feature = "parallel"))]
				for g in small_groups.iter_mut() {
					Self::solve_small_group_velocities(g, store_slice, delta_time, velocity_iterations);
				}
			}

			#[cfg(feature = "parallel")]
			{
				let is_large = |mc: usize, jc: usize| -> bool {
					let c = mc + jc;
					c >= COLORING_THRESHOLD && c * thread_count > active_constraint_count
				};
				if thread_count > 1 && active_works.len() > 1 {
					let mut small_count = 0usize;
					let mut small_constraints = 0usize;
					let mut large_count = 0usize;
					for (ms, js) in m_ids.iter().zip(j_ids.iter()) {
						let c = ms.len() + js.len();
						if is_large(ms.len(), js.len()) {
							large_count += 1;
						} else {
							small_count += 1;
							small_constraints += c;
						}
					}

					if small_count > 1 && small_constraints >= SOLVER_MULTI_ISLAND_PAR_MIN_CONSTRAINTS {
						parallel_islands = true;
						let chunk = active_works.len().div_ceil(thread_count * 2).max(1);
						active_works
							.par_chunks_mut(chunk)
							.zip(m_ids.par_chunks_mut(chunk))
							.zip(j_ids.par_chunks(chunk))
							.for_each(|((w_batch, m_batch), j_batch)| {
								for ((work, ms_ids), js_ids) in
									w_batch.iter_mut().zip(m_batch.iter_mut()).zip(j_batch.iter())
								{
									if !is_large(ms_ids.len(), js_ids.len()) {
										Self::prepare_single_island_work(
											work,
											ms_ids,
											js_ids,
											storage,
											manifolds_ref,
											joints_ref,
											1,
										);
										solve_single_island_velocities(
											work,
											store_slice,
											delta_time,
											velocity_iterations,
											1,
											false,
										);
									}
								}
							});
					} else {
						parallel_islands = false;
						if small_count > 0 {
							let inner_threads = if large_count > 0 { 1 } else { thread_count };
							let allow_coop = large_count == 0;
							for ((work, ms_ids), js_ids) in
								active_works.iter_mut().zip(m_ids.iter_mut()).zip(j_ids.iter())
							{
								if !is_large(ms_ids.len(), js_ids.len()) {
									Self::prepare_single_island_work(
										work,
										ms_ids,
										js_ids,
										storage,
										manifolds_ref,
										joints_ref,
										inner_threads,
									);
									solve_single_island_velocities(
										work,
										store_slice,
										delta_time,
										velocity_iterations,
										inner_threads,
										allow_coop,
									);
								}
							}
						}
					}

					if large_count > 0 {
						for ((work, ms_ids), js_ids) in
							active_works.iter_mut().zip(m_ids.iter_mut()).zip(j_ids.iter())
						{
							if is_large(ms_ids.len(), js_ids.len()) {
								Self::prepare_single_island_work(
									work,
									ms_ids,
									js_ids,
									storage,
									manifolds_ref,
									joints_ref,
									thread_count,
								);
								solve_single_island_velocities(
									work,
									store_slice,
									delta_time,
									velocity_iterations,
									thread_count,
									true,
								);
							}
						}
					}
				} else {
					parallel_islands = false;
					for ((work, ms_ids), js_ids) in active_works.iter_mut().zip(m_ids.iter_mut()).zip(j_ids.iter()) {
						Self::prepare_single_island_work(
							work,
							ms_ids,
							js_ids,
							storage,
							manifolds_ref,
							joints_ref,
							thread_count,
						);
						solve_single_island_velocities(
							work,
							store_slice,
							delta_time,
							velocity_iterations,
							thread_count,
							true,
						);
					}
				}
			}
			#[cfg(not(feature = "parallel"))]
			{
				parallel_islands = false;
				for ((work, ms_ids), js_ids) in active_works.iter_mut().zip(m_ids.iter_mut()).zip(j_ids.iter()) {
					Self::prepare_single_island_work(
						work,
						ms_ids,
						js_ids,
						storage,
						manifolds_ref,
						joints_ref,
						thread_count,
					);
					solve_single_island_velocities(
						work,
						store_slice,
						delta_time,
						velocity_iterations,
						thread_count,
						true,
					);
				}
			}
		}
		self.last_profile.velocity_solve_ms += t_vel0.elapsed().as_secs_f64() * 1000.0;

		let mut vel_coloring_ms = 0.0_f64;
		for work in active_works.iter() {
			if parallel_islands {
				vel_coloring_ms = vel_coloring_ms.max(work.last_vel_coloring_ms);
			} else {
				vel_coloring_ms += work.last_vel_coloring_ms;
			}
			self.last_profile.velocity_color_buckets += work.last_vel_color_buckets;
			if work.last_vel_color_buckets > 0 {
				self.last_profile.colored_islands += 1;
			}
		}
		self.last_profile.coloring_ms += vel_coloring_ms;

		let t_wb0 = Instant::now();
		for g in small_groups.iter() {
			for ((sb, &(_, d)), v) in g.bodies.iter().zip(g.body_sources.iter()).zip(g.vels.iter()) {
				if sb.is_dynamic {
					storage.motions_hot[d].linear_velocity = v.linear;
					storage.motions_hot[d].angular_velocity = v.angular;
				}
			}
			if g.island_count == 8 {
				writeback_contact_batches8_range(
					&g.batches8,
					0..g.batches8.batches.len(),
					manifolds,
					&mut out_impulse_events,
				);
			} else {
				writeback_contact_batches4_range(
					&g.batches4,
					0..g.batches4.batches.len(),
					manifolds,
					&mut out_impulse_events,
				);
			}
		}

		for work in active_works.iter_mut() {
			for ((sb, &(_, d)), v) in work
				.bodies
				.iter()
				.zip(work.body_sources.iter())
				.zip(work.vels.iter())
			{
				if sb.is_dynamic {
					storage.motions_hot[d].linear_velocity = v.linear;
					storage.motions_hot[d].angular_velocity = v.angular;
				}
			}

			#[cfg(feature = "parallel")]
			if !work.worker_tail_ranges.is_empty() {
				let num_workers = work.worker_batches8.len().min(work.worker_bucket_ranges.len());
				let num_buckets = work.worker_tail_ranges.len();
				for b_idx in 0..num_buckets {
					for tid in 0..num_workers {
						let r = work.worker_bucket_ranges[tid][b_idx];
						writeback_contact_batches8_range(
							&work.worker_batches8[tid],
							r.b8_start..r.b8_end,
							manifolds,
							&mut out_impulse_events,
						);
					}
					let r0 = work.worker_bucket_ranges[0][b_idx];
					writeback_contact_batches4_range(
						&work.worker_batches4[0],
						r0.b4_start..r0.b4_end,
						manifolds,
						&mut out_impulse_events,
					);
					let (t_start, t_end) = work.worker_tail_ranges[b_idx];
					for pm in &work.tail_contacts[t_start..t_end] {
						writeback_contact_manifold_to_store(pm, manifolds, &mut out_impulse_events);
					}
				}
			} else if !work.bucket_batch_ranges.is_empty() {
				for r in &work.bucket_batch_ranges {
					writeback_contact_batches8_range(
						&work.batches8,
						r.b8_start..r.b8_end,
						manifolds,
						&mut out_impulse_events,
					);
					writeback_contact_batches4_range(
						&work.batches4,
						r.b4_start..r.b4_end,
						manifolds,
						&mut out_impulse_events,
					);
					for pm in &work.cached_contacts[r.tail_start..r.tail_end] {
						writeback_contact_manifold_to_store(pm, manifolds, &mut out_impulse_events);
					}
				}
			} else {
				for pm in &work.cached_contacts {
					writeback_contact_manifold_to_store(pm, manifolds, &mut out_impulse_events);
				}
			}

			#[cfg(not(feature = "parallel"))]
			if !work.bucket_batch_ranges.is_empty() {
				for r in &work.bucket_batch_ranges {
					writeback_contact_batches8_range(
						&work.batches8,
						r.b8_start..r.b8_end,
						manifolds,
						&mut out_impulse_events,
					);
					writeback_contact_batches4_range(
						&work.batches4,
						r.b4_start..r.b4_end,
						manifolds,
						&mut out_impulse_events,
					);
					for pm in &work.cached_contacts[r.tail_start..r.tail_end] {
						writeback_contact_manifold_to_store(pm, manifolds, &mut out_impulse_events);
					}
				}
			} else {
				for pm in &work.cached_contacts {
					writeback_contact_manifold_to_store(pm, manifolds, &mut out_impulse_events);
				}
			}

			for (jh, j) in &work.joints {
				if let Some(dst) = joints.get_mut(*jh) {
					*dst = j.clone();
				}
			}
			for ev in work.broken_events.drain(..) {
				if let Some(da) = storage.dense_index(ev.body_a) {
					storage.states[da].wake();
				}
				if let Some(db) = storage.dense_index(ev.body_b) {
					storage.states[db].wake();
				}
				out_break_events.push(ev);
			}
		}
		self.last_profile.velocity_writeback_ms += t_wb0.elapsed().as_secs_f64() * 1000.0;
	}

	pub(crate) fn solve_positions_ngs(
		&mut self,
		storage: &mut BodyStorage,
		manifolds: &ManifoldStore,
		delta_time: f32,
		position_iterations: usize,
		thread_count: usize,
	) {
		if position_iterations == 0 || (self.active_work_count == 0 && self.small_group_count == 0) {
			return;
		}

		let t_ngs0 = Instant::now();
		let group_count = self.small_group_count;
		let small_groups = &mut self.small_groups[..group_count];
		let active_works = &mut self.works[..self.active_work_count];
		let store_slice = manifolds.as_slice();
		let masses_cold = &storage.masses_cold;

		if group_count > 0 {
			#[cfg(feature = "parallel")]
			if thread_count > 1 && group_count >= 2 {
				let chunk = group_count.div_ceil(thread_count * 2).max(1);
				small_groups.par_chunks_mut(chunk).for_each(|gs| {
					for g in gs {
						Self::solve_small_group_positions_ngs(
							g,
							storage,
							masses_cold,
							store_slice,
							delta_time,
							position_iterations,
						);
					}
				});
			} else {
				for g in small_groups.iter_mut() {
					Self::solve_small_group_positions_ngs(
						g,
						storage,
						masses_cold,
						store_slice,
						delta_time,
						position_iterations,
					);
				}
			}
			#[cfg(not(feature = "parallel"))]
			for g in small_groups.iter_mut() {
				Self::solve_small_group_positions_ngs(
					g,
					storage,
					masses_cold,
					store_slice,
					delta_time,
					position_iterations,
				);
			}
		}

		#[cfg(feature = "parallel")]
		let parallel_islands = thread_count > 1
			&& active_works.len() > 1
			&& self.active_constraint_count >= SOLVER_MULTI_ISLAND_PAR_MIN_CONSTRAINTS;
		#[cfg(not(feature = "parallel"))]
		let parallel_islands = false;

		if !active_works.is_empty() {
			solve_islands_positions_ngs(
				active_works,
				storage,
				store_slice,
				delta_time,
				position_iterations,
				self.active_constraint_count,
				thread_count,
			);
		}
		self.last_profile.ngs_solve_ms += t_ngs0.elapsed().as_secs_f64() * 1000.0;

		let mut ngs_coloring_ms = 0.0_f64;
		for work in active_works.iter() {
			if parallel_islands {
				ngs_coloring_ms = ngs_coloring_ms.max(work.last_ngs_coloring_ms);
			} else {
				ngs_coloring_ms += work.last_ngs_coloring_ms;
			}
			self.last_profile.ngs_color_buckets += work.last_ngs_color_buckets;
		}
		self.last_profile.coloring_ms += ngs_coloring_ms;

		let t_wb0 = Instant::now();
		for g in small_groups.iter() {
			if !g.ngs_modified {
				continue;
			}
			for (sb, &(_, d)) in g.bodies.iter().zip(g.body_sources.iter()) {
				if sb.is_dynamic {
					storage.poses[d] = sb.pose;
					storage.masses_hot[d].inverse_inertia_tensor = sb.inv_inertia;
				}
			}
		}
		for work in active_works.iter() {
			if !work.ngs_modified {
				continue;
			}
			for (sb, &(_, d)) in work.bodies.iter().zip(work.body_sources.iter()) {
				if sb.is_dynamic {
					storage.poses[d] = sb.pose;
					storage.masses_hot[d].inverse_inertia_tensor = sb.inv_inertia;
				}
			}
		}
		self.last_profile.ngs_writeback_ms += t_wb0.elapsed().as_secs_f64() * 1000.0;
	}
}
