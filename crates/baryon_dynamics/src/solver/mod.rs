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
use baryon_core::{BodyHandle, JointHandle};
use baryon_math::Vec3;
use island_ngs::solve_islands_positions_ngs;
use island_velocity::solve_single_island_velocities;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use slotmap::{SecondaryMap, SlotMap};
use std::time::Instant;
pub use types::SolverProfile;
use types::{IslandWork, SolverBody};

#[cfg(feature = "parallel")]
const SOLVER_MULTI_ISLAND_PAR_MIN_CONSTRAINTS: usize = 64;
#[cfg(feature = "parallel")]
const SOLVER_BODY_SYNC_PAR_THRESHOLD: usize = 512;

/// Persistent solver workspace reused across steps to avoid steady-state heap allocations.
#[derive(Debug, Default)]
pub(crate) struct SolverWorkspace {
	body_to_island: SecondaryMap<BodyHandle, usize>,
	island_manifold_ids: Vec<Vec<(f32, usize, usize, usize)>>,
	island_joint_ids: Vec<Vec<JointHandle>>,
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
		self.body_to_island.clear();
		for v in &mut self.island_manifold_ids {
			v.clear();
		}
		for v in &mut self.island_joint_ids {
			v.clear();
		}
		for w in &mut self.works {
			w.clear_for_reuse();
		}
		self.active_work_count = 0;
		self.active_constraint_count = 0;
		self.last_profile = SolverProfile::default();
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

		if ms_ids.len() > 1 {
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
			ms_ids.sort_by(cmp);
		}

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
					SolverBody::from_components(
						h,
						&storage.poses[d],
						&storage.motions[d],
						&storage.masses[d],
						&storage.materials[d],
						&storage.states[d],
					)
				})
				.collect_into_vec(&mut work.bodies);
			return;
		}

		work.bodies.reserve(work.body_sources.len());
		for &(h, d) in &work.body_sources {
			work.bodies.push(SolverBody::from_components(
				h,
				&storage.poses[d],
				&storage.motions[d],
				&storage.masses[d],
				&storage.materials[d],
				&storage.states[d],
			));
		}
	}

	fn bucket_island_constraints(
		&mut self,
		storage: &BodyStorage,
		islands: &[Vec<BodyHandle>],
		manifolds: &ManifoldStore,
		joints: &SlotMap<JointHandle, Joint>,
		joint_handles: &[JointHandle],
	) {
		self.active_work_count = 0;
		self.active_constraint_count = 0;
		if islands.is_empty() {
			return;
		}

		self.body_to_island.clear();
		for (isl_idx, island) in islands.iter().enumerate() {
			for &h in island {
				self.body_to_island.insert(h, isl_idx);
			}
		}

		if self.island_manifold_ids.len() < islands.len() {
			self.island_manifold_ids.resize_with(islands.len(), Vec::new);
		}
		for v in &mut self.island_manifold_ids[..islands.len()] {
			v.clear();
		}
		for (store_idx, meta) in manifolds.active_meta().iter().enumerate() {
			if meta.is_trigger_pair {
				continue;
			}
			if let Some(&isl) = self
				.body_to_island
				.get(meta.body_a)
				.or_else(|| self.body_to_island.get(meta.body_b))
				&& let (Some(da), Some(db)) = (
					storage.dense_index(meta.body_a),
					storage.dense_index(meta.body_b),
				) {
				let ya = storage.poses[da].position.y;
				let yb = storage.poses[db].position.y;
				self.island_manifold_ids[isl].push((ya.min(yb), store_idx, da, db));
			}
		}

		if self.island_joint_ids.len() < islands.len() {
			self.island_joint_ids.resize_with(islands.len(), Vec::new);
		}
		for v in &mut self.island_joint_ids[..islands.len()] {
			v.clear();
		}
		for &jh in joint_handles {
			let Some(joint) = joints.get(jh) else {
				continue;
			};
			if !joint.common.is_enabled || joint.common.is_broken {
				continue;
			}
			if let Some(&isl) = self
				.body_to_island
				.get(joint.common.body_a)
				.or_else(|| self.body_to_island.get(joint.common.body_b))
			{
				self.island_joint_ids[isl].push(jh);
			}
		}

		// Compact active islands in-place while preserving exact ascending island order.
		let mut active_count = 0usize;
		let mut total_constraints = 0usize;
		for read in 0..islands.len() {
			let mc = self.island_manifold_ids[read].len();
			let jc = self.island_joint_ids[read].len();
			if mc == 0 && jc == 0 {
				continue;
			}
			total_constraints += mc + jc;
			if active_count != read {
				self.island_manifold_ids.swap(active_count, read);
				self.island_joint_ids.swap(active_count, read);
			}
			active_count += 1;
		}
		if active_count == 0 {
			return;
		}

		if self.works.len() < active_count {
			self.works.resize_with(active_count, IslandWork::default);
		}
		self.active_work_count = active_count;
		self.active_constraint_count = total_constraints;
	}

	#[allow(clippy::too_many_arguments)]
	#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
	pub(crate) fn solve_velocities(
		&mut self,
		storage: &mut BodyStorage,
		islands: &[Vec<BodyHandle>],
		manifolds: &mut ManifoldStore,
		joints: &mut SlotMap<JointHandle, Joint>,
		joint_handles: &[JointHandle],
		delta_time: f32,
		velocity_iterations: usize,
		thread_count: usize,
		out_break_events: &mut Vec<JointBreakEvent>,
		out_impulse_events: &mut Vec<ContactImpulseEvent>,
	) {
		let t_prep0 = Instant::now();
		self.bucket_island_constraints(storage, islands, manifolds, joints, joint_handles);
		self.last_profile.prepare_ms += t_prep0.elapsed().as_secs_f64() * 1000.0;
		if self.active_work_count == 0 {
			return;
		}

		let t_vel0 = Instant::now();
		let active_count = self.active_work_count;
		let active_works = &mut self.works[..active_count];
		let m_ids = &mut self.island_manifold_ids[..active_count];
		let j_ids = &self.island_joint_ids[..active_count];
		let parallel_islands;
		{
			let manifolds_ref: &ManifoldStore = manifolds;
			let store_slice = manifolds_ref.as_slice();
			let joints_ref: &SlotMap<JointHandle, Joint> = joints;
			#[cfg(feature = "parallel")]
			{
				parallel_islands = thread_count > 1
					&& active_works.len() > 1
					&& self.active_constraint_count >= SOLVER_MULTI_ISLAND_PAR_MIN_CONSTRAINTS;
				if parallel_islands {
					if active_works.len() >= thread_count * 2 {
						let chunk = active_works.len().div_ceil(thread_count * 2).max(1);
						active_works
							.par_chunks_mut(chunk)
							.zip(m_ids.par_chunks_mut(chunk))
							.zip(j_ids.par_chunks(chunk))
							.for_each(|((w_batch, m_batch), j_batch)| {
								for ((work, ms_ids), js_ids) in
									w_batch.iter_mut().zip(m_batch.iter_mut()).zip(j_batch.iter())
								{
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
									);
								}
							});
					} else {
						let inner_threads = thread_count.div_ceil(active_count);
						active_works
							.par_iter_mut()
							.zip(m_ids.par_iter_mut())
							.zip(j_ids.par_iter())
							.for_each(|((work, ms_ids), js_ids)| {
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
								);
							});
					}
				} else {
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
					solve_single_island_velocities(work, store_slice, delta_time, velocity_iterations, thread_count);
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
		for work in active_works.iter_mut() {
			for (sb, &(_, d)) in work.bodies.iter().zip(work.body_sources.iter()) {
				if sb.is_dynamic {
					storage.motions[d].linear_velocity = sb.linear_velocity;
					storage.motions[d].angular_velocity = sb.angular_velocity;
				}
			}
			for pm in &work.cached_contacts {
				let dst = manifolds.manifold_at_mut(pm.store_idx);
				let mut total_normal_impulse = 0.0_f32;
				let mut max_point_impulse = 0.0_f32;
				let mut impact_point = Vec3::ZERO;
				for (d, s) in dst.contacts[..dst.contact_count]
					.iter_mut()
					.zip(pm.points[..pm.contact_count].iter())
				{
					d.normal_impulse = s.normal_impulse;
					d.tangent_impulse1 = s.tangent_impulse1;
					d.tangent_impulse2 = s.tangent_impulse2;
					d.velocity_bias = s.velocity_bias;
					d.split_impulse = 0.0;
					total_normal_impulse += s.normal_impulse;
					if s.normal_impulse > max_point_impulse {
						max_point_impulse = s.normal_impulse;
						impact_point = d.world_position;
					}
				}
				if total_normal_impulse > 0.0 {
					out_impulse_events.push(ContactImpulseEvent {
						body_a: dst.body_a,
						body_b: dst.body_b,
						total_normal_impulse,
						max_point_impulse,
						impact_point,
						normal: dst.normal,
					});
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
		if position_iterations == 0 || self.active_work_count == 0 {
			return;
		}

		let t_ngs0 = Instant::now();
		let active_works = &mut self.works[..self.active_work_count];
		#[cfg(feature = "parallel")]
		let parallel_islands = thread_count > 1
			&& active_works.len() > 1
			&& self.active_constraint_count >= SOLVER_MULTI_ISLAND_PAR_MIN_CONSTRAINTS;
		#[cfg(not(feature = "parallel"))]
		let parallel_islands = false;
		solve_islands_positions_ngs(
			active_works,
			storage,
			manifolds.as_slice(),
			delta_time,
			position_iterations,
			self.active_constraint_count,
			thread_count,
		);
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
		for work in active_works.iter() {
			if !work.ngs_modified {
				continue;
			}
			for (sb, &(_, d)) in work.bodies.iter().zip(work.body_sources.iter()) {
				if sb.is_dynamic {
					storage.poses[d] = sb.pose;
					storage.masses[d].inverse_inertia_tensor = sb.inv_inertia;
				}
			}
		}
		self.last_profile.ngs_writeback_ms += t_wb0.elapsed().as_secs_f64() * 1000.0;
	}
}
