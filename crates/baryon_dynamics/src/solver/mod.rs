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
use types::{IslandWork, SolverBody};

/// Persistent solver workspace reused across steps to avoid steady-state heap allocations.
#[derive(Debug, Default)]
pub(crate) struct SolverWorkspace {
	body_to_island: SecondaryMap<BodyHandle, usize>,
	island_manifold_ids: Vec<Vec<(f32, usize)>>,
	island_joint_ids: Vec<Vec<JointHandle>>,
	works: Vec<IslandWork>,
	active_work_count: usize,
}

impl SolverWorkspace {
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
	}

	#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
	fn prepare_single_island_work(
		work: &mut IslandWork,
		ms_ids: &mut [(f32, usize)],
		js_ids: &[JointHandle],
		storage: &BodyStorage,
		manifolds: &ManifoldStore,
		joints: &SlotMap<JointHandle, Joint>,
		inner_threads: usize,
	) {
		work.clear_for_reuse();

		if ms_ids.len() > 1 {
			let meta_ref = &manifolds.meta;
			let cmp = |&(low_a, idx_a): &(f32, usize), &(low_b, idx_b): &(f32, usize)| {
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

		let local_map = &mut work.local_map;
		let body_sources = &mut work.body_sources;
		let mut get_or_add = |h: BodyHandle| -> Option<usize> {
			if let Some(&idx) = local_map.get(&h) {
				return Some(idx);
			}
			let d = storage.dense_index(h)?;
			let idx = body_sources.len();
			body_sources.push((h, d));
			local_map.insert(h, idx);
			Some(idx)
		};

		work.manifold_indices.reserve(ms_ids.len());
		work.manifold_store_indices.reserve(ms_ids.len());
		for &(_, store_idx) in ms_ids.iter() {
			let meta = manifolds.meta[store_idx];
			if let (Some(ia), Some(ib)) = (get_or_add(meta.body_a), get_or_add(meta.body_b))
				&& ia != ib
			{
				work.manifold_indices.push((ia, ib));
				work.manifold_store_indices.push(store_idx);
			}
		}

		work.joint_indices.reserve(js_ids.len());
		work.joints.reserve(js_ids.len());
		for &jh in js_ids {
			if let Some(j) = joints.get(jh)
				&& let (Some(ia), Some(ib)) = (get_or_add(j.common.body_a), get_or_add(j.common.body_b))
				&& ia != ib
			{
				work.joint_indices.push((ia, ib));
				work.joints.push((jh, j.clone()));
			}
		}

		#[cfg(feature = "parallel")]
		if inner_threads > 1 && work.body_sources.len() >= 64 {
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

	#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
	fn prepare_island_works(
		&mut self,
		storage: &BodyStorage,
		islands: &[Vec<BodyHandle>],
		manifolds: &ManifoldStore,
		joints: &SlotMap<JointHandle, Joint>,
		joint_handles: &[JointHandle],
		thread_count: usize,
	) {
		self.active_work_count = 0;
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
		for (store_idx, meta) in manifolds.meta.iter().enumerate() {
			if meta.is_trigger_pair {
				continue;
			}
			if let Some(&isl) = self
				.body_to_island
				.get(meta.body_a)
				.or_else(|| self.body_to_island.get(meta.body_b))
			{
				let ya = storage
					.dense_index(meta.body_a)
					.map_or(1e9, |d| storage.poses[d].position.y);
				let yb = storage
					.dense_index(meta.body_b)
					.map_or(1e9, |d| storage.poses[d].position.y);
				self.island_manifold_ids[isl].push((ya.min(yb), store_idx));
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
		for read in 0..islands.len() {
			if self.island_manifold_ids[read].is_empty() && self.island_joint_ids[read].is_empty() {
				continue;
			}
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

		#[cfg(feature = "parallel")]
		if thread_count > 1 && active_count > 1 {
			let inner_threads = if active_count >= thread_count {
				1
			} else {
				thread_count.div_ceil(active_count)
			};
			self.works[..active_count]
				.par_iter_mut()
				.zip(self.island_manifold_ids[..active_count].par_iter_mut())
				.zip(self.island_joint_ids[..active_count].par_iter())
				.for_each(|((work, ms_ids), js_ids)| {
					Self::prepare_single_island_work(work, ms_ids, js_ids, storage, manifolds, joints, inner_threads);
				});
			return;
		}

		for ((work, ms_ids), js_ids) in self.works[..active_count]
			.iter_mut()
			.zip(self.island_manifold_ids[..active_count].iter_mut())
			.zip(self.island_joint_ids[..active_count].iter())
		{
			Self::prepare_single_island_work(work, ms_ids, js_ids, storage, manifolds, joints, thread_count);
		}
	}

	#[allow(clippy::too_many_arguments)]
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
		self.prepare_island_works(storage, islands, manifolds, joints, joint_handles, thread_count);
		if self.active_work_count == 0 {
			return;
		}

		let active_works = &mut self.works[..self.active_work_count];
		let store_slice = manifolds.as_slice();
		#[cfg(feature = "parallel")]
		if thread_count > 1 && active_works.len() > 1 {
			let inner_threads = if active_works.len() >= thread_count {
				1
			} else {
				thread_count.div_ceil(active_works.len())
			};
			active_works.par_iter_mut().for_each(|work| {
				solve_single_island_velocities(work, store_slice, delta_time, velocity_iterations, inner_threads);
			});
		} else {
			for work in active_works.iter_mut() {
				solve_single_island_velocities(work, store_slice, delta_time, velocity_iterations, thread_count);
			}
		}
		#[cfg(not(feature = "parallel"))]
		for work in active_works.iter_mut() {
			solve_single_island_velocities(work, store_slice, delta_time, velocity_iterations, thread_count);
		}

		for work in active_works.iter_mut() {
			for sb in &work.bodies {
				if sb.is_dynamic
					&& let Some(d) = storage.dense_index(sb.handle)
				{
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

		let active_works = &mut self.works[..self.active_work_count];
		solve_islands_positions_ngs(
			active_works,
			storage,
			manifolds.as_slice(),
			delta_time,
			position_iterations,
			thread_count,
		);

		for work in active_works.iter() {
			for sb in &work.bodies {
				if sb.is_dynamic
					&& let Some(d) = storage.dense_index(sb.handle)
				{
					storage.poses[d] = sb.pose;
					storage.masses[d].inverse_inertia_tensor = sb.inv_inertia;
				}
			}
		}
	}
}
