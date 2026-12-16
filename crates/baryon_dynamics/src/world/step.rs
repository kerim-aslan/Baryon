// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{PhysicsWorld, StepProfile};
use crate::collision_system::{
	BroadphaseConfig, apply_ccd_pass_candidates, collect_broadphase_pairs, collect_ccd_candidates,
	prepare_broadphase_dynamic, refresh_broadphase_ccd_bodies, step_collision_detection, sync_dirty_bodies,
	update_broadphase,
};
use crate::hierarchy::step_hierarchy;
use crate::integrator::{integrate_positions, integrate_velocities};
use baryon_core::BodyType;
use std::sync::PoisonError;
use std::time::Instant;

impl PhysicsWorld {
	pub(crate) fn refresh_handle_caches(&mut self) {
		if self.ordered_handles_dirty {
			self.ordered_handles.clear();
			self.ordered_handles.extend(self.storage.handles.iter().copied());
			self.ordered_handles.sort_unstable();
			self.ordered_handles_dirty = false;
			self.dynamic_handles_dirty = true;
		}
		if self.dynamic_handles_dirty {
			self.dynamic_handles.clear();
			self.dynamic_dense.clear();
			self.non_static_handles.clear();
			self.non_static_dense.clear();
			for &h in &self.ordered_handles {
				if let Some(d) = self.storage.dense_index(h) {
					let bt = self.storage.states[d].body_type;
					if bt == BodyType::Dynamic {
						self.dynamic_handles.push(h);
						self.dynamic_dense.push(d);
						self.non_static_handles.push(h);
						self.non_static_dense.push(d);
					} else if bt != BodyType::Static {
						self.non_static_handles.push(h);
						self.non_static_dense.push(d);
					}
				}
			}
			self.broadphase_workspace.rebuild_slot_map(&self.non_static_handles);
			self.dynamic_handles_dirty = false;
		}
		if self.joint_handles_dirty {
			self.joint_handles.clear();
			self.joint_handles.extend(self.joints.keys());
			self.joint_handles.sort_unstable();
			self.joint_handles_dirty = false;
		}
	}

	/// Advances the physics simulation by `delta_time` seconds using a fixed-timestep accumulator.
	pub fn step(&mut self, delta_time: f32) {
		if !delta_time.is_finite() || delta_time <= 0.0 {
			return;
		}
		self.last_collision_events.clear();
		self.last_joint_break_events.clear();
		self.last_contact_impulse_events.clear();
		self.scratch_arena.reset();
		self.accumulator += delta_time;

		let settings = self.settings;
		let fixed_dt = settings.fixed_time_step;
		if self.accumulator < fixed_dt {
			return;
		}
		let t_step_start = Instant::now();
		self.solver_workspace.reset_step_profile();
		self.refresh_handle_caches();

		#[cfg(feature = "parallel")]
		if settings.thread_count > 1 {
			let needs_rebuild = match self.thread_pool {
				Some((n, _)) => n != settings.thread_count,
				None => true,
			};
			if needs_rebuild {
				self.thread_pool = rayon::ThreadPoolBuilder::new()
					.num_threads(settings.thread_count)
					.build()
					.ok()
					.map(|pool| (settings.thread_count, pool));
			}
			if let Some((n, pool)) = self.thread_pool.take() {
				pool.install(|| self.run_substeps(fixed_dt, t_step_start));
				self.thread_pool = Some((n, pool));
				return;
			}
		}

		self.run_substeps(fixed_dt, t_step_start);
	}

	#[allow(clippy::too_many_lines)]
	fn run_substeps(&mut self, fixed_dt: f32, t_step_start: Instant) {
		let settings = self.settings;
		let acceleration_field = self.acceleration_field;
		let mut profile = StepProfile::default();
		let mut sub_steps_left = settings.max_sub_steps;

		while self.accumulator >= fixed_dt && sub_steps_left > 0 {
			sub_steps_left -= 1;
			let num_sub = if settings.substepping_enabled() && settings.substep_count > 1 {
				settings.substep_count as usize
			} else {
				1
			};
			let sub_dt = fixed_dt / (num_sub as f32);

			for sub in 0..num_sub {
				let elapsed_ms = |t: Instant| t.elapsed().as_secs_f64() * 1000.0;

				// 1. Velocity integration directly over aligned SoA columns.
				let t0 = Instant::now();
				integrate_velocities(
					&mut self.storage,
					acceleration_field,
					settings.gyroscopic_torque_enabled(),
					sub == num_sub - 1,
					sub_dt,
					settings.thread_count,
				);
				profile.integrator_ms += elapsed_ms(t0);

				// 1b. Continuous collision detection.
				let t_ccd0 = Instant::now();
				let expansion = settings.broad_phase_velocity_expansion.max(sub_dt);
				if self.has_dirty_aabbs {
					self.broadphase_workspace.invalidate_static_meta();
					let dyn_empty = {
						let dynamic_bvh = self.dynamic_bvh.get_mut().unwrap_or_else(PoisonError::into_inner);
						sync_dirty_bodies(
							&mut self.storage,
							&self.ordered_handles,
							&mut self.static_bvh,
							dynamic_bvh,
						);
						dynamic_bvh.is_empty()
					};
					*self.dynamic_bvh_empty.get_mut() = dyn_empty;
					self.has_dirty_aabbs = false;
				}
				let bp_config = BroadphaseConfig {
					velocity_expansion: expansion,
					sub_dt,
					enable_speculative: settings.speculative_contacts_enabled(),
					max_speculative_distance: settings.max_speculative_distance,
					thread_count: settings.thread_count,
				};
				let mut broadphase_prepared = false;
				let did_ccd = if collect_ccd_candidates(
					&self.storage,
					&self.dynamic_handles,
					sub_dt,
					&mut self.scratch_arena.ccd_candidates,
				) {
					let dyn_empty = {
						let dynamic_bvh = self.dynamic_bvh.get_mut().unwrap_or_else(PoisonError::into_inner);
						prepare_broadphase_dynamic(
							&mut self.storage,
							&self.non_static_handles,
							dynamic_bvh,
							&mut self.broadphase_workspace,
							bp_config,
						);
						dynamic_bvh.is_empty()
					};
					*self.dynamic_bvh_empty.get_mut() = dyn_empty;
					*self.bvh_query_dirty.get_mut() = false;
					broadphase_prepared = true;
					let dynamic_bvh = self.dynamic_bvh.get_mut().unwrap_or_else(PoisonError::into_inner);
					apply_ccd_pass_candidates(
						&mut self.storage,
						&self.static_bvh,
						dynamic_bvh,
						&self.joints,
						&self.body_to_joints,
						acceleration_field,
						sub_dt,
						self.contact_filter.as_deref(),
						settings.thread_count,
						&self.scratch_arena.ccd_candidates,
						&mut self.scratch_arena.ccd_updates,
						&mut self.scratch_arena.ccd_update_chunks,
					)
				} else {
					false
				};
				profile.ccd_ms += elapsed_ms(t_ccd0);

				// 2. Broadphase update & candidate pair collection.
				let t_bp0 = Instant::now();
				let dyn_empty = {
					let dynamic_bvh = self.dynamic_bvh.get_mut().unwrap_or_else(PoisonError::into_inner);
					if broadphase_prepared {
						if did_ccd {
							refresh_broadphase_ccd_bodies(
								&mut self.storage,
								&self.non_static_handles,
								&self.scratch_arena.ccd_candidates,
								dynamic_bvh,
								&mut self.broadphase_workspace,
								bp_config,
							);
						}
						collect_broadphase_pairs(
							&self.storage,
							&self.non_static_handles,
							&self.static_bvh,
							dynamic_bvh,
							&mut self.broadphase_workspace,
							settings.thread_count,
						);
						dynamic_bvh.is_empty()
					} else {
						update_broadphase(
							&mut self.storage,
							&self.non_static_handles,
							&self.static_bvh,
							dynamic_bvh,
							&mut self.broadphase_workspace,
							bp_config,
						);
						dynamic_bvh.is_empty()
					}
				};
				*self.dynamic_bvh_empty.get_mut() = dyn_empty;
				*self.bvh_query_dirty.get_mut() = false;
				if !self.joints.is_empty() {
					let body_to_joints = &self.body_to_joints;
					let joints = &self.joints;
					self.broadphase_workspace.pairs_mut().retain(|pair| {
						let Some(jlist) = body_to_joints.get(pair.0) else {
							return true;
						};
						for &jh in jlist {
							if let Some(j) = joints.get(jh)
								&& j.common.is_enabled
								&& !j.common.is_broken
								&& !j.common.collide_connected
								&& ((j.common.body_a == pair.0 && j.common.body_b == pair.1)
									|| (j.common.body_a == pair.1 && j.common.body_b == pair.0))
							{
								return false;
							}
						}
						true
					});
				}
				profile.broadphase_ms += elapsed_ms(t_bp0);
				profile.broadphase_pair_count = self.broadphase_workspace.pairs().len();

				// 3. Narrowphase & manifold lifecycle.
				let t_np0 = Instant::now();
				step_collision_detection(
					&mut self.storage,
					self.broadphase_workspace.pairs(),
					&mut self.manifolds,
					sub_dt,
					settings.speculative_contacts_enabled(),
					settings.max_speculative_distance,
					settings.thread_count,
					self.contact_filter.as_deref(),
					self.contact_modify.as_deref(),
					&mut self.scratch_arena.narrowphase_slots,
					&mut self.scratch_arena.narrowphase_slot_chunks,
					&mut self.scratch_arena.narrowphase_exits,
					&self.non_static_handles,
					&self.non_static_dense,
					&mut self.last_collision_events,
				);
				profile.narrowphase_ms += elapsed_ms(t_np0);

				// 4. Island construction.
				let t_isl0 = Instant::now();
				let island_count = self.island_builder.build_islands(
					&mut self.storage,
					&self.dynamic_handles,
					&self.dynamic_dense,
					&mut self.manifolds,
					&self.joints,
					&self.joint_handles,
				);
				profile.island_ms += elapsed_ms(t_isl0);
				profile.island_count = island_count;

				// 5. Velocity constraint solver.
				let t_sol0 = Instant::now();
				let impulse_events = self
					.collect_contact_impulse_events
					.then_some(&mut self.last_contact_impulse_events);
				self.solver_workspace.solve_velocities(
					&mut self.storage,
					island_count,
					&self.island_builder.dense_to_island,
					&mut self.manifolds,
					&mut self.joints,
					&self.joint_handles,
					sub_dt,
					settings.velocity_iterations,
					settings.thread_count,
					&mut self.last_joint_break_events,
					impulse_events,
				);
				profile.solver_ms += elapsed_ms(t_sol0);

				// 6. Position integration.
				let t_pos0 = Instant::now();
				integrate_positions(&mut self.storage, sub_dt, settings.thread_count);
				profile.integrator_ms += elapsed_ms(t_pos0);

				// 6b. Post-integration NGS & Newton-PCG pose projection.
				let t_ngs0 = Instant::now();
				self.solver_workspace.solve_positions_ngs(
					&mut self.storage,
					&self.manifolds,
					sub_dt,
					settings.position_iterations,
					settings.thread_count,
				);
				profile.solver_ms += elapsed_ms(t_ngs0);

				// 6c. Sleep state update.
				if settings.sleeping_enabled() && sub == num_sub - 1 {
					self.island_builder.update_sleep(
						&mut self.storage,
						&self.manifolds,
						&self.joints,
						&self.joint_handles,
						acceleration_field,
						fixed_dt,
						settings.sleep_linear_threshold,
						settings.sleep_angular_threshold,
						settings.time_to_sleep,
					);
				}

				// 7. Parent-child hierarchy propagation & deferred BVH query sync.
				let did_hierarchy = step_hierarchy(&mut self.storage, &self.ordered_handles);
				if did_hierarchy || (sub + 1 < num_sub && did_ccd) {
					let t_sync0 = Instant::now();
					let dynamic_bvh = self.dynamic_bvh.get_mut().unwrap_or_else(PoisonError::into_inner);
					sync_dirty_bodies(
						&mut self.storage,
						&self.ordered_handles,
						&mut self.static_bvh,
						dynamic_bvh,
					);
					if sub + 1 == num_sub {
						self.has_dirty_aabbs = false;
					}
					profile.broadphase_ms += elapsed_ms(t_sync0);
				}
				*self.bvh_query_dirty.get_mut() = true;
			}

			self.accumulator -= fixed_dt;
		}

		if sub_steps_left == 0 {
			self.accumulator = 0.0;
		}

		profile.manifold_count = self.manifolds.len();
		profile.contact_count = self.manifolds.total_contact_count();
		profile.total_ms = t_step_start.elapsed().as_secs_f64() * 1000.0;
		self.last_step_profile = profile;
	}
}
