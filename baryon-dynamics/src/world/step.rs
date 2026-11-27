use super::{PhysicsWorld, StepProfile};
use crate::collision_system::{
    apply_ccd_pass_ecs, step_collision_detection_ecs, sync_bvh_for_queries_ecs,
    sync_dirty_entities_ecs, update_broadphase_ecs,
};
use crate::hierarchy::step_hierarchy_ecs;
use crate::integrator::{integrate_positions_ecs, integrate_velocities_ecs};
use crate::island::update_sleep_ecs;
use crate::joint::JointBreakEvent;
use crate::solver::{solve_island_positions_ngs_ecs, solve_island_velocities_ecs};
use crate::systems::PhysicsTimeStep;
use baryon_collision::CollisionEvent;
use baryon_core::{BodyHandle, BodyState, BodyType, JointHandle};
use std::time::Instant;

impl PhysicsWorld {
    // ==================== Simulation Stepping ====================

    pub fn step(&mut self, delta_time: f32) {
        if !delta_time.is_finite() || delta_time <= 0.0 {
            return;
        }
        self.invalidate_body_cache();
        self.last_collision_events.clear();
        self.last_joint_break_events.clear();
        self.ecs.update_events::<CollisionEvent>();
        self.ecs.update_events::<JointBreakEvent>();
        self.accumulator += delta_time;

        let settings = self.settings().clone();
        let acceleration_field = self.acceleration_field();
        let fixed_dt = settings.fixed_time_step;
        if self.accumulator < fixed_dt {
            return;
        }
        let t_step_start = Instant::now();
        let mut profile = StepProfile::default();
        self.ecs.insert_resource(profile);
        let mut sub_steps_left = settings.max_sub_steps;

        while self.accumulator >= fixed_dt && sub_steps_left > 0 {
            sub_steps_left -= 1;
            let num_sub = if settings.enable_substepping && settings.substep_count > 1 {
                settings.substep_count
            } else {
                1
            };
            let sub_dt = fixed_dt / (num_sub as f32);
            self.ecs.insert_resource(PhysicsTimeStep(sub_dt));

            for sub in 0..num_sub {
                let mut ordered_handles: Vec<BodyHandle> = self.handle_to_entity.keys().collect();
                ordered_handles.sort_unstable();
                let mut joint_handles: Vec<JointHandle> = self.joints.keys().collect();
                joint_handles.sort_unstable();

                // 1. Velocity integration (zero-copy over aligned ECS SoA slices).
                let t0 = Instant::now();
                integrate_velocities_ecs(
                    &mut self.ecs,
                    &ordered_handles,
                    &self.handle_to_entity,
                    acceleration_field,
                    settings.enable_gyroscopic_torque,
                    sub_dt,
                    settings.thread_count,
                );
                profile.integrator_ms += t0.elapsed().as_secs_f64() * 1000.0;

                // 1b. Continuous collision detection.
                let t_ccd0 = Instant::now();
                sync_dirty_entities_ecs(
                    &mut self.ecs,
                    &self.handle_to_entity,
                    &ordered_handles,
                    &mut self.bvh,
                );
                apply_ccd_pass_ecs(
                    &mut self.ecs,
                    &self.handle_to_entity,
                    &ordered_handles,
                    &self.bvh,
                    acceleration_field,
                    sub_dt,
                    self.contact_filter.as_deref(),
                );
                profile.ccd_ms += t_ccd0.elapsed().as_secs_f64() * 1000.0;

                // 2. Broadphase update & candidate pair collection.
                let t_bp0 = Instant::now();
                let expansion = settings.broad_phase_velocity_expansion.max(sub_dt);
                let mut pairs = update_broadphase_ecs(
                    &mut self.ecs,
                    &self.handle_to_entity,
                    &ordered_handles,
                    &mut self.bvh,
                    expansion,
                    settings.thread_count,
                );
                // Filter out pairs linked by an active non-broken joint with `collide_connected == false`.
                if !self.joints.is_empty() {
                    pairs.retain(|pair| {
                        let Some(jlist) = self.body_to_joints.get(pair.0) else {
                            return true;
                        };
                        for &jh in jlist {
                            if let Some(j) = self.joints.get(jh) {
                                if j.common.is_enabled
                                    && !j.common.is_broken
                                    && !j.common.collide_connected
                                    && ((j.common.body_a == pair.0 && j.common.body_b == pair.1)
                                        || (j.common.body_a == pair.1 && j.common.body_b == pair.0))
                                {
                                    return false;
                                }
                            }
                        }
                        true
                    });
                }
                profile.broadphase_ms += t_bp0.elapsed().as_secs_f64() * 1000.0;
                profile.broadphase_pair_count = pairs.len();

                // 3. Narrowphase & manifold lifecycle.
                let t_np0 = Instant::now();
                let (new_manifolds, col_events) = step_collision_detection_ecs(
                    &mut self.ecs,
                    &self.handle_to_entity,
                    &pairs,
                    &self.manifolds,
                    sub_dt,
                    settings.enable_speculative_contacts,
                    settings.max_speculative_distance,
                    settings.thread_count,
                    self.contact_filter.as_deref(),
                    self.contact_modify.as_deref(),
                );
                self.manifolds = new_manifolds;
                for ev in col_events {
                    self.ecs.send_event(ev.clone());
                    self.last_collision_events.push(ev);
                }
                profile.narrowphase_ms += t_np0.elapsed().as_secs_f64() * 1000.0;

                // 4. Island construction.
                let t_isl0 = Instant::now();
                let dynamic_handles: Vec<BodyHandle> =
                    if let Some(states) = self.ecs.sparse_set::<BodyState>() {
                        ordered_handles
                            .iter()
                            .copied()
                            .filter(|&h| {
                                self.handle_to_entity
                                    .get(h)
                                    .and_then(|&e| states.get(e))
                                    .is_some_and(|s| s.body_type == BodyType::Dynamic)
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                let islands = self.island_builder.build_islands_ecs(
                    &mut self.ecs,
                    &self.handle_to_entity,
                    &dynamic_handles,
                    &self.manifolds,
                    &self.joints,
                    &joint_handles,
                );
                profile.island_ms += t_isl0.elapsed().as_secs_f64() * 1000.0;
                profile.island_count = islands.len();

                // 5. Velocity constraint solver (warm-start, 2x2 Block LCP, relaxation, PCG).
                let t_sol0 = Instant::now();
                let break_events = solve_island_velocities_ecs(
                    &mut self.ecs,
                    &self.handle_to_entity,
                    &islands,
                    &mut self.manifolds,
                    &mut self.joints,
                    &joint_handles,
                    sub_dt,
                    settings.velocity_iterations,
                    settings.thread_count,
                );
                for ev in break_events {
                    self.ecs.send_event(ev);
                    self.last_joint_break_events.push(ev);
                }
                profile.solver_ms += t_sol0.elapsed().as_secs_f64() * 1000.0;

                // 6. Position integration (zero-copy over aligned ECS SoA slices).
                let t_pos0 = Instant::now();
                integrate_positions_ecs(
                    &mut self.ecs,
                    &ordered_handles,
                    &self.handle_to_entity,
                    sub_dt,
                    settings.thread_count,
                );
                profile.integrator_ms += t_pos0.elapsed().as_secs_f64() * 1000.0;

                // 6b. Post-integration Non-Linear Gauss-Seidel (NGS) & Newton-PCG pose projection.
                let t_ngs0 = Instant::now();
                solve_island_positions_ngs_ecs(
                    &mut self.ecs,
                    &self.handle_to_entity,
                    &islands,
                    &self.manifolds,
                    &self.joints,
                    &joint_handles,
                    sub_dt,
                    settings.position_iterations,
                    settings.thread_count,
                );
                profile.solver_ms += t_ngs0.elapsed().as_secs_f64() * 1000.0;

                // 6c. Sleep state update.
                if settings.enable_sleeping && sub == num_sub - 1 {
                    update_sleep_ecs(
                        &mut self.ecs,
                        &self.handle_to_entity,
                        &islands,
                        &self.manifolds,
                        &self.joints,
                        &joint_handles,
                        fixed_dt,
                        settings.sleep_linear_threshold,
                        settings.sleep_angular_threshold,
                        settings.time_to_sleep,
                    );
                }

                // 7. Parent-child hierarchy propagation & BVH sync for read-only `&self` queries.
                step_hierarchy_ecs(&mut self.ecs, &self.handle_to_entity, &ordered_handles);
                sync_dirty_entities_ecs(
                    &mut self.ecs,
                    &self.handle_to_entity,
                    &ordered_handles,
                    &mut self.bvh,
                );
                sync_bvh_for_queries_ecs(
                    &mut self.ecs,
                    &self.handle_to_entity,
                    &ordered_handles,
                    &mut self.bvh,
                    settings.thread_count,
                );
            }

            self.accumulator -= fixed_dt;
        }

        self.ecs.insert_resource(PhysicsTimeStep(fixed_dt));
        if sub_steps_left == 0 {
            self.accumulator = 0.0;
        }

        profile.manifold_count = self.manifolds.len();
        profile.contact_count = self.manifolds.values().map(|m| m.contact_count).sum();
        profile.total_ms = t_step_start.elapsed().as_secs_f64() * 1000.0;
        self.ecs.insert_resource(profile);
    }
}
