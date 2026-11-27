use crate::body::BodyRecord;
use baryon_core::{
    integrate_quat_delta, BodyHandle, BodyState, BodyType, LockAxis, MassProps, Motion, Pose,
};
use baryon_ecs::{Entity, World as EcsWorld};
use glam::Vec3;
use rayon::prelude::*;
use slotmap::SlotMap;

const PARALLEL_THRESHOLD: usize = 2048;
const MIN_PARALLEL_CHUNK_SIZE: usize = 1024;

/// Advances rotational velocity under Euler's free-body equations using `f64` RK4
/// with monotone rotational kinetic-energy projection (no artificial energy growth).
fn step_gyroscopic_rk4(pose: Pose, motion: &mut Motion, mass_props: &MassProps, dt: f32) {
    let qd = pose.orientation.as_dquat().normalize();
    let w_body = qd.conjugate() * motion.angular_velocity.as_dvec3();
    if w_body.length_squared() <= 1e-12 {
        return;
    }
    let local_i = mass_props.local_inertia_tensor.as_dmat3();
    let inv_local_i = mass_props.inverse_local_inertia_tensor.as_dmat3();
    let dt64 = dt as f64;
    let compute_deriv = |w: glam::DVec3| -> glam::DVec3 {
        let iw = local_i * w;
        inv_local_i * iw.cross(w)
    };
    let k1 = compute_deriv(w_body);
    let k2 = compute_deriv(w_body + k1 * (0.5 * dt64));
    let k3 = compute_deriv(w_body + k2 * (0.5 * dt64));
    let k4 = compute_deriv(w_body + k3 * dt64);
    let mut w_new = w_body + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt64 / 6.0);

    let e_old = 0.5 * w_body.dot(local_i * w_body);
    let e_new = 0.5 * w_new.dot(local_i * w_new);
    if e_new > e_old && e_new > 1e-16 {
        w_new *= (e_old / e_new).sqrt();
    }
    let mut w_world_f32 = (qd * w_new).as_vec3();
    let wb_f32 = qd.conjugate() * w_world_f32.as_dvec3();
    let e_f32 = 0.5 * wb_f32.dot(local_i * wb_f32);
    if e_f32 > e_old && e_f32 > 1e-16 {
        w_world_f32 *= ((e_old / e_f32).sqrt() as f32) * (1.0 - f32::EPSILON);
    }
    motion.angular_velocity = w_world_f32;
}

#[inline]
fn integrate_velocity_one_soa(
    pose: &Pose,
    motion: &mut Motion,
    mass_props: &MassProps,
    state: &BodyState,
    acceleration_field: Vec3,
    enable_gyroscopic_torque: bool,
    dt: f32,
) {
    if state.body_type != BodyType::Dynamic || state.is_sleeping {
        return;
    }

    let lin_damp = 1.0 / (1.0 + motion.linear_damping * dt);
    motion.linear_velocity *= lin_damp;
    let linear_acc =
        acceleration_field * motion.gravity_scale + motion.external_force * mass_props.inverse_mass;
    motion.linear_velocity += linear_acc * dt;

    let locked = state.locked_axes;
    if locked.contains(LockAxis::LINEAR_X) {
        motion.linear_velocity.x = 0.0;
    }
    if locked.contains(LockAxis::LINEAR_Y) {
        motion.linear_velocity.y = 0.0;
    }
    if locked.contains(LockAxis::LINEAR_Z) {
        motion.linear_velocity.z = 0.0;
    }

    let ang_damp = 1.0 / (1.0 + motion.angular_damping * dt);
    motion.angular_velocity *= ang_damp;
    let angular_acc = mass_props.inverse_inertia_tensor * motion.external_torque;
    motion.angular_velocity += angular_acc * dt;

    if enable_gyroscopic_torque || state.use_gyroscopic_torque {
        step_gyroscopic_rk4(*pose, motion, mass_props, dt);
    }

    if locked.contains(LockAxis::ANGULAR_X) {
        motion.angular_velocity.x = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Y) {
        motion.angular_velocity.y = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Z) {
        motion.angular_velocity.z = 0.0;
    }

    motion.external_force = Vec3::ZERO;
    motion.external_torque = Vec3::ZERO;
}

#[inline]
fn integrate_position_one_soa(
    pose: &mut Pose,
    motion: &Motion,
    mass_props: &mut MassProps,
    state: &mut BodyState,
    dt: f32,
) {
    if state.body_type == BodyType::Static || state.is_sleeping {
        state.ccd_integrated = false;
        return;
    }
    if state.ccd_integrated {
        state.ccd_integrated = false;
        return;
    }

    let locked = state.locked_axes;
    let mut eff_lin = motion.linear_velocity;
    if locked.contains(LockAxis::LINEAR_X) {
        eff_lin.x = 0.0;
    }
    if locked.contains(LockAxis::LINEAR_Y) {
        eff_lin.y = 0.0;
    }
    if locked.contains(LockAxis::LINEAR_Z) {
        eff_lin.z = 0.0;
    }
    pose.position += eff_lin * dt;

    let mut eff_ang = motion.angular_velocity;
    if locked.contains(LockAxis::ANGULAR_X) {
        eff_ang.x = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Y) {
        eff_ang.y = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Z) {
        eff_ang.z = 0.0;
    }

    pose.orientation = integrate_quat_delta(pose.orientation, eff_ang * dt);
    mass_props.update_world_inertia(pose.orientation, state.body_type, locked);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn integrate_velocities_slices(
    poses: &[Pose],
    motions: &mut [Motion],
    masses: &[MassProps],
    states: &[BodyState],
    acceleration_field: Vec3,
    enable_gyroscopic_torque: bool,
    dt: f32,
    thread_count: usize,
) {
    if thread_count > 1 && poses.len() >= PARALLEL_THRESHOLD {
        let chunk_size = poses
            .len()
            .div_ceil(thread_count.max(1))
            .max(MIN_PARALLEL_CHUNK_SIZE);
        poses
            .par_chunks(chunk_size)
            .zip(motions.par_chunks_mut(chunk_size))
            .zip(masses.par_chunks(chunk_size))
            .zip(states.par_chunks(chunk_size))
            .for_each(|(((p_c, m_c), mp_c), s_c)| {
                for i in 0..p_c.len() {
                    integrate_velocity_one_soa(
                        &p_c[i],
                        &mut m_c[i],
                        &mp_c[i],
                        &s_c[i],
                        acceleration_field,
                        enable_gyroscopic_torque,
                        dt,
                    );
                }
            });
    } else {
        for i in 0..poses.len() {
            integrate_velocity_one_soa(
                &poses[i],
                &mut motions[i],
                &masses[i],
                &states[i],
                acceleration_field,
                enable_gyroscopic_torque,
                dt,
            );
        }
    }
}

#[inline]
fn integrate_positions_slices(
    poses: &mut [Pose],
    motions: &[Motion],
    masses: &mut [MassProps],
    states: &mut [BodyState],
    dt: f32,
    thread_count: usize,
) {
    if thread_count > 1 && poses.len() >= PARALLEL_THRESHOLD {
        let chunk_size = poses
            .len()
            .div_ceil(thread_count.max(1))
            .max(MIN_PARALLEL_CHUNK_SIZE);
        poses
            .par_chunks_mut(chunk_size)
            .zip(motions.par_chunks(chunk_size))
            .zip(masses.par_chunks_mut(chunk_size))
            .zip(states.par_chunks_mut(chunk_size))
            .for_each(|(((p_c, m_c), mp_c), s_c)| {
                for i in 0..p_c.len() {
                    integrate_position_one_soa(
                        &mut p_c[i],
                        &m_c[i],
                        &mut mp_c[i],
                        &mut s_c[i],
                        dt,
                    );
                }
            });
    } else {
        for i in 0..poses.len() {
            integrate_position_one_soa(
                &mut poses[i],
                &motions[i],
                &mut masses[i],
                &mut states[i],
                dt,
            );
        }
    }
}

/// Zero-copy parallel velocity integration directly over aligned ECS SoA columns.
pub(crate) fn integrate_velocities_world(
    ecs: &mut EcsWorld,
    acceleration_field: Vec3,
    enable_gyroscopic_torque: bool,
    dt: f32,
    thread_count: usize,
) {
    if let Ok((Some((pe, poses)), Some((me, motions)), Some((mpe, masses)), Some((se, states)))) =
        ecs.columns_mut::<(&Pose, &mut Motion, &MassProps, &BodyState)>()
    {
        if pe == me && pe == mpe && pe == se {
            integrate_velocities_slices(
                poses,
                motions,
                masses,
                states,
                acceleration_field,
                enable_gyroscopic_torque,
                dt,
                thread_count,
            );
            return;
        }
    }

    // Fallback when external `ecs_world_mut()` edits misaligned columns.
    if let Ok((Some(poses), Some(mut motions), Some(masses), Some(states))) =
        ecs.sparse_sets_mut::<(&Pose, &mut Motion, &MassProps, &BodyState)>()
    {
        for &entity in poses.entities() {
            if let (Some(pose), Some(motion), Some(mass_props), Some(state)) = (
                poses.get(entity),
                motions.get_mut(entity),
                masses.get(entity),
                states.get(entity),
            ) {
                integrate_velocity_one_soa(
                    pose,
                    motion,
                    mass_props,
                    state,
                    acceleration_field,
                    enable_gyroscopic_torque,
                    dt,
                );
            }
        }
    }
}

/// Zero-copy parallel velocity integration for `PhysicsWorld`, with deterministic
/// `ordered_handles` fallback if external ECS mutations broke column alignment.
pub(crate) fn integrate_velocities_ecs(
    ecs: &mut EcsWorld,
    ordered_handles: &[BodyHandle],
    handle_to_entity: &SlotMap<BodyHandle, Entity>,
    acceleration_field: Vec3,
    enable_gyroscopic_torque: bool,
    dt: f32,
    thread_count: usize,
) {
    if let Ok((Some((pe, poses)), Some((me, motions)), Some((mpe, masses)), Some((se, states)))) =
        ecs.columns_mut::<(&Pose, &mut Motion, &MassProps, &BodyState)>()
    {
        if pe == me && pe == mpe && pe == se {
            integrate_velocities_slices(
                poses,
                motions,
                masses,
                states,
                acceleration_field,
                enable_gyroscopic_torque,
                dt,
                thread_count,
            );
            return;
        }
    }

    if let Ok((Some(poses), Some(mut motions), Some(masses), Some(states))) =
        ecs.sparse_sets_mut::<(&Pose, &mut Motion, &MassProps, &BodyState)>()
    {
        for &h in ordered_handles {
            let Some(&entity) = handle_to_entity.get(h) else {
                continue;
            };
            if let (Some(pose), Some(motion), Some(mass_props), Some(state)) = (
                poses.get(entity),
                motions.get_mut(entity),
                masses.get(entity),
                states.get(entity),
            ) {
                integrate_velocity_one_soa(
                    pose,
                    motion,
                    mass_props,
                    state,
                    acceleration_field,
                    enable_gyroscopic_torque,
                    dt,
                );
            }
        }
    }
}

/// Zero-copy parallel position integration directly over aligned ECS SoA columns.
pub(crate) fn integrate_positions_world(ecs: &mut EcsWorld, dt: f32, thread_count: usize) {
    if let Ok((Some((pe, poses)), Some((me, motions)), Some((mpe, masses)), Some((se, states)))) =
        ecs.columns_mut::<(&mut Pose, &Motion, &mut MassProps, &mut BodyState)>()
    {
        if pe == me && pe == mpe && pe == se {
            integrate_positions_slices(poses, motions, masses, states, dt, thread_count);
            return;
        }
    }

    // Fallback when external `ecs_world_mut()` edits misaligned columns.
    if let Ok((Some(mut poses), Some(motions), Some(mut masses), Some(mut states))) =
        ecs.sparse_sets_mut::<(&mut Pose, &Motion, &mut MassProps, &mut BodyState)>()
    {
        for &entity in motions.entities() {
            if let (Some(pose), Some(motion), Some(mass_props), Some(state)) = (
                poses.get_mut(entity),
                motions.get(entity),
                masses.get_mut(entity),
                states.get_mut(entity),
            ) {
                integrate_position_one_soa(pose, motion, mass_props, state, dt);
            }
        }
    }
}

/// Zero-copy parallel position integration for `PhysicsWorld`, with deterministic
/// `ordered_handles` fallback if external ECS mutations broke column alignment.
pub(crate) fn integrate_positions_ecs(
    ecs: &mut EcsWorld,
    ordered_handles: &[BodyHandle],
    handle_to_entity: &SlotMap<BodyHandle, Entity>,
    dt: f32,
    thread_count: usize,
) {
    if let Ok((Some((pe, poses)), Some((me, motions)), Some((mpe, masses)), Some((se, states)))) =
        ecs.columns_mut::<(&mut Pose, &Motion, &mut MassProps, &mut BodyState)>()
    {
        if pe == me && pe == mpe && pe == se {
            integrate_positions_slices(poses, motions, masses, states, dt, thread_count);
            return;
        }
    }

    if let Ok((Some(mut poses), Some(motions), Some(mut masses), Some(mut states))) =
        ecs.sparse_sets_mut::<(&mut Pose, &Motion, &mut MassProps, &mut BodyState)>()
    {
        for &h in ordered_handles {
            let Some(&entity) = handle_to_entity.get(h) else {
                continue;
            };
            if let (Some(pose), Some(motion), Some(mass_props), Some(state)) = (
                poses.get_mut(entity),
                motions.get(entity),
                masses.get_mut(entity),
                states.get_mut(entity),
            ) {
                integrate_position_one_soa(pose, motion, mass_props, state, dt);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct IntegratorSlice {
    handle: BodyHandle,
    pose: Pose,
    motion: Motion,
    mass_props: MassProps,
    state: BodyState,
}

pub fn integrate_velocities(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    active_handles: &[BodyHandle],
    acceleration_field: Vec3,
    enable_gyroscopic_torque: bool,
    dt: f32,
    thread_count: usize,
) {
    if thread_count > 1 && bodies.len() >= PARALLEL_THRESHOLD {
        let mut slices: Vec<IntegratorSlice> = active_handles
            .iter()
            .filter_map(|&h| {
                bodies.get(h).map(|b| IntegratorSlice {
                    handle: h,
                    pose: b.pose,
                    motion: b.motion,
                    mass_props: b.mass_props,
                    state: b.state,
                })
            })
            .collect();
        slices.par_chunks_mut(MIN_PARALLEL_CHUNK_SIZE).for_each(|chunk| {
            for s in chunk {
                integrate_velocity_one_soa(
                    &s.pose,
                    &mut s.motion,
                    &s.mass_props,
                    &s.state,
                    acceleration_field,
                    enable_gyroscopic_torque,
                    dt,
                );
            }
        });
        for s in slices {
            if let Some(dst) = bodies.get_mut(s.handle) {
                dst.motion = s.motion;
            }
        }
    } else {
        for &h in active_handles {
            if let Some(body) = bodies.get_mut(h) {
                integrate_velocity_one_soa(
                    &body.pose,
                    &mut body.motion,
                    &body.mass_props,
                    &body.state,
                    acceleration_field,
                    enable_gyroscopic_torque,
                    dt,
                );
            }
        }
    }
}

pub fn integrate_positions(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    active_handles: &[BodyHandle],
    dt: f32,
    thread_count: usize,
) {
    if thread_count > 1 && bodies.len() >= PARALLEL_THRESHOLD {
        let mut slices: Vec<IntegratorSlice> = active_handles
            .iter()
            .filter_map(|&h| {
                bodies.get(h).map(|b| IntegratorSlice {
                    handle: h,
                    pose: b.pose,
                    motion: b.motion,
                    mass_props: b.mass_props,
                    state: b.state,
                })
            })
            .collect();
        slices.par_chunks_mut(MIN_PARALLEL_CHUNK_SIZE).for_each(|chunk| {
            for s in chunk {
                integrate_position_one_soa(
                    &mut s.pose,
                    &s.motion,
                    &mut s.mass_props,
                    &mut s.state,
                    dt,
                );
            }
        });
        for s in slices {
            if let Some(dst) = bodies.get_mut(s.handle) {
                dst.pose = s.pose;
                dst.motion = s.motion;
                dst.mass_props.inverse_inertia_tensor = s.mass_props.inverse_inertia_tensor;
                dst.state.ccd_integrated = s.state.ccd_integrated;
            }
        }
    } else {
        for &h in active_handles {
            if let Some(body) = bodies.get_mut(h) {
                integrate_position_one_soa(
                    &mut body.pose,
                    &body.motion,
                    &mut body.mass_props,
                    &mut body.state,
                    dt,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::BodyDesc;
    use crate::world::PhysicsWorld;
    use baryon_collision::Shape;
    use baryon_core::{BodyState, LockAxis, MassProps, Motion, Pose};

    fn make_test_world(thread_count: usize, count: usize) -> PhysicsWorld {
        let mut world = PhysicsWorld::new();
        let mut settings = world.settings().clone();
        settings.thread_count = thread_count;
        settings.enable_gyroscopic_torque = true;
        world.set_settings(settings);
        world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

        for i in 0..count {
            let h = world
                .create_body_desc(BodyDesc {
                    pose: Pose::from_position(Vec3::new(i as f32 * 2.0, 10.0, 0.0)),
                    shape: Shape::Box {
                        half_extents: Vec3::new(0.4, 0.6, 0.8),
                    },
                    linear_velocity: Vec3::new(0.5, -1.0, 0.2),
                    angular_velocity: Vec3::new(1.2, 2.5, -0.7),
                    locked_axes: if i % 7 == 0 {
                        LockAxis::LINEAR_Z
                    } else {
                        LockAxis::NONE
                    },
                    use_gyroscopic_torque: true,
                    ..Default::default()
                })
                .unwrap();
            let _ = world.apply_force(h, Vec3::new(1.0, 2.0, -0.5));
        }
        world
    }

    #[test]
    fn zero_copy_parallel_integrator_is_bit_identical_across_threads_and_fallback() {
        let mut w1 = make_test_world(1, 2200);
        let mut w4 = make_test_world(4, 2200);
        let mut w_misaligned = make_test_world(4, 2200);

        // Break column alignment externally in w_misaligned to exercise fallback path.
        let extra = w_misaligned.ecs_world_mut().spawn();
        let _ = w_misaligned.ecs_world_mut().insert(extra, Pose::IDENTITY);

        for _ in 0..5 {
            w1.step(1.0 / 60.0);
            w4.step(1.0 / 60.0);
            w_misaligned.step(1.0 / 60.0);
        }

        let b1: Vec<_> = w1.iter_bodies().map(|(_, r)| r.clone()).collect();
        let b4: Vec<_> = w4.iter_bodies().map(|(_, r)| r.clone()).collect();
        let bm: Vec<_> = w_misaligned.iter_bodies().map(|(_, r)| r.clone()).collect();
        assert_eq!(b1.len(), 2200);
        assert_eq!(b4.len(), 2200);
        assert_eq!(bm.len(), 2200);

        for ((r1, r4), rm) in b1.iter().zip(b4.iter()).zip(bm.iter()) {
            assert_eq!(r1.pose.position.to_array().map(f32::to_bits), r4.pose.position.to_array().map(f32::to_bits));
            assert_eq!(r1.pose.orientation.to_array().map(f32::to_bits), r4.pose.orientation.to_array().map(f32::to_bits));
            assert_eq!(r1.motion.linear_velocity.to_array().map(f32::to_bits), r4.motion.linear_velocity.to_array().map(f32::to_bits));
            assert_eq!(r1.motion.angular_velocity.to_array().map(f32::to_bits), r4.motion.angular_velocity.to_array().map(f32::to_bits));
            assert_eq!(r1.pose.position.to_array().map(f32::to_bits), rm.pose.position.to_array().map(f32::to_bits));
            assert_eq!(r1.motion.linear_velocity.to_array().map(f32::to_bits), rm.motion.linear_velocity.to_array().map(f32::to_bits));
        }

        // Verify direct world integrator helper works on a standalone EcsWorld too.
        let mut ecs = EcsWorld::new();
        let e = ecs.spawn();
        let _ = ecs.insert(e, Pose::IDENTITY);
        let _ = ecs.insert(e, Motion::default());
        let _ = ecs.insert(e, MassProps::default());
        let _ = ecs.insert(e, BodyState::default());
        integrate_velocities_world(&mut ecs, Vec3::new(0.0, -10.0, 0.0), false, 0.1, 1);
        integrate_positions_world(&mut ecs, 0.1, 1);
        assert!(ecs.get::<Pose>(e).unwrap().position.y < 0.0);
    }
}
