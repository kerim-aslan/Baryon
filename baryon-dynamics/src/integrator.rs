use crate::body::BodyRecord;
use baryon_core::{BodyHandle, BodyType, LockAxis};
use glam::{Mat3, Quat, Vec3};
use rayon::prelude::*;
use slotmap::SlotMap;

fn integrate_velocity_one(
    body: &mut BodyRecord,
    acceleration_field: Vec3,
    enable_gyroscopic_torque: bool,
    dt: f32,
) {
    if body.state.body_type != BodyType::Dynamic || body.state.is_sleeping {
        return;
    }

    let lin_damp = 1.0 / (1.0 + body.motion.linear_damping * dt);
    body.motion.linear_velocity *= lin_damp;
    let linear_acc = acceleration_field * body.motion.gravity_scale
        + body.motion.external_force * body.mass_props.inverse_mass;
    body.motion.linear_velocity += linear_acc * dt;

    let locked = body.state.locked_axes;
    if locked.contains(LockAxis::LINEAR_X) {
        body.motion.linear_velocity.x = 0.0;
    }
    if locked.contains(LockAxis::LINEAR_Y) {
        body.motion.linear_velocity.y = 0.0;
    }
    if locked.contains(LockAxis::LINEAR_Z) {
        body.motion.linear_velocity.z = 0.0;
    }

    let ang_damp = 1.0 / (1.0 + body.motion.angular_damping * dt);
    body.motion.angular_velocity *= ang_damp;
    let angular_acc = body.mass_props.inverse_inertia_tensor * body.motion.external_torque;
    body.motion.angular_velocity += angular_acc * dt;

    if enable_gyroscopic_torque || body.state.use_gyroscopic_torque {
        let r = body.pose.orientation_matrix();
        let w_body = r.transpose() * body.motion.angular_velocity;
        if w_body.length_squared() > 1e-6 {
            let local_i = body.mass_props.local_inertia_tensor;
            let inv_local_i = body.mass_props.inverse_local_inertia_tensor;
            let compute_deriv = |w: Vec3| -> Vec3 {
                let iw = local_i * w;
                inv_local_i * iw.cross(w)
            };
            let k1 = compute_deriv(w_body);
            let k2 = compute_deriv(w_body + k1 * (0.5 * dt));
            let k3 = compute_deriv(w_body + k2 * (0.5 * dt));
            let k4 = compute_deriv(w_body + k3 * dt);
            let mut w_new = w_body + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0);

            let e_old = 0.5 * w_body.dot(local_i * w_body);
            let e_new = 0.5 * w_new.dot(local_i * w_new);
            if e_new > e_old && e_new > 1e-8 {
                w_new *= (e_old / e_new).sqrt();
            }
            body.motion.angular_velocity = r * w_new;
        }
    }

    if locked.contains(LockAxis::ANGULAR_X) {
        body.motion.angular_velocity.x = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Y) {
        body.motion.angular_velocity.y = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Z) {
        body.motion.angular_velocity.z = 0.0;
    }

    body.motion.external_force = Vec3::ZERO;
    body.motion.external_torque = Vec3::ZERO;
}

fn integrate_position_one(body: &mut BodyRecord, dt: f32) {
    if body.state.body_type == BodyType::Static || body.state.is_sleeping {
        return;
    }

    let locked = body.state.locked_axes;
    if !body.state.ccd_integrated {
        let mut eff_lin = body.motion.linear_velocity + body.motion.split_linear_velocity;
        if locked.contains(LockAxis::LINEAR_X) {
            eff_lin.x = 0.0;
        }
        if locked.contains(LockAxis::LINEAR_Y) {
            eff_lin.y = 0.0;
        }
        if locked.contains(LockAxis::LINEAR_Z) {
            eff_lin.z = 0.0;
        }
        body.pose.position += eff_lin * dt;
    } else {
        body.state.ccd_integrated = false;
    }

    let mut eff_ang = body.motion.angular_velocity + body.motion.split_angular_velocity;
    if locked.contains(LockAxis::ANGULAR_X) {
        eff_ang.x = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Y) {
        eff_ang.y = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Z) {
        eff_ang.z = 0.0;
    }

    let w_sq = eff_ang.length_squared();
    if w_sq > 1e-12 {
        // Exact SO(3) exponential map quaternion integration.
        let w_mag = w_sq.sqrt();
        let half_angle = 0.5 * w_mag * dt;
        let s = if half_angle > 1e-4 {
            half_angle.sin() / w_mag
        } else {
            0.5 * dt * (1.0 - (half_angle * half_angle) / 6.0)
        };
        let c = half_angle.cos();
        let dq = Quat::from_xyzw(eff_ang.x * s, eff_ang.y * s, eff_ang.z * s, c);
        body.pose.orientation = (dq * body.pose.orientation).normalize();
    }

    body.motion.split_linear_velocity = Vec3::ZERO;
    body.motion.split_angular_velocity = Vec3::ZERO;

    let r = body.pose.orientation_matrix();
    let mut world_inv = r * body.mass_props.inverse_local_inertia_tensor * r.transpose();
    if locked.contains(LockAxis::ANGULAR_X) {
        world_inv.x_axis = Vec3::ZERO;
        world_inv.y_axis.x = 0.0;
        world_inv.z_axis.x = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Y) {
        world_inv.y_axis = Vec3::ZERO;
        world_inv.x_axis.y = 0.0;
        world_inv.z_axis.y = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Z) {
        world_inv.z_axis = Vec3::ZERO;
        world_inv.x_axis.z = 0.0;
        world_inv.y_axis.z = 0.0;
    }
    if body.state.body_type != BodyType::Dynamic {
        body.mass_props.inverse_inertia_tensor = Mat3::ZERO;
    } else {
        body.mass_props.inverse_inertia_tensor = world_inv;
    }
}

#[derive(Clone, Copy)]
struct IntegratorSlice {
    handle: BodyHandle,
    pose: baryon_core::Pose,
    motion: baryon_core::Motion,
    mass_props: baryon_core::MassProps,
    state: baryon_core::BodyState,
}

fn integrate_velocity_slice(
    s: &mut IntegratorSlice,
    acceleration_field: Vec3,
    enable_gyroscopic_torque: bool,
    dt: f32,
) {
    if s.state.body_type != BodyType::Dynamic || s.state.is_sleeping {
        return;
    }
    let lin_damp = 1.0 / (1.0 + s.motion.linear_damping * dt);
    s.motion.linear_velocity *= lin_damp;
    let linear_acc = acceleration_field * s.motion.gravity_scale
        + s.motion.external_force * s.mass_props.inverse_mass;
    s.motion.linear_velocity += linear_acc * dt;

    let locked = s.state.locked_axes;
    if locked.contains(LockAxis::LINEAR_X) {
        s.motion.linear_velocity.x = 0.0;
    }
    if locked.contains(LockAxis::LINEAR_Y) {
        s.motion.linear_velocity.y = 0.0;
    }
    if locked.contains(LockAxis::LINEAR_Z) {
        s.motion.linear_velocity.z = 0.0;
    }

    let ang_damp = 1.0 / (1.0 + s.motion.angular_damping * dt);
    s.motion.angular_velocity *= ang_damp;
    let angular_acc = s.mass_props.inverse_inertia_tensor * s.motion.external_torque;
    s.motion.angular_velocity += angular_acc * dt;

    if enable_gyroscopic_torque || s.state.use_gyroscopic_torque {
        let r = s.pose.orientation_matrix();
        let w_body = r.transpose() * s.motion.angular_velocity;
        if w_body.length_squared() > 1e-6 {
            let local_i = s.mass_props.local_inertia_tensor;
            let inv_local_i = s.mass_props.inverse_local_inertia_tensor;
            let compute_deriv = |w: Vec3| -> Vec3 {
                let iw = local_i * w;
                inv_local_i * iw.cross(w)
            };
            let k1 = compute_deriv(w_body);
            let k2 = compute_deriv(w_body + k1 * (0.5 * dt));
            let k3 = compute_deriv(w_body + k2 * (0.5 * dt));
            let k4 = compute_deriv(w_body + k3 * dt);
            let mut w_new = w_body + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0);
            let e_old = 0.5 * w_body.dot(local_i * w_body);
            let e_new = 0.5 * w_new.dot(local_i * w_new);
            if e_new > e_old && e_new > 1e-8 {
                w_new *= (e_old / e_new).sqrt();
            }
            s.motion.angular_velocity = r * w_new;
        }
    }

    if locked.contains(LockAxis::ANGULAR_X) {
        s.motion.angular_velocity.x = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Y) {
        s.motion.angular_velocity.y = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Z) {
        s.motion.angular_velocity.z = 0.0;
    }
    s.motion.external_force = Vec3::ZERO;
    s.motion.external_torque = Vec3::ZERO;
}

fn integrate_position_slice(s: &mut IntegratorSlice, dt: f32) {
    if s.state.body_type == BodyType::Static || s.state.is_sleeping {
        return;
    }
    let locked = s.state.locked_axes;
    if !s.state.ccd_integrated {
        let mut eff_lin = s.motion.linear_velocity + s.motion.split_linear_velocity;
        if locked.contains(LockAxis::LINEAR_X) {
            eff_lin.x = 0.0;
        }
        if locked.contains(LockAxis::LINEAR_Y) {
            eff_lin.y = 0.0;
        }
        if locked.contains(LockAxis::LINEAR_Z) {
            eff_lin.z = 0.0;
        }
        s.pose.position += eff_lin * dt;
    } else {
        s.state.ccd_integrated = false;
    }

    let mut eff_ang = s.motion.angular_velocity + s.motion.split_angular_velocity;
    if locked.contains(LockAxis::ANGULAR_X) {
        eff_ang.x = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Y) {
        eff_ang.y = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Z) {
        eff_ang.z = 0.0;
    }

    let w_sq = eff_ang.length_squared();
    if w_sq > 1e-12 {
        let w_mag = w_sq.sqrt();
        let half_angle = 0.5 * w_mag * dt;
        let sin_over_w = if half_angle > 1e-4 {
            half_angle.sin() / w_mag
        } else {
            0.5 * dt * (1.0 - (half_angle * half_angle) / 6.0)
        };
        let c = half_angle.cos();
        let dq = Quat::from_xyzw(
            eff_ang.x * sin_over_w,
            eff_ang.y * sin_over_w,
            eff_ang.z * sin_over_w,
            c,
        );
        s.pose.orientation = (dq * s.pose.orientation).normalize();
    }

    s.motion.split_linear_velocity = Vec3::ZERO;
    s.motion.split_angular_velocity = Vec3::ZERO;

    let r = s.pose.orientation_matrix();
    let mut world_inv = r * s.mass_props.inverse_local_inertia_tensor * r.transpose();
    if locked.contains(LockAxis::ANGULAR_X) {
        world_inv.x_axis = Vec3::ZERO;
        world_inv.y_axis.x = 0.0;
        world_inv.z_axis.x = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Y) {
        world_inv.y_axis = Vec3::ZERO;
        world_inv.x_axis.y = 0.0;
        world_inv.z_axis.y = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Z) {
        world_inv.z_axis = Vec3::ZERO;
        world_inv.x_axis.z = 0.0;
        world_inv.y_axis.z = 0.0;
    }
    s.mass_props.inverse_inertia_tensor = if s.state.body_type != BodyType::Dynamic {
        Mat3::ZERO
    } else {
        world_inv
    };
}

pub fn integrate_velocities(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    active_handles: &[BodyHandle],
    acceleration_field: Vec3,
    enable_gyroscopic_torque: bool,
    dt: f32,
    thread_count: usize,
) {
    if thread_count > 1 && bodies.len() >= 512 {
        // Copy only compact Copy physics state (never cloning Shape/ConvexHull/Compound).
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
        slices.par_iter_mut().for_each(|s| {
            integrate_velocity_slice(s, acceleration_field, enable_gyroscopic_torque, dt);
        });
        for s in slices {
            if let Some(dst) = bodies.get_mut(s.handle) {
                dst.motion = s.motion;
            }
        }
    } else {
        for &h in active_handles {
            if let Some(body) = bodies.get_mut(h) {
                integrate_velocity_one(body, acceleration_field, enable_gyroscopic_torque, dt);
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
    if thread_count > 1 && bodies.len() >= 512 {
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
        slices.par_iter_mut().for_each(|s| {
            integrate_position_slice(s, dt);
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
                integrate_position_one(body, dt);
            }
        }
    }
}
