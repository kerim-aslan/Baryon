// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::storage::BodyStorage;
use baryon_core::{BodyState, BodyType, LockAxis, MassProps, Motion};
use baryon_math::{DVec3, F32x4, Pose, Vec3, Vec3x4, integrate_quat_delta};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "parallel")]
const PARALLEL_THRESHOLD: usize = 64;
#[cfg(feature = "parallel")]
const MIN_PARALLEL_CHUNK_SIZE: usize = 64;

/// Advances rotational velocity under Euler's free-body equations using `f64` RK4
/// with monotone rotational kinetic-energy projection.
fn step_gyroscopic_rk4(pose: &Pose, motion: &mut Motion, mass_props: &MassProps, dt: f32) {
	let qd = pose.orientation.as_dquat().normalize();
	let w_body = qd.conjugate() * motion.angular_velocity.as_dvec3();
	if w_body.length_squared() <= 1e-12 {
		return;
	}
	let local_i = mass_props.local_inertia_tensor.as_dmat3();
	let inv_local_i = mass_props.inverse_local_inertia_tensor.as_dmat3();
	let dt64 = f64::from(dt);
	let compute_deriv = |w: DVec3| -> DVec3 {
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
#[allow(clippy::too_many_arguments)]
fn integrate_velocity_one(
	pose: &Pose,
	motion: &mut Motion,
	mass_props: &MassProps,
	state: &BodyState,
	acceleration_field: Vec3,
	enable_gyroscopic_torque: bool,
	clear_forces: bool,
	dt: f32,
) {
	if state.body_type != BodyType::Dynamic || state.is_sleeping() {
		return;
	}

	let lin_damp = (1.0 + motion.linear_damping * dt).recip();
	motion.linear_velocity *= lin_damp;
	let linear_acc = acceleration_field * motion.gravity_scale + motion.external_force * mass_props.inverse_mass;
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

	let ang_damp = (1.0 + motion.angular_damping * dt).recip();
	motion.angular_velocity *= ang_damp;
	let angular_acc = mass_props.inverse_inertia_tensor * motion.external_torque;
	motion.angular_velocity += angular_acc * dt;

	if enable_gyroscopic_torque || state.uses_gyroscopic_torque() {
		step_gyroscopic_rk4(pose, motion, mass_props, dt);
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

	if clear_forces {
		motion.external_force = Vec3::ZERO;
		motion.external_torque = Vec3::ZERO;
	}
}

#[inline]
fn integrate_position_one(
	pose: &mut Pose,
	motion: &Motion,
	mass_props: &mut MassProps,
	state: &mut BodyState,
	dt: f32,
) {
	if state.body_type == BodyType::Static || state.is_sleeping() {
		state.set_ccd_integrated(false);
		return;
	}
	if state.is_ccd_integrated() {
		state.set_ccd_integrated(false);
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
fn integrate_velocity_batch4(
	motions: &mut [Motion],
	masses: &[MassProps],
	acceleration_field: Vec3,
	clear_forces: bool,
	dt: f32,
) {
	let dt4 = F32x4::splat(dt);
	let acc_field = Vec3x4::splat(acceleration_field);

	let lin_damping = F32x4::new(
		motions[0].linear_damping,
		motions[1].linear_damping,
		motions[2].linear_damping,
		motions[3].linear_damping,
	);
	let lin_damp = (F32x4::ONE + lin_damping * dt4).recip();
	let mut lin_vel = Vec3x4::from_vecs([
		motions[0].linear_velocity,
		motions[1].linear_velocity,
		motions[2].linear_velocity,
		motions[3].linear_velocity,
	]) * lin_damp;
	let grav_scale = F32x4::new(
		motions[0].gravity_scale,
		motions[1].gravity_scale,
		motions[2].gravity_scale,
		motions[3].gravity_scale,
	);
	let ext_force = Vec3x4::from_vecs([
		motions[0].external_force,
		motions[1].external_force,
		motions[2].external_force,
		motions[3].external_force,
	]);
	let inv_mass = F32x4::new(
		masses[0].inverse_mass,
		masses[1].inverse_mass,
		masses[2].inverse_mass,
		masses[3].inverse_mass,
	);
	let lin_acc = acc_field * grav_scale + ext_force * inv_mass;
	lin_vel += lin_acc * dt4;
	let lin_out = lin_vel.to_vecs();

	let ang_damping = F32x4::new(
		motions[0].angular_damping,
		motions[1].angular_damping,
		motions[2].angular_damping,
		motions[3].angular_damping,
	);
	let ang_damp = (F32x4::ONE + ang_damping * dt4).recip();
	let mut ang_vel = Vec3x4::from_vecs([
		motions[0].angular_velocity,
		motions[1].angular_velocity,
		motions[2].angular_velocity,
		motions[3].angular_velocity,
	]) * ang_damp;
	let ang_acc = Vec3x4::from_vecs([
		masses[0].inverse_inertia_tensor * motions[0].external_torque,
		masses[1].inverse_inertia_tensor * motions[1].external_torque,
		masses[2].inverse_inertia_tensor * motions[2].external_torque,
		masses[3].inverse_inertia_tensor * motions[3].external_torque,
	]);
	ang_vel += ang_acc * dt4;
	let ang_out = ang_vel.to_vecs();

	for i in 0..4 {
		motions[i].linear_velocity = lin_out[i];
		motions[i].angular_velocity = ang_out[i];
		if clear_forces {
			motions[i].external_force = Vec3::ZERO;
			motions[i].external_torque = Vec3::ZERO;
		}
	}
}

#[allow(clippy::too_many_arguments)]
fn integrate_velocities_slice(
	poses: &[Pose],
	motions: &mut [Motion],
	masses: &[MassProps],
	states: &[BodyState],
	acceleration_field: Vec3,
	enable_gyroscopic_torque: bool,
	clear_forces: bool,
	dt: f32,
) {
	let n = poses.len();
	let batches = n / 4;
	for b in 0..batches {
		let base = b * 4;
		let s = &states[base..base + 4];
		let all_fast = !enable_gyroscopic_torque
			&& s.iter().all(|st| {
				st.body_type == BodyType::Dynamic
					&& !st.is_sleeping()
					&& st.locked_axes.is_empty()
					&& !st.uses_gyroscopic_torque()
			});
		if all_fast {
			integrate_velocity_batch4(
				&mut motions[base..base + 4],
				&masses[base..base + 4],
				acceleration_field,
				clear_forces,
				dt,
			);
		} else {
			for k in 0..4 {
				let i = base + k;
				integrate_velocity_one(
					&poses[i],
					&mut motions[i],
					&masses[i],
					&states[i],
					acceleration_field,
					enable_gyroscopic_torque,
					clear_forces,
					dt,
				);
			}
		}
	}
	for i in (batches * 4)..n {
		integrate_velocity_one(
			&poses[i],
			&mut motions[i],
			&masses[i],
			&states[i],
			acceleration_field,
			enable_gyroscopic_torque,
			clear_forces,
			dt,
		);
	}
}

#[inline]
fn integrate_position_batch4(
	poses: &mut [Pose],
	motions: &[Motion],
	masses: &mut [MassProps],
	states: &[BodyState],
	dt: f32,
) {
	let dt4 = F32x4::splat(dt);
	let pos_in = Vec3x4::from_vecs([
		poses[0].position,
		poses[1].position,
		poses[2].position,
		poses[3].position,
	]);
	let lin_vel = Vec3x4::from_vecs([
		motions[0].linear_velocity,
		motions[1].linear_velocity,
		motions[2].linear_velocity,
		motions[3].linear_velocity,
	]);
	let pos_out = (pos_in + lin_vel * dt4).to_vecs();

	for i in 0..4 {
		poses[i].position = pos_out[i];
		poses[i].orientation = integrate_quat_delta(poses[i].orientation, motions[i].angular_velocity * dt);
		masses[i].update_world_inertia(poses[i].orientation, states[i].body_type, states[i].locked_axes);
	}
}

fn integrate_positions_slice(
	poses: &mut [Pose],
	motions: &[Motion],
	masses: &mut [MassProps],
	states: &mut [BodyState],
	dt: f32,
) {
	let n = poses.len();
	let batches = n / 4;
	for b in 0..batches {
		let base = b * 4;
		let s = &states[base..base + 4];
		let all_fast = s.iter().all(|st| {
			st.body_type != BodyType::Static
				&& !st.is_sleeping()
				&& !st.is_ccd_integrated()
				&& st.locked_axes.is_empty()
		});
		if all_fast {
			integrate_position_batch4(
				&mut poses[base..base + 4],
				&motions[base..base + 4],
				&mut masses[base..base + 4],
				&states[base..base + 4],
				dt,
			);
		} else {
			for k in 0..4 {
				let i = base + k;
				integrate_position_one(&mut poses[i], &motions[i], &mut masses[i], &mut states[i], dt);
			}
		}
	}
	for i in (batches * 4)..n {
		integrate_position_one(&mut poses[i], &motions[i], &mut masses[i], &mut states[i], dt);
	}
}

#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
pub(crate) fn integrate_velocities(
	storage: &mut BodyStorage,
	acceleration_field: Vec3,
	enable_gyroscopic_torque: bool,
	clear_forces: bool,
	dt: f32,
	thread_count: usize,
) {
	let poses = &storage.poses;
	let motions = &mut storage.motions;
	let masses = &storage.masses;
	let states = &storage.states;

	#[cfg(feature = "parallel")]
	if thread_count > 1 && poses.len() >= PARALLEL_THRESHOLD {
		let chunk_size = poses
			.len()
			.div_ceil(thread_count.max(1) * 4)
			.max(MIN_PARALLEL_CHUNK_SIZE)
			.next_multiple_of(4);
		poses
			.par_chunks(chunk_size)
			.zip(motions.par_chunks_mut(chunk_size))
			.zip(masses.par_chunks(chunk_size))
			.zip(states.par_chunks(chunk_size))
			.for_each(|(((p_chunk, mot_chunk), mp_chunk), s_chunk)| {
				integrate_velocities_slice(
					p_chunk,
					mot_chunk,
					mp_chunk,
					s_chunk,
					acceleration_field,
					enable_gyroscopic_torque,
					clear_forces,
					dt,
				);
			});
		return;
	}

	integrate_velocities_slice(
		poses,
		motions,
		masses,
		states,
		acceleration_field,
		enable_gyroscopic_torque,
		clear_forces,
		dt,
	);
}

#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
pub(crate) fn integrate_positions(storage: &mut BodyStorage, dt: f32, thread_count: usize) {
	let poses = &mut storage.poses;
	let motions = &storage.motions;
	let masses = &mut storage.masses;
	let states = &mut storage.states;

	#[cfg(feature = "parallel")]
	if thread_count > 1 && poses.len() >= PARALLEL_THRESHOLD {
		let chunk_size = poses
			.len()
			.div_ceil(thread_count.max(1) * 4)
			.max(MIN_PARALLEL_CHUNK_SIZE)
			.next_multiple_of(4);
		poses
			.par_chunks_mut(chunk_size)
			.zip(motions.par_chunks(chunk_size))
			.zip(masses.par_chunks_mut(chunk_size))
			.zip(states.par_chunks_mut(chunk_size))
			.for_each(|(((p_chunk, mot_chunk), mp_chunk), s_chunk)| {
				integrate_positions_slice(p_chunk, mot_chunk, mp_chunk, s_chunk, dt);
			});
		return;
	}

	integrate_positions_slice(poses, motions, masses, states, dt);
}
