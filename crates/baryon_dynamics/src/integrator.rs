// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::storage::BodyStorage;
use baryon_core::{BodyState, BodyType, LockAxis, MassPropsCold, MassPropsHot, MotionCold, MotionHot};
use baryon_math::{DVec3, F32x4, F32x8, Pose, Vec3, Vec3x4, Vec3x8, integrate_quat_delta};
use baryon_math::hint::{likely, unlikely};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "parallel")]
const PARALLEL_THRESHOLD: usize = 256;
#[cfg(feature = "parallel")]
const MIN_PARALLEL_CHUNK_SIZE: usize = 64;

#[cfg(feature = "parallel")]
fn has_at_least_awake(states: &[BodyState], min_awake: usize) -> bool {
	let mut count = 0usize;
	for s in states {
		if s.body_type != BodyType::Static && !s.is_sleeping() {
			count += 1;
			if count >= min_awake {
				return true;
			}
		}
	}
	false
}

/// Advances rotational velocity under Euler's free-body equations using `f64` RK4
/// with monotone rotational kinetic-energy projection.
fn step_gyroscopic_rk4(pose: &Pose, motion_hot: &mut MotionHot, mass_cold: &MassPropsCold, dt: f32) {
	let qd = pose.orientation.as_dquat().normalize();
	let w_body = qd.conjugate() * motion_hot.angular_velocity.as_dvec3();
	if w_body.length_squared() <= 1e-12 {
		return;
	}
	let local_i = mass_cold.local_inertia_tensor.as_dmat3();
	let inv_local_i = mass_cold.inverse_local_inertia_tensor.as_dmat3();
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
	motion_hot.angular_velocity = w_world_f32;
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn integrate_velocity_one(
	pose: &Pose,
	motion_hot: &mut MotionHot,
	motion_cold: &mut MotionCold,
	mass_hot: &MassPropsHot,
	mass_cold: &MassPropsCold,
	state: &BodyState,
	acceleration_field: Vec3,
	enable_gyroscopic_torque: bool,
	clear_forces: bool,
	dt: f32,
) {
	if state.body_type != BodyType::Dynamic || state.is_sleeping() {
		return;
	}

	let lin_damp = (1.0 + motion_cold.linear_damping * dt).recip();
	motion_hot.linear_velocity *= lin_damp;
	let linear_acc = acceleration_field * motion_cold.gravity_scale + motion_cold.external_force * mass_hot.inverse_mass;
	motion_hot.linear_velocity += linear_acc * dt;

	let locked = state.locked_axes;
	if unlikely(!locked.is_empty()) {
		if locked.contains(LockAxis::LINEAR_X) {
			motion_hot.linear_velocity.x = 0.0;
		}
		if locked.contains(LockAxis::LINEAR_Y) {
			motion_hot.linear_velocity.y = 0.0;
		}
		if locked.contains(LockAxis::LINEAR_Z) {
			motion_hot.linear_velocity.z = 0.0;
		}
	}

	let ang_damp = (1.0 + motion_cold.angular_damping * dt).recip();
	motion_hot.angular_velocity *= ang_damp;
	let angular_acc = mass_hot.inverse_inertia_tensor * motion_cold.external_torque;
	motion_hot.angular_velocity += angular_acc * dt;

	if unlikely(enable_gyroscopic_torque || state.uses_gyroscopic_torque()) {
		step_gyroscopic_rk4(pose, motion_hot, mass_cold, dt);
	}

	if unlikely(!locked.is_empty()) {
		if locked.contains(LockAxis::ANGULAR_X) {
			motion_hot.angular_velocity.x = 0.0;
		}
		if locked.contains(LockAxis::ANGULAR_Y) {
			motion_hot.angular_velocity.y = 0.0;
		}
		if locked.contains(LockAxis::ANGULAR_Z) {
			motion_hot.angular_velocity.z = 0.0;
		}
	}

	if clear_forces {
		motion_cold.external_force = Vec3::ZERO;
		motion_cold.external_torque = Vec3::ZERO;
	}
}

#[inline]
fn integrate_position_one(
	pose: &mut Pose,
	motion_hot: &MotionHot,
	mass_hot: &mut MassPropsHot,
	mass_cold: &MassPropsCold,
	state: &mut BodyState,
	dt: f32,
) {
	if state.body_type == BodyType::Static || state.is_sleeping() {
		state.set_ccd_integrated(false);
		return;
	}
	if unlikely(state.is_ccd_integrated()) {
		state.set_ccd_integrated(false);
		return;
	}

	let locked = state.locked_axes;
	let mut eff_lin = motion_hot.linear_velocity;
	let mut eff_ang = motion_hot.angular_velocity;
	if unlikely(!locked.is_empty()) {
		if locked.contains(LockAxis::LINEAR_X) {
			eff_lin.x = 0.0;
		}
		if locked.contains(LockAxis::LINEAR_Y) {
			eff_lin.y = 0.0;
		}
		if locked.contains(LockAxis::LINEAR_Z) {
			eff_lin.z = 0.0;
		}
		if locked.contains(LockAxis::ANGULAR_X) {
			eff_ang.x = 0.0;
		}
		if locked.contains(LockAxis::ANGULAR_Y) {
			eff_ang.y = 0.0;
		}
		if locked.contains(LockAxis::ANGULAR_Z) {
			eff_ang.z = 0.0;
		}
	}
	pose.position += eff_lin * dt;
	pose.orientation = integrate_quat_delta(pose.orientation, eff_ang * dt);
	mass_hot.inverse_inertia_tensor = mass_cold.compute_world_inertia(pose.orientation, state.body_type, locked);
}

#[inline]
fn integrate_velocity_batch8(
	motions_hot: &mut [MotionHot],
	motions_cold: &mut [MotionCold],
	masses_hot: &[MassPropsHot],
	acceleration_field: Vec3,
	clear_forces: bool,
	dt: f32,
) {
	let dt8 = F32x8::splat(dt);
	let acc_field = Vec3x8::splat(acceleration_field);

	let lin_damping = F32x8::from_array([
		motions_cold[0].linear_damping,
		motions_cold[1].linear_damping,
		motions_cold[2].linear_damping,
		motions_cold[3].linear_damping,
		motions_cold[4].linear_damping,
		motions_cold[5].linear_damping,
		motions_cold[6].linear_damping,
		motions_cold[7].linear_damping,
	]);
	let lin_damp = (F32x8::ONE + lin_damping * dt8).recip();
	let mut lin_vel = Vec3x8::from_vecs([
		motions_hot[0].linear_velocity,
		motions_hot[1].linear_velocity,
		motions_hot[2].linear_velocity,
		motions_hot[3].linear_velocity,
		motions_hot[4].linear_velocity,
		motions_hot[5].linear_velocity,
		motions_hot[6].linear_velocity,
		motions_hot[7].linear_velocity,
	]) * lin_damp;
	let grav_scale = F32x8::from_array([
		motions_cold[0].gravity_scale,
		motions_cold[1].gravity_scale,
		motions_cold[2].gravity_scale,
		motions_cold[3].gravity_scale,
		motions_cold[4].gravity_scale,
		motions_cold[5].gravity_scale,
		motions_cold[6].gravity_scale,
		motions_cold[7].gravity_scale,
	]);
	let ext_force = Vec3x8::from_vecs([
		motions_cold[0].external_force,
		motions_cold[1].external_force,
		motions_cold[2].external_force,
		motions_cold[3].external_force,
		motions_cold[4].external_force,
		motions_cold[5].external_force,
		motions_cold[6].external_force,
		motions_cold[7].external_force,
	]);
	let inv_mass = F32x8::from_array([
		masses_hot[0].inverse_mass,
		masses_hot[1].inverse_mass,
		masses_hot[2].inverse_mass,
		masses_hot[3].inverse_mass,
		masses_hot[4].inverse_mass,
		masses_hot[5].inverse_mass,
		masses_hot[6].inverse_mass,
		masses_hot[7].inverse_mass,
	]);
	let lin_acc = acc_field * grav_scale + ext_force * inv_mass;
	lin_vel += lin_acc * dt8;
	let lin_out = lin_vel.to_vecs();

	let ang_damping = F32x8::from_array([
		motions_cold[0].angular_damping,
		motions_cold[1].angular_damping,
		motions_cold[2].angular_damping,
		motions_cold[3].angular_damping,
		motions_cold[4].angular_damping,
		motions_cold[5].angular_damping,
		motions_cold[6].angular_damping,
		motions_cold[7].angular_damping,
	]);
	let ang_damp = (F32x8::ONE + ang_damping * dt8).recip();
	let mut ang_vel = Vec3x8::from_vecs([
		motions_hot[0].angular_velocity,
		motions_hot[1].angular_velocity,
		motions_hot[2].angular_velocity,
		motions_hot[3].angular_velocity,
		motions_hot[4].angular_velocity,
		motions_hot[5].angular_velocity,
		motions_hot[6].angular_velocity,
		motions_hot[7].angular_velocity,
	]) * ang_damp;
	let ang_acc = Vec3x8::from_vecs([
		masses_hot[0].inverse_inertia_tensor * motions_cold[0].external_torque,
		masses_hot[1].inverse_inertia_tensor * motions_cold[1].external_torque,
		masses_hot[2].inverse_inertia_tensor * motions_cold[2].external_torque,
		masses_hot[3].inverse_inertia_tensor * motions_cold[3].external_torque,
		masses_hot[4].inverse_inertia_tensor * motions_cold[4].external_torque,
		masses_hot[5].inverse_inertia_tensor * motions_cold[5].external_torque,
		masses_hot[6].inverse_inertia_tensor * motions_cold[6].external_torque,
		masses_hot[7].inverse_inertia_tensor * motions_cold[7].external_torque,
	]);
	ang_vel += ang_acc * dt8;
	let ang_out = ang_vel.to_vecs();

	for i in 0..8 {
		motions_hot[i].linear_velocity = lin_out[i];
		motions_hot[i].angular_velocity = ang_out[i];
		if clear_forces {
			motions_cold[i].external_force = Vec3::ZERO;
			motions_cold[i].external_torque = Vec3::ZERO;
		}
	}
}

#[inline]
fn integrate_velocity_batch4(
	motions_hot: &mut [MotionHot],
	motions_cold: &mut [MotionCold],
	masses_hot: &[MassPropsHot],
	acceleration_field: Vec3,
	clear_forces: bool,
	dt: f32,
) {
	let dt4 = F32x4::splat(dt);
	let acc_field = Vec3x4::splat(acceleration_field);

	let lin_damping = F32x4::new(
		motions_cold[0].linear_damping,
		motions_cold[1].linear_damping,
		motions_cold[2].linear_damping,
		motions_cold[3].linear_damping,
	);
	let lin_damp = (F32x4::ONE + lin_damping * dt4).recip();
	let mut lin_vel = Vec3x4::from_vecs([
		motions_hot[0].linear_velocity,
		motions_hot[1].linear_velocity,
		motions_hot[2].linear_velocity,
		motions_hot[3].linear_velocity,
	]) * lin_damp;
	let grav_scale = F32x4::new(
		motions_cold[0].gravity_scale,
		motions_cold[1].gravity_scale,
		motions_cold[2].gravity_scale,
		motions_cold[3].gravity_scale,
	);
	let ext_force = Vec3x4::from_vecs([
		motions_cold[0].external_force,
		motions_cold[1].external_force,
		motions_cold[2].external_force,
		motions_cold[3].external_force,
	]);
	let inv_mass = F32x4::new(
		masses_hot[0].inverse_mass,
		masses_hot[1].inverse_mass,
		masses_hot[2].inverse_mass,
		masses_hot[3].inverse_mass,
	);
	let lin_acc = acc_field * grav_scale + ext_force * inv_mass;
	lin_vel += lin_acc * dt4;
	let lin_out = lin_vel.to_vecs();

	let ang_damping = F32x4::new(
		motions_cold[0].angular_damping,
		motions_cold[1].angular_damping,
		motions_cold[2].angular_damping,
		motions_cold[3].angular_damping,
	);
	let ang_damp = (F32x4::ONE + ang_damping * dt4).recip();
	let mut ang_vel = Vec3x4::from_vecs([
		motions_hot[0].angular_velocity,
		motions_hot[1].angular_velocity,
		motions_hot[2].angular_velocity,
		motions_hot[3].angular_velocity,
	]) * ang_damp;
	let ang_acc = Vec3x4::from_vecs([
		masses_hot[0].inverse_inertia_tensor * motions_cold[0].external_torque,
		masses_hot[1].inverse_inertia_tensor * motions_cold[1].external_torque,
		masses_hot[2].inverse_inertia_tensor * motions_cold[2].external_torque,
		masses_hot[3].inverse_inertia_tensor * motions_cold[3].external_torque,
	]);
	ang_vel += ang_acc * dt4;
	let ang_out = ang_vel.to_vecs();

	for i in 0..4 {
		motions_hot[i].linear_velocity = lin_out[i];
		motions_hot[i].angular_velocity = ang_out[i];
		if clear_forces {
			motions_cold[i].external_force = Vec3::ZERO;
			motions_cold[i].external_torque = Vec3::ZERO;
		}
	}
}

#[inline]
fn is_fast_vel_state(st: &BodyState) -> bool {
	st.body_type == BodyType::Dynamic
		&& !st.is_sleeping()
		&& st.locked_axes.is_empty()
		&& !st.uses_gyroscopic_torque()
}

#[allow(clippy::too_many_arguments)]
fn integrate_velocities_slice(
	poses: &[Pose],
	motions_hot: &mut [MotionHot],
	motions_cold: &mut [MotionCold],
	masses_hot: &[MassPropsHot],
	masses_cold: &[MassPropsCold],
	states: &[BodyState],
	acceleration_field: Vec3,
	enable_gyroscopic_torque: bool,
	clear_forces: bool,
	dt: f32,
) {
	let n = poses.len();
	let mut cursor = 0usize;

	let batches8 = n / 8;
	for _ in 0..batches8 {
		let s = &states[cursor..cursor + 8];
		let all_fast = !enable_gyroscopic_torque && s.iter().all(is_fast_vel_state);
		if likely(all_fast) {
			integrate_velocity_batch8(
				&mut motions_hot[cursor..cursor + 8],
				&mut motions_cold[cursor..cursor + 8],
				&masses_hot[cursor..cursor + 8],
				acceleration_field,
				clear_forces,
				dt,
			);
		} else {
			for i in cursor..cursor + 8 {
				integrate_velocity_one(
					&poses[i],
					&mut motions_hot[i],
					&mut motions_cold[i],
					&masses_hot[i],
					&masses_cold[i],
					&states[i],
					acceleration_field,
					enable_gyroscopic_torque,
					clear_forces,
					dt,
				);
			}
		}
		cursor += 8;
	}

	if cursor + 4 <= n {
		let s = &states[cursor..cursor + 4];
		let all_fast = !enable_gyroscopic_torque && s.iter().all(is_fast_vel_state);
		if likely(all_fast) {
			integrate_velocity_batch4(
				&mut motions_hot[cursor..cursor + 4],
				&mut motions_cold[cursor..cursor + 4],
				&masses_hot[cursor..cursor + 4],
				acceleration_field,
				clear_forces,
				dt,
			);
		} else {
			for i in cursor..cursor + 4 {
				integrate_velocity_one(
					&poses[i],
					&mut motions_hot[i],
					&mut motions_cold[i],
					&masses_hot[i],
					&masses_cold[i],
					&states[i],
					acceleration_field,
					enable_gyroscopic_torque,
					clear_forces,
					dt,
				);
			}
		}
		cursor += 4;
	}

	for i in cursor..n {
		integrate_velocity_one(
			&poses[i],
			&mut motions_hot[i],
			&mut motions_cold[i],
			&masses_hot[i],
			&masses_cold[i],
			&states[i],
			acceleration_field,
			enable_gyroscopic_torque,
			clear_forces,
			dt,
		);
	}
}

#[inline]
fn integrate_position_batch8(
	poses: &mut [Pose],
	motions_hot: &[MotionHot],
	masses_hot: &mut [MassPropsHot],
	masses_cold: &[MassPropsCold],
	states: &[BodyState],
	dt: f32,
) {
	let dt8 = F32x8::splat(dt);
	let pos_in = Vec3x8::from_vecs([
		poses[0].position,
		poses[1].position,
		poses[2].position,
		poses[3].position,
		poses[4].position,
		poses[5].position,
		poses[6].position,
		poses[7].position,
	]);
	let lin_vel = Vec3x8::from_vecs([
		motions_hot[0].linear_velocity,
		motions_hot[1].linear_velocity,
		motions_hot[2].linear_velocity,
		motions_hot[3].linear_velocity,
		motions_hot[4].linear_velocity,
		motions_hot[5].linear_velocity,
		motions_hot[6].linear_velocity,
		motions_hot[7].linear_velocity,
	]);
	let pos_out = (pos_in + lin_vel * dt8).to_vecs();

	for i in 0..8 {
		poses[i].position = pos_out[i];
		poses[i].orientation = integrate_quat_delta(poses[i].orientation, motions_hot[i].angular_velocity * dt);
		masses_hot[i].inverse_inertia_tensor =
			masses_cold[i].compute_world_inertia(poses[i].orientation, states[i].body_type, states[i].locked_axes);
	}
}

#[inline]
fn integrate_position_batch4(
	poses: &mut [Pose],
	motions_hot: &[MotionHot],
	masses_hot: &mut [MassPropsHot],
	masses_cold: &[MassPropsCold],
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
		motions_hot[0].linear_velocity,
		motions_hot[1].linear_velocity,
		motions_hot[2].linear_velocity,
		motions_hot[3].linear_velocity,
	]);
	let pos_out = (pos_in + lin_vel * dt4).to_vecs();

	for i in 0..4 {
		poses[i].position = pos_out[i];
		poses[i].orientation = integrate_quat_delta(poses[i].orientation, motions_hot[i].angular_velocity * dt);
		masses_hot[i].inverse_inertia_tensor =
			masses_cold[i].compute_world_inertia(poses[i].orientation, states[i].body_type, states[i].locked_axes);
	}
}

#[inline]
fn is_fast_pos_state(st: &BodyState) -> bool {
	st.body_type != BodyType::Static
		&& !st.is_sleeping()
		&& !st.is_ccd_integrated()
		&& st.locked_axes.is_empty()
}

fn integrate_positions_slice(
	poses: &mut [Pose],
	motions_hot: &[MotionHot],
	masses_hot: &mut [MassPropsHot],
	masses_cold: &[MassPropsCold],
	states: &mut [BodyState],
	dt: f32,
) {
	let n = poses.len();
	let mut cursor = 0usize;

	let batches8 = n / 8;
	for _ in 0..batches8 {
		let s = &states[cursor..cursor + 8];
		let all_fast = s.iter().all(is_fast_pos_state);
		if likely(all_fast) {
			integrate_position_batch8(
				&mut poses[cursor..cursor + 8],
				&motions_hot[cursor..cursor + 8],
				&mut masses_hot[cursor..cursor + 8],
				&masses_cold[cursor..cursor + 8],
				&states[cursor..cursor + 8],
				dt,
			);
		} else {
			for i in cursor..cursor + 8 {
				integrate_position_one(
					&mut poses[i],
					&motions_hot[i],
					&mut masses_hot[i],
					&masses_cold[i],
					&mut states[i],
					dt,
				);
			}
		}
		cursor += 8;
	}

	if cursor + 4 <= n {
		let s = &states[cursor..cursor + 4];
		let all_fast = s.iter().all(is_fast_pos_state);
		if likely(all_fast) {
			integrate_position_batch4(
				&mut poses[cursor..cursor + 4],
				&motions_hot[cursor..cursor + 4],
				&mut masses_hot[cursor..cursor + 4],
				&masses_cold[cursor..cursor + 4],
				&states[cursor..cursor + 4],
				dt,
			);
		} else {
			for i in cursor..cursor + 4 {
				integrate_position_one(
					&mut poses[i],
					&motions_hot[i],
					&mut masses_hot[i],
					&masses_cold[i],
					&mut states[i],
					dt,
				);
			}
		}
		cursor += 4;
	}

	for i in cursor..n {
		integrate_position_one(
			&mut poses[i],
			&motions_hot[i],
			&mut masses_hot[i],
			&masses_cold[i],
			&mut states[i],
			dt,
		);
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
	let motions_hot = &mut storage.motions_hot;
	let motions_cold = &mut storage.motions_cold;
	let masses_hot = &storage.masses_hot;
	let masses_cold = &storage.masses_cold;
	let states = &storage.states;

	#[cfg(feature = "parallel")]
	if thread_count > 1 && poses.len() >= PARALLEL_THRESHOLD && has_at_least_awake(states, PARALLEL_THRESHOLD) {
		let chunk_size = poses
			.len()
			.div_ceil(thread_count.max(1) * 4)
			.max(MIN_PARALLEL_CHUNK_SIZE)
			.next_multiple_of(8);
		poses
			.par_chunks(chunk_size)
			.zip(motions_hot.par_chunks_mut(chunk_size))
			.zip(motions_cold.par_chunks_mut(chunk_size))
			.zip(masses_hot.par_chunks(chunk_size))
			.zip(masses_cold.par_chunks(chunk_size))
			.zip(states.par_chunks(chunk_size))
			.for_each(|(((((p_chunk, mh_chunk), mc_chunk), mph_chunk), mpc_chunk), s_chunk)| {
				integrate_velocities_slice(
					p_chunk,
					mh_chunk,
					mc_chunk,
					mph_chunk,
					mpc_chunk,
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
		motions_hot,
		motions_cold,
		masses_hot,
		masses_cold,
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
	let motions_hot = &storage.motions_hot;
	let masses_hot = &mut storage.masses_hot;
	let masses_cold = &storage.masses_cold;
	let states = &mut storage.states;

	#[cfg(feature = "parallel")]
	if thread_count > 1 && poses.len() >= PARALLEL_THRESHOLD && has_at_least_awake(states, PARALLEL_THRESHOLD) {
		let chunk_size = poses
			.len()
			.div_ceil(thread_count.max(1) * 4)
			.max(MIN_PARALLEL_CHUNK_SIZE)
			.next_multiple_of(8);
		poses
			.par_chunks_mut(chunk_size)
			.zip(motions_hot.par_chunks(chunk_size))
			.zip(masses_hot.par_chunks_mut(chunk_size))
			.zip(masses_cold.par_chunks(chunk_size))
			.zip(states.par_chunks_mut(chunk_size))
			.for_each(|((((p_chunk, mh_chunk), mph_chunk), mpc_chunk), s_chunk)| {
				integrate_positions_slice(p_chunk, mh_chunk, mph_chunk, mpc_chunk, s_chunk, dt);
			});
		return;
	}

	integrate_positions_slice(poses, motions_hot, masses_hot, masses_cold, states, dt);
}

#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
pub(crate) fn integrate_positions_except(
	storage: &mut BodyStorage,
	skip_mask: &[bool],
	dt: f32,
	thread_count: usize,
) {
	let poses = &mut storage.poses;
	let motions_hot = &storage.motions_hot;
	let masses_hot = &mut storage.masses_hot;
	let masses_cold = &storage.masses_cold;
	let states = &mut storage.states;
	let n = poses.len();

	#[cfg(feature = "parallel")]
	if thread_count > 1 && n >= PARALLEL_THRESHOLD && has_at_least_awake(states, PARALLEL_THRESHOLD) {
		let chunk_size = n
			.div_ceil(thread_count.max(1) * 4)
			.max(MIN_PARALLEL_CHUNK_SIZE);
		poses
			.par_chunks_mut(chunk_size)
			.zip(motions_hot.par_chunks(chunk_size))
			.zip(masses_hot.par_chunks_mut(chunk_size))
			.zip(masses_cold.par_chunks(chunk_size))
			.zip(states.par_chunks_mut(chunk_size))
			.zip(skip_mask.par_chunks(chunk_size))
			.for_each(|(((((p_c, mh_c), mph_c), mpc_c), s_c), sk_c)| {
				for i in 0..p_c.len() {
					if sk_c[i] {
						continue;
					}
					integrate_position_one(&mut p_c[i], &mh_c[i], &mut mph_c[i], &mpc_c[i], &mut s_c[i], dt);
				}
			});
		return;
	}

	for i in 0..n {
		if skip_mask[i] {
			continue;
		}
		integrate_position_one(
			&mut poses[i],
			&motions_hot[i],
			&mut masses_hot[i],
			&masses_cold[i],
			&mut states[i],
			dt,
		);
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use baryon_core::{MassProps, Motion};
	use baryon_math::{Mat3, Quat};

	fn dyn_state() -> BodyState {
		let mut s = BodyState {
			body_type: BodyType::Dynamic,
			..BodyState::default()
		};
		s.set_sleeping(false);
		s
	}

	fn box_mass(mass: f32, he: Vec3) -> (MassPropsHot, MassPropsCold) {
		let mut m = MassProps {
			mass,
			inverse_mass: 1.0 / mass,
			..MassProps::default()
		};
		let k = mass / 3.0;
		m.set_local_inertia(Mat3::from_diagonal(Vec3::new(
			k * (he.y * he.y + he.z * he.z),
			k * (he.x * he.x + he.z * he.z),
			k * (he.x * he.x + he.y * he.y),
		)))
		.unwrap();
		m.update_world_inertia(Quat::IDENTITY, BodyType::Dynamic, LockAxis::empty());
		m.to_hot_cold()
	}

	fn varied_motion(i: usize) -> (MotionHot, MotionCold) {
		let f = i as f32;
		Motion {
			linear_velocity: Vec3::new(f * 0.3 - 1.0, 2.0 - f * 0.1, f * 0.05),
			angular_velocity: Vec3::new(0.2 * f, -0.1, 0.05 * f),
			linear_damping: 0.05 * f,
			angular_damping: 0.02 * f,
			gravity_scale: 1.0 - 0.1 * f,
			external_force: Vec3::new(f, -2.0 * f, 0.5),
			external_torque: Vec3::new(0.1, f * 0.2, -0.3),
		}
		.to_hot_cold()
	}

	#[test]
	fn simd_velocity_batch_matches_scalar_path() {
		let g = Vec3::new(0.0, -9.81, 0.0);
		let dt = 1.0 / 60.0;
		let (masses_hot, masses_cold): (Vec<_>, Vec<_>) = (0..8)
			.map(|i| box_mass(1.0 + i as f32, Vec3::new(0.3, 0.5 + 0.1 * i as f32, 0.2)))
			.unzip();
		let (mut batch_hot, mut batch_cold): (Vec<_>, Vec<_>) = (0..8).map(varied_motion).unzip();
		let mut scalar_hot = batch_hot.clone();
		let mut scalar_cold = batch_cold.clone();

		integrate_velocity_batch8(&mut batch_hot, &mut batch_cold, &masses_hot, g, true, dt);
		for i in 0..8 {
			integrate_velocity_one(
				&Pose::IDENTITY,
				&mut scalar_hot[i],
				&mut scalar_cold[i],
				&masses_hot[i],
				&masses_cold[i],
				&dyn_state(),
				g,
				false,
				true,
				dt,
			);
		}
		for i in 0..8 {
			assert!(
				(batch_hot[i].linear_velocity - scalar_hot[i].linear_velocity).length() < 1e-5,
				"lane {i} linear: simd={:?} scalar={:?}",
				batch_hot[i].linear_velocity,
				scalar_hot[i].linear_velocity
			);
			assert!(
				(batch_hot[i].angular_velocity - scalar_hot[i].angular_velocity).length() < 1e-5,
				"lane {i} angular"
			);
			assert_eq!(batch_cold[i].external_force, Vec3::ZERO);
			assert_eq!(batch_cold[i].external_torque, Vec3::ZERO);
		}
	}

	#[test]
	fn simd_position_batch_matches_scalar_path() {
		let dt = 1.0 / 60.0;
		let (motions_hot, _): (Vec<_>, Vec<_>) = (0..8).map(varied_motion).unzip();
		let (mut mh_batch, masses_cold): (Vec<_>, Vec<_>) =
			(0..8).map(|_| box_mass(2.0, Vec3::new(0.2, 0.4, 0.6))).unzip();
		let mut mh_scalar = mh_batch.clone();
		let start: Vec<Pose> = (0..8)
			.map(|i| Pose::new(Vec3::splat(i as f32), Quat::from_rotation_y(0.3 * i as f32)))
			.collect();
		let mut p_batch = start.clone();
		let mut p_scalar = start;
		let states = [dyn_state(); 8];
		let mut states_scalar = states;

		integrate_position_batch8(&mut p_batch, &motions_hot, &mut mh_batch, &masses_cold, &states, dt);
		for i in 0..8 {
			integrate_position_one(
				&mut p_scalar[i],
				&motions_hot[i],
				&mut mh_scalar[i],
				&masses_cold[i],
				&mut states_scalar[i],
				dt,
			);
		}
		for i in 0..8 {
			assert!((p_batch[i].position - p_scalar[i].position).length() < 1e-6, "lane {i} position");
			assert!(p_batch[i].orientation.abs_diff_eq(p_scalar[i].orientation, 1e-6), "lane {i} orientation");
		}
	}

	#[test]
	fn velocity_integration_gravity_damping_locks_and_inactive_bodies() {
		let dt = 0.01;
		let g = Vec3::new(0.0, -10.0, 0.0);
		let (mh, mc) = box_mass(2.0, Vec3::splat(0.5));

		// Pure gravity, no damping: v = g*dt exactly.
		let (mut moh, mut moc) = Motion {
			linear_damping: 0.0,
			angular_damping: 0.0,
			..Motion::default()
		}
		.to_hot_cold();
		integrate_velocity_one(&Pose::IDENTITY, &mut moh, &mut moc, &mh, &mc, &dyn_state(), g, false, true, dt);
		assert!((moh.linear_velocity - Vec3::new(0.0, -0.1, 0.0)).length() < 1e-7);

		// Implicit damping: v' = v / (1 + c*dt).
		let (mut mdh, mut mdc) = Motion {
			linear_velocity: Vec3::new(10.0, 0.0, 0.0),
			linear_damping: 5.0,
			gravity_scale: 0.0,
			..Motion::default()
		}
		.to_hot_cold();
		integrate_velocity_one(&Pose::IDENTITY, &mut mdh, &mut mdc, &mh, &mc, &dyn_state(), g, false, true, dt);
		assert!((mdh.linear_velocity.x - 10.0 / 1.05).abs() < 1e-5);

		// External force: a = F/m, then cleared.
		let (mut mfh, mut mfc) = Motion {
			linear_damping: 0.0,
			gravity_scale: 0.0,
			external_force: Vec3::new(4.0, 0.0, 0.0),
			..Motion::default()
		}
		.to_hot_cold();
		integrate_velocity_one(&Pose::IDENTITY, &mut mfh, &mut mfc, &mh, &mc, &dyn_state(), g, false, true, dt);
		assert!((mfh.linear_velocity.x - 0.02).abs() < 1e-7);
		assert_eq!(mfc.external_force, Vec3::ZERO);

		// Locked axes stay zero.
		let mut locked = dyn_state();
		locked.locked_axes = LockAxis::LINEAR_Y | LockAxis::ANGULAR_X;
		let (mut mlh, mut mlc) = Motion {
			angular_velocity: Vec3::new(3.0, 1.0, 0.0),
			..Motion::default()
		}
		.to_hot_cold();
		integrate_velocity_one(&Pose::IDENTITY, &mut mlh, &mut mlc, &mh, &mc, &locked, g, false, true, dt);
		assert_eq!(mlh.linear_velocity.y, 0.0);
		assert_eq!(mlh.angular_velocity.x, 0.0);

		// Sleeping / static / kinematic bodies are untouched.
		for (bt, sleeping) in [(BodyType::Dynamic, true), (BodyType::Static, false), (BodyType::Kinematic, false)] {
			let mut st = dyn_state();
			st.body_type = bt;
			st.set_sleeping(sleeping);
			let (before_h, before_c) = Motion {
				linear_velocity: Vec3::new(1.0, 2.0, 3.0),
				..Motion::default()
			}
			.to_hot_cold();
			let mut after_h = before_h;
			let mut after_c = before_c;
			integrate_velocity_one(&Pose::IDENTITY, &mut after_h, &mut after_c, &mh, &mc, &st, g, false, true, dt);
			assert_eq!(after_h.linear_velocity, before_h.linear_velocity, "{bt:?} sleeping={sleeping}");
		}
	}

	#[test]
	fn position_integration_skips_ccd_and_static_and_clears_ccd_flag() {
		let (mo_h, _) = Motion {
			linear_velocity: Vec3::new(1.0, 0.0, 0.0),
			angular_velocity: Vec3::new(0.0, 2.0, 0.0),
			..Motion::default()
		}
		.to_hot_cold();
		let (mut mh, mc) = box_mass(1.0, Vec3::splat(0.5));

		let mut st = dyn_state();
		st.set_ccd_integrated(true);
		let mut p = Pose::IDENTITY;
		integrate_position_one(&mut p, &mo_h, &mut mh, &mc, &mut st, 0.1);
		assert_eq!(p, Pose::IDENTITY, "CCD-integrated body must not be advanced twice");
		assert!(!st.is_ccd_integrated(), "CCD flag must be consumed");

		integrate_position_one(&mut p, &mo_h, &mut mh, &mc, &mut st, 0.1);
		assert!((p.position.x - 0.1).abs() < 1e-7);
		assert!((p.orientation * Vec3::X - Quat::from_rotation_y(0.2) * Vec3::X).length() < 1e-5);

		let mut st_static = dyn_state();
		st_static.body_type = BodyType::Static;
		let mut ps = Pose::IDENTITY;
		integrate_position_one(&mut ps, &mo_h, &mut mh, &mc, &mut st_static, 0.1);
		assert_eq!(ps, Pose::IDENTITY);
	}

	#[test]
	fn gyroscopic_rk4_never_gains_energy_and_conserves_momentum_magnitude() {
		// Intermediate-axis (Dzhanibekov) spin is the hardest case for explicit integrators.
		let (_, mc) = box_mass(1.0, Vec3::new(0.1, 0.4, 0.8));
		let mut pose = Pose::IDENTITY;
		let (mut mo_h, _) = Motion {
			angular_velocity: Vec3::new(0.01, 12.0, 0.01),
			..Motion::default()
		}
		.to_hot_cold();
		let energy = |p: &Pose, w: Vec3| {
			let wb = p.orientation.inverse() * w;
			0.5 * wb.dot(mc.local_inertia_tensor * wb)
		};
		let momentum = |p: &Pose, w: Vec3| {
			let wb = p.orientation.inverse() * w;
			(mc.local_inertia_tensor * wb).length()
		};
		let e0 = energy(&pose, mo_h.angular_velocity);
		let l0 = momentum(&pose, mo_h.angular_velocity);
		let mut prev = e0;
		for _ in 0..2000 {
			step_gyroscopic_rk4(&pose, &mut mo_h, &mc, 1.0 / 240.0);
			pose.orientation = integrate_quat_delta(pose.orientation, mo_h.angular_velocity / 240.0);
			let e = energy(&pose, mo_h.angular_velocity);
			assert!(e <= prev * (1.0 + 1e-5), "rotational energy grew: {prev} -> {e}");
			prev = e;
		}
		assert!(prev > 0.5 * e0, "energy should not collapse: {e0} -> {prev}");
		let l = momentum(&pose, mo_h.angular_velocity);
		assert!((l - l0).abs() / l0 < 0.1, "|L| drifted too far: {l0} -> {l}");
	}
}
