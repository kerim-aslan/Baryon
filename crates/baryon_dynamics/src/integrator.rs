// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::storage::BodyStorage;
use baryon_core::{BodyState, BodyType, LockAxis, MassProps, Motion};
use baryon_math::{DVec3, F32x4, Pose, Vec3, Vec3x4, integrate_quat_delta};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "parallel")]
const PARALLEL_THRESHOLD: usize = 1024;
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
	if thread_count > 1 && poses.len() >= PARALLEL_THRESHOLD && has_at_least_awake(states, PARALLEL_THRESHOLD) {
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
	if thread_count > 1 && poses.len() >= PARALLEL_THRESHOLD && has_at_least_awake(states, PARALLEL_THRESHOLD) {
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

#[cfg(test)]
mod tests {
	use super::*;
	use baryon_math::{Mat3, Quat};

	fn dyn_state() -> BodyState {
		let mut s = BodyState {
			body_type: BodyType::Dynamic,
			..BodyState::default()
		};
		s.set_sleeping(false);
		s
	}

	fn box_mass(mass: f32, he: Vec3) -> MassProps {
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
		m
	}

	fn varied_motion(i: usize) -> Motion {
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
	}

	#[test]
	fn simd_velocity_batch_matches_scalar_path() {
		let g = Vec3::new(0.0, -9.81, 0.0);
		let dt = 1.0 / 60.0;
		let masses: Vec<MassProps> = (0..4)
			.map(|i| box_mass(1.0 + i as f32, Vec3::new(0.3, 0.5 + 0.1 * i as f32, 0.2)))
			.collect();
		let mut batch: Vec<Motion> = (0..4).map(varied_motion).collect();
		let mut scalar = batch.clone();

		integrate_velocity_batch4(&mut batch, &masses, g, true, dt);
		for i in 0..4 {
			integrate_velocity_one(&Pose::IDENTITY, &mut scalar[i], &masses[i], &dyn_state(), g, false, true, dt);
		}
		for i in 0..4 {
			assert!(
				(batch[i].linear_velocity - scalar[i].linear_velocity).length() < 1e-5,
				"lane {i} linear: simd={:?} scalar={:?}",
				batch[i].linear_velocity,
				scalar[i].linear_velocity
			);
			assert!((batch[i].angular_velocity - scalar[i].angular_velocity).length() < 1e-5, "lane {i} angular");
			assert_eq!(batch[i].external_force, Vec3::ZERO);
			assert_eq!(batch[i].external_torque, Vec3::ZERO);
		}
	}

	#[test]
	fn simd_position_batch_matches_scalar_path() {
		let dt = 1.0 / 60.0;
		let motions: Vec<Motion> = (0..4).map(varied_motion).collect();
		let mut m_batch: Vec<MassProps> = (0..4).map(|_| box_mass(2.0, Vec3::new(0.2, 0.4, 0.6))).collect();
		let mut m_scalar = m_batch.clone();
		let start: Vec<Pose> = (0..4)
			.map(|i| Pose::new(Vec3::splat(i as f32), Quat::from_rotation_y(0.3 * i as f32)))
			.collect();
		let mut p_batch = start.clone();
		let mut p_scalar = start;
		let states = [dyn_state(); 4];
		let mut states_scalar = states;

		integrate_position_batch4(&mut p_batch, &motions, &mut m_batch, &states, dt);
		for i in 0..4 {
			integrate_position_one(&mut p_scalar[i], &motions[i], &mut m_scalar[i], &mut states_scalar[i], dt);
		}
		for i in 0..4 {
			assert!((p_batch[i].position - p_scalar[i].position).length() < 1e-6, "lane {i} position");
			assert!(p_batch[i].orientation.abs_diff_eq(p_scalar[i].orientation, 1e-6), "lane {i} orientation");
		}
	}

	#[test]
	fn velocity_integration_gravity_damping_locks_and_inactive_bodies() {
		let dt = 0.01;
		let g = Vec3::new(0.0, -10.0, 0.0);
		let m = box_mass(2.0, Vec3::splat(0.5));

		// Pure gravity, no damping: v = g*dt exactly.
		let mut mo = Motion {
			linear_damping: 0.0,
			angular_damping: 0.0,
			..Motion::default()
		};
		integrate_velocity_one(&Pose::IDENTITY, &mut mo, &m, &dyn_state(), g, false, true, dt);
		assert!((mo.linear_velocity - Vec3::new(0.0, -0.1, 0.0)).length() < 1e-7);

		// Implicit damping: v' = v / (1 + c*dt).
		let mut md = Motion {
			linear_velocity: Vec3::new(10.0, 0.0, 0.0),
			linear_damping: 5.0,
			gravity_scale: 0.0,
			..Motion::default()
		};
		integrate_velocity_one(&Pose::IDENTITY, &mut md, &m, &dyn_state(), g, false, true, dt);
		assert!((md.linear_velocity.x - 10.0 / 1.05).abs() < 1e-5);

		// External force: a = F/m, then cleared.
		let mut mf = Motion {
			linear_damping: 0.0,
			gravity_scale: 0.0,
			external_force: Vec3::new(4.0, 0.0, 0.0),
			..Motion::default()
		};
		integrate_velocity_one(&Pose::IDENTITY, &mut mf, &m, &dyn_state(), g, false, true, dt);
		assert!((mf.linear_velocity.x - 0.02).abs() < 1e-7);
		assert_eq!(mf.external_force, Vec3::ZERO);

		// Locked axes stay zero.
		let mut locked = dyn_state();
		locked.locked_axes = LockAxis::LINEAR_Y | LockAxis::ANGULAR_X;
		let mut ml = Motion {
			angular_velocity: Vec3::new(3.0, 1.0, 0.0),
			..Motion::default()
		};
		integrate_velocity_one(&Pose::IDENTITY, &mut ml, &m, &locked, g, false, true, dt);
		assert_eq!(ml.linear_velocity.y, 0.0);
		assert_eq!(ml.angular_velocity.x, 0.0);

		// Sleeping / static / kinematic bodies are untouched.
		for (bt, sleeping) in [(BodyType::Dynamic, true), (BodyType::Static, false), (BodyType::Kinematic, false)] {
			let mut st = dyn_state();
			st.body_type = bt;
			st.set_sleeping(sleeping);
			let before = Motion {
				linear_velocity: Vec3::new(1.0, 2.0, 3.0),
				..Motion::default()
			};
			let mut after = before;
			integrate_velocity_one(&Pose::IDENTITY, &mut after, &m, &st, g, false, true, dt);
			assert_eq!(after.linear_velocity, before.linear_velocity, "{bt:?} sleeping={sleeping}");
		}
	}

	#[test]
	fn position_integration_skips_ccd_and_static_and_clears_ccd_flag() {
		let mo = Motion {
			linear_velocity: Vec3::new(1.0, 0.0, 0.0),
			angular_velocity: Vec3::new(0.0, 2.0, 0.0),
			..Motion::default()
		};
		let mut m = box_mass(1.0, Vec3::splat(0.5));

		let mut st = dyn_state();
		st.set_ccd_integrated(true);
		let mut p = Pose::IDENTITY;
		integrate_position_one(&mut p, &mo, &mut m, &mut st, 0.1);
		assert_eq!(p, Pose::IDENTITY, "CCD-integrated body must not be advanced twice");
		assert!(!st.is_ccd_integrated(), "CCD flag must be consumed");

		integrate_position_one(&mut p, &mo, &mut m, &mut st, 0.1);
		assert!((p.position.x - 0.1).abs() < 1e-7);
		assert!((p.orientation * Vec3::X - Quat::from_rotation_y(0.2) * Vec3::X).length() < 1e-5);

		let mut st_static = dyn_state();
		st_static.body_type = BodyType::Static;
		let mut ps = Pose::IDENTITY;
		integrate_position_one(&mut ps, &mo, &mut m, &mut st_static, 0.1);
		assert_eq!(ps, Pose::IDENTITY);
	}

	#[test]
	fn gyroscopic_rk4_never_gains_energy_and_conserves_momentum_magnitude() {
		// Intermediate-axis (Dzhanibekov) spin is the hardest case for explicit integrators.
		let m = box_mass(1.0, Vec3::new(0.1, 0.4, 0.8));
		let mut pose = Pose::IDENTITY;
		let mut mo = Motion {
			angular_velocity: Vec3::new(0.01, 12.0, 0.01),
			..Motion::default()
		};
		let energy = |p: &Pose, w: Vec3| {
			let wb = p.orientation.inverse() * w;
			0.5 * wb.dot(m.local_inertia_tensor * wb)
		};
		let momentum = |p: &Pose, w: Vec3| {
			let wb = p.orientation.inverse() * w;
			(m.local_inertia_tensor * wb).length()
		};
		let e0 = energy(&pose, mo.angular_velocity);
		let l0 = momentum(&pose, mo.angular_velocity);
		let mut prev = e0;
		for _ in 0..2000 {
			step_gyroscopic_rk4(&pose, &mut mo, &m, 1.0 / 240.0);
			pose.orientation = integrate_quat_delta(pose.orientation, mo.angular_velocity / 240.0);
			let e = energy(&pose, mo.angular_velocity);
			assert!(e <= prev * (1.0 + 1e-5), "rotational energy grew: {prev} -> {e}");
			prev = e;
		}
		assert!(prev > 0.5 * e0, "energy should not collapse: {e0} -> {prev}");
		let l = momentum(&pose, mo.angular_velocity);
		assert!((l - l0).abs() / l0 < 0.1, "|L| drifted too far: {l0} -> {l}");
	}
}
