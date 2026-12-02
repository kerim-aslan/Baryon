// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for `baryon_core`.

use baryon_core::{
	BodyFlags, BodyHandle, BodyPairKey, BodyState, BodyType, CollisionFilter, LockAxis, MassProps, Material, Motion,
	PhysicsConstants, PhysicsError, SimFlags, SimulationSettings,
};
use baryon_math::{Mat3, Quat, Vec3};
use core::f32::consts::FRAC_PI_4;
use slotmap::SlotMap;

#[test]
fn constants_and_settings_single_source_and_copy() {
	assert_eq!(PhysicsConstants::LINEAR_SLOP, 0.002);
	assert_eq!(PhysicsConstants::POSITION_CORRECTION_FACTOR, 0.30);
	assert_eq!(PhysicsConstants::MAX_LINEAR_CORRECTION, 0.2);
	assert_eq!(PhysicsConstants::MAX_ANGULAR_CORRECTION, 0.25);
	assert_eq!(PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ, 0.0025);

	let s = SimulationSettings::default();
	let s_copy = s; // Verifies Copy semantics.
	assert_eq!(s, s_copy);
	assert!((s.fixed_time_step - PhysicsConstants::FIXED_TIME_STEP).abs() < 1e-6);
	assert_eq!(s.max_sub_steps, PhysicsConstants::MAX_SUB_STEPS);
	assert_eq!(s.velocity_iterations, PhysicsConstants::VELOCITY_ITERATIONS);
	assert_eq!(s.position_iterations, PhysicsConstants::POSITION_ITERATIONS);
	assert_eq!(s.max_speculative_distance, PhysicsConstants::MAX_SPECULATIVE_DISTANCE);
	assert!(s.sleeping_enabled());
	assert!(!s.substepping_enabled());
	assert!(!s.speculative_contacts_enabled());
	assert!(!s.gyroscopic_torque_enabled());
	assert_eq!(Material::default().rolling_friction, 0.0);

	let mut toggled = s;
	toggled.set_sleeping(false);
	toggled.set_substepping(true);
	toggled.set_speculative_contacts(true);
	toggled.set_gyroscopic_torque(true);
	assert!(!toggled.sleeping_enabled());
	assert!(toggled.substepping_enabled());
	assert!(toggled.speculative_contacts_enabled());
	assert!(toggled.gyroscopic_torque_enabled());

	let bad = SimulationSettings {
		fixed_time_step: -1.0,
		max_sub_steps: 0,
		substep_count: 0,
		thread_count: 0,
		..SimulationSettings::default()
	};
	let clean = bad.sanitized();
	assert_eq!(clean.fixed_time_step, 1e-5);
	assert_eq!(clean.max_sub_steps, 1);
	assert_eq!(clean.substep_count, 1);
	assert_eq!(clean.thread_count, 1);
}

#[test]
fn generational_handles_and_pair_key() {
	let mut map: SlotMap<BodyHandle, usize> = SlotMap::with_key();
	let a = map.insert(1);
	let b1 = map.insert(2);
	let key_ab = BodyPairKey::new(a, b1);
	let key_ba = BodyPairKey::new(b1, a);
	assert_eq!(key_ab, key_ba);

	map.remove(b1);
	let b2 = map.insert(3);
	let key_recycled = BodyPairKey::new(a, b2);
	assert_ne!(b1, b2);
	assert_ne!(key_ab, key_recycled);
}

#[test]
fn bitflags_operations_and_body_state_helpers() {
	let mut lock = LockAxis::LINEAR_X | LockAxis::ANGULAR_Z;
	assert!(lock.contains(LockAxis::LINEAR_X));
	assert!(lock.intersects(LockAxis::ANGULAR_ALL));
	assert!(!lock.contains(LockAxis::ANGULAR_ALL));
	lock &= !LockAxis::LINEAR_X;
	assert_eq!(lock, LockAxis::ANGULAR_Z);
	lock ^= LockAxis::ANGULAR_Z | LockAxis::LINEAR_Y;
	assert_eq!(lock, LockAxis::LINEAR_Y);
	assert_eq!(LockAxis::from_bits_truncate(0xFF), LockAxis::ALL);

	let mut sim_flags = SimFlags::default();
	assert!(sim_flags.contains(SimFlags::SLEEPING));
	sim_flags.set(SimFlags::SUBSTEPPING, true);
	sim_flags.remove(SimFlags::SLEEPING);
	assert_eq!(sim_flags, SimFlags::SUBSTEPPING);

	let mut state = BodyState::default();
	assert!(state.uses_ccd());
	assert!(!state.is_sleeping());
	state.set_sleeping(true);
	state.sleep_timer = 1.0;
	assert!(state.is_sleeping());
	state.wake();
	assert!(!state.is_sleeping());
	assert_eq!(state.sleep_timer, 0.0);

	state.set_ccd(false);
	state.set_ccd_integrated(true);
	state.set_speculative_contacts(true);
	state.set_gyroscopic_torque(true);
	assert!(!state.uses_ccd());
	assert!(state.is_ccd_integrated());
	assert!(state.uses_speculative_contacts());
	assert!(state.uses_gyroscopic_torque());
	assert_eq!(
		state.flags,
		BodyFlags::CCD_INTEGRATED | BodyFlags::USE_SPECULATIVE_CONTACTS | BodyFlags::USE_GYROSCOPIC_TORQUE
	);
}

#[test]
fn collision_filter_32bit_high_bits() {
	let high_a = CollisionFilter {
		layer: 1 << 31,
		mask: 1 << 30,
	};
	let high_b = CollisionFilter {
		layer: 1 << 30,
		mask: 1 << 31,
	};
	let high_c = CollisionFilter {
		layer: 1 << 29,
		mask: 1 << 31,
	};
	assert!(high_a.collides_with(high_b));
	assert!(!high_a.collides_with(high_c));
}

#[test]
fn mass_props_constrained_subspace_inertia_lock_2d() {
	let mut mp = MassProps::default();
	assert_eq!(
		mp.set_local_inertia(Mat3::from_diagonal(Vec3::new(1.0, 1.0, 0.0))),
		Err(PhysicsError::SingularInertiaTensor)
	);

	mp.set_local_inertia(Mat3::from_diagonal(Vec3::new(2.0, 3.0, 5.0)))
		.unwrap();
	mp.update_world_inertia(Quat::from_rotation_z(0.6), BodyType::Dynamic, LockAxis::LOCK_2D);
	assert_eq!(mp.inverse_inertia_tensor.x_axis, Vec3::ZERO);
	assert_eq!(mp.inverse_inertia_tensor.y_axis, Vec3::ZERO);
	assert_eq!(mp.inverse_inertia_tensor.z_axis.x, 0.0);
	assert_eq!(mp.inverse_inertia_tensor.z_axis.y, 0.0);
	assert!((mp.inverse_inertia_tensor.z_axis.z - 0.2).abs() < 1e-5);

	// Off-axis rotation around Y couples local X/Z: exact constrained subspace inverse is 1/(n^T I n).
	let angle = 0.6_f32;
	mp.update_world_inertia(Quat::from_rotation_y(angle), BodyType::Dynamic, LockAxis::LOCK_2D);
	let s = angle.sin();
	let c = angle.cos();
	let expected_izz = (2.0 * s).mul_add(s, 5.0 * c * c);
	assert_eq!(mp.inverse_inertia_tensor.x_axis, Vec3::ZERO);
	assert_eq!(mp.inverse_inertia_tensor.y_axis, Vec3::ZERO);
	assert!((mp.inverse_inertia_tensor.z_axis.z - 1.0 / expected_izz).abs() < 1e-5);

	mp.update_world_inertia(Quat::from_rotation_x(FRAC_PI_4), BodyType::Static, LockAxis::NONE);
	assert_eq!(mp.inverse_inertia_tensor, Mat3::ZERO);

	// Scale invariance for partial angular lock at very large and very small inertia tensors.
	for scale in [1e8_f32, 1e-8_f32] {
		mp.set_local_inertia(Mat3::from_diagonal(Vec3::new(2.0 * scale, 3.0 * scale, 5.0 * scale)))
			.unwrap();
		mp.update_world_inertia(Quat::from_rotation_y(angle), BodyType::Dynamic, LockAxis::LOCK_2D);
		let expected = 1.0 / ((2.0 * scale * s).mul_add(s, 5.0 * scale * c * c));
		let rel_err = (mp.inverse_inertia_tensor.z_axis.z - expected).abs() / expected.abs();
		assert!(rel_err < 1e-4, "scale {scale}: rel_err={rel_err}");
	}
}

#[test]
fn settings_sanitized_guards_non_finite_and_bounds() {
	let dirty = SimulationSettings {
		fixed_time_step: f32::INFINITY,
		max_sub_steps: 0,
		substep_count: 0,
		broad_phase_velocity_expansion: f32::NAN,
		sleep_linear_threshold: -1.0,
		sleep_angular_threshold: f32::INFINITY,
		time_to_sleep: -5.0,
		max_speculative_distance: f32::NEG_INFINITY,
		..SimulationSettings::default()
	};
	let clean = dirty.sanitized();
	assert!(clean.fixed_time_step.is_finite() && clean.fixed_time_step > 0.0);
	assert!(clean.max_sub_steps >= 1);
	assert!(clean.substep_count >= 1);
	assert!(clean.broad_phase_velocity_expansion.is_finite() && clean.broad_phase_velocity_expansion >= 0.0);
	assert!(clean.sleep_linear_threshold.is_finite() && clean.sleep_linear_threshold >= 0.0);
	assert!(clean.sleep_angular_threshold.is_finite() && clean.sleep_angular_threshold >= 0.0);
	assert!(clean.time_to_sleep.is_finite() && clean.time_to_sleep >= 0.0);
	assert!(clean.max_speculative_distance.is_finite() && clean.max_speculative_distance >= 0.0);
}

#[test]
fn error_display_messages() {
	let cases = [
		PhysicsError::BodyNotFound,
		PhysicsError::JointNotFound,
		PhysicsError::InvalidValue("bad mass"),
		PhysicsError::SingularInertiaTensor,
		PhysicsError::DegenerateGeometry,
		PhysicsError::CapacityExceeded,
		PhysicsError::CycleDetected,
	];
	for err in cases {
		let text = err.to_string();
		assert!(!text.is_empty());
		let _: &dyn core::error::Error = &err;
	}
	let _ = Motion::default();
}

#[cfg(feature = "serde")]
#[test]
fn serde_roundtrip() {
	let mut map: SlotMap<BodyHandle, usize> = SlotMap::with_key();
	let h1 = map.insert(10);
	let h2 = map.insert(20);

	let settings = SimulationSettings::default();
	let state = BodyState::default();
	let mass = MassProps::default();
	let mat = Material::default();
	let motion = Motion::default();
	let filter = CollisionFilter::default();
	let lock = LockAxis::LOCK_2D;
	let flags = BodyFlags::USE_CCD | BodyFlags::USE_GYROSCOPIC_TORQUE;
	let pair = BodyPairKey::new(h1, h2);

	assert_eq!(
		serde_json::from_str::<SimulationSettings>(&serde_json::to_string(&settings).unwrap()).unwrap(),
		settings
	);
	assert_eq!(
		serde_json::from_str::<BodyState>(&serde_json::to_string(&state).unwrap()).unwrap(),
		state
	);
	assert_eq!(
		serde_json::from_str::<MassProps>(&serde_json::to_string(&mass).unwrap()).unwrap(),
		mass
	);
	assert_eq!(
		serde_json::from_str::<Material>(&serde_json::to_string(&mat).unwrap()).unwrap(),
		mat
	);
	assert_eq!(
		serde_json::from_str::<Motion>(&serde_json::to_string(&motion).unwrap()).unwrap(),
		motion
	);
	assert_eq!(
		serde_json::from_str::<CollisionFilter>(&serde_json::to_string(&filter).unwrap()).unwrap(),
		filter
	);
	assert_eq!(
		serde_json::from_str::<LockAxis>(&serde_json::to_string(&lock).unwrap()).unwrap(),
		lock
	);
	assert_eq!(
		serde_json::from_str::<BodyFlags>(&serde_json::to_string(&flags).unwrap()).unwrap(),
		flags
	);
	assert_eq!(
		serde_json::from_str::<BodyPairKey>(&serde_json::to_string(&pair).unwrap()).unwrap(),
		pair
	);
	let restored_map: SlotMap<BodyHandle, usize> = serde_json::from_str(&serde_json::to_string(&map).unwrap()).unwrap();
	assert_eq!(restored_map.get(h1), Some(&10));
	assert_eq!(restored_map.get(h2), Some(&20));
}
