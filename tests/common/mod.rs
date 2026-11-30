// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Shared helpers for Baryon top-level end-to-end integration tests.

#![allow(dead_code)]

use baryon::collision::ContactManifold;
use baryon::handles::BodyPairKey;
use baryon::math::{Pose, Quat, Vec3};
use baryon::{BodyDesc, BodyHandle, BodyType, BodyView, JointHandle, PhysicsWorld, Shape};
use baryon::world::Joint;

pub const DT: f32 = 1.0 / 60.0;

#[must_use]
pub fn world_with_threads(thread_count: usize) -> PhysicsWorld {
	let mut world = PhysicsWorld::new();
	let mut settings = *world.settings();
	settings.thread_count = thread_count.max(1);
	world.set_settings(settings);
	world
}

pub fn add_static_box(world: &mut PhysicsWorld, pos: Vec3, half_extents: Vec3) -> BodyHandle {
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(pos),
			shape: Shape::Box { half_extents },
			body_type: BodyType::Static,
			..Default::default()
		})
		.expect("failed to create static box")
}

pub fn add_dynamic_box(world: &mut PhysicsWorld, pos: Vec3, half_extents: Vec3, mass: f32) -> BodyHandle {
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(pos),
			shape: Shape::Box { half_extents },
			body_type: BodyType::Dynamic,
			mass,
			..Default::default()
		})
		.expect("failed to create dynamic box")
}

pub fn add_dynamic_sphere(world: &mut PhysicsWorld, pos: Vec3, radius: f32, mass: f32) -> BodyHandle {
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(pos),
			shape: Shape::Sphere { radius },
			body_type: BodyType::Dynamic,
			mass,
			..Default::default()
		})
		.expect("failed to create dynamic sphere")
}

#[inline]
fn assert_vec3_bits_eq(label: &str, a: Vec3, b: Vec3) {
	assert_eq!(
		[a.x.to_bits(), a.y.to_bits(), a.z.to_bits()],
		[b.x.to_bits(), b.y.to_bits(), b.z.to_bits()],
		"{label} Vec3 bit mismatch: {a:?} vs {b:?}"
	);
}

#[inline]
fn assert_quat_bits_eq(label: &str, a: Quat, b: Quat) {
	assert_eq!(
		[a.x.to_bits(), a.y.to_bits(), a.z.to_bits(), a.w.to_bits()],
		[b.x.to_bits(), b.y.to_bits(), b.z.to_bits(), b.w.to_bits()],
		"{label} Quat bit mismatch: {a:?} vs {b:?}"
	);
}

pub fn assert_worlds_bit_identical(a: &PhysicsWorld, b: &PhysicsWorld) {
	assert_eq!(a.body_count(), b.body_count(), "body_count mismatch");
	assert_eq!(a.joint_count(), b.joint_count(), "joint_count mismatch");

	let mut bodies_a: Vec<BodyView<'_>> = a.iter_bodies().collect();
	let mut bodies_b: Vec<BodyView<'_>> = b.iter_bodies().collect();
	bodies_a.sort_unstable_by_key(|v| v.handle);
	bodies_b.sort_unstable_by_key(|v| v.handle);
	assert_eq!(bodies_a.len(), bodies_b.len(), "iter_bodies length mismatch");

	for (ba, bb) in bodies_a.iter().zip(bodies_b.iter()) {
		assert_eq!(ba.handle, bb.handle, "BodyHandle mismatch");
		assert_vec3_bits_eq("pose.position", ba.pose.position, bb.pose.position);
		assert_quat_bits_eq("pose.orientation", ba.pose.orientation, bb.pose.orientation);
		assert_vec3_bits_eq(
			"motion.linear_velocity",
			ba.motion.linear_velocity,
			bb.motion.linear_velocity,
		);
		assert_vec3_bits_eq(
			"motion.angular_velocity",
			ba.motion.angular_velocity,
			bb.motion.angular_velocity,
		);
		assert_eq!(
			ba.state.is_sleeping(),
			bb.state.is_sleeping(),
			"is_sleeping mismatch for {:?}",
			ba.handle
		);
		assert_eq!(
			ba.state.is_ccd_integrated(),
			bb.state.is_ccd_integrated(),
			"ccd_integrated mismatch for {:?}",
			ba.handle
		);
		assert_eq!(ba.pose, bb.pose);
		assert_eq!(ba.motion, bb.motion);
		assert_eq!(ba.mass_props, bb.mass_props);
		assert_eq!(ba.material, bb.material);
		assert_eq!(ba.state, bb.state);
		assert_eq!(ba.collider.shape, bb.collider.shape);
		assert_eq!(ba.collider.local_aabb, bb.collider.local_aabb);
		assert_eq!(ba.collider.filter, bb.collider.filter);
		assert_eq!(ba.collider.is_trigger, bb.collider.is_trigger);
		assert_eq!(ba.linkage, bb.linkage);
	}

	let mut joints_a: Vec<(JointHandle, &Joint)> = a.iter_joints().collect();
	let mut joints_b: Vec<(JointHandle, &Joint)> = b.iter_joints().collect();
	joints_a.sort_unstable_by_key(|(h, _)| *h);
	joints_b.sort_unstable_by_key(|(h, _)| *h);
	assert_eq!(joints_a, joints_b, "iter_joints mismatch");

	let mut manifolds_a: Vec<(BodyPairKey, &ContactManifold)> = a
		.manifolds()
		.iter()
		.map(|m| (BodyPairKey::new(m.body_a, m.body_b), m))
		.collect();
	let mut manifolds_b: Vec<(BodyPairKey, &ContactManifold)> = b
		.manifolds()
		.iter()
		.map(|m| (BodyPairKey::new(m.body_a, m.body_b), m))
		.collect();
	manifolds_a.sort_unstable_by_key(|(k, _)| *k);
	manifolds_b.sort_unstable_by_key(|(k, _)| *k);
	assert_eq!(manifolds_a, manifolds_b, "manifolds mismatch");

	assert_eq!(
		a.last_collision_events(),
		b.last_collision_events(),
		"last_collision_events mismatch"
	);
	assert_eq!(
		a.last_joint_break_events(),
		b.last_joint_break_events(),
		"last_joint_break_events mismatch"
	);

	#[cfg(feature = "serde")]
	{
		let snap_a = a.save_snapshot();
		let mut snap_b = b.save_snapshot();
		snap_b.settings.thread_count = snap_a.settings.thread_count;
		let bytes_a = serde_json::to_vec(&snap_a).expect("serialize snapshot A");
		let bytes_b = serde_json::to_vec(&snap_b).expect("serialize snapshot B");
		assert_eq!(bytes_a, bytes_b, "serialized WorldSnapshot byte mismatch");
	}
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ProfileSummary {
	pub broadphase_median_ms: f64,
	pub solver_median_ms: f64,
	pub integrator_median_ms: f64,
	pub total_median_ms: f64,
	pub broadphase_sum_ms: f64,
	pub solver_sum_ms: f64,
	pub integrator_sum_ms: f64,
	pub total_sum_ms: f64,
	pub min_island_count: usize,
	pub max_island_count: usize,
	pub max_broadphase_pairs: usize,
	pub max_contact_count: usize,
}

fn median_f64(values: &mut [f64]) -> f64 {
	if values.is_empty() {
		return 0.0;
	}
	values.sort_by(f64::total_cmp);
	let mid = values.len() / 2;
	if values.len() % 2 == 1 {
		values[mid]
	} else {
		0.5 * (values[mid - 1] + values[mid])
	}
}

pub fn measure_profile_summary(
	world: &mut PhysicsWorld,
	warmup_steps: usize,
	measured_steps: usize,
	dt: f32,
) -> ProfileSummary {
	for _ in 0..warmup_steps {
		world.step(dt);
	}
	if measured_steps == 0 {
		return ProfileSummary::default();
	}

	let mut bp = Vec::with_capacity(measured_steps);
	let mut sol = Vec::with_capacity(measured_steps);
	let mut integ = Vec::with_capacity(measured_steps);
	let mut tot = Vec::with_capacity(measured_steps);

	let mut summary = ProfileSummary {
		min_island_count: usize::MAX,
		..Default::default()
	};

	for _ in 0..measured_steps {
		world.step(dt);
		let p = *world.last_step_profile();
		bp.push(p.broadphase_ms);
		sol.push(p.solver_ms);
		integ.push(p.integrator_ms);
		tot.push(p.total_ms);

		summary.broadphase_sum_ms += p.broadphase_ms;
		summary.solver_sum_ms += p.solver_ms;
		summary.integrator_sum_ms += p.integrator_ms;
		summary.total_sum_ms += p.total_ms;

		summary.min_island_count = summary.min_island_count.min(p.island_count);
		summary.max_island_count = summary.max_island_count.max(p.island_count);
		summary.max_broadphase_pairs = summary.max_broadphase_pairs.max(p.broadphase_pair_count);
		summary.max_contact_count = summary.max_contact_count.max(p.contact_count);
	}

	summary.broadphase_median_ms = median_f64(&mut bp);
	summary.solver_median_ms = median_f64(&mut sol);
	summary.integrator_median_ms = median_f64(&mut integ);
	summary.total_median_ms = median_f64(&mut tot);
	summary
}
