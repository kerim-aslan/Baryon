// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

//! End-to-end integration test exercising:
//! 1. Persistent contact cache + sleeping BVH isolation + deterministic CCD wake-up & collapse.
//! 2. 4-ray packet `raycast_batch` vs. single-ray `raycast` bit-exact equivalence across
//!    mixed `static_bvh + dynamic_bvh + sleeping_bvh` worlds (coherent & incoherent bundles).
//! 3. 1T == 2T == 4T == 8T bit-exact determinism across the entire scenario.

use baryon_collision::{RaycastHit, Shape};
use baryon_core::{BodyHandle, BodyType};
use baryon_dynamics::{BodyDesc, PhysicsWorld, QueryFilter};
use baryon_math::{Pose, Vec3};

const DT: f32 = 1.0 / 60.0;
const SETTLE_STEPS: usize = 360;
const SLEEP_VERIFY_STEPS: usize = 30;
const POST_IMPACT_STEPS: usize = 180;

#[derive(Debug, Clone, PartialEq, Eq)]
struct ScenarioResult {
	/// Raw bit patterns of pose (7) + linear/angular vel (6) + sleeping flag (1) per body.
	body_states: Vec<[u32; 14]>,
	/// FNV-1a 64-bit hash over all body states and raycast batch hits.
	state_hash: u64,
	/// Settled height of the pyramid apex before impact.
	apex_settled_y: u32,
	/// Height of the pyramid apex after impact.
	apex_post_impact_y: u32,
	/// Number of pyramid bodies awake after impact.
	awake_after_impact: usize,
	/// Whether the isolated side stack remained asleep after impact.
	isolated_still_sleeping: bool,
	/// Number of active contact manifolds after impact.
	manifold_count_after_impact: usize,
}

fn fnv1a_u32(hash: &mut u64, val: u32) {
	for b in val.to_le_bytes() {
		*hash ^= u64::from(b);
		*hash = hash.wrapping_mul(0x1000_0000_01b3);
	}
}

fn snapshot_bodies(world: &PhysicsWorld, handles: &[BodyHandle]) -> Vec<[u32; 14]> {
	handles
		.iter()
		.map(|&h| {
			let b = world.body(h).expect("body handle valid");
			let p = b.pose.position;
			let q = b.pose.orientation;
			let v = b.motion.linear_velocity;
			let a = b.motion.angular_velocity;
			[
				p.x.to_bits(),
				p.y.to_bits(),
				p.z.to_bits(),
				q.x.to_bits(),
				q.y.to_bits(),
				q.z.to_bits(),
				q.w.to_bits(),
				v.x.to_bits(),
				v.y.to_bits(),
				v.z.to_bits(),
				a.x.to_bits(),
				a.y.to_bits(),
				a.z.to_bits(),
				u32::from(b.is_sleeping()),
			]
		})
		.collect()
}

fn assert_ray_hit_bit_exact(batch: Option<RaycastHit>, single: Option<RaycastHit>, idx: usize, kind: &str) {
	match (batch, single) {
		(None, None) => {}
		(Some(b), Some(s)) => {
			assert_eq!(
				b.distance.to_bits(),
				s.distance.to_bits(),
				"{kind} ray {idx}: distance bits mismatch ({} vs {})",
				b.distance,
				s.distance
			);
			assert_eq!(b.body, s.body, "{kind} ray {idx}: body handle mismatch");
			assert_eq!(
				b.normal.x.to_bits(),
				s.normal.x.to_bits(),
				"{kind} ray {idx}: normal.x bits mismatch"
			);
			assert_eq!(
				b.normal.y.to_bits(),
				s.normal.y.to_bits(),
				"{kind} ray {idx}: normal.y bits mismatch"
			);
			assert_eq!(
				b.normal.z.to_bits(),
				s.normal.z.to_bits(),
				"{kind} ray {idx}: normal.z bits mismatch"
			);
			assert_eq!(
				b.position.x.to_bits(),
				s.position.x.to_bits(),
				"{kind} ray {idx}: position.x bits mismatch"
			);
			assert_eq!(
				b.position.y.to_bits(),
				s.position.y.to_bits(),
				"{kind} ray {idx}: position.y bits mismatch"
			);
			assert_eq!(
				b.position.z.to_bits(),
				s.position.z.to_bits(),
				"{kind} ray {idx}: position.z bits mismatch"
			);
		}
		(b, s) => panic!("{kind} ray {idx}: hit presence mismatch (batch={b:?}, single={s:?})"),
	}
}

fn build_ray_bundles() -> (Vec<(Vec3, Vec3, f32)>, Vec<(Vec3, Vec3, f32)>) {
	// 1. Coherent bundle: parallel/octant-aligned 8x8 sensor grid sweeping across the mixed scene.
	let mut coherent = Vec::with_capacity(64);
	for ix in 0..8 {
		for iy in 0..8 {
			let x = (ix as f32 - 3.5) * 1.4;
			let y = 0.25 + iy as f32 * 0.65;
			let origin = Vec3::new(x, y, -12.0);
			let dir = Vec3::new(0.05, -0.02, 1.0).normalize();
			coherent.push((origin, dir, 45.0));
		}
	}

	// 2. Incoherent bundle: deterministic pseudo-random origins and opposite/varied octant directions
	//    (including 67 rays to also cover the remainder path beyond 4-ray packets).
	let mut incoherent = Vec::with_capacity(67);
	let mut seed: u32 = 0x9E37_79B9;
	let mut next_unit = || -> f32 {
		seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
		((seed >> 8) as f32 / 16_777_215.0) * 2.0 - 1.0
	};
	for i in 0..67 {
		let ox = next_unit() * 14.0;
		let oy = 0.5 + (next_unit() + 1.0) * 4.0;
		let oz = next_unit() * 14.0;
		let dx = next_unit();
		let dy = next_unit() * 0.6 - 0.2;
		let dz = next_unit();
		let dir = Vec3::new(dx, dy, dz).normalize();
		// Alternate targeting toward origin vs outward to exercise hits + misses + opposite octants.
		let final_dir = if i % 2 == 0 {
			(Vec3::new(0.0, 1.5, 0.0) - Vec3::new(ox, oy, oz)).normalize()
		} else {
			dir
		};
		incoherent.push((Vec3::new(ox, oy, oz), final_dir, 50.0));
	}

	(coherent, incoherent)
}

fn run_full_scenario(threads: usize) -> ScenarioResult {
	let mut world = PhysicsWorld::new();
	let mut settings = *world.settings();
	settings.thread_count = threads;
	world.set_settings(settings);
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	let mut all_handles = Vec::new();

	// Static floor (static_bvh)
	let floor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(40.0, 0.5, 40.0),
			},
			body_type: BodyType::Static,
			friction: 0.7,
			..Default::default()
		})
		.expect("floor");
	all_handles.push(floor);

	// Main 3D pyramid of dynamic boxes: 4x4 + 3x3 + 2x2 + 1x1 = 30 boxes
	let mut pyramid = Vec::with_capacity(30);
	let spacing = 1.04_f32;
	for layer in 0..4usize {
		let side = 4 - layer;
		let offset = -0.5 * (side as f32 - 1.0) * spacing;
		let y = 0.5 + layer as f32 * 1.0;
		for ix in 0..side {
			for iz in 0..side {
				let x = offset + ix as f32 * spacing;
				let z = offset + iz as f32 * spacing;
				let h = world
					.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(x, y, z)),
						shape: Shape::Box {
							half_extents: Vec3::splat(0.5),
						},
						mass: 1.0,
						friction: 0.7,
						restitution: 0.05,
						..Default::default()
					})
					.expect("pyramid box");
				pyramid.push(h);
				all_handles.push(h);
			}
		}
	}
	let apex = *pyramid.last().expect("apex box");

	// Isolated side stack (stays in sleeping_bvh even after projectile hits the main pyramid)
	let mut isolated = Vec::with_capacity(2);
	for i in 0..2 {
		let h = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(14.0, 0.5 + i as f32, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 1.0,
				friction: 0.7,
				..Default::default()
			})
			.expect("isolated box");
		isolated.push(h);
		all_handles.push(h);
	}

	// Phase 1: Settle until all dynamic bodies sleep cleanly.
	for _ in 0..SETTLE_STEPS {
		world.step(DT);
	}
	for &h in pyramid.iter().chain(isolated.iter()) {
		assert!(
			world.body(h).unwrap().is_sleeping(),
			"expected body to be sleeping after {SETTLE_STEPS} settle steps (threads={threads})"
		);
	}
	assert!(
		!world.manifolds().is_empty(),
		"persistent contact manifolds should exist for settled stack"
	);

	// Verify sleeping_bvh isolation without drift over extra steps.
	let before_sleep_hold = snapshot_bodies(&world, &all_handles);
	for _ in 0..SLEEP_VERIFY_STEPS {
		world.step(DT);
	}
	let after_sleep_hold = snapshot_bodies(&world, &all_handles);
	assert_eq!(
		before_sleep_hold, after_sleep_hold,
		"sleeping bodies drifted during sleep hold (threads={threads})"
	);
	let apex_settled_y = world.body(apex).unwrap().pose.position.y;

	// Phase 2: Launch high-speed CCD projectile into the sleeping pyramid.
	let projectile = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.5, -18.0)),
			shape: Shape::Sphere { radius: 0.45 },
			mass: 4.0,
			use_ccd: true,
			linear_velocity: Vec3::new(0.0, 0.0, 50.0),
			restitution: 0.2,
			friction: 0.5,
			..Default::default()
		})
		.expect("projectile");
	all_handles.push(projectile);

	for _ in 0..POST_IMPACT_STEPS {
		world.step(DT);
	}

	let awake_after_impact = pyramid.iter().filter(|&&h| !world.body(h).unwrap().is_sleeping()).count();
	assert!(
		awake_after_impact >= 10,
		"expected CCD projectile to wake up pyramid island, got awake={awake_after_impact}"
	);

	let isolated_still_sleeping = isolated.iter().all(|&h| world.body(h).unwrap().is_sleeping());
	assert!(
		isolated_still_sleeping,
		"isolated side stack should remain in sleeping_bvh"
	);

	let apex_post_impact_y = world.body(apex).unwrap().pose.position.y;
	assert!(
		apex_post_impact_y < apex_settled_y - 0.5,
		"pyramid apex should collapse after impact: settled={apex_settled_y}, post={apex_post_impact_y}"
	);

	let manifold_count_after_impact = world.manifolds().len();
	assert!(
		manifold_count_after_impact > 0,
		"expected refreshed contact manifolds after impact"
	);

	// Phase 3: 4-ray packet raycast_batch vs single-ray raycast equivalence
	// across mixed static_bvh + dynamic_bvh + sleeping_bvh.
	let (coherent_rays, incoherent_rays) = build_ray_bundles();
	let mut batch_hits = Vec::new();
	let mut state_hash: u64 = 0xcbf2_9ce4_8422_2325;

	world.raycast_batch(&coherent_rays, QueryFilter::ALL, &mut batch_hits);
	assert_eq!(batch_hits.len(), coherent_rays.len());
	let mut coherent_hit_count = 0usize;
	for (i, &(origin, dir, max_dist)) in coherent_rays.iter().enumerate() {
		let single = world.raycast(origin, dir, max_dist, u32::MAX);
		assert_ray_hit_bit_exact(batch_hits[i], single, i, "coherent");
		if let Some(h) = batch_hits[i] {
			coherent_hit_count += 1;
			fnv1a_u32(&mut state_hash, h.distance.to_bits());
			fnv1a_u32(&mut state_hash, h.normal.x.to_bits());
			fnv1a_u32(&mut state_hash, h.normal.y.to_bits());
			fnv1a_u32(&mut state_hash, h.normal.z.to_bits());
		}
	}
	assert!(coherent_hit_count > 0, "expected coherent rays to hit scene");

	world.raycast_batch(&incoherent_rays, QueryFilter::ALL, &mut batch_hits);
	assert_eq!(batch_hits.len(), incoherent_rays.len());
	let mut incoherent_hit_count = 0usize;
	for (i, &(origin, dir, max_dist)) in incoherent_rays.iter().enumerate() {
		let single = world.raycast(origin, dir, max_dist, u32::MAX);
		assert_ray_hit_bit_exact(batch_hits[i], single, i, "incoherent");
		if let Some(h) = batch_hits[i] {
			incoherent_hit_count += 1;
			fnv1a_u32(&mut state_hash, h.distance.to_bits());
			fnv1a_u32(&mut state_hash, h.normal.x.to_bits());
			fnv1a_u32(&mut state_hash, h.normal.y.to_bits());
			fnv1a_u32(&mut state_hash, h.normal.z.to_bits());
		}
	}
	assert!(incoherent_hit_count > 0, "expected incoherent rays to hit scene");

	let body_states = snapshot_bodies(&world, &all_handles);
	for state in &body_states {
		for &bits in state {
			fnv1a_u32(&mut state_hash, bits);
		}
	}

	ScenarioResult {
		body_states,
		state_hash,
		apex_settled_y: apex_settled_y.to_bits(),
		apex_post_impact_y: apex_post_impact_y.to_bits(),
		awake_after_impact,
		isolated_still_sleeping,
		manifold_count_after_impact,
	}
}

#[test]
fn full_feature_integration_and_1_2_4_8_thread_determinism() {
	let ref_res = run_full_scenario(1);
	for threads in [2usize, 4, 8] {
		let res = run_full_scenario(threads);
		assert_eq!(
			res.state_hash, ref_res.state_hash,
			"state_hash diverged for thread_count={threads}"
		);
		assert_eq!(
			res.body_states, ref_res.body_states,
			"body_states diverged for thread_count={threads}"
		);
		assert_eq!(res.apex_settled_y, ref_res.apex_settled_y);
		assert_eq!(res.apex_post_impact_y, ref_res.apex_post_impact_y);
		assert_eq!(res.awake_after_impact, ref_res.awake_after_impact);
		assert_eq!(res.isolated_still_sleeping, ref_res.isolated_still_sleeping);
		assert_eq!(res.manifold_count_after_impact, ref_res.manifold_count_after_impact);
	}
}
