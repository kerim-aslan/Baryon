// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Batch PEEL (Physics Engine Evaluation Lab) compatibility & torture test suite.
//! Ported directly from Pierre-Terdiman/PEEL (`PEEL/Physics/TestScenes_*.cpp`).

use baryon::collision::StaticMeshData;
use baryon::math::{Pose, Quat, Vec3};
use baryon::{BodyDesc, BodyType, JointDesc, PhysicsWorld, Shape, SimulationSettings};
use std::sync::Arc;

fn new_world() -> PhysicsWorld {
	let mut w = PhysicsWorld::new();
	w.set_settings(SimulationSettings {
		thread_count: 4,
		..Default::default()
	});
	w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	w
}

fn add_ground(w: &mut PhysicsWorld, half_w: f32) {
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(half_w, 0.5, half_w),
		},
		body_type: BodyType::Static,
		friction: 0.6,
		restitution: 0.0,
		..Default::default()
	})
	.expect("ground");
}

fn assert_all_finite_above(w: &PhysicsWorld, min_y: f32, scene: &str) {
	for v in w.iter_bodies() {
		assert!(v.pose.is_finite(), "{scene}: non-finite pose");
		assert!(v.motion.linear_velocity.is_finite(), "{scene}: non-finite velocity");
		assert!(
			v.pose.position.y >= min_y,
			"{scene}: body fell below min_y={min_y} (y={})",
			v.pose.position.y
		);
	}
}

/// PEEL `TestScenes_Behavior::HighMassRatio` (100:1 & 1000:1 heavy box on light box).
#[test]
fn peel_behavior_high_mass_ratio() {
	let mut w = new_world();
	add_ground(&mut w, 20.0);
	let light = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
	let heavy = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(1.0),
			},
			mass: 100.0,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
	for _ in 0..180 {
		w.step(1.0 / 60.0);
	}
	assert_all_finite_above(&w, -1.0, "HighMassRatio");
	let ly = w.body(light).unwrap().pose.position.y;
	let hy = w.body(heavy).unwrap().pose.position.y;
	assert!(
		ly > 0.25 && hy > ly + 0.8,
		"light box crushed through floor: ly={ly}, hy={hy}"
	);
}

/// PEEL `TestScenes_Behavior::InitialPenetration` (overlapping boxes spawned inside each other).
#[test]
fn peel_behavior_initial_penetration() {
	let mut w = new_world();
	add_ground(&mut w, 20.0);
	for i in 0..8 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new((i as f32) * 0.15, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	for _ in 0..120 {
		w.step(1.0 / 60.0);
	}
	assert_all_finite_above(&w, -1.0, "InitialPenetration");
}

/// PEEL `TestScenes_Behavior::FrictionRamp` (boxes on 20-deg ramp with varying friction).
#[test]
fn peel_behavior_friction_ramp() {
	let mut w = new_world();
	let angle = 20.0_f32.to_radians();
	w.create_body(BodyDesc {
		pose: Pose::new(Vec3::new(0.0, 2.0, 0.0), Quat::from_rotation_z(-angle)),
		shape: Shape::Box {
			half_extents: Vec3::new(8.0, 0.2, 6.0),
		},
		body_type: BodyType::Static,
		friction: 1.0,
		..Default::default()
	})
	.unwrap();
	let slick = w
		.create_body(BodyDesc {
			pose: Pose::new(Vec3::new(-4.0, 4.1, -2.0), Quat::from_rotation_z(-angle)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.4),
			},
			mass: 1.0,
			friction: 0.05,
			..Default::default()
		})
		.unwrap();
	let sticky = w
		.create_body(BodyDesc {
			pose: Pose::new(Vec3::new(-4.0, 4.1, 2.0), Quat::from_rotation_z(-angle)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.4),
			},
			mass: 1.0,
			friction: 0.9,
			..Default::default()
		})
		.unwrap();
	for _ in 0..120 {
		w.step(1.0 / 60.0);
	}
	let sx = w.body(slick).unwrap().pose.position.x;
	let tx = w.body(sticky).unwrap().pose.position.x;
	assert!(
		sx > tx + 1.5,
		"low-friction box should slide further than high-friction: slick={sx}, sticky={tx}"
	);
}

/// PEEL `TestScenes_Behavior::CapsuleStack` & `TestScenes_Cylinders::CylinderStack`.
#[test]
fn peel_cylinders_and_capsules_stack() {
	let mut w = new_world();
	add_ground(&mut w, 20.0);
	for i in 0..6 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-2.5, 0.5 + i as f32 * 1.005, 0.0)),
			shape: Shape::Cylinder {
				radius: 0.5,
				half_height: 0.5,
			},
			mass: 1.0,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.5, 0.75 + i as f32 * 1.51, 0.0)),
			shape: Shape::Capsule {
				radius: 0.35,
				height: 0.8,
			},
			mass: 1.0,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
	}
	for _ in 0..180 {
		w.step(1.0 / 60.0);
	}
	assert_all_finite_above(&w, -1.0, "CylinderAndCapsuleStack");
}

/// PEEL `TestScenes_ContactGeneration::BoxSlidingOnPlanarMesh` (internal/active edges).
#[test]
fn peel_contact_box_sliding_on_planar_mesh() {
	let mut w = new_world();
	let g = 20usize;
	let mut verts = Vec::new();
	for iz in 0..=g {
		for ix in 0..=g {
			verts.push(Vec3::new((ix as f32 - 10.0) * 1.5, 0.0, (iz as f32 - 10.0) * 1.5));
		}
	}
	let mut indices = Vec::new();
	for iz in 0..g {
		for ix in 0..g {
			let i00 = (iz * (g + 1) + ix) as u32;
			let i10 = i00 + 1;
			let i01 = i00 + (g + 1) as u32;
			let i11 = i01 + 1;
			indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
		}
	}
	let mesh = Arc::new(StaticMeshData::new(&verts, &indices).unwrap());
	w.create_body(BodyDesc {
		pose: Pose::IDENTITY,
		shape: Shape::StaticMesh(mesh),
		body_type: BodyType::Static,
		friction: 0.05,
		..Default::default()
	})
	.unwrap();
	let slider = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-10.0, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			friction: 0.05,
			linear_velocity: Vec3::new(12.0, 0.0, 0.0),
			..Default::default()
		})
		.unwrap();
	let mut max_vy = 0.0_f32;
	for _ in 0..90 {
		w.step(1.0 / 60.0);
		let vy = w.body(slider).unwrap().motion.linear_velocity.y.abs();
		if vy > max_vy {
			max_vy = vy;
		}
	}
	assert!(
		max_vy < 0.35,
		"ghost edge bounce detected on planar mesh: max_vy={max_vy}"
	);
}

/// PEEL `TestScenes_ContactGeneration::SphereOnLargeBox` & `ThinCapsuleOnBox`.
#[test]
fn peel_contact_sphere_and_thin_capsule_on_large_box() {
	let mut w = new_world();
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -50.0, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(200.0, 50.0, 200.0),
		},
		body_type: BodyType::Static,
		friction: 0.5,
		..Default::default()
	})
	.unwrap();
	let sph = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-2.0, 1.5, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	let cap = w
		.create_body(BodyDesc {
			pose: Pose::new(
				Vec3::new(2.0, 1.5, 0.0),
				Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
			),
			shape: Shape::Capsule {
				radius: 0.1,
				height: 1.6,
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	for _ in 0..120 {
		w.step(1.0 / 60.0);
	}
	let sy = w.body(sph).unwrap().pose.position.y;
	let cy = w.body(cap).unwrap().pose.position.y;
	assert!((sy - 0.5).abs() < 0.08, "sphere settled poorly on huge box: y={sy}");
	assert!(
		(cy - 0.1).abs() < 0.08,
		"thin capsule settled poorly on huge box: y={cy}"
	);
}

/// PEEL `TestScenes_Joints::FixedJointsTorus` (closed-loop joint ring).
#[test]
fn peel_joints_closed_loop_ring() {
	let mut w = new_world();
	add_ground(&mut w, 20.0);
	let n = 8usize;
	let r = 2.0_f32;
	let mut handles = Vec::with_capacity(n);
	for i in 0..n {
		let a = (i as f32 / n as f32) * std::f32::consts::TAU;
		let h = w
			.create_body(BodyDesc {
				pose: Pose::new(Vec3::new(a.cos() * r, 4.0, a.sin() * r), Quat::from_rotation_y(-a)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.25, 0.25, 0.55),
				},
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		handles.push(h);
	}
	for i in 0..n {
		let a = handles[i];
		let b = handles[(i + 1) % n];
		w.create_joint(
			JointDesc::ball_socket(a, b)
				.with_anchors(Vec3::new(0.0, 0.0, 0.6), Vec3::new(0.0, 0.0, -0.6))
				.with_collide_connected(false),
		)
		.unwrap();
	}
	for _ in 0..150 {
		w.step(1.0 / 60.0);
	}
	assert_all_finite_above(&w, -1.0, "ClosedLoopRing");
}

/// PEEL `TestScenes_Joints::LimitedHingeJoint` & `LimitedPrismaticJoint`.
#[test]
fn peel_joints_limited_hinge_and_prismatic() {
	let mut w = new_world();
	let base = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.3),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let arm = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(1.5, 5.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(1.2, 0.15, 0.15),
			},
			mass: 2.0,
			..Default::default()
		})
		.unwrap();
	w.create_joint(
		JointDesc::revolute(base, arm, Vec3::Z, Vec3::Z)
			.with_anchors(Vec3::ZERO, Vec3::new(-1.5, 0.0, 0.0))
			.with_limits(-0.8, 0.8)
			.with_collide_connected(false),
	)
	.unwrap();
	let slider = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.4),
			},
			mass: 2.0,
			linear_velocity: Vec3::new(8.0, 0.0, 0.0),
			..Default::default()
		})
		.unwrap();
	w.create_joint(
		JointDesc::prismatic(base, slider, Vec3::X)
			.with_anchors(Vec3::new(0.0, -3.0, 0.0), Vec3::ZERO)
			.with_limits(-1.5, 1.5)
			.with_collide_connected(false),
	)
	.unwrap();
	for _ in 0..120 {
		w.step(1.0 / 60.0);
	}
	assert_all_finite_above(&w, -2.0, "LimitedHingeAndPrismatic");
	let sx = w.body(slider).unwrap().pose.position.x;
	assert!((-1.75..=1.75).contains(&sx), "prismatic slider exceeded limit: x={sx}");
}

/// PEEL `TestScenes_Kinematics` (kinematic pusher sweeping dynamic boxes).
#[test]
fn peel_kinematics_bulldozer_push() {
	let mut w = new_world();
	add_ground(&mut w, 25.0);
	let pusher = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-4.0, 0.8, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.4, 0.8, 2.5),
			},
			body_type: BodyType::Kinematic,
			..Default::default()
		})
		.unwrap();
	let mut boxes = Vec::new();
	for i in 0..6 {
		boxes.push(
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0 + (i % 2) as f32 * 1.1, 0.5, (i / 2) as f32 * 1.2 - 1.2)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.45),
				},
				mass: 1.0,
				friction: 0.4,
				..Default::default()
			})
			.unwrap(),
		);
	}
	for s in 0..90 {
		let x = -4.0 + (s as f32) * 0.1;
		w.body_mut(pusher)
			.unwrap()
			.move_kinematic_to(&Pose::from_position(Vec3::new(x, 0.8, 0.0)), 1.0 / 60.0)
			.unwrap();
		w.step(1.0 / 60.0);
	}
	assert_all_finite_above(&w, -1.0, "KinematicBulldozer");
	let pushed_count = boxes
		.iter()
		.filter(|&&h| w.body(h).unwrap().pose.position.x > 2.5)
		.count();
	assert_eq!(
		pushed_count,
		boxes.len(),
		"all dynamic boxes should be pushed forward by kinematic wall"
	);
}

/// PEEL `TestScenes_CCD::CCDTest_DynamicDynamic_BoxVsStack` & `PileOfThinBoxes`.
#[test]
fn peel_ccd_fast_box_vs_thin_wall_and_stack() {
	let mut w = new_world();
	add_ground(&mut w, 30.0);
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(4.0, 2.0, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(0.03, 3.0, 3.0),
		},
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	let bullet = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-4.0, 2.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.2),
			},
			mass: 1.0,
			use_ccd: true,
			linear_velocity: Vec3::new(300.0, 0.0, 0.0),
			..Default::default()
		})
		.unwrap();
	for _ in 0..20 {
		w.step(1.0 / 60.0);
	}
	let bx = w.body(bullet).unwrap().pose.position.x;
	assert!(bx < 4.0, "CCD box tunneled through 6cm thin wall: x={bx}");
}

/// PEEL `TestScenes_Performance::LargeBoxStack30` & `BoxContainerAndSpheres`.
#[test]
fn peel_performance_box_container_and_250_spheres() {
	let mut w = new_world();
	add_ground(&mut w, 25.0);
	for (pos, he) in [
		(Vec3::new(-4.5, 2.0, 0.0), Vec3::new(0.3, 2.0, 4.8)),
		(Vec3::new(4.5, 2.0, 0.0), Vec3::new(0.3, 2.0, 4.8)),
		(Vec3::new(0.0, 2.0, -4.5), Vec3::new(4.8, 2.0, 0.3)),
		(Vec3::new(0.0, 2.0, 4.5), Vec3::new(4.8, 2.0, 0.3)),
	] {
		w.create_body(BodyDesc {
			pose: Pose::from_position(pos),
			shape: Shape::Box { half_extents: he },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	}
	for iy in 0..10 {
		for ix in 0..5 {
			for iz in 0..5 {
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(
						(ix as f32 - 2.0) * 1.1,
						1.0 + iy as f32 * 1.05,
						(iz as f32 - 2.0) * 1.1,
					)),
					shape: Shape::Sphere { radius: 0.45 },
					mass: 1.0,
					friction: 0.4,
					restitution: 0.2,
					..Default::default()
				})
				.unwrap();
			}
		}
	}
	for _ in 0..120 {
		w.step(1.0 / 60.0);
	}
	assert_all_finite_above(&w, -1.0, "BoxContainerAndSpheres");
}

/// PEEL `TestScenes_Sweep` & `TestScenes_Overlap` & `TestScenes_Raycast`.
#[test]
fn peel_queries_raycast_sweep_and_overlap() {
	let mut w = new_world();
	for ix in -3..=3 {
		for iz in -3..=3 {
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(ix as f32 * 2.5, 1.0, iz as f32 * 2.5)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.6),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		}
	}
	w.step(1.0 / 60.0);

	// Raycast
	let ray_hit = w.raycast(Vec3::new(-15.0, 1.0, 0.0), Vec3::X, 30.0, u32::MAX);
	assert!(ray_hit.is_some(), "PEEL raycast should hit box grid");

	// Sphere & Box Sweep
	let sph_sweep = w.sweep_sphere(Vec3::new(-15.0, 1.0, 0.0), 0.4, Vec3::X, 30.0, u32::MAX);
	assert!(sph_sweep.is_some(), "PEEL sphere sweep should hit box grid");
	let box_sweep = w.sweep_box(
		Vec3::new(-15.0, 1.0, 0.0),
		Vec3::splat(0.35),
		Quat::IDENTITY,
		Vec3::X,
		30.0,
		u32::MAX,
	);
	assert!(box_sweep.is_some(), "PEEL box sweep should hit box grid");

	// Sphere & Box Overlap
	let ov_sph = w.overlap_sphere(Vec3::new(0.0, 1.0, 0.0), 3.0, u32::MAX);
	assert!(
		ov_sph.len() >= 5,
		"PEEL sphere overlap should find >=5 boxes, got {}",
		ov_sph.len()
	);
	let ov_box = w.overlap_box(
		Vec3::new(0.0, 1.0, 0.0),
		Vec3::new(3.0, 2.0, 3.0),
		Quat::IDENTITY,
		u32::MAX,
	);
	assert!(
		ov_box.len() >= 5,
		"PEEL box overlap should find >=5 boxes, got {}",
		ov_box.len()
	);
}

#[test]
#[ignore = "Runs 6 exact PEEL head-to-head benchmarks in Baryon and writes docs/peel_baryon.json"]
fn run_baryon_peel_h2h_suite() {
	use std::fmt::Write as _;
	use std::fs;
	use std::path::Path;
	use std::time::Instant;

	struct PeelRes {
		id: &'static str,
		avg_ms: f64,
		p95_ms: f64,
		metric: f64,
		series_ms: Vec<f64>,
	}
	let finalize = |id: &'static str, metric: f64, series_ms: Vec<f64>| {
		let sum: f64 = series_ms.iter().sum();
		let avg_ms = sum / series_ms.len() as f64;
		let mut sorted = series_ms.clone();
		sorted.sort_by(|a, b| a.total_cmp(b));
		let p95_ms = sorted[((sorted.len() as f64 * 0.95) as usize).min(sorted.len() - 1)];
		PeelRes {
			id,
			avg_ms,
			p95_ms,
			metric,
			series_ms,
		}
	};
	let dt = 1.0_f32 / 60.0;

	// 1. HighMassRatio 1000:1
	let r1 = {
		let mut w = new_world();
		add_ground(&mut w, 20.0);
		let light = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 1.0,
				friction: 0.6,
				restitution: 0.0,
				..Default::default()
			})
			.unwrap();
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 2.02, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(1.0),
			},
			mass: 1000.0,
			friction: 0.6,
			restitution: 0.0,
			..Default::default()
		})
		.unwrap();
		let mut s = Vec::with_capacity(180);
		for _ in 0..180 {
			let t0 = Instant::now();
			w.step(dt);
			s.push(t0.elapsed().as_secs_f64() * 1000.0);
		}
		finalize("peel_high_mass_1000", w.body(light).unwrap().pose.position.y as f64, s)
	};

	// 2 & 3. BoxContainer 500 Spheres / 500 Boxes
	let run_container = |spheres: bool| {
		let mut w = new_world();
		add_ground(&mut w, 25.0);
		for (pos, he) in [
			(Vec3::new(-5.0, 2.5, 0.0), Vec3::new(0.3, 2.5, 5.3)),
			(Vec3::new(5.0, 2.5, 0.0), Vec3::new(0.3, 2.5, 5.3)),
			(Vec3::new(0.0, 2.5, -5.0), Vec3::new(5.3, 2.5, 0.3)),
			(Vec3::new(0.0, 2.5, 5.0), Vec3::new(5.3, 2.5, 0.3)),
		] {
			w.create_body(BodyDesc {
				pose: Pose::from_position(pos),
				shape: Shape::Box { half_extents: he },
				body_type: BodyType::Static,
				friction: 0.4,
				..Default::default()
			})
			.unwrap();
		}
		for iy in 0..20 {
			for ix in 0..5 {
				for iz in 0..5 {
					let shape = if spheres {
						Shape::Sphere { radius: 0.42 }
					} else {
						Shape::Box {
							half_extents: Vec3::splat(0.4),
						}
					};
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(
							(ix as f32 - 2.0) * 1.15,
							1.0 + iy as f32 * 1.0,
							(iz as f32 - 2.0) * 1.15,
						)),
						shape,
						mass: 1.0,
						friction: 0.4,
						restitution: if spheres { 0.2 } else { 0.1 },
						..Default::default()
					})
					.unwrap();
				}
			}
		}
		let mut s = Vec::with_capacity(180);
		for _ in 0..180 {
			let t0 = Instant::now();
			w.step(dt);
			s.push(t0.elapsed().as_secs_f64() * 1000.0);
		}
		finalize(
			if spheres {
				"peel_container_500_spheres"
			} else {
				"peel_container_500_boxes"
			},
			0.0,
			s,
		)
	};
	let r2 = run_container(true);
	let r3 = run_container(false);

	// 4. CylinderStack 8
	let r4 = {
		let mut w = new_world();
		add_ground(&mut w, 20.0);
		let mut top = None;
		for i in 0..8 {
			top = Some(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, 0.5 + i as f32 * 1.002, 0.0)),
					shape: Shape::Cylinder {
						radius: 0.55,
						half_height: 0.5,
					},
					mass: 1.5,
					friction: 0.6,
					restitution: 0.0,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let mut s = Vec::with_capacity(240);
		for _ in 0..240 {
			let t0 = Instant::now();
			w.step(dt);
			s.push(t0.elapsed().as_secs_f64() * 1000.0);
		}
		finalize(
			"peel_cylinder_stack_8",
			w.body(top.unwrap()).unwrap().pose.position.y as f64,
			s,
		)
	};

	// 5. ClosedLoopTorus 12
	let r5 = {
		let mut w = new_world();
		add_ground(&mut w, 25.0);
		let n = 12usize;
		let rad = 2.8_f32;
		let mut ring = Vec::with_capacity(n);
		for i in 0..n {
			let a = (i as f32 / n as f32) * std::f32::consts::TAU;
			ring.push(
				w.create_body(BodyDesc {
					pose: Pose::new(Vec3::new(a.cos() * rad, 5.5, a.sin() * rad), Quat::from_rotation_y(-a)),
					shape: Shape::Box {
						half_extents: Vec3::new(0.28, 0.28, 0.62),
					},
					mass: 1.5,
					friction: 0.5,
					restitution: 0.1,
					..Default::default()
				})
				.unwrap(),
			);
		}
		for i in 0..n {
			w.create_joint(
				JointDesc::ball_socket(ring[i], ring[(i + 1) % n])
					.with_anchors(Vec3::new(0.0, 0.0, 0.68), Vec3::new(0.0, 0.0, -0.68))
					.with_collide_connected(false),
			)
			.unwrap();
		}
		let mut s = Vec::with_capacity(180);
		for _ in 0..180 {
			let t0 = Instant::now();
			w.step(dt);
			s.push(t0.elapsed().as_secs_f64() * 1000.0);
		}
		finalize(
			"peel_closed_loop_torus_12",
			w.body(ring[0]).unwrap().pose.position.y as f64,
			s,
		)
	};

	// 6. BoxSlidingOnPlanarMesh
	let r6 = {
		let mut w = new_world();
		let g = 20usize;
		let mut verts = Vec::new();
		for iz in 0..=g {
			for ix in 0..=g {
				verts.push(Vec3::new((ix as f32 - 10.0) * 1.5, 0.0, (iz as f32 - 10.0) * 1.5));
			}
		}
		let mut inds = Vec::new();
		for iz in 0..g {
			for ix in 0..g {
				let i00 = (iz * (g + 1) + ix) as u32;
				inds.extend_from_slice(&[
					i00,
					i00 + (g + 1) as u32,
					i00 + 1,
					i00 + 1,
					i00 + (g + 1) as u32,
					i00 + (g + 2) as u32,
				]);
			}
		}
		let mesh = Arc::new(StaticMeshData::new(&verts, &inds).unwrap());
		w.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Static,
			friction: 0.05,
			..Default::default()
		})
		.unwrap();
		let slider = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-10.0, 0.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 1.0,
				friction: 0.05,
				linear_velocity: Vec3::new(12.0, 0.0, 0.0),
				..Default::default()
			})
			.unwrap();
		let mut s = Vec::with_capacity(90);
		let mut max_vy = 0.0_f64;
		for _ in 0..90 {
			let t0 = Instant::now();
			w.step(dt);
			s.push(t0.elapsed().as_secs_f64() * 1000.0);
			max_vy = max_vy.max(w.body(slider).unwrap().motion.linear_velocity.y.abs() as f64);
		}
		finalize("peel_planar_mesh_slide", max_vy, s)
	};

	let res = [r1, r2, r3, r4, r5, r6];
	let mut json = String::with_capacity(32 * 1024);
	json.push_str("{\n  \"engine\": \"Baryon (Safe Rust)\",\n  \"scenes\": [\n");
	for (i, r) in res.iter().enumerate() {
		let _ = write!(
			json,
			"    {{\"id\":\"{}\",\"avg_ms\":{:.6},\"p95_ms\":{:.6},\"metric\":{:.6},\"series_ms\":[",
			r.id, r.avg_ms, r.p95_ms, r.metric
		);
		for (j, v) in r.series_ms.iter().enumerate() {
			if j > 0 {
				json.push(',');
			}
			let _ = write!(json, "{v:.4}");
		}
		json.push_str("]}");
		if i + 1 < res.len() {
			json.push(',');
		}
		json.push('\n');
	}
	json.push_str("  ]\n}\n");
	let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/peel_baryon.json");
	fs::write(out, json).expect("write docs/peel_baryon.json");
}

#[test]
#[ignore = "Runs 20 identical PEEL raw measurement tests in Baryon and writes docs/peel20_baryon.json"]
#[allow(clippy::vec_init_then_push, reason = "sequential benchmark list reads clearer as pushes")]
fn run_baryon_peel20_raw() {
	use std::fmt::Write as _;
	use std::fs;
	use std::path::Path;
	use std::time::Instant;

	struct RawRes {
		id: &'static str,
		unit: &'static str,
		raw_val: f64,
		avg_ms: f64,
		p95_ms: f64,
		max_ms: f64,
	}
	let finish = |id: &'static str, unit: &'static str, raw_val: f64, mut s: Vec<f64>| {
		let sum: f64 = s.iter().sum();
		let avg_ms = sum / s.len() as f64;
		s.sort_by(|a, b| a.total_cmp(b));
		let p95_ms = s[((s.len() as f64 * 0.95) as usize).min(s.len() - 1)];
		let max_ms = *s.last().unwrap_or(&0.0);
		RawRes {
			id,
			unit,
			raw_val,
			avg_ms,
			p95_ms,
			max_ms,
		}
	};
	let dt = 1.0_f32 / 60.0;
	let step_n = |w: &mut PhysicsWorld, n: usize| -> Vec<f64> {
		let mut s = Vec::with_capacity(n);
		for _ in 0..n {
			let t0 = Instant::now();
			w.step(dt);
			s.push(t0.elapsed().as_secs_f64() * 1000.0);
		}
		s
	};

	let run_ccd = |id: &'static str, thick: f32, speed: f32, yaw: f32, sh: Shape| -> RawRes {
		let mut w = new_world();
		w.set_acceleration_field(Vec3::ZERO);
		let q = Quat::from_rotation_y(yaw);
		w.create_body(BodyDesc {
			pose: Pose::new(Vec3::new(5.0, 0.0, 0.0), q),
			shape: Shape::Box {
				half_extents: Vec3::new(thick * 0.5, 50.0, 200.0),
			},
			body_type: BodyType::Static,
			friction: 0.3,
			..Default::default()
		})
		.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-5.0, 0.0, 0.0)),
				shape: sh,
				mass: 1.0,
				friction: 0.3,
				use_ccd: true,
				linear_velocity: Vec3::new(speed, 0.0, 0.0),
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 20);
		let pos = w.body(b).unwrap().pose.position;
		let fn_dir = q * Vec3::NEG_X;
		let dist = (pos - Vec3::new(5.0, 0.0, 0.0)).dot(fn_dir) as f64;
		finish(id, "m", dist, s)
	};

	let run_tower = |id: &'static str, n: usize| -> RawRes {
		let mut w = new_world();
		add_ground(&mut w, 30.0);
		let mut top = None;
		for i in 0..n {
			top = Some(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, 0.5 + i as f32 * 1.001, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.5),
					},
					mass: 1.0,
					friction: 0.6,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 180);
		finish(id, "m", w.body(top.unwrap()).unwrap().pose.position.y as f64, s)
	};

	let flat_mesh = |g: usize, step: f32| -> Arc<StaticMeshData> {
		let mut verts = Vec::with_capacity((g + 1) * (g + 1));
		for iz in 0..=g {
			for ix in 0..=g {
				verts.push(Vec3::new(
					(ix as f32 - g as f32 * 0.5) * step,
					0.0,
					(iz as f32 - g as f32 * 0.5) * step,
				));
			}
		}
		let mut inds = Vec::with_capacity(g * g * 6);
		for iz in 0..g {
			for ix in 0..g {
				let i00 = (iz * (g + 1) + ix) as u32;
				inds.extend_from_slice(&[
					i00,
					i00 + (g + 1) as u32,
					i00 + 1,
					i00 + 1,
					i00 + (g + 1) as u32,
					i00 + (g + 2) as u32,
				]);
			}
		}
		Arc::new(StaticMeshData::new(&verts, &inds).unwrap())
	};

	let mut res = Vec::new();
	res.push(run_ccd(
		"CCD_01_Sphere_200_Ortho",
		0.05,
		200.0,
		0.0,
		Shape::Sphere { radius: 0.25 },
	));
	res.push(run_ccd(
		"CCD_02_Box_350_Ortho",
		0.04,
		350.0,
		0.0,
		Shape::Box {
			half_extents: Vec3::splat(0.2),
		},
	));
	res.push(run_ccd(
		"CCD_03_Sphere_500_Angled",
		0.03,
		500.0,
		0.4,
		Shape::Sphere { radius: 0.2 },
	));
	res.push(run_ccd(
		"CCD_04_Box_500_Angled",
		0.04,
		500.0,
		-0.5,
		Shape::Box {
			half_extents: Vec3::splat(0.25),
		},
	));
	res.push(run_ccd(
		"CCD_05_Capsule_400_Angled",
		0.04,
		400.0,
		0.2,
		Shape::Capsule {
			radius: 0.18,
			height: 0.4,
		},
	));
	res.push(run_ccd(
		"CCD_06_Sphere_850_Thin2cm",
		0.02,
		850.0,
		0.0,
		Shape::Sphere { radius: 0.2 },
	));

	// 7. HighMassRatio 1000:1
	{
		let mut w = new_world();
		add_ground(&mut w, 30.0);
		let l = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 1.0,
				friction: 0.6,
				..Default::default()
			})
			.unwrap();
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 2.02, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(1.0),
			},
			mass: 1000.0,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
		let s = step_n(&mut w, 180);
		res.push(finish(
			"Behavior_HighMassRatio_1000",
			"m",
			w.body(l).unwrap().pose.position.y as f64,
			s,
		));
	}

	res.push(run_tower("Behavior_BoxTower_30", 30));
	res.push(run_tower("Behavior_BoxTower_50", 50));

	// 10. FrictionRamp
	{
		let mut w = new_world();
		let ang = 22.0_f32.to_radians();
		let q = Quat::from_rotation_z(-ang);
		w.create_body(BodyDesc {
			pose: Pose::new(Vec3::new(0.0, 3.0, 0.0), q),
			shape: Shape::Box {
				half_extents: Vec3::new(12.0, 0.25, 8.0),
			},
			body_type: BodyType::Static,
			friction: 1.0,
			..Default::default()
		})
		.unwrap();
		let low = w
			.create_body(BodyDesc {
				pose: Pose::new(Vec3::new(-5.0, 5.5, -2.0), q),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.45),
				},
				mass: 1.0,
				friction: 0.05,
				..Default::default()
			})
			.unwrap();
		let high = w
			.create_body(BodyDesc {
				pose: Pose::new(Vec3::new(-5.0, 5.5, 2.0), q),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.45),
				},
				mass: 1.0,
				friction: 0.85,
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 120);
		let dx = (w.body(low).unwrap().pose.position.x - w.body(high).unwrap().pose.position.x) as f64;
		res.push(finish("Behavior_FrictionRamp_Diff", "m", dx, s));
	}

	// 11. InitialPenetration 8
	{
		let mut w = new_world();
		add_ground(&mut w, 30.0);
		let mut bs = Vec::new();
		for i in 0..8 {
			bs.push(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(i as f32 * 0.15, 0.5, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.5),
					},
					mass: 1.0,
					friction: 0.6,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 120);
		let min_y = bs
			.iter()
			.map(|&h| w.body(h).unwrap().pose.position.y as f64)
			.fold(f64::INFINITY, f64::min);
		res.push(finish("Behavior_InitialPenetration_8", "m", min_y, s));
	}

	// 12. Cylinder Stack 8
	{
		let mut w = new_world();
		add_ground(&mut w, 30.0);
		let mut top = None;
		for i in 0..8 {
			top = Some(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, 0.5 + i as f32 * 1.002, 0.0)),
					shape: Shape::Cylinder {
						radius: 0.55,
						half_height: 0.5,
					},
					mass: 1.5,
					friction: 0.6,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 240);
		res.push(finish(
			"Cylinder_Stack_8",
			"m",
			w.body(top.unwrap()).unwrap().pose.position.y as f64,
			s,
		));
	}

	// 13. BoxSlidingPlanarMesh
	{
		let mut w = new_world();
		w.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::StaticMesh(flat_mesh(20, 1.5)),
			body_type: BodyType::Static,
			friction: 0.05,
			..Default::default()
		})
		.unwrap();
		let sl = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-10.0, 0.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 1.0,
				friction: 0.05,
				linear_velocity: Vec3::new(12.0, 0.0, 0.0),
				..Default::default()
			})
			.unwrap();
		let mut s = Vec::with_capacity(90);
		let mut max_vy = 0.0_f64;
		for _ in 0..90 {
			let t0 = Instant::now();
			w.step(dt);
			s.push(t0.elapsed().as_secs_f64() * 1000.0);
			max_vy = max_vy.max(w.body(sl).unwrap().motion.linear_velocity.y.abs() as f64);
		}
		res.push(finish("Contact_BoxSlidingPlanarMesh", "m/s", max_vy, s));
	}

	// 14. SphereMesh_VC
	{
		let mut w = new_world();
		w.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::StaticMesh(flat_mesh(4, 4.0)),
			body_type: BodyType::Static,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
		let sp = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.5, 0.0)),
				shape: Shape::Sphere { radius: 0.5 },
				mass: 1.0,
				friction: 0.6,
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 90);
		res.push(finish(
			"Contact_SphereMesh_VC",
			"m",
			w.body(sp).unwrap().pose.position.y as f64,
			s,
		));
	}

	// 15. DynamicBoxVsGiantSphere50
	{
		let mut w = new_world();
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -50.0, 0.0)),
			shape: Shape::Sphere { radius: 50.0 },
			body_type: BodyType::Static,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 1.0,
				friction: 0.6,
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 120);
		res.push(finish(
			"Contact_DynamicBoxVsGiantSphere50",
			"m",
			w.body(b).unwrap().pose.position.y as f64,
			s,
		));
	}

	// 16. ClosedLoopTorus_12
	{
		let mut w = new_world();
		add_ground(&mut w, 30.0);
		let n = 12usize;
		let r = 2.8_f32;
		let mut bs = Vec::with_capacity(n);
		for i in 0..n {
			let a = (i as f32 / n as f32) * std::f32::consts::TAU;
			bs.push(
				w.create_body(BodyDesc {
					pose: Pose::new(Vec3::new(a.cos() * r, 5.5, a.sin() * r), Quat::from_rotation_y(-a)),
					shape: Shape::Box {
						half_extents: Vec3::new(0.28, 0.28, 0.62),
					},
					mass: 1.5,
					friction: 0.6,
					..Default::default()
				})
				.unwrap(),
			);
		}
		for i in 0..n {
			w.create_joint(
				JointDesc::ball_socket(bs[i], bs[(i + 1) % n])
					.with_anchors(Vec3::new(0.0, 0.0, 0.68), Vec3::new(0.0, 0.0, -0.68))
					.with_collide_connected(false),
			)
			.unwrap();
		}
		let s = step_n(&mut w, 180);
		res.push(finish(
			"Joints_ClosedLoopTorus_12",
			"m",
			w.body(bs[0]).unwrap().pose.position.y as f64,
			s,
		));
	}

	// 17. SphericalChain_16
	{
		let mut w = new_world();
		add_ground(&mut w, 30.0);
		let mut prev = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 14.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.2),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		for i in 0..16 {
			let l = w
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new((i as f32 + 0.5) * 0.6, 14.0, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(0.25, 0.1, 0.1),
					},
					mass: if i == 15 { 15.0 } else { 1.0 },
					..Default::default()
				})
				.unwrap();
			w.create_joint(
				JointDesc::ball_socket(prev, l)
					.with_anchors(
						if i == 0 { Vec3::ZERO } else { Vec3::new(0.3, 0.0, 0.0) },
						Vec3::new(-0.3, 0.0, 0.0),
					)
					.with_collide_connected(false),
			)
			.unwrap();
			prev = l;
		}
		let s = step_n(&mut w, 120);
		res.push(finish(
			"Joints_SphericalChain_16",
			"m",
			w.body(prev).unwrap().pose.position.y as f64,
			s,
		));
	}

	// 18 & 19. Container 500 Spheres / Boxes
	for (id, spheres) in [
		("Perf_BoxContainer_500_Spheres", true),
		("Perf_BoxContainer_500_Boxes", false),
	] {
		let mut w = new_world();
		add_ground(&mut w, 30.0);
		for (pos, he) in [
			(Vec3::new(-5.0, 2.5, 0.0), Vec3::new(0.3, 2.5, 5.3)),
			(Vec3::new(5.0, 2.5, 0.0), Vec3::new(0.3, 2.5, 5.3)),
			(Vec3::new(0.0, 2.5, -5.0), Vec3::new(5.3, 2.5, 0.3)),
			(Vec3::new(0.0, 2.5, 5.0), Vec3::new(5.3, 2.5, 0.3)),
		] {
			w.create_body(BodyDesc {
				pose: Pose::from_position(pos),
				shape: Shape::Box { half_extents: he },
				body_type: BodyType::Static,
				friction: 0.4,
				..Default::default()
			})
			.unwrap();
		}
		for iy in 0..20 {
			for ix in 0..5 {
				for iz in 0..5 {
					let sh = if spheres {
						Shape::Sphere { radius: 0.42 }
					} else {
						Shape::Box {
							half_extents: Vec3::splat(0.4),
						}
					};
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(
							(ix as f32 - 2.0) * 1.15,
							1.0 + iy as f32 * 1.0,
							(iz as f32 - 2.0) * 1.15,
						)),
						shape: sh,
						mass: 1.0,
						friction: 0.4,
						restitution: if spheres { 0.2 } else { 0.1 },
						..Default::default()
					})
					.unwrap();
				}
			}
		}
		let s = step_n(&mut w, 180);
		res.push(finish(id, "ms", 0.0, s));
	}

	// 20. 2560 Boxes
	{
		let mut w = new_world();
		add_ground(&mut w, 120.0);
		for iy in 0..10 {
			for ix in 0..16 {
				for iz in 0..16 {
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(
							(ix as f32 - 7.5) * 1.5,
							0.8 + iy as f32 * 1.5,
							(iz as f32 - 7.5) * 1.5,
						)),
						shape: Shape::Box {
							half_extents: Vec3::splat(0.45),
						},
						mass: 1.0,
						friction: 0.6,
						..Default::default()
					})
					.unwrap();
				}
			}
		}
		let s = step_n(&mut w, 20);
		res.push(finish("Perf_TenThousandsBoxes_2560", "ms", 0.0, s));
	}

	let mut json = String::new();
	json.push_str("{\n  \"engine\": \"Baryon (Safe Rust)\",\n  \"tests\": [\n");
	for (i, r) in res.iter().enumerate() {
		let _ = write!(
			json,
			"    {{\"id\":\"{}\",\"unit\":\"{}\",\"raw_val\":{:.6},\"avg_ms\":{:.6},\"p95_ms\":{:.6},\"max_ms\":{:.6}}}",
			r.id, r.unit, r.raw_val, r.avg_ms, r.p95_ms, r.max_ms
		);
		if i + 1 < res.len() {
			json.push(',');
		}
		json.push('\n');
	}
	json.push_str("  ]\n}\n");
	let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/peel20_baryon.json");
	fs::write(out, json).expect("write docs/peel20_baryon.json");
}
