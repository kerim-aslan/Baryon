// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Full PEEL `TestScenes_Raycast.cpp`, `TestScenes_Sweep.cpp`, `TestScenes_Overlap.cpp`,
//! `TestScenes_Performance.cpp`, and `TestScenes_StaticScene.cpp` test suite.

use baryon::collision::{CompoundChild, StaticMeshData};
use baryon::math::{Pose, Quat, Vec3};
use baryon::{BodyDesc, BodyType, PhysicsWorld, Shape, SimulationSettings};
use std::sync::Arc;

fn world_default() -> PhysicsWorld {
	let mut w = PhysicsWorld::new();
	let mut s = SimulationSettings::default();
	s.thread_count = 4;
	w.set_settings(s);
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
		..Default::default()
	})
	.unwrap();
}

fn build_wavy_mesh(g: usize) -> Arc<StaticMeshData> {
	let mut verts = Vec::with_capacity((g + 1) * (g + 1));
	for iz in 0..=g {
		for ix in 0..=g {
			let x = (ix as f32 - g as f32 * 0.5) * 2.0;
			let z = (iz as f32 - g as f32 * 0.5) * 2.0;
			let y = 1.5 * (x * 0.2).sin() * (z * 0.2).cos();
			verts.push(Vec3::new(x, y, z));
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
}

#[test]
fn peel_raycast_static_and_dynamic_potpourri() {
	let mut w = world_default();
	let mesh = build_wavy_mesh(16);
	w.create_body(BodyDesc {
		pose: Pose::IDENTITY,
		shape: Shape::StaticMesh(mesh),
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	for i in 0..64 {
		let x = ((i % 8) as f32 - 3.5) * 3.0;
		let z = ((i / 8) as f32 - 3.5) * 3.0;
		let sh = match i % 3 {
			0 => Shape::Box {
				half_extents: Vec3::splat(0.6),
			},
			1 => Shape::Sphere { radius: 0.6 },
			_ => Shape::Capsule {
				radius: 0.4,
				height: 0.8,
			},
		};
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(x, 4.0, z)),
			shape: sh,
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	for _ in 0..30 {
		w.step(1.0 / 60.0);
	}
	let mut hits = 0usize;
	for i in 0..1000 {
		let x = ((i % 32) as f32 - 15.5) * 0.9;
		let z = ((i / 32) as f32 - 15.5) * 0.9;
		if w.raycast(Vec3::new(x, 15.0, z), Vec3::NEG_Y, 30.0, u32::MAX).is_some() {
			hits += 1;
		}
	}
	assert_eq!(hits, 1000, "all downward rays over wavy mesh should hit");
}

#[test]
fn peel_sweep_accuracy_box_sphere_capsule_vs_mesh() {
	let mut w = world_default();
	let mesh = build_wavy_mesh(16);
	w.create_body(BodyDesc {
		pose: Pose::IDENTITY,
		shape: Shape::StaticMesh(mesh),
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	w.step(1.0 / 60.0);

	for i in 0..64 {
		let x = ((i % 8) as f32 - 3.5) * 2.5;
		let z = ((i / 8) as f32 - 3.5) * 2.5;
		let start = Vec3::new(x, 12.0, z);
		assert!(w.sweep_sphere(start, 0.4, Vec3::NEG_Y, 25.0, u32::MAX).is_some());
		assert!(
			w.sweep_box(start, Vec3::splat(0.35), Quat::IDENTITY, Vec3::NEG_Y, 25.0, u32::MAX)
				.is_some()
		);
		let cap = Shape::Capsule {
			radius: 0.3,
			height: 0.6,
		};
		assert!(
			w.sweep_shape(&cap, &Pose::from_position(start), Vec3::NEG_Y, 25.0, u32::MAX)
				.is_some()
		);
	}
}

#[test]
fn peel_overlap_sphere_box_capsule_vs_dynamic_and_mesh() {
	let mut w = world_default();
	let mesh = build_wavy_mesh(12);
	w.create_body(BodyDesc {
		pose: Pose::IDENTITY,
		shape: Shape::StaticMesh(mesh),
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	for i in 0..27 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 3) as f32 - 1.0) * 1.5,
				2.5 + ((i / 9) as f32) * 1.5,
				(((i / 3) % 3) as f32 - 1.0) * 1.5,
			)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	w.step(1.0 / 60.0);
	assert!(w.overlap_sphere(Vec3::new(0.0, 3.0, 0.0), 4.0, u32::MAX).len() >= 10);
	assert!(
		w.overlap_box(Vec3::new(0.0, 3.0, 0.0), Vec3::splat(3.5), Quat::IDENTITY, u32::MAX)
			.len()
			>= 10
	);
	let cap = Shape::Capsule {
		radius: 2.0,
		height: 3.0,
	};
	assert!(
		w.overlap_shape(&cap, &Pose::from_position(Vec3::new(0.0, 3.0, 0.0)), u32::MAX)
			.len()
			>= 5
	);
}

#[test]
fn peel_performance_large_stack_30_and_many_stacks() {
	let mut w = world_default();
	add_ground(&mut w, 40.0);
	// 30-box tower at x=0
	let mut top = None;
	for i in 0..30 {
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
	// 16 independent 10-box stacks around it
	for gx in 0..4 {
		for gz in 0..4 {
			let bx = (gx as f32 - 1.5) * 8.0 + 16.0;
			let bz = (gz as f32 - 1.5) * 8.0;
			for iy in 0..10 {
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(bx, 0.5 + iy as f32 * 1.002, bz)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.5),
					},
					mass: 1.0,
					friction: 0.6,
					..Default::default()
				})
				.unwrap();
			}
		}
	}
	for _ in 0..120 {
		w.step(1.0 / 60.0);
	}
	for v in w.iter_bodies() {
		assert!(v.pose.is_finite() && v.pose.position.y > -1.0);
	}
	assert!(w.body(top.unwrap()).unwrap().pose.position.y > 25.0);
}

#[test]
fn peel_performance_potpourri_compounds_and_sea_of_static_boxes() {
	let mut w = world_default();
	// SeaOfStaticBoxes: 400 static boxes in a 20x20 grid
	for ix in 0..20 {
		for iz in 0..20 {
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new((ix as f32 - 9.5) * 2.1, -0.5, (iz as f32 - 9.5) * 2.1)),
				shape: Shape::Box {
					half_extents: Vec3::new(1.0, 0.5, 1.0),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		}
	}
	// 64 touching/falling compounds + mixed primitives
	let comp = Shape::Compound(Arc::from([
		CompoundChild {
			local_pose: Pose::from_position(Vec3::new(-0.35, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.25),
			},
		},
		CompoundChild {
			local_pose: Pose::from_position(Vec3::new(0.35, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.25 },
		},
	]));
	for i in 0..64 {
		let sh = match i % 4 {
			0 => comp.clone(),
			1 => Shape::Box {
				half_extents: Vec3::splat(0.4),
			},
			2 => Shape::Sphere { radius: 0.4 },
			_ => Shape::Capsule {
				radius: 0.25,
				height: 0.5,
			},
		};
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(((i % 8) as f32 - 3.5) * 1.5, 2.0 + (i / 8) as f32 * 1.2, 0.0)),
			shape: sh,
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	for _ in 0..90 {
		w.step(1.0 / 60.0);
	}
	for v in w.iter_bodies() {
		assert!(v.pose.is_finite() && v.pose.position.y > -2.0);
	}
}
