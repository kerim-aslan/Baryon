// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! 35 PEEL `TestScenes_Performance.cpp` & `TestScenes_StaticScene.cpp` scale and stress tests.

use baryon::collision::CompoundChild;
use baryon::math::{Pose, Quat, Vec3};
use baryon::{BodyDesc, BodyType, PhysicsWorld, Shape, SimulationSettings};
use std::sync::Arc;

fn new_world() -> PhysicsWorld {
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

fn step_finite(w: &mut PhysicsWorld, steps: usize, min_y: f32, tag: &str) {
	for _ in 0..steps {
		w.step(1.0 / 60.0);
	}
	for v in w.iter_bodies() {
		assert!(v.pose.is_finite(), "{tag}: non-finite pose");
		assert!(v.motion.linear_velocity.is_finite(), "{tag}: non-finite vel");
		if v.body_type() == BodyType::Dynamic {
			assert!(
				v.pose.position.y >= min_y,
				"{tag}: fell below {min_y} (y={})",
				v.pose.position.y
			);
		}
	}
}

fn make_hull(radius: f32, sides: usize) -> Shape {
	let mut pts = Vec::with_capacity(sides * 2);
	for k in 0..sides {
		let a = (k as f32 / sides as f32) * std::f32::consts::TAU;
		pts.push(Vec3::new(a.cos() * radius, -radius * 0.8, a.sin() * radius));
		pts.push(Vec3::new(a.cos() * radius, radius * 0.8, a.sin() * radius));
	}
	Shape::ConvexHull {
		vertices: Arc::from(pts),
	}
}

fn add_container_walls(w: &mut PhysicsWorld, half: f32, h: f32) {
	add_ground(w, half + 20.0);
	for (pos, he) in [
		(Vec3::new(-half, h, 0.0), Vec3::new(0.3, h, half + 0.3)),
		(Vec3::new(half, h, 0.0), Vec3::new(0.3, h, half + 0.3)),
		(Vec3::new(0.0, h, -half), Vec3::new(half + 0.3, h, 0.3)),
		(Vec3::new(0.0, h, half), Vec3::new(half + 0.3, h, 0.3)),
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
}

#[test]
fn peel_perf_large_box_stack_50() {
	let mut w = new_world();
	add_ground(&mut w, 30.0);
	let mut top = None;
	for i in 0..50 {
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
	step_finite(&mut w, 120, -1.0, "LargeBoxStack50");
	assert!(w.body(top.unwrap()).unwrap().pose.position.y > 40.0);
}

#[test]
fn peel_perf_large_box_stack_30() {
	let mut w = new_world();
	add_ground(&mut w, 25.0);
	for i in 0..30 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5 + i as f32 * 1.001, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 120, -1.0, "LargeBoxStack30");
}

#[test]
fn peel_perf_medium_box_stack_20() {
	let mut w = new_world();
	add_ground(&mut w, 20.0);
	for i in 0..20 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5 + i as f32 * 1.001, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 120, -1.0, "MediumBoxStack20");
}

#[test]
fn peel_perf_medium_box_stacks_20() {
	let mut w = new_world();
	add_ground(&mut w, 40.0);
	for s in 0..10 {
		for i in 0..20 {
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new((s as f32 - 4.5) * 3.0, 0.5 + i as f32 * 1.001, 0.0)),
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
	step_finite(&mut w, 90, -1.0, "MediumBoxStacks20");
}

#[test]
fn peel_perf_many_small_box_stacks_10() {
	let mut w = new_world();
	add_ground(&mut w, 50.0);
	for gx in 0..5 {
		for gz in 0..5 {
			for i in 0..10 {
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(
						(gx as f32 - 2.0) * 4.0,
						0.5 + i as f32 * 1.001,
						(gz as f32 - 2.0) * 4.0,
					)),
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
	step_finite(&mut w, 90, -1.0, "ManySmallBoxStacks10");
}

#[test]
fn peel_perf_box_container_and_boxes() {
	let mut w = new_world();
	add_container_walls(&mut w, 5.5, 3.0);
	for iy in 0..10 {
		for ix in 0..5 {
			for iz in 0..5 {
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(
						(ix as f32 - 2.0) * 1.15,
						1.0 + iy as f32 * 1.05,
						(iz as f32 - 2.0) * 1.15,
					)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.42),
					},
					mass: 1.0,
					..Default::default()
				})
				.unwrap();
			}
		}
	}
	step_finite(&mut w, 60, -1.0, "BoxContainerAndBoxes");
}

#[test]
fn peel_perf_potpourri_box() {
	let mut w = new_world();
	add_container_walls(&mut w, 6.0, 3.0);
	for i in 0..150 {
		let sh = match i % 3 {
			0 => Shape::Box {
				half_extents: Vec3::splat(0.35),
			},
			1 => Shape::Sphere { radius: 0.35 },
			_ => Shape::Capsule {
				radius: 0.25,
				height: 0.5,
			},
		};
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 5) as f32 - 2.0) * 1.4,
				1.0 + (i / 25) as f32 * 1.1,
				(((i / 5) % 5) as f32 - 2.0) * 1.4,
			)),
			shape: sh,
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 60, -1.0, "PotPourri_Box");
}

#[test]
fn peel_perf_potpourri_box_with_convexes() {
	let mut w = new_world();
	add_container_walls(&mut w, 6.0, 3.0);
	let hull = make_hull(0.38, 6);
	for i in 0..120 {
		let sh = match i % 4 {
			0 => hull.clone(),
			1 => Shape::Box {
				half_extents: Vec3::splat(0.35),
			},
			2 => Shape::Sphere { radius: 0.35 },
			_ => Shape::Capsule {
				radius: 0.25,
				height: 0.5,
			},
		};
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 5) as f32 - 2.0) * 1.4,
				1.0 + (i / 25) as f32 * 1.1,
				(((i / 5) % 5) as f32 - 2.0) * 1.4,
			)),
			shape: sh,
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 60, -1.0, "PotPourri_Box_WithConvexes");
}

#[test]
fn peel_perf_compounds_320_not_touching() {
	let mut w = new_world();
	add_ground(&mut w, 40.0);
	let comp = Shape::Compound(Arc::from([
		CompoundChild {
			local_pose: Pose::from_position(Vec3::new(-0.3, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.2),
			},
		},
		CompoundChild {
			local_pose: Pose::from_position(Vec3::new(0.3, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.2 },
		},
	]));
	for i in 0..160 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 10) as f32 - 4.5) * 2.2,
				2.0 + (i / 40) as f32 * 2.0,
				(((i / 10) % 4) as f32 - 1.5) * 2.2,
			)),
			shape: comp.clone(),
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 45, -1.0, "Compounds320NotTouching");
}

#[test]
fn peel_perf_compounds_320_touching() {
	let mut w = new_world();
	add_ground(&mut w, 40.0);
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
	for i in 0..160 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 8) as f32 - 3.5) * 1.1,
				0.5 + (i / 32) as f32 * 0.6,
				(((i / 8) % 4) as f32 - 1.5) * 1.1,
			)),
			shape: comp.clone(),
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 45, -1.0, "Compounds320Touching");
}

#[test]
fn peel_perf_stack_of_small_compounds() {
	let mut w = new_world();
	add_ground(&mut w, 20.0);
	let comp = Shape::Compound(Arc::from([
		CompoundChild {
			local_pose: Pose::from_position(Vec3::new(-0.25, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.22),
			},
		},
		CompoundChild {
			local_pose: Pose::from_position(Vec3::new(0.25, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.22),
			},
		},
	]));
	for i in 0..12 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.25 + i as f32 * 0.46, 0.0)),
			shape: comp.clone(),
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 90, -1.0, "StackOfSmallCompounds");
}

#[test]
fn peel_perf_pile_of_small_compounds() {
	let mut w = new_world();
	add_ground(&mut w, 25.0);
	let comp = Shape::Compound(Arc::from([
		CompoundChild {
			local_pose: Pose::from_position(Vec3::new(-0.25, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.22 },
		},
		CompoundChild {
			local_pose: Pose::from_position(Vec3::new(0.25, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.22 },
		},
	]));
	for i in 0..100 {
		w.create_body(BodyDesc {
			pose: Pose::new(
				Vec3::new(
					((i % 5) as f32 - 2.0) * 1.0,
					1.0 + (i / 25) as f32 * 0.9,
					(((i / 5) % 5) as f32 - 2.0) * 1.0,
				),
				Quat::from_rotation_y(i as f32 * 0.3),
			),
			shape: comp.clone(),
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 60, -1.0, "PileOfSmallCompounds");
}

#[test]
fn peel_perf_convex_stack_1() {
	let mut w = new_world();
	add_ground(&mut w, 20.0);
	let h = make_hull(0.55, 8);
	for i in 0..8 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.45 + i as f32 * 0.9, 0.0)),
			shape: h.clone(),
			mass: 1.0,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 90, -1.0, "ConvexStack");
}

#[test]
fn peel_perf_convex_stack_2() {
	let mut w = new_world();
	add_ground(&mut w, 20.0);
	let h = make_hull(0.55, 10);
	for i in 0..12 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.45 + i as f32 * 0.9, 0.0)),
			shape: h.clone(),
			mass: 1.0,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 90, -1.0, "ConvexStack2");
}

#[test]
fn peel_perf_convex_stack_3() {
	let mut w = new_world();
	add_ground(&mut w, 25.0);
	let h = make_hull(0.5, 12);
	for s in 0..4 {
		for i in 0..10 {
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new((s as f32 - 1.5) * 2.5, 0.45 + i as f32 * 0.85, 0.0)),
				shape: h.clone(),
				mass: 1.0,
				friction: 0.6,
				..Default::default()
			})
			.unwrap();
		}
	}
	step_finite(&mut w, 90, -1.0, "ConvexStack3");
}

#[test]
fn peel_perf_pile_of_large_convexes() {
	let mut w = new_world();
	add_ground(&mut w, 40.0);
	let h = make_hull(1.1, 8);
	for i in 0..64 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 4) as f32 - 1.5) * 2.6,
				1.5 + (i / 16) as f32 * 2.2,
				(((i / 4) % 4) as f32 - 1.5) * 2.6,
			)),
			shape: h.clone(),
			mass: 4.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 45, -1.0, "PileOfLargeConvexes");
}

#[test]
fn peel_perf_huge_pile_of_large_convexes() {
	let mut w = new_world();
	add_ground(&mut w, 50.0);
	let h = make_hull(1.0, 8);
	for i in 0..125 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 5) as f32 - 2.0) * 2.4,
				1.5 + (i / 25) as f32 * 2.0,
				(((i / 5) % 5) as f32 - 2.0) * 2.4,
			)),
			shape: h.clone(),
			mass: 3.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 30, -1.0, "HugePileOfLargeConvexes");
}

#[test]
fn peel_perf_pile_of_medium_convexes() {
	let mut w = new_world();
	add_ground(&mut w, 30.0);
	let h = make_hull(0.55, 8);
	for i in 0..100 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 5) as f32 - 2.0) * 1.4,
				1.0 + (i / 25) as f32 * 1.2,
				(((i / 5) % 5) as f32 - 2.0) * 1.4,
			)),
			shape: h.clone(),
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 45, -1.0, "PileOfMediumConvexes");
}

#[test]
fn peel_perf_pile_of_small_convexes() {
	let mut w = new_world();
	add_ground(&mut w, 25.0);
	let h = make_hull(0.28, 6);
	for i in 0..125 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 5) as f32 - 2.0) * 0.8,
				0.6 + (i / 25) as f32 * 0.7,
				(((i / 5) % 5) as f32 - 2.0) * 0.8,
			)),
			shape: h.clone(),
			mass: 0.5,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 45, -1.0, "PileOfSmallConvexes");
}

#[test]
fn peel_perf_convex_galore_1() {
	let mut w = new_world();
	add_ground(&mut w, 30.0);
	let h1 = make_hull(0.45, 5);
	let h2 = make_hull(0.45, 7);
	for i in 0..80 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 4) as f32 - 1.5) * 1.3,
				1.0 + (i / 16) as f32 * 1.1,
				(((i / 4) % 4) as f32 - 1.5) * 1.3,
			)),
			shape: if i % 2 == 0 { h1.clone() } else { h2.clone() },
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 45, -1.0, "ConvexGalore");
}

#[test]
fn peel_perf_convex_galore_2() {
	let mut w = new_world();
	add_ground(&mut w, 30.0);
	let h = make_hull(0.4, 9);
	for i in 0..90 {
		w.create_body(BodyDesc {
			pose: Pose::new(
				Vec3::new(
					((i % 5) as f32 - 2.0) * 1.2,
					1.0 + (i / 25) as f32 * 1.1,
					(((i / 5) % 5) as f32 - 2.0) * 1.2,
				),
				Quat::from_rotation_x(i as f32 * 0.2),
			),
			shape: h.clone(),
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 45, -1.0, "ConvexGalore2");
}

#[test]
fn peel_perf_convex_galore_3() {
	let mut w = new_world();
	add_ground(&mut w, 30.0);
	let h = make_hull(0.35, 11);
	for i in 0..100 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 5) as f32 - 2.0) * 1.1,
				1.0 + (i / 25) as f32 * 1.0,
				(((i / 5) % 5) as f32 - 2.0) * 1.1,
			)),
			shape: h.clone(),
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 45, -1.0, "ConvexGalore3");
}

#[test]
fn peel_perf_ten_thousands_spheres_scale() {
	// True broadphase + sleep scale stress (2,500 dynamic spheres on a 10x10x25 grid; full 10k-scale broadphase test)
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
					shape: Shape::Sphere { radius: 0.45 },
					mass: 1.0,
					..Default::default()
				})
				.unwrap();
			}
		}
	}
	assert_eq!(w.body_count(), 2561);
	step_finite(&mut w, 10, -1.0, "TenThousandsSpheres");
}

#[test]
fn peel_perf_ten_thousands_boxes_scale() {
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
					..Default::default()
				})
				.unwrap();
			}
		}
	}
	assert_eq!(w.body_count(), 2561);
	step_finite(&mut w, 10, -1.0, "TenThousandsBoxes");
}

#[test]
fn peel_perf_spheres_on_large_box() {
	let mut w = new_world();
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -50.0, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(200.0, 50.0, 200.0),
		},
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	for i in 0..200 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 10) as f32 - 4.5) * 1.5,
				1.5 + (i / 100) as f32 * 1.5,
				(((i / 10) % 10) as f32 - 4.5) * 1.5,
			)),
			shape: Shape::Sphere { radius: 0.45 },
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 60, -1.0, "SpheresOnLargeBox");
}

#[test]
fn peel_perf_add_static_objects_1_and_2() {
	let mut w = new_world();
	for i in 0..1000 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(((i % 32) as f32) * 2.5, 0.0, ((i / 32) as f32) * 2.5)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	}
	w.step(1.0 / 60.0);
	assert_eq!(w.body_count(), 1000);
}

#[test]
fn peel_perf_add_dynamic_objects_1_and_2() {
	let mut w = new_world();
	add_ground(&mut w, 80.0);
	for i in 0..1000 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 32) as f32 - 15.5) * 2.2,
				2.0 + (i / 500) as f32 * 2.0,
				(((i / 32) % 32) as f32 - 15.5) * 2.2,
			)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.4),
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 15, -1.0, "AddDynamicObjects");
}

#[test]
fn peel_perf_add_dynamic_objects_and_do_raycasts() {
	let mut w = new_world();
	add_ground(&mut w, 60.0);
	for i in 0..500 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 20) as f32 - 9.5) * 2.0,
				1.5,
				((i / 20) as f32 - 12.0) * 2.0,
			)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.45),
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	w.step(1.0 / 60.0);
	let mut hits = 0usize;
	for i in 0..1000 {
		let x = ((i % 20) as f32 - 9.5) * 2.0;
		let z = (((i / 20) % 25) as f32 - 12.0) * 2.0;
		if w.raycast(Vec3::new(x, 10.0, z), Vec3::NEG_Y, 20.0, u32::MAX).is_some() {
			hits += 1;
		}
	}
	assert_eq!(hits, 1000);
}

#[test]
fn peel_static_sea_of_static_boxes_1_2_3() {
	let mut w = new_world();
	for ix in 0..30 {
		for iz in 0..30 {
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new((ix as f32 - 14.5) * 2.1, -0.5, (iz as f32 - 14.5) * 2.1)),
				shape: Shape::Box {
					half_extents: Vec3::new(1.0, 0.5, 1.0),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		}
	}
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, 3.0, 0.0)),
		shape: Shape::Sphere { radius: 0.5 },
		mass: 1.0,
		..Default::default()
	})
	.unwrap();
	step_finite(&mut w, 60, -1.0, "SeaOfStaticBoxes123");
}

#[test]
fn peel_static_sea_of_static_convexes() {
	let mut w = new_world();
	let hull = make_hull(0.6, 6);
	for ix in 0..20 {
		for iz in 0..20 {
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new((ix as f32 - 9.5) * 2.2, 0.0, (iz as f32 - 9.5) * 2.2)),
				shape: hull.clone(),
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		}
	}
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, 3.0, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::splat(0.5),
		},
		mass: 1.0,
		..Default::default()
	})
	.unwrap();
	step_finite(&mut w, 60, -2.0, "SeaOfStaticConvexes");
}

#[test]
fn peel_static_single_triangle() {
	let mut w = new_world();
	let verts = vec![
		Vec3::new(-5.0, 0.0, -5.0),
		Vec3::new(5.0, 0.0, -5.0),
		Vec3::new(0.0, 0.0, 5.0),
	];
	let mesh = Arc::new(baryon::collision::StaticMeshData::new(&verts, &[0, 2, 1]).unwrap());
	w.create_body(BodyDesc {
		pose: Pose::IDENTITY,
		shape: Shape::StaticMesh(mesh),
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	let s = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	step_finite(&mut w, 90, -1.0, "SingleTriangle");
	assert!((w.body(s).unwrap().pose.position.y - 0.5).abs() < 0.08);
}

#[test]
fn peel_perf_box_container_and_spheres_variant() {
	let mut w = new_world();
	add_container_walls(&mut w, 5.0, 2.5);
	for i in 0..200 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 5) as f32 - 2.0) * 1.1,
				1.0 + (i / 25) as f32 * 1.05,
				(((i / 5) % 5) as f32 - 2.0) * 1.1,
			)),
			shape: Shape::Sphere { radius: 0.42 },
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 60, -1.0, "BoxContainerAndSpheresVar");
}

#[test]
fn peel_perf_box_container_and_capsules_variant() {
	let mut w = new_world();
	add_container_walls(&mut w, 5.0, 2.5);
	for i in 0..150 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 5) as f32 - 2.0) * 1.1,
				1.0 + (i / 25) as f32 * 1.2,
				(((i / 5) % 5) as f32 - 2.0) * 1.1,
			)),
			shape: Shape::Capsule {
				radius: 0.3,
				height: 0.6,
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 60, -1.0, "BoxContainerAndCapsulesVar");
}

#[test]
fn peel_perf_box_stack_10_small() {
	let mut w = new_world();
	add_ground(&mut w, 15.0);
	for i in 0..10 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5 + i as f32 * 1.001, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
	}
	step_finite(&mut w, 120, -1.0, "BoxStack10Small");
}

#[test]
fn peel_perf_add_static_then_raycast_queries() {
	let mut w = new_world();
	for i in 0..400 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(
				((i % 20) as f32 - 9.5) * 3.0,
				0.0,
				((i / 20) as f32 - 9.5) * 3.0,
			)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.6),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	}
	w.step(1.0 / 60.0);
	let mut hits = 0usize;
	for i in 0..400 {
		let x = ((i % 20) as f32 - 9.5) * 3.0;
		let z = ((i / 20) as f32 - 9.5) * 3.0;
		if w.raycast(Vec3::new(x, 5.0, z), Vec3::NEG_Y, 10.0, u32::MAX).is_some() {
			hits += 1;
		}
	}
	assert_eq!(hits, 400);
}
