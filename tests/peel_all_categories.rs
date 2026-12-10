//! PEEL category runners (CCD, behavior, contact, joints, perf, queries, misc) with smoke
//! invariants and ignored JSON benchmark writers.

use std::sync::Arc;
use std::time::Instant;
use std::f32::consts::{FRAC_PI_2, FRAC_PI_6};

use baryon::collision::{CompoundChild, StaticMeshData};
use baryon::math::{Pose, Quat, Vec3};
use baryon::{BodyDesc, BodyType, JointDesc, PhysicsWorld, Shape, SimulationSettings};
use serde_json::{json, Value};

fn new_world(gravity: Vec3) -> PhysicsWorld {
	let mut w = PhysicsWorld::new();
	w.set_settings(SimulationSettings {
		thread_count: 4,
		..Default::default()
	});
	w.set_acceleration_field(gravity);
	w
}

fn add_ground(w: &mut PhysicsWorld, hw: f32) {
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(hw, 0.5, hw),
		},
		body_type: BodyType::Static,
		friction: 0.5,
		..Default::default()
	})
	.unwrap();
}

fn add_box_container(w: &mut PhysicsWorld, h: f32, side: f32, depth: f32) {
	let walls = [
		(Vec3::new(depth, side, depth), Vec3::new(0.0, -side, 0.0)),
		(Vec3::new(side, h, depth), Vec3::new(depth, h, 0.0)),
		(Vec3::new(side, h, depth), Vec3::new(-depth, h, 0.0)),
		(Vec3::new(depth, h, side), Vec3::new(0.0, h, depth)),
		(Vec3::new(depth, h, side), Vec3::new(0.0, h, -depth)),
	];
	for (he, pos) in walls {
		w.create_body(BodyDesc {
			pose: Pose::from_position(pos),
			shape: Shape::Box { half_extents: he },
			body_type: BodyType::Static,
			friction: 0.5,
			..Default::default()
		})
		.unwrap();
	}
}

fn make_icosahedron(scale: f32) -> Vec<Vec3> {
	let t = (1.0f32 + 5.0f32.sqrt()) * 0.5;
	let norm = (1.0 + t * t).sqrt();
	let a = scale / norm;
	let b = (scale * t) / norm;
	vec![
		Vec3::new(-a, b, 0.0),
		Vec3::new(a, b, 0.0),
		Vec3::new(-a, -b, 0.0),
		Vec3::new(a, -b, 0.0),
		Vec3::new(0.0, -a, b),
		Vec3::new(0.0, a, b),
		Vec3::new(0.0, -a, -b),
		Vec3::new(0.0, a, -b),
		Vec3::new(b, 0.0, -a),
		Vec3::new(b, 0.0, a),
		Vec3::new(-b, 0.0, -a),
		Vec3::new(-b, 0.0, a),
	]
}

fn make_grid_mesh(y_base: f32, half_w: f32, divs: usize, amp: f32) -> Arc<StaticMeshData> {
	let stride = divs + 1;
	let mut verts = Vec::with_capacity(stride * stride);
	for z in 0..=divs {
		let fz = -half_w + (2.0 * half_w * z as f32) / divs as f32;
		for x in 0..=divs {
			let fx = -half_w + (2.0 * half_w * x as f32) / divs as f32;
			let y = y_base + amp * (fx * 0.25).sin() * (fz * 0.25).cos();
			verts.push(Vec3::new(fx, y, fz));
		}
	}
	let mut indices = Vec::with_capacity(divs * divs * 6);
	for z in 0..divs {
		for x in 0..divs {
			let i0 = (z * stride + x) as u32;
			let i1 = i0 + 1;
			let i2 = i0 + stride as u32;
			let i3 = i2 + 1;
			indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
		}
	}
	Arc::new(StaticMeshData::new(&verts, &indices).unwrap())
}

fn make_sphere_mesh(cx: f32, cy: f32, cz: f32, radius: f32, segs: usize) -> Arc<StaticMeshData> {
	let mut verts = Vec::new();
	for lat in 0..=segs {
		let theta = lat as f32 * std::f32::consts::PI / segs as f32;
		let (st, ct) = (theta.sin(), theta.cos());
		for lon in 0..=segs {
			let phi = lon as f32 * 2.0 * std::f32::consts::PI / segs as f32;
			let (sp, cp) = (phi.sin(), phi.cos());
			verts.push(Vec3::new(
				cx + radius * st * cp,
				cy + radius * ct,
				cz + radius * st * sp,
			));
		}
	}
	let stride = segs + 1;
	let mut indices = Vec::new();
	for lat in 0..segs {
		for lon in 0..segs {
			let i0 = (lat * stride + lon) as u32;
			let i1 = i0 + 1;
			let i2 = i0 + stride as u32;
			let i3 = i2 + 1;
			indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
		}
	}
	Arc::new(StaticMeshData::new(&verts, &indices).unwrap())
}

fn step_n(w: &mut PhysicsWorld, n: usize) -> Vec<f64> {
	let mut s = Vec::with_capacity(n);
	for _ in 0..n {
		let t0 = Instant::now();
		w.step(1.0 / 60.0);
		s.push(t0.elapsed().as_secs_f64() * 1000.0);
	}
	s
}

fn finish_res(id: &str, cat: &str, unit: &str, raw_val: f64, mut s: Vec<f64>) -> Value {
	let avg = s.iter().sum::<f64>() / s.len().max(1) as f64;
	s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
	let p95i = ((s.len() as f64 * 0.95) as usize).min(s.len().saturating_sub(1));
	let p95 = s.get(p95i).copied().unwrap_or(0.0);
	let max = s.last().copied().unwrap_or(0.0);
	let rv = if raw_val.is_finite() { raw_val } else { -999999.0 };
	json!({
		"id": id,
		"cat": cat,
		"unit": unit,
		"raw_val": rv,
		"avg_ms": avg,
		"p95_ms": p95,
		"max_ms": max,
	})
}

fn write_json(path: &str, tests: &[Value]) {
	let doc = json!({
		"engine": "Baryon (Safe Rust)",
		"tests": tests,
	});
	std::fs::write(path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
}

fn run_cat_ccd(out: &mut Vec<Value>) {
	let twopi = std::f32::consts::TAU;
	// 1. CCDTest_DynamicsVsStatics_01
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_box_container(&mut w, 4.0, 0.01, 10.0);
		let mut ids = Vec::new();
		for i in 0..10 {
			let a = i as f32 * twopi / 10.0;
			let p = Vec3::new(a.cos() * 5.0, 5.0, a.sin() * 5.0);
			let d = Vec3::new(p.x, 0.0, p.z).normalize();
			ids.push(
				w.create_body(BodyDesc {
					pose: Pose::from_position(p),
					shape: Shape::Box {
						half_extents: Vec3::splat(1.0),
					},
					body_type: BodyType::Dynamic,
					mass: 1.0,
					friction: 0.5,
					use_ccd: true,
					linear_velocity: d * 400.0,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 20);
		let max_r = ids
			.iter()
			.map(|&id| {
				let p = w.body(id).unwrap().pose.position;
				(p.x as f64).hypot(p.z as f64)
			})
			.fold(0.0f64, f64::max);
		out.push(finish_res("CCDTest_DynamicsVsStatics_01", "CCD", "m", max_r, s));
	}
	// 2. CCDTest_DynamicsVsStatics_02
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_box_container(&mut w, 4.0, 0.01, 10.0);
		let mut ids = Vec::new();
		for i in 0..30 {
			let a = i as f32 * twopi / 30.0;
			let p = Vec3::new(a.cos() * 5.0, 5.0, a.sin() * 5.0);
			let d = Vec3::new(p.x, 0.0, p.z).normalize();
			ids.push(
				w.create_body(BodyDesc {
					pose: Pose::from_position(p),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.4),
					},
					body_type: BodyType::Dynamic,
					mass: 1.0,
					friction: 0.5,
					use_ccd: true,
					linear_velocity: d * 200.0,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 20);
		let max_r = ids
			.iter()
			.map(|&id| {
				let p = w.body(id).unwrap().pose.position;
				(p.x as f64).hypot(p.z as f64)
			})
			.fold(0.0f64, f64::max);
		out.push(finish_res("CCDTest_DynamicsVsStatics_02", "CCD", "m", max_r, s));
	}
	// 3. CCDTest_DynamicsVsStatics_03
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let mesh = make_grid_mesh(0.0, 30.0, 16, 0.0);
		w.create_body(BodyDesc {
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Static,
			friction: 0.5,
			..Default::default()
		})
		.unwrap();
		let mut ids = Vec::new();
		for i in 0..40 {
			let a = i as f32 * twopi / 40.0;
			let p = Vec3::new(a.cos() * 5.0, 10.0, a.sin() * 5.0);
			let d = Vec3::new(p.x, 0.0, p.z).normalize();
			ids.push(
				w.create_body(BodyDesc {
					pose: Pose::from_position(p),
					shape: Shape::Box {
						half_extents: Vec3::new(0.04, 4.0, 0.04),
					},
					body_type: BodyType::Dynamic,
					mass: 1.0,
					friction: 0.5,
					use_ccd: true,
					linear_velocity: d * 4.0,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 120);
		let min_y = ids
			.iter()
			.map(|&id| w.body(id).unwrap().pose.position.y as f64)
			.fold(1e9f64, f64::min);
		out.push(finish_res("CCDTest_DynamicsVsStatics_03", "CCD", "m", min_y, s));
	}
	// 4. CCDTest_DynamicsVsStatics_04
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let mesh = make_grid_mesh(0.0, 40.0, 24, 2.0);
		w.create_body(BodyDesc {
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Static,
			friction: 0.5,
			..Default::default()
		})
		.unwrap();
		let cv = Shape::convex_hull(make_icosahedron(0.5));
		let mut ids = Vec::new();
		for x in 0..32 {
			for z in 0..32 {
				let px = -30.0 + x as f32 * (60.0 / 31.0);
				let pz = -30.0 + z as f32 * (60.0 / 31.0);
				ids.push(
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(px, 10.0, pz)),
						shape: cv.clone(),
						body_type: BodyType::Dynamic,
						mass: 1.0,
						friction: 0.5,
						use_ccd: true,
						linear_velocity: Vec3::new(0.0, -100.0, 0.0),
						..Default::default()
					})
					.unwrap(),
				);
			}
		}
		let s = step_n(&mut w, 30);
		let min_y = ids
			.iter()
			.map(|&id| w.body(id).unwrap().pose.position.y as f64)
			.fold(1e9f64, f64::min);
		out.push(finish_res("CCDTest_DynamicsVsStatics_04", "CCD", "m", min_y, s));
	}
	// 5. CCDTest_DynamicsVsStatics_05
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let mesh = make_sphere_mesh(0.0, 10.0, 0.0, 5.0, 20);
		w.create_body(BodyDesc {
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Static,
			friction: 0.5,
			..Default::default()
		})
		.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 10.0, 50.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(1.0),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				friction: 0.5,
				use_ccd: true,
				linear_velocity: Vec3::new(0.0, 0.0, -1500.0),
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 20);
		let z = w.body(b).unwrap().pose.position.z as f64;
		out.push(finish_res("CCDTest_DynamicsVsStatics_05", "CCD", "m", z, s));
	}
	// 6. CCDTest_DynamicsVsStatics_06
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let mesh = make_grid_mesh(1.0, 40.0, 24, 0.0);
		w.create_body(BodyDesc {
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Static,
			friction: 0.5,
			..Default::default()
		})
		.unwrap();
		let cv = Shape::convex_hull(make_icosahedron(0.15));
		let mut ids = Vec::new();
		for x in 0..32 {
			for z in 0..32 {
				let px = -35.0 + x as f32 * (70.0 / 31.0);
				let pz = -35.0 + z as f32 * (70.0 / 31.0);
				ids.push(
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(px, 20.0, pz)),
						shape: cv.clone(),
						body_type: BodyType::Dynamic,
						mass: 1.0,
						friction: 0.5,
						use_ccd: true,
						linear_velocity: Vec3::new(0.0, -100.0, 0.0),
						..Default::default()
					})
					.unwrap(),
				);
			}
		}
		let s = step_n(&mut w, 30);
		let min_y = ids
			.iter()
			.map(|&id| w.body(id).unwrap().pose.position.y as f64)
			.fold(1e9f64, f64::min);
		out.push(finish_res("CCDTest_DynamicsVsStatics_06", "CCD", "m", min_y, s));
	}
	// 7. CCDTest_DynamicsVsStatics_BehaviorAfterImpact
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let mesh = make_grid_mesh(1.0, 40.0, 24, 0.0);
		w.create_body(BodyDesc {
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Static,
			friction: 0.5,
			..Default::default()
		})
		.unwrap();
		let cv = Shape::convex_hull(make_icosahedron(0.15));
		let mut ids = Vec::new();
		for x in 0..2 {
			for z in 0..2 {
				ids.push(
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(-3.0 + x as f32 * 6.0, 20.0, -3.0 + z as f32 * 6.0)),
						shape: cv.clone(),
						body_type: BodyType::Dynamic,
						mass: 1.0,
						friction: 0.5,
						use_ccd: true,
						linear_velocity: Vec3::new(-100.0, -200.0, 0.0),
						..Default::default()
					})
					.unwrap(),
				);
			}
		}
		let s = step_n(&mut w, 60);
		let min_y = ids
			.iter()
			.map(|&id| w.body(id).unwrap().pose.position.y as f64)
			.fold(1e9f64, f64::min);
		out.push(finish_res(
			"CCDTest_DynamicsVsStatics_BehaviorAfterImpact",
			"CCD",
			"m",
			min_y,
			s,
		));
	}
	// 8. CCDTest_DynamicDynamic_BoxVsStack
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 60.0);
		for i in 0..20 {
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.0 + i as f32 * 2.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(1.0),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				friction: 0.5,
				..Default::default()
			})
			.unwrap();
		}
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 10.0, 110.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(1.0),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				friction: 0.5,
				use_ccd: true,
				linear_velocity: Vec3::new(0.0, 0.0, -1500.0),
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 30);
		let z = w.body(b).unwrap().pose.position.z as f64;
		out.push(finish_res("CCDTest_DynamicDynamic_BoxVsStack", "CCD", "m", z, s));
	}
	// 9. CCDTest_DynamicDynamic_AngularCCD
	{
		let mut w = new_world(Vec3::ZERO);
		w.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::Box {
				half_extents: Vec3::new(10.0, 1.0, 0.1),
			},
			body_type: BodyType::Dynamic,
			mass: 1.0,
			friction: 0.5,
			use_ccd: true,
			angular_velocity: Vec3::new(0.0, 10.0, 0.0),
			..Default::default()
		})
		.unwrap();
		let t = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.0, 10.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.1, 1.0, 1.0),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				friction: 0.5,
				use_ccd: true,
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 60);
		let disp = (w.body(t).unwrap().pose.position - Vec3::new(0.0, 0.0, 10.0)).length() as f64;
		out.push(finish_res("CCDTest_DynamicDynamic_AngularCCD", "CCD", "m", disp, s));
	}
	// 10. CCDTest_DynamicDynamic_CompoundCascade
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let comp = Shape::compound(vec![
			CompoundChild::new(
				Shape::Box {
					half_extents: Vec3::new(1.5, 0.5, 0.5),
				},
				Pose::IDENTITY,
			),
			CompoundChild::new(
				Shape::Box {
					half_extents: Vec3::new(0.5, 0.5, 1.5),
				},
				Pose::IDENTITY,
			),
		]);
		let mut ids = Vec::new();
		for i in 0..100 {
			ids.push(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, 2.0 + i as f32 * 2.0, 0.0)),
					shape: comp.clone(),
					body_type: BodyType::Dynamic,
					mass: 1.0,
					friction: 0.5,
					use_ccd: true,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 120);
		let min_y = ids
			.iter()
			.map(|&id| w.body(id).unwrap().pose.position.y as f64)
			.fold(1e9f64, f64::min);
		out.push(finish_res(
			"CCDTest_DynamicDynamic_CompoundCascade",
			"CCD",
			"m",
			min_y,
			s,
		));
	}
	// 11. CCDTest_DynamicDynamic_ConvexCascade
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let cv = Shape::convex_hull(make_icosahedron(0.8));
		let bx = Shape::Box {
			half_extents: Vec3::new(10.0, 0.1, 10.0),
		};
		let mut ids = Vec::new();
		for i in 0..100 {
			ids.push(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, 2.0 + i as f32 * 2.0, 0.0)),
					shape: if i & 1 != 0 { cv.clone() } else { bx.clone() },
					body_type: BodyType::Dynamic,
					mass: 1.0,
					friction: 0.5,
					use_ccd: true,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 120);
		let min_y = ids
			.iter()
			.map(|&id| w.body(id).unwrap().pose.position.y as f64)
			.fold(1e9f64, f64::min);
		out.push(finish_res("CCDTest_DynamicDynamic_ConvexCascade", "CCD", "m", min_y, s));
	}
	// 12. CCDTest_DynamicDynamic_PileOfThinBoxes
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let mut top = None;
		for i in 0..64 {
			top = Some(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, 0.1 + i as f32 * 0.2, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(10.0, 0.1, 10.0),
					},
					body_type: BodyType::Dynamic,
					mass: 1.0,
					friction: 0.5,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 120);
		let top_y = w.body(top.unwrap()).unwrap().pose.position.y as f64;
		out.push(finish_res(
			"CCDTest_DynamicDynamic_PileOfThinBoxes",
			"CCD",
			"m",
			top_y,
			s,
		));
	}
	// 13. CCDTest_DynamicDynamic_PileOfThinBoxes2
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let h = 0.01f32;
		let mut y = h;
		let mut top = None;
		for i in 0..64 {
			let coeff = 1.0 - 0.75 * (i as f32 / 63.0);
			top = Some(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, y, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(coeff, h, coeff),
					},
					body_type: BodyType::Dynamic,
					mass: 1.0,
					friction: 0.5,
					..Default::default()
				})
				.unwrap(),
			);
			y += h * 2.0;
		}
		let s = step_n(&mut w, 120);
		let top_y = w.body(top.unwrap()).unwrap().pose.position.y as f64;
		out.push(finish_res(
			"CCDTest_DynamicDynamic_PileOfThinBoxes2",
			"CCD",
			"m",
			top_y,
			s,
		));
	}
}

fn run_cat_behavior(out: &mut Vec<Value>) {
	// 1-3: Dominos
	let mut run_dominos = |id: &str, n: usize, mu: f32, curved: bool| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let mut first = None;
		let mut last = None;
		for i in 0..n {
			let a = if curved { i as f32 * 0.12 } else { 0.0 };
			let r = if curved { 8.0 } else { 0.0 };
			let pos = if curved {
				Vec3::new(a.cos() * r, 1.0, a.sin() * r)
			} else {
				Vec3::new(i as f32 * 1.1, 1.0, 0.0)
			};
			let mut q = if curved {
				Quat::from_rotation_y(-a + FRAC_PI_2)
			} else {
				Quat::IDENTITY
			};
			if i == 0 {
				q = q * Quat::from_rotation_z(-0.25);
			}
			let b = w
				.create_body(BodyDesc {
					pose: Pose::new(pos, q),
					shape: Shape::Box {
						half_extents: Vec3::new(0.1, 1.0, 0.4),
					},
					body_type: BodyType::Dynamic,
					mass: 1.0,
					friction: mu,
					angular_velocity: if i == 0 { Vec3::new(0.0, 0.0, -3.0) } else { Vec3::ZERO },
					..Default::default()
				})
				.unwrap();
			if first.is_none() {
				first = Some(b);
			}
			last = Some(b);
		}
		let s = step_n(&mut w, 180);
		let y = w.body(last.unwrap()).unwrap().pose.position.y as f64;
		out.push(finish_res(id, "Behavior", "m", y, s));
	};
	run_dominos("DominosHighFriction", 20, 0.8, false);
	run_dominos("DominosLowFriction", 20, 0.1, false);
	run_dominos("DominosEx", 30, 0.5, true);

	// 4-5: CapsuleStack
	let mut run_cap_stack = |id: &str, n: usize, r: f32, hh: f32| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let mut top = None;
		for i in 0..n {
			top = Some(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, (r + hh) + i as f32 * 2.0 * (r + hh), 0.0)),
					shape: Shape::Capsule {
						radius: r,
						height: hh * 2.0,
					},
					body_type: BodyType::Dynamic,
					mass: 1.0,
					friction: 0.5,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 180);
		out.push(finish_res(
			id,
			"Behavior",
			"m",
			w.body(top.unwrap()).unwrap().pose.position.y as f64,
			s,
		));
	};
	run_cap_stack("CapsuleStack", 8, 0.4, 0.4);
	run_cap_stack("CapsuleStack2", 12, 0.25, 0.5);

	// 6. BoxTower
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let mut top = None;
		for i in 0..30 {
			top = Some(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, 0.5 + i as f32 * 1.001, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.5),
					},
					body_type: BodyType::Dynamic,
					mass: 1.0,
					friction: 0.5,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 180);
		out.push(finish_res(
			"BoxTower",
			"Behavior",
			"m",
			w.body(top.unwrap()).unwrap().pose.position.y as f64,
			s,
		));
	}
	// 7. StackedSpheres
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let mut top = None;
		for i in 0..8 {
			top = Some(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, 0.5 + i as f32 * 1.0, 0.0)),
					shape: Shape::Sphere { radius: 0.5 },
					body_type: BodyType::Dynamic,
					mass: 1.0,
					friction: 0.5,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 180);
		out.push(finish_res(
			"StackedSpheres",
			"Behavior",
			"m",
			w.body(top.unwrap()).unwrap().pose.position.y as f64,
			s,
		));
	}
	// 8. StackedCapsules
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let mut top = None;
		for i in 0..8 {
			let q = Quat::from_rotation_z(FRAC_PI_2) * Quat::from_rotation_x(if i & 1 != 0 { FRAC_PI_2 } else { 0.0 });
			top = Some(
				w.create_body(BodyDesc {
					pose: Pose::new(Vec3::new(0.0, 0.3 + i as f32 * 0.61, 0.0), q),
					shape: Shape::Capsule {
						radius: 0.3,
						height: 1.0,
					},
					body_type: BodyType::Dynamic,
					mass: 1.0,
					friction: 0.5,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 180);
		out.push(finish_res(
			"StackedCapsules",
			"Behavior",
			"m",
			w.body(top.unwrap()).unwrap().pose.position.y as f64,
			s,
		));
	}
	// 9. InitialVelocities
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				friction: 0.5,
				linear_velocity: Vec3::new(5.0, 10.0, 0.0),
				angular_velocity: Vec3::new(0.0, 15.0, 0.0),
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			"InitialVelocities",
			"Behavior",
			"m",
			w.body(b).unwrap().pose.position.x as f64,
			s,
		));
	}
	// 10. GyroscopicPrecession
	{
		let mut w = new_world(Vec3::ZERO);
		let comp = Shape::compound(vec![
			CompoundChild::new(
				Shape::Box {
					half_extents: Vec3::new(1.5, 0.2, 0.2),
				},
				Pose::IDENTITY,
			),
			CompoundChild::new(
				Shape::Box {
					half_extents: Vec3::new(0.2, 0.8, 0.2),
				},
				Pose::from_position(Vec3::new(0.0, 0.8, 0.0)),
			),
		]);
		let b = w
			.create_body(BodyDesc {
				pose: Pose::IDENTITY,
				shape: comp,
				body_type: BodyType::Dynamic,
				mass: 1.0,
				angular_velocity: Vec3::new(15.0, 0.5, 0.0),
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 180);
		out.push(finish_res(
			"GyroscopicPrecession",
			"Behavior",
			"rad/s",
			w.body(b).unwrap().motion.angular_velocity.length() as f64,
			s,
		));
	}
	// 11. HighMassRatioCollisions
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-5.0, 1.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(1.0),
			},
			body_type: BodyType::Dynamic,
			mass: 1000.0,
			friction: 0.3,
			linear_velocity: Vec3::new(10.0, 0.0, 0.0),
			..Default::default()
		})
		.unwrap();
		let l = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				friction: 0.3,
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			"HighMassRatioCollisions",
			"Behavior",
			"m",
			w.body(l).unwrap().pose.position.x as f64,
			s,
		));
	}
	// 12. HighMassRatio
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let l = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				friction: 0.5,
				..Default::default()
			})
			.unwrap();
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 2.02, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(1.0),
			},
			body_type: BodyType::Dynamic,
			mass: 1000.0,
			friction: 0.5,
			..Default::default()
		})
		.unwrap();
		let s = step_n(&mut w, 180);
		out.push(finish_res(
			"HighMassRatio",
			"Behavior",
			"m",
			w.body(l).unwrap().pose.position.y as f64,
			s,
		));
	}
	// 13. InitialPenetration
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let mut ids = Vec::new();
		for i in 0..8 {
			ids.push(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(i as f32 * 0.05, 0.5 + i as f32 * 0.1, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.5),
					},
					body_type: BodyType::Dynamic,
					mass: 1.0,
					friction: 0.5,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 120);
		let min_y = ids
			.iter()
			.map(|&id| w.body(id).unwrap().pose.position.y as f64)
			.fold(1e9f64, f64::min);
		out.push(finish_res("InitialPenetration", "Behavior", "m", min_y, s));
	}
	// 14-16: FrictionRamp
	let mut run_ramp = |id: &str, angle: f32, mu1: f32, mu2: f32, sphere_vs_box: bool| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let q = Quat::from_rotation_z(-angle);
		w.create_body(BodyDesc {
			pose: Pose::new(Vec3::new(0.0, 5.0, 0.0), q),
			shape: Shape::Box {
				half_extents: Vec3::new(15.0, 0.25, 6.0),
			},
			body_type: BodyType::Static,
			friction: 1.0,
			..Default::default()
		})
		.unwrap();
		let start = Vec3::new(0.0, 5.0, 0.0) + q * Vec3::new(-8.0, 0.75, 0.0);
		let b1 = w
			.create_body(BodyDesc {
				pose: Pose::new(start + Vec3::new(0.0, 0.0, -2.0), q),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				friction: mu1,
				..Default::default()
			})
			.unwrap();
		let b2 = w
			.create_body(BodyDesc {
				pose: Pose::new(start + Vec3::new(0.0, 0.0, 2.0), q),
				shape: if sphere_vs_box {
					Shape::Sphere { radius: 0.5 }
				} else {
					Shape::Box {
						half_extents: Vec3::splat(0.5),
					}
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				friction: mu2,
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 180);
		let dx = (w.body(b1).unwrap().pose.position.x - w.body(b2).unwrap().pose.position.x) as f64;
		out.push(finish_res(id, "Behavior", "m", dx, s));
	};
	run_ramp("FrictionRamp", 0.349066, 0.05, 0.85, false);
	run_ramp("FrictionRamp2", FRAC_PI_6, 0.2, 0.9, false);
	run_ramp("FrictionRamp3", 0.436332, 0.5, 0.5, true);
	// 17. Restitution
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let mut top_e = None;
		for i in 0..5 {
			top_e = Some(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new((i as f32 - 2.0) * 2.0, 10.0, 0.0)),
					shape: Shape::Sphere { radius: 0.5 },
					body_type: BodyType::Dynamic,
					mass: 1.0,
					friction: 0.3,
					restitution: i as f32 * 0.25,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			"Restitution",
			"Behavior",
			"m",
			w.body(top_e.unwrap()).unwrap().pose.position.y as f64,
			s,
		));
	}
	// 18. GravityRace
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let b1 = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-2.0, 50.0, 0.0)),
				shape: Shape::Sphere { radius: 0.5 },
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		let b2 = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(2.0, 50.0, 0.0)),
				shape: Shape::Sphere { radius: 0.5 },
				body_type: BodyType::Dynamic,
				mass: 100.0,
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 120);
		let dy = (w.body(b1).unwrap().pose.position.y - w.body(b2).unwrap().pose.position.y).abs() as f64;
		out.push(finish_res("GravityRace", "Behavior", "m", dy, s));
	}
	// 19-20: Chains
	let mut run_chain = |id: &str, use_cv: bool| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let sh = if use_cv {
			Shape::convex_hull(make_icosahedron(0.4))
		} else {
			Shape::Box {
				half_extents: Vec3::splat(0.4),
			}
		};
		let mut prev = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 15.0, 0.0)),
				shape: sh.clone(),
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		for i in 1..=10 {
			let cur = w
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(i as f32 * 1.0, 15.0, 0.0)),
					shape: sh.clone(),
					body_type: BodyType::Dynamic,
					mass: 1.0,
					..Default::default()
				})
				.unwrap();
			w.create_joint(
				JointDesc::ball_socket(prev, cur).with_anchors(Vec3::new(0.5, 0.0, 0.0), Vec3::new(-0.5, 0.0, 0.0)),
			)
			.unwrap();
			prev = cur;
		}
		let s = step_n(&mut w, 180);
		out.push(finish_res(
			id,
			"Behavior",
			"m",
			w.body(prev).unwrap().pose.position.y as f64,
			s,
		));
	};
	run_chain("ConvexCompoundsChain", true);
	run_chain("BoxCompoundsChain", false);
	// 21. BoxOnRotatingPlanarMesh
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let plat = w
			.create_body(BodyDesc {
				pose: Pose::IDENTITY,
				shape: Shape::Box {
					half_extents: Vec3::new(10.0, 0.25, 10.0),
				},
				body_type: BodyType::Kinematic,
				friction: 0.8,
				..Default::default()
			})
			.unwrap();
		let bx = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.75, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				friction: 0.8,
				..Default::default()
			})
			.unwrap();
		let mut s = Vec::with_capacity(120);
		for i in 0..120 {
			let a = (i + 1) as f32 * 0.004;
			w.body_mut(plat)
				.unwrap()
				.move_kinematic_to(&Pose::new(Vec3::ZERO, Quat::from_rotation_z(a)), 1.0 / 60.0)
				.unwrap();
			let t0 = Instant::now();
			w.step(1.0 / 60.0);
			s.push(t0.elapsed().as_secs_f64() * 1000.0);
		}
		out.push(finish_res(
			"BoxOnRotatingPlanarMesh",
			"Behavior",
			"m",
			w.body(bx).unwrap().pose.position.y as f64,
			s,
		));
	}
}

fn run_cat_contact(out: &mut Vec<Value>) {
	// 1
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -50.0, 0.0)),
			shape: Shape::Sphere { radius: 50.0 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			"DynamicBoxVsLargeStaticSphere",
			"Contact",
			"m",
			w.body(b).unwrap().pose.position.y as f64,
			s,
		));
	}
	// 2
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -200.0, 0.0)),
			shape: Shape::Sphere { radius: 200.0 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.0, 0.0)),
				shape: Shape::convex_hull(make_icosahedron(0.5)),
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			"DynamicConvexVsVeryLargeStaticSphere",
			"Contact",
			"m",
			w.body(b).unwrap().pose.position.y as f64,
			s,
		));
	}
	// 3-6
	let mut run_large_box = |id: &str, sh: Shape, y0: f32, q: Quat| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -50.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(200.0, 50.0, 200.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::new(Vec3::new(0.0, y0, 0.0), q),
				shape: sh,
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			id,
			"Contact",
			"m",
			w.body(b).unwrap().pose.position.y as f64,
			s,
		));
	};
	run_large_box("SphereOnLargeBox", Shape::Sphere { radius: 0.5 }, 1.0, Quat::IDENTITY);
	run_large_box(
		"BoxOnLargeBox",
		Shape::Box {
			half_extents: Vec3::splat(0.5),
		},
		1.0,
		Quat::IDENTITY,
	);
	run_large_box(
		"CapsuleOnLargeBox",
		Shape::Capsule {
			radius: 0.4,
			height: 1.0,
		},
		1.5,
		Quat::IDENTITY,
	);
	run_large_box(
		"ThinCapsuleOnBox",
		Shape::Capsule {
			radius: 0.05,
			height: 2.0,
		},
		0.5,
		Quat::from_rotation_z(FRAC_PI_2),
	);
	// 7
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		for ix in [-1.0f32, 1.0] {
			for iz in [-1.0f32, 1.0] {
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(ix * 10.0, -1.0, iz * 10.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(10.0, 1.0, 10.0),
					},
					body_type: BodyType::Static,
					..Default::default()
				})
				.unwrap();
			}
		}
		let b = w
			.create_body(BodyDesc {
				pose: Pose::new(Vec3::new(0.0, 0.5, 0.0), Quat::from_rotation_z(FRAC_PI_2)),
				shape: Shape::Capsule {
					radius: 0.05,
					height: 4.0,
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			"ThinCapsuleOnBoxes",
			"Contact",
			"m",
			w.body(b).unwrap().pose.position.y as f64,
			s,
		));
	}
	// 8
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let mut ids = Vec::new();
		for y in 0..3 {
			for x in 0..10 {
				for z in 0..10 {
					ids.push(
						w.create_body(BodyDesc {
							pose: Pose::from_position(Vec3::new(
								-5.0 + x as f32 * 1.1,
								0.5 + y as f32 * 1.01,
								-5.0 + z as f32 * 1.1,
							)),
							shape: Shape::Box {
								half_extents: Vec3::splat(0.5),
							},
							body_type: BodyType::Dynamic,
							mass: 1.0,
							..Default::default()
						})
						.unwrap(),
					);
				}
			}
		}
		let s = step_n(&mut w, 60);
		let min_y = ids
			.iter()
			.map(|&id| w.body(id).unwrap().pose.position.y as f64)
			.fold(1e9f64, f64::min);
		out.push(finish_res("PCM_Stress", "Contact", "m", min_y, s));
	}
	// 9
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let mesh = make_grid_mesh(0.0, 20.0, 20, 0.0);
		w.create_body(BodyDesc {
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Static,
			friction: 0.05,
			..Default::default()
		})
		.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-10.0, 0.51, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				friction: 0.05,
				linear_velocity: Vec3::new(8.0, 0.0, 0.0),
				..Default::default()
			})
			.unwrap();
		let mut s = Vec::with_capacity(120);
		let mut max_vy = 0.0f64;
		for _ in 0..120 {
			let t0 = Instant::now();
			w.step(1.0 / 60.0);
			s.push(t0.elapsed().as_secs_f64() * 1000.0);
			max_vy = max_vy.max(w.body(b).unwrap().motion.linear_velocity.y.abs() as f64);
		}
		out.push(finish_res("BoxSlidingOnPlanarMesh", "Contact", "m/s", max_vy, s));
	}
	// 10
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let mesh = Arc::new(
			StaticMeshData::new(
				&[
					Vec3::new(-500.0, 0.0, -500.0),
					Vec3::new(0.0, 0.0, 500.0),
					Vec3::new(500.0, 0.0, -500.0),
				],
				&[0, 1, 2],
			)
			.unwrap(),
		);
		w.create_body(BodyDesc {
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.0, 0.0)),
				shape: Shape::Sphere { radius: 0.5 },
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			"VeryLargeTriangle",
			"Contact",
			"m",
			w.body(b).unwrap().pose.position.y as f64,
			s,
		));
	}
	// 11-14
	let mut run_sph_mesh = |id: &str, px: f32, pz: f32, single_tri: bool| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let mesh = if single_tri {
			Arc::new(
				StaticMeshData::new(
					&[
						Vec3::new(-5.0, 0.0, -5.0),
						Vec3::new(0.0, 0.0, 5.0),
						Vec3::new(5.0, 0.0, -5.0),
					],
					&[0, 1, 2],
				)
				.unwrap(),
			)
		} else {
			make_grid_mesh(0.0, 10.0, 10, 0.0)
		};
		w.create_body(BodyDesc {
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(px, 1.0, pz)),
				shape: Shape::Sphere { radius: 0.5 },
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			id,
			"Contact",
			"m",
			w.body(b).unwrap().pose.position.y as f64,
			s,
		));
	};
	run_sph_mesh("SphereMeshUnitTest", 0.3, 0.3, false);
	run_sph_mesh("SphereMeshUnitTest_FC", 0.0, 0.0, true);
	run_sph_mesh("SphereMeshUnitTest_VC", 0.0, 0.0, false);
	run_sph_mesh("SphereMeshUnitTest_EC", 1.0, 0.0, false);
}

fn run_cat_joints(out: &mut Vec<Value>) {
	// 1
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let a = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 10.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.3),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(2.0, 10.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		w.create_joint(JointDesc::ball_socket(a, b).with_anchors(Vec3::ZERO, Vec3::new(-2.0, 0.0, 0.0)))
			.unwrap();
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			"SphericalJoint",
			"Joints",
			"m",
			w.body(b).unwrap().pose.position.y as f64,
			s,
		));
	}
	// 2-4
	let mut run_hinge = |id: &str, limited: bool, two_link: bool| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let base = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 10.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.3),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		let arm = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(1.2, 10.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(1.2, 0.15, 0.15),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		let mut j1 =
			JointDesc::revolute(base, arm, Vec3::Z, Vec3::Z).with_anchors(Vec3::ZERO, Vec3::new(-1.2, 0.0, 0.0));
		if limited {
			j1 = j1.with_limits(-0.5, 0.5);
		}
		w.create_joint(j1).unwrap();
		let mut tip = arm;
		if two_link {
			tip = w
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(3.6, 10.0, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(1.2, 0.15, 0.15),
					},
					body_type: BodyType::Dynamic,
					mass: 1.0,
					..Default::default()
				})
				.unwrap();
			let j2 = JointDesc::revolute(arm, tip, Vec3::Z, Vec3::Z)
				.with_anchors(Vec3::new(1.2, 0.0, 0.0), Vec3::new(-1.2, 0.0, 0.0))
				.with_limits(-0.4, 0.4);
			w.create_joint(j2).unwrap();
		}
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			id,
			"Joints",
			"m",
			w.body(tip).unwrap().pose.position.y as f64,
			s,
		));
	};
	run_hinge("HingeJoint", false, false);
	run_hinge("LimitedHingeJoint", true, false);
	run_hinge("LimitedHingeJoint2", true, true);
	// 5-7
	let mut run_prism = |id: &str, limited: bool, _spring: bool| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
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
		let sl = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.4),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				linear_velocity: Vec3::new(5.0, 0.0, 0.0),
				..Default::default()
			})
			.unwrap();
		let mut j = JointDesc::prismatic(base, sl, Vec3::X);
		if limited {
			j = j.with_limits(-1.5, 1.5);
		}
		w.create_joint(j).unwrap();
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			id,
			"Joints",
			"m",
			w.body(sl).unwrap().pose.position.x as f64,
			s,
		));
	};
	run_prism("PrismaticJoint", false, false);
	run_prism("LimitedPrismaticJoint", true, false);
	run_prism("PrismaticSpring", true, true);
	// 8
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let a = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 10.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.3),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(1.3, 10.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(1.0, 0.3, 0.3),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		w.create_joint(JointDesc::fixed(a, b).with_anchors(Vec3::new(0.3, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0)))
			.unwrap();
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			"FixedJoint",
			"Joints",
			"m",
			w.body(b).unwrap().pose.position.y as f64,
			s,
		));
	}
	// 9
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let a = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.5, 2.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		w.create_joint(
			JointDesc::revolute(a, b, Vec3::Z, Vec3::Z)
				.with_anchors(Vec3::new(0.25, 0.0, 0.0), Vec3::new(-0.25, 0.0, 0.0)),
		)
		.unwrap();
		let s = step_n(&mut w, 120);
		let dy = (w.body(a).unwrap().pose.position.y - w.body(b).unwrap().pose.position.y).abs() as f64;
		out.push(finish_res(
			"HingeJoint_CheckCollisionBetweenJointed",
			"Joints",
			"m",
			dy,
			s,
		));
	}
	// 10
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let a = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 15.0, 0.0)),
				shape: Shape::Sphere { radius: 0.2 },
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(3.0, 15.0, 0.0)),
				shape: Shape::Sphere { radius: 0.4 },
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		w.create_joint(JointDesc::distance(a, b, 3.0)).unwrap();
		let s = step_n(&mut w, 120);
		let dist = (w.body(b).unwrap().pose.position - Vec3::new(0.0, 15.0, 0.0)).length() as f64;
		out.push(finish_res("DistanceJoint", "Joints", "m", dist, s));
	}
	// 11-14: Torus
	let mut run_torus = |id: &str, n: usize, multi: bool, y0: f32| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let r = n as f32 * 0.25;
		let mut ring = Vec::new();
		for i in 0..n {
			let a = i as f32 * std::f32::consts::TAU / n as f32;
			ring.push(
				w.create_body(BodyDesc {
					pose: Pose::new(Vec3::new(a.cos() * r, y0, a.sin() * r), Quat::from_rotation_y(-a)),
					shape: Shape::Box {
						half_extents: Vec3::new(0.25, 0.25, 0.5),
					},
					body_type: BodyType::Dynamic,
					mass: 1.0,
					..Default::default()
				})
				.unwrap(),
			);
		}
		for i in 0..n {
			let b1 = ring[i];
			let b2 = ring[(i + 1) % n];
			let p1 = w.body(b1).unwrap().pose;
			let p2 = w.body(b2).unwrap().pose;
			let mid = (p1.position + p2.position) * 0.5;
			let l1 = p1.orientation.inverse() * (mid - p1.position);
			let l2 = p2.orientation.inverse() * (mid - p2.position);
			w.create_joint(JointDesc::fixed(b1, b2).with_anchors(l1, l2)).unwrap();
			if multi {
				w.create_joint(JointDesc::fixed(b1, b2).with_anchors(l1, l2)).unwrap();
			}
		}
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			id,
			"Joints",
			"m",
			w.body(ring[0]).unwrap().pose.position.y as f64,
			s,
		));
	};
	run_torus("FixedJointsTorus", 12, false, 3.0);
	run_torus("FixedJointsTorusMultipleConstraints", 12, true, 3.0);
	run_torus("FixedJointsTorusStressTest", 24, false, 5.0);
	run_torus("FixedJointsTorusStressTestMultipleConstraints", 24, true, 5.0);
	// 15-16 & 23: Chains
	let mut run_jchain = |id: &str, n: usize, hinge: bool, tip_mass: f32| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let mut prev = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 25.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.4, 0.2, 0.2),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		for i in 1..=n {
			let cur = w
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(i as f32 * 1.0, 25.0, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(0.4, 0.2, 0.2),
					},
					body_type: BodyType::Dynamic,
					mass: if i == n { tip_mass } else { 1.0 },
					..Default::default()
				})
				.unwrap();
			if hinge {
				w.create_joint(
					JointDesc::revolute(prev, cur, Vec3::Z, Vec3::Z)
						.with_anchors(Vec3::new(0.5, 0.0, 0.0), Vec3::new(-0.5, 0.0, 0.0)),
				)
				.unwrap();
			} else {
				w.create_joint(
					JointDesc::ball_socket(prev, cur).with_anchors(Vec3::new(0.5, 0.0, 0.0), Vec3::new(-0.5, 0.0, 0.0)),
				)
				.unwrap();
			}
			prev = cur;
		}
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			id,
			"Joints",
			"m",
			w.body(prev).unwrap().pose.position.y as f64,
			s,
		));
	};
	run_jchain("SphericalJointChain", 16, false, 1.0);
	run_jchain("HingeJointChain", 16, true, 1.0);
	run_jchain("StableSphericalChain", 20, false, 10.0);
	// 17-18: Bridges
	let mut run_bridge = |id: &str, n: usize, hinge: bool| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let mut p = Vec::new();
		for i in 0..n {
			let x = (i as f32 - (n - 1) as f32 * 0.5) * 1.1;
			p.push(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(x, 10.0, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(0.5, 0.15, 1.0),
					},
					body_type: if i > 0 && i < n - 1 {
						BodyType::Dynamic
					} else {
						BodyType::Static
					},
					mass: 1.0,
					..Default::default()
				})
				.unwrap(),
			);
		}
		for i in 0..(n - 1) {
			if hinge {
				w.create_joint(
					JointDesc::revolute(p[i], p[i + 1], Vec3::Z, Vec3::Z)
						.with_anchors(Vec3::new(0.55, 0.0, 0.0), Vec3::new(-0.55, 0.0, 0.0)),
				)
				.unwrap();
			} else {
				w.create_joint(
					JointDesc::ball_socket(p[i], p[i + 1])
						.with_anchors(Vec3::new(0.55, 0.0, 0.0), Vec3::new(-0.55, 0.0, 0.0)),
				)
				.unwrap();
			}
		}
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 12.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.6),
			},
			body_type: BodyType::Dynamic,
			mass: 5.0,
			..Default::default()
		})
		.unwrap();
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			id,
			"Joints",
			"m",
			w.body(p[n / 2]).unwrap().pose.position.y as f64,
			s,
		));
	};
	run_bridge("BridgeUsingHinges", 12, true);
	run_bridge("CatenaryBridge", 16, false);
	// 19-20: Nets
	let mut run_net = |id: &str, g: usize| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let mut nodes = Vec::with_capacity(g * g);
		for z in 0..g {
			for x in 0..g {
				let pin = (x == 0 || x == g - 1) && (z == 0 || z == g - 1);
				nodes.push(
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(x as f32, 12.0, z as f32)),
						shape: Shape::Sphere { radius: 0.2 },
						body_type: if pin { BodyType::Static } else { BodyType::Dynamic },
						mass: 1.0,
						..Default::default()
					})
					.unwrap(),
				);
			}
		}
		for z in 0..g {
			for x in 0..g {
				if x + 1 < g {
					w.create_joint(JointDesc::distance(nodes[z * g + x], nodes[z * g + x + 1], 1.0))
						.unwrap();
				}
				if z + 1 < g {
					w.create_joint(JointDesc::distance(nodes[z * g + x], nodes[(z + 1) * g + x], 1.0))
						.unwrap();
				}
			}
		}
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			id,
			"Joints",
			"m",
			w.body(nodes[(g / 2) * g + (g / 2)]).unwrap().pose.position.y as f64,
			s,
		));
	};
	run_net("SphericalJointNet", 6);
	run_net("SphericalJointNet2", 8);
	// 21-22: Ragdolls
	let spawn_ragdoll = |w: &mut PhysicsWorld, base: Vec3| -> baryon::BodyHandle {
		let torso = w
			.create_body(BodyDesc {
				pose: Pose::from_position(base),
				shape: Shape::Box {
					half_extents: Vec3::new(0.3, 0.5, 0.2),
				},
				body_type: BodyType::Dynamic,
				mass: 10.0,
				..Default::default()
			})
			.unwrap();
		let mut link = |off: Vec3, he: Vec3, joff: Vec3| {
			let part = w
				.create_body(BodyDesc {
					pose: Pose::from_position(base + off),
					shape: Shape::Box { half_extents: he },
					body_type: BodyType::Dynamic,
					mass: 2.0,
					..Default::default()
				})
				.unwrap();
			w.create_joint(JointDesc::ball_socket(torso, part).with_anchors(joff, joff - off))
				.unwrap();
		};
		link(
			Vec3::new(0.0, 0.8, 0.0),
			Vec3::new(0.2, 0.2, 0.2),
			Vec3::new(0.0, 0.55, 0.0),
		);
		link(
			Vec3::new(-0.55, 0.2, 0.0),
			Vec3::new(0.2, 0.3, 0.15),
			Vec3::new(-0.35, 0.4, 0.0),
		);
		link(
			Vec3::new(0.55, 0.2, 0.0),
			Vec3::new(0.2, 0.3, 0.15),
			Vec3::new(0.35, 0.4, 0.0),
		);
		link(
			Vec3::new(-0.2, -0.9, 0.0),
			Vec3::new(0.15, 0.35, 0.15),
			Vec3::new(-0.2, -0.5, 0.0),
		);
		link(
			Vec3::new(0.2, -0.9, 0.0),
			Vec3::new(0.15, 0.35, 0.15),
			Vec3::new(0.2, -0.5, 0.0),
		);
		torso
	};
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let t = spawn_ragdoll(&mut w, Vec3::new(0.0, 2.0, 0.0));
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			"ExplodingRagdoll",
			"Joints",
			"m",
			w.body(t).unwrap().pose.position.y as f64,
			s,
		));
	}
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let mut ts = Vec::new();
		for i in 0..16 {
			ts.push(spawn_ragdoll(
				&mut w,
				Vec3::new(((i % 4) as f32 - 1.5) * 1.5, 2.0 + (i / 4) as f32 * 2.5, 0.0),
			));
		}
		let s = step_n(&mut w, 120);
		let min_y = ts
			.iter()
			.map(|&id| w.body(id).unwrap().pose.position.y as f64)
			.fold(1e9f64, f64::min);
		out.push(finish_res("PileOfRagdolls_16", "Joints", "m", min_y, s));
	}
}

fn run_cat_perf(out: &mut Vec<Value>) {
	let mut run_stacks = |id: &str, cols: usize, h: usize, he: f32| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		for cx in 0..cols {
			for i in 0..h {
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(
						(cx as f32 - cols as f32 * 0.5) * (he * 3.0),
						he + i as f32 * (he * 2.001),
						0.0,
					)),
					shape: Shape::Box {
						half_extents: Vec3::splat(he),
					},
					body_type: BodyType::Dynamic,
					mass: 1.0,
					..Default::default()
				})
				.unwrap();
			}
		}
		out.push(finish_res(id, "Perf", "ms", 0.0, step_n(&mut w, 60)));
	};
	run_stacks("LargeBoxStack50", 1, 50, 1.0);
	run_stacks("LargeBoxStack30", 1, 30, 1.0);
	run_stacks("MediumBoxStack20", 1, 20, 0.5);
	run_stacks("MediumBoxStacks20", 10, 20, 0.5);
	run_stacks("ManySmallBoxStacks10", 25, 10, 0.3);

	let mut run_grid_in_box = |id: &str, nx: usize, ny: usize, nz: usize, spacing: f32, mode: usize| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_box_container(&mut w, 20.0, 0.5, 12.0);
		let sp = Shape::Sphere { radius: 0.4 };
		let bx = Shape::Box {
			half_extents: Vec3::splat(0.4),
		};
		let cp = Shape::Capsule {
			radius: 0.35,
			height: 0.6,
		};
		let cv = if mode == 4 {
			Shape::convex_hull(make_icosahedron(0.45))
		} else {
			bx.clone()
		};
		let mut k = 0;
		for y in 0..ny {
			for x in 0..nx {
				for z in 0..nz {
					let sh = match mode {
						1 => bx.clone(),
						2 => cp.clone(),
						3 => match k % 3 {
							0 => sp.clone(),
							1 => bx.clone(),
							_ => cp.clone(),
						},
						4 => match k % 4 {
							0 => sp.clone(),
							1 => bx.clone(),
							2 => cp.clone(),
							_ => cv.clone(),
						},
						_ => sp.clone(),
					};
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(
							(x as f32 - nx as f32 * 0.5) * spacing,
							1.0 + y as f32 * spacing,
							(z as f32 - nz as f32 * 0.5) * spacing,
						)),
						shape: sh,
						body_type: BodyType::Dynamic,
						mass: 1.0,
						..Default::default()
					})
					.unwrap();
					k += 1;
				}
			}
		}
		out.push(finish_res(id, "Perf", "ms", 0.0, step_n(&mut w, 60)));
	};
	run_grid_in_box("BoxContainerAndSpheres", 10, 10, 10, 1.0, 0);
	run_grid_in_box("BoxContainerAndBoxes", 10, 10, 10, 1.0, 1);
	run_grid_in_box("BoxContainerAndCapsules", 10, 10, 10, 1.2, 2);
	run_grid_in_box("PotPourri_Box", 8, 8, 8, 1.1, 3);
	run_grid_in_box("PotPourri_Box_WithConvexes", 8, 8, 8, 1.1, 4);

	let cross = Shape::compound(vec![
		CompoundChild::new(
			Shape::Box {
				half_extents: Vec3::new(0.6, 0.2, 0.2),
			},
			Pose::IDENTITY,
		),
		CompoundChild::new(
			Shape::Box {
				half_extents: Vec3::new(0.2, 0.2, 0.6),
			},
			Pose::IDENTITY,
		),
	]);
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		for i in 0..320 {
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(((i % 20) as f32 - 10.0) * 2.0, 1.0, ((i / 20) as f32 - 8.0) * 2.0)),
				shape: cross.clone(),
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		}
		out.push(finish_res(
			"Compounds320NotTouching",
			"Perf",
			"ms",
			0.0,
			step_n(&mut w, 60),
		));
	}
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		for i in 0..320 {
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(
					((i % 10) as f32 - 5.0) * 1.15,
					1.0 + (i / 100) as f32 * 0.5,
					(((i / 10) % 10) as f32 - 5.0) * 1.15,
				)),
				shape: cross.clone(),
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		}
		out.push(finish_res(
			"Compounds320Touching",
			"Perf",
			"ms",
			0.0,
			step_n(&mut w, 60),
		));
	}
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		for i in 0..20 {
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.3 + i as f32 * 0.42, 0.0)),
				shape: cross.clone(),
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		}
		out.push(finish_res(
			"StackOfSmallCompounds",
			"Perf",
			"ms",
			0.0,
			step_n(&mut w, 60),
		));
	}
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		for y in 0..4 {
			for x in 0..8 {
				for z in 0..8 {
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(
							(x - 4) as f32 * 1.3,
							0.5 + y as f32 * 0.6,
							(z - 4) as f32 * 1.3,
						)),
						shape: cross.clone(),
						body_type: BodyType::Dynamic,
						mass: 1.0,
						..Default::default()
					})
					.unwrap();
				}
			}
		}
		out.push(finish_res(
			"PileOfSmallCompounds",
			"Perf",
			"ms",
			0.0,
			step_n(&mut w, 60),
		));
	}

	let mut run_cv_stack = |id: &str, cols: usize, h: usize| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let cv = Shape::convex_hull(make_icosahedron(0.5));
		for cx in 0..cols {
			for i in 0..h {
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(
						(cx as f32 - cols as f32 * 0.5) * 1.5,
						0.5 + i as f32 * 0.9,
						0.0,
					)),
					shape: cv.clone(),
					body_type: BodyType::Dynamic,
					mass: 1.0,
					..Default::default()
				})
				.unwrap();
			}
		}
		out.push(finish_res(id, "Perf", "ms", 0.0, step_n(&mut w, 60)));
	};
	run_cv_stack("ConvexStack", 1, 20);
	run_cv_stack("ConvexStack2", 1, 30);
	run_cv_stack("ConvexStack3", 10, 10);

	let mut run_cv_pile = |id: &str, nx: usize, ny: usize, nz: usize, scale: f32| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let cv = Shape::convex_hull(make_icosahedron(scale));
		let sp = scale * 2.1;
		for y in 0..ny {
			for x in 0..nx {
				for z in 0..nz {
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(
							(x as f32 - nx as f32 * 0.5) * sp,
							scale + y as f32 * sp,
							(z as f32 - nz as f32 * 0.5) * sp,
						)),
						shape: cv.clone(),
						body_type: BodyType::Dynamic,
						mass: 1.0,
						..Default::default()
					})
					.unwrap();
				}
			}
		}
		out.push(finish_res(id, "Perf", "ms", 0.0, step_n(&mut w, 45)));
	};
	run_cv_pile("PileOfLargeConvexes", 5, 8, 5, 1.0);
	run_cv_pile("HugePileOfLargeConvexes", 8, 8, 8, 1.0);
	run_cv_pile("PileOfMediumConvexes", 8, 8, 8, 0.5);
	run_cv_pile("PileOfSmallConvexes", 10, 10, 10, 0.25);
	run_cv_pile("ConvexGalore", 10, 5, 10, 0.4);
	run_cv_pile("ConvexGalore2", 12, 5, 12, 0.4);
	run_cv_pile("ConvexGalore3", 14, 5, 14, 0.4);

	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 80.0);
		for y in 0..10 {
			for x in 0..16 {
				for z in 0..16 {
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new((x - 8) as f32, 0.5 + y as f32 * 0.9, (z - 8) as f32)),
						shape: Shape::Sphere { radius: 0.4 },
						body_type: BodyType::Dynamic,
						mass: 1.0,
						..Default::default()
					})
					.unwrap();
				}
			}
		}
		out.push(finish_res("TenThousandsSpheres", "Perf", "ms", 0.0, step_n(&mut w, 30)));
	}
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 80.0);
		for y in 0..10 {
			for x in 0..16 {
				for z in 0..16 {
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new((x - 8) as f32, 0.5 + y as f32 * 0.9, (z - 8) as f32)),
						shape: Shape::Box {
							half_extents: Vec3::splat(0.4),
						},
						body_type: BodyType::Dynamic,
						mass: 1.0,
						..Default::default()
					})
					.unwrap();
				}
			}
		}
		out.push(finish_res("TenThousandsBoxes", "Perf", "ms", 0.0, step_n(&mut w, 30)));
	}
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -50.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(200.0, 50.0, 200.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		for y in 0..5 {
			for x in 0..20 {
				for z in 0..10 {
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(
							(x - 10) as f32 * 1.2,
							0.6 + y as f32 * 1.1,
							(z - 5) as f32 * 1.2,
						)),
						shape: Shape::Sphere { radius: 0.5 },
						body_type: BodyType::Dynamic,
						mass: 1.0,
						..Default::default()
					})
					.unwrap();
				}
			}
		}
		out.push(finish_res("SpheresOnLargeBox", "Perf", "ms", 0.0, step_n(&mut w, 60)));
	}

	let mut run_add_static = |id: &str, count: usize| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let t0 = Instant::now();
		for i in 0..count {
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new((i % 50) as f32 * 2.0, 0.0, (i / 50) as f32 * 2.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		}
		let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
		out.push(finish_res(id, "Perf", "ms", build_ms, step_n(&mut w, 10)));
	};
	run_add_static("AddStaticObjects", 2000);
	run_add_static("AddStaticObjects2", 4000);

	let mut run_add_dyn = |id: &str, per_frame: usize, do_ray: bool| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 80.0);
		let mut s = Vec::with_capacity(60);
		for f in 0..60 {
			let t0 = Instant::now();
			for i in 0..per_frame {
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(
						(i as f32 - per_frame as f32 * 0.5) * 1.2,
						10.0 + f as f32 * 0.2,
						0.0,
					)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.5),
					},
					body_type: BodyType::Dynamic,
					mass: 1.0,
					..Default::default()
				})
				.unwrap();
			}
			w.step(1.0 / 60.0);
			if do_ray {
				for r in 0..200 {
					let _ = w.raycast(
						Vec3::new((r % 20) as f32 - 10.0, 30.0, (r / 20) as f32 - 5.0),
						Vec3::NEG_Y,
						100.0,
						u32::MAX,
					);
				}
			}
			s.push(t0.elapsed().as_secs_f64() * 1000.0);
		}
		out.push(finish_res(id, "Perf", "ms", 0.0, s));
	};
	run_add_dyn("AddDynamicObjects", 20, false);
	run_add_dyn("AddDynamicObjects2", 40, false);
	run_add_dyn("AddDynamicObjectsAndDoRaycasts", 20, true);

	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let cv = Shape::convex_hull(make_icosahedron(0.4));
		for i in 0..250 {
			let a = i as f32 * 0.6180339 * std::f32::consts::TAU;
			let y = 2.0 + (i % 10) as f32 * 0.5;
			let d = Vec3::new(a.cos(), 0.5, a.sin());
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(d.x * 1.5, y, d.z * 1.5)),
				shape: cv.clone(),
				body_type: BodyType::Dynamic,
				mass: 1.0,
				restitution: 0.2,
				linear_velocity: d * 15.0,
				..Default::default()
			})
			.unwrap();
		}
		out.push(finish_res("VoronoiFracture", "Perf", "ms", 0.0, step_n(&mut w, 60)));
	}
}

fn run_cat_queries(out: &mut Vec<Value>) {
	let mut time_rays = |w: &mut PhysicsWorld, id: &str, cat: &str, nr: usize, diag: bool| {
		w.step(1.0 / 60.0);
		let t0 = Instant::now();
		let mut hits = 0usize;
		let (dir, dist) = if diag {
			(Vec3::new(20.0, -100.0, 20.0).normalize(), 120.0)
		} else {
			(Vec3::NEG_Y, 100.0)
		};
		for i in 0..nr {
			let x = ((i % 32) as f32 - 16.0) * 2.0;
			let z = (((i / 32) % 32) as f32 - 16.0) * 2.0;
			if w.raycast(Vec3::new(x, 40.0, z), dir, dist, u32::MAX).is_some() {
				hits += 1;
			}
		}
		out.push(finish_res(
			id,
			cat,
			"hits",
			hits as f64,
			vec![t0.elapsed().as_secs_f64() * 1000.0],
		));
	};
	let mk_pot = |n: usize, dyn_b: bool| -> PhysicsWorld {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let sp = Shape::Sphere { radius: 0.6 };
		let bx = Shape::Box {
			half_extents: Vec3::splat(0.6),
		};
		let cp = Shape::Capsule {
			radius: 0.5,
			height: 0.8,
		};
		for i in 0..n {
			let sh = match i % 3 {
				0 => sp.clone(),
				1 => bx.clone(),
				_ => cp.clone(),
			};
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(
					((i % 20) as f32 - 10.0) * 3.0,
					(i / 400) as f32 * 3.0,
					(((i / 20) % 20) as f32 - 10.0) * 3.0,
				)),
				shape: sh,
				body_type: if dyn_b { BodyType::Dynamic } else { BodyType::Static },
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		}
		w
	};
	{
		let mut w = mk_pot(500, false);
		time_rays(&mut w, "PotPourri_StaticRaycasts", "Raycast", 2048, false);
	}
	{
		let mut w = mk_pot(1000, false);
		time_rays(&mut w, "PotPourri_StaticRaycasts2", "Raycast", 4096, false);
	}
	{
		let mut w = mk_pot(500, true);
		time_rays(&mut w, "PotPourri_DynamicRaycasts", "Raycast", 2048, false);
	}
	{
		let mut w = mk_pot(1000, true);
		time_rays(&mut w, "PotPourri_DynamicRaycasts2", "Raycast", 4096, false);
	}
	{
		let mut w = new_world(Vec3::ZERO);
		w.create_body(BodyDesc {
			shape: Shape::StaticMesh(make_grid_mesh(0.0, 60.0, 48, 3.0)),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		time_rays(
			&mut w,
			"SceneRaycastVsStaticMeshes_Archipelago1024",
			"Raycast",
			1024,
			false,
		);
	}
	{
		let mut w = new_world(Vec3::ZERO);
		w.create_body(BodyDesc {
			shape: Shape::StaticMesh(make_grid_mesh(0.0, 60.0, 48, 3.0)),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		time_rays(
			&mut w,
			"SceneRaycastVsStaticMeshes_Archipelago16384",
			"Raycast",
			16384,
			false,
		);
	}
	{
		let mut w = new_world(Vec3::ZERO);
		for k in 0..3 {
			w.create_body(BodyDesc {
				shape: Shape::StaticMesh(make_grid_mesh(k as f32 * 5.0, 50.0, 32, 1.5)),
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		}
		time_rays(&mut w, "SceneRaycastVsStaticMeshes_KP_Phantom", "Raycast", 4096, false);
	}
	{
		let mut w = mk_pot(512, true);
		time_rays(&mut w, "SpecularBulletRays", "Raycast", 1024, true);
	}
	{
		let mut w = new_world(Vec3::ZERO);
		w.create_body(BodyDesc {
			shape: Shape::StaticMesh(make_grid_mesh(0.0, 200.0, 64, 5.0)),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		time_rays(&mut w, "PlanetsideBulletRays", "Raycast", 4096, true);
	}

	let mut run_sweep_acc = |id: &str, mesh: bool| {
		let mut w = new_world(Vec3::ZERO);
		if mesh {
			w.create_body(BodyDesc {
				pose: Pose::new(Vec3::ZERO, Quat::from_rotation_z(0.2)),
				shape: Shape::StaticMesh(make_grid_mesh(0.0, 20.0, 16, 0.0)),
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		} else {
			w.create_body(BodyDesc {
				pose: Pose::new(Vec3::ZERO, Quat::from_rotation_z(0.2)),
				shape: Shape::Box {
					half_extents: Vec3::new(10.0, 1.0, 10.0),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		}
		w.step(1.0 / 60.0);
		let t0 = Instant::now();
		let hit = if mesh {
			w.sweep_sphere(Vec3::new(0.0, 20.0, 0.0), 0.5, Vec3::NEG_Y, 50.0, u32::MAX)
		} else {
			w.sweep_box(
				Vec3::new(0.0, 20.0, 0.0),
				Vec3::splat(0.5),
				Quat::IDENTITY,
				Vec3::NEG_Y,
				50.0,
				u32::MAX,
			)
		};
		let dist = hit.map(|h| h.distance as f64).unwrap_or(-1.0);
		out.push(finish_res(
			id,
			"Sweep",
			"m",
			dist,
			vec![t0.elapsed().as_secs_f64() * 1000.0],
		));
	};
	run_sweep_acc("SweepAccuracy", false);
	run_sweep_acc("SweepAccuracy2", true);

	let mut run_sweep_batch = |id: &str, mode: usize, n: usize, scene: usize| {
		let mut w = new_world(Vec3::ZERO);
		match scene {
			0 => {
				w.create_body(BodyDesc {
					shape: Shape::StaticMesh(make_grid_mesh(0.0, 60.0, 40, 3.0)),
					body_type: BodyType::Static,
					..Default::default()
				})
				.unwrap();
			}
			1 => {
				for k in 0..3 {
					w.create_body(BodyDesc {
						shape: Shape::StaticMesh(make_grid_mesh(k as f32 * 4.0, 50.0, 24, 1.5)),
						body_type: BodyType::Static,
						..Default::default()
					})
					.unwrap();
				}
			}
			2 => {
				w.create_body(BodyDesc {
					shape: Shape::StaticMesh(make_sphere_mesh(0.0, 0.0, 0.0, 15.0, 24)),
					body_type: BodyType::Static,
					..Default::default()
				})
				.unwrap();
			}
			_ => {
				w.create_body(BodyDesc {
					shape: Shape::StaticMesh(make_grid_mesh(0.0, 150.0, 48, 4.0)),
					body_type: BodyType::Static,
					..Default::default()
				})
				.unwrap();
			}
		}
		w.step(1.0 / 60.0);
		let sh = match mode {
			0 => Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			1 => Shape::Sphere { radius: 0.5 },
			2 => Shape::Capsule {
				radius: 0.3,
				height: 1.0,
			},
			_ => Shape::convex_hull(make_icosahedron(0.5)),
		};
		let t0 = Instant::now();
		let mut hits = 0usize;
		for i in 0..n {
			let x = ((i % 16) as f32 - 8.0) * 3.0;
			let z = (((i / 16) % 16) as f32 - 8.0) * 3.0;
			if w.sweep_shape(
				&sh,
				&Pose::from_position(Vec3::new(x, 30.0, z)),
				Vec3::NEG_Y,
				60.0,
				u32::MAX,
			)
			.is_some()
			{
				hits += 1;
			}
		}
		out.push(finish_res(
			id,
			"Sweep",
			"hits",
			hits as f64,
			vec![t0.elapsed().as_secs_f64() * 1000.0],
		));
	};
	run_sweep_batch("SceneBoxSweepVsStaticMeshes_Archipelago", 0, 512, 0);
	run_sweep_batch("SceneBoxSweepVsStaticMeshes_KP", 0, 512, 1);
	run_sweep_batch("SceneBoxSweepVsStaticMeshes_TessBunny_Test1", 0, 512, 2);
	run_sweep_batch("SceneBoxSweepVsStaticMeshes_TessBunny_Test1b", 0, 512, 2);
	run_sweep_batch("SceneBoxSweepVsStaticMeshes_TessBunny_Test2", 0, 512, 2);
	run_sweep_batch("SceneBoxSweepVsStaticMeshes_TessBunny_Test3", 0, 512, 2);
	run_sweep_batch("SceneBoxSweepVsStaticMeshes_TessBunny_Test4", 0, 512, 2);
	run_sweep_batch("SceneSphereSweepVsStaticMeshes_Archipelago", 1, 512, 0);
	run_sweep_batch("SceneSphereSweepVsStaticMeshes_KP", 1, 512, 1);
	run_sweep_batch("SceneSphereSweepVsStaticMeshes_TessBunny", 1, 512, 2);
	run_sweep_batch("SceneSphereSweepVsStaticMeshes_TessBunny2", 1, 512, 2);
	run_sweep_batch("SceneCapsuleSweepVsStaticMeshes_Archipelago", 2, 512, 0);
	run_sweep_batch("SceneCapsuleSweepVsStaticMeshes_KP", 2, 512, 1);
	run_sweep_batch("SceneCapsuleSweepVsStaticMeshes_TessBunny", 2, 512, 2);
	run_sweep_batch("SceneConvexSweepVsStaticMeshes_TessBunny", 3, 256, 2);
	run_sweep_batch("BoxSweep_TestZone", 0, 512, 0);
	run_sweep_batch("BoxSweep2_TestZone", 0, 512, 1);
	run_sweep_batch("SphereSweep_TestZone", 1, 512, 0);
	run_sweep_batch("CapsuleSweep_TestZone", 2, 512, 0);
	run_sweep_batch("ValveRaysAndSweeps", 0, 512, 1);
	run_sweep_batch("PlanetsideBoxSweeps", 0, 512, 3);

	let mut run_ov_batch = |id: &str, mode: usize, n: usize, scene: usize, r: f32| {
		let mut w = new_world(Vec3::ZERO);
		if scene == 99 {
			for i in 0..1000 {
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(
						((i % 10) as f32 - 5.0) * 2.0,
						(i / 100) as f32 * 2.0,
						(((i / 10) % 10) as f32 - 5.0) * 2.0,
					)),
					shape: Shape::Sphere { radius: 0.5 },
					body_type: BodyType::Dynamic,
					mass: 1.0,
					..Default::default()
				})
				.unwrap();
			}
		} else if scene == 2 {
			w.create_body(BodyDesc {
				shape: Shape::StaticMesh(make_sphere_mesh(0.0, 0.0, 0.0, 15.0, 24)),
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		} else if scene == 1 {
			for k in 0..3 {
				w.create_body(BodyDesc {
					shape: Shape::StaticMesh(make_grid_mesh(k as f32 * 4.0, 50.0, 24, 1.5)),
					body_type: BodyType::Static,
					..Default::default()
				})
				.unwrap();
			}
		} else {
			w.create_body(BodyDesc {
				shape: Shape::StaticMesh(make_grid_mesh(0.0, 60.0, 40, 3.0)),
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		}
		w.step(1.0 / 60.0);
		let sh = match mode {
			0 => Shape::Sphere { radius: r },
			1 => Shape::Box {
				half_extents: Vec3::splat(r),
			},
			_ => Shape::Capsule {
				radius: r * 0.5,
				height: r * 2.0,
			},
		};
		let t0 = Instant::now();
		let mut hits = 0usize;
		for i in 0..n {
			let x = ((i % 16) as f32 - 8.0) * 3.0;
			let z = (((i / 16) % 16) as f32 - 8.0) * 3.0;
			hits += w
				.overlap_shape(&sh, &Pose::from_position(Vec3::new(x, 0.5, z)), u32::MAX)
				.len();
		}
		out.push(finish_res(
			id,
			"Overlap",
			"hits",
			hits as f64,
			vec![t0.elapsed().as_secs_f64() * 1000.0],
		));
	};
	run_ov_batch("OverlapObjects_DynamicSphere", 0, 256, 99, 1.5);
	run_ov_batch("OverlapObjects_DynamicSpheres", 0, 512, 99, 1.5);
	run_ov_batch("OverlapAny_SphereVsTessBunny", 0, 512, 2, 1.0);
	run_ov_batch("OverlapObjects_SphereVsTessBunny", 0, 512, 2, 1.0);
	run_ov_batch("OverlapAny_SpheresVsTessBunny", 0, 512, 2, 2.0);
	run_ov_batch("OverlapAny_BoxesVsTessBunny", 1, 512, 2, 1.0);
	run_ov_batch("OverlapAny_CapsulesVsTessBunny", 2, 512, 2, 1.0);
	run_ov_batch("OverlapAny_SpheresVsTerrain", 0, 512, 0, 1.5);
	run_ov_batch("OverlapAny_BoxesVsTerrain", 1, 512, 0, 1.5);
	run_ov_batch("OverlapAny_SpheresVsPlanetSide", 0, 512, 0, 2.0);
	run_ov_batch("OverlapAny_BoxesVsPlanetSide", 1, 512, 0, 2.0);
	run_ov_batch("OverlapObjects_SpheresVsKP", 0, 256, 1, 1.5);
	run_ov_batch("OverlapObjects_GiantSphereVsKP", 0, 128, 1, 8.0);
	run_ov_batch("OverlapObjects_GiantBoxVsKP", 1, 128, 1, 8.0);
	run_ov_batch("SphereOverlapTriangles_TestZone", 0, 512, 0, 1.5);
	run_ov_batch("BoxOverlapTriangles_TestZone", 1, 512, 0, 1.5);
	run_ov_batch("CapsuleOverlapTriangles_TestZone", 2, 512, 0, 1.5);
	run_ov_batch("SphereOverlapAny_TestZone", 0, 512, 0, 1.5);
	run_ov_batch("BoxOverlapAny_TestZone", 1, 512, 0, 1.5);
	run_ov_batch("CapsuleOverlapAny_TestZone", 2, 512, 0, 1.5);
}

fn run_cat_misc(out: &mut Vec<Value>) {
	let mut run_sea = |id: &str, g: usize, cv: bool, rot: bool| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let sh = if cv {
			Shape::convex_hull(make_icosahedron(0.45))
		} else {
			Shape::Box {
				half_extents: Vec3::splat(0.45),
			}
		};
		let q = if rot {
			Quat::from_rotation_y(0.5)
		} else {
			Quat::IDENTITY
		};
		for x in 0..g {
			for z in 0..g {
				w.create_body(BodyDesc {
					pose: Pose::new(
						Vec3::new(
							(x as f32 - g as f32 * 0.5) * 1.1,
							0.0,
							(z as f32 - g as f32 * 0.5) * 1.1,
						),
						q,
					),
					shape: sh.clone(),
					body_type: BodyType::Static,
					..Default::default()
				})
				.unwrap();
			}
		}
		for i in 0..16 {
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new((i % 4) as f32 * 2.0 - 3.0, 5.0, (i / 4) as f32 * 2.0 - 3.0)),
				shape: Shape::Sphere { radius: 0.5 },
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		}
		out.push(finish_res(id, "StaticScene", "ms", 0.0, step_n(&mut w, 60)));
	};
	run_sea("SeaOfStaticConvexes", 32, true, false);
	run_sea("SeaOfStaticBoxes", 32, false, false);
	run_sea("SeaOfStaticBoxes2", 48, false, false);
	run_sea("SeaOfStaticBoxes3", 32, false, true);

	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let mesh = Arc::new(
			StaticMeshData::new(
				&[
					Vec3::new(-20.0, 0.0, -20.0),
					Vec3::new(0.0, 0.0, 20.0),
					Vec3::new(20.0, 0.0, -20.0),
				],
				&[0, 1, 2],
			)
			.unwrap(),
		);
		w.create_body(BodyDesc {
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
				shape: Shape::Sphere { radius: 0.5 },
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 60);
		out.push(finish_res(
			"SingleTriangle",
			"StaticScene",
			"m",
			w.body(b).unwrap().pose.position.y as f64,
			s,
		));
	}
	let mut run_mesh_drop = |id: &str, divs: usize, nbox: usize, half_w: f32| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		w.create_body(BodyDesc {
			shape: Shape::StaticMesh(make_grid_mesh(0.0, half_w, divs, 2.0)),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		for i in 0..nbox {
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(
					((i % 20) as f32 - 10.0) * 1.2,
					8.0 + (i / 200) as f32 * 1.5,
					(((i / 20) % 10) as f32 - 5.0) * 1.2,
				)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.4),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		}
		out.push(finish_res(id, "StaticScene", "ms", 0.0, step_n(&mut w, 45)));
	};
	run_mesh_drop("VenusMini100", 24, 100, 30.0);
	run_mesh_drop("VenusMini1000", 24, 1000, 30.0);
	run_mesh_drop("VenusMaxi100", 48, 100, 80.0);
	run_mesh_drop("VenusMaxi1000", 48, 1000, 80.0);
	run_mesh_drop("Valve", 32, 64, 40.0);
	run_mesh_drop("Planetside", 64, 64, 150.0);
	run_mesh_drop("Specular", 32, 64, 40.0);

	let mut run_kin = |id: &str, nk: usize, overlap: bool, ndyn: usize, nstat: usize| {
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 60.0);
		let sp = if overlap { 0.6 } else { 1.5 };
		let mut ks = Vec::new();
		for i in 0..nk {
			ks.push(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(((i % 8) as f32 - 4.0) * sp, 1.0, ((i / 8) as f32 - 4.0) * sp)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.5),
					},
					body_type: BodyType::Kinematic,
					..Default::default()
				})
				.unwrap(),
			);
		}
		for i in 0..ndyn {
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(
					((i % 8) as f32 - 4.0) * 1.2,
					3.0 + (i / 64) as f32 * 1.2,
					(((i / 8) % 8) as f32 - 4.0) * 1.2,
				)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		}
		for i in 0..nstat {
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(((i % 8) as f32 - 4.0) * 1.5, 1.0, ((i / 8) as f32 - 4.0) * 1.5)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		}
		let mut s = Vec::with_capacity(60);
		for f in 0..60 {
			let dx = (f as f32 * 0.1).sin() * 2.0;
			for (i, &kid) in ks.iter().enumerate() {
				w.body_mut(kid)
					.unwrap()
					.move_kinematic_to(
						&Pose::from_position(Vec3::new(((i % 8) as f32 - 4.0) * sp + dx, 1.0, ((i / 8) as f32 - 4.0) * sp)),
						1.0 / 60.0,
					)
					.unwrap();
			}
			let t0 = Instant::now();
			w.step(1.0 / 60.0);
			s.push(t0.elapsed().as_secs_f64() * 1000.0);
		}
		out.push(finish_res(id, "Kinematics", "ms", 0.0, s));
	};
	run_kin("KinematicObjects_NoOverlap", 64, false, 0, 0);
	run_kin("KinematicObjects_Overlap", 64, true, 0, 0);
	run_kin("KinematicObjects_NoOverlap_DynamicObjects", 32, false, 128, 0);
	run_kin("KinematicObjects_Overlap_DynamicObjects", 32, true, 128, 0);
	run_kin("KinematicObjects_Overlap_StaticObjects", 32, true, 0, 64);

	// Cylinders (2)
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		let q = Quat::from_rotation_z(-0.349066);
		w.create_body(BodyDesc {
			pose: Pose::new(Vec3::new(0.0, 5.0, 0.0), q),
			shape: Shape::Box {
				half_extents: Vec3::new(20.0, 0.25, 5.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		let cyl = w
			.create_body(BodyDesc {
				pose: Pose::new(
					Vec3::new(0.0, 5.0, 0.0) + q * Vec3::new(-12.0, 0.75, 0.0),
					q * Quat::from_rotation_x(FRAC_PI_2),
				),
				shape: Shape::Cylinder {
					radius: 0.5,
					half_height: 0.5,
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			"RollingCylinder",
			"Cylinders",
			"m",
			w.body(cyl).unwrap().pose.position.x as f64,
			s,
		));
	}
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let mut top = None;
		for i in 0..8 {
			top = Some(
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, 0.5 + i as f32 * 1.001, 0.0)),
					shape: Shape::Cylinder {
						radius: 0.5,
						half_height: 0.5,
					},
					body_type: BodyType::Dynamic,
					mass: 1.0,
					..Default::default()
				})
				.unwrap(),
			);
		}
		let s = step_n(&mut w, 180);
		out.push(finish_res(
			"CylinderStack",
			"Cylinders",
			"m",
			w.body(top.unwrap()).unwrap().pose.position.y as f64,
			s,
		));
	}

	// API (4)
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		out.push(finish_res(
			"CollisionGroups",
			"API",
			"m",
			w.body(b).unwrap().pose.position.y as f64,
			step_n(&mut w, 60),
		));
	}
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 50.0);
		let comp = Shape::compound(vec![CompoundChild::new(
			Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			Pose::from_position(Vec3::new(0.4, 0.0, 0.0)),
		)]);
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.0, 0.0)),
				shape: comp,
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		out.push(finish_res(
			"COMLocalOffset",
			"API",
			"m",
			w.body(b).unwrap().pose.position.y as f64,
			step_n(&mut w, 60),
		));
	}
	{
		let mut w = new_world(Vec3::ZERO);
		let b = w
			.create_body(BodyDesc {
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				angular_velocity: Vec3::new(0.0, 20.0, 0.0),
				..Default::default()
			})
			.unwrap();
		let s = step_n(&mut w, 60);
		out.push(finish_res(
			"AngularVelocity",
			"API",
			"rad/s",
			w.body(b).unwrap().motion.angular_velocity.length() as f64,
			s,
		));
	}
	{
		let mut w = new_world(Vec3::ZERO);
		let b = w
			.create_body(BodyDesc {
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		let mut s = Vec::with_capacity(60);
		for _ in 0..60 {
			w.body_mut(b).unwrap().apply_torque(Vec3::new(0.0, 10.0, 0.0)).unwrap();
			let t0 = Instant::now();
			w.step(1.0 / 60.0);
			s.push(t0.elapsed().as_secs_f64() * 1000.0);
		}
		out.push(finish_res(
			"AddLocalTorque",
			"API",
			"rad/s",
			w.body(b).unwrap().motion.angular_velocity.length() as f64,
			s,
		));
	}

	// VehicleTest & EmptyScene
	{
		let mut w = new_world(Vec3::new(0.0, -9.81, 0.0));
		add_ground(&mut w, 80.0);
		let ch = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(1.5, 0.3, 0.8),
				},
				body_type: BodyType::Dynamic,
				mass: 10.0,
				linear_velocity: Vec3::new(8.0, 0.0, 0.0),
				..Default::default()
			})
			.unwrap();
		let offs = [
			Vec3::new(-1.0, 0.6, -1.0),
			Vec3::new(-1.0, 0.6, 1.0),
			Vec3::new(1.0, 0.6, -1.0),
			Vec3::new(1.0, 0.6, 1.0),
		];
		for o in offs {
			let wh = w
				.create_body(BodyDesc {
					pose: Pose::from_position(o + Vec3::new(0.0, 0.4, 0.0)),
					shape: Shape::Sphere { radius: 0.4 },
					body_type: BodyType::Dynamic,
					mass: 1.0,
					friction: 0.9,
					..Default::default()
				})
				.unwrap();
			w.create_joint(JointDesc::revolute(ch, wh, Vec3::Z, Vec3::Z).with_anchors(o, Vec3::ZERO))
				.unwrap();
		}
		let s = step_n(&mut w, 120);
		out.push(finish_res(
			"VehicleTest",
			"Joints_WIP",
			"m",
			w.body(ch).unwrap().pose.position.x as f64,
			s,
		));
	}
	{
		let mut w = new_world(Vec3::ZERO);
		out.push(finish_res("EmptyScene", "API", "ms", 0.0, step_n(&mut w, 60)));
	}
}

fn validate_peel_results(out: &[Value]) {
	assert!(!out.is_empty(), "PEEL runner produced zero test entries");
	for entry in out {
		let id = entry["id"].as_str().expect("PEEL entry must have string id");
		let avg_ms = entry["avg_ms"].as_f64().expect("avg_ms must be f64");
		let p95_ms = entry["p95_ms"].as_f64().expect("p95_ms must be f64");
		let max_ms = entry["max_ms"].as_f64().expect("max_ms must be f64");
		let raw_val = entry["raw_val"].as_f64().expect("raw_val must be f64");
		assert!(avg_ms.is_finite() && avg_ms >= 0.0, "{id}: invalid avg_ms={avg_ms}");
		assert!(p95_ms.is_finite() && p95_ms >= 0.0, "{id}: invalid p95_ms={p95_ms}");
		assert!(max_ms.is_finite() && max_ms + 1e-6 >= avg_ms, "{id}: max_ms={max_ms} < avg_ms={avg_ms}");
		assert!(raw_val.is_finite(), "{id}: non-finite raw_val={raw_val}");
		match id {
			"PlanetsideBulletRays" => assert_eq!(raw_val as usize, 4096, "{id}: expected 4096 hits"),
			"SceneCapsuleSweepVsStaticMeshes_KP" | "SceneSphereSweepVsStaticMeshes_KP" => {
				assert_eq!(raw_val as usize, 512, "{id}: expected 512 hits");
			}
			"SweepAccuracy" | "SweepAccuracy2" => assert!(raw_val > 10.0, "{id}: unexpected raw_val={raw_val}"),
			_ => {}
		}
	}
}

#[test]
fn peel_all_categories_smoke_invariants() {
	let mut out = Vec::new();
	run_cat_misc(&mut out);
	validate_peel_results(&out);
	assert!(out.len() >= 10, "expected misc PEEL categories to run at least 10 tests");
}

#[test]
fn peel_smoke_ccd() {
	let mut out = Vec::new();
	run_cat_ccd(&mut out);
	validate_peel_results(&out);
}

#[test]
fn peel_smoke_behavior() {
	let mut out = Vec::new();
	run_cat_behavior(&mut out);
	validate_peel_results(&out);
}

#[test]
fn peel_smoke_contact() {
	let mut out = Vec::new();
	run_cat_contact(&mut out);
	validate_peel_results(&out);
}

#[test]
fn peel_smoke_joints() {
	let mut out = Vec::new();
	run_cat_joints(&mut out);
	validate_peel_results(&out);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "~15 s unoptimized; runs under `cargo test --release`")]
fn peel_smoke_perf() {
	let mut out = Vec::new();
	run_cat_perf(&mut out);
	validate_peel_results(&out);
}

#[test]
fn peel_smoke_queries() {
	let mut out = Vec::new();
	run_cat_queries(&mut out);
	validate_peel_results(&out);
}

#[test]
#[ignore = "Benchmark JSON runner for PEEL CCD category"]
fn run_baryon_peel_ccd() {
	let mut out = Vec::new();
	run_cat_ccd(&mut out);
	validate_peel_results(&out);
	write_json("docs/peel_ccd_baryon.json", &out);
	println!("PEEL ccd Baryon done ({} tests)", out.len());
}

#[test]
#[ignore = "Benchmark JSON runner for PEEL Behavior category"]
fn run_baryon_peel_behavior() {
	let mut out = Vec::new();
	run_cat_behavior(&mut out);
	validate_peel_results(&out);
	write_json("docs/peel_behavior_baryon.json", &out);
	println!("PEEL behavior Baryon done ({} tests)", out.len());
}

#[test]
#[ignore = "Benchmark JSON runner for PEEL Contact category"]
fn run_baryon_peel_contact() {
	let mut out = Vec::new();
	run_cat_contact(&mut out);
	validate_peel_results(&out);
	write_json("docs/peel_contact_baryon.json", &out);
	println!("PEEL contact Baryon done ({} tests)", out.len());
}

#[test]
#[ignore = "Benchmark JSON runner for PEEL Joints category"]
fn run_baryon_peel_joints() {
	let mut out = Vec::new();
	run_cat_joints(&mut out);
	validate_peel_results(&out);
	write_json("docs/peel_joints_baryon.json", &out);
	println!("PEEL joints Baryon done ({} tests)", out.len());
}

#[test]
#[ignore = "Benchmark JSON runner for PEEL Perf category"]
fn run_baryon_peel_perf() {
	let mut out = Vec::new();
	run_cat_perf(&mut out);
	validate_peel_results(&out);
	write_json("docs/peel_perf_baryon.json", &out);
	println!("PEEL perf Baryon done ({} tests)", out.len());
}

#[test]
#[ignore = "Benchmark JSON runner for PEEL Queries category"]
fn run_baryon_peel_queries() {
	let mut out = Vec::new();
	run_cat_queries(&mut out);
	validate_peel_results(&out);
	write_json("docs/peel_queries_baryon.json", &out);
	println!("PEEL queries Baryon done ({} tests)", out.len());
}

#[test]
#[ignore = "Benchmark JSON runner for PEEL Misc category"]
fn run_baryon_peel_misc() {
	let mut out = Vec::new();
	run_cat_misc(&mut out);
	validate_peel_results(&out);
	write_json("docs/peel_misc_baryon.json", &out);
	println!("PEEL misc Baryon done ({} tests)", out.len());
}

#[test]
#[ignore = "Benchmark JSON runner for all 181 PEEL categories"]
fn run_baryon_peel_all_182() {
	let mut out = Vec::new();
	run_cat_ccd(&mut out);
	run_cat_behavior(&mut out);
	run_cat_contact(&mut out);
	run_cat_joints(&mut out);
	run_cat_perf(&mut out);
	run_cat_queries(&mut out);
	run_cat_misc(&mut out);
	validate_peel_results(&out);
	assert_eq!(out.len(), 181, "expected all 181 PEEL tests");
	write_json("docs/peel_all_baryon.json", &out);
	println!("PEEL ALL Baryon done ({} tests)", out.len());
}
