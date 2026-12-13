// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Phase-breakdown and scaling-matrix performance runner backed by `StepProfile`.

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use baryon::collision::StaticMeshData;
use baryon::math::{Pose, Quat, Vec3};
use baryon::{BodyDesc, BodyHandle, BodyType, PhysicsWorld, Shape, SimulationSettings, StepProfile};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

const FIXED_DT: f32 = 1.0 / 60.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SceneKind {
	FreefallCloud,
	AabbOverlapMiss,
	MeshSlide,
	SingleIslandPile,
	MultiIslandGrid,
	CcdBullets,
	SleepingPilePoke,
}

impl SceneKind {
	const ALL: [Self; 7] = [
		Self::FreefallCloud,
		Self::AabbOverlapMiss,
		Self::MeshSlide,
		Self::SingleIslandPile,
		Self::MultiIslandGrid,
		Self::CcdBullets,
		Self::SleepingPilePoke,
	];

	const fn name(self) -> &'static str {
		match self {
			Self::FreefallCloud => "freefall_cloud",
			Self::AabbOverlapMiss => "aabb_overlap_miss",
			Self::MeshSlide => "mesh_slide",
			Self::SingleIslandPile => "single_island_pile",
			Self::MultiIslandGrid => "multi_island_grid",
			Self::CcdBullets => "ccd_bullets",
			Self::SleepingPilePoke => "sleeping_pile_poke",
		}
	}

	const fn focus(self) -> &'static str {
		match self {
			Self::FreefallCloud => "Integrator + Broadphase",
			Self::AabbOverlapMiss => "Broadphase pairs + Narrowphase reject",
			Self::MeshSlide => "Mesh BVH + Narrowphase",
			Self::SingleIslandPile => "Solver + Coloring (1 island)",
			Self::MultiIslandGrid => "Island Builder + Parallel dispatch",
			Self::CcdBullets => "CCD / TOI sweep",
			Self::SleepingPilePoke => "Sleeping + Wake-up propagation",
		}
	}

	fn parse(s: &str) -> Option<Self> {
		Self::ALL.into_iter().find(|k| k.name() == s)
	}
}

struct Config {
	scenes: Vec<SceneKind>,
	sizes: Vec<usize>,
	threads: Vec<usize>,
	warmup: usize,
	steps: usize,
	seconds: Option<f64>,
	save: Option<PathBuf>,
	compare: Option<PathBuf>,
	diagnose: bool,
}

impl Default for Config {
	fn default() -> Self {
		Self {
			scenes: SceneKind::ALL.to_vec(),
			sizes: vec![250, 1000],
			threads: vec![1, 4],
			warmup: 30,
			steps: 120,
			seconds: None,
			save: None,
			compare: None,
			diagnose: false,
		}
	}
}

struct Rng(u64);

impl Rng {
	const fn new(seed: u64) -> Self {
		Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
	}

	fn next_u64(&mut self) -> u64 {
		let mut x = self.0;
		x ^= x << 13;
		x ^= x >> 7;
		x ^= x << 17;
		self.0 = x;
		x
	}

	fn next_f32(&mut self) -> f32 {
		((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
	}

	fn range(&mut self, lo: f32, hi: f32) -> f32 {
		lo + (hi - lo) * self.next_f32()
	}
}

struct SceneInstance {
	kind: SceneKind,
	world: PhysicsWorld,
	dynamic_handles: Vec<BodyHandle>,
	poke_launch: Option<(BodyHandle, Vec3, Vec3)>,
	bullet_starts: Vec<(BodyHandle, Vec3, Vec3)>,
}

impl SceneInstance {
	fn on_measure_start(&mut self) {
		if self.kind == SceneKind::SleepingPilePoke
			&& let Some((poke, pos, vel)) = self.poke_launch
			&& let Ok(mut b) = self.world.body_mut(poke)
		{
			let _ = b.set_pose(Pose::from_position(pos));
			let _ = b.set_linear_velocity(vel);
			b.wake();
		}
	}

	fn pre_step(&mut self, step_idx: usize) {
		if self.kind == SceneKind::CcdBullets && step_idx > 0 && step_idx.is_multiple_of(40) {
			for &(handle, pos, vel) in &self.bullet_starts {
				if let Ok(mut b) = self.world.body_mut(handle) {
					let _ = b.set_pose(Pose::from_position(pos));
					let _ = b.set_linear_velocity(vel);
					let _ = b.set_angular_velocity(Vec3::ZERO);
					b.wake();
				}
			}
		}
	}

	fn count_awake(&self) -> usize {
		self.dynamic_handles
			.iter()
			.filter(|&&h| self.world.body(h).is_ok_and(|v| !v.is_sleeping()))
			.count()
	}
}

#[derive(Default)]
struct RunMetrics {
	total_samples: Vec<f64>,
	integrator_sum: f64,
	ccd_sum: f64,
	broadphase_sum: f64,
	narrowphase_sum: f64,
	island_sum: f64,
	solver_sum: f64,
	awake_sum: f64,
	pairs_sum: f64,
	manifolds_sum: f64,
	contacts_sum: f64,
	islands_sum: f64,
}

impl RunMetrics {
	fn record(&mut self, p: &StepProfile, awake: usize) {
		self.total_samples.push(p.total_ms);
		self.integrator_sum += p.integrator_ms;
		self.ccd_sum += p.ccd_ms;
		self.broadphase_sum += p.broadphase_ms;
		self.narrowphase_sum += p.narrowphase_ms;
		self.island_sum += p.island_ms;
		self.solver_sum += p.solver_ms;
		self.awake_sum += awake as f64;
		self.pairs_sum += p.broadphase_pair_count as f64;
		self.manifolds_sum += p.manifold_count as f64;
		self.contacts_sum += p.contact_count as f64;
		self.islands_sum += p.island_count as f64;
	}

	fn summarize(&self, scene: SceneKind, size: usize, threads: usize, warmup: usize) -> RowSummary {
		let count = self.total_samples.len().max(1) as f64;
		let mut sorted = self.total_samples.clone();
		sorted.sort_by(f64::total_cmp);

		let mean_ms = sorted.iter().sum::<f64>() / count;
		let p50_ms = percentile(&sorted, 0.50);
		let p95_ms = percentile(&sorted, 0.95);
		let max_ms = *sorted.last().unwrap_or(&0.0);

		RowSummary {
			scene: scene.name().to_owned(),
			size,
			threads,
			warmup,
			steps: self.total_samples.len(),
			mean_ms,
			p50_ms,
			p95_ms,
			max_ms,
			integrator_ms: self.integrator_sum / count,
			ccd_ms: self.ccd_sum / count,
			broadphase_ms: self.broadphase_sum / count,
			narrowphase_ms: self.narrowphase_sum / count,
			island_ms: self.island_sum / count,
			solver_ms: self.solver_sum / count,
			awake_mean: self.awake_sum / count,
			pairs_mean: self.pairs_sum / count,
			manifolds_mean: self.manifolds_sum / count,
			contacts_mean: self.contacts_sum / count,
			islands_mean: self.islands_sum / count,
		}
	}
}

struct RowSummary {
	scene: String,
	size: usize,
	threads: usize,
	warmup: usize,
	steps: usize,
	mean_ms: f64,
	p50_ms: f64,
	p95_ms: f64,
	max_ms: f64,
	integrator_ms: f64,
	ccd_ms: f64,
	broadphase_ms: f64,
	narrowphase_ms: f64,
	island_ms: f64,
	solver_ms: f64,
	awake_mean: f64,
	pairs_mean: f64,
	manifolds_mean: f64,
	contacts_mean: f64,
	islands_mean: f64,
}

impl RowSummary {
	fn key(&self) -> (String, usize, usize) {
		(self.scene.clone(), self.size, self.threads)
	}

	fn to_json(&self) -> Value {
		json!({
			"scene": self.scene,
			"size": self.size,
			"threads": self.threads,
			"warmup": self.warmup,
			"steps": self.steps,
			"total_ms": {
				"mean": self.mean_ms,
				"p50": self.p50_ms,
				"p95": self.p95_ms,
				"max": self.max_ms,
			},
			"phases_ms": {
				"integrator": self.integrator_ms,
				"ccd": self.ccd_ms,
				"broadphase": self.broadphase_ms,
				"narrowphase": self.narrowphase_ms,
				"island": self.island_ms,
				"solver": self.solver_ms,
			},
			"counters": {
				"awake": self.awake_mean,
				"pairs": self.pairs_mean,
				"manifolds": self.manifolds_mean,
				"contacts": self.contacts_mean,
				"islands": self.islands_mean,
			}
		})
	}

	fn from_json(v: &Value) -> Option<Self> {
		let scene = v.get("scene")?.as_str()?.to_owned();
		let size = usize::try_from(v.get("size")?.as_u64()?).ok()?;
		let threads = usize::try_from(v.get("threads")?.as_u64()?).ok()?;
		let warmup = usize::try_from(v.get("warmup").and_then(Value::as_u64).unwrap_or(0)).ok()?;
		let steps = usize::try_from(v.get("steps").and_then(Value::as_u64).unwrap_or(0)).ok()?;
		let total = v.get("total_ms")?;
		let phases = v.get("phases_ms")?;
		let counters = v.get("counters")?;

		Some(Self {
			scene,
			size,
			threads,
			warmup,
			steps,
			mean_ms: total.get("mean")?.as_f64()?,
			p50_ms: total.get("p50")?.as_f64()?,
			p95_ms: total.get("p95")?.as_f64()?,
			max_ms: total.get("max")?.as_f64()?,
			integrator_ms: phases.get("integrator")?.as_f64()?,
			ccd_ms: phases.get("ccd")?.as_f64()?,
			broadphase_ms: phases.get("broadphase")?.as_f64()?,
			narrowphase_ms: phases.get("narrowphase")?.as_f64()?,
			island_ms: phases.get("island")?.as_f64()?,
			solver_ms: phases.get("solver")?.as_f64()?,
			awake_mean: counters.get("awake")?.as_f64()?,
			pairs_mean: counters.get("pairs")?.as_f64()?,
			manifolds_mean: counters.get("manifolds")?.as_f64()?,
			contacts_mean: counters.get("contacts")?.as_f64()?,
			islands_mean: counters.get("islands")?.as_f64()?,
		})
	}
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
	if sorted.is_empty() {
		return 0.0;
	}
	let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
	sorted[idx.min(sorted.len() - 1)]
}

fn base_world(threads: usize, sleeping: bool, gravity: Vec3) -> PhysicsWorld {
	let mut settings = SimulationSettings {
		fixed_time_step: FIXED_DT,
		velocity_iterations: 8,
		position_iterations: 3,
		thread_count: threads,
		..Default::default()
	};
	settings.set_sleeping(sleeping);

	let mut world = PhysicsWorld::new();
	world.set_settings(settings);
	world.set_acceleration_field(gravity);
	world
}

fn spawn_static_box(world: &mut PhysicsWorld, pos: Vec3, half_extents: Vec3, friction: f32) {
	let _ = world
		.create_body(BodyDesc {
			pose: Pose::from_position(pos),
			shape: Shape::Box { half_extents },
			body_type: BodyType::Static,
			friction,
			use_ccd: false,
			..Default::default()
		})
		.expect("static box");
}

fn build_freefall_cloud(size: usize, threads: usize) -> SceneInstance {
	let mut world = base_world(threads, false, Vec3::new(0.0, -9.81, 0.0));
	let mut dynamic_handles = Vec::with_capacity(size);
	let side = (size as f32).cbrt().ceil() as usize;
	let mut rng = Rng::new(101);

	for i in 0..size {
		let ix = i % side;
		let iy = (i / side) % side;
		let iz = i / (side * side);
		let pos = Vec3::new((ix as f32) * 8.0, (iy as f32) * 8.0, (iz as f32) * 8.0);
		let h = world
			.create_body(BodyDesc {
				pose: Pose::from_position(pos),
				shape: if i.is_multiple_of(2) {
					Shape::Sphere { radius: 0.45 }
				} else {
					Shape::Box {
						half_extents: Vec3::splat(0.45),
					}
				},
				linear_velocity: Vec3::new(rng.range(-1.0, 1.0), 0.0, rng.range(-1.0, 1.0)),
				angular_velocity: Vec3::new(0.4, 0.7, -0.3),
				use_ccd: false,
				..Default::default()
			})
			.expect("freefall body");
		dynamic_handles.push(h);
	}

	SceneInstance {
		kind: SceneKind::FreefallCloud,
		world,
		dynamic_handles,
		poke_launch: None,
		bullet_starts: Vec::new(),
	}
}

fn build_aabb_overlap_miss(size: usize, threads: usize) -> SceneInstance {
	// Pairs of diagonal slim rods whose AABBs overlap heavily without actual geometry contact.
	let mut world = base_world(threads, false, Vec3::ZERO);
	let mut dynamic_handles = Vec::with_capacity(size);
	let pairs = size.div_ceil(2);
	let grid = (pairs as f32).sqrt().ceil() as usize;
	let rot_a = Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
	let rot_b = Quat::from_rotation_z(std::f32::consts::FRAC_PI_4) * Quat::from_rotation_y(0.15);
	let rod = Shape::Box {
		half_extents: Vec3::new(2.2, 0.08, 0.08),
	};

	for p in 0..pairs {
		let gx = (p % grid) as f32 * 5.0;
		let gz = (p / grid) as f32 * 5.0;
		let base = Vec3::new(gx, 0.0, gz);

		let h1 = world
			.create_body(BodyDesc {
				pose: Pose::new(base, rot_a),
				shape: rod.clone(),
				linear_damping: 0.0,
				angular_damping: 0.0,
				use_ccd: false,
				..Default::default()
			})
			.expect("aabb miss rod A");
		dynamic_handles.push(h1);

		if dynamic_handles.len() < size {
			// Offset perpendicular to the 45-degree rod axis so shapes stay separated (~0.71m)
			// while their world AABBs overlap by ~70%.
			let offset = Vec3::new(-0.55, 0.55, 0.0);
			let h2 = world
				.create_body(BodyDesc {
					pose: Pose::new(base + offset, rot_b),
					shape: rod.clone(),
					linear_damping: 0.0,
					angular_damping: 0.0,
					use_ccd: false,
					..Default::default()
				})
				.expect("aabb miss rod B");
			dynamic_handles.push(h2);
		}
	}

	SceneInstance {
		kind: SceneKind::AabbOverlapMiss,
		world,
		dynamic_handles,
		poke_launch: None,
		bullet_starts: Vec::new(),
	}
}

fn build_terrain_mesh(grid: usize, spacing: f32) -> Arc<StaticMeshData> {
	let mut verts = Vec::with_capacity(grid * grid);
	let half = ((grid - 1) as f32) * spacing * 0.5;
	for z in 0..grid {
		for x in 0..grid {
			let wx = (x as f32) * spacing - half;
			let wz = (z as f32) * spacing - half;
			let wy = 0.28 * (wx * 0.18).sin() * (wz * 0.18).cos() - wx * 0.04;
			verts.push(Vec3::new(wx, wy, wz));
		}
	}

	let mut indices = Vec::with_capacity((grid - 1) * (grid - 1) * 6);
	let g = grid as u32;
	for z in 0..(g - 1) {
		for x in 0..(g - 1) {
			let i0 = z * g + x;
			let i1 = i0 + 1;
			let i2 = i0 + g;
			let i3 = i2 + 1;
			indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
		}
	}

	Arc::new(StaticMeshData::new(&verts, &indices).expect("terrain mesh"))
}

fn build_mesh_slide(size: usize, threads: usize) -> SceneInstance {
	let mut world = base_world(threads, false, Vec3::new(0.0, -9.81, 0.0));
	let mesh = build_terrain_mesh(34, 2.5);
	world
		.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Static,
			friction: 0.04,
			use_ccd: false,
			..Default::default()
		})
		.expect("terrain mesh body");

	let mut dynamic_handles = Vec::with_capacity(size);
	let side = (size as f32).sqrt().ceil() as usize;
	let mut rng = Rng::new(303);

	for i in 0..size {
		let ix = i % side;
		let iz = i / side;
		let spacing = 1.6;
		let offset = (side as f32) * spacing * 0.5;
		let x = (ix as f32) * spacing - offset;
		let z = (iz as f32) * spacing - offset;
		let y = 1.2 + (i % 3) as f32 * 0.15;
		let h = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(x, y, z)),
				shape: if i.is_multiple_of(3) {
					Shape::Sphere { radius: 0.4 }
				} else {
					Shape::Box {
						half_extents: Vec3::new(0.38, 0.35, 0.38),
					}
				},
				friction: 0.03,
				linear_damping: 0.0,
				linear_velocity: Vec3::new(rng.range(4.0, 6.0), 0.0, rng.range(-1.5, 1.5)),
				use_ccd: false,
				..Default::default()
			})
			.expect("mesh slider");
		dynamic_handles.push(h);
	}

	SceneInstance {
		kind: SceneKind::MeshSlide,
		world,
		dynamic_handles,
		poke_launch: None,
		bullet_starts: Vec::new(),
	}
}

fn build_single_island_pile(size: usize, threads: usize) -> SceneInstance {
	let mut world = base_world(threads, false, Vec3::new(0.0, -9.81, 0.0));
	spawn_static_box(&mut world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(14.0, 0.5, 14.0), 0.5);
	// Low containment walls keep all bodies packed into one dense island.
	spawn_static_box(&mut world, Vec3::new(6.5, 2.0, 0.0), Vec3::new(0.5, 2.5, 7.0), 0.4);
	spawn_static_box(&mut world, Vec3::new(-6.5, 2.0, 0.0), Vec3::new(0.5, 2.5, 7.0), 0.4);
	spawn_static_box(&mut world, Vec3::new(0.0, 2.0, 6.5), Vec3::new(7.0, 2.5, 0.5), 0.4);
	spawn_static_box(&mut world, Vec3::new(0.0, 2.0, -6.5), Vec3::new(7.0, 2.5, 0.5), 0.4);

	let mut dynamic_handles = Vec::with_capacity(size);
	let cols = 7usize;
	let mut rng = Rng::new(404);
	for i in 0..size {
		let ix = i % cols;
		let iz = (i / cols) % cols;
		let iy = i / (cols * cols);
		let pos = Vec3::new(
			(ix as f32 - 3.0) * 1.15 + rng.range(-0.08, 0.08),
			0.6 + (iy as f32) * 1.05,
			(iz as f32 - 3.0) * 1.15 + rng.range(-0.08, 0.08),
		);
		let h = world
			.create_body(BodyDesc {
				pose: Pose::from_position(pos),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.48),
				},
				friction: 0.5,
				use_ccd: false,
				..Default::default()
			})
			.expect("single island box");
		dynamic_handles.push(h);
	}

	SceneInstance {
		kind: SceneKind::SingleIslandPile,
		world,
		dynamic_handles,
		poke_launch: None,
		bullet_starts: Vec::new(),
	}
}

fn build_multi_island_grid(size: usize, threads: usize) -> SceneInstance {
	let mut world = base_world(threads, false, Vec3::new(0.0, -9.81, 0.0));
	spawn_static_box(&mut world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(200.0, 0.5, 200.0), 0.5);

	let mut dynamic_handles = Vec::with_capacity(size);
	let stack_height = 5usize;
	let stacks = size.div_ceil(stack_height);
	let grid = (stacks as f32).sqrt().ceil() as usize;
	let spacing = 3.2;
	let half_span = (grid as f32) * spacing * 0.5;

	for s in 0..stacks {
		let gx = (s % grid) as f32 * spacing - half_span;
		let gz = (s / grid) as f32 * spacing - half_span;
		for level in 0..stack_height {
			if dynamic_handles.len() >= size {
				break;
			}
			let h = world
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(gx, 0.5 + (level as f32) * 1.02, gz)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.45),
					},
					friction: 0.5,
					use_ccd: false,
					..Default::default()
				})
				.expect("multi island stack box");
			dynamic_handles.push(h);
		}
	}

	SceneInstance {
		kind: SceneKind::MultiIslandGrid,
		world,
		dynamic_handles,
		poke_launch: None,
		bullet_starts: Vec::new(),
	}
}

fn build_ccd_bullets(size: usize, threads: usize) -> SceneInstance {
	let mut world = base_world(threads, false, Vec3::ZERO);
	// Thin static target wall at x = 0.0.
	let rows = (size as f32).sqrt().ceil() as usize;
	let span = (rows as f32) * 1.5 + 4.0;
	spawn_static_box(&mut world, Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.05, span, span), 0.2);

	let mut dynamic_handles = Vec::with_capacity(size);
	let mut bullet_starts = Vec::with_capacity(size);

	for i in 0..size {
		let iy = i % rows;
		let iz = i / rows;
		let y = ((iy as f32) - (rows as f32) * 0.5) * 1.3;
		let z = ((iz as f32) - (rows as f32) * 0.5) * 1.3;
		let x = -2.0 - ((i % 20) as f32) * 1.8;
		let pos = Vec3::new(x, y, z);
		let vel = Vec3::new(90.0, 0.0, 0.0);

		let h = world
			.create_body(BodyDesc {
				pose: Pose::from_position(pos),
				shape: Shape::Sphere { radius: 0.2 },
				linear_velocity: vel,
				linear_damping: 0.0,
				angular_damping: 0.0,
				use_ccd: true,
				..Default::default()
			})
			.expect("ccd bullet");
		dynamic_handles.push(h);
		bullet_starts.push((h, pos, vel));
	}

	SceneInstance {
		kind: SceneKind::CcdBullets,
		world,
		dynamic_handles,
		poke_launch: None,
		bullet_starts,
	}
}

fn build_sleeping_pile_poke(size: usize, threads: usize) -> SceneInstance {
	let mut world = base_world(threads, true, Vec3::new(0.0, -9.81, 0.0));
	let mut settings = *world.settings();
	settings.time_to_sleep = 0.15;
	settings.sleep_linear_threshold = 0.15;
	settings.sleep_angular_threshold = 0.2;
	world.set_settings(settings);

	spawn_static_box(&mut world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(150.0, 0.5, 150.0), 0.6);

	let mut dynamic_handles = Vec::with_capacity(size);
	let stack_h = 4usize;
	let stacks = size.saturating_sub(1).div_ceil(stack_h);
	let grid = (stacks as f32).sqrt().ceil().max(1.0) as usize;
	let spacing = 2.4;
	let half_span = (grid as f32) * spacing * 0.5;

	for s in 0..stacks {
		let gx = (s % grid) as f32 * spacing - half_span;
		let gz = (s / grid) as f32 * spacing - half_span;
		for level in 0..stack_h {
			if dynamic_handles.len() + 1 >= size {
				break;
			}
			let h = world
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(gx, 0.46 + (level as f32) * 0.92, gz)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.45),
					},
					friction: 0.6,
					use_ccd: false,
					..Default::default()
				})
				.expect("sleeping stack box");
			dynamic_handles.push(h);
		}
	}

	// Pre-settle the stacks before adding the poke projectile so measurement starts from sleep.
	for _ in 0..90 {
		world.step(FIXED_DT);
	}

	let target_z = (grid / 2) as f32 * spacing - half_span;
	let launch_pos = Vec3::new(-half_span - 2.5, 1.8, target_z);
	let launch_vel = Vec3::new(18.0, 0.0, 0.0);
	let poke = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-half_span - 20.0, 1.8, target_z)),
			shape: Shape::Sphere { radius: 0.7 },
			mass: 5.0,
			gravity_scale: 0.0,
			use_ccd: false,
			..Default::default()
		})
		.expect("poke projectile");
	dynamic_handles.push(poke);

	SceneInstance {
		kind: SceneKind::SleepingPilePoke,
		world,
		dynamic_handles,
		poke_launch: Some((poke, launch_pos, launch_vel)),
		bullet_starts: Vec::new(),
	}
}

fn build_scene(kind: SceneKind, size: usize, threads: usize) -> SceneInstance {
	match kind {
		SceneKind::FreefallCloud => build_freefall_cloud(size, threads),
		SceneKind::AabbOverlapMiss => build_aabb_overlap_miss(size, threads),
		SceneKind::MeshSlide => build_mesh_slide(size, threads),
		SceneKind::SingleIslandPile => build_single_island_pile(size, threads),
		SceneKind::MultiIslandGrid => build_multi_island_grid(size, threads),
		SceneKind::CcdBullets => build_ccd_bullets(size, threads),
		SceneKind::SleepingPilePoke => build_sleeping_pile_poke(size, threads),
	}
}

fn run_single(kind: SceneKind, size: usize, threads: usize, warmup: usize, steps: usize) -> RowSummary {
	let mut scene = build_scene(kind, size, threads);
	for i in 0..warmup {
		scene.pre_step(i);
		scene.world.step(FIXED_DT);
	}

	scene.on_measure_start();
	let mut metrics = RunMetrics::default();
	for i in 0..steps {
		scene.pre_step(warmup + i);
		scene.world.step(FIXED_DT);
		let profile = *scene.world.last_step_profile();
		let awake = scene.count_awake();
		metrics.record(&profile, awake);
	}

	metrics.summarize(kind, size, threads, warmup)
}

fn run_seconds_loop(kind: SceneKind, size: usize, threads: usize, warmup: usize, seconds: f64) -> RowSummary {
	let mut scene = build_scene(kind, size, threads);
	for i in 0..warmup {
		scene.pre_step(i);
		scene.world.step(FIXED_DT);
	}

	scene.on_measure_start();
	let mut metrics = RunMetrics::default();
	let start = Instant::now();
	let mut step_idx = 0usize;
	while start.elapsed().as_secs_f64() < seconds {
		scene.pre_step(warmup + step_idx);
		scene.world.step(FIXED_DT);
		let profile = *scene.world.last_step_profile();
		let awake = scene.count_awake();
		metrics.record(&profile, awake);
		step_idx += 1;
	}

	metrics.summarize(kind, size, threads, warmup)
}

fn pct(part: f64, total: f64) -> f64 {
	if total > 1e-9 { (part / total) * 100.0 } else { 0.0 }
}

fn print_table(rows: &[RowSummary]) {
	println!(
		"{:<20} {:>5} {:>2} | {:>7} {:>7} {:>7} | {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} | {:>6} {:>6} {:>7} {:>5}",
		"scene",
		"N",
		"T",
		"p50(ms)",
		"p95(ms)",
		"max(ms)",
		"bp%",
		"np%",
		"isl%",
		"sol%",
		"ccd%",
		"int%",
		"awake",
		"pairs",
		"cont",
		"isls"
	);
	println!("{}", "-".repeat(124));

	for r in rows {
		let sum = r.broadphase_ms + r.narrowphase_ms + r.island_ms + r.solver_ms + r.ccd_ms + r.integrator_ms;
		let denom = r.mean_ms.max(sum);
		println!(
			"{:<20} {:>5} {:>2} | {:>7.3} {:>7.3} {:>7.3} | {:>5.1} {:>5.1} {:>5.1} {:>5.1} {:>5.1} {:>5.1} | {:>6.0} {:>6.0} {:>7.0} {:>5.0}",
			r.scene,
			r.size,
			r.threads,
			r.p50_ms,
			r.p95_ms,
			r.max_ms,
			pct(r.broadphase_ms, denom),
			pct(r.narrowphase_ms, denom),
			pct(r.island_ms, denom),
			pct(r.solver_ms, denom),
			pct(r.ccd_ms, denom),
			pct(r.integrator_ms, denom),
			r.awake_mean,
			r.pairs_mean,
			r.contacts_mean,
			r.islands_mean,
		);
	}
}

fn print_compare_table(rows: &[RowSummary], baseline_path: &Path) -> Result<(), String> {
	let raw = fs::read_to_string(baseline_path)
		.map_err(|e| format!("Failed to read baseline {}: {e}", baseline_path.display()))?;
	let parsed: Value = serde_json::from_str(&raw)
		.map_err(|e| format!("Failed to parse baseline JSON {}: {e}", baseline_path.display()))?;
	let entries = parsed
		.get("entries")
		.and_then(Value::as_array)
		.ok_or_else(|| format!("Baseline {} missing 'entries' array", baseline_path.display()))?;

	let mut base_map = BTreeMap::new();
	for v in entries {
		if let Some(row) = RowSummary::from_json(v) {
			base_map.insert(row.key(), row);
		}
	}

	println!("\nBaseline comparison vs {}:", baseline_path.display());
	println!(
		"{:<20} {:>5} {:>2} | {:>8} {:>8} {:>9} {:>8} | {:>10} {:>10} {:>10}",
		"scene", "N", "T", "base_p50", "curr_p50", "delta(ms)", "delta%", "d_bp(ms)", "d_np(ms)", "d_sol(ms)"
	);
	println!("{}", "-".repeat(110));

	for r in rows {
		if let Some(b) = base_map.get(&r.key()) {
			let dp50 = r.p50_ms - b.p50_ms;
			let dpct = if b.p50_ms > 1e-9 {
				(dp50 / b.p50_ms) * 100.0
			} else {
				0.0
			};
			println!(
				"{:<20} {:>5} {:>2} | {:>8.3} {:>8.3} {:>+9.3} {:>+7.1}% | {:>+10.3} {:>+10.3} {:>+10.3}",
				r.scene,
				r.size,
				r.threads,
				b.p50_ms,
				r.p50_ms,
				dp50,
				dpct,
				r.broadphase_ms - b.broadphase_ms,
				r.narrowphase_ms - b.narrowphase_ms,
				r.solver_ms - b.solver_ms,
			);
		} else {
			println!("{:<20} {:>5} {:>2} | (no baseline match)", r.scene, r.size, r.threads);
		}
	}
	Ok(())
}

fn save_json(rows: &[RowSummary], path: &Path) -> Result<(), String> {
	if let Some(parent) = path.parent()
		&& !parent.as_os_str().is_empty()
	{
		fs::create_dir_all(parent).map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
	}
	let payload = json!({
		"fixed_dt": FIXED_DT,
		"entries": rows.iter().map(RowSummary::to_json).collect::<Vec<_>>(),
	});
	let text = serde_json::to_string_pretty(&payload).map_err(|e| format!("Serialize error: {e}"))?;
	fs::write(path, text).map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

fn print_help() {
	println!(
		"Baryon phase-breakdown performance matrix\n\
		 \n\
		 USAGE:\n\
		 \tcargo xtask perf -- [OPTIONS]\n\
		 \n\
		 OPTIONS:\n\
		 \t--scene <name|csv|all>   Scenes to run (default: all)\n\
		 \t--sizes <csv>            Body counts (default: 250,1000)\n\
		 \t--threads <csv>          Thread counts (default: 1,4)\n\
		 \t--warmup <n>             Warmup steps before timing (default: 30)\n\
		 \t--steps <n>              Measured steps per run (default: 120)\n\
		 \t--seconds <f64>          Profiler loop mode for first selected (scene, N, T)\n\
		 \t--save <path.json>       Save results as JSON\n\
		 \t--compare <base.json>    Compare results against saved JSON baseline\n\
		 \t--diagnose               Profile dense_pile_1000 & ConvexVsMesh with SolverProfile\n\
		 \t-h, --help               Show this help\n\
		 \n\
		 SCENES:"
	);
	for k in SceneKind::ALL {
		println!("\t{:<20} {}", k.name(), k.focus());
	}
}

fn parse_usize_csv(s: &str) -> Result<Vec<usize>, String> {
	let mut out = Vec::new();
	for part in s.split(',').filter(|p| !p.is_empty()) {
		let val = part
			.trim()
			.parse::<usize>()
			.map_err(|_| format!("Invalid positive integer '{part}' in '{s}'"))?;
		if val == 0 {
			return Err(format!("Value must be >= 1 in '{s}'"));
		}
		out.push(val);
	}
	if out.is_empty() {
		return Err(format!("Expected at least one integer in '{s}'"));
	}
	Ok(out)
}

fn parse_scenes(s: &str) -> Result<Vec<SceneKind>, String> {
	if s == "all" {
		return Ok(SceneKind::ALL.to_vec());
	}
	let mut out = Vec::new();
	for part in s.split(',').filter(|p| !p.is_empty()) {
		let kind = SceneKind::parse(part.trim()).ok_or_else(|| format!("Unknown scene '{part}'"))?;
		out.push(kind);
	}
	if out.is_empty() {
		return Err("Expected at least one scene name".to_owned());
	}
	Ok(out)
}

enum ParseOutcome {
	Run(Config),
	Help,
}

fn parse_args() -> Result<ParseOutcome, String> {
	let mut cfg = Config::default();
	let mut it = env::args().skip(1);

	while let Some(arg) = it.next() {
		match arg.as_str() {
			"--bench" => {}
			"-h" | "--help" => return Ok(ParseOutcome::Help),
			"--scene" => {
				let val = it.next().ok_or("--scene requires a value")?;
				cfg.scenes = parse_scenes(&val)?;
			}
			"--sizes" => {
				let val = it.next().ok_or("--sizes requires a value")?;
				cfg.sizes = parse_usize_csv(&val)?;
			}
			"--threads" => {
				let val = it.next().ok_or("--threads requires a value")?;
				cfg.threads = parse_usize_csv(&val)?;
			}
			"--warmup" => {
				let val = it.next().ok_or("--warmup requires a value")?;
				cfg.warmup = val.parse().map_err(|_| format!("Invalid --warmup '{val}'"))?;
			}
			"--steps" => {
				let val = it.next().ok_or("--steps requires a value")?;
				cfg.steps = val.parse().map_err(|_| format!("Invalid --steps '{val}'"))?;
				if cfg.steps == 0 {
					return Err("--steps must be >= 1".to_owned());
				}
			}
			"--seconds" => {
				let val = it.next().ok_or("--seconds requires a value")?;
				let sec: f64 = val.parse().map_err(|_| format!("Invalid --seconds '{val}'"))?;
				if !sec.is_finite() || sec <= 0.0 {
					return Err("--seconds must be > 0".to_owned());
				}
				cfg.seconds = Some(sec);
			}
			"--save" => {
				let val = it.next().ok_or("--save requires a path")?;
				cfg.save = Some(PathBuf::from(val));
			}
			"--compare" => {
				let val = it.next().ok_or("--compare requires a path")?;
				cfg.compare = Some(PathBuf::from(val));
			}
			"--diagnose" => {
				cfg.diagnose = true;
			}
			other => return Err(format!("Unknown argument '{other}'")),
		}
	}

	Ok(ParseOutcome::Run(cfg))
}

#[derive(Default)]
struct DiagStats {
	steps: usize,
	wall_sec: f64,
	total_ms_samples: Vec<f64>,
	int_ms: f64,
	ccd_ms: f64,
	bp_ms: f64,
	np_ms: f64,
	isl_ms: f64,
	sol_ms: f64,
	awake_sum: f64,
	pairs_sum: f64,
	manifolds_sum: f64,
	contacts_sum: f64,
	islands_sum: f64,
	prep_ms: f64,
	coloring_ms: f64,
	vel_solve_ms: f64,
	vel_wb_ms: f64,
	ngs_solve_ms: f64,
	ngs_wb_ms: f64,
	vel_buckets_sum: f64,
	ngs_buckets_sum: f64,
	colored_islands_sum: f64,
}

impl DiagStats {
	fn record(&mut self, world: &PhysicsWorld, dynamic_handles: &[BodyHandle]) {
		let p = world.last_step_profile();
		let sp = world.last_solver_profile();
		let awake = dynamic_handles
			.iter()
			.filter(|&&h| world.body(h).is_ok_and(|v| !v.is_sleeping()))
			.count();

		self.steps += 1;
		self.total_ms_samples.push(p.total_ms);
		self.int_ms += p.integrator_ms;
		self.ccd_ms += p.ccd_ms;
		self.bp_ms += p.broadphase_ms;
		self.np_ms += p.narrowphase_ms;
		self.isl_ms += p.island_ms;
		self.sol_ms += p.solver_ms;
		self.awake_sum += awake as f64;
		self.pairs_sum += p.broadphase_pair_count as f64;
		self.manifolds_sum += p.manifold_count as f64;
		self.contacts_sum += p.contact_count as f64;
		self.islands_sum += p.island_count as f64;

		self.prep_ms += sp.prepare_ms;
		self.coloring_ms += sp.coloring_ms;
		self.vel_solve_ms += sp.velocity_solve_ms;
		self.vel_wb_ms += sp.velocity_writeback_ms;
		self.ngs_solve_ms += sp.ngs_solve_ms;
		self.ngs_wb_ms += sp.ngs_writeback_ms;
		self.vel_buckets_sum += sp.velocity_color_buckets as f64;
		self.ngs_buckets_sum += sp.ngs_color_buckets as f64;
		self.colored_islands_sum += sp.colored_islands as f64;
	}

	fn print(&self, label: &str, vel_iters: usize, pos_iters: usize) {
		let n = self.steps.max(1) as f64;
		let mut sorted = self.total_ms_samples.clone();
		sorted.sort_by(f64::total_cmp);
		let mean = sorted.iter().sum::<f64>() / n;
		let p50 = percentile(&sorted, 0.50);
		let p95 = percentile(&sorted, 0.95);
		let sps = (self.steps as f64) / self.wall_sec.max(1e-9);

		let int_m = self.int_ms / n;
		let ccd_m = self.ccd_ms / n;
		let bp_m = self.bp_ms / n;
		let np_m = self.np_ms / n;
		let isl_m = self.isl_ms / n;
		let sol_m = self.sol_ms / n;

		let prep_m = self.prep_ms / n;
		let col_m = self.coloring_ms / n;
		let vel_m = self.vel_solve_ms / n;
		let vwb_m = self.vel_wb_ms / n;
		let ngs_m = self.ngs_solve_ms / n;
		let nwb_m = self.ngs_wb_ms / n;

		let vb = self.vel_buckets_sum / n;
		let nb = self.ngs_buckets_sum / n;
		let barriers = vb * (vel_iters as f64) + nb * (pos_iters as f64);

		println!(
			"=== {label} ===\n\
			  throughput: {sps:.1} steps/s | mean={mean:.4}ms p50={p50:.4}ms p95={p95:.4}ms\n\
			  StepProfile (ms | %): int={int_m:.4} ({:.1}%) | ccd={ccd_m:.4} ({:.1}%) | bp={bp_m:.4} ({:.1}%) | np={np_m:.4} ({:.1}%) | isl={isl_m:.4} ({:.1}%) | sol={sol_m:.4} ({:.1}%)\n\
			  Counters (avg/step):  awake={:.1} | pairs={:.1} | manifolds={:.1} | contacts={:.1} | islands={:.1}\n\
			  SolverProfile (ms):   prepare={prep_m:.4} | coloring={col_m:.4} | vel_solve={vel_m:.4} | vel_wb={vwb_m:.4} | ngs_solve={ngs_m:.4} | ngs_wb={nwb_m:.4}\n\
			  Coloring/Barriers:    colored_isls={:.2} | vel_buckets={vb:.2} | ngs_buckets={nb:.2} | est_color_iters={barriers:.1}",
			pct(int_m, mean),
			pct(ccd_m, mean),
			pct(bp_m, mean),
			pct(np_m, mean),
			pct(isl_m, mean),
			pct(sol_m, mean),
			self.awake_sum / n,
			self.pairs_sum / n,
			self.manifolds_sum / n,
			self.contacts_sum / n,
			self.islands_sum / n,
			self.colored_islands_sum / n,
		);
	}
}

fn run_diag_dense_pile(threads: usize, use_ccd: bool) -> DiagStats {
	let mut w = PhysicsWorld::new();
	w.set_settings(SimulationSettings {
		thread_count: threads,
		..Default::default()
	});
	w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -1.0, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(50.0, 1.0, 50.0),
		},
		body_type: BodyType::Static,
		friction: 0.5,
		restitution: 0.1,
		use_ccd: false,
		..Default::default()
	})
	.expect("floor");

	let mut handles = Vec::with_capacity(1000);
	for iy in 0..10 {
		for ix in 0..10 {
			for iz in 0..10 {
				let h = w
					.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(
							(ix as f32 - 4.5) * 1.05,
							0.6 + (iy as f32) * 1.05,
							(iz as f32 - 4.5) * 1.05,
						)),
						shape: Shape::Box {
							half_extents: Vec3::splat(0.45),
						},
						mass: 1.0,
						friction: 0.5,
						restitution: 0.1,
						use_ccd,
						..Default::default()
					})
					.expect("box");
				handles.push(h);
			}
		}
	}

	let mut stats = DiagStats::default();
	let t0 = Instant::now();
	for _ in 0..180 {
		w.step(FIXED_DT);
		stats.record(&w, &handles);
	}
	stats.wall_sec = t0.elapsed().as_secs_f64();
	stats
}

fn run_diag_convex_vs_mesh(threads: usize, use_ccd: bool, steps: usize) -> DiagStats {
	let g = 32usize;
	let mut verts = Vec::with_capacity((g + 1) * (g + 1));
	for iz in 0..=g {
		for ix in 0..=g {
			let x = (ix as f32 - 16.0) * 2.5;
			let z = (iz as f32 - 16.0) * 2.5;
			let y = 2.5 * (x * 0.16).sin() * (z * 0.16).cos() + 1.2 * ((x + z) * 0.09).sin();
			verts.push(Vec3::new(x, y, z));
		}
	}
	let mut indices = Vec::with_capacity(g * g * 6);
	for iz in 0..g {
		for ix in 0..g {
			let i00 = (iz * (g + 1) + ix) as u32;
			let i10 = i00 + 1;
			let i01 = i00 + (g + 1) as u32;
			let i11 = i01 + 1;
			indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
		}
	}
	let mesh = Arc::new(StaticMeshData::new(&verts, &indices).expect("terrain mesh"));

	let mut w = PhysicsWorld::new();
	w.set_settings(SimulationSettings {
		velocity_iterations: 4,
		position_iterations: 1,
		thread_count: threads,
		..Default::default()
	});
	w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	w.create_body(BodyDesc {
		pose: Pose::IDENTITY,
		shape: Shape::StaticMesh(Arc::clone(&mesh)),
		body_type: BodyType::Static,
		friction: 0.5,
		restitution: 0.1,
		..Default::default()
	})
	.expect("mesh");

	let mut handles = Vec::with_capacity(484);
	for iz in 0..22 {
		for ix in 0..22 {
			let shape = match (ix + iz) % 3 {
				0 => Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				1 => Shape::Sphere { radius: 0.55 },
				_ => Shape::Capsule {
					radius: 0.35,
					height: 1.0,
				},
			};
			let y = 10.0 + ((ix * 7 + iz * 13) % 5) as f32 * 1.2;
			let h = w
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new((ix as f32 - 10.5) * 3.0, y, (iz as f32 - 10.5) * 3.0)),
					shape,
					mass: 1.0,
					friction: 0.5,
					restitution: 0.1,
					use_ccd,
					..Default::default()
				})
				.expect("shape");
			handles.push(h);
		}
	}

	let mut stats = DiagStats::default();
	let t0 = Instant::now();
	for _ in 0..steps {
		w.step(FIXED_DT);
		stats.record(&w, &handles);
	}
	stats.wall_sec = t0.elapsed().as_secs_f64();
	stats
}

fn run_diagnose() {
	println!("--- [1/2] dense_pile_1000 (180 steps, vel_iters=12, pos_iters=4) ---");
	run_diag_dense_pile(1, true).print("dense_pile_1000 1T (default use_ccd=true)", 12, 4);
	run_diag_dense_pile(4, true).print("dense_pile_1000 4T (default use_ccd=true)", 12, 4);
	run_diag_dense_pile(4, false).print("dense_pile_1000 4T (use_ccd=false diagnostic)", 12, 4);

	println!("\n--- [2/2] ConvexVsMesh (484 bodies, 2048 tris, 300 steps, vel_iters=4, pos_iters=1) ---");
	for t in [1usize, 4, 8] {
		run_diag_convex_vs_mesh(t, false, 300).print(&format!("ConvexVsMesh {t}T Discrete"), 4, 1);
	}
	for t in [1usize, 4, 8] {
		run_diag_convex_vs_mesh(t, true, 300).print(&format!("ConvexVsMesh {t}T CCD"), 4, 1);
	}
}

fn main() -> ExitCode {
	let cfg = match parse_args() {
		Ok(ParseOutcome::Help) => {
			print_help();
			return ExitCode::SUCCESS;
		}
		Ok(ParseOutcome::Run(c)) => c,
		Err(msg) => {
			eprintln!("Error: {msg}\n");
			print_help();
			return ExitCode::FAILURE;
		}
	};

	if cfg.diagnose {
		run_diagnose();
		return ExitCode::SUCCESS;
	}

	let mut rows = Vec::new();
	if let Some(seconds) = cfg.seconds {
		let scene = cfg.scenes[0];
		let size = cfg.sizes[0];
		let threads = cfg.threads[0];
		eprintln!(
			"Profiler loop: scene={}, N={}, T={}, warmup={}, duration={seconds:.2}s",
			scene.name(),
			size,
			threads,
			cfg.warmup
		);
		rows.push(run_seconds_loop(scene, size, threads, cfg.warmup, seconds));
	} else {
		for &scene in &cfg.scenes {
			for &size in &cfg.sizes {
				for &threads in &cfg.threads {
					rows.push(run_single(scene, size, threads, cfg.warmup, cfg.steps));
				}
			}
		}
	}

	print_table(&rows);

	if let Some(ref baseline) = cfg.compare
		&& let Err(e) = print_compare_table(&rows, baseline)
	{
		eprintln!("{e}");
		return ExitCode::FAILURE;
	}

	if let Some(ref path) = cfg.save {
		if let Err(e) = save_json(&rows, path) {
			eprintln!("{e}");
			return ExitCode::FAILURE;
		}
		println!("\nSaved JSON report to {}", path.display());
	}

	ExitCode::SUCCESS
}
