// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use crate::levels::{BirdKind, BlockMaterial, BodyMeta, LevelKind, SLING_POS, build_level};
use crate::renderer::{BirdsRenderFrame, RenderBody, RenderSignal};
use baryon::math::{Pose, Vec3, fma};
use baryon::{
	BodyDesc, BodyHandle, BodyType, CollisionEvent, ExplosionDesc, ForceFalloff, FractureOptions, PhysicsWorld, Shape,
	VoronoiPattern,
};
use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const GRAVITY: f32 = -13.5;
const MAX_PULL: f32 = 4.2;
const LAUNCH_GAIN: f32 = 8.4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BirdPhase {
	Ready,
	Flying,
	Finished,
}

#[derive(Debug, Clone, Copy)]
pub enum BirdsCommand {
	SelectLevel(LevelKind),
	ResetLevel,
	NextBird,
	TriggerAbility,
	BeginAim,
	DragAim(f32, f32, bool),
	ReleaseLaunch,
	SetSteer(f32, f32),
	Shutdown,
}

#[derive(Debug, Clone)]
pub enum BirdsNotice {
	HudUpdate {
		score: u32,
		pigs_left: usize,
		birds_left: usize,
		current_bird: Option<BirdKind>,
		won: bool,
		lost: bool,
	},
}

#[derive(Clone)]
pub struct CommandSender {
	tx: Sender<BirdsCommand>,
}

impl CommandSender {
	#[must_use]
	pub const fn new(tx: Sender<BirdsCommand>) -> Self {
		Self { tx }
	}

	pub fn send(&self, cmd: BirdsCommand) {
		let _ = self.tx.send(cmd);
	}
}

#[derive(Debug, Clone, Copy)]
pub struct ExplosionRing {
	pub center: Vec3,
	pub radius: f32,
	pub ttl: f32,
}

type MeshData = Arc<(Vec<Vec3>, Vec<u32>)>;

pub struct BirdsSimulation {
	world: PhysicsWorld,
	meta: HashMap<BodyHandle, BodyMeta>,
	fractured_meshes: HashMap<BodyHandle, MeshData>,
	level: LevelKind,
	bird_queue: Vec<BirdKind>,
	active_bird_handle: Option<BodyHandle>,
	active_bird_kind: Option<BirdKind>,
	phase: BirdPhase,
	ability_used: bool,
	flight_timer: f32,
	is_aiming: bool,
	pull_offset: Vec3,
	steer_input: (f32, f32),
	score: u32,
	explosions: Vec<ExplosionRing>,
	step_counter: u64,
}

impl BirdsSimulation {
	#[must_use]
	pub fn new() -> Self {
		let mut sim = Self {
			world: PhysicsWorld::new(),
			meta: HashMap::new(),
			fractured_meshes: HashMap::new(),
			level: LevelKind::WoodTower,
			bird_queue: Vec::new(),
			active_bird_handle: None,
			active_bird_kind: None,
			phase: BirdPhase::Ready,
			ability_used: false,
			flight_timer: 0.0,
			is_aiming: false,
			pull_offset: Vec3::ZERO,
			steer_input: (0.0, 0.0),
			score: 0,
			explosions: Vec::new(),
			step_counter: 0,
		};
		sim.load_level(LevelKind::WoodTower);
		sim
	}

	pub fn load_level(&mut self, level: LevelKind) {
		self.world = PhysicsWorld::new();
		self.world.set_acceleration_field(Vec3::new(0.0, GRAVITY, 0.0));
		self.level = level;
		self.meta = build_level(&mut self.world, level);
		self.fractured_meshes.clear();
		self.bird_queue = level.bird_queue().to_vec();
		self.bird_queue.reverse();
		self.active_bird_handle = None;
		self.active_bird_kind = None;
		self.ability_used = false;
		self.flight_timer = 0.0;
		self.is_aiming = false;
		self.pull_offset = Vec3::ZERO;
		self.score = 0;
		self.explosions.clear();
		self.spawn_next_bird();
	}

	fn spawn_next_bird(&mut self) {
		if let Some(old) = self.active_bird_handle.take()
			&& self.world.body(old).is_ok()
			&& let Ok(mut b) = self.world.body_mut(old)
		{
			let _ = b.set_damping(0.2, 0.2);
		}

		let Some(kind) = self.bird_queue.pop() else {
			self.active_bird_kind = None;
			self.phase = BirdPhase::Finished;
			return;
		};

		let mass = match kind {
			BirdKind::Red => 3.2,
			BirdKind::Yellow => 2.4,
			BirdKind::BlackBomb => 4.2,
		};

		if let Ok(h) = self.world.create_body(BodyDesc {
			pose: Pose::from_position(SLING_POS),
			shape: Shape::Sphere { radius: 0.48 },
			body_type: BodyType::Kinematic,
			mass,
			friction: 0.5,
			restitution: 0.35,
			use_ccd: true,
			..Default::default()
		}) {
			self.meta.insert(
				h,
				BodyMeta {
					material: BlockMaterial::Bird(kind),
					hp: f32::INFINITY,
				},
			);
			self.active_bird_handle = Some(h);
			self.active_bird_kind = Some(kind);
			self.phase = BirdPhase::Ready;
			self.ability_used = false;
			self.flight_timer = 0.0;
			self.pull_offset = Vec3::ZERO;
		}
	}

	pub fn begin_aim(&mut self) {
		if self.phase == BirdPhase::Ready {
			self.is_aiming = true;
			self.pull_offset = Vec3::new(-1.2, -0.4, 0.0);
			self.sync_ready_bird_pose();
		}
	}

	pub fn drag_aim(&mut self, dx: f32, dy: f32, bird_pov: bool) {
		if !self.is_aiming || self.phase != BirdPhase::Ready {
			return;
		}
		if bird_pov {
			// Bird moves with mouse: mouse right (+dx) -> +Z, mouse down (+dy) -> -Y & -X (pull back)
			self.pull_offset.x = fma(dy, -0.014, self.pull_offset.x).clamp(-MAX_PULL, -0.8);
			self.pull_offset.y = fma(dy, -0.009, self.pull_offset.y).clamp(-MAX_PULL * 0.7, 0.6);
			self.pull_offset.z = fma(dx, 0.014, self.pull_offset.z).clamp(-2.8, 2.8);
		} else {
			self.pull_offset.x = fma(dx, 0.015, self.pull_offset.x).clamp(-MAX_PULL, -0.35);
			self.pull_offset.y = fma(dy, -0.015, self.pull_offset.y).clamp(-MAX_PULL * 0.75, 1.5);
		}
		let len = self.pull_offset.length();
		if len > MAX_PULL {
			self.pull_offset *= MAX_PULL / len;
		}
		self.sync_ready_bird_pose();
	}

	fn sync_ready_bird_pose(&mut self) {
		if let Some(h) = self.active_bird_handle
			&& let Ok(mut b) = self.world.body_mut(h)
		{
			let _ = b.set_pose(Pose::from_position(SLING_POS + self.pull_offset));
		}
	}

	pub fn release_launch(&mut self) {
		if !self.is_aiming || self.phase != BirdPhase::Ready {
			self.is_aiming = false;
			return;
		}
		self.is_aiming = false;
		let launch_vel = -self.pull_offset * LAUNCH_GAIN;
		if launch_vel.length() < 3.0 {
			self.pull_offset = Vec3::ZERO;
			self.sync_ready_bird_pose();
			return;
		}
		if let Some(h) = self.active_bird_handle
			&& let Ok(mut b) = self.world.body_mut(h)
		{
			b.set_body_type(BodyType::Dynamic);
			let _ = b.set_linear_velocity(launch_vel);
			b.wake();
		}
		self.phase = BirdPhase::Flying;
		self.flight_timer = 0.0;
	}

	pub fn trigger_ability(&mut self) {
		if self.phase != BirdPhase::Flying || self.ability_used {
			return;
		}
		let (Some(h), Some(kind)) = (self.active_bird_handle, self.active_bird_kind) else {
			return;
		};
		self.ability_used = true;

		match kind {
			BirdKind::Red => {}
			BirdKind::Yellow => {
				if let Ok(mut b) = self.world.body_mut(h) {
					let v = b.linear_velocity();
					let dir = v.normalize_or_zero();
					let speed = (v.length() * 2.2).clamp(28.0, 56.0);
					let _ = b.set_linear_velocity(dir * speed);
					b.wake();
				}
			}
			BirdKind::BlackBomb => {
				let pos = self.world.body(h).map(|b| b.pose.position).unwrap_or(SLING_POS);
				self.detonate(pos, 7.5, 95.0);
			}
		}
	}

	fn detonate(&mut self, center: Vec3, radius: f32, impulse: f32) {
		let _ = self.world.apply_explosion(&ExplosionDesc {
			center,
			radius,
			impulse,
			upwards_lift: 0.45,
			falloff: ForceFalloff::Linear,
			..Default::default()
		});
		self.explosions.push(ExplosionRing {
			center,
			radius: 0.5,
			ttl: 0.45,
		});

		let mut destroyed = Vec::new();
		for (&h, meta) in &mut self.meta {
			if matches!(meta.material, BlockMaterial::Ground | BlockMaterial::Bird(_) | BlockMaterial::Shard) {
				continue;
			}
			if let Ok(view) = self.world.body(h) {
				let d = (view.pose.position - center).length();
				if d < radius {
					let dmg = (1.0 - d / radius) * 140.0;
					meta.hp -= dmg;
					if meta.hp <= 0.0 {
						destroyed.push((h, meta.material));
					}
				}
			}
		}
		self.process_destroyed(destroyed);
	}

	fn process_destroyed(&mut self, destroyed: Vec<(BodyHandle, BlockMaterial)>) {
		let mut chain_tnt = Vec::new();
		for (h, mat) in destroyed {
			if self.meta.remove(&h).is_none() {
				continue;
			}
			match mat {
				BlockMaterial::Pig => {
					self.score += 500;
					let _ = self.world.destroy_body(h);
				}
				BlockMaterial::Tnt => {
					self.score += 150;
					if let Ok(view) = self.world.body(h) {
						chain_tnt.push(view.pose.position);
					}
					let _ = self.world.destroy_body(h);
				}
				BlockMaterial::Glass => {
					self.score += 80;
					if let Ok(view) = self.world.body(h) {
						let pos = view.pose.position;
						let _ = pos;
					}
					let opts = FractureOptions {
						outward_impulse: 5.0,
						..Default::default()
					};
					if let Ok(Some(res)) = self.world.fracture_body(
						h,
						&VoronoiPattern::Uniform {
							cell_count: 6,
							seed: self.step_counter + 7,
						},
						opts,
					) {
						for shard in res.pieces {
							self.meta.insert(
								shard.body,
								BodyMeta {
									material: BlockMaterial::Shard,
									hp: f32::INFINITY,
								},
							);
							self.fractured_meshes
								.insert(shard.body, Arc::new((shard.piece.mesh_vertices, shard.piece.mesh_indices)));
						}
					} else {
						let _ = self.world.destroy_body(h);
					}
				}
				BlockMaterial::Wood | BlockMaterial::Stone => {
					self.score += 100;
					let _ = self.world.destroy_body(h);
				}
				_ => {}
			}
		}

		for pos in chain_tnt {
			self.detonate(pos, 7.0, 85.0);
		}
	}

	pub fn step(&mut self, dt: f32) {
		self.world.step(dt);
		self.step_counter += 1;

		for ex in &mut self.explosions {
			ex.ttl -= dt;
			ex.radius = fma(18.0, dt, ex.radius);
		}
		self.explosions.retain(|ex| ex.ttl > 0.0);

		// Collect impact damage from CollisionEnter events
		let mut damages: Vec<(BodyHandle, f32)> = Vec::new();
		for ev in self.world.last_collision_events() {
			if let CollisionEvent::CollisionEnter { body_a, body_b, .. } = ev
				&& let (Ok(va), Ok(vb)) = (self.world.body(*body_a), self.world.body(*body_b))
			{
				let rel_speed = (va.motion.linear_velocity - vb.motion.linear_velocity).length();
				if rel_speed > 3.2 {
					let dmg = (rel_speed - 3.0) * 3.8;
					damages.push((*body_a, dmg));
					damages.push((*body_b, dmg));
				}
			}
		}

		let mut destroyed = Vec::new();
		for (h, dmg) in damages {
			if let Some(meta) = self.meta.get_mut(&h)
				&& meta.hp.is_finite()
			{
				meta.hp -= dmg;
				if meta.hp <= 0.0 {
					destroyed.push((h, meta.material));
				}
			}
		}
		if !destroyed.is_empty() {
			self.process_destroyed(destroyed);
		}

		if self.phase == BirdPhase::Flying {
			self.flight_timer += dt;
			if let Some(h) = self.active_bird_handle
				&& let Ok(mut b) = self.world.body_mut(h)
			{
				let (sy, sz) = self.steer_input;
				if sy.abs() > 0.01 || sz.abs() > 0.01 {
					let v = b.linear_velocity();
					let accel = Vec3::new(0.0, sy * 12.0, sz * 16.0);
					let _ = b.set_linear_velocity(v + accel * dt);
					b.wake();
				}
			}
			let speed = self
				.active_bird_handle
				.and_then(|h| self.world.body(h).ok())
				.map_or(0.0, |b| b.motion.linear_velocity.length());
			if self.flight_timer > 4.8 || (self.flight_timer > 1.3 && speed < 0.7) {
				self.spawn_next_bird();
			}
		}
	}

	#[must_use]
	pub fn pigs_left(&self) -> usize {
		self.meta
			.values()
			.filter(|m| m.material == BlockMaterial::Pig)
			.count()
	}

	#[must_use]
	pub fn birds_left(&self) -> usize {
		self.bird_queue.len() + usize::from(self.active_bird_handle.is_some())
	}

	#[must_use]
	pub fn trajectory_points(&self) -> Vec<Vec3> {
		if !self.is_aiming || self.phase != BirdPhase::Ready {
			return Vec::new();
		}
		let start = SLING_POS + self.pull_offset;
		let v0 = -self.pull_offset * LAUNCH_GAIN;
		let mut pts = Vec::with_capacity(24);
		for i in 1..=24 {
			let t = (i as f32) * 0.08;
			let p = start + v0 * t + Vec3::new(0.0, 0.5 * GRAVITY * t * t, 0.0);
			if p.y < 0.0 {
				break;
			}
			pts.push(p);
		}
		pts
	}

	#[must_use]
	pub fn to_render_frame(&self) -> BirdsRenderFrame {
		let mut bodies = Vec::with_capacity(self.world.body_count());
		for view in self.world.iter_bodies() {
			let mat = self
				.meta
				.get(&view.handle)
				.map_or(BlockMaterial::Wood, |m| m.material);
			bodies.push(RenderBody {
				pose: *view.pose,
				shape: view.collider.shape.clone(),
				rgba: mat.rgba(),
				sliced_mesh: self.fractured_meshes.get(&view.handle).map(Arc::clone),
			});
		}

		let sling_bird_pos = if self.is_aiming || self.phase == BirdPhase::Ready {
			self.active_bird_handle
				.and_then(|h| self.world.body(h).ok())
				.map(|b| b.pose.position)
		} else {
			None
		};

		let bird_cam_pose = if self.phase == BirdPhase::Flying {
			self.active_bird_handle
				.and_then(|h| self.world.body(h).ok())
				.map(|b| {
					let dir = b.motion.linear_velocity.normalize_or_zero();
					let fwd = if dir.length_squared() > 0.05 { dir } else { Vec3::X };
					(b.pose.position, fwd)
				})
		} else {
			None
		};

		BirdsRenderFrame {
			bodies,
			trajectory: self.trajectory_points(),
			sling_bird_pos,
			bird_cam_pose,
			explosions: self.explosions.clone(),
		}
	}
}

pub fn spawn_physics_thread(
	cmd_rx: Receiver<BirdsCommand>,
	ui_tx: Sender<BirdsNotice>,
	latest_frame: Arc<Mutex<Arc<BirdsRenderFrame>>>,
	render_signal: Arc<RenderSignal>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-birds-sim".to_owned())
		.spawn(move || {
			let mut sim = BirdsSimulation::new();
			let publish = |s: &BirdsSimulation| {
				let frame = Arc::new(s.to_render_frame());
				if let Ok(mut g) = latest_frame.lock() {
					*g = frame;
				}
				render_signal.notify();
			};
			let notify_hud = |s: &BirdsSimulation| {
				let pigs = s.pigs_left();
				let birds = s.birds_left();
				let won = pigs == 0;
				let lost = pigs > 0 && s.phase == BirdPhase::Finished;
				let _ = ui_tx.send(BirdsNotice::HudUpdate {
					score: s.score,
					pigs_left: pigs,
					birds_left: birds,
					current_bird: s.active_bird_kind,
					won,
					lost,
				});
				wake_ui();
			};

			publish(&sim);
			notify_hud(&sim);

			let mut last = Instant::now();
			let mut prev_hud = (sim.score, sim.pigs_left(), sim.birds_left(), sim.phase);

			loop {
				let mut should_exit = false;
				while let Ok(cmd) = cmd_rx.try_recv() {
					match cmd {
						BirdsCommand::SelectLevel(lvl) => {
							sim.load_level(lvl);
							notify_hud(&sim);
						}
						BirdsCommand::ResetLevel => {
							let lvl = sim.level;
							sim.load_level(lvl);
							notify_hud(&sim);
						}
						BirdsCommand::NextBird => {
							sim.spawn_next_bird();
							notify_hud(&sim);
						}
						BirdsCommand::TriggerAbility => sim.trigger_ability(),
						BirdsCommand::BeginAim => sim.begin_aim(),
						BirdsCommand::DragAim(dx, dy, bird_pov) => sim.drag_aim(dx, dy, bird_pov),
						BirdsCommand::ReleaseLaunch => sim.release_launch(),
						BirdsCommand::SetSteer(sy, sz) => sim.steer_input = (sy, sz),
						BirdsCommand::Shutdown => should_exit = true,
					}
				}
				if should_exit {
					break;
				}

				let now = Instant::now();
				let dt = (now - last).as_secs_f32().clamp(0.001, 0.033);
				last = now;
				sim.step(1.0 / 60.0);
				let _ = dt;
				publish(&sim);

				let cur_hud = (sim.score, sim.pigs_left(), sim.birds_left(), sim.phase);
				if cur_hud != prev_hud {
					prev_hud = cur_hud;
					notify_hud(&sim);
				}

				thread::sleep(Duration::from_millis(16));
			}
		})
		.expect("failed to spawn baryon-birds-sim thread")
}
