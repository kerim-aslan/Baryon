// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use crate::renderer::{DragonRenderFrame, RenderBody, RenderSignal};
use baryon::collision::HeightfieldData;
use baryon::math::{Pose, Quat, Vec3, fma};
use baryon::{
	BodyDesc, BodyHandle, BodyType, CollisionEvent, CollisionFilter, ExplosionDesc, ForceFalloff, FractureOptions,
	JointDesc, PhysicsWorld, Shape, VoronoiPattern,
};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

const WORLD_LAYER: u32 = 1 << 0;
const DRAGON_LAYER: u32 = 1 << 1;
const FIRE_LAYER: u32 = 1 << 2;

type MeshData = Arc<(Vec<Vec3>, Vec<u32>)>;

#[must_use]
pub fn terrain_height(x: f32, z: f32) -> f32 {
	// Flat central valley around x in [-10..55], z in [-25..25], surrounded by rolling hills
	let radial = ((x - 20.0) * 0.018).hypot(z * 0.022);
	let hill_mask = ((radial - 0.55) * 1.8).clamp(0.0, 1.0);
	let waves = fma(fma(z, 0.09, x * 0.11).sin(), 2.5, (x * 0.055).sin() * (z * 0.06).cos() * 7.5);
	fma(6.0 * hill_mask, hill_mask, waves) * hill_mask
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DragonBodyKind {
	Ground,
	DragonChest,
	DragonHead,
	DragonTail(usize),
	Wood,
	Glass,
	Stone,
	DarkStone,
	Tnt,
	TreeTrunk,
	TreeLeaf,
	Fireball,
	Shard,
}

impl DragonBodyKind {
	#[must_use]
	pub const fn rgba(self) -> [u8; 4] {
		match self {
			Self::Ground => [56, 108, 52, 255],
			Self::DragonChest => [176, 32, 32, 255],
			Self::DragonHead => [198, 40, 34, 255],
			Self::DragonTail(i) => {
				if i % 2 == 0 {
					[152, 26, 28, 255]
				} else {
					[214, 146, 38, 255]
				}
			}
			Self::Wood => [156, 98, 48, 255],
			Self::Glass => [138, 218, 245, 205],
			Self::Stone => [124, 130, 140, 255],
			Self::DarkStone => [78, 84, 96, 255],
			Self::Tnt => [222, 54, 38, 255],
			Self::TreeTrunk => [96, 62, 36, 255],
			Self::TreeLeaf => [44, 118, 48, 255],
			Self::Fireball => [255, 145, 28, 255],
			Self::Shard => [165, 228, 250, 195],
		}
	}
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DragonKeys {
	pub forward: bool,
	pub backward: bool,
	pub left: bool,
	pub right: bool,
	pub flap: bool,
	pub dive: bool,
	pub fire_breath: bool,
}

#[derive(Debug, Clone, Copy)]
pub enum DragonCommand {
	ResetWorld,
	ToggleFire,
	Shutdown,
}

#[derive(Debug, Clone)]
pub enum DragonNotice {
	HudUpdate {
		speed_kmh: f32,
		altitude: f32,
		score: u32,
	},
}

#[derive(Clone)]
pub struct CommandSender {
	tx: Sender<DragonCommand>,
}

impl CommandSender {
	#[must_use]
	pub const fn new(tx: Sender<DragonCommand>) -> Self {
		Self { tx }
	}

	pub fn send(&self, cmd: DragonCommand) {
		let _ = self.tx.send(cmd);
	}
}

#[derive(Debug, Clone, Copy)]
pub struct ExplosionRing {
	pub center: Vec3,
	pub radius: f32,
	pub ttl: f32,
}

#[derive(Debug, Clone, Copy)]
struct FireballInfo {
	ttl: f32,
}

pub struct DragonSimulation {
	world: PhysicsWorld,
	kinds: HashMap<BodyHandle, DragonBodyKind>,
	fractured_meshes: HashMap<BodyHandle, MeshData>,
	fireballs: HashMap<BodyHandle, FireballInfo>,
	chest: BodyHandle,
	head: BodyHandle,
	tail: Vec<BodyHandle>,
	yaw: f32,
	pitch: f32,
	bank: f32,
	wing_phase: f32,
	fire_cooldown: f32,
	fire_toggle: bool,
	is_breathing_fire: bool,
	score: u32,
	rings: Vec<(Vec3, bool)>,
	explosions: Vec<ExplosionRing>,
	step_counter: u64,
}

impl DragonSimulation {
	#[must_use]
	pub fn new() -> Self {
		let mut sim = Self {
			world: PhysicsWorld::new(),
			kinds: HashMap::new(),
			fractured_meshes: HashMap::new(),
			fireballs: HashMap::new(),
			chest: BodyHandle::default(),
			head: BodyHandle::default(),
			tail: Vec::new(),
			yaw: 0.0,
			pitch: 0.0,
			bank: 0.0,
			wing_phase: 0.0,
			fire_cooldown: 0.0,
			fire_toggle: false,
			is_breathing_fire: false,
			score: 0,
			rings: Vec::new(),
			explosions: Vec::new(),
			step_counter: 0,
		};
		sim.reset_world();
		sim
	}

	pub fn reset_world(&mut self) {
		self.world = PhysicsWorld::new();
		self.world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		self.kinds.clear();
		self.fractured_meshes.clear();
		self.fireballs.clear();
		self.tail.clear();
		self.explosions.clear();
		self.yaw = 0.0;
		self.pitch = 0.0;
		self.bank = 0.0;
		self.wing_phase = 0.0;
		self.fire_cooldown = 0.0;
		self.fire_toggle = false;
		self.is_breathing_fire = false;
		self.score = 0;

		// Rolling Valley Heightfield Terrain
		let nx = 48_usize;
		let nz = 48_usize;
		let cell = 5.5_f32;
		let half_x = (nx - 1) as f32 * cell * 0.5;
		let half_z = (nz - 1) as f32 * cell * 0.5;
		let mut heights = Vec::with_capacity(nx * nz);
		for iz in 0..nz {
			for ix in 0..nx {
				let wx = (ix as f32).mul_add(cell, -half_x) + 20.0;
				let wz = (iz as f32).mul_add(cell, -half_z);
				heights.push(terrain_height(wx, wz));
			}
		}
		let hf = Arc::new(HeightfieldData::new(nx, nz, cell, heights, true));
		if let Ok(ground) = self.world.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(20.0, 0.0, 0.0)),
			shape: Shape::Heightfield(hf),
			body_type: BodyType::Static,
			friction: 0.75,
			filter: CollisionFilter {
				layer: WORLD_LAYER,
				mask: u32::MAX,
			},
			..Default::default()
		}) {
			self.kinds.insert(ground, DragonBodyKind::Ground);
		}

		// Spawn Dragon: Chest + Neck/Head + 7-segment smooth tapered tail
		let spawn = Vec3::new(-32.0, 18.0, 0.0);
		self.chest = self
			.world
			.create_body(BodyDesc {
				pose: Pose::from_position(spawn),
				shape: Shape::Box {
					half_extents: Vec3::new(1.5, 0.68, 0.80),
				},
				mass: 48.0,
				gravity_scale: 0.0,
				linear_damping: 0.35,
				angular_damping: 1.0,
				use_ccd: true,
				filter: CollisionFilter {
					layer: DRAGON_LAYER,
					mask: WORLD_LAYER,
				},
				..Default::default()
			})
			.expect("dragon chest created");
		self.kinds.insert(self.chest, DragonBodyKind::DragonChest);

		self.head = self
			.world
			.create_body(BodyDesc {
				pose: Pose::from_position(spawn + Vec3::new(2.35, 0.30, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.85, 0.45, 0.48),
				},
				mass: 5.0,
				gravity_scale: 0.0,
				linear_damping: 0.65,
				angular_damping: 0.85,
				filter: CollisionFilter {
					layer: DRAGON_LAYER,
					mask: WORLD_LAYER,
				},
				..Default::default()
			})
			.expect("dragon head created");
		self.kinds.insert(self.head, DragonBodyKind::DragonHead);
		let _ = self.world.create_joint(
			JointDesc::ball_socket(self.chest, self.head)
				.with_anchors(Vec3::new(1.55, 0.25, 0.0), Vec3::new(-0.85, 0.0, 0.0))
				.with_collide_connected(false),
		);

		let mut prev = self.chest;
		let mut prev_anchor = Vec3::new(-1.55, 0.0, 0.0);
		for i in 0..7 {
			let scale = fma(i as f32, -0.10, 1.0);
			let seg_pos = spawn - Vec3::new(fma(i as f32, 1.25, 2.2), 0.0, 0.0);
			if let Ok(seg) = self.world.create_body(BodyDesc {
				pose: Pose::from_position(seg_pos),
				shape: Shape::Box {
					half_extents: Vec3::new(0.58, 0.32 * scale, 0.38 * scale),
				},
				mass: (2.0 * scale).max(0.5),
				gravity_scale: 0.02,
				linear_damping: 0.72,
				angular_damping: 0.85,
				filter: CollisionFilter {
					layer: DRAGON_LAYER,
					mask: WORLD_LAYER,
				},
				..Default::default()
			}) {
				self.kinds.insert(seg, DragonBodyKind::DragonTail(i));
				let _ = self.world.create_joint(
					JointDesc::ball_socket(prev, seg)
						.with_anchors(prev_anchor, Vec3::new(0.58, 0.0, 0.0))
						.with_collide_connected(false),
				);
				prev = seg;
				prev_anchor = Vec3::new(-0.58, 0.0, 0.0);
				self.tail.push(seg);
			}
		}

		// Grand Medieval Citadel + Outpost Towers + Pine Trees
		self.spawn_citadel(26.0, 0.0);
		self.spawn_watchtower(8.0, -10.0);
		self.spawn_watchtower(10.0, 11.0);
		self.spawn_watchtower(46.0, -9.0);
		self.spawn_watchtower(46.0, 10.0);

		for (tx, tz) in [
			(-12.0_f32, -16.0_f32),
			(-6.0, 17.0),
			(2.0, -19.0),
			(18.0, 19.0),
			(34.0, -20.0),
			(54.0, 16.0),
			(58.0, -14.0),
			(-18.0, 14.0),
		] {
			self.spawn_tree(tx, tz);
		}

		self.rings = vec![
			(Vec3::new(-10.0, 17.0, 0.0), false),
			(Vec3::new(9.0, 14.5, -10.0), false),
			(Vec3::new(26.0, 15.0, 0.0), false),
			(Vec3::new(46.0, 14.5, 10.0), false),
			(Vec3::new(62.0, 18.0, 0.0), false),
		];
	}

	fn add_block(&mut self, pos: Vec3, half: Vec3, kind: DragonBodyKind, mass: f32) {
		if let Ok(h) = self.world.create_body(BodyDesc {
			pose: Pose::from_position(pos),
			shape: Shape::Box { half_extents: half },
			mass,
			friction: 0.65,
			restitution: 0.05,
			filter: CollisionFilter {
				layer: WORLD_LAYER,
				mask: u32::MAX,
			},
			..Default::default()
		}) {
			self.kinds.insert(h, kind);
		}
	}

	fn spawn_watchtower(&mut self, cx: f32, cz: f32) {
		let y0 = terrain_height(cx, cz);
		for z_off in [-1.6_f32, 1.6_f32] {
			self.add_block(Vec3::new(cx - 1.4, y0 + 1.6, cz + z_off), Vec3::new(0.45, 1.6, 0.55), DragonBodyKind::Stone, 18.0);
			self.add_block(Vec3::new(cx + 1.4, y0 + 1.6, cz + z_off), Vec3::new(0.45, 1.6, 0.55), DragonBodyKind::Stone, 18.0);
			self.add_block(Vec3::new(cx, y0 + 3.45, cz + z_off), Vec3::new(1.9, 0.25, 0.65), DragonBodyKind::Wood, 6.0);
		}
		self.add_block(Vec3::new(cx, y0 + 0.65, cz), Vec3::splat(0.65), DragonBodyKind::Tnt, 3.0);
		self.add_block(Vec3::new(cx - 1.0, y0 + 4.6, cz), Vec3::new(0.25, 0.9, 0.9), DragonBodyKind::Glass, 2.5);
		self.add_block(Vec3::new(cx + 1.0, y0 + 4.6, cz), Vec3::new(0.25, 0.9, 0.9), DragonBodyKind::Glass, 2.5);
		self.add_block(Vec3::new(cx, y0 + 5.75, cz), Vec3::new(1.45, 0.25, 1.2), DragonBodyKind::Wood, 4.5);
	}

	fn spawn_citadel(&mut self, cx: f32, cz: f32) {
		let y0 = terrain_height(cx, cz);
		// 4 corner stone bastions
		for (dx, dz) in [(-4.2_f32, -4.2_f32), (4.2, -4.2), (-4.2, 4.2), (4.2, 4.2)] {
			self.add_block(Vec3::new(cx + dx, y0 + 2.5, cz + dz), Vec3::new(1.1, 2.5, 1.1), DragonBodyKind::DarkStone, 42.0);
			self.add_block(Vec3::new(cx + dx, y0 + 5.4, cz + dz), Vec3::new(1.3, 0.4, 1.3), DragonBodyKind::Stone, 12.0);
		}
		// Central Keep with glass windows & TNT core
		self.add_block(Vec3::new(cx, y0 + 0.75, cz), Vec3::splat(0.75), DragonBodyKind::Tnt, 4.0);
		for z in [-1.8_f32, 1.8_f32] {
			self.add_block(Vec3::new(cx - 1.8, y0 + 1.8, cz + z), Vec3::new(0.45, 1.8, 0.6), DragonBodyKind::Stone, 20.0);
			self.add_block(Vec3::new(cx + 1.8, y0 + 1.8, cz + z), Vec3::new(0.45, 1.8, 0.6), DragonBodyKind::Stone, 20.0);
			self.add_block(Vec3::new(cx, y0 + 3.85, cz + z), Vec3::new(2.3, 0.28, 0.7), DragonBodyKind::Wood, 8.0);
		}
		self.add_block(Vec3::new(cx - 1.2, y0 + 5.1, cz), Vec3::new(0.28, 1.0, 1.3), DragonBodyKind::Glass, 3.0);
		self.add_block(Vec3::new(cx + 1.2, y0 + 5.1, cz), Vec3::new(0.28, 1.0, 1.3), DragonBodyKind::Glass, 3.0);
		self.add_block(Vec3::new(cx, y0 + 6.4, cz), Vec3::new(1.8, 0.3, 1.8), DragonBodyKind::Wood, 6.0);
	}

	fn spawn_tree(&mut self, tx: f32, tz: f32) {
		let y0 = terrain_height(tx, tz);
		self.add_block(Vec3::new(tx, y0 + 1.4, tz), Vec3::new(0.32, 1.4, 0.32), DragonBodyKind::TreeTrunk, 8.0);
		self.add_block(Vec3::new(tx, y0 + 3.4, tz), Vec3::new(1.4, 0.9, 1.4), DragonBodyKind::TreeLeaf, 3.5);
		self.add_block(Vec3::new(tx, y0 + 4.8, tz), Vec3::new(0.95, 0.75, 0.95), DragonBodyKind::TreeLeaf, 2.5);
	}

	fn spawn_fireball(&mut self, origin: Vec3, dir: Vec3, dragon_vel: Vec3) {
		// Small slight spread for natural flame-breath cone; never collides with dragon itself
		let s1 = ((self.step_counter as f32) * 1.7).sin() * 0.06;
		let s2 = ((self.step_counter as f32) * 2.3).cos() * 0.05;
		let breath_dir = (dir + Vec3::new(s1, s2 - 0.08, s1 - s2)).normalize_or_zero();
		if let Ok(h) = self.world.create_body(BodyDesc {
			pose: Pose::from_position(origin),
			shape: Shape::Sphere { radius: 0.42 },
			mass: 0.8,
			gravity_scale: -0.15,
			restitution: 0.05,
			use_ccd: true,
			filter: CollisionFilter {
				layer: FIRE_LAYER,
				mask: WORLD_LAYER,
			},
			..Default::default()
		}) {
			if let Ok(mut b) = self.world.body_mut(h) {
				let _ = b.set_linear_velocity(dragon_vel + breath_dir * 52.0);
			}
			self.kinds.insert(h, DragonBodyKind::Fireball);
			self.fireballs.insert(h, FireballInfo { ttl: 1.4 });
		}
	}

	fn detonate(&mut self, center: Vec3, radius: f32, impulse: f32) {
		let _ = self.world.apply_explosion(&ExplosionDesc {
			center,
			radius,
			impulse,
			upwards_lift: 0.5,
			falloff: ForceFalloff::Linear,
			..Default::default()
		});
		self.explosions.push(ExplosionRing {
			center,
			radius: 0.6,
			ttl: 0.4,
		});

		let mut to_fracture = Vec::new();
		let mut to_tnt = Vec::new();
		for (&h, &kind) in &self.kinds {
			if let Ok(view) = self.world.body(h) {
				let d = (view.pose.position - center).length();
				if d < radius {
					if kind == DragonBodyKind::Glass {
						to_fracture.push(h);
					} else if kind == DragonBodyKind::Tnt {
						to_tnt.push((h, view.pose.position));
					}
				}
			}
		}

		for h in to_fracture {
			self.kinds.remove(&h);
			let opts = FractureOptions {
				outward_impulse: 6.0,
				..Default::default()
			};
			if let Ok(Some(res)) = self.world.fracture_body(
				h,
				&VoronoiPattern::Uniform {
					cell_count: 6,
					seed: self.step_counter + 13,
				},
				opts,
			) {
				for shard in res.pieces {
					self.kinds.insert(shard.body, DragonBodyKind::Shard);
					self.fractured_meshes
						.insert(shard.body, Arc::new((shard.piece.mesh_vertices, shard.piece.mesh_indices)));
				}
				self.score += 120;
			} else {
				let _ = self.world.destroy_body(h);
			}
		}

		for (h, pos) in to_tnt {
			if self.kinds.remove(&h).is_some() {
				let _ = self.world.destroy_body(h);
				self.score += 250;
				self.detonate(pos, 10.0, 130.0);
			}
		}
	}

	pub fn step(&mut self, keys: DragonKeys, dt: f32) {
		if keys.left {
			self.yaw = fma(1.65, dt, self.yaw);
			self.bank = fma(2.4, dt, self.bank).min(0.55);
		} else if keys.right {
			self.yaw = fma(-1.65, dt, self.yaw);
			self.bank = fma(-2.4, dt, self.bank).max(-0.55);
		} else {
			self.bank *= fma(-5.0, dt, 1.0).max(0.0);
		}

		if keys.flap {
			self.pitch = fma(1.4, dt, self.pitch).min(0.65);
			self.wing_phase = fma(13.0, dt, self.wing_phase);
		} else if keys.dive {
			self.pitch = fma(-1.6, dt, self.pitch).max(-0.75);
			self.wing_phase = fma(4.0, dt, self.wing_phase);
		} else {
			self.pitch *= fma(-2.5, dt, 1.0).max(0.0);
			self.wing_phase = fma(6.5, dt, self.wing_phase);
		}

		let rot = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_z(self.pitch) * Quat::from_rotation_x(self.bank);
		let fwd = (rot * Vec3::X).normalize_or_zero();

		let mut chest_pos = Vec3::ZERO;
		let mut chest_vel = Vec3::ZERO;
		if let Ok(mut b) = self.world.body_mut(self.chest) {
			let mut v = b.linear_velocity();
			let target_speed = if keys.forward {
				30.0
			} else if keys.backward {
				8.0
			} else {
				18.0
			};
			let vert_vel = if keys.flap {
				15.0
			} else if keys.dive {
				-16.0
			} else {
				0.0
			};
			let desired = fwd * target_speed + Vec3::Y * vert_vel;
			v += (desired - v) * (5.5 * dt).min(1.0);
			let _ = b.set_pose(Pose::new(b.position(), rot));
			let _ = b.set_linear_velocity(v);
			b.wake();
			chest_pos = b.position();
			chest_vel = v;
		}

		// Gentle aerodynamic alignment on head & tail so they stream gracefully instead of kinking
		if let Ok(mut hb) = self.world.body_mut(self.head) {
			let desired_head = chest_pos + rot * Vec3::new(2.35, 0.35, 0.0);
			let hv = (desired_head - hb.position()) * 14.0;
			let _ = hb.set_linear_velocity(hv);
			let _ = hb.set_orientation(rot);
		}
		for (i, &seg) in self.tail.iter().enumerate() {
			if let Ok(mut sb) = self.world.body_mut(seg) {
				let sway = fma(i as f32, -0.55, self.wing_phase * 0.7).sin() * fma(i as f32, 0.06, 0.18);
				let target = chest_pos + rot * Vec3::new(-fma(i as f32, 1.15, 2.1), -0.05 * (i as f32), sway);
				let sv = (target - sb.position()) * 10.0;
				let _ = sb.set_linear_velocity(sv);
				let _ = sb.set_orientation(rot);
			}
		}

		self.is_breathing_fire = keys.fire_breath || self.fire_toggle;
		self.fire_cooldown = (self.fire_cooldown - dt).max(0.0);
		if self.is_breathing_fire && self.fire_cooldown <= 0.0 {
			self.fire_cooldown = 0.045;
			let mouth_pos = self
				.world
				.body(self.head)
				.map(|h| h.pose.position + fwd * 2.1)
				.unwrap_or(chest_pos + fwd * 4.0);
			self.spawn_fireball(mouth_pos, fwd, chest_vel);
		}

		self.world.step(dt);
		self.step_counter += 1;

		let mut hit_points = Vec::new();
		for ev in self.world.last_collision_events() {
			if let CollisionEvent::CollisionEnter { body_a, body_b, .. } = ev {
				for &fb in &[*body_a, *body_b] {
					if self.fireballs.contains_key(&fb)
						&& let Ok(view) = self.world.body(fb)
					{
						hit_points.push((fb, view.pose.position));
					}
				}
			}
		}
		for (fb, pos) in hit_points {
			if self.fireballs.remove(&fb).is_some() {
				self.kinds.remove(&fb);
				let _ = self.world.destroy_body(fb);
				self.score += 20;
				self.detonate(pos, 5.8, 70.0);
			}
		}

		let mut expired = Vec::new();
		for (&fb, info) in &mut self.fireballs {
			info.ttl -= dt;
			if info.ttl <= 0.0 {
				expired.push(fb);
			}
		}
		for fb in expired {
			self.fireballs.remove(&fb);
			self.kinds.remove(&fb);
			let _ = self.world.destroy_body(fb);
		}

		for ex in &mut self.explosions {
			ex.ttl -= dt;
			ex.radius = fma(22.0, dt, ex.radius);
		}
		self.explosions.retain(|ex| ex.ttl > 0.0);

		for (rpos, passed) in &mut self.rings {
			if !*passed && (*rpos - chest_pos).length() < 4.5 {
				*passed = true;
				self.score += 300;
			}
		}
	}

	#[must_use]
	pub fn to_render_frame(&self) -> DragonRenderFrame {
		let mut bodies = Vec::with_capacity(self.world.body_count());
		for view in self.world.iter_bodies() {
			let kind = self.kinds.get(&view.handle).copied().unwrap_or(DragonBodyKind::Stone);
			if matches!(kind, DragonBodyKind::Ground) {
				continue; // Rendered with our custom colored procedural valley mesh
			}
			bodies.push(RenderBody {
				pose: *view.pose,
				shape: view.collider.shape.clone(),
				rgba: kind.rgba(),
				kind,
				sliced_mesh: self.fractured_meshes.get(&view.handle).map(Arc::clone),
			});
		}

		let chest_pose = self
			.world
			.body(self.chest)
			.map(|b| *b.pose)
			.unwrap_or(Pose::IDENTITY);

		DragonRenderFrame {
			bodies,
			chest_pose,
			wing_phase: self.wing_phase,
			is_breathing_fire: self.is_breathing_fire,
			rings: self.rings.clone(),
			explosions: self.explosions.clone(),
		}
	}
}

pub fn spawn_physics_thread(
	keys_shared: Arc<Mutex<DragonKeys>>,
	cmd_rx: Receiver<DragonCommand>,
	ui_tx: Sender<DragonNotice>,
	latest_frame: Arc<Mutex<Arc<DragonRenderFrame>>>,
	render_signal: Arc<RenderSignal>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-dragon-sim".to_owned())
		.spawn(move || {
			let mut sim = DragonSimulation::new();
			let publish = |s: &DragonSimulation| {
				let frame = Arc::new(s.to_render_frame());
				if let Ok(mut g) = latest_frame.lock() {
					*g = frame;
				}
				render_signal.notify();
			};
			publish(&sim);

			let mut last_hud = Instant::now();
			loop {
				let mut should_exit = false;
				while let Ok(cmd) = cmd_rx.try_recv() {
					match cmd {
						DragonCommand::ResetWorld => sim.reset_world(),
						DragonCommand::ToggleFire => sim.fire_toggle = !sim.fire_toggle,
						DragonCommand::Shutdown => should_exit = true,
					}
				}
				if should_exit {
					break;
				}

				let keys = keys_shared.lock().map(|g| *g).unwrap_or_default();
				sim.step(keys, 1.0 / 60.0);
				publish(&sim);

				if last_hud.elapsed() >= Duration::from_millis(80) {
					last_hud = Instant::now();
					let (alt, spd) = sim
						.world
						.body(sim.chest)
						.map(|b| (b.pose.position.y, b.motion.linear_velocity.length() * 3.6))
						.unwrap_or((0.0, 0.0));
					let _ = ui_tx.send(DragonNotice::HudUpdate {
						speed_kmh: spd,
						altitude: alt,
						score: sim.score,
					});
					wake_ui();
				}

				thread::sleep(Duration::from_millis(16));
			}
		})
		.expect("failed to spawn baryon-dragon-sim thread")
}
