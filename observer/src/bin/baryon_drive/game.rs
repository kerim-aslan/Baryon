// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::renderer::{GameRenderFrame, RenderBody, RenderSignal, RenderWheel};
use crate::tracks::{
	BreakableKind, Checkpoint, PLAYER_LAYER, PROJECTILE_LAYER, PropStyle, RoadQuad, RoadStripe, TrackData, TrackKind,
	WORLD_LAYER, load_track,
};
use baryon::math::{Pose, Quat, Vec3};
use baryon::{
	BodyDesc, BodyHandle, CollisionFilter, ExplosionDesc, ForceFalloff, FractureOptions, PhysicsWorld,
	RadialForceFieldDesc, Shape, VehicleControl, VoronoiPattern, WheelCastMode,
};

pub type ShardMeshArc = Arc<(Vec<Vec3>, Vec<u32>)>;
use nimbus::ui::ToastKind;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const MAX_SHARDS: usize = 80;

#[derive(Debug, Clone, Copy, Default)]
pub struct DriveKeys {
	pub forward: bool,
	pub backward: bool,
	pub left: bool,
	pub right: bool,
	pub handbrake: bool,
	pub nitro: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CameraMode {
	#[default]
	Chase,
	Close,
	Hood,
	Orbit,
}

impl CameraMode {
	#[must_use]
	pub const fn next(self) -> Self {
		match self {
			Self::Chase => Self::Close,
			Self::Close => Self::Hood,
			Self::Hood => Self::Orbit,
			Self::Orbit => Self::Chase,
		}
	}

	#[must_use]
	pub const fn label(self) -> &'static str {
		match self {
			Self::Chase => "Chase",
			Self::Close => "Close",
			Self::Hood => "Hood",
			Self::Orbit => "Orbit",
		}
	}
}

pub enum GameCommand {
	SelectTrack(TrackKind),
	SetCastMode(WheelCastMode),
	FireCannon,
	TriggerShockwave,
	ToggleSlowMo,
	ToggleVortex,
	ResetCar,
	FlipCar,
	RestartTrack,
	TogglePause,
	Shutdown,
}

pub enum GameNotice {
	Toast {
		title: String,
		message: String,
		kind: ToastKind,
	},
	PauseChanged(bool),
	SlowMoChanged(bool),
	CameraChanged(CameraMode),
	TrackChanged,
}

#[derive(Clone)]
pub struct CommandSender {
	tx: Sender<GameCommand>,
}

impl CommandSender {
	#[must_use]
	pub const fn new(tx: Sender<GameCommand>) -> Self {
		Self { tx }
	}

	pub fn send(&self, cmd: GameCommand) {
		let _ = self.tx.send(cmd);
	}
}

#[derive(Debug, Clone, Copy)]
pub struct SkidSegment {
	pub a: Vec3,
	pub b: Vec3,
}

#[derive(Debug, Clone, Copy)]
pub enum VisualEffect {
	ShockwaveRing {
		center: Vec3,
		radius: f32,
		max_radius: f32,
		color: [u8; 3],
	},
	Tracer {
		a: Vec3,
		b: Vec3,
		ttl: f32,
		color: [u8; 3],
	},
}

#[derive(Debug, Clone, Copy)]
pub struct GameHudState {
	pub speed_kmh: f32,
	pub gear_label: &'static str,
	pub rpm_ratio: f32,
	pub nitro_ratio: f32,
	pub nitro_active: bool,
	pub braking: bool,
	pub reversing: bool,
	pub is_drifting: bool,
	pub lap: u32,
	pub checkpoint_idx: usize,
	pub total_checkpoints: usize,
	pub lap_time_s: f32,
	pub best_lap_s: Option<f32>,
	pub drift_combo: u32,
	pub total_drift_score: u32,
	pub chaos_score: u32,
	pub chaos_combo: u32,
	pub shattered_count: u32,
	pub slow_mo: bool,
	pub vortex_enabled: bool,
	pub cannon_ready: bool,
	pub blast_ready: bool,
	pub camera_shake: f32,
	pub grounded_wheels: usize,
	pub cast_mode_label: &'static str,
	pub track_name: &'static str,
	pub paused: bool,
}

pub struct GameSimulation {
	pub world: PhysicsWorld,
	pub track_kind: TrackKind,
	pub track: TrackData,
	pub cast_mode: WheelCastMode,
	pub smooth_steer: f32,
	pub nitro: f32,
	pub nitro_active: bool,
	pub braking: bool,
	pub reversing: bool,
	pub lap: u32,
	pub next_cp: usize,
	pub lap_time_s: f32,
	pub best_lap_s: Option<f32>,
	pub last_cp_pose: Pose,
	pub drift_combo: f32,
	pub drift_grace_s: f32,
	pub total_drift_score: u32,
	pub skid_marks: VecDeque<SkidSegment>,
	prev_contacts: [Option<Vec3>; 4],
	pub paused: bool,
	pub step_counter: u64,
	pub shard_meshes: BTreeMap<BodyHandle, ShardMeshArc>,
	pub shard_queue: VecDeque<BodyHandle>,
	pub cannonballs: VecDeque<(BodyHandle, f32)>,
	pub visual_effects: Vec<VisualEffect>,
	pub cannon_cooldown: f32,
	pub blast_cooldown: f32,
	pub slow_mo: bool,
	pub vortex_enabled: bool,
	pub camera_shake: f32,
	pub chaos_score: u32,
	pub chaos_combo: u32,
	pub chaos_combo_timer: f32,
	pub shattered_count: u32,
	road_quads_arc: Arc<Vec<RoadQuad>>,
	road_stripes_arc: Arc<Vec<RoadStripe>>,
	checkpoints_arc: Arc<Vec<Checkpoint>>,
	visual_zones_arc: Arc<Vec<(Pose, Vec3, [u8; 3])>>,
}

impl GameSimulation {
	#[must_use]
	pub fn new(track_kind: TrackKind) -> Self {
		let mut world = PhysicsWorld::new();
		let cast_mode = WheelCastMode::SphereSweep;
		let track = load_track(&mut world, track_kind, cast_mode);
		let last_cp_pose = track.spawn_pose;
		let road_quads_arc = Arc::new(track.road_quads.clone());
		let road_stripes_arc = Arc::new(track.road_stripes.clone());
		let checkpoints_arc = Arc::new(track.checkpoints.clone());
		let visual_zones_arc = Arc::new(track.zones.visual_zones.clone());

		Self {
			world,
			track_kind,
			track,
			cast_mode,
			smooth_steer: 0.0,
			nitro: 100.0,
			nitro_active: false,
			braking: false,
			reversing: false,
			lap: 1,
			next_cp: 0,
			lap_time_s: 0.0,
			best_lap_s: None,
			last_cp_pose,
			drift_combo: 0.0,
			drift_grace_s: 0.0,
			total_drift_score: 0,
			skid_marks: VecDeque::with_capacity(400),
			prev_contacts: [None; 4],
			paused: false,
			step_counter: 0,
			shard_meshes: BTreeMap::new(),
			shard_queue: VecDeque::with_capacity(MAX_SHARDS + 8),
			cannonballs: VecDeque::with_capacity(16),
			visual_effects: Vec::with_capacity(16),
			cannon_cooldown: 0.0,
			blast_cooldown: 0.0,
			slow_mo: false,
			vortex_enabled: true,
			camera_shake: 0.0,
			chaos_score: 0,
			chaos_combo: 1,
			chaos_combo_timer: 0.0,
			shattered_count: 0,
			road_quads_arc,
			road_stripes_arc,
			checkpoints_arc,
			visual_zones_arc,
		}
	}

	pub fn load_track(&mut self, track_kind: TrackKind) {
		self.track_kind = track_kind;
		self.track = load_track(&mut self.world, track_kind, self.cast_mode);
		self.road_quads_arc = Arc::new(self.track.road_quads.clone());
		self.road_stripes_arc = Arc::new(self.track.road_stripes.clone());
		self.checkpoints_arc = Arc::new(self.track.checkpoints.clone());
		self.visual_zones_arc = Arc::new(self.track.zones.visual_zones.clone());
		self.smooth_steer = 0.0;
		self.nitro = 100.0;
		self.nitro_active = false;
		self.braking = false;
		self.reversing = false;
		self.lap = 1;
		self.next_cp = 0;
		self.lap_time_s = 0.0;
		self.best_lap_s = None;
		self.last_cp_pose = self.track.spawn_pose;
		self.drift_combo = 0.0;
		self.drift_grace_s = 0.0;
		self.total_drift_score = 0;
		self.skid_marks.clear();
		self.prev_contacts = [None; 4];
		self.step_counter = 0;
		self.shard_meshes.clear();
		self.shard_queue.clear();
		self.cannonballs.clear();
		self.visual_effects.clear();
		self.cannon_cooldown = 0.0;
		self.blast_cooldown = 0.0;
		self.camera_shake = 0.0;
		self.chaos_score = 0;
		self.chaos_combo = 1;
		self.chaos_combo_timer = 0.0;
		self.shattered_count = 0;
	}

	pub fn set_cast_mode(&mut self, mode: WheelCastMode) {
		self.cast_mode = mode;
		self.track.vehicle.set_wheel_cast_mode(mode);
	}

	pub fn respawn_car(&mut self) {
		let pose = Pose::new(
			self.last_cp_pose.position + Vec3::Y * 0.8,
			self.last_cp_pose.orientation,
		);
		if let Ok(mut b) = self.world.body_mut(self.track.vehicle.chassis()) {
			let _ = b.set_pose(pose);
			let _ = b.set_linear_velocity(Vec3::ZERO);
			let _ = b.set_angular_velocity(Vec3::ZERO);
		}
		self.prev_contacts = [None; 4];
		self.drift_combo = 0.0;
		self.drift_grace_s = 0.0;
	}

	pub fn flip_car_upright(&mut self) {
		let chassis = self.track.vehicle.chassis();
		if let Ok(v) = self.world.body(chassis) {
			let pos = v.pose.position + Vec3::Y * 1.0;
			let fwd = v.pose.transform_vector(self.track.vehicle.local_forward());
			let flat = Vec3::new(fwd.x, 0.0, fwd.z).normalize_or_zero();
			let orient = if flat.length_squared() > 1e-6 {
				Quat::from_rotation_y((-flat.z).atan2(flat.x))
			} else {
				Quat::IDENTITY
			};
			if let Ok(mut b) = self.world.body_mut(chassis) {
				let _ = b.set_pose(Pose::new(pos, orient));
				let _ = b.set_angular_velocity(Vec3::ZERO);
			}
		}
		self.prev_contacts = [None; 4];
	}

	fn award_chaos(&mut self, base_points: u32) {
		self.chaos_score = self.chaos_score.saturating_add(base_points * self.chaos_combo);
		self.chaos_combo = (self.chaos_combo + 1).min(12);
		self.chaos_combo_timer = 4.0;
	}

	pub fn fire_cannon(&mut self) -> bool {
		if self.cannon_cooldown > 0.0 {
			return false;
		}
		let Ok(chassis) = self.world.body(self.track.vehicle.chassis()) else {
			return false;
		};
		let fwd = chassis.pose.transform_vector(self.track.vehicle.local_forward());
		let up = chassis.pose.transform_vector(self.track.vehicle.local_up());
		let muzzle = chassis.pose.position + fwd * 3.0 + up * 0.95;
		let vel = chassis.motion.linear_velocity + fwd * 115.0 + up * 2.0;

		if let Ok(shell) = self.world.create_body(BodyDesc {
			pose: Pose::from_position(muzzle),
			shape: Shape::Sphere { radius: 0.28 },
			mass: 14.0,
			linear_velocity: vel,
			use_ccd: true,
			gravity_scale: 0.4,
			filter: CollisionFilter {
				layer: PROJECTILE_LAYER,
				mask: !PLAYER_LAYER,
			},
			..Default::default()
		}) {
			self.track.prop_styles.insert(shell, PropStyle::Cannonball);
			self.cannonballs.push_back((shell, 3.5));
			self.cannon_cooldown = 0.4;
			self.camera_shake = self.camera_shake.max(0.32);
			self.visual_effects.push(VisualEffect::Tracer {
				a: muzzle,
				b: muzzle + fwd * 4.5,
				ttl: 0.14,
				color: [255, 210, 80],
			});
			return true;
		}
		false
	}

	pub fn trigger_shockwave(&mut self) -> usize {
		if self.blast_cooldown > 0.0 {
			return 0;
		}
		let Ok(chassis) = self.world.body(self.track.vehicle.chassis()) else {
			return 0;
		};
		let center = chassis.pose.position;
		let hit_count = self
			.world
			.apply_explosion(&ExplosionDesc {
				center,
				radius: 18.0,
				impulse: 165.0,
				upwards_lift: 2.2,
				falloff: ForceFalloff::Linear,
				layer_mask: WORLD_LAYER,
				occlusion_mask: 0,
			})
			.map_or(0, |v| v.len());

		self.blast_cooldown = 2.0;
		self.camera_shake = self.camera_shake.max(0.75);
		self.visual_effects.push(VisualEffect::ShockwaveRing {
			center: center + Vec3::Y * 0.2,
			radius: 1.5,
			max_radius: 18.0,
			color: [85, 235, 255],
		});
		if hit_count > 0 {
			self.award_chaos((hit_count as u32) * 120);
		}
		hit_count
	}

	fn shatter_body(&mut self, handle: BodyHandle, kind: BreakableKind, impact_point: Vec3, push_dir: Vec3) {
		self.track.breakable_bodies.remove(&handle);
		let (cell_count, outward_impulse, shard_style, points) = match kind {
			BreakableKind::Glass => (12_usize, 5.5_f32, PropStyle::GlassShard, 400_u32),
			BreakableKind::Concrete => (8, 4.5, PropStyle::ConcreteShard, 800),
			BreakableKind::CoreMonolith => (14, 7.5, PropStyle::GoldShard, 1500),
		};

		let pattern = VoronoiPattern::ImpactClustered {
			impact_point,
			cell_count,
			concentration: 3.0,
			seed: self.step_counter + u64::from(self.shattered_count),
		};
		let opts = FractureOptions {
			outward_impulse,
			..FractureOptions::default()
		};

		if let Ok(Some(res)) = self.world.fracture_body(handle, &pattern, opts) {
			self.track.prop_styles.remove(&handle);
			self.shard_meshes.remove(&handle);
			self.shattered_count += 1;
			self.award_chaos(points);
			self.camera_shake = self.camera_shake.max(0.42);

			for fp in res.pieces {
				if let Ok(mut shard) = self.world.body_mut(fp.body) {
					let dist = (shard.pose().position - impact_point).length();
					let falloff = 1.0 / (dist * dist).mul_add(2.0, 1.0);
					let _ = shard.apply_linear_impulse(push_dir * (18.0 * falloff));
					shard.set_filter(CollisionFilter {
						layer: WORLD_LAYER,
						mask: u32::MAX,
					});
				}
				self.track.prop_styles.insert(fp.body, shard_style);
				self.shard_meshes
					.insert(fp.body, Arc::new((fp.piece.mesh_vertices, fp.piece.mesh_indices)));
				self.shard_queue.push_back(fp.body);
			}

			while self.shard_queue.len() > MAX_SHARDS {
				if let Some(old) = self.shard_queue.pop_front() {
					let _ = self.world.destroy_body(old);
					self.shard_meshes.remove(&old);
					self.track.prop_styles.remove(&old);
				}
			}
		}
	}

	pub fn step_fixed(&mut self, keys: DriveKeys, dt: f32) -> Option<GameNotice> {
		self.step_counter += 1;
		self.lap_time_s += dt;
		self.cannon_cooldown = (self.cannon_cooldown - dt).max(0.0);
		self.blast_cooldown = (self.blast_cooldown - dt).max(0.0);
		self.camera_shake *= (-5.5 * dt).exp();
		if self.camera_shake < 0.01 {
			self.camera_shake = 0.0;
		}
		if self.chaos_combo > 1 {
			self.chaos_combo_timer -= dt;
			if self.chaos_combo_timer <= 0.0 {
				self.chaos_combo = 1;
			}
		}

		// Update active visual effects
		let mut next_fx = Vec::with_capacity(self.visual_effects.len());
		for fx in self.visual_effects.drain(..) {
			match fx {
				VisualEffect::ShockwaveRing {
					center,
					radius,
					max_radius,
					color,
				} => {
					let next_r = (max_radius * 2.8).mul_add(dt, radius);
					if next_r < max_radius {
						next_fx.push(VisualEffect::ShockwaveRing {
							center,
							radius: next_r,
							max_radius,
							color,
						});
					}
				}
				VisualEffect::Tracer { a, b, ttl, color } => {
					let rem = ttl - dt;
					if rem > 0.0 {
						next_fx.push(VisualEffect::Tracer { a, b, ttl: rem, color });
					}
				}
			}
		}
		self.visual_effects = next_fx;

		// Expire old cannonballs
		let mut i = 0_usize;
		while i < self.cannonballs.len() {
			self.cannonballs[i].1 -= dt;
			if self.cannonballs[i].1 <= 0.0 {
				let (h, _) = self.cannonballs.remove(i).unwrap();
				let _ = self.world.destroy_body(h);
				self.track.prop_styles.remove(&h);
			} else {
				i += 1;
			}
		}

		// Smooth speed-sensitive steering
		let raw_steer = (i32::from(keys.left) - i32::from(keys.right)) as f32;
		let rate = if raw_steer.abs() > 0.05 { 6.5 } else { 9.0 };
		let delta = raw_steer - self.smooth_steer;
		let max_step = rate * dt;
		if delta.abs() <= max_step {
			self.smooth_steer = raw_steer;
		} else {
			self.smooth_steer = delta.signum().mul_add(max_step, self.smooth_steer);
		}

		let fwd_speed = self.track.vehicle.forward_speed();
		let speed_abs = fwd_speed.abs();
		let speed_factor = (speed_abs * 0.032).mul_add(speed_abs * 0.032, 1.0);
		let steer_scaled = self.smooth_steer * (1.0 / speed_factor).clamp(0.42, 1.0);

		let mut throttle = 0.0_f32;
		let mut brake = 0.0_f32;
		self.braking = false;
		self.reversing = false;

		if keys.backward && fwd_speed > 0.8 {
			brake = 1.0;
			self.braking = true;
		} else if keys.backward {
			throttle = -1.0;
			self.reversing = true;
		} else if keys.forward {
			throttle = 1.0;
		}

		let handbrake = if keys.handbrake { 1.0 } else { 0.0 };
		if keys.handbrake {
			self.braking = true;
		}

		self.track.vehicle.set_control(VehicleControl {
			throttle,
			brake,
			handbrake,
			steer: steer_scaled,
		});

		// Nitro boost
		self.nitro_active = false;
		if keys.nitro && self.nitro > 2.0 && !keys.backward {
			let chassis = self.track.vehicle.chassis();
			if let Ok(v) = self.world.body(chassis) {
				let fwd_w = v.pose.transform_vector(self.track.vehicle.local_forward());
				if let Ok(mut b) = self.world.body_mut(chassis) {
					let _ = b.apply_force(fwd_w * 7_800.0);
				}
			}
			self.nitro = (30.0_f32).mul_add(-dt, self.nitro).max(0.0);
			self.nitro_active = true;
		}

		// Arena physics force fields & buoyancy
		if let Some(fluid) = self.track.zones.water_fluid.as_ref() {
			let _ = self.world.apply_buoyancy(fluid);
		}
		if let Some(zg) = self.track.zones.zero_g_zone.as_ref() {
			let _ = self.world.apply_gravity_zone(zg);
		}
		if let Some(mut wind) = self.track.zones.wind_zone {
			wind.time = self.step_counter as f32 * dt;
			let _ = self.world.apply_wind_field(&wind);
		}
		if self.vortex_enabled
			&& let Some(vc) = self.track.zones.vortex_center
		{
			let _ = self.world.apply_radial_force_field(&RadialForceFieldDesc {
				center: vc,
				radius: 14.0,
				strength: -26.0,
				falloff: ForceFalloff::Linear,
				acceleration_mode: true,
				layer_mask: WORLD_LAYER,
			});
		}

		let _ = self.track.vehicle.step(&mut self.world, dt);
		self.world.step(dt);

		// Post-step cannonball detonations & Voronoi impact shattering
		let mut detonations: Vec<(BodyHandle, Vec3, Option<BodyHandle>)> = Vec::new();
		let mut shatter_queue: Vec<(BodyHandle, BreakableKind, Vec3, Vec3)> = Vec::new();

		for ev in self.world.last_contact_impulse_events() {
			// 1) Check cannonball hit
			let shell_hit = if self.cannonballs.iter().any(|&(h, _)| h == ev.body_a) {
				Some((ev.body_a, ev.body_b))
			} else if self.cannonballs.iter().any(|&(h, _)| h == ev.body_b) {
				Some((ev.body_b, ev.body_a))
			} else {
				None
			};
			if let Some((shell, other)) = shell_hit {
				if !detonations.iter().any(|&(s, _, _)| s == shell) {
					detonations.push((shell, ev.impact_point, Some(other)));
				}
				continue;
			}

			// 2) Check direct impact shatter on breakable walls
			for h in [ev.body_a, ev.body_b] {
				if let Some(&kind) = self.track.breakable_bodies.get(&h) {
					let threshold = match kind {
						BreakableKind::Glass => 110.0,
						BreakableKind::CoreMonolith => 380.0,
						BreakableKind::Concrete => 580.0,
					};
					if ev.total_normal_impulse >= threshold && !shatter_queue.iter().any(|&(bh, _, _, _)| bh == h) {
						let push_dir = if h == ev.body_a { -ev.normal } else { ev.normal };
						shatter_queue.push((h, kind, ev.impact_point, push_dir));
					}
				}
			}
		}

		for (shell, impact_pt, direct_target) in detonations {
			self.cannonballs.retain(|&(h, _)| h != shell);
			let _ = self.world.destroy_body(shell);
			self.track.prop_styles.remove(&shell);

			if let Some(target) = direct_target
				&& let Some(&kind) = self.track.breakable_bodies.get(&target)
			{
				let dir = self
					.world
					.body(target)
					.map_or(Vec3::X, |v| (v.pose.position - impact_pt).normalize_or_zero());
				shatter_queue.push((target, kind, impact_pt, dir));
			}

			let _ = self.world.apply_explosion(&ExplosionDesc {
				center: impact_pt,
				radius: 11.0,
				impulse: 55.0,
				upwards_lift: 1.5,
				falloff: ForceFalloff::Linear,
				layer_mask: WORLD_LAYER,
				occlusion_mask: 0,
			});
			self.visual_effects.push(VisualEffect::ShockwaveRing {
				center: impact_pt,
				radius: 0.8,
				max_radius: 11.0,
				color: [255, 165, 55],
			});
			self.camera_shake = self.camera_shake.max(0.55);
			self.award_chaos(150);
		}

		for (h, kind, pt, dir) in shatter_queue {
			if self.track.breakable_bodies.contains_key(&h) {
				self.shatter_body(h, kind, pt, dir);
			}
		}

		// Skid marks & drift combo scoring
		let mut max_skid = 0.0_f32;
		let mut max_slip = 0.0_f32;
		for (i, ws) in self.track.vehicle.wheel_states().iter().take(4).enumerate() {
			if ws.is_grounded {
				max_skid = max_skid.max(ws.skid_intensity);
				max_slip = max_slip.max(ws.slip_angle.abs());
				if ws.skid_intensity > 0.65 {
					if let Some(prev) = self.prev_contacts[i] {
						let dist = prev.distance(ws.contact_point);
						if (0.15..=3.5).contains(&dist) {
							if self.skid_marks.len() >= 360 {
								self.skid_marks.pop_front();
							}
							self.skid_marks.push_back(SkidSegment {
								a: prev + Vec3::Y * 0.03,
								b: ws.contact_point + Vec3::Y * 0.03,
							});
							self.prev_contacts[i] = Some(ws.contact_point);
						}
					} else {
						self.prev_contacts[i] = Some(ws.contact_point);
					}
				} else {
					self.prev_contacts[i] = None;
				}
			} else {
				self.prev_contacts[i] = None;
			}
		}

		let is_drifting =
			self.track.vehicle.grounded_wheels() >= 2 && speed_abs > 6.5 && (max_slip > 0.22 || max_skid > 0.72);
		if is_drifting {
			self.drift_combo = (speed_abs * max_slip.max(0.25) * 28.0).mul_add(dt, self.drift_combo);
			self.drift_grace_s = 0.65;
		} else if self.drift_combo > 0.0 {
			self.drift_grace_s -= dt;
			if self.drift_grace_s <= 0.0 {
				if self.drift_combo >= 25.0 {
					self.total_drift_score += self.drift_combo as u32;
				}
				self.drift_combo = 0.0;
			}
		}

		if !self.nitro_active {
			let regen: f32 = if is_drifting { 15.5 } else { 8.5 };
			self.nitro = regen.mul_add(dt, self.nitro).min(100.0);
		}

		// Checkpoint & lap progression
		let mut notice = None;
		if !self.track.checkpoints.is_empty()
			&& let Ok(v) = self.world.body(self.track.vehicle.chassis())
		{
			let cp = self.track.checkpoints[self.next_cp];
			let flat_car = Vec3::new(v.pose.position.x, 0.0, v.pose.position.z);
			let flat_cp = Vec3::new(cp.position.x, 0.0, cp.position.z);
			let dy = (v.pose.position.y - cp.position.y).abs();
			if flat_car.distance(flat_cp) < cp.half_width + 2.5 && dy < cp.height + 3.0 {
				let yaw_flat = Vec3::new(cp.forward.x, 0.0, cp.forward.z).normalize_or_zero();
				let orient = if yaw_flat.length_squared() > 1e-6 {
					Quat::from_rotation_y((-yaw_flat.z).atan2(yaw_flat.x))
				} else {
					Quat::IDENTITY
				};
				self.last_cp_pose = Pose::new(cp.position + Vec3::Y * 1.0, orient);
				let prev_idx = self.next_cp;
				self.next_cp = (self.next_cp + 1) % self.track.checkpoints.len();

				if prev_idx + 1 == self.track.checkpoints.len() {
					let finished_time = self.lap_time_s;
					let is_best = self.best_lap_s.is_none_or(|b| finished_time < b);
					if is_best {
						self.best_lap_s = Some(finished_time);
					}
					self.lap += 1;
					self.lap_time_s = 0.0;
					notice = Some(GameNotice::Toast {
						title: format!("Lap {} Complete!", self.lap - 1),
						message: format!(
							"Time: {:.1}s{}",
							finished_time,
							if is_best { " (New Best!)" } else { "" }
						),
						kind: ToastKind::Success,
					});
				}
			}
		}

		notice
	}

	#[must_use]
	pub fn hud_state(&self) -> GameHudState {
		let fwd = self.track.vehicle.forward_speed();
		let speed_kmh = fwd.abs() * 3.6;
		let (gear_label, rpm_ratio) = if fwd < -0.5 {
			("R", (speed_kmh / 65.0).clamp(0.18, 0.95))
		} else if speed_kmh < 2.0 {
			("N", 0.14)
		} else if speed_kmh < 35.0 {
			("1", ((speed_kmh - 2.0) / 33.0).mul_add(0.65, 0.30))
		} else if speed_kmh < 70.0 {
			("2", ((speed_kmh - 35.0) / 35.0).mul_add(0.62, 0.34))
		} else if speed_kmh < 110.0 {
			("3", ((speed_kmh - 70.0) / 40.0).mul_add(0.60, 0.36))
		} else if speed_kmh < 150.0 {
			("4", ((speed_kmh - 110.0) / 40.0).mul_add(0.58, 0.38))
		} else {
			("5", ((speed_kmh - 150.0) / 50.0).mul_add(0.55, 0.42).clamp(0.4, 1.0))
		};

		let cast_mode_label = match self.cast_mode {
			WheelCastMode::Raycast => "Raycast",
			WheelCastMode::SphereSweep => "SphereSweep",
		};

		GameHudState {
			speed_kmh,
			gear_label,
			rpm_ratio,
			nitro_ratio: (self.nitro / 100.0).clamp(0.0, 1.0),
			nitro_active: self.nitro_active,
			braking: self.braking,
			reversing: self.reversing,
			is_drifting: self.drift_combo >= 1.0,
			lap: self.lap,
			checkpoint_idx: self.next_cp,
			total_checkpoints: self.track.checkpoints.len(),
			lap_time_s: self.lap_time_s,
			best_lap_s: self.best_lap_s,
			drift_combo: self.drift_combo as u32,
			total_drift_score: self.total_drift_score,
			chaos_score: self.chaos_score,
			chaos_combo: self.chaos_combo,
			shattered_count: self.shattered_count,
			slow_mo: self.slow_mo,
			vortex_enabled: self.vortex_enabled,
			cannon_ready: self.cannon_cooldown <= 0.0,
			blast_ready: self.blast_cooldown <= 0.0,
			camera_shake: self.camera_shake,
			grounded_wheels: self.track.vehicle.grounded_wheels(),
			cast_mode_label,
			track_name: self.track_kind.short_name(),
			paused: self.paused,
		}
	}

	#[must_use]
	pub fn build_render_frame(&self) -> GameRenderFrame {
		let chassis_handle = self.track.vehicle.chassis();
		let mut player_pose = self.track.spawn_pose;
		let mut player_forward = Vec3::X;
		let mut player_velocity = Vec3::ZERO;
		let mut bodies = Vec::with_capacity(self.world.body_count());

		for view in self.world.iter_bodies() {
			if view.handle == chassis_handle {
				player_pose = *view.pose;
				player_forward = view.pose.transform_vector(self.track.vehicle.local_forward());
				player_velocity = view.motion.linear_velocity;
				continue;
			}
			let style = self
				.track
				.prop_styles
				.get(&view.handle)
				.copied()
				.unwrap_or(PropStyle::Crate);
			if style == PropStyle::Ground {
				continue;
			}
			bodies.push(RenderBody {
				pose: *view.pose,
				shape: view.collider.shape.clone(),
				style,
				sliced_mesh: self.shard_meshes.get(&view.handle).cloned(),
			});
		}

		let wheels = self
			.track
			.vehicle
			.wheels()
			.iter()
			.zip(self.track.vehicle.wheel_states().iter())
			.map(|(wd, ws)| RenderWheel {
				hardpoint: ws.hardpoint_world,
				wheel_center: ws.wheel_center_world,
				wheel_pose: ws.wheel_pose,
				radius: wd.radius,
				width: wd.width,
				compression_ratio: ws.compression_ratio,
				skid_intensity: ws.skid_intensity,
			})
			.collect();

		GameRenderFrame {
			bodies,
			player_pose,
			player_forward,
			player_velocity,
			wheels,
			road_quads: Arc::clone(&self.road_quads_arc),
			road_stripes: Arc::clone(&self.road_stripes_arc),
			checkpoints: Arc::clone(&self.checkpoints_arc),
			visual_zones: Arc::clone(&self.visual_zones_arc),
			visual_effects: self.visual_effects.clone(),
			active_cp: self.next_cp,
			skid_marks: self.skid_marks.iter().copied().collect(),
			world_bounds: self.track.world_bounds,
			step_counter: self.step_counter,
			hud: self.hud_state(),
		}
	}
}

pub fn spawn_game_thread(
	cmd_rx: Receiver<GameCommand>,
	ui_tx: Sender<GameNotice>,
	drive_keys: Arc<Mutex<DriveKeys>>,
	latest_frame: Arc<Mutex<Arc<GameRenderFrame>>>,
	sim_gen: Arc<AtomicU64>,
	render_signal: Arc<RenderSignal>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-drive-sim".to_owned())
		.spawn(move || {
			let mut sim = GameSimulation::new(TrackKind::ChaosArena);

			let send_notice = |notice: GameNotice| {
				let _ = ui_tx.send(notice);
				wake_ui();
			};
			let publish = |s: &GameSimulation| {
				let frame = Arc::new(s.build_render_frame());
				if let Ok(mut guard) = latest_frame.lock() {
					*guard = frame;
				}
				sim_gen.fetch_add(1, Ordering::Release);
				render_signal.notify();
			};

			publish(&sim);
			let mut last_tick = Instant::now();
			let fixed_dt = sim.world.settings().fixed_time_step;
			let mut accum = 0.0_f32;
			let target_frame = Duration::from_micros(16_667);

			loop {
				let mut should_exit = false;
				let mut mutated = false;

				let first_cmd = if sim.paused {
					match cmd_rx.recv_timeout(Duration::from_millis(16)) {
						Ok(c) => Some(c),
						Err(mpsc::RecvTimeoutError::Timeout) => None,
						Err(mpsc::RecvTimeoutError::Disconnected) => {
							should_exit = true;
							None
						}
					}
				} else {
					match cmd_rx.try_recv() {
						Ok(c) => Some(c),
						Err(mpsc::TryRecvError::Empty) => None,
						Err(mpsc::TryRecvError::Disconnected) => {
							should_exit = true;
							None
						}
					}
				};

				let mut pending = Vec::new();
				if let Some(c) = first_cmd {
					pending.push(c);
				}
				while let Ok(c) = cmd_rx.try_recv() {
					pending.push(c);
				}

				for cmd in pending {
					match cmd {
						GameCommand::SelectTrack(kind) => {
							sim.load_track(kind);
							accum = 0.0;
							last_tick = Instant::now();
							send_notice(GameNotice::TrackChanged);
							send_notice(GameNotice::Toast {
								title: kind.short_name().to_owned(),
								message: kind.name().to_owned(),
								kind: ToastKind::Info,
							});
							mutated = true;
						}
						GameCommand::SetCastMode(mode) => {
							sim.set_cast_mode(mode);
							mutated = true;
						}
						GameCommand::FireCannon => {
							if sim.fire_cannon() {
								mutated = true;
							}
						}
						GameCommand::TriggerShockwave => {
							let hits = sim.trigger_shockwave();
							if hits > 0 {
								send_notice(GameNotice::Toast {
									title: "EMP SHOCKWAVE!".to_owned(),
									message: format!("Blasted {hits} physics objects!"),
									kind: ToastKind::Info,
								});
							}
							mutated = true;
						}
						GameCommand::ToggleSlowMo => {
							sim.slow_mo = !sim.slow_mo;
							send_notice(GameNotice::SlowMoChanged(sim.slow_mo));
							mutated = true;
						}
						GameCommand::ToggleVortex => {
							sim.vortex_enabled = !sim.vortex_enabled;
							send_notice(GameNotice::Toast {
								title: "Gravity Vortex".to_owned(),
								message: if sim.vortex_enabled { "ENABLED" } else { "DISABLED" }.to_owned(),
								kind: ToastKind::Info,
							});
							mutated = true;
						}
						GameCommand::ResetCar => {
							sim.respawn_car();
							mutated = true;
						}
						GameCommand::FlipCar => {
							sim.flip_car_upright();
							mutated = true;
						}
						GameCommand::RestartTrack => {
							let kind = sim.track_kind;
							sim.load_track(kind);
							accum = 0.0;
							last_tick = Instant::now();
							mutated = true;
						}
						GameCommand::TogglePause => {
							sim.paused = !sim.paused;
							last_tick = Instant::now();
							send_notice(GameNotice::PauseChanged(sim.paused));
							mutated = true;
						}
						GameCommand::Shutdown => {
							should_exit = true;
						}
					}
				}

				if should_exit {
					break;
				}

				if !sim.paused {
					let now = Instant::now();
					let raw_dt = (now - last_tick).as_secs_f32().clamp(0.0, 0.05);
					if raw_dt >= 0.004 {
						last_tick = now;
						let time_scale = if sim.slow_mo { 0.30 } else { 1.0 };
						accum = raw_dt.mul_add(time_scale, accum);
						let keys = drive_keys.lock().map_or_else(|_| DriveKeys::default(), |g| *g);
						let mut sub = 0_usize;
						while accum >= fixed_dt && sub < 4 {
							accum -= fixed_dt;
							sub += 1;
							if let Some(notice) = sim.step_fixed(keys, fixed_dt) {
								send_notice(notice);
							}
							mutated = true;
						}
						if sub == 4 {
							accum = 0.0;
						}
					}
				}

				if mutated {
					publish(&sim);
				}

				if !sim.paused {
					let elapsed = last_tick.elapsed();
					if elapsed < target_frame {
						thread::sleep((target_frame - elapsed).min(Duration::from_millis(4)));
					} else {
						thread::sleep(Duration::from_millis(2));
					}
				}
			}
		})
		.expect("Failed to spawn baryon-drive-sim thread")
}
