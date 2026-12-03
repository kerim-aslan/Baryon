// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::city::{
	BreakableKind, CarStyle, CityData, NpcRole, PLAYER_LAYER, PROJECTILE_LAYER, PropStyle, RoadQuad, RoadStripe,
	VEHICLE_LAYER, WORLD_LAYER, build_city,
};
use crate::renderer::{CityRenderFrame, RenderBody, RenderCar, RenderHumanoid, RenderSignal, RenderWheel};
use baryon::math::{Pose, Vec3, try_normalize_vec3};
use baryon::{
	BodyDesc, BodyHandle, CollisionFilter, ExplosionDesc, ForceFalloff, FractureOptions, PhysicsWorld, QueryFilter,
	Shape, VehicleControl, VoronoiPattern,
};
use nimbus::ui::ToastKind;
use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::TAU;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const MAX_SHARDS: usize = 64;

pub type ShardMeshArc = Arc<(Vec<Vec3>, Vec<u32>)>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeaponKind {
	#[default]
	Pistol,
	Smg,
	Rpg,
}

impl WeaponKind {
	#[must_use]
	pub const fn label(self) -> &'static str {
		match self {
			Self::Pistol => "Pistol",
			Self::Smg => "SMG",
			Self::Rpg => "RPG-7",
		}
	}

	#[must_use]
	pub const fn fire_interval(self) -> f32 {
		match self {
			Self::Pistol => 0.24,
			Self::Smg => 0.09,
			Self::Rpg => 0.75,
		}
	}

	#[must_use]
	pub const fn damage(self) -> f32 {
		match self {
			Self::Pistol => 35.0,
			Self::Smg => 20.0,
			Self::Rpg => 120.0,
		}
	}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlayerMode {
	#[default]
	OnFoot,
	Driving(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CameraMode {
	#[default]
	ThirdPerson,
	Close,
	FirstPerson,
}

impl CameraMode {
	#[must_use]
	pub const fn next(self) -> Self {
		match self {
			Self::ThirdPerson => Self::Close,
			Self::Close => Self::FirstPerson,
			Self::FirstPerson => Self::ThirdPerson,
		}
	}

	#[must_use]
	pub const fn label(self) -> &'static str {
		match self {
			Self::ThirdPerson => "3rd Person",
			Self::Close => "Close",
			Self::FirstPerson => "1st Person",
		}
	}
}

/// Computes `(eye, target, aim_ray_start, fov_deg)` so the center crosshair in renderer
/// and the raycast origin/direction in simulation are mathematically identical.
#[must_use]
pub fn compute_on_foot_camera(
	mode: CameraMode,
	focus_pos: Vec3,
	cam_yaw: f32,
	cam_pitch: f32,
) -> (Vec3, Vec3, Vec3, f32) {
	let cp = cam_pitch.cos();
	let look_dir = Vec3::new(cam_yaw.cos() * cp, -cam_pitch.sin(), cam_yaw.sin() * cp).normalize_or_zero();
	let right = Vec3::new(-cam_yaw.sin(), 0.0, cam_yaw.cos());
	match mode {
		CameraMode::ThirdPerson => {
			let pivot = focus_pos + Vec3::Y * 0.9 + right * 0.55;
			let eye = pivot - look_dir * 4.8;
			(eye, eye + look_dir * 20.0, pivot, 56.0)
		}
		CameraMode::Close => {
			let pivot = focus_pos + Vec3::Y * 0.8 + right * 0.45;
			let eye = pivot - look_dir * 2.8;
			(eye, eye + look_dir * 20.0, pivot, 60.0)
		}
		CameraMode::FirstPerson => {
			let eye = focus_pos + Vec3::Y * 0.65;
			(eye, eye + look_dir * 20.0, eye, 68.0)
		}
	}
}

#[derive(Debug, Clone, Copy, Default)]
pub struct InputKeys {
	pub forward: bool,
	pub backward: bool,
	pub left: bool,
	pub right: bool,
	pub jump_or_drift: bool,
	pub sprint_or_nitro: bool,
	pub look_left: bool,
	pub look_right: bool,
	pub edge_turn: f32,
	pub shoot_held: bool,
}

pub enum CityCommand {
	Interact,
	ToggleVehicle,
	FireOnce,
	SelectWeapon(WeaponKind),
	SetCameraMode(CameraMode),
	ToggleSlowMo,
	Respawn,
	RestartCity,
	TogglePause,
	LookDelta(f32, f32),
	Shutdown,
}

pub enum CityNotice {
	Toast {
		title: String,
		message: String,
		kind: ToastKind,
	},
	PauseChanged(bool),
	SlowMoChanged(bool),
	CameraChanged(CameraMode),
}

#[derive(Clone)]
pub struct CommandSender {
	tx: Sender<CityCommand>,
}

impl CommandSender {
	#[must_use]
	pub const fn new(tx: Sender<CityCommand>) -> Self {
		Self { tx }
	}

	pub fn send(&self, cmd: CityCommand) {
		let _ = self.tx.send(cmd);
	}
}

#[derive(Debug, Clone)]
pub enum MissionStage {
	Idle { next_mission: u8 },
	CourierPickup { target: Vec3 },
	CourierDropoff { target: Vec3 },
	Demolition { remaining: u32, targets: Vec<Vec3> },
	TurfWar { remaining: u32 },
	Getaway { next_cp: usize, points: Vec<Vec3> },
}

#[derive(Debug, Clone, Copy)]
pub enum VisualEffect {
	Tracer {
		a: Vec3,
		b: Vec3,
		ttl: f32,
		color: [u8; 3],
	},
	ShockwaveRing {
		center: Vec3,
		radius: f32,
		max_radius: f32,
		color: [u8; 3],
	},
}

#[derive(Debug, Clone, Copy)]
pub struct CityHudState {
	pub mode_label: &'static str,
	pub in_vehicle: bool,
	pub speed_kmh: f32,
	pub weapon_label: &'static str,
	pub hp: f32,
	pub cash: u32,
	pub wanted_stars: u8,
	pub mission_title: &'static str,
	pub mission_detail: &'static str,
	pub hint: &'static str,
	pub slow_mo: bool,
	pub paused: bool,
	pub camera_shake: f32,
	pub braking: bool,
	pub nitro_active: bool,
}

pub struct CitySimulation {
	pub world: PhysicsWorld,
	pub city: CityData,
	pub mode: PlayerMode,
	pub camera_mode: CameraMode,
	pub weapon: WeaponKind,
	pub player_pos: Vec3,
	pub player_vel: Vec3,
	pub player_yaw: f32,
	pub grounded: bool,
	pub walk_phase: f32,
	pub cam_yaw: f32,
	pub cam_pitch: f32,
	pub smooth_steer: f32,
	pub braking: bool,
	pub nitro_active: bool,
	pub hp: f32,
	pub cash: u32,
	pub wanted_stars: u8,
	pub wanted_decay_s: f32,
	pub out_of_combat_s: f32,
	pub mission: MissionStage,
	pub fire_cooldown: f32,
	pub slow_mo: bool,
	pub paused: bool,
	pub camera_shake: f32,
	pub step_counter: u64,
	pub shard_meshes: BTreeMap<BodyHandle, ShardMeshArc>,
	pub shard_queue: VecDeque<BodyHandle>,
	pub rockets: VecDeque<(BodyHandle, f32)>,
	pub visual_effects: Vec<VisualEffect>,
	road_quads_arc: Arc<Vec<RoadQuad>>,
	road_stripes_arc: Arc<Vec<RoadStripe>>,
}

impl CitySimulation {
	#[must_use]
	pub fn new() -> Self {
		let mut world = PhysicsWorld::new();
		let city = build_city(&mut world);
		let player_pos = city.player_spawn;
		let road_quads_arc = Arc::new(city.road_quads.clone());
		let road_stripes_arc = Arc::new(city.road_stripes.clone());

		Self {
			world,
			city,
			mode: PlayerMode::OnFoot,
			camera_mode: CameraMode::ThirdPerson,
			weapon: WeaponKind::Pistol,
			player_pos,
			player_vel: Vec3::ZERO,
			player_yaw: 0.0,
			grounded: true,
			walk_phase: 0.0,
			cam_yaw: 0.0,
			cam_pitch: 0.12,
			smooth_steer: 0.0,
			braking: false,
			nitro_active: false,
			hp: 100.0,
			cash: 0,
			wanted_stars: 0,
			wanted_decay_s: 0.0,
			out_of_combat_s: 0.0,
			mission: MissionStage::Idle { next_mission: 0 },
			fire_cooldown: 0.0,
			slow_mo: false,
			paused: false,
			camera_shake: 0.0,
			step_counter: 0,
			shard_meshes: BTreeMap::new(),
			shard_queue: VecDeque::with_capacity(MAX_SHARDS + 8),
			rockets: VecDeque::with_capacity(12),
			visual_effects: Vec::with_capacity(24),
			road_quads_arc,
			road_stripes_arc,
		}
	}

	pub fn restart(&mut self) {
		self.city = build_city(&mut self.world);
		self.road_quads_arc = Arc::new(self.city.road_quads.clone());
		self.road_stripes_arc = Arc::new(self.city.road_stripes.clone());
		self.mode = PlayerMode::OnFoot;
		self.camera_mode = CameraMode::ThirdPerson;
		self.player_pos = self.city.player_spawn;
		self.player_vel = Vec3::ZERO;
		self.player_yaw = 0.0;
		self.cam_yaw = 0.0;
		self.cam_pitch = 0.12;
		self.hp = 100.0;
		self.cash = 0;
		self.wanted_stars = 0;
		self.mission = MissionStage::Idle { next_mission: 0 };
		self.fire_cooldown = 0.0;
		self.camera_shake = 0.0;
		self.step_counter = 0;
		self.shard_meshes.clear();
		self.shard_queue.clear();
		self.rockets.clear();
		self.visual_effects.clear();
	}

	pub fn respawn(&mut self) {
		if let PlayerMode::Driving(idx) = self.mode
			&& let Some(car) = self.city.vehicles.get_mut(idx)
		{
			car.vehicle.set_control(VehicleControl {
				brake: 1.0,
				..Default::default()
			});
		}
		self.mode = PlayerMode::OnFoot;
		self.camera_mode = CameraMode::ThirdPerson;
		self.player_pos = self.city.player_spawn;
		self.player_vel = Vec3::ZERO;
		self.hp = 100.0;
		self.wanted_stars = 0;
		if let Ok(mut b) = self.world.body_mut(self.city.player_body) {
			let _ = b.set_pose(Pose::from_position(self.player_pos));
		}
	}

	#[must_use]
	pub fn active_position(&self) -> Vec3 {
		match self.mode {
			PlayerMode::OnFoot => self.player_pos,
			PlayerMode::Driving(idx) => self
				.city
				.vehicles
				.get(idx)
				.and_then(|c| self.world.body(c.vehicle.chassis()).ok())
				.map_or(self.player_pos, |v| v.pose.position),
		}
	}

	#[must_use]
	pub fn aim_direction(&self) -> Vec3 {
		match self.mode {
			PlayerMode::OnFoot => {
				let cp = self.cam_pitch.cos();
				Vec3::new(self.cam_yaw.cos() * cp, -self.cam_pitch.sin(), self.cam_yaw.sin() * cp).normalize_or_zero()
			}
			PlayerMode::Driving(idx) => self
				.city
				.vehicles
				.get(idx)
				.and_then(|c| self.world.body(c.vehicle.chassis()).ok())
				.map_or(Vec3::X, |v| v.pose.transform_vector(Vec3::X)),
		}
	}

	#[must_use]
	pub fn nearest_car_index(&self, max_dist: f32) -> Option<usize> {
		let p = self.player_pos;
		let mut best: Option<(usize, f32)> = None;
		for (i, car) in self.city.vehicles.iter().enumerate() {
			if let Ok(v) = self.world.body(car.vehicle.chassis()) {
				let d = v.pose.position.distance(p);
				if d <= max_dist && best.is_none_or(|(_, bd)| d < bd) {
					best = Some((i, d));
				}
			}
		}
		best.map(|(i, _)| i)
	}

	pub fn toggle_vehicle(&mut self) -> Option<CityNotice> {
		match self.mode {
			PlayerMode::OnFoot => {
				let idx = self.nearest_car_index(5.2)?;
				self.mode = PlayerMode::Driving(idx);
				self.smooth_steer = 0.0;
				// Park player capsule safely high out of the car's collision
				if let Ok(mut b) = self.world.body_mut(self.city.player_body) {
					let _ = b.set_pose(Pose::from_position(Vec3::new(0.0, -40.0, 0.0)));
				}
				let car_name = self.city.vehicles[idx].name;
				Some(CityNotice::Toast {
					title: car_name.to_owned(),
					message: "Araca bindin! WASD surus, SPACE drift, SHIFT nitro, G ates.".to_owned(),
					kind: ToastKind::Info,
				})
			}
			PlayerMode::Driving(idx) => {
				let mut exit_pos = self.player_pos;
				if let Some(car) = self.city.vehicles.get_mut(idx) {
					car.vehicle.set_control(VehicleControl {
						brake: 1.0,
						..Default::default()
					});
					if let Ok(v) = self.world.body(car.vehicle.chassis()) {
						let right = v.pose.transform_vector(Vec3::Z);
						let flat_r = Vec3::new(right.x, 0.0, right.z).normalize_or_zero();
						let candidate = v.pose.position - flat_r * 2.5 + Vec3::Y * 0.85;
						let cap = Shape::Capsule {
							radius: 0.35,
							height: 1.0,
						};
						let dep = self.world.depenetrate_shape(
							&cap,
							&Pose::from_position(candidate),
							QueryFilter::solid_only().with_exclude_body(self.city.player_body),
							6,
						);
						exit_pos = candidate + dep.translation;
					}
				}
				self.mode = PlayerMode::OnFoot;
				self.player_pos = exit_pos;
				self.player_vel = Vec3::ZERO;
				if let Ok(mut b) = self.world.body_mut(self.city.player_body) {
					let _ = b.set_pose(Pose::from_position(exit_pos));
				}
				Some(CityNotice::Toast {
					title: "Yaya Modu".to_owned(),
					message: "Aractan indin.".to_owned(),
					kind: ToastKind::Info,
				})
			}
		}
	}

	pub fn interact(&mut self) -> Option<CityNotice> {
		let pos = self.active_position();
		let patron_pos = self.city.npcs.first().map_or(Vec3::ZERO, |n| n.position);
		if pos.distance(patron_pos) > 6.0 {
			return Some(CityNotice::Toast {
				title: "Patron Uzakta".to_owned(),
				message: "Gorev almak icin haritadaki altin (M) Patron'a yaklas.".to_owned(),
				kind: ToastKind::Warning,
			});
		}

		let MissionStage::Idle { next_mission } = self.mission else {
			return Some(CityNotice::Toast {
				title: "Aktif Gorev Var".to_owned(),
				message: "Once su anki gorevi tamamla!".to_owned(),
				kind: ToastKind::Info,
			});
		};

		match next_mission % 4 {
			0 => {
				self.mission = MissionStage::CourierPickup {
					target: Vec3::new(0.0, 0.8, 52.0),
				};
				Some(CityNotice::Toast {
					title: "Gorev 1: Kargo Operasyonu".to_owned(),
					message: "Liman rampasi yanindaki paketi al (altin isaret) ve geri getir!".to_owned(),
					kind: ToastKind::Info,
				})
			}
			1 => {
				self.mission = MissionStage::Demolition {
					remaining: 3,
					targets: vec![
						Vec3::new(12.0, 1.5, 16.0),
						Vec3::new(12.0, 1.5, 24.0),
						Vec3::new(-12.0, 1.5, 18.0),
					],
				};
				Some(CityNotice::Toast {
					title: "Gorev 2: Vitrin Yikimi".to_owned(),
					message: "Downtown'daki 3 cam vitrini / varili kir veya patlat!".to_owned(),
					kind: ToastKind::Info,
				})
			}
			2 => {
				// Revive/reset Warehouse guards for Turf War
				let mut alive_guards = 0_u32;
				for npc in &mut self.city.npcs {
					if npc.role == NpcRole::EnemyGuard {
						npc.alive = true;
						npc.hp = npc.max_hp;
						npc.position = npc.home;
						if let Ok(mut b) = self.world.body_mut(npc.body) {
							let _ = b.set_pose(Pose::from_position(npc.home + Vec3::Y * 0.9));
						}
						alive_guards += 1;
					}
				}
				self.mission = MissionStage::TurfWar {
					remaining: alive_guards.max(1),
				};
				Some(CityNotice::Toast {
					title: "Gorev 3: Depo Baskini".to_owned(),
					message: "Kuzeydogu Depo'daki 4 rakip muhafizi etkisiz hale getir!".to_owned(),
					kind: ToastKind::Warning,
				})
			}
			_ => {
				self.wanted_stars = self.wanted_stars.max(3);
				self.wanted_decay_s = 25.0;
				self.mission = MissionStage::Getaway {
					next_cp: 0,
					points: vec![
						Vec3::new(-45.0, 0.5, 0.0),
						Vec3::new(-45.0, 0.5, -45.0),
						Vec3::new(45.0, 0.5, -45.0),
						Vec3::new(0.0, 0.5, 52.0),
					],
				};
				Some(CityNotice::Toast {
					title: "Gorev 4: Polis Kacisi!".to_owned(),
					message: "3 Yildiz araniyorsun! 4 noktadan gecip Limana kac!".to_owned(),
					kind: ToastKind::Warning,
				})
			}
		}
	}

	fn add_wanted_star(&mut self) {
		self.wanted_stars = (self.wanted_stars + 1).min(5);
		self.wanted_decay_s = 18.0;
	}

	fn shatter_glass(&mut self, handle: BodyHandle, impact_pt: Vec3, push_dir: Vec3) {
		self.city.breakable_bodies.remove(&handle);
		let pattern = VoronoiPattern::ImpactClustered {
			impact_point: impact_pt,
			cell_count: 10,
			concentration: 3.0,
			seed: self.step_counter + self.shard_queue.len() as u64,
		};
		if let Ok(Some(res)) = self.world.fracture_body(
			handle,
			&pattern,
			FractureOptions {
				outward_impulse: 4.5,
				..FractureOptions::default()
			},
		) {
			self.city.prop_styles.remove(&handle);
			self.shard_meshes.remove(&handle);
			for fp in res.pieces {
				if let Ok(mut shard) = self.world.body_mut(fp.body) {
					let _ = shard.apply_linear_impulse(push_dir * 8.0);
					shard.set_filter(CollisionFilter {
						layer: WORLD_LAYER,
						mask: u32::MAX,
					});
				}
				self.city.prop_styles.insert(fp.body, PropStyle::GlassShard);
				self.shard_meshes
					.insert(fp.body, Arc::new((fp.piece.mesh_vertices, fp.piece.mesh_indices)));
				self.shard_queue.push_back(fp.body);
			}
			while self.shard_queue.len() > MAX_SHARDS {
				if let Some(old) = self.shard_queue.pop_front() {
					let _ = self.world.destroy_body(old);
					self.shard_meshes.remove(&old);
					self.city.prop_styles.remove(&old);
				}
			}
		}
	}

	fn detonate_at(&mut self, center: Vec3, radius: f32, impulse: f32) -> Option<CityNotice> {
		let mut notice = None;
		let _ = self.world.apply_explosion(&ExplosionDesc {
			center,
			radius,
			impulse,
			upwards_lift: 1.8,
			falloff: ForceFalloff::Linear,
			layer_mask: WORLD_LAYER | VEHICLE_LAYER,
			occlusion_mask: 0,
		});
		self.camera_shake = self.camera_shake.max(0.75);
		self.visual_effects.push(VisualEffect::ShockwaveRing {
			center: center + Vec3::Y * 0.2,
			radius: 0.8,
			max_radius: radius,
			color: [255, 145, 50],
		});

		// Fracture breakables caught in blast
		let near_breakables: Vec<(BodyHandle, BreakableKind, Vec3)> = self
			.city
			.breakable_bodies
			.iter()
			.filter_map(|(&h, &k)| {
				let v = self.world.body(h).ok()?;
				(v.pose.position.distance(center) <= radius * 0.75).then_some((h, k, v.pose.position))
			})
			.collect();

		for (h, kind, pos) in near_breakables {
			match kind {
				BreakableKind::GlassStorefront => {
					let dir = (pos - center).normalize_or_zero();
					self.shatter_glass(h, pos, dir);
					if let Some(n) = self.record_demolition_progress(pos) {
						notice = Some(n);
					}
				}
				BreakableKind::FuelBarrel => {
					self.city.breakable_bodies.remove(&h);
					let _ = self.world.destroy_body(h);
					self.city.prop_styles.remove(&h);
					if let Some(n) = self.record_demolition_progress(pos) {
						notice = Some(n);
					}
				}
				BreakableKind::Crate => {}
			}
		}

		// Damage NPCs in blast radius
		let mut killed_indices = Vec::new();
		for (i, npc) in self.city.npcs.iter_mut().enumerate() {
			if !npc.alive || npc.role == NpcRole::Patron {
				continue;
			}
			let d = npc.position.distance(center);
			if d <= radius {
				let dmg = (1.0 - d / radius).max(0.15) * 140.0;
				npc.hp -= dmg;
				if npc.hp <= 0.0 {
					npc.alive = false;
					let _ = self.world.body_mut(npc.body).map(|mut b| {
						let _ = b.set_pose(Pose::from_position(Vec3::new(0.0, -50.0, 0.0)));
					});
					killed_indices.push(i);
				}
			}
		}
		for idx in killed_indices {
			if let Some(n) = self.on_npc_killed(idx) {
				notice = Some(n);
			}
		}
		notice
	}

	fn record_demolition_progress(&mut self, pos: Vec3) -> Option<CityNotice> {
		let mut completed = false;
		if let MissionStage::Demolition { remaining, targets } = &mut self.mission {
			if let Some(idx) = targets.iter().position(|t| t.distance(pos) < 8.0) {
				targets.remove(idx);
			}
			*remaining = remaining.saturating_sub(1);
			if *remaining == 0 {
				completed = true;
			}
		}
		if completed {
			self.cash += 1_000;
			self.mission = MissionStage::Idle { next_mission: 2 };
			return Some(CityNotice::Toast {
				title: "Gorev 2 Tamamlandi! +$1000".to_owned(),
				message: "Siradaki gorev icin Patron'a don.".to_owned(),
				kind: ToastKind::Success,
			});
		}
		None
	}

	fn on_npc_killed(&mut self, idx: usize) -> Option<CityNotice> {
		let role = self.city.npcs[idx].role;
		self.cash += match role {
			NpcRole::EnemyGuard => 150,
			NpcRole::Pedestrian => 50,
			NpcRole::Patron => 0,
		};
		self.add_wanted_star();
		if role == NpcRole::EnemyGuard {
			let mut completed = false;
			if let MissionStage::TurfWar { remaining } = &mut self.mission {
				*remaining = remaining.saturating_sub(1);
				if *remaining == 0 {
					completed = true;
				}
			}
			if completed {
				self.cash += 1_500;
				self.mission = MissionStage::Idle { next_mission: 3 };
				return Some(CityNotice::Toast {
					title: "Gorev 3 Tamamlandi! +$1500".to_owned(),
					message: "Depo temizlendi! Son gorev icin Patron'a don.".to_owned(),
					kind: ToastKind::Success,
				});
			}
		}
		None
	}

	pub fn fire_weapon(&mut self) -> Option<CityNotice> {
		if self.fire_cooldown > 0.0 {
			return None;
		}
		self.fire_cooldown = self.weapon.fire_interval();
		let (muzzle, ray_start, ray_dir) = match self.mode {
			PlayerMode::OnFoot => {
				self.player_yaw = self.cam_yaw;
				let (_eye, _tgt, pivot, _fov) =
					compute_on_foot_camera(self.camera_mode, self.player_pos, self.cam_yaw, self.cam_pitch);
				let cam_dir = self.aim_direction();
				let right = Vec3::new(-self.cam_yaw.sin(), 0.0, self.cam_yaw.cos());
				let muzzle = self.player_pos + Vec3::Y * 0.55 + right * 0.25;
				(muzzle, pivot, cam_dir)
			}
			PlayerMode::Driving(idx) => {
				let car_pos = self
					.city
					.vehicles
					.get(idx)
					.and_then(|c| self.world.body(c.vehicle.chassis()).ok())
					.map_or(self.player_pos, |v| v.pose.position);
				let dir = self.aim_direction();
				let muzzle = car_pos + dir * 2.5 + Vec3::Y * 0.75;
				(muzzle, muzzle, dir)
			}
		};

		let mut filter = QueryFilter::solid_only().with_exclude_body(self.city.player_body);
		if let PlayerMode::Driving(idx) = self.mode {
			filter = filter.with_exclude_body(self.city.vehicles[idx].vehicle.chassis());
		}

		let hit = self.world.raycast_filtered(ray_start, ray_dir, 95.0, filter);
		let aim_point = hit.map_or(ray_start + ray_dir * 95.0, |h| h.position);

		if self.weapon == WeaponKind::Rpg {
			let rocket_dir = try_normalize_vec3(aim_point - muzzle).unwrap_or(ray_dir);
			if let Ok(rocket) = self.world.create_body(BodyDesc {
				pose: Pose::from_position(muzzle + rocket_dir * 0.9),
				shape: Shape::Sphere { radius: 0.22 },
				mass: 8.0,
				linear_velocity: rocket_dir * 68.0,
				use_ccd: true,
				gravity_scale: 0.15,
				filter: CollisionFilter {
					layer: PROJECTILE_LAYER,
					mask: !(PLAYER_LAYER | VEHICLE_LAYER),
				},
				..Default::default()
			}) {
				self.city.prop_styles.insert(rocket, PropStyle::Rocket);
				self.rockets.push_back((rocket, 3.0));
				self.camera_shake = self.camera_shake.max(0.28);
				self.visual_effects.push(VisualEffect::Tracer {
					a: muzzle,
					b: muzzle + rocket_dir * 3.0,
					ttl: 0.12,
					color: [255, 195, 70],
				});
			}
			return None;
		}

		// Hitscan raycast (Pistol / SMG) — ray cast from crosshair ray, tracer drawn from muzzle to exact aim point
		self.visual_effects.push(VisualEffect::Tracer {
			a: muzzle,
			b: aim_point,
			ttl: 0.08,
			color: if self.weapon == WeaponKind::Smg {
				[255, 225, 95]
			} else {
				[255, 175, 70]
			},
		});
		self.camera_shake = self.camera_shake.max(0.08);

		let h = hit?;
		let hit_body = h.body?;

		// Check NPC hit
		if let Some(npc_idx) = self.city.npcs.iter().position(|n| n.alive && n.body == hit_body) {
			if self.city.npcs[npc_idx].role == NpcRole::Patron {
				return Some(CityNotice::Toast {
					title: "Patron".to_owned(),
					message: "Patron'a ates etme, isverenimiz o!".to_owned(),
					kind: ToastKind::Warning,
				});
			}
			self.city.npcs[npc_idx].hp -= self.weapon.damage();
			if self.city.npcs[npc_idx].hp <= 0.0 {
				self.city.npcs[npc_idx].alive = false;
				let _ = self.world.body_mut(hit_body).map(|mut b| {
					let _ = b.set_pose(Pose::from_position(Vec3::new(0.0, -50.0, 0.0)));
				});
				return self.on_npc_killed(npc_idx);
			}
			self.add_wanted_star();
			return None;
		}

		// Check breakable storefront / fuel barrel / crate
		if let Some(&kind) = self.city.breakable_bodies.get(&hit_body) {
			match kind {
				BreakableKind::GlassStorefront => {
					self.shatter_glass(hit_body, h.position, ray_dir);
					return self.record_demolition_progress(h.position);
				}
				BreakableKind::FuelBarrel => {
					self.city.breakable_bodies.remove(&hit_body);
					let _ = self.world.destroy_body(hit_body);
					self.city.prop_styles.remove(&hit_body);
					return self.detonate_at(h.position, 12.0, 120.0);
				}
				BreakableKind::Crate => {
					if let Ok(mut b) = self.world.body_mut(hit_body) {
						let _ = b.apply_impulse_at_point(ray_dir * 28.0, h.position);
					}
				}
			}
		} else if let Ok(mut b) = self.world.body_mut(hit_body) {
			let _ = b.apply_impulse_at_point(ray_dir * 20.0, h.position);
		}
		None
	}

	fn step_on_foot(&mut self, keys: InputKeys, dt: f32) {
		let move_fwd = (i32::from(keys.forward) - i32::from(keys.backward)) as f32;
		let move_right = (i32::from(keys.right) - i32::from(keys.left)) as f32;

		let fwd_xz = Vec3::new(self.cam_yaw.cos(), 0.0, self.cam_yaw.sin());
		let right_xz = Vec3::new(-fwd_xz.z, 0.0, fwd_xz.x);
		let wish = try_normalize_vec3(fwd_xz * move_fwd + right_xz * move_right).unwrap_or(Vec3::ZERO);

		let speed = if keys.sprint_or_nitro { 10.5 } else { 6.2 };
		self.player_vel.x = wish.x * speed;
		self.player_vel.z = wish.z * speed;

		if wish.length_squared() > 1e-4 {
			self.player_yaw = wish.z.atan2(wish.x);
			self.walk_phase = (speed * 1.45).mul_add(dt, self.walk_phase).rem_euclid(TAU);
		}

		if self.grounded && keys.jump_or_drift {
			self.player_vel.y = 6.8;
			self.grounded = false;
		}
		self.player_vel.y = 18.0_f32.mul_add(-dt, self.player_vel.y);

		let cap = Shape::Capsule {
			radius: 0.35,
			height: 1.0,
		};
		let filter = QueryFilter::solid_only().with_exclude_body(self.city.player_body);

		// Horizontal move + wall depenetration
		let mut next_pos = self.player_pos + Vec3::new(self.player_vel.x, 0.0, self.player_vel.z) * dt;
		let dep = self
			.world
			.depenetrate_shape(&cap, &Pose::from_position(next_pos), filter, 4);
		next_pos.x += dep.translation.x;
		next_pos.z += dep.translation.z;

		// Vertical move + ground raycast snap
		next_pos.y = self.player_vel.y.mul_add(dt, next_pos.y);
		let half_h = 0.85_f32;
		if let Some(g_hit) = self
			.world
			.raycast_filtered(next_pos + Vec3::Y * 0.4, Vec3::NEG_Y, half_h + 0.65, filter)
		{
			let target_y = g_hit.position.y + half_h;
			if next_pos.y <= target_y + 0.12 && self.player_vel.y <= 0.5 {
				next_pos.y = target_y;
				self.player_vel.y = 0.0;
				self.grounded = true;
			} else {
				self.grounded = false;
			}
		} else {
			self.grounded = false;
			if next_pos.y < -3.2 {
				next_pos.y = -3.2;
				self.player_vel.y = 0.0;
				self.grounded = true;
			}
		}

		self.player_pos = next_pos;
		if let Ok(mut b) = self.world.body_mut(self.city.player_body) {
			let _ = b.set_pose(Pose::from_position(self.player_pos));
		}
	}

	pub fn step_fixed(&mut self, keys: InputKeys, dt: f32) -> Option<CityNotice> {
		self.step_counter += 1;
		self.fire_cooldown = (self.fire_cooldown - dt).max(0.0);
		self.camera_shake *= (-6.0 * dt).exp();
		if self.camera_shake < 0.01 {
			self.camera_shake = 0.0;
		}
		self.out_of_combat_s += dt;
		if self.out_of_combat_s > 4.0 && self.hp < 100.0 {
			self.hp = (8.0_f32).mul_add(dt, self.hp).min(100.0);
		}
		if self.wanted_stars > 0 {
			self.wanted_decay_s -= dt;
			if self.wanted_decay_s <= 0.0 {
				self.wanted_stars -= 1;
				self.wanted_decay_s = 15.0;
			}
		}

		// Keyboard & viewport-edge camera look
		let turn_yaw = (i32::from(keys.look_right) - i32::from(keys.look_left)) as f32 + keys.edge_turn;
		self.cam_yaw = (turn_yaw * 2.3).mul_add(dt, self.cam_yaw);

		// Update VFX
		let mut next_fx = Vec::with_capacity(self.visual_effects.len());
		for fx in self.visual_effects.drain(..) {
			match fx {
				VisualEffect::Tracer { a, b, ttl, color } => {
					let rem = ttl - dt;
					if rem > 0.0 {
						next_fx.push(VisualEffect::Tracer { a, b, ttl: rem, color });
					}
				}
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
			}
		}
		self.visual_effects = next_fx;

		// Expire rockets
		let mut ri = 0_usize;
		while ri < self.rockets.len() {
			self.rockets[ri].1 -= dt;
			if self.rockets[ri].1 <= 0.0 {
				let (rh, _) = self.rockets.remove(ri).unwrap();
				let _ = self.world.destroy_body(rh);
				self.city.prop_styles.remove(&rh);
			} else {
				ri += 1;
			}
		}

		let mut notice = None;
		if keys.shoot_held
			&& let Some(n) = self.fire_weapon()
		{
			notice = Some(n);
		}

		self.braking = false;
		self.nitro_active = false;
		match self.mode {
			PlayerMode::OnFoot => {
				self.step_on_foot(keys, dt);
				for car in &mut self.city.vehicles {
					car.vehicle.set_control(VehicleControl {
						brake: 0.65,
						..Default::default()
					});
					let _ = car.vehicle.step(&mut self.world, dt);
				}
			}
			PlayerMode::Driving(active_idx) => {
				for (i, car) in self.city.vehicles.iter_mut().enumerate() {
					if i == active_idx {
						let raw_steer = (i32::from(keys.left) - i32::from(keys.right)) as f32;
						let rate = if raw_steer.abs() > 0.05 { 6.5 } else { 9.0 };
						let delta = raw_steer - self.smooth_steer;
						let max_s = rate * dt;
						if delta.abs() <= max_s {
							self.smooth_steer = raw_steer;
						} else {
							self.smooth_steer = delta.signum().mul_add(max_s, self.smooth_steer);
						}

						let fwd_speed = car.vehicle.forward_speed();
						let spd = fwd_speed.abs();
						let sf = (spd * 0.032).mul_add(spd * 0.032, 1.0);
						let steer = self.smooth_steer * (1.0 / sf).clamp(0.42, 1.0);

						let mut throttle = 0.0_f32;
						let mut brake = 0.0_f32;
						if keys.backward && fwd_speed > 0.8 {
							brake = 1.0;
							self.braking = true;
						} else if keys.backward {
							throttle = -1.0;
						} else if keys.forward {
							throttle = 1.0;
						}
						let handbrake = if keys.jump_or_drift {
							self.braking = true;
							1.0
						} else {
							0.0
						};
						car.vehicle.set_control(VehicleControl {
							throttle,
							brake,
							handbrake,
							steer,
						});
						if keys.sprint_or_nitro && !keys.backward {
							let ch = car.vehicle.chassis();
							if let Ok(v) = self.world.body(ch) {
								let fwd_w = v.pose.transform_vector(car.vehicle.local_forward());
								if let Ok(mut b) = self.world.body_mut(ch) {
									let _ = b.apply_force(fwd_w * 7_500.0);
								}
							}
							self.nitro_active = true;
						}
					} else {
						car.vehicle.set_control(VehicleControl {
							brake: 0.65,
							..Default::default()
						});
					}
					let _ = car.vehicle.step(&mut self.world, dt);
				}

				if let Some(car) = self.city.vehicles.get(active_idx)
					&& let Ok(v) = self.world.body(car.vehicle.chassis())
				{
					self.player_pos = v.pose.position;
					let fwd = v.pose.transform_vector(Vec3::X);
					self.cam_yaw = fwd.z.atan2(fwd.x);
				}
			}
		}

		// Harbor water buoyancy
		let _ = self.world.apply_buoyancy(&self.city.water_fluid);

		// Step physics world
		self.world.step(dt);

		// Post-step RPG rocket detonations & car-impact Voronoi shattering
		let mut rocket_hits: Vec<(BodyHandle, Vec3)> = Vec::new();
		let mut shatter_hits: Vec<(BodyHandle, BreakableKind, Vec3, Vec3)> = Vec::new();
		for ev in self.world.last_contact_impulse_events() {
			if self.rockets.iter().any(|&(r, _)| r == ev.body_a) {
				if !rocket_hits.iter().any(|&(r, _)| r == ev.body_a) {
					rocket_hits.push((ev.body_a, ev.impact_point));
				}
				continue;
			}
			if self.rockets.iter().any(|&(r, _)| r == ev.body_b) {
				if !rocket_hits.iter().any(|&(r, _)| r == ev.body_b) {
					rocket_hits.push((ev.body_b, ev.impact_point));
				}
				continue;
			}

			for h in [ev.body_a, ev.body_b] {
				if let Some(&kind) = self.city.breakable_bodies.get(&h) {
					let thresh = match kind {
						BreakableKind::GlassStorefront => 110.0,
						BreakableKind::FuelBarrel => 240.0,
						BreakableKind::Crate => 9_999.0,
					};
					if ev.total_normal_impulse >= thresh && !shatter_hits.iter().any(|&(bh, _, _, _)| bh == h) {
						let dir = if h == ev.body_a { -ev.normal } else { ev.normal };
						shatter_hits.push((h, kind, ev.impact_point, dir));
					}
				}
			}
		}

		for (rh, pt) in rocket_hits {
			self.rockets.retain(|&(h, _)| h != rh);
			let _ = self.world.destroy_body(rh);
			self.city.prop_styles.remove(&rh);
			if let Some(n) = self.detonate_at(pt, 13.0, 155.0) {
				notice = Some(n);
			}
		}

		for (h, kind, pt, dir) in shatter_hits {
			if self.city.breakable_bodies.contains_key(&h) {
				match kind {
					BreakableKind::GlassStorefront => {
						self.shatter_glass(h, pt, dir);
						if let Some(n) = self.record_demolition_progress(pt) {
							notice = Some(n);
						}
					}
					BreakableKind::FuelBarrel => {
						self.city.breakable_bodies.remove(&h);
						let _ = self.world.destroy_body(h);
						self.city.prop_styles.remove(&h);
						if let Some(n) = self.detonate_at(pt, 12.0, 120.0) {
							notice = Some(n);
						}
					}
					BreakableKind::Crate => {}
				}
			}
		}

		// Update NPCs (pedestrians stroll, enemy guards shoot when nearby)
		let target_pos = self.active_position();
		let mut player_died = false;
		for npc in &mut self.city.npcs {
			if !npc.alive {
				continue;
			}
			match npc.role {
				NpcRole::Patron => {
					let to_p = target_pos - npc.position;
					npc.yaw = to_p.z.atan2(to_p.x);
				}
				NpcRole::Pedestrian => {
					npc.walk_phase = (1.6_f32).mul_add(dt, npc.walk_phase).rem_euclid(TAU);
					let offset_x = npc.walk_phase.sin() * 5.0;
					npc.position.x = npc.home.x + offset_x;
					npc.yaw = if npc.walk_phase.cos() >= 0.0 {
						0.0
					} else {
						std::f32::consts::PI
					};
					let _ = self.world.body_mut(npc.body).map(|mut b| {
						let _ = b.set_pose(Pose::from_position(npc.position + Vec3::Y * 0.9));
					});
				}
				NpcRole::EnemyGuard => {
					let to_p = target_pos - npc.position;
					let dist = to_p.length();
					npc.yaw = to_p.z.atan2(to_p.x);
					npc.fire_cooldown -= dt;
					if dist < 34.0 && npc.fire_cooldown <= 0.0 {
						npc.fire_cooldown = 1.65;
						let origin = npc.position + Vec3::Y * 1.35;
						let aim = try_normalize_vec3(target_pos + Vec3::Y * 0.4 - origin).unwrap_or(Vec3::X);
						self.visual_effects.push(VisualEffect::Tracer {
							a: origin,
							b: target_pos + Vec3::Y * 0.4,
							ttl: 0.10,
							color: [255, 70, 75],
						});
						if dist < 24.0 {
							let dmg = match self.mode {
								PlayerMode::Driving(_) => 4.0,
								PlayerMode::OnFoot => 8.0,
							};
							self.hp -= dmg;
							self.out_of_combat_s = 0.0;
							if self.hp <= 0.0 {
								player_died = true;
								break;
							}
						}
						let _ = aim;
					}
				}
			}
		}
		if player_died {
			self.respawn();
			notice = Some(CityNotice::Toast {
				title: "Wasted!".to_owned(),
				message: "Plaza hastanesinde yeniden canlandin.".to_owned(),
				kind: ToastKind::Warning,
			});
		}

		// Mission location checks (Courier & Getaway)
		let cur_pos = self.active_position();
		match &mut self.mission {
			MissionStage::CourierPickup { target } => {
				if cur_pos.distance(*target) < 5.5 {
					let patron_pos = self.city.npcs.first().map_or(Vec3::new(8.5, 0.0, 12.0), |n| n.position);
					self.mission = MissionStage::CourierDropoff { target: patron_pos };
					notice = Some(CityNotice::Toast {
						title: "Paket Alindi!".to_owned(),
						message: "Simdi Patron'a (Plaza) geri don!".to_owned(),
						kind: ToastKind::Success,
					});
				}
			}
			MissionStage::CourierDropoff { target } => {
				if cur_pos.distance(*target) < 6.0 {
					self.cash += 500;
					self.mission = MissionStage::Idle { next_mission: 1 };
					notice = Some(CityNotice::Toast {
						title: "Gorev 1 Tamamlandi! +$500".to_owned(),
						message: "Yeni gorev icin Patron ile tekrar konus (E).".to_owned(),
						kind: ToastKind::Success,
					});
				}
			}
			MissionStage::Getaway { next_cp, points } => {
				if let Some(&cp) = points.get(*next_cp)
					&& cur_pos.distance(cp) < 7.0
				{
					*next_cp += 1;
					if *next_cp >= points.len() {
						self.cash += 2_500;
						self.wanted_stars = 0;
						self.mission = MissionStage::Idle { next_mission: 0 };
						notice = Some(CityNotice::Toast {
							title: "KACIS BASARILI! +$2500".to_owned(),
							message: "Tum gorevleri tamamladin! Sehir senin!".to_owned(),
							kind: ToastKind::Success,
						});
					} else {
						notice = Some(CityNotice::Toast {
							title: format!("Kacis Noktasi {}/{}", *next_cp, points.len()),
							message: "Sonraki altin isarete bas!".to_owned(),
							kind: ToastKind::Info,
						});
					}
				}
			}
			_ => {}
		}

		notice
	}

	#[must_use]
	pub fn active_waypoint(&self) -> Option<Vec3> {
		match &self.mission {
			MissionStage::Idle { .. } => self.city.npcs.first().map(|n| n.position),
			MissionStage::CourierPickup { target } | MissionStage::CourierDropoff { target } => Some(*target),
			MissionStage::Demolition { targets, .. } => targets.first().copied(),
			MissionStage::TurfWar { .. } => self
				.city
				.npcs
				.iter()
				.find(|n| n.alive && n.role == NpcRole::EnemyGuard)
				.map(|n| n.position),
			MissionStage::Getaway { next_cp, points } => points.get(*next_cp).copied(),
		}
	}

	#[must_use]
	pub fn hud_state(&self) -> CityHudState {
		let (mode_label, in_vehicle, speed_kmh) = match self.mode {
			PlayerMode::OnFoot => ("YAYA", false, self.player_vel.length() * 3.6),
			PlayerMode::Driving(idx) => {
				let name = self.city.vehicles.get(idx).map_or("Arac", |c| c.name);
				let spd = self.city.vehicles.get(idx).map_or(0.0, |c| c.vehicle.speed_kmh().abs());
				(name, true, spd)
			}
		};

		let (mission_title, mission_detail) = match &self.mission {
			MissionStage::Idle { .. } => ("Gorev Yok", "Patron'a (M) git ve [E]'ye bas"),
			MissionStage::CourierPickup { .. } => ("Kargo Operasyonu", "Limandaki paketi al"),
			MissionStage::CourierDropoff { .. } => ("Kargo Operasyonu", "Paketi Patron'a geri gotur"),
			MissionStage::Demolition { remaining, .. } => match *remaining {
				3 => ("Vitrin Yikimi", "3 hedef vitrini/varili patlat"),
				2 => ("Vitrin Yikimi", "Kalan hedef: 2"),
				_ => ("Vitrin Yikimi", "Kalan hedef: 1"),
			},
			MissionStage::TurfWar { remaining } => match *remaining {
				4 => ("Depo Baskini", "4 muhafizi indir (Kuzeydogu)"),
				3 => ("Depo Baskini", "Kalan muhafiz: 3"),
				2 => ("Depo Baskini", "Kalan muhafiz: 2"),
				_ => ("Depo Baskini", "Son muhafiz: 1"),
			},
			MissionStage::Getaway { next_cp, .. } => match *next_cp {
				0 => ("Polis Kacisi", "1/4 kacis noktasina git"),
				1 => ("Polis Kacisi", "2/4 kacis noktasina git"),
				2 => ("Polis Kacisi", "3/4 kacis noktasina git"),
				_ => ("Polis Kacisi", "Limana (4/4) ulas!"),
			},
		};

		let patron_dist = self
			.city
			.npcs
			.first()
			.map_or(999.0, |n| n.position.distance(self.active_position()));
		let hint = if in_vehicle {
			"[F] Aractan In | [G] Ates Et | [SPACE] Drift | [SHIFT] Nitro"
		} else if patron_dist <= 6.0 && matches!(self.mission, MissionStage::Idle { .. }) {
			"[E] Patron ile Konus (Gorev Al)"
		} else if self.nearest_car_index(5.2).is_some() {
			"[F] Araca Bin | [Sol Tik / G] Ates Et"
		} else {
			"[Tikla] Fare Yakala | [ESC] Fareyi Sal | [WASD] Yuru | [1/2/3] Silah | [F] Arac"
		};

		CityHudState {
			mode_label,
			in_vehicle,
			speed_kmh,
			weapon_label: self.weapon.label(),
			hp: self.hp.clamp(0.0, 100.0),
			cash: self.cash,
			wanted_stars: self.wanted_stars,
			mission_title,
			mission_detail,
			hint,
			slow_mo: self.slow_mo,
			paused: self.paused,
			camera_shake: self.camera_shake,
			braking: self.braking,
			nitro_active: self.nitro_active,
		}
	}

	#[must_use]
	pub fn build_render_frame(&self) -> CityRenderFrame {
		let mut vehicle_bodies: Vec<BodyHandle> = Vec::with_capacity(self.city.vehicles.len());
		let mut cars = Vec::with_capacity(self.city.vehicles.len());
		for car in &self.city.vehicles {
			vehicle_bodies.push(car.vehicle.chassis());
			let pose = self
				.world
				.body(car.vehicle.chassis())
				.map_or(Pose::IDENTITY, |v| *v.pose);
			let wheels = car
				.vehicle
				.wheels()
				.iter()
				.zip(car.vehicle.wheel_states().iter())
				.map(|(wd, ws)| RenderWheel {
					hardpoint: ws.hardpoint_world,
					wheel_center: ws.wheel_center_world,
					wheel_pose: ws.wheel_pose,
					radius: wd.radius,
					width: wd.width,
					skid_intensity: ws.skid_intensity,
				})
				.collect();
			cars.push(RenderCar {
				pose,
				style: car.style,
				wheels,
			});
		}

		let mut humanoids = Vec::with_capacity(self.city.npcs.len() + 1);
		if self.mode == PlayerMode::OnFoot {
			humanoids.push(RenderHumanoid {
				position: self.player_pos - Vec3::Y * 0.85,
				yaw: self.player_yaw,
				walk_phase: self.walk_phase,
				is_player: true,
				role: NpcRole::Patron,
				hp_ratio: (self.hp / 100.0).clamp(0.0, 1.0),
			});
		}
		for npc in &self.city.npcs {
			if !npc.alive {
				continue;
			}
			humanoids.push(RenderHumanoid {
				position: npc.position,
				yaw: npc.yaw,
				walk_phase: npc.walk_phase,
				is_player: false,
				role: npc.role,
				hp_ratio: (npc.hp / npc.max_hp).clamp(0.0, 1.0),
			});
		}

		let mut bodies = Vec::with_capacity(self.world.body_count());
		for view in self.world.iter_bodies() {
			if view.handle == self.city.player_body || vehicle_bodies.contains(&view.handle) {
				continue;
			}
			let style = self
				.city
				.prop_styles
				.get(&view.handle)
				.copied()
				.unwrap_or(PropStyle::Crate);
			if matches!(style, PropStyle::Ground | PropStyle::NpcBody | PropStyle::PlayerBody) {
				continue;
			}
			bodies.push(RenderBody {
				pose: *view.pose,
				shape: view.collider.shape.clone(),
				style,
				sliced_mesh: self.shard_meshes.get(&view.handle).cloned(),
			});
		}

		let focus_pos = self.active_position();
		let mut focus_fwd = self.aim_direction();
		if let PlayerMode::Driving(idx) = self.mode
			&& let Some(car) = self.city.vehicles.get(idx)
			&& let Ok(v) = self.world.body(car.vehicle.chassis())
		{
			focus_fwd = v.pose.transform_vector(Vec3::X);
		}
		let patron_pos = self.city.npcs.first().map_or(Vec3::ZERO, |n| n.position);
		let enemies: Vec<Vec3> = self
			.city
			.npcs
			.iter()
			.filter(|n| n.alive && n.role == NpcRole::EnemyGuard)
			.map(|n| n.position)
			.collect();
		let car_positions: Vec<(Vec3, CarStyle)> = cars.iter().map(|c| (c.pose.position, c.style)).collect();

		CityRenderFrame {
			bodies,
			cars,
			humanoids,
			focus_pos,
			focus_fwd,
			cam_yaw: self.cam_yaw,
			cam_pitch: self.cam_pitch,
			road_quads: Arc::clone(&self.road_quads_arc),
			road_stripes: Arc::clone(&self.road_stripes_arc),
			visual_effects: self.visual_effects.clone(),
			waypoint: self.active_waypoint(),
			patron_pos,
			enemies,
			car_positions,
			world_bounds: self.city.world_bounds,
			step_counter: self.step_counter,
			hud: self.hud_state(),
		}
	}
}

pub fn spawn_game_thread(
	cmd_rx: Receiver<CityCommand>,
	ui_tx: Sender<CityNotice>,
	input_keys: Arc<Mutex<InputKeys>>,
	latest_frame: Arc<Mutex<Arc<CityRenderFrame>>>,
	sim_gen: Arc<AtomicU64>,
	render_signal: Arc<RenderSignal>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-city-sim".to_owned())
		.spawn(move || {
			let mut sim = CitySimulation::new();

			let send_notice = |notice: CityNotice| {
				let _ = ui_tx.send(notice);
				wake_ui();
			};
			let publish = |s: &CitySimulation| {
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
						CityCommand::Interact => {
							if let Some(n) = sim.interact() {
								send_notice(n);
							}
							mutated = true;
						}
						CityCommand::ToggleVehicle => {
							if let Some(n) = sim.toggle_vehicle() {
								send_notice(n);
							}
							mutated = true;
						}
						CityCommand::FireOnce => {
							if let Some(n) = sim.fire_weapon() {
								send_notice(n);
							}
							mutated = true;
						}
						CityCommand::SelectWeapon(w) => {
							sim.weapon = w;
							mutated = true;
						}
						CityCommand::SetCameraMode(mode) => {
							sim.camera_mode = mode;
							mutated = true;
						}
						CityCommand::ToggleSlowMo => {
							sim.slow_mo = !sim.slow_mo;
							send_notice(CityNotice::SlowMoChanged(sim.slow_mo));
							mutated = true;
						}
						CityCommand::Respawn => {
							sim.respawn();
							mutated = true;
						}
						CityCommand::RestartCity => {
							sim.restart();
							accum = 0.0;
							last_tick = Instant::now();
							mutated = true;
						}
						CityCommand::TogglePause => {
							sim.paused = !sim.paused;
							last_tick = Instant::now();
							send_notice(CityNotice::PauseChanged(sim.paused));
							mutated = true;
						}
						CityCommand::LookDelta(dx, dy) => {
							sim.cam_yaw = dx.mul_add(0.0032, sim.cam_yaw);
							sim.cam_pitch = dy.mul_add(0.0032, sim.cam_pitch).clamp(-0.95, 1.15);
							mutated = true;
						}
						CityCommand::Shutdown => {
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
						let time_scale = if sim.slow_mo { 0.32 } else { 1.0 };
						accum = raw_dt.mul_add(time_scale, accum);
						let keys = input_keys.lock().map_or_else(|_| InputKeys::default(), |g| *g);
						let mut sub = 0_usize;
						while accum >= fixed_dt && sub < 4 {
							accum -= fixed_dt;
							sub += 1;
							if let Some(n) = sim.step_fixed(keys, fixed_dt) {
								send_notice(n);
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
		.expect("Failed to spawn baryon-city-sim thread")
}
