// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::renderer::{RenderBody, RenderHero, RenderSignal, SwingRenderFrame};
use crate::world_gen::{
	BUILDING_LAYER, BuildingStyle, PLAYER_LAYER, PROP_LAYER, StaticMeshBatch, SwingCity, WORLD_LAYER, build_swing_city,
};
use baryon::math::{Aabb, Plane, Pose, Quat, Vec3};
use baryon::{
	BodyDesc, BodyHandle, BodyType, BuoyancyFluid, CollisionFilter, ExplosionDesc, FieldRegion, ForceFalloff,
	FractureOptions, GravityZoneDesc, JointDesc, JointHandle, LockAxis, PhysicsWorld, QueryFilter,
	RadialForceFieldDesc, Shape, SliceOptions, VehicleControl, VoronoiPattern, WindFieldDesc,
};
use mochi_scene::Vertex;
use nimbus::ui::ToastKind;
use observer::mochi_engine::build_indexed_triangle_mesh;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const PLAYER_RADIUS: f32 = 0.38;
const PLAYER_HALF_HEIGHT: f32 = 0.55;
const PLAYER_EYE_OFFSET: f32 = 0.65;
const PLAYER_GRAVITY_SCALE: f32 = 1.0;
const WORLD_GRAVITY: f32 = -22.0;
const MAX_WEB_RANGE: f32 = 240.0;
const MIN_WEB_LENGTH: f32 = 5.0;
const WEB_ZIP_RANGE: f32 = 180.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CameraMode {
	#[default]
	DynamicChase,
	Close,
	FirstPerson,
}

impl CameraMode {
	#[must_use]
	pub const fn next(self) -> Self {
		match self {
			Self::DynamicChase => Self::Close,
			Self::Close => Self::FirstPerson,
			Self::FirstPerson => Self::DynamicChase,
		}
	}

	#[must_use]
	pub const fn label(self) -> &'static str {
		match self {
			Self::DynamicChase => "Chase",
			Self::Close => "Close",
			Self::FirstPerson => "1st Person",
		}
	}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HeroState {
	#[default]
	Airborne,
	Grounded,
	Reeling,
	Swinging,
	WallRunning,
	WebZipping,
}

impl HeroState {
	#[must_use]
	pub const fn label(self) -> &'static str {
		match self {
			Self::Airborne => "AIR",
			Self::Grounded => "GROUND",
			Self::Reeling => "CEKME (REEL)",
			Self::Swinging => "MENTESE (SWING)",
			Self::WallRunning => "WALL-RUN",
			Self::WebZipping => "WEB-ZIP",
		}
	}
}

#[derive(Debug, Clone, Copy, Default)]
pub struct InputKeys {
	pub forward: bool,
	pub backward: bool,
	pub left: bool,
	pub right: bool,
	pub jump: bool,
	pub reel_or_sprint: bool,
	pub dive: bool,
	pub web_reel_hold: bool,
	pub web_swing_hold: bool,
	pub look_left: bool,
	pub look_right: bool,
	pub edge_turn: f32,
}

pub enum SwingCommand {
	WebZip,
	ShockwaveSlam,
	SliceBlade,
	WebVortex,
	WebTether,
	SetCameraMode(CameraMode),
	ToggleSlowMo,
	Respawn,
	ResetCourse,
	TogglePause,
	LookDelta(f32, f32),
	Shutdown,
}

pub enum SwingNotice {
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
	tx: Sender<SwingCommand>,
}

impl CommandSender {
	#[must_use]
	pub const fn new(tx: Sender<SwingCommand>) -> Self {
		Self { tx }
	}

	pub fn send(&self, cmd: SwingCommand) {
		let _ = self.tx.send(cmd);
	}
}

#[derive(Debug, Clone, Copy)]
pub struct WebTarget {
	pub body: BodyHandle,
	pub point: Vec3,
	pub is_prop: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct GrabbedProp {
	pub body: BodyHandle,
	pub world_pos: Vec3,
	pub hold_time: f32,
	pub local_anchor: Vec3,
	pub rope_len: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct ActiveWeb {
	pub anchor: Vec3,
	pub length: f32,
	pub taut: bool,
	pub reeling: bool,
	pub right_hand: bool,
	pub joint: Option<JointHandle>,
}

#[derive(Debug, Clone, Copy)]
pub struct ZipVisual {
	pub anchor: Vec3,
	pub ttl: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct RingBurst {
	pub center: Vec3,
	pub radius: f32,
	pub ttl: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct SwingHudState {
	pub state: HeroState,
	pub speed_kmh: f32,
	pub altitude_m: f32,
	pub score: u32,
	pub combo: u32,
	pub rings_collected: usize,
	pub rings_total: usize,
	pub web_attached: bool,
	pub web_taut: bool,
	pub has_target: bool,
	pub target_is_prop: bool,
	pub holding_prop: bool,
	pub slow_mo: bool,
	pub paused: bool,
	pub elapsed_s: f32,
}

#[must_use]
pub fn compute_camera_basis(cam_yaw: f32, cam_pitch: f32) -> (Vec3, Vec3, Vec3) {
	let cp = cam_pitch.cos();
	let look_dir = Vec3::new(cam_yaw.cos() * cp, -cam_pitch.sin(), cam_yaw.sin() * cp).normalize_or_zero();
	let flat_fwd = Vec3::new(cam_yaw.cos(), 0.0, cam_yaw.sin()).normalize_or_zero();
	let right = Vec3::new(-cam_yaw.sin(), 0.0, cam_yaw.cos()).normalize_or_zero();
	(look_dir, flat_fwd, right)
}

/// Computes `(eye, aim_origin, look_dir)` so the center crosshair in the renderer
/// and the web/zip raycast in the simulation lie on the exact same 3D line.
#[must_use]
pub fn compute_camera_aim(
	mode: CameraMode,
	player_pos: Vec3,
	cam_yaw: f32,
	cam_pitch: f32,
	cam_dist: f32,
) -> (Vec3, Vec3, Vec3) {
	let (look_dir, _, right) = compute_camera_basis(cam_yaw, cam_pitch);
	match mode {
		CameraMode::DynamicChase => {
			let pivot = player_pos + Vec3::Y * 1.15 + right * 0.45;
			let eye = pivot - look_dir * cam_dist;
			(eye, pivot, look_dir)
		}
		CameraMode::Close => {
			let pivot = player_pos + Vec3::Y * 1.0 + right * 0.38;
			let eye = pivot - look_dir * cam_dist;
			(eye, pivot, look_dir)
		}
		CameraMode::FirstPerson => {
			let eye = player_pos + Vec3::Y * PLAYER_EYE_OFFSET;
			(eye, eye, look_dir)
		}
	}
}

pub struct SwingSimulation {
	pub world: PhysicsWorld,
	pub city: SwingCity,
	pub player_handle: BodyHandle,
	pub camera_mode: CameraMode,
	pub cam_yaw: f32,
	pub cam_pitch: f32,
	pub cam_eye: Vec3,
	pub cam_eye_init: bool,
	pub hero_yaw: f32,
	pub walk_phase: f32,
	pub flip_timer: f32,
	pub state: HeroState,
	pub active_web: Option<ActiveWeb>,
	pub grabbed_prop: Option<GrabbedProp>,
	pub preview_target: Option<WebTarget>,
	pub zip_visual: Option<ZipVisual>,
	pub zip_cooldown: f32,
	pub ring_bursts: Vec<RingBurst>,
	pub wall_normal: Vec3,
	pub prev_left_hold: bool,
	pub prev_right_hold: bool,
	pub prev_jump: bool,
	pub next_right_hand: bool,
	pub score: u32,
	pub combo: u32,
	pub combo_timer: f32,
	pub elapsed_s: f32,
	pub slow_mo: bool,
	pub paused: bool,
	pub step_counter: u64,
	pub fracture_counter: u64,
	pub fractured_meshes: HashMap<BodyHandle, Arc<(Vec<Vertex>, Vec<u32>)>>,
	pub shockwave_bursts: Vec<RingBurst>,
	pub active_vortex: Option<(Vec3, f32)>,
	pub tethers: Vec<(BodyHandle, BodyHandle)>,
	pub static_batches_arc: Arc<Vec<StaticMeshBatch>>,
	pub ground_mesh_arc: Arc<(Vec<Vertex>, Vec<u32>)>,
	pub buildings_minimap_arc: Arc<Vec<(Vec3, Vec3)>>,
	pub camera_hit_dist: f32,
}

impl SwingSimulation {
	pub fn new() -> Self {
		let mut world = PhysicsWorld::new();
		world.set_acceleration_field(Vec3::new(0.0, WORLD_GRAVITY, 0.0));
		let mut settings = *world.settings();
		settings.fixed_time_step = 1.0 / 60.0;
		settings.max_sub_steps = 4;
		world.set_settings(settings);

		let city = build_swing_city(&mut world);
		let player_handle = Self::spawn_player(&mut world, city.spawn_pos);

		let static_batches_arc = Arc::new(city.static_batches.clone());
		let ground_mesh_arc = Arc::clone(&city.ground_mesh);
		let buildings_minimap_arc = Arc::new(city.buildings_minimap.clone());

		Self {
			world,
			city,
			player_handle,
			camera_mode: CameraMode::DynamicChase,
			cam_yaw: std::f32::consts::FRAC_PI_2, // Face +Z down central avenue
			cam_pitch: 0.06,
			cam_eye: Vec3::new(0.0, 70.0, -26.0),
			cam_eye_init: false,
			hero_yaw: std::f32::consts::FRAC_PI_2,
			walk_phase: 0.0,
			flip_timer: 0.0,
			state: HeroState::Airborne,
			active_web: None,
			grabbed_prop: None,
			preview_target: None,
			zip_visual: None,
			zip_cooldown: 0.0,
			ring_bursts: Vec::new(),
			wall_normal: Vec3::ZERO,
			prev_left_hold: false,
			prev_right_hold: false,
			prev_jump: false,
			next_right_hand: true,
			score: 0,
			combo: 0,
			combo_timer: 0.0,
			elapsed_s: 0.0,
			slow_mo: false,
			paused: false,
			step_counter: 0,
			fracture_counter: 0,
			fractured_meshes: HashMap::new(),
			shockwave_bursts: Vec::new(),
			active_vortex: None,
			tethers: Vec::new(),
			static_batches_arc,
			ground_mesh_arc,
			buildings_minimap_arc,
			camera_hit_dist: 6.5,
		}
	}

	fn spawn_player(world: &mut PhysicsWorld, pos: Vec3) -> BodyHandle {
		world
			.create_body(BodyDesc {
				pose: Pose::from_position(pos),
				shape: Shape::Capsule {
					radius: PLAYER_RADIUS,
					height: PLAYER_HALF_HEIGHT * 2.0,
				},
				body_type: BodyType::Dynamic,
				mass: 72.0,
				friction: 0.05,
				restitution: 0.0,
				linear_damping: 0.04,
				angular_damping: 1.0,
				gravity_scale: PLAYER_GRAVITY_SCALE,
				use_ccd: true,
				locked_axes: LockAxis::ANGULAR_X | LockAxis::ANGULAR_Y | LockAxis::ANGULAR_Z,
				filter: CollisionFilter {
					layer: PLAYER_LAYER,
					mask: WORLD_LAYER | BUILDING_LAYER | PROP_LAYER,
				},
				..Default::default()
			})
			.expect("Failed to create Spider-Man player body")
	}

	fn detach_web(&mut self) {
		if let Some(web) = self.active_web.take()
			&& let Some(jh) = web.joint
		{
			let _ = self.world.destroy_joint(jh);
		}
	}

	fn create_web_joint(&mut self, building: BodyHandle, local_anchor_a: Vec3, max_length: f32) -> Option<JointHandle> {
		// Unilateral elastic spider-silk rope joint (slack when dist < max_length, smooth tension when taut)
		let desc = JointDesc::rope(building, self.player_handle, max_length)
			.with_anchors(local_anchor_a, Vec3::new(0.0, 0.55, 0.0))
			.with_stiffness_damping(7200.0, 110.0)
			.with_collide_connected(true);
		self.world.create_joint(desc).ok()
	}

	fn release_or_throw_prop(&mut self, throw: bool) {
		let Some(grab) = self.grabbed_prop.take() else {
			return;
		};
		let (look_dir, _, _) = compute_camera_basis(self.cam_yaw, self.cam_pitch);
		if let Ok(mut b) = self.world.body_mut(grab.body) {
			let _ = b.set_gravity_scale(1.0);
			if throw {
				let throw_vel = look_dir * 58.0 + Vec3::Y * 4.5;
				let _ = b.set_linear_velocity(throw_vel);
				let _ = b.set_angular_velocity(Vec3::new(9.0, 6.0, -7.0));
			}
			b.wake();
		}
	}

	pub fn respawn(&mut self) {
		self.detach_web();
		self.release_or_throw_prop(false);
		self.zip_visual = None;
		self.state = HeroState::Airborne;
		self.cam_yaw = std::f32::consts::FRAC_PI_2;
		self.cam_pitch = 0.06;
		self.cam_eye_init = false;
		self.hero_yaw = self.cam_yaw;
		self.flip_timer = 0.0;
		if let Ok(mut b) = self.world.body_mut(self.player_handle) {
			let _ = b.set_pose(Pose::from_position(self.city.spawn_pos));
			let _ = b.set_linear_velocity(Vec3::new(0.0, 2.0, 16.0));
			let _ = b.set_gravity_scale(PLAYER_GRAVITY_SCALE);
		}
	}

	fn fracture_glass_body(&mut self, handle: BodyHandle, impact_point: Vec3, impulse_dir: Vec3, intensity: f32) -> usize {
		if self.world.body_count() > 360 {
			return 0;
		}
		self.fracture_counter += 1;
		let pattern = VoronoiPattern::ImpactClustered {
			impact_point,
			cell_count: 10,
			concentration: 0.72,
			seed: 700 + self.fracture_counter,
		};
		let opts = FractureOptions {
			outward_impulse: 4.5,
			..FractureOptions::default()
		};
		let Ok(Some(res)) = self.world.fracture_body(handle, &pattern, opts) else {
			return 0;
		};
		self.city.dynamic_bodies.retain(|&(h, _)| h != handle);
		self.fractured_meshes.remove(&handle);
		let count = res.pieces.len();
		for fp in res.pieces {
			let mesh = Arc::new(build_indexed_triangle_mesh(&fp.piece.mesh_vertices, &fp.piece.mesh_indices));
			self.fractured_meshes.insert(fp.body, mesh);
			self.city.dynamic_bodies.push((fp.body, BuildingStyle::DestructibleGlass));
			if let Ok(mut shard) = self.world.body_mut(fp.body) {
				let _ = shard.apply_linear_impulse(impulse_dir * intensity);
			}
		}
		count
	}

	pub fn trigger_shockwave_slam(&mut self, ui_tx: &Sender<SwingNotice>, wake_ui: &dyn Fn()) {
		let (pos, _) = self.player_pose_vel();
		let radius = 36.0_f32;
		let _ = self.world.apply_explosion(&ExplosionDesc {
			center: pos,
			radius,
			impulse: 72.0,
			upwards_lift: 1.8,
			falloff: ForceFalloff::Linear,
			layer_mask: PROP_LAYER,
			occlusion_mask: u32::MAX,
		});
		self.shockwave_bursts.push(RingBurst {
			center: pos,
			radius: 2.0,
			ttl: 0.45,
		});

		let mut targets = Vec::new();
		for &(h, style) in &self.city.dynamic_bodies {
			if style == BuildingStyle::DestructibleGlass
				&& !self.fractured_meshes.contains_key(&h)
				&& let Ok(v) = self.world.body(h)
				&& (v.pose.position - pos).length() <= radius
			{
				targets.push((h, v.pose.position));
			}
		}
		if let Some(prev) = self.preview_target
			&& prev.is_prop
			&& !targets.iter().any(|&(h, _)| h == prev.body)
			&& self
				.city
				.dynamic_bodies
				.iter()
				.any(|&(h, st)| h == prev.body && st == BuildingStyle::DestructibleGlass)
			&& !self.fractured_meshes.contains_key(&prev.body)
		{
			targets.push((prev.body, prev.point));
		}
		let mut total_shards = 0_usize;
		for (h, bpos) in targets {
			let dir = (bpos - pos).normalize_or_zero();
			total_shards += self.fracture_glass_body(h, pos, dir, 16.0);
		}
		if total_shards > 0 {
			self.score += 350;
			let _ = ui_tx.send(SwingNotice::Toast {
				title: "Voronoi Glass Shatter!".to_owned(),
				message: format!("{total_shards} 3D kirik parcasi olustu (+350 puan)"),
				kind: ToastKind::Success,
			});
			wake_ui();
		}
	}

	pub fn trigger_slice_blade(&mut self, ui_tx: &Sender<SwingNotice>, wake_ui: &dyn Fn()) {
		let (player_pos, _) = self.player_pose_vel();
		let (_, aim_origin, look_dir) =
			compute_camera_aim(self.camera_mode, player_pos, self.cam_yaw, self.cam_pitch, 10.5);
		let filter = QueryFilter {
			layer_mask: PROP_LAYER,
			exclude_body: Some(self.player_handle),
			..Default::default()
		};
		let Some(hit) = self.world.raycast_filtered(aim_origin, look_dir, 140.0, filter) else {
			return;
		};
		let Some(hit_body) = hit.body else {
			return;
		};
		let style = self
			.city
			.dynamic_bodies
			.iter()
			.find(|&&(h, _)| h == hit_body)
			.map_or(BuildingStyle::DynamicCrate, |&(_, st)| st);
		let right = Vec3::new(-self.cam_yaw.sin(), 0.0, self.cam_yaw.cos()).normalize_or_zero();
		let cut_n = (right * 0.65 + Vec3::Y * 0.76).normalize_or_zero();
		let Some(plane) = Plane::try_from_point_normal(hit.position, cut_n) else {
			return;
		};
		let opts = SliceOptions {
			separation_impulse: 2.2,
			..SliceOptions::default()
		};
		if let Ok(Some(res)) = self.world.slice_body(hit_body, plane, opts) {
			self.city.dynamic_bodies.retain(|&(h, _)| h != hit_body);
			self.fractured_meshes.remove(&hit_body);
			for (bh, piece) in [
				(res.positive_body, res.positive_piece),
				(res.negative_body, res.negative_piece),
			] {
				if !matches!(piece.shape, Shape::Box { .. }) {
					let mesh = Arc::new(build_indexed_triangle_mesh(&piece.mesh_vertices, &piece.mesh_indices));
					self.fractured_meshes.insert(bh, mesh);
				}
				self.city.dynamic_bodies.push((bh, style));
			}
			self.score += 200;
			let _ = ui_tx.send(SwingNotice::Toast {
				title: "Web-Blade Kesimi!".to_owned(),
				message: "Cisim ikiye bolundu (+200 puan)".to_owned(),
				kind: ToastKind::Success,
			});
			wake_ui();
		}
	}

	pub fn trigger_web_vortex(&mut self, ui_tx: &Sender<SwingNotice>, wake_ui: &dyn Fn()) {
		if self.active_vortex.is_some() {
			self.active_vortex = None;
			return;
		}
		let (player_pos, _) = self.player_pose_vel();
		let (look_dir, _, _) = compute_camera_basis(self.cam_yaw, self.cam_pitch);
		let center = self
			.preview_target
			.map_or_else(|| player_pos + look_dir * 22.0, |t| t.point);
		self.active_vortex = Some((center, 5.5));
		let _ = ui_tx.send(SwingNotice::Toast {
			title: "Web-Vortex Aktif!".to_owned(),
			message: "Radyal cekim alani cisimleri topluyor (5.5s)".to_owned(),
			kind: ToastKind::Info,
		});
		wake_ui();
	}

	pub fn trigger_web_tether(&mut self, ui_tx: &Sender<SwingNotice>, wake_ui: &dyn Fn()) {
		let (player_pos, _) = self.player_pose_vel();

		// If holding a prop, tether it directly to whatever surface the crosshair is looking at!
		if let Some(grab) = self.grabbed_prop.take() {
			let (_, aim_origin, look_dir) =
				compute_camera_aim(self.camera_mode, player_pos, self.cam_yaw, self.cam_pitch, 10.5);
			let filter = QueryFilter {
				layer_mask: WORLD_LAYER | BUILDING_LAYER | PROP_LAYER,
				exclude_body: Some(self.player_handle),
				..Default::default()
			};
			if let Some(hit) = self.world.raycast_filtered(aim_origin, look_dir, MAX_WEB_RANGE, filter)
				&& let Some(hit_body) = hit.body
				&& hit_body != grab.body
			{
				let anchors = self
					.world
					.body(hit_body)
					.ok()
					.zip(self.world.body(grab.body).ok())
					.map(|(hv, gv)| (hv.pose.inverse_transform_point(hit.position), gv.pose.position));
				if let Some((local_a, grab_pos)) = anchors {
					let dist = (hit.position - grab_pos).length().clamp(2.5, 45.0);
					if let Ok(anchor_h) = self.world.create_body(BodyDesc {
						pose: Pose::from_position(hit.position),
						shape: Shape::Sphere { radius: 0.2 },
						body_type: BodyType::Static,
						filter: CollisionFilter {
							layer: WORLD_LAYER,
							mask: 0,
						},
						..Default::default()
					}) && self
						.world
						.create_joint(
							JointDesc::rope(hit_body, grab.body, dist * 0.65)
								.with_anchors(local_a, Vec3::ZERO)
								.with_stiffness_damping(2400.0, 55.0)
								.with_collide_connected(true),
						)
						.is_ok()
					{
						self.tethers.push((anchor_h, grab.body));
						let pull = (hit.position - grab_pos).normalize_or_zero();
						if let Ok(mut gb) = self.world.body_mut(grab.body) {
							let _ = gb.set_gravity_scale(1.0);
							let _ = gb.apply_linear_impulse(pull * 140.0);
							gb.wake();
						}
						let _ = ui_tx.send(SwingNotice::Toast {
							title: "Web-Tether!".to_owned(),
							message: "Tutulan cisim bakilan noktaya sabitlendi".to_owned(),
							kind: ToastKind::Success,
						});
						wake_ui();
						return;
					}
				}
			}
			// Restore gravity if raycast missed
			if let Ok(mut gb) = self.world.body_mut(grab.body) {
				let _ = gb.set_gravity_scale(1.0);
				gb.wake();
			}
			return;
		}

		if let Some(target) = self.preview_target {
			if target.is_prop {
				let anchor_pos = target.point + Vec3::Y * 14.0;
				if let Ok(anchor_h) = self.world.create_body(BodyDesc {
					pose: Pose::from_position(anchor_pos),
					shape: Shape::Sphere { radius: 0.25 },
					body_type: BodyType::Static,
					filter: CollisionFilter {
						layer: WORLD_LAYER,
						mask: 0,
					},
					..Default::default()
				}) && self
					.world
					.create_joint(
						JointDesc::rope(anchor_h, target.body, 11.0)
							.with_stiffness_damping(1800.0, 45.0)
							.with_collide_connected(false),
					)
					.is_ok()
				{
					self.tethers.push((anchor_h, target.body));
					if let Ok(mut b) = self.world.body_mut(target.body) {
						let _ = b.apply_linear_impulse(Vec3::Y * 120.0);
						b.wake();
					}
					let _ = ui_tx.send(SwingNotice::Toast {
						title: "Web-Tether!".to_owned(),
						message: "Cisim havaya asildi".to_owned(),
						kind: ToastKind::Info,
					});
					wake_ui();
				}
			} else {
				// Dual-Web Slingshot launch toward aimed building anchor!
				let to_tgt = (target.point - player_pos).normalize_or_zero();
				if let Ok(mut b) = self.world.body_mut(self.player_handle) {
					let _ = b.set_linear_velocity(to_tgt * 54.0 + Vec3::Y * 14.0);
					b.wake();
				}
				self.flip_timer = 0.65;
				self.zip_visual = Some(ZipVisual {
					anchor: target.point,
					ttl: 0.28,
				});
			}
		}
	}

	pub fn reset_course(&mut self) {
		for r in &mut self.city.rings {
			r.collected = false;
		}
		self.score = 0;
		self.combo = 0;
		self.combo_timer = 0.0;
		self.elapsed_s = 0.0;
		self.ring_bursts.clear();
		self.respawn();
	}

	#[must_use]
	fn player_pose_vel(&self) -> (Vec3, Vec3) {
		if let Ok(v) = self.world.body(self.player_handle) {
			(v.pose.position, v.motion.linear_velocity)
		} else {
			(self.city.spawn_pos, Vec3::ZERO)
		}
	}

	/// Casts a ray strictly along the live camera crosshair line against buildings & dynamic props.
	#[must_use]
	fn find_web_target(&self, player_pos: Vec3) -> Option<WebTarget> {
		let (look_dir, _, _) = compute_camera_basis(self.cam_yaw, self.cam_pitch);
		// Start ray from the live spring camera eye, shifted just past the player along look_dir
		// so it is 100% collinear with the screen center crosshair and never hits behind the player.
		let eye = if self.cam_eye_init {
			self.cam_eye
		} else {
			compute_camera_aim(
				self.camera_mode,
				player_pos,
				self.cam_yaw,
				self.cam_pitch,
				self.camera_hit_dist,
			)
			.0
		};
		let along = (player_pos - eye).dot(look_dir).max(0.0);
		let aim_origin = eye + look_dir * along;

		let filter = QueryFilter::from_layer_mask(BUILDING_LAYER | PROP_LAYER)
			.with_exclude_body(self.player_handle)
			.with_triggers(false);

		let hit = self
			.world
			.raycast_filtered(aim_origin, look_dir, MAX_WEB_RANGE, filter)
			.filter(|h| h.distance >= 1.5)?;
		let body = hit.body?;
		let is_prop = self
			.world
			.body(body)
			.is_ok_and(|v| (v.collider.filter.layer & PROP_LAYER) != 0);
		Some(WebTarget {
			body,
			point: hit.position,
			is_prop,
		})
	}

	/// Casts a ray strictly along the camera/mouse crosshair for Web-Zip.
	#[must_use]
	fn find_zip_target(&self, player_pos: Vec3) -> Option<(Vec3, Vec3)> {
		let (look_dir, _, _) = compute_camera_basis(self.cam_yaw, self.cam_pitch);
		let eye = if self.cam_eye_init {
			self.cam_eye
		} else {
			compute_camera_aim(
				self.camera_mode,
				player_pos,
				self.cam_yaw,
				self.cam_pitch,
				self.camera_hit_dist,
			)
			.0
		};
		let along = (player_pos - eye).dot(look_dir).max(0.0);
		let aim_origin = eye + look_dir * along;

		let filter = QueryFilter::from_layer_mask(BUILDING_LAYER | WORLD_LAYER)
			.with_exclude_body(self.player_handle)
			.with_triggers(false);

		self.world
			.raycast_filtered(aim_origin, look_dir, WEB_ZIP_RANGE, filter)
			.filter(|hit| hit.distance >= 2.5)
			.map(|hit| (hit.position, hit.normal))
	}

	pub fn trigger_web_zip(&mut self) -> bool {
		// If currently holding a webbed crate, pressing E flings it immediately!
		if self.grabbed_prop.is_some() {
			self.release_or_throw_prop(true);
			self.score += 50;
			return true;
		}
		if self.zip_cooldown > 0.0 {
			return false;
		}
		let (player_pos, _) = self.player_pose_vel();
		let Some((target, normal)) = self.find_zip_target(player_pos) else {
			return false;
		};

		// Aim slightly above the hit point so rooftop zips vault cleanly onto the roof
		let aim_pt = target + normal * 0.6 + Vec3::Y * 2.2;
		let to_target = aim_pt - player_pos;
		let dist = to_target.length();
		if dist < 2.0 {
			return false;
		}
		let dir = to_target / dist;
		let zip_speed = (dist * 1.25).clamp(32.0, 60.0);
		let vel = dir * zip_speed + Vec3::Y * 4.5;

		self.detach_web();
		self.state = HeroState::WebZipping;
		self.zip_visual = Some(ZipVisual {
			anchor: target,
			ttl: 0.36,
		});
		self.zip_cooldown = 0.75;

		if let Ok(mut b) = self.world.body_mut(self.player_handle) {
			let _ = b.set_gravity_scale(PLAYER_GRAVITY_SCALE);
			let _ = b.set_linear_velocity(vel);
		}
		true
	}

	fn check_grounded(&self, player_pos: Vec3) -> bool {
		let filter = QueryFilter::from_layer_mask(WORLD_LAYER | BUILDING_LAYER | PROP_LAYER)
			.with_exclude_body(self.player_handle)
			.with_triggers(false);
		let foot_ray_len = PLAYER_HALF_HEIGHT + PLAYER_RADIUS + 0.16;
		if let Some(hit) = self
			.world
			.raycast_filtered(player_pos, -Vec3::Y, foot_ray_len, filter)
			&& hit.normal.y > 0.65
		{
			return true;
		}
		// Fallback sphere sweep near feet for ledges
		let sweep = self.world.sweep_shape_filtered(
			&Shape::Sphere {
				radius: PLAYER_RADIUS * 0.85,
			},
			&Pose::from_position(player_pos - Vec3::Y * (PLAYER_HALF_HEIGHT * 0.6)),
			-Vec3::Y,
			PLAYER_HALF_HEIGHT * 0.4 + 0.22,
			filter,
		);
		sweep.is_some_and(|h| h.normal.y > 0.65)
	}

	fn detect_runnable_wall(&self, player_pos: Vec3, flat_fwd: Vec3, right: Vec3) -> Option<Vec3> {
		let filter = QueryFilter::from_layer_mask(BUILDING_LAYER)
			.with_exclude_body(self.player_handle)
			.with_triggers(false);
		let probe_dirs = [
			flat_fwd,
			-flat_fwd,
			right,
			-right,
			(flat_fwd + right).normalize_or_zero(),
			(flat_fwd - right).normalize_or_zero(),
		];
		for dir in probe_dirs {
			if let Some(hit) = self.world.raycast_filtered(player_pos, dir, 1.35, filter)
				&& hit.normal.y.abs() < 0.32
			{
				return Some(hit.normal);
			}
		}
		None
	}

	fn update_spring_camera(&mut self, player_pos: Vec3, player_vel: Vec3, dt: f32) {
		let speed = player_vel.length();
		let speed_ratio = ((speed - 12.0) / 52.0).clamp(0.0, 1.0);
		let desired_dist = match self.camera_mode {
			CameraMode::DynamicChase => 7.2 + speed_ratio * 2.6,
			CameraMode::Close => 4.4,
			CameraMode::FirstPerson => 0.0,
		};
		let (look_dir, _, right) = compute_camera_basis(self.cam_yaw, self.cam_pitch);
		let pivot = match self.camera_mode {
			CameraMode::DynamicChase => player_pos + Vec3::Y * 1.15 + right * 0.45,
			CameraMode::Close => player_pos + Vec3::Y * 1.0 + right * 0.38,
			CameraMode::FirstPerson => player_pos + Vec3::Y * PLAYER_EYE_OFFSET,
		};

		if desired_dist <= 0.1 {
			self.camera_hit_dist = 0.0;
			self.cam_eye = pivot;
			self.cam_eye_init = true;
			return;
		}

		let filter = QueryFilter::from_layer_mask(WORLD_LAYER | BUILDING_LAYER)
			.with_exclude_body(self.player_handle)
			.with_triggers(false);
		if let Some(hit) = self
			.world
			.raycast_filtered(pivot, -look_dir, desired_dist, filter)
		{
			self.camera_hit_dist = (hit.distance - 0.35).max(1.2);
		} else {
			self.camera_hit_dist = desired_dist;
		}

		let desired_eye = pivot - look_dir * self.camera_hit_dist;
		if !self.cam_eye_init {
			self.cam_eye = desired_eye;
			self.cam_eye_init = true;
		} else {
			// Smooth spring lag while swinging/airborne so the hero visibly whips ahead of the camera!
			let follow_rate = match self.state {
				HeroState::Swinging | HeroState::Reeling => 11.5,
				HeroState::Airborne | HeroState::WebZipping => 14.0,
				HeroState::Grounded | HeroState::WallRunning => 18.0,
			};
			let alpha = 1.0 - (-follow_rate * dt).exp();
			self.cam_eye = self.cam_eye + (desired_eye - self.cam_eye) * alpha;
		}
	}

	pub fn step_fixed(&mut self, keys: InputKeys, dt: f32, ui_tx: &Sender<SwingNotice>, wake_ui: &dyn Fn()) {
		if self.paused {
			return;
		}
		let sim_dt = if self.slow_mo { dt * 0.35 } else { dt };
		self.elapsed_s += sim_dt;
		self.zip_cooldown = (self.zip_cooldown - sim_dt).max(0.0);
		self.flip_timer = (self.flip_timer - sim_dt).max(0.0);

		if self.combo_timer > 0.0 {
			self.combo_timer = (self.combo_timer - sim_dt).max(0.0);
			if self.combo_timer <= 0.0 {
				self.combo = 0;
			}
		}

		if let Some(z) = &mut self.zip_visual {
			z.ttl -= sim_dt;
			if z.ttl <= 0.0 {
				self.zip_visual = None;
			}
		}

		for b in &mut self.ring_bursts {
			b.ttl -= sim_dt;
			b.radius += 18.0 * sim_dt;
		}
		self.ring_bursts.retain(|b| b.ttl > 0.0);

		// Keyboard / edge camera yaw turning
		let mut yaw_turn = keys.edge_turn * 2.1;
		if keys.look_left {
			yaw_turn -= 2.4;
		}
		if keys.look_right {
			yaw_turn += 2.4;
		}
		self.cam_yaw += yaw_turn * dt;

		let (player_pos, mut vel) = self.player_pose_vel();
		let (_, flat_fwd, right) = compute_camera_basis(self.cam_yaw, self.cam_pitch);
		let grounded = self.check_grounded(player_pos);

		// Always update live target preview for HUD & 3D target reticle
		self.preview_target = self.find_web_target(player_pos);

		let left_hold = keys.web_reel_hold;
		let right_hold = keys.web_swing_hold;
		let left_just_pressed = left_hold && !self.prev_left_hold;
		let right_just_pressed = right_hold && !self.prev_right_hold;
		let jump_just_pressed = keys.jump && !self.prev_jump;

		// Right Click = Unilateral physical web-rope on dynamic crates (never drags the player!)
		if self.grabbed_prop.is_some() {
			if !right_hold {
				self.release_or_throw_prop(false);
			} else if let Some(mut grab) = self.grabbed_prop {
				grab.hold_time += sim_dt;
				grab.rope_len = (grab.rope_len - 10.0 * sim_dt).max(4.8);
				let hand_pos = player_pos + Vec3::new(0.0, 0.55, 0.0);
				if let Ok(mut b) = self.world.body_mut(grab.body) {
					let world_anchor = b.pose().transform_point(grab.local_anchor);
					grab.world_pos = world_anchor;
					let to_hand = hand_pos - world_anchor;
					let dist = to_hand.length();
					if dist > grab.rope_len && dist > 1e-4 {
						let dir = to_hand / dist;
						let stretch = dist - grab.rope_len;
						let crate_vel = b.linear_velocity();
						let rel_along = (crate_vel - vel).dot(dir);
						let mass = b.view().mass_props.mass.max(1.0);
						let pull_mag =
							((stretch * 120.0 - rel_along * 14.0) * mass * sim_dt).clamp(0.0, mass * 160.0 * sim_dt);
						let lift = Vec3::Y * (10.0 * mass * sim_dt);
						let _ = b.apply_impulse_at_point(dir * pull_mag + lift, world_anchor);
					}
					b.wake();
					self.grabbed_prop = Some(grab);
				} else {
					self.release_or_throw_prop(false);
				}
			}
		} else if right_just_pressed
			&& let Some(target) = self.preview_target
			&& target.is_prop
		{
			let local_anchor = self
				.world
				.body(target.body)
				.map(|b| b.pose.orientation.conjugate() * (target.point - b.pose.position))
				.unwrap_or(Vec3::ZERO);
			let hand_pos = player_pos + Vec3::new(0.0, 0.55, 0.0);
			let rope_len = (hand_pos - target.point).length().clamp(4.5, 45.0);
			if let Ok(mut b) = self.world.body_mut(target.body) {
				let _ = b.set_gravity_scale(1.0);
				b.wake();
			}
			self.grabbed_prop = Some(GrabbedProp {
				body: target.body,
				world_pos: target.point,
				hold_time: 0.0,
				local_anchor,
				rope_len,
			});
			self.next_right_hand = !self.next_right_hand;
		}

		// Left Click = Wall / Building Web-Swing (works independently even while holding a box with RMB!)
		if left_just_pressed || (left_hold && self.active_web.is_none() && !grounded) {
			if let Some(target) = self.preview_target
				&& !target.is_prop
			{
				let local_anchor = self
					.world
					.body(target.body)
					.map(|b| b.pose.orientation.conjugate() * (target.point - b.pose.position))
					.unwrap_or(Vec3::ZERO);
				let player_attach = player_pos + Vec3::new(0.0, 0.55, 0.0);
				let dist = (player_attach - target.point).length();
				let initial_len = (dist * 0.97).clamp(MIN_WEB_LENGTH, MAX_WEB_RANGE);
				let joint = self.create_web_joint(target.body, local_anchor, initial_len);
				self.active_web = Some(ActiveWeb {
					anchor: target.point,
					length: initial_len,
					taut: true,
					reeling: keys.reel_or_sprint,
					right_hand: self.next_right_hand,
					joint,
				});
				self.next_right_hand = !self.next_right_hand;
				if vel.length() < 10.0 {
					vel += flat_fwd * 8.0;
				}
			}
		} else if !left_hold {
			self.detach_web();
		}

		// Movement input vector
		let mut move_in = Vec3::ZERO;
		if keys.forward {
			move_in += flat_fwd;
		}
		if keys.backward {
			move_in -= flat_fwd;
		}
		if keys.right {
			move_in += right;
		}
		if keys.left {
			move_in -= right;
		}
		let move_dir = move_in.normalize_or_zero();

		let mut gravity_scale = PLAYER_GRAVITY_SCALE;

		if let Some(mut web) = self.active_web {
			// Left Click = Original Reel-In / Swing behavior
			let is_reeling = keys.web_reel_hold;
			web.reeling = is_reeling;
			self.state = if is_reeling {
				HeroState::Reeling
			} else {
				HeroState::Swinging
			};

			// Swing-Jump acrobatic release boost + mid-air somersault flip!
			if jump_just_pressed {
				self.detach_web();
				self.state = HeroState::Airborne;
				self.flip_timer = 0.65;
				let launch_fwd = Vec3::new(vel.x, 0.0, vel.z).normalize_or_zero();
				let dir = if launch_fwd.length_squared() > 0.1 {
					launch_fwd
				} else {
					flat_fwd
				};
				vel.y = vel.y.max(5.0) + 14.5;
				vel += dir * 9.0;
				self.score += 35;
			} else {
				let player_attach = player_pos + Vec3::new(0.0, 0.55, 0.0);
				let to_anchor = web.anchor - player_attach;
				let dist = to_anchor.length();

				if is_reeling {
					// Reel-In Mode (Left Mouse Hold): smoothly shorten Baryon Rope joint & pull toward anchor
					let pull_speed = if keys.reel_or_sprint { 48.0 } else { 34.0 };
					let new_len = (dist - pull_speed * sim_dt).max(MIN_WEB_LENGTH).min(web.length);
					web.length = new_len;
					if let Some(jh) = web.joint
						&& let Ok(mut jm) = self.world.joint_mut(jh)
					{
						let _ = jm.set_rope_max_length(web.length);
					}
					if dist > 1e-4 {
						let pull_dir = to_anchor / dist;
						let accel = if keys.reel_or_sprint { 78.0 } else { 54.0 };
						vel += pull_dir * (accel * sim_dt);
						if move_dir.length_squared() > 0.01 {
							vel += move_dir * (16.0 * sim_dt);
						}
					}
					web.taut = true;
				} else {
					// Hinge / Pendulum Swing Mode (Right Mouse Hold): true unilateral Baryon Rope!
					if keys.reel_or_sprint {
						web.length = (web.length - 20.0 * sim_dt).max(MIN_WEB_LENGTH);
					}

					// Ground-skim curve: if swinging low and diving toward the street, gently reel up so you skim smoothly
					if player_pos.y < 6.5 && vel.y < -1.0 && web.anchor.y > player_pos.y + 4.0 {
						web.length = (web.length - 14.0 * sim_dt).max(MIN_WEB_LENGTH);
						vel.y += 24.0 * sim_dt;
					}

					if let Some(jh) = web.joint
						&& let Ok(mut jm) = self.world.joint_mut(jh)
					{
						let _ = jm.set_rope_max_length(web.length);
					}

					web.taut = dist >= web.length * 0.96;

					if dist > 1e-4 {
						let radial_dir = -to_anchor / dist; // anchor -> player

						// Spider-Man Pendulum Whip: convert downward fall/radial speed into forward tangential momentum!
						if web.taut {
							let radial_out = vel.dot(radial_dir);
							if radial_out > 1.5 {
								let swing_fwd = (flat_fwd - radial_dir * flat_fwd.dot(radial_dir)).normalize_or_zero();
								if swing_fwd.length_squared() > 0.01 {
									vel += swing_fwd * (radial_out * 0.55 * sim_dt * 12.0).min(18.0 * sim_dt);
								}
							}
						}

						// Swing pump & lateral steering projected onto pendulum tangent plane
						if move_dir.length_squared() > 0.01 {
							let tangent_in = (move_dir - radial_dir * move_dir.dot(radial_dir)).normalize_or_zero();
							let bottom_bonus = if radial_dir.y < -0.25 { 1.65 } else { 1.05 };
							vel += tangent_in * (24.0 * bottom_bonus * sim_dt);
						}
					}
				}

				self.active_web = Some(web);
			}
		} else if grounded {
			self.state = HeroState::Grounded;
			let max_speed = if keys.reel_or_sprint { 16.5 } else { 10.5 };
			let target_vx = move_dir.x * max_speed;
			let target_vz = move_dir.z * max_speed;
			let accel = 14.0 * sim_dt;
			vel.x += (target_vx - vel.x) * accel.min(1.0);
			vel.z += (target_vz - vel.z) * accel.min(1.0);

			let horiz_spd = (vel.x * vel.x + vel.z * vel.z).sqrt();
			if horiz_spd > 0.5 {
				self.walk_phase += horiz_spd * sim_dt * 1.4;
			}

			if jump_just_pressed {
				vel.y = 14.5;
				vel += move_dir * 3.0;
				self.state = HeroState::Airborne;
			}
		} else {
			// Airborne: stick to wall if already clinging or moving into a building wall
			let was_on_wall = self.state == HeroState::WallRunning;
			let wall = if was_on_wall || keys.forward || keys.reel_or_sprint {
				self.detect_runnable_wall(player_pos, flat_fwd, right)
			} else {
				None
			};

			if let Some(wn) = wall {
				self.state = HeroState::WallRunning;
				self.wall_normal = wn;
				gravity_scale = 0.0;

				let wall_up = Vec3::Y;
				let wall_tangent = (flat_fwd - wn * flat_fwd.dot(wn)).normalize_or_zero();
				let run_speed = 15.0;

				let desired_vel = if keys.reel_or_sprint {
					// Shift held on wall: descend smoothly down the wall
					Vec3::new(0.0, -14.0, 0.0)
				} else if keys.forward && self.cam_pitch < -0.22 {
					wall_up * run_speed + wall_tangent * 4.0
				} else if keys.forward {
					wall_tangent * run_speed + wall_up * 7.5
				} else if keys.backward {
					-wall_tangent * (run_speed * 0.7)
				} else if keys.left || keys.right {
					let side = (move_dir - wn * move_dir.dot(wn)).normalize_or_zero();
					side * (run_speed * 0.75)
				} else {
					// Holding still on wall: cling without falling
					Vec3::ZERO
				};

				vel = vel + (desired_vel - vel) * (12.0 * sim_dt).min(1.0);
				// Keep gently pressed against wall so cling doesn't drift off
				vel -= wn * 2.0 * sim_dt;
				if desired_vel.length_squared() > 0.25 {
					self.walk_phase += run_speed * sim_dt * 1.1;
				}

				if jump_just_pressed {
					vel = wn * 13.5 + Vec3::Y * 14.0 + flat_fwd * 6.5;
					self.state = HeroState::Airborne;
					gravity_scale = PLAYER_GRAVITY_SCALE;
				}
			} else {
				if self.zip_visual.is_none() {
					self.state = HeroState::Airborne;
				}
				// Responsive mid-air control
				vel += move_dir * (11.0 * sim_dt);
				// Dive bomb to convert altitude into huge swing speed
				if keys.dive {
					vel.y -= 26.0 * sim_dt;
				}
			}
		}

		// Quadratic aerodynamic drag so high-speed megacity swinging feels exhilarating (~260 km/h max)
		let speed = vel.length();
		if speed > 72.0 {
			vel *= 72.0 / speed;
		} else if speed > 28.0 {
			let drag = 0.0028 * (speed - 28.0) * sim_dt;
			vel *= (1.0 - drag).max(0.94);
		}

		// Face velocity or camera direction
		let horiz_vel = Vec3::new(vel.x, 0.0, vel.z);
		if horiz_vel.length_squared() > 2.0 {
			let target_yaw = horiz_vel.z.atan2(horiz_vel.x);
			let mut diff = target_yaw - self.hero_yaw;
			while diff > std::f32::consts::PI {
				diff -= std::f32::consts::TAU;
			}
			while diff < -std::f32::consts::PI {
				diff += std::f32::consts::TAU;
			}
			self.hero_yaw += diff * (10.0 * sim_dt).min(1.0);
		}

		if let Ok(mut b) = self.world.body_mut(self.player_handle) {
			let _ = b.set_gravity_scale(gravity_scale);
			let _ = b.set_linear_velocity(vel);
			b.wake();
		}

		for b in &mut self.shockwave_bursts {
			b.ttl -= sim_dt;
			b.radius += 52.0 * sim_dt;
		}
		self.shockwave_bursts.retain(|b| b.ttl > 0.0);

		// Apply Baryon BuoyancyFluid (Central Park Lake)
		let lake = BuoyancyFluid {
			surface: Plane {
				normal: Vec3::Y,
				distance: 1.2,
			},
			density: 1150.0,
			flow_velocity: Vec3::new(2.5, 0.0, 1.5),
			linear_drag: 2.4,
			angular_drag: 1.8,
			bounds: Some(Aabb::new(Vec3::new(-24.0, -2.0, -24.0), Vec3::new(24.0, 2.0, 24.0))),
			..Default::default()
		};
		let _ = self.world.apply_buoyancy(&lake);

		// Apply Baryon GravityZoneDesc (Zero-G Anomaly Dome)
		let zg = self.city.zero_g_zone;
		let _ = self.world.apply_gravity_zone(&GravityZoneDesc {
			region: FieldRegion::Box {
				center: zg.center,
				half_extents: zg.half_extents,
				orientation: Quat::IDENTITY,
			},
			acceleration: Vec3::new(0.0, 2.0, 0.0),
			override_world_gravity: true,
			layer_mask: PLAYER_LAYER | PROP_LAYER,
		});

		// Apply Baryon RadialForceFieldDesc (Web-Vortex)
		if let Some((v_center, ttl)) = &mut self.active_vortex {
			*ttl -= sim_dt;
			let _ = self.world.apply_radial_force_field(&RadialForceFieldDesc {
				center: *v_center,
				radius: 26.0,
				strength: 42.0,
				falloff: ForceFalloff::Constant,
				acceleration_mode: true,
				layer_mask: PROP_LAYER,
			});
			if *ttl <= 0.0 {
				self.active_vortex = None;
			}
		}

		// Step Baryon RaycastVehicle city cars
		for (veh, chassis) in &mut self.city.vehicles {
			let speed = veh.forward_speed();
			let throttle = if speed < 18.0 { 0.65 } else { 0.20 };
			veh.set_control(VehicleControl {
				throttle,
				..Default::default()
			});
			let _ = veh.step(&mut self.world, sim_dt);
			if let Ok(v) = self.world.body(*chassis)
				&& (v.pose.position.x.abs() > 260.0 || v.pose.position.z.abs() > 260.0)
				&& let Ok(mut bm) = self.world.body_mut(*chassis)
			{
				let mut p = *bm.pose();
				p.position.x = -p.position.x * 0.9;
				p.position.z = -p.position.z * 0.9;
				let _ = bm.set_pose(p);
			}
		}

		// Apply Baryon WindFieldDesc thermal updrafts to player & dynamic props
		let sim_time = (self.step_counter as f32) * sim_dt;
		for zone in &self.city.updrafts {
			let _ = self.world.apply_wind_field(&WindFieldDesc {
				region: FieldRegion::Box {
					center: zone.center,
					half_extents: zone.half_extents,
					orientation: baryon::math::Quat::IDENTITY,
				},
				velocity: Vec3::new(0.0, 34.0, 0.0),
				drag_coefficient: 1.85,
				turbulence: 2.4,
				time: sim_time,
				layer_mask: PLAYER_LAYER | PROP_LAYER,
			});
		}

		// Match Baryon's fixed_time_step to sim_dt so both normal and Slow-Mo step smoothly every frame
		let mut cfg = *self.world.settings();
		if (cfg.fixed_time_step - sim_dt).abs() > 1e-5 {
			cfg.fixed_time_step = sim_dt;
			self.world.set_settings(cfg);
		}
		self.world.step(sim_dt);
		self.step_counter += 1;

		// Fracture any DestructibleGlass monolith that took a hard impact
		let mut impact_targets = Vec::new();
		for ev in self.world.last_contact_impulse_events() {
			if ev.total_normal_impulse < 180.0 {
				continue;
			}
			for candidate in [ev.body_a, ev.body_b] {
				if self
					.city
					.dynamic_bodies
					.iter()
					.any(|&(h, st)| h == candidate && st == BuildingStyle::DestructibleGlass)
					&& !self.fractured_meshes.contains_key(&candidate)
				{
					impact_targets.push((candidate, ev.impact_point, ev.normal));
				}
			}
		}
		for (h, pt, n) in impact_targets {
			let _ = self.fracture_glass_body(h, pt, n, 8.0);
		}

		// Check breakable crane rope joints
		let broken: Vec<JointHandle> = self
			.world
			.last_joint_break_events()
			.iter()
			.map(|ev| ev.joint)
			.collect();
		if !broken.is_empty() {
			let mut snapped_any = false;
			self.city.crane_loads.retain(|&(jh, _, _)| {
				if broken.contains(&jh) {
					snapped_any = true;
					false
				} else {
					true
				}
			});
			if snapped_any {
				self.score += 500;
				let _ = ui_tx.send(SwingNotice::Toast {
					title: "Vinc Halati Koptu!".to_owned(),
					message: "Rope break_force tetiklendi (+500 puan)".to_owned(),
					kind: ToastKind::Info,
				});
				wake_ui();
			}
		}

		let (new_pos, new_vel) = self.player_pose_vel();
		if new_pos.y < -30.0 || new_pos.x.abs() > 1650.0 || new_pos.z.abs() > 1650.0 {
			self.respawn();
		}

		// Check Sky Ring collection
		let mut newly_collected = 0_usize;
		let total_rings = self.city.rings.len();
		for ring in &mut self.city.rings {
			if !ring.collected && (new_pos - ring.center).length() <= ring.radius + 1.2 {
				ring.collected = true;
				newly_collected += 1;
				self.combo += 1;
				self.combo_timer = 10.0;
				let pts = 250 * self.combo;
				self.score += pts;
				self.ring_bursts.push(RingBurst {
					center: ring.center,
					radius: ring.radius,
					ttl: 0.45,
				});
			}
		}

		if newly_collected > 0 {
			let done = self.city.rings.iter().filter(|r| r.collected).count();
			if done == total_rings {
				let _ = ui_tx.send(SwingNotice::Toast {
					title: "Parkur Tamamlandi!".to_owned(),
					message: format!("Skor: {} | Sure: {:.1}s", self.score, self.elapsed_s),
					kind: ToastKind::Success,
				});
			} else {
				let _ = ui_tx.send(SwingNotice::Toast {
					title: format!("Halka {done}/{total_rings}!"),
					message: format!("Combo x{} | +{} puan", self.combo, 250 * self.combo),
					kind: ToastKind::Info,
				});
			}
			wake_ui();
		}

		self.update_spring_camera(new_pos, new_vel, sim_dt);

		self.prev_left_hold = left_hold;
		self.prev_right_hold = right_hold;
		self.prev_jump = keys.jump;
	}

	#[must_use]
	pub fn build_render_frame(&self) -> SwingRenderFrame {
		let (player_pos, player_vel) = self.player_pose_vel();
		let mut bodies = Vec::with_capacity(self.city.dynamic_bodies.len());
		for &(h, style) in &self.city.dynamic_bodies {
			if let Ok(v) = self.world.body(h) {
				bodies.push(RenderBody {
					pose: *v.pose,
					shape: v.collider.shape.clone(),
					style,
					fractured_mesh: self.fractured_meshes.get(&h).map(Arc::clone),
				});
			}
		}

		let crane_cables: Vec<(Vec3, Vec3)> = self
			.city
			.crane_loads
			.iter()
			.filter_map(|&(_, load_h, anchor_pos)| {
				self.world
					.body(load_h)
					.ok()
					.map(|v| (anchor_pos, v.pose.position + Vec3::Y * 1.6))
			})
			.chain(self.tethers.iter().filter_map(|&(a, b)| {
				let pa = self.world.body(a).ok()?.pose.position;
				let pb = self.world.body(b).ok()?.pose.position;
				Some((pa, pb))
			}))
			.collect();

		let vehicle_frames: Vec<(Pose, Vec<(Pose, f32)>)> = self
			.city
			.vehicles
			.iter()
			.filter_map(|(veh, chassis)| {
				let c_pose = *self.world.body(*chassis).ok()?.pose;
				let wheels = veh
					.wheels()
					.iter()
					.zip(veh.wheel_states().iter())
					.map(|(wd, ws)| (ws.wheel_pose, wd.radius))
					.collect();
				Some((c_pose, wheels))
			})
			.collect();

		let rings_collected = self.city.rings.iter().filter(|r| r.collected).count();
		let speed_kmh = player_vel.length() * 3.6;

		SwingRenderFrame {
			bodies,
			static_batches: Arc::clone(&self.static_batches_arc),
			ground_mesh: Arc::clone(&self.ground_mesh_arc),
			hero: RenderHero {
				position: player_pos,
				velocity: player_vel,
				yaw: self.hero_yaw,
				walk_phase: self.walk_phase,
				flip_timer: self.flip_timer,
				state: self.state,
				active_web: self.active_web,
				grabbed_prop: self.grabbed_prop,
			},
			cam_eye: self.cam_eye,
			cam_yaw: self.cam_yaw,
			cam_pitch: self.cam_pitch,
			preview_anchor: self.preview_target.map(|t| t.point),
			preview_is_prop: self.preview_target.is_some_and(|t| t.is_prop),
			zip_visual: self.zip_visual,
			rings: self.city.rings.clone(),
			ring_bursts: self.ring_bursts.clone(),
			shockwave_bursts: self.shockwave_bursts.clone(),
			updrafts: self.city.updrafts.clone(),
			zero_g_zone: self.city.zero_g_zone,
			active_vortex: self.active_vortex,
			vehicles: vehicle_frames,
			crane_cables,
			buildings_minimap: Arc::clone(&self.buildings_minimap_arc),
			hud: SwingHudState {
				state: self.state,
				speed_kmh,
				altitude_m: (player_pos.y - (PLAYER_HALF_HEIGHT + PLAYER_RADIUS)).max(0.0),
				score: self.score,
				combo: self.combo,
				rings_collected,
				rings_total: self.city.rings.len(),
				web_attached: self.active_web.is_some(),
				web_taut: self.active_web.is_some_and(|w| w.taut),
				has_target: self.preview_target.is_some(),
				target_is_prop: self.preview_target.is_some_and(|t| t.is_prop),
				holding_prop: self.grabbed_prop.is_some(),
				slow_mo: self.slow_mo,
				paused: self.paused,
				elapsed_s: self.elapsed_s,
			},
		}
	}
}

pub fn spawn_game_thread(
	cmd_rx: Receiver<SwingCommand>,
	ui_tx: Sender<SwingNotice>,
	input_keys: Arc<Mutex<InputKeys>>,
	latest_frame: Arc<Mutex<Arc<SwingRenderFrame>>>,
	sim_gen: Arc<AtomicU64>,
	render_signal: Arc<RenderSignal>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-swing-sim".to_owned())
		.spawn(move || {
			let mut sim = SwingSimulation::new();
			// Start with an initial forward push so the player immediately glides into the skyline!
			if let Ok(mut b) = sim.world.body_mut(sim.player_handle) {
				let _ = b.set_linear_velocity(Vec3::new(0.0, 2.0, 14.0));
			}

			let publish = |sim: &SwingSimulation| {
				let frame = Arc::new(sim.build_render_frame());
				if let Ok(mut guard) = latest_frame.lock() {
					*guard = frame;
				}
				sim_gen.fetch_add(1, Ordering::Release);
				render_signal.notify();
			};
			publish(&sim);

			let fixed_dt = 1.0 / 60.0_f32;
			let target_frame = Duration::from_micros(16_667);
			let mut last_tick = Instant::now();
			let mut accum = 0.0_f32;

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
						SwingCommand::WebZip => {
							if sim.trigger_web_zip() {
								mutated = true;
							}
						}
						SwingCommand::ShockwaveSlam => {
							sim.trigger_shockwave_slam(&ui_tx, &*wake_ui);
							mutated = true;
						}
						SwingCommand::SliceBlade => {
							sim.trigger_slice_blade(&ui_tx, &*wake_ui);
							mutated = true;
						}
						SwingCommand::WebVortex => {
							sim.trigger_web_vortex(&ui_tx, &*wake_ui);
							mutated = true;
						}
						SwingCommand::WebTether => {
							sim.trigger_web_tether(&ui_tx, &*wake_ui);
							mutated = true;
						}
						SwingCommand::SetCameraMode(mode) => {
							sim.camera_mode = mode;
							mutated = true;
						}
						SwingCommand::ToggleSlowMo => {
							sim.slow_mo = !sim.slow_mo;
							let _ = ui_tx.send(SwingNotice::SlowMoChanged(sim.slow_mo));
							wake_ui();
							mutated = true;
						}
						SwingCommand::Respawn => {
							sim.respawn();
							let _ = ui_tx.send(SwingNotice::Toast {
								title: "Respawn".to_owned(),
								message: "Merkez bulvarin uzerinden tekrar basladin.".to_owned(),
								kind: ToastKind::Info,
							});
							wake_ui();
							mutated = true;
						}
						SwingCommand::ResetCourse => {
							sim.reset_course();
							let _ = ui_tx.send(SwingNotice::Toast {
								title: "Parkur Sifirlandi".to_owned(),
								message: "12 gokyuzu halkasi yeniden aktif!".to_owned(),
								kind: ToastKind::Info,
							});
							wake_ui();
							mutated = true;
						}
						SwingCommand::TogglePause => {
							sim.paused = !sim.paused;
							last_tick = Instant::now();
							let _ = ui_tx.send(SwingNotice::PauseChanged(sim.paused));
							wake_ui();
							mutated = true;
						}
						SwingCommand::LookDelta(dx, dy) => {
							sim.cam_yaw += dx * 0.0042;
							sim.cam_pitch = (sim.cam_pitch + dy * 0.0036).clamp(-1.15, 1.15);
							mutated = true;
						}
						SwingCommand::Shutdown => {
							should_exit = true;
						}
					}
				}

				if should_exit {
					break;
				}

				if !sim.paused {
					let now = Instant::now();
					let elapsed = now.duration_since(last_tick).as_secs_f32().min(0.05);
					last_tick = now;
					accum += elapsed;

					let keys = input_keys.lock().map(|k| *k).unwrap_or_default();
					let mut steps = 0;
					while accum >= fixed_dt && steps < 4 {
						sim.step_fixed(keys, fixed_dt, &ui_tx, wake_ui.as_ref());
						accum -= fixed_dt;
						steps += 1;
						mutated = true;
					}
					if steps == 4 {
						accum = 0.0;
					}
				}

				if mutated {
					publish(&sim);
				}

				let frame_elapsed = last_tick.elapsed();
				if !sim.paused && frame_elapsed < target_frame {
					thread::sleep(Duration::from_millis(2));
				}
			}
		})
		.expect("Failed to spawn baryon-swing-sim thread")
}
