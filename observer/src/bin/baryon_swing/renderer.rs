// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::game::{
	ActiveWeb, CameraMode, GrabbedProp, HeroState, RingBurst, SwingHudState, ZipVisual, compute_camera_basis,
};
use crate::textures::{SwingMaterials, build_swing_materials};
use crate::viewport::SwingViewportShared;
use crate::world_gen::{BuildingStyle, SkyRing, StaticMeshBatch, UpdraftZone};
use baryon::Shape;
use baryon::math::{Pose, Quat, Vec3};
use mochi_scene::Vertex;
pub use observer::mochi_engine::RenderSignal;
use observer::mochi_engine::{MochiGpuContext, MochiRenderEvent, to_mochi_vec3};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct RenderBody {
	pub pose: Pose,
	pub shape: Shape,
	pub style: BuildingStyle,
	pub fractured_mesh: Option<Arc<(Vec<Vertex>, Vec<u32>)>>,
}

#[derive(Debug, Clone, Copy)]
pub struct RenderHero {
	pub position: Vec3,
	pub velocity: Vec3,
	pub yaw: f32,
	pub walk_phase: f32,
	pub flip_timer: f32,
	pub state: HeroState,
	pub active_web: Option<ActiveWeb>,
	pub grabbed_prop: Option<GrabbedProp>,
}

#[derive(Debug, Clone)]
pub struct SwingRenderFrame {
	pub bodies: Vec<RenderBody>,
	pub static_batches: Arc<Vec<StaticMeshBatch>>,
	pub ground_mesh: Arc<(Vec<Vertex>, Vec<u32>)>,
	pub hero: RenderHero,
	pub cam_eye: Vec3,
	pub cam_yaw: f32,
	pub cam_pitch: f32,
	pub preview_anchor: Option<Vec3>,
	pub preview_is_prop: bool,
	pub zip_visual: Option<ZipVisual>,
	pub rings: Vec<SkyRing>,
	pub ring_bursts: Vec<RingBurst>,
	pub shockwave_bursts: Vec<RingBurst>,
	pub updrafts: Vec<UpdraftZone>,
	pub zero_g_zone: UpdraftZone,
	pub active_vortex: Option<(Vec3, f32)>,
	pub vehicles: Vec<(Pose, Vec<(Pose, f32)>)>,
	pub crane_cables: Vec<(Vec3, Vec3)>,
	pub buildings_minimap: Arc<Vec<(Vec3, Vec3)>>,
	pub hud: SwingHudState,
}

pub struct SwingCameraState {
	eye: Vec3,
	target: Vec3,
	fov: f32,
	initialized: bool,
}

impl Default for SwingCameraState {
	fn default() -> Self {
		Self {
			eye: Vec3::new(0.0, 24.0, -16.0),
			target: Vec3::new(0.0, 22.0, 12.0),
			fov: 60.0,
			initialized: false,
		}
	}
}

impl SwingCameraState {
	pub fn update(&mut self, mode: CameraMode, frame: &SwingRenderFrame, dt: f32) -> (Vec3, Vec3, f32) {
		let (look_dir, _, _) = compute_camera_basis(frame.cam_yaw, frame.cam_pitch);
		let speed = frame.hero.velocity.length();
		let speed_ratio = ((speed - 12.0) / 52.0).clamp(0.0, 1.0);
		let desired_eye = frame.cam_eye;
		let desired_target = desired_eye + look_dir * 32.0;
		let desired_fov = match mode {
			CameraMode::DynamicChase => 58.0 + speed_ratio * 26.0,
			CameraMode::Close => 62.0 + speed_ratio * 18.0,
			CameraMode::FirstPerson => 72.0 + speed_ratio * 14.0,
		};

		if !self.initialized || mode == CameraMode::FirstPerson {
			self.eye = desired_eye;
			self.target = desired_target;
			self.fov = desired_fov;
			self.initialized = true;
		} else {
			let dt_c = dt.clamp(0.001, 0.05);
			let a_fov = 1.0 - (-7.0 * dt_c).exp();
			self.eye = desired_eye;
			self.target = desired_target;
			self.fov += (desired_fov - self.fov) * a_fov;
		}

		(self.eye, self.target, self.fov)
	}
}

/// Renders the stylized Spider-Man hero (red/blue suit, white eyes, dynamic swing lean & somersault flips)
/// and returns the world-space hand position for web attachment.
fn spawn_hero(
	mochi: &mut MochiGpuContext,
	materials: Option<&SwingMaterials>,
	hero: &RenderHero,
	hide_body: bool,
) -> Vec3 {
	let flip_angle = if hero.flip_timer > 0.0 {
		let progress = 1.0 - (hero.flip_timer / 0.65).clamp(0.0, 1.0);
		-progress * std::f32::consts::TAU
	} else {
		0.0
	};
	let (pitch_tilt, roll_bank) = if hero.flip_timer > 0.0 {
		(flip_angle, 0.0)
	} else if let Some(web) = hero.active_web {
		// Align Spider-Man's body with the pendulum arc & lean into lateral velocity
		let to_anchor = (web.anchor - hero.position).normalize_or_zero();
		let fwd = Vec3::new(hero.yaw.cos(), 0.0, hero.yaw.sin());
		let side = Vec3::new(-hero.yaw.sin(), 0.0, hero.yaw.cos());
		let pitch = (-to_anchor.dot(fwd) * 0.72 + hero.velocity.y * 0.015).clamp(-0.95, 0.95);
		let roll = (to_anchor.dot(side) * 0.65).clamp(-0.65, 0.65);
		(pitch, roll)
	} else {
		match hero.state {
			HeroState::Airborne | HeroState::WebZipping => {
				let pitch = (hero.velocity.y * 0.022).clamp(-0.75, 0.65);
				(pitch, 0.0)
			}
			HeroState::WallRunning => (-0.35, 0.0),
			HeroState::Grounded | HeroState::Swinging | HeroState::Reeling => (0.0, 0.0),
		}
	};
	let rot = Quat::from_rotation_y(-hero.yaw)
		* Quat::from_rotation_z(pitch_tilt)
		* Quat::from_rotation_x(roll_bank);
	// Capsule center is ~0.93m above feet; shift base to feet for limb layout
	let feet_pos = hero.position - Vec3::Y * 0.93;
	let pose = Pose::new(feet_pos, rot);

	let hand_side = if hero.active_web.is_some_and(|w| !w.right_hand) {
		-0.30_f32
	} else {
		0.30_f32
	};
	let hand_local = if hero.active_web.is_some() {
		Vec3::new(0.28, 1.55, hand_side)
	} else {
		Vec3::new(0.20, 1.15, hand_side)
	};
	let hand_world = pose.transform_point(hand_local);

	if hide_body {
		return hand_world;
	}

	let suit_red = [218, 34, 46, 255];
	let suit_blue = [28, 62, 148, 255];
	let eye_white = [245, 248, 255, 255];
	let wrist_metal = [190, 200, 215, 255];

	let spawn_part = |mochi: &mut MochiGpuContext, pose: &Pose, he: Vec3, is_red: bool, fallback: [u8; 4], shadow: bool| {
		if let Some(mats) = materials {
			let mat = if is_red {
				Arc::clone(&mats.hero_red)
			} else {
				Arc::clone(&mats.hero_blue)
			};
			let mesh = mochi.get_cached_unit_box();
			mochi.spawn_mesh_entity(pose, to_mochi_vec3(he), mesh, mat, shadow);
		} else {
			mochi.spawn_box(pose, he, fallback, shadow);
		}
	};

	// Upper chest (red) & lower waist (blue)
	let chest_pose = pose.compose(&Pose::from_position(Vec3::new(0.0, 1.18, 0.0)));
	spawn_part(mochi, &chest_pose, Vec3::new(0.18, 0.24, 0.24), true, suit_red, true);

	let waist_pose = pose.compose(&Pose::from_position(Vec3::new(0.0, 0.84, 0.0)));
	spawn_part(mochi, &waist_pose, Vec3::new(0.16, 0.14, 0.21), false, suit_blue, true);

	// Head (red mask) + white expressive lenses
	let head_pose = pose.compose(&Pose::from_position(Vec3::new(0.02, 1.58, 0.0)));
	spawn_part(mochi, &head_pose, Vec3::new(0.15, 0.16, 0.15), true, suit_red, true);

	for eye_z in [-0.06_f32, 0.06] {
		let eye_pose = pose.compose(&Pose::from_position(Vec3::new(0.16, 1.60, eye_z)));
		mochi.spawn_box(&eye_pose, Vec3::new(0.02, 0.04, 0.045), eye_white, false);
	}

	// Arms (shooting arm reaches high when swinging) + metallic wrist web-shooters
	for side in [-1.0_f32, 1.0] {
		let is_web_arm = hero.active_web.is_some_and(|w| (w.right_hand && side > 0.0) || (!w.right_hand && side < 0.0));
		let arm_pos = if is_web_arm {
			Vec3::new(0.22, 1.44, side * 0.28)
		} else {
			let swing = hero.walk_phase.sin() * 0.22 * side;
			Vec3::new(swing, 1.10, side * 0.30)
		};
		let arm_pose = pose.compose(&Pose::from_position(arm_pos));
		spawn_part(mochi, &arm_pose, Vec3::new(0.08, 0.24, 0.08), true, suit_red, false);
		let shooter_pose = pose.compose(&Pose::from_position(arm_pos + Vec3::new(0.03, -0.14, 0.0)));
		mochi.spawn_box(&shooter_pose, Vec3::new(0.09, 0.04, 0.09), wrist_metal, false);
	}

	// Legs (tuck up while swinging / airborne, stride while running)
	let leg_swing = match hero.state {
		HeroState::Swinging | HeroState::Reeling => 0.28,
		HeroState::Grounded | HeroState::WallRunning => hero.walk_phase.sin() * 0.26,
		HeroState::Airborne | HeroState::WebZipping => 0.15,
	};
	let leg_y = if matches!(hero.state, HeroState::Swinging | HeroState::Reeling) {
		0.46
	} else {
		0.38
	};
	for side in [-1.0_f32, 1.0] {
		let leg_pose = pose.compose(&Pose::from_position(Vec3::new(leg_swing * side, leg_y, side * 0.12)));
		spawn_part(mochi, &leg_pose, Vec3::new(0.09, 0.32, 0.09), false, suit_blue, false);
		let boot_pose = pose.compose(&Pose::from_position(Vec3::new(leg_swing * side, leg_y - 0.22, side * 0.12)));
		spawn_part(mochi, &boot_pose, Vec3::new(0.10, 0.12, 0.095), true, suit_red, false);
	}

	hand_world
}

fn draw_web_strand(mochi: &mut MochiGpuContext, start: Vec3, end: Vec3, taut: bool, reeling: bool) {
	let debug = mochi.debug_draw_mut();
	let col = if reeling {
		[0.35, 0.95, 1.0, 1.0]
	} else if taut {
		[0.97, 0.98, 1.0, 1.0]
	} else {
		[0.78, 0.85, 0.94, 0.85]
	};

	if taut {
		debug.line(to_mochi_vec3(start), to_mochi_vec3(end), col);
		// Slight offset second strand for visual thickness
		let off = mochi_math::Vec3::new(0.025, 0.0, 0.025);
		debug.line(to_mochi_vec3(start) + off, to_mochi_vec3(end) + off, col);
	} else {
		// Subtle catenary sag when rope is slack!
		let segs = 10_usize;
		let dist = (end - start).length();
		let sag = (dist * 0.06).min(2.2);
		let mut prev = start;
		for i in 1..=segs {
			let t = (i as f32) / (segs as f32);
			let p = start + (end - start) * t - Vec3::Y * (4.0 * t * (1.0 - t) * sag);
			debug.line(to_mochi_vec3(prev), to_mochi_vec3(p), col);
			prev = p;
		}
	}

	// Anchor attachment splat indicator
	debug.wire_sphere(to_mochi_vec3(end), 0.35, [0.95, 0.98, 1.0, 1.0]);
}

#[allow(clippy::too_many_arguments)]
fn render_swing_mochi(
	mochi: &mut MochiGpuContext,
	materials: Option<&SwingMaterials>,
	camera: &mut SwingCameraState,
	mode: CameraMode,
	frame: &SwingRenderFrame,
	width: u32,
	height: u32,
	time: f32,
	dt: f32,
) -> Result<(), String> {
	mochi.begin_frame(false);

	// 1 draw call for entire city ground, avenues, sidewalks, park & dashed road markings
	let ground_ptr = Arc::as_ptr(&frame.ground_mesh) as usize;
	if let Some(g_mesh) = mochi.get_or_build_ptr_mesh(ground_ptr, || frame.ground_mesh.as_ref().clone())
		&& let Some(mat) = materials
			.map(|m| Arc::clone(&m.ground))
			.or_else(|| mochi.get_or_create_material([255, 255, 255, 255], false))
	{
		mochi.spawn_mesh_entity(&Pose::IDENTITY, mochi_math::Vec3::ONE, g_mesh, mat, false);
	}

	// 7 batched GPU draw calls for all ~1,500 skyscraper towers, crowns, spires, bridges & rooftop props
	for batch in frame.static_batches.iter() {
		let ptr = Arc::as_ptr(&batch.mesh) as usize;
		if let Some(mesh) = mochi.get_or_build_ptr_mesh(ptr, || batch.mesh.as_ref().clone())
			&& let Some(mat) = materials
				.map(|m| Arc::clone(m.for_style(batch.style)))
				.or_else(|| mochi.get_or_create_material([255, 255, 255, 255], false))
		{
			mochi.spawn_mesh_entity(&Pose::IDENTITY, mochi_math::Vec3::ONE, mesh, mat, true);
		}
	}

	// Dynamic bodies (crates, destructible glass monoliths, and Voronoi-fractured 3D shards)
	for rec in &frame.bodies {
		if let Some(fmesh) = &rec.fractured_mesh {
			let ptr = Arc::as_ptr(fmesh) as usize;
			if let Some(mesh) = mochi.get_or_build_ptr_mesh(ptr, || fmesh.as_ref().clone())
				&& let Some(mat) = materials
					.map(|m| Arc::clone(m.for_style(rec.style)))
					.or_else(|| mochi.get_or_create_material(rec.style.rgba(), true))
			{
				mochi.spawn_mesh_entity(&rec.pose, mochi_math::Vec3::ONE, mesh, mat, true);
			}
		} else if let Some(mats) = materials {
			let mat = Arc::clone(mats.for_style(rec.style));
			mochi.spawn_baryon_shape_with_material(&rec.shape, &rec.pose, mat, rec.style.rgba(), true);
		} else {
			let rgba = rec.style.rgba();
			mochi.spawn_baryon_shape(&rec.shape, &rec.pose, rgba, rgba[3] < 255, true);
		}
	}

	// Central Park Buoyancy Lake surface (translucent cyan)
	mochi.spawn_box(
		&Pose::from_position(Vec3::new(0.0, 1.15, 0.0)),
		Vec3::new(24.0, 0.05, 24.0),
		[45, 175, 225, 135],
		false,
	);

	// City RaycastVehicle cars (chassis + 4 wheels)
	for (c_pose, wheels) in &frame.vehicles {
		mochi.spawn_box(c_pose, Vec3::new(2.1, 0.45, 1.0), [215, 48, 52, 255], true);
		let cabin_pose = c_pose.compose(&Pose::from_position(Vec3::new(-0.15, 0.58, 0.0)));
		mochi.spawn_box(&cabin_pose, Vec3::new(1.05, 0.32, 0.85), [40, 50, 68, 255], true);
		for &(w_pose, w_rad) in wheels {
			let wheel_rot = w_pose.compose(&Pose::new(
				Vec3::ZERO,
				Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
			));
			mochi.spawn_cylinder(&wheel_rot, w_rad, 0.16, [28, 30, 34, 255], false);
		}
	}

	// Hero character
	let hand_world = spawn_hero(mochi, materials, &frame.hero, mode == CameraMode::FirstPerson);

	// Active web strand
	if let Some(web) = frame.hero.active_web {
		draw_web_strand(mochi, hand_world, web.anchor, web.taut, web.reeling);
	}

	// Grabbed dynamic crate web strand (golden-white!)
	if let Some(grab) = frame.hero.grabbed_prop {
		let debug = mochi.debug_draw_mut();
		let p0 = to_mochi_vec3(hand_world);
		let p1 = to_mochi_vec3(grab.world_pos);
		debug.line(p0, p1, [1.0, 0.86, 0.35, 1.0]);
		debug.wire_sphere(p1, 0.95, [1.0, 0.78, 0.22, 1.0]);
	}

	// High-speed wind / speed lines around the hero when flying fast (> 80 km/h)
	let speed = frame.hero.velocity.length();
	if speed > 22.0 {
		let debug = mochi.debug_draw_mut();
		let vel_dir = frame.hero.velocity / speed;
		let (look_dir, _, right) = compute_camera_basis(frame.cam_yaw, frame.cam_pitch);
		let up = right.cross(look_dir).normalize_or_zero();
		let intensity = ((speed - 22.0) / 38.0).clamp(0.15, 1.0);
		let streak_len = 2.8 + intensity * 5.2;
		for i in 0..10_u32 {
			let ang = (i as f32) * (std::f32::consts::TAU / 10.0) + time * 1.4;
			let radial = right * ang.cos() + up * ang.sin();
			let phase = ((time * (16.0 + (i % 3) as f32 * 5.0) + i as f32 * 3.7) % 14.0) - 4.0;
			let p_head = frame.hero.position + radial * (2.6 + (i % 3) as f32 * 0.9) + vel_dir * phase;
			let p_tail = p_head - vel_dir * streak_len;
			debug.line(
				to_mochi_vec3(p_head),
				to_mochi_vec3(p_tail),
				[0.85, 0.94, 1.0, 0.35 + intensity * 0.45],
			);
		}
	}

	// Web-zip dual strands
	if let Some(zip) = frame.zip_visual {
		let debug = mochi.debug_draw_mut();
		let left_h = to_mochi_vec3(frame.hero.position + Vec3::new(-0.25, 0.25, 0.0));
		let right_h = to_mochi_vec3(frame.hero.position + Vec3::new(0.25, 0.25, 0.0));
		let tgt = to_mochi_vec3(zip.anchor);
		debug.line(left_h, tgt, [0.45, 0.94, 1.0, 1.0]);
		debug.line(right_h, tgt, [0.45, 0.94, 1.0, 1.0]);
		debug.wire_sphere(tgt, 0.55, [0.45, 0.94, 1.0, 1.0]);
	}

	// Live target anchor reticle (Gold when aiming at a grabbable crate, Cyan on buildings)
	if frame.hero.active_web.is_none()
		&& frame.hero.grabbed_prop.is_none()
		&& let Some(preview) = frame.preview_anchor
	{
		let debug = mochi.debug_draw_mut();
		let pulse = 0.55 + (time * 6.0).sin() * 0.14;
		let col = if frame.preview_is_prop {
			[1.0, 0.76, 0.18, 1.0]
		} else {
			[0.25, 0.92, 1.0, 1.0]
		};
		debug.wire_sphere(to_mochi_vec3(preview), pulse, col);
	}

	// Glowing Sky Rings & collection bursts
	{
		let debug = mochi.debug_draw_mut();
		for (idx, ring) in frame.rings.iter().enumerate() {
			if ring.collected {
				continue;
			}
			let bob = (time * 2.4 + idx as f32 * 0.8).sin() * 0.55;
			let center = to_mochi_vec3(ring.center + Vec3::Y * bob);
			let spin = time * 1.1 + idx as f32 * 0.5;
			let axis_a = mochi_math::Vec3::new(spin.cos(), 0.0, spin.sin());
			let axis_b = mochi_math::Vec3::new(0.0, 1.0, 0.0);
			debug.wire_circle(center, axis_a, axis_b, ring.radius, 28, [1.0, 0.82, 0.18, 1.0]);
			debug.wire_circle(
				center,
				axis_a,
				axis_b,
				ring.radius * 0.82,
				24,
				[0.35, 0.92, 1.0, 1.0],
			);
		}

		for burst in &frame.ring_bursts {
			let c = to_mochi_vec3(burst.center);
			debug.wire_circle(
				c,
				mochi_math::Vec3::new(1.0, 0.0, 0.0),
				mochi_math::Vec3::new(0.0, 0.0, 1.0),
				burst.radius,
				24,
				[0.45, 1.0, 0.72, 1.0],
			);
		}

		for sw in &frame.shockwave_bursts {
			let c = to_mochi_vec3(sw.center);
			debug.wire_circle(
				c,
				mochi_math::Vec3::new(1.0, 0.0, 0.0),
				mochi_math::Vec3::new(0.0, 0.0, 1.0),
				sw.radius,
				32,
				[0.35, 0.95, 1.0, 1.0],
			);
			debug.wire_circle(
				c,
				mochi_math::Vec3::new(1.0, 0.0, 0.0),
				mochi_math::Vec3::new(0.0, 1.0, 0.0),
				sw.radius * 0.75,
				24,
				[1.0, 0.82, 0.25, 0.9],
			);
		}

		// Thermal Updraft Wind Columns (rising cyan/emerald rings)
		for zone in &frame.updrafts {
			let base_y = zone.center.y - zone.half_extents.y;
			let top_y = zone.center.y + zone.half_extents.y;
			let span = (top_y - base_y).max(1.0);
			for k in 0..5_u32 {
				let y = base_y + ((time * 18.0 + (k as f32) * (span / 5.0)) % span);
				let c = mochi_math::Vec3::new(zone.center.x, y, zone.center.z);
				debug.wire_circle(
					c,
					mochi_math::Vec3::new(1.0, 0.0, 0.0),
					mochi_math::Vec3::new(0.0, 0.0, 1.0),
					zone.half_extents.x * 0.72,
					20,
					[0.25, 0.95, 0.85, 0.65],
				);
			}
		}

		// Zero-G Anomaly Zone (floating purple-cyan rings)
		{
			let zg = frame.zero_g_zone;
			for k in 0..4_u32 {
				let y = zg.center.y - zg.half_extents.y * 0.6 + (k as f32) * 8.0 + (time * 1.5).sin() * 1.5;
				debug.wire_circle(
					mochi_math::Vec3::new(zg.center.x, y, zg.center.z),
					mochi_math::Vec3::new(1.0, 0.0, 0.0),
					mochi_math::Vec3::new(0.0, 0.0, 1.0),
					zg.half_extents.x * 0.85,
					24,
					[0.72, 0.38, 1.0, 0.75],
				);
			}
		}

		// Active Web-Vortex (RadialForceFieldDesc)
		if let Some((vc, _)) = frame.active_vortex {
			let c = to_mochi_vec3(vc);
			let r1 = 3.5 + (time * 4.0).sin() * 0.8;
			debug.wire_sphere(c, r1, [0.85, 0.35, 1.0, 0.9]);
			debug.wire_circle(
				c,
				mochi_math::Vec3::new((time * 3.0).cos(), 0.0, (time * 3.0).sin()),
				mochi_math::Vec3::new(0.0, 1.0, 0.0),
				8.0,
				24,
				[1.0, 0.78, 0.25, 0.85],
			);
		}

		// Breakable Crane Rope Cables & Web-Tethers
		for &(a, b) in &frame.crane_cables {
			debug.line(to_mochi_vec3(a), to_mochi_vec3(b), [0.95, 0.68, 0.22, 1.0]);
		}
	}

	let (eye, target, fov_deg) = camera.update(mode, frame, dt);
	let clear_color = if frame.hud.slow_mo {
		[0.12, 0.20, 0.36, 1.0]
	} else {
		[0.36, 0.58, 0.88, 1.0]
	};

	mochi.render_look_at(eye, target, fov_deg, 1800.0, clear_color, width, height, time, dt)
}

pub fn spawn_render_thread(
	signal: Arc<RenderSignal>,
	latest_frame: Arc<Mutex<Arc<SwingRenderFrame>>>,
	viewport_shared: Arc<Mutex<SwingViewportShared>>,
	event_tx: Sender<MochiRenderEvent>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-swing-mochi".to_owned())
		.spawn(move || {
			let mut mochi = match MochiGpuContext::new("Baryon Swing (Mochi)") {
				Ok(ctx) => ctx,
				Err(err) => {
					eprintln!("Failed to initialize Mochi engine for Baryon Swing: {err}");
					return;
				}
			};
			let materials = build_swing_materials(&mut mochi);
			let mut camera = SwingCameraState::default();
			let mut current_size: (u32, u32) = (0, 0);
			let mut last_seen_gen = 0_u64;
			let start_time = Instant::now();
			let mut last_frame = start_time;

			while let Some(next_gen) = signal.wait_for_change(last_seen_gen) {
				last_seen_gen = next_gen;
				let now = Instant::now();
				let dt = now.duration_since(last_frame).as_secs_f32().clamp(0.001, 0.1);
				let time = (now - start_time).as_secs_f32();
				last_frame = now;

				let frame = match latest_frame.lock() {
					Ok(g) => Arc::clone(&g),
					Err(_) => break,
				};
				let vp = match viewport_shared.lock() {
					Ok(g) => *g,
					Err(_) => break,
				};
				let vw = vp.width.max(160);
				let vh = vp.height.max(120);

				if (vw, vh) != current_size {
					match mochi.recreate_export_target(vw, vh) {
						Ok((handle, allocation_size)) => {
							current_size = (vw, vh);
							let _ = event_tx.send(MochiRenderEvent::ExportedTarget {
								handle,
								allocation_size,
								width: vw,
								height: vh,
							});
						}
						Err(err) => {
							eprintln!("Mochi Swing failed to recreate target ({vw}x{vh}): {err}");
							continue;
						}
					}
				}

				if let Err(err) = render_swing_mochi(
					&mut mochi,
					materials.as_ref(),
					&mut camera,
					vp.camera_mode,
					&frame,
					vw,
					vh,
					time,
					dt,
				) {
					eprintln!("Mochi Swing render error: {err}");
					continue;
				}
				wake_ui();
			}

			drop(mochi);
		})
		.expect("Failed to spawn baryon-swing-mochi thread")
}
