// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::game::{CameraMode, GameHudState, SkidSegment, VisualEffect};
use crate::tracks::{Checkpoint, PropStyle, RoadQuad, RoadStripe};
use crate::viewport::DriveViewportShared;
use baryon::Shape;
use baryon::math::{Pose, Quat, Vec3};
use mochi_scene::Vertex;
pub use observer::mochi_engine::RenderSignal;
use observer::mochi_engine::{
	MochiGpuContext, MochiRenderEvent, build_indexed_triangle_mesh, rgba_u8_to_f32, to_mochi_vec3,
};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct RenderBody {
	pub pose: Pose,
	pub shape: Shape,
	pub style: PropStyle,
	pub sliced_mesh: Option<Arc<(Vec<Vec3>, Vec<u32>)>>,
}

#[derive(Debug, Clone, Copy)]
pub struct RenderWheel {
	pub hardpoint: Vec3,
	pub wheel_center: Vec3,
	pub wheel_pose: Pose,
	pub radius: f32,
	pub width: f32,
	pub compression_ratio: f32,
	pub skid_intensity: f32,
}

#[derive(Debug, Clone)]
pub struct GameRenderFrame {
	pub bodies: Vec<RenderBody>,
	pub player_pose: Pose,
	pub player_forward: Vec3,
	pub player_velocity: Vec3,
	pub wheels: Vec<RenderWheel>,
	pub road_quads: Arc<Vec<RoadQuad>>,
	pub road_stripes: Arc<Vec<RoadStripe>>,
	pub checkpoints: Arc<Vec<Checkpoint>>,
	pub visual_zones: Arc<Vec<(Pose, Vec3, [u8; 3])>>,
	pub visual_effects: Vec<VisualEffect>,
	pub active_cp: usize,
	pub skid_marks: Vec<SkidSegment>,
	pub world_bounds: (Vec3, Vec3),
	pub step_counter: u64,
	pub hud: GameHudState,
}

#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
	pub distance: f32,
	pub yaw: f32,
	pub pitch: f32,
}

impl Default for OrbitCamera {
	fn default() -> Self {
		Self {
			distance: 11.5,
			yaw: 0.55,
			pitch: 0.34,
		}
	}
}

impl OrbitCamera {
	pub fn orbit(&mut self, dx: f32, dy: f32) {
		self.yaw = dx.mul_add(-0.008, self.yaw);
		self.pitch = dy.mul_add(0.008, self.pitch).clamp(-0.1, 1.35);
	}

	pub fn zoom(&mut self, delta: f32) {
		self.distance = (self.distance * delta.mul_add(-0.002, 1.0)).clamp(4.0, 45.0);
	}
}

pub struct ChaseCameraState {
	eye: Vec3,
	target: Vec3,
	initialized: bool,
}

impl Default for ChaseCameraState {
	fn default() -> Self {
		Self {
			eye: Vec3::new(-9.0, 4.0, 0.0),
			target: Vec3::new(3.0, 1.2, 0.0),
			initialized: false,
		}
	}
}

impl ChaseCameraState {
	pub fn update(
		&mut self,
		mode: CameraMode,
		orbit: &OrbitCamera,
		frame: &GameRenderFrame,
		dt: f32,
	) -> (Vec3, Vec3, f32) {
		let car_pose = &frame.player_pose;
		let car_forward = frame.player_forward;
		let car_vel = frame.player_velocity;
		let flat_fwd = Vec3::new(car_forward.x, 0.0, car_forward.z).normalize_or_zero();
		let fwd = if flat_fwd.length_squared() > 1e-4 {
			flat_fwd
		} else {
			Vec3::X
		};
		let speed = car_vel.length();

		let (desired_eye, desired_target, fov_deg) = match mode {
			CameraMode::Chase => {
				let lag_dist = (speed * 0.05).min(2.2);
				(
					car_pose.position - fwd * (8.6 + lag_dist) + Vec3::Y * 3.5,
					car_pose.position + fwd * 4.0 + Vec3::Y * 1.1,
					52.0_f32,
				)
			}
			CameraMode::Close => (
				car_pose.position - fwd * 5.6 + Vec3::Y * 2.2,
				car_pose.position + fwd * 4.5 + Vec3::Y * 0.9,
				58.0_f32,
			),
			CameraMode::Hood => {
				let up_w = car_pose.transform_vector(Vec3::Y);
				let f_w = car_pose.transform_vector(Vec3::X);
				(
					car_pose.position + f_w * 0.8 + up_w * 1.15,
					car_pose.position + f_w * 18.0 + up_w * 0.7,
					64.0_f32,
				)
			}
			CameraMode::Orbit => {
				let cp = orbit.pitch.cos();
				let off = Vec3::new(
					orbit.distance * cp * orbit.yaw.sin(),
					orbit.distance * orbit.pitch.sin(),
					orbit.distance * cp * orbit.yaw.cos(),
				);
				(car_pose.position + off, car_pose.position + Vec3::Y * 0.8, 48.0_f32)
			}
		};

		if !self.initialized || matches!(mode, CameraMode::Hood | CameraMode::Orbit) {
			self.eye = desired_eye;
			self.target = desired_target;
			self.initialized = true;
		} else {
			let alpha_eye = 1.0 - (-8.5 * dt.clamp(0.001, 0.05)).exp();
			let alpha_tgt = 1.0 - (-12.0 * dt.clamp(0.001, 0.05)).exp();
			self.eye = self.eye + (desired_eye - self.eye) * alpha_eye;
			self.target = self.target + (desired_target - self.target) * alpha_tgt;
		}

		let shake_mag = frame.hud.camera_shake * 0.35;
		let shake_offset = if shake_mag > 1e-4 {
			let phase = frame.step_counter as f32;
			Vec3::new(
				(phase * 1.9).sin() * shake_mag,
				(phase * 2.7).cos() * shake_mag * 0.8,
				(phase * 3.1).sin() * shake_mag,
			)
		} else {
			Vec3::ZERO
		};

		(self.eye + shake_offset, self.target + shake_offset * 0.5, fov_deg)
	}
}

fn style_color(style: PropStyle) -> [u8; 4] {
	match style {
		PropStyle::Ground => [48, 56, 62, 255],
		PropStyle::BarrierRed => [215, 62, 68, 255],
		PropStyle::BarrierWhite => [228, 234, 244, 255],
		PropStyle::Ramp => [245, 166, 52, 255],
		PropStyle::Crate => [198, 138, 72, 255],
		PropStyle::Seesaw => [95, 195, 235, 255],
		PropStyle::Ice => [145, 210, 245, 255],
		PropStyle::Terrain => [142, 112, 82, 255],
		PropStyle::PlayerChassis => [230, 56, 68, 255],
		PropStyle::GlassWall => [115, 225, 255, 145],
		PropStyle::ConcreteWall => [145, 152, 165, 255],
		PropStyle::CoreMonolith => [255, 200, 50, 255],
		PropStyle::GlassShard => [135, 235, 255, 175],
		PropStyle::ConcreteShard => [160, 165, 175, 255],
		PropStyle::GoldShard => [255, 215, 70, 255],
		PropStyle::Cannonball => [255, 130, 45, 255],
		PropStyle::WreckingBall => [70, 75, 88, 255],
		PropStyle::Buoy => [255, 105, 55, 255],
	}
}

fn build_road_quads_mesh(quads: &[RoadQuad]) -> (Vec<Vertex>, Vec<u32>) {
	let mut verts = Vec::with_capacity(quads.len() * 4);
	let mut indices = Vec::with_capacity(quads.len() * 6);
	let to_lin = |c: u8| ((c as f32) / 255.0).powf(2.2);

	for q in quads {
		let base = verts.len() as u32;
		let col = [to_lin(q.color[0]), to_lin(q.color[1]), to_lin(q.color[2]), 1.0];
		let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
		for (i, c) in q.corners.iter().enumerate() {
			verts.push(Vertex::new(c.to_array(), [0.0, 1.0, 0.0], uvs[i], col));
		}
		indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
	}

	(verts, indices)
}

fn spawn_player_car(mochi: &mut MochiGpuContext, frame: &GameRenderFrame) {
	let pose = &frame.player_pose;
	mochi.spawn_box(pose, Vec3::new(2.05, 0.30, 0.92), [225, 48, 62, 255], true);

	let cabin_pose = pose.compose(&Pose::from_position(Vec3::new(-0.18, 0.46, 0.0)));
	mochi.spawn_box(&cabin_pose, Vec3::new(0.95, 0.24, 0.72), [52, 92, 138, 255], true);

	let turret_pose = pose.compose(&Pose::from_position(Vec3::new(0.15, 0.78, 0.0)));
	mochi.spawn_box(&turret_pose, Vec3::new(0.32, 0.12, 0.24), [65, 72, 88, 255], true);

	let barrel_pose = pose.compose(&Pose::from_position(Vec3::new(0.95, 0.78, 0.0)));
	mochi.spawn_box(&barrel_pose, Vec3::new(0.65, 0.06, 0.06), [245, 165, 55, 255], true);

	let wing_pose = pose.compose(&Pose::from_position(Vec3::new(-1.82, 0.62, 0.0)));
	mochi.spawn_box(&wing_pose, Vec3::new(0.22, 0.05, 0.96), [28, 32, 40, 255], true);

	let tail_col = if frame.hud.braking || frame.hud.reversing {
		[255, 40, 45, 255]
	} else {
		[135, 25, 30, 255]
	};
	for z in [-0.62_f32, 0.62_f32] {
		let hl = pose.compose(&Pose::from_position(Vec3::new(2.07, 0.08, z)));
		mochi.spawn_box(&hl, Vec3::new(0.05, 0.07, 0.14), [255, 245, 195, 255], false);
		let tl = pose.compose(&Pose::from_position(Vec3::new(-2.07, 0.12, z)));
		mochi.spawn_box(&tl, Vec3::new(0.05, 0.07, 0.16), tail_col, false);
	}

	{
		let debug = mochi.debug_draw_mut();
		for z in [-0.55_f32, 0.55_f32] {
			let p0 = to_mochi_vec3(pose.transform_point(Vec3::new(-1.80, 0.30, z)));
			let p1 = to_mochi_vec3(pose.transform_point(Vec3::new(-1.82, 0.60, z)));
			debug.line(p0, p1, [0.14, 0.16, 0.20, 1.0]);
		}
		if frame.hud.nitro_active {
			for z in [-0.36_f32, 0.36_f32] {
				let exhaust = to_mochi_vec3(pose.transform_point(Vec3::new(-2.08, -0.05, z)));
				let tip = to_mochi_vec3(pose.transform_point(Vec3::new(-3.25, -0.02, z)));
				debug.line(exhaust, tip, [0.33, 0.90, 1.0, 1.0]);
			}
		}
	}

	let cyl_align = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
	for w in &frame.wheels {
		let comp = w.compression_ratio.clamp(0.0, 1.0);
		let strut_col = [
			(175.0_f32.mul_add(comp, 70.0)) / 255.0,
			((-130.0_f32).mul_add(comp, 225.0)) / 255.0,
			((-160.0_f32).mul_add(comp, 210.0)) / 255.0,
			1.0,
		];
		let skid = w.skid_intensity.clamp(0.0, 1.0);
		let tire_col = [
			(200.0_f32.mul_add(skid, 45.0)) as u8,
			((-50.0_f32).mul_add(skid, 185.0)) as u8,
			((-150.0_f32).mul_add(skid, 210.0)) as u8,
			255,
		];
		let wheel_pose = Pose::new(w.wheel_center, w.wheel_pose.orientation * cyl_align);
		mochi.spawn_cylinder(&wheel_pose, w.radius, w.width * 0.5, tire_col, true);
		mochi
			.debug_draw_mut()
			.line(to_mochi_vec3(w.hardpoint), to_mochi_vec3(w.wheel_center), strut_col);
	}
}

#[allow(clippy::too_many_arguments)]
fn render_drive_mochi(
	mochi: &mut MochiGpuContext,
	camera: &mut ChaseCameraState,
	mode: CameraMode,
	orbit: &OrbitCamera,
	frame: &GameRenderFrame,
	width: u32,
	height: u32,
	time: f32,
	dt: f32,
) -> Result<(), String> {
	mochi.begin_frame(false);

	// Ground plane
	mochi.spawn_box(
		&Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
		Vec3::new(150.0, 0.5, 150.0),
		[40, 48, 54, 255],
		false,
	);

	// Cached road quads
	let road_ptr = Arc::as_ptr(&frame.road_quads) as usize;
	if let Some(road_mesh) = mochi.get_or_build_ptr_mesh(road_ptr, || build_road_quads_mesh(&frame.road_quads))
		&& let Some(mat) = mochi.get_or_create_material([255, 255, 255, 255], false)
	{
		mochi.spawn_mesh_entity(&Pose::IDENTITY, mochi_math::Vec3::ONE, road_mesh, mat, false);
	}

	{
		let debug = mochi.debug_draw_mut();
		for s in frame.road_stripes.iter() {
			debug.line(
				to_mochi_vec3(s.a),
				to_mochi_vec3(s.b),
				rgba_u8_to_f32([s.color[0], s.color[1], s.color[2], 255]),
			);
		}
		for sk in &frame.skid_marks {
			debug.line(to_mochi_vec3(sk.a), to_mochi_vec3(sk.b), [0.07, 0.08, 0.10, 0.85]);
		}
	}

	for rec in &frame.bodies {
		let rgba = style_color(rec.style);
		let is_translucent = rgba[3] < 255;
		if let Some(sliced) = &rec.sliced_mesh {
			let ptr = Arc::as_ptr(sliced) as usize;
			if let Some(mesh) = mochi.get_or_build_ptr_mesh(ptr, || build_indexed_triangle_mesh(&sliced.0, &sliced.1))
				&& let Some(mat) = mochi.get_or_create_material(rgba, is_translucent)
			{
				mochi.spawn_mesh_entity(&rec.pose, mochi_math::Vec3::ONE, mesh, mat, !is_translucent);
			}
			continue;
		}
		mochi.spawn_baryon_shape(&rec.shape, &rec.pose, rgba, is_translucent, !is_translucent);
	}

	spawn_player_car(mochi, frame);

	// Visual zones, VFX, checkpoints
	for &(pose, he, rgb) in frame.visual_zones.iter() {
		if he.y < 0.1 {
			mochi.spawn_box(&pose, he, [rgb[0], rgb[1], rgb[2], 80], false);
		}
		mochi.debug_draw_mut().wire_box(
			to_mochi_vec3(pose.position),
			to_mochi_vec3(he),
			observer::mochi_engine::to_mochi_quat(pose.orientation),
			rgba_u8_to_f32([rgb[0], rgb[1], rgb[2], 150]),
		);
	}

	{
		let debug = mochi.debug_draw_mut();
		for fx in &frame.visual_effects {
			match *fx {
				VisualEffect::ShockwaveRing {
					center, radius, color, ..
				} => {
					let col = rgba_u8_to_f32([color[0], color[1], color[2], 255]);
					let c = to_mochi_vec3(center);
					let ux = mochi_math::Vec3::new(1.0, 0.0, 0.0);
					let uz = mochi_math::Vec3::new(0.0, 0.0, 1.0);
					debug.wire_circle(c, ux, uz, radius, 24, col);
					debug.wire_circle(c + mochi_math::Vec3::new(0.0, 0.4, 0.0), ux, uz, radius * 0.85, 24, col);
				}
				VisualEffect::Tracer { a, b, color, .. } => {
					debug.line(
						to_mochi_vec3(a),
						to_mochi_vec3(b),
						rgba_u8_to_f32([color[0], color[1], color[2], 255]),
					);
				}
			}
		}

		for (i, cp) in frame.checkpoints.iter().enumerate() {
			let is_active = i == frame.active_cp;
			let col = if is_active {
				[1.0, 0.84, 0.25, 1.0]
			} else {
				[0.29, 0.65, 0.73, 0.55]
			};
			let right = cp.forward.cross(Vec3::Y).normalize_or_zero();
			let lb = to_mochi_vec3(cp.position - right * cp.half_width);
			let rb = to_mochi_vec3(cp.position + right * cp.half_width);
			let h = if is_active { cp.height + 0.8 } else { cp.height };
			let up = mochi_math::Vec3::new(0.0, h, 0.0);
			debug.line(lb, lb + up, col);
			debug.line(rb, rb + up, col);
			debug.line(lb + up, rb + up, col);
		}

		if let Some(cp) = frame.checkpoints.get(frame.active_cp) {
			let dir = Vec3::new(
				cp.position.x - frame.player_pose.position.x,
				0.0,
				cp.position.z - frame.player_pose.position.z,
			)
			.normalize_or_zero();
			if dir.length_squared() > 1e-4 {
				let base = to_mochi_vec3(frame.player_pose.position + Vec3::Y * 2.1);
				debug.arrow(base, to_mochi_vec3(dir), 1.4, 0.35, [1.0, 0.86, 0.27, 1.0]);
			}
		}
	}

	let (eye, target, fov_deg) = camera.update(mode, orbit, frame, dt);
	let clear_color = if frame.hud.slow_mo {
		[0.14, 0.22, 0.38, 1.0]
	} else {
		[0.32, 0.52, 0.80, 1.0]
	};

	mochi.render_look_at(eye, target, fov_deg, 320.0, clear_color, width, height, time, dt)
}

pub fn spawn_render_thread(
	signal: Arc<RenderSignal>,
	latest_frame: Arc<Mutex<Arc<GameRenderFrame>>>,
	viewport_shared: Arc<Mutex<DriveViewportShared>>,
	event_tx: Sender<MochiRenderEvent>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-drive-mochi".to_owned())
		.spawn(move || {
			let mut mochi = match MochiGpuContext::new("Baryon Drive (Mochi)") {
				Ok(ctx) => ctx,
				Err(err) => {
					eprintln!("Failed to initialize Mochi engine for Baryon Drive: {err}");
					return;
				}
			};
			let mut camera = ChaseCameraState::default();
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
							eprintln!("Mochi Drive failed to recreate target ({vw}x{vh}): {err}");
							continue;
						}
					}
				}

				if let Err(err) = render_drive_mochi(
					&mut mochi,
					&mut camera,
					vp.camera_mode,
					&vp.orbit_camera,
					&frame,
					vw,
					vh,
					time,
					dt,
				) {
					eprintln!("Mochi Drive render error: {err}");
					continue;
				}
				wake_ui();
			}

			drop(mochi);
		})
		.expect("Failed to spawn baryon-drive-mochi thread")
}
