// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::city::{CarStyle, NpcRole, PropStyle, RoadQuad, RoadStripe};
use crate::game::{CameraMode, CityHudState, ShardMeshArc, VisualEffect, compute_on_foot_camera};
use crate::viewport::CityViewportShared;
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
	pub sliced_mesh: Option<ShardMeshArc>,
}

#[derive(Debug, Clone, Copy)]
pub struct RenderWheel {
	pub hardpoint: Vec3,
	pub wheel_center: Vec3,
	pub wheel_pose: Pose,
	pub radius: f32,
	pub width: f32,
	pub skid_intensity: f32,
}

#[derive(Debug, Clone)]
pub struct RenderCar {
	pub pose: Pose,
	pub style: CarStyle,
	pub wheels: Vec<RenderWheel>,
}

#[derive(Debug, Clone, Copy)]
pub struct RenderHumanoid {
	pub position: Vec3,
	pub yaw: f32,
	pub walk_phase: f32,
	pub is_player: bool,
	pub role: NpcRole,
	pub hp_ratio: f32,
}

#[derive(Debug, Clone)]
pub struct CityRenderFrame {
	pub bodies: Vec<RenderBody>,
	pub cars: Vec<RenderCar>,
	pub humanoids: Vec<RenderHumanoid>,
	pub focus_pos: Vec3,
	pub focus_fwd: Vec3,
	pub cam_yaw: f32,
	pub cam_pitch: f32,
	pub road_quads: Arc<Vec<RoadQuad>>,
	pub road_stripes: Arc<Vec<RoadStripe>>,
	pub visual_effects: Vec<VisualEffect>,
	pub waypoint: Option<Vec3>,
	pub patron_pos: Vec3,
	pub enemies: Vec<Vec3>,
	pub car_positions: Vec<(Vec3, CarStyle)>,
	pub world_bounds: (Vec3, Vec3),
	pub step_counter: u64,
	pub hud: CityHudState,
}

pub struct CityCameraState {
	eye: Vec3,
	target: Vec3,
	initialized: bool,
}

impl Default for CityCameraState {
	fn default() -> Self {
		Self {
			eye: Vec3::new(-7.0, 3.0, 12.0),
			target: Vec3::new(3.0, 1.5, 12.0),
			initialized: false,
		}
	}
}

impl CityCameraState {
	pub fn update(&mut self, mode: CameraMode, frame: &CityRenderFrame, dt: f32) -> (Vec3, Vec3, f32) {
		let (desired_eye, desired_target, fov_deg) = if frame.hud.in_vehicle {
			let flat_fwd = Vec3::new(frame.focus_fwd.x, 0.0, frame.focus_fwd.z).normalize_or_zero();
			let fwd = if flat_fwd.length_squared() > 1e-4 {
				flat_fwd
			} else {
				Vec3::X
			};
			match mode {
				CameraMode::ThirdPerson => (
					frame.focus_pos - fwd * 8.8 + Vec3::Y * 3.6,
					frame.focus_pos + fwd * 4.5 + Vec3::Y * 1.1,
					54.0_f32,
				),
				CameraMode::Close => (
					frame.focus_pos - fwd * 5.6 + Vec3::Y * 2.3,
					frame.focus_pos + fwd * 5.0 + Vec3::Y * 0.9,
					58.0_f32,
				),
				CameraMode::FirstPerson => (
					frame.focus_pos + fwd * 0.9 + Vec3::Y * 1.1,
					frame.focus_pos + fwd * 18.0 + Vec3::Y * 0.7,
					65.0_f32,
				),
			}
		} else {
			let (eye, tgt, _pivot, fov) = compute_on_foot_camera(mode, frame.focus_pos, frame.cam_yaw, frame.cam_pitch);
			(eye, tgt, fov)
		};

		if !self.initialized || !frame.hud.in_vehicle || mode == CameraMode::FirstPerson {
			self.eye = desired_eye;
			self.target = desired_target;
			self.initialized = true;
		} else {
			let a_eye = 1.0 - (-10.0 * dt.clamp(0.001, 0.05)).exp();
			let a_tgt = 1.0 - (-14.0 * dt.clamp(0.001, 0.05)).exp();
			self.eye = self.eye + (desired_eye - self.eye) * a_eye;
			self.target = self.target + (desired_target - self.target) * a_tgt;
		}

		let shake_mag = frame.hud.camera_shake * 0.32;
		let shake_off = if shake_mag > 1e-4 {
			let p = frame.step_counter as f32;
			Vec3::new((p * 2.1).sin(), (p * 2.9).cos() * 0.7, (p * 3.3).sin()) * shake_mag
		} else {
			Vec3::ZERO
		};

		(self.eye + shake_off, self.target + shake_off * 0.5, fov_deg)
	}
}

fn style_color(style: PropStyle) -> [u8; 4] {
	match style {
		PropStyle::Ground => [48, 56, 62, 255],
		PropStyle::BuildingBlue => [68, 108, 165, 255],
		PropStyle::BuildingBrick => [155, 86, 72, 255],
		PropStyle::BuildingDark => [52, 58, 72, 255],
		PropStyle::BuildingNeon => [88, 66, 138, 255],
		PropStyle::GlassWall => [115, 225, 255, 145],
		PropStyle::FuelBarrel => [225, 52, 48, 255],
		PropStyle::Crate => [188, 132, 72, 255],
		PropStyle::Ramp => [245, 166, 52, 255],
		PropStyle::GlassShard => [135, 235, 255, 175],
		PropStyle::Rocket => [255, 145, 45, 255],
		PropStyle::Buoy => [255, 105, 55, 255],
		PropStyle::PlayerBody | PropStyle::NpcBody => [80, 210, 240, 255],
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

fn spawn_car(mochi: &mut MochiGpuContext, car: &RenderCar, frame: &CityRenderFrame) {
	let pose = &car.pose;
	let body_col = match car.style {
		CarStyle::SportsCoupe => [225, 48, 62, 255],
		CarStyle::PoliceSuv => [30, 34, 42, 255],
		CarStyle::GoldMuscle => [235, 182, 48, 255],
	};
	let cabin_col = match car.style {
		CarStyle::PoliceSuv => [235, 240, 248, 255],
		_ => [52, 92, 138, 255],
	};

	mochi.spawn_box(pose, Vec3::new(2.05, 0.30, 0.92), body_col, true);
	let cabin_pose = pose.compose(&Pose::from_position(Vec3::new(-0.18, 0.46, 0.0)));
	mochi.spawn_box(&cabin_pose, Vec3::new(0.95, 0.24, 0.72), cabin_col, true);

	if car.style == CarStyle::SportsCoupe {
		let wing_pose = pose.compose(&Pose::from_position(Vec3::new(-1.82, 0.62, 0.0)));
		mochi.spawn_box(&wing_pose, Vec3::new(0.22, 0.05, 0.96), [28, 32, 40, 255], true);
	} else if car.style == CarStyle::PoliceSuv {
		let flash_left = (frame.step_counter / 10).is_multiple_of(2);
		let l_col = if flash_left {
			[255, 50, 55, 255]
		} else {
			[55, 135, 255, 255]
		};
		let r_col = if flash_left {
			[55, 135, 255, 255]
		} else {
			[255, 50, 55, 255]
		};
		let lp = pose.compose(&Pose::from_position(Vec3::new(-0.15, 0.78, -0.35)));
		let rp = pose.compose(&Pose::from_position(Vec3::new(-0.15, 0.78, 0.35)));
		mochi.spawn_box(&lp, Vec3::new(0.12, 0.07, 0.28), l_col, false);
		mochi.spawn_box(&rp, Vec3::new(0.12, 0.07, 0.28), r_col, false);
	}

	let cyl_align = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
	for w in &car.wheels {
		let skid = w.skid_intensity.clamp(0.0, 1.0);
		let tire_col = [
			(200.0_f32.mul_add(skid, 45.0)) as u8,
			((-50.0_f32).mul_add(skid, 185.0)) as u8,
			((-150.0_f32).mul_add(skid, 210.0)) as u8,
			255,
		];
		let wheel_pose = Pose::new(w.wheel_center, w.wheel_pose.orientation * cyl_align);
		mochi.spawn_cylinder(&wheel_pose, w.radius, w.width * 0.5, tire_col, true);
		mochi.debug_draw_mut().line(
			to_mochi_vec3(w.hardpoint),
			to_mochi_vec3(w.wheel_center),
			[0.51, 0.82, 0.90, 1.0],
		);
	}
}

fn spawn_humanoid(mochi: &mut MochiGpuContext, h: &RenderHumanoid) {
	let rot = Quat::from_rotation_y(-h.yaw);
	let pose = Pose::new(h.position, rot);

	let (torso_col, leg_col) = if h.is_player {
		([45, 200, 240, 255], [40, 52, 74, 255])
	} else {
		match h.role {
			NpcRole::Patron => ([245, 195, 55, 255], [35, 38, 48, 255]),
			NpcRole::EnemyGuard => ([215, 52, 58, 255], [42, 32, 34, 255]),
			NpcRole::Pedestrian => ([95, 175, 145, 255], [65, 72, 85, 255]),
		}
	};

	let torso_pose = pose.compose(&Pose::from_position(Vec3::new(0.0, 1.08, 0.0)));
	mochi.spawn_box(&torso_pose, Vec3::new(0.18, 0.34, 0.24), torso_col, true);

	let head_pose = pose.compose(&Pose::from_position(Vec3::new(0.0, 1.62, 0.0)));
	mochi.spawn_box(&head_pose, Vec3::new(0.15, 0.16, 0.15), [235, 195, 165, 255], true);

	let swing = h.walk_phase.sin() * 0.25;
	for side in [-1.0_f32, 1.0_f32] {
		let leg_pose = pose.compose(&Pose::from_position(Vec3::new(swing * side, 0.38, side * 0.12)));
		mochi.spawn_box(&leg_pose, Vec3::new(0.10, 0.36, 0.09), leg_col, false);
	}

	let debug = mochi.debug_draw_mut();
	if h.is_player || h.role == NpcRole::EnemyGuard {
		let gun_a = to_mochi_vec3(pose.transform_point(Vec3::new(0.18, 1.18, 0.18)));
		let gun_b = to_mochi_vec3(pose.transform_point(Vec3::new(0.75, 1.18, 0.18)));
		debug.line(gun_a, gun_b, [0.88, 0.90, 0.94, 1.0]);
	}

	if !h.is_player && h.role == NpcRole::Patron {
		let base = to_mochi_vec3(h.position + Vec3::Y * 1.95);
		let top = to_mochi_vec3(h.position + Vec3::Y * 2.55);
		debug.line(base, top, [1.0, 0.86, 0.25, 1.0]);
		debug.wire_sphere(top, 0.16, [1.0, 0.84, 0.22, 1.0]);
	} else if !h.is_player && h.role == NpcRole::EnemyGuard && h.hp_ratio < 1.0 {
		debug.wire_sphere(to_mochi_vec3(h.position + Vec3::Y * 2.1), 0.12, [1.0, 0.25, 0.25, 1.0]);
	}
}

#[allow(clippy::too_many_arguments)]
fn render_city_mochi(
	mochi: &mut MochiGpuContext,
	camera: &mut CityCameraState,
	mode: CameraMode,
	frame: &CityRenderFrame,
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
			let col = rgba_u8_to_f32([s.color[0], s.color[1], s.color[2], 255]);
			debug.line(to_mochi_vec3(s.a), to_mochi_vec3(s.b), col);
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

	for car in &frame.cars {
		spawn_car(mochi, car, frame);
	}
	for h in &frame.humanoids {
		spawn_humanoid(mochi, h);
	}

	{
		let debug = mochi.debug_draw_mut();
		if let Some(wp) = frame.waypoint {
			let wpm = to_mochi_vec3(wp);
			debug.wire_circle(
				wpm + mochi_math::Vec3::new(0.0, 0.25, 0.0),
				mochi_math::Vec3::new(1.0, 0.0, 0.0),
				mochi_math::Vec3::new(0.0, 0.0, 1.0),
				2.8,
				24,
				[1.0, 0.84, 0.22, 1.0],
			);
			debug.line(wpm, wpm + mochi_math::Vec3::new(0.0, 18.0, 0.0), [1.0, 0.84, 0.22, 1.0]);
		}

		for fx in &frame.visual_effects {
			match *fx {
				VisualEffect::Tracer { a, b, color, .. } => {
					debug.line(
						to_mochi_vec3(a),
						to_mochi_vec3(b),
						rgba_u8_to_f32([color[0], color[1], color[2], 255]),
					);
				}
				VisualEffect::ShockwaveRing {
					center, radius, color, ..
				} => {
					debug.wire_circle(
						to_mochi_vec3(center),
						mochi_math::Vec3::new(1.0, 0.0, 0.0),
						mochi_math::Vec3::new(0.0, 0.0, 1.0),
						radius,
						24,
						rgba_u8_to_f32([color[0], color[1], color[2], 255]),
					);
				}
			}
		}
	}

	let (eye, target, fov_deg) = camera.update(mode, frame, dt);
	let clear_color = if frame.hud.slow_mo {
		[0.14, 0.22, 0.38, 1.0]
	} else {
		[0.32, 0.52, 0.80, 1.0]
	};

	mochi.render_look_at(eye, target, fov_deg, 320.0, clear_color, width, height, time, dt)
}

pub fn spawn_render_thread(
	signal: Arc<RenderSignal>,
	latest_frame: Arc<Mutex<Arc<CityRenderFrame>>>,
	viewport_shared: Arc<Mutex<CityViewportShared>>,
	event_tx: Sender<MochiRenderEvent>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-city-mochi".to_owned())
		.spawn(move || {
			let mut mochi = match MochiGpuContext::new("Baryon City (Mochi)") {
				Ok(ctx) => ctx,
				Err(err) => {
					eprintln!("Failed to initialize Mochi engine for Baryon City: {err}");
					return;
				}
			};
			let mut camera = CityCameraState::default();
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
							eprintln!("Mochi City failed to recreate target ({vw}x{vh}): {err}");
							continue;
						}
					}
				}

				if let Err(err) = render_city_mochi(&mut mochi, &mut camera, vp.camera_mode, &frame, vw, vh, time, dt) {
					eprintln!("Mochi City render error: {err}");
					continue;
				}
				wake_ui();
			}

			drop(mochi);
		})
		.expect("Failed to spawn baryon-city-mochi thread")
}
