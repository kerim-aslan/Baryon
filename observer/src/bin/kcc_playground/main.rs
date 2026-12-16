// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Interactive & scripted Kinematic Character Controller (KCC) playground observer binary.

#![deny(unsafe_code)]

use baryon::math::{Pose, Quat, Vec3, try_normalize_vec3};
use baryon::{
	BodyDesc, BodyHandle, BodyType, CharacterControllerConfig, CharacterMoveResult, KinematicCharacterController,
	PhysicsWorld, Shape,
};
use nimbus::core::{
	Application, BoxConstraints, Cursor, DrawCtx, EventCtx, EventResponse, InputEvent, LayoutCtx, MethodTable, ObjectID,
	PropertyCtx, PropertyError, PropertyValue, UiTree, Widget, WidgetRegistry, Window,
};
use nimbus::math::{Color, Vec2};
use nimbus::render2d::{Canvas2D, RectShape};
use nimbus::theme::{ElevationTokens, Monet, MonetRole, RadiusTokens, StrokeTokens, Theme};
use nimbus::ui::{Button, Text};
use observer::mochi_engine::{
	MochiGpuContext, MochiRenderEvent, MochiViewportTexture, RenderSignal, rgba_u8_to_f32, to_mochi_vec3,
};
use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, TryLockError};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Zone {
	Stairs,
	Platform,
	Push,
	Crouch,
}

impl Zone {
	#[must_use]
	const fn label(self) -> &'static str {
		match self {
			Self::Stairs => "Stairs & Ramp",
			Self::Platform => "Moving Platform",
			Self::Push => "Push Crates",
			Self::Crouch => "Crouch Tunnel",
		}
	}

	#[must_use]
	fn camera(self, focus: Vec3) -> (Vec3, Vec3) {
		match self {
			Self::Stairs => (Vec3::new(-4.8, 3.8, -1.6), Vec3::new(-0.8, 1.15, -8.0)),
			Self::Platform => (Vec3::new(-3.2, 4.4, 5.8), Vec3::new(1.4, 0.9, 0.0)),
			Self::Push => (Vec3::new(-3.4, 3.6, 13.8), Vec3::new(0.4, 0.9, 8.0)),
			Self::Crouch => (Vec3::new(-4.6, 1.45, 18.2), Vec3::new(0.1, 0.75, 16.0)),
		}
		.pipe_focus(focus)
	}
}

trait CameraFocusExt {
	fn pipe_focus(self, focus: Vec3) -> (Vec3, Vec3);
}

impl CameraFocusExt for (Vec3, Vec3) {
	fn pipe_focus(self, _focus: Vec3) -> (Vec3, Vec3) {
		self
	}
}

#[derive(Debug, Clone, Copy, Default)]
struct InputKeys {
	forward: bool,
	backward: bool,
	left: bool,
	right: bool,
	jump: bool,
	sprint: bool,
}

enum PlaygroundCmd {
	SelectZone(Zone),
	ToggleCrouch,
	ResetZone,
	TogglePause,
	Shutdown,
}

#[derive(Debug, Clone)]
struct RenderProp {
	pose: Pose,
	shape: Shape,
	rgba: [u8; 4],
}

#[derive(Debug, Clone)]
struct RenderFrame {
	props: Vec<RenderProp>,
	char_pose: Pose,
	char_shape: Shape,
	char_yaw: f32,
	crouched: bool,
	ceiling_blocked: bool,
	zone: Zone,
	paused: bool,
	grounded: bool,
	on_steep_slope: bool,
	slope_deg: f32,
	stepped_up: bool,
	snapped_to_ground: bool,
	ground_point: Vec3,
	ground_normal: Vec3,
	contacts: Vec<Vec3>,
	trail: Vec<Vec3>,
	platform_pose: Pose,
}

#[derive(Clone, Copy)]
struct ViewportShared {
	width: u32,
	height: u32,
}

impl Default for ViewportShared {
	fn default() -> Self {
		Self {
			width: 1120,
			height: 680,
		}
	}
}

fn standing_shape() -> Shape {
	Shape::Capsule {
		radius: 0.35,
		height: 1.0,
	}
}

fn crouched_shape() -> Shape {
	Shape::Capsule {
		radius: 0.35,
		height: 0.3,
	}
}

struct PlaygroundSim {
	world: PhysicsWorld,
	kcc: KinematicCharacterController,
	char_body: BodyHandle,
	platform_body: BodyHandle,
	static_props: Vec<(BodyHandle, [u8; 4])>,
	dynamic_crates: Vec<BodyHandle>,
	zone: Zone,
	sim_time: f32,
	char_vy: f32,
	char_yaw: f32,
	crouched: bool,
	ceiling_blocked: bool,
	paused: bool,
	last_result: Option<CharacterMoveResult>,
	stepped_recently: bool,
	snapped_recently: bool,
	trail: Vec<Vec3>,
}

impl PlaygroundSim {
	fn new(initial_zone: Zone, showcase: Option<Zone>) -> Self {
		let mut world = PhysicsWorld::new();
		world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		let mut static_props = Vec::new();

		// Ground slab (top y = 0).
		let ground = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, -0.5, 4.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(28.0, 0.5, 28.0),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.expect("ground body");
		static_props.push((ground, [56, 62, 72, 255]));

		// Zone 1 (z = -8.0): 6-step amber staircase + landing + 25 deg walkable teal ramp + 60 deg red steep wall.
		let step_h = 0.22_f32;
		let step_d = 0.50_f32;
		for i in 0..6 {
			let top_y = (i + 1) as f32 * step_h;
			let cx = -4.0 + (i as f32).mul_add(step_d, step_d * 0.5);
			let h = world
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(cx, top_y * 0.5, -8.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(step_d * 0.5, top_y * 0.5, 1.35),
					},
					body_type: BodyType::Static,
					..Default::default()
				})
				.expect("stair step");
			static_props.push((h, [235, 158, 52, 255]));
		}
		let landing_top = 6.0 * step_h;
		let landing = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.5, landing_top * 0.5, -8.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(1.5, landing_top * 0.5, 1.35),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.expect("stair landing");
		static_props.push((landing, [214, 140, 48, 255]));

		// Smooth 25 deg walkable ramp leading down from landing (+X).
		let ramp_angle = -25.0_f32.to_radians();
		let ramp_half_len = 1.75_f32;
		let ramp_thick = 0.16_f32;
		let ramp_rot = Quat::from_rotation_z(ramp_angle);
		let ramp_center = Vec3::new(2.0, landing_top, -8.0) - (ramp_rot * Vec3::new(-ramp_half_len, ramp_thick, 0.0));
		let ramp = world
			.create_body(BodyDesc {
				pose: Pose::new(ramp_center, ramp_rot),
				shape: Shape::Box {
					half_extents: Vec3::new(ramp_half_len, ramp_thick, 1.35),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.expect("walkable ramp");
		static_props.push((ramp, [48, 188, 168, 255]));

		// 60 deg steep red wall beside stairs (z = -11.2).
		let steep_rot = Quat::from_rotation_z(60.0_f32.to_radians());
		let steep_wall = world
			.create_body(BodyDesc {
				pose: Pose::new(Vec3::new(-1.5, 1.2, -11.2), steep_rot),
				shape: Shape::Box {
					half_extents: Vec3::new(1.8, 0.18, 1.0),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.expect("steep wall");
		static_props.push((steep_wall, [218, 66, 66, 255]));

		// Zone 2 (z = 0.0): Moving & rotating kinematic platform.
		let platform_body = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.32, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(1.9, 0.18, 1.9),
				},
				body_type: BodyType::Kinematic,
				..Default::default()
			})
			.expect("kinematic platform");

		// Zone 3 (z = 8.0): Dynamic wooden push crates.
		let crate_positions = [
			Vec3::new(-1.1, 0.45, 8.0),
			Vec3::new(0.1, 0.45, 8.0),
			Vec3::new(0.1, 0.45, 7.0),
			Vec3::new(0.1, 0.45, 9.0),
		];
		let mut dynamic_crates = Vec::with_capacity(crate_positions.len());
		for pos in crate_positions {
			let c = world
				.create_body(BodyDesc {
					pose: Pose::from_position(pos),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.45),
					},
					body_type: BodyType::Dynamic,
					mass: 15.0,
					friction: 0.42,
					..Default::default()
				})
				.expect("dynamic crate");
			dynamic_crates.push(c);
		}

		// Zone 4 (z = 16.0): Low crouch tunnel (bottom clearance = 1.25m).
		let tunnel_top = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.50, 16.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(1.9, 0.25, 2.0),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.expect("tunnel ceiling");
		static_props.push((tunnel_top, [142, 86, 204, 255]));

		for x_off in [-1.68_f32, 1.68_f32] {
			for z_off in [-1.78_f32, 1.78_f32] {
				let pillar = world
					.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(x_off, 0.625, 16.0 + z_off)),
						shape: Shape::Box {
							half_extents: Vec3::new(0.20, 0.625, 0.20),
						},
						body_type: BodyType::Static,
						..Default::default()
					})
					.expect("tunnel pillar");
				static_props.push((pillar, [238, 198, 58, 255]));
			}
		}

		let char_body = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-5.2, 0.865, -8.0)),
				shape: standing_shape(),
				body_type: BodyType::Kinematic,
				..Default::default()
			})
			.expect("character body");
		let kcc = KinematicCharacterController::from_body(&world, char_body, CharacterControllerConfig::default())
			.expect("kcc creation");

		let mut sim = Self {
			world,
			kcc,
			char_body,
			platform_body,
			static_props,
			dynamic_crates,
			zone: initial_zone,
			sim_time: 0.0,
			char_vy: 0.0,
			char_yaw: 0.0,
			crouched: false,
			ceiling_blocked: false,
			paused: false,
			last_result: None,
			stepped_recently: false,
			snapped_recently: false,
			trail: Vec::new(),
		};

		if let Some(sc) = showcase {
			sim.run_showcase(sc);
		} else {
			sim.teleport_to_zone(initial_zone);
		}
		sim
	}

	fn reset_crates(&mut self) {
		let crate_positions = [
			Vec3::new(-1.1, 0.45, 8.0),
			Vec3::new(0.1, 0.45, 8.0),
			Vec3::new(0.1, 0.45, 7.0),
			Vec3::new(0.1, 0.45, 9.0),
		];
		for (&handle, &pos) in self.dynamic_crates.iter().zip(&crate_positions) {
			if let Ok(mut bm) = self.world.body_mut(handle) {
				let _ = bm.set_pose(Pose::from_position(pos));
				let _ = bm.set_linear_velocity(Vec3::ZERO);
				let _ = bm.set_angular_velocity(Vec3::ZERO);
			}
		}
	}

	fn teleport_to_zone(&mut self, zone: Zone) {
		self.zone = zone;
		self.char_vy = 0.0;
		self.char_yaw = 0.0;
		self.ceiling_blocked = false;
		self.stepped_recently = false;
		self.snapped_recently = false;
		self.trail.clear();
		self.sim_time = 0.0;

		if let Ok(mut pm) = self.world.body_mut(self.platform_body) {
			let _ = pm.set_pose(Pose::from_position(Vec3::new(0.0, 0.32, 0.0)));
		}
		self.reset_crates();

		if self.crouched {
			let _ = self.kcc.try_set_shape(&mut self.world, standing_shape());
			self.crouched = false;
		}

		let start_pos = match zone {
			Zone::Stairs => Vec3::new(-5.2, 0.865, -8.0),
			Zone::Platform => Vec3::new(0.85, 1.37, 0.35),
			Zone::Push => Vec3::new(-2.8, 0.865, 8.0),
			Zone::Crouch => Vec3::new(-3.2, 0.865, 16.0),
		};
		let _ = self.kcc.set_pose(&mut self.world, Pose::from_position(start_pos));
		self.trail.push(start_pos);
		let dt = 1.0 / 60.0;
		self.last_result = Some(self.kcc.move_character(&mut self.world, Vec3::new(0.0, -2.0 * dt, 0.0), dt));
	}

	fn toggle_crouch(&mut self) {
		if self.crouched {
			if let Ok(ok) = self.kcc.try_set_shape(&mut self.world, standing_shape()) {
				if ok {
					self.crouched = false;
					self.ceiling_blocked = false;
				} else {
					self.ceiling_blocked = true;
				}
			}
		} else if let Ok(true) = self.kcc.try_set_shape(&mut self.world, crouched_shape()) {
			self.crouched = true;
			self.ceiling_blocked = false;
		}
	}

	fn update_platform(&mut self, dt: f32) {
		self.sim_time += dt;
		let px = (self.sim_time * 1.1).sin() * 2.8;
		let py = (self.sim_time * 0.9).sin().mul_add(0.18, 0.42);
		let rot = Quat::from_rotation_y(self.sim_time * 0.75);
		if let Ok(mut pm) = self.world.body_mut(self.platform_body) {
			let _ = pm.set_pose(Pose::new(Vec3::new(px, py, 0.0), rot));
		}
	}

	fn step_sim(&mut self, wish_horiz: Vec3, jump: bool, dt: f32) {
		self.update_platform(dt);

		if self.kcc.is_grounded() {
			if jump {
				self.char_vy = 6.5;
			} else {
				self.char_vy = -2.0;
			}
		} else {
			self.char_vy = (-18.0_f32).mul_add(dt, self.char_vy).max(-22.0);
		}

		if wish_horiz.length_squared() > 1e-4 {
			self.char_yaw = wish_horiz.z.atan2(wish_horiz.x);
		}

		let disp = Vec3::new(wish_horiz.x * dt, self.char_vy * dt, wish_horiz.z * dt);
		let res = self.kcc.move_character(&mut self.world, disp, dt);
		self.stepped_recently = res.stepped_up;
		self.snapped_recently = res.snapped_to_ground;
		if res.platform_displacement.length_squared() > 1e-8 {
			let fwd = self.kcc.orientation() * Vec3::X;
			self.char_yaw = fwd.z.atan2(fwd.x);
		}
		if self.trail.last().is_none_or(|&p| (p - res.pose.position).length_squared() > 0.015) {
			self.trail.push(res.pose.position);
			if self.trail.len() > 120 {
				self.trail.remove(0);
			}
		}
		self.last_result = Some(res);
		self.world.step(dt);
	}

	fn run_showcase(&mut self, zone: Zone) {
		self.teleport_to_zone(zone);
		let dt = 1.0 / 60.0;
		match zone {
			Zone::Stairs => {
				let mut any_step = false;
				for _ in 0..48 {
					self.step_sim(Vec3::new(4.2, 0.0, 0.0), false, dt);
					any_step |= self.stepped_recently;
				}
				self.stepped_recently = any_step;
			}
			Zone::Platform => {
				for _ in 0..85 {
					self.step_sim(Vec3::ZERO, false, dt);
				}
			}
			Zone::Push => {
				for _ in 0..78 {
					self.step_sim(Vec3::new(4.0, 0.0, 0.0), false, dt);
				}
			}
			Zone::Crouch => {
				self.toggle_crouch();
				for _ in 0..52 {
					self.step_sim(Vec3::new(3.8, 0.0, 0.0), false, dt);
				}
				// Attempt to uncrouch underneath the 1.25m overhead beam (blocked by ceiling clearance).
				self.toggle_crouch();
			}
		}
		self.paused = true;
	}

	#[must_use]
	fn build_frame(&self) -> RenderFrame {
		let mut props = Vec::with_capacity(self.static_props.len() + self.dynamic_crates.len() + 1);
		for &(h, rgba) in &self.static_props {
			if let Ok(v) = self.world.body(h) {
				props.push(RenderProp {
					pose: *v.pose,
					shape: v.collider.shape.clone(),
					rgba,
				});
			}
		}
		let platform_pose = self
			.world
			.body(self.platform_body)
			.map_or(Pose::IDENTITY, |v| *v.pose);
		if let Ok(v) = self.world.body(self.platform_body) {
			props.push(RenderProp {
				pose: *v.pose,
				shape: v.collider.shape.clone(),
				rgba: [42, 194, 232, 255],
			});
		}
		for &c in &self.dynamic_crates {
			if let Ok(v) = self.world.body(c) {
				props.push(RenderProp {
					pose: *v.pose,
					shape: v.collider.shape.clone(),
					rgba: [204, 134, 68, 255],
				});
			}
		}

		let gs = self.kcc.ground_state();
		let contacts = self
			.last_result
			.as_ref()
			.map_or_else(Vec::new, |r| r.contacts.iter().map(|c| c.point).collect());

		let _ = self.char_body;
		RenderFrame {
			props,
			char_pose: self.kcc.pose(),
			char_shape: self.kcc.shape().clone(),
			char_yaw: self.char_yaw,
			crouched: self.crouched,
			ceiling_blocked: self.ceiling_blocked,
			zone: self.zone,
			paused: self.paused,
			grounded: gs.grounded,
			on_steep_slope: gs.on_steep_slope,
			slope_deg: gs.slope_angle.to_degrees(),
			stepped_up: self.stepped_recently,
			snapped_to_ground: self.snapped_recently,
			ground_point: gs.ground_point,
			ground_normal: gs.ground_normal,
			contacts,
			trail: self.trail.clone(),
			platform_pose,
		}
	}
}

struct PlaygroundViewport {
	input_keys: Arc<Mutex<InputKeys>>,
	cmd_tx: Sender<PlaygroundCmd>,
	viewport_shared: Arc<Mutex<ViewportShared>>,
	render_signal: Arc<RenderSignal>,
	mochi_tex: MochiViewportTexture,
	texture_id: Option<u32>,
	corner_radius: f32,
	border_width: f32,
}

impl PlaygroundViewport {
	#[must_use]
	fn new(
		input_keys: Arc<Mutex<InputKeys>>,
		cmd_tx: Sender<PlaygroundCmd>,
		viewport_shared: Arc<Mutex<ViewportShared>>,
		render_signal: Arc<RenderSignal>,
	) -> Self {
		Self {
			input_keys,
			cmd_tx,
			viewport_shared,
			render_signal,
			mochi_tex: MochiViewportTexture::default(),
			texture_id: None,
			corner_radius: 14.0,
			border_width: 1.5,
		}
	}
}

impl Widget for PlaygroundViewport {
	fn layout(&mut self, _ctx: &mut LayoutCtx, constraints: BoxConstraints) -> Vec2<f32> {
		let w = if constraints.max_width.is_finite() {
			constraints.max_width
		} else {
			1120.0
		};
		let h = if constraints.max_height.is_finite() {
			constraints.max_height
		} else {
			680.0
		};
		let size = constraints.constrain(Vec2::new(w.max(64.0), h.max(64.0)));
		let tw = (size.x as u32).clamp(160, 2560);
		let th = (size.y as u32).clamp(120, 1440);
		let mut resized = false;
		if let Ok(mut vp) = self.viewport_shared.lock()
			&& (vp.width != tw || vp.height != th)
		{
			vp.width = tw;
			vp.height = th;
			resized = true;
		}
		if resized {
			self.render_signal.notify();
		}
		size
	}

	fn draw(&self, ctx: &DrawCtx, canvas: &mut Canvas2D) {
		let monet = &ctx.theme.monet;
		let border = monet[MonetRole::SurfaceOutline];
		if let Some(tex_id) = self.texture_id {
			let mut shape = RectShape::new(ctx.bounds, Color::WHITE)
				.radius(self.corner_radius)
				.texture(tex_id);
			if self.border_width > 0.0 {
				shape = shape.border(border, self.border_width);
			}
			canvas.draw(shape);
		} else {
			let shape = RectShape::new(ctx.bounds, monet[MonetRole::SurfaceContainerLowest])
				.radius(self.corner_radius)
				.border(border, self.border_width);
			canvas.draw(shape);
		}
	}

	fn cursor(&self) -> Cursor {
		Cursor::Pointer
	}

	fn handle_event(&mut self, ctx: &mut EventCtx, event: &InputEvent) -> EventResponse {
		match event {
			InputEvent::Key { key_name, pressed, .. } => {
				let mut handled = true;
				if let Ok(mut keys) = self.input_keys.lock() {
					if key_name.eq_ignore_ascii_case("w") || key_name == "ArrowUp" {
						keys.forward = *pressed;
					} else if key_name.eq_ignore_ascii_case("s") || key_name == "ArrowDown" {
						keys.backward = *pressed;
					} else if key_name.eq_ignore_ascii_case("a") || key_name == "ArrowLeft" {
						keys.left = *pressed;
					} else if key_name.eq_ignore_ascii_case("d") || key_name == "ArrowRight" {
						keys.right = *pressed;
					} else if key_name == "Space" || key_name == " " {
						keys.jump = *pressed;
					} else if key_name == "Shift" || key_name == "ShiftLeft" || key_name == "ShiftRight" {
						keys.sprint = *pressed;
					} else {
						handled = false;
					}
				}
				if *pressed {
					if key_name == "1" {
						let _ = self.cmd_tx.send(PlaygroundCmd::SelectZone(Zone::Stairs));
						handled = true;
					} else if key_name == "2" {
						let _ = self.cmd_tx.send(PlaygroundCmd::SelectZone(Zone::Platform));
						handled = true;
					} else if key_name == "3" {
						let _ = self.cmd_tx.send(PlaygroundCmd::SelectZone(Zone::Push));
						handled = true;
					} else if key_name == "4" {
						let _ = self.cmd_tx.send(PlaygroundCmd::SelectZone(Zone::Crouch));
						handled = true;
					} else if key_name.eq_ignore_ascii_case("c") {
						let _ = self.cmd_tx.send(PlaygroundCmd::ToggleCrouch);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("r") {
						let _ = self.cmd_tx.send(PlaygroundCmd::ResetZone);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("p") {
						let _ = self.cmd_tx.send(PlaygroundCmd::TogglePause);
						handled = true;
					}
				}
				if handled {
					ctx.request_redraw();
					return EventResponse::Handled;
				}
			}
			InputEvent::FocusLost => {
				if let Ok(mut keys) = self.input_keys.lock() {
					*keys = InputKeys::default();
				}
				return EventResponse::Handled;
			}
			_ => {}
		}
		EventResponse::Ignored
	}

	fn set_property(&mut self, key: &str, value: &PropertyValue, _ctx: &PropertyCtx) -> Result<(), PropertyError> {
		match key {
			"corner_radius" => self.corner_radius = value.expect_f32()?,
			"border_width" => self.border_width = value.expect_f32()?,
			_ => return Err(PropertyError::NotFound),
		}
		Ok(())
	}
}

#[derive(Clone, Copy)]
struct HudNodes {
	viewport: Option<ObjectID>,
	hud_scenario: Option<ObjectID>,
	hud_ground: Option<ObjectID>,
	hud_flags: Option<ObjectID>,
	hud_pos: Option<ObjectID>,
	btn_pause: Option<ObjectID>,
}

fn update_hud(tree: &mut UiTree, nodes: HudNodes, frame: &RenderFrame) {
	if let Some(id) = nodes.hud_scenario
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = frame.zone.label().to_owned();
	}
	if let Some(id) = nodes.hud_ground
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		let g = if frame.grounded {
			"YES"
		} else if frame.on_steep_slope {
			"STEEP"
		} else {
			"AIR"
		};
		txt.text = format!("Grounded: {g} | Slope: {:.1} deg", frame.slope_deg);
	}
	if let Some(id) = nodes.hud_flags
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		let crouch_str = if frame.crouched {
			if frame.ceiling_blocked { "CROUCH[CEIL]" } else { "CROUCH" }
		} else {
			"STAND"
		};
		txt.text = format!(
			"StepUp: {} | Snap: {} | Pose: {}",
			if frame.stepped_up { "YES" } else { "NO" },
			if frame.snapped_to_ground { "YES" } else { "NO" },
			crouch_str
		);
	}
	if let Some(id) = nodes.hud_pos
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		let p = frame.char_pose.position;
		txt.text = format!("Pos: ({:.2}, {:.2}, {:.2})", p.x, p.y, p.z);
	}
	if let Some(id) = nodes.btn_pause
		&& let Some(btn) = tree.get_widget_mut::<Button>(id)
	{
		btn.label = if frame.paused { "Resume (P)" } else { "Pause (P)" }.to_owned();
	}
}

fn render_playground(mochi: &mut MochiGpuContext, frame: &RenderFrame, width: u32, height: u32, time: f32, dt: f32) -> Result<(), String> {
	mochi.begin_frame(true);

	for prop in &frame.props {
		mochi.spawn_baryon_shape(&prop.shape, &prop.pose, prop.rgba, false, true);
	}

	// Orientation marker stripe on top of moving/rotating platform.
	let stripe_pose = frame.platform_pose.compose(&Pose::from_position(Vec3::new(0.85, 0.20, 0.0)));
	mochi.spawn_box(&stripe_pose, Vec3::new(0.75, 0.03, 0.22), [22, 48, 86, 255], false);

	// Character capsule + forward-facing visor.
	let char_rgba = if frame.crouched {
		[50, 225, 130, 255]
	} else {
		[55, 165, 255, 255]
	};
	mochi.spawn_baryon_shape(&frame.char_shape, &frame.char_pose, char_rgba, false, true);

	let visor_y = if frame.crouched { 0.18 } else { 0.42 };
	let yaw_rot = Quat::from_rotation_y(-frame.char_yaw);
	let visor_pose = Pose::new(
		frame.char_pose.position + yaw_rot * Vec3::new(0.28, visor_y, 0.0),
		yaw_rot,
	);
	mochi.spawn_box(&visor_pose, Vec3::new(0.10, 0.09, 0.22), [248, 245, 210, 255], false);

	// Debug overlay: trail, ground normal, and contact markers.
	{
		let debug = mochi.debug_draw_mut();
		let trail_col = rgba_u8_to_f32([255, 224, 64, 255]);
		for seg in frame.trail.windows(2) {
			debug.line(to_mochi_vec3(seg[0]), to_mochi_vec3(seg[1]), trail_col);
		}
		if frame.grounded {
			let gp = to_mochi_vec3(frame.ground_point);
			let gn = to_mochi_vec3(frame.ground_normal);
			debug.line(gp, gp + gn * 0.9, [0.25, 0.98, 0.45, 1.0]);
		}
		let contact_col = [1.0, 0.35, 0.2, 1.0];
		for &cp in &frame.contacts {
			debug.wire_sphere(to_mochi_vec3(cp), 0.08, contact_col);
		}
	}

	let (eye, target) = frame.zone.camera(frame.char_pose.position);
	mochi.render_look_at(eye, target, 52.0, 220.0, [0.16, 0.24, 0.36, 1.0], width, height, time, dt)
}

fn spawn_sim_thread(
	initial_zone: Zone,
	showcase: Option<Zone>,
	cmd_rx: Receiver<PlaygroundCmd>,
	input_keys: Arc<Mutex<InputKeys>>,
	latest_frame: Arc<Mutex<Arc<RenderFrame>>>,
	sim_gen: Arc<AtomicU64>,
	render_signal: Arc<RenderSignal>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("kcc-playground-sim".to_owned())
		.spawn(move || {
			let mut sim = PlaygroundSim::new(initial_zone, showcase);
			if let Ok(mut guard) = latest_frame.lock() {
				*guard = Arc::new(sim.build_frame());
			}
			sim_gen.fetch_add(1, Ordering::Release);
			render_signal.notify();
			wake_ui();

			let dt = 1.0 / 60.0;
			let mut last_tick = Instant::now();
			loop {
				let mut dirty = false;
				while let Ok(cmd) = cmd_rx.try_recv() {
					match cmd {
						PlaygroundCmd::SelectZone(z) => {
							sim.paused = false;
							sim.teleport_to_zone(z);
							dirty = true;
						}
						PlaygroundCmd::ToggleCrouch => {
							sim.toggle_crouch();
							dirty = true;
						}
						PlaygroundCmd::ResetZone => {
							let z = sim.zone;
							sim.teleport_to_zone(z);
							dirty = true;
						}
						PlaygroundCmd::TogglePause => {
							sim.paused = !sim.paused;
							dirty = true;
						}
						PlaygroundCmd::Shutdown => return,
					}
				}

				if !sim.paused {
					let keys = input_keys.lock().map_or_else(|_| InputKeys::default(), |g| *g);
					let move_x = (i32::from(keys.right) - i32::from(keys.left)) as f32;
					let move_z = (i32::from(keys.backward) - i32::from(keys.forward)) as f32;
					let speed = if keys.sprint { 7.2 } else { 4.2 };
					let wish = try_normalize_vec3(Vec3::new(move_x, 0.0, move_z)).unwrap_or(Vec3::ZERO) * speed;
					sim.step_sim(wish, keys.jump, dt);
					dirty = true;
				}

				if dirty {
					if let Ok(mut guard) = latest_frame.lock() {
						*guard = Arc::new(sim.build_frame());
					}
					sim_gen.fetch_add(1, Ordering::Release);
					render_signal.notify();
					wake_ui();
				}

				let elapsed = last_tick.elapsed();
				let target = Duration::from_micros(16_667);
				if elapsed < target {
					thread::sleep(target - elapsed);
				}
				last_tick = Instant::now();
			}
		})
		.expect("spawn kcc sim thread")
}

fn spawn_render_thread(
	signal: Arc<RenderSignal>,
	latest_frame: Arc<Mutex<Arc<RenderFrame>>>,
	viewport_shared: Arc<Mutex<ViewportShared>>,
	event_tx: Sender<MochiRenderEvent>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("kcc-playground-mochi".to_owned())
		.spawn(move || {
			let mut mochi = match MochiGpuContext::new("Baryon KCC Playground") {
				Ok(ctx) => ctx,
				Err(err) => {
					eprintln!("Failed to initialize Mochi GPU context: {err}");
					return;
				}
			};
			let mut current_size = (0_u32, 0_u32);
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
							eprintln!("Failed to recreate Mochi target ({vw}x{vh}): {err}");
							continue;
						}
					}
				}

				if let Err(err) = render_playground(&mut mochi, &frame, vw, vh, time, dt) {
					eprintln!("Mochi KCC render error: {err}");
					continue;
				}
				wake_ui();
			}
		})
		.expect("spawn kcc render thread")
}

fn parse_showcase_arg() -> Option<Zone> {
	let mut args = std::env::args().skip(1);
	while let Some(arg) = args.next() {
		if arg == "--showcase"
			&& let Some(val) = args.next()
		{
			return match val.to_ascii_lowercase().as_str() {
				"stairs" => Some(Zone::Stairs),
				"platform" => Some(Zone::Platform),
				"push" => Some(Zone::Push),
				"crouch" => Some(Zone::Crouch),
				_ => None,
			};
		}
	}
	None
}

fn main() {
	nimbus::except::start();

	let showcase = parse_showcase_arg();
	let initial_zone = showcase.unwrap_or(Zone::Stairs);

	let (cmd_tx, cmd_rx) = mpsc::channel::<PlaygroundCmd>();
	let input_keys = Arc::new(Mutex::new(InputKeys::default()));
	let viewport_shared = Arc::new(Mutex::new(ViewportShared::default()));
	let render_signal = Arc::new(RenderSignal::new());
	let sim_gen = Arc::new(AtomicU64::new(0));
	let (mochi_tx, mochi_rx) = mpsc::channel::<MochiRenderEvent>();

	let placeholder_frame = Arc::new(RenderFrame {
		props: Vec::new(),
		char_pose: Pose::from_position(Vec3::new(-5.2, 0.865, -8.0)),
		char_shape: standing_shape(),
		char_yaw: 0.0,
		crouched: false,
		ceiling_blocked: false,
		zone: initial_zone,
		paused: false,
		grounded: true,
		on_steep_slope: false,
		slope_deg: 0.0,
		stepped_up: false,
		snapped_to_ground: false,
		ground_point: Vec3::ZERO,
		ground_normal: Vec3::Y,
		contacts: Vec::new(),
		trail: Vec::new(),
		platform_pose: Pose::IDENTITY,
	});
	let latest_frame = Arc::new(Mutex::new(placeholder_frame));

	let monet = Monet::from_system().unwrap_or_else(|| {
		Monet::new(
			Color::from_oklch(0.66, 0.15, 240.0),
			Color::from_oklch(0.60, 0.11, 180.0),
			Color::from_oklch(0.68, 0.13, 85.0),
			true,
		)
	});
	let theme = Theme {
		elevation: ElevationTokens::default(),
		radius: RadiusTokens::default(),
		stroke: StrokeTokens::default(),
		monet,
	};

	let mut app = Application::new(theme);
	let app_theme = app.theme;
	let title = match showcase {
		Some(z) => format!("Baryon KCC Playground — {}", z.label()),
		None => "Baryon KCC Playground".to_owned(),
	};
	let main_handle = app.create_window(Window::new(&title, 1280, 760));
	let main_window = app.window_mut(main_handle).expect("main window");
	let tasks = main_window.task_queue();

	let wake_ui: Arc<dyn Fn() + Send + Sync> = {
		let tq = tasks.clone();
		Arc::new(move || {
			tq.push_tree(|tree| {
				tree.needs_redraw = true;
			});
		})
	};

	let nodes_cell = Rc::new(Cell::new(HudNodes {
		viewport: None,
		hud_scenario: None,
		hud_ground: None,
		hud_flags: None,
		hud_pos: None,
		btn_pause: None,
	}));

	{
		let keys_w = Arc::clone(&input_keys);
		let tx_w = cmd_tx.clone();
		let vp_w = Arc::clone(&viewport_shared);
		let sig_w = Arc::clone(&render_signal);
		let mut registry = WidgetRegistry::global().write().expect("widget registry");
		nimbus::ui::register_widgets(&mut registry);
		registry.register("kcc_playground::viewport", move || {
			Box::new(PlaygroundViewport::new(
				Arc::clone(&keys_w),
				tx_w.clone(),
				Arc::clone(&vp_w),
				Arc::clone(&sig_w),
			))
		});
	}

	let sim_handle = spawn_sim_thread(
		initial_zone,
		showcase,
		cmd_rx,
		input_keys,
		Arc::clone(&latest_frame),
		Arc::clone(&sim_gen),
		Arc::clone(&render_signal),
		Arc::clone(&wake_ui),
	);
	let render_handle = spawn_render_thread(
		Arc::clone(&render_signal),
		Arc::clone(&latest_frame),
		Arc::clone(&viewport_shared),
		mochi_tx,
		wake_ui,
	);

	let mut events = MethodTable::new();
	for (name, zone) in [
		("ZoneStairs", Zone::Stairs),
		("ZonePlatform", Zone::Platform),
		("ZonePush", Zone::Push),
		("ZoneCrouch", Zone::Crouch),
	] {
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register(name, move || {
			let _ = tx.send(PlaygroundCmd::SelectZone(zone));
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| {
				if let Some(id) = vp {
					tree.focused_node = Some(id);
				}
			});
		});
	}
	{
		let tx = cmd_tx.clone();
		events.register("ToggleCrouch", move || {
			let _ = tx.send(PlaygroundCmd::ToggleCrouch);
		});
	}
	{
		let tx = cmd_tx.clone();
		events.register("ResetZone", move || {
			let _ = tx.send(PlaygroundCmd::ResetZone);
		});
	}
	{
		let tx = cmd_tx.clone();
		events.register("TogglePause", move || {
			let _ = tx.send(PlaygroundCmd::TogglePause);
		});
	}

	let scene = nimbus::qdl::load_into_tree(
		include_str!("playground.qdl"),
		main_window.tree_mut(),
		&app_theme,
		&events,
	)
	.expect("load playground.qdl");

	let nodes = HudNodes {
		viewport: scene.named_nodes.get("kcc_viewport").copied(),
		hud_scenario: scene.named_nodes.get("hud_scenario").copied(),
		hud_ground: scene.named_nodes.get("hud_ground").copied(),
		hud_flags: scene.named_nodes.get("hud_flags").copied(),
		hud_pos: scene.named_nodes.get("hud_pos").copied(),
		btn_pause: scene.named_nodes.get("btn_pause").copied(),
	};
	nodes_cell.set(nodes);
	if let Some(id) = nodes.viewport {
		main_window.tree_mut().focused_node = Some(id);
	}

	let mut last_ui_sim_gen = 0_u64;
	app.set_on_pre_render(move |device, cmd_manager, window| {
		let mut latest_export = None;
		while let Ok(ev) = mochi_rx.try_recv() {
			match ev {
				MochiRenderEvent::ExportedTarget {
					handle,
					allocation_size,
					width,
					height,
				} => latest_export = Some((handle, allocation_size, width, height)),
			}
		}
		if let Some((handle, allocation_size, width, height)) = latest_export
			&& let Some(vp_id) = nodes.viewport
			&& let Some(vp) = window.tree_mut().get_widget_mut::<PlaygroundViewport>(vp_id)
		{
			match vp
				.mochi_tex
				.import_target(device, cmd_manager, handle, allocation_size, width, height)
			{
				Ok(tex_id) => {
					vp.texture_id = Some(tex_id);
					window.tree_mut().needs_redraw = true;
				}
				Err(err) => eprintln!("Failed to import Mochi KCC texture: {err}"),
			}
		}

		let cur_gen = sim_gen.load(Ordering::Acquire);
		if cur_gen != last_ui_sim_gen {
			match latest_frame.try_lock() {
				Ok(guard) => {
					let frame = Arc::clone(&guard);
					drop(guard);
					last_ui_sim_gen = cur_gen;
					update_hud(window.tree_mut(), nodes, &frame);
				}
				Err(TryLockError::WouldBlock) => {
					window.tree.needs_redraw = true;
				}
				Err(TryLockError::Poisoned(_)) => {}
			}
		}
	});

	if let Err(err) = app.run() {
		eprintln!("KCC Playground exited with error: {err}");
	}

	let _ = cmd_tx.send(PlaygroundCmd::Shutdown);
	render_signal.shutdown();
	let _ = render_handle.join();
	let _ = sim_handle.join();
}
