// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::game::{CameraMode, CommandSender, DriveKeys, GameCommand};
use crate::renderer::{GameRenderFrame, OrbitCamera, RenderSignal};
use nimbus::core::{
	BoxConstraints, ButtonState, Cursor, DrawCtx, EventCtx, EventResponse, InputEvent, LayoutCtx, MouseButton,
	PropertyCtx, PropertyError, PropertyValue, Widget,
};
use nimbus::math::{Color, Rect, Vec2};
use nimbus::render2d::{Canvas2D, RectShape};
use nimbus::theme::MonetRole;
use observer::mochi_engine::MochiViewportTexture;
use std::cell::Cell;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy)]
pub struct DriveViewportShared {
	pub camera_mode: CameraMode,
	pub orbit_camera: OrbitCamera,
	pub width: u32,
	pub height: u32,
}

impl Default for DriveViewportShared {
	fn default() -> Self {
		Self {
			camera_mode: CameraMode::Chase,
			orbit_camera: OrbitCamera::default(),
			width: 960,
			height: 600,
		}
	}
}

pub struct DriveViewportWidget {
	drive_keys: Arc<Mutex<DriveKeys>>,
	cmd_tx: CommandSender,
	viewport_shared: Arc<Mutex<DriveViewportShared>>,
	render_signal: Arc<RenderSignal>,
	on_cycle_camera: Arc<dyn Fn(CameraMode) + Send + Sync>,
	pub mochi_tex: MochiViewportTexture,
	pub texture_id: Option<u32>,
	pub hud_frame: Option<Arc<GameRenderFrame>>,
	corner_radius: f32,
	border_width: f32,
	drag_button: Option<MouseButton>,
	last_pointer: Vec2<f32>,
	last_bounds: Cell<Rect<f32>>,
}

impl DriveViewportWidget {
	#[must_use]
	pub fn new(
		drive_keys: Arc<Mutex<DriveKeys>>,
		cmd_tx: CommandSender,
		viewport_shared: Arc<Mutex<DriveViewportShared>>,
		render_signal: Arc<RenderSignal>,
		on_cycle_camera: Arc<dyn Fn(CameraMode) + Send + Sync>,
	) -> Self {
		Self {
			drive_keys,
			cmd_tx,
			viewport_shared,
			render_signal,
			on_cycle_camera,
			mochi_tex: MochiViewportTexture::default(),
			texture_id: None,
			hud_frame: None,
			corner_radius: 14.0,
			border_width: 1.5,
			drag_button: None,
			last_pointer: Vec2::ZERO,
			last_bounds: Cell::new(Rect::ZERO),
		}
	}
}

impl Widget for DriveViewportWidget {
	fn layout(&mut self, _ctx: &mut LayoutCtx, constraints: BoxConstraints) -> Vec2<f32> {
		let w = if constraints.max_width.is_finite() {
			constraints.max_width
		} else {
			960.0
		};
		let h = if constraints.max_height.is_finite() {
			constraints.max_height
		} else {
			600.0
		};
		let size = constraints.constrain(Vec2::new(w.max(64.0), h.max(64.0)));
		let target_w = (size.x as u32).clamp(160, 2560);
		let target_h = (size.y as u32).clamp(120, 1440);
		let mut resized = false;
		if let Ok(mut vp) = self.viewport_shared.lock()
			&& (vp.width != target_w || vp.height != target_h)
		{
			vp.width = target_w;
			vp.height = target_h;
			resized = true;
		}
		if resized {
			self.render_signal.notify();
		}
		size
	}

	fn draw(&self, ctx: &DrawCtx, canvas: &mut Canvas2D) {
		self.last_bounds.set(ctx.bounds);
		let monet = &ctx.theme.monet;
		let border_col = monet[MonetRole::SurfaceOutline];
		if let Some(tex_id) = self.texture_id {
			let mut shape = RectShape::new(ctx.bounds, Color::WHITE)
				.radius(self.corner_radius)
				.texture(tex_id);
			if self.border_width > 0.0 {
				shape = shape.border(border_col, self.border_width);
			}
			canvas.draw(shape);
		} else {
			let shape = RectShape::new(ctx.bounds, monet[MonetRole::SurfaceContainerLowest])
				.radius(self.corner_radius)
				.border(border_col, self.border_width);
			canvas.draw(shape);
		}

		if let Some(frame) = &self.hud_frame
			&& ctx.bounds.width() >= 220.0
			&& ctx.bounds.height() >= 160.0
		{
			let size = 112.0_f32;
			let margin = 12.0_f32;
			let x0 = ctx.bounds.x() + ctx.bounds.width() - size - margin;
			let y0 = ctx.bounds.y() + margin;
			canvas.draw(
				RectShape::new(Rect::new(x0, y0, size, size), Color::new(0.055, 0.07, 0.11, 0.74))
					.radius(8.0)
					.border(Color::new(0.35, 0.42, 0.55, 0.6), 1.0),
			);

			let (bmin, bmax) = frame.world_bounds;
			let span_x = (bmax.x - bmin.x).max(1.0);
			let span_z = (bmax.z - bmin.z).max(1.0);
			let map_pt = |p: baryon::math::Vec3| -> (f32, f32) {
				let nx = ((p.x - bmin.x) / span_x).clamp(0.05, 0.95);
				let nz = ((p.z - bmin.z) / span_z).clamp(0.05, 0.95);
				(nx.mul_add(size - 12.0, x0 + 6.0), nz.mul_add(size - 12.0, y0 + 6.0))
			};
			let draw_dot = |canvas: &mut Canvas2D, x: f32, y: f32, r: f32, col: Color| {
				canvas.draw(RectShape::new(Rect::new(x - r, y - r, r * 2.0, r * 2.0), col).radius(r));
			};

			for (i, cp) in frame.checkpoints.iter().enumerate() {
				let (x, y) = map_pt(cp.position);
				let is_active = i == frame.active_cp;
				let col = if is_active {
					Color::new(1.0, 0.84, 0.25, 1.0)
				} else {
					Color::new(0.30, 0.65, 0.73, 0.8)
				};
				draw_dot(canvas, x, y, if is_active { 4.0 } else { 2.5 }, col);
			}
			let (cx, cy) = map_pt(frame.player_pose.position);
			draw_dot(canvas, cx, cy, 3.5, Color::new(1.0, 0.27, 0.31, 1.0));
		}
	}

	fn cursor(&self) -> Cursor {
		if self.drag_button.is_some() {
			Cursor::Grabbing
		} else {
			Cursor::Crosshair
		}
	}

	fn handle_event(&mut self, ctx: &mut EventCtx, event: &InputEvent) -> EventResponse {
		match event {
			InputEvent::Key { key_name, pressed, .. } => {
				let mut handled = true;
				if let Ok(mut keys) = self.drive_keys.lock() {
					if key_name.eq_ignore_ascii_case("w") || key_name == "ArrowUp" {
						keys.forward = *pressed;
					} else if key_name.eq_ignore_ascii_case("s") || key_name == "ArrowDown" {
						keys.backward = *pressed;
					} else if key_name.eq_ignore_ascii_case("a") || key_name == "ArrowLeft" {
						keys.left = *pressed;
					} else if key_name.eq_ignore_ascii_case("d") || key_name == "ArrowRight" {
						keys.right = *pressed;
					} else if key_name == "Space" || key_name == " " {
						keys.handbrake = *pressed;
					} else if key_name == "Shift" || key_name == "ShiftLeft" || key_name == "ShiftRight" {
						keys.nitro = *pressed;
					} else {
						handled = false;
					}
				}

				if *pressed {
					if key_name.eq_ignore_ascii_case("e") || key_name == "Enter" {
						self.cmd_tx.send(GameCommand::FireCannon);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("x") || key_name.eq_ignore_ascii_case("q") {
						self.cmd_tx.send(GameCommand::TriggerShockwave);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("t") {
						self.cmd_tx.send(GameCommand::ToggleSlowMo);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("g") {
						self.cmd_tx.send(GameCommand::ToggleVortex);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("r") {
						self.cmd_tx.send(GameCommand::ResetCar);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("f") {
						self.cmd_tx.send(GameCommand::FlipCar);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("c") {
						if let Ok(mut vp) = self.viewport_shared.lock() {
							vp.camera_mode = vp.camera_mode.next();
							(self.on_cycle_camera)(vp.camera_mode);
						}
						self.render_signal.notify();
						handled = true;
					} else if key_name.eq_ignore_ascii_case("p") || key_name == "Escape" {
						self.cmd_tx.send(GameCommand::TogglePause);
						handled = true;
					}
				}

				if handled {
					ctx.request_redraw();
					return EventResponse::Handled;
				}
			}
			InputEvent::FocusLost => {
				if let Ok(mut keys) = self.drive_keys.lock() {
					*keys = DriveKeys::default();
				}
				return EventResponse::Handled;
			}
			InputEvent::PointerButton {
				button,
				state,
				position,
			} => match state {
				ButtonState::Pressed => {
					if matches!(button, MouseButton::Left | MouseButton::Right) {
						self.drag_button = Some(*button);
						self.last_pointer = *position;
						ctx.request_redraw();
						return EventResponse::Handled;
					}
				}
				ButtonState::Released => {
					if self.drag_button == Some(*button) {
						self.drag_button = None;
						ctx.request_redraw();
						return EventResponse::Handled;
					}
				}
			},
			InputEvent::PointerMoved { position } => {
				if self.drag_button.is_some() {
					let dx = position.x - self.last_pointer.x;
					let dy = position.y - self.last_pointer.y;
					self.last_pointer = *position;
					if let Ok(mut vp) = self.viewport_shared.lock() {
						vp.camera_mode = CameraMode::Orbit;
						vp.orbit_camera.orbit(dx, dy);
						(self.on_cycle_camera)(vp.camera_mode);
					}
					self.render_signal.notify();
					ctx.request_redraw();
					return EventResponse::Handled;
				}
			}
			InputEvent::PointerScroll { delta } if delta.y.abs() > 0.0 => {
				if let Ok(mut vp) = self.viewport_shared.lock() {
					vp.orbit_camera.zoom(delta.y * 12.0);
				}
				self.render_signal.notify();
				ctx.request_redraw();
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
