// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::city::CarStyle;
use crate::game::{CameraMode, CityCommand, CommandSender, InputKeys, WeaponKind};
use crate::mouse_lock::MouseLocker;
use crate::renderer::{CityRenderFrame, RenderSignal};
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
pub struct CityViewportShared {
	pub camera_mode: CameraMode,
	pub width: u32,
	pub height: u32,
}

impl Default for CityViewportShared {
	fn default() -> Self {
		Self {
			camera_mode: CameraMode::ThirdPerson,
			width: 960,
			height: 600,
		}
	}
}

pub struct CityViewportWidget {
	input_keys: Arc<Mutex<InputKeys>>,
	cmd_tx: CommandSender,
	viewport_shared: Arc<Mutex<CityViewportShared>>,
	render_signal: Arc<RenderSignal>,
	on_cycle_camera: Arc<dyn Fn(CameraMode) + Send + Sync>,
	pub mochi_tex: MochiViewportTexture,
	pub texture_id: Option<u32>,
	pub hud_frame: Option<Arc<CityRenderFrame>>,
	corner_radius: f32,
	border_width: f32,
	mouse_locker: MouseLocker,
	mouse_captured: bool,
	has_last_pointer: bool,
	last_pointer: Vec2<f32>,
	last_bounds: Cell<Rect<f32>>,
}

impl CityViewportWidget {
	#[must_use]
	pub fn new(
		input_keys: Arc<Mutex<InputKeys>>,
		cmd_tx: CommandSender,
		viewport_shared: Arc<Mutex<CityViewportShared>>,
		render_signal: Arc<RenderSignal>,
		on_cycle_camera: Arc<dyn Fn(CameraMode) + Send + Sync>,
	) -> Self {
		Self {
			input_keys,
			cmd_tx,
			viewport_shared,
			render_signal,
			on_cycle_camera,
			mochi_tex: MochiViewportTexture::default(),
			texture_id: None,
			hud_frame: None,
			corner_radius: 14.0,
			border_width: 1.5,
			mouse_locker: MouseLocker::new(),
			mouse_captured: false,
			has_last_pointer: false,
			last_pointer: Vec2::ZERO,
			last_bounds: Cell::new(Rect::ZERO),
		}
	}

	pub fn poll_locked_mouse(&mut self) {
		if !self.mouse_captured || !self.mouse_locker.is_locked() {
			return;
		}
		if let Some((dx, dy)) = self.mouse_locker.poll_delta() {
			self.cmd_tx.send(CityCommand::LookDelta(dx, dy));
		}
		if !self.mouse_locker.is_locked() {
			self.mouse_captured = false;
			self.has_last_pointer = false;
			if let Ok(mut keys) = self.input_keys.lock() {
				keys.edge_turn = 0.0;
				keys.shoot_held = false;
			}
		}
	}
}

impl Widget for CityViewportWidget {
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
		let border_col = if self.mouse_captured {
			monet[MonetRole::Primary]
		} else {
			monet[MonetRole::SurfaceOutline]
		};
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

		if let Some(frame) = &self.hud_frame {
			// Crosshair when on foot
			if !frame.hud.in_vehicle {
				let cx = ctx.bounds.width().mul_add(0.5, ctx.bounds.x());
				let cy = ctx.bounds.height().mul_add(0.5, ctx.bounds.y());
				let ch_col = Color::new(0.96, 0.98, 1.0, 0.92);
				canvas.draw(RectShape::new(Rect::new(cx - 8.0, cy - 1.0, 5.0, 2.0), ch_col));
				canvas.draw(RectShape::new(Rect::new(cx + 3.0, cy - 1.0, 5.0, 2.0), ch_col));
				canvas.draw(RectShape::new(Rect::new(cx - 1.0, cy - 8.0, 2.0, 5.0), ch_col));
				canvas.draw(RectShape::new(Rect::new(cx - 1.0, cy + 3.0, 2.0, 5.0), ch_col));
			}

			// Radar minimap in top-right
			if ctx.bounds.width() >= 220.0 && ctx.bounds.height() >= 160.0 {
				let size = 122.0_f32;
				let margin = 12.0_f32;
				let x0 = ctx.bounds.x() + ctx.bounds.width() - size - margin;
				let y0 = ctx.bounds.y() + margin;
				canvas.draw(
					RectShape::new(Rect::new(x0, y0, size, size), Color::new(0.055, 0.07, 0.11, 0.78))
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

				for &(pos, style) in &frame.car_positions {
					let (x, y) = map_pt(pos);
					let col = match style {
						CarStyle::PoliceSuv => Color::new(0.35, 0.65, 1.0, 1.0),
						CarStyle::GoldMuscle => Color::new(0.96, 0.78, 0.25, 1.0),
						CarStyle::SportsCoupe => Color::new(0.86, 0.43, 0.43, 1.0),
					};
					draw_dot(canvas, x, y, 2.5, col);
				}
				for &ep in &frame.enemies {
					let (x, y) = map_pt(ep);
					draw_dot(canvas, x, y, 2.5, Color::new(1.0, 0.24, 0.25, 1.0));
				}
				let (px, py) = map_pt(frame.patron_pos);
				draw_dot(canvas, px, py, 3.5, Color::new(0.43, 0.92, 1.0, 1.0));
				if let Some(wp) = frame.waypoint {
					let (wx, wy) = map_pt(wp);
					draw_dot(canvas, wx, wy, 4.5, Color::new(1.0, 0.86, 0.22, 1.0));
				}
				let (cx, cy) = map_pt(frame.focus_pos);
				draw_dot(canvas, cx, cy, 3.5, Color::new(0.39, 0.98, 0.57, 1.0));
			}
		}
	}

	fn cursor(&self) -> Cursor {
		if self.mouse_captured {
			Cursor::Crosshair
		} else {
			Cursor::Pointer
		}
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
					} else if key_name.eq_ignore_ascii_case("q") {
						keys.look_left = *pressed;
					} else if key_name.eq_ignore_ascii_case("x") {
						keys.look_right = *pressed;
					} else if key_name == "Space" || key_name == " " {
						keys.jump_or_drift = *pressed;
					} else if key_name == "Shift" || key_name == "ShiftLeft" || key_name == "ShiftRight" {
						keys.sprint_or_nitro = *pressed;
					} else if key_name.eq_ignore_ascii_case("g") || key_name == "Enter" {
						keys.shoot_held = *pressed;
					} else {
						handled = false;
					}
				}

				if *pressed {
					if key_name.eq_ignore_ascii_case("f") {
						self.cmd_tx.send(CityCommand::ToggleVehicle);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("e") {
						self.cmd_tx.send(CityCommand::Interact);
						handled = true;
					} else if key_name == "1" {
						self.cmd_tx.send(CityCommand::SelectWeapon(WeaponKind::Pistol));
						handled = true;
					} else if key_name == "2" {
						self.cmd_tx.send(CityCommand::SelectWeapon(WeaponKind::Smg));
						handled = true;
					} else if key_name == "3" {
						self.cmd_tx.send(CityCommand::SelectWeapon(WeaponKind::Rpg));
						handled = true;
					} else if key_name.eq_ignore_ascii_case("t") {
						self.cmd_tx.send(CityCommand::ToggleSlowMo);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("c") {
						let mut next_mode = CameraMode::ThirdPerson;
						if let Ok(mut vp) = self.viewport_shared.lock() {
							vp.camera_mode = vp.camera_mode.next();
							next_mode = vp.camera_mode;
							(self.on_cycle_camera)(next_mode);
						}
						self.cmd_tx.send(CityCommand::SetCameraMode(next_mode));
						self.render_signal.notify();
						handled = true;
					} else if key_name.eq_ignore_ascii_case("r") {
						self.cmd_tx.send(CityCommand::Respawn);
						handled = true;
					} else if key_name == "Escape" {
						if self.mouse_captured {
							self.mouse_captured = false;
							self.has_last_pointer = false;
							self.mouse_locker.unlock();
							if let Ok(mut keys) = self.input_keys.lock() {
								keys.edge_turn = 0.0;
								keys.shoot_held = false;
							}
						} else {
							self.cmd_tx.send(CityCommand::TogglePause);
						}
						handled = true;
					} else if key_name.eq_ignore_ascii_case("p") {
						self.cmd_tx.send(CityCommand::TogglePause);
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
				self.mouse_captured = false;
				self.has_last_pointer = false;
				self.mouse_locker.unlock();
				return EventResponse::Handled;
			}
			InputEvent::PointerLeft => {
				self.has_last_pointer = false;
				if let Ok(mut keys) = self.input_keys.lock() {
					keys.edge_turn = 0.0;
				}
				return EventResponse::Handled;
			}
			InputEvent::PointerButton {
				button,
				state,
				position,
			} => match state {
				ButtonState::Pressed => {
					if !self.mouse_captured && matches!(*button, MouseButton::Left | MouseButton::Right) {
						self.mouse_captured = true;
						let _ = self.mouse_locker.lock();
						self.last_pointer = *position;
						self.has_last_pointer = true;
						ctx.request_redraw();
						return EventResponse::Handled;
					}
					if self.mouse_captured && *button == MouseButton::Left {
						if let Ok(mut keys) = self.input_keys.lock() {
							keys.shoot_held = true;
						}
						self.cmd_tx.send(CityCommand::FireOnce);
						return EventResponse::Handled;
					}
				}
				ButtonState::Released => {
					if *button == MouseButton::Left {
						if let Ok(mut keys) = self.input_keys.lock() {
							keys.shoot_held = false;
						}
						return EventResponse::Handled;
					}
				}
			},
			InputEvent::PointerMoved { position } if self.mouse_captured => {
				if self.mouse_locker.is_locked() {
					self.poll_locked_mouse();
					return EventResponse::Handled;
				}
				if self.has_last_pointer {
					let dx = position.x - self.last_pointer.x;
					let dy = position.y - self.last_pointer.y;
					self.cmd_tx.send(CityCommand::LookDelta(dx, dy));
				}
				self.last_pointer = *position;
				self.has_last_pointer = true;
				let bounds = self.last_bounds.get();
				let edge_turn = if bounds.width() > 64.0 {
					if position.x <= bounds.x() + 24.0 {
						-1.0
					} else if position.x >= bounds.x() + bounds.width() - 24.0 {
						1.0
					} else {
						0.0
					}
				} else {
					0.0
				};
				if let Ok(mut keys) = self.input_keys.lock() {
					keys.edge_turn = edge_turn;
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
