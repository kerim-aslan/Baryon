// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::game::{CameraMode, CommandSender, InputKeys, SwingCommand};
use crate::mouse_lock::MouseLocker;
use crate::renderer::{RenderSignal, SwingRenderFrame};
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
pub struct SwingViewportShared {
	pub camera_mode: CameraMode,
	pub width: u32,
	pub height: u32,
}

impl Default for SwingViewportShared {
	fn default() -> Self {
		Self {
			camera_mode: CameraMode::DynamicChase,
			width: 960,
			height: 600,
		}
	}
}

pub struct SwingViewportWidget {
	input_keys: Arc<Mutex<InputKeys>>,
	cmd_tx: CommandSender,
	viewport_shared: Arc<Mutex<SwingViewportShared>>,
	render_signal: Arc<RenderSignal>,
	on_cycle_camera: Arc<dyn Fn(CameraMode) + Send + Sync>,
	pub mochi_tex: MochiViewportTexture,
	pub texture_id: Option<u32>,
	pub hud_frame: Option<Arc<SwingRenderFrame>>,
	corner_radius: f32,
	border_width: f32,
	mouse_locker: MouseLocker,
	mouse_captured: bool,
	has_last_pointer: bool,
	last_pointer: Vec2<f32>,
	last_bounds: Cell<Rect<f32>>,
}

impl SwingViewportWidget {
	#[must_use]
	pub fn new(
		input_keys: Arc<Mutex<InputKeys>>,
		cmd_tx: CommandSender,
		viewport_shared: Arc<Mutex<SwingViewportShared>>,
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
			self.cmd_tx.send(SwingCommand::LookDelta(dx, dy));
		}
		if !self.mouse_locker.is_locked() {
			self.mouse_captured = false;
			self.has_last_pointer = false;
			if let Ok(mut keys) = self.input_keys.lock() {
				keys.edge_turn = 0.0;
				keys.web_reel_hold = false;
				keys.web_swing_hold = false;
			}
		}
	}
}

impl Widget for SwingViewportWidget {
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
			// Dynamic Web-Shooter Crosshair (Cyan when anchor in range, Red when taut swinging)
			let cx = ctx.bounds.width().mul_add(0.5, ctx.bounds.x());
			let cy = ctx.bounds.height().mul_add(0.5, ctx.bounds.y());
			let ch_col = if frame.hud.holding_prop || frame.hud.target_is_prop {
				Color::new(1.0, 0.78, 0.20, 0.98)
			} else if frame.hud.web_taut {
				Color::new(1.0, 0.28, 0.32, 0.95)
			} else if frame.hud.has_target {
				Color::new(0.28, 0.94, 1.0, 0.95)
			} else {
				Color::new(0.92, 0.94, 0.98, 0.65)
			};
			let gap = if frame.hud.web_attached { 4.0 } else { 3.0 };
			canvas.draw(RectShape::new(Rect::new(cx - gap - 6.0, cy - 1.0, 6.0, 2.0), ch_col));
			canvas.draw(RectShape::new(Rect::new(cx + gap, cy - 1.0, 6.0, 2.0), ch_col));
			canvas.draw(RectShape::new(Rect::new(cx - 1.0, cy - gap - 6.0, 2.0, 6.0), ch_col));
			canvas.draw(RectShape::new(Rect::new(cx - 1.0, cy + gap, 2.0, 6.0), ch_col));

			// Local Radar Minimap centered on hero (±420m window so the 2.6km megacity stays crisp)
			if ctx.bounds.width() >= 240.0 && ctx.bounds.height() >= 180.0 {
				let size = 128.0_f32;
				let margin = 12.0_f32;
				let x0 = ctx.bounds.x() + ctx.bounds.width() - size - margin;
				let y0 = ctx.bounds.y() + margin;
				canvas.draw(
					RectShape::new(Rect::new(x0, y0, size, size), Color::new(0.055, 0.07, 0.11, 0.80))
						.radius(8.0)
						.border(Color::new(0.35, 0.44, 0.58, 0.65), 1.0),
				);

				let hero_pos = frame.hero.position;
				let radar_radius = 420.0_f32;
				let span = radar_radius * 2.0;
				let inner = size - 12.0;
				let map_pt = |p: baryon::math::Vec3| -> (f32, f32) {
					let nx = ((p.x - hero_pos.x + radar_radius) / span).clamp(0.04, 0.96);
					let nz = ((p.z - hero_pos.z + radar_radius) / span).clamp(0.04, 0.96);
					(nx.mul_add(inner, x0 + 6.0), nz.mul_add(inner, y0 + 6.0))
				};

				// Draw nearby skyscraper footprints only
				let bldg_col = Color::new(0.28, 0.36, 0.48, 0.68);
				for &(c, he) in frame.buildings_minimap.iter() {
					if (c.x - hero_pos.x).abs() > radar_radius || (c.z - hero_pos.z).abs() > radar_radius {
						continue;
					}
					let (bx, bz) = map_pt(c);
					let rw = ((he.x * 2.0 / span) * inner).max(2.0);
					let rh = ((he.z * 2.0 / span) * inner).max(2.0);
					canvas.draw(RectShape::new(Rect::new(bx - rw * 0.5, bz - rh * 0.5, rw, rh), bldg_col));
				}

				// Draw remaining Sky Rings (clamped to radar edge if far away so you know which way to swing!)
				let ring_col = Color::new(1.0, 0.84, 0.20, 0.95);
				for r in &frame.rings {
					if !r.collected {
						let (rx, rz) = map_pt(r.center);
						canvas.draw(RectShape::new(Rect::new(rx - 3.0, rz - 3.0, 6.0, 6.0), ring_col).radius(3.0));
					}
				}

				// Draw Player dot at radar center
				let (px, pz) = map_pt(hero_pos);
				canvas.draw(
					RectShape::new(Rect::new(px - 3.5, pz - 3.5, 7.0, 7.0), Color::new(0.96, 0.24, 0.28, 1.0))
						.radius(3.5),
				);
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
					} else if key_name == "Space" || key_name == " " {
						keys.jump = *pressed;
					} else if key_name == "Shift" || key_name == "ShiftLeft" || key_name == "ShiftRight" {
						keys.reel_or_sprint = *pressed;
					} else if key_name.eq_ignore_ascii_case("c") || key_name == "Control" || key_name == "ControlLeft" {
						keys.dive = *pressed;
					} else if key_name.eq_ignore_ascii_case("f") {
						keys.web_reel_hold = *pressed;
					} else {
						handled = false;
					}
				}

				if *pressed {
					if key_name.eq_ignore_ascii_case("e") {
						self.cmd_tx.send(SwingCommand::WebZip);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("q") {
						self.cmd_tx.send(SwingCommand::ShockwaveSlam);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("x") {
						self.cmd_tx.send(SwingCommand::SliceBlade);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("g") {
						self.cmd_tx.send(SwingCommand::WebVortex);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("z") {
						self.cmd_tx.send(SwingCommand::WebTether);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("t") {
						self.cmd_tx.send(SwingCommand::ToggleSlowMo);
						handled = true;
					} else if key_name.eq_ignore_ascii_case("v") {
						let mut next_mode = CameraMode::DynamicChase;
						if let Ok(mut vp) = self.viewport_shared.lock() {
							vp.camera_mode = vp.camera_mode.next();
							next_mode = vp.camera_mode;
							(self.on_cycle_camera)(next_mode);
						}
						self.cmd_tx.send(SwingCommand::SetCameraMode(next_mode));
						self.render_signal.notify();
						handled = true;
					} else if key_name.eq_ignore_ascii_case("r") {
						self.cmd_tx.send(SwingCommand::Respawn);
						handled = true;
					} else if key_name == "Escape" {
						if self.mouse_captured {
							self.mouse_captured = false;
							self.has_last_pointer = false;
							self.mouse_locker.unlock();
							if let Ok(mut keys) = self.input_keys.lock() {
								keys.edge_turn = 0.0;
								keys.web_reel_hold = false;
								keys.web_swing_hold = false;
							}
						} else {
							self.cmd_tx.send(SwingCommand::TogglePause);
						}
						handled = true;
					} else if key_name.eq_ignore_ascii_case("p") {
						self.cmd_tx.send(SwingCommand::TogglePause);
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
							keys.web_reel_hold = true;
						}
						return EventResponse::Handled;
					}
					if self.mouse_captured && *button == MouseButton::Right {
						if let Ok(mut keys) = self.input_keys.lock() {
							keys.web_swing_hold = true;
						}
						return EventResponse::Handled;
					}
				}
				ButtonState::Released => {
					if *button == MouseButton::Left {
						if let Ok(mut keys) = self.input_keys.lock() {
							keys.web_reel_hold = false;
						}
						return EventResponse::Handled;
					}
					if *button == MouseButton::Right {
						if let Ok(mut keys) = self.input_keys.lock() {
							keys.web_swing_hold = false;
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
					self.cmd_tx.send(SwingCommand::LookDelta(dx, dy));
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
