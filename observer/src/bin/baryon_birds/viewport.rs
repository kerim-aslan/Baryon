// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use crate::game::{BirdsCommand, CommandSender};
use crate::renderer::{OrbitCamera, RenderSignal};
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
pub struct BirdsViewportShared {
	pub orbit_camera: OrbitCamera,
	pub bird_pov: bool,
	pub width: u32,
	pub height: u32,
}

impl Default for BirdsViewportShared {
	fn default() -> Self {
		Self {
			orbit_camera: OrbitCamera::default(),
			bird_pov: true,
			width: 960,
			height: 600,
		}
	}
}

pub struct BirdsViewportWidget {
	cmd_tx: CommandSender,
	viewport_shared: Arc<Mutex<BirdsViewportShared>>,
	render_signal: Arc<RenderSignal>,
	on_toggle_cam: Arc<dyn Fn(bool) + Send + Sync>,
	pub mochi_tex: MochiViewportTexture,
	pub texture_id: Option<u32>,
	corner_radius: f32,
	border_width: f32,
	drag_button: Option<MouseButton>,
	last_pointer: Vec2<f32>,
	last_bounds: Cell<Rect<f32>>,
	steer_keys: [bool; 4], // W, S, A, D
}

impl BirdsViewportWidget {
	#[must_use]
	pub fn new(
		cmd_tx: CommandSender,
		viewport_shared: Arc<Mutex<BirdsViewportShared>>,
		render_signal: Arc<RenderSignal>,
		on_toggle_cam: Arc<dyn Fn(bool) + Send + Sync>,
	) -> Self {
		Self {
			cmd_tx,
			viewport_shared,
			render_signal,
			on_toggle_cam,
			mochi_tex: MochiViewportTexture::default(),
			texture_id: None,
			corner_radius: 14.0,
			border_width: 1.5,
			drag_button: None,
			last_pointer: Vec2::ZERO,
			last_bounds: Cell::new(Rect::ZERO),
			steer_keys: [false; 4],
		}
	}
}

impl Widget for BirdsViewportWidget {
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
		Vec2::new(w.max(64.0), h.max(64.0))
	}

	fn draw(&self, ctx: &DrawCtx, canvas: &mut Canvas2D) {
		self.last_bounds.set(ctx.bounds);
		if let Ok(mut vp) = self.viewport_shared.lock() {
			let bw = ctx.bounds.width().max(64.0) as u32;
			let bh = ctx.bounds.height().max(64.0) as u32;
			if vp.width != bw || vp.height != bh {
				vp.width = bw;
				vp.height = bh;
				self.render_signal.notify();
			}
		}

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
	}

	fn cursor(&self) -> Cursor {
		if self.drag_button.is_some() {
			Cursor::Grabbing
		} else {
			Cursor::Grab
		}
	}

	fn handle_event(&mut self, ctx: &mut EventCtx, event: &InputEvent) -> EventResponse {
		match event {
			InputEvent::Key { key_name, pressed, .. } => {
				let mut steer_changed = false;
				if key_name.eq_ignore_ascii_case("w") || key_name == "ArrowUp" {
					self.steer_keys[0] = *pressed;
					steer_changed = true;
				} else if key_name.eq_ignore_ascii_case("s") || key_name == "ArrowDown" {
					self.steer_keys[1] = *pressed;
					steer_changed = true;
				} else if key_name.eq_ignore_ascii_case("a") || key_name == "ArrowLeft" {
					self.steer_keys[2] = *pressed;
					steer_changed = true;
				} else if key_name.eq_ignore_ascii_case("d") || key_name == "ArrowRight" {
					self.steer_keys[3] = *pressed;
					steer_changed = true;
				}
				if steer_changed {
					let sy = f32::from(u8::from(self.steer_keys[0])) - f32::from(u8::from(self.steer_keys[1]));
					let sz = f32::from(u8::from(self.steer_keys[3])) - f32::from(u8::from(self.steer_keys[2]));
					self.cmd_tx.send(BirdsCommand::SetSteer(sy, sz));
					return EventResponse::Handled;
				}
				if *pressed {
					if key_name == "Space" || key_name == " " {
						self.cmd_tx.send(BirdsCommand::TriggerAbility);
						return EventResponse::Handled;
					}
					if key_name.eq_ignore_ascii_case("r") {
						self.cmd_tx.send(BirdsCommand::ResetLevel);
						return EventResponse::Handled;
					}
					if key_name.eq_ignore_ascii_case("n") {
						self.cmd_tx.send(BirdsCommand::NextBird);
						return EventResponse::Handled;
					}
					if key_name.eq_ignore_ascii_case("c")
						&& let Ok(mut vp) = self.viewport_shared.lock()
					{
						vp.bird_pov = !vp.bird_pov;
						(self.on_toggle_cam)(vp.bird_pov);
						self.render_signal.notify();
						return EventResponse::Handled;
					}
				}
			}
			InputEvent::PointerButton {
				button,
				state,
				position,
			} => match state {
				ButtonState::Pressed => {
					if !self.last_bounds.get().contains_point(*position) {
						return EventResponse::Ignored;
					}
					self.drag_button = Some(*button);
					self.last_pointer = *position;
					if *button == MouseButton::Left {
						self.cmd_tx.send(BirdsCommand::BeginAim);
					}
					ctx.request_redraw();
					return EventResponse::Handled;
				}
				ButtonState::Released => {
					if self.drag_button == Some(*button) {
						self.drag_button = None;
						if *button == MouseButton::Left {
							self.cmd_tx.send(BirdsCommand::ReleaseLaunch);
						}
						ctx.request_redraw();
						return EventResponse::Handled;
					}
				}
			},
			InputEvent::PointerMoved { position } => {
				if let Some(btn) = self.drag_button {
					let dx = position.x - self.last_pointer.x;
					let dy = position.y - self.last_pointer.y;
					self.last_pointer = *position;
					if btn == MouseButton::Left {
						let bird_pov = self.viewport_shared.lock().map_or(true, |vp| vp.bird_pov);
						self.cmd_tx.send(BirdsCommand::DragAim(dx, dy, bird_pov));
					} else if btn == MouseButton::Right
						&& let Ok(mut vp) = self.viewport_shared.lock()
					{
						vp.bird_pov = false;
						(self.on_toggle_cam)(false);
						vp.orbit_camera.yaw = dx.mul_add(-0.006, vp.orbit_camera.yaw);
						vp.orbit_camera.pitch = dy.mul_add(0.005, vp.orbit_camera.pitch).clamp(0.05, 1.1);
						self.render_signal.notify();
					}
					return EventResponse::Handled;
				}
			}
			InputEvent::PointerScroll { delta } if delta.y.abs() > 0.0 => {
				if self.last_bounds.get().contains_point(self.last_pointer)
					&& let Ok(mut vp) = self.viewport_shared.lock()
				{
					vp.orbit_camera.distance = delta.y.mul_add(-1.4, vp.orbit_camera.distance).clamp(10.0, 48.0);
					self.render_signal.notify();
					return EventResponse::Handled;
				}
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
