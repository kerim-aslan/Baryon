// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use crate::game::{CommandSender, DragonCommand, DragonKeys};
use crate::renderer::RenderSignal;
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
pub struct DragonViewportShared {
	pub orbit_yaw: f32,
	pub height_offset: f32,
	pub distance: f32,
	pub width: u32,
	pub height: u32,
}

impl Default for DragonViewportShared {
	fn default() -> Self {
		Self {
			orbit_yaw: 0.0,
			height_offset: 4.8,
			distance: 14.5,
			width: 960,
			height: 600,
		}
	}
}

pub struct DragonViewportWidget {
	keys_shared: Arc<Mutex<DragonKeys>>,
	cmd_tx: CommandSender,
	viewport_shared: Arc<Mutex<DragonViewportShared>>,
	render_signal: Arc<RenderSignal>,
	pub mochi_tex: MochiViewportTexture,
	pub texture_id: Option<u32>,
	corner_radius: f32,
	border_width: f32,
	drag_button: Option<MouseButton>,
	last_pointer: Vec2<f32>,
	last_bounds: Cell<Rect<f32>>,
}

impl DragonViewportWidget {
	#[must_use]
	pub fn new(
		keys_shared: Arc<Mutex<DragonKeys>>,
		cmd_tx: CommandSender,
		viewport_shared: Arc<Mutex<DragonViewportShared>>,
		render_signal: Arc<RenderSignal>,
	) -> Self {
		Self {
			keys_shared,
			cmd_tx,
			viewport_shared,
			render_signal,
			mochi_tex: MochiViewportTexture::default(),
			texture_id: None,
			corner_radius: 14.0,
			border_width: 1.5,
			drag_button: None,
			last_pointer: Vec2::ZERO,
			last_bounds: Cell::new(Rect::ZERO),
		}
	}
}

impl Widget for DragonViewportWidget {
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
			Cursor::Crosshair
		}
	}

	fn handle_event(&mut self, ctx: &mut EventCtx, event: &InputEvent) -> EventResponse {
		match event {
			InputEvent::Key { key_name, pressed, .. } => {
				let mut handled = true;
				if let Ok(mut k) = self.keys_shared.lock() {
					if key_name.eq_ignore_ascii_case("w") || key_name == "ArrowUp" {
						k.forward = *pressed;
					} else if key_name.eq_ignore_ascii_case("s") || key_name == "ArrowDown" {
						k.backward = *pressed;
					} else if key_name.eq_ignore_ascii_case("a") || key_name == "ArrowLeft" {
						k.left = *pressed;
					} else if key_name.eq_ignore_ascii_case("d") || key_name == "ArrowRight" {
						k.right = *pressed;
					} else if key_name == "Space" || key_name == " " || key_name.eq_ignore_ascii_case("e") {
						k.flap = *pressed;
					} else if key_name.eq_ignore_ascii_case("c")
						|| key_name.eq_ignore_ascii_case("q")
						|| key_name == "Control"
						|| key_name == "ControlLeft"
					{
						k.dive = *pressed;
					} else if key_name.eq_ignore_ascii_case("f") {
						k.fire_breath = *pressed;
					} else {
						handled = false;
					}
				}
				if *pressed && key_name.eq_ignore_ascii_case("r") {
					self.cmd_tx.send(DragonCommand::ResetWorld);
					return EventResponse::Handled;
				}
				if handled {
					return EventResponse::Handled;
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
					if *button == MouseButton::Left
						&& let Ok(mut k) = self.keys_shared.lock()
					{
						k.fire_breath = true;
					}
					ctx.request_redraw();
					return EventResponse::Handled;
				}
				ButtonState::Released => {
					if *button == MouseButton::Left
						&& let Ok(mut k) = self.keys_shared.lock()
					{
						k.fire_breath = false;
					}
					if self.drag_button == Some(*button) {
						self.drag_button = None;
						ctx.request_redraw();
						return EventResponse::Handled;
					}
				}
			},
			InputEvent::PointerMoved { position } => {
				if self.drag_button == Some(MouseButton::Right) {
					let dx = position.x - self.last_pointer.x;
					let dy = position.y - self.last_pointer.y;
					self.last_pointer = *position;
					if let Ok(mut vp) = self.viewport_shared.lock() {
						vp.orbit_yaw = dx.mul_add(-0.006, vp.orbit_yaw);
						vp.height_offset = dy.mul_add(0.05, vp.height_offset).clamp(1.0, 14.0);
						self.render_signal.notify();
					}
					return EventResponse::Handled;
				}
			}
			InputEvent::PointerScroll { delta } if delta.y.abs() > 0.0 => {
				if self.last_bounds.get().contains_point(self.last_pointer)
					&& let Ok(mut vp) = self.viewport_shared.lock()
				{
					vp.distance = delta.y.mul_add(-1.2, vp.distance).clamp(7.0, 32.0);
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
