// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::render_worker::RenderSignal;
use crate::renderer::{DebugRenderOptions, OrbitCamera};
use nimbus::core::{
	BoxConstraints, ButtonState, Cursor, DrawCtx, EventCtx, EventResponse, InputEvent, LayoutCtx, MouseButton,
	PropertyCtx, PropertyError, PropertyValue, Widget,
};
use nimbus::math::{Color, Rect, Vec2};
use nimbus::render2d::{Canvas2D, RectShape};
use nimbus::rhi::{
	CommandManager, Device, ExternalMemoryHandle, Format, ImportedTexture,
};
use nimbus::theme::MonetRole;
use std::cell::Cell;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy)]
pub struct ViewportShared {
	pub camera: OrbitCamera,
	pub width: u32,
	pub height: u32,
	pub opts: DebugRenderOptions,
	pub is_dark: bool,
	pub follow_vehicle: bool,
}

impl Default for ViewportShared {
	fn default() -> Self {
		Self {
			camera: OrbitCamera::default(),
			width: 840,
			height: 640,
			opts: DebugRenderOptions::default(),
			is_dark: true,
			follow_vehicle: true,
		}
	}
}

pub struct MochiViewportTexture {
	imported: Option<Box<dyn ImportedTexture>>,
	pub texture_id: Option<u32>,
	pub width: u32,
	pub height: u32,
}

impl Default for MochiViewportTexture {
	fn default() -> Self {
		Self {
			imported: None,
			texture_id: None,
			width: 0,
			height: 0,
		}
	}
}

impl MochiViewportTexture {
	pub fn import_target(
		&mut self,
		device: &dyn Device,
		cmd_mgr: &dyn CommandManager,
		handle: ExternalMemoryHandle,
		allocation_size: u64,
		width: u32,
		height: u32,
	) -> Result<u32, String> {
		device.wait_idle();
		let existing_tex_id = self.imported.as_ref().map(|t| t.texture_id());
		self.imported = None;

		let imported = device
			.import_external_texture(
				handle,
				allocation_size,
				width,
				height,
				Format::V4Norm8U,
				existing_tex_id,
			)
			.map_err(|e| format!("Failed to import Mochi external texture: {e}"))?;

		imported
			.transition_to_shader_read(cmd_mgr)
			.map_err(|e| format!("Failed to transition Mochi texture to shader read: {e}"))?;

		let tex_id = imported.texture_id();
		self.imported = Some(imported);
		self.texture_id = Some(tex_id);
		self.width = width;
		self.height = height;
		Ok(tex_id)
	}
}

/// Custom Nimbus widget hosting the 3D Mochi-rendered GPU viewport with LMB/RMB/MMB/Scroll camera control.
pub struct ObserverViewportWidget {
	viewport_shared: Arc<Mutex<ViewportShared>>,
	render_signal: Arc<RenderSignal>,
	pub mochi_tex: MochiViewportTexture,
	pub texture_id: Option<u32>,
	corner_radius: f32,
	border_width: f32,
	shadow_blur: f32,
	drag_button: Option<MouseButton>,
	last_pointer: Vec2<f32>,
	last_bounds: Cell<Rect<f32>>,
}

impl ObserverViewportWidget {
	#[must_use]
	pub fn new(viewport_shared: Arc<Mutex<ViewportShared>>, render_signal: Arc<RenderSignal>) -> Self {
		Self {
			viewport_shared,
			render_signal,
			mochi_tex: MochiViewportTexture::default(),
			texture_id: None,
			corner_radius: 16.0,
			border_width: 1.5,
			shadow_blur: 8.0,
			drag_button: None,
			last_pointer: Vec2::ZERO,
			last_bounds: Cell::new(Rect::ZERO),
		}
	}
}

impl Widget for ObserverViewportWidget {
	fn layout(&mut self, _ctx: &mut LayoutCtx, constraints: BoxConstraints) -> Vec2<f32> {
		let w = if constraints.max_width.is_finite() {
			constraints.max_width
		} else {
			640.0
		};
		let h = if constraints.max_height.is_finite() {
			constraints.max_height
		} else {
			480.0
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
			if self.shadow_blur > 0.0 {
				shape = shape.shadow(monet[MonetRole::Shadow], Vec2::new(0.0, 4.0), self.shadow_blur);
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
			InputEvent::PointerButton {
				button,
				state,
				position,
			} => match state {
				ButtonState::Pressed => {
					if matches!(button, MouseButton::Left | MouseButton::Right | MouseButton::Middle) {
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
				if let Some(btn) = self.drag_button {
					let dx = position.x - self.last_pointer.x;
					let dy = position.y - self.last_pointer.y;
					self.last_pointer = *position;
					if let Ok(mut vp) = self.viewport_shared.lock() {
						match btn {
							MouseButton::Left => vp.camera.orbit(dx, dy),
							MouseButton::Right | MouseButton::Middle => vp.camera.pan(dx, dy),
							_ => {}
						}
					}
					self.render_signal.notify();
					ctx.request_redraw();
					return EventResponse::Handled;
				}
			}
			InputEvent::PointerScroll { delta } if delta.y.abs() > 0.0 => {
				if let Ok(mut vp) = self.viewport_shared.lock() {
					vp.camera.zoom(delta.y * 12.0);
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
			"shadow_blur" => self.shadow_blur = value.expect_f32()?,
			_ => return Err(PropertyError::NotFound),
		}
		Ok(())
	}
}
