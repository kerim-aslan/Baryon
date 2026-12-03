// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::game::{CameraMode, CommandSender, DriveKeys, GameCommand};
use crate::renderer::{OrbitCamera, RenderSignal};
use nimbus::core::{
	BoxConstraints, ButtonState, Cursor, DrawCtx, EventCtx, EventResponse, InputEvent, LayoutCtx, MouseButton,
	PropertyCtx, PropertyError, PropertyValue, Widget,
};
use nimbus::math::{Color, Rect, Vec2};
use nimbus::render2d::{Canvas2D, RectShape};
use nimbus::rhi::{
	AllocationCreate, AllocationLocation, Allocator, CommandManager, Device, Format, Image2, Image2Builder,
	ImageTiling, ImageUsage, MsaaSamples, Sampler2, Sampler2Builder, SamplerAddressMode, SamplerFilter, TransferTime,
	UploadImage2Builder, Uploader, View2, View2Builder,
};
use nimbus::theme::MonetRole;
use nimbus_rhi_vk::VkDevice;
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

pub struct GpuViewportTexture {
	sampler: Box<dyn Sampler2>,
	view: Box<dyn View2>,
	image: Box<dyn Image2>,
	uploader: Arc<dyn Uploader>,
	allocator: Arc<dyn Allocator>,
	pub texture_id: u32,
	pub width: u32,
	pub height: u32,
}

impl GpuViewportTexture {
	#[must_use]
	pub fn new(device: &dyn Device, width: u32, height: u32) -> Self {
		let vk_dev = device
			.as_any()
			.downcast_ref::<VkDevice>()
			.expect("baryon_drive requires VkDevice backend");
		let allocator: Arc<dyn Allocator> = Arc::new(vk_dev.create_allocator());
		let cmd_mgr: Arc<dyn CommandManager> = Arc::new(
			vk_dev
				.create_command_manager()
				.expect("Failed to create RHI command manager"),
		);
		let uploader: Arc<dyn Uploader> = Arc::new(vk_dev.create_uploader(Arc::clone(&allocator), cmd_mgr));

		let (image, view, sampler) = Self::create_resources(allocator.as_ref(), width, height);
		let texture_id = device.write_texture_descriptor(view.as_ref(), sampler.as_ref());
		Self {
			sampler,
			view,
			image,
			uploader,
			allocator,
			texture_id,
			width: width.max(1),
			height: height.max(1),
		}
	}

	fn create_resources(
		allocator: &dyn Allocator,
		width: u32,
		height: u32,
	) -> (Box<dyn Image2>, Box<dyn View2>, Box<dyn Sampler2>) {
		let w = width.max(1);
		let h = height.max(1);
		let image = Image2Builder::new(w, h, Format::RGBA8_UNORM)
			.usage(ImageUsage::Sampled | ImageUsage::TransferDst)
			.tiling(ImageTiling::Optimal)
			.create(AllocationCreate::empty())
			.location(AllocationLocation::PreferDevice)
			.samples(MsaaSamples::Off)
			.build(allocator);
		let view = View2Builder::new(image.as_ref(), Format::RGBA8_UNORM).build(allocator);
		let sampler = Sampler2Builder::new(
			[SamplerAddressMode::ClampToEdge; 3],
			SamplerFilter::Linear,
			SamplerFilter::Linear,
		)
		.build(allocator);
		(image, view, sampler)
	}

	pub fn ensure_size(&mut self, device: &dyn Device, width: u32, height: u32) -> bool {
		let w = width.max(1);
		let h = height.max(1);
		if self.width == w && self.height == h {
			return false;
		}
		device.wait_idle();
		let (image, view, sampler) = Self::create_resources(self.allocator.as_ref(), w, h);
		device.update_texture_descriptor(self.texture_id, view.as_ref(), sampler.as_ref());
		self.sampler = sampler;
		self.view = view;
		self.image = image;
		self.width = w;
		self.height = h;
		true
	}

	pub fn upload(&mut self, pixels: &[u8]) {
		UploadImage2Builder::new(self.image.as_mut(), pixels)
			.time(TransferTime::Now)
			.upload(self.uploader.as_ref());
	}
}

pub struct DriveViewportWidget {
	drive_keys: Arc<Mutex<DriveKeys>>,
	cmd_tx: CommandSender,
	viewport_shared: Arc<Mutex<DriveViewportShared>>,
	render_signal: Arc<RenderSignal>,
	on_cycle_camera: Arc<dyn Fn(CameraMode) + Send + Sync>,
	pub gpu_tex: Option<GpuViewportTexture>,
	pub texture_id: Option<u32>,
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
			gpu_tex: None,
			texture_id: None,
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
		let target_w = (size.x as u32).clamp(160, 960);
		let target_h = (size.y as u32).clamp(120, 600);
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
