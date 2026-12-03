// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use nimbus::core::{
	Animated, BoxConstraints, DrawCtx, Easing, EventCtx, EventResponse, InputEvent, LayoutCtx, PropertyCtx,
	PropertyError, PropertyValue, Widget,
};
use nimbus::math::Vec2;
use nimbus::render2d::Canvas2D;
use std::time::Duration;

const EXPAND_MS: u64 = 180;
const COLLAPSE_MS: u64 = 200;

/// Zen-style auto-hiding top bar container that collapses to a thin top-edge hover strip
/// and smoothly slides down over the workspace when hovered.
pub struct ZenAutoHideBar {
	pub pinned: bool,
	hovered: bool,
	trigger_height: f32,
	anim: Animated<f32>,
}

impl Default for ZenAutoHideBar {
	fn default() -> Self {
		Self {
			pinned: false,
			hovered: false,
			trigger_height: 18.0,
			anim: Animated::new(0.0),
		}
	}
}

impl ZenAutoHideBar {
	pub fn is_animating(&self) -> bool {
		!self.pinned && self.anim.is_animating()
	}

	pub fn set_hovered(&mut self, hovered: bool) {
		if self.hovered == hovered {
			return;
		}
		self.hovered = hovered;
		if !self.pinned {
			let dur = if hovered { EXPAND_MS } else { COLLAPSE_MS };
			let target = if hovered { 1.0 } else { 0.0 };
			self.anim
				.set_target(target, Duration::from_millis(dur), Easing::EaseOut);
		}
	}

	pub fn set_pinned(&mut self, pinned: bool) {
		self.pinned = pinned;
		let target = if pinned || self.hovered { 1.0 } else { 0.0 };
		self.anim
			.set_target(target, Duration::from_millis(EXPAND_MS), Easing::EaseOut);
	}

	fn current_factor(&self) -> f32 {
		if self.pinned {
			1.0
		} else {
			self.anim.value().clamp(0.0, 1.0)
		}
	}
}

impl Widget for ZenAutoHideBar {
	fn layout(&mut self, ctx: &mut LayoutCtx, constraints: BoxConstraints) -> Vec2<f32> {
		let max_w = if constraints.max_width.is_finite() {
			constraints.max_width
		} else {
			1280.0
		};

		let mut full_h = 34.0_f32;
		let children = ctx.children();
		for child in children {
			let child_constraints = BoxConstraints::new(0.0, max_w, 0.0, f32::INFINITY);
			let size = ctx.layout_child(child, child_constraints);
			full_h = full_h.max(size.y);
		}

		let t = self.current_factor();
		let visible_h = (full_h * t).max(self.trigger_height);
		let offset_y = full_h * (t - 1.0);
		for child in ctx.children() {
			ctx.set_child_position(child, Vec2::new(0.0, offset_y));
		}

		constraints.constrain(Vec2::new(max_w, visible_h))
	}

	fn should_draw_children(&self) -> bool {
		self.current_factor() > 0.01
	}

	fn draw(&self, _ctx: &DrawCtx, _canvas: &mut Canvas2D) {}

	fn handle_event(&mut self, ctx: &mut EventCtx, event: &InputEvent) -> EventResponse {
		if let InputEvent::PointerMoved { .. } = event
			&& !self.hovered
		{
			self.set_hovered(true);
			if !self.pinned {
				ctx.request_layout();
				ctx.request_redraw();
			}
		}
		EventResponse::Ignored
	}

	fn set_property(&mut self, key: &str, value: &PropertyValue, _ctx: &PropertyCtx) -> Result<(), PropertyError> {
		match key {
			"pinned" => self.set_pinned(value.expect_bool()?),
			"trigger_height" => self.trigger_height = value.expect_f32()?.max(4.0),
			_ => return Err(PropertyError::NotFound),
		}
		Ok(())
	}
}

/// Wrapper widget that lays out its children with unbounded width so widgets like `qstd::menubar`
/// shrink-wrap to their natural content width instead of stretching across the whole titlebar.
#[derive(Default)]
pub struct FitWidth;

impl Widget for FitWidth {
	fn layout(&mut self, ctx: &mut LayoutCtx, constraints: BoxConstraints) -> Vec2<f32> {
		let mut max_w = 0.0_f32;
		let mut max_h = 0.0_f32;
		for child in ctx.children() {
			let child_constraints = BoxConstraints::new(0.0, f32::INFINITY, 0.0, constraints.max_height);
			let size = ctx.layout_child(child, child_constraints);
			ctx.set_child_position(child, Vec2::ZERO);
			max_w = max_w.max(size.x);
			max_h = max_h.max(size.y);
		}
		constraints.constrain(Vec2::new(max_w, max_h))
	}

	fn draw(&self, _ctx: &DrawCtx, _canvas: &mut Canvas2D) {}
}
