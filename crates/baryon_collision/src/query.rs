// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use baryon_core::BodyHandle;
use baryon_math::Vec3;

/// Result of a raycast intersection query.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RaycastHit {
	/// World-space surface hit position.
	pub position: Vec3,
	/// Outward world-space surface normal at the hit point.
	pub normal: Vec3,
	/// Distance along the ray from `origin` to `position`.
	pub distance: f32,
	/// Handle of the hit body when queried against a physics world.
	pub body: Option<BodyHandle>,
}

/// Result of a continuous shape-cast (sweep) query.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SweepHit {
	/// World-space contact point at impact.
	pub point: Vec3,
	/// Outward world-space surface normal pointing from obstacle toward swept shape.
	pub normal: Vec3,
	/// Travel distance along the sweep direction before impact.
	pub distance: f32,
	/// Normalized time-of-impact fraction in `[0, 1]`.
	pub fraction: f32,
	/// Handle of the hit body when queried against a physics world.
	pub body: Option<BodyHandle>,
}
