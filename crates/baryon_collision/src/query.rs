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

/// Single overlapping body contact resolved during a depenetration query.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DepenetrationHit {
	/// World-space contact point on the obstacle surface.
	pub point: Vec3,
	/// Unit separation normal pointing from obstacle toward the queried shape (`B -> A`).
	pub normal: Vec3,
	/// Penetration depth in meters (`>= 0`).
	pub depth: f32,
	/// Handle of the overlapping body when queried against a physics world.
	pub body: Option<BodyHandle>,
}

/// Aggregate minimum translation vector (MTD) result from [`crate::NarrowPhase`] / world depenetration.
#[derive(Debug, Clone, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DepenetrationResult {
	/// Total translation vector to add to the queried shape position to resolve overlaps.
	pub translation: Vec3,
	/// Overlapping body contacts encountered, sorted deterministically.
	pub hits: Vec<DepenetrationHit>,
	/// `true` if all detected overlaps were resolved within tolerance.
	pub resolved: bool,
}

/// Result of a point-to-surface closest-point spatial query.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClosestPointHit {
	/// World-space closest point on the shape surface (or the query point if inside).
	pub point: Vec3,
	/// Outward unit surface normal at `point` (or nearest exit face normal if inside).
	pub normal: Vec3,
	/// Unsigned Euclidean distance in meters (`0.0` when `is_inside` is `true`).
	pub distance: f32,
	/// `true` when the queried point lies inside or on the boundary of the shape.
	pub is_inside: bool,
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
