// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use baryon_collision::ContactManifold;
use baryon_core::{BodyHandle, JointHandle};
use baryon_math::Vec3;

/// Collision and sensor trigger lifecycle events emitted during a simulation step.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CollisionEvent {
	/// Two non-trigger bodies began contacting during the step.
	CollisionEnter {
		/// First body in the pair.
		body_a: BodyHandle,
		/// Second body in the pair.
		body_b: BodyHandle,
		/// Initial contact manifold recorded at entry.
		manifold: Box<ContactManifold>,
	},
	/// Two non-trigger bodies separated after being in contact.
	CollisionExit {
		/// First body in the pair.
		body_a: BodyHandle,
		/// Second body in the pair.
		body_b: BodyHandle,
	},
	/// A body entered a trigger/sensor collider overlap.
	TriggerEnter {
		/// First body in the pair.
		body_a: BodyHandle,
		/// Second body in the pair.
		body_b: BodyHandle,
	},
	/// A body exited a trigger/sensor collider overlap.
	TriggerExit {
		/// First body in the pair.
		body_a: BodyHandle,
		/// Second body in the pair.
		body_b: BodyHandle,
	},
}

/// Event emitted when a joint exceeds its break impulse, force, or torque threshold.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct JointBreakEvent {
	/// Joint handle that broke.
	pub joint: JointHandle,
	/// First connected body.
	pub body_a: BodyHandle,
	/// Second connected body.
	pub body_b: BodyHandle,
	/// Measured linear reaction impulse magnitude at the moment of breakage.
	pub break_impulse: f32,
}

/// Post-solver normal contact impulse summary emitted for active contact manifolds.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContactImpulseEvent {
	/// First body in the contacting pair.
	pub body_a: BodyHandle,
	/// Second body in the contacting pair.
	pub body_b: BodyHandle,
	/// Sum of solved normal impulses across all active contact points in the manifold (N·s).
	pub total_normal_impulse: f32,
	/// Maximum solved normal impulse among the individual contact points in the manifold (N·s).
	pub max_point_impulse: f32,
	/// World-space position of the contact point with the largest normal impulse.
	pub impact_point: Vec3,
	/// Unit contact normal pointing from `body_b` toward `body_a` (`B -> A`).
	pub normal: Vec3,
}
