// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use baryon_collision::ContactManifold;
use baryon_core::{BodyHandle, JointHandle};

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
