// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use core::fmt;

/// Errors returned by Baryon physics operations instead of panicking or returning invalid handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysicsError {
	/// The supplied [`crate::BodyHandle`] does not refer to a live body.
	BodyNotFound,
	/// The supplied [`crate::JointHandle`] does not refer to a live joint.
	JointNotFound,
	/// A caller-supplied scalar or vector failed finiteness or domain validation.
	InvalidValue(&'static str),
	/// An inertia tensor is singular or contains non-finite values.
	SingularInertiaTensor,
	/// Shape geometry is degenerate or invalid.
	DegenerateGeometry,
	/// Configured capacity limit was exceeded.
	CapacityExceeded,
	/// A cycle was detected in a parent-child body hierarchy.
	CycleDetected,
}

impl fmt::Display for PhysicsError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::BodyNotFound => f.write_str("body handle does not refer to a live body"),
			Self::JointNotFound => f.write_str("joint handle does not refer to a live joint"),
			Self::InvalidValue(reason) => write!(f, "invalid physics value: {reason}"),
			Self::SingularInertiaTensor => f.write_str("inertia tensor is singular or non-finite"),
			Self::DegenerateGeometry => f.write_str("shape geometry is degenerate or invalid"),
			Self::CapacityExceeded => f.write_str("entity capacity limit exceeded"),
			Self::CycleDetected => f.write_str("cycle detected in body hierarchy"),
		}
	}
}

impl core::error::Error for PhysicsError {}
