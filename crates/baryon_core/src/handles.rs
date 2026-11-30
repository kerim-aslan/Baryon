// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use slotmap::new_key_type;

new_key_type! {
	/// Generational handle identifying a physics body in `PhysicsWorld`.
	pub struct BodyHandle;

	/// Generational handle identifying a constraint/joint in `PhysicsWorld`.
	pub struct JointHandle;
}

/// Canonical, generation-aware unordered key for a pair of bodies.
///
/// Using `BodyHandle` directly (which embeds both slot index and generation in
/// `slotmap::KeyData`) ensures a recycled slot never inherits stale manifolds
/// or warm-starting impulses from a destroyed body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BodyPairKey(pub BodyHandle, pub BodyHandle);

impl BodyPairKey {
	/// Constructs a canonical unordered key ordering `a` and `b` deterministically.
	#[inline]
	#[must_use]
	pub fn new(a: BodyHandle, b: BodyHandle) -> Self {
		if a <= b { Self(a, b) } else { Self(b, a) }
	}
}
