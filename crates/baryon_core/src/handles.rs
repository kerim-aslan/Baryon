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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BodyPairKey(pub BodyHandle, pub BodyHandle);

impl PartialOrd for BodyPairKey {
	#[inline]
	fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
		Some(self.cmp(other))
	}
}

impl Ord for BodyPairKey {
	#[inline]
	fn cmp(&self, other: &Self) -> core::cmp::Ordering {
		use slotmap::Key;
		let a = self.0.data().as_ffi();
		let b = self.1.data().as_ffi();
		let oa = other.0.data().as_ffi();
		let ob = other.1.data().as_ffi();
		let idx_self = (a << 32) | (b & 0xFFFF_FFFF);
		let idx_other = (oa << 32) | (ob & 0xFFFF_FFFF);
		idx_self.cmp(&idx_other).then_with(|| {
			let ver_self = (a & 0xFFFF_FFFF_0000_0000) | (b >> 32);
			let ver_other = (oa & 0xFFFF_FFFF_0000_0000) | (ob >> 32);
			ver_self.cmp(&ver_other)
		})
	}
}

impl BodyPairKey {
	/// Constructs a canonical unordered key ordering `a` and `b` deterministically.
	#[inline]
	#[must_use]
	pub fn new(a: BodyHandle, b: BodyHandle) -> Self {
		if a <= b { Self(a, b) } else { Self(b, a) }
	}
}
