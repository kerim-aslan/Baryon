// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use bitflags::bitflags;

bitflags! {
	/// Per-axis linear and angular motion lock flags.
	#[repr(transparent)]
	#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
	#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
	pub struct LockAxis: u8 {
		/// Empty bitmask (no axes locked).
		const NONE        = 0;
		/// Locks translation along world X.
		const LINEAR_X    = 1 << 0;
		/// Locks translation along world Y.
		const LINEAR_Y    = 1 << 1;
		/// Locks translation along world Z.
		const LINEAR_Z    = 1 << 2;
		/// Locks rotation around world X.
		const ANGULAR_X   = 1 << 3;
		/// Locks rotation around world Y.
		const ANGULAR_Y   = 1 << 4;
		/// Locks rotation around world Z.
		const ANGULAR_Z   = 1 << 5;
		/// Locks translation along all three axes.
		const LINEAR_ALL  = Self::LINEAR_X.bits() | Self::LINEAR_Y.bits() | Self::LINEAR_Z.bits();
		/// Locks rotation around all three axes.
		const ANGULAR_ALL = Self::ANGULAR_X.bits() | Self::ANGULAR_Y.bits() | Self::ANGULAR_Z.bits();
		/// Locks all linear and angular degrees of freedom.
		const ALL         = Self::LINEAR_ALL.bits() | Self::ANGULAR_ALL.bits();
		/// Constrains motion to the XY plane (`LINEAR_Z | ANGULAR_X | ANGULAR_Y`).
		const LOCK_2D     = Self::LINEAR_Z.bits() | Self::ANGULAR_X.bits() | Self::ANGULAR_Y.bits();
	}
}

impl Default for LockAxis {
	#[inline]
	fn default() -> Self {
		Self::NONE
	}
}

bitflags! {
	/// Packed boolean runtime flags for a rigid body.
	#[repr(transparent)]
	#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
	#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
	pub struct BodyFlags: u8 {
		/// Empty bitmask (no flags set).
		const NONE                     = 0;
		/// Body is currently asleep and skipped by active integration/solving.
		const SLEEPING                 = 1 << 0;
		/// Continuous collision detection is enabled for this body.
		const USE_CCD                  = 1 << 1;
		/// Position was already advanced by the CCD pass during the current substep.
		const CCD_INTEGRATED           = 1 << 2;
		/// Speculative contact generation is enabled for this body.
		const USE_SPECULATIVE_CONTACTS = 1 << 3;
		/// Gyroscopic torque RK4 step is enabled for this body.
		const USE_GYROSCOPIC_TORQUE    = 1 << 4;
	}
}

impl Default for BodyFlags {
	#[inline]
	fn default() -> Self {
		Self::USE_CCD
	}
}

bitflags! {
	/// Packed simulation feature toggles for [`crate::SimulationSettings`].
	#[repr(transparent)]
	#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
	#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
	pub struct SimFlags: u8 {
		/// Empty bitmask (all toggles disabled).
		const NONE                 = 0;
		/// Enables island sleeping.
		const SLEEPING             = 1 << 0;
		/// Enables intra-step substepping.
		const SUBSTEPPING          = 1 << 1;
		/// Enables speculative contacts globally.
		const SPECULATIVE_CONTACTS = 1 << 2;
		/// Enables gyroscopic torque globally.
		const GYROSCOPIC_TORQUE    = 1 << 3;
	}
}

impl Default for SimFlags {
	#[inline]
	fn default() -> Self {
		Self::SLEEPING
	}
}
