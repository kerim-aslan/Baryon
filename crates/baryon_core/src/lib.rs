// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Core generational handles, bitflags, physics components, tuning constants,
//! simulation settings, and error types for the Baryon physics engine.

#![forbid(unsafe_code)]

/// Rigid-body component types (`BodyState`, `Motion`, `MassProps`, `Material`, etc.).
pub mod components;
/// Single-source physics constants and default tuning thresholds.
pub mod constants;
/// Error definitions for fallible physics operations.
pub mod error;
/// Packed bitflag types (`LockAxis`, `BodyFlags`, `SimFlags`)
pub mod flags;
/// Generational handles (`BodyHandle`, `JointHandle`) and canonical `BodyPairKey`.
pub mod handles;
/// Simulation configuration (`SimulationSettings`).
pub mod settings;

pub use components::{
	BodyState, BodyType, CollisionFilter, Linkage, MassProps, MassPropsCold, MassPropsHot, Material, Motion,
	MotionCold, MotionHot,
};
pub use constants::PhysicsConstants;
pub use error::PhysicsError;
pub use flags::{BodyFlags, LockAxis, SimFlags};
pub use handles::{BodyHandle, BodyPairKey, JointHandle};
pub use settings::SimulationSettings;
