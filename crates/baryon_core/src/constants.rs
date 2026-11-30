// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

/// Single-source physics tuning constants and default thresholds for Baryon.
pub struct PhysicsConstants;

impl PhysicsConstants {
	// --- Solver constants ---

	/// Penetration slop tolerance (meters) below which positional correction is suppressed.
	pub const LINEAR_SLOP: f32 = 0.002;
	/// Positional NGS correction relaxation factor.
	pub const POSITION_CORRECTION_FACTOR: f32 = 0.30;
	/// Maximum linear position correction per solver iteration (meters).
	pub const MAX_LINEAR_CORRECTION: f32 = 0.2;
	/// Maximum angular position correction per solver iteration (radians).
	pub const MAX_ANGULAR_CORRECTION: f32 = 0.25;

	// --- Simulation stepping defaults ---

	/// Default fixed simulation step (60 Hz).
	pub const FIXED_TIME_STEP: f32 = 1.0 / 60.0;
	/// Default maximum sub-steps per `step()` call (spiral-of-death guard).
	pub const MAX_SUB_STEPS: usize = 8;
	/// Default sequential-impulse velocity iterations.
	pub const VELOCITY_ITERATIONS: usize = 12;
	/// Default post-integration NGS position iterations.
	pub const POSITION_ITERATIONS: usize = 4;

	// --- Sleep system thresholds ---

	/// Linear velocity threshold below which a dynamic body is eligible to sleep (m/s).
	pub const SLEEP_LINEAR_THRESHOLD: f32 = 0.05;
	/// Squared linear sleep threshold (`SLEEP_LINEAR_THRESHOLD^2`).
	pub const SLEEP_LINEAR_THRESHOLD_SQ: f32 = Self::SLEEP_LINEAR_THRESHOLD * Self::SLEEP_LINEAR_THRESHOLD;
	/// Angular velocity threshold below which a dynamic body is eligible to sleep (rad/s).
	pub const SLEEP_ANGULAR_THRESHOLD: f32 = 0.05;
	/// Squared angular sleep threshold (`SLEEP_ANGULAR_THRESHOLD^2`).
	pub const SLEEP_ANGULAR_THRESHOLD_SQ: f32 = Self::SLEEP_ANGULAR_THRESHOLD * Self::SLEEP_ANGULAR_THRESHOLD;
	/// Continuous low-energy duration required before an island sleeps (seconds).
	pub const TIME_TO_SLEEP: f32 = 0.5;
	/// Penetration depth threshold that forces a sleeping body awake (meters).
	pub const WAKE_PENETRATION_THRESHOLD: f32 = 0.025;
	/// Squared dead-zone threshold below which residual noise velocities are clamped.
	pub const VELOCITY_DEAD_ZONE_SQ: f32 = 1e-6;
	/// Minimum closing speed required to apply elastic restitution (m/s).
	pub const RESTITUTION_VELOCITY_THRESHOLD: f32 = 1.0;

	// --- Collision & manifold constants ---

	/// Cosine alignment threshold for reusing persistent manifold normals.
	pub const MANIFOLD_NORMAL_ALIGNMENT_THRESHOLD: f32 = 0.95;
	/// Squared local-space distance threshold for matching warm-start contact points.
	pub const CONTACT_POINT_MATCH_RADIUS_SQ: f32 = 0.0025;
	/// Velocity expansion horizon for dynamic BVH broadphase bounds (seconds).
	pub const AABB_VELOCITY_INFLATION_TIME: f32 = 0.02;
	/// Default maximum speculative contact lookahead distance (meters).
	pub const MAX_SPECULATIVE_DISTANCE: f32 = 2.0;
	/// Global baseline rolling friction coefficient (per-material overrides apply on top).
	pub const ROLLING_FRICTION_COEFFICIENT: f32 = 0.0;
	/// Minimum relative angular speed required to apply rolling friction (rad/s).
	pub const ROLLING_FRICTION_ANGULAR_VELOCITY_THRESHOLD: f32 = 1e-4;
	/// Default half-extent query margin for static mesh / heightfield queries (meters).
	pub const DEFAULT_MESH_QUERY_EXTENT: f32 = 3.0;
	/// Finite large sentinel scalar preventing `f32::INFINITY` / `NaN` propagation.
	pub const INFINITY: f32 = 1e10;
}
