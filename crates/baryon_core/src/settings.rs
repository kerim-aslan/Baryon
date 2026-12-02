// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::{PhysicsConstants, SimFlags};

/// Single-source simulation configuration parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SimulationSettings {
	/// Fixed physics substep duration in seconds.
	pub fixed_time_step: f32,
	/// Maximum fixed steps executed in a single `step(dt)` call.
	pub max_sub_steps: usize,
	/// Velocity constraint solver iteration count.
	pub velocity_iterations: usize,
	/// Post-integration NGS position solver iteration count.
	pub position_iterations: usize,
	/// Velocity expansion time horizon used when fattening broadphase AABBs.
	pub broad_phase_velocity_expansion: f32,
	/// Linear speed threshold below which bodies may sleep (m/s).
	pub sleep_linear_threshold: f32,
	/// Angular speed threshold below which bodies may sleep (rad/s).
	pub sleep_angular_threshold: f32,
	/// Idle duration required before an island enters sleep (seconds).
	pub time_to_sleep: f32,
	/// Substeps per fixed step when `SimFlags::SUBSTEPPING` is enabled.
	pub substep_count: u32,
	/// Maximum speculative contact prediction distance (meters).
	pub max_speculative_distance: f32,
	/// Worker thread budget (`1` = single-threaded deterministic execution).
	pub thread_count: usize,
	/// Packed simulation feature toggles.
	pub flags: SimFlags,
}

impl Default for SimulationSettings {
	#[inline]
	fn default() -> Self {
		Self {
			fixed_time_step: PhysicsConstants::FIXED_TIME_STEP,
			max_sub_steps: PhysicsConstants::MAX_SUB_STEPS,
			velocity_iterations: PhysicsConstants::VELOCITY_ITERATIONS,
			position_iterations: PhysicsConstants::POSITION_ITERATIONS,
			broad_phase_velocity_expansion: PhysicsConstants::AABB_VELOCITY_INFLATION_TIME,
			sleep_linear_threshold: PhysicsConstants::SLEEP_LINEAR_THRESHOLD,
			sleep_angular_threshold: PhysicsConstants::SLEEP_ANGULAR_THRESHOLD,
			time_to_sleep: PhysicsConstants::TIME_TO_SLEEP,
			substep_count: 1,
			max_speculative_distance: PhysicsConstants::MAX_SPECULATIVE_DISTANCE,
			thread_count: 1,
			flags: SimFlags::default(),
		}
	}
}

impl SimulationSettings {
	/// Returns `true` if island sleeping is enabled.
	#[inline]
	#[must_use]
	pub const fn sleeping_enabled(self) -> bool {
		self.flags.contains(SimFlags::SLEEPING)
	}

	/// Enables or disables island sleeping.
	#[inline]
	pub fn set_sleeping(&mut self, enabled: bool) {
		self.flags.set(SimFlags::SLEEPING, enabled);
	}

	/// Returns `true` if intra-step substepping is enabled.
	#[inline]
	#[must_use]
	pub const fn substepping_enabled(self) -> bool {
		self.flags.contains(SimFlags::SUBSTEPPING)
	}

	/// Enables or disables intra-step substepping.
	#[inline]
	pub fn set_substepping(&mut self, enabled: bool) {
		self.flags.set(SimFlags::SUBSTEPPING, enabled);
	}

	/// Returns `true` if speculative contacts are enabled globally.
	#[inline]
	#[must_use]
	pub const fn speculative_contacts_enabled(self) -> bool {
		self.flags.contains(SimFlags::SPECULATIVE_CONTACTS)
	}

	/// Enables or disables speculative contacts globally.
	#[inline]
	pub fn set_speculative_contacts(&mut self, enabled: bool) {
		self.flags.set(SimFlags::SPECULATIVE_CONTACTS, enabled);
	}

	/// Returns `true` if gyroscopic torque integration is enabled globally.
	#[inline]
	#[must_use]
	pub const fn gyroscopic_torque_enabled(self) -> bool {
		self.flags.contains(SimFlags::GYROSCOPIC_TORQUE)
	}

	/// Enables or disables gyroscopic torque integration globally.
	#[inline]
	pub fn set_gyroscopic_torque(&mut self, enabled: bool) {
		self.flags.set(SimFlags::GYROSCOPIC_TORQUE, enabled);
	}

	/// Clamps invalid step parameters into safe operational bounds.
	#[inline]
	#[must_use]
	pub const fn sanitized(mut self) -> Self {
		if !self.fixed_time_step.is_finite() || self.fixed_time_step < 1e-5 {
			self.fixed_time_step = 1e-5;
		} else if self.fixed_time_step > 1.0 {
			self.fixed_time_step = 1.0;
		}
		if self.max_sub_steps == 0 {
			self.max_sub_steps = 1;
		} else if self.max_sub_steps > 64 {
			self.max_sub_steps = 64;
		}
		if self.substep_count == 0 {
			self.substep_count = 1;
		} else if self.substep_count > 32 {
			self.substep_count = 32;
		}
		if self.thread_count == 0 {
			self.thread_count = 1;
		}
		if !self.broad_phase_velocity_expansion.is_finite() || self.broad_phase_velocity_expansion < 0.0 {
			self.broad_phase_velocity_expansion = 0.0;
		} else if self.broad_phase_velocity_expansion > 10.0 {
			self.broad_phase_velocity_expansion = 10.0;
		}
		if !self.sleep_linear_threshold.is_finite() || self.sleep_linear_threshold < 0.0 {
			self.sleep_linear_threshold = 0.0;
		}
		if !self.sleep_angular_threshold.is_finite() || self.sleep_angular_threshold < 0.0 {
			self.sleep_angular_threshold = 0.0;
		}
		if !self.time_to_sleep.is_finite() || self.time_to_sleep < 0.0 {
			self.time_to_sleep = 0.0;
		}
		if !self.max_speculative_distance.is_finite() || self.max_speculative_distance < 0.0 {
			self.max_speculative_distance = 0.0;
		}
		self
	}
}
