// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::joint::{Joint, JointKind};
use crate::storage::BodyStorage;
use baryon_core::{BodyHandle, JointHandle, PhysicsError};
use core::f32::consts::TAU;

/// Scoped mutable handle to a single joint inside [`crate::PhysicsWorld`].
pub struct JointMut<'a> {
	pub(super) handle: JointHandle,
	pub(super) joint: &'a mut Joint,
	pub(super) storage: &'a mut BodyStorage,
}

impl<'a> JointMut<'a> {
	/// Returns the joint's generational handle.
	#[inline]
	#[must_use]
	pub const fn handle(&self) -> JointHandle {
		self.handle
	}

	/// Borrows the underlying [`Joint`] state immutably.
	#[inline]
	#[must_use]
	pub const fn joint(&self) -> &Joint {
		self.joint
	}

	fn wake_endpoints(&mut self, body_a: BodyHandle, body_b: BodyHandle) {
		if let Some(da) = self.storage.dense_index(body_a) {
			self.storage.states[da].wake();
		}
		if let Some(db) = self.storage.dense_index(body_b) {
			self.storage.states[db].wake();
		}
	}

	/// Enables or disables the joint constraint.
	pub fn set_enabled(&mut self, enabled: bool) {
		self.joint.common.is_enabled = enabled;
		let (a, b) = (self.joint.common.body_a, self.joint.common.body_b);
		self.wake_endpoints(a, b);
	}

	/// Sets whether the two connected bodies may collide with each other.
	pub fn set_collide_connected(&mut self, collide_connected: bool) {
		self.joint.common.collide_connected = collide_connected;
		let (a, b) = (self.joint.common.body_a, self.joint.common.body_b);
		self.wake_endpoints(a, b);
	}

	/// Sets maximum reaction force (N) and torque (N·m) before breakage.
	pub fn set_break_force(&mut self, max_force: f32, max_torque: f32) {
		if max_force.is_finite() {
			self.joint.common.break_force = max_force.max(0.0);
		}
		if max_torque.is_finite() {
			self.joint.common.break_torque = max_torque.max(0.0);
		}
	}

	/// Sets maximum reaction linear impulse (N·s) before breakage.
	pub fn set_break_impulse(&mut self, max_impulse: f32) {
		if max_impulse.is_finite() {
			self.joint.common.break_impulse = max_impulse.max(0.0);
		}
	}

	/// Updates the maximum allowed length (m) on a [`JointKind::Rope`] joint.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if the joint is not a rope or `max_length` is non-finite.
	pub fn set_rope_max_length(&mut self, max_length: f32) -> Result<(), PhysicsError> {
		if !max_length.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite rope max_length"));
		}
		let (body_a, body_b) = if let JointKind::Rope {
			max_length: cur_len, ..
		} = &mut self.joint.kind
		{
			*cur_len = max_length.max(0.0);
			(self.joint.common.body_a, self.joint.common.body_b)
		} else {
			return Err(PhysicsError::InvalidValue("joint is not a rope"));
		};
		self.wake_endpoints(body_a, body_b);
		Ok(())
	}

	/// Configures stiffness and damping on a spring joint using harmonic frequency and damping ratio.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if the joint is not [`JointKind::Spring`]
	/// or any parameter is non-finite.
	pub fn set_spring_frequency_and_damping(
		&mut self,
		frequency_hz: f32,
		damping_ratio: f32,
		effective_mass: f32,
	) -> Result<(), PhysicsError> {
		if !frequency_hz.is_finite()
			|| !damping_ratio.is_finite()
			|| !effective_mass.is_finite()
			|| frequency_hz < 0.0
			|| damping_ratio < 0.0
			|| effective_mass <= 0.0
		{
			return Err(PhysicsError::InvalidValue("invalid spring parameter"));
		}
		let (body_a, body_b) = if let JointKind::Spring { stiffness, damping, .. } = &mut self.joint.kind {
			let omega = TAU * frequency_hz;
			*stiffness = effective_mass * omega * omega;
			*damping = 2.0 * effective_mass * damping_ratio * omega;
			(self.joint.common.body_a, self.joint.common.body_b)
		} else {
			return Err(PhysicsError::InvalidValue("joint is not a spring"));
		};
		self.wake_endpoints(body_a, body_b);
		Ok(())
	}

	/// Configures the angular motor on a [`JointKind::Revolute`] joint.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if the joint is not revolute or inputs are non-finite.
	pub fn set_revolute_motor(
		&mut self,
		enabled: bool,
		target_speed: f32,
		max_torque: f32,
	) -> Result<(), PhysicsError> {
		if !target_speed.is_finite() || !max_torque.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite revolute motor parameter"));
		}
		let (body_a, body_b) = if let JointKind::Revolute {
			enable_motor,
			motor_speed,
			max_motor_torque,
			..
		} = &mut self.joint.kind
		{
			*enable_motor = enabled;
			*motor_speed = target_speed;
			*max_motor_torque = max_torque.max(0.0);
			(self.joint.common.body_a, self.joint.common.body_b)
		} else {
			return Err(PhysicsError::InvalidValue("joint is not revolute"));
		};
		self.wake_endpoints(body_a, body_b);
		Ok(())
	}

	/// Configures angular limits (radians) on a [`JointKind::Revolute`] joint.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if the joint is not revolute or angles are non-finite.
	pub fn set_revolute_limits(
		&mut self,
		enabled: bool,
		lower_angle: f32,
		upper_angle: f32,
	) -> Result<(), PhysicsError> {
		if !lower_angle.is_finite() || !upper_angle.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite revolute limit"));
		}
		let (body_a, body_b) = if let JointKind::Revolute {
			enable_limit,
			lower_angle_limit,
			upper_angle_limit,
			..
		} = &mut self.joint.kind
		{
			*enable_limit = enabled;
			*lower_angle_limit = lower_angle.min(upper_angle);
			*upper_angle_limit = lower_angle.max(upper_angle);
			(self.joint.common.body_a, self.joint.common.body_b)
		} else {
			return Err(PhysicsError::InvalidValue("joint is not revolute"));
		};
		self.wake_endpoints(body_a, body_b);
		Ok(())
	}

	/// Configures the linear motor on a [`JointKind::Prismatic`] joint.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if the joint is not prismatic or inputs are non-finite.
	pub fn set_prismatic_motor(
		&mut self,
		enabled: bool,
		target_speed: f32,
		max_force: f32,
	) -> Result<(), PhysicsError> {
		if !target_speed.is_finite() || !max_force.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite prismatic motor parameter"));
		}
		let (body_a, body_b) = if let JointKind::Prismatic {
			enable_motor,
			motor_speed,
			max_motor_force,
			..
		} = &mut self.joint.kind
		{
			*enable_motor = enabled;
			*motor_speed = target_speed;
			*max_motor_force = max_force.max(0.0);
			(self.joint.common.body_a, self.joint.common.body_b)
		} else {
			return Err(PhysicsError::InvalidValue("joint is not prismatic"));
		};
		self.wake_endpoints(body_a, body_b);
		Ok(())
	}

	/// Configures linear travel limits (meters) on a [`JointKind::Prismatic`] joint.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if the joint is not prismatic or bounds are non-finite.
	pub fn set_prismatic_limits(&mut self, enabled: bool, lower: f32, upper: f32) -> Result<(), PhysicsError> {
		if !lower.is_finite() || !upper.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite prismatic limit"));
		}
		let (body_a, body_b) = if let JointKind::Prismatic {
			enable_limits,
			lower_limit,
			upper_limit,
			..
		} = &mut self.joint.kind
		{
			*enable_limits = enabled;
			*lower_limit = lower.min(upper);
			*upper_limit = lower.max(upper);
			(self.joint.common.body_a, self.joint.common.body_b)
		} else {
			return Err(PhysicsError::InvalidValue("joint is not prismatic"));
		};
		self.wake_endpoints(body_a, body_b);
		Ok(())
	}
}
