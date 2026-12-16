// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::{BodyFlags, BodyHandle, LockAxis, PhysicsError};
use baryon_math::{Mat3, Quat, SymMat3, Vec3, try_inverse_mat3};

/// Rigid body simulation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BodyType {
	/// Immovable body with infinite mass (`inverse_mass == 0`).
	Static,
	/// User-driven body unaffected by forces or impulses.
	Kinematic,
	/// Fully simulated rigid body.
	#[default]
	Dynamic,
}

/// 32-bit layer/mask collision filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CollisionFilter {
	/// Bitmask identifying which collision layers this body belongs to.
	pub layer: u32,
	/// Bitmask specifying which layers this body may collide with.
	pub mask: u32,
}

impl Default for CollisionFilter {
	#[inline]
	fn default() -> Self {
		Self {
			layer: 0x0001,
			mask: 0xFFFF_FFFF,
		}
	}
}

impl CollisionFilter {
	/// Returns `true` if both filters allow mutual collision.
	#[inline]
	#[must_use]
	pub const fn collides_with(self, other: Self) -> bool {
		(self.layer & other.mask) != 0 && (other.layer & self.mask) != 0
	}
}

/// Hot velocity slice (24B) accessed during velocity/position integration and solver sync.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MotionHot {
	/// World-space linear velocity (m/s).
	pub linear_velocity: Vec3,
	/// World-space angular velocity (rad/s).
	pub angular_velocity: Vec3,
}

/// Cold damping, gravity scale, and accumulated forces (36B) accessed only during velocity integration.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MotionCold {
	/// Linear velocity damping factor (`1 / (1 + damping * dt)`).
	pub linear_damping: f32,
	/// Angular velocity damping factor (`1 / (1 + damping * dt)`).
	pub angular_damping: f32,
	/// Per-body scalar multiplier applied to the world acceleration field.
	pub gravity_scale: f32,
	/// Accumulated external force cleared after velocity integration (N).
	pub external_force: Vec3,
	/// Accumulated external torque cleared after velocity integration (N·m).
	pub external_torque: Vec3,
}

impl Default for MotionCold {
	#[inline]
	fn default() -> Self {
		Self {
			linear_damping: 0.05,
			angular_damping: 0.05,
			gravity_scale: 1.0,
			external_force: Vec3::ZERO,
			external_torque: Vec3::ZERO,
		}
	}
}

/// Linear and angular velocities, damping, gravity scale, and accumulated forces.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Motion {
	/// World-space linear velocity (m/s).
	pub linear_velocity: Vec3,
	/// World-space angular velocity (rad/s).
	pub angular_velocity: Vec3,
	/// Linear velocity damping factor (`1 / (1 + damping * dt)`).
	pub linear_damping: f32,
	/// Angular velocity damping factor (`1 / (1 + damping * dt)`).
	pub angular_damping: f32,
	/// Per-body scalar multiplier applied to the world acceleration field.
	pub gravity_scale: f32,
	/// Accumulated external force cleared after velocity integration (N).
	pub external_force: Vec3,
	/// Accumulated external torque cleared after velocity integration (N·m).
	pub external_torque: Vec3,
}

impl Motion {
	/// Splits this [`Motion`] into hot (24B) and cold (36B) slices.
	#[inline]
	#[must_use]
	pub const fn to_hot_cold(self) -> (MotionHot, MotionCold) {
		(
			MotionHot {
				linear_velocity: self.linear_velocity,
				angular_velocity: self.angular_velocity,
			},
			MotionCold {
				linear_damping: self.linear_damping,
				angular_damping: self.angular_damping,
				gravity_scale: self.gravity_scale,
				external_force: self.external_force,
				external_torque: self.external_torque,
			},
		)
	}

	/// Reconstructs a full [`Motion`] from hot and cold slices.
	#[inline]
	#[must_use]
	pub const fn from_hot_cold(hot: MotionHot, cold: MotionCold) -> Self {
		Self {
			linear_velocity: hot.linear_velocity,
			angular_velocity: hot.angular_velocity,
			linear_damping: cold.linear_damping,
			angular_damping: cold.angular_damping,
			gravity_scale: cold.gravity_scale,
			external_force: cold.external_force,
			external_torque: cold.external_torque,
		}
	}
}

impl Default for Motion {
	#[inline]
	fn default() -> Self {
		Self {
			linear_velocity: Vec3::ZERO,
			angular_velocity: Vec3::ZERO,
			linear_damping: 0.05,
			angular_damping: 0.05,
			gravity_scale: 1.0,
			external_force: Vec3::ZERO,
			external_torque: Vec3::ZERO,
		}
	}
}

/// Hot mass properties (28B): inverse mass and symmetric world-space inverse inertia tensor.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MassPropsHot {
	/// Inverse mass (`0.0` for static/kinematic bodies).
	pub inverse_mass: f32,
	/// Compact symmetric world-space inverse inertia tensor projected onto unlocked angular axes.
	pub inverse_inertia_tensor: SymMat3,
}

impl Default for MassPropsHot {
	#[inline]
	fn default() -> Self {
		Self {
			inverse_mass: 1.0,
			inverse_inertia_tensor: SymMat3::IDENTITY,
		}
	}
}

/// Cold mass properties (76B): scalar mass and local-space inertia tensors.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MassPropsCold {
	/// Body mass in kilograms.
	pub mass: f32,
	/// Local-space 3x3 inertia tensor.
	pub local_inertia_tensor: Mat3,
	/// Inverse local-space 3x3 inertia tensor.
	pub inverse_local_inertia_tensor: Mat3,
}

impl Default for MassPropsCold {
	#[inline]
	fn default() -> Self {
		Self {
			mass: 1.0,
			local_inertia_tensor: Mat3::IDENTITY,
			inverse_local_inertia_tensor: Mat3::IDENTITY,
		}
	}
}

impl MassPropsCold {
	/// Computes the compact world-space inverse inertia tensor given body orientation, type, and axis locks.
	#[must_use]
	pub fn compute_world_inertia(&self, orientation: Quat, body_type: BodyType, locked_axes: LockAxis) -> SymMat3 {
		if body_type != BodyType::Dynamic || locked_axes.contains(LockAxis::ANGULAR_ALL) {
			return SymMat3::ZERO;
		}
		let rot = Mat3::from_quat(orientation.normalize());
		if !locked_axes.intersects(LockAxis::ANGULAR_ALL) {
			let il = &self.inverse_local_inertia_tensor;
			if il.x_axis.y == 0.0
				&& il.x_axis.z == 0.0
				&& il.y_axis.x == 0.0
				&& il.y_axis.z == 0.0
				&& il.z_axis.x == 0.0
				&& il.z_axis.y == 0.0
			{
				return SymMat3::rotate_diagonal(&rot, Vec3::new(il.x_axis.x, il.y_axis.y, il.z_axis.z));
			}
			return SymMat3::from_mat3(&(rot * self.inverse_local_inertia_tensor * rot.transpose()));
		}

		// Constrained-subspace inversion: invert the unlocked 1x1 or 2x2 subspace of I_world
		// directly so free effective inertias are exact and fully scale-invariant.
		let w_i = rot * self.local_inertia_tensor * rot.transpose();
		let m = [
			[w_i.x_axis.x, w_i.y_axis.x, w_i.z_axis.x],
			[w_i.x_axis.y, w_i.y_axis.y, w_i.z_axis.y],
			[w_i.x_axis.z, w_i.y_axis.z, w_i.z_axis.z],
		];
		let free = [
			!locked_axes.contains(LockAxis::ANGULAR_X),
			!locked_axes.contains(LockAxis::ANGULAR_Y),
			!locked_axes.contains(LockAxis::ANGULAR_Z),
		];
		let mut free_idx = [0usize; 3];
		let mut free_len = 0usize;
		for (i, &is_free) in free.iter().enumerate() {
			if is_free {
				free_idx[free_len] = i;
				free_len += 1;
			}
		}

		let mut inv = [[0.0_f32; 3]; 3];
		match free_len {
			1 => {
				let i = free_idx[0];
				let diag = m[i][i];
				if diag.is_finite() && diag > 1e-30 {
					inv[i][i] = diag.recip();
				}
			}
			2 => {
				let (i, j) = (free_idx[0], free_idx[1]);
				let a = m[i][i];
				let b = 0.5 * (m[i][j] + m[j][i]);
				let d = m[j][j];
				let det = a * d - b * b;
				if a.is_finite() && d.is_finite() && det.is_finite() && a > 0.0 && d > 0.0 && det > 1e-12 * a * d {
					let inv_det = det.recip();
					inv[i][i] = d * inv_det;
					inv[j][j] = a * inv_det;
					inv[i][j] = -b * inv_det;
					inv[j][i] = -b * inv_det;
				}
			}
			_ => {}
		}
		SymMat3 {
			xx: inv[0][0],
			yy: inv[1][1],
			zz: inv[2][2],
			xy: inv[0][1],
			xz: inv[0][2],
			yz: inv[1][2],
		}
	}
}

/// Mass and local/world inertia tensors.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MassProps {
	/// Body mass in kilograms.
	pub mass: f32,
	/// Inverse mass (`0.0` for static/kinematic bodies).
	pub inverse_mass: f32,
	/// Local-space 3x3 inertia tensor.
	pub local_inertia_tensor: Mat3,
	/// Inverse local-space 3x3 inertia tensor.
	pub inverse_local_inertia_tensor: Mat3,
	/// World-space inverse 3x3 inertia tensor projected onto unlocked angular axes.
	pub inverse_inertia_tensor: Mat3,
}

impl Default for MassProps {
	#[inline]
	fn default() -> Self {
		Self {
			mass: 1.0,
			inverse_mass: 1.0,
			local_inertia_tensor: Mat3::IDENTITY,
			inverse_local_inertia_tensor: Mat3::IDENTITY,
			inverse_inertia_tensor: Mat3::IDENTITY,
		}
	}
}

impl MassProps {
	/// Splits this [`MassProps`] into hot (28B) and cold (76B) slices.
	#[inline]
	#[must_use]
	pub const fn to_hot_cold(self) -> (MassPropsHot, MassPropsCold) {
		(
			MassPropsHot {
				inverse_mass: self.inverse_mass,
				inverse_inertia_tensor: SymMat3::from_mat3(&self.inverse_inertia_tensor),
			},
			MassPropsCold {
				mass: self.mass,
				local_inertia_tensor: self.local_inertia_tensor,
				inverse_local_inertia_tensor: self.inverse_local_inertia_tensor,
			},
		)
	}

	/// Reconstructs a full [`MassProps`] from hot and cold slices.
	#[inline]
	#[must_use]
	pub const fn from_hot_cold(hot: MassPropsHot, cold: MassPropsCold) -> Self {
		Self {
			mass: cold.mass,
			inverse_mass: hot.inverse_mass,
			local_inertia_tensor: cold.local_inertia_tensor,
			inverse_local_inertia_tensor: cold.inverse_local_inertia_tensor,
			inverse_inertia_tensor: hot.inverse_inertia_tensor.to_mat3(),
		}
	}

	/// Sets the local-space inertia tensor and precomputes its scale-invariant inverse.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::SingularInertiaTensor`] if `inertia` is singular or non-finite.
	pub fn set_local_inertia(&mut self, inertia: Mat3) -> Result<(), PhysicsError> {
		let inv_local = try_inverse_mat3(inertia).ok_or(PhysicsError::SingularInertiaTensor)?;
		self.local_inertia_tensor = inertia;
		self.inverse_local_inertia_tensor = inv_local;
		Ok(())
	}

	/// Updates the world-space inverse inertia tensor given body orientation, type, and axis locks.
	pub fn update_world_inertia(&mut self, orientation: Quat, body_type: BodyType, locked_axes: LockAxis) {
		let cold = MassPropsCold {
			mass: self.mass,
			local_inertia_tensor: self.local_inertia_tensor,
			inverse_local_inertia_tensor: self.inverse_local_inertia_tensor,
		};
		self.inverse_inertia_tensor = cold.compute_world_inertia(orientation, body_type, locked_axes).to_mat3();
	}
}

/// Surface friction, restitution, and rolling resistance properties.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Material {
	/// Coulomb friction coefficient (`>= 0`).
	pub friction: f32,
	/// Elastic restitution coefficient in `[0, 1]`.
	pub restitution: f32,
	/// Rolling resistance coefficient (`>= 0`).
	pub rolling_friction: f32,
}

impl Default for Material {
	#[inline]
	fn default() -> Self {
		Self {
			friction: 0.4,
			restitution: 0.0,
			rolling_friction: 0.0,
		}
	}
}

/// Runtime state and packed feature flags for a rigid body.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BodyState {
	/// Simulation mode (`Static`, `Kinematic`, or `Dynamic`).
	pub body_type: BodyType,
	/// Locked world linear/angular degrees of freedom.
	pub locked_axes: LockAxis,
	/// Packed boolean flags (`SLEEPING`, `USE_CCD`, `CCD_INTEGRATED`, etc.).
	pub flags: BodyFlags,
	/// Accumulated low-energy idle duration (seconds).
	pub sleep_timer: f32,
	/// Custom minimum motion threshold before CCD triggers (`0.0` = automatic).
	pub ccd_motion_threshold: f32,
}

impl Default for BodyState {
	#[inline]
	fn default() -> Self {
		Self {
			body_type: BodyType::Dynamic,
			locked_axes: LockAxis::NONE,
			flags: BodyFlags::default(),
			sleep_timer: 0.0,
			ccd_motion_threshold: 0.0,
		}
	}
}

impl BodyState {
	/// Returns `true` if the body is currently asleep.
	#[inline]
	#[must_use]
	pub const fn is_sleeping(self) -> bool {
		self.flags.contains(BodyFlags::SLEEPING)
	}

	/// Sets or clears the sleeping flag directly.
	#[inline]
	pub fn set_sleeping(&mut self, sleeping: bool) {
		self.flags.set(BodyFlags::SLEEPING, sleeping);
	}

	/// Wakes a dynamic body and resets its sleep timer.
	#[inline]
	pub fn wake(&mut self) {
		if matches!(self.body_type, BodyType::Dynamic) {
			self.flags.remove(BodyFlags::SLEEPING);
			self.sleep_timer = 0.0;
		}
	}

	/// Returns `true` if CCD is enabled for this body.
	#[inline]
	#[must_use]
	pub const fn uses_ccd(self) -> bool {
		self.flags.contains(BodyFlags::USE_CCD)
	}

	/// Enables or disables CCD for this body.
	#[inline]
	pub fn set_ccd(&mut self, enabled: bool) {
		self.flags.set(BodyFlags::USE_CCD, enabled);
	}

	/// Returns `true` if the CCD pass already integrated this body's pose in the current substep.
	#[inline]
	#[must_use]
	pub const fn is_ccd_integrated(self) -> bool {
		self.flags.contains(BodyFlags::CCD_INTEGRATED)
	}

	/// Marks or clears whether CCD already integrated this body's pose.
	#[inline]
	pub fn set_ccd_integrated(&mut self, integrated: bool) {
		self.flags.set(BodyFlags::CCD_INTEGRATED, integrated);
	}

	/// Returns `true` if per-body speculative contacts are enabled.
	#[inline]
	#[must_use]
	pub const fn uses_speculative_contacts(self) -> bool {
		self.flags.contains(BodyFlags::USE_SPECULATIVE_CONTACTS)
	}

	/// Enables or disables per-body speculative contacts.
	#[inline]
	pub fn set_speculative_contacts(&mut self, enabled: bool) {
		self.flags.set(BodyFlags::USE_SPECULATIVE_CONTACTS, enabled);
	}

	/// Returns `true` if per-body gyroscopic torque is enabled.
	#[inline]
	#[must_use]
	pub const fn uses_gyroscopic_torque(self) -> bool {
		self.flags.contains(BodyFlags::USE_GYROSCOPIC_TORQUE)
	}

	/// Enables or disables per-body gyroscopic torque.
	#[inline]
	pub fn set_gyroscopic_torque(&mut self, enabled: bool) {
		self.flags.set(BodyFlags::USE_GYROSCOPIC_TORQUE, enabled);
	}
}

/// Optional parent-child hierarchy linkage.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Linkage {
	/// Parent body handle, if attached.
	pub parent: Option<BodyHandle>,
	/// Child position relative to parent frame.
	pub local_position: Vec3,
	/// Child orientation relative to parent frame.
	pub local_orientation: Quat,
}

impl Default for Linkage {
	#[inline]
	fn default() -> Self {
		Self {
			parent: None,
			local_position: Vec3::ZERO,
			local_orientation: Quat::IDENTITY,
		}
	}
}
