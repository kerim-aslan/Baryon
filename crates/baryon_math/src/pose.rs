// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::{Mat3, Quat, Vec3, try_normalize_quat};

/// Rigid-body 3D transform (translation + unit quaternion orientation).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pose {
	/// World-space position.
	pub position: Vec3,
	/// Unit orientation quaternion.
	pub orientation: Quat,
}

impl Default for Pose {
	#[inline]
	fn default() -> Self {
		Self::IDENTITY
	}
}

impl Pose {
	/// Identity pose at the origin with identity rotation.
	pub const IDENTITY: Self = Self {
		position: Vec3::ZERO,
		orientation: Quat::IDENTITY,
	};

	/// Creates a `Pose`, normalizing `orientation` (falling back to `Quat::IDENTITY` if invalid).
	#[inline]
	#[must_use]
	pub fn new(position: Vec3, orientation: Quat) -> Self {
		Self {
			position,
			orientation: try_normalize_quat(orientation).unwrap_or(Quat::IDENTITY),
		}
	}

	/// Creates a pure translation `Pose` with identity orientation.
	#[inline]
	#[must_use]
	pub const fn from_position(position: Vec3) -> Self {
		Self {
			position,
			orientation: Quat::IDENTITY,
		}
	}

	/// Creates a pure rotation `Pose` at the origin.
	#[inline]
	#[must_use]
	pub fn from_rotation(orientation: Quat) -> Self {
		Self::new(Vec3::ZERO, orientation)
	}

	/// Transforms a local-space point into world space.
	#[inline]
	#[must_use]
	pub fn transform_point(&self, local_point: Vec3) -> Vec3 {
		self.position + (self.orientation * local_point)
	}

	/// Transforms a world-space point into local space.
	#[inline]
	#[must_use]
	pub fn inverse_transform_point(&self, world_point: Vec3) -> Vec3 {
		self.orientation.conjugate() * (world_point - self.position)
	}

	/// Rotates a local-space direction vector into world space.
	#[inline]
	#[must_use]
	pub fn transform_vector(&self, local_vec: Vec3) -> Vec3 {
		self.orientation * local_vec
	}

	/// Rotates a world-space direction vector into local space.
	#[inline]
	#[must_use]
	pub fn inverse_transform_vector(&self, world_vec: Vec3) -> Vec3 {
		self.orientation.conjugate() * world_vec
	}

	/// Composes `self * child` as rigid transforms.
	#[inline]
	#[must_use]
	pub fn compose(&self, child: &Self) -> Self {
		Self {
			position: self.transform_point(child.position),
			orientation: (self.orientation * child.orientation).normalize(),
		}
	}

	/// Returns the inverse rigid transform, or `None` if orientation cannot be normalized or position overflows.
	#[inline]
	#[must_use]
	pub fn try_inverse(&self) -> Option<Self> {
		let q_norm = try_normalize_quat(self.orientation)?;
		let inv_q = q_norm.conjugate();
		let inv_pos = inv_q * (-self.position);
		inv_pos.is_finite().then_some(Self {
			position: inv_pos,
			orientation: inv_q,
		})
	}

	/// Converts orientation to a 3x3 rotation matrix.
	#[inline]
	#[must_use]
	pub fn orientation_matrix(&self) -> Mat3 {
		Mat3::from_quat(try_normalize_quat(self.orientation).unwrap_or(Quat::IDENTITY))
	}

	/// Returns `true` if both position and orientation have finite components.
	#[inline]
	#[must_use]
	pub fn is_finite(&self) -> bool {
		self.position.is_finite() && self.orientation.is_finite()
	}
}
