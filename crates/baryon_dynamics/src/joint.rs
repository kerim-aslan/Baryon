// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use baryon_core::{BodyHandle, PhysicsConstants, PhysicsError};
use baryon_math::{Pose, Quat, Vec3, try_normalize_vec3};

/// Shared joint endpoints, local anchors, breakage thresholds, and reaction impulses.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct JointCommon {
	/// First connected body handle.
	pub body_a: BodyHandle,
	/// Second connected body handle.
	pub body_b: BodyHandle,
	/// Anchor point in body A's local frame.
	pub local_anchor_a: Vec3,
	/// Anchor point in body B's local frame.
	pub local_anchor_b: Vec3,
	/// Maximum impulse before the joint breaks (N·s).
	pub break_impulse: f32,
	/// Maximum reaction force before the joint breaks (N).
	pub break_force: f32,
	/// Maximum reaction torque before the joint breaks (N·m).
	pub break_torque: f32,
	/// Linear reaction impulse magnitude measured on the last step (N·s).
	pub applied_impulse_linear: f32,
	/// Angular reaction impulse magnitude measured on the last step (N·m·s).
	pub applied_impulse_angular: f32,
	/// `true` once the joint has exceeded a breakage threshold.
	pub is_broken: bool,
	/// Whether the joint actively constrains the connected bodies.
	pub is_enabled: bool,
	/// Whether the two connected bodies may still collide with each other.
	pub collide_connected: bool,
}

impl JointCommon {
	/// Creates shared joint metadata between `body_a` and `body_b`.
	#[must_use]
	pub const fn new(body_a: BodyHandle, body_b: BodyHandle, anchor_a: Vec3, anchor_b: Vec3) -> Self {
		Self {
			body_a,
			body_b,
			local_anchor_a: anchor_a,
			local_anchor_b: anchor_b,
			break_impulse: PhysicsConstants::INFINITY,
			break_force: PhysicsConstants::INFINITY,
			break_torque: PhysicsConstants::INFINITY,
			applied_impulse_linear: 0.0,
			applied_impulse_angular: 0.0,
			is_broken: false,
			is_enabled: true,
			collide_connected: true,
		}
	}

	/// Computes average reaction force (N) for timestep `dt`.
	#[inline]
	#[must_use]
	pub fn reaction_force(&self, dt: f32) -> f32 {
		if dt > 0.0 {
			self.applied_impulse_linear / dt
		} else {
			0.0
		}
	}

	/// Computes average reaction torque (N·m) for timestep `dt`.
	#[inline]
	#[must_use]
	pub fn reaction_torque(&self, dt: f32) -> f32 {
		if dt > 0.0 {
			self.applied_impulse_angular / dt
		} else {
			0.0
		}
	}
}

/// Specific joint constraint kind and warm-started solver state.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum JointKind {
	/// Scalar distance constraint between two local anchor points.
	Distance {
		/// Desired distance between anchor points (m).
		target_distance: f32,
		/// Constraint stiffness in `[0, 1]` (`>= 0.99` solved rigidly with NGS + PCG).
		stiffness: f32,
		/// Velocity damping factor.
		damping: f32,
		/// Accumulated scalar normal impulse.
		accumulated_impulse: f32,
	},
	/// 1-DOF hinge joint allowing rotation around a single shared axis.
	Revolute {
		/// Hinge axis in body A's local frame.
		hinge_axis_local_a: Vec3,
		/// Hinge axis in body B's local frame.
		hinge_axis_local_b: Vec3,
		/// Reference relative orientation `q_a^{-1} * q_b` at angle zero.
		initial_rel_orientation: Quat,
		/// Whether angular limits are enforced.
		enable_limit: bool,
		/// Minimum allowed hinge angle (rad).
		lower_angle_limit: f32,
		/// Maximum allowed hinge angle (rad).
		upper_angle_limit: f32,
		/// Whether the angular motor is active.
		enable_motor: bool,
		/// Target angular velocity along the hinge axis (rad/s).
		motor_speed: f32,
		/// Maximum motor torque magnitude (N·m).
		max_motor_torque: f32,
		/// Accumulated 3D point impulse.
		acc_impulse_point: Vec3,
		/// Accumulated 2-axis perpendicular bending impulse.
		acc_impulse_hinge: Vec3,
		/// Accumulated motor angular impulse.
		acc_motor_impulse: f32,
		/// Accumulated angular limit impulse.
		acc_limit_impulse: f32,
	},
	/// 0-DOF weld constraint locking both translation and relative orientation.
	Fixed {
		/// Target relative orientation `q_a^{-1} * q_b`.
		initial_rel_orientation: Quat,
		/// Accumulated 3D linear impulse.
		acc_impulse_linear: Vec3,
		/// Accumulated 3D angular impulse.
		acc_impulse_angular: Vec3,
	},
	/// 3-DOF spherical point-to-point joint.
	BallSocket {
		/// Accumulated 3D linear impulse.
		acc_impulse_linear: Vec3,
	},
	/// 1-DOF sliding piston joint allowing translation along a single axis.
	Prismatic {
		/// Sliding axis in body A's local frame.
		local_axis_a: Vec3,
		/// Target relative orientation `q_a^{-1} * q_b`.
		initial_rel_orientation: Quat,
		/// Whether linear travel limits are active.
		enable_limits: bool,
		/// Minimum allowed displacement along `local_axis_a` (m).
		lower_limit: f32,
		/// Maximum allowed displacement along `local_axis_a` (m).
		upper_limit: f32,
		/// Whether the linear motor is active.
		enable_motor: bool,
		/// Target relative speed along the slider axis (m/s).
		motor_speed: f32,
		/// Maximum motor force magnitude (N).
		max_motor_force: f32,
		/// Accumulated transverse linear impulse.
		acc_impulse_linear: Vec3,
		/// Accumulated 3D angular lock impulse.
		acc_impulse_angular: Vec3,
		/// Accumulated motor linear impulse.
		motor_impulse: f32,
		/// Accumulated linear limit impulse.
		limit_impulse: f32,
	},
	/// Soft Hookean spring-damper constraint between two anchor points.
	Spring {
		/// Rest separation distance (m).
		rest_length: f32,
		/// Spring constant `k` (N/m).
		stiffness: f32,
		/// Viscous damping `c` (N·s/m).
		damping: f32,
		/// Softness regularization parameter computed in pre-step.
		gamma: f32,
		/// Spring Baumgarte bias coefficient computed in pre-step.
		bias_factor: f32,
		/// Accumulated scalar axial impulse.
		accumulated_impulse: f32,
	},
	/// Unilateral tension-only rope/cable constraint (slack when `distance < max_length`).
	Rope {
		/// Maximum allowed separation distance between anchor points (m).
		max_length: f32,
		/// Optional elastic stiffness `k` (N/m); `0.0` = inextensible rigid rope.
		stiffness: f32,
		/// Viscous axial damping `c` (N·s/m) when taut.
		damping: f32,
		/// Softness regularization parameter computed in pre-step.
		gamma: f32,
		/// Baumgarte bias coefficient computed in pre-step.
		bias_factor: f32,
		/// Accumulated non-positive tension impulse along `normalize(p_b - p_a)` (`<= 0`).
		accumulated_impulse: f32,
	},
	/// Ragdoll ball-and-socket constraint with cone swing and twist limits.
	ConeTwist {
		/// Twist axis in body A's local frame.
		twist_axis_local_a: Vec3,
		/// Twist axis in body B's local frame.
		twist_axis_local_b: Vec3,
		/// Reference relative orientation `q_a^{-1} * q_b`.
		initial_rel_orientation: Quat,
		/// Whether cone swing limit is enabled.
		enable_swing_limit: bool,
		/// Maximum half-cone swing angle (rad).
		swing_limit_angle: f32,
		/// Whether axial twist limits are enabled.
		enable_twist_limit: bool,
		/// Minimum twist angle (rad).
		lower_twist_limit: f32,
		/// Maximum twist angle (rad).
		upper_twist_limit: f32,
		/// Accumulated 3D point linear impulse.
		acc_impulse_linear: Vec3,
		/// Accumulated cone swing limit impulse.
		acc_swing_impulse: f32,
		/// Accumulated twist limit impulse.
		acc_twist_impulse: f32,
	},
}

/// Complete constraint stored in [`crate::PhysicsWorld`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Joint {
	/// Shared endpoints, anchors, thresholds, and reaction measurements.
	pub common: JointCommon,
	/// Specific constraint variant and solver state.
	pub kind: JointKind,
}

/// Variant-specific parameters inside a [`JointDesc`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum JointKindDesc {
	/// Distance constraint descriptor.
	Distance {
		/// Target distance between anchors (m).
		target_distance: f32,
		/// Constraint stiffness in `[0, 1]`.
		stiffness: f32,
		/// Velocity damping factor.
		damping: f32,
	},
	/// Spherical ball-socket constraint descriptor.
	BallSocket,
	/// Fixed weld constraint descriptor.
	Fixed {
		/// Explicit initial relative orientation (`None` derives from current poses).
		initial_rel_orientation: Option<Quat>,
	},
	/// Revolute hinge constraint descriptor.
	Revolute {
		/// Hinge axis in body A's local frame.
		axis_a: Vec3,
		/// Hinge axis in body B's local frame.
		axis_b: Vec3,
		/// Explicit initial relative orientation (`None` derives from current poses).
		initial_rel_orientation: Option<Quat>,
		/// Angular limit range `(lower, upper)` in radians, if enabled.
		limits: Option<(f32, f32)>,
		/// Angular motor `(target_speed_rad_s, max_torque)`, if enabled.
		motor: Option<(f32, f32)>,
	},
	/// Prismatic slider constraint descriptor.
	Prismatic {
		/// Slider axis in body A's local frame.
		axis_a: Vec3,
		/// Explicit initial relative orientation (`None` derives from current poses).
		initial_rel_orientation: Option<Quat>,
		/// Linear travel limit `(lower, upper)` in meters, if enabled.
		limits: Option<(f32, f32)>,
		/// Linear motor `(target_speed_m_s, max_force)`, if enabled.
		motor: Option<(f32, f32)>,
	},
	/// Hookean spring-damper descriptor.
	Spring {
		/// Rest separation distance (m).
		rest_length: f32,
		/// Spring stiffness `k` (N/m).
		stiffness: f32,
		/// Damping coefficient `c` (N·s/m).
		damping: f32,
	},
	/// Unilateral tension-only rope/cable descriptor.
	Rope {
		/// Maximum allowed separation distance (m).
		max_length: f32,
		/// Optional elastic stiffness `k` (N/m); `0.0` = inextensible rope.
		stiffness: f32,
		/// Axial damping `c` (N·s/m) when taut.
		damping: f32,
	},
	/// Ragdoll cone-twist constraint descriptor.
	ConeTwist {
		/// Twist axis in body A's local frame.
		twist_axis_a: Vec3,
		/// Twist axis in body B's local frame.
		twist_axis_b: Vec3,
		/// Explicit initial relative orientation (`None` derives from current poses).
		initial_rel_orientation: Option<Quat>,
		/// Maximum half-cone swing angle in radians (`None` disables swing limit).
		swing_limit_angle: Option<f32>,
		/// Axial twist angle limits `(lower, upper)` in radians (`None` disables twist limit).
		twist_limits: Option<(f32, f32)>,
	},
}

/// Declarative descriptor used to construct any joint via [`crate::PhysicsWorld::create_joint`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct JointDesc {
	/// First connected body handle.
	pub body_a: BodyHandle,
	/// Second connected body handle.
	pub body_b: BodyHandle,
	/// Anchor point in body A's local space.
	pub local_anchor_a: Vec3,
	/// Anchor point in body B's local space.
	pub local_anchor_b: Vec3,
	/// Maximum impulse before breaking (N·s).
	pub break_impulse: f32,
	/// Maximum force before breaking (N).
	pub break_force: f32,
	/// Maximum torque before breaking (N·m).
	pub break_torque: f32,
	/// Whether the joint starts enabled.
	pub is_enabled: bool,
	/// Whether connected bodies may collide with each other.
	pub collide_connected: bool,
	/// Variant-specific constraint configuration.
	pub kind: JointKindDesc,
}

impl JointDesc {
	fn base(body_a: BodyHandle, body_b: BodyHandle, kind: JointKindDesc) -> Self {
		Self {
			body_a,
			body_b,
			local_anchor_a: Vec3::ZERO,
			local_anchor_b: Vec3::ZERO,
			break_impulse: PhysicsConstants::INFINITY,
			break_force: PhysicsConstants::INFINITY,
			break_torque: PhysicsConstants::INFINITY,
			is_enabled: true,
			collide_connected: true,
			kind,
		}
	}

	/// Creates a distance constraint descriptor with default rigid stiffness `1.0`.
	#[must_use]
	pub fn distance(body_a: BodyHandle, body_b: BodyHandle, target_distance: f32) -> Self {
		Self::base(
			body_a,
			body_b,
			JointKindDesc::Distance {
				target_distance,
				stiffness: 1.0,
				damping: 0.1,
			},
		)
	}

	/// Creates a spherical ball-socket constraint descriptor.
	#[must_use]
	pub fn ball_socket(body_a: BodyHandle, body_b: BodyHandle) -> Self {
		Self::base(body_a, body_b, JointKindDesc::BallSocket)
	}

	/// Creates a fixed weld constraint descriptor (relative orientation auto-captured from world poses).
	#[must_use]
	pub fn fixed(body_a: BodyHandle, body_b: BodyHandle) -> Self {
		Self::base(
			body_a,
			body_b,
			JointKindDesc::Fixed {
				initial_rel_orientation: None,
			},
		)
	}

	/// Creates a revolute hinge constraint descriptor along `axis_a` and `axis_b`.
	#[must_use]
	pub fn revolute(body_a: BodyHandle, body_b: BodyHandle, axis_a: Vec3, axis_b: Vec3) -> Self {
		Self::base(
			body_a,
			body_b,
			JointKindDesc::Revolute {
				axis_a,
				axis_b,
				initial_rel_orientation: None,
				limits: None,
				motor: None,
			},
		)
	}

	/// Creates a prismatic slider constraint descriptor along `axis_a`.
	#[must_use]
	pub fn prismatic(body_a: BodyHandle, body_b: BodyHandle, axis_a: Vec3) -> Self {
		Self::base(
			body_a,
			body_b,
			JointKindDesc::Prismatic {
				axis_a,
				initial_rel_orientation: None,
				limits: None,
				motor: None,
			},
		)
	}

	/// Creates a spring-damper constraint descriptor.
	#[must_use]
	pub fn spring(body_a: BodyHandle, body_b: BodyHandle, rest_length: f32, stiffness: f32, damping: f32) -> Self {
		Self::base(
			body_a,
			body_b,
			JointKindDesc::Spring {
				rest_length,
				stiffness,
				damping,
			},
		)
	}

	/// Creates a unilateral tension-only rope/cable constraint descriptor (slack below `max_length`).
	#[must_use]
	pub fn rope(body_a: BodyHandle, body_b: BodyHandle, max_length: f32) -> Self {
		Self::base(
			body_a,
			body_b,
			JointKindDesc::Rope {
				max_length,
				stiffness: 0.0,
				damping: 0.0,
			},
		)
	}

	/// Creates a cone-twist ragdoll constraint descriptor.
	#[must_use]
	pub fn cone_twist(body_a: BodyHandle, body_b: BodyHandle, twist_axis_a: Vec3, twist_axis_b: Vec3) -> Self {
		Self::base(
			body_a,
			body_b,
			JointKindDesc::ConeTwist {
				twist_axis_a,
				twist_axis_b,
				initial_rel_orientation: None,
				swing_limit_angle: None,
				twist_limits: None,
			},
		)
	}

	/// Sets local anchor points on body A and body B.
	#[must_use]
	pub const fn with_anchors(mut self, anchor_a: Vec3, anchor_b: Vec3) -> Self {
		self.local_anchor_a = anchor_a;
		self.local_anchor_b = anchor_b;
		self
	}

	/// Overrides the initial reference relative orientation (`q_a^{-1} * q_b`).
	#[must_use]
	pub fn with_relative_orientation(mut self, rel: Quat) -> Self {
		match &mut self.kind {
			JointKindDesc::Fixed {
				initial_rel_orientation,
			}
			| JointKindDesc::Revolute {
				initial_rel_orientation,
				..
			}
			| JointKindDesc::Prismatic {
				initial_rel_orientation,
				..
			}
			| JointKindDesc::ConeTwist {
				initial_rel_orientation,
				..
			} => *initial_rel_orientation = Some(rel),
			JointKindDesc::Distance { .. }
			| JointKindDesc::BallSocket
			| JointKindDesc::Spring { .. }
			| JointKindDesc::Rope { .. } => {}
		}
		self
	}

	/// Sets stiffness and damping for [`JointKindDesc::Distance`] or [`JointKindDesc::Spring`].
	#[must_use]
	pub fn with_stiffness_damping(mut self, stiffness_val: f32, damping_val: f32) -> Self {
		match &mut self.kind {
			JointKindDesc::Distance { stiffness, damping, .. } => {
				*stiffness = stiffness_val;
				*damping = damping_val;
			}
			JointKindDesc::Spring { stiffness, damping, .. } | JointKindDesc::Rope { stiffness, damping, .. } => {
				*stiffness = stiffness_val;
				*damping = damping_val;
			}
			_ => {}
		}
		self
	}

	/// Configures range limits on [`JointKindDesc::Revolute`] (radians) or [`JointKindDesc::Prismatic`] (meters).
	#[must_use]
	pub fn with_limits(mut self, lower: f32, upper: f32) -> Self {
		let ordered = (lower.min(upper), lower.max(upper));
		match &mut self.kind {
			JointKindDesc::Revolute { limits, .. } | JointKindDesc::Prismatic { limits, .. } => {
				*limits = Some(ordered);
			}
			_ => {}
		}
		self
	}

	/// Configures a target motor speed and maximum torque/force on [`JointKindDesc::Revolute`] or [`JointKindDesc::Prismatic`].
	#[must_use]
	pub fn with_motor(mut self, target_speed: f32, max_effort: f32) -> Self {
		match &mut self.kind {
			JointKindDesc::Revolute { motor, .. } | JointKindDesc::Prismatic { motor, .. } => {
				*motor = Some((target_speed, max_effort.max(0.0)));
			}
			_ => {}
		}
		self
	}

	/// Configures the cone half-angle swing limit (radians) for [`JointKindDesc::ConeTwist`].
	#[must_use]
	pub fn with_swing_limit(mut self, angle: f32) -> Self {
		if let JointKindDesc::ConeTwist { swing_limit_angle, .. } = &mut self.kind {
			*swing_limit_angle = Some(angle);
		}
		self
	}

	/// Configures axial twist limits `(lower, upper)` (radians) for [`JointKindDesc::ConeTwist`].
	#[must_use]
	pub fn with_twist_limits(mut self, lower: f32, upper: f32) -> Self {
		if let JointKindDesc::ConeTwist { twist_limits, .. } = &mut self.kind {
			*twist_limits = Some((lower.min(upper), lower.max(upper)));
		}
		self
	}

	/// Sets the maximum linear impulse threshold before breaking.
	#[must_use]
	pub const fn with_break_impulse(mut self, max_impulse: f32) -> Self {
		self.break_impulse = max_impulse;
		self
	}

	/// Sets maximum reaction force and torque thresholds before breaking.
	#[must_use]
	pub const fn with_break_force(mut self, max_force: f32, max_torque: f32) -> Self {
		self.break_force = max_force;
		self.break_torque = max_torque;
		self
	}

	/// Sets whether the connected bodies may collide with each other.
	#[must_use]
	pub const fn with_collide_connected(mut self, collide: bool) -> Self {
		self.collide_connected = collide;
		self
	}

	/// Sets whether the joint starts enabled.
	#[must_use]
	pub const fn with_enabled(mut self, enabled: bool) -> Self {
		self.is_enabled = enabled;
		self
	}
}

impl Joint {
	/// Builds a validated [`Joint`] from a [`JointDesc`] and endpoint world poses.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `body_a == body_b` or any vector/scalar field
	/// is non-finite.
	pub fn from_desc(desc: JointDesc, pose_a: &Pose, pose_b: &Pose) -> Result<Self, PhysicsError> {
		if desc.body_a == desc.body_b {
			return Err(PhysicsError::InvalidValue("joint cannot connect a body to itself"));
		}
		if !desc.local_anchor_a.is_finite()
			|| !desc.local_anchor_b.is_finite()
			|| !desc.break_impulse.is_finite()
			|| !desc.break_force.is_finite()
			|| !desc.break_torque.is_finite()
		{
			return Err(PhysicsError::InvalidValue("non-finite joint descriptor field"));
		}

		let auto_rel = (pose_a.orientation.conjugate() * pose_b.orientation).normalize();
		let kind = match desc.kind {
			JointKindDesc::Distance {
				target_distance,
				stiffness,
				damping,
			} => {
				if !target_distance.is_finite() || !stiffness.is_finite() || !damping.is_finite() {
					return Err(PhysicsError::InvalidValue("non-finite distance joint parameter"));
				}
				JointKind::Distance {
					target_distance: target_distance.max(0.0),
					stiffness: stiffness.clamp(0.0, 1.0),
					damping: damping.max(0.0),
					accumulated_impulse: 0.0,
				}
			}
			JointKindDesc::BallSocket => JointKind::BallSocket {
				acc_impulse_linear: Vec3::ZERO,
			},
			JointKindDesc::Fixed {
				initial_rel_orientation,
			} => {
				let rel = initial_rel_orientation.unwrap_or(auto_rel);
				if !rel.is_finite() {
					return Err(PhysicsError::InvalidValue("non-finite relative orientation"));
				}
				JointKind::Fixed {
					initial_rel_orientation: rel.normalize(),
					acc_impulse_linear: Vec3::ZERO,
					acc_impulse_angular: Vec3::ZERO,
				}
			}
			JointKindDesc::Revolute {
				axis_a,
				axis_b,
				initial_rel_orientation,
				limits,
				motor,
			} => {
				let rel = initial_rel_orientation.unwrap_or(auto_rel);
				if !axis_a.is_finite() || !axis_b.is_finite() || !rel.is_finite() {
					return Err(PhysicsError::InvalidValue(
						"non-finite revolute joint axis or orientation",
					));
				}
				let (enable_limit, lower_angle_limit, upper_angle_limit) = match limits {
					Some((lo, hi)) => {
						if !lo.is_finite() || !hi.is_finite() {
							return Err(PhysicsError::InvalidValue("non-finite revolute limit"));
						}
						(true, lo.min(hi), lo.max(hi))
					}
					None => (false, 0.0, 0.0),
				};
				let (enable_motor, motor_speed, max_motor_torque) = match motor {
					Some((speed, torque)) => {
						if !speed.is_finite() || !torque.is_finite() {
							return Err(PhysicsError::InvalidValue("non-finite revolute motor"));
						}
						(true, speed, torque.max(0.0))
					}
					None => (false, 0.0, 0.0),
				};
				JointKind::Revolute {
					hinge_axis_local_a: try_normalize_vec3(axis_a).unwrap_or(Vec3::X),
					hinge_axis_local_b: try_normalize_vec3(axis_b).unwrap_or(Vec3::X),
					initial_rel_orientation: rel.normalize(),
					enable_limit,
					lower_angle_limit,
					upper_angle_limit,
					enable_motor,
					motor_speed,
					max_motor_torque,
					acc_impulse_point: Vec3::ZERO,
					acc_impulse_hinge: Vec3::ZERO,
					acc_motor_impulse: 0.0,
					acc_limit_impulse: 0.0,
				}
			}
			JointKindDesc::Prismatic {
				axis_a,
				initial_rel_orientation,
				limits,
				motor,
			} => {
				let rel = initial_rel_orientation.unwrap_or(auto_rel);
				if !axis_a.is_finite() || !rel.is_finite() {
					return Err(PhysicsError::InvalidValue("non-finite prismatic axis or orientation"));
				}
				let (enable_limits, lower_limit, upper_limit) = match limits {
					Some((lo, hi)) => {
						if !lo.is_finite() || !hi.is_finite() {
							return Err(PhysicsError::InvalidValue("non-finite prismatic limit"));
						}
						(true, lo.min(hi), lo.max(hi))
					}
					None => (false, 0.0, 0.0),
				};
				let (enable_motor, motor_speed, max_motor_force) = match motor {
					Some((speed, force)) => {
						if !speed.is_finite() || !force.is_finite() {
							return Err(PhysicsError::InvalidValue("non-finite prismatic motor"));
						}
						(true, speed, force.max(0.0))
					}
					None => (false, 0.0, 0.0),
				};
				JointKind::Prismatic {
					local_axis_a: try_normalize_vec3(axis_a).unwrap_or(Vec3::X),
					initial_rel_orientation: rel.normalize(),
					enable_limits,
					lower_limit,
					upper_limit,
					enable_motor,
					motor_speed,
					max_motor_force,
					acc_impulse_linear: Vec3::ZERO,
					acc_impulse_angular: Vec3::ZERO,
					motor_impulse: 0.0,
					limit_impulse: 0.0,
				}
			}
			JointKindDesc::Spring {
				rest_length,
				stiffness,
				damping,
			} => {
				if !rest_length.is_finite() || !stiffness.is_finite() || !damping.is_finite() {
					return Err(PhysicsError::InvalidValue("non-finite spring parameter"));
				}
				JointKind::Spring {
					rest_length: rest_length.max(0.0),
					stiffness: stiffness.max(0.0),
					damping: damping.max(0.0),
					gamma: 0.0,
					bias_factor: 0.0,
					accumulated_impulse: 0.0,
				}
			}
			JointKindDesc::Rope {
				max_length,
				stiffness,
				damping,
			} => {
				if !max_length.is_finite() || !stiffness.is_finite() || !damping.is_finite() {
					return Err(PhysicsError::InvalidValue("non-finite rope parameter"));
				}
				JointKind::Rope {
					max_length: max_length.max(0.0),
					stiffness: stiffness.max(0.0),
					damping: damping.max(0.0),
					gamma: 0.0,
					bias_factor: 0.0,
					accumulated_impulse: 0.0,
				}
			}
			JointKindDesc::ConeTwist {
				twist_axis_a,
				twist_axis_b,
				initial_rel_orientation,
				swing_limit_angle,
				twist_limits,
			} => {
				let rel = initial_rel_orientation.unwrap_or(auto_rel);
				if !twist_axis_a.is_finite() || !twist_axis_b.is_finite() || !rel.is_finite() {
					return Err(PhysicsError::InvalidValue("non-finite cone-twist parameter"));
				}
				let (enable_swing_limit, swing_angle) = match swing_limit_angle {
					Some(ang) => {
						if !ang.is_finite() {
							return Err(PhysicsError::InvalidValue("non-finite swing limit"));
						}
						(ang >= 0.0, ang)
					}
					None => (false, 0.0),
				};
				let (enable_twist_limit, lower_twist_limit, upper_twist_limit) = match twist_limits {
					Some((lo, hi)) => {
						if !lo.is_finite() || !hi.is_finite() {
							return Err(PhysicsError::InvalidValue("non-finite twist limit"));
						}
						(true, lo.min(hi), lo.max(hi))
					}
					None => (false, 0.0, 0.0),
				};
				JointKind::ConeTwist {
					twist_axis_local_a: try_normalize_vec3(twist_axis_a).unwrap_or(Vec3::X),
					twist_axis_local_b: try_normalize_vec3(twist_axis_b).unwrap_or(Vec3::X),
					initial_rel_orientation: rel.normalize(),
					enable_swing_limit,
					swing_limit_angle: swing_angle,
					enable_twist_limit,
					lower_twist_limit,
					upper_twist_limit,
					acc_impulse_linear: Vec3::ZERO,
					acc_swing_impulse: 0.0,
					acc_twist_impulse: 0.0,
				}
			}
		};

		let mut common = JointCommon::new(desc.body_a, desc.body_b, desc.local_anchor_a, desc.local_anchor_b);
		common.break_impulse = desc.break_impulse.max(0.0);
		common.break_force = desc.break_force.max(0.0);
		common.break_torque = desc.break_torque.max(0.0);
		common.is_enabled = desc.is_enabled;
		common.collide_connected = desc.collide_connected;

		Ok(Self { common, kind })
	}
}
