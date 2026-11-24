use baryon_core::{try_normalize_vec3, BodyHandle, JointHandle};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Shared joint metadata and breakage thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointCommon {
    pub body_a: BodyHandle,
    pub body_b: BodyHandle,
    pub local_anchor_a: Vec3,
    pub local_anchor_b: Vec3,
    pub break_impulse: f32,
    pub break_force: f32,
    pub break_torque: f32,
    pub applied_impulse_linear: f32,
    pub applied_impulse_angular: f32,
    pub is_broken: bool,
    pub is_enabled: bool,
    /// Whether the two connected bodies are allowed to collide with each other while this joint is active.
    pub collide_connected: bool,
}

impl JointCommon {
    #[must_use]
    pub fn new(body_a: BodyHandle, body_b: BodyHandle, anchor_a: Vec3, anchor_b: Vec3) -> Self {
        Self {
            body_a,
            body_b,
            local_anchor_a: anchor_a,
            local_anchor_b: anchor_b,
            break_impulse: 1e10,
            break_force: 1e10,
            break_torque: 1e10,
            applied_impulse_linear: 0.0,
            applied_impulse_angular: 0.0,
            is_broken: false,
            is_enabled: true,
            collide_connected: true,
        }
    }

    #[inline]
    #[must_use]
    pub fn reaction_force(&self, dt: f32) -> f32 {
        if dt > 0.0 {
            self.applied_impulse_linear / dt
        } else {
            0.0
        }
    }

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

/// Specific constraint type and solver state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum JointKind {
    Distance {
        target_distance: f32,
        stiffness: f32,
        damping: f32,
        accumulated_impulse: f32,
    },
    Revolute {
        hinge_axis_local_a: Vec3,
        hinge_axis_local_b: Vec3,
        initial_rel_orientation: Quat,
        enable_limit: bool,
        lower_angle_limit: f32,
        upper_angle_limit: f32,
        enable_motor: bool,
        motor_speed: f32,
        max_motor_torque: f32,
        acc_impulse_point: Vec3,
        acc_impulse_hinge: Vec3,
        acc_motor_impulse: f32,
        acc_limit_impulse: f32,
    },
    Fixed {
        initial_rel_orientation: Quat,
        acc_impulse_linear: Vec3,
        acc_impulse_angular: Vec3,
    },
    BallSocket {
        acc_impulse_linear: Vec3,
    },
    Prismatic {
        local_axis_a: Vec3,
        initial_rel_orientation: Quat,
        enable_limits: bool,
        lower_limit: f32,
        upper_limit: f32,
        enable_motor: bool,
        motor_speed: f32,
        max_motor_force: f32,
        acc_impulse_linear: Vec3,
        acc_impulse_angular: Vec3,
        motor_impulse: f32,
        limit_impulse: f32,
    },
    Spring {
        rest_length: f32,
        stiffness: f32,
        damping: f32,
        gamma: f32,
        bias_factor: f32,
        accumulated_impulse: f32,
    },
    ConeTwist {
        twist_axis_local_a: Vec3,
        twist_axis_local_b: Vec3,
        initial_rel_orientation: Quat,
        enable_swing_limit: bool,
        swing_limit_angle: f32,
        enable_twist_limit: bool,
        lower_twist_limit: f32,
        upper_twist_limit: f32,
        acc_impulse_linear: Vec3,
        acc_swing_impulse: f32,
        acc_twist_impulse: f32,
    },
}

/// Complete constraint stored in its own dedicated `SlotMap<JointHandle, Joint>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Joint {
    pub common: JointCommon,
    pub kind: JointKind,
}

impl Joint {
    #[must_use]
    pub fn distance(
        body_a: BodyHandle,
        body_b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        target_distance: f32,
    ) -> Self {
        Self {
            common: JointCommon::new(body_a, body_b, anchor_a, anchor_b),
            kind: JointKind::Distance {
                target_distance: target_distance.max(0.0),
                stiffness: 1.0,
                damping: 0.1,
                accumulated_impulse: 0.0,
            },
        }
    }

    #[must_use]
    pub fn ball_socket(
        body_a: BodyHandle,
        body_b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
    ) -> Self {
        Self {
            common: JointCommon::new(body_a, body_b, anchor_a, anchor_b),
            kind: JointKind::BallSocket {
                acc_impulse_linear: Vec3::ZERO,
            },
        }
    }

    #[must_use]
    pub fn fixed(
        body_a: BodyHandle,
        body_b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        initial_rel_orientation: Quat,
    ) -> Self {
        Self {
            common: JointCommon::new(body_a, body_b, anchor_a, anchor_b),
            kind: JointKind::Fixed {
                initial_rel_orientation: initial_rel_orientation.normalize(),
                acc_impulse_linear: Vec3::ZERO,
                acc_impulse_angular: Vec3::ZERO,
            },
        }
    }

    #[must_use]
    pub fn revolute(
        body_a: BodyHandle,
        body_b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        axis_a: Vec3,
        axis_b: Vec3,
        initial_rel_orientation: Quat,
    ) -> Self {
        Self {
            common: JointCommon::new(body_a, body_b, anchor_a, anchor_b),
            kind: JointKind::Revolute {
                hinge_axis_local_a: try_normalize_vec3(axis_a).unwrap_or(Vec3::X),
                hinge_axis_local_b: try_normalize_vec3(axis_b).unwrap_or(Vec3::X),
                initial_rel_orientation: initial_rel_orientation.normalize(),
                enable_limit: false,
                lower_angle_limit: 0.0,
                upper_angle_limit: 0.0,
                enable_motor: false,
                motor_speed: 0.0,
                max_motor_torque: 0.0,
                acc_impulse_point: Vec3::ZERO,
                acc_impulse_hinge: Vec3::ZERO,
                acc_motor_impulse: 0.0,
                acc_limit_impulse: 0.0,
            },
        }
    }

    #[must_use]
    pub fn prismatic(
        body_a: BodyHandle,
        body_b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        axis_a: Vec3,
        initial_rel_orientation: Quat,
    ) -> Self {
        Self {
            common: JointCommon::new(body_a, body_b, anchor_a, anchor_b),
            kind: JointKind::Prismatic {
                local_axis_a: try_normalize_vec3(axis_a).unwrap_or(Vec3::X),
                initial_rel_orientation: initial_rel_orientation.normalize(),
                enable_limits: false,
                lower_limit: 0.0,
                upper_limit: 0.0,
                enable_motor: false,
                motor_speed: 0.0,
                max_motor_force: 0.0,
                acc_impulse_linear: Vec3::ZERO,
                acc_impulse_angular: Vec3::ZERO,
                motor_impulse: 0.0,
                limit_impulse: 0.0,
            },
        }
    }

    #[must_use]
    pub fn spring(
        body_a: BodyHandle,
        body_b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        rest_length: f32,
        stiffness: f32,
        damping: f32,
    ) -> Self {
        Self {
            common: JointCommon::new(body_a, body_b, anchor_a, anchor_b),
            kind: JointKind::Spring {
                rest_length: rest_length.max(0.0),
                stiffness: stiffness.max(0.0),
                damping: damping.max(0.0),
                gamma: 0.0,
                bias_factor: 0.0,
                accumulated_impulse: 0.0,
            },
        }
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn cone_twist(
        body_a: BodyHandle,
        body_b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        twist_axis_a: Vec3,
        twist_axis_b: Vec3,
        initial_rel_orientation: Quat,
        swing_limit_angle: f32,
        lower_twist_limit: f32,
        upper_twist_limit: f32,
    ) -> Self {
        Self {
            common: JointCommon::new(body_a, body_b, anchor_a, anchor_b),
            kind: JointKind::ConeTwist {
                twist_axis_local_a: try_normalize_vec3(twist_axis_a).unwrap_or(Vec3::X),
                twist_axis_local_b: try_normalize_vec3(twist_axis_b).unwrap_or(Vec3::X),
                initial_rel_orientation: initial_rel_orientation.normalize(),
                enable_swing_limit: swing_limit_angle >= 0.0,
                swing_limit_angle,
                enable_twist_limit: lower_twist_limit <= upper_twist_limit,
                lower_twist_limit,
                upper_twist_limit,
                acc_impulse_linear: Vec3::ZERO,
                acc_swing_impulse: 0.0,
                acc_twist_impulse: 0.0,
            },
        }
    }
}

/// Event emitted when a joint exceeds its break impulse/force/torque limit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JointBreakEvent {
    pub joint: JointHandle,
    pub body_a: BodyHandle,
    pub body_b: BodyHandle,
    pub break_impulse: f32,
}
