use crate::error::PhysicsError;
use crate::handles::BodyHandle;
use crate::math::try_inverse_mat3;
use bitflags::bitflags;
use glam::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Body simulation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BodyType {
    Static,
    Kinematic,
    #[default]
    Dynamic,
}

bitflags! {
    /// Per-axis linear/angular motion lock flags.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
    pub struct LockAxis: u8 {
        const NONE        = 0;
        const LINEAR_X    = 1 << 0;
        const LINEAR_Y    = 1 << 1;
        const LINEAR_Z    = 1 << 2;
        const ANGULAR_X   = 1 << 3;
        const ANGULAR_Y   = 1 << 4;
        const ANGULAR_Z   = 1 << 5;
        const LINEAR_ALL  = Self::LINEAR_X.bits() | Self::LINEAR_Y.bits() | Self::LINEAR_Z.bits();
        const ANGULAR_ALL = Self::ANGULAR_X.bits() | Self::ANGULAR_Y.bits() | Self::ANGULAR_Z.bits();
        const ALL         = Self::LINEAR_ALL.bits() | Self::ANGULAR_ALL.bits();
        const LOCK_2D     = Self::LINEAR_Z.bits() | Self::ANGULAR_X.bits() | Self::ANGULAR_Y.bits();
    }
}

/// 32-bit layer/mask collision filter.
///
/// Both `layer` and `mask` are full 32-bit bitfields (fixing the C++ 16-bit vs 32-bit mismatch).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CollisionFilter {
    pub layer: u32,
    pub mask: u32,
}

impl Default for CollisionFilter {
    fn default() -> Self {
        Self {
            layer: 0x0001,
            mask: 0xFFFF_FFFF,
        }
    }
}

impl CollisionFilter {
    #[inline]
    #[must_use]
    pub const fn collides_with(self, other: Self) -> bool {
        (self.layer & other.mask) != 0 && (other.layer & self.mask) != 0
    }
}

/// Linear and angular velocities, damping, gravity scale, and accumulated forces.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Motion {
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub external_force: Vec3,
    pub external_torque: Vec3,
}

impl Default for Motion {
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

/// Mass and local/world inertia tensors.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MassProps {
    pub mass: f32,
    pub inverse_mass: f32,
    pub local_inertia_tensor: Mat3,
    pub inverse_local_inertia_tensor: Mat3,
    pub inverse_inertia_tensor: Mat3,
}

impl Default for MassProps {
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
    /// Sets local inertia tensor safely, returning `SingularInertiaTensor` if non-invertible.
    pub fn set_local_inertia(&mut self, inertia: Mat3) -> Result<(), PhysicsError> {
        let inv_local = try_inverse_mat3(inertia).ok_or(PhysicsError::SingularInertiaTensor)?;
        self.local_inertia_tensor = inertia;
        self.inverse_local_inertia_tensor = inv_local;
        Ok(())
    }

    /// Updates the world-space inverse inertia tensor given body orientation, type, and axis locks.
    pub fn update_world_inertia(
        &mut self,
        orientation: Quat,
        body_type: BodyType,
        locked_axes: LockAxis,
    ) {
        let all_angular = LockAxis::ANGULAR_X | LockAxis::ANGULAR_Y | LockAxis::ANGULAR_Z;
        if body_type != BodyType::Dynamic || locked_axes.contains(all_angular) {
            self.inverse_inertia_tensor = Mat3::ZERO;
            return;
        }
        let rot = Mat3::from_quat(orientation.normalize());
        if !locked_axes.intersects(all_angular) {
            self.inverse_inertia_tensor =
                rot * self.inverse_local_inertia_tensor * rot.transpose();
            return;
        }

        // Constrained-subspace inversion: decouple locked world axes in I_world before inverting
        // so free subspace effective inertias match exact 1/(n^T I n) instead of (I^{-1})_{ii}.
        let mut w_i = rot * self.local_inertia_tensor * rot.transpose();
        if locked_axes.contains(LockAxis::ANGULAR_X) {
            w_i.x_axis = Vec3::X;
            w_i.y_axis.x = 0.0;
            w_i.z_axis.x = 0.0;
        }
        if locked_axes.contains(LockAxis::ANGULAR_Y) {
            w_i.y_axis = Vec3::Y;
            w_i.x_axis.y = 0.0;
            w_i.z_axis.y = 0.0;
        }
        if locked_axes.contains(LockAxis::ANGULAR_Z) {
            w_i.z_axis = Vec3::Z;
            w_i.x_axis.z = 0.0;
            w_i.y_axis.z = 0.0;
        }
        let mut inv = try_inverse_mat3(w_i).unwrap_or(Mat3::ZERO);
        if locked_axes.contains(LockAxis::ANGULAR_X) {
            inv.x_axis.x = 0.0;
        }
        if locked_axes.contains(LockAxis::ANGULAR_Y) {
            inv.y_axis.y = 0.0;
        }
        if locked_axes.contains(LockAxis::ANGULAR_Z) {
            inv.z_axis.z = 0.0;
        }
        self.inverse_inertia_tensor = inv;
    }
}

/// Surface friction, restitution, and rolling resistance properties.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Material {
    pub friction: f32,
    pub restitution: f32,
    pub rolling_friction: f32,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            friction: 0.4,
            restitution: 0.0,
            rolling_friction: 0.0,
        }
    }
}

/// Runtime state and feature flags for a body.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BodyState {
    pub body_type: BodyType,
    pub locked_axes: LockAxis,
    pub is_sleeping: bool,
    pub sleep_timer: f32,
    pub use_ccd: bool,
    pub ccd_motion_threshold: f32,
    pub ccd_integrated: bool,
    pub use_speculative_contacts: bool,
    pub use_gyroscopic_torque: bool,
}

impl Default for BodyState {
    fn default() -> Self {
        Self {
            body_type: BodyType::Dynamic,
            locked_axes: LockAxis::NONE,
            is_sleeping: false,
            sleep_timer: 0.0,
            use_ccd: true,
            ccd_motion_threshold: 0.0,
            ccd_integrated: false,
            use_speculative_contacts: false,
            use_gyroscopic_torque: false,
        }
    }
}

/// Optional parent-child hierarchy linkage.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Linkage {
    pub parent: Option<BodyHandle>,
    pub local_position: Vec3,
    pub local_orientation: Quat,
}

impl Default for Linkage {
    fn default() -> Self {
        Self {
            parent: None,
            local_position: Vec3::ZERO,
            local_orientation: Quat::IDENTITY,
        }
    }
}
