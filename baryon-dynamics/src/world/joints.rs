use super::PhysicsWorld;
use crate::joint::{Joint, JointKind};
use baryon_core::{BodyHandle, JointHandle, PhysicsError};
use glam::Vec3;
use std::f32::consts::PI;

impl PhysicsWorld {
    // ==================== Joint Creation & Management ====================

    fn insert_joint(&mut self, joint: Joint) -> Result<JointHandle, PhysicsError> {
        let a = joint.common.body_a;
        let b = joint.common.body_b;
        if a == b || !self.is_body_alive(a) || !self.is_body_alive(b) {
            return Err(PhysicsError::BodyNotFound);
        }
        let jh = self.joints.insert(joint);
        if let Some(list) = self.body_to_joints.get_mut(a) {
            list.push(jh);
        }
        if let Some(list) = self.body_to_joints.get_mut(b) {
            list.push(jh);
        }
        Ok(jh)
    }

    pub fn create_distance_joint(
        &mut self,
        a: BodyHandle,
        b: BodyHandle,
        target_distance: f32,
    ) -> Result<JointHandle, PhysicsError> {
        self.insert_joint(Joint::distance(a, b, Vec3::ZERO, Vec3::ZERO, target_distance))
    }

    pub fn create_distance_joint_anchors(
        &mut self,
        a: BodyHandle,
        b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        target_distance: f32,
    ) -> Result<JointHandle, PhysicsError> {
        self.insert_joint(Joint::distance(a, b, anchor_a, anchor_b, target_distance))
    }

    pub fn create_ball_socket_joint(
        &mut self,
        a: BodyHandle,
        b: BodyHandle,
        world_pivot: Vec3,
    ) -> Result<JointHandle, PhysicsError> {
        let pa = self.body_pose(a)?;
        let pb = self.body_pose(b)?;
        let anchor_a = pa.inverse_transform_point(world_pivot);
        let anchor_b = pb.inverse_transform_point(world_pivot);
        self.insert_joint(Joint::ball_socket(a, b, anchor_a, anchor_b))
    }

    pub fn create_fixed_joint(
        &mut self,
        a: BodyHandle,
        b: BodyHandle,
    ) -> Result<JointHandle, PhysicsError> {
        let pa = self.body_pose(a)?;
        let pb = self.body_pose(b)?;
        let world_mid = (pa.position + pb.position) * 0.5;
        let anchor_a = pa.inverse_transform_point(world_mid);
        let anchor_b = pb.inverse_transform_point(world_mid);
        let rel_orient = pa.orientation.conjugate() * pb.orientation;
        self.insert_joint(Joint::fixed(a, b, anchor_a, anchor_b, rel_orient))
    }

    pub fn create_revolute_joint(
        &mut self,
        a: BodyHandle,
        b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        axis_a: Vec3,
        axis_b: Vec3,
    ) -> Result<JointHandle, PhysicsError> {
        let pa = self.body_pose(a)?;
        let pb = self.body_pose(b)?;
        let rel_orient = pa.orientation.conjugate() * pb.orientation;
        self.insert_joint(Joint::revolute(
            a, b, anchor_a, anchor_b, axis_a, axis_b, rel_orient,
        ))
    }

    pub fn create_prismatic_joint(
        &mut self,
        a: BodyHandle,
        b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        axis_a: Vec3,
    ) -> Result<JointHandle, PhysicsError> {
        let pa = self.body_pose(a)?;
        let pb = self.body_pose(b)?;
        let rel_orient = pa.orientation.conjugate() * pb.orientation;
        self.insert_joint(Joint::prismatic(a, b, anchor_a, anchor_b, axis_a, rel_orient))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_spring_joint(
        &mut self,
        a: BodyHandle,
        b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        rest_length: f32,
        stiffness: f32,
        damping: f32,
    ) -> Result<JointHandle, PhysicsError> {
        self.insert_joint(Joint::spring(
            a,
            b,
            anchor_a,
            anchor_b,
            rest_length,
            stiffness,
            damping,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_cone_twist_joint(
        &mut self,
        a: BodyHandle,
        b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        twist_axis_a: Vec3,
        twist_axis_b: Vec3,
        swing_limit: f32,
        lower_twist: f32,
        upper_twist: f32,
    ) -> Result<JointHandle, PhysicsError> {
        let pa = self.body_pose(a)?;
        let pb = self.body_pose(b)?;
        let rel_orient = pa.orientation.conjugate() * pb.orientation;
        self.insert_joint(Joint::cone_twist(
            a,
            b,
            anchor_a,
            anchor_b,
            twist_axis_a,
            twist_axis_b,
            rel_orient,
            swing_limit,
            lower_twist,
            upper_twist,
        ))
    }

    pub fn destroy_joint(&mut self, handle: JointHandle) -> Result<(), PhysicsError> {
        let Some(joint) = self.joints.remove(handle) else {
            return Err(PhysicsError::JointNotFound);
        };
        self.invalidate_body_cache();
        if let Some(list) = self.body_to_joints.get_mut(joint.common.body_a) {
            list.retain(|&x| x != handle);
        }
        if let Some(list) = self.body_to_joints.get_mut(joint.common.body_b) {
            list.retain(|&x| x != handle);
        }
        self.wake_body(joint.common.body_a);
        self.wake_body(joint.common.body_b);
        Ok(())
    }

    pub fn set_joint_collide_connected(
        &mut self,
        handle: JointHandle,
        collide_connected: bool,
    ) -> Result<(), PhysicsError> {
        self.joint_mut(handle)?.common.collide_connected = collide_connected;
        Ok(())
    }

    pub fn joint(&self, handle: JointHandle) -> Result<&Joint, PhysicsError> {
        self.joints.get(handle).ok_or(PhysicsError::JointNotFound)
    }

    pub fn joint_mut(&mut self, handle: JointHandle) -> Result<&mut Joint, PhysicsError> {
        self.joints.get_mut(handle).ok_or(PhysicsError::JointNotFound)
    }

    pub fn set_joint_break_force(
        &mut self,
        handle: JointHandle,
        max_force: f32,
        max_torque: f32,
    ) -> Result<(), PhysicsError> {
        let j = self.joint_mut(handle)?;
        j.common.break_force = max_force;
        j.common.break_torque = max_torque;
        Ok(())
    }

    pub fn set_joint_break_impulse(
        &mut self,
        handle: JointHandle,
        max_impulse: f32,
    ) -> Result<(), PhysicsError> {
        self.joint_mut(handle)?.common.break_impulse = max_impulse;
        Ok(())
    }

    pub fn is_joint_broken(&self, handle: JointHandle) -> Result<bool, PhysicsError> {
        Ok(self.joint(handle)?.common.is_broken)
    }

    pub fn set_spring_frequency_and_damping(
        &mut self,
        handle: JointHandle,
        frequency_hz: f32,
        damping_ratio: f32,
        effective_mass: f32,
    ) -> Result<(), PhysicsError> {
        let (body_a, body_b) = {
            let j = self.joint_mut(handle)?;
            if let JointKind::Spring {
                stiffness, damping, ..
            } = &mut j.kind
            {
                let omega = 2.0 * PI * frequency_hz;
                *stiffness = effective_mass * omega * omega;
                *damping = 2.0 * effective_mass * damping_ratio * omega;
                (j.common.body_a, j.common.body_b)
            } else {
                return Err(PhysicsError::InvalidValue("joint is not a spring"));
            }
        };
        self.wake_body(body_a);
        self.wake_body(body_b);
        Ok(())
    }

    pub fn set_revolute_motor(
        &mut self,
        handle: JointHandle,
        enabled: bool,
        target_speed: f32,
        max_torque: f32,
    ) -> Result<(), PhysicsError> {
        let (body_a, body_b) = {
            let j = self.joint_mut(handle)?;
            if let JointKind::Revolute {
                enable_motor,
                motor_speed,
                max_motor_torque,
                ..
            } = &mut j.kind
            {
                *enable_motor = enabled;
                *motor_speed = target_speed;
                *max_motor_torque = max_torque.max(0.0);
                (j.common.body_a, j.common.body_b)
            } else {
                return Err(PhysicsError::InvalidValue("joint is not revolute"));
            }
        };
        self.wake_body(body_a);
        self.wake_body(body_b);
        Ok(())
    }

    pub fn set_revolute_limits(
        &mut self,
        handle: JointHandle,
        enabled: bool,
        lower_angle: f32,
        upper_angle: f32,
    ) -> Result<(), PhysicsError> {
        let (body_a, body_b) = {
            let j = self.joint_mut(handle)?;
            if let JointKind::Revolute {
                enable_limit,
                lower_angle_limit,
                upper_angle_limit,
                ..
            } = &mut j.kind
            {
                *enable_limit = enabled;
                *lower_angle_limit = lower_angle.min(upper_angle);
                *upper_angle_limit = lower_angle.max(upper_angle);
                (j.common.body_a, j.common.body_b)
            } else {
                return Err(PhysicsError::InvalidValue("joint is not revolute"));
            }
        };
        self.wake_body(body_a);
        self.wake_body(body_b);
        Ok(())
    }

    pub fn set_prismatic_motor(
        &mut self,
        handle: JointHandle,
        enabled: bool,
        target_speed: f32,
        max_force: f32,
    ) -> Result<(), PhysicsError> {
        let (body_a, body_b) = {
            let j = self.joint_mut(handle)?;
            if let JointKind::Prismatic {
                enable_motor,
                motor_speed,
                max_motor_force,
                ..
            } = &mut j.kind
            {
                *enable_motor = enabled;
                *motor_speed = target_speed;
                *max_motor_force = max_force.max(0.0);
                (j.common.body_a, j.common.body_b)
            } else {
                return Err(PhysicsError::InvalidValue("joint is not prismatic"));
            }
        };
        self.wake_body(body_a);
        self.wake_body(body_b);
        Ok(())
    }

    pub fn set_prismatic_limits(
        &mut self,
        handle: JointHandle,
        enabled: bool,
        lower: f32,
        upper: f32,
    ) -> Result<(), PhysicsError> {
        let (body_a, body_b) = {
            let j = self.joint_mut(handle)?;
            if let JointKind::Prismatic {
                enable_limits,
                lower_limit,
                upper_limit,
                ..
            } = &mut j.kind
            {
                *enable_limits = enabled;
                *lower_limit = lower.min(upper);
                *upper_limit = lower.max(upper);
                (j.common.body_a, j.common.body_b)
            } else {
                return Err(PhysicsError::InvalidValue("joint is not prismatic"));
            }
        };
        self.wake_body(body_a);
        self.wake_body(body_b);
        Ok(())
    }
}
