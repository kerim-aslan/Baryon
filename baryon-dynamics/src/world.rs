use crate::body::BodyRecord;
use crate::collision_system::{
    apply_ccd_pass, step_collision_detection, sync_dirty_entities, update_broadphase,
};
use crate::hierarchy::step_hierarchy;
use crate::integrator::{integrate_positions, integrate_velocities};
use crate::island::{update_sleep, IslandBuilder};
use crate::joint::{Joint, JointBreakEvent, JointKind};
use crate::snapshot::WorldSnapshot;
use crate::solver::solve_islands;
use crate::BodyDesc;
use baryon_collision::{
    CollisionEvent, ContactManifold, DynamicBvh, NarrowPhase, Ray, RaycastHit, Shape, SweepHit,
};
use baryon_core::{
    try_normalize_vec3, BodyHandle, BodyPairKey, BodyType, CollisionFilter, JointHandle, Linkage,
    LockAxis, PhysicsError, Pose, SimulationSettings,
};
use glam::{Mat3, Quat, Vec3};
use slotmap::{SecondaryMap, SlotMap};
use std::collections::BTreeMap;
use std::f32::consts::PI;
use std::time::Instant;

/// Profiling breakdown of the last `PhysicsWorld::step`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepProfile {
    pub integrator_ms: f64,
    pub ccd_ms: f64,
    pub broadphase_ms: f64,
    pub narrowphase_ms: f64,
    pub island_ms: f64,
    pub solver_ms: f64,
    pub total_ms: f64,
    pub island_count: usize,
    pub manifold_count: usize,
    pub contact_count: usize,
    pub broadphase_pair_count: usize,
}

/// Top-level Baryon physics simulation world.
#[derive(Debug, Clone)]
pub struct PhysicsWorld {
    bodies: SlotMap<BodyHandle, BodyRecord>,
    joints: SlotMap<JointHandle, Joint>,
    body_to_joints: SecondaryMap<BodyHandle, Vec<JointHandle>>,
    bvh: DynamicBvh<BodyHandle>,
    manifolds: BTreeMap<BodyPairKey, ContactManifold>,
    island_builder: IslandBuilder,
    settings: SimulationSettings,
    acceleration_field: Vec3,
    accumulator: f32,
    max_body_capacity: Option<usize>,
    last_collision_events: Vec<CollisionEvent>,
    last_joint_break_events: Vec<JointBreakEvent>,
    last_step_profile: StepProfile,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicsWorld {
    #[must_use]
    pub fn new() -> Self {
        Self {
            bodies: SlotMap::with_key(),
            joints: SlotMap::with_key(),
            body_to_joints: SecondaryMap::new(),
            bvh: DynamicBvh::new(),
            manifolds: BTreeMap::new(),
            island_builder: IslandBuilder::new(),
            settings: SimulationSettings::default(),
            acceleration_field: Vec3::ZERO,
            accumulator: 0.0,
            max_body_capacity: None,
            last_collision_events: Vec::new(),
            last_joint_break_events: Vec::new(),
            last_step_profile: StepProfile::default(),
        }
    }

    #[must_use]
    pub fn settings(&self) -> &SimulationSettings {
        &self.settings
    }

    pub fn set_settings(&mut self, mut settings: SimulationSettings) {
        settings.fixed_time_step = settings.fixed_time_step.max(1e-5);
        settings.max_sub_steps = settings.max_sub_steps.max(1);
        settings.substep_count = settings.substep_count.max(1);
        self.settings = settings;
    }

    pub fn set_acceleration_field(&mut self, acceleration: Vec3) {
        if acceleration.is_finite() {
            self.acceleration_field = acceleration;
        }
    }

    #[must_use]
    pub fn acceleration_field(&self) -> Vec3 {
        self.acceleration_field
    }

    pub fn set_max_body_capacity(&mut self, cap: Option<usize>) {
        self.max_body_capacity = cap;
    }

    #[must_use]
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.joints.len()
    }

    #[must_use]
    pub fn is_body_alive(&self, handle: BodyHandle) -> bool {
        self.bodies.contains_key(handle)
    }

    #[must_use]
    pub fn last_step_profile(&self) -> &StepProfile {
        &self.last_step_profile
    }

    #[must_use]
    pub fn last_collision_events(&self) -> &[CollisionEvent] {
        &self.last_collision_events
    }

    #[must_use]
    pub fn last_joint_break_events(&self) -> &[JointBreakEvent] {
        &self.last_joint_break_events
    }

    #[must_use]
    pub fn bvh_update_leaf_calls(&self) -> u64 {
        self.bvh.update_leaf_calls()
    }

    /// Clears all bodies, joints, manifolds, and BVH nodes while preserving settings.
    pub fn clear(&mut self) {
        self.bodies.clear();
        self.joints.clear();
        self.body_to_joints.clear();
        self.bvh.clear();
        self.manifolds.clear();
        self.accumulator = 0.0;
        self.last_collision_events.clear();
        self.last_joint_break_events.clear();
        self.last_step_profile = StepProfile::default();
    }

    pub fn iter_bodies(&self) -> impl Iterator<Item = (BodyHandle, &BodyRecord)> {
        self.bodies.iter()
    }

    pub fn iter_joints(&self) -> impl Iterator<Item = (JointHandle, &Joint)> {
        self.joints.iter()
    }

    #[must_use]
    pub fn manifolds(&self) -> &BTreeMap<BodyPairKey, ContactManifold> {
        &self.manifolds
    }

    // ==================== Body Creation & Destruction ====================

    pub fn create_body(&mut self, pose: Pose, shape: Shape) -> Result<BodyHandle, PhysicsError> {
        self.create_body_desc(BodyDesc {
            pose,
            shape,
            ..Default::default()
        })
    }

    pub fn create_body_desc(&mut self, desc: BodyDesc) -> Result<BodyHandle, PhysicsError> {
        if let Some(cap) = self.max_body_capacity {
            if self.bodies.len() >= cap {
                return Err(PhysicsError::CapacityExceeded);
            }
        }
        let mut record = BodyRecord::from_desc(desc)?;
        let world_aabb = record.collider.world_aabb(&record.pose);
        let handle = self.bodies.insert_with_key(|k| {
            record.collider.tree_node = Some(self.bvh.insert_leaf(k, &world_aabb));
            record
        });
        self.body_to_joints.insert(handle, Vec::new());
        Ok(handle)
    }

    /// Destroys a body, wakes overlapping/connected neighbors, removes manifolds and joints in O(deg).
    pub fn destroy_body(&mut self, handle: BodyHandle) -> Result<(), PhysicsError> {
        let Some(body) = self.bodies.get(handle) else {
            return Err(PhysicsError::BodyNotFound);
        };

        let mut to_wake: Vec<BodyHandle> = Vec::new();
        if let Some(node_idx) = body.collider.tree_node {
            if let Some(aabb) = self.bvh.node_aabb(node_idx) {
                let query = aabb.expanded(Vec3::splat(0.05));
                self.bvh.query_aabb(&query, |other| {
                    if other != handle {
                        to_wake.push(other);
                    }
                });
            }
        }

        for m in self.manifolds.values() {
            if m.body_a == handle {
                to_wake.push(m.body_b);
            } else if m.body_b == handle {
                to_wake.push(m.body_a);
            }
        }
        self.manifolds
            .retain(|_, m| m.body_a != handle && m.body_b != handle);

        if let Some(attached_joints) = self.body_to_joints.remove(handle) {
            for jh in attached_joints {
                if let Some(joint) = self.joints.remove(jh) {
                    let other = if joint.common.body_a == handle {
                        joint.common.body_b
                    } else {
                        joint.common.body_a
                    };
                    to_wake.push(other);
                    if let Some(list) = self.body_to_joints.get_mut(other) {
                        list.retain(|&x| x != jh);
                    }
                }
            }
        }

        if let Some(node_idx) = body.collider.tree_node {
            self.bvh.remove_leaf(node_idx);
        }
        self.bodies.remove(handle);

        for wh in to_wake {
            if let Some(b) = self.bodies.get_mut(wh) {
                b.wake();
            }
        }
        Ok(())
    }

    // ==================== Body Accessors & Mutators ====================

    fn body(&self, handle: BodyHandle) -> Result<&BodyRecord, PhysicsError> {
        self.bodies.get(handle).ok_or(PhysicsError::BodyNotFound)
    }

    fn body_mut(&mut self, handle: BodyHandle) -> Result<&mut BodyRecord, PhysicsError> {
        self.bodies.get_mut(handle).ok_or(PhysicsError::BodyNotFound)
    }

    pub fn body_pose(&self, handle: BodyHandle) -> Result<Pose, PhysicsError> {
        Ok(self.body(handle)?.pose)
    }

    pub fn body_position(&self, handle: BodyHandle) -> Result<Vec3, PhysicsError> {
        Ok(self.body(handle)?.pose.position)
    }

    pub fn body_orientation(&self, handle: BodyHandle) -> Result<Quat, PhysicsError> {
        Ok(self.body(handle)?.pose.orientation)
    }

    pub fn set_body_position(&mut self, handle: BodyHandle, pos: Vec3) -> Result<(), PhysicsError> {
        if !pos.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite position"));
        }
        let b = self.body_mut(handle)?;
        b.pose.position = pos;
        b.collider.aabb_dirty = true;
        b.wake();
        Ok(())
    }

    pub fn set_body_orientation(
        &mut self,
        handle: BodyHandle,
        orientation: Quat,
    ) -> Result<(), PhysicsError> {
        if !orientation.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite orientation"));
        }
        self.body_mut(handle)?.set_orientation(orientation);
        Ok(())
    }

    pub fn set_body_pose(&mut self, handle: BodyHandle, pose: Pose) -> Result<(), PhysicsError> {
        if !pose.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite pose"));
        }
        let b = self.body_mut(handle)?;
        b.pose = Pose::new(pose.position, pose.orientation);
        b.collider.aabb_dirty = true;
        b.wake();
        b.update_world_inertia();
        Ok(())
    }

    pub fn body_linear_velocity(&self, handle: BodyHandle) -> Result<Vec3, PhysicsError> {
        Ok(self.body(handle)?.motion.linear_velocity)
    }

    pub fn body_angular_velocity(&self, handle: BodyHandle) -> Result<Vec3, PhysicsError> {
        Ok(self.body(handle)?.motion.angular_velocity)
    }

    pub fn set_body_linear_velocity(
        &mut self,
        handle: BodyHandle,
        vel: Vec3,
    ) -> Result<(), PhysicsError> {
        if !vel.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite velocity"));
        }
        let b = self.body_mut(handle)?;
        b.motion.linear_velocity = vel;
        b.wake();
        Ok(())
    }

    pub fn set_body_angular_velocity(
        &mut self,
        handle: BodyHandle,
        vel: Vec3,
    ) -> Result<(), PhysicsError> {
        if !vel.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite angular velocity"));
        }
        let b = self.body_mut(handle)?;
        b.motion.angular_velocity = vel;
        b.wake();
        Ok(())
    }

    pub fn apply_force(&mut self, handle: BodyHandle, force: Vec3) -> Result<(), PhysicsError> {
        if !force.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite force"));
        }
        let b = self.body_mut(handle)?;
        b.motion.external_force += force;
        b.wake();
        Ok(())
    }

    pub fn apply_torque(&mut self, handle: BodyHandle, torque: Vec3) -> Result<(), PhysicsError> {
        if !torque.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite torque"));
        }
        let b = self.body_mut(handle)?;
        b.motion.external_torque += torque;
        b.wake();
        Ok(())
    }

    pub fn apply_linear_impulse(
        &mut self,
        handle: BodyHandle,
        impulse: Vec3,
    ) -> Result<(), PhysicsError> {
        if !impulse.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite impulse"));
        }
        let b = self.body_mut(handle)?;
        b.motion.linear_velocity += impulse * b.mass_props.inverse_mass;
        b.wake();
        Ok(())
    }

    pub fn apply_angular_impulse(
        &mut self,
        handle: BodyHandle,
        impulse: Vec3,
    ) -> Result<(), PhysicsError> {
        if !impulse.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite angular impulse"));
        }
        let b = self.body_mut(handle)?;
        b.motion.angular_velocity += b.mass_props.inverse_inertia_tensor * impulse;
        b.wake();
        Ok(())
    }

    /// Applies a world-space force at a world-space point, producing both linear force and torque.
    pub fn apply_force_at_point(
        &mut self,
        handle: BodyHandle,
        force: Vec3,
        world_point: Vec3,
    ) -> Result<(), PhysicsError> {
        if !force.is_finite() || !world_point.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite force or point"));
        }
        let b = self.body_mut(handle)?;
        let r = world_point - b.pose.position;
        b.motion.external_force += force;
        b.motion.external_torque += r.cross(force);
        b.wake();
        Ok(())
    }

    /// Applies an instantaneous world-space impulse at a world-space point.
    pub fn apply_impulse_at_point(
        &mut self,
        handle: BodyHandle,
        impulse: Vec3,
        world_point: Vec3,
    ) -> Result<(), PhysicsError> {
        if !impulse.is_finite() || !world_point.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite impulse or point"));
        }
        let b = self.body_mut(handle)?;
        let r = world_point - b.pose.position;
        b.motion.linear_velocity += impulse * b.mass_props.inverse_mass;
        b.motion.angular_velocity += b.mass_props.inverse_inertia_tensor * r.cross(impulse);
        b.wake();
        Ok(())
    }

    /// Moves a kinematic body toward `target_pose` over `dt` by setting its linear and angular
    /// velocities so dynamic bodies receive physically accurate contact momentum transfer.
    pub fn move_kinematic_to(
        &mut self,
        handle: BodyHandle,
        target_pose: Pose,
        dt: f32,
    ) -> Result<(), PhysicsError> {
        if !target_pose.is_finite() || !dt.is_finite() || dt <= 1e-6 {
            return Err(PhysicsError::InvalidValue("invalid kinematic target or dt"));
        }
        let b = self.body_mut(handle)?;
        if b.state.body_type != BodyType::Kinematic {
            return Err(PhysicsError::InvalidValue("body is not kinematic"));
        }
        let inv_dt = 1.0 / dt;
        b.motion.linear_velocity = (target_pose.position - b.pose.position) * inv_dt;
        let mut dq = target_pose.orientation * b.pose.orientation.conjugate();
        if dq.w < 0.0 {
            dq = -dq;
        }
        let (axis, angle) = dq.to_axis_angle();
        b.motion.angular_velocity = if angle.is_finite() && angle.abs() > 1e-6 {
            axis * (angle * inv_dt)
        } else {
            Vec3::ZERO
        };
        Ok(())
    }

    pub fn set_body_type(
        &mut self,
        handle: BodyHandle,
        body_type: BodyType,
    ) -> Result<(), PhysicsError> {
        self.body_mut(handle)?.set_body_type(body_type);
        Ok(())
    }

    pub fn set_body_mass(&mut self, handle: BodyHandle, mass: f32) -> Result<(), PhysicsError> {
        self.body_mut(handle)?.set_mass(mass)
    }

    pub fn set_body_local_inertia(
        &mut self,
        handle: BodyHandle,
        inertia: Mat3,
    ) -> Result<(), PhysicsError> {
        let b = self.body_mut(handle)?;
        b.mass_props.set_local_inertia(inertia)?;
        b.update_world_inertia();
        Ok(())
    }

    pub fn set_body_material(
        &mut self,
        handle: BodyHandle,
        friction: f32,
        restitution: f32,
    ) -> Result<(), PhysicsError> {
        if !friction.is_finite() || !restitution.is_finite() || friction < 0.0 {
            return Err(PhysicsError::InvalidValue("invalid material parameters"));
        }
        let b = self.body_mut(handle)?;
        b.material.friction = friction;
        b.material.restitution = restitution.clamp(0.0, 1.0);
        Ok(())
    }

    pub fn set_body_damping(
        &mut self,
        handle: BodyHandle,
        linear: f32,
        angular: f32,
    ) -> Result<(), PhysicsError> {
        if !linear.is_finite() || !angular.is_finite() || linear < 0.0 || angular < 0.0 {
            return Err(PhysicsError::InvalidValue("invalid damping values"));
        }
        let b = self.body_mut(handle)?;
        b.motion.linear_damping = linear;
        b.motion.angular_damping = angular;
        Ok(())
    }

    pub fn set_body_gravity_scale(
        &mut self,
        handle: BodyHandle,
        scale: f32,
    ) -> Result<(), PhysicsError> {
        if !scale.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite gravity scale"));
        }
        self.body_mut(handle)?.motion.gravity_scale = scale;
        Ok(())
    }

    pub fn set_body_ccd(&mut self, handle: BodyHandle, enabled: bool) -> Result<(), PhysicsError> {
        self.body_mut(handle)?.state.use_ccd = enabled;
        Ok(())
    }

    pub fn set_body_speculative_contacts(
        &mut self,
        handle: BodyHandle,
        enabled: bool,
    ) -> Result<(), PhysicsError> {
        self.body_mut(handle)?.state.use_speculative_contacts = enabled;
        Ok(())
    }

    pub fn set_body_gyroscopic_torque(
        &mut self,
        handle: BodyHandle,
        enabled: bool,
    ) -> Result<(), PhysicsError> {
        self.body_mut(handle)?.state.use_gyroscopic_torque = enabled;
        Ok(())
    }

    pub fn set_body_locked_axes(
        &mut self,
        handle: BodyHandle,
        locked: LockAxis,
    ) -> Result<(), PhysicsError> {
        let b = self.body_mut(handle)?;
        b.state.locked_axes = locked;
        b.update_world_inertia();
        Ok(())
    }

    pub fn set_body_filter(
        &mut self,
        handle: BodyHandle,
        filter: CollisionFilter,
    ) -> Result<(), PhysicsError> {
        self.body_mut(handle)?.collider.filter = filter;
        Ok(())
    }

    pub fn set_body_trigger(
        &mut self,
        handle: BodyHandle,
        is_trigger: bool,
    ) -> Result<(), PhysicsError> {
        self.body_mut(handle)?.collider.is_trigger = is_trigger;
        Ok(())
    }

    pub fn is_body_sleeping(&self, handle: BodyHandle) -> Result<bool, PhysicsError> {
        Ok(self.body(handle)?.state.is_sleeping)
    }

    pub fn set_body_parent(
        &mut self,
        child: BodyHandle,
        parent: Option<BodyHandle>,
        local_position: Vec3,
        local_orientation: Quat,
    ) -> Result<(), PhysicsError> {
        if !self.is_body_alive(child) {
            return Err(PhysicsError::BodyNotFound);
        }
        if let Some(p) = parent {
            if !self.is_body_alive(p) {
                return Err(PhysicsError::BodyNotFound);
            }
            if p == child {
                return Err(PhysicsError::CycleDetected);
            }
            let mut cursor = Some(p);
            let mut steps = 0usize;
            while let Some(cur) = cursor {
                if cur == child || steps > self.bodies.len() {
                    return Err(PhysicsError::CycleDetected);
                }
                cursor = self
                    .bodies
                    .get(cur)
                    .and_then(|b| b.linkage)
                    .and_then(|l| l.parent);
                steps += 1;
            }
        }
        let b = self.body_mut(child)?;
        b.linkage = Some(Linkage {
            parent,
            local_position,
            local_orientation,
        });
        Ok(())
    }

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
        if let Some(list) = self.body_to_joints.get_mut(joint.common.body_a) {
            list.retain(|&x| x != handle);
        }
        if let Some(list) = self.body_to_joints.get_mut(joint.common.body_b) {
            list.retain(|&x| x != handle);
        }
        if let Some(a) = self.bodies.get_mut(joint.common.body_a) {
            a.wake();
        }
        if let Some(b) = self.bodies.get_mut(joint.common.body_b) {
            b.wake();
        }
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
        let j = self.joint_mut(handle)?;
        if let JointKind::Spring {
            stiffness, damping, ..
        } = &mut j.kind
        {
            let omega = 2.0 * PI * frequency_hz;
            *stiffness = effective_mass * omega * omega;
            *damping = 2.0 * effective_mass * damping_ratio * omega;
            Ok(())
        } else {
            Err(PhysicsError::InvalidValue("joint is not a spring"))
        }
    }

    // ==================== Simulation Stepping ====================

    pub fn step(&mut self, delta_time: f32) {
        if !delta_time.is_finite() || delta_time <= 0.0 {
            return;
        }
        self.last_collision_events.clear();
        self.last_joint_break_events.clear();
        self.accumulator += delta_time;

        let fixed_dt = self.settings.fixed_time_step;
        if self.accumulator < fixed_dt {
            return;
        }
        let t_step_start = Instant::now();
        self.last_step_profile = StepProfile::default();
        let mut sub_steps_left = self.settings.max_sub_steps;

        while self.accumulator >= fixed_dt && sub_steps_left > 0 {
            sub_steps_left -= 1;
            let num_sub = if self.settings.enable_substepping && self.settings.substep_count > 1 {
                self.settings.substep_count
            } else {
                1
            };
            let sub_dt = fixed_dt / (num_sub as f32);

            for sub in 0..num_sub {
                let mut ordered_handles: Vec<BodyHandle> = self.bodies.keys().collect();
                ordered_handles.sort_unstable();
                let mut joint_handles: Vec<JointHandle> = self.joints.keys().collect();
                joint_handles.sort_unstable();

                // 1. Velocity integration.
                let t0 = Instant::now();
                integrate_velocities(
                    &mut self.bodies,
                    &ordered_handles,
                    self.acceleration_field,
                    self.settings.enable_gyroscopic_torque,
                    sub_dt,
                    self.settings.thread_count,
                );
                self.last_step_profile.integrator_ms += t0.elapsed().as_secs_f64() * 1000.0;

                // 1b. Continuous collision detection.
                let t_ccd0 = Instant::now();
                sync_dirty_entities(&mut self.bodies, &ordered_handles, &mut self.bvh);
                apply_ccd_pass(
                    &mut self.bodies,
                    &ordered_handles,
                    &self.bvh,
                    self.acceleration_field,
                    sub_dt,
                );
                self.last_step_profile.ccd_ms += t_ccd0.elapsed().as_secs_f64() * 1000.0;

                // 2. Broadphase update & candidate pair collection.
                let t_bp0 = Instant::now();
                let expansion = self.settings.broad_phase_velocity_expansion.max(sub_dt);
                let mut pairs =
                    update_broadphase(&mut self.bodies, &ordered_handles, &mut self.bvh, expansion);
                // Filter out pairs linked by an active non-broken joint with `collide_connected == false`.
                if !self.joints.is_empty() {
                    pairs.retain(|pair| {
                        let Some(jlist) = self.body_to_joints.get(pair.0) else {
                            return true;
                        };
                        for &jh in jlist {
                            if let Some(j) = self.joints.get(jh) {
                                if j.common.is_enabled
                                    && !j.common.is_broken
                                    && !j.common.collide_connected
                                    && ((j.common.body_a == pair.0 && j.common.body_b == pair.1)
                                        || (j.common.body_a == pair.1 && j.common.body_b == pair.0))
                                {
                                    return false;
                                }
                            }
                        }
                        true
                    });
                }
                self.last_step_profile.broadphase_ms += t_bp0.elapsed().as_secs_f64() * 1000.0;
                self.last_step_profile.broadphase_pair_count = pairs.len();

                // 3. Narrowphase & manifold lifecycle.
                let t_np0 = Instant::now();
                let (new_manifolds, col_events) = step_collision_detection(
                    &mut self.bodies,
                    &pairs,
                    &self.manifolds,
                    sub_dt,
                    self.settings.enable_speculative_contacts,
                    self.settings.max_speculative_distance,
                    self.settings.thread_count,
                );
                self.manifolds = new_manifolds;
                self.last_collision_events.extend(col_events);
                self.last_step_profile.narrowphase_ms += t_np0.elapsed().as_secs_f64() * 1000.0;

                // 4. Island construction.
                let t_isl0 = Instant::now();
                let dynamic_handles: Vec<BodyHandle> = ordered_handles
                    .iter()
                    .copied()
                    .filter(|&h| {
                        self.bodies
                            .get(h)
                            .is_some_and(|b| b.state.body_type == BodyType::Dynamic)
                    })
                    .collect();
                let islands = self.island_builder.build_islands(
                    &mut self.bodies,
                    &dynamic_handles,
                    &self.manifolds,
                    &self.joints,
                    &joint_handles,
                );
                self.last_step_profile.island_ms += t_isl0.elapsed().as_secs_f64() * 1000.0;
                self.last_step_profile.island_count = islands.len();

                // 5. Sequential impulses solver.
                let t_sol0 = Instant::now();
                let break_events = solve_islands(
                    &mut self.bodies,
                    &islands,
                    &mut self.manifolds,
                    &mut self.joints,
                    &joint_handles,
                    sub_dt,
                    self.settings.velocity_iterations,
                    self.settings.position_iterations,
                    self.settings.thread_count,
                );
                self.last_joint_break_events.extend(break_events);
                self.last_step_profile.solver_ms += t_sol0.elapsed().as_secs_f64() * 1000.0;

                // 6. Position integration.
                let t_pos0 = Instant::now();
                integrate_positions(
                    &mut self.bodies,
                    &ordered_handles,
                    sub_dt,
                    self.settings.thread_count,
                );
                self.last_step_profile.integrator_ms += t_pos0.elapsed().as_secs_f64() * 1000.0;

                // 6b. Sleep state update.
                if self.settings.enable_sleeping && sub == num_sub - 1 {
                    update_sleep(
                        &mut self.bodies,
                        &islands,
                        fixed_dt,
                        self.settings.sleep_linear_threshold,
                        self.settings.sleep_angular_threshold,
                        self.settings.time_to_sleep,
                    );
                }

                // 7. Parent-child hierarchy propagation.
                step_hierarchy(&mut self.bodies, &ordered_handles);
            }

            self.accumulator -= fixed_dt;
        }

        if sub_steps_left == 0 {
            self.accumulator = 0.0;
        }

        self.last_step_profile.manifold_count = self.manifolds.len();
        self.last_step_profile.contact_count =
            self.manifolds.values().map(|m| m.contact_count).sum();
        self.last_step_profile.total_ms = t_step_start.elapsed().as_secs_f64() * 1000.0;
    }

    // ==================== Spatial Queries & Snapshots ====================

    fn sync_dirty_before_query(&mut self) {
        let mut handles: Vec<BodyHandle> = self.bodies.keys().collect();
        handles.sort_unstable();
        sync_dirty_entities(&mut self.bodies, &handles, &mut self.bvh);
    }

    pub fn raycast(
        &mut self,
        origin: Vec3,
        direction: Vec3,
        max_dist: f32,
        layer_mask: u32,
    ) -> Option<RaycastHit> {
        self.sync_dirty_before_query();
        if layer_mask == 0 {
            return None;
        }
        let ray = Ray::try_new(origin, direction, max_dist)?;
        let mut best: Option<RaycastHit> = None;
        self.bvh.query_ray(&ray, |handle| {
            let Some(body) = self.bodies.get(handle) else {
                return;
            };
            if (body.collider.filter.layer & layer_mask) == 0 {
                return;
            }
            if let Some(mut hit) = NarrowPhase::raycast(&body.collider.shape, &body.pose, &ray) {
                if best.is_none_or(|b| hit.distance < b.distance) {
                    hit.body = Some(handle);
                    best = Some(hit);
                }
            }
        });
        best
    }

    pub fn raycast_all(
        &mut self,
        origin: Vec3,
        direction: Vec3,
        max_dist: f32,
        layer_mask: u32,
    ) -> Vec<RaycastHit> {
        self.sync_dirty_before_query();
        let mut hits = Vec::new();
        if layer_mask == 0 {
            return hits;
        }
        let Some(ray) = Ray::try_new(origin, direction, max_dist) else {
            return hits;
        };
        self.bvh.query_ray(&ray, |handle| {
            let Some(body) = self.bodies.get(handle) else {
                return;
            };
            if (body.collider.filter.layer & layer_mask) == 0 {
                return;
            }
            if let Some(mut hit) = NarrowPhase::raycast(&body.collider.shape, &body.pose, &ray) {
                if hit.distance <= max_dist {
                    hit.body = Some(handle);
                    hits.push(hit);
                }
            }
        });
        hits.sort_by(|a, b| {
            if (a.distance - b.distance).abs() < 1e-6 {
                a.body.cmp(&b.body)
            } else {
                a.distance.total_cmp(&b.distance)
            }
        });
        hits
    }

    pub fn overlap_shape(
        &mut self,
        shape: &Shape,
        pose: &Pose,
        layer_mask: u32,
    ) -> Vec<BodyHandle> {
        self.sync_dirty_before_query();
        let mut out = Vec::new();
        if layer_mask == 0 {
            return out;
        }
        let query_aabb = shape.compute_local_aabb().transform_by_pose(pose);
        self.bvh.query_aabb(&query_aabb, |handle| {
            let Some(body) = self.bodies.get(handle) else {
                return;
            };
            if (body.collider.filter.layer & layer_mask) == 0 {
                return;
            }
            if NarrowPhase::test_overlap(shape, pose, &body.collider.shape, &body.pose) {
                out.push(handle);
            }
        });
        out.sort_unstable();
        out
    }

    pub fn overlap_sphere(
        &mut self,
        center: Vec3,
        radius: f32,
        layer_mask: u32,
    ) -> Vec<BodyHandle> {
        if !radius.is_finite() || radius <= 0.0 {
            return Vec::new();
        }
        self.overlap_shape(&Shape::Sphere { radius }, &Pose::from_position(center), layer_mask)
    }

    pub fn overlap_box(
        &mut self,
        center: Vec3,
        half_extents: Vec3,
        orientation: Quat,
        layer_mask: u32,
    ) -> Vec<BodyHandle> {
        if !half_extents.is_finite()
            || (half_extents.x <= 0.0 && half_extents.y <= 0.0 && half_extents.z <= 0.0)
        {
            return Vec::new();
        }
        self.overlap_shape(
            &Shape::Box { half_extents },
            &Pose::new(center, orientation),
            layer_mask,
        )
    }

    pub fn sweep_shape(
        &mut self,
        shape: &Shape,
        start_pose: &Pose,
        direction: Vec3,
        max_distance: f32,
        layer_mask: u32,
    ) -> Option<SweepHit> {
        self.sync_dirty_before_query();
        if !max_distance.is_finite() || max_distance <= 0.0 || layer_mask == 0 {
            return None;
        }
        let dir = try_normalize_vec3(direction)?;
        let local_aabb = shape.compute_local_aabb();
        let start_aabb = local_aabb.transform_by_pose(start_pose);
        let end_pose = Pose::new(start_pose.position + dir * max_distance, start_pose.orientation);
        let end_aabb = local_aabb.transform_by_pose(&end_pose);
        let swept_aabb = start_aabb.merged(&end_aabb).expanded(Vec3::splat(0.05));

        let mut closest_dist = max_distance;
        let mut best: Option<SweepHit> = None;

        self.bvh.query_aabb(&swept_aabb, |handle| {
            let Some(body) = self.bodies.get(handle) else {
                return;
            };
            if (body.collider.filter.layer & layer_mask) == 0 {
                return;
            }
            if let Some(mut hit) = NarrowPhase::sweep_shape(
                shape,
                start_pose,
                dir,
                closest_dist,
                &body.collider.shape,
                &body.pose,
            ) {
                if hit.distance < closest_dist {
                    closest_dist = hit.distance;
                    hit.body = Some(handle);
                    hit.fraction = (hit.distance / max_distance).clamp(0.0, 1.0);
                    best = Some(hit);
                }
            }
        });
        best
    }

    pub fn sweep_sphere(
        &mut self,
        center: Vec3,
        radius: f32,
        direction: Vec3,
        max_distance: f32,
        layer_mask: u32,
    ) -> Option<SweepHit> {
        if !radius.is_finite() || radius <= 0.0 {
            return None;
        }
        self.sweep_shape(
            &Shape::Sphere { radius },
            &Pose::from_position(center),
            direction,
            max_distance,
            layer_mask,
        )
    }

    pub fn sweep_box(
        &mut self,
        center: Vec3,
        half_extents: Vec3,
        orientation: Quat,
        direction: Vec3,
        max_distance: f32,
        layer_mask: u32,
    ) -> Option<SweepHit> {
        if !half_extents.is_finite()
            || (half_extents.x <= 0.0 && half_extents.y <= 0.0 && half_extents.z <= 0.0)
        {
            return None;
        }
        self.sweep_shape(
            &Shape::Box { half_extents },
            &Pose::new(center, orientation),
            direction,
            max_distance,
            layer_mask,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sweep_capsule(
        &mut self,
        center: Vec3,
        radius: f32,
        height: f32,
        orientation: Quat,
        direction: Vec3,
        max_distance: f32,
        layer_mask: u32,
    ) -> Option<SweepHit> {
        if !radius.is_finite() || !height.is_finite() || radius <= 0.0 || height < 0.0 {
            return None;
        }
        self.sweep_shape(
            &Shape::Capsule { radius, height },
            &Pose::new(center, orientation),
            direction,
            max_distance,
            layer_mask,
        )
    }

    #[must_use]
    pub fn contacts_for_body(&self, handle: BodyHandle) -> Vec<&ContactManifold> {
        self.manifolds
            .values()
            .filter(|m| m.body_a == handle || m.body_b == handle)
            .collect()
    }

    #[must_use]
    pub fn save_snapshot(&self) -> WorldSnapshot {
        WorldSnapshot {
            bodies: self.bodies.clone(),
            joints: self.joints.clone(),
            body_to_joints: self.body_to_joints.clone(),
            bvh: self.bvh.clone(),
            manifolds: self.manifolds.clone(),
            settings: self.settings.clone(),
            acceleration_field: self.acceleration_field,
            accumulator: self.accumulator,
            max_body_capacity: self.max_body_capacity,
        }
    }

    pub fn load_snapshot(&mut self, snapshot: &WorldSnapshot) {
        self.bodies = snapshot.bodies.clone();
        self.joints = snapshot.joints.clone();
        self.body_to_joints = snapshot.body_to_joints.clone();
        self.bvh = snapshot.bvh.clone();
        self.manifolds = snapshot.manifolds.clone();
        self.settings = snapshot.settings.clone();
        self.acceleration_field = snapshot.acceleration_field;
        self.accumulator = snapshot.accumulator;
        self.max_body_capacity = snapshot.max_body_capacity;
        self.last_collision_events.clear();
        self.last_joint_break_events.clear();
    }
}
