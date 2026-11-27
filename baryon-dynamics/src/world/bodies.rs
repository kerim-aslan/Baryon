use super::PhysicsWorld;
use crate::body::{wake_state, BodyRecord, ColliderState};
use crate::BodyDesc;
use baryon_collision::Shape;
use baryon_core::{
    BodyHandle, BodyState, BodyType, CollisionFilter, Linkage, LockAxis, MassProps, Material,
    Motion, PhysicsError, Pose,
};
use baryon_ecs::Entity;
use glam::{Mat3, Quat, Vec3};
use std::collections::BTreeSet;

impl PhysicsWorld {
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
            if self.handle_to_entity.len() >= cap {
                return Err(PhysicsError::CapacityExceeded);
            }
        }
        self.invalidate_body_cache();
        let record = BodyRecord::from_desc(desc)?;
        let world_aabb = record.collider.world_aabb(&record.pose);
        let entity = self.ecs.spawn();
        let mut tree_node = None;
        let handle = self.handle_to_entity.insert_with_key(|k| {
            tree_node = Some(self.bvh.insert_leaf(k, &world_aabb));
            entity
        });
        let mut collider = record.collider;
        collider.tree_node = tree_node;

        let _ = self.ecs.insert(entity, handle);
        let _ = self.ecs.insert(entity, record.pose);
        let _ = self.ecs.insert(entity, record.motion);
        let _ = self.ecs.insert(entity, record.mass_props);
        let _ = self.ecs.insert(entity, record.material);
        let _ = self.ecs.insert(entity, record.state);
        let _ = self.ecs.insert(entity, collider);

        self.body_to_joints.insert(handle, Vec::new());
        Ok(handle)
    }

    /// Destroys a body, wakes overlapping/connected neighbors, removes manifolds and joints in O(deg).
    pub fn destroy_body(&mut self, handle: BodyHandle) -> Result<(), PhysicsError> {
        let Some(&entity) = self.handle_to_entity.get(handle) else {
            return Err(PhysicsError::BodyNotFound);
        };
        self.invalidate_body_cache();

        let tree_node = self
            .ecs
            .get::<ColliderState>(entity)
            .and_then(|c| c.tree_node);

        let mut to_wake: Vec<BodyHandle> = Vec::new();
        if let Some(node_idx) = tree_node {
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

        if let Some(node_idx) = tree_node {
            self.bvh.remove_leaf(node_idx);
        }
        self.handle_to_entity.remove(handle);
        self.ecs.despawn(entity);

        self.wake_dynamic_island_from_seeds(to_wake);
        Ok(())
    }

    pub(super) fn wake_body(&mut self, handle: BodyHandle) {
        if let Some(&entity) = self.handle_to_entity.get(handle) {
            if let Some(state) = self.ecs.get_mut::<BodyState>(entity) {
                wake_state(state);
            }
        }
    }

    fn wake_dynamic_island_from_seeds(&mut self, seeds: Vec<BodyHandle>) {
        let mut visited = BTreeSet::new();
        let mut queue = Vec::new();
        {
            let Some(states) = self.ecs.sparse_set::<BodyState>() else {
                return;
            };
            for h in seeds {
                if self
                    .handle_to_entity
                    .get(h)
                    .and_then(|&e| states.get(e))
                    .is_some_and(|s| s.body_type == BodyType::Dynamic)
                    && visited.insert(h)
                {
                    queue.push(h);
                }
            }
            let mut head = 0usize;
            while head < queue.len() {
                let curr = queue[head];
                head += 1;
                for m in self.manifolds.values() {
                    if m.is_trigger_pair {
                        continue;
                    }
                    let next = if m.body_a == curr {
                        Some(m.body_b)
                    } else if m.body_b == curr {
                        Some(m.body_a)
                    } else {
                        None
                    };
                    if let Some(nh) = next {
                        if self
                            .handle_to_entity
                            .get(nh)
                            .and_then(|&e| states.get(e))
                            .is_some_and(|s| s.body_type == BodyType::Dynamic)
                            && visited.insert(nh)
                        {
                            queue.push(nh);
                        }
                    }
                }
                if let Some(jlist) = self.body_to_joints.get(curr) {
                    for &jh in jlist {
                        if let Some(j) = self.joints.get(jh) {
                            if !j.common.is_enabled || j.common.is_broken {
                                continue;
                            }
                            let nh = if j.common.body_a == curr {
                                j.common.body_b
                            } else {
                                j.common.body_a
                            };
                            if self
                                .handle_to_entity
                                .get(nh)
                                .and_then(|&e| states.get(e))
                                .is_some_and(|s| s.body_type == BodyType::Dynamic)
                                && visited.insert(nh)
                            {
                                queue.push(nh);
                            }
                        }
                    }
                }
            }
        }
        if let Some(states) = self.ecs.sparse_set_mut::<BodyState>() {
            for h in queue {
                if let Some(&entity) = self.handle_to_entity.get(h) {
                    if let Some(s) = states.get_mut(entity) {
                        wake_state(s);
                    }
                }
            }
        }
    }

    // ==================== Body Accessors & Mutators ====================

    #[inline]
    fn entity_of(&self, handle: BodyHandle) -> Result<Entity, PhysicsError> {
        self.handle_to_entity
            .get(handle)
            .copied()
            .ok_or(PhysicsError::BodyNotFound)
    }

    fn update_entity_world_inertia(&mut self, entity: Entity) {
        let Some(&pose) = self.ecs.get::<Pose>(entity) else {
            return;
        };
        let Some(&state) = self.ecs.get::<BodyState>(entity) else {
            return;
        };
        if let Some(mass_props) = self.ecs.get_mut::<MassProps>(entity) {
            mass_props.update_world_inertia(pose.orientation, state.body_type, state.locked_axes);
        }
    }

    pub fn body_pose(&self, handle: BodyHandle) -> Result<Pose, PhysicsError> {
        let entity = self.entity_of(handle)?;
        self.ecs
            .get::<Pose>(entity)
            .copied()
            .ok_or(PhysicsError::BodyNotFound)
    }

    pub fn body_position(&self, handle: BodyHandle) -> Result<Vec3, PhysicsError> {
        Ok(self.body_pose(handle)?.position)
    }

    pub fn body_orientation(&self, handle: BodyHandle) -> Result<Quat, PhysicsError> {
        Ok(self.body_pose(handle)?.orientation)
    }

    fn sync_single_body_bvh(&mut self, handle: BodyHandle) {
        let Some(&entity) = self.handle_to_entity.get(handle) else {
            return;
        };
        let Some(&pose) = self.ecs.get::<Pose>(entity) else {
            return;
        };
        let Some((old_node, world_aabb)) = self
            .ecs
            .get::<ColliderState>(entity)
            .map(|c| (c.tree_node, c.world_aabb(&pose)))
        else {
            return;
        };
        let mut to_wake: Vec<BodyHandle> = Vec::new();
        if let Some(node_idx) = old_node {
            if let Some(old_aabb) = self.bvh.node_aabb(node_idx) {
                let query = old_aabb.expanded(Vec3::splat(0.05));
                self.bvh.query_aabb(&query, |other| {
                    if other != handle {
                        to_wake.push(other);
                    }
                });
            }
        }
        self.wake_dynamic_island_from_seeds(to_wake);
        let new_node = if let Some(node_idx) = old_node {
            self.bvh.update_leaf(node_idx, &world_aabb)
        } else {
            self.bvh.insert_leaf(handle, &world_aabb)
        };
        if let Some(col) = self.ecs.get_mut::<ColliderState>(entity) {
            col.aabb_dirty = false;
            col.tree_node = Some(new_node);
        }
    }

    pub fn set_body_position(&mut self, handle: BodyHandle, pos: Vec3) -> Result<(), PhysicsError> {
        if !pos.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite position"));
        }
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        self.ecs
            .get_mut::<Pose>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .position = pos;
        if let Some(col) = self.ecs.get_mut::<ColliderState>(entity) {
            col.aabb_dirty = true;
        }
        self.wake_body(handle);
        self.sync_single_body_bvh(handle);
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
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        let pose = self
            .ecs
            .get_mut::<Pose>(entity)
            .ok_or(PhysicsError::BodyNotFound)?;
        *pose = Pose::new(pose.position, orientation);
        if let Some(col) = self.ecs.get_mut::<ColliderState>(entity) {
            col.aabb_dirty = true;
        }
        self.wake_body(handle);
        self.update_entity_world_inertia(entity);
        self.sync_single_body_bvh(handle);
        Ok(())
    }

    pub fn set_body_pose(&mut self, handle: BodyHandle, pose: Pose) -> Result<(), PhysicsError> {
        if !pose.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite pose"));
        }
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        *self
            .ecs
            .get_mut::<Pose>(entity)
            .ok_or(PhysicsError::BodyNotFound)? = Pose::new(pose.position, pose.orientation);
        if let Some(col) = self.ecs.get_mut::<ColliderState>(entity) {
            col.aabb_dirty = true;
        }
        self.wake_body(handle);
        self.update_entity_world_inertia(entity);
        self.sync_single_body_bvh(handle);
        Ok(())
    }

    pub fn body_linear_velocity(&self, handle: BodyHandle) -> Result<Vec3, PhysicsError> {
        let entity = self.entity_of(handle)?;
        self.ecs
            .get::<Motion>(entity)
            .map(|m| m.linear_velocity)
            .ok_or(PhysicsError::BodyNotFound)
    }

    pub fn body_angular_velocity(&self, handle: BodyHandle) -> Result<Vec3, PhysicsError> {
        let entity = self.entity_of(handle)?;
        self.ecs
            .get::<Motion>(entity)
            .map(|m| m.angular_velocity)
            .ok_or(PhysicsError::BodyNotFound)
    }

    pub fn set_body_linear_velocity(
        &mut self,
        handle: BodyHandle,
        vel: Vec3,
    ) -> Result<(), PhysicsError> {
        if !vel.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite velocity"));
        }
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        self.ecs
            .get_mut::<Motion>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .linear_velocity = vel;
        self.wake_body(handle);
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
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        self.ecs
            .get_mut::<Motion>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .angular_velocity = vel;
        self.wake_body(handle);
        Ok(())
    }

    pub fn apply_force(&mut self, handle: BodyHandle, force: Vec3) -> Result<(), PhysicsError> {
        if !force.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite force"));
        }
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        self.ecs
            .get_mut::<Motion>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .external_force += force;
        self.wake_body(handle);
        Ok(())
    }

    pub fn apply_torque(&mut self, handle: BodyHandle, torque: Vec3) -> Result<(), PhysicsError> {
        if !torque.is_finite() {
            return Err(PhysicsError::InvalidValue("non-finite torque"));
        }
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        self.ecs
            .get_mut::<Motion>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .external_torque += torque;
        self.wake_body(handle);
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
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        let inv_mass = self
            .ecs
            .get::<MassProps>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .inverse_mass;
        self.ecs
            .get_mut::<Motion>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .linear_velocity += impulse * inv_mass;
        self.wake_body(handle);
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
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        let inv_inertia = self
            .ecs
            .get::<MassProps>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .inverse_inertia_tensor;
        self.ecs
            .get_mut::<Motion>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .angular_velocity += inv_inertia * impulse;
        self.wake_body(handle);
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
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        let pos = self
            .ecs
            .get::<Pose>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .position;
        let r = world_point - pos;
        let motion = self
            .ecs
            .get_mut::<Motion>(entity)
            .ok_or(PhysicsError::BodyNotFound)?;
        motion.external_force += force;
        motion.external_torque += r.cross(force);
        self.wake_body(handle);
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
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        let pos = self
            .ecs
            .get::<Pose>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .position;
        let mass = *self
            .ecs
            .get::<MassProps>(entity)
            .ok_or(PhysicsError::BodyNotFound)?;
        let r = world_point - pos;
        let motion = self
            .ecs
            .get_mut::<Motion>(entity)
            .ok_or(PhysicsError::BodyNotFound)?;
        motion.linear_velocity += impulse * mass.inverse_mass;
        motion.angular_velocity += mass.inverse_inertia_tensor * r.cross(impulse);
        self.wake_body(handle);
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
        let entity = self.entity_of(handle)?;
        let body_type = self
            .ecs
            .get::<BodyState>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .body_type;
        if body_type != BodyType::Kinematic {
            return Err(PhysicsError::InvalidValue("body is not kinematic"));
        }
        self.invalidate_body_cache();
        let pose = *self
            .ecs
            .get::<Pose>(entity)
            .ok_or(PhysicsError::BodyNotFound)?;
        let inv_dt = 1.0 / dt;
        let mut dq = target_pose.orientation * pose.orientation.conjugate();
        if dq.w < 0.0 {
            dq = -dq;
        }
        let (axis, angle) = dq.to_axis_angle();
        let motion = self
            .ecs
            .get_mut::<Motion>(entity)
            .ok_or(PhysicsError::BodyNotFound)?;
        motion.linear_velocity = (target_pose.position - pose.position) * inv_dt;
        motion.angular_velocity = if angle.is_finite() && angle.abs() > 1e-6 {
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
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        let state = self
            .ecs
            .get_mut::<BodyState>(entity)
            .ok_or(PhysicsError::BodyNotFound)?;
        state.body_type = body_type;
        if body_type != BodyType::Dynamic {
            state.is_sleeping = false;
            state.sleep_timer = 0.0;
            if let Some(motion) = self.ecs.get_mut::<Motion>(entity) {
                motion.linear_velocity = Vec3::ZERO;
                motion.angular_velocity = Vec3::ZERO;
            }
            if let Some(mass) = self.ecs.get_mut::<MassProps>(entity) {
                mass.inverse_mass = 0.0;
                mass.inverse_inertia_tensor = Mat3::ZERO;
            }
        } else {
            if let Some(mass) = self.ecs.get_mut::<MassProps>(entity) {
                mass.inverse_mass = if mass.mass > 0.0 {
                    1.0 / mass.mass
                } else {
                    1.0
                };
            }
            self.update_entity_world_inertia(entity);
        }
        Ok(())
    }

    pub fn set_body_mass(&mut self, handle: BodyHandle, mass: f32) -> Result<(), PhysicsError> {
        if !mass.is_finite() || mass <= 0.0 {
            return Err(PhysicsError::InvalidValue("mass must be positive and finite"));
        }
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        let body_type = self
            .ecs
            .get::<BodyState>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .body_type;
        let mass_props = self
            .ecs
            .get_mut::<MassProps>(entity)
            .ok_or(PhysicsError::BodyNotFound)?;
        let old_mass = mass_props.mass;
        mass_props.mass = mass;
        if body_type == BodyType::Dynamic {
            mass_props.inverse_mass = 1.0 / mass;
        }
        if old_mass > 0.0 {
            let scale = mass / old_mass;
            let scaled_i = mass_props.local_inertia_tensor * scale;
            mass_props.set_local_inertia(scaled_i)?;
        }
        self.wake_body(handle);
        self.update_entity_world_inertia(entity);
        Ok(())
    }

    pub fn set_body_local_inertia(
        &mut self,
        handle: BodyHandle,
        inertia: Mat3,
    ) -> Result<(), PhysicsError> {
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        self.ecs
            .get_mut::<MassProps>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .set_local_inertia(inertia)?;
        self.update_entity_world_inertia(entity);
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
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        let mat = self
            .ecs
            .get_mut::<Material>(entity)
            .ok_or(PhysicsError::BodyNotFound)?;
        mat.friction = friction;
        mat.restitution = restitution.clamp(0.0, 1.0);
        Ok(())
    }

    pub fn set_body_rolling_friction(
        &mut self,
        handle: BodyHandle,
        rolling_friction: f32,
    ) -> Result<(), PhysicsError> {
        if !rolling_friction.is_finite() || rolling_friction < 0.0 {
            return Err(PhysicsError::InvalidValue("invalid rolling friction"));
        }
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        self.ecs
            .get_mut::<Material>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .rolling_friction = rolling_friction;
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
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        let motion = self
            .ecs
            .get_mut::<Motion>(entity)
            .ok_or(PhysicsError::BodyNotFound)?;
        motion.linear_damping = linear;
        motion.angular_damping = angular;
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
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        self.ecs
            .get_mut::<Motion>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .gravity_scale = scale;
        Ok(())
    }

    pub fn set_body_ccd(&mut self, handle: BodyHandle, enabled: bool) -> Result<(), PhysicsError> {
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        self.ecs
            .get_mut::<BodyState>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .use_ccd = enabled;
        Ok(())
    }

    pub fn set_body_speculative_contacts(
        &mut self,
        handle: BodyHandle,
        enabled: bool,
    ) -> Result<(), PhysicsError> {
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        self.ecs
            .get_mut::<BodyState>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .use_speculative_contacts = enabled;
        Ok(())
    }

    pub fn set_body_gyroscopic_torque(
        &mut self,
        handle: BodyHandle,
        enabled: bool,
    ) -> Result<(), PhysicsError> {
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        self.ecs
            .get_mut::<BodyState>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .use_gyroscopic_torque = enabled;
        Ok(())
    }

    pub fn set_body_locked_axes(
        &mut self,
        handle: BodyHandle,
        locked: LockAxis,
    ) -> Result<(), PhysicsError> {
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        self.ecs
            .get_mut::<BodyState>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .locked_axes = locked;
        self.update_entity_world_inertia(entity);
        Ok(())
    }

    pub fn set_body_filter(
        &mut self,
        handle: BodyHandle,
        filter: CollisionFilter,
    ) -> Result<(), PhysicsError> {
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        self.ecs
            .get_mut::<ColliderState>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .filter = filter;
        Ok(())
    }

    pub fn set_body_trigger(
        &mut self,
        handle: BodyHandle,
        is_trigger: bool,
    ) -> Result<(), PhysicsError> {
        let entity = self.entity_of(handle)?;
        self.invalidate_body_cache();
        self.ecs
            .get_mut::<ColliderState>(entity)
            .ok_or(PhysicsError::BodyNotFound)?
            .is_trigger = is_trigger;
        Ok(())
    }

    pub fn is_body_sleeping(&self, handle: BodyHandle) -> Result<bool, PhysicsError> {
        let entity = self.entity_of(handle)?;
        self.ecs
            .get::<BodyState>(entity)
            .map(|s| s.is_sleeping)
            .ok_or(PhysicsError::BodyNotFound)
    }

    pub fn set_body_parent(
        &mut self,
        child: BodyHandle,
        parent: Option<BodyHandle>,
        local_position: Vec3,
        local_orientation: Quat,
    ) -> Result<(), PhysicsError> {
        let child_entity = self.entity_of(child)?;
        if let Some(p) = parent {
            if !self.is_body_alive(p) {
                return Err(PhysicsError::BodyNotFound);
            }
            if p == child {
                return Err(PhysicsError::CycleDetected);
            }
            let linkages = self.ecs.sparse_set::<Linkage>();
            let mut cursor = Some(p);
            let mut steps = 0usize;
            while let Some(cur) = cursor {
                if cur == child || steps > self.handle_to_entity.len() {
                    return Err(PhysicsError::CycleDetected);
                }
                cursor = self
                    .handle_to_entity
                    .get(cur)
                    .and_then(|&ce| linkages.and_then(|l| l.get(ce)))
                    .and_then(|l| l.parent);
                steps += 1;
            }
        }
        self.invalidate_body_cache();
        let _ = self.ecs.insert(
            child_entity,
            Linkage {
                parent,
                local_position,
                local_orientation,
            },
        );
        Ok(())
    }
}
