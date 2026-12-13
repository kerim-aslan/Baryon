// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::body::BodyView;
use crate::collision_system::ManifoldStore;
use crate::joint::Joint;
use crate::storage::BodyStorage;
use baryon_collision::DynamicBvh;
use baryon_core::{BodyHandle, BodyType, CollisionFilter, JointHandle, Linkage, LockAxis, PhysicsError};
use baryon_math::{Mat3, Pose, Quat, Vec3};
use slotmap::{SecondaryMap, SlotMap};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn wake_dynamic_island_from_seeds(
	storage: &mut BodyStorage,
	manifolds: &ManifoldStore,
	joints: &SlotMap<JointHandle, Joint>,
	body_to_joints: &SecondaryMap<BodyHandle, Vec<JointHandle>>,
	seeds: Vec<BodyHandle>,
) {
	if seeds.is_empty() {
		return;
	}

	let mut visited = BTreeSet::new();
	let mut queue = Vec::new();
	for h in seeds {
		if storage
			.dense_index(h)
			.is_some_and(|d| storage.states[d].body_type == BodyType::Dynamic)
			&& visited.insert(h)
		{
			queue.push(h);
		}
	}
	if queue.is_empty() {
		return;
	}

	let mut manifold_adj: Option<BTreeMap<BodyHandle, Vec<BodyHandle>>> = None;
	let mut head = 0usize;
	while head < queue.len() {
		let curr = queue[head];
		head += 1;

		let adj = manifold_adj.get_or_insert_with(|| {
			let mut map: BTreeMap<BodyHandle, Vec<BodyHandle>> = BTreeMap::new();
			for m in &manifolds.meta {
				if m.is_trigger_pair {
					continue;
				}
				map.entry(m.body_a).or_default().push(m.body_b);
				map.entry(m.body_b).or_default().push(m.body_a);
			}
			map
		});

		if let Some(neighbors) = adj.get(&curr) {
			for &nh in neighbors {
				if storage
					.dense_index(nh)
					.is_some_and(|d| storage.states[d].body_type == BodyType::Dynamic)
					&& visited.insert(nh)
				{
					queue.push(nh);
				}
			}
		}

		if let Some(jlist) = body_to_joints.get(curr) {
			for &jh in jlist {
				if let Some(j) = joints.get(jh) {
					if !j.common.is_enabled || j.common.is_broken {
						continue;
					}
					let nh = if j.common.body_a == curr {
						j.common.body_b
					} else {
						j.common.body_a
					};
					if storage
						.dense_index(nh)
						.is_some_and(|d| storage.states[d].body_type == BodyType::Dynamic)
						&& visited.insert(nh)
					{
						queue.push(nh);
					}
				}
			}
		}
	}

	for h in queue {
		if let Some(d) = storage.dense_index(h) {
			storage.states[d].wake();
		}
	}
}

/// Scoped mutable handle to a single rigid body inside [`crate::PhysicsWorld`].
///
/// Automatically preserves world inertia, BVH bounds, and sleeping invariants upon mutation.
pub struct BodyMut<'a> {
	pub(super) handle: BodyHandle,
	pub(super) dense: usize,
	pub(super) storage: &'a mut BodyStorage,
	pub(super) static_bvh: &'a mut DynamicBvh<BodyHandle>,
	pub(super) dynamic_bvh: &'a mut DynamicBvh<BodyHandle>,
	pub(super) manifolds: &'a ManifoldStore,
	pub(super) joints: &'a SlotMap<JointHandle, Joint>,
	pub(super) body_to_joints: &'a SecondaryMap<BodyHandle, Vec<JointHandle>>,
	pub(super) dynamic_handles_dirty: &'a mut bool,
}

impl<'a> BodyMut<'a> {
	/// Returns the body's generational handle.
	#[inline]
	#[must_use]
	pub const fn handle(&self) -> BodyHandle {
		self.handle
	}

	/// Borrows a read-only [`BodyView`] for this body.
	#[inline]
	#[must_use]
	pub fn view(&self) -> BodyView<'_> {
		self.storage.view_dense(self.dense)
	}

	/// Returns the current world-space pose.
	#[inline]
	#[must_use]
	pub fn pose(&self) -> &Pose {
		&self.storage.poses[self.dense]
	}

	/// Returns the current world-space position.
	#[inline]
	#[must_use]
	pub fn position(&self) -> Vec3 {
		self.storage.poses[self.dense].position
	}

	/// Returns the current world-space orientation.
	#[inline]
	#[must_use]
	pub fn orientation(&self) -> Quat {
		self.storage.poses[self.dense].orientation
	}

	/// Returns the current linear velocity (m/s).
	#[inline]
	#[must_use]
	pub fn linear_velocity(&self) -> Vec3 {
		self.storage.motions[self.dense].linear_velocity
	}

	/// Returns the current angular velocity (rad/s).
	#[inline]
	#[must_use]
	pub fn angular_velocity(&self) -> Vec3 {
		self.storage.motions[self.dense].angular_velocity
	}

	/// Wakes this body if dynamic and resets its sleep timer.
	#[inline]
	pub fn wake(&mut self) {
		self.storage.states[self.dense].wake();
	}

	fn update_world_inertia(&mut self) {
		let orient = self.storage.poses[self.dense].orientation;
		let st = self.storage.states[self.dense];
		self.storage.masses[self.dense].update_world_inertia(orient, st.body_type, st.locked_axes);
	}

	fn wake_neighbors(&mut self) {
		let mut to_wake = vec![self.handle];
		let is_static = self.storage.states[self.dense].body_type == BodyType::Static;
		if let Some(node_idx) = self.storage.colliders[self.dense].tree_node {
			let old_aabb = if is_static {
				self.static_bvh.node_aabb(node_idx)
			} else {
				self.dynamic_bvh.node_aabb(node_idx)
			};
			if let Some(old_aabb) = old_aabb {
				let query = old_aabb.expanded(Vec3::splat(0.05));
				if !self.dynamic_bvh.is_empty() {
					self.dynamic_bvh.query_aabb(&query, |other| {
						if other != self.handle {
							to_wake.push(other);
						}
					});
				}
			}
		}
		wake_dynamic_island_from_seeds(self.storage, self.manifolds, self.joints, self.body_to_joints, to_wake);
	}

	fn sync_bvh_and_wake_neighbors(&mut self) {
		let old_node = self.storage.colliders[self.dense].tree_node;
		let is_static = self.storage.states[self.dense].body_type == BodyType::Static;
		let world_aabb = self.storage.colliders[self.dense].world_aabb(&self.storage.poses[self.dense]);
		let mut to_wake = Vec::new();
		if let Some(node_idx) = old_node {
			let old_aabb = if is_static {
				self.static_bvh.node_aabb(node_idx)
			} else {
				self.dynamic_bvh.node_aabb(node_idx)
			};
			if let Some(old_aabb) = old_aabb {
				let query = old_aabb.expanded(Vec3::splat(0.05));
				if !self.dynamic_bvh.is_empty() {
					self.dynamic_bvh.query_aabb(&query, |other| {
						if other != self.handle {
							to_wake.push(other);
						}
					});
				}
			}
		}
		if !self.dynamic_bvh.is_empty() {
			let new_query = world_aabb.expanded(Vec3::splat(0.05));
			self.dynamic_bvh.query_aabb(&new_query, |other| {
				if other != self.handle {
					to_wake.push(other);
				}
			});
		}
		wake_dynamic_island_from_seeds(self.storage, self.manifolds, self.joints, self.body_to_joints, to_wake);
		let new_node = if let Some(node_idx) = old_node {
			if is_static {
				self.static_bvh.update_leaf_with_margin(
					node_idx,
					&world_aabb,
					DynamicBvh::<BodyHandle>::STATIC_FAT_MARGIN,
				)
			} else {
				self.dynamic_bvh.update_leaf(node_idx, &world_aabb)
			}
		} else if is_static {
			self.static_bvh.insert_leaf_with_margin(
				self.handle,
				&world_aabb,
				DynamicBvh::<BodyHandle>::STATIC_FAT_MARGIN,
			)
		} else {
			self.dynamic_bvh.insert_leaf(self.handle, &world_aabb)
		};
		self.storage.colliders[self.dense].aabb_dirty = false;
		self.storage.colliders[self.dense].tree_node = Some(new_node);
	}

	/// Moves the body to `pos` and refreshes its BVH leaf.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `pos` contains non-finite coordinates.
	pub fn set_position(&mut self, pos: Vec3) -> Result<(), PhysicsError> {
		if !pos.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite position"));
		}
		self.storage.poses[self.dense].position = pos;
		self.storage.colliders[self.dense].aabb_dirty = true;
		self.wake();
		self.sync_bvh_and_wake_neighbors();
		Ok(())
	}

	/// Rotates the body to `orientation`, updates world inertia, and refreshes its BVH leaf.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `orientation` contains non-finite components.
	pub fn set_orientation(&mut self, orientation: Quat) -> Result<(), PhysicsError> {
		if !orientation.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite orientation"));
		}
		let pos = self.storage.poses[self.dense].position;
		self.storage.poses[self.dense] = Pose::new(pos, orientation);
		self.storage.colliders[self.dense].aabb_dirty = true;
		self.wake();
		self.update_world_inertia();
		self.sync_bvh_and_wake_neighbors();
		Ok(())
	}

	/// Sets the full world-space `pose`, updates world inertia, and refreshes its BVH leaf.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `pose` contains non-finite values.
	pub fn set_pose(&mut self, pose: Pose) -> Result<(), PhysicsError> {
		if !pose.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite pose"));
		}
		self.storage.poses[self.dense] = Pose::new(pose.position, pose.orientation);
		self.storage.colliders[self.dense].aabb_dirty = true;
		self.wake();
		self.update_world_inertia();
		self.sync_bvh_and_wake_neighbors();
		Ok(())
	}

	/// Sets linear velocity (m/s) and wakes the body.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `vel` contains non-finite values.
	pub fn set_linear_velocity(&mut self, vel: Vec3) -> Result<(), PhysicsError> {
		if !vel.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite velocity"));
		}
		self.storage.motions[self.dense].linear_velocity = vel;
		self.wake();
		Ok(())
	}

	/// Sets angular velocity (rad/s) and wakes the body.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `vel` contains non-finite values.
	pub fn set_angular_velocity(&mut self, vel: Vec3) -> Result<(), PhysicsError> {
		if !vel.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite angular velocity"));
		}
		self.storage.motions[self.dense].angular_velocity = vel;
		self.wake();
		Ok(())
	}

	/// Accumulates a world-space force (N) applied during the next step.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `force` contains non-finite values.
	pub fn apply_force(&mut self, force: Vec3) -> Result<(), PhysicsError> {
		if !force.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite force"));
		}
		self.storage.motions[self.dense].external_force += force;
		self.wake();
		Ok(())
	}

	/// Accumulates a world-space torque (N·m) applied during the next step.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `torque` contains non-finite values.
	pub fn apply_torque(&mut self, torque: Vec3) -> Result<(), PhysicsError> {
		if !torque.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite torque"));
		}
		self.storage.motions[self.dense].external_torque += torque;
		self.wake();
		Ok(())
	}

	/// Applies an instantaneous world-space linear impulse (N·s).
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `impulse` contains non-finite values.
	pub fn apply_linear_impulse(&mut self, impulse: Vec3) -> Result<(), PhysicsError> {
		if !impulse.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite impulse"));
		}
		let inv_mass = self.storage.masses[self.dense].inverse_mass;
		self.storage.motions[self.dense].linear_velocity += impulse * inv_mass;
		self.wake();
		Ok(())
	}

	/// Applies an instantaneous world-space angular impulse (N·m·s).
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `impulse` contains non-finite values.
	pub fn apply_angular_impulse(&mut self, impulse: Vec3) -> Result<(), PhysicsError> {
		if !impulse.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite angular impulse"));
		}
		let inv_i = self.storage.masses[self.dense].inverse_inertia_tensor;
		self.storage.motions[self.dense].angular_velocity += inv_i * impulse;
		self.wake();
		Ok(())
	}

	/// Applies a world-space force at a world-space point, inducing force and torque.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if either vector contains non-finite values.
	pub fn apply_force_at_point(&mut self, force: Vec3, world_point: Vec3) -> Result<(), PhysicsError> {
		if !force.is_finite() || !world_point.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite force or point"));
		}
		let r = world_point - self.storage.poses[self.dense].position;
		self.storage.motions[self.dense].external_force += force;
		self.storage.motions[self.dense].external_torque += r.cross(force);
		self.wake();
		Ok(())
	}

	/// Applies an instantaneous impulse at a world-space point.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if either vector contains non-finite values.
	pub fn apply_impulse_at_point(&mut self, impulse: Vec3, world_point: Vec3) -> Result<(), PhysicsError> {
		if !impulse.is_finite() || !world_point.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite impulse or point"));
		}
		let r = world_point - self.storage.poses[self.dense].position;
		let mass = self.storage.masses[self.dense];
		self.storage.motions[self.dense].linear_velocity += impulse * mass.inverse_mass;
		self.storage.motions[self.dense].angular_velocity += mass.inverse_inertia_tensor * r.cross(impulse);
		self.wake();
		Ok(())
	}

	/// Sets kinematic linear and angular velocities so the body reaches `target_pose` over `dt`.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `target_pose` is non-finite, `dt <= 1e-6`,
	/// or the body is not [`BodyType::Kinematic`].
	pub fn move_kinematic_to(&mut self, target_pose: &Pose, dt: f32) -> Result<(), PhysicsError> {
		if !target_pose.is_finite() || !dt.is_finite() || dt <= 1e-6 {
			return Err(PhysicsError::InvalidValue("invalid kinematic target or dt"));
		}
		if self.storage.states[self.dense].body_type != BodyType::Kinematic {
			return Err(PhysicsError::InvalidValue("body is not kinematic"));
		}
		let pose = self.storage.poses[self.dense];
		let inv_dt = dt.recip();
		let mut dq = target_pose.orientation * pose.orientation.conjugate();
		if dq.w < 0.0 {
			dq = -dq;
		}
		let (axis, angle) = dq.to_axis_angle();
		let mot = &mut self.storage.motions[self.dense];
		mot.linear_velocity = (target_pose.position - pose.position) * inv_dt;
		mot.angular_velocity = if angle.is_finite() && angle.abs() > 1e-6 {
			axis * (angle * inv_dt)
		} else {
			Vec3::ZERO
		};
		Ok(())
	}

	/// Changes the body's [`BodyType`], recomputing inverse mass and world inertia.
	pub fn set_body_type(&mut self, body_type: BodyType) {
		let was_static = self.storage.states[self.dense].body_type == BodyType::Static;
		let now_static = body_type == BodyType::Static;
		let state = &mut self.storage.states[self.dense];
		state.body_type = body_type;
		if body_type != BodyType::Dynamic {
			state.set_sleeping(false);
			state.sleep_timer = 0.0;
			self.storage.motions[self.dense].linear_velocity = Vec3::ZERO;
			self.storage.motions[self.dense].angular_velocity = Vec3::ZERO;
			self.storage.masses[self.dense].inverse_mass = 0.0;
			self.storage.masses[self.dense].inverse_inertia_tensor = Mat3::ZERO;
		} else {
			let m = self.storage.masses[self.dense].mass;
			self.storage.masses[self.dense].inverse_mass = if m > 0.0 { m.recip() } else { 1.0 };
			self.wake();
			self.update_world_inertia();
		}
		if was_static != now_static
			&& let Some(node_idx) = self.storage.colliders[self.dense].tree_node
		{
			if was_static {
				self.static_bvh.remove_leaf(node_idx);
			} else {
				self.dynamic_bvh.remove_leaf(node_idx);
			}
			let world_aabb = self.storage.colliders[self.dense].world_aabb(&self.storage.poses[self.dense]);
			let new_node = if now_static {
				self.static_bvh.insert_leaf_with_margin(
					self.handle,
					&world_aabb,
					DynamicBvh::<BodyHandle>::STATIC_FAT_MARGIN,
				)
			} else {
				self.dynamic_bvh.insert_leaf(self.handle, &world_aabb)
			};
			self.storage.colliders[self.dense].tree_node = Some(new_node);
			self.storage.colliders[self.dense].aabb_dirty = false;
		}
		*self.dynamic_handles_dirty = true;
		self.wake_neighbors();
	}

	/// Sets body mass (kg) and proportionally scales the inertia tensor.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `mass` is non-finite or `<= 0.0`,
	/// or [`PhysicsError::SingularInertiaTensor`] if scaling makes inertia singular.
	pub fn set_mass(&mut self, mass: f32) -> Result<(), PhysicsError> {
		if !mass.is_finite() || mass <= 0.0 {
			return Err(PhysicsError::InvalidValue("mass must be positive and finite"));
		}
		let old_mass = self.storage.masses[self.dense].mass;
		if old_mass > 0.0 {
			let scale = mass / old_mass;
			let scaled_i = self.storage.masses[self.dense].local_inertia_tensor * scale;
			self.storage.masses[self.dense].set_local_inertia(scaled_i)?;
		}
		self.storage.masses[self.dense].mass = mass;
		if self.storage.states[self.dense].body_type == BodyType::Dynamic {
			self.storage.masses[self.dense].inverse_mass = mass.recip();
		}
		self.wake();
		self.update_world_inertia();
		Ok(())
	}

	/// Overrides the local-space 3x3 inertia tensor.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::SingularInertiaTensor`] if `inertia` is singular or non-finite.
	pub fn set_local_inertia(&mut self, inertia: Mat3) -> Result<(), PhysicsError> {
		self.storage.masses[self.dense].set_local_inertia(inertia)?;
		self.update_world_inertia();
		Ok(())
	}

	/// Sets Coulomb friction (`>= 0`) and restitution clamped to `[0, 1]`.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] for non-finite values or negative friction.
	pub fn set_material(&mut self, friction: f32, restitution: f32) -> Result<(), PhysicsError> {
		if !friction.is_finite() || !restitution.is_finite() || friction < 0.0 {
			return Err(PhysicsError::InvalidValue("invalid material parameters"));
		}
		let mat = &mut self.storage.materials[self.dense];
		mat.friction = friction;
		mat.restitution = restitution.clamp(0.0, 1.0);
		Ok(())
	}

	/// Sets surface rolling resistance coefficient (`>= 0`).
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if negative or non-finite.
	pub fn set_rolling_friction(&mut self, rolling_friction: f32) -> Result<(), PhysicsError> {
		if !rolling_friction.is_finite() || rolling_friction < 0.0 {
			return Err(PhysicsError::InvalidValue("invalid rolling friction"));
		}
		self.storage.materials[self.dense].rolling_friction = rolling_friction;
		Ok(())
	}

	/// Sets linear and angular damping coefficients (`>= 0`).
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if either coefficient is negative or non-finite.
	pub fn set_damping(&mut self, linear: f32, angular: f32) -> Result<(), PhysicsError> {
		if !linear.is_finite() || !angular.is_finite() || linear < 0.0 || angular < 0.0 {
			return Err(PhysicsError::InvalidValue("invalid damping values"));
		}
		self.storage.motions[self.dense].linear_damping = linear;
		self.storage.motions[self.dense].angular_damping = angular;
		Ok(())
	}

	/// Sets the scalar gravity multiplier applied to world acceleration.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `scale` is non-finite.
	pub fn set_gravity_scale(&mut self, scale: f32) -> Result<(), PhysicsError> {
		if !scale.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite gravity scale"));
		}
		self.storage.motions[self.dense].gravity_scale = scale;
		self.wake();
		Ok(())
	}

	/// Enables or disables continuous collision detection for this body.
	pub fn set_ccd(&mut self, enabled: bool) {
		self.storage.states[self.dense].set_ccd(enabled);
	}

	/// Enables or disables speculative contact generation for this body.
	pub fn set_speculative_contacts(&mut self, enabled: bool) {
		self.storage.states[self.dense].set_speculative_contacts(enabled);
	}

	/// Enables or disables gyroscopic torque integration for this body.
	pub fn set_gyroscopic_torque(&mut self, enabled: bool) {
		self.storage.states[self.dense].set_gyroscopic_torque(enabled);
	}

	/// Sets world-space locked translation/rotation degrees of freedom and updates inertia.
	pub fn set_locked_axes(&mut self, locked: LockAxis) {
		self.storage.states[self.dense].locked_axes = locked;
		let motion = &mut self.storage.motions[self.dense];
		if locked.contains(LockAxis::LINEAR_X) {
			motion.linear_velocity.x = 0.0;
		}
		if locked.contains(LockAxis::LINEAR_Y) {
			motion.linear_velocity.y = 0.0;
		}
		if locked.contains(LockAxis::LINEAR_Z) {
			motion.linear_velocity.z = 0.0;
		}
		if locked.contains(LockAxis::ANGULAR_X) {
			motion.angular_velocity.x = 0.0;
		}
		if locked.contains(LockAxis::ANGULAR_Y) {
			motion.angular_velocity.y = 0.0;
		}
		if locked.contains(LockAxis::ANGULAR_Z) {
			motion.angular_velocity.z = 0.0;
		}
		self.update_world_inertia();
	}

	/// Replaces the collision layer/mask filter.
	pub fn set_filter(&mut self, filter: CollisionFilter) {
		self.storage.colliders[self.dense].filter = filter;
		self.wake_neighbors();
	}

	/// Marks this body's collider as a sensor trigger or solid collider.
	pub fn set_trigger(&mut self, is_trigger: bool) {
		self.storage.colliders[self.dense].is_trigger = is_trigger;
		self.wake_neighbors();
	}

	/// Attaches or detaches this body to a parent body in the kinematic hierarchy.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::BodyNotFound`] if `parent` does not exist,
	/// [`PhysicsError::CycleDetected`] if attaching would create a hierarchy cycle,
	/// or [`PhysicsError::InvalidValue`] if local transform values are non-finite.
	pub fn set_parent(
		&mut self,
		parent: Option<BodyHandle>,
		local_position: Vec3,
		local_orientation: Quat,
	) -> Result<(), PhysicsError> {
		if !local_position.is_finite() || !local_orientation.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite linkage transform"));
		}
		if let Some(p) = parent {
			if !self.storage.contains(p) {
				return Err(PhysicsError::BodyNotFound);
			}
			if p == self.handle {
				return Err(PhysicsError::CycleDetected);
			}
			let mut cursor = Some(p);
			let mut steps = 0usize;
			let limit = self.storage.len();
			while let Some(cur) = cursor {
				if cur == self.handle || steps > limit {
					return Err(PhysicsError::CycleDetected);
				}
				cursor = self
					.storage
					.dense_index(cur)
					.and_then(|d| self.storage.linkages[d])
					.and_then(|l| l.parent);
				steps += 1;
			}
		}
		self.storage.linkages[self.dense] = parent.map(|_| Linkage {
			parent,
			local_position,
			local_orientation,
		});
		Ok(())
	}
}
