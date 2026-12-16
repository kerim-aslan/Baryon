// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::PhysicsWorld;
use crate::body::{BodyDesc, BodyRecord};
use baryon_collision::{SliceGeometryLimits, SlicePiece, slice_shape};
use baryon_core::{BodyHandle, BodyType, JointHandle, PhysicsError};
use baryon_math::{Plane, Pose, Vec3, try_normalize_vec3};

/// Policy controlling what happens to joints attached to a body when it is sliced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SliceJointPolicy {
	/// Re-attaches each attached joint to whichever half contains its local anchor
	/// (preserving the [`JointHandle`] and adjusting the local anchor for the new CoM).
	#[default]
	ReattachOrBreak,
	/// Destroys all joints attached to the sliced body.
	BreakAll,
}

/// Configuration options for [`PhysicsWorld::slice_body`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SliceOptions {
	/// Minimum acceptable piece volume in cubic meters (`>= 0`).
	pub min_volume: f32,
	/// Minimum acceptable dynamic piece mass in kilograms (`>= 0`).
	pub min_mass: f32,
	/// Minimum acceptable piece thickness along the cutting plane normal in meters (`>= 0`).
	pub min_thickness: f32,
	/// Optional symmetric separation impulse (N·s) applied along `+/- world_plane.normal`
	/// to dynamic halves (`>= 0`).
	pub separation_impulse: f32,
	/// Policy for joints attached to the sliced body.
	pub joint_policy: SliceJointPolicy,
}

impl Default for SliceOptions {
	fn default() -> Self {
		let geo = SliceGeometryLimits::default();
		Self {
			min_volume: geo.min_volume,
			min_mass: 1e-4,
			min_thickness: geo.min_thickness,
			separation_impulse: 0.0,
			joint_policy: SliceJointPolicy::ReattachOrBreak,
		}
	}
}

/// Result returned by [`PhysicsWorld::slice_body`] when a body is split into two halves.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SliceResult {
	/// Newly created body on the positive (`signed_distance >= 0`) side of the plane.
	pub positive_body: BodyHandle,
	/// Newly created body on the negative (`signed_distance <= 0`) side of the plane.
	pub negative_body: BodyHandle,
	/// Geometric and volumetric properties (including renderable surface mesh) of the positive half.
	pub positive_piece: SlicePiece,
	/// Geometric and volumetric properties (including renderable surface mesh) of the negative half.
	pub negative_piece: SlicePiece,
}

impl PhysicsWorld {
	/// Slices an existing rigid body with `world_plane` into two independent rigid bodies.
	///
	/// Preserves total mass (distributed by exact volumetric ratio), linear and angular momentum
	/// ($v_{\text{new}} = v_0 + \omega_0 \times r_{\text{offset}}$, $\omega_{\text{new}} = \omega_0$),
	/// exact Mirtich inertia tensors, material properties, collision filters, damping, and flags.
	///
	/// Returns `Ok(None)` without modifying the world if `world_plane` does not intersect the body,
	/// if the body's shape is non-volumetric (`StaticMesh`, `Heightfield`, `Triangle`), or if either
	/// half violates `options` thresholds (`min_volume`, `min_mass`, `min_thickness`).
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::BodyNotFound`] if `handle` is not alive,
	/// [`PhysicsError::InvalidValue`] if `world_plane` or `options` contain invalid/non-finite values,
	/// or [`PhysicsError::CapacityExceeded`] if spawning the extra half would exceed `max_body_capacity`.
	pub fn slice_body(
		&mut self,
		handle: BodyHandle,
		world_plane: Plane,
		options: SliceOptions,
	) -> Result<Option<SliceResult>, PhysicsError> {
		if !options.min_volume.is_finite()
			|| options.min_volume < 0.0
			|| !options.min_mass.is_finite()
			|| options.min_mass < 0.0
			|| !options.min_thickness.is_finite()
			|| options.min_thickness < 0.0
			|| !options.separation_impulse.is_finite()
			|| options.separation_impulse < 0.0
		{
			return Err(PhysicsError::InvalidValue("invalid slice options"));
		}

		let Some(world_normal) = try_normalize_vec3(world_plane.normal) else {
			return Err(PhysicsError::InvalidValue("degenerate slice plane normal"));
		};
		if !world_plane.distance.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite slice plane distance"));
		}

		let Some(dense) = self.storage.dense_index(handle) else {
			return Err(PhysicsError::BodyNotFound);
		};

		// Splitting 1 body into 2 increases live body count by 1.
		if let Some(cap) = self.max_body_capacity
			&& self.storage.len() >= cap
		{
			return Err(PhysicsError::CapacityExceeded);
		}

		let old_pose = self.storage.poses[dense];
		let old_motion = self.storage.motion(dense);
		let old_mass_props = self.storage.mass_props(dense);
		let old_material = self.storage.materials[dense];
		let old_state = self.storage.states[dense];
		let old_filter = self.storage.colliders[dense].filter;
		let old_is_trigger = self.storage.colliders[dense].is_trigger;
		let old_shape = self.storage.colliders[dense].shape.clone();

		// Transform world plane into body's local frame.
		let inv_orient = old_pose.orientation.conjugate();
		let Some(local_normal) = try_normalize_vec3(inv_orient * world_normal) else {
			return Ok(None);
		};
		let world_point = -world_normal * world_plane.distance;
		let local_point = inv_orient * (world_point - old_pose.position);
		let Some(local_plane) = Plane::try_from_point_normal(local_point, local_normal) else {
			return Ok(None);
		};

		let limits = SliceGeometryLimits {
			min_volume: options.min_volume,
			min_thickness: options.min_thickness,
		};
		let Some(sliced) = slice_shape(&old_shape, local_plane, limits) else {
			return Ok(None);
		};

		let total_vol = sliced.positive.volume + sliced.negative.volume;
		if !total_vol.is_finite() || total_vol <= 0.0 {
			return Ok(None);
		}

		let (pos_mass, neg_mass) = if old_state.body_type == BodyType::Dynamic {
			let old_mass = old_mass_props.mass;
			let mp = old_mass * (sliced.positive.volume / total_vol);
			let mn = old_mass - mp;
			if !mp.is_finite() || !mn.is_finite() || mp < options.min_mass || mn < options.min_mass {
				return Ok(None);
			}
			(mp, mn)
		} else {
			let base = old_mass_props.mass.max(1.0);
			let mp = (base * (sliced.positive.volume / total_vol)).max(1e-4);
			let mn = (base * (sliced.negative.volume / total_vol)).max(1e-4);
			(mp, mn)
		};

		let pos_world_pos = old_pose.transform_point(sliced.positive.local_offset);
		let neg_world_pos = old_pose.transform_point(sliced.negative.local_offset);

		let r_pos = pos_world_pos - old_pose.position;
		let r_neg = neg_world_pos - old_pose.position;
		let mut pos_vel = old_motion.linear_velocity + old_motion.angular_velocity.cross(r_pos);
		let mut neg_vel = old_motion.linear_velocity + old_motion.angular_velocity.cross(r_neg);
		if old_state.body_type == BodyType::Dynamic && options.separation_impulse > 0.0 {
			pos_vel += world_normal * (options.separation_impulse / pos_mass);
			neg_vel -= world_normal * (options.separation_impulse / neg_mass);
		}

		let make_desc = |pos: Vec3, shape: baryon_collision::Shape, mass: f32, lin_vel: Vec3| BodyDesc {
			pose: Pose::new(pos, old_pose.orientation),
			shape,
			body_type: old_state.body_type,
			mass,
			friction: old_material.friction,
			restitution: old_material.restitution,
			rolling_friction: old_material.rolling_friction,
			linear_damping: old_motion.linear_damping,
			angular_damping: old_motion.angular_damping,
			gravity_scale: old_motion.gravity_scale,
			linear_velocity: lin_vel,
			angular_velocity: old_motion.angular_velocity,
			is_trigger: old_is_trigger,
			use_ccd: old_state.uses_ccd(),
			use_speculative_contacts: old_state.uses_speculative_contacts(),
			use_gyroscopic_torque: old_state.uses_gyroscopic_torque(),
			filter: old_filter,
			locked_axes: old_state.locked_axes,
		};

		let pos_desc = make_desc(pos_world_pos, sliced.positive.shape.clone(), pos_mass, pos_vel);
		let neg_desc = make_desc(neg_world_pos, sliced.negative.shape.clone(), neg_mass, neg_vel);

		// Validate and construct both records before mutating world state so slice_body is atomic on error.
		let mut pos_record = BodyRecord::from_desc(pos_desc)?;
		let mut neg_record = BodyRecord::from_desc(neg_desc)?;

		for (rec, unit_i, mass) in [
			(&mut pos_record, sliced.positive.unit_inertia, pos_mass),
			(&mut neg_record, sliced.negative.unit_inertia, neg_mass),
		] {
			let exact_i = unit_i * mass;
			if rec.mass_props.set_local_inertia(exact_i).is_ok() {
				let st = rec.state;
				let orient = rec.pose.orientation;
				rec.mass_props
					.update_world_inertia(orient, st.body_type, st.locked_axes);
			}
			rec.state.ccd_motion_threshold = old_state.ccd_motion_threshold;
		}

		// Detach joints scheduled for reattachment BEFORE destroying the original body.
		let mut joints_to_reattach: Vec<(JointHandle, bool, bool, BodyHandle)> = Vec::new();
		if options.joint_policy == SliceJointPolicy::ReattachOrBreak
			&& let Some(jlist) = self.body_to_joints.get_mut(handle)
		{
			let mut retained = Vec::new();
			for jh in jlist.drain(..) {
				if let Some(j) = self.joints.get(jh) {
					let is_a = j.common.body_a == handle;
					let (anchor, other_body) = if is_a {
						(j.common.local_anchor_a, j.common.body_b)
					} else {
						(j.common.local_anchor_b, j.common.body_a)
					};
					let on_pos = local_plane.signed_distance(anchor) >= 0.0;
					joints_to_reattach.push((jh, is_a, on_pos, other_body));
				} else {
					retained.push(jh);
				}
			}
			*jlist = retained;
		}

		// Destroy the original body (also wakes neighboring sleeping islands and cleans up manifolds).
		self.destroy_body(handle)?;

		let positive_body = self.insert_body_record(pos_record);
		let negative_body = self.insert_body_record(neg_record);

		// Re-attach preserved joints to their corresponding half with CoM-shifted local anchors,
		// and wake connected partners.
		let mut joint_wake_seeds: Vec<BodyHandle> = Vec::with_capacity(joints_to_reattach.len());
		for (jh, is_a, on_pos, other_body) in joints_to_reattach {
			let (target_body, offset) = if on_pos {
				(positive_body, sliced.positive.local_offset)
			} else {
				(negative_body, sliced.negative.local_offset)
			};
			if let Some(j) = self.joints.get_mut(jh) {
				if is_a {
					j.common.body_a = target_body;
					j.common.local_anchor_a -= offset;
				} else {
					j.common.body_b = target_body;
					j.common.local_anchor_b -= offset;
				}
				if let Some(list) = self.body_to_joints.get_mut(target_body) {
					list.push(jh);
				}
				joint_wake_seeds.push(other_body);
			}
		}
		super::body_mut::wake_dynamic_island_from_seeds(
			&mut self.storage,
			&self.manifolds,
			&self.joints,
			&self.body_to_joints,
			joint_wake_seeds,
		);

		Ok(Some(SliceResult {
			positive_body,
			negative_body,
			positive_piece: sliced.positive,
			negative_piece: sliced.negative,
		}))
	}
}
