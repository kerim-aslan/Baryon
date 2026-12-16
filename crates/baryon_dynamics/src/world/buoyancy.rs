// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::PhysicsWorld;
use baryon_collision::{SubmergedVolume, compute_submerged_volume};
use baryon_core::{BodyHandle, BodyType, PhysicsError};
use baryon_math::{Aabb, Mat3, Plane, Vec3, try_normalize_vec3};

/// Configuration describing a fluid body for buoyancy and hydrodynamic drag simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BuoyancyFluid {
	/// World-space surface plane (`signed_distance <= 0` is submerged).
	pub surface: Plane,
	/// Fluid mass density in kg/m^3 (water ≈ `1000.0`).
	pub density: f32,
	/// Uniform fluid current velocity in world space (m/s).
	pub flow_velocity: Vec3,
	/// Linear hydrodynamic drag coefficient (s^-1, `>= 0`).
	pub linear_drag: f32,
	/// Angular hydrodynamic drag coefficient (s^-1, `>= 0`).
	pub angular_drag: f32,
	/// Bitmask selecting which collider layers interact with this fluid.
	pub layer_mask: u32,
	/// Optional world-space bounding box restricting the fluid volume.
	pub bounds: Option<Aabb>,
}

impl Default for BuoyancyFluid {
	fn default() -> Self {
		Self {
			surface: Plane {
				normal: Vec3::Y,
				distance: 0.0,
			},
			density: 1000.0,
			flow_velocity: Vec3::ZERO,
			linear_drag: 2.0,
			angular_drag: 1.5,
			layer_mask: u32::MAX,
			bounds: None,
		}
	}
}

/// Buoyancy and drag sample applied to a single dynamic rigid body.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BuoyancySample {
	/// Affected rigid body handle.
	pub body: BodyHandle,
	/// Exact submerged volume, fraction, and world-space center of buoyancy.
	pub submerged: SubmergedVolume,
	/// Total world-space force accumulated on the body (buoyancy + linear drag, N).
	pub force: Vec3,
	/// Total world-space torque accumulated on the body (N·m).
	pub torque: Vec3,
}

fn validate_buoyancy_fluid(fluid: &BuoyancyFluid) -> Result<Plane, PhysicsError> {
	let Some(normal) = try_normalize_vec3(fluid.surface.normal) else {
		return Err(PhysicsError::InvalidValue("degenerate fluid surface normal"));
	};
	if !fluid.surface.distance.is_finite()
		|| !fluid.density.is_finite()
		|| fluid.density < 0.0
		|| !fluid.flow_velocity.is_finite()
		|| !fluid.linear_drag.is_finite()
		|| fluid.linear_drag < 0.0
		|| !fluid.angular_drag.is_finite()
		|| fluid.angular_drag < 0.0
	{
		return Err(PhysicsError::InvalidValue("invalid buoyancy fluid parameters"));
	}
	if let Some(bounds) = fluid.bounds
		&& (!bounds.min.is_finite()
			|| !bounds.max.is_finite()
			|| bounds.min.x > bounds.max.x
			|| bounds.min.y > bounds.max.y
			|| bounds.min.z > bounds.max.z)
	{
		return Err(PhysicsError::InvalidValue("invalid buoyancy fluid bounds"));
	}
	Ok(Plane {
		normal,
		distance: fluid.surface.distance,
	})
}

impl PhysicsWorld {
	fn apply_buoyancy_dense(
		&mut self,
		handle: BodyHandle,
		dense: usize,
		surface: Plane,
		fluid: &BuoyancyFluid,
	) -> Option<BuoyancySample> {
		let state = self.storage.states[dense];
		let col = &self.storage.colliders[dense];
		if state.body_type != BodyType::Dynamic || col.is_trigger || (col.filter.layer & fluid.layer_mask) == 0 {
			return None;
		}
		let pose = self.storage.poses[dense];
		if let Some(bounds) = fluid.bounds
			&& !col.world_aabb(&pose).intersects(&bounds)
		{
			return None;
		}

		let sub = compute_submerged_volume(&col.shape, &pose, surface)?;
		let mot_hot = self.storage.motions_hot[dense];
		let mot_cold = &mut self.storage.motions_cold[dense];
		let mass_cold = &self.storage.masses_cold[dense];

		let g_eff = self.acceleration_field * mot_cold.gravity_scale;
		let f_buoyancy = -g_eff * (fluid.density * sub.volume);
		let r_cb = sub.center_of_buoyancy - pose.position;
		let v_cb = mot_hot.linear_velocity + mot_hot.angular_velocity.cross(r_cb);
		let v_rel = v_cb - fluid.flow_velocity;
		let f_drag = -v_rel * (fluid.linear_drag * mass_cold.mass * sub.submerged_fraction);
		let total_force = f_buoyancy + f_drag;

		let rot = Mat3::from_quat(pose.orientation);
		let i_world = rot * mass_cold.local_inertia_tensor * rot.transpose();
		let tau_ang_drag = -(i_world * mot_hot.angular_velocity) * (fluid.angular_drag * sub.submerged_fraction);
		let total_torque = r_cb.cross(total_force) + tau_ang_drag;

		if !total_force.is_finite() || !total_torque.is_finite() {
			return None;
		}

		mot_cold.external_force += total_force;
		mot_cold.external_torque += total_torque;
		if total_force.length_squared() > 1e-12 || total_torque.length_squared() > 1e-12 {
			self.wake_body_dense(handle, dense);
		}

		Some(BuoyancySample {
			body: handle,
			submerged: sub,
			force: total_force,
			torque: total_torque,
		})
	}

	/// Computes and accumulates buoyancy and hydrodynamic drag forces on a single body.
	///
	/// Returns `Ok(None)` if the body is non-dynamic, a trigger, masked out by `fluid.layer_mask`,
	/// outside `fluid.bounds`, non-volumetric, or completely above `fluid.surface`.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::BodyNotFound`] if `handle` is not alive, or
	/// [`PhysicsError::InvalidValue`] if `fluid` contains invalid or non-finite parameters.
	pub fn apply_buoyancy_to_body(
		&mut self,
		handle: BodyHandle,
		fluid: &BuoyancyFluid,
	) -> Result<Option<BuoyancySample>, PhysicsError> {
		let surface = validate_buoyancy_fluid(fluid)?;
		let Some(dense) = self.storage.dense_index(handle) else {
			return Err(PhysicsError::BodyNotFound);
		};
		if fluid.layer_mask == 0 {
			return Ok(None);
		}
		Ok(self.apply_buoyancy_dense(handle, dense, surface, fluid))
	}

	/// Applies buoyancy and hydrodynamic drag across all matching dynamic bodies in the world.
	///
	/// Samples are evaluated and returned in deterministic [`BodyHandle`] order.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `fluid` contains invalid or non-finite parameters.
	pub fn apply_buoyancy(&mut self, fluid: &BuoyancyFluid) -> Result<Vec<BuoyancySample>, PhysicsError> {
		let surface = validate_buoyancy_fluid(fluid)?;
		if fluid.layer_mask == 0 {
			return Ok(Vec::new());
		}

		let candidates: Vec<BodyHandle> = if let Some(bounds) = fluid.bounds {
			self.ensure_bvh_synced_mut();
			let mut hits = Vec::new();
			self.dynamic_bvh_mut().query_aabb(&bounds, |handle| hits.push(handle));
			if !self.sleeping_bvh.is_empty() {
				self.sleeping_bvh.query_aabb(&bounds, |handle| hits.push(handle));
			}
			hits.sort_unstable();
			hits.dedup();
			hits
		} else {
			self.refresh_handle_caches();
			self.dynamic_handles.clone()
		};

		let mut samples = Vec::new();
		for handle in candidates {
			let Some(dense) = self.storage.dense_index(handle) else {
				continue;
			};
			if let Some(sample) = self.apply_buoyancy_dense(handle, dense, surface, fluid) {
				samples.push(sample);
			}
		}
		Ok(samples)
	}
}
