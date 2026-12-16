// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::PhysicsWorld;
use baryon_core::{BodyHandle, BodyType, PhysicsError};
use baryon_math::{Quat, Vec3, try_normalize_vec3};

/// Distance attenuation profile used by explosions and radial force fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ForceFalloff {
	/// Full strength (`1.0`) everywhere within `radius`, `0.0` outside.
	Constant,
	/// Linearly decreases from `1.0` at `distance = 0` to `0.0` at `distance >= radius`.
	#[default]
	Linear,
	/// Quadratically decreases as `(1 - distance / radius)^2` to `0.0` at `distance >= radius`.
	Quadratic,
}

impl ForceFalloff {
	/// Evaluates the dimensionless attenuation factor in `[0.0, 1.0]` at `distance` for `radius`.
	#[inline]
	#[must_use]
	pub fn evaluate(self, distance: f32, radius: f32) -> f32 {
		if !distance.is_finite() || !radius.is_finite() || radius <= 0.0 {
			return 0.0;
		}
		let d = distance.max(0.0);
		match self {
			Self::Constant => {
				if d <= radius {
					1.0
				} else {
					0.0
				}
			}
			Self::Linear => 1.0 - (d / radius).clamp(0.0, 1.0),
			Self::Quadratic => {
				let s = 1.0 - (d / radius).clamp(0.0, 1.0);
				s * s
			}
		}
	}
}

/// Spatial volume bounding a force field such as wind or a local gravity zone.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FieldRegion {
	/// Applies uniformly to all matching dynamic bodies in the world.
	#[default]
	Global,
	/// Applies to bodies overlapping a world-space sphere.
	Sphere {
		/// World-space sphere center.
		center: Vec3,
		/// Sphere radius in meters (`> 0`).
		radius: f32,
	},
	/// Applies to bodies overlapping an oriented world-space box.
	Box {
		/// World-space box center.
		center: Vec3,
		/// Positive half-extents along local box axes (`> 0`).
		half_extents: Vec3,
		/// World-space box orientation.
		orientation: Quat,
	},
}

/// Parameters describing an instantaneous radial explosion impulse.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExplosionDesc {
	/// World-space blast origin.
	pub center: Vec3,
	/// Maximum blast radius in meters (`> 0`).
	pub radius: f32,
	/// Peak impulse magnitude at `distance = 0` (N·s, `>= 0`).
	pub impulse: f32,
	/// Virtual downward offset subtracted from `center` when computing blast direction (m).
	pub upwards_lift: f32,
	/// Distance attenuation profile.
	pub falloff: ForceFalloff,
	/// Bitmask selecting which collider layers receive the blast impulse.
	pub layer_mask: u32,
	/// Layer bitmask for line-of-sight cover occlusion rays (`0` disables occlusion checks).
	pub occlusion_mask: u32,
}

impl Default for ExplosionDesc {
	fn default() -> Self {
		Self {
			center: Vec3::ZERO,
			radius: 5.0,
			impulse: 50.0,
			upwards_lift: 0.0,
			falloff: ForceFalloff::Linear,
			layer_mask: u32::MAX,
			occlusion_mask: 0,
		}
	}
}

/// Parameters describing a directional wind field with aerodynamic drag and deterministic turbulence.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WindFieldDesc {
	/// Spatial region affected by this wind field.
	pub region: FieldRegion,
	/// Base wind velocity in world space (m/s).
	pub velocity: Vec3,
	/// Aerodynamic drag coefficient (`>= 0`).
	pub drag_coefficient: f32,
	/// Deterministic spatial gust amplitude (m/s, `>= 0`).
	pub turbulence: f32,
	/// Simulation time (seconds) driving deterministic spatial turbulence phase.
	pub time: f32,
	/// Bitmask selecting which collider layers are affected by the wind.
	pub layer_mask: u32,
}

impl Default for WindFieldDesc {
	fn default() -> Self {
		Self {
			region: FieldRegion::Global,
			velocity: Vec3::new(10.0, 0.0, 0.0),
			drag_coefficient: 1.0,
			turbulence: 0.0,
			time: 0.0,
			layer_mask: u32::MAX,
		}
	}
}

/// Parameters describing a local or global gravity override/additive zone.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GravityZoneDesc {
	/// Spatial region covered by this gravity zone.
	pub region: FieldRegion,
	/// Target acceleration vector in world space (m/s^2).
	pub acceleration: Vec3,
	/// When `true`, cancels the world's `acceleration_field * gravity_scale` and replaces it with `acceleration`.
	pub override_world_gravity: bool,
	/// Bitmask selecting which collider layers are affected by this zone.
	pub layer_mask: u32,
}

impl Default for GravityZoneDesc {
	fn default() -> Self {
		Self {
			region: FieldRegion::Global,
			acceleration: Vec3::ZERO,
			override_world_gravity: true,
			layer_mask: u32::MAX,
		}
	}
}

/// Parameters describing a continuous radial attraction or repulsion force field.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RadialForceFieldDesc {
	/// World-space field center.
	pub center: Vec3,
	/// Maximum field radius in meters (`> 0`).
	pub radius: f32,
	/// Field strength (`> 0` repels outward, `< 0` attracts inward; N or m/s^2 depending on `acceleration_mode`).
	pub strength: f32,
	/// Distance attenuation profile.
	pub falloff: ForceFalloff,
	/// When `true`, multiplies strength by body mass so all bodies accelerate equally.
	pub acceleration_mode: bool,
	/// Bitmask selecting which collider layers are affected by this field.
	pub layer_mask: u32,
}

impl Default for RadialForceFieldDesc {
	fn default() -> Self {
		Self {
			center: Vec3::ZERO,
			radius: 10.0,
			strength: 50.0,
			falloff: ForceFalloff::Linear,
			acceleration_mode: false,
			layer_mask: u32::MAX,
		}
	}
}

fn validate_region(region: &FieldRegion) -> Result<(), PhysicsError> {
	match region {
		FieldRegion::Global => Ok(()),
		FieldRegion::Sphere { center, radius } => {
			if !center.is_finite() || !radius.is_finite() || *radius <= 0.0 {
				return Err(PhysicsError::InvalidValue("invalid sphere field region"));
			}
			Ok(())
		}
		FieldRegion::Box {
			center,
			half_extents,
			orientation,
		} => {
			if !center.is_finite()
				|| !half_extents.is_finite()
				|| !orientation.is_finite()
				|| half_extents.x <= 0.0
				|| half_extents.y <= 0.0
				|| half_extents.z <= 0.0
			{
				return Err(PhysicsError::InvalidValue("invalid box field region"));
			}
			Ok(())
		}
	}
}

impl PhysicsWorld {
	fn collect_region_candidates(&mut self, region: &FieldRegion, layer_mask: u32) -> Vec<BodyHandle> {
		if layer_mask == 0 {
			return Vec::new();
		}
		match region {
			FieldRegion::Global => {
				self.refresh_handle_caches();
				self.dynamic_handles.clone()
			}
			FieldRegion::Sphere { center, radius } => self.overlap_sphere(*center, *radius, layer_mask),
			FieldRegion::Box {
				center,
				half_extents,
				orientation,
			} => self.overlap_box(*center, *half_extents, *orientation, layer_mask),
		}
	}

	/// Applies an instantaneous radial explosion impulse to matching dynamic bodies within `desc.radius`.
	///
	/// When `desc.occlusion_mask != 0`, casts a line-of-sight ray from `desc.center` toward each body
	/// and skips bodies blocked by non-trigger colliders matching `desc.occlusion_mask`.
	///
	/// Returns the affected [`BodyHandle`]s in deterministic sorted order.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `desc` contains invalid or non-finite parameters.
	pub fn apply_explosion(&mut self, desc: &ExplosionDesc) -> Result<Vec<BodyHandle>, PhysicsError> {
		if !desc.center.is_finite()
			|| !desc.radius.is_finite()
			|| desc.radius <= 0.0
			|| !desc.impulse.is_finite()
			|| desc.impulse < 0.0
			|| !desc.upwards_lift.is_finite()
		{
			return Err(PhysicsError::InvalidValue("invalid explosion descriptor"));
		}
		if desc.layer_mask == 0 || desc.impulse == 0.0 {
			return Ok(Vec::new());
		}

		let candidates = self.overlap_sphere(desc.center, desc.radius, desc.layer_mask);
		let mut affected = Vec::new();
		let effective_center = desc.center - Vec3::Y * desc.upwards_lift;

		for handle in candidates {
			let Some(dense) = self.storage.dense_index(handle) else {
				continue;
			};
			let state = self.storage.states[dense];
			let col = &self.storage.colliders[dense];
			if state.body_type != BodyType::Dynamic || col.is_trigger || (col.filter.layer & desc.layer_mask) == 0 {
				continue;
			}

			let pos = self.storage.poses[dense].position;
			let delta = pos - desc.center;
			let dist = delta.length();
			let attenuation = desc.falloff.evaluate(dist, desc.radius);
			if attenuation <= 0.0 {
				continue;
			}

			let mut hit_point = pos;
			if desc.occlusion_mask != 0 && dist > 1e-4 {
				let ray_dir = delta / dist;
				let hits = self.raycast_all(desc.center, ray_dir, dist, desc.occlusion_mask);
				let mut occluded = false;
				for hit in hits {
					let Some(hit_body) = hit.body else {
						continue;
					};
					let is_trigger = self
						.storage
						.dense_index(hit_body)
						.is_some_and(|d| self.storage.colliders[d].is_trigger);
					if is_trigger {
						continue;
					}
					if hit_body == handle {
						hit_point = hit.position;
						break;
					}
					if hit.distance < dist - 1e-3 {
						occluded = true;
						break;
					}
				}
				if occluded {
					continue;
				}
			}

			let dir = try_normalize_vec3(pos - effective_center).unwrap_or(Vec3::Y);
			let impulse_vec = dir * (desc.impulse * attenuation);
			let r = hit_point - pos;
			let mass = self.storage.masses_hot[dense];
			let motion = &mut self.storage.motions_hot[dense];
			motion.linear_velocity += impulse_vec * mass.inverse_mass;
			motion.angular_velocity += mass.inverse_inertia_tensor * r.cross(impulse_vec);
			self.wake_body_dense(handle, dense);
			affected.push(handle);
		}

		Ok(affected)
	}

	/// Applies directional aerodynamic wind drag (and optional deterministic spatial turbulence)
	/// to matching dynamic bodies inside `desc.region`.
	///
	/// Returns the affected [`BodyHandle`]s in deterministic sorted order.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `desc` contains invalid or non-finite parameters.
	pub fn apply_wind_field(&mut self, desc: &WindFieldDesc) -> Result<Vec<BodyHandle>, PhysicsError> {
		validate_region(&desc.region)?;
		if !desc.velocity.is_finite()
			|| !desc.drag_coefficient.is_finite()
			|| desc.drag_coefficient < 0.0
			|| !desc.turbulence.is_finite()
			|| desc.turbulence < 0.0
			|| !desc.time.is_finite()
		{
			return Err(PhysicsError::InvalidValue("invalid wind field descriptor"));
		}
		if desc.layer_mask == 0 || desc.drag_coefficient == 0.0 {
			return Ok(Vec::new());
		}

		let candidates = self.collect_region_candidates(&desc.region, desc.layer_mask);
		let mut affected = Vec::new();

		for handle in candidates {
			let Some(dense) = self.storage.dense_index(handle) else {
				continue;
			};
			let state = self.storage.states[dense];
			let col = &self.storage.colliders[dense];
			if state.body_type != BodyType::Dynamic || col.is_trigger || (col.filter.layer & desc.layer_mask) == 0 {
				continue;
			}

			let pose = self.storage.poses[dense];
			let gust = if desc.turbulence > 0.0 {
				Vec3::new(
					(pose.position.y * 0.7 + desc.time * 1.3).sin(),
					(pose.position.z * 0.7 + desc.time * 1.1).cos(),
					(pose.position.x * 0.7 + desc.time * 0.9).sin(),
				) * desc.turbulence
			} else {
				Vec3::ZERO
			};

			let wind_vel = desc.velocity + gust;
			let v_rel = wind_vel - self.storage.motions_hot[dense].linear_velocity;
			let speed = v_rel.length();
			if speed <= 1e-6 {
				continue;
			}
			let v_dir = v_rel / speed;
			let size = col.world_aabb(&pose).size();
			let projected_area =
				(v_dir.x.abs() * size.y * size.z + v_dir.y.abs() * size.x * size.z + v_dir.z.abs() * size.x * size.y)
					.max(1e-4);
			let force = v_rel * (0.5 * desc.drag_coefficient * projected_area * speed);
			if !force.is_finite() || force.length_squared() <= 1e-12 {
				continue;
			}

			self.storage.motions_cold[dense].external_force += force;
			self.wake_body_dense(handle, dense);
			affected.push(handle);
		}

		Ok(affected)
	}

	/// Applies a local or global gravity zone acceleration to matching dynamic bodies inside `desc.region`.
	///
	/// Returns the affected [`BodyHandle`]s in deterministic sorted order.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `desc` contains invalid or non-finite parameters.
	pub fn apply_gravity_zone(&mut self, desc: &GravityZoneDesc) -> Result<Vec<BodyHandle>, PhysicsError> {
		validate_region(&desc.region)?;
		if !desc.acceleration.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite gravity zone acceleration"));
		}
		if desc.layer_mask == 0 {
			return Ok(Vec::new());
		}

		let candidates = self.collect_region_candidates(&desc.region, desc.layer_mask);
		let mut affected = Vec::new();
		let world_g = self.acceleration_field;

		for handle in candidates {
			let Some(dense) = self.storage.dense_index(handle) else {
				continue;
			};
			let state = self.storage.states[dense];
			let col = &self.storage.colliders[dense];
			if state.body_type != BodyType::Dynamic || col.is_trigger || (col.filter.layer & desc.layer_mask) == 0 {
				continue;
			}

			let motion = &mut self.storage.motions_cold[dense];
			let net_acc = if desc.override_world_gravity {
				desc.acceleration - world_g * motion.gravity_scale
			} else {
				desc.acceleration
			};
			let force = net_acc * self.storage.masses_cold[dense].mass;
			if !force.is_finite() || force.length_squared() <= 1e-12 {
				continue;
			}

			motion.external_force += force;
			self.wake_body_dense(handle, dense);
			affected.push(handle);
		}

		Ok(affected)
	}

	/// Applies a continuous radial attraction (`strength < 0`) or repulsion (`strength > 0`) force
	/// field to matching dynamic bodies within `desc.radius`.
	///
	/// Returns the affected [`BodyHandle`]s in deterministic sorted order.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `desc` contains invalid or non-finite parameters.
	pub fn apply_radial_force_field(&mut self, desc: &RadialForceFieldDesc) -> Result<Vec<BodyHandle>, PhysicsError> {
		if !desc.center.is_finite() || !desc.radius.is_finite() || desc.radius <= 0.0 || !desc.strength.is_finite() {
			return Err(PhysicsError::InvalidValue("invalid radial force field descriptor"));
		}
		if desc.layer_mask == 0 || desc.strength == 0.0 {
			return Ok(Vec::new());
		}

		let candidates = self.overlap_sphere(desc.center, desc.radius, desc.layer_mask);
		let mut affected = Vec::new();

		for handle in candidates {
			let Some(dense) = self.storage.dense_index(handle) else {
				continue;
			};
			let state = self.storage.states[dense];
			let col = &self.storage.colliders[dense];
			if state.body_type != BodyType::Dynamic || col.is_trigger || (col.filter.layer & desc.layer_mask) == 0 {
				continue;
			}

			let delta = self.storage.poses[dense].position - desc.center;
			let dist = delta.length();
			if dist <= 1e-4 {
				continue;
			}
			let attenuation = desc.falloff.evaluate(dist, desc.radius);
			if attenuation <= 0.0 {
				continue;
			}

			let dir = delta / dist;
			let mass_scale = if desc.acceleration_mode {
				self.storage.masses_cold[dense].mass
			} else {
				1.0
			};
			let force = dir * (desc.strength * attenuation * mass_scale);
			if !force.is_finite() || force.length_squared() <= 1e-12 {
				continue;
			}

			self.storage.motions_cold[dense].external_force += force;
			self.wake_body_dense(handle, dense);
			affected.push(handle);
		}

		Ok(affected)
	}
}
