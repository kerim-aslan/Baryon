// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::PhysicsWorld;
use super::slice::SliceJointPolicy;
use crate::body::{BodyDesc, BodyRecord};
use baryon_collision::{SliceGeometryLimits, SlicePiece, VoronoiPattern, fracture_shape, slice_shape_planes};
use baryon_core::{BodyHandle, BodyType, JointHandle, PhysicsError};
use baryon_math::{Plane, Pose, Vec3, try_normalize_vec3};

/// Configuration options for [`PhysicsWorld::fracture_body`] and [`PhysicsWorld::slice_body_planes`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FractureOptions {
	/// Minimum acceptable piece volume in cubic meters (`>= 0`).
	pub min_volume: f32,
	/// Minimum acceptable dynamic piece mass in kilograms (`>= 0`).
	pub min_mass: f32,
	/// Minimum acceptable piece thickness in meters (`>= 0`).
	pub min_thickness: f32,
	/// Total radial burst impulse (N·s) distributed proportionally by shard mass
	/// (`delta_v = outward_impulse / original_mass`, `>= 0`).
	pub outward_impulse: f32,
	/// Policy for joints attached to the fractured body.
	pub joint_policy: SliceJointPolicy,
}

impl Default for FractureOptions {
	fn default() -> Self {
		let geo = SliceGeometryLimits::default();
		Self {
			min_volume: geo.min_volume,
			min_mass: 1e-4,
			min_thickness: geo.min_thickness,
			outward_impulse: 0.0,
			joint_policy: SliceJointPolicy::ReattachOrBreak,
		}
	}
}

/// One rigid-body shard spawned by [`PhysicsWorld::fracture_body`] or [`PhysicsWorld::slice_body_planes`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FracturePiece {
	/// Handle of the newly spawned shard body.
	pub body: BodyHandle,
	/// Geometric and volumetric properties (including renderable surface mesh) of this shard.
	pub piece: SlicePiece,
}

/// Result returned when a body is fractured into multiple independent rigid bodies.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FractureResult {
	/// Spawned shard bodies and their corresponding geometry/mass descriptors.
	pub pieces: Vec<FracturePiece>,
}

fn validate_fracture_options(options: &FractureOptions) -> Result<(), PhysicsError> {
	if !options.min_volume.is_finite()
		|| options.min_volume < 0.0
		|| !options.min_mass.is_finite()
		|| options.min_mass < 0.0
		|| !options.min_thickness.is_finite()
		|| options.min_thickness < 0.0
		|| !options.outward_impulse.is_finite()
		|| options.outward_impulse < 0.0
	{
		return Err(PhysicsError::InvalidValue("invalid fracture options"));
	}
	Ok(())
}

impl PhysicsWorld {
	/// Fractures an existing rigid body using a world-space [`VoronoiPattern`] into independent shards.
	///
	/// Coordinates in [`VoronoiPattern::ImpactClustered`] and [`VoronoiPattern::Custom`] are interpreted
	/// in **world space** and transformed into the body's local frame automatically.
	///
	/// Preserves total mass across surviving shards, linear and angular momentum
	/// ($v_i = v_0 + \omega_0 \times r_i$), exact Mirtich inertia tensors, materials, collision filters,
	/// damping, and body flags.
	///
	/// Returns `Ok(None)` without modifying the world if fewer than 2 valid shards survive `options`
	/// thresholds or if the body's shape is non-volumetric (`StaticMesh`, `Heightfield`, `Triangle`).
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::BodyNotFound`] if `handle` is not alive,
	/// [`PhysicsError::InvalidValue`] if `pattern` or `options` contain invalid/non-finite values, or
	/// [`PhysicsError::CapacityExceeded`] if spawning the extra shards would exceed `max_body_capacity`.
	pub fn fracture_body(
		&mut self,
		handle: BodyHandle,
		pattern: &VoronoiPattern,
		options: FractureOptions,
	) -> Result<Option<FractureResult>, PhysicsError> {
		validate_fracture_options(&options)?;
		match pattern {
			VoronoiPattern::Uniform { .. } => {}
			VoronoiPattern::ImpactClustered {
				impact_point,
				concentration,
				..
			} => {
				if !impact_point.is_finite() || !concentration.is_finite() || *concentration < 0.0 {
					return Err(PhysicsError::InvalidValue("invalid impact-clustered voronoi pattern"));
				}
			}
			VoronoiPattern::Custom(points) => {
				if points.iter().any(|p| !p.is_finite()) {
					return Err(PhysicsError::InvalidValue("non-finite custom voronoi site"));
				}
			}
		}

		let Some(dense) = self.storage.dense_index(handle) else {
			return Err(PhysicsError::BodyNotFound);
		};

		let old_pose = self.storage.poses[dense];
		let inv_orient = old_pose.orientation.conjugate();
		let to_local = |world_pt: Vec3| inv_orient * (world_pt - old_pose.position);

		let (local_pattern, fracture_origin_world) = match pattern {
			&VoronoiPattern::Uniform { cell_count, seed } => {
				(VoronoiPattern::Uniform { cell_count, seed }, old_pose.position)
			}
			&VoronoiPattern::ImpactClustered {
				impact_point,
				cell_count,
				concentration,
				seed,
			} => (
				VoronoiPattern::ImpactClustered {
					impact_point: to_local(impact_point),
					cell_count,
					concentration,
					seed,
				},
				impact_point,
			),
			VoronoiPattern::Custom(points) => (
				VoronoiPattern::Custom(points.iter().copied().map(to_local).collect()),
				old_pose.position,
			),
		};

		let limits = SliceGeometryLimits {
			min_volume: options.min_volume,
			min_thickness: options.min_thickness,
		};
		let pieces = fracture_shape(&self.storage.colliders[dense].shape, &local_pattern, limits);
		self.spawn_fracture_pieces(handle, dense, pieces, fracture_origin_world, options)
	}

	/// Sequentially slices an existing rigid body along multiple world-space planes.
	///
	/// All cuts are performed on an internal polyhedron before spawning the resulting convex shards,
	/// preserving total mass, momentum, inertia tensors, materials, collision filters, and flags.
	///
	/// Returns `Ok(None)` without modifying the world if fewer than 2 valid shards survive.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::BodyNotFound`] if `handle` is not alive,
	/// [`PhysicsError::InvalidValue`] if any plane in `world_planes` or `options` is invalid/non-finite, or
	/// [`PhysicsError::CapacityExceeded`] if spawning the extra shards would exceed `max_body_capacity`.
	pub fn slice_body_planes(
		&mut self,
		handle: BodyHandle,
		world_planes: &[Plane],
		options: FractureOptions,
	) -> Result<Option<FractureResult>, PhysicsError> {
		validate_fracture_options(&options)?;
		let mut sanitized_world_planes = Vec::with_capacity(world_planes.len());
		for &wp in world_planes {
			let Some(normal) = try_normalize_vec3(wp.normal) else {
				return Err(PhysicsError::InvalidValue("degenerate slice plane normal"));
			};
			if !wp.distance.is_finite() {
				return Err(PhysicsError::InvalidValue("non-finite slice plane distance"));
			}
			sanitized_world_planes.push(Plane {
				normal,
				distance: wp.distance,
			});
		}

		let Some(dense) = self.storage.dense_index(handle) else {
			return Err(PhysicsError::BodyNotFound);
		};

		let old_pose = self.storage.poses[dense];
		let inv_orient = old_pose.orientation.conjugate();
		let mut local_planes = Vec::with_capacity(sanitized_world_planes.len());
		for wp in sanitized_world_planes {
			let Some(local_normal) = try_normalize_vec3(inv_orient * wp.normal) else {
				continue;
			};
			let world_point = -wp.normal * wp.distance;
			let local_point = inv_orient * (world_point - old_pose.position);
			if let Some(lp) = Plane::try_from_point_normal(local_point, local_normal) {
				local_planes.push(lp);
			}
		}

		let limits = SliceGeometryLimits {
			min_volume: options.min_volume,
			min_thickness: options.min_thickness,
		};
		let pieces = slice_shape_planes(&self.storage.colliders[dense].shape, &local_planes, limits);
		self.spawn_fracture_pieces(handle, dense, pieces, old_pose.position, options)
	}

	fn spawn_fracture_pieces(
		&mut self,
		handle: BodyHandle,
		dense: usize,
		pieces: Vec<SlicePiece>,
		fracture_origin_world: Vec3,
		options: FractureOptions,
	) -> Result<Option<FractureResult>, PhysicsError> {
		if pieces.len() < 2 {
			return Ok(None);
		}

		let total_raw_vol: f32 = pieces.iter().map(|p| p.volume).sum();
		if !total_raw_vol.is_finite() || total_raw_vol <= 0.0 {
			return Ok(None);
		}

		let old_pose = self.storage.poses[dense];
		let old_motion = self.storage.motion(dense);
		let old_mass_props = self.storage.mass_props(dense);
		let old_material = self.storage.materials[dense];
		let old_state = self.storage.states[dense];
		let old_filter = self.storage.colliders[dense].filter;
		let old_is_trigger = self.storage.colliders[dense].is_trigger;

		let surviving: Vec<SlicePiece> = if old_state.body_type == BodyType::Dynamic {
			let old_mass = old_mass_props.mass;
			pieces
				.into_iter()
				.filter(|p| {
					let m = old_mass * (p.volume / total_raw_vol);
					m.is_finite() && m >= options.min_mass
				})
				.collect()
		} else {
			pieces
		};

		if surviving.len() < 2 {
			return Ok(None);
		}

		// Replacing 1 body with N shards increases live body count by (N - 1).
		if let Some(cap) = self.max_body_capacity
			&& self.storage.len() + surviving.len() - 1 > cap
		{
			return Err(PhysicsError::CapacityExceeded);
		}

		let surviving_vol: f32 = surviving.iter().map(|p| p.volume).sum();
		if !surviving_vol.is_finite() || surviving_vol <= 0.0 {
			return Ok(None);
		}

		let n = surviving.len();
		let mut shard_masses = Vec::with_capacity(n);
		if old_state.body_type == BodyType::Dynamic {
			let old_mass = old_mass_props.mass;
			let mut sum_prev = 0.0_f32;
			for (i, piece) in surviving.iter().enumerate() {
				let m = if i + 1 == n {
					let rem = old_mass - sum_prev;
					if rem.is_finite() && rem >= options.min_mass * 0.5 {
						rem
					} else {
						old_mass * (piece.volume / surviving_vol)
					}
				} else {
					let m = old_mass * (piece.volume / surviving_vol);
					sum_prev += m;
					m
				};
				shard_masses.push(m);
			}
		} else {
			let base = old_mass_props.mass.max(1.0);
			for piece in &surviving {
				shard_masses.push((base * (piece.volume / surviving_vol)).max(1e-4));
			}
		}

		let old_mass = old_mass_props.mass;
		let mut shard_records = Vec::with_capacity(n);
		for (piece, &mass) in surviving.iter().zip(shard_masses.iter()) {
			let world_pos = old_pose.transform_point(piece.local_offset);
			let r = world_pos - old_pose.position;
			let mut lin_vel = old_motion.linear_velocity + old_motion.angular_velocity.cross(r);
			if old_state.body_type == BodyType::Dynamic && options.outward_impulse > 0.0 && old_mass > 0.0 {
				let dir = try_normalize_vec3(world_pos - fracture_origin_world)
					.or_else(|| try_normalize_vec3(world_pos - old_pose.position))
					.unwrap_or(Vec3::Y);
				lin_vel += dir * (options.outward_impulse / old_mass);
			}

			let desc = BodyDesc {
				pose: Pose::new(world_pos, old_pose.orientation),
				shape: piece.shape.clone(),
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

			let mut record = BodyRecord::from_desc(desc)?;
			let exact_i = piece.unit_inertia * mass;
			if record.mass_props.set_local_inertia(exact_i).is_ok() {
				let st = record.state;
				let orient = record.pose.orientation;
				record
					.mass_props
					.update_world_inertia(orient, st.body_type, st.locked_axes);
			}
			record.state.ccd_motion_threshold = old_state.ccd_motion_threshold;
			shard_records.push(record);
		}

		// Detach joints scheduled for reattachment BEFORE destroying the original body.
		let mut joints_to_reattach: Vec<(JointHandle, bool, usize, BodyHandle)> = Vec::new();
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
					let mut best_idx = 0usize;
					let mut best_dist_sq = f32::INFINITY;
					for (i, piece) in surviving.iter().enumerate() {
						let d_sq = (piece.local_offset - anchor).length_squared();
						if d_sq < best_dist_sq {
							best_dist_sq = d_sq;
							best_idx = i;
						}
					}
					joints_to_reattach.push((jh, is_a, best_idx, other_body));
				} else {
					retained.push(jh);
				}
			}
			*jlist = retained;
		}

		// Destroy the original body (also wakes neighboring sleeping islands and cleans up manifolds).
		self.destroy_body(handle)?;

		let mut spawned_handles = Vec::with_capacity(n);
		for record in shard_records {
			spawned_handles.push(self.insert_body_record(record));
		}

		let mut joint_wake_seeds: Vec<BodyHandle> = Vec::with_capacity(joints_to_reattach.len());
		for (jh, is_a, shard_idx, other_body) in joints_to_reattach {
			let target_body = spawned_handles[shard_idx];
			let offset = surviving[shard_idx].local_offset;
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

		let result_pieces = spawned_handles
			.into_iter()
			.zip(surviving)
			.map(|(body, piece)| FracturePiece { body, piece })
			.collect();

		Ok(Some(FractureResult { pieces: result_pieces }))
	}
}
