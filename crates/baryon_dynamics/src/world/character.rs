// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{PhysicsWorld, QueryFilter};
use baryon_collision::{Shape, SweepHit};
use baryon_core::{BodyHandle, BodyType, PhysicsError};
use baryon_math::{Pose, Quat, Vec3, try_normalize_vec3};
use core::cmp::Ordering;
use core::f32::consts::{FRAC_PI_2, FRAC_PI_4};

/// Configuration parameters for [`KinematicCharacterController`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CharacterControllerConfig {
	/// Normalized world-space up direction (default `+Y`).
	pub up: Vec3,
	/// Safety margin kept between the character collider and world geometry (m, `> 1e-5`).
	pub skin_width: f32,
	/// Maximum walkable slope angle from `up` in radians (default `PI / 4`, i.e., 45 degrees).
	pub max_slope_angle: f32,
	/// Maximum vertical step height the character can climb automatically (m, `>= 0`).
	pub max_step_height: f32,
	/// Minimum forward tread clearance required to accept a step-up (m, `>= 0`).
	pub min_step_depth: f32,
	/// Maximum downward sweep distance used to snap a grounded character onto slopes/stairs (m, `>= 0`).
	pub snap_to_ground_distance: f32,
	/// Maximum iterative collide-and-slide passes per movement phase (`1..=16`).
	pub max_slide_iterations: usize,
	/// Maximum iterative depenetration passes at the start of each move (`1..=16`).
	pub max_depenetration_iterations: usize,
	/// Effective character mass used when computing dynamic body push impulses (kg, `>= 0`).
	pub character_mass: f32,
	/// Maximum pushing force exerted against contacted dynamic rigid bodies (N, `>= 0`).
	pub push_force: f32,
	/// Spatial query filter controlling layers, triggers, and body types.
	pub query_filter: QueryFilter,
	/// Enables automatic stair/curb step-up.
	pub auto_step_enabled: bool,
	/// Enables downward ground snapping when moving horizontally or downhill while previously grounded.
	pub snap_to_ground_enabled: bool,
}

impl Default for CharacterControllerConfig {
	#[inline]
	fn default() -> Self {
		Self {
			up: Vec3::Y,
			skin_width: 0.015,
			max_slope_angle: FRAC_PI_4,
			max_step_height: 0.35,
			min_step_depth: 0.10,
			snap_to_ground_distance: 0.25,
			max_slide_iterations: 5,
			max_depenetration_iterations: 4,
			character_mass: 70.0,
			push_force: 600.0,
			query_filter: QueryFilter::solid_only(),
			auto_step_enabled: true,
			snap_to_ground_enabled: true,
		}
	}
}

/// Contact event recorded during a [`KinematicCharacterController::move_character`] step.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CharacterContact {
	/// Handle of the contacted body, if available.
	pub body: Option<BodyHandle>,
	/// Body type of the contacted body, if still alive during the query.
	pub body_type: Option<BodyType>,
	/// World-space contact point on the contacted body's surface.
	pub point: Vec3,
	/// World-space outward unit normal pointing from the contacted body toward the character.
	pub normal: Vec3,
	/// Angle between `normal` and the controller's `up` axis in radians.
	pub slope_angle: f32,
	/// `true` if `slope_angle <= max_slope_angle`.
	pub is_walkable: bool,
	/// `true` if the contacted body is [`BodyType::Dynamic`].
	pub is_dynamic: bool,
}

/// Grounding telemetry tracked by [`KinematicCharacterController`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GroundState {
	/// `true` if the character is supported by a walkable surface.
	pub grounded: bool,
	/// `true` if the character is touching an upward-facing surface steeper than `max_slope_angle`.
	pub on_steep_slope: bool,
	/// Handle of the supporting ground body, if grounded.
	pub ground_body: Option<BodyHandle>,
	/// World-space contact point on the supporting surface.
	pub ground_point: Vec3,
	/// World-space unit normal of the supporting surface.
	pub ground_normal: Vec3,
	/// Angle between `ground_normal` and `up` in radians.
	pub slope_angle: f32,
}

impl Default for GroundState {
	#[inline]
	fn default() -> Self {
		Self {
			grounded: false,
			on_steep_slope: false,
			ground_body: None,
			ground_point: Vec3::ZERO,
			ground_normal: Vec3::Y,
			slope_angle: 0.0,
		}
	}
}

/// Detailed movement telemetry returned by [`KinematicCharacterController::move_character`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CharacterMoveResult {
	/// Final world-space pose of the character after the move.
	pub pose: Pose,
	/// Total world-space position delta actually traveled during this step (including platform carry and snapping).
	pub effective_displacement: Vec3,
	/// `effective_displacement / dt` (or [`Vec3::ZERO`] when `dt <= 0`).
	pub effective_velocity: Vec3,
	/// Updated ground support telemetry.
	pub ground: GroundState,
	/// `true` if a non-walkable wall or steep slope blocked or redirected motion.
	pub hit_wall: bool,
	/// `true` if an overhead ceiling surface was contacted.
	pub hit_ceiling: bool,
	/// `true` if automatic step-up climbed onto a stair/curb during this move.
	pub stepped_up: bool,
	/// `true` if downward ground snapping pulled the character onto a surface.
	pub snapped_to_ground: bool,
	/// World-space displacement applied from a moving/rotating supporting platform.
	pub platform_displacement: Vec3,
	/// `true` if initial overlap recovery left no remaining intersections.
	pub depenetration_resolved: bool,
	/// Deterministically ordered list of surface contacts encountered during this move.
	pub contacts: Vec<CharacterContact>,
}

/// Deterministic Kinematic Character Controller (KCC) supporting body-backed (`BodyType::Kinematic`)
/// and bodyless virtual operation with multi-plane collide-and-slide, crease projection, auto step-up,
/// slope limits, ground snapping, moving/rotating platform carry, dynamic body pushing, and shape resizing.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KinematicCharacterController {
	body: Option<BodyHandle>,
	pose: Pose,
	shape: Shape,
	config: CharacterControllerConfig,
	ground_state: GroundState,
	prev_ground_body: Option<BodyHandle>,
	prev_ground_pose: Option<Pose>,
}

fn validate_config(mut cfg: CharacterControllerConfig) -> Result<CharacterControllerConfig, PhysicsError> {
	let Some(up) = try_normalize_vec3(cfg.up) else {
		return Err(PhysicsError::InvalidValue("degenerate character up vector"));
	};
	cfg.up = up;

	if !cfg.skin_width.is_finite()
		|| cfg.skin_width <= 1e-5
		|| !cfg.max_slope_angle.is_finite()
		|| !(0.0..=(FRAC_PI_2 - 1e-3)).contains(&cfg.max_slope_angle)
		|| !cfg.max_step_height.is_finite()
		|| cfg.max_step_height < 0.0
		|| !cfg.min_step_depth.is_finite()
		|| cfg.min_step_depth < 0.0
		|| !cfg.snap_to_ground_distance.is_finite()
		|| cfg.snap_to_ground_distance < 0.0
		|| !cfg.character_mass.is_finite()
		|| cfg.character_mass < 0.0
		|| !cfg.push_force.is_finite()
		|| cfg.push_force < 0.0
		|| !(1..=16).contains(&cfg.max_slide_iterations)
		|| !(1..=16).contains(&cfg.max_depenetration_iterations)
	{
		return Err(PhysicsError::InvalidValue("invalid character controller configuration"));
	}

	Ok(cfg)
}

fn validate_character_shape(shape: &Shape) -> Result<(), PhysicsError> {
	if matches!(shape, Shape::StaticMesh(_) | Shape::Heightfield(_)) {
		return Err(PhysicsError::InvalidValue(
			"character shape cannot be StaticMesh or Heightfield",
		));
	}
	Ok(())
}

impl KinematicCharacterController {
	/// Constructs a body-backed controller bound to an existing [`BodyType::Kinematic`] body.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::BodyNotFound`] if `body` is not alive, or [`PhysicsError::InvalidValue`]
	/// if `config` is invalid, `body` is not [`BodyType::Kinematic`], or its collider is non-convex terrain.
	pub fn from_body(
		world: &PhysicsWorld,
		body: BodyHandle,
		config: CharacterControllerConfig,
	) -> Result<Self, PhysicsError> {
		let config = validate_config(config)?;
		let view = world.body(body)?;
		if view.body_type() != BodyType::Kinematic {
			return Err(PhysicsError::InvalidValue("character body must have BodyType::Kinematic"));
		}
		validate_character_shape(&view.collider.shape)?;
		let pose = *view.pose;
		let shape = view.collider.shape.clone();
		let mut ground_state = GroundState::default();
		ground_state.ground_normal = config.up;
		Ok(Self {
			body: Some(body),
			pose,
			shape,
			config,
			ground_state,
			prev_ground_body: None,
			prev_ground_pose: None,
		})
	}

	/// Constructs a standalone virtual controller without a backing body in [`PhysicsWorld`].
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `config` is invalid, `initial_pose` is non-finite,
	/// or `shape` is `StaticMesh` / `Heightfield`.
	pub fn virtual_character(
		shape: Shape,
		initial_pose: Pose,
		config: CharacterControllerConfig,
	) -> Result<Self, PhysicsError> {
		let config = validate_config(config)?;
		if !initial_pose.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite initial character pose"));
		}
		validate_character_shape(&shape)?;
		let mut ground_state = GroundState::default();
		ground_state.ground_normal = config.up;
		Ok(Self {
			body: None,
			pose: initial_pose,
			shape,
			config,
			ground_state,
			prev_ground_body: None,
			prev_ground_pose: None,
		})
	}

	/// Returns the bound kinematic [`BodyHandle`], or `None` for a virtual character.
	#[inline]
	#[must_use]
	pub const fn body(&self) -> Option<BodyHandle> {
		self.body
	}

	/// Returns the character's current world-space pose.
	#[inline]
	#[must_use]
	pub const fn pose(&self) -> Pose {
		self.pose
	}

	/// Returns the character's current world-space position.
	#[inline]
	#[must_use]
	pub const fn position(&self) -> Vec3 {
		self.pose.position
	}

	/// Returns the character's current world-space orientation.
	#[inline]
	#[must_use]
	pub const fn orientation(&self) -> Quat {
		self.pose.orientation
	}

	/// Borrows the character's active collision shape.
	#[inline]
	#[must_use]
	pub const fn shape(&self) -> &Shape {
		&self.shape
	}

	/// Borrows the active controller configuration.
	#[inline]
	#[must_use]
	pub const fn config(&self) -> &CharacterControllerConfig {
		&self.config
	}

	/// Returns the most recent ground state telemetry.
	#[inline]
	#[must_use]
	pub const fn ground_state(&self) -> GroundState {
		self.ground_state
	}

	/// Returns `true` if the character is currently grounded on a walkable surface.
	#[inline]
	#[must_use]
	pub const fn is_grounded(&self) -> bool {
		self.ground_state.grounded
	}

	/// Replaces the controller configuration after validating all fields.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if any configuration field is invalid or non-finite.
	pub fn set_config(&mut self, config: CharacterControllerConfig) -> Result<(), PhysicsError> {
		self.config = validate_config(config)?;
		Ok(())
	}

	/// Teleports the character to `pose`, clearing platform carry state and syncing any bound kinematic body.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `pose` is non-finite, or [`PhysicsError::BodyNotFound`]
	/// if the bound kinematic body was destroyed.
	pub fn set_pose(&mut self, world: &mut PhysicsWorld, pose: Pose) -> Result<(), PhysicsError> {
		if !pose.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite character pose"));
		}
		if let Some(handle) = self.body {
			let mut bm = world.body_mut(handle)?;
			bm.set_pose(pose)?;
			bm.set_linear_velocity(Vec3::ZERO)?;
			bm.set_angular_velocity(Vec3::ZERO)?;
		}
		self.pose = pose;
		self.prev_ground_body = None;
		self.prev_ground_pose = None;
		Ok(())
	}

	/// Attempts to change the character's collision shape (e.g. crouch/uncrouch) while keeping the
	/// lowest point along `up` anchored at the same elevation.
	///
	/// Returns `Ok(true)` if clear of obstacles and applied, or `Ok(false)` if blocked by geometry.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `new_shape` is `StaticMesh` / `Heightfield`, or
	/// [`PhysicsError::BodyNotFound`] if the bound kinematic body was destroyed.
	pub fn try_set_shape(&mut self, world: &mut PhysicsWorld, new_shape: Shape) -> Result<bool, PhysicsError> {
		validate_character_shape(&new_shape)?;
		if let Some(handle) = self.body {
			let view = world.body(handle)?;
			self.pose = *view.pose;
			self.shape = view.collider.shape.clone();
		}
		let rot_only = Pose::new(Vec3::ZERO, self.pose.orientation);
		let up = self.config.up;
		let old_min = self.shape.support_point(&rot_only, -up).dot(up);
		let new_min = new_shape.support_point(&rot_only, -up).dot(up);
		let offset = up * (old_min - new_min);
		self.try_set_shape_with_offset(world, new_shape, offset)
	}

	/// Attempts to change the character's collision shape while shifting the pose by `pose_offset`.
	///
	/// Returns `Ok(true)` if the new shape at the offset pose has no solid overlaps, or `Ok(false)` if blocked.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `new_shape` is non-convex terrain or `pose_offset` is non-finite,
	/// or [`PhysicsError::BodyNotFound`] if the bound kinematic body was destroyed.
	pub fn try_set_shape_with_offset(
		&mut self,
		world: &mut PhysicsWorld,
		new_shape: Shape,
		pose_offset: Vec3,
	) -> Result<bool, PhysicsError> {
		validate_character_shape(&new_shape)?;
		if !pose_offset.is_finite() {
			return Err(PhysicsError::InvalidValue("non-finite shape pose offset"));
		}
		if let Some(handle) = self.body {
			let view = world.body(handle)?;
			self.pose = *view.pose;
		}
		let candidate_pose = Pose::new(self.pose.position + pose_offset, self.pose.orientation);
		let filter = self.effective_filter();
		let test_pose = Pose::new(
			candidate_pose.position + self.config.up * (self.config.skin_width * 0.5),
			candidate_pose.orientation,
		);
		if !world
			.overlap_shape_filtered(&new_shape, &test_pose, filter)
			.is_empty()
		{
			return Ok(false);
		}

		if let Some(handle) = self.body {
			let mut bm = world.body_mut(handle)?;
			bm.set_shape(new_shape.clone());
			bm.set_pose(candidate_pose)?;
			bm.set_linear_velocity(Vec3::ZERO)?;
			bm.set_angular_velocity(Vec3::ZERO)?;
		}
		self.shape = new_shape;
		self.pose = candidate_pose;
		Ok(true)
	}

	/// Advances the character by desired `displacement` over timestep `dt` using deterministic
	/// platform carry, depenetration, multi-plane collide-and-slide, step-up, ground snapping,
	/// and dynamic body impulse transfer.
	pub fn move_character(&mut self, world: &mut PhysicsWorld, displacement: Vec3, dt: f32) -> CharacterMoveResult {
		if let Some(handle) = self.body
			&& let Ok(view) = world.body(handle)
		{
			self.pose = *view.pose;
			self.shape = view.collider.shape.clone();
		}

		let disp = if displacement.is_finite() {
			displacement
		} else {
			Vec3::ZERO
		};
		let safe_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
		let up = self.config.up;
		let skin = self.config.skin_width;
		let cos_max_slope = self.config.max_slope_angle.cos();
		let filter = self.effective_filter();
		let start_pose = self.pose;
		let was_grounded = self.ground_state.grounded;

		let mut cur_pose = start_pose;
		let mut contacts: Vec<CharacterContact> = Vec::new();
		let mut dynamic_contacts: Vec<CharacterContact> = Vec::new();

		// Stage 1: Moving & rotating platform carry.
		let mut platform_displacement = Vec3::ZERO;
		if let (Some(gb), Some(prev_gp)) = (self.prev_ground_body, self.prev_ground_pose)
			&& let Ok(gv) = world.body(gb)
		{
			let cur_gp = *gv.pose;
			if prev_gp != cur_gp {
				let local_pos = prev_gp.inverse_transform_point(cur_pose.position);
				let carried_pos = cur_gp.transform_point(local_pos);
				let platform_delta = carried_pos - cur_pose.position;

				let mut dq = cur_gp.orientation * prev_gp.orientation.conjugate();
				if dq.w < 0.0 {
					dq = -dq;
				}
				let twist_proj = up * Vec3::new(dq.x, dq.y, dq.z).dot(up);
				let twist = Quat::from_xyzw(twist_proj.x, twist_proj.y, twist_proj.z, dq.w);
				if twist.length_squared() > 1e-12 {
					cur_pose.orientation = (twist.normalize() * cur_pose.orientation).normalize();
				}

				let pd_len = platform_delta.length();
				if pd_len > 1e-6 {
					let pd_dir = platform_delta / pd_len;
					let before_carry = cur_pose.position;
					if let Some(hit) = world.sweep_shape_with_predicate(
						&self.shape,
						&cur_pose,
						pd_dir,
						pd_len + skin,
						filter,
						|h| h != gb,
					) {
						let travel = safe_sweep_travel(hit.distance, pd_len, pd_dir, hit.normal, skin);
						cur_pose.position += pd_dir * travel;
						let c = build_contact(world, up, cos_max_slope, hit.body, hit.point, hit.normal);
						record_contact(&mut contacts, &mut dynamic_contacts, c);
					} else {
						cur_pose.position += platform_delta;
					}
					platform_displacement = cur_pose.position - before_carry;
				}
			}
		}
		let platform_vel = if safe_dt > 1e-6 {
			platform_displacement / safe_dt
		} else {
			Vec3::ZERO
		};

		// Stage 2: Deterministic depenetration recovery (Static/Kinematic prioritized over Dynamic).
		let solid_filter = filter.with_dynamic(false);
		let mut solid_resolved = true;
		if solid_filter.include_static || solid_filter.include_kinematic {
			let dep_solid =
				world.depenetrate_shape(&self.shape, &cur_pose, solid_filter, self.config.max_depenetration_iterations);
			solid_resolved = dep_solid.resolved;
			cur_pose.position += dep_solid.translation;
			for hit in &dep_solid.hits {
				let c = build_contact(world, up, cos_max_slope, hit.body, hit.point, hit.normal);
				record_contact(&mut contacts, &mut dynamic_contacts, c);
			}
		}

		let dyn_filter = filter.with_static(false).with_kinematic(false);
		let mut dyn_resolved = true;
		if dyn_filter.include_dynamic {
			let dep_dyn =
				world.depenetrate_shape(&self.shape, &cur_pose, dyn_filter, self.config.max_depenetration_iterations);
			dyn_resolved = dep_dyn.resolved;
			for hit in &dep_dyn.hits {
				let c = build_contact(world, up, cos_max_slope, hit.body, hit.point, hit.normal);
				record_contact(&mut contacts, &mut dynamic_contacts, c);
			}
			let dyn_len = dep_dyn.translation.length();
			if dyn_len > 1e-6 {
				let dyn_dir = dep_dyn.translation / dyn_len;
				if solid_filter.include_static || solid_filter.include_kinematic {
					let travel = world
						.sweep_shape_filtered(&self.shape, &cur_pose, dyn_dir, dyn_len + skin, solid_filter)
						.map_or(dyn_len, |h| safe_sweep_travel(h.distance, dyn_len, dyn_dir, h.normal, skin));
					cur_pose.position += dyn_dir * travel;
				} else {
					cur_pose.position += dep_dyn.translation;
				}
			}
		}
		let depenetration_resolved = solid_resolved && dyn_resolved;

		// Stage 3 & 4: Split Horizontal + Vertical Multi-Plane Collide-and-Slide + Step-Up.
		let vert_mag = disp.dot(up);
		let disp_vert = up * vert_mag;
		let disp_horiz = disp - disp_vert;

		let mut ground = GroundState {
			grounded: false,
			on_steep_slope: false,
			ground_body: None,
			ground_point: Vec3::ZERO,
			ground_normal: up,
			slope_angle: 0.0,
		};
		let mut hit_wall = false;
		let mut hit_ceiling = false;
		let mut stepped_up = false;
		let mut snapped_to_ground = false;

		// Phase A: Horizontal movement with step-up and crease-aware slide.
		if disp_horiz.length_squared() > 1e-10 {
			let orig_horiz = disp_horiz;
			let mut remaining = disp_horiz;
			let mut planes: Vec<Vec3> = Vec::with_capacity(self.config.max_slide_iterations);
			let mut nudge_count = 0usize;

			for _ in 0..self.config.max_slide_iterations {
				let rem_len = remaining.length();
				if rem_len <= 1e-5 {
					break;
				}
				let dir = remaining / rem_len;
				let Some(hit) = world.sweep_shape_filtered(&self.shape, &cur_pose, dir, rem_len + skin, filter) else {
					cur_pose.position += remaining;
					break;
				};

				let c = build_contact(world, up, cos_max_slope, hit.body, hit.point, hit.normal);
				record_contact(&mut contacts, &mut dynamic_contacts, c);

				if hit.distance <= 1e-4 && dir.dot(hit.normal) >= -1e-4 && nudge_count < 2 {
					nudge_count += 1;
					let nudged = Pose::new(cur_pose.position + hit.normal * (skin * 0.5), cur_pose.orientation);
					if world.overlap_shape_filtered(&self.shape, &nudged, filter).is_empty() {
						cur_pose = nudged;
						continue;
					}
				}

				let travel = safe_sweep_travel(hit.distance, rem_len, dir, hit.normal, skin);
				cur_pose.position += dir * travel;
				remaining -= dir * travel;

				let normal_up = hit.normal.dot(up);
				let walkable = normal_up >= cos_max_slope - 1e-4;
				let slide_normal = if walkable {
					update_ground(&mut ground, &hit, up);
					hit.normal
				} else if normal_up <= -0.5 {
					hit_ceiling = true;
					hit.normal
				} else {
					hit_wall = true;
					if normal_up > 0.0 {
						ground.on_steep_slope = true;
					}

					if self.config.auto_step_enabled
						&& self.config.max_step_height > 1e-4
						&& !stepped_up
						&& (was_grounded || ground.grounded)
						&& normal_up > -0.35
						&& remaining.length() > 1e-4
						&& let Some((landed_pose, step_fwd, step_ground)) =
							self.try_step_up(world, &cur_pose, remaining, filter)
					{
						cur_pose = landed_pose;
						stepped_up = true;
						ground = step_ground;
						remaining -= step_fwd;
						planes.clear();
						continue;
					}

					if normal_up > 0.0 {
						try_normalize_vec3(hit.normal - up * normal_up).unwrap_or(hit.normal)
					} else {
						hit.normal
					}
				};

				remaining = project_slide_planes(remaining, orig_horiz, slide_normal, &mut planes);
				if remaining.length_squared() <= 1e-10 {
					break;
				}
			}
		}

		// Phase B: Vertical movement (jump / gravity).
		let mut hit_ground_in_phase_b = false;
		if vert_mag > 1e-5 {
			ground.grounded = false;
			let mut remaining = disp_vert;
			let mut planes: Vec<Vec3> = Vec::with_capacity(self.config.max_slide_iterations);
			for _ in 0..self.config.max_slide_iterations {
				let rem_len = remaining.length();
				if rem_len <= 1e-5 {
					break;
				}
				let dir = remaining / rem_len;
				let Some(hit) = world.sweep_shape_filtered(&self.shape, &cur_pose, dir, rem_len + skin, filter) else {
					cur_pose.position += remaining;
					break;
				};
				let c = build_contact(world, up, cos_max_slope, hit.body, hit.point, hit.normal);
				record_contact(&mut contacts, &mut dynamic_contacts, c);

				let travel = safe_sweep_travel(hit.distance, rem_len, dir, hit.normal, skin);
				cur_pose.position += dir * travel;
				remaining -= dir * travel;

				if hit.normal.dot(up) <= -0.5 {
					hit_ceiling = true;
				} else if hit.normal.dot(up) < cos_max_slope - 1e-4 {
					hit_wall = true;
				}
				remaining = project_slide_planes(remaining, disp_vert, hit.normal, &mut planes);
				if remaining.length_squared() <= 1e-10 {
					break;
				}
			}
		} else if vert_mag < -1e-5 && !stepped_up {
			let mut remaining = disp_vert;
			let mut planes: Vec<Vec3> = Vec::with_capacity(self.config.max_slide_iterations);
			for _ in 0..self.config.max_slide_iterations {
				let rem_len = remaining.length();
				if rem_len <= 1e-5 {
					break;
				}
				let dir = remaining / rem_len;
				let Some(hit) = world.sweep_shape_filtered(&self.shape, &cur_pose, dir, rem_len + skin, filter) else {
					cur_pose.position += remaining;
					break;
				};
				let c = build_contact(world, up, cos_max_slope, hit.body, hit.point, hit.normal);
				record_contact(&mut contacts, &mut dynamic_contacts, c);

				let travel = safe_sweep_travel(hit.distance, rem_len, dir, hit.normal, skin);
				cur_pose.position += dir * travel;
				remaining -= dir * travel;

				let normal_up = hit.normal.dot(up);
				if normal_up >= cos_max_slope - 1e-4 {
					update_ground(&mut ground, &hit, up);
					hit_ground_in_phase_b = true;
					break;
				}

				if normal_up > 0.0 {
					ground.on_steep_slope = true;
					hit_wall = true;
				} else if normal_up <= -0.5 {
					hit_ceiling = true;
				} else {
					hit_wall = true;
				}

				remaining = project_slide_planes(remaining, disp_vert, hit.normal, &mut planes);
				if remaining.length_squared() <= 1e-10 {
					break;
				}
			}
		}

		// Stage 5: Ground snapping & stationary ground probe.
		if !hit_ground_in_phase_b && !stepped_up && vert_mag <= 1e-4 {
			let should_snap =
				was_grounded && self.config.snap_to_ground_enabled && self.config.snap_to_ground_distance > 0.0;
			let probe_dist = if should_snap {
				self.config.snap_to_ground_distance + skin
			} else {
				skin * 2.0
			};
			if let Some(hit) = world.sweep_shape_filtered(&self.shape, &cur_pose, -up, probe_dist, filter) {
				let c = build_contact(world, up, cos_max_slope, hit.body, hit.point, hit.normal);
				record_contact(&mut contacts, &mut dynamic_contacts, c);

				let normal_up = hit.normal.dot(up);
				if normal_up >= cos_max_slope - 1e-4 {
					if should_snap {
						let snap_travel = safe_sweep_travel(
							hit.distance,
							self.config.snap_to_ground_distance,
							-up,
							hit.normal,
							skin,
						);
						if snap_travel > 1e-5 {
							cur_pose.position -= up * snap_travel;
							snapped_to_ground = true;
						}
						update_ground(&mut ground, &hit, up);
					} else if hit.distance <= skin * 1.5 {
						update_ground(&mut ground, &hit, up);
					}
				} else if normal_up > 0.0 {
					ground.on_steep_slope = true;
				}
			}
		}

		// Stage 6: Controlled dynamic rigid-body push impulses.
		if safe_dt > 1e-6 && self.config.character_mass > 0.0 && self.config.push_force > 0.0 && !dynamic_contacts.is_empty()
		{
			let char_vel = disp / safe_dt + platform_vel;
			let mut best_per_body: Vec<(BodyHandle, f32, Vec3, Vec3)> = Vec::new();
			dynamic_contacts.sort_by(|a, b| a.body.cmp(&b.body));
			for dc in &dynamic_contacts {
				let Some(bh) = dc.body else {
					continue;
				};
				let Ok(view) = world.body(bh) else {
					continue;
				};
				if view.body_type() != BodyType::Dynamic {
					continue;
				}
				let push_dir = -dc.normal;
				let r = dc.point - view.pose.position;
				let body_vel_at_pt = view.motion.linear_velocity + view.motion.angular_velocity.cross(r);
				let v_approach = (char_vel - body_vel_at_pt).dot(push_dir);
				if v_approach <= 1e-3 {
					continue;
				}
				if let Some(last) = best_per_body.last_mut().filter(|e| e.0 == bh) {
					if v_approach > last.1 {
						*last = (bh, v_approach, dc.point, push_dir);
					}
				} else {
					best_per_body.push((bh, v_approach, dc.point, push_dir));
				}
			}

			for (bh, v_approach, point, push_dir) in best_per_body {
				let impulse = {
					let Ok(view) = world.body(bh) else {
						continue;
					};
					let r = point - view.pose.position;
					let rn = r.cross(push_dir);
					let inv_m_body_eff =
						view.mass_props.inverse_mass + rn.dot(view.mass_props.inverse_inertia_tensor * rn);
					if inv_m_body_eff <= 1e-8 {
						continue;
					}
					let m_eff = (self.config.character_mass.recip() + inv_m_body_eff).recip();
					let j = (m_eff * v_approach).min(self.config.push_force * safe_dt);
					push_dir * j
				};
				if impulse.is_finite()
					&& let Ok(mut bm) = world.body_mut(bh)
				{
					let _ = bm.apply_impulse_at_point(impulse, point);
				}
			}
		}

		// Stage 7: Commit state & synchronize bound kinematic body without double-integration.
		self.pose = cur_pose;
		self.ground_state = ground;
		if ground.grounded {
			self.prev_ground_body = ground.ground_body;
			self.prev_ground_pose = ground.ground_body.and_then(|gb| world.body(gb).ok().map(|v| *v.pose));
		} else {
			self.prev_ground_body = None;
			self.prev_ground_pose = None;
		}

		if let Some(handle) = self.body
			&& let Ok(mut bm) = world.body_mut(handle)
		{
			let _ = bm.set_pose(cur_pose);
			let _ = bm.set_linear_velocity(Vec3::ZERO);
			let _ = bm.set_angular_velocity(Vec3::ZERO);
		}

		sort_and_dedup_contacts(&mut contacts);
		let effective_displacement = cur_pose.position - start_pose.position;
		let effective_velocity = if safe_dt > 1e-6 {
			effective_displacement / safe_dt
		} else {
			Vec3::ZERO
		};

		CharacterMoveResult {
			pose: cur_pose,
			effective_displacement,
			effective_velocity,
			ground,
			hit_wall,
			hit_ceiling,
			stepped_up,
			snapped_to_ground,
			platform_displacement,
			depenetration_resolved,
			contacts,
		}
	}

	fn effective_filter(&self) -> QueryFilter {
		self.body
			.map_or(self.config.query_filter, |h| self.config.query_filter.with_exclude_body(h))
	}

	fn try_step_up(
		&self,
		world: &PhysicsWorld,
		cur_pose: &Pose,
		remaining: Vec3,
		filter: QueryFilter,
	) -> Option<(Pose, Vec3, GroundState)> {
		let up = self.config.up;
		let skin = self.config.skin_width;
		let cos_max_slope = self.config.max_slope_angle.cos();

		let up_dist = match world.sweep_shape_filtered(
			&self.shape,
			cur_pose,
			up,
			self.config.max_step_height + skin,
			filter,
		) {
			Some(h) => safe_sweep_travel(h.distance, self.config.max_step_height, up, h.normal, skin),
			None => self.config.max_step_height,
		};
		if up_dist <= 1e-3 {
			return None;
		}

		let elevated = Pose::new(cur_pose.position + up * up_dist, cur_pose.orientation);
		let rem_h = remaining - up * remaining.dot(up);
		let fwd_len = rem_h.length();
		if fwd_len <= 1e-5 {
			return None;
		}
		let fwd_dir = rem_h / fwd_len;
		let probe_dist = fwd_len.max(self.config.min_step_depth);

		let avail_fwd = match world.sweep_shape_filtered(&self.shape, &elevated, fwd_dir, probe_dist + skin, filter) {
			Some(h) => safe_sweep_travel(h.distance, probe_dist, fwd_dir, h.normal, skin),
			None => probe_dist,
		};
		if avail_fwd + 1e-4 < self.config.min_step_depth {
			return None;
		}

		let actual_fwd = avail_fwd.min(fwd_len);
		if actual_fwd <= 1e-5 {
			return None;
		}

		let fwd_pose = Pose::new(elevated.position + fwd_dir * actual_fwd, cur_pose.orientation);
		let down_hit = world.sweep_shape_filtered(&self.shape, &fwd_pose, -up, up_dist + skin, filter)?;
		let down_travel = safe_sweep_travel(down_hit.distance, up_dist + skin, -up, down_hit.normal, skin);
		let step_rise = up_dist - down_travel;
		if step_rise <= 1e-3 || step_rise > self.config.max_step_height + 1e-3 {
			return None;
		}

		let mut verified_normal = down_hit.normal;
		let mut verified_body = down_hit.body;
		let mut verified_point = down_hit.point;
		let mut verified_walkable = down_hit.normal.dot(up) >= cos_max_slope - 1e-4;
		if !verified_walkable {
			let ray_origin = down_hit.point + up * 0.05 + fwd_dir * 0.02;
			if let Some(tread_hit) = world.raycast_filtered(ray_origin, -up, 0.15, filter)
				&& tread_hit.normal.dot(up) >= cos_max_slope - 1e-4
			{
				verified_walkable = true;
				verified_normal = tread_hit.normal;
				verified_body = tread_hit.body;
				verified_point = tread_hit.position;
			}
		}
		if !verified_walkable {
			return None;
		}

		let landed_pose = Pose::new(fwd_pose.position - up * down_travel, cur_pose.orientation);
		if !world
			.overlap_shape_filtered(&self.shape, &landed_pose, filter)
			.is_empty()
		{
			return None;
		}

		let step_ground = GroundState {
			grounded: true,
			on_steep_slope: false,
			ground_body: verified_body,
			ground_point: verified_point,
			ground_normal: verified_normal,
			slope_angle: verified_normal.dot(up).clamp(-1.0, 1.0).acos(),
		};
		Some((landed_pose, fwd_dir * actual_fwd, step_ground))
	}
}

#[inline]
fn safe_sweep_travel(distance: f32, max_travel: f32, dir: Vec3, normal: Vec3, skin: f32) -> f32 {
	let approach = -dir.dot(normal);
	if approach > 1e-4 {
		(distance - skin / approach).max(0.0).min(max_travel)
	} else {
		0.0
	}
}

fn update_ground(ground: &mut GroundState, hit: &SweepHit, up: Vec3) {
	ground.grounded = true;
	ground.on_steep_slope = false;
	ground.ground_body = hit.body;
	ground.ground_point = hit.point;
	ground.ground_normal = hit.normal;
	ground.slope_angle = hit.normal.dot(up).clamp(-1.0, 1.0).acos();
}

fn build_contact(
	world: &PhysicsWorld,
	up: Vec3,
	cos_max_slope: f32,
	body: Option<BodyHandle>,
	point: Vec3,
	normal: Vec3,
) -> CharacterContact {
	let body_type = body.and_then(|h| world.body(h).ok().map(|v| v.body_type()));
	let normal_up = normal.dot(up);
	CharacterContact {
		body,
		body_type,
		point,
		normal,
		slope_angle: normal_up.clamp(-1.0, 1.0).acos(),
		is_walkable: normal_up >= cos_max_slope - 1e-4,
		is_dynamic: body_type == Some(BodyType::Dynamic),
	}
}

fn record_contact(
	contacts: &mut Vec<CharacterContact>,
	dynamic_contacts: &mut Vec<CharacterContact>,
	contact: CharacterContact,
) {
	contacts.push(contact);
	if contact.is_dynamic {
		dynamic_contacts.push(contact);
	}
}

fn project_slide_planes(
	remaining: Vec3,
	orig_dir: Vec3,
	plane_normal: Vec3,
	planes: &mut Vec<Vec3>,
) -> Vec3 {
	if !planes.iter().any(|p| p.dot(plane_normal) > 0.999) {
		planes.push(plane_normal);
	}

	let projected = match planes.as_slice() {
		[n0] => remaining - *n0 * remaining.dot(*n0).min(0.0),
		[n0, n1] => {
			let cand = remaining - *n1 * remaining.dot(*n1).min(0.0);
			if cand.dot(*n0) >= -1e-4 {
				cand
			} else if let Some(crease) = try_normalize_vec3(n0.cross(*n1)) {
				crease * remaining.dot(crease)
			} else {
				Vec3::ZERO
			}
		}
		[rest @ .., latest] => {
			let mut best = Vec3::ZERO;
			let mut best_len_sq = 0.0_f32;
			for p in rest {
				if let Some(crease) = try_normalize_vec3(p.cross(*latest)) {
					let cand = crease * remaining.dot(crease);
					let len_sq = cand.length_squared();
					if len_sq > best_len_sq
						&& cand.dot(orig_dir) > 0.0
						&& planes.iter().all(|pl| cand.dot(*pl) >= -1e-4)
					{
						best = cand;
						best_len_sq = len_sq;
					}
				}
			}
			best
		}
		[] => remaining,
	};

	if projected.dot(orig_dir) <= 0.0 {
		Vec3::ZERO
	} else {
		projected
	}
}

fn sort_and_dedup_contacts(contacts: &mut Vec<CharacterContact>) {
	contacts.sort_by(|a, b| {
		a.body
			.cmp(&b.body)
			.then_with(|| a.slope_angle.total_cmp(&b.slope_angle))
			.then_with(|| a.point.x.total_cmp(&b.point.x))
			.then_with(|| a.point.y.total_cmp(&b.point.y))
			.then_with(|| a.point.z.total_cmp(&b.point.z))
			.then_with(|| cmp_vec3(a.normal, b.normal))
	});
	contacts.dedup_by(|a, b| {
		a.body == b.body
			&& (a.point - b.point).length_squared() <= 1e-8
			&& (a.normal - b.normal).length_squared() <= 1e-6
	});
}

fn cmp_vec3(a: Vec3, b: Vec3) -> Ordering {
	a.x.total_cmp(&b.x)
		.then_with(|| a.y.total_cmp(&b.y))
		.then_with(|| a.z.total_cmp(&b.z))
}
