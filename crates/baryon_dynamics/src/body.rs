// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use baryon_collision::Shape;
use baryon_core::{
	BodyFlags, BodyHandle, BodyState, BodyType, CollisionFilter, Linkage, LockAxis, MassProps, Material, Motion,
	PhysicsError,
};
use baryon_math::{Aabb, Mat3, Pose, Vec3};

/// Descriptor used to spawn a rigid body in [`crate::PhysicsWorld`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BodyDesc {
	/// Initial world-space pose.
	pub pose: Pose,
	/// Collision shape.
	pub shape: Shape,
	/// Rigid body simulation mode (`Dynamic`, `Kinematic`, or `Static`).
	pub body_type: BodyType,
	/// Mass in kilograms (must be finite and strictly positive).
	pub mass: f32,
	/// Surface Coulomb friction coefficient (`>= 0`).
	pub friction: f32,
	/// Elastic restitution coefficient clamped to `[0, 1]`.
	pub restitution: f32,
	/// Rolling resistance coefficient (`>= 0`).
	pub rolling_friction: f32,
	/// Linear velocity damping factor (`>= 0`).
	pub linear_damping: f32,
	/// Angular velocity damping factor (`>= 0`).
	pub angular_damping: f32,
	/// Scalar multiplier applied to the world acceleration field.
	pub gravity_scale: f32,
	/// Initial world-space linear velocity (m/s).
	pub linear_velocity: Vec3,
	/// Initial world-space angular velocity (rad/s).
	pub angular_velocity: Vec3,
	/// If `true`, generates trigger events without solver impulse response.
	pub is_trigger: bool,
	/// Enables continuous collision detection for this body.
	pub use_ccd: bool,
	/// Enables speculative contact prediction for this body.
	pub use_speculative_contacts: bool,
	/// Enables RK4 Euler gyroscopic torque integration for this body.
	pub use_gyroscopic_torque: bool,
	/// Collision layer/mask filter.
	pub filter: CollisionFilter,
	/// Locked world linear/angular degrees of freedom.
	pub locked_axes: LockAxis,
}

impl Default for BodyDesc {
	#[inline]
	fn default() -> Self {
		Self {
			pose: Pose::IDENTITY,
			shape: Shape::Sphere { radius: 0.5 },
			body_type: BodyType::Dynamic,
			mass: 1.0,
			friction: 0.4,
			restitution: 0.0,
			rolling_friction: 0.0,
			linear_damping: 0.05,
			angular_damping: 0.05,
			gravity_scale: 1.0,
			linear_velocity: Vec3::ZERO,
			angular_velocity: Vec3::ZERO,
			is_trigger: false,
			use_ccd: true,
			use_speculative_contacts: false,
			use_gyroscopic_torque: false,
			filter: CollisionFilter::default(),
			locked_axes: LockAxis::NONE,
		}
	}
}

#[inline]
pub(crate) fn compute_shape_bounding_radius(shape: &Shape) -> f32 {
	match shape {
		Shape::Sphere { radius } => *radius,
		Shape::Box { half_extents } => half_extents.length(),
		Shape::Capsule { radius, height } => 0.5 * height + radius,
		Shape::Cylinder { radius, half_height } => radius.hypot(*half_height),
		Shape::Cone { radius, height } => (0.75 * height).max(radius.hypot(0.25 * height)),
		Shape::Triangle(t) => t
			.v0
			.length_squared()
			.max(t.v1.length_squared())
			.max(t.v2.length_squared())
			.sqrt(),
		Shape::ConvexHull(hull) => hull.bounding_radius(),
		_ => {
			let aabb = shape.compute_local_aabb();
			aabb.min.abs().max(aabb.max.abs()).length()
		}
	}
}

/// Collider geometry, cached local bounds, and broadphase bookkeeping for a body.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ColliderState {
	/// Collision shape.
	pub shape: Shape,
	/// Precomputed local-space AABB derived from `shape`.
	pub local_aabb: Aabb,
	/// Precomputed local bounding radius from `shape` origin.
	#[cfg_attr(feature = "serde", serde(default))]
	pub bounding_radius: f32,
	/// Collision layer/mask filter.
	pub filter: CollisionFilter,
	/// Whether this collider acts purely as a trigger/sensor.
	pub is_trigger: bool,
	/// Broadphase dynamic BVH leaf handle, if inserted.
	pub(crate) tree_node: Option<u32>,
	/// Dirty marker set when pose/shape changes outside broadphase.
	pub(crate) aabb_dirty: bool,
	/// Monotonic revision counter bumped whenever the collider's shape is modified.
	#[cfg_attr(feature = "serde", serde(default))]
	pub(crate) shape_revision: u32,
}

impl ColliderState {
	/// Constructs a collider state and caches `shape.compute_local_aabb()`.
	#[must_use]
	pub fn new(shape: Shape, filter: CollisionFilter, is_trigger: bool) -> Self {
		let local_aabb = shape.compute_local_aabb();
		let bounding_radius = compute_shape_bounding_radius(&shape);
		Self {
			shape,
			local_aabb,
			bounding_radius,
			filter,
			is_trigger,
			tree_node: None,
			aabb_dirty: false,
			shape_revision: 0,
		}
	}

	/// Returns the cached local bounding radius around the shape origin.
	#[inline]
	#[must_use]
	pub fn bounding_radius(&self) -> f32 {
		if self.bounding_radius > 0.0 {
			self.bounding_radius
		} else {
			compute_shape_bounding_radius(&self.shape)
		}
	}

	/// Transforms the cached local bounds by `pose` into world space.
	#[inline]
	#[must_use]
	pub fn world_aabb(&self, pose: &Pose) -> Aabb {
		match self.shape {
			Shape::Sphere { radius } => {
				let r = Vec3::splat(radius);
				Aabb::new(pose.position - r, pose.position + r)
			}
			Shape::Capsule { radius, height } => {
				let ext = (pose.orientation * Vec3::Y).abs() * (0.5 * height) + Vec3::splat(radius);
				Aabb::new(pose.position - ext, pose.position + ext)
			}
			_ => self.local_aabb.transform_by_pose(pose),
		}
	}
}

/// Complete owned record of a single physics body (used for creation and snapshot I/O).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BodyRecord {
	/// World-space pose.
	pub pose: Pose,
	/// Velocity, damping, gravity scale, and accumulated forces.
	pub motion: Motion,
	/// Mass and local/world inertia tensors.
	pub mass_props: MassProps,
	/// Surface material properties.
	pub material: Material,
	/// Simulation flags, sleep timer, and locked axes.
	pub state: BodyState,
	/// Shape, cached local AABB, filter, and BVH metadata.
	pub collider: ColliderState,
	/// Optional parent-child kinematic linkage.
	pub linkage: Option<Linkage>,
}

impl BodyRecord {
	/// Validates `desc` and builds an initialized [`BodyRecord`].
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] for non-finite fields or non-positive mass,
	/// [`PhysicsError::DegenerateGeometry`] if `desc.shape` is invalid, or
	/// [`PhysicsError::SingularInertiaTensor`] if computed inertia cannot be inverted.
	pub fn from_desc(desc: BodyDesc) -> Result<Self, PhysicsError> {
		if !desc.pose.is_finite()
			|| !desc.linear_velocity.is_finite()
			|| !desc.angular_velocity.is_finite()
			|| !desc.mass.is_finite()
			|| !desc.friction.is_finite()
			|| !desc.restitution.is_finite()
			|| !desc.rolling_friction.is_finite()
			|| !desc.linear_damping.is_finite()
			|| !desc.angular_damping.is_finite()
			|| !desc.gravity_scale.is_finite()
		{
			return Err(PhysicsError::InvalidValue("non-finite body descriptor field"));
		}
		if desc.mass <= 0.0 {
			return Err(PhysicsError::InvalidValue("mass must be strictly positive"));
		}
		desc.shape.validate()?;

		let mut mass_props = MassProps::default();
		let inertia = desc.shape.compute_inertia_tensor(desc.mass);
		mass_props.mass = desc.mass;
		mass_props.set_local_inertia(inertia)?;

		let mut flags = BodyFlags::NONE;
		flags.set(BodyFlags::USE_CCD, desc.use_ccd);
		flags.set(BodyFlags::USE_SPECULATIVE_CONTACTS, desc.use_speculative_contacts);
		flags.set(BodyFlags::USE_GYROSCOPIC_TORQUE, desc.use_gyroscopic_torque);

		let mut state = BodyState {
			body_type: desc.body_type,
			locked_axes: desc.locked_axes,
			flags,
			sleep_timer: 0.0,
			ccd_motion_threshold: 0.0,
		};

		let mut motion = Motion {
			linear_damping: desc.linear_damping.max(0.0),
			angular_damping: desc.angular_damping.max(0.0),
			gravity_scale: desc.gravity_scale,
			..Default::default()
		};

		if desc.body_type == BodyType::Dynamic {
			mass_props.inverse_mass = 1.0 / desc.mass;
		} else {
			mass_props.inverse_mass = 0.0;
			mass_props.inverse_inertia_tensor = Mat3::ZERO;
			state.set_sleeping(false);
		}
		if desc.body_type != BodyType::Static {
			motion.linear_velocity = desc.linear_velocity;
			motion.angular_velocity = desc.angular_velocity;
		}
		let pose = Pose::new(desc.pose.position, desc.pose.orientation);
		mass_props.update_world_inertia(pose.orientation, desc.body_type, desc.locked_axes);

		Ok(Self {
			pose,
			motion,
			mass_props,
			material: Material {
				friction: desc.friction.max(0.0),
				restitution: desc.restitution.clamp(0.0, 1.0),
				rolling_friction: desc.rolling_friction.max(0.0),
			},
			state,
			collider: ColliderState::new(desc.shape, desc.filter, desc.is_trigger),
			linkage: None,
		})
	}
}

/// Zero-copy borrowed read-only view over a body's SoA columns.
#[derive(Debug, Clone, Copy)]
pub struct BodyView<'a> {
	/// Generational body handle.
	pub handle: BodyHandle,
	/// World-space pose.
	pub pose: &'a Pose,
	/// Velocity and damping state.
	pub motion: Motion,
	/// Mass and inertia tensors.
	pub mass_props: MassProps,
	/// Surface material properties.
	pub material: &'a Material,
	/// Body type, flags, and locked axes.
	pub state: &'a BodyState,
	/// Shape, cached local AABB, filter, and trigger flag.
	pub collider: &'a ColliderState,
	/// Optional parent-child linkage.
	pub linkage: Option<&'a Linkage>,
}

impl<'a> BodyView<'a> {
	/// Computes the current world-space AABB from cached local bounds.
	#[inline]
	#[must_use]
	pub fn world_aabb(&self) -> Aabb {
		self.collider.world_aabb(self.pose)
	}

	/// Returns the body's simulation type.
	#[inline]
	#[must_use]
	pub const fn body_type(&self) -> BodyType {
		self.state.body_type
	}

	/// Returns `true` if the body is currently sleeping.
	#[inline]
	#[must_use]
	pub const fn is_sleeping(&self) -> bool {
		self.state.is_sleeping()
	}
}
