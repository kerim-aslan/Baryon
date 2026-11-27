use baryon_collision::{Aabb, Shape};
use baryon_core::{
    BodyState, BodyType, CollisionFilter, Linkage, LockAxis, MassProps, Material, Motion,
    PhysicsError, Pose,
};
use glam::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Descriptor for creating a body in `PhysicsWorld`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyDesc {
    pub pose: Pose,
    pub shape: Shape,
    pub body_type: BodyType,
    pub mass: f32,
    pub friction: f32,
    pub restitution: f32,
    pub rolling_friction: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub is_trigger: bool,
    pub use_ccd: bool,
    pub use_speculative_contacts: bool,
    pub use_gyroscopic_torque: bool,
    pub filter: CollisionFilter,
    pub locked_axes: LockAxis,
}

impl Default for BodyDesc {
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

/// Collider state owned by a body record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColliderState {
    pub shape: Shape,
    pub filter: CollisionFilter,
    pub is_trigger: bool,
    pub tree_node: Option<u32>,
    pub aabb_dirty: bool,
}

impl ColliderState {
    #[must_use]
    pub fn world_aabb(&self, pose: &Pose) -> Aabb {
        self.shape.compute_local_aabb().transform_by_pose(pose)
    }
}

/// Lightweight read-only view of a body's geometry, motion, and state components.
#[derive(Clone, Copy)]
pub(crate) struct BodyRef<'a> {
    pub pose: &'a Pose,
    pub motion: &'a Motion,
    pub state: &'a BodyState,
    pub collider: &'a ColliderState,
}

#[inline]
pub(crate) fn wake_state(state: &mut BodyState) {
    if state.body_type == BodyType::Dynamic {
        state.is_sleeping = false;
        state.sleep_timer = 0.0;
    }
}

/// Internal owned storage for a single physics body.
///
/// External callers interact exclusively via `BodyHandle` on `PhysicsWorld`
/// (never via raw pointers or borrowed references).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyRecord {
    pub pose: Pose,
    pub motion: Motion,
    pub mass_props: MassProps,
    pub material: Material,
    pub state: BodyState,
    pub collider: ColliderState,
    pub linkage: Option<Linkage>,
}

impl BodyRecord {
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

        let mut state = BodyState {
            body_type: desc.body_type,
            locked_axes: desc.locked_axes,
            use_ccd: desc.use_ccd,
            use_speculative_contacts: desc.use_speculative_contacts,
            use_gyroscopic_torque: desc.use_gyroscopic_torque,
            ..Default::default()
        };

        let mut motion = Motion {
            linear_damping: desc.linear_damping.max(0.0),
            angular_damping: desc.angular_damping.max(0.0),
            gravity_scale: desc.gravity_scale,
            ..Default::default()
        };

        if desc.body_type == BodyType::Dynamic {
            mass_props.inverse_mass = 1.0 / desc.mass;
            motion.linear_velocity = desc.linear_velocity;
            motion.angular_velocity = desc.angular_velocity;
        } else {
            mass_props.inverse_mass = 0.0;
            mass_props.inverse_inertia_tensor = Mat3::ZERO;
            state.is_sleeping = false;
        }
        mass_props.update_world_inertia(desc.pose.orientation, desc.body_type, desc.locked_axes);

        Ok(Self {
            pose: Pose::new(desc.pose.position, desc.pose.orientation),
            motion,
            mass_props,
            material: Material {
                friction: desc.friction.max(0.0),
                restitution: desc.restitution.clamp(0.0, 1.0),
                rolling_friction: desc.rolling_friction.max(0.0),
            },
            state,
            collider: ColliderState {
                shape: desc.shape,
                filter: desc.filter,
                is_trigger: desc.is_trigger,
                tree_node: None,
                aabb_dirty: false,
            },
            linkage: None,
        })
    }

    pub fn wake(&mut self) {
        wake_state(&mut self.state);
    }

    #[inline]
    pub(crate) fn as_ref(&self) -> BodyRef<'_> {
        BodyRef {
            pose: &self.pose,
            motion: &self.motion,
            state: &self.state,
            collider: &self.collider,
        }
    }

    pub fn update_world_inertia(&mut self) {
        self.mass_props.update_world_inertia(
            self.pose.orientation,
            self.state.body_type,
            self.state.locked_axes,
        );
    }

    pub fn set_mass(&mut self, mass: f32) -> Result<(), PhysicsError> {
        if !mass.is_finite() || mass <= 0.0 {
            return Err(PhysicsError::InvalidValue("mass must be positive and finite"));
        }
        let old_mass = self.mass_props.mass;
        self.mass_props.mass = mass;
        self.wake();
        if self.state.body_type == BodyType::Dynamic {
            self.mass_props.inverse_mass = 1.0 / mass;
        }
        if old_mass > 0.0 {
            let scale = mass / old_mass;
            let scaled_i = self.mass_props.local_inertia_tensor * scale;
            self.mass_props.set_local_inertia(scaled_i)?;
            self.update_world_inertia();
        }
        Ok(())
    }

    pub fn set_body_type(&mut self, body_type: BodyType) {
        self.state.body_type = body_type;
        if body_type != BodyType::Dynamic {
            self.mass_props.inverse_mass = 0.0;
            self.motion.linear_velocity = Vec3::ZERO;
            self.motion.angular_velocity = Vec3::ZERO;
            self.mass_props.inverse_inertia_tensor = Mat3::ZERO;
            self.state.is_sleeping = false;
            self.state.sleep_timer = 0.0;
        } else {
            self.mass_props.inverse_mass = if self.mass_props.mass > 0.0 {
                1.0 / self.mass_props.mass
            } else {
                1.0
            };
            self.update_world_inertia();
        }
    }

    pub fn set_orientation(&mut self, orientation: Quat) {
        self.pose = Pose::new(self.pose.position, orientation);
        self.collider.aabb_dirty = true;
        self.wake();
        self.update_world_inertia();
    }
}
