//! Baryon: safe (`#![forbid(unsafe_code)]`), deterministic 3D rigid-body physics engine.
//!
//! This facade crate re-exports `baryon-core`, `baryon-collision`, `baryon-dynamics`,
//! and `glam` from a single dependency, along with a convenient [`prelude`].

#![forbid(unsafe_code)]

pub use baryon_collision as collision;
pub use baryon_core as core;
pub use baryon_dynamics as dynamics;
pub use baryon_ecs as ecs;
pub use glam;

pub use baryon_collision::{
    Aabb, CollisionEvent, CollisionInfo, CompoundChild, ContactManifold, ContactPoint, DynamicBvh,
    HeightfieldData, NarrowPhase, Ray, RaycastHit, Shape, StaticMeshData, SweepHit, Triangle,
};
pub use baryon_core::{
    BodyHandle, BodyPairKey, BodyState, BodyType, CollisionFilter, JointHandle, Linkage, LockAxis,
    MassProps, Material, Motion, PhysicsConstants, PhysicsError, Pose, SimulationSettings,
};
pub use baryon_dynamics::{
    BodyDesc, BodyRecord, ColliderState, ContactFilter, ContactFilterContext, ContactModify,
    ContactModifyContext, Joint, JointBreakEvent, JointCommon, JointKind, PhysicsWorld,
    StepProfile, WorldSnapshot,
};

/// Commonly used Baryon types for ergonomic single-line imports (`use baryon::prelude::*;`).
pub mod prelude {
    pub use crate::{
        Aabb, BodyDesc, BodyHandle, BodyType, CollisionEvent, CollisionFilter, CompoundChild,
        ContactFilter, ContactFilterContext, ContactManifold, ContactModify, ContactModifyContext,
        HeightfieldData, JointBreakEvent, JointHandle, JointKind, Linkage, LockAxis, Material,
        PhysicsConstants, PhysicsError, PhysicsWorld, Pose, Ray, RaycastHit, Shape,
        SimulationSettings, StaticMeshData, StepProfile, SweepHit, WorldSnapshot,
    };
    pub use glam::{Mat3, Quat, Vec3};
}
