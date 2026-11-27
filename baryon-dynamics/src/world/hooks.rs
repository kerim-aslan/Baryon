use crate::body::ColliderState;
use baryon_collision::ContactManifold;
use baryon_core::{BodyHandle, BodyPairKey, BodyState, Material, Motion, Pose};

/// Read-only pair context passed to [`ContactFilter::should_collide`] before narrowphase.
#[derive(Debug, Clone, Copy)]
pub struct ContactFilterContext<'a> {
    /// Canonical first body handle (`body_a <= body_b`).
    pub body_a: BodyHandle,
    /// Canonical second body handle (`body_a <= body_b`).
    pub body_b: BodyHandle,
    /// World-space pose of `body_a`.
    pub pose_a: &'a Pose,
    /// World-space pose of `body_b`.
    pub pose_b: &'a Pose,
    /// Velocity and damping state of `body_a`.
    pub motion_a: &'a Motion,
    /// Velocity and damping state of `body_b`.
    pub motion_b: &'a Motion,
    /// Surface material of `body_a`.
    pub material_a: &'a Material,
    /// Surface material of `body_b`.
    pub material_b: &'a Material,
    /// Collider state of `body_a`.
    pub collider_a: &'a ColliderState,
    /// Collider state of `body_b`.
    pub collider_b: &'a ColliderState,
    /// Dynamic and sleep state of `body_a`.
    pub state_a: &'a BodyState,
    /// Dynamic and sleep state of `body_b`.
    pub state_b: &'a BodyState,
}

/// User callback invoked before narrowphase (and CCD) to dynamically allow or reject a body pair.
///
/// Implementations must be `Send + Sync` and deterministic so multi-threaded execution remains
/// bit-identical to single-threaded execution.
pub trait ContactFilter: Send + Sync {
    /// Returns `true` if collision detection should proceed for this pair, or `false` to ignore it.
    fn should_collide(&self, ctx: &ContactFilterContext<'_>) -> bool;
}

/// Mutable contact-manifold context passed to [`ContactModify::modify_contacts`] after narrowphase
/// and before contact solving or event emission.
#[derive(Debug)]
pub struct ContactModifyContext<'a> {
    /// Canonical unordered key identifying the colliding pair.
    pub pair: BodyPairKey,
    /// Mutable contact manifold; `pose_a..state_a` correspond to `manifold.body_a` and
    /// `pose_b..state_b` correspond to `manifold.body_b`.
    pub manifold: &'a mut ContactManifold,
    /// World-space pose of `manifold.body_a`.
    pub pose_a: &'a Pose,
    /// World-space pose of `manifold.body_b`.
    pub pose_b: &'a Pose,
    /// Velocity and damping state of `manifold.body_a`.
    pub motion_a: &'a Motion,
    /// Velocity and damping state of `manifold.body_b`.
    pub motion_b: &'a Motion,
    /// Surface material of `manifold.body_a`.
    pub material_a: &'a Material,
    /// Surface material of `manifold.body_b`.
    pub material_b: &'a Material,
    /// Dynamic and sleep state of `manifold.body_a`.
    pub state_a: &'a BodyState,
    /// Dynamic and sleep state of `manifold.body_b`.
    pub state_b: &'a BodyState,
}

/// User callback invoked after narrowphase to inspect or modify a generated [`ContactManifold`].
///
/// Returning `false` discards the manifold completely (suppressing solver response, wake-up, and
/// collision/trigger events). Implementations must be `Send + Sync` and deterministic.
pub trait ContactModify: Send + Sync {
    /// Modifies `ctx.manifold` in place. Returns `true` to keep the manifold or `false` to discard it.
    fn modify_contacts(&self, ctx: &mut ContactModifyContext<'_>) -> bool;
}
