use thiserror::Error;

/// Errors returned by Baryon physics operations instead of panicking or returning null/zero handles.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PhysicsError {
    #[error("body handle does not refer to a live body")]
    BodyNotFound,

    #[error("joint handle does not refer to a live joint")]
    JointNotFound,

    #[error("invalid physics value: {0}")]
    InvalidValue(&'static str),

    #[error("inertia tensor is singular or non-finite")]
    SingularInertiaTensor,

    #[error("shape geometry is degenerate or invalid")]
    DegenerateGeometry,

    #[error("entity capacity limit exceeded")]
    CapacityExceeded,

    #[error("cycle detected in body hierarchy")]
    CycleDetected,
}
