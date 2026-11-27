#![forbid(unsafe_code)]

pub mod components;
pub mod constants;
pub mod error;
pub mod handles;
pub mod math;
pub mod settings;

pub use components::{BodyState, BodyType, CollisionFilter, Linkage, LockAxis, MassProps, Material, Motion};
pub use constants::PhysicsConstants;
pub use error::PhysicsError;
pub use handles::{BodyHandle, BodyPairKey, JointHandle};
pub use math::{
    integrate_quat_delta, safe_div_vec3, try_inverse_mat3, try_normalize_quat, try_normalize_vec3,
    Pose,
};
pub use settings::SimulationSettings;
