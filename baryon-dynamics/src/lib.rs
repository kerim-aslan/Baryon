#![forbid(unsafe_code)]

pub use baryon_ecs as ecs;

pub mod body;
pub mod collision_system;
pub mod hierarchy;
pub mod integrator;
pub mod island;
pub mod joint;
pub mod snapshot;
pub mod solver;
pub mod systems;
pub mod world;

pub use body::{BodyDesc, BodyRecord, ColliderState};
pub use hierarchy::step_hierarchy;
pub use joint::{Joint, JointBreakEvent, JointCommon, JointKind};
pub use snapshot::WorldSnapshot;
pub use systems::{
    build_integrator_schedule, integrate_positions_system, integrate_velocities_system,
    step_hierarchy_system, AccelerationField, PhysicsTimeStep,
};
pub use world::{
    ContactFilter, ContactFilterContext, ContactModify, ContactModifyContext, PhysicsWorld,
    StepProfile,
};
