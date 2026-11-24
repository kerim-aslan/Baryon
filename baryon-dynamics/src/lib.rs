#![forbid(unsafe_code)]

pub mod body;
pub mod collision_system;
pub mod hierarchy;
pub mod integrator;
pub mod island;
pub mod joint;
pub mod snapshot;
pub mod solver;
pub mod world;

pub use body::{BodyDesc, BodyRecord, ColliderState};
pub use hierarchy::step_hierarchy;
pub use joint::{Joint, JointBreakEvent, JointCommon, JointKind};
pub use snapshot::WorldSnapshot;
pub use world::{PhysicsWorld, StepProfile};
