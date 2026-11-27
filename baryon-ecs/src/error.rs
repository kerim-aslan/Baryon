//! Error types returned by `baryon-ecs` operations.

use crate::entity::Entity;
use thiserror::Error;

/// Errors produced by entity allocation, component storage, queries,
/// resources, events, and system scheduling.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum EcsError {
    /// Operation targeted an [`Entity`] that is dead, stale, or a placeholder.
    #[error("entity {0} is not alive")]
    DeadEntity(Entity),

    /// Requested component was not attached to the target entity.
    #[error("missing component `{component}` on entity {entity}")]
    MissingComponent {
        /// Target entity handle.
        entity: Entity,
        /// Rust type name of the missing component.
        component: &'static str,
    },

    /// Query or multi-column borrow requested aliasing mutable access to a component.
    #[error("borrow conflict on component `{component}`")]
    BorrowConflict {
        /// Rust type name of the conflicting component.
        component: &'static str,
    },

    /// Requested more columns in a single borrow than the fixed-capacity limit supports.
    #[error("requested {requested} columns, exceeding maximum supported {max}")]
    TooManyColumns {
        /// Number of column accesses requested.
        requested: usize,
        /// Maximum supported column accesses per call.
        max: usize,
    },

    /// Requested resource type was not present in [`crate::Resources`].
    #[error("missing resource `{resource}`")]
    MissingResource {
        /// Rust type name of the missing resource.
        resource: &'static str,
    },

    /// Requested event channel has not been registered in [`crate::World`].
    #[error("unregistered event type `{event}`")]
    UnregisteredEvent {
        /// Rust type name of the unregistered event.
        event: &'static str,
    },

    /// Entity allocator reached the maximum `u32::MAX` slot capacity.
    #[error("entity allocator capacity exceeded")]
    CapacityExceeded,

    /// Schedule operation referenced a stage name that does not exist.
    #[error("schedule stage `{0}` not found")]
    StageNotFound(String),

    /// Stage already contains a system with the given name.
    #[error("duplicate system `{system}` in stage `{stage}`")]
    DuplicateSystem {
        /// Stage name.
        stage: String,
        /// Conflicting system name.
        system: String,
    },

    /// Ordering constraint referenced a system name not present in the stage.
    #[error("unknown system `{system}` referenced in stage `{stage}`")]
    UnknownSystem {
        /// Stage name.
        stage: String,
        /// Missing target system name.
        system: String,
    },

    /// Dependency constraints within a stage form a cycle.
    #[error("cycle detected in schedule stage `{stage}`")]
    ScheduleCycle {
        /// Stage name where the cycle was detected.
        stage: String,
    },
}
