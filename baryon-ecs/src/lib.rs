//! Safe, deterministic, zero-external-ECS Entity Component System for Baryon.
//!
//! `baryon-ecs` provides:
//! - Generational [`Entity`] handles with deterministic allocation and ABA-safe
//!   slot recycling ([`EntityAllocator`]).
//! - Tightly packed, generation-checked [`SparseSet<T>`] SoA component columns
//!   supporting zero-copy dense slice and multi-column mutable access
//!   ([`World::column`], [`World::column_mut`], [`World::column_pair_mut`],
//!   [`World::columns_mut`]).
//! - Type-safe read and mutable queries with [`With<T>`] and [`Without<T>`]
//!   filters ([`World::query`], [`World::query_filtered`],
//!   [`World::query_for_each_mut`], [`World::query_single_mut`]).
//! - Deterministic [`BTreeMap`](std::collections::BTreeMap)-backed singleton
//!   [`Resources`] and double-buffered [`Events<E>`] with monotonic
//!   [`EventCursor<E>`] / [`EventReader<E>`] / [`EventWriter<E>`].
//! - Deferred FIFO [`Commands`] with generation-0 placeholder resolution and
//!   deterministic topological [`Schedule`] / [`SystemStage`] execution.
//!
//! All modules enforce `#![forbid(unsafe_code)]` and preserve deterministic
//! ordering free of randomized hash state.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod commands;
pub mod entity;
pub mod error;
pub mod event;
pub mod query;
pub mod resource;
pub mod schedule;
pub mod storage;

use std::any::type_name;

pub use commands::{Commands, EntityCommands};
pub use entity::{Entity, EntityAllocator};
pub use error::EcsError;
pub use event::{Event, EventCursor, EventReadIter, EventReader, EventWriter, Events};
pub use query::{QueryFilter, QueryIter, QuerySpec, ReadQuerySpec, SingleMutIter, With, Without};
pub use resource::{Resource, Resources};
pub use schedule::{FunctionSystem, IntoSystem, Schedule, System, SystemOrdering, SystemStage};
pub use storage::{AnyColumn, ColumnSpec, Component, SparseSet, SparseSetMut, SparseSetSpec};

use event::EventRegistry;
use storage::ComponentStorages;

/// Convenient single-line re-export of core `baryon-ecs` types and traits.
pub mod prelude {
    pub use crate::{
        Commands, Component, EcsError, EcsWorld, Entity, EntityAllocator, EntityCommands, Event,
        EventCursor, EventReader, EventWriter, Events, FunctionSystem, IntoSystem, QueryFilter,
        QueryIter, QuerySpec, ReadQuerySpec, Resource, Resources, Schedule, SingleMutIter,
        SparseSet, System, SystemOrdering, SystemStage, With, Without, World,
    };
}

/// Alias for [`World`] for contexts where another `World` type is in scope.
pub type EcsWorld = World;

/// Primary ECS container owning entities, component columns, singleton
/// resources, and double-buffered event channels.
#[derive(Default)]
pub struct World {
    entities: EntityAllocator,
    storages: ComponentStorages,
    resources: Resources,
    events: EventRegistry,
}

impl std::fmt::Debug for World {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("World")
            .field("entity_count", &self.entities.len())
            .field("resources", &self.resources)
            .field("events", &self.events)
            .finish()
    }
}

impl World {
    /// Creates an empty [`World`].
    pub fn new() -> Self {
        Self::default()
    }

    // ---------------------------------------------------------------------
    // Entity management (F1)
    // ---------------------------------------------------------------------

    /// Spawns and returns a new live [`Entity`].
    ///
    /// # Panics
    ///
    /// Panics if the entity allocator exceeds `u32::MAX` slots.
    pub fn spawn(&mut self) -> Entity {
        self.entities.spawn()
    }

    /// Attempts to spawn a new live [`Entity`], returning
    /// [`EcsError::CapacityExceeded`] if `u32::MAX` slots are exhausted.
    pub fn try_spawn(&mut self) -> Result<Entity, EcsError> {
        self.entities.try_spawn()
    }

    /// Despawns `entity` and removes all of its attached components.
    ///
    /// Returns `true` if `entity` was alive, or `false` if it was already dead,
    /// stale, or a placeholder.
    pub fn despawn(&mut self, entity: Entity) -> bool {
        if !self.entities.despawn(entity) {
            return false;
        }
        self.storages.despawn_entity(entity);
        true
    }

    /// Returns `true` if `entity` currently refers to a live entity in this world.
    #[inline]
    pub fn is_alive(&self, entity: Entity) -> bool {
        self.entities.is_alive(entity)
    }

    /// Returns the number of currently live entities.
    #[inline]
    pub fn entity_count(&self) -> usize {
        self.entities.len()
    }

    /// Returns a packed slice of all live entities in deterministic order.
    #[inline]
    pub fn entities(&self) -> &[Entity] {
        self.entities.entities()
    }

    /// Despawns all entities and clears all component columns while preserving
    /// registered resources and event channels (incrementing slot generations
    /// so old handles remain invalid).
    pub fn clear(&mut self) {
        self.entities.clear();
        self.storages.clear();
    }

    // ---------------------------------------------------------------------
    // Component storage (F2)
    // ---------------------------------------------------------------------

    /// Attaches or replaces component `T` on a live `entity`.
    ///
    /// Returns `Ok(Some(prev))` if `T` was replaced, `Ok(None)` if newly added,
    /// or `Err(EcsError::DeadEntity(entity))` if `entity` is not alive.
    pub fn insert<T: Component>(
        &mut self,
        entity: Entity,
        component: T,
    ) -> Result<Option<T>, EcsError> {
        if !self.entities.is_alive(entity) {
            return Err(EcsError::DeadEntity(entity));
        }
        Ok(self
            .storages
            .get_or_insert_column::<T>()
            .insert(entity, component))
    }

    /// Removes and returns component `T` from `entity`, or `None` if absent or dead.
    pub fn remove<T: Component>(&mut self, entity: Entity) -> Option<T> {
        if !self.entities.is_alive(entity) {
            return None;
        }
        self.storages.column_mut_ref::<T>()?.remove(entity)
    }

    /// Returns a shared reference to component `T` on `entity`, if alive and present.
    #[inline]
    pub fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        if !self.entities.is_alive(entity) {
            return None;
        }
        self.storages.column_ref::<T>()?.get(entity)
    }

    /// Returns a mutable reference to component `T` on `entity`, if alive and present.
    #[inline]
    pub fn get_mut<T: Component>(&mut self, entity: Entity) -> Option<&mut T> {
        if !self.entities.is_alive(entity) {
            return None;
        }
        self.storages.column_mut_ref::<T>()?.get_mut(entity)
    }

    /// Returns `true` if `entity` is alive and owns component `T`.
    #[inline]
    pub fn has<T: Component>(&self, entity: Entity) -> bool {
        if !self.entities.is_alive(entity) {
            return false;
        }
        self.storages
            .column_ref::<T>()
            .is_some_and(|col| col.has(entity))
    }

    /// Returns the dense slice of entities owning component `T` (empty if none).
    #[inline]
    pub fn entities_with<T: Component>(&self) -> &[Entity] {
        self.storages
            .column_ref::<T>()
            .map_or(&[], SparseSet::entities)
    }

    /// Returns aligned dense slices `(&[Entity], &[T])` for component `T`, if present.
    #[inline]
    pub fn column<T: Component>(&self) -> Option<(&[Entity], &[T])> {
        self.storages.column_ref::<T>().map(SparseSet::as_slices)
    }

    /// Returns aligned mutable dense slices `(&[Entity], &mut [T])` for `T`, if present.
    #[inline]
    pub fn column_mut<T: Component>(&mut self) -> Option<(&[Entity], &mut [T])> {
        self.storages
            .column_mut_ref::<T>()
            .map(SparseSet::as_slices_mut)
    }

    /// Returns disjoint mutable dense slices for two distinct component types `A` and `B`.
    ///
    /// Returns `Err(EcsError::BorrowConflict)` if `A` and `B` are the same type,
    /// or `Ok(None)` if either column does not yet exist.
    #[allow(clippy::type_complexity)]
    pub fn column_pair_mut<A: Component, B: Component>(
        &mut self,
    ) -> Result<Option<((&[Entity], &mut [A]), (&[Entity], &mut [B]))>, EcsError> {
        let (a, b) = self.columns_mut::<(&mut A, &mut B)>()?;
        Ok(match (a, b) {
            (Some(a), Some(b)) => Some((a, b)),
            _ => None,
        })
    }

    /// Returns a shared reference to the underlying [`SparseSet<T>`] column, if present.
    #[inline]
    pub fn sparse_set<T: Component>(&self) -> Option<&SparseSet<T>> {
        self.storages.column_ref::<T>()
    }

    /// Returns a mutable reference to the underlying [`SparseSet<T>`] column, if present.
    #[inline]
    pub fn sparse_set_mut<T: Component>(&mut self) -> Option<&mut SparseSet<T>> {
        self.storages.column_mut_ref::<T>()
    }

    /// Returns multiple disjoint shared/mutable sparse-set lookup views according
    /// to [`SparseSetSpec`] (`&T`, `&mut T`, and tuples up to 8 elements).
    pub fn sparse_sets_mut<S: SparseSetSpec>(&mut self) -> Result<S::Output<'_>, EcsError> {
        let mut list = storage::AccessList::new();
        S::collect_access(&mut list)?;
        let mut raw = [storage::ColumnAccess {
            type_id: std::any::TypeId::of::<()>(),
            type_name: "",
            mutable: false,
        }; storage::MAX_BORROW_COLS];
        let mut buf = [None; storage::MAX_BORROW_COLS];
        let len = list.collect_slice(&mut buf);
        for (dst, src) in raw.iter_mut().zip(buf.iter()).take(len) {
            if let Some(acc) = src {
                *dst = *acc;
            }
        }
        let mut borrows = self.storages.borrow_columns(&raw[..len])?;
        let mut cursor = 0usize;
        Ok(S::extract(&mut borrows, &mut cursor))
    }

    /// Returns multiple disjoint shared/mutable dense component slices according
    /// to [`ColumnSpec`] (`&T`, `&mut T`, and tuples up to 8 elements).
    pub fn columns_mut<C: ColumnSpec>(&mut self) -> Result<C::Output<'_>, EcsError> {
        let mut list = storage::AccessList::new();
        C::collect_access(&mut list)?;
        let mut raw = [storage::ColumnAccess {
            type_id: std::any::TypeId::of::<()>(),
            type_name: "",
            mutable: false,
        }; storage::MAX_BORROW_COLS];
        let mut buf = [None; storage::MAX_BORROW_COLS];
        let len = list.collect_slice(&mut buf);
        for (dst, src) in raw.iter_mut().zip(buf.iter()).take(len) {
            if let Some(acc) = src {
                *dst = *acc;
            }
        }
        let mut borrows = self.storages.borrow_columns(&raw[..len])?;
        let mut cursor = 0usize;
        Ok(C::extract(&mut borrows, &mut cursor))
    }

    // ---------------------------------------------------------------------
    // Queries & filters (F3)
    // ---------------------------------------------------------------------

    /// Returns a deterministic iterator over read-only query items `Q`.
    pub fn query<Q: ReadQuerySpec>(&self) -> QueryIter<'_, Q, ()> {
        QueryIter::new(&self.storages, self.entities.entities())
    }

    /// Returns a deterministic iterator over read-only query items `Q` matching filter `F`.
    pub fn query_filtered<Q: ReadQuerySpec, F: QueryFilter>(&self) -> QueryIter<'_, Q, F> {
        QueryIter::new(&self.storages, self.entities.entities())
    }

    /// Invokes `fun` for each entity matching read-only query `Q`.
    pub fn query_for_each<Q: ReadQuerySpec, Fun>(&self, mut fun: Fun)
    where
        Fun: FnMut(Q::Item<'_>),
    {
        for item in self.query::<Q>() {
            fun(item);
        }
    }

    /// Invokes `fun` for each entity matching read-only query `Q` and filter `F`.
    pub fn query_filtered_for_each<Q: ReadQuerySpec, F: QueryFilter, Fun>(&self, mut fun: Fun)
    where
        Fun: FnMut(Q::Item<'_>),
    {
        for item in self.query_filtered::<Q, F>() {
            fun(item);
        }
    }

    /// Invokes `fun` for each entity matching mutable-capable query `Q`.
    ///
    /// Returns `Err(EcsError::BorrowConflict)` if `Q` requests conflicting borrows.
    pub fn query_for_each_mut<Q: QuerySpec, Fun>(&mut self, fun: Fun) -> Result<(), EcsError>
    where
        Fun: FnMut(Q::Item<'_>),
    {
        self.query_filtered_for_each_mut::<Q, (), Fun>(fun)
    }

    /// Invokes `fun` for each entity matching mutable-capable query `Q` and filter `F`.
    ///
    /// Returns `Err(EcsError::BorrowConflict)` if `Q` and `F` request conflicting borrows.
    pub fn query_filtered_for_each_mut<Q: QuerySpec, F: QueryFilter, Fun>(
        &mut self,
        fun: Fun,
    ) -> Result<(), EcsError>
    where
        Fun: FnMut(Q::Item<'_>),
    {
        query::run_filtered_for_each_mut::<Q, F, Fun>(
            &mut self.storages,
            self.entities.entities(),
            fun,
        )
    }

    /// Returns a mutable iterator over `(Entity, &mut T)` for a single component `T`.
    pub fn query_single_mut<T: Component>(&mut self) -> SingleMutIter<'_, T> {
        SingleMutIter::from_column(self.column_mut::<T>())
    }

    // ---------------------------------------------------------------------
    // Resources (F4)
    // ---------------------------------------------------------------------

    /// Inserts or replaces singleton resource `R`, returning the previous value if present.
    pub fn insert_resource<R: Resource>(&mut self, resource: R) -> Option<R> {
        self.resources.insert(resource)
    }

    /// Returns a shared reference to resource `R`, if present.
    pub fn resource<R: Resource>(&self) -> Option<&R> {
        self.resources.get::<R>()
    }

    /// Returns a mutable reference to resource `R`, if present.
    pub fn resource_mut<R: Resource>(&mut self) -> Option<&mut R> {
        self.resources.get_mut::<R>()
    }

    /// Removes and returns resource `R`, if present.
    pub fn remove_resource<R: Resource>(&mut self) -> Option<R> {
        self.resources.remove::<R>()
    }

    /// Returns `true` if resource `R` is stored in this world.
    pub fn has_resource<R: Resource>(&self) -> bool {
        self.resources.has::<R>()
    }

    /// Returns a mutable reference to resource `R`, inserting `f()` if absent.
    pub fn get_or_insert_resource_with<R: Resource>(&mut self, f: impl FnOnce() -> R) -> &mut R {
        self.resources.get_or_insert_with(f)
    }

    /// Returns a shared reference to the underlying [`Resources`] container.
    #[inline]
    pub fn resources(&self) -> &Resources {
        &self.resources
    }

    /// Returns a mutable reference to the underlying [`Resources`] container.
    #[inline]
    pub fn resources_mut(&mut self) -> &mut Resources {
        &mut self.resources
    }

    // ---------------------------------------------------------------------
    // Events (F4)
    // ---------------------------------------------------------------------

    /// Registers an [`Events<E>`] channel if it is not already registered.
    pub fn register_event<E: Event>(&mut self) {
        self.events.register::<E>();
    }

    /// Sends `event` into the `Events<E>` channel, auto-registering `E` if needed.
    pub fn send_event<E: Event>(&mut self, event: E) {
        self.events.send(event);
    }

    /// Returns a shared reference to the [`Events<E>`] channel, if registered.
    pub fn events<E: Event>(&self) -> Option<&Events<E>> {
        self.events.get::<E>()
    }

    /// Returns a mutable reference to the [`Events<E>`] channel, if registered.
    pub fn events_mut<E: Event>(&mut self) -> Option<&mut Events<E>> {
        self.events.get_mut::<E>()
    }

    /// Returns a shared reference to [`Events<E>`], or [`EcsError::UnregisteredEvent`]
    /// if `E` has not been registered.
    pub fn try_events<E: Event>(&self) -> Result<&Events<E>, EcsError> {
        self.events
            .get::<E>()
            .ok_or(EcsError::UnregisteredEvent {
                event: type_name::<E>(),
            })
    }

    /// Advances the double buffer for event type `E` (no-op if unregistered).
    pub fn update_events<E: Event>(&mut self) {
        let _ = self.events.update::<E>();
    }

    /// Advances the double buffer for event type `E`, returning
    /// [`EcsError::UnregisteredEvent`] if `E` has not been registered.
    pub fn try_update_events<E: Event>(&mut self) -> Result<(), EcsError> {
        if self.events.update::<E>() {
            Ok(())
        } else {
            Err(EcsError::UnregisteredEvent {
                event: type_name::<E>(),
            })
        }
    }

    /// Advances every registered event channel by one frame in deterministic order.
    pub fn update_all_events(&mut self) {
        self.events.update_all();
    }

    /// Clears every registered event channel while preserving cursor monotonicity.
    pub fn clear_all_events(&mut self) {
        self.events.clear_all();
    }
}
