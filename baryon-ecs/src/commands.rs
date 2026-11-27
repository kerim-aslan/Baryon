//! Deferred world mutations and deterministic placeholder entity resolution.

use std::fmt;

use crate::entity::Entity;
use crate::resource::Resource;
use crate::storage::Component;
use crate::World;

type EntityOp = Box<dyn FnOnce(&mut World, Entity) + Send + Sync>;
type WorldOp = Box<dyn FnOnce(&mut World) + Send + Sync>;

enum CommandOp {
    Spawn,
    Despawn(Entity),
    Insert(Entity, EntityOp),
    Remove(Entity, EntityOp),
    InsertResource(WorldOp),
    RemoveResource(WorldOp),
    Custom(WorldOp),
}

/// Queue of deferred structural [`World`] mutations applied deterministically
/// in FIFO order via [`Commands::apply`].
#[derive(Default)]
pub struct Commands {
    ops: Vec<CommandOp>,
    base_placeholder: u32,
    pending_spawns: u32,
    last_base: u32,
    last_resolved: Vec<Entity>,
}

impl Commands {
    /// Creates an empty [`Commands`] buffer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Queues spawning a new entity and returns a generation-0 placeholder [`Entity`].
    ///
    /// Subsequent commands in the same batch (such as [`Commands::insert`] or
    /// [`Commands::despawn`]) may reference this placeholder; it is resolved to
    /// the spawned live [`Entity`] when [`Commands::apply`] executes. Callers
    /// needing the real [`Entity`] afterward can query [`Commands::resolved`].
    pub fn spawn(&mut self) -> Entity {
        let placeholder_idx = self.base_placeholder.saturating_add(self.pending_spawns);
        self.pending_spawns = self.pending_spawns.saturating_add(1);
        let placeholder = Entity::new_placeholder(placeholder_idx);
        self.ops.push(CommandOp::Spawn);
        placeholder
    }

    /// Queues spawning a new entity and returns an [`EntityCommands`] builder.
    pub fn spawn_entity(&mut self) -> EntityCommands<'_> {
        let entity = self.spawn();
        EntityCommands {
            commands: self,
            entity,
        }
    }

    /// Returns an [`EntityCommands`] builder targeting `entity` (live or placeholder).
    pub fn entity(&mut self, entity: Entity) -> EntityCommands<'_> {
        EntityCommands {
            commands: self,
            entity,
        }
    }

    /// Queues despawning `entity` (live or placeholder from this batch).
    pub fn despawn(&mut self, entity: Entity) {
        self.ops.push(CommandOp::Despawn(entity));
    }

    /// Queues inserting `component` onto `entity`.
    ///
    /// If `entity` is no longer alive when [`Commands::apply`] runs, the insert
    /// is safely ignored without panicking.
    pub fn insert<T: Component>(&mut self, entity: Entity, component: T) {
        self.ops.push(CommandOp::Insert(
            entity,
            Box::new(move |world, target| {
                let _ = world.insert(target, component);
            }),
        ));
    }

    /// Queues removing component `T` from `entity`.
    pub fn remove<T: Component>(&mut self, entity: Entity) {
        self.ops.push(CommandOp::Remove(
            entity,
            Box::new(|world, target| {
                let _ = world.remove::<T>(target);
            }),
        ));
    }

    /// Queues inserting or replacing singleton resource `R`.
    pub fn insert_resource<R: Resource>(&mut self, resource: R) {
        self.ops.push(CommandOp::InsertResource(Box::new(move |world| {
            let _ = world.insert_resource(resource);
        })));
    }

    /// Queues removing singleton resource `R`.
    pub fn remove_resource<R: Resource>(&mut self) {
        self.ops.push(CommandOp::RemoveResource(Box::new(|world| {
            let _ = world.remove_resource::<R>();
        })));
    }

    /// Queues an arbitrary deferred closure operating on `&mut World`.
    pub fn queue<F>(&mut self, f: F)
    where
        F: FnOnce(&mut World) + Send + Sync + 'static,
    {
        self.ops.push(CommandOp::Custom(Box::new(f)));
    }

    /// Resolves a placeholder [`Entity`] spawned in the most recent [`Commands::apply`]
    /// batch to its concrete live [`Entity`], if available.
    pub fn resolved(&self, placeholder: Entity) -> Option<Entity> {
        if !placeholder.is_placeholder() || placeholder.index() < self.last_base {
            return None;
        }
        let offset = (placeholder.index() - self.last_base) as usize;
        self.last_resolved.get(offset).copied()
    }

    /// Applies all queued commands to `world` in exact FIFO registration order.
    pub fn apply(&mut self, world: &mut World) {
        let ops = std::mem::take(&mut self.ops);
        let batch_base = self.base_placeholder;
        self.base_placeholder = self.base_placeholder.saturating_add(self.pending_spawns);
        self.pending_spawns = 0;
        self.last_base = batch_base;
        self.last_resolved.clear();

        let resolve = |entity: Entity, resolved: &[Entity]| -> Entity {
            if entity.is_placeholder() && entity.index() >= batch_base {
                let offset = (entity.index() - batch_base) as usize;
                resolved.get(offset).copied().unwrap_or(entity)
            } else {
                entity
            }
        };

        for op in ops {
            match op {
                CommandOp::Spawn => {
                    self.last_resolved.push(world.spawn());
                }
                CommandOp::Despawn(entity) => {
                    let target = resolve(entity, &self.last_resolved);
                    let _ = world.despawn(target);
                }
                CommandOp::Insert(entity, f) => {
                    let target = resolve(entity, &self.last_resolved);
                    f(world, target);
                }
                CommandOp::Remove(entity, f) => {
                    let target = resolve(entity, &self.last_resolved);
                    f(world, target);
                }
                CommandOp::InsertResource(f)
                | CommandOp::RemoveResource(f)
                | CommandOp::Custom(f) => {
                    f(world);
                }
            }
        }
    }

    /// Returns the number of queued commands waiting to be applied.
    #[inline]
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Returns `true` if no commands are queued.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Discards all queued commands without applying them, advancing the
    /// placeholder base so discarded placeholders cannot alias later batches.
    pub fn clear(&mut self) {
        self.ops.clear();
        self.base_placeholder = self.base_placeholder.saturating_add(self.pending_spawns);
        self.pending_spawns = 0;
    }
}

impl fmt::Debug for Commands {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Commands")
            .field("queued", &self.ops.len())
            .field("pending_spawns", &self.pending_spawns)
            .field("last_resolved_len", &self.last_resolved.len())
            .finish()
    }
}

/// Fluent command builder targeting a specific [`Entity`] (live or placeholder).
pub struct EntityCommands<'a> {
    commands: &'a mut Commands,
    entity: Entity,
}

impl<'a> EntityCommands<'a> {
    /// Returns the targeted [`Entity`] (may be a generation-0 placeholder until `apply`).
    #[inline]
    pub fn id(&self) -> Entity {
        self.entity
    }

    /// Queues inserting `component` onto this entity.
    pub fn insert<T: Component>(&mut self, component: T) -> &mut Self {
        self.commands.insert(self.entity, component);
        self
    }

    /// Queues removing component `T` from this entity.
    pub fn remove<T: Component>(&mut self) -> &mut Self {
        self.commands.remove::<T>(self.entity);
        self
    }

    /// Queues despawning this entity.
    pub fn despawn(&mut self) {
        self.commands.despawn(self.entity);
    }
}
