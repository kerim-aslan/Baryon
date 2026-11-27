//! Generational entity identifiers and deterministic entity allocation.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::EcsError;

/// A lightweight, generational handle identifying an entity in a [`crate::World`].
///
/// Live entities always have `generation >= 1`. Generation `0` is reserved for
/// invalid/null handles and deferred [`crate::Commands`] placeholders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Entity {
    index: u32,
    generation: u32,
}

impl Entity {
    /// Returns the slot index of this entity.
    #[inline]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Returns the generation counter of this entity.
    #[inline]
    pub const fn generation(self) -> u32 {
        self.generation
    }

    /// Packs `(index, generation)` into a `u64` representation.
    #[inline]
    pub const fn to_bits(self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    /// Unpacks an [`Entity`] from a `u64` representation produced by [`Entity::to_bits`].
    #[inline]
    pub const fn from_bits(bits: u64) -> Self {
        Self {
            index: bits as u32,
            generation: (bits >> 32) as u32,
        }
    }

    /// Creates a generation-0 placeholder handle for deferred command batches.
    #[inline]
    pub(crate) const fn new_placeholder(index: u32) -> Self {
        Self {
            index,
            generation: 0,
        }
    }

    /// Returns `true` if this handle uses the reserved placeholder generation `0`.
    #[inline]
    pub(crate) const fn is_placeholder(self) -> bool {
        self.generation == 0
    }
}

impl fmt::Display for Entity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}v{}", self.index, self.generation)
    }
}

#[derive(Debug, Clone, Copy)]
struct EntitySlot {
    generation: u32,
    alive: bool,
    dense_index: usize,
}

/// Deterministic, generational allocator tracking live [`Entity`] handles.
///
/// Recycled slots increment their generation via `checked_add(1)` and retire
/// permanently if they reach `u32::MAX`, preventing ABA handle aliasing.
#[derive(Debug, Clone, Default)]
pub struct EntityAllocator {
    slots: Vec<EntitySlot>,
    free_list: Vec<u32>,
    dense_entities: Vec<Entity>,
}

impl EntityAllocator {
    /// Creates an empty [`EntityAllocator`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocates and returns a new live [`Entity`].
    ///
    /// # Panics
    ///
    /// Panics if the allocator exceeds `u32::MAX` simultaneous or non-retired slots.
    pub fn spawn(&mut self) -> Entity {
        self.try_spawn()
            .expect("entity allocator capacity exceeded")
    }

    /// Attempts to allocate and return a new live [`Entity`].
    pub fn try_spawn(&mut self) -> Result<Entity, EcsError> {
        if let Some(index) = self.free_list.pop() {
            let slot = &mut self.slots[index as usize];
            debug_assert!(!slot.alive);
            debug_assert!(slot.generation >= 1);
            let entity = Entity {
                index,
                generation: slot.generation,
            };
            slot.alive = true;
            slot.dense_index = self.dense_entities.len();
            self.dense_entities.push(entity);
            return Ok(entity);
        }

        if self.slots.len() >= u32::MAX as usize {
            return Err(EcsError::CapacityExceeded);
        }

        let index = self.slots.len() as u32;
        let generation = 1;
        let entity = Entity { index, generation };
        let dense_index = self.dense_entities.len();
        self.slots.push(EntitySlot {
            generation,
            alive: true,
            dense_index,
        });
        self.dense_entities.push(entity);
        Ok(entity)
    }

    /// Despawns `entity`, returning `true` if it was alive and `false` if already
    /// dead, stale, or out of range.
    pub fn despawn(&mut self, entity: Entity) -> bool {
        if entity.generation == 0 {
            return false;
        }
        let Some(slot) = self.slots.get_mut(entity.index as usize) else {
            return false;
        };
        if !slot.alive || slot.generation != entity.generation {
            return false;
        }

        let dense_idx = slot.dense_index;
        slot.alive = false;
        slot.dense_index = 0;

        if let Some(next_gen) = slot.generation.checked_add(1) {
            slot.generation = next_gen;
            self.free_list.push(entity.index);
        }

        self.dense_entities.swap_remove(dense_idx);
        if let Some(&moved) = self.dense_entities.get(dense_idx) {
            self.slots[moved.index as usize].dense_index = dense_idx;
        }

        true
    }

    /// Returns `true` if `entity` currently refers to a live entity.
    #[inline]
    pub fn is_alive(&self, entity: Entity) -> bool {
        if entity.generation == 0 {
            return false;
        }
        self.slots
            .get(entity.index as usize)
            .is_some_and(|slot| slot.alive && slot.generation == entity.generation)
    }

    /// Returns the number of currently live entities.
    #[inline]
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }

    /// Returns `true` if there are no live entities.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }

    /// Returns a packed slice of all live entities in deterministic storage order.
    #[inline]
    pub fn entities(&self) -> &[Entity] {
        &self.dense_entities
    }

    /// Despawns all live entities while incrementing slot generations so
    /// previously issued handles remain invalid.
    pub fn clear(&mut self) {
        self.dense_entities.clear();
        self.free_list.clear();

        for idx in (0..self.slots.len()).rev() {
            let slot = &mut self.slots[idx];
            if slot.alive {
                slot.alive = false;
                slot.dense_index = 0;
                if let Some(next_gen) = slot.generation.checked_add(1) {
                    slot.generation = next_gen;
                    self.free_list.push(idx as u32);
                }
            } else if slot.generation < u32::MAX {
                self.free_list.push(idx as u32);
            }
        }
    }
}
