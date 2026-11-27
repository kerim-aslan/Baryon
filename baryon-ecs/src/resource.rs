//! Type-safe singleton resource storage backed by a deterministic `BTreeMap`.

use std::any::{type_name, Any, TypeId};
use std::collections::BTreeMap;
use std::fmt;

/// Marker trait for singleton resources stored in [`Resources`] and [`crate::World`].
///
/// Automatically implemented for all `Send + Sync + 'static` types.
pub trait Resource: Send + Sync + 'static {}

impl<T: Send + Sync + 'static> Resource for T {}

struct ResourceEntry {
    value: Box<dyn Any + Send + Sync>,
    type_name: &'static str,
}

/// Deterministic, type-erased singleton storage keyed by [`TypeId`].
#[derive(Default)]
pub struct Resources {
    entries: BTreeMap<TypeId, ResourceEntry>,
}

impl Resources {
    /// Creates an empty [`Resources`] container.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a resource of type `R`, returning the previous value if one existed.
    pub fn insert<R: Resource>(&mut self, resource: R) -> Option<R> {
        let entry = ResourceEntry {
            value: Box::new(resource),
            type_name: type_name::<R>(),
        };
        self.entries
            .insert(TypeId::of::<R>(), entry)
            .and_then(|prev| prev.value.downcast::<R>().ok().map(|b| *b))
    }

    /// Returns a shared reference to the resource of type `R`, if present.
    pub fn get<R: Resource>(&self) -> Option<&R> {
        self.entries
            .get(&TypeId::of::<R>())
            .and_then(|entry| entry.value.downcast_ref::<R>())
    }

    /// Returns a mutable reference to the resource of type `R`, if present.
    pub fn get_mut<R: Resource>(&mut self) -> Option<&mut R> {
        self.entries
            .get_mut(&TypeId::of::<R>())
            .and_then(|entry| entry.value.downcast_mut::<R>())
    }

    /// Removes and returns the resource of type `R`, if present.
    pub fn remove<R: Resource>(&mut self) -> Option<R> {
        self.entries
            .remove(&TypeId::of::<R>())
            .and_then(|entry| entry.value.downcast::<R>().ok().map(|b| *b))
    }

    /// Returns `true` if a resource of type `R` is currently stored.
    pub fn has<R: Resource>(&self) -> bool {
        self.entries.contains_key(&TypeId::of::<R>())
    }

    /// Returns a mutable reference to `R`, inserting the result of `f()` if absent.
    pub fn get_or_insert_with<R: Resource>(&mut self, f: impl FnOnce() -> R) -> &mut R {
        let entry = self
            .entries
            .entry(TypeId::of::<R>())
            .or_insert_with(|| ResourceEntry {
                value: Box::new(f()),
                type_name: type_name::<R>(),
            });
        entry
            .value
            .downcast_mut::<R>()
            .expect("resource type mismatch for TypeId")
    }

    /// Returns the number of stored resources.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no resources are stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Removes all stored resources.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

impl fmt::Debug for Resources {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&'static str> = self.entries.values().map(|e| e.type_name).collect();
        f.debug_struct("Resources")
            .field("types", &names)
            .finish()
    }
}
