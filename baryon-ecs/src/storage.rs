//! Type-safe `SparseSet` component columns and safe multi-column borrow splitting.

use std::any::{type_name, Any, TypeId};
use std::collections::BTreeMap;

use crate::entity::Entity;
use crate::error::EcsError;

/// Maximum number of column accesses supported in a single multi-column borrow.
pub(crate) const MAX_BORROW_COLS: usize = 16;

/// Marker trait for component types stored in [`crate::World`].
///
/// Automatically implemented for all `Send + Sync + 'static` types.
pub trait Component: Send + Sync + 'static {}

impl<T: Send + Sync + 'static> Component for T {}

/// Generation-checked sparse-set storage mapping [`Entity`] handles to dense
/// component slices `&[T]`.
#[derive(Debug, Clone)]
pub struct SparseSet<T> {
    sparse: Vec<Option<usize>>,
    entities: Vec<Entity>,
    data: Vec<T>,
}

impl<T> Default for SparseSet<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> SparseSet<T> {
    /// Creates an empty [`SparseSet<T>`].
    pub fn new() -> Self {
        Self {
            sparse: Vec::new(),
            entities: Vec::new(),
            data: Vec::new(),
        }
    }

    /// Returns the number of stored components in this column.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if this column contains no components.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns `true` if `entity` (matching both index and generation) is present.
    #[inline]
    pub fn has(&self, entity: Entity) -> bool {
        let Some(Some(dense_idx)) = self.sparse.get(entity.index() as usize).copied() else {
            return false;
        };
        self.entities.get(dense_idx) == Some(&entity)
    }

    /// Returns a shared reference to the component attached to `entity`, if present.
    #[inline]
    pub fn get(&self, entity: Entity) -> Option<&T> {
        let dense_idx = self.sparse.get(entity.index() as usize).copied().flatten()?;
        if self.entities.get(dense_idx) == Some(&entity) {
            self.data.get(dense_idx)
        } else {
            None
        }
    }

    /// Returns a mutable reference to the component attached to `entity`, if present.
    #[inline]
    pub fn get_mut(&mut self, entity: Entity) -> Option<&mut T> {
        let dense_idx = self.sparse.get(entity.index() as usize).copied().flatten()?;
        if self.entities.get(dense_idx) == Some(&entity) {
            self.data.get_mut(dense_idx)
        } else {
            None
        }
    }

    /// Inserts or replaces `value` for `entity`, returning the previous component
    /// if `entity` (with the exact same generation) already had one.
    pub fn insert(&mut self, entity: Entity, value: T) -> Option<T> {
        let idx = entity.index() as usize;
        if idx >= self.sparse.len() {
            self.sparse.resize(idx + 1, None);
        }

        if let Some(dense_idx) = self.sparse[idx] {
            if self.entities[dense_idx] == entity {
                return Some(std::mem::replace(&mut self.data[dense_idx], value));
            }
            self.entities[dense_idx] = entity;
            self.data[dense_idx] = value;
            return None;
        }

        let dense_idx = self.entities.len();
        self.entities.push(entity);
        self.data.push(value);
        self.sparse[idx] = Some(dense_idx);
        None
    }

    /// Removes and returns the component attached to `entity`, using O(1)
    /// swap-remove to keep dense storage tightly packed.
    pub fn remove(&mut self, entity: Entity) -> Option<T> {
        let idx = entity.index() as usize;
        let dense_idx = self.sparse.get(idx).copied().flatten()?;
        if self.entities.get(dense_idx) != Some(&entity) {
            return None;
        }

        self.sparse[idx] = None;
        self.entities.swap_remove(dense_idx);
        let removed = self.data.swap_remove(dense_idx);

        if let Some(&moved) = self.entities.get(dense_idx) {
            self.sparse[moved.index() as usize] = Some(dense_idx);
        }

        Some(removed)
    }

    /// Removes all entities and components from this column.
    pub fn clear(&mut self) {
        self.sparse.clear();
        self.entities.clear();
        self.data.clear();
    }

    /// Returns the dense entity slice aligned 1:1 with [`SparseSet::as_slice`].
    #[inline]
    pub fn entities(&self) -> &[Entity] {
        &self.entities
    }

    /// Returns the dense component data slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Returns the mutable dense component data slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Returns both aligned dense slices `(&[Entity], &[T])`.
    #[inline]
    pub fn as_slices(&self) -> (&[Entity], &[T]) {
        (&self.entities, &self.data)
    }

    /// Returns aligned dense slices `(&[Entity], &mut [T])`.
    #[inline]
    pub fn as_slices_mut(&mut self) -> (&[Entity], &mut [T]) {
        (&self.entities, &mut self.data)
    }

    /// Splits disjoint fields so callers can read `sparse` and `entities`
    /// while mutably indexing `data` under `#![forbid(unsafe_code)]`.
    #[inline]
    pub fn split_mut(&mut self) -> (&[Option<usize>], &[Entity], &mut [T]) {
        (&self.sparse, &self.entities, &mut self.data)
    }

    /// Iterates over `(Entity, &T)` pairs in dense storage order.
    pub fn iter(&self) -> impl Iterator<Item = (Entity, &T)> {
        self.entities.iter().copied().zip(self.data.iter())
    }

    /// Iterates over `(Entity, &mut T)` pairs in dense storage order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (Entity, &mut T)> {
        self.entities.iter().copied().zip(self.data.iter_mut())
    }
}

/// Disjoint mutable borrow view of a [`SparseSet<T>`] used by mutable queries
/// and [`crate::World::sparse_sets_mut`].
pub struct SparseSetMut<'a, T> {
    sparse: &'a [Option<usize>],
    entities: &'a [Entity],
    data: &'a mut [T],
}

impl<'a, T> SparseSetMut<'a, T> {
    pub(crate) fn from_sparse_set(set: &'a mut SparseSet<T>) -> Self {
        let (sparse, entities, data) = set.split_mut();
        Self {
            sparse,
            entities,
            data,
        }
    }

    /// Returns the dense slice of entities owning this component.
    #[inline]
    pub fn entities(&self) -> &'a [Entity] {
        self.entities
    }

    /// Returns the number of stored components in this column.
    #[inline]
    pub fn len(&self) -> usize {
        self.entities.len()
    }

    /// Returns `true` if this column contains no components.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    /// Returns `true` if `entity` (matching both index and generation) is present.
    #[inline]
    pub fn has(&self, entity: Entity) -> bool {
        let Some(Some(dense_idx)) = self.sparse.get(entity.index() as usize).copied() else {
            return false;
        };
        self.entities.get(dense_idx) == Some(&entity)
    }

    /// Returns a shared reference to the component attached to `entity`, if present.
    #[inline]
    pub fn get(&self, entity: Entity) -> Option<&T> {
        let dense_idx = self.sparse.get(entity.index() as usize).copied().flatten()?;
        if self.entities.get(dense_idx) == Some(&entity) {
            self.data.get(dense_idx)
        } else {
            None
        }
    }

    /// Returns a mutable reference to the component attached to `entity`, if present.
    #[inline]
    pub fn get_mut(&mut self, entity: Entity) -> Option<&mut T> {
        let dense_idx = self.sparse.get(entity.index() as usize).copied().flatten()?;
        if self.entities.get(dense_idx) == Some(&entity) {
            self.data.get_mut(dense_idx)
        } else {
            None
        }
    }

    /// Returns aligned dense slices `(&[Entity], &mut [T])`.
    #[inline]
    pub fn as_slices_mut(&mut self) -> (&[Entity], &mut [T]) {
        (self.entities, self.data)
    }
}

/// Type-erased component column interface stored inside [`crate::World`].
pub trait AnyColumn: Send + Sync + 'static {
    /// Returns the [`TypeId`] of the stored component `T`.
    fn type_id(&self) -> TypeId;
    /// Returns `std::any::type_name::<T>()`.
    fn type_name(&self) -> &'static str;
    /// Returns the number of entries in this column.
    fn len(&self) -> usize;
    /// Returns `true` if the column has zero entries.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Returns `true` if `entity` is present in this column.
    fn has(&self, entity: Entity) -> bool;
    /// Returns the dense slice of entities owning this component.
    fn entities(&self) -> &[Entity];
    /// Removes `entity` from this column if present, returning `true` if removed.
    fn remove_entity(&mut self, entity: Entity) -> bool;
    /// Clears all entries in this column.
    fn clear(&mut self);
    /// Upcasts to `&dyn Any` for concrete [`SparseSet<T>`] downcasting.
    fn as_any(&self) -> &dyn Any;
    /// Upcasts to `&mut dyn Any` for concrete [`SparseSet<T>`] downcasting.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

impl<T: Component> AnyColumn for SparseSet<T> {
    fn type_id(&self) -> TypeId {
        TypeId::of::<T>()
    }

    fn type_name(&self) -> &'static str {
        type_name::<T>()
    }

    fn len(&self) -> usize {
        SparseSet::len(self)
    }

    fn has(&self, entity: Entity) -> bool {
        SparseSet::has(self, entity)
    }

    fn entities(&self) -> &[Entity] {
        SparseSet::entities(self)
    }

    fn remove_entity(&mut self, entity: Entity) -> bool {
        SparseSet::remove(self, entity).is_some()
    }

    fn clear(&mut self) {
        SparseSet::clear(self);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Descriptor for a single column access request (internal to [`ColumnSpec`] / queries).
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct ColumnAccess {
    pub(crate) type_id: TypeId,
    pub(crate) type_name: &'static str,
    pub(crate) mutable: bool,
}

impl ColumnAccess {
    #[inline]
    pub(crate) fn shared<T: Component>() -> Self {
        Self {
            type_id: TypeId::of::<T>(),
            type_name: type_name::<T>(),
            mutable: false,
        }
    }

    #[inline]
    pub(crate) fn mutable<T: Component>() -> Self {
        Self {
            type_id: TypeId::of::<T>(),
            type_name: type_name::<T>(),
            mutable: true,
        }
    }
}

/// Fixed-capacity stack buffer of [`ColumnAccess`] descriptors.
#[doc(hidden)]
pub struct AccessList {
    items: [Option<ColumnAccess>; MAX_BORROW_COLS],
    len: usize,
}

impl Default for AccessList {
    fn default() -> Self {
        Self::new()
    }
}

impl AccessList {
    pub(crate) fn new() -> Self {
        Self {
            items: [None; MAX_BORROW_COLS],
            len: 0,
        }
    }

    pub(crate) fn push(&mut self, access: ColumnAccess) -> Result<(), EcsError> {
        if self.len >= MAX_BORROW_COLS {
            return Err(EcsError::TooManyColumns {
                requested: self.len + 1,
                max: MAX_BORROW_COLS,
            });
        }
        self.items[self.len] = Some(access);
        self.len += 1;
        Ok(())
    }

    pub(crate) fn collect_slice(&self, out: &mut [Option<ColumnAccess>; MAX_BORROW_COLS]) -> usize {
        *out = self.items;
        self.len
    }
}

/// Borrowed reference to a dynamic column returned by multi-column splitting.
#[doc(hidden)]
pub enum ColumnBorrow<'a> {
    Shared(&'a dyn AnyColumn),
    Mutable(&'a mut dyn AnyColumn),
}

/// Deterministic container of typed component columns keyed by [`TypeId`].
#[doc(hidden)]
#[derive(Default)]
pub struct ComponentStorages {
    type_to_slot: BTreeMap<TypeId, usize>,
    columns: Vec<Box<dyn AnyColumn>>,
}

impl ComponentStorages {
    pub(crate) fn get_or_insert_column<T: Component>(&mut self) -> &mut SparseSet<T> {
        let id = TypeId::of::<T>();
        let slot = if let Some(&slot) = self.type_to_slot.get(&id) {
            slot
        } else {
            let slot = self.columns.len();
            self.columns.push(Box::new(SparseSet::<T>::new()));
            self.type_to_slot.insert(id, slot);
            slot
        };
        self.columns[slot]
            .as_any_mut()
            .downcast_mut::<SparseSet<T>>()
            .expect("component column TypeId mismatch")
    }

    #[inline]
    pub(crate) fn column_ref<T: Component>(&self) -> Option<&SparseSet<T>> {
        let &slot = self.type_to_slot.get(&TypeId::of::<T>())?;
        self.columns[slot].as_any().downcast_ref::<SparseSet<T>>()
    }

    #[inline]
    pub(crate) fn column_mut_ref<T: Component>(&mut self) -> Option<&mut SparseSet<T>> {
        let &slot = self.type_to_slot.get(&TypeId::of::<T>())?;
        self.columns[slot]
            .as_any_mut()
            .downcast_mut::<SparseSet<T>>()
    }

    pub(crate) fn despawn_entity(&mut self, entity: Entity) {
        for column in &mut self.columns {
            column.remove_entity(entity);
        }
    }

    pub(crate) fn clear(&mut self) {
        for column in &mut self.columns {
            column.clear();
        }
    }

    /// Safely splits disjoint column borrows across `self.columns` using
    /// monotonic `slice::split_at_mut`, validating `TypeId` borrow rules upfront.
    pub(crate) fn borrow_columns(
        &mut self,
        reqs: &[ColumnAccess],
    ) -> Result<[Option<ColumnBorrow<'_>>; MAX_BORROW_COLS], EcsError> {
        let n = reqs.len();
        if n > MAX_BORROW_COLS {
            return Err(EcsError::TooManyColumns {
                requested: n,
                max: MAX_BORROW_COLS,
            });
        }

        // Validate borrow compatibility before touching storage slots.
        for i in 0..n {
            for j in (i + 1)..n {
                if reqs[i].type_id == reqs[j].type_id && (reqs[i].mutable || reqs[j].mutable) {
                    return Err(EcsError::BorrowConflict {
                        component: reqs[i].type_name,
                    });
                }
            }
        }

        let mut unique: [(usize, bool); MAX_BORROW_COLS] = [(0, false); MAX_BORROW_COLS];
        let mut unique_len = 0usize;
        let mut req_to_unique: [Option<usize>; MAX_BORROW_COLS] = [None; MAX_BORROW_COLS];

        for i in 0..n {
            if let Some(&slot) = self.type_to_slot.get(&reqs[i].type_id) {
                let mut found = None;
                for (u, item) in unique[..unique_len].iter().enumerate() {
                    if item.0 == slot {
                        found = Some(u);
                        break;
                    }
                }
                let u = match found {
                    Some(u) => {
                        unique[u].1 |= reqs[i].mutable;
                        u
                    }
                    None => {
                        let u = unique_len;
                        unique[u] = (slot, reqs[i].mutable);
                        unique_len += 1;
                        u
                    }
                };
                req_to_unique[i] = Some(u);
            }
        }

        let mut order: [usize; MAX_BORROW_COLS] = std::array::from_fn(|i| i);
        order[..unique_len].sort_unstable_by_key(|&u| unique[u].0);

        let mut mut_refs: [Option<&mut Box<dyn AnyColumn>>; MAX_BORROW_COLS] =
            std::array::from_fn(|_| None);
        let mut rest = self.columns.as_mut_slice();
        let mut offset = 0usize;

        for &u in &order[..unique_len] {
            let target_idx = unique[u].0;
            let rel = target_idx - offset;
            let (_skip, from_target) = rest.split_at_mut(rel);
            let (elem_slice, after) = from_target.split_at_mut(1);
            mut_refs[u] = elem_slice.iter_mut().next();
            rest = after;
            offset = target_idx + 1;
        }

        fn to_shared(b: &mut Box<dyn AnyColumn>) -> &dyn AnyColumn {
            &**b
        }

        let mut shared_refs: [Option<&dyn AnyColumn>; MAX_BORROW_COLS] = [None; MAX_BORROW_COLS];
        for u in 0..unique_len {
            if !unique[u].1 {
                if let Some(b) = mut_refs[u].take() {
                    shared_refs[u] = Some(to_shared(b));
                }
            }
        }

        let mut out: [Option<ColumnBorrow<'_>>; MAX_BORROW_COLS] = std::array::from_fn(|_| None);
        for i in 0..n {
            if let Some(u) = req_to_unique[i] {
                if reqs[i].mutable {
                    out[i] = mut_refs[u].take().map(|b| ColumnBorrow::Mutable(&mut **b));
                } else {
                    out[i] = shared_refs[u].map(ColumnBorrow::Shared);
                }
            }
        }

        Ok(out)
    }
}

/// Specification of dense component slices requested via [`crate::World::columns_mut`].
///
/// Implemented for `&T`, `&mut T`, `()`, and tuples up to 8 elements.
pub trait ColumnSpec {
    /// Output slice tuple yielded for borrow lifetime `'w`.
    type Output<'w>;

    #[doc(hidden)]
    fn collect_access(list: &mut AccessList) -> Result<(), EcsError>;

    #[doc(hidden)]
    fn extract<'w>(
        borrows: &mut [Option<ColumnBorrow<'w>>],
        cursor: &mut usize,
    ) -> Self::Output<'w>;
}

impl ColumnSpec for () {
    type Output<'w> = ();

    fn collect_access(_list: &mut AccessList) -> Result<(), EcsError> {
        Ok(())
    }

    fn extract<'w>(
        _borrows: &mut [Option<ColumnBorrow<'w>>],
        _cursor: &mut usize,
    ) -> Self::Output<'w> {
    }
}

impl<T: Component> ColumnSpec for &T {
    type Output<'w> = Option<(&'w [Entity], &'w [T])>;

    fn collect_access(list: &mut AccessList) -> Result<(), EcsError> {
        list.push(ColumnAccess::shared::<T>())
    }

    fn extract<'w>(
        borrows: &mut [Option<ColumnBorrow<'w>>],
        cursor: &mut usize,
    ) -> Self::Output<'w> {
        let borrow = borrows[*cursor].take();
        *cursor += 1;
        match borrow? {
            ColumnBorrow::Shared(col) => col
                .as_any()
                .downcast_ref::<SparseSet<T>>()
                .map(SparseSet::as_slices),
            ColumnBorrow::Mutable(_) => None,
        }
    }
}

impl<T: Component> ColumnSpec for &mut T {
    type Output<'w> = Option<(&'w [Entity], &'w mut [T])>;

    fn collect_access(list: &mut AccessList) -> Result<(), EcsError> {
        list.push(ColumnAccess::mutable::<T>())
    }

    fn extract<'w>(
        borrows: &mut [Option<ColumnBorrow<'w>>],
        cursor: &mut usize,
    ) -> Self::Output<'w> {
        let borrow = borrows[*cursor].take();
        *cursor += 1;
        match borrow? {
            ColumnBorrow::Mutable(col) => col
                .as_any_mut()
                .downcast_mut::<SparseSet<T>>()
                .map(SparseSet::as_slices_mut),
            ColumnBorrow::Shared(_) => None,
        }
    }
}

macro_rules! impl_column_spec_tuple {
    ($($name:ident),+) => {
        impl<$($name: ColumnSpec),+> ColumnSpec for ($($name,)+) {
            type Output<'w> = ($($name::Output<'w>,)+);

            fn collect_access(list: &mut AccessList) -> Result<(), EcsError> {
                $($name::collect_access(list)?;)+
                Ok(())
            }

            fn extract<'w>(
                borrows: &mut [Option<ColumnBorrow<'w>>],
                cursor: &mut usize,
            ) -> Self::Output<'w> {
                ($($name::extract(borrows, cursor),)+)
            }
        }
    };
}

impl_column_spec_tuple!(C1);
impl_column_spec_tuple!(C1, C2);
impl_column_spec_tuple!(C1, C2, C3);
impl_column_spec_tuple!(C1, C2, C3, C4);
impl_column_spec_tuple!(C1, C2, C3, C4, C5);
impl_column_spec_tuple!(C1, C2, C3, C4, C5, C6);
impl_column_spec_tuple!(C1, C2, C3, C4, C5, C6, C7);
impl_column_spec_tuple!(C1, C2, C3, C4, C5, C6, C7, C8);

/// Specification of O(1) sparse-set component views requested via
/// [`crate::World::sparse_sets_mut`].
///
/// Implemented for `&T`, `&mut T`, `()`, and tuples up to 8 elements.
pub trait SparseSetSpec {
    /// Output sparse-set view tuple yielded for borrow lifetime `'w`.
    type Output<'w>;

    #[doc(hidden)]
    fn collect_access(list: &mut AccessList) -> Result<(), EcsError>;

    #[doc(hidden)]
    fn extract<'w>(
        borrows: &mut [Option<ColumnBorrow<'w>>],
        cursor: &mut usize,
    ) -> Self::Output<'w>;
}

impl SparseSetSpec for () {
    type Output<'w> = ();

    fn collect_access(_list: &mut AccessList) -> Result<(), EcsError> {
        Ok(())
    }

    fn extract<'w>(
        _borrows: &mut [Option<ColumnBorrow<'w>>],
        _cursor: &mut usize,
    ) -> Self::Output<'w> {
    }
}

impl<T: Component> SparseSetSpec for &T {
    type Output<'w> = Option<&'w SparseSet<T>>;

    fn collect_access(list: &mut AccessList) -> Result<(), EcsError> {
        list.push(ColumnAccess::shared::<T>())
    }

    fn extract<'w>(
        borrows: &mut [Option<ColumnBorrow<'w>>],
        cursor: &mut usize,
    ) -> Self::Output<'w> {
        let borrow = borrows[*cursor].take();
        *cursor += 1;
        match borrow? {
            ColumnBorrow::Shared(col) => col.as_any().downcast_ref::<SparseSet<T>>(),
            ColumnBorrow::Mutable(_) => None,
        }
    }
}

impl<T: Component> SparseSetSpec for &mut T {
    type Output<'w> = Option<SparseSetMut<'w, T>>;

    fn collect_access(list: &mut AccessList) -> Result<(), EcsError> {
        list.push(ColumnAccess::mutable::<T>())
    }

    fn extract<'w>(
        borrows: &mut [Option<ColumnBorrow<'w>>],
        cursor: &mut usize,
    ) -> Self::Output<'w> {
        let borrow = borrows[*cursor].take();
        *cursor += 1;
        match borrow? {
            ColumnBorrow::Mutable(col) => col
                .as_any_mut()
                .downcast_mut::<SparseSet<T>>()
                .map(SparseSetMut::from_sparse_set),
            ColumnBorrow::Shared(_) => None,
        }
    }
}

macro_rules! impl_sparse_set_spec_tuple {
    ($($name:ident),+) => {
        impl<$($name: SparseSetSpec),+> SparseSetSpec for ($($name,)+) {
            type Output<'w> = ($($name::Output<'w>,)+);

            fn collect_access(list: &mut AccessList) -> Result<(), EcsError> {
                $($name::collect_access(list)?;)+
                Ok(())
            }

            fn extract<'w>(
                borrows: &mut [Option<ColumnBorrow<'w>>],
                cursor: &mut usize,
            ) -> Self::Output<'w> {
                ($($name::extract(borrows, cursor),)+)
            }
        }
    };
}

impl_sparse_set_spec_tuple!(C1);
impl_sparse_set_spec_tuple!(C1, C2);
impl_sparse_set_spec_tuple!(C1, C2, C3);
impl_sparse_set_spec_tuple!(C1, C2, C3, C4);
impl_sparse_set_spec_tuple!(C1, C2, C3, C4, C5);
impl_sparse_set_spec_tuple!(C1, C2, C3, C4, C5, C6);
impl_sparse_set_spec_tuple!(C1, C2, C3, C4, C5, C6, C7);
impl_sparse_set_spec_tuple!(C1, C2, C3, C4, C5, C6, C7, C8);
