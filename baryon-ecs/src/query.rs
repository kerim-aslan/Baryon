//! Type-safe read and mutable queries with `With<T>` and `Without<T>` filters.

use std::any::TypeId;
use std::iter::FusedIterator;
use std::marker::PhantomData;

use crate::entity::Entity;
use crate::error::EcsError;
use crate::storage::{
    ColumnAccess, ColumnBorrow, Component, ComponentStorages, SparseSet, SparseSetMut,
    MAX_BORROW_COLS,
};

/// Query filter requiring that matched entities possess component `T`.
#[derive(Debug)]
pub struct With<T: Component>(PhantomData<fn() -> T>);

impl<T: Component> Default for With<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T: Component> Clone for With<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Component> Copy for With<T> {}

/// Query filter requiring that matched entities do not possess component `T`.
#[derive(Debug)]
pub struct Without<T: Component>(PhantomData<fn() -> T>);

impl<T: Component> Default for Without<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T: Component> Clone for Without<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Component> Copy for Without<T> {}

/// Internal descriptor of a single query access item for conflict/redundancy checks.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct QueryReq {
    pub(crate) access: ColumnAccess,
    pub(crate) required: bool,
}

/// Stack buffer collecting query access requirements.
#[doc(hidden)]
pub struct QueryReqList {
    items: [Option<QueryReq>; MAX_BORROW_COLS],
    len: usize,
}

impl Default for QueryReqList {
    fn default() -> Self {
        Self::new()
    }
}

impl QueryReqList {
    pub(crate) fn new() -> Self {
        Self {
            items: [None; MAX_BORROW_COLS],
            len: 0,
        }
    }

    pub(crate) fn push(&mut self, req: QueryReq) -> Result<(), EcsError> {
        if self.len >= MAX_BORROW_COLS {
            return Err(EcsError::TooManyColumns {
                requested: self.len + 1,
                max: MAX_BORROW_COLS,
            });
        }
        self.items[self.len] = Some(req);
        self.len += 1;
        Ok(())
    }

    pub(crate) fn find_required(&self, type_id: TypeId) -> bool {
        for item in self.items[..self.len].iter().flatten() {
            if item.access.type_id == type_id && item.required {
                return true;
            }
        }
        false
    }
}

/// Internal descriptor of a filter term (`With<T>` or `Without<T>`).
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct FilterTerm {
    pub(crate) access: ColumnAccess,
    pub(crate) is_with: bool,
}

/// Stack buffer collecting filter terms.
#[doc(hidden)]
pub struct FilterTermList {
    items: [Option<FilterTerm>; MAX_BORROW_COLS],
    len: usize,
}

impl Default for FilterTermList {
    fn default() -> Self {
        Self::new()
    }
}

impl FilterTermList {
    pub(crate) fn new() -> Self {
        Self {
            items: [None; MAX_BORROW_COLS],
            len: 0,
        }
    }

    pub(crate) fn push(&mut self, term: FilterTerm) -> Result<(), EcsError> {
        if self.len >= MAX_BORROW_COLS {
            return Err(EcsError::TooManyColumns {
                requested: self.len + 1,
                max: MAX_BORROW_COLS,
            });
        }
        self.items[self.len] = Some(term);
        self.len += 1;
        Ok(())
    }
}

#[inline]
pub(crate) fn pick_smaller<'a>(
    a: Option<&'a [Entity]>,
    b: Option<&'a [Entity]>,
) -> Option<&'a [Entity]> {
    match (a, b) {
        (Some(x), Some(y)) => {
            if x.len() <= y.len() {
                Some(x)
            } else {
                Some(y)
            }
        }
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

/// Filter applied to a [`crate::World`] query.
///
/// Implemented for `()`, [`With<T>`], [`Without<T>`], and tuples up to 8 elements.
pub trait QueryFilter {
    #[doc(hidden)]
    type State<'w>;

    #[doc(hidden)]
    fn prepare_read(storages: &ComponentStorages) -> Self::State<'_>;

    #[doc(hidden)]
    fn collect_terms(list: &mut FilterTermList) -> Result<(), EcsError>;

    #[doc(hidden)]
    fn extract_mut<'w>(
        borrows: &mut [Option<ColumnBorrow<'w>>],
        cursor: &mut usize,
        q_reqs: &QueryReqList,
    ) -> Self::State<'w>;

    #[doc(hidden)]
    fn all_required_present(state: &Self::State<'_>) -> bool;

    #[doc(hidden)]
    fn smallest_required<'w>(state: &Self::State<'w>) -> Option<&'w [Entity]>;

    #[doc(hidden)]
    fn matches(state: &Self::State<'_>, entity: Entity) -> bool;
}

impl QueryFilter for () {
    type State<'w> = ();

    fn prepare_read(_storages: &ComponentStorages) -> Self::State<'_> {}

    fn collect_terms(_list: &mut FilterTermList) -> Result<(), EcsError> {
        Ok(())
    }

    fn extract_mut<'w>(
        _borrows: &mut [Option<ColumnBorrow<'w>>],
        _cursor: &mut usize,
        _q_reqs: &QueryReqList,
    ) -> Self::State<'w> {
    }

    fn all_required_present(_state: &Self::State<'_>) -> bool {
        true
    }

    fn smallest_required<'w>(_state: &Self::State<'w>) -> Option<&'w [Entity]> {
        None
    }

    #[inline]
    fn matches(_state: &Self::State<'_>, _entity: Entity) -> bool {
        true
    }
}

/// Internal filter state for `With<T>` during read or mutable queries.
#[doc(hidden)]
pub enum WithState<'w, T: Component> {
    /// Column reference (when not already guaranteed by a required query term).
    Column(Option<&'w SparseSet<T>>),
    /// Guaranteed present because `Q` already requires `T`.
    GuaranteedByQuery,
}

impl<T: Component> QueryFilter for With<T> {
    type State<'w> = WithState<'w, T>;

    fn prepare_read(storages: &ComponentStorages) -> Self::State<'_> {
        WithState::Column(storages.column_ref::<T>())
    }

    fn collect_terms(list: &mut FilterTermList) -> Result<(), EcsError> {
        list.push(FilterTerm {
            access: ColumnAccess::shared::<T>(),
            is_with: true,
        })
    }

    fn extract_mut<'w>(
        borrows: &mut [Option<ColumnBorrow<'w>>],
        cursor: &mut usize,
        q_reqs: &QueryReqList,
    ) -> Self::State<'w> {
        if q_reqs.find_required(TypeId::of::<T>()) {
            return WithState::GuaranteedByQuery;
        }
        let borrow = borrows[*cursor].take();
        *cursor += 1;
        let col = match borrow {
            Some(ColumnBorrow::Shared(c)) => c.as_any().downcast_ref::<SparseSet<T>>(),
            _ => None,
        };
        WithState::Column(col)
    }

    fn all_required_present(state: &Self::State<'_>) -> bool {
        match state {
            WithState::Column(col) => col.is_some_and(|c| !c.is_empty()),
            WithState::GuaranteedByQuery => true,
        }
    }

    fn smallest_required<'w>(state: &Self::State<'w>) -> Option<&'w [Entity]> {
        match state {
            WithState::Column(col) => col.map(SparseSet::entities),
            WithState::GuaranteedByQuery => None,
        }
    }

    #[inline]
    fn matches(state: &Self::State<'_>, entity: Entity) -> bool {
        match state {
            WithState::Column(Some(col)) => col.has(entity),
            WithState::Column(None) => false,
            WithState::GuaranteedByQuery => true,
        }
    }
}

impl<T: Component> QueryFilter for Without<T> {
    type State<'w> = Option<&'w SparseSet<T>>;

    fn prepare_read(storages: &ComponentStorages) -> Self::State<'_> {
        storages.column_ref::<T>()
    }

    fn collect_terms(list: &mut FilterTermList) -> Result<(), EcsError> {
        list.push(FilterTerm {
            access: ColumnAccess::shared::<T>(),
            is_with: false,
        })
    }

    fn extract_mut<'w>(
        borrows: &mut [Option<ColumnBorrow<'w>>],
        cursor: &mut usize,
        q_reqs: &QueryReqList,
    ) -> Self::State<'w> {
        if q_reqs.find_required(TypeId::of::<T>()) {
            return None;
        }
        let borrow = borrows[*cursor].take();
        *cursor += 1;
        match borrow {
            Some(ColumnBorrow::Shared(c)) => c.as_any().downcast_ref::<SparseSet<T>>(),
            _ => None,
        }
    }

    fn all_required_present(_state: &Self::State<'_>) -> bool {
        true
    }

    fn smallest_required<'w>(_state: &Self::State<'w>) -> Option<&'w [Entity]> {
        None
    }

    #[inline]
    fn matches(state: &Self::State<'_>, entity: Entity) -> bool {
        match state {
            Some(col) => !col.has(entity),
            None => true,
        }
    }
}

macro_rules! impl_query_filter_tuple {
    ($($name:ident : $idx:tt),+) => {
        impl<$($name: QueryFilter),+> QueryFilter for ($($name,)+) {
            type State<'w> = ($($name::State<'w>,)+);

            fn prepare_read(storages: &ComponentStorages) -> Self::State<'_> {
                ($($name::prepare_read(storages),)+)
            }

            fn collect_terms(list: &mut FilterTermList) -> Result<(), EcsError> {
                $($name::collect_terms(list)?;)+
                Ok(())
            }

            fn extract_mut<'w>(
                borrows: &mut [Option<ColumnBorrow<'w>>],
                cursor: &mut usize,
                q_reqs: &QueryReqList,
            ) -> Self::State<'w> {
                ($($name::extract_mut(borrows, cursor, q_reqs),)+)
            }

            fn all_required_present(state: &Self::State<'_>) -> bool {
                $($name::all_required_present(&state.$idx))&&+
            }

            fn smallest_required<'w>(state: &Self::State<'w>) -> Option<&'w [Entity]> {
                let mut best: Option<&'w [Entity]> = None;
                $(
                    best = pick_smaller(best, $name::smallest_required(&state.$idx));
                )+
                best
            }

            #[inline]
            fn matches(state: &Self::State<'_>, entity: Entity) -> bool {
                $($name::matches(&state.$idx, entity))&&+
            }
        }
    };
}

impl_query_filter_tuple!(F1: 0);
impl_query_filter_tuple!(F1: 0, F2: 1);
impl_query_filter_tuple!(F1: 0, F2: 1, F3: 2);
impl_query_filter_tuple!(F1: 0, F2: 1, F3: 2, F4: 3);
impl_query_filter_tuple!(F1: 0, F2: 1, F3: 2, F4: 3, F5: 4);
impl_query_filter_tuple!(F1: 0, F2: 1, F3: 2, F4: 3, F5: 4, F6: 5);
impl_query_filter_tuple!(F1: 0, F2: 1, F3: 2, F4: 3, F5: 4, F6: 5, F7: 6);
impl_query_filter_tuple!(F1: 0, F2: 1, F3: 2, F4: 3, F5: 4, F6: 5, F7: 6, F8: 7);

/// Read-only query specification supporting shared iteration via [`QueryIter`].
///
/// Implemented for `()`, [`Entity`], `&T`, `Option<&T>`, and tuples up to 8 elements.
pub trait ReadQuerySpec {
    /// Item yielded for borrow lifetime `'w`.
    type Item<'w>;

    #[doc(hidden)]
    type ReadState<'w>;

    #[doc(hidden)]
    fn prepare_read(storages: &ComponentStorages) -> Self::ReadState<'_>;

    #[doc(hidden)]
    fn all_required_present(state: &Self::ReadState<'_>) -> bool;

    #[doc(hidden)]
    fn smallest_required<'w>(state: &Self::ReadState<'w>) -> Option<&'w [Entity]>;

    #[doc(hidden)]
    fn fetch_read<'w>(state: &Self::ReadState<'w>, entity: Entity) -> Option<Self::Item<'w>>;
}

impl ReadQuerySpec for () {
    type Item<'w> = ();
    type ReadState<'w> = ();

    fn prepare_read(_storages: &ComponentStorages) -> Self::ReadState<'_> {}

    fn all_required_present(_state: &Self::ReadState<'_>) -> bool {
        true
    }

    fn smallest_required<'w>(_state: &Self::ReadState<'w>) -> Option<&'w [Entity]> {
        None
    }

    #[inline]
    fn fetch_read<'w>(_state: &Self::ReadState<'w>, _entity: Entity) -> Option<Self::Item<'w>> {
        Some(())
    }
}

impl ReadQuerySpec for Entity {
    type Item<'w> = Entity;
    type ReadState<'w> = ();

    fn prepare_read(_storages: &ComponentStorages) -> Self::ReadState<'_> {}

    fn all_required_present(_state: &Self::ReadState<'_>) -> bool {
        true
    }

    fn smallest_required<'w>(_state: &Self::ReadState<'w>) -> Option<&'w [Entity]> {
        None
    }

    #[inline]
    fn fetch_read<'w>(_state: &Self::ReadState<'w>, entity: Entity) -> Option<Self::Item<'w>> {
        Some(entity)
    }
}

impl<T: Component> ReadQuerySpec for &T {
    type Item<'w> = &'w T;
    type ReadState<'w> = Option<&'w SparseSet<T>>;

    fn prepare_read(storages: &ComponentStorages) -> Self::ReadState<'_> {
        storages.column_ref::<T>()
    }

    fn all_required_present(state: &Self::ReadState<'_>) -> bool {
        state.is_some_and(|col| !col.is_empty())
    }

    fn smallest_required<'w>(state: &Self::ReadState<'w>) -> Option<&'w [Entity]> {
        state.map(SparseSet::entities)
    }

    #[inline]
    fn fetch_read<'w>(state: &Self::ReadState<'w>, entity: Entity) -> Option<Self::Item<'w>> {
        state.as_ref()?.get(entity)
    }
}

impl<T: Component> ReadQuerySpec for Option<&T> {
    type Item<'w> = Option<&'w T>;
    type ReadState<'w> = Option<&'w SparseSet<T>>;

    fn prepare_read(storages: &ComponentStorages) -> Self::ReadState<'_> {
        storages.column_ref::<T>()
    }

    fn all_required_present(_state: &Self::ReadState<'_>) -> bool {
        true
    }

    fn smallest_required<'w>(_state: &Self::ReadState<'w>) -> Option<&'w [Entity]> {
        None
    }

    #[inline]
    fn fetch_read<'w>(state: &Self::ReadState<'w>, entity: Entity) -> Option<Self::Item<'w>> {
        Some(state.as_ref().and_then(|col| col.get(entity)))
    }
}

macro_rules! impl_read_query_tuple {
    ($($name:ident : $idx:tt),+) => {
        impl<$($name: ReadQuerySpec),+> ReadQuerySpec for ($($name,)+) {
            type Item<'w> = ($($name::Item<'w>,)+);
            type ReadState<'w> = ($($name::ReadState<'w>,)+);

            fn prepare_read(storages: &ComponentStorages) -> Self::ReadState<'_> {
                ($($name::prepare_read(storages),)+)
            }

            fn all_required_present(state: &Self::ReadState<'_>) -> bool {
                $($name::all_required_present(&state.$idx))&&+
            }

            fn smallest_required<'w>(state: &Self::ReadState<'w>) -> Option<&'w [Entity]> {
                let mut best: Option<&'w [Entity]> = None;
                $(
                    best = pick_smaller(best, $name::smallest_required(&state.$idx));
                )+
                best
            }

            #[inline]
            fn fetch_read<'w>(
                state: &Self::ReadState<'w>,
                entity: Entity,
            ) -> Option<Self::Item<'w>> {
                Some(($($name::fetch_read(&state.$idx, entity)?,)+))
            }
        }
    };
}

impl_read_query_tuple!(Q1: 0);
impl_read_query_tuple!(Q1: 0, Q2: 1);
impl_read_query_tuple!(Q1: 0, Q2: 1, Q3: 2);
impl_read_query_tuple!(Q1: 0, Q2: 1, Q3: 2, Q4: 3);
impl_read_query_tuple!(Q1: 0, Q2: 1, Q3: 2, Q4: 3, Q5: 4);
impl_read_query_tuple!(Q1: 0, Q2: 1, Q3: 2, Q4: 3, Q5: 4, Q6: 5);
impl_read_query_tuple!(Q1: 0, Q2: 1, Q3: 2, Q4: 3, Q5: 4, Q6: 5, Q7: 6);
impl_read_query_tuple!(Q1: 0, Q2: 1, Q3: 2, Q4: 3, Q5: 4, Q6: 5, Q7: 6, Q8: 7);

/// Mutable-capable query specification executed via
/// [`crate::World::query_for_each_mut`] and [`crate::World::query_filtered_for_each_mut`].
///
/// Implemented for `()`, [`Entity`], `&T`, `&mut T`, `Option<&T>`, `Option<&mut T>`,
/// and tuples up to 8 elements.
pub trait QuerySpec {
    /// Item yielded per matched entity for callback lifetime `'a`.
    type Item<'a>;

    #[doc(hidden)]
    type MutState<'w>;

    #[doc(hidden)]
    fn collect_reqs(list: &mut QueryReqList) -> Result<(), EcsError>;

    #[doc(hidden)]
    fn extract_mut<'w>(
        borrows: &mut [Option<ColumnBorrow<'w>>],
        cursor: &mut usize,
    ) -> Self::MutState<'w>;

    #[doc(hidden)]
    fn all_required_present_mut(state: &Self::MutState<'_>) -> bool;

    #[doc(hidden)]
    fn smallest_required_mut<'w>(state: &Self::MutState<'w>) -> Option<&'w [Entity]>;

    #[doc(hidden)]
    fn fetch_mut<'w, 'a>(
        state: &'a mut Self::MutState<'w>,
        entity: Entity,
    ) -> Option<Self::Item<'a>>
    where
        'w: 'a;
}

impl QuerySpec for () {
    type Item<'a> = ();
    type MutState<'w> = ();

    fn collect_reqs(_list: &mut QueryReqList) -> Result<(), EcsError> {
        Ok(())
    }

    fn extract_mut<'w>(
        _borrows: &mut [Option<ColumnBorrow<'w>>],
        _cursor: &mut usize,
    ) -> Self::MutState<'w> {
    }

    fn all_required_present_mut(_state: &Self::MutState<'_>) -> bool {
        true
    }

    fn smallest_required_mut<'w>(_state: &Self::MutState<'w>) -> Option<&'w [Entity]> {
        None
    }

    #[inline]
    fn fetch_mut<'w, 'a>(
        _state: &'a mut Self::MutState<'w>,
        _entity: Entity,
    ) -> Option<Self::Item<'a>>
    where
        'w: 'a,
    {
        Some(())
    }
}

impl QuerySpec for Entity {
    type Item<'a> = Entity;
    type MutState<'w> = ();

    fn collect_reqs(_list: &mut QueryReqList) -> Result<(), EcsError> {
        Ok(())
    }

    fn extract_mut<'w>(
        _borrows: &mut [Option<ColumnBorrow<'w>>],
        _cursor: &mut usize,
    ) -> Self::MutState<'w> {
    }

    fn all_required_present_mut(_state: &Self::MutState<'_>) -> bool {
        true
    }

    fn smallest_required_mut<'w>(_state: &Self::MutState<'w>) -> Option<&'w [Entity]> {
        None
    }

    #[inline]
    fn fetch_mut<'w, 'a>(
        _state: &'a mut Self::MutState<'w>,
        entity: Entity,
    ) -> Option<Self::Item<'a>>
    where
        'w: 'a,
    {
        Some(entity)
    }
}

impl<T: Component> QuerySpec for &T {
    type Item<'a> = &'a T;
    type MutState<'w> = Option<&'w SparseSet<T>>;

    fn collect_reqs(list: &mut QueryReqList) -> Result<(), EcsError> {
        list.push(QueryReq {
            access: ColumnAccess::shared::<T>(),
            required: true,
        })
    }

    fn extract_mut<'w>(
        borrows: &mut [Option<ColumnBorrow<'w>>],
        cursor: &mut usize,
    ) -> Self::MutState<'w> {
        let borrow = borrows[*cursor].take();
        *cursor += 1;
        match borrow {
            Some(ColumnBorrow::Shared(col)) => col.as_any().downcast_ref::<SparseSet<T>>(),
            _ => None,
        }
    }

    fn all_required_present_mut(state: &Self::MutState<'_>) -> bool {
        state.is_some_and(|col| !col.is_empty())
    }

    fn smallest_required_mut<'w>(state: &Self::MutState<'w>) -> Option<&'w [Entity]> {
        state.map(SparseSet::entities)
    }

    #[inline]
    fn fetch_mut<'w, 'a>(
        state: &'a mut Self::MutState<'w>,
        entity: Entity,
    ) -> Option<Self::Item<'a>>
    where
        'w: 'a,
    {
        state.as_ref()?.get(entity)
    }
}

impl<T: Component> QuerySpec for Option<&T> {
    type Item<'a> = Option<&'a T>;
    type MutState<'w> = Option<&'w SparseSet<T>>;

    fn collect_reqs(list: &mut QueryReqList) -> Result<(), EcsError> {
        list.push(QueryReq {
            access: ColumnAccess::shared::<T>(),
            required: false,
        })
    }

    fn extract_mut<'w>(
        borrows: &mut [Option<ColumnBorrow<'w>>],
        cursor: &mut usize,
    ) -> Self::MutState<'w> {
        let borrow = borrows[*cursor].take();
        *cursor += 1;
        match borrow {
            Some(ColumnBorrow::Shared(col)) => col.as_any().downcast_ref::<SparseSet<T>>(),
            _ => None,
        }
    }

    fn all_required_present_mut(_state: &Self::MutState<'_>) -> bool {
        true
    }

    fn smallest_required_mut<'w>(_state: &Self::MutState<'w>) -> Option<&'w [Entity]> {
        None
    }

    #[inline]
    fn fetch_mut<'w, 'a>(
        state: &'a mut Self::MutState<'w>,
        entity: Entity,
    ) -> Option<Self::Item<'a>>
    where
        'w: 'a,
    {
        Some(state.as_ref().and_then(|col| col.get(entity)))
    }
}

impl<T: Component> QuerySpec for &mut T {
    type Item<'a> = &'a mut T;
    type MutState<'w> = Option<SparseSetMut<'w, T>>;

    fn collect_reqs(list: &mut QueryReqList) -> Result<(), EcsError> {
        list.push(QueryReq {
            access: ColumnAccess::mutable::<T>(),
            required: true,
        })
    }

    fn extract_mut<'w>(
        borrows: &mut [Option<ColumnBorrow<'w>>],
        cursor: &mut usize,
    ) -> Self::MutState<'w> {
        let borrow = borrows[*cursor].take();
        *cursor += 1;
        match borrow {
            Some(ColumnBorrow::Mutable(col)) => col
                .as_any_mut()
                .downcast_mut::<SparseSet<T>>()
                .map(SparseSetMut::from_sparse_set),
            _ => None,
        }
    }

    fn all_required_present_mut(state: &Self::MutState<'_>) -> bool {
        state.as_ref().is_some_and(|col| !col.is_empty())
    }

    fn smallest_required_mut<'w>(state: &Self::MutState<'w>) -> Option<&'w [Entity]> {
        state.as_ref().map(SparseSetMut::entities)
    }

    #[inline]
    fn fetch_mut<'w, 'a>(
        state: &'a mut Self::MutState<'w>,
        entity: Entity,
    ) -> Option<Self::Item<'a>>
    where
        'w: 'a,
    {
        state.as_mut()?.get_mut(entity)
    }
}

impl<T: Component> QuerySpec for Option<&mut T> {
    type Item<'a> = Option<&'a mut T>;
    type MutState<'w> = Option<SparseSetMut<'w, T>>;

    fn collect_reqs(list: &mut QueryReqList) -> Result<(), EcsError> {
        list.push(QueryReq {
            access: ColumnAccess::mutable::<T>(),
            required: false,
        })
    }

    fn extract_mut<'w>(
        borrows: &mut [Option<ColumnBorrow<'w>>],
        cursor: &mut usize,
    ) -> Self::MutState<'w> {
        let borrow = borrows[*cursor].take();
        *cursor += 1;
        match borrow {
            Some(ColumnBorrow::Mutable(col)) => col
                .as_any_mut()
                .downcast_mut::<SparseSet<T>>()
                .map(SparseSetMut::from_sparse_set),
            _ => None,
        }
    }

    fn all_required_present_mut(_state: &Self::MutState<'_>) -> bool {
        true
    }

    fn smallest_required_mut<'w>(_state: &Self::MutState<'w>) -> Option<&'w [Entity]> {
        None
    }

    #[inline]
    fn fetch_mut<'w, 'a>(
        state: &'a mut Self::MutState<'w>,
        entity: Entity,
    ) -> Option<Self::Item<'a>>
    where
        'w: 'a,
    {
        Some(state.as_mut().and_then(|col| col.get_mut(entity)))
    }
}

macro_rules! impl_query_spec_tuple {
    ($($name:ident : $idx:tt),+) => {
        impl<$($name: QuerySpec),+> QuerySpec for ($($name,)+) {
            type Item<'a> = ($($name::Item<'a>,)+);
            type MutState<'w> = ($($name::MutState<'w>,)+);

            fn collect_reqs(list: &mut QueryReqList) -> Result<(), EcsError> {
                $($name::collect_reqs(list)?;)+
                Ok(())
            }

            fn extract_mut<'w>(
                borrows: &mut [Option<ColumnBorrow<'w>>],
                cursor: &mut usize,
            ) -> Self::MutState<'w> {
                ($($name::extract_mut(borrows, cursor),)+)
            }

            fn all_required_present_mut(state: &Self::MutState<'_>) -> bool {
                $($name::all_required_present_mut(&state.$idx))&&+
            }

            fn smallest_required_mut<'w>(state: &Self::MutState<'w>) -> Option<&'w [Entity]> {
                let mut best: Option<&'w [Entity]> = None;
                $(
                    best = pick_smaller(best, $name::smallest_required_mut(&state.$idx));
                )+
                best
            }

            #[inline]
            fn fetch_mut<'w, 'a>(
                state: &'a mut Self::MutState<'w>,
                entity: Entity,
            ) -> Option<Self::Item<'a>>
            where
                'w: 'a,
            {
                Some(($($name::fetch_mut(&mut state.$idx, entity)?,)+))
            }
        }
    };
}

impl_query_spec_tuple!(Q1: 0);
impl_query_spec_tuple!(Q1: 0, Q2: 1);
impl_query_spec_tuple!(Q1: 0, Q2: 1, Q3: 2);
impl_query_spec_tuple!(Q1: 0, Q2: 1, Q3: 2, Q4: 3);
impl_query_spec_tuple!(Q1: 0, Q2: 1, Q3: 2, Q4: 3, Q5: 4);
impl_query_spec_tuple!(Q1: 0, Q2: 1, Q3: 2, Q4: 3, Q5: 4, Q6: 5);
impl_query_spec_tuple!(Q1: 0, Q2: 1, Q3: 2, Q4: 3, Q5: 4, Q6: 5, Q7: 6);
impl_query_spec_tuple!(Q1: 0, Q2: 1, Q3: 2, Q4: 3, Q5: 4, Q6: 5, Q7: 6, Q8: 7);

/// Deterministic iterator over read-only query results returned by
/// [`crate::World::query`] and [`crate::World::query_filtered`].
pub struct QueryIter<'w, Q: ReadQuerySpec, F: QueryFilter = ()> {
    driving: &'w [Entity],
    cursor: usize,
    state: Q::ReadState<'w>,
    filter: F::State<'w>,
}

impl<'w, Q: ReadQuerySpec, F: QueryFilter> QueryIter<'w, Q, F> {
    pub(crate) fn new(storages: &'w ComponentStorages, world_entities: &'w [Entity]) -> Self {
        let state = Q::prepare_read(storages);
        let filter = F::prepare_read(storages);
        let driving = if !Q::all_required_present(&state) || !F::all_required_present(&filter) {
            &[]
        } else {
            pick_smaller(
                Q::smallest_required(&state),
                F::smallest_required(&filter),
            )
            .unwrap_or(world_entities)
        };
        Self {
            driving,
            cursor: 0,
            state,
            filter,
        }
    }
}

impl<'w, Q: ReadQuerySpec, F: QueryFilter> Iterator for QueryIter<'w, Q, F> {
    type Item = Q::Item<'w>;

    fn next(&mut self) -> Option<Self::Item> {
        while self.cursor < self.driving.len() {
            let entity = self.driving[self.cursor];
            self.cursor += 1;
            if !F::matches(&self.filter, entity) {
                continue;
            }
            if let Some(item) = Q::fetch_read(&self.state, entity) {
                return Some(item);
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(self.driving.len().saturating_sub(self.cursor)))
    }
}

impl<Q: ReadQuerySpec, F: QueryFilter> FusedIterator for QueryIter<'_, Q, F> {}

/// Mutable iterator yielding `(Entity, &mut T)` for a single component column,
/// returned by [`crate::World::query_single_mut`].
pub struct SingleMutIter<'w, T: Component> {
    entities: std::slice::Iter<'w, Entity>,
    data: std::slice::IterMut<'w, T>,
}

impl<'w, T: Component> SingleMutIter<'w, T> {
    pub(crate) fn from_column(column: Option<(&'w [Entity], &'w mut [T])>) -> Self {
        match column {
            Some((entities, data)) => Self {
                entities: entities.iter(),
                data: data.iter_mut(),
            },
            None => Self {
                entities: [].iter(),
                data: [].iter_mut(),
            },
        }
    }
}

impl<'w, T: Component> Iterator for SingleMutIter<'w, T> {
    type Item = (Entity, &'w mut T);

    fn next(&mut self) -> Option<Self::Item> {
        let entity = *self.entities.next()?;
        let component = self.data.next()?;
        Some((entity, component))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.entities.size_hint()
    }
}

impl<T: Component> ExactSizeIterator for SingleMutIter<'_, T> {}
impl<T: Component> FusedIterator for SingleMutIter<'_, T> {}

/// Executes a mutable filtered query over `storages`, returning `Err(EcsError::BorrowConflict)`
/// if any column is requested with conflicting mutability.
pub(crate) fn run_filtered_for_each_mut<Q: QuerySpec, F: QueryFilter, Fun>(
    storages: &mut ComponentStorages,
    world_entities: &[Entity],
    mut fun: Fun,
) -> Result<(), EcsError>
where
    Fun: FnMut(Q::Item<'_>),
{
    let mut q_reqs = QueryReqList::new();
    Q::collect_reqs(&mut q_reqs)?;

    let mut f_terms = FilterTermList::new();
    F::collect_terms(&mut f_terms)?;

    let mut combined: [Option<ColumnAccess>; MAX_BORROW_COLS] = [None; MAX_BORROW_COLS];
    let mut combined_len = 0usize;

    for req in q_reqs.items[..q_reqs.len].iter().flatten() {
        if combined_len >= MAX_BORROW_COLS {
            return Err(EcsError::TooManyColumns {
                requested: combined_len + 1,
                max: MAX_BORROW_COLS,
            });
        }
        combined[combined_len] = Some(req.access);
        combined_len += 1;
    }

    let mut impossible_without = false;
    for term in f_terms.items[..f_terms.len].iter().flatten() {
        if q_reqs.find_required(term.access.type_id) {
            if !term.is_with {
                // `Without<T>` combined with required `&T` / `&mut T` can match 0 entities,
                // but we still validate all remaining borrow conflicts below before exiting.
                impossible_without = true;
            }
            continue;
        }
        if combined_len >= MAX_BORROW_COLS {
            return Err(EcsError::TooManyColumns {
                requested: combined_len + 1,
                max: MAX_BORROW_COLS,
            });
        }
        combined[combined_len] = Some(term.access);
        combined_len += 1;
    }

    let mut flat_reqs: [ColumnAccess; MAX_BORROW_COLS] = [ColumnAccess {
        type_id: TypeId::of::<()>(),
        type_name: "",
        mutable: false,
    }; MAX_BORROW_COLS];
    for i in 0..combined_len {
        if let Some(acc) = combined[i] {
            flat_reqs[i] = acc;
        }
    }

    let mut borrows = storages.borrow_columns(&flat_reqs[..combined_len])?;
    if impossible_without {
        return Ok(());
    }

    let mut cursor = 0usize;
    let mut q_state = Q::extract_mut(&mut borrows, &mut cursor);
    let f_state = F::extract_mut(&mut borrows, &mut cursor, &q_reqs);

    if !Q::all_required_present_mut(&q_state) || !F::all_required_present(&f_state) {
        return Ok(());
    }

    let driving = pick_smaller(
        Q::smallest_required_mut(&q_state),
        F::smallest_required(&f_state),
    )
    .unwrap_or(world_entities);

    for &entity in driving {
        if !F::matches(&f_state, entity) {
            continue;
        }
        if let Some(item) = Q::fetch_mut(&mut q_state, entity) {
            fun(item);
        }
    }

    Ok(())
}
