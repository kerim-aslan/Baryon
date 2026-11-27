//! Double-buffered typed event channels and monotonic event cursors.

use std::any::{type_name, Any, TypeId};
use std::collections::BTreeMap;
use std::fmt;
use std::iter::FusedIterator;
use std::marker::PhantomData;

/// Marker trait for event payloads sent through [`Events`] and [`crate::World`].
///
/// Automatically implemented for all `Send + Sync + 'static` types.
pub trait Event: Send + Sync + 'static {}

impl<T: Send + Sync + 'static> Event for T {}

/// Double-buffered storage for events of type `E`.
///
/// Events sent in the current frame remain readable during the current frame
/// and across one [`Events::update`] cycle before being dropped.
pub struct Events<E: Event> {
    previous: Vec<E>,
    current: Vec<E>,
    previous_start: usize,
}

impl<E: Event> Default for Events<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E: Event + Clone> Clone for Events<E> {
    fn clone(&self) -> Self {
        Self {
            previous: self.previous.clone(),
            current: self.current.clone(),
            previous_start: self.previous_start,
        }
    }
}

impl<E: Event> Events<E> {
    /// Creates an empty [`Events`] channel.
    pub fn new() -> Self {
        Self {
            previous: Vec::new(),
            current: Vec::new(),
            previous_start: 0,
        }
    }

    /// Appends a single event to the current frame buffer.
    pub fn send(&mut self, event: E) {
        self.current.push(event);
    }

    /// Appends all events from an iterator to the current frame buffer.
    pub fn send_batch(&mut self, events: impl IntoIterator<Item = E>) {
        self.current.extend(events);
    }

    /// Appends `E::default()` to the current frame buffer.
    pub fn send_default(&mut self)
    where
        E: Default,
    {
        self.current.push(E::default());
    }

    /// Iterates over all buffered events from oldest (`previous`) to newest (`current`).
    pub fn iter(&self) -> impl Iterator<Item = &E> {
        self.previous.iter().chain(self.current.iter())
    }

    /// Returns the total number of buffered events across `previous` and `current`.
    #[inline]
    pub fn len(&self) -> usize {
        self.previous.len() + self.current.len()
    }

    /// Returns `true` if both buffers are empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.previous.is_empty() && self.current.is_empty()
    }

    /// Advances the double buffer by one frame.
    ///
    /// Events from `previous` are dropped, and `current` becomes the new `previous`.
    pub fn update(&mut self) {
        self.previous_start += self.previous.len();
        self.previous.clear();
        std::mem::swap(&mut self.previous, &mut self.current);
    }

    /// Clears both buffers while advancing the monotonic global event ID offset
    /// so existing [`EventCursor`] instances never miss subsequent events.
    pub fn clear(&mut self) {
        self.previous_start += self.previous.len() + self.current.len();
        self.previous.clear();
        self.current.clear();
    }

    /// Returns the global monotonic index of the oldest retained event.
    #[inline]
    pub fn oldest_event_id(&self) -> usize {
        self.previous_start
    }

    /// Returns the total number of events sent to this channel so far.
    #[inline]
    pub fn total_count(&self) -> usize {
        self.previous_start + self.previous.len() + self.current.len()
    }
}

impl<E: Event + fmt::Debug> fmt::Debug for Events<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Events")
            .field("previous", &self.previous)
            .field("current", &self.current)
            .field("previous_start", &self.previous_start)
            .finish()
    }
}

/// Independent reader position into an [`Events<E>`] stream.
pub struct EventCursor<E: Event> {
    next_index: usize,
    _marker: PhantomData<fn() -> E>,
}

impl<E: Event> Default for EventCursor<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E: Event> Clone for EventCursor<E> {
    fn clone(&self) -> Self {
        Self {
            next_index: self.next_index,
            _marker: PhantomData,
        }
    }
}

impl<E: Event> fmt::Debug for EventCursor<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventCursor")
            .field("next_index", &self.next_index)
            .finish()
    }
}

impl<E: Event> EventCursor<E> {
    /// Creates a new [`EventCursor`] starting at event index `0`.
    pub fn new() -> Self {
        Self {
            next_index: 0,
            _marker: PhantomData,
        }
    }

    /// Returns an iterator yielding unread events in order, advancing this
    /// cursor incrementally as items are consumed.
    pub fn read<'a, 'c>(&'c mut self, events: &'a Events<E>) -> EventReadIter<'a, 'c, E> {
        let start = self.next_index.max(events.previous_start);
        self.next_index = start;
        EventReadIter {
            cursor: self,
            previous: &events.previous,
            current: &events.current,
            prev_start: events.previous_start,
            current_start: events.previous_start + events.previous.len(),
            pos: start,
        }
    }

    /// Returns the number of unread events currently available to this cursor.
    #[inline]
    pub fn len(&self, events: &Events<E>) -> usize {
        let start = self.next_index.max(events.previous_start);
        events.total_count().saturating_sub(start)
    }

    /// Returns `true` if there are no unread events available to this cursor.
    #[inline]
    pub fn is_empty(&self, events: &Events<E>) -> bool {
        self.len(events) == 0
    }

    /// Returns the number of events dropped before this cursor could read them.
    #[inline]
    pub fn missed_events(&self, events: &Events<E>) -> usize {
        events.previous_start.saturating_sub(self.next_index)
    }

    /// Marks all currently buffered events as read for this cursor.
    #[inline]
    pub fn clear(&mut self, events: &Events<E>) {
        self.next_index = events.total_count();
    }
}

/// Iterator over unread events yielded by [`EventCursor::read`].
pub struct EventReadIter<'a, 'c, E: Event> {
    cursor: &'c mut EventCursor<E>,
    previous: &'a [E],
    current: &'a [E],
    prev_start: usize,
    current_start: usize,
    pos: usize,
}

impl<'a, E: Event> Iterator for EventReadIter<'a, '_, E> {
    type Item = &'a E;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos < self.current_start {
            let local_idx = self.pos - self.prev_start;
            let item = &self.previous[local_idx];
            self.pos += 1;
            self.cursor.next_index = self.pos;
            Some(item)
        } else {
            let local_idx = self.pos - self.current_start;
            let item = self.current.get(local_idx)?;
            self.pos += 1;
            self.cursor.next_index = self.pos;
            Some(item)
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let total_end = self.current_start + self.current.len();
        let remaining = total_end.saturating_sub(self.pos);
        (remaining, Some(remaining))
    }
}

impl<E: Event> ExactSizeIterator for EventReadIter<'_, '_, E> {}
impl<E: Event> FusedIterator for EventReadIter<'_, '_, E> {}

/// Convenience wrapper pairing `&Events<E>` with `&mut EventCursor<E>`.
pub struct EventReader<'a, E: Event> {
    events: &'a Events<E>,
    cursor: &'a mut EventCursor<E>,
}

impl<'a, E: Event> EventReader<'a, E> {
    /// Creates an [`EventReader`] from an event buffer and cursor.
    pub fn new(events: &'a Events<E>, cursor: &'a mut EventCursor<E>) -> Self {
        Self { events, cursor }
    }

    /// Reads unread events, advancing the underlying cursor per yielded item.
    pub fn read(&mut self) -> EventReadIter<'a, '_, E> {
        self.cursor.read(self.events)
    }

    /// Returns the number of unread events currently available.
    #[inline]
    pub fn len(&self) -> usize {
        self.cursor.len(self.events)
    }

    /// Returns `true` if there are no unread events.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cursor.is_empty(self.events)
    }

    /// Returns the number of events missed due to buffer rotation or `clear()`.
    #[inline]
    pub fn missed_events(&self) -> usize {
        self.cursor.missed_events(self.events)
    }

    /// Marks all currently buffered events as read.
    #[inline]
    pub fn clear(&mut self) {
        self.cursor.clear(self.events);
    }
}

/// Convenience wrapper for sending events into `&mut Events<E>`.
pub struct EventWriter<'a, E: Event> {
    events: &'a mut Events<E>,
}

impl<'a, E: Event> EventWriter<'a, E> {
    /// Creates an [`EventWriter`] wrapping an [`Events<E>`] buffer.
    pub fn new(events: &'a mut Events<E>) -> Self {
        Self { events }
    }

    /// Sends a single event.
    #[inline]
    pub fn send(&mut self, event: E) {
        self.events.send(event);
    }

    /// Sends a batch of events.
    #[inline]
    pub fn send_batch(&mut self, events: impl IntoIterator<Item = E>) {
        self.events.send_batch(events);
    }

    /// Sends `E::default()`.
    #[inline]
    pub fn send_default(&mut self)
    where
        E: Default,
    {
        self.events.send_default();
    }
}

trait ErasedEvents: Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn update(&mut self);
    fn clear(&mut self);
    fn type_name(&self) -> &'static str;
}

impl<E: Event> ErasedEvents for Events<E> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn update(&mut self) {
        Events::update(self);
    }

    fn clear(&mut self) {
        Events::clear(self);
    }

    fn type_name(&self) -> &'static str {
        type_name::<E>()
    }
}

/// Deterministic registry of typed double-buffered event channels.
#[derive(Default)]
pub(crate) struct EventRegistry {
    channels: BTreeMap<TypeId, Box<dyn ErasedEvents>>,
}

impl EventRegistry {
    pub(crate) fn register<E: Event>(&mut self) {
        self.channels
            .entry(TypeId::of::<E>())
            .or_insert_with(|| Box::new(Events::<E>::new()));
    }

    pub(crate) fn send<E: Event>(&mut self, event: E) {
        let entry = self
            .channels
            .entry(TypeId::of::<E>())
            .or_insert_with(|| Box::new(Events::<E>::new()));
        if let Some(typed) = entry.as_any_mut().downcast_mut::<Events<E>>() {
            typed.send(event);
        }
    }

    pub(crate) fn get<E: Event>(&self) -> Option<&Events<E>> {
        self.channels
            .get(&TypeId::of::<E>())
            .and_then(|entry| entry.as_any().downcast_ref::<Events<E>>())
    }

    pub(crate) fn get_mut<E: Event>(&mut self) -> Option<&mut Events<E>> {
        self.channels
            .get_mut(&TypeId::of::<E>())
            .and_then(|entry| entry.as_any_mut().downcast_mut::<Events<E>>())
    }

    pub(crate) fn update<E: Event>(&mut self) -> bool {
        if let Some(channel) = self.get_mut::<E>() {
            channel.update();
            true
        } else {
            false
        }
    }

    pub(crate) fn update_all(&mut self) {
        for channel in self.channels.values_mut() {
            channel.update();
        }
    }

    pub(crate) fn clear_all(&mut self) {
        for channel in self.channels.values_mut() {
            channel.clear();
        }
    }
}

impl fmt::Debug for EventRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let types: Vec<&'static str> = self.channels.values().map(|c| c.type_name()).collect();
        f.debug_struct("EventRegistry")
            .field("types", &types)
            .finish()
    }
}
