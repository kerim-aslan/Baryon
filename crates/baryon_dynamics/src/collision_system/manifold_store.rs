// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use baryon_collision::ContactManifold;
use baryon_core::{BodyHandle, BodyPairKey};
use slotmap::SecondaryMap;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

#[cfg(feature = "serde")]
use std::collections::BTreeMap;

/// Fast deterministic 64-bit FxHash-style hasher for [`BodyPairKey`].
#[derive(Default)]
struct PairHasher {
	hash: u64,
}

impl Hasher for PairHasher {
	#[inline]
	fn finish(&self) -> u64 {
		self.hash
	}

	#[inline]
	fn write(&mut self, bytes: &[u8]) {
		const K: u64 = 0x517c_c1b7_2722_0a95;
		let mut h = self.hash;
		for chunk in bytes.chunks(8) {
			let mut buf = [0u8; 8];
			buf[..chunk.len()].copy_from_slice(chunk);
			let v = u64::from_ne_bytes(buf);
			h = (h.rotate_left(5) ^ v).wrapping_mul(K);
		}
		self.hash = h;
	}

	#[inline]
	fn write_u64(&mut self, i: u64) {
		const K: u64 = 0x517c_c1b7_2722_0a95;
		self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(K);
	}

	#[inline]
	fn write_u32(&mut self, i: u32) {
		self.write_u64(u64::from(i));
	}
}

#[derive(Debug, Clone, Copy, Default)]
struct PairHashBuilder;

impl BuildHasher for PairHashBuilder {
	type Hasher = PairHasher;

	#[inline]
	fn build_hasher(&self) -> Self::Hasher {
		PairHasher { hash: 0 }
	}
}

/// Compact per-manifold metadata stored in a parallel SoA array so lifecycle sweeps
/// never touch cold [`ContactManifold`] payloads for sleeping/static pairs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ManifoldMeta {
	pub(crate) key: BodyPairKey,
	pub(crate) body_a: BodyHandle,
	pub(crate) body_b: BodyHandle,
	pub(crate) stamp: u64,
	pub(crate) is_trigger_pair: bool,
}

/// Zero-copy, in-place persistent contact manifold store backed by flat SoA vectors
/// and an O(1) lookup index.
#[derive(Debug, Clone, Default)]
pub(crate) struct ManifoldStore {
	pub(crate) meta: Vec<ManifoldMeta>,
	pub(crate) manifolds: Vec<ContactManifold>,
	index: HashMap<BodyPairKey, usize, PairHashBuilder>,
	current_stamp: u64,
	active_len: usize,
	sleeping_adj: SecondaryMap<BodyHandle, Vec<BodyPairKey>>,
}

impl ManifoldStore {
	#[must_use]
	pub(crate) fn new() -> Self {
		Self::default()
	}

	pub(crate) fn clear(&mut self) {
		self.meta.clear();
		self.manifolds.clear();
		self.index.clear();
		self.sleeping_adj.clear();
		self.current_stamp = 0;
		self.active_len = 0;
	}

	#[inline]
	#[must_use]
	pub(crate) fn len(&self) -> usize {
		self.manifolds.len()
	}

	#[inline]
	#[must_use]
	pub(crate) const fn active_len(&self) -> usize {
		self.active_len
	}

	#[inline]
	#[must_use]
	pub(crate) fn has_sleeping(&self) -> bool {
		self.active_len < self.meta.len()
	}

	#[inline]
	#[must_use]
	pub(crate) fn active_meta(&self) -> &[ManifoldMeta] {
		&self.meta[..self.active_len]
	}

	#[inline]
	#[must_use]
	pub(crate) fn active_manifolds(&self) -> &[ContactManifold] {
		&self.manifolds[..self.active_len]
	}

	#[inline]
	fn swap_entries(&mut self, a: usize, b: usize) {
		if a == b {
			return;
		}
		self.meta.swap(a, b);
		self.manifolds.swap(a, b);
		self.index.insert(self.meta[a].key, a);
		self.index.insert(self.meta[b].key, b);
	}

	#[inline]
	fn promote_index_to_active(&mut self, idx: usize) -> usize {
		debug_assert!(idx >= self.active_len);
		let dst = self.active_len;
		if idx != dst {
			self.swap_entries(idx, dst);
		}
		self.active_len += 1;
		dst
	}

	#[inline]
	#[must_use]
	pub(crate) fn as_slice(&self) -> &[ContactManifold] {
		&self.manifolds
	}

	#[inline]
	#[must_use]
	pub(crate) fn get(&self, key: &BodyPairKey) -> Option<&ContactManifold> {
		let &idx = self.index.get(key)?;
		self.manifolds.get(idx)
	}

	#[inline]
	#[must_use]
	pub(crate) fn manifold_at_mut(&mut self, idx: usize) -> &mut ContactManifold {
		&mut self.manifolds[idx]
	}

	#[inline]
	pub(crate) fn next_stamp(&mut self) -> u64 {
		self.current_stamp = self.current_stamp.wrapping_add(1);
		if self.current_stamp == 0 {
			self.current_stamp = 1;
			for m in &mut self.meta {
				m.stamp = 0;
			}
		}
		self.current_stamp
	}

	#[inline]
	pub(crate) fn upsert_stamped(&mut self, key: BodyPairKey, manifold: ContactManifold, stamp: u64) -> bool {
		if let Some(&idx) = self.index.get(&key) {
			self.meta[idx].body_a = manifold.body_a;
			self.meta[idx].body_b = manifold.body_b;
			self.meta[idx].is_trigger_pair = manifold.is_trigger_pair;
			self.meta[idx].stamp = stamp;
			self.manifolds[idx] = manifold;
			if idx >= self.active_len {
				self.promote_index_to_active(idx);
			}
			false
		} else {
			let idx = self.manifolds.len();
			self.meta.push(ManifoldMeta {
				key,
				body_a: manifold.body_a,
				body_b: manifold.body_b,
				stamp,
				is_trigger_pair: manifold.is_trigger_pair,
			});
			self.manifolds.push(manifold);
			self.index.insert(key, idx);
			self.promote_index_to_active(idx);
			true
		}
	}

	#[inline]
	pub(crate) fn remove_by_index(&mut self, idx: usize) -> (ManifoldMeta, ContactManifold) {
		let remove_pos = if idx < self.active_len {
			self.active_len -= 1;
			let dst = self.active_len;
			if idx != dst {
				self.swap_entries(idx, dst);
			}
			dst
		} else {
			idx
		};
		let removed_meta = self.meta.swap_remove(remove_pos);
		let removed_manifold = self.manifolds.swap_remove(remove_pos);
		self.index.remove(&removed_meta.key);
		if remove_pos < self.meta.len() {
			let moved_key = self.meta[remove_pos].key;
			self.index.insert(moved_key, remove_pos);
		}
		(removed_meta, removed_manifold)
	}

	#[inline]
	pub(crate) fn remove_by_key(&mut self, key: &BodyPairKey) -> Option<(ManifoldMeta, ContactManifold)> {
		let idx = self.index.get(key).copied()?;
		Some(self.remove_by_index(idx))
	}

	#[inline]
	pub(crate) fn demote_to_sleeping(&mut self, idx: usize, track_a: bool, track_b: bool) {
		debug_assert!(idx < self.active_len);
		self.active_len -= 1;
		let dst = self.active_len;
		if idx != dst {
			self.swap_entries(idx, dst);
		}
		let meta = self.meta[dst];
		if track_a && let Some(entry) = self.sleeping_adj.entry(meta.body_a) {
			let list = entry.or_default();
			if !list.contains(&meta.key) {
				list.push(meta.key);
			}
		}
		if track_b && let Some(entry) = self.sleeping_adj.entry(meta.body_b) {
			let list = entry.or_default();
			if !list.contains(&meta.key) {
				list.push(meta.key);
			}
		}
	}

	#[inline]
	pub(crate) fn promote_sleeping_for_body(&mut self, handle: BodyHandle) {
		let Self {
			meta,
			manifolds,
			index,
			active_len,
			sleeping_adj,
			..
		} = self;
		let Some(list) = sleeping_adj.get_mut(handle) else {
			return;
		};
		for key in list.drain(..) {
			let Some(&idx) = index.get(&key) else {
				continue;
			};
			if idx >= *active_len {
				let dst = *active_len;
				if idx != dst {
					meta.swap(idx, dst);
					manifolds.swap(idx, dst);
					index.insert(meta[idx].key, idx);
					index.insert(meta[dst].key, dst);
				}
				*active_len += 1;
			}
		}
	}

	pub(crate) fn retain_body_not(&mut self, handle: BodyHandle) {
		let mut i = 0;
		while i < self.meta.len() {
			if self.meta[i].body_a == handle || self.meta[i].body_b == handle {
				self.remove_by_index(i);
			} else {
				i += 1;
			}
		}
		self.sleeping_adj.remove(handle);
	}

	#[must_use]
	pub(crate) fn total_contact_count(&self) -> usize {
		self.manifolds.iter().map(|m| m.contact_count as usize).sum()
	}

	#[cfg(feature = "serde")]
	#[must_use]
	pub(crate) fn to_btree_map(&self) -> BTreeMap<BodyPairKey, ContactManifold> {
		let mut out = BTreeMap::new();
		for (meta, m) in self.meta.iter().zip(self.manifolds.iter()) {
			out.insert(meta.key, m.clone());
		}
		out
	}

	#[cfg(feature = "serde")]
	#[must_use]
	pub(crate) fn from_btree_map(map: &BTreeMap<BodyPairKey, ContactManifold>) -> Self {
		let mut store = Self {
			meta: Vec::with_capacity(map.len()),
			manifolds: Vec::with_capacity(map.len()),
			index: HashMap::with_capacity_and_hasher(map.len(), PairHashBuilder),
			current_stamp: 0,
			active_len: map.len(),
			sleeping_adj: SecondaryMap::new(),
		};
		for (&key, m) in map {
			let idx = store.manifolds.len();
			store.meta.push(ManifoldMeta {
				key,
				body_a: m.body_a,
				body_b: m.body_b,
				stamp: 0,
				is_trigger_pair: m.is_trigger_pair,
			});
			store.manifolds.push(m.clone());
			store.index.insert(key, idx);
		}
		store
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use slotmap::SlotMap;

	fn make_manifold(a: BodyHandle, b: BodyHandle) -> ContactManifold {
		let mut m = ContactManifold::new(a, b);
		m.penetration = 0.01;
		m
	}

	fn assert_invariants(store: &ManifoldStore) {
		assert_eq!(store.meta.len(), store.manifolds.len());
		assert!(store.active_len() <= store.meta.len());
		assert_eq!(store.index.len(), store.meta.len());
		for (i, meta) in store.meta.iter().enumerate() {
			assert_eq!(store.index.get(&meta.key).copied(), Some(i));
			assert_eq!(store.manifolds[i].body_a, meta.body_a);
			assert_eq!(store.manifolds[i].body_b, meta.body_b);
		}
	}

	#[test]
	fn active_sleeping_partition_demote_promote_and_remove() {
		let mut bodies: SlotMap<BodyHandle, ()> = SlotMap::with_key();
		let h0 = bodies.insert(());
		let h1 = bodies.insert(());
		let h2 = bodies.insert(());
		let h3 = bodies.insert(());
		let k01 = BodyPairKey::new(h0, h1);
		let k02 = BodyPairKey::new(h0, h2);
		let k12 = BodyPairKey::new(h1, h2);
		let k23 = BodyPairKey::new(h2, h3);

		let mut store = ManifoldStore::new();
		let s1 = store.next_stamp();
		assert!(store.upsert_stamped(k01, make_manifold(h0, h1), s1));
		assert!(store.upsert_stamped(k02, make_manifold(h0, h2), s1));
		assert!(store.upsert_stamped(k12, make_manifold(h1, h2), s1));
		assert_eq!(store.active_len(), 3);
		assert!(!store.has_sleeping());
		assert_invariants(&store);

		// Demote k01 (index 0) and k02 to sleeping.
		store.demote_to_sleeping(0, true, true);
		assert_eq!(store.active_len(), 2);
		assert!(store.has_sleeping());
		assert_invariants(&store);

		let idx_02 = store.index[&k02];
		store.demote_to_sleeping(idx_02, true, true);
		assert_eq!(store.active_len(), 1);
		assert_eq!(store.active_meta()[0].key, k12);
		assert_invariants(&store);

		// Insert a brand-new active manifold while sleeping partition exists.
		let s2 = store.next_stamp();
		assert!(store.upsert_stamped(k23, make_manifold(h2, h3), s2));
		assert_eq!(store.active_len(), 2);
		assert_eq!(store.len(), 4);
		assert_invariants(&store);

		// Promote sleeping manifolds via h0: restores both k01 and k02 to active.
		store.promote_sleeping_for_body(h0);
		assert_eq!(store.active_len(), 4);
		assert!(!store.has_sleeping());
		assert_invariants(&store);

		// Demote k12 and k23, then remove active k01 and sleeping k12, and retain_body_not(h3).
		let idx_12 = store.index[&k12];
		store.demote_to_sleeping(idx_12, true, true);
		let idx_23 = store.index[&k23];
		store.demote_to_sleeping(idx_23, true, true);
		assert_eq!(store.active_len(), 2);
		assert_invariants(&store);

		assert!(store.remove_by_key(&k01).is_some());
		assert_eq!(store.active_len(), 1);
		assert_eq!(store.len(), 3);
		assert_invariants(&store);

		assert!(store.remove_by_key(&k12).is_some());
		assert_eq!(store.active_len(), 1);
		assert_eq!(store.len(), 2);
		assert_invariants(&store);

		store.retain_body_not(h3);
		assert_eq!(store.active_len(), 1);
		assert_eq!(store.len(), 1);
		assert!(!store.has_sleeping());
		assert_invariants(&store);
	}
}
