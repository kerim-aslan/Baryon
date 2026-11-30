// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use baryon_collision::ContactManifold;
use baryon_core::{BodyHandle, BodyPairKey};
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
		self.current_stamp = 0;
	}

	#[inline]
	#[must_use]
	pub(crate) fn len(&self) -> usize {
		self.manifolds.len()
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
			true
		}
	}

	#[inline]
	pub(crate) fn remove_by_index(&mut self, idx: usize) -> (ManifoldMeta, ContactManifold) {
		let removed_meta = self.meta.swap_remove(idx);
		let removed_manifold = self.manifolds.swap_remove(idx);
		self.index.remove(&removed_meta.key);
		if idx < self.meta.len() {
			let moved_key = self.meta[idx].key;
			self.index.insert(moved_key, idx);
		}
		(removed_meta, removed_manifold)
	}

	#[inline]
	pub(crate) fn remove_by_key(&mut self, key: &BodyPairKey) -> Option<(ManifoldMeta, ContactManifold)> {
		let idx = self.index.get(key).copied()?;
		Some(self.remove_by_index(idx))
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
	}

	#[must_use]
	pub(crate) fn total_contact_count(&self) -> usize {
		self.manifolds.iter().map(|m| m.contact_count).sum()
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
