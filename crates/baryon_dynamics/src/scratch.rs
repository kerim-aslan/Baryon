// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::collision_system::{CcdUpdate, PairContactSlot};
use baryon_core::{BodyHandle, BodyPairKey};
use bumpalo::Bump;

/// Per-step reusable scratch arena and temporary buffers owned by [`crate::PhysicsWorld`].
///
/// Reset at the start of every simulation step so hot paths avoid steady-state heap allocations.
#[derive(Debug, Default)]
pub(crate) struct ScratchArena {
	bump: Bump,
	pub(crate) ccd_candidates: Vec<(BodyHandle, usize)>,
	pub(crate) ccd_updates: Vec<CcdUpdate>,
	pub(crate) narrowphase_slots: Vec<PairContactSlot>,
	pub(crate) narrowphase_exits: Vec<(BodyPairKey, BodyHandle, BodyHandle, bool)>,
}

impl ScratchArena {
	#[must_use]
	pub(crate) fn new() -> Self {
		Self::default()
	}

	#[allow(dead_code)]
	#[must_use]
	pub(crate) fn bump(&self) -> &Bump {
		&self.bump
	}

	pub(crate) fn reset(&mut self) {
		self.bump.reset();
		self.ccd_candidates.clear();
		self.ccd_updates.clear();
		self.narrowphase_slots.clear();
		self.narrowphase_exits.clear();
	}
}
