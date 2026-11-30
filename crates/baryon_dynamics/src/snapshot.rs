// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::body::BodyRecord;
use crate::joint::Joint;
use baryon_collision::{ContactManifold, DynamicBvh};
use baryon_core::{BodyHandle, BodyPairKey, JointHandle, SimulationSettings};
use baryon_math::Vec3;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use slotmap::{SecondaryMap, SlotMap};
use std::collections::BTreeMap;

mod btree_pair_vec {
	use super::*;

	pub fn serialize<S: Serializer>(map: &BTreeMap<BodyPairKey, ContactManifold>, ser: S) -> Result<S::Ok, S::Error> {
		let pairs: Vec<(BodyPairKey, &ContactManifold)> = map.iter().map(|(&k, v)| (k, v)).collect();
		pairs.serialize(ser)
	}

	pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<BTreeMap<BodyPairKey, ContactManifold>, D::Error> {
		let pairs: Vec<(BodyPairKey, ContactManifold)> = Vec::deserialize(de)?;
		Ok(pairs.into_iter().collect())
	}
}

/// Full deterministic simulation snapshot serializable with `serde`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldSnapshot {
	/// Serialized rigid body records keyed by generational [`BodyHandle`].
	pub bodies: SlotMap<BodyHandle, BodyRecord>,
	/// Serialized joints keyed by generational [`JointHandle`].
	pub joints: SlotMap<JointHandle, Joint>,
	/// Adjacency mapping from bodies to attached joints.
	pub body_to_joints: SecondaryMap<BodyHandle, Vec<JointHandle>>,
	/// Broadphase dynamic BVH state.
	pub bvh: DynamicBvh<BodyHandle>,
	/// Persistent contact manifolds.
	#[serde(with = "btree_pair_vec")]
	pub manifolds: BTreeMap<BodyPairKey, ContactManifold>,
	/// Simulation configuration parameters.
	pub settings: SimulationSettings,
	/// World-space uniform acceleration field (gravity).
	pub acceleration_field: Vec3,
	/// Leftover accumulator time (seconds).
	pub accumulator: f32,
	/// Optional maximum active body limit.
	pub max_body_capacity: Option<usize>,
}
