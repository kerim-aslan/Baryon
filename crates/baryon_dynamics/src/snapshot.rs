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
	/// Broadphase static BVH state.
	#[serde(default)]
	pub static_bvh: DynamicBvh<BodyHandle>,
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

#[cfg(test)]
mod tests {
	use crate::{BodyDesc, JointDesc, PhysicsWorld, WorldSnapshot};
	use baryon_collision::Shape;
	use baryon_core::BodyType;
	use baryon_math::{Pose, Vec3};

	fn scene() -> PhysicsWorld {
		let mut w = PhysicsWorld::new();
		w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box { half_extents: Vec3::new(10.0, 0.5, 10.0) },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		let mut prev = None;
		for i in 0..6 {
			let h = w
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(i as f32 * 0.3, 0.5 + i as f32 * 1.01, 0.0)),
					shape: Shape::Box { half_extents: Vec3::splat(0.5) },
					mass: 1.0,
					..Default::default()
				})
				.unwrap();
			if let Some(p) = prev
				&& i == 5
			{
				w.create_joint(JointDesc::distance(p, h, 1.0)).unwrap();
			}
			prev = Some(h);
		}
		w
	}

	fn bits(w: &PhysicsWorld) -> Vec<(String, [u32; 7])> {
		let mut v: Vec<_> = w
			.iter_bodies()
			.map(|b| {
				let (p, q) = (b.pose.position, b.pose.orientation);
				(
					format!("{:?}", b.handle),
					[p.x.to_bits(), p.y.to_bits(), p.z.to_bits(), q.x.to_bits(), q.y.to_bits(), q.z.to_bits(), q.w.to_bits()],
				)
			})
			.collect();
		v.sort();
		v
	}

	#[test]
	fn json_roundtrip_preserves_manifolds_and_continues_bit_identically() {
		let mut original = scene();
		for _ in 0..30 {
			original.step(1.0 / 60.0);
		}
		let snap = original.save_snapshot();
		assert!(!snap.manifolds.is_empty(), "mid-simulation snapshot must carry warm-start manifolds");

		let json = serde_json::to_string(&snap).unwrap();
		let decoded: WorldSnapshot = serde_json::from_str(&json).unwrap();
		assert_eq!(decoded.manifolds.len(), snap.manifolds.len());
		for ((ka, ma), (kb, mb)) in snap.manifolds.iter().zip(decoded.manifolds.iter()) {
			assert_eq!(ka, kb, "manifold keys must keep their order");
			assert_eq!(ma.contact_count, mb.contact_count);
			for (a, b) in ma.contacts[..ma.contact_count].iter().zip(&mb.contacts[..mb.contact_count]) {
				assert_eq!(a.normal_impulse.to_bits(), b.normal_impulse.to_bits(), "warm-start impulse lost");
			}
		}

		let mut restored = PhysicsWorld::new();
		restored.load_snapshot(&decoded);
		assert_eq!(bits(&original), bits(&restored));
		for _ in 0..60 {
			original.step(1.0 / 60.0);
			restored.step(1.0 / 60.0);
		}
		assert_eq!(bits(&original), bits(&restored), "restored world diverged from the original");
	}
}
