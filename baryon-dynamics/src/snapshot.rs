use crate::body::BodyRecord;
use crate::joint::Joint;
use baryon_collision::{ContactManifold, DynamicBvh};
use baryon_core::{BodyHandle, BodyPairKey, JointHandle, SimulationSettings};
use glam::Vec3;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use slotmap::{SecondaryMap, SlotMap};
use std::collections::BTreeMap;

mod btree_pair_vec {
    use super::*;

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<BodyPairKey, ContactManifold>,
        ser: S,
    ) -> Result<S::Ok, S::Error> {
        let pairs: Vec<(BodyPairKey, &ContactManifold)> =
            map.iter().map(|(&k, v)| (k, v)).collect();
        pairs.serialize(ser)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        de: D,
    ) -> Result<BTreeMap<BodyPairKey, ContactManifold>, D::Error> {
        let pairs: Vec<(BodyPairKey, ContactManifold)> = Vec::deserialize(de)?;
        Ok(pairs.into_iter().collect())
    }
}

/// Full deterministic simulation snapshot serializable with `serde`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldSnapshot {
    pub bodies: SlotMap<BodyHandle, BodyRecord>,
    pub joints: SlotMap<JointHandle, Joint>,
    pub body_to_joints: SecondaryMap<BodyHandle, Vec<JointHandle>>,
    pub bvh: DynamicBvh<BodyHandle>,
    #[serde(with = "btree_pair_vec")]
    pub manifolds: BTreeMap<BodyPairKey, ContactManifold>,
    pub settings: SimulationSettings,
    pub acceleration_field: Vec3,
    pub accumulator: f32,
    pub max_body_capacity: Option<usize>,
}
