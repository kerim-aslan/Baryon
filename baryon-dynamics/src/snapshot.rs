use crate::body::BodyRecord;
use crate::joint::Joint;
use baryon_collision::{ContactManifold, DynamicBvh};
use baryon_core::{BodyHandle, BodyPairKey, JointHandle, SimulationSettings};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use slotmap::{SecondaryMap, SlotMap};
use std::collections::BTreeMap;

/// Full deterministic simulation snapshot serializable with `serde`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldSnapshot {
    pub bodies: SlotMap<BodyHandle, BodyRecord>,
    pub joints: SlotMap<JointHandle, Joint>,
    pub body_to_joints: SecondaryMap<BodyHandle, Vec<JointHandle>>,
    pub bvh: DynamicBvh<BodyHandle>,
    pub manifolds: BTreeMap<BodyPairKey, ContactManifold>,
    pub settings: SimulationSettings,
    pub acceleration_field: Vec3,
    pub accumulator: f32,
    pub max_body_capacity: Option<usize>,
}
