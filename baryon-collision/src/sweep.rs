use baryon_core::BodyHandle;
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Result of a shape sweep query.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SweepHit {
    pub point: Vec3,
    pub normal: Vec3,
    pub distance: f32,
    pub fraction: f32,
    pub body: Option<BodyHandle>,
}
