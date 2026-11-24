use crate::aabb::Aabb;
use baryon_core::{try_normalize_vec3, BodyHandle};
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Normalized ray for spatial queries.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
    pub max_distance: f32,
}

impl Ray {
    /// Creates a normalized ray, returning `None` if direction is zero/non-finite or `max_distance <= 0`.
    #[must_use]
    pub fn try_new(origin: Vec3, direction: Vec3, max_distance: f32) -> Option<Self> {
        if !origin.is_finite() || !max_distance.is_finite() || max_distance <= 0.0 {
            return None;
        }
        let dir = try_normalize_vec3(direction)?;
        Some(Self {
            origin,
            direction: dir,
            max_distance,
        })
    }

    #[inline]
    #[must_use]
    pub fn compute_aabb(&self) -> Aabb {
        let end = self.origin + self.direction * self.max_distance;
        Aabb::new(self.origin.min(end), self.origin.max(end))
    }
}

/// Result of a raycast hit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RaycastHit {
    pub position: Vec3,
    pub normal: Vec3,
    pub distance: f32,
    pub body: Option<BodyHandle>,
}
