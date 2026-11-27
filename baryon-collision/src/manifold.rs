use baryon_core::{try_normalize_vec3, BodyHandle};
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Single contact point within a `ContactManifold`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContactPoint {
    pub world_position: Vec3,
    pub local_point_a: Vec3,
    pub local_point_b: Vec3,
    pub penetration: f32,
    pub normal_impulse: f32,
    pub tangent_impulse1: f32,
    pub tangent_impulse2: f32,
    pub split_impulse: f32,
    pub velocity_bias: f32,
    /// Persistent geometric feature identifier (face/edge/vertex pair) for warm-starting.
    pub feature_id: u64,
}

impl Default for ContactPoint {
    fn default() -> Self {
        Self {
            world_position: Vec3::ZERO,
            local_point_a: Vec3::ZERO,
            local_point_b: Vec3::ZERO,
            penetration: 0.0,
            normal_impulse: 0.0,
            tangent_impulse1: 0.0,
            tangent_impulse2: 0.0,
            split_impulse: 0.0,
            velocity_bias: 0.0,
            feature_id: 0,
        }
    }
}

/// Persistent contact manifold between two bodies (up to 4 reduced contact points).
///
/// Convention: `normal` points from `body_b` toward `body_a` (`B -> A`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactManifold {
    pub body_a: BodyHandle,
    pub body_b: BodyHandle,
    pub normal: Vec3,
    pub tangent1: Vec3,
    pub tangent2: Vec3,
    pub penetration: f32,
    pub is_trigger_pair: bool,
    pub contacts: [ContactPoint; 4],
    pub contact_count: usize,
    #[serde(default)]
    pub friction_override: Option<f32>,
    #[serde(default)]
    pub restitution_override: Option<f32>,
    #[serde(default)]
    pub rolling_friction_override: Option<f32>,
    #[serde(default)]
    pub tangent_velocity: Vec3,
}

impl ContactManifold {
    #[must_use]
    pub fn new(body_a: BodyHandle, body_b: BodyHandle) -> Self {
        Self {
            body_a,
            body_b,
            normal: Vec3::ZERO,
            tangent1: Vec3::ZERO,
            tangent2: Vec3::ZERO,
            penetration: 0.0,
            is_trigger_pair: false,
            contacts: [ContactPoint::default(); 4],
            contact_count: 0,
            friction_override: None,
            restitution_override: None,
            rolling_friction_override: None,
            tangent_velocity: Vec3::ZERO,
        }
    }

    pub fn compute_tangents(&mut self) {
        if self.normal.length_squared() < 1e-10 {
            return;
        }
        let raw_t1 = if self.normal.x.abs() >= 0.57735 {
            Vec3::new(self.normal.y, -self.normal.x, 0.0)
        } else {
            Vec3::new(0.0, self.normal.z, -self.normal.y)
        };
        if let Some(t1) = try_normalize_vec3(raw_t1) {
            self.tangent1 = t1;
            self.tangent2 = self.normal.cross(t1);
        }
    }

    #[inline]
    #[must_use]
    pub fn quad_area4_sq(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3) -> f32 {
        let a0 = (p0 - p1).cross(p2 - p3).length_squared();
        let a1 = (p0 - p2).cross(p1 - p3).length_squared();
        let a2 = (p0 - p3).cross(p1 - p2).length_squared();
        a0.max(a1).max(a2)
    }

    pub fn add_contact(&mut self, cp: ContactPoint) {
        for existing in &mut self.contacts[..self.contact_count] {
            if (existing.local_point_a - cp.local_point_a).length_squared() < 1e-6 {
                if cp.penetration > existing.penetration {
                    let n_imp = existing.normal_impulse;
                    let t1_imp = existing.tangent_impulse1;
                    let t2_imp = existing.tangent_impulse2;
                    *existing = cp;
                    existing.normal_impulse = n_imp;
                    existing.tangent_impulse1 = t1_imp;
                    existing.tangent_impulse2 = t2_imp;
                }
                return;
            }
        }

        if self.contact_count < 4 {
            self.contacts[self.contact_count] = cp;
            self.contact_count += 1;
            return;
        }

        // 5 -> 4 area-maximization manifold reduction preserving the deepest point.
        let cand = [
            self.contacts[0],
            self.contacts[1],
            self.contacts[2],
            self.contacts[3],
            cp,
        ];
        let mut deepest = 0usize;
        for (i, item) in cand.iter().enumerate().skip(1) {
            if item.penetration > cand[deepest].penetration {
                deepest = i;
            }
        }

        let mut best_area_sq = -1.0_f32;
        let mut best_drop = 4usize;
        for drop in 0..5 {
            if drop == deepest {
                continue;
            }
            let mut pts = [Vec3::ZERO; 4];
            let mut k = 0usize;
            for (i, item) in cand.iter().enumerate() {
                if i != drop {
                    pts[k] = item.world_position;
                    k += 1;
                }
            }
            let area_sq = Self::quad_area4_sq(pts[0], pts[1], pts[2], pts[3]);
            if area_sq > best_area_sq {
                best_area_sq = area_sq;
                best_drop = drop;
            }
        }

        if best_drop < 4 {
            self.contacts[best_drop] = cp;
        }
    }

    pub fn reduce_contacts(&mut self, candidates: &[ContactPoint]) {
        self.contact_count = 0;
        if candidates.is_empty() {
            return;
        }
        if candidates.len() <= 4 {
            for &cp in candidates {
                self.add_contact(cp);
            }
            return;
        }

        let mut i0 = 0usize;
        for (i, cp) in candidates.iter().enumerate().skip(1) {
            if cp.penetration > candidates[i0].penetration {
                i0 = i;
            }
        }
        self.add_contact(candidates[i0]);

        let mut i1 = i0;
        let mut max_dist_sq = -1.0_f32;
        for (i, cp) in candidates.iter().enumerate() {
            if i == i0 {
                continue;
            }
            let d_sq = (cp.world_position - candidates[i0].world_position).length_squared();
            if d_sq > max_dist_sq {
                max_dist_sq = d_sq;
                i1 = i;
            }
        }
        if i1 != i0 {
            self.add_contact(candidates[i1]);
        }

        let mut i2 = i0;
        let mut max_tri_sq = -1.0_f32;
        let edge01 = candidates[i1].world_position - candidates[i0].world_position;
        for (i, cp) in candidates.iter().enumerate() {
            if i == i0 || i == i1 {
                continue;
            }
            let tri_sq = edge01
                .cross(cp.world_position - candidates[i0].world_position)
                .length_squared();
            if tri_sq > max_tri_sq {
                max_tri_sq = tri_sq;
                i2 = i;
            }
        }
        if i2 != i0 && i2 != i1 {
            self.add_contact(candidates[i2]);
        }

        let mut i3 = i0;
        let mut max_quad_sq = -1.0_f32;
        for (i, cp) in candidates.iter().enumerate() {
            if i == i0 || i == i1 || i == i2 {
                continue;
            }
            let q_sq = Self::quad_area4_sq(
                candidates[i0].world_position,
                candidates[i1].world_position,
                candidates[i2].world_position,
                cp.world_position,
            );
            if q_sq > max_quad_sq {
                max_quad_sq = q_sq;
                i3 = i;
            }
        }
        if i3 != i0 && i3 != i1 && i3 != i2 {
            self.add_contact(candidates[i3]);
        }
    }

    pub fn inherit_impulses(&mut self, old: &Self, match_radius_sq: f32) {
        if self.normal.dot(old.normal) < 0.90 {
            return;
        }
        let mut used_old = [false; 4];
        let feature_drift_sq = match_radius_sq * 4.0;
        for new_cp in &mut self.contacts[..self.contact_count] {
            let mut best_match: Option<usize> = None;

            // 1. Prefer exact Feature ID match when available and geometrically plausible.
            if new_cp.feature_id != 0 {
                for (o_idx, old_cp) in old.contacts[..old.contact_count].iter().enumerate() {
                    if used_old[o_idx] || old_cp.feature_id != new_cp.feature_id {
                        continue;
                    }
                    let dist_sq_a = (old_cp.local_point_a - new_cp.local_point_a).length_squared();
                    let dist_sq_b = (old_cp.local_point_b - new_cp.local_point_b).length_squared();
                    if dist_sq_a.min(dist_sq_b) <= feature_drift_sq {
                        best_match = Some(o_idx);
                        break;
                    }
                }
            }

            // 2. Fallback to nearest local-space contact point.
            if best_match.is_none() {
                let mut closest_dist_sq = match_radius_sq;
                for (o_idx, old_cp) in old.contacts[..old.contact_count].iter().enumerate() {
                    if used_old[o_idx] {
                        continue;
                    }
                    let dist_sq_a = (old_cp.local_point_a - new_cp.local_point_a).length_squared();
                    let dist_sq_b = (old_cp.local_point_b - new_cp.local_point_b).length_squared();
                    let dist_sq = dist_sq_a.min(dist_sq_b);
                    if dist_sq < closest_dist_sq {
                        closest_dist_sq = dist_sq;
                        best_match = Some(o_idx);
                    }
                }
            }

            if let Some(bm) = best_match {
                used_old[bm] = true;
                let old_t = old.tangent1 * old.contacts[bm].tangent_impulse1
                    + old.tangent2 * old.contacts[bm].tangent_impulse2;
                new_cp.normal_impulse = old.contacts[bm].normal_impulse;
                new_cp.tangent_impulse1 = old_t.dot(self.tangent1);
                new_cp.tangent_impulse2 = old_t.dot(self.tangent2);
            }
        }
    }
}

/// Deterministic collision/trigger lifecycle event emitted by `PhysicsWorld::step`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CollisionEvent {
    CollisionEnter {
        body_a: BodyHandle,
        body_b: BodyHandle,
        manifold: Box<ContactManifold>,
    },
    CollisionExit {
        body_a: BodyHandle,
        body_b: BodyHandle,
    },
    TriggerEnter {
        body_a: BodyHandle,
        body_b: BodyHandle,
    },
    TriggerExit {
        body_a: BodyHandle,
        body_b: BodyHandle,
    },
}
