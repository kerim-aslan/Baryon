use super::PhysicsWorld;
use crate::body::ColliderState;
use baryon_collision::{ContactManifold, NarrowPhase, Ray, RaycastHit, Shape, SweepHit};
use baryon_core::{try_normalize_vec3, BodyHandle, Pose};
use glam::{Quat, Vec3};

impl PhysicsWorld {
    // ==================== Spatial Queries ====================

    #[must_use]
    pub fn raycast(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_dist: f32,
        layer_mask: u32,
    ) -> Option<RaycastHit> {
        if layer_mask == 0 {
            return None;
        }
        let ray = Ray::try_new(origin, direction, max_dist)?;
        let (Some(poses), Some(colliders)) = (
            self.ecs.sparse_set::<Pose>(),
            self.ecs.sparse_set::<ColliderState>(),
        ) else {
            return None;
        };
        let mut best: Option<RaycastHit> = None;
        self.bvh.query_ray(&ray, |handle| {
            let Some(&entity) = self.handle_to_entity.get(handle) else {
                return;
            };
            let (Some(pose), Some(col)) = (poses.get(entity), colliders.get(entity)) else {
                return;
            };
            if (col.filter.layer & layer_mask) == 0 {
                return;
            }
            if let Some(mut hit) = NarrowPhase::raycast(&col.shape, pose, &ray) {
                if best.is_none_or(|b| hit.distance < b.distance) {
                    hit.body = Some(handle);
                    best = Some(hit);
                }
            }
        });
        best
    }

    #[must_use]
    pub fn raycast_all(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_dist: f32,
        layer_mask: u32,
    ) -> Vec<RaycastHit> {
        let mut hits = Vec::new();
        if layer_mask == 0 {
            return hits;
        }
        let Some(ray) = Ray::try_new(origin, direction, max_dist) else {
            return hits;
        };
        let (Some(poses), Some(colliders)) = (
            self.ecs.sparse_set::<Pose>(),
            self.ecs.sparse_set::<ColliderState>(),
        ) else {
            return hits;
        };
        self.bvh.query_ray(&ray, |handle| {
            let Some(&entity) = self.handle_to_entity.get(handle) else {
                return;
            };
            let (Some(pose), Some(col)) = (poses.get(entity), colliders.get(entity)) else {
                return;
            };
            if (col.filter.layer & layer_mask) == 0 {
                return;
            }
            if let Some(mut hit) = NarrowPhase::raycast(&col.shape, pose, &ray) {
                if hit.distance <= max_dist {
                    hit.body = Some(handle);
                    hits.push(hit);
                }
            }
        });
        hits.sort_by(|a, b| {
            if (a.distance - b.distance).abs() < 1e-6 {
                a.body.cmp(&b.body)
            } else {
                a.distance.total_cmp(&b.distance)
            }
        });
        hits
    }

    #[must_use]
    pub fn overlap_shape(
        &self,
        shape: &Shape,
        pose: &Pose,
        layer_mask: u32,
    ) -> Vec<BodyHandle> {
        let mut out = Vec::new();
        if layer_mask == 0 {
            return out;
        }
        let (Some(poses), Some(colliders)) = (
            self.ecs.sparse_set::<Pose>(),
            self.ecs.sparse_set::<ColliderState>(),
        ) else {
            return out;
        };
        let query_aabb = shape.compute_local_aabb().transform_by_pose(pose);
        self.bvh.query_aabb(&query_aabb, |handle| {
            let Some(&entity) = self.handle_to_entity.get(handle) else {
                return;
            };
            let (Some(body_pose), Some(col)) = (poses.get(entity), colliders.get(entity)) else {
                return;
            };
            if (col.filter.layer & layer_mask) == 0 {
                return;
            }
            if NarrowPhase::test_overlap(shape, pose, &col.shape, body_pose) {
                out.push(handle);
            }
        });
        out.sort_unstable();
        out
    }

    #[must_use]
    pub fn overlap_sphere(
        &self,
        center: Vec3,
        radius: f32,
        layer_mask: u32,
    ) -> Vec<BodyHandle> {
        if !radius.is_finite() || radius <= 0.0 {
            return Vec::new();
        }
        self.overlap_shape(&Shape::Sphere { radius }, &Pose::from_position(center), layer_mask)
    }

    #[must_use]
    pub fn overlap_box(
        &self,
        center: Vec3,
        half_extents: Vec3,
        orientation: Quat,
        layer_mask: u32,
    ) -> Vec<BodyHandle> {
        if !half_extents.is_finite()
            || (half_extents.x <= 0.0 && half_extents.y <= 0.0 && half_extents.z <= 0.0)
        {
            return Vec::new();
        }
        self.overlap_shape(
            &Shape::Box { half_extents },
            &Pose::new(center, orientation),
            layer_mask,
        )
    }

    #[must_use]
    pub fn sweep_shape(
        &self,
        shape: &Shape,
        start_pose: &Pose,
        direction: Vec3,
        max_distance: f32,
        layer_mask: u32,
    ) -> Option<SweepHit> {
        if !max_distance.is_finite() || max_distance <= 0.0 || layer_mask == 0 {
            return None;
        }
        let dir = try_normalize_vec3(direction)?;
        let local_aabb = shape.compute_local_aabb();
        let start_aabb = local_aabb.transform_by_pose(start_pose);
        let end_pose = Pose::new(start_pose.position + dir * max_distance, start_pose.orientation);
        let end_aabb = local_aabb.transform_by_pose(&end_pose);
        let swept_aabb = start_aabb.merged(&end_aabb).expanded(Vec3::splat(0.05));

        let mut closest_dist = max_distance;
        let mut best: Option<SweepHit> = None;
        let (Some(poses), Some(colliders)) = (
            self.ecs.sparse_set::<Pose>(),
            self.ecs.sparse_set::<ColliderState>(),
        ) else {
            return None;
        };

        self.bvh.query_aabb(&swept_aabb, |handle| {
            let Some(&entity) = self.handle_to_entity.get(handle) else {
                return;
            };
            let (Some(body_pose), Some(col)) = (poses.get(entity), colliders.get(entity)) else {
                return;
            };
            if (col.filter.layer & layer_mask) == 0 {
                return;
            }
            if let Some(mut hit) = NarrowPhase::sweep_shape(
                shape,
                start_pose,
                dir,
                closest_dist,
                &col.shape,
                body_pose,
            ) {
                if hit.distance < closest_dist {
                    closest_dist = hit.distance;
                    hit.body = Some(handle);
                    hit.fraction = (hit.distance / max_distance).clamp(0.0, 1.0);
                    best = Some(hit);
                }
            }
        });
        best
    }

    #[must_use]
    pub fn sweep_sphere(
        &self,
        center: Vec3,
        radius: f32,
        direction: Vec3,
        max_distance: f32,
        layer_mask: u32,
    ) -> Option<SweepHit> {
        if !radius.is_finite() || radius <= 0.0 {
            return None;
        }
        self.sweep_shape(
            &Shape::Sphere { radius },
            &Pose::from_position(center),
            direction,
            max_distance,
            layer_mask,
        )
    }

    #[must_use]
    pub fn sweep_box(
        &self,
        center: Vec3,
        half_extents: Vec3,
        orientation: Quat,
        direction: Vec3,
        max_distance: f32,
        layer_mask: u32,
    ) -> Option<SweepHit> {
        if !half_extents.is_finite()
            || (half_extents.x <= 0.0 && half_extents.y <= 0.0 && half_extents.z <= 0.0)
        {
            return None;
        }
        self.sweep_shape(
            &Shape::Box { half_extents },
            &Pose::new(center, orientation),
            direction,
            max_distance,
            layer_mask,
        )
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn sweep_capsule(
        &self,
        center: Vec3,
        radius: f32,
        height: f32,
        orientation: Quat,
        direction: Vec3,
        max_distance: f32,
        layer_mask: u32,
    ) -> Option<SweepHit> {
        if !radius.is_finite() || !height.is_finite() || radius <= 0.0 || height < 0.0 {
            return None;
        }
        self.sweep_shape(
            &Shape::Capsule { radius, height },
            &Pose::new(center, orientation),
            direction,
            max_distance,
            layer_mask,
        )
    }

    #[must_use]
    pub fn contacts_for_body(&self, handle: BodyHandle) -> Vec<&ContactManifold> {
        self.manifolds
            .values()
            .filter(|m| m.body_a == handle || m.body_b == handle)
            .collect()
    }
}
