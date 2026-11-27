use super::NarrowPhase;
use crate::aabb::Aabb;
use crate::manifold::ContactManifold;
use crate::ray::{Ray, RaycastHit};
use crate::shape::{HeightfieldData, Shape, StaticMeshData, Triangle};
use crate::sweep::SweepHit;
use baryon_core::{try_normalize_vec3, BodyHandle, Pose};
use glam::Vec3;

impl NarrowPhase {
    #[must_use]
    pub fn raycast(shape: &Shape, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
        match shape {
            Shape::Sphere { radius } => raycast_sphere(*radius, pose, ray),
            Shape::Box { half_extents } => raycast_box(*half_extents, pose, ray),
            Shape::Capsule { radius, height } => raycast_capsule(*radius, *height, pose, ray),
            Shape::Cylinder {
                radius,
                half_height,
            } => raycast_cylinder(*radius, *half_height, pose, ray),
            Shape::Cone { radius, height } => raycast_cone(*radius, *height, pose, ray),
            Shape::Triangle(tri) => raycast_triangle(tri, pose, ray),
            Shape::ConvexHull { .. } => raycast_convex_hull(shape, pose, ray),
            Shape::StaticMesh(mesh) => raycast_static_mesh(mesh, pose, ray),
            Shape::Heightfield(hf) => raycast_heightfield(hf, pose, ray),
            Shape::Compound(children) => {
                let mut best: Option<RaycastHit> = None;
                for child in children {
                    let child_pose = pose.compose(&child.local_pose);
                    if let Some(hit) = Self::raycast(&child.shape, &child_pose, ray) {
                        if best.is_none_or(|b| hit.distance < b.distance) {
                            best = Some(hit);
                        }
                    }
                }
                best
            }
        }
    }

    #[must_use]
    pub fn test_overlap(shape_a: &Shape, pose_a: &Pose, shape_b: &Shape, pose_b: &Pose) -> bool {
        if let Shape::Compound(children_a) = shape_a {
            for child in children_a {
                let child_pose = pose_a.compose(&child.local_pose);
                if Self::test_overlap(&child.shape, &child_pose, shape_b, pose_b) {
                    return true;
                }
            }
            return false;
        }
        if let Shape::Compound(children_b) = shape_b {
            for child in children_b {
                let child_pose = pose_b.compose(&child.local_pose);
                if Self::test_overlap(shape_a, pose_a, &child.shape, &child_pose) {
                    return true;
                }
            }
            return false;
        }

        let aabb_a = shape_a.compute_local_aabb().transform_by_pose(pose_a);
        let aabb_b = shape_b.compute_local_aabb().transform_by_pose(pose_b);
        if !aabb_a.intersects(&aabb_b) {
            return false;
        }

        if let Shape::Heightfield(hf_a) = shape_a {
            let inv_rot = pose_a.orientation.conjugate();
            let local_pose = Pose::new(
                inv_rot * (pose_b.position - pose_a.position),
                inv_rot * pose_b.orientation,
            );
            let query_aabb = shape_b.compute_local_aabb().transform_by_pose(&local_pose);
            let mut found = false;
            hf_a.query_triangles(&query_aabb, |tri| {
                if !found && Self::gjk(&Shape::Triangle(*tri), pose_a, shape_b, pose_b).is_some() {
                    found = true;
                }
            });
            return found;
        }
        if let Shape::Heightfield(hf_b) = shape_b {
            let inv_rot = pose_b.orientation.conjugate();
            let local_pose = Pose::new(
                inv_rot * (pose_a.position - pose_b.position),
                inv_rot * pose_a.orientation,
            );
            let query_aabb = shape_a.compute_local_aabb().transform_by_pose(&local_pose);
            let mut found = false;
            hf_b.query_triangles(&query_aabb, |tri| {
                if !found && Self::gjk(shape_a, pose_a, &Shape::Triangle(*tri), pose_b).is_some() {
                    found = true;
                }
            });
            return found;
        }
        if let Shape::StaticMesh(sm_a) = shape_a {
            let inv_rot = pose_a.orientation.conjugate();
            let local_pose = Pose::new(
                inv_rot * (pose_b.position - pose_a.position),
                inv_rot * pose_b.orientation,
            );
            let query_aabb = shape_b.compute_local_aabb().transform_by_pose(&local_pose);
            let mut found = false;
            sm_a.query_triangles(&query_aabb, |tri| {
                if !found && Self::gjk(&Shape::Triangle(*tri), pose_a, shape_b, pose_b).is_some() {
                    found = true;
                }
            });
            return found;
        }
        if let Shape::StaticMesh(sm_b) = shape_b {
            let inv_rot = pose_b.orientation.conjugate();
            let local_pose = Pose::new(
                inv_rot * (pose_a.position - pose_b.position),
                inv_rot * pose_a.orientation,
            );
            let query_aabb = shape_a.compute_local_aabb().transform_by_pose(&local_pose);
            let mut found = false;
            sm_b.query_triangles(&query_aabb, |tri| {
                if !found && Self::gjk(shape_a, pose_a, &Shape::Triangle(*tri), pose_b).is_some() {
                    found = true;
                }
            });
            return found;
        }

        match (shape_a, shape_b) {
            (Shape::Sphere { radius: ra }, Shape::Sphere { radius: rb }) => {
                let r_sum = ra + rb;
                (pose_a.position - pose_b.position).length_squared() <= r_sum * r_sum
            }
            (Shape::Sphere { radius }, Shape::Box { half_extents }) => {
                Self::test_sphere_box(*radius, pose_a, *half_extents, pose_b).is_some()
            }
            (Shape::Box { half_extents }, Shape::Sphere { radius }) => {
                Self::test_sphere_box(*radius, pose_b, *half_extents, pose_a).is_some()
            }
            (
                Shape::Box {
                    half_extents: ea,
                },
                Shape::Box {
                    half_extents: eb,
                },
            ) => {
                let mut m = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
                Self::test_box_box(*ea, pose_a, *eb, pose_b, &mut m)
            }
            _ => Self::gjk(shape_a, pose_a, shape_b, pose_b).is_some(),
        }
    }

    #[must_use]
    pub fn sweep_shape(
        shape_a: &Shape,
        start_pose_a: &Pose,
        direction: Vec3,
        max_distance: f32,
        shape_b: &Shape,
        pose_b: &Pose,
    ) -> Option<SweepHit> {
        if !max_distance.is_finite() || max_distance <= 0.0 {
            return None;
        }
        let dir = try_normalize_vec3(direction)?;

        if let Shape::Compound(children_a) = shape_a {
            let mut best: Option<SweepHit> = None;
            for child in children_a {
                let child_pose = start_pose_a.compose(&child.local_pose);
                if let Some(hit) =
                    Self::sweep_shape(&child.shape, &child_pose, dir, max_distance, shape_b, pose_b)
                {
                    if best.is_none_or(|b| hit.distance < b.distance) {
                        best = Some(hit);
                    }
                }
            }
            return best;
        }

        if let Shape::Compound(children_b) = shape_b {
            let mut best: Option<SweepHit> = None;
            for child in children_b {
                let child_pose = pose_b.compose(&child.local_pose);
                if let Some(hit) =
                    Self::sweep_shape(shape_a, start_pose_a, dir, max_distance, &child.shape, &child_pose)
                {
                    if best.is_none_or(|b| hit.distance < b.distance) {
                        best = Some(hit);
                    }
                }
            }
            return best;
        }

        if let Shape::StaticMesh(mesh_b) = shape_b {
            return sweep_against_triangles(
                shape_a,
                start_pose_a,
                dir,
                max_distance,
                pose_b,
                |qaabb, cb| mesh_b.query_triangles(qaabb, cb),
            );
        }
        if let Shape::Heightfield(hf_b) = shape_b {
            return sweep_against_triangles(
                shape_a,
                start_pose_a,
                dir,
                max_distance,
                pose_b,
                |qaabb, cb| hf_b.query_triangles(qaabb, cb),
            );
        }

        let aabb_b = shape_b.compute_local_aabb().transform_by_pose(pose_b);
        let aabb_a_start = shape_a.compute_local_aabb().transform_by_pose(start_pose_a);
        let end_pose_a = Pose::new(start_pose_a.position + dir * max_distance, start_pose_a.orientation);
        let aabb_a_end = shape_a.compute_local_aabb().transform_by_pose(&end_pose_a);
        let swept_aabb_a = aabb_a_start.merged(&aabb_a_end).expanded(Vec3::splat(0.05));
        if !swept_aabb_a.intersects(&aabb_b) {
            return None;
        }

        if Self::test_overlap(shape_a, start_pose_a, shape_b, pose_b) {
            return Some(SweepHit {
                point: start_pose_a.position,
                normal: -dir,
                distance: 0.0,
                fraction: 0.0,
                body: None,
            });
        }

        const HIT_TOLERANCE: f32 = 5e-4;
        const MAX_ITER: usize = 48;
        let mut t = 0.0_f32;
        let mut last_valid_pt_b = pose_b.position;
        let mut last_valid_norm = -dir;

        for _ in 0..MAX_ITER {
            let cur_pose_a = Pose::new(start_pose_a.position + dir * t, start_pose_a.orientation);
            let (dist, pt_a, pt_b) = Self::gjk_distance(shape_a, &cur_pose_a, shape_b, pose_b);

            if dist > 1e-4 {
                last_valid_pt_b = pt_b;
                if let Some(n) = try_normalize_vec3(pt_a - pt_b) {
                    last_valid_norm = n;
                }
            }

            if dist <= HIT_TOLERANCE {
                let fraction = (t / max_distance).clamp(0.0, 1.0);
                let (point, normal) = if dist < 1e-4 {
                    (last_valid_pt_b, last_valid_norm)
                } else {
                    (pt_b, try_normalize_vec3(pt_a - pt_b).unwrap_or(-dir))
                };
                return Some(SweepHit {
                    point,
                    normal,
                    distance: t,
                    fraction,
                    body: None,
                });
            }

            let to_b = pt_b - pt_a;
            let approach = dir.dot(to_b);
            if approach <= 1e-5 * dist {
                // Convex separation along a ray is convex: once non-decreasing, shapes diverge.
                break;
            }
            let closing_speed = approach / dist;
            t += (dist - 0.5 * HIT_TOLERANCE).max(1e-4) / closing_speed;
            if t >= max_distance {
                break;
            }
        }
        None
    }
}

fn sweep_against_triangles(
    shape_a: &Shape,
    start_pose_a: &Pose,
    dir: Vec3,
    max_distance: f32,
    pose_b: &Pose,
    query_fn: impl FnOnce(&Aabb, &mut dyn FnMut(&Triangle)),
) -> Option<SweepHit> {
    let inv_rot = pose_b.orientation.conjugate();
    let local_start = Pose::new(
        inv_rot * (start_pose_a.position - pose_b.position),
        inv_rot * start_pose_a.orientation,
    );
    let local_end = Pose::new(
        inv_rot * (start_pose_a.position + dir * max_distance - pose_b.position),
        inv_rot * start_pose_a.orientation,
    );
    let local_aabb = shape_a.compute_local_aabb();
    let qaabb = local_aabb
        .transform_by_pose(&local_start)
        .merged(&local_aabb.transform_by_pose(&local_end))
        .expanded(Vec3::splat(0.1));

    let mut best: Option<SweepHit> = None;
    let mut cb = |tri: &Triangle| {
        let tri_shape = Shape::Triangle(*tri);
        let limit = best.map_or(max_distance, |b| b.distance);
        if let Some(hit) = NarrowPhase::sweep_shape(shape_a, start_pose_a, dir, limit, &tri_shape, pose_b) {
            if best.is_none_or(|b| hit.distance < b.distance) {
                best = Some(SweepHit {
                    fraction: (hit.distance / max_distance).clamp(0.0, 1.0),
                    ..hit
                });
            }
        }
    };
    query_fn(&qaabb, &mut cb);
    best
}

// ==================== Raycasts ====================

fn raycast_sphere(radius: f32, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
    let m = ray.origin - pose.position;
    let b = m.dot(ray.direction);
    let c = m.dot(m) - radius * radius;
    if c <= 0.0 {
        return Some(RaycastHit {
            position: ray.origin,
            normal: -ray.direction,
            distance: 0.0,
            body: None,
        });
    }
    if b > 0.0 {
        return None;
    }
    let discr = b * b - c;
    if discr < 0.0 {
        return None;
    }
    let t = (-b - discr.sqrt()).max(0.0);
    if t > ray.max_distance {
        return None;
    }
    let pos = ray.origin + ray.direction * t;
    let norm = try_normalize_vec3(pos - pose.position).unwrap_or(Vec3::Y);
    Some(RaycastHit {
        position: pos,
        normal: norm,
        distance: t,
        body: None,
    })
}

fn raycast_box(half_extents: Vec3, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
    let p = pose.inverse_transform_point(ray.origin);
    let d = pose.orientation.conjugate() * ray.direction;
    let mut tmin = 0.0_f32;
    let mut tmax = ray.max_distance;
    let mut normal = Vec3::ZERO;

    for i in 0..3 {
        if d[i].abs() < 1e-12 {
            if p[i] < -half_extents[i] || p[i] > half_extents[i] {
                return None;
            }
            continue;
        }
        let inv_d = 1.0 / d[i];
        let mut t0 = (-half_extents[i] - p[i]) * inv_d;
        let mut t1 = (half_extents[i] - p[i]) * inv_d;
        let mut sign_normal = Vec3::ZERO;
        sign_normal[i] = -1.0;
        if inv_d < 0.0 {
            core::mem::swap(&mut t0, &mut t1);
            sign_normal[i] = 1.0;
        }
        if t0 > tmin {
            tmin = t0;
            normal = sign_normal;
        }
        tmax = tmax.min(t1);
        if tmax < tmin {
            return None;
        }
    }
    if tmin > ray.max_distance {
        return None;
    }
    let world_normal = if normal.length_squared() > 0.5 {
        try_normalize_vec3(pose.orientation * normal).unwrap_or(Vec3::Y)
    } else {
        -ray.direction
    };
    Some(RaycastHit {
        position: ray.origin + ray.direction * tmin,
        normal: world_normal,
        distance: tmin,
        body: None,
    })
}

fn raycast_capsule(radius: f32, height: f32, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
    let p = pose.inverse_transform_point(ray.origin);
    let d = pose.orientation.conjugate() * ray.direction;
    let half_h = height * 0.5;
    let mut closest_t = ray.max_distance + 1.0;
    let mut local_norm = Vec3::Y;
    let mut hit_any = false;

    let a = d.x * d.x + d.z * d.z;
    let b = p.x * d.x + p.z * d.z;
    let c = p.x * p.x + p.z * p.z - radius * radius;
    if a > 1e-7 {
        let discr = b * b - a * c;
        if discr >= 0.0 {
            let sqrt_d = discr.sqrt();
            for t_cand in [(-b - sqrt_d) / a, (-b + sqrt_d) / a] {
                if t_cand > 0.0 && t_cand <= ray.max_distance {
                    let y_at_hit = p.y + d.y * t_cand;
                    if y_at_hit >= -half_h && y_at_hit <= half_h && t_cand < closest_t {
                        closest_t = t_cand;
                        local_norm = try_normalize_vec3(Vec3::new(
                            p.x + d.x * t_cand,
                            0.0,
                            p.z + d.z * t_cand,
                        ))
                        .unwrap_or(Vec3::X);
                        hit_any = true;
                    }
                }
            }
        }
    }

    for cap_y in [half_h, -half_h] {
        let center = Vec3::new(0.0, cap_y, 0.0);
        let m = p - center;
        let b_s = m.dot(d);
        let c_s = m.dot(m) - radius * radius;
        let discr_s = b_s * b_s - c_s;
        if discr_s >= 0.0 {
            let t_s = -b_s - discr_s.sqrt();
            if t_s > 0.0 && t_s <= ray.max_distance {
                let hit_p = p + d * t_s;
                if ((cap_y > 0.0 && hit_p.y >= half_h) || (cap_y < 0.0 && hit_p.y <= -half_h))
                    && t_s < closest_t
                {
                    closest_t = t_s;
                    local_norm = try_normalize_vec3(hit_p - center).unwrap_or(Vec3::Y);
                    hit_any = true;
                }
            }
        }
    }

    if hit_any && closest_t <= ray.max_distance {
        Some(RaycastHit {
            position: ray.origin + ray.direction * closest_t,
            normal: try_normalize_vec3(pose.orientation * local_norm).unwrap_or(Vec3::Y),
            distance: closest_t,
            body: None,
        })
    } else {
        None
    }
}

fn raycast_cylinder(radius: f32, half_h: f32, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
    let p = pose.inverse_transform_point(ray.origin);
    let d = pose.orientation.conjugate() * ray.direction;
    let mut closest_t = ray.max_distance + 1.0;
    let mut local_norm = Vec3::Y;
    let mut hit_any = false;

    let a = d.x * d.x + d.z * d.z;
    let b = p.x * d.x + p.z * d.z;
    let c = p.x * p.x + p.z * p.z - radius * radius;
    if a > 1e-7 {
        let discr = b * b - a * c;
        if discr >= 0.0 {
            let sqrt_d = discr.sqrt();
            for t_cand in [(-b - sqrt_d) / a, (-b + sqrt_d) / a] {
                if t_cand > 0.0 && t_cand <= ray.max_distance {
                    let y_at_hit = p.y + d.y * t_cand;
                    if y_at_hit >= -half_h && y_at_hit <= half_h && t_cand < closest_t {
                        closest_t = t_cand;
                        local_norm = try_normalize_vec3(Vec3::new(
                            p.x + d.x * t_cand,
                            0.0,
                            p.z + d.z * t_cand,
                        ))
                        .unwrap_or(Vec3::X);
                        hit_any = true;
                    }
                }
            }
        }
    }

    if d.y.abs() > 1e-7 {
        for cap_y in [half_h, -half_h] {
            let t_cap = (cap_y - p.y) / d.y;
            if t_cap > 0.0 && t_cap <= ray.max_distance && t_cap < closest_t {
                let x_hit = p.x + d.x * t_cap;
                let z_hit = p.z + d.z * t_cap;
                if x_hit * x_hit + z_hit * z_hit <= radius * radius {
                    closest_t = t_cap;
                    local_norm = Vec3::new(0.0, if cap_y > 0.0 { 1.0 } else { -1.0 }, 0.0);
                    hit_any = true;
                }
            }
        }
    }

    if hit_any && closest_t <= ray.max_distance {
        Some(RaycastHit {
            position: ray.origin + ray.direction * closest_t,
            normal: try_normalize_vec3(pose.orientation * local_norm).unwrap_or(Vec3::Y),
            distance: closest_t,
            body: None,
        })
    } else {
        None
    }
}

fn raycast_cone(radius: f32, height: f32, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
    if radius <= 0.0 || height <= 0.0 {
        return None;
    }
    let p = pose.inverse_transform_point(ray.origin);
    let d = pose.orientation.conjugate() * ray.direction;
    let y_base = Shape::cone_base_y(height);
    let y_apex = Shape::cone_apex_y(height);
    let k = radius / height;
    let k2 = k * k;

    let mut closest_t = ray.max_distance + 1.0;
    let mut local_norm = Vec3::Y;
    let mut hit_any = false;

    if d.y.abs() > 1e-7 {
        let t_base = (y_base - p.y) / d.y;
        if t_base > 0.0 && t_base <= ray.max_distance && t_base < closest_t {
            let x_hit = p.x + d.x * t_base;
            let z_hit = p.z + d.z * t_base;
            if x_hit * x_hit + z_hit * z_hit <= radius * radius {
                closest_t = t_base;
                local_norm = Vec3::NEG_Y;
                hit_any = true;
            }
        }
    }

    let delta_y = y_apex - p.y;
    let a = (d.x * d.x + d.z * d.z) - k2 * (d.y * d.y);
    let b = (p.x * d.x + p.z * d.z) + k2 * delta_y * d.y;
    let c = (p.x * p.x + p.z * p.z) - k2 * (delta_y * delta_y);

    let mut check_t = |t_cand: f32| {
        if t_cand > 0.0 && t_cand <= ray.max_distance && t_cand < closest_t {
            let y_hit = p.y + d.y * t_cand;
            if y_hit >= y_base && y_hit <= y_apex {
                closest_t = t_cand;
                let x_hit = p.x + d.x * t_cand;
                let z_hit = p.z + d.z * t_cand;
                let r_xz = (x_hit * x_hit + z_hit * z_hit).sqrt();
                local_norm = if r_xz > 1e-6 {
                    try_normalize_vec3(Vec3::new(x_hit, k * r_xz, z_hit)).unwrap_or(Vec3::Y)
                } else {
                    Vec3::Y
                };
                hit_any = true;
            }
        }
    };

    if a.abs() > 1e-7 {
        let discr = b * b - a * c;
        if discr >= 0.0 {
            let sqrt_d = discr.sqrt();
            check_t((-b - sqrt_d) / a);
            check_t((-b + sqrt_d) / a);
        }
    } else if b.abs() > 1e-7 {
        check_t(-c / (2.0 * b));
    }

    if hit_any && closest_t <= ray.max_distance {
        Some(RaycastHit {
            position: ray.origin + ray.direction * closest_t,
            normal: try_normalize_vec3(pose.orientation * local_norm).unwrap_or(Vec3::Y),
            distance: closest_t,
            body: None,
        })
    } else {
        None
    }
}

fn raycast_triangle_local(tri: &Triangle, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<(f32, Vec3)> {
    let edge1 = tri.v1 - tri.v0;
    let edge2 = tri.v2 - tri.v0;
    let h = dir.cross(edge2);
    let a = edge1.dot(h);
    if a.abs() < 1e-7 {
        return None;
    }
    let f = 1.0 / a;
    let s = origin - tri.v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(edge1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * edge2.dot(q);
    if t >= 0.0 && t <= max_dist {
        let mut n = try_normalize_vec3(edge1.cross(edge2)).unwrap_or(Vec3::Y);
        if n.dot(dir) > 0.0 {
            n = -n;
        }
        Some((t, n))
    } else {
        None
    }
}

fn raycast_triangle(tri: &Triangle, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
    let world_tri = Triangle::new(
        pose.transform_point(tri.v0),
        pose.transform_point(tri.v1),
        pose.transform_point(tri.v2),
    );
    let (t, n) = raycast_triangle_local(&world_tri, ray.origin, ray.direction, ray.max_distance)?;
    Some(RaycastHit {
        position: ray.origin + ray.direction * t,
        normal: n,
        distance: t,
        body: None,
    })
}

fn raycast_convex_hull(hull: &Shape, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
    // Sphere{0} conservative advancement along the ray using GJK distance.
    let probe = Shape::Sphere { radius: 0.0 };
    let hull_aabb = hull.compute_local_aabb().transform_by_pose(pose);
    let t_start = hull_aabb.test_ray(ray)?.max(0.0);
    let mut t = t_start;
    let mut last_norm = -ray.direction;

    for _ in 0..64 {
        let p = ray.origin + ray.direction * t;
        let (dist, _, pt_hull) =
            NarrowPhase::gjk_distance(&probe, &Pose::from_position(p), hull, pose);
        if dist > 1e-5 {
            if let Some(n) = try_normalize_vec3(p - pt_hull) {
                last_norm = n;
            }
        }
        if dist <= 5e-4 {
            return Some(RaycastHit {
                position: p,
                normal: last_norm,
                distance: t,
                body: None,
            });
        }
        let closing = ray.direction.dot(pt_hull - p) / dist;
        if closing <= 1e-5 {
            break;
        }
        t += (dist - 2.5e-4).max(1e-4) / closing;
        if t > ray.max_distance {
            break;
        }
    }
    None
}

fn raycast_static_mesh(
    mesh: &StaticMeshData,
    pose: &Pose,
    ray: &Ray,
) -> Option<RaycastHit> {
    let local_origin = pose.inverse_transform_point(ray.origin);
    let local_dir = pose.orientation.conjugate() * ray.direction;
    let local_ray = Ray::try_new(local_origin, local_dir, ray.max_distance)?;
    let local_aabb = local_ray.compute_aabb();
    if !mesh.bounds().intersects(&local_aabb) {
        return None;
    }

    let mut closest_t = ray.max_distance;
    let mut best_norm = Vec3::Y;
    let mut hit_any = false;
    mesh.query_triangles(&local_aabb, |tri| {
        if let Some((t, n)) = raycast_triangle_local(tri, local_origin, local_dir, closest_t) {
            if t < closest_t {
                closest_t = t;
                best_norm = n;
                hit_any = true;
            }
        }
    });

    hit_any.then(|| RaycastHit {
        position: ray.origin + ray.direction * closest_t,
        normal: try_normalize_vec3(pose.orientation * best_norm).unwrap_or(Vec3::Y),
        distance: closest_t,
        body: None,
    })
}

fn raycast_heightfield(
    hf: &HeightfieldData,
    pose: &Pose,
    ray: &Ray,
) -> Option<RaycastHit> {
    let local_origin = pose.inverse_transform_point(ray.origin);
    let local_dir = pose.orientation.conjugate() * ray.direction;
    let local_ray = Ray::try_new(local_origin, local_dir, ray.max_distance)?;
    let local_aabb = local_ray.compute_aabb();
    if !hf.bounds().intersects(&local_aabb) {
        return None;
    }

    let mut closest_t = ray.max_distance;
    let mut best_norm = Vec3::Y;
    let mut hit_any = false;
    hf.query_triangles(&local_aabb, |tri| {
        if let Some((t, n)) = raycast_triangle_local(tri, local_origin, local_dir, closest_t) {
            if t < closest_t {
                closest_t = t;
                best_norm = n;
                hit_any = true;
            }
        }
    });

    hit_any.then(|| RaycastHit {
        position: ray.origin + ray.direction * closest_t,
        normal: try_normalize_vec3(pose.orientation * best_norm).unwrap_or(Vec3::Y),
        distance: closest_t,
        body: None,
    })
}
