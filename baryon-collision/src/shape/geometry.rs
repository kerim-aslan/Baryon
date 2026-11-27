use super::{CompoundChild, Shape, SupportingFace, MAX_SUPPORTING_FACE_VERTS};
use crate::aabb::Aabb;
use baryon_core::{try_normalize_vec3, PhysicsError, Pose};
use glam::{Mat3, Vec3};
use std::f32::consts::{FRAC_1_SQRT_2, PI, TAU};

impl Shape {
    #[inline]
    #[must_use]
    pub const fn cone_base_y(height: f32) -> f32 {
        -0.25 * height
    }

    #[inline]
    #[must_use]
    pub const fn cone_apex_y(height: f32) -> f32 {
        0.75 * height
    }

    pub fn validate(&self) -> Result<(), PhysicsError> {
        match self {
            Self::Sphere { radius } => {
                if !radius.is_finite() || *radius <= 0.0 {
                    return Err(PhysicsError::DegenerateGeometry);
                }
            }
            Self::Box { half_extents } => {
                if !half_extents.is_finite()
                    || half_extents.x <= 0.0
                    || half_extents.y <= 0.0
                    || half_extents.z <= 0.0
                {
                    return Err(PhysicsError::DegenerateGeometry);
                }
            }
            Self::Capsule { radius, height } => {
                if !radius.is_finite() || !height.is_finite() || *radius <= 0.0 || *height < 0.0 {
                    return Err(PhysicsError::DegenerateGeometry);
                }
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                if !radius.is_finite()
                    || !half_height.is_finite()
                    || *radius <= 0.0
                    || *half_height <= 0.0
                {
                    return Err(PhysicsError::DegenerateGeometry);
                }
            }
            Self::Cone { radius, height } => {
                if !radius.is_finite() || !height.is_finite() || *radius <= 0.0 || *height <= 0.0 {
                    return Err(PhysicsError::DegenerateGeometry);
                }
            }
            Self::ConvexHull { vertices } => {
                if vertices.is_empty() || vertices.iter().any(|v| !v.is_finite()) {
                    return Err(PhysicsError::DegenerateGeometry);
                }
            }
            Self::Triangle(t) => {
                if !t.v0.is_finite() || !t.v1.is_finite() || !t.v2.is_finite() {
                    return Err(PhysicsError::DegenerateGeometry);
                }
            }
            Self::StaticMesh(_) | Self::Heightfield(_) => {}
            Self::Compound(children) => {
                if children.is_empty() {
                    return Err(PhysicsError::DegenerateGeometry);
                }
                for c in children {
                    if !c.local_pose.is_finite() {
                        return Err(PhysicsError::DegenerateGeometry);
                    }
                    c.shape.validate()?;
                }
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn compute_local_aabb(&self) -> Aabb {
        match self {
            Self::Sphere { radius } => Aabb::new(Vec3::splat(-*radius), Vec3::splat(*radius)),
            Self::Box { half_extents } => Aabb::new(-*half_extents, *half_extents),
            Self::Capsule { radius, height } => {
                let r = Vec3::new(*radius, *radius + (*height * 0.5), *radius);
                Aabb::new(-r, r)
            }
            Self::Cylinder {
                radius,
                half_height,
            } => Aabb::new(
                Vec3::new(-*radius, -*half_height, -*radius),
                Vec3::new(*radius, *half_height, *radius),
            ),
            Self::Cone { radius, height } => Aabb::new(
                Vec3::new(-*radius, Self::cone_base_y(*height), -*radius),
                Vec3::new(*radius, Self::cone_apex_y(*height), *radius),
            ),
            Self::ConvexHull { vertices } => {
                if vertices.is_empty() {
                    return Aabb::default();
                }
                let mut min_b = vertices[0];
                let mut max_b = vertices[0];
                for &v in vertices {
                    min_b = min_b.min(v);
                    max_b = max_b.max(v);
                }
                Aabb::new(min_b, max_b)
            }
            Self::Triangle(tri) => tri.bounds(),
            Self::StaticMesh(mesh) => mesh.bounds(),
            Self::Heightfield(hf) => hf.bounds(),
            Self::Compound(children) => {
                if children.is_empty() {
                    return Aabb::default();
                }
                let mut out = Aabb::EMPTY;
                for child in children {
                    let child_aabb = child
                        .shape
                        .compute_local_aabb()
                        .transform_by_pose(&child.local_pose);
                    out.merge(&child_aabb);
                }
                out
            }
        }
    }

    #[must_use]
    pub fn volume_estimate(&self) -> f32 {
        match self {
            Self::Sphere { radius } => (4.0 / 3.0) * PI * radius * radius * radius,
            Self::Box { half_extents } => {
                let size = *half_extents * 2.0;
                size.x * size.y * size.z
            }
            Self::Capsule { radius, height } => {
                PI * radius * radius * height + (4.0 / 3.0) * PI * radius * radius * radius
            }
            Self::Cylinder {
                radius,
                half_height,
            } => PI * radius * radius * (half_height * 2.0),
            Self::Cone { radius, height } => (1.0 / 3.0) * PI * radius * radius * height,
            Self::Compound(children) => children.iter().map(|c| c.shape.volume_estimate()).sum(),
            Self::Heightfield(_) | Self::StaticMesh(_) => 0.0,
            _ => 1.0,
        }
    }

    #[must_use]
    pub fn compute_inertia_tensor(&self, mass: f32) -> Mat3 {
        if !mass.is_finite() || mass <= 0.0 {
            return Mat3::IDENTITY;
        }
        const MIN_I: f32 = 1e-7;
        match self {
            Self::Sphere { radius } => {
                let val = (0.4 * mass * radius * radius).max(MIN_I);
                Mat3::from_diagonal(Vec3::splat(val))
            }
            Self::Box { half_extents } => {
                let size = *half_extents * 2.0;
                let ix = ((1.0 / 12.0) * mass * (size.y * size.y + size.z * size.z)).max(MIN_I);
                let iy = ((1.0 / 12.0) * mass * (size.x * size.x + size.z * size.z)).max(MIN_I);
                let iz = ((1.0 / 12.0) * mass * (size.x * size.x + size.y * size.y)).max(MIN_I);
                Mat3::from_diagonal(Vec3::new(ix, iy, iz))
            }
            Self::Capsule { radius, height } => {
                let r = *radius;
                let h = *height;
                let cyl_mass = mass * (h / (h + (4.0 / 3.0) * r));
                let cap_mass = mass - cyl_mass;
                let ix = cyl_mass * ((1.0 / 12.0) * h * h + 0.25 * r * r)
                    + cap_mass * (0.4 * r * r + (3.0 / 8.0) * h * r + 0.25 * h * h);
                let iy = 0.5 * cyl_mass * r * r + 0.4 * cap_mass * r * r;
                Mat3::from_diagonal(Vec3::new(ix.max(MIN_I), iy.max(MIN_I), ix.max(MIN_I)))
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let r = *radius;
                let h = half_height * 2.0;
                let ixz = ((1.0 / 12.0) * mass * (3.0 * r * r + h * h)).max(MIN_I);
                let iy = (0.5 * mass * r * r).max(MIN_I);
                Mat3::from_diagonal(Vec3::new(ixz, iy, ixz))
            }
            Self::Cone { radius, height } => {
                let r = *radius;
                let h = *height;
                let ixz = ((3.0 / 20.0) * mass * (r * r + 0.25 * h * h)).max(MIN_I);
                let iy = (0.3 * mass * r * r).max(MIN_I);
                Mat3::from_diagonal(Vec3::new(ixz, iy, ixz))
            }
            Self::ConvexHull { vertices } => {
                if vertices.len() >= 4 {
                    let n = vertices.len() as f32;
                    let centroid: Vec3 = vertices.iter().copied().sum::<Vec3>() / n;
                    let m_v = mass / n;
                    let mut i_xx = 0.0_f32;
                    let mut i_yy = 0.0_f32;
                    let mut i_zz = 0.0_f32;
                    let mut i_xy = 0.0_f32;
                    let mut i_xz = 0.0_f32;
                    let mut i_yz = 0.0_f32;
                    for &v in vertices {
                        let d = v - centroid;
                        i_xx += m_v * (d.y * d.y + d.z * d.z);
                        i_yy += m_v * (d.x * d.x + d.z * d.z);
                        i_zz += m_v * (d.x * d.x + d.y * d.y);
                        i_xy -= m_v * d.x * d.y;
                        i_xz -= m_v * d.x * d.z;
                        i_yz -= m_v * d.y * d.z;
                    }
                    let mat = Mat3::from_cols(
                        Vec3::new(i_xx.max(MIN_I), i_xy, i_xz),
                        Vec3::new(i_xy, i_yy.max(MIN_I), i_yz),
                        Vec3::new(i_xz, i_yz, i_zz.max(MIN_I)),
                    );
                    if baryon_core::try_inverse_mat3(mat).is_some() {
                        return mat;
                    }
                }
                let local_aabb = self.compute_local_aabb();
                let size = local_aabb.max - local_aabb.min;
                let ix = ((1.0 / 12.0) * mass * (size.y * size.y + size.z * size.z)).max(MIN_I);
                let iy = ((1.0 / 12.0) * mass * (size.x * size.x + size.z * size.z)).max(MIN_I);
                let iz = ((1.0 / 12.0) * mass * (size.x * size.x + size.y * size.y)).max(MIN_I);
                Mat3::from_diagonal(Vec3::new(ix, iy, iz))
            }
            Self::Heightfield(_) | Self::StaticMesh(_) => Mat3::IDENTITY,
            Self::Compound(children) => compute_compound_inertia(children, mass),
            _ => {
                let local_aabb = self.compute_local_aabb();
                let size = local_aabb.max - local_aabb.min;
                let ix = ((1.0 / 12.0) * mass * (size.y * size.y + size.z * size.z)).max(MIN_I);
                let iy = ((1.0 / 12.0) * mass * (size.x * size.x + size.z * size.z)).max(MIN_I);
                let iz = ((1.0 / 12.0) * mass * (size.x * size.x + size.y * size.y)).max(MIN_I);
                Mat3::from_diagonal(Vec3::new(ix, iy, iz))
            }
        }
    }

    #[must_use]
    pub fn support_point(&self, pose: &Pose, world_dir: Vec3) -> Vec3 {
        match self {
            Self::Sphere { radius } => {
                let dir_norm = try_normalize_vec3(world_dir).unwrap_or(Vec3::X);
                pose.position + dir_norm * *radius
            }
            Self::Box { half_extents } => {
                let local_dir = pose.orientation.conjugate() * world_dir;
                let local_res = Vec3::new(
                    if local_dir.x >= 0.0 {
                        half_extents.x
                    } else {
                        -half_extents.x
                    },
                    if local_dir.y >= 0.0 {
                        half_extents.y
                    } else {
                        -half_extents.y
                    },
                    if local_dir.z >= 0.0 {
                        half_extents.z
                    } else {
                        -half_extents.z
                    },
                );
                pose.transform_point(local_res)
            }
            Self::Capsule { radius, height } => {
                let local_dir = pose.orientation.conjugate() * world_dir;
                let half_h = *height * 0.5;
                let top = Vec3::new(0.0, half_h, 0.0);
                let bottom = Vec3::new(0.0, -half_h, 0.0);
                let cap_center = if local_dir.dot(top) > local_dir.dot(bottom) {
                    top
                } else {
                    bottom
                };
                let norm_dir = try_normalize_vec3(local_dir).unwrap_or(Vec3::X);
                pose.transform_point(cap_center + norm_dir * *radius)
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let local_dir = pose.orientation.conjugate() * world_dir;
                let y = if local_dir.y >= 0.0 {
                    *half_height
                } else {
                    -*half_height
                };
                let r_xz = (local_dir.x * local_dir.x + local_dir.z * local_dir.z).sqrt();
                let (x, z) = if r_xz > 1e-12 {
                    (*radius * (local_dir.x / r_xz), *radius * (local_dir.z / r_xz))
                } else {
                    (0.0, 0.0)
                };
                pose.transform_point(Vec3::new(x, y, z))
            }
            Self::Cone { radius, height } => {
                let local_dir = pose.orientation.conjugate() * world_dir;
                let apex = Vec3::new(0.0, Self::cone_apex_y(*height), 0.0);
                let r_xz = (local_dir.x * local_dir.x + local_dir.z * local_dir.z).sqrt();
                let (bx, bz) = if r_xz > 1e-12 {
                    (*radius * (local_dir.x / r_xz), *radius * (local_dir.z / r_xz))
                } else {
                    (0.0, 0.0)
                };
                let base_pt = Vec3::new(bx, Self::cone_base_y(*height), bz);
                let local_res = if local_dir.dot(apex) >= local_dir.dot(base_pt) {
                    apex
                } else {
                    base_pt
                };
                pose.transform_point(local_res)
            }
            Self::ConvexHull { vertices } => {
                if vertices.is_empty() {
                    return pose.position;
                }
                let local_dir = pose.orientation.conjugate() * world_dir;
                let mut max_dot = -1e30_f32;
                let mut best = vertices[0];
                for &v in vertices {
                    let d = v.dot(local_dir);
                    if d > max_dot {
                        max_dot = d;
                        best = v;
                    }
                }
                pose.transform_point(best)
            }
            Self::Triangle(tri) => {
                let local_dir = pose.orientation.conjugate() * world_dir;
                let d0 = tri.v0.dot(local_dir);
                let d1 = tri.v1.dot(local_dir);
                let d2 = tri.v2.dot(local_dir);
                let mut best = tri.v0;
                let mut max_d = d0;
                if d1 > max_d {
                    max_d = d1;
                    best = tri.v1;
                }
                if d2 > max_d {
                    best = tri.v2;
                }
                pose.transform_point(best)
            }
            Self::Compound(children) => {
                if children.is_empty() {
                    return pose.position;
                }
                let mut max_d = -1e30_f32;
                let mut best_pt = pose.position;
                for child in children {
                    let child_pose = pose.compose(&child.local_pose);
                    let pt = child.shape.support_point(&child_pose, world_dir);
                    let d = pt.dot(world_dir);
                    if d > max_d {
                        max_d = d;
                        best_pt = pt;
                    }
                }
                best_pt
            }
            Self::StaticMesh(_) | Self::Heightfield(_) => pose.position,
        }
    }

    /// Extracts the supporting face (1-point, 2-vertex segment, or convex CCW polygon)
    /// in world space for the outward direction `world_dir`.
    ///
    /// Used by Sutherland-Hodgman polygon clipping to produce physically exact multi-point
    /// contact manifolds with individual per-point penetration depths and persistent Feature IDs.
    #[must_use]
    pub fn supporting_face(&self, pose: &Pose, world_dir: Vec3) -> SupportingFace {
        let mut face = SupportingFace::default();
        let Some(dir) = try_normalize_vec3(world_dir) else {
            return face;
        };
        let local_dir = pose.orientation.conjugate() * dir;

        match self {
            Self::Sphere { radius } => {
                face.face_id = 1;
                face.push(pose.position + dir * *radius);
            }
            Self::Box { half_extents: h } => {
                let ax = local_dir.x.abs();
                let ay = local_dir.y.abs();
                let az = local_dir.z.abs();
                let (verts, fid) = if ax >= ay && ax >= az {
                    if local_dir.x >= 0.0 {
                        (
                            [
                                Vec3::new(h.x, -h.y, -h.z),
                                Vec3::new(h.x, h.y, -h.z),
                                Vec3::new(h.x, h.y, h.z),
                                Vec3::new(h.x, -h.y, h.z),
                            ],
                            1u32,
                        )
                    } else {
                        (
                            [
                                Vec3::new(-h.x, -h.y, h.z),
                                Vec3::new(-h.x, h.y, h.z),
                                Vec3::new(-h.x, h.y, -h.z),
                                Vec3::new(-h.x, -h.y, -h.z),
                            ],
                            2u32,
                        )
                    }
                } else if ay >= az {
                    if local_dir.y >= 0.0 {
                        (
                            [
                                Vec3::new(-h.x, h.y, h.z),
                                Vec3::new(h.x, h.y, h.z),
                                Vec3::new(h.x, h.y, -h.z),
                                Vec3::new(-h.x, h.y, -h.z),
                            ],
                            3u32,
                        )
                    } else {
                        (
                            [
                                Vec3::new(-h.x, -h.y, -h.z),
                                Vec3::new(h.x, -h.y, -h.z),
                                Vec3::new(h.x, -h.y, h.z),
                                Vec3::new(-h.x, -h.y, h.z),
                            ],
                            4u32,
                        )
                    }
                } else if local_dir.z >= 0.0 {
                    (
                        [
                            Vec3::new(-h.x, -h.y, h.z),
                            Vec3::new(h.x, -h.y, h.z),
                            Vec3::new(h.x, h.y, h.z),
                            Vec3::new(-h.x, h.y, h.z),
                        ],
                        5u32,
                    )
                } else {
                    (
                        [
                            Vec3::new(h.x, -h.y, -h.z),
                            Vec3::new(-h.x, -h.y, -h.z),
                            Vec3::new(-h.x, h.y, -h.z),
                            Vec3::new(h.x, h.y, -h.z),
                        ],
                        6u32,
                    )
                };
                face.face_id = fid;
                for v in verts {
                    face.push(pose.transform_point(v));
                }
            }
            Self::Capsule { radius, height } => {
                let half_h = *height * 0.5;
                if local_dir.y.abs() < 0.25 && half_h > 1e-5 {
                    let radial = try_normalize_vec3(Vec3::new(local_dir.x, 0.0, local_dir.z))
                        .unwrap_or(Vec3::X);
                    face.face_id = 1;
                    face.push(pose.transform_point(Vec3::new(0.0, half_h, 0.0) + radial * *radius));
                    face.push(pose.transform_point(Vec3::new(0.0, -half_h, 0.0) + radial * *radius));
                } else {
                    face.face_id = if local_dir.y >= 0.0 { 2 } else { 3 };
                    face.push(self.support_point(pose, dir));
                }
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                if local_dir.y.abs() > FRAC_1_SQRT_2 {
                    let sign = if local_dir.y >= 0.0 { 1.0 } else { -1.0 };
                    let cap_y = sign * *half_height;
                    face.face_id = if sign > 0.0 { 1 } else { 2 };
                    const RING: usize = 8;
                    for k in 0..RING {
                        // CCW when viewed along outward cap normal (+Y or -Y).
                        let idx = if sign > 0.0 { RING - 1 - k } else { k };
                        let ang = (idx as f32 / RING as f32) * TAU;
                        face.push(pose.transform_point(Vec3::new(
                            ang.cos() * *radius,
                            cap_y,
                            ang.sin() * *radius,
                        )));
                    }
                } else {
                    let radial = try_normalize_vec3(Vec3::new(local_dir.x, 0.0, local_dir.z))
                        .unwrap_or(Vec3::X);
                    face.face_id = 3;
                    face.push(pose.transform_point(Vec3::new(
                        radial.x * *radius,
                        *half_height,
                        radial.z * *radius,
                    )));
                    face.push(pose.transform_point(Vec3::new(
                        radial.x * *radius,
                        -*half_height,
                        radial.z * *radius,
                    )));
                }
            }
            Self::Cone { radius, height } => {
                if local_dir.y < -0.5 {
                    let base_y = Self::cone_base_y(*height);
                    face.face_id = 1;
                    const RING: usize = 8;
                    for k in 0..RING {
                        let ang = (k as f32 / RING as f32) * TAU;
                        face.push(pose.transform_point(Vec3::new(
                            ang.cos() * *radius,
                            base_y,
                            ang.sin() * *radius,
                        )));
                    }
                } else if local_dir.y > 0.75 {
                    face.face_id = 2;
                    face.push(pose.transform_point(Vec3::new(0.0, Self::cone_apex_y(*height), 0.0)));
                } else {
                    let radial = try_normalize_vec3(Vec3::new(local_dir.x, 0.0, local_dir.z))
                        .unwrap_or(Vec3::X);
                    face.face_id = 3;
                    face.push(pose.transform_point(Vec3::new(
                        radial.x * *radius,
                        Self::cone_base_y(*height),
                        radial.z * *radius,
                    )));
                    face.push(pose.transform_point(Vec3::new(0.0, Self::cone_apex_y(*height), 0.0)));
                }
            }
            Self::Triangle(tri) => {
                let v0 = pose.transform_point(tri.v0);
                let v1 = pose.transform_point(tri.v1);
                let v2 = pose.transform_point(tri.v2);
                let tri_n = (v1 - v0).cross(v2 - v0);
                face.face_id = 1;
                if tri_n.dot(dir) >= 0.0 {
                    face.push(v0);
                    face.push(v1);
                    face.push(v2);
                } else {
                    face.push(v0);
                    face.push(v2);
                    face.push(v1);
                }
            }
            Self::ConvexHull { vertices } => {
                if vertices.is_empty() {
                    return face;
                }
                let mut max_proj = -1e30_f32;
                let mut min_proj = 1e30_f32;
                for &v in vertices {
                    let d = v.dot(local_dir);
                    max_proj = max_proj.max(d);
                    min_proj = min_proj.min(d);
                }
                let tol = ((max_proj - min_proj) * 0.01).clamp(1e-4, 0.015);
                let mut coplanar = Vec::new();
                for &v in vertices {
                    if v.dot(local_dir) >= max_proj - tol {
                        coplanar.push(pose.transform_point(v));
                    }
                }
                // Deterministic face_id from quantized local direction.
                let qx = (local_dir.x * 16.0).round() as i32;
                let qy = (local_dir.y * 16.0).round() as i32;
                let qz = (local_dir.z * 16.0).round() as i32;
                face.face_id = ((qx as u32).wrapping_mul(73_856_093)
                    ^ (qy as u32).wrapping_mul(19_349_663)
                    ^ (qz as u32).wrapping_mul(83_492_791))
                    .max(1);

                if coplanar.len() <= 2 {
                    for p in coplanar {
                        face.push(p);
                    }
                } else {
                    // Project onto 2D plane perpendicular to `dir` and compute CCW 2D convex hull.
                    let t1 = if dir.x.abs() >= 0.57735 {
                        Vec3::new(dir.y, -dir.x, 0.0).normalize()
                    } else {
                        Vec3::new(0.0, dir.z, -dir.y).normalize()
                    };
                    let t2 = dir.cross(t1);
                    let mut pts2: Vec<(f32, f32, Vec3)> = coplanar
                        .into_iter()
                        .map(|p| (p.dot(t1), p.dot(t2), p))
                        .collect();
                    pts2.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
                    let cross2 = |o: (f32, f32), a: (f32, f32), b: (f32, f32)| -> f32 {
                        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
                    };
                    let mut hull: Vec<(f32, f32, Vec3)> = Vec::with_capacity(pts2.len() * 2);
                    for &pt in &pts2 {
                        while hull.len() >= 2 {
                            let o = hull[hull.len() - 2];
                            let a = hull[hull.len() - 1];
                            if cross2((o.0, o.1), (a.0, a.1), (pt.0, pt.1)) <= 1e-6 {
                                hull.pop();
                            } else {
                                break;
                            }
                        }
                        hull.push(pt);
                    }
                    let lower_len = hull.len();
                    for &pt in pts2.iter().rev().skip(1) {
                        while hull.len() > lower_len {
                            let o = hull[hull.len() - 2];
                            let a = hull[hull.len() - 1];
                            if cross2((o.0, o.1), (a.0, a.1), (pt.0, pt.1)) <= 1e-6 {
                                hull.pop();
                            } else {
                                break;
                            }
                        }
                        hull.push(pt);
                    }
                    if hull.len() > 1 {
                        hull.pop();
                    }
                    for (_, _, wp) in hull.into_iter().take(MAX_SUPPORTING_FACE_VERTS) {
                        face.push(wp);
                    }
                }
            }
            Self::Compound(_) | Self::StaticMesh(_) | Self::Heightfield(_) => {
                face.face_id = 1;
                face.push(self.support_point(pose, dir));
            }
        }
        face
    }
}

fn compute_compound_inertia(children: &[CompoundChild], total_mass: f32) -> Mat3 {
    if children.is_empty() || total_mass <= 0.0 {
        return Mat3::IDENTITY;
    }

    let mut total_vol = 0.0_f32;
    let mut volumes = Vec::with_capacity(children.len());
    for child in children {
        let vol = child.shape.volume_estimate();
        volumes.push(vol);
        total_vol += vol;
    }

    let mut total_i = Mat3::ZERO;
    for (i, child) in children.iter().enumerate() {
        let m_i = if total_vol > 1e-8 {
            total_mass * (volumes[i] / total_vol)
        } else {
            total_mass / (children.len() as f32)
        };
        let i_local = child.shape.compute_inertia_tensor(m_i);
        let r = child.local_pose.orientation_matrix();
        let i_rot = r * i_local * r.transpose();

        // Parallel Axis Theorem relative to the body's local origin Vec3::ZERO.
        let d = child.local_pose.position;
        let parallel_axis = Mat3::from_cols(
            Vec3::new(
                m_i * (d.y * d.y + d.z * d.z),
                -m_i * d.x * d.y,
                -m_i * d.x * d.z,
            ),
            Vec3::new(
                -m_i * d.x * d.y,
                m_i * (d.x * d.x + d.z * d.z),
                -m_i * d.y * d.z,
            ),
            Vec3::new(
                -m_i * d.x * d.z,
                -m_i * d.y * d.z,
                m_i * (d.x * d.x + d.y * d.y),
            ),
        );
        total_i += i_rot + parallel_axis;
    }
    total_i
}
