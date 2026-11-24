use crate::ray::Ray;
use baryon_core::Pose;
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Default for Aabb {
    fn default() -> Self {
        Self {
            min: Vec3::ZERO,
            max: Vec3::ZERO,
        }
    }
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: Vec3::splat(1e10),
        max: Vec3::splat(-1e10),
    };

    #[inline]
    #[must_use]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    #[inline]
    #[must_use]
    pub fn intersects(&self, other: &Self) -> bool {
        self.max.x >= other.min.x
            && self.min.x <= other.max.x
            && self.max.y >= other.min.y
            && self.min.y <= other.max.y
            && self.max.z >= other.min.z
            && self.min.z <= other.max.z
    }

    #[inline]
    #[must_use]
    pub fn contains(&self, other: &Self) -> bool {
        self.min.x <= other.min.x
            && self.max.x >= other.max.x
            && self.min.y <= other.min.y
            && self.max.y >= other.max.y
            && self.min.z <= other.min.z
            && self.max.z >= other.max.z
    }

    #[inline]
    pub fn merge(&mut self, other: &Self) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    #[inline]
    #[must_use]
    pub fn merged(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[inline]
    #[must_use]
    pub fn expanded(&self, margin: Vec3) -> Self {
        Self {
            min: self.min - margin,
            max: self.max + margin,
        }
    }

    #[inline]
    #[must_use]
    pub fn surface_area(&self) -> f32 {
        let d = self.max - self.min;
        2.0 * (d.x * d.y + d.y * d.z + d.x * d.z)
    }

    #[inline]
    #[must_use]
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    #[inline]
    #[must_use]
    pub fn half_extents(&self) -> Vec3 {
        (self.max - self.min) * 0.5
    }

    #[must_use]
    pub fn transform_by_pose(&self, pose: &Pose) -> Self {
        let center = self.center();
        let extents = self.half_extents();
        let x_axis = pose.orientation * Vec3::X;
        let y_axis = pose.orientation * Vec3::Y;
        let z_axis = pose.orientation * Vec3::Z;
        let rot_ext = Vec3::new(
            x_axis.x.abs() * extents.x + y_axis.x.abs() * extents.y + z_axis.x.abs() * extents.z,
            x_axis.y.abs() * extents.x + y_axis.y.abs() * extents.y + z_axis.y.abs() * extents.z,
            x_axis.z.abs() * extents.x + y_axis.z.abs() * extents.y + z_axis.z.abs() * extents.z,
        );
        let world_center = pose.transform_point(center);
        Self::new(world_center - rot_ext, world_center + rot_ext)
    }

    /// IEEE-safe slab ray intersection test returning entry distance if hit within `ray.max_distance`.
    #[must_use]
    pub fn test_ray(&self, ray: &Ray) -> Option<f32> {
        let mut tmin = 0.0_f32;
        let mut tmax = ray.max_distance;

        for axis in 0..3 {
            let orig = ray.origin[axis];
            let dir = ray.direction[axis];
            let bmin = self.min[axis];
            let bmax = self.max[axis];

            if dir.abs() < 1e-12 {
                if orig < bmin || orig > bmax {
                    return None;
                }
            } else {
                let inv = 1.0 / dir;
                let mut t1 = (bmin - orig) * inv;
                let mut t2 = (bmax - orig) * inv;
                if t1 > t2 {
                    core::mem::swap(&mut t1, &mut t2);
                }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax {
                    return None;
                }
            }
        }

        if tmax < 0.0 || tmin > ray.max_distance {
            None
        } else {
            Some(tmin)
        }
    }
}
