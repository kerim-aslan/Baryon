use glam::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Normalizes a `Vec3` safely, returning `None` if zero-length or non-finite.
#[inline]
#[must_use]
pub fn try_normalize_vec3(v: Vec3) -> Option<Vec3> {
    if !v.is_finite() {
        return None;
    }
    let len_sq = v.length_squared();
    if len_sq > 1e-12 && len_sq.is_finite() {
        Some(v * len_sq.sqrt().recip())
    } else {
        None
    }
}

/// Normalizes a `Quat` safely, returning `None` if near-zero or non-finite.
#[inline]
#[must_use]
pub fn try_normalize_quat(q: Quat) -> Option<Quat> {
    if !q.is_finite() {
        return None;
    }
    let len_sq = q.length_squared();
    if len_sq > 1e-12 && len_sq.is_finite() {
        Some(q * len_sq.sqrt().recip())
    } else {
        None
    }
}

/// Divides a `Vec3` by a scalar safely, returning `None` on zero or non-finite input.
#[inline]
#[must_use]
pub fn safe_div_vec3(v: Vec3, s: f32) -> Option<Vec3> {
    if !v.is_finite() || !s.is_finite() || s.abs() <= 1e-12 {
        return None;
    }
    let res = v / s;
    res.is_finite().then_some(res)
}

/// Inverts a `Mat3` safely, returning `None` if singular or non-finite.
#[inline]
#[must_use]
pub fn try_inverse_mat3(m: Mat3) -> Option<Mat3> {
    if !m.is_finite() {
        return None;
    }
    let det = m.determinant();
    if !det.is_finite() || det.abs() <= 1e-10 {
        return None;
    }
    let inv = m.inverse();
    inv.is_finite().then_some(inv)
}

/// Rigid-body 3D transform (translation + unit quaternion orientation).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pose {
    pub position: Vec3,
    pub orientation: Quat,
}

impl Default for Pose {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Pose {
    pub const IDENTITY: Self = Self {
        position: Vec3::ZERO,
        orientation: Quat::IDENTITY,
    };

    #[inline]
    #[must_use]
    pub fn new(position: Vec3, orientation: Quat) -> Self {
        Self {
            position,
            orientation: try_normalize_quat(orientation).unwrap_or(Quat::IDENTITY),
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_position(position: Vec3) -> Self {
        Self {
            position,
            orientation: Quat::IDENTITY,
        }
    }

    #[inline]
    #[must_use]
    pub fn transform_point(&self, local_point: Vec3) -> Vec3 {
        self.position + (self.orientation * local_point)
    }

    #[inline]
    #[must_use]
    pub fn inverse_transform_point(&self, world_point: Vec3) -> Vec3 {
        self.orientation.conjugate() * (world_point - self.position)
    }

    #[inline]
    #[must_use]
    pub fn compose(&self, child: &Self) -> Self {
        Self {
            position: self.transform_point(child.position),
            orientation: (self.orientation * child.orientation).normalize(),
        }
    }

    #[inline]
    #[must_use]
    pub fn try_inverse(&self) -> Option<Self> {
        let q_norm = try_normalize_quat(self.orientation)?;
        let inv_q = q_norm.conjugate();
        let inv_pos = inv_q * (-self.position);
        inv_pos.is_finite().then_some(Self {
            position: inv_pos,
            orientation: inv_q,
        })
    }

    #[inline]
    #[must_use]
    pub fn orientation_matrix(&self) -> Mat3 {
        Mat3::from_quat(try_normalize_quat(self.orientation).unwrap_or(Quat::IDENTITY))
    }

    #[inline]
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.position.is_finite() && self.orientation.is_finite()
    }
}
