use crate::body::BodyRecord;
use crate::joint::{Joint, JointBreakEvent};
use baryon_collision::ContactManifold;
use baryon_core::{
    integrate_quat_delta, try_inverse_mat3, BodyHandle, BodyPairKey, BodyState, BodyType,
    JointHandle, LockAxis, MassProps, Material, Motion, PhysicsConstants, Pose,
};
use glam::{Mat3, Vec3};

pub(super) const WARM_START_JOINT_FACTOR: f32 = 0.95;
pub(super) const WARM_START_CONTACT_FACTOR: f32 = 1.0;
pub(super) const WARM_START_TANGENT_FACTOR: f32 = 0.95;

#[derive(Debug, Clone)]
pub(super) struct SolverBody {
    pub(super) handle: BodyHandle,
    pub(super) pose: Pose,
    pub(super) linear_velocity: Vec3,
    pub(super) angular_velocity: Vec3,
    pub(super) inv_mass_vec: Vec3,
    pub(super) mass_props: MassProps,
    pub(super) inv_inertia: Mat3,
    pub(super) friction: f32,
    pub(super) restitution: f32,
    pub(super) rolling_friction: f32,
    pub(super) locked_axes: LockAxis,
    pub(super) is_dynamic: bool,
}

impl SolverBody {
    pub(super) fn from_record(handle: BodyHandle, rec: &BodyRecord) -> Self {
        Self::from_components(
            handle,
            &rec.pose,
            &rec.motion,
            &rec.mass_props,
            &rec.material,
            &rec.state,
        )
    }

    pub(super) fn from_components(
        handle: BodyHandle,
        pose: &Pose,
        motion: &Motion,
        mass_props_in: &MassProps,
        material: &Material,
        state: &BodyState,
    ) -> Self {
        let is_dynamic = state.body_type == BodyType::Dynamic && !state.is_sleeping;
        let inv_m = if is_dynamic {
            mass_props_in.inverse_mass
        } else {
            0.0
        };
        let inv_mass_vec = compute_inv_mass_vec(inv_m, state.locked_axes);
        let mut mass_props = *mass_props_in;
        let inv_inertia = if is_dynamic {
            mass_props.update_world_inertia(
                pose.orientation,
                BodyType::Dynamic,
                state.locked_axes,
            );
            mass_props.inverse_inertia_tensor
        } else {
            mass_props.inverse_inertia_tensor = Mat3::ZERO;
            Mat3::ZERO
        };
        Self {
            handle,
            pose: *pose,
            linear_velocity: motion.linear_velocity,
            angular_velocity: motion.angular_velocity,
            inv_mass_vec,
            mass_props,
            inv_inertia,
            friction: material.friction,
            restitution: material.restitution,
            rolling_friction: material.rolling_friction,
            locked_axes: state.locked_axes,
            is_dynamic,
        }
    }

    #[inline]
    pub(super) fn apply_vel(&mut self, lin_imp: Vec3, ang_imp: Vec3) {
        apply_vel_raw(
            &mut self.linear_velocity,
            &mut self.angular_velocity,
            self.inv_mass_vec,
            self.inv_inertia,
            self.is_dynamic,
            lin_imp,
            ang_imp,
        );
    }

    #[inline]
    pub(super) fn apply_ngs(&mut self, lin_imp: Vec3, ang_imp: Vec3) {
        apply_ngs_raw(
            &mut self.pose,
            &mut self.inv_inertia,
            self.inv_mass_vec,
            &self.mass_props,
            self.locked_axes,
            self.is_dynamic,
            lin_imp,
            ang_imp,
        );
        if self.is_dynamic {
            self.mass_props.inverse_inertia_tensor = self.inv_inertia;
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct VelPair {
    pub(super) va: Vec3,
    pub(super) wa: Vec3,
    pub(super) vb: Vec3,
    pub(super) wb: Vec3,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct NgsPair {
    pub(super) pose_a: Pose,
    pub(super) inv_i_a: Mat3,
    pub(super) pose_b: Pose,
    pub(super) inv_i_b: Mat3,
}

impl Default for NgsPair {
    fn default() -> Self {
        Self {
            pose_a: Pose::IDENTITY,
            inv_i_a: Mat3::ZERO,
            pose_b: Pose::IDENTITY,
            inv_i_b: Mat3::ZERO,
        }
    }
}

#[inline]
pub(super) fn apply_vel_raw(
    lin_vel: &mut Vec3,
    ang_vel: &mut Vec3,
    inv_mass_vec: Vec3,
    inv_inertia: Mat3,
    is_dynamic: bool,
    lin_imp: Vec3,
    ang_imp: Vec3,
) {
    if is_dynamic {
        *lin_vel += apply_dir_impulse(lin_imp, inv_mass_vec);
        *ang_vel += inv_inertia * ang_imp;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_ngs_raw(
    pose: &mut Pose,
    inv_inertia: &mut Mat3,
    inv_mass_vec: Vec3,
    mass_props: &MassProps,
    locked_axes: LockAxis,
    is_dynamic: bool,
    lin_imp: Vec3,
    ang_imp: Vec3,
) {
    if !is_dynamic {
        return;
    }
    let mut dp = apply_dir_impulse(lin_imp, inv_mass_vec);
    let dp_len_sq = dp.length_squared();
    let max_lin = PhysicsConstants::MAX_LINEAR_CORRECTION;
    if dp_len_sq > max_lin * max_lin {
        dp *= max_lin / dp_len_sq.sqrt();
    }
    pose.position += dp;

    let mut dtheta = *inv_inertia * ang_imp;
    let dth_sq = dtheta.length_squared();
    let max_ang = PhysicsConstants::MAX_ANGULAR_CORRECTION;
    if dth_sq > max_ang * max_ang {
        dtheta *= max_ang / dth_sq.sqrt();
    }
    if dth_sq > 1e-24 {
        pose.orientation = integrate_quat_delta(pose.orientation, dtheta);
        let mut mp = *mass_props;
        mp.update_world_inertia(pose.orientation, BodyType::Dynamic, locked_axes);
        *inv_inertia = mp.inverse_inertia_tensor;
    }
}

#[inline]
fn compute_inv_mass_vec(inv_mass: f32, locked: LockAxis) -> Vec3 {
    Vec3::new(
        if locked.contains(LockAxis::LINEAR_X) {
            0.0
        } else {
            inv_mass
        },
        if locked.contains(LockAxis::LINEAR_Y) {
            0.0
        } else {
            inv_mass
        },
        if locked.contains(LockAxis::LINEAR_Z) {
            0.0
        } else {
            inv_mass
        },
    )
}

#[inline]
pub(super) fn dir_inv_mass(inv_mass_vec: Vec3, dir: Vec3) -> f32 {
    dir.x * dir.x * inv_mass_vec.x
        + dir.y * dir.y * inv_mass_vec.y
        + dir.z * dir.z * inv_mass_vec.z
}

#[inline]
pub(super) fn apply_dir_impulse(impulse: Vec3, inv_mass_vec: Vec3) -> Vec3 {
    impulse * inv_mass_vec
}

#[inline]
pub(super) fn pair_mut<T>(slice: &mut [T], a: usize, b: usize) -> Option<(&mut T, &mut T)> {
    if a == b || a >= slice.len() || b >= slice.len() {
        return None;
    }
    if a < b {
        let (left, right) = slice.split_at_mut(b);
        Some((&mut left[a], &mut right[0]))
    } else {
        let (left, right) = slice.split_at_mut(a);
        Some((&mut right[0], &mut left[b]))
    }
}

/// Solves symmetric 3x3 linear system `K * x = rhs`, gracefully handling rank-deficient
/// systems caused by `LockAxis` (e.g. `Lock2D`) by projecting onto active diagonal axes.
#[inline]
pub(super) fn solve_sym3(k: Mat3, rhs: Vec3) -> Vec3 {
    if let Some(inv_k) = try_inverse_mat3(k) {
        return inv_k * rhs;
    }
    let m = [
        [k.x_axis.x, k.y_axis.x, k.z_axis.x],
        [k.x_axis.y, k.y_axis.y, k.z_axis.y],
        [k.x_axis.z, k.y_axis.z, k.z_axis.z],
    ];
    let active = [m[0][0] > 1e-8, m[1][1] > 1e-8, m[2][2] > 1e-8];
    let active_idx: Vec<usize> = (0..3).filter(|&i| active[i]).collect();
    let mut out = [0.0_f32; 3];
    if active_idx.len() == 2 {
        let (i, j) = (active_idx[0], active_idx[1]);
        let a = m[i][i];
        let b = m[i][j];
        let d = m[j][j];
        let det = a * d - b * b;
        if det > 1e-10 * a * d {
            let inv_det = 1.0 / det;
            out[i] = (d * rhs[i] - b * rhs[j]) * inv_det;
            out[j] = (-b * rhs[i] + a * rhs[j]) * inv_det;
            return Vec3::from_array(out);
        }
    }
    for i in active_idx {
        if m[i][i] > 1e-8 {
            out[i] = rhs[i] / m[i][i];
        }
    }
    Vec3::from_array(out)
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PrecomputedPoint {
    pub(super) r_a: Vec3,
    pub(super) r_b: Vec3,
    pub(super) normal_mass: f32,
    pub(super) tangent_mass1: f32,
    pub(super) tangent_mass2: f32,
    pub(super) velocity_bias: f32,
    pub(super) normal_impulse: f32,
    pub(super) tangent_impulse1: f32,
    pub(super) tangent_impulse2: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Block2x2 {
    pub(super) valid: bool,
    pub(super) k00: f32,
    pub(super) k11: f32,
    pub(super) k01: f32,
    m00: f32,
    m11: f32,
    m01: f32,
}

impl Block2x2 {
    pub(super) fn from_raw(k00: f32, k11: f32, k01: f32) -> Self {
        const MAX_CONDITION: f32 = 1000.0;
        let det = k00 * k11 - k01 * k01;
        if k00 > 1e-7 && k11 > 1e-7 && det > 1e-10 && (k00 * k00) < MAX_CONDITION * det {
            let inv_det = 1.0 / det;
            Self {
                valid: true,
                k00,
                k11,
                k01,
                m00: k11 * inv_det,
                m11: k00 * inv_det,
                m01: -k01 * inv_det,
            }
        } else {
            Self::default()
        }
    }

    pub(super) fn from_contact_pair_inertias(
        inv_i_a: Mat3,
        inv_i_b: Mat3,
        normal: Vec3,
        eff_inv_mass_n: f32,
        pair0: (Vec3, Vec3),
        pair1: (Vec3, Vec3),
    ) -> Self {
        let (r_a0, r_b0) = pair0;
        let (r_a1, r_b1) = pair1;
        let ra0_n = r_a0.cross(normal);
        let rb0_n = r_b0.cross(normal);
        let ra1_n = r_a1.cross(normal);
        let rb1_n = r_b1.cross(normal);

        let k00 = eff_inv_mass_n
            + (inv_i_a * ra0_n).dot(ra0_n)
            + (inv_i_b * rb0_n).dot(rb0_n);
        let k11 = eff_inv_mass_n
            + (inv_i_a * ra1_n).dot(ra1_n)
            + (inv_i_b * rb1_n).dot(rb1_n);
        let k01 = eff_inv_mass_n
            + (inv_i_a * ra0_n).dot(ra1_n)
            + (inv_i_b * rb0_n).dot(rb1_n);
        Self::from_raw(k00, k11, k01)
    }

    pub(super) fn from_contact_pair(
        ba: &SolverBody,
        bb: &SolverBody,
        normal: Vec3,
        eff_inv_mass_n: f32,
        pair0: (Vec3, Vec3),
        pair1: (Vec3, Vec3),
    ) -> Self {
        Self::from_contact_pair_inertias(
            ba.inv_inertia,
            bb.inv_inertia,
            normal,
            eff_inv_mass_n,
            pair0,
            pair1,
        )
    }

    /// Exact 2x2 LCP solver: finds `x >= 0` minimizing `0.5 x^T K x + b^T x`
    /// where `K * x + b >= 0` and `x^T (K * x + b) = 0`.
    #[inline]
    pub(super) fn solve_lcp(&self, b0: f32, b1: f32) -> (f32, f32) {
        let x0 = -(self.m00 * b0 + self.m01 * b1);
        let x1 = -(self.m01 * b0 + self.m11 * b1);
        if x0 >= 0.0 && x1 >= 0.0 {
            return (x0, x1);
        }

        let x1_c2 = -b1 / self.k11;
        if x1_c2 >= 0.0 && (self.k01 * x1_c2 + b0) >= 0.0 {
            return (0.0, x1_c2);
        }

        let x0_c3 = -b0 / self.k00;
        if x0_c3 >= 0.0 && (self.k01 * x0_c3 + b1) >= 0.0 {
            return (x0_c3, 0.0);
        }

        (0.0, 0.0)
    }

    /// Exact unconstrained 2x2 linear solve `K * x = rhs`.
    #[inline]
    pub(super) fn solve_linear(&self, rhs0: f32, rhs1: f32) -> (f32, f32) {
        if self.valid {
            (
                self.m00 * rhs0 + self.m01 * rhs1,
                self.m01 * rhs0 + self.m11 * rhs1,
            )
        } else {
            (
                if self.k00 > 1e-7 { rhs0 / self.k00 } else { 0.0 },
                if self.k11 > 1e-7 { rhs1 / self.k11 } else { 0.0 },
            )
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct PrecomputedManifold {
    pub(super) idx_a: usize,
    pub(super) idx_b: usize,
    pub(super) normal: Vec3,
    pub(super) tangent1: Vec3,
    pub(super) tangent2: Vec3,
    pub(super) friction: f32,
    pub(super) rolling_friction: f32,
    pub(super) tangent_velocity: Vec3,
    pub(super) rolling_impulse: Vec3,
    pub(super) contact_count: usize,
    pub(super) points: [PrecomputedPoint; 4],
    pub(super) block_01: Block2x2,
    pub(super) block_23: Block2x2,
}

#[derive(Debug, Clone)]
pub(super) struct IslandWork {
    pub(super) bodies: Vec<SolverBody>,
    pub(super) manifolds: Vec<(BodyPairKey, ContactManifold)>,
    pub(super) manifold_indices: Vec<(usize, usize)>,
    pub(super) joints: Vec<(JointHandle, Joint)>,
    pub(super) joint_indices: Vec<(usize, usize)>,
    pub(super) broken_events: Vec<JointBreakEvent>,
}

#[derive(Default)]
pub(super) struct PcgScratch {
    pub(super) lam_vec: Vec<Vec3>,
    pub(super) res_vec: Vec<Vec3>,
    pub(super) z_vec: Vec<Vec3>,
    pub(super) p_vec: Vec<Vec3>,
    pub(super) q_vec: Vec<Vec3>,
    pub(super) lam_s: Vec<f32>,
    pub(super) res_s: Vec<f32>,
    pub(super) z_s: Vec<f32>,
    pub(super) p_s: Vec<f32>,
    pub(super) q_s: Vec<f32>,
    pub(super) f_acc: Vec<Vec3>,
    pub(super) tau_acc: Vec<Vec3>,
    pub(super) dv: Vec<Vec3>,
    pub(super) dw: Vec<Vec3>,
}
