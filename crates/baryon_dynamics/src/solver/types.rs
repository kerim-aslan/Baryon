// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::coloring::{ColorBuckets, ColoringScratch};
use super::contact::{
	ContactBatch4Pool, ContactBatch8Pool, NgsBatch4, NgsBatch8,
};
#[cfg(feature = "parallel")]
use super::contact::NgsManifold;
use super::joints::{ConeTwistBatch4Pool, PrecomputedJoint};
use crate::events::JointBreakEvent;
use crate::joint::Joint;
use baryon_core::{BodyHandle, BodyState, BodyType, JointHandle, LockAxis, MassPropsCold, MassPropsHot, Material, MotionHot, PhysicsConstants};
use baryon_math::{Mat3, Pose, Quat, SymMat3, Vec3, integrate_quat_delta};
use bumpalo::Bump;
use baryon_math::hint::unlikely;
#[cfg(feature = "parallel")]
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use rustc_hash::FxHashMap;
use std::sync::{Mutex, PoisonError};

pub(super) const WARM_START_JOINT_FACTOR: f32 = 0.95;
pub(super) const WARM_START_CONTACT_FACTOR: f32 = 1.0;
pub(super) const WARM_START_TANGENT_FACTOR: f32 = 0.95;

/// Detailed per-step breakdown of constraint solver phases and graph-coloring buckets.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SolverProfile {
	/// Time spent building and partitioning island work buffers (ms).
	pub prepare_ms: f64,
	/// Time spent in deterministic greedy graph coloring across velocity and NGS passes (ms).
	pub coloring_ms: f64,
	/// Time spent solving velocity constraints including coloring and warm-starting (ms).
	pub velocity_solve_ms: f64,
	/// Time spent writing solved velocities and contact impulses back to world storage (ms).
	pub velocity_writeback_ms: f64,
	/// Time spent solving post-integration NGS/PCG position constraints (ms).
	pub ngs_solve_ms: f64,
	/// Time spent writing projected poses and world inertias back to world storage (ms).
	pub ngs_writeback_ms: f64,
	/// Sum of contact and joint color bucket counts across active colored islands in the velocity pass.
	pub velocity_color_buckets: usize,
	/// Sum of contact and joint color bucket counts across active colored islands in the NGS pass.
	pub ngs_color_buckets: usize,
	/// Number of active islands that used graph coloring during the step.
	pub colored_islands: usize,
}

/// Hot 24-byte velocity pair mutated during velocity solver iterations.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SolverVel {
	pub(super) linear: Vec3,
	pub(super) angular: Vec3,
}

impl SolverVel {
	#[inline]
	#[must_use]
	pub(super) const fn from_motion_hot(motion_hot: &MotionHot) -> Self {
		Self {
			linear: motion_hot.linear_velocity,
			angular: motion_hot.angular_velocity,
		}
	}
}

/// Cold/static per-step solver body state (96B with 24B `SymMat3` inertia).
#[derive(Debug, Clone)]
pub(super) struct SolverBody {
	#[allow(dead_code)]
	pub(super) handle: BodyHandle,
	pub(super) pose: Pose,
	pub(super) inv_mass_vec: Vec3,
	pub(super) inv_inertia: SymMat3,
	pub(super) friction: f32,
	pub(super) restitution: f32,
	pub(super) rolling_friction: f32,
	pub(super) locked_axes: LockAxis,
	pub(super) is_dynamic: bool,
}

impl SolverBody {
	#[inline]
	pub(super) fn from_hot(
		handle: BodyHandle,
		pose: &Pose,
		mass_hot: &MassPropsHot,
		material: &Material,
		state: &BodyState,
	) -> Self {
		let is_dynamic = state.body_type == BodyType::Dynamic && !state.is_sleeping();
		let inv_m = if is_dynamic { mass_hot.inverse_mass } else { 0.0 };
		let inv_mass_vec = compute_inv_mass_vec(inv_m, state.locked_axes);
		let inv_inertia = if is_dynamic {
			mass_hot.inverse_inertia_tensor
		} else {
			SymMat3::ZERO
		};
		Self {
			handle,
			pose: *pose,
			inv_mass_vec,
			inv_inertia,
			friction: material.friction,
			restitution: material.restitution,
			rolling_friction: material.rolling_friction,
			locked_axes: state.locked_axes,
			is_dynamic,
		}
	}

	#[inline]
	pub(super) fn apply_ngs(&mut self, mass_cold: &MassPropsCold, lin_imp: Vec3, ang_imp: Vec3) {
		apply_ngs_raw(
			&mut self.pose,
			&mut self.inv_inertia,
			self.inv_mass_vec,
			mass_cold,
			self.locked_axes,
			self.is_dynamic,
			lin_imp,
			ang_imp,
		);
	}
}

#[cfg(feature = "parallel")]
#[inline]
fn pack_f32_pair(a: f32, b: f32) -> u64 {
	u64::from(a.to_bits()) | (u64::from(b.to_bits()) << 32)
}

#[cfg(feature = "parallel")]
#[inline]
fn unpack_f32_pair(v: u64) -> (f32, f32) {
	(f32::from_bits(v as u32), f32::from_bits((v >> 32) as u32))
}

#[cfg(feature = "parallel")]
#[repr(align(64))]
#[derive(Debug, Default)]
pub(super) struct AtomicSolverVel {
	vals: [AtomicU64; 3],
}

#[cfg(feature = "parallel")]
impl AtomicSolverVel {
	#[inline]
	pub(super) fn load(&self) -> (Vec3, Vec3) {
		let (vx, vy) = unpack_f32_pair(self.vals[0].load(Ordering::Relaxed));
		let (vz, wx) = unpack_f32_pair(self.vals[1].load(Ordering::Relaxed));
		let (wy, wz) = unpack_f32_pair(self.vals[2].load(Ordering::Relaxed));
		(Vec3::new(vx, vy, vz), Vec3::new(wx, wy, wz))
	}

	#[inline]
	pub(super) fn store(&self, lin: Vec3, ang: Vec3) {
		self.vals[0].store(pack_f32_pair(lin.x, lin.y), Ordering::Relaxed);
		self.vals[1].store(pack_f32_pair(lin.z, ang.x), Ordering::Relaxed);
		self.vals[2].store(pack_f32_pair(ang.y, ang.z), Ordering::Relaxed);
	}

	#[inline]
	pub(super) fn load_mut(&mut self) -> (Vec3, Vec3) {
		let (vx, vy) = unpack_f32_pair(*self.vals[0].get_mut());
		let (vz, wx) = unpack_f32_pair(*self.vals[1].get_mut());
		let (wy, wz) = unpack_f32_pair(*self.vals[2].get_mut());
		(Vec3::new(vx, vy, vz), Vec3::new(wx, wy, wz))
	}

	#[inline]
	pub(super) fn store_mut(&mut self, lin: Vec3, ang: Vec3) {
		*self.vals[0].get_mut() = pack_f32_pair(lin.x, lin.y);
		*self.vals[1].get_mut() = pack_f32_pair(lin.z, ang.x);
		*self.vals[2].get_mut() = pack_f32_pair(ang.y, ang.z);
	}
}

#[cfg(feature = "parallel")]
#[repr(align(64))]
#[derive(Debug, Default)]
pub(super) struct AtomicSolverPose {
	vals: [AtomicU64; 4],
}

#[cfg(feature = "parallel")]
impl AtomicSolverPose {
	#[inline]
	pub(super) fn load(&self) -> Pose {
		let (px, py) = unpack_f32_pair(self.vals[0].load(Ordering::Relaxed));
		let (pz, ox) = unpack_f32_pair(self.vals[1].load(Ordering::Relaxed));
		let (oy, oz) = unpack_f32_pair(self.vals[2].load(Ordering::Relaxed));
		let (ow, _) = unpack_f32_pair(self.vals[3].load(Ordering::Relaxed));
		Pose {
			position: Vec3::new(px, py, pz),
			orientation: Quat::from_xyzw(ox, oy, oz, ow),
		}
	}

	#[inline]
	pub(super) fn store(&self, pose: Pose) {
		self.vals[0].store(pack_f32_pair(pose.position.x, pose.position.y), Ordering::Relaxed);
		self.vals[1].store(pack_f32_pair(pose.position.z, pose.orientation.x), Ordering::Relaxed);
		self.vals[2].store(pack_f32_pair(pose.orientation.y, pose.orientation.z), Ordering::Relaxed);
		self.vals[3].store(pack_f32_pair(pose.orientation.w, 0.0), Ordering::Relaxed);
	}

	#[inline]
	pub(super) fn store_mut(&mut self, pose: Pose) {
		*self.vals[0].get_mut() = pack_f32_pair(pose.position.x, pose.position.y);
		*self.vals[1].get_mut() = pack_f32_pair(pose.position.z, pose.orientation.x);
		*self.vals[2].get_mut() = pack_f32_pair(pose.orientation.y, pose.orientation.z);
		*self.vals[3].get_mut() = pack_f32_pair(pose.orientation.w, 0.0);
	}
}

#[cfg(feature = "parallel")]
#[repr(align(64))]
#[derive(Debug, Default)]
pub(super) struct AtomicSolverInvInertia {
	vals: [AtomicU64; 3],
}

#[cfg(feature = "parallel")]
impl AtomicSolverInvInertia {
	#[inline]
	pub(super) fn load(&self) -> SymMat3 {
		let (xx, yy) = unpack_f32_pair(self.vals[0].load(Ordering::Relaxed));
		let (zz, xy) = unpack_f32_pair(self.vals[1].load(Ordering::Relaxed));
		let (xz, yz) = unpack_f32_pair(self.vals[2].load(Ordering::Relaxed));
		SymMat3 { xx, yy, zz, xy, xz, yz }
	}

	#[inline]
	pub(super) fn store(&self, m: SymMat3) {
		self.vals[0].store(pack_f32_pair(m.xx, m.yy), Ordering::Relaxed);
		self.vals[1].store(pack_f32_pair(m.zz, m.xy), Ordering::Relaxed);
		self.vals[2].store(pack_f32_pair(m.xz, m.yz), Ordering::Relaxed);
	}
}

#[cfg(feature = "parallel")]
#[repr(align(64))]
struct CachePadded<T>(T);

#[cfg(feature = "parallel")]
pub(super) struct SpinBarrier {
	arrived: CachePadded<AtomicUsize>,
	phase: CachePadded<AtomicUsize>,
	total: usize,
}

#[cfg(feature = "parallel")]
impl SpinBarrier {
	#[inline]
	pub(super) fn new(total: usize) -> Self {
		Self {
			arrived: CachePadded(AtomicUsize::new(0)),
			phase: CachePadded(AtomicUsize::new(0)),
			total,
		}
	}

	#[inline]
	pub(super) fn wait(&self) {
		let cur_phase = self.phase.0.load(Ordering::Acquire);
		if self.arrived.0.fetch_add(1, Ordering::AcqRel) + 1 == self.total {
			self.arrived.0.store(0, Ordering::Release);
			self.phase.0.store(cur_phase.wrapping_add(1), Ordering::Release);
		} else {
			let mut spins = 0u32;
			while self.phase.0.load(Ordering::Acquire) == cur_phase {
				core::hint::spin_loop();
				spins = spins.wrapping_add(1);
				if (spins & 31) == 0 {
					std::thread::yield_now();
				}
			}
		}
	}
}

#[cfg(feature = "parallel")]
#[derive(Debug, Clone, Copy)]
pub(super) struct NgsPair {
	pub(super) pose_a: Pose,
	pub(super) inv_i_a: SymMat3,
	pub(super) pose_b: Pose,
	pub(super) inv_i_b: SymMat3,
}

#[cfg(feature = "parallel")]
impl Default for NgsPair {
	fn default() -> Self {
		Self {
			pose_a: Pose::IDENTITY,
			inv_i_a: SymMat3::ZERO,
			pose_b: Pose::IDENTITY,
			inv_i_b: SymMat3::ZERO,
		}
	}
}

#[inline]
pub(super) fn apply_vel_raw(
	lin_vel: &mut Vec3,
	ang_vel: &mut Vec3,
	inv_mass_vec: Vec3,
	inv_inertia: SymMat3,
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
	inv_inertia: &mut SymMat3,
	inv_mass_vec: Vec3,
	mass_cold: &MassPropsCold,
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
	if unlikely(dp_len_sq > max_lin * max_lin) {
		dp *= max_lin / dp_len_sq.sqrt();
	}
	pose.position += dp;

	let mut dtheta = *inv_inertia * ang_imp;
	let dth_sq = dtheta.length_squared();
	let max_ang = PhysicsConstants::MAX_ANGULAR_CORRECTION;
	if unlikely(dth_sq > max_ang * max_ang) {
		dtheta *= max_ang / dth_sq.sqrt();
	}
	if dth_sq > 1e-24 {
		pose.orientation = integrate_quat_delta(pose.orientation, dtheta);
		*inv_inertia = mass_cold.compute_world_inertia(pose.orientation, BodyType::Dynamic, locked_axes);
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
	(dir * dir).dot(inv_mass_vec)
}

#[inline]
pub(super) fn apply_dir_impulse(impulse: Vec3, inv_mass_vec: Vec3) -> Vec3 {
	impulse * inv_mass_vec
}

#[inline]
pub(super) fn pair_mut<T>(slice: &mut [T], a: usize, b: usize) -> Option<(&mut T, &mut T)> {
	if unlikely(a == b || a >= slice.len() || b >= slice.len()) {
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
	pub(super) m00: f32,
	pub(super) m11: f32,
	pub(super) m01: f32,
}

impl Block2x2 {
	pub(super) fn from_raw(k00: f32, k11: f32, k01: f32) -> Self {
		const MAX_CONDITION: f32 = 1000.0;
		let det = k00 * k11 - k01 * k01;
		if k00 > 1e-15 && k11 > 1e-15 && det > 1e-30 && (k00 * k00) < MAX_CONDITION * det {
			let inv_det = det.recip();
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
		inv_i_a: SymMat3,
		inv_i_b: SymMat3,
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

		let ia_ra0 = inv_i_a * ra0_n;
		let ib_rb0 = inv_i_b * rb0_n;
		let k00 = eff_inv_mass_n + ia_ra0.dot(ra0_n) + ib_rb0.dot(rb0_n);
		let k11 = eff_inv_mass_n + (inv_i_a * ra1_n).dot(ra1_n) + (inv_i_b * rb1_n).dot(rb1_n);
		let k01 = eff_inv_mass_n + ia_ra0.dot(ra1_n) + ib_rb0.dot(rb1_n);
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
		Self::from_contact_pair_inertias(ba.inv_inertia, bb.inv_inertia, normal, eff_inv_mass_n, pair0, pair1)
	}

	#[inline]
	pub(super) fn solve_lcp(&self, b0: f32, b1: f32) -> (f32, f32) {
		let x0 = -(self.m00 * b0 + self.m01 * b1);
		let x1 = -(self.m01 * b0 + self.m11 * b1);
		if x0 >= 0.0 && x1 >= 0.0 {
			return (x0, x1);
		}

		let x1_c2 = -b1 / self.k11;
		if x1_c2 >= 0.0 && self.k01 * x1_c2 + b0 >= 0.0 {
			return (0.0, x1_c2);
		}

		let x0_c3 = -b0 / self.k00;
		if x0_c3 >= 0.0 && self.k01 * x0_c3 + b1 >= 0.0 {
			return (x0_c3, 0.0);
		}

		(0.0, 0.0)
	}

	#[inline]
	pub(super) fn solve_linear(&self, rhs0: f32, rhs1: f32) -> (f32, f32) {
		if self.valid {
			(self.m00 * rhs0 + self.m01 * rhs1, self.m01 * rhs0 + self.m11 * rhs1)
		} else {
			(
				if self.k00 > 1e-15 { rhs0 / self.k00 } else { 0.0 },
				if self.k11 > 1e-15 { rhs1 / self.k11 } else { 0.0 },
			)
		}
	}
}

#[derive(Debug, Clone, Default)]
pub(super) struct PrecomputedManifold {
	pub(super) store_idx: usize,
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

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct BucketBatchRange {
	pub(super) b8_start: usize,
	pub(super) b8_end: usize,
	pub(super) b4_start: usize,
	pub(super) b4_end: usize,
	pub(super) tail_start: usize,
	pub(super) tail_end: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct WorkerBucketRange {
	pub(super) b8_start: usize,
	pub(super) b8_end: usize,
	pub(super) b4_start: usize,
	pub(super) b4_end: usize,
}

#[derive(Debug, Default)]
pub(super) struct IslandWork {
	pub(super) vels: Vec<SolverVel>,
	pub(super) bodies: Vec<SolverBody>,
	pub(super) local_map: FxHashMap<BodyHandle, usize>,
	pub(super) body_sources: Vec<(BodyHandle, usize)>,
	pub(super) manifold_store_indices: Vec<usize>,
	pub(super) manifold_indices: Vec<(usize, usize)>,
	pub(super) joints: Vec<(JointHandle, Joint)>,
	pub(super) joint_indices: Vec<(usize, usize)>,
	pub(super) precomputed_joints: Vec<PrecomputedJoint>,
	pub(super) cone_twist_batches4: ConeTwistBatch4Pool,
	pub(super) broken_events: Vec<JointBreakEvent>,
	pub(super) cached_contacts: Vec<PrecomputedManifold>,
	#[cfg(feature = "parallel")]
	pub(super) atomic_vels: Vec<AtomicSolverVel>,
	#[cfg(feature = "parallel")]
	pub(super) atomic_poses: Vec<AtomicSolverPose>,
	#[cfg(feature = "parallel")]
	pub(super) atomic_inv_inertias: Vec<AtomicSolverInvInertia>,
	#[cfg(feature = "parallel")]
	pub(super) worker_batches8: Vec<ContactBatch8Pool>,
	#[cfg(feature = "parallel")]
	pub(super) worker_batches4: Vec<ContactBatch4Pool>,
	#[cfg(feature = "parallel")]
	pub(super) worker_bucket_ranges: Vec<Vec<WorkerBucketRange>>,
	#[cfg(feature = "parallel")]
	pub(super) worker_ngs_batches8: Vec<Vec<NgsBatch8>>,
	#[cfg(feature = "parallel")]
	pub(super) worker_ngs_batches4: Vec<NgsBatch4>,
	#[cfg(feature = "parallel")]
	pub(super) worker_ngs_bucket_ranges: Vec<Vec<WorkerBucketRange>>,
	#[cfg(feature = "parallel")]
	pub(super) tail_contacts: Vec<PrecomputedManifold>,
	#[cfg(feature = "parallel")]
	pub(super) worker_tail_ranges: Vec<(usize, usize)>,
	#[cfg(feature = "parallel")]
	pub(super) tail_ngs_manifolds: Vec<NgsManifold>,
	#[cfg(feature = "parallel")]
	pub(super) worker_ngs_tail_ranges: Vec<(usize, usize)>,
	#[cfg(feature = "parallel")]
	pub(super) ngs_pairs: Vec<NgsPair>,
	pub(super) pcg_scratch: PcgScratch,
	pub(super) coloring_scratch: ColoringScratch,
	pub(super) scratch_bump: Mutex<Bump>,
	pub(super) contact_colors: ColorBuckets,
	pub(super) has_contact_colors: bool,
	pub(super) batches8: ContactBatch8Pool,
	pub(super) batches4: ContactBatch4Pool,
	pub(super) bucket_batch_ranges: Vec<BucketBatchRange>,
	pub(super) ngs_batches8: Vec<NgsBatch8>,
	pub(super) ngs_batches4: Vec<NgsBatch4>,
	pub(super) ngs_bucket_ranges: Vec<BucketBatchRange>,
	pub(super) perm: Vec<usize>,
	pub(super) active_contact_count: usize,
	pub(super) ngs_modified: bool,
	pub(super) fused_vel_and_ngs: bool,
	pub(super) last_vel_coloring_ms: f64,
	pub(super) last_vel_color_buckets: usize,
	pub(super) last_ngs_coloring_ms: f64,
	pub(super) last_ngs_color_buckets: usize,
}

impl IslandWork {
	pub(super) fn clear_for_reuse(&mut self) {
		self.vels.clear();
		self.bodies.clear();
		self.local_map.clear();
		self.body_sources.clear();
		self.manifold_store_indices.clear();
		self.manifold_indices.clear();
		self.joints.clear();
		self.joint_indices.clear();
		self.precomputed_joints.clear();
		self.cone_twist_batches4.clear();
		self.broken_events.clear();
		self.cached_contacts.clear();
		self.scratch_bump
			.get_mut()
			.unwrap_or_else(PoisonError::into_inner)
			.reset();
		self.contact_colors.clear();
		self.has_contact_colors = false;
		self.batches8.clear();
		self.batches4.clear();
		self.bucket_batch_ranges.clear();
		self.ngs_batches8.clear();
		self.ngs_batches4.clear();
		self.ngs_bucket_ranges.clear();
		#[cfg(feature = "parallel")]
		{
			for wb in &mut self.worker_batches8 {
				wb.clear();
			}
			for wb in &mut self.worker_batches4 {
				wb.clear();
			}
			for wr in &mut self.worker_bucket_ranges {
				wr.clear();
			}
			for wb in &mut self.worker_ngs_batches8 {
				wb.clear();
			}
			self.worker_ngs_batches4.clear();
			for wr in &mut self.worker_ngs_bucket_ranges {
				wr.clear();
			}
			self.tail_contacts.clear();
			self.worker_tail_ranges.clear();
			self.tail_ngs_manifolds.clear();
			self.worker_ngs_tail_ranges.clear();
		}
		self.perm.clear();
		self.active_contact_count = 0;
		self.ngs_modified = false;
		self.fused_vel_and_ngs = false;
		self.last_vel_coloring_ms = 0.0;
		self.last_vel_color_buckets = 0;
		self.last_ngs_coloring_ms = 0.0;
		self.last_ngs_color_buckets = 0;
	}
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PcgBsItem {
	pub(super) j_idx: usize,
	pub(super) ia: usize,
	pub(super) ib: usize,
	pub(super) r_a: Vec3,
	pub(super) r_b: Vec3,
	pub(super) k_mat: Mat3,
	pub(super) inv_k: Mat3,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PcgDistItem {
	pub(super) j_idx: usize,
	pub(super) ia: usize,
	pub(super) ib: usize,
	pub(super) r_a: Vec3,
	pub(super) r_b: Vec3,
	pub(super) u: Vec3,
	pub(super) k_diag: f32,
	pub(super) inv_k_diag: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PcgBsNgsItem {
	pub(super) ia: usize,
	pub(super) ib: usize,
	pub(super) r_a: Vec3,
	pub(super) r_b: Vec3,
	pub(super) pos_error: Vec3,
	pub(super) k_mat: Mat3,
	pub(super) inv_k: Mat3,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PcgDistNgsItem {
	pub(super) ia: usize,
	pub(super) ib: usize,
	pub(super) r_a: Vec3,
	pub(super) r_b: Vec3,
	pub(super) u: Vec3,
	pub(super) pos_error: f32,
	pub(super) k_diag: f32,
	pub(super) inv_k_diag: f32,
}

#[derive(Debug, Clone, Default)]
pub(super) struct PcgScratch {
	pub(super) bs_items: Vec<PcgBsItem>,
	pub(super) dist_items: Vec<PcgDistItem>,
	pub(super) bs_ngs_items: Vec<PcgBsNgsItem>,
	pub(super) dist_ngs_items: Vec<PcgDistNgsItem>,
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
