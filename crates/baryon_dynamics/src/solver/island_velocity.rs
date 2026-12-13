// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::coloring::{COLORING_THRESHOLD, ColorBuckets, apply_permutation_in_place, color_constraints};
use super::contact::{
	ContactBatch4, prestep_contact, solve_contact_velocity, solve_contact_velocity_4wide,
	unpack_contact_batches_impulses, warm_start_contact_core,
};
use super::joints::{evaluate_joint_reactions_and_breakage, prepare_and_warm_start_joint, solve_joint_velocity};
use super::pcg::{solve_ball_socket_velocity_pcg, solve_distance_velocity_pcg};
use super::types::{IslandWork, PrecomputedManifold, SolverBody};
#[cfg(feature = "parallel")]
use super::types::AtomicSolverVel;
use crate::joint::{Joint, JointKind};
use baryon_collision::ContactManifold;
use baryon_core::{LockAxis, PhysicsConstants};
#[cfg(feature = "parallel")]
use core::sync::atomic::{AtomicUsize, Ordering};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::time::Instant;

#[cfg(feature = "parallel")]
use super::coloring::{MIN_RAYON_BUCKET_SIZE, MIN_RAYON_CHUNK_SIZE};
#[cfg(feature = "parallel")]
use super::contact::{solve_contact_velocity_4wide_atomic, solve_contact_velocity_atomic, warm_start_contact_atomic};
#[cfg(feature = "parallel")]
use super::joints::{prepare_and_warm_start_joint_atomic, solve_joint_velocity_atomic};

#[derive(Clone)]
struct ColoredJoint {
	orig_j_idx: usize,
	ia: usize,
	ib: usize,
	joint: Joint,
}

#[cfg(feature = "parallel")]
#[inline]
fn sync_bodies_to_atomic_vels(bodies: &[SolverBody], atomic_vels: &mut Vec<AtomicSolverVel>) {
	if atomic_vels.len() < bodies.len() {
		atomic_vels.resize_with(bodies.len(), AtomicSolverVel::default);
	}
	for (sb, av) in bodies.iter().zip(atomic_vels[..bodies.len()].iter_mut()) {
		av.store_mut(sb.linear_velocity, sb.angular_velocity);
	}
}

#[cfg(feature = "parallel")]
#[inline]
fn sync_atomic_vels_to_bodies(atomic_vels: &mut [AtomicSolverVel], bodies: &mut [SolverBody]) {
	for (av, sb) in atomic_vels[..bodies.len()].iter_mut().zip(bodies.iter_mut()) {
		if sb.is_dynamic {
			let (lin, ang) = av.load_mut();
			sb.linear_velocity = lin;
			sb.angular_velocity = ang;
		}
	}
}

#[cfg(feature = "parallel")]
#[inline]
fn ensure_atomic_vels(vels_in_atomic: &mut bool, bodies: &[SolverBody], atomic_vels: &mut Vec<AtomicSolverVel>) {
	if !*vels_in_atomic {
		sync_bodies_to_atomic_vels(bodies, atomic_vels);
		*vels_in_atomic = true;
	}
}

#[cfg(feature = "parallel")]
#[inline]
fn ensure_body_vels(vels_in_atomic: &mut bool, atomic_vels: &mut [AtomicSolverVel], bodies: &mut [SolverBody]) {
	if *vels_in_atomic {
		sync_atomic_vels_to_bodies(atomic_vels, bodies);
		*vels_in_atomic = false;
	}
}

#[inline]
fn apply_body_cleanup(sb: &mut SolverBody) {
	if sb.is_dynamic && !sb.locked_axes.is_empty() {
		if sb.locked_axes.contains(LockAxis::LINEAR_X) {
			sb.linear_velocity.x = 0.0;
		}
		if sb.locked_axes.contains(LockAxis::LINEAR_Y) {
			sb.linear_velocity.y = 0.0;
		}
		if sb.locked_axes.contains(LockAxis::LINEAR_Z) {
			sb.linear_velocity.z = 0.0;
		}
		if sb.locked_axes.contains(LockAxis::ANGULAR_X) {
			sb.angular_velocity.x = 0.0;
		}
		if sb.locked_axes.contains(LockAxis::ANGULAR_Y) {
			sb.angular_velocity.y = 0.0;
		}
		if sb.locked_axes.contains(LockAxis::ANGULAR_Z) {
			sb.angular_velocity.z = 0.0;
		}
	}
	if sb.is_dynamic {
		if sb.linear_velocity.length_squared() < PhysicsConstants::VELOCITY_DEAD_ZONE_SQ {
			sb.linear_velocity = baryon_math::Vec3::ZERO;
		}
		if sb.angular_velocity.length_squared() < PhysicsConstants::VELOCITY_DEAD_ZONE_SQ {
			sb.angular_velocity = baryon_math::Vec3::ZERO;
		}
	}
}

#[cfg(feature = "parallel")]
struct SpinBarrier {
	arrived: AtomicUsize,
	phase: AtomicUsize,
	total: usize,
}

#[cfg(feature = "parallel")]
impl SpinBarrier {
	#[inline]
	fn new(total: usize) -> Self {
		Self {
			arrived: AtomicUsize::new(0),
			phase: AtomicUsize::new(0),
			total,
		}
	}

	#[inline]
	fn wait(&self) {
		let cur_phase = self.phase.load(Ordering::Acquire);
		if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.total {
			self.arrived.store(0, Ordering::Release);
			self.phase.store(cur_phase.wrapping_add(1), Ordering::Release);
		} else {
			let mut spins = 0u32;
			while self.phase.load(Ordering::Acquire) == cur_phase {
				core::hint::spin_loop();
				spins = spins.wrapping_add(1);
				if (spins & 255) == 0 {
					std::thread::yield_now();
				}
			}
		}
	}
}

#[allow(clippy::too_many_lines)]
#[cfg_attr(not(feature = "parallel"), allow(unused_variables, unused_mut))]
pub(super) fn solve_single_island_velocities(
	work: &mut IslandWork,
	store_manifolds: &[ContactManifold],
	delta_time: f32,
	velocity_iterations: usize,
	thread_count: usize,
) {
	work.last_vel_coloring_ms = 0.0;
	work.last_vel_color_buckets = 0;
	let inv_dt = if delta_time > 1e-6 { delta_time.recip() } else { 0.0 };

	let active_count = work
		.manifold_store_indices
		.iter()
		.filter(|&&si| {
			let m = &store_manifolds[si];
			!m.is_trigger_pair && m.contact_count > 0
		})
		.count();

	#[cfg(feature = "parallel")]
	let mut atomic_vels = core::mem::take(&mut work.atomic_vels);
	#[cfg(not(feature = "parallel"))]
	let mut atomic_vels: Vec<()> = Vec::new();
	let mut vels_in_atomic = false;
	let mut cached = core::mem::take(&mut work.cached_contacts);
	cached.clear();
	let mut contact_batches = core::mem::take(&mut work.contact_batches);
	let mut bucket_batch_ranges = core::mem::take(&mut work.bucket_batch_ranges);
	contact_batches.clear();
	bucket_batch_ranges.clear();

	let contact_colors: Option<ColorBuckets> = if active_count < COLORING_THRESHOLD {
		cached.reserve(active_count);
		for (m_idx, &si) in work.manifold_store_indices.iter().enumerate() {
			let m = &store_manifolds[si];
			if m.is_trigger_pair || m.contact_count == 0 {
				continue;
			}
			let (idx_a, idx_b) = work.manifold_indices[m_idx];
			let (ba, bb) = (&work.bodies[idx_a], &work.bodies[idx_b]);
			cached.push(prestep_contact(m, si, idx_a, idx_b, ba, bb, inv_dt));
		}

		for pm in &cached {
			if pm.idx_a == pm.idx_b {
				continue;
			}
			let (ba, bb) = (&work.bodies[pm.idx_a], &work.bodies[pm.idx_b]);
			let mut va = ba.linear_velocity;
			let mut wa = ba.angular_velocity;
			let mut vb = bb.linear_velocity;
			let mut wb = bb.angular_velocity;
			warm_start_contact_core(pm, ba, bb, &mut va, &mut wa, &mut vb, &mut wb);
			if work.bodies[pm.idx_a].is_dynamic {
				work.bodies[pm.idx_a].linear_velocity = va;
				work.bodies[pm.idx_a].angular_velocity = wa;
			}
			if work.bodies[pm.idx_b].is_dynamic {
				work.bodies[pm.idx_b].linear_velocity = vb;
				work.bodies[pm.idx_b].angular_velocity = wb;
			}
		}
		None
	} else {
		let t_col0 = Instant::now();
		let colors = color_constraints(
			work.bodies.len(),
			|idx| work.bodies[idx].is_dynamic,
			work.manifold_indices
				.iter()
				.enumerate()
				.filter(|&(m_idx, _)| {
					let m = &store_manifolds[work.manifold_store_indices[m_idx]];
					!m.is_trigger_pair && m.contact_count > 0
				})
				.map(|(m_idx, &pair)| (m_idx, pair)),
			active_count,
		);
		work.last_vel_coloring_ms += t_col0.elapsed().as_secs_f64() * 1000.0;
		work.last_vel_color_buckets += colors.ranges.len();

		let total_ms = work.manifold_store_indices.len();
		let mut perm = core::mem::take(&mut work.perm);
		perm.clear();
		perm.reserve(total_ms);
		perm.extend_from_slice(&colors.order);
		if active_count < total_ms {
			for (m_idx, &si) in work.manifold_store_indices.iter().enumerate() {
				let m = &store_manifolds[si];
				if m.is_trigger_pair || m.contact_count == 0 {
					perm.push(m_idx);
				}
			}
		}
		apply_permutation_in_place(&mut work.manifold_store_indices, &mut work.manifold_indices, &perm);
		work.perm = perm;

		cached.resize(active_count, PrecomputedManifold::default());

		#[cfg(feature = "parallel")]
		if thread_count > 1 && active_count >= MIN_RAYON_BUCKET_SIZE {
			let chunk = active_count.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
			let bodies_ref = &work.bodies;
			work.manifold_store_indices[..active_count]
				.par_chunks(chunk)
				.zip(work.manifold_indices[..active_count].par_chunks(chunk))
				.zip(cached[..active_count].par_chunks_mut(chunk))
				.for_each(|((sis, idxs), pms)| {
					for ((&si, &(ia, ib)), pm) in sis.iter().zip(idxs.iter()).zip(pms.iter_mut()) {
						*pm = prestep_contact(
							&store_manifolds[si],
							si,
							ia,
							ib,
							&bodies_ref[ia],
							&bodies_ref[ib],
							inv_dt,
						);
					}
				});
		} else {
			for i in 0..active_count {
				let si = work.manifold_store_indices[i];
				let (ia, ib) = work.manifold_indices[i];
				cached[i] = prestep_contact(
					&store_manifolds[si],
					si,
					ia,
					ib,
					&work.bodies[ia],
					&work.bodies[ib],
					inv_dt,
				);
			}
		}
		#[cfg(not(feature = "parallel"))]
		for i in 0..active_count {
			let si = work.manifold_store_indices[i];
			let (ia, ib) = work.manifold_indices[i];
			cached[i] = prestep_contact(
				&store_manifolds[si],
				si,
				ia,
				ib,
				&work.bodies[ia],
				&work.bodies[ib],
				inv_dt,
			);
		}

		#[cfg(feature = "parallel")]
		if thread_count > 1 && colors.max_bucket_len >= MIN_RAYON_BUCKET_SIZE {
			ensure_atomic_vels(&mut vels_in_atomic, &work.bodies, &mut atomic_vels);
			let bodies_ref: &[SolverBody] = &work.bodies;
			let vels_ref: &[AtomicSolverVel] = &atomic_vels[..work.bodies.len()];
			for &(start, end) in &colors.ranges {
				let len = end - start;
				if len >= MIN_RAYON_BUCKET_SIZE {
					let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
					cached[start..end].par_chunks(chunk).for_each(|pms| {
						for pm in pms {
							warm_start_contact_atomic(pm, bodies_ref, vels_ref);
						}
					});
				} else {
					for pm in &cached[start..end] {
						warm_start_contact_atomic(pm, bodies_ref, vels_ref);
					}
				}
			}
		} else {
			for &(start, end) in &colors.ranges {
				for pm in &cached[start..end] {
					if pm.idx_a == pm.idx_b {
						continue;
					}
					let (ba, bb) = (&work.bodies[pm.idx_a], &work.bodies[pm.idx_b]);
					let mut va = ba.linear_velocity;
					let mut wa = ba.angular_velocity;
					let mut vb = bb.linear_velocity;
					let mut wb = bb.angular_velocity;
					warm_start_contact_core(pm, ba, bb, &mut va, &mut wa, &mut vb, &mut wb);
					if work.bodies[pm.idx_a].is_dynamic {
						work.bodies[pm.idx_a].linear_velocity = va;
						work.bodies[pm.idx_a].angular_velocity = wa;
					}
					if work.bodies[pm.idx_b].is_dynamic {
						work.bodies[pm.idx_b].linear_velocity = vb;
						work.bodies[pm.idx_b].angular_velocity = wb;
					}
				}
			}
		}
		#[cfg(not(feature = "parallel"))]
		for &(start, end) in &colors.ranges {
			for pm in &cached[start..end] {
				if pm.idx_a == pm.idx_b {
					continue;
				}
				let (ba, bb) = (&work.bodies[pm.idx_a], &work.bodies[pm.idx_b]);
				let mut va = ba.linear_velocity;
				let mut wa = ba.angular_velocity;
				let mut vb = bb.linear_velocity;
				let mut wb = bb.angular_velocity;
				warm_start_contact_core(pm, ba, bb, &mut va, &mut wa, &mut vb, &mut wb);
				if work.bodies[pm.idx_a].is_dynamic {
					work.bodies[pm.idx_a].linear_velocity = va;
					work.bodies[pm.idx_a].angular_velocity = wa;
				}
				if work.bodies[pm.idx_b].is_dynamic {
					work.bodies[pm.idx_b].linear_velocity = vb;
					work.bodies[pm.idx_b].angular_velocity = wb;
				}
			}
		}
		Some(colors)
	};

	if let Some(ref colors) = contact_colors {
		bucket_batch_ranges.reserve(colors.ranges.len());
		let mut total_batches = 0usize;
		for &(start, end) in &colors.ranges {
			let len = end - start;
			let full_batches = len / 4;
			let tail_start = start + full_batches * 4;
			let b_start = total_batches;
			total_batches += full_batches;
			bucket_batch_ranges.push((b_start, total_batches, tail_start, end));
		}
		if total_batches > 0 {
			contact_batches.resize(total_batches, ContactBatch4::default());
			#[cfg(feature = "parallel")]
			let pack_parallel = thread_count > 1 && total_batches >= MIN_RAYON_BUCKET_SIZE / 4;
			#[cfg(not(feature = "parallel"))]
			let pack_parallel = false;
			let bodies_ref: &[SolverBody] = &work.bodies;
			if pack_parallel {
				#[cfg(feature = "parallel")]
				{
					let cached_ref: &[PrecomputedManifold] = &cached;
					for (&(start, _), &(b_start, b_end, _, _)) in colors.ranges.iter().zip(bucket_batch_ranges.iter()) {
						if b_end == b_start {
							continue;
						}
						let count = b_end - b_start;
						let chunk = count
							.div_ceil(thread_count.max(1))
							.max((MIN_RAYON_CHUNK_SIZE / 4).max(1));
						contact_batches[b_start..b_end]
							.par_chunks_mut(chunk)
							.enumerate()
							.for_each(|(c_idx, out)| {
								let local_base = c_idx * chunk;
								for (i, slot) in out.iter_mut().enumerate() {
									let base = start + (local_base + i) * 4;
									let pms: &[PrecomputedManifold; 4] =
										cached_ref[base..base + 4].try_into().expect("4-wide batch slice");
									*slot = ContactBatch4::pack(base, pms, bodies_ref);
								}
							});
					}
				}
			} else {
				for (&(start, _), &(b_start, b_end, _, _)) in colors.ranges.iter().zip(bucket_batch_ranges.iter()) {
					for i in 0..(b_end - b_start) {
						let base = start + i * 4;
						let pms: &[PrecomputedManifold; 4] =
							cached[base..base + 4].try_into().expect("4-wide batch slice");
						contact_batches[b_start + i] = ContactBatch4::pack(base, pms, bodies_ref);
					}
				}
			}
		}
	}

	let has_joints = !work.joints.is_empty();
	if has_joints {
		if work.joints.len() < COLORING_THRESHOLD {
			#[cfg(feature = "parallel")]
			ensure_body_vels(&mut vels_in_atomic, &mut atomic_vels, &mut work.bodies);
			for (j_idx, (_, joint)) in work.joints.iter_mut().enumerate() {
				let (ia, ib) = work.joint_indices[j_idx];
				prepare_and_warm_start_joint(joint, &mut work.bodies, ia, ib, delta_time);
			}
		} else {
			let t_col0 = Instant::now();
			let ws_colors = color_constraints(
				work.bodies.len(),
				|idx| work.bodies[idx].is_dynamic,
				work.joint_indices.iter().copied().enumerate(),
				work.joints.len(),
			);
			work.last_vel_coloring_ms += t_col0.elapsed().as_secs_f64() * 1000.0;
			#[cfg(feature = "parallel")]
			if thread_count > 1 && ws_colors.max_bucket_len >= MIN_RAYON_BUCKET_SIZE {
				ensure_atomic_vels(&mut vels_in_atomic, &work.bodies, &mut atomic_vels);
				let bodies_ref: &[SolverBody] = &work.bodies;
				let vels_ref: &[AtomicSolverVel] = &atomic_vels[..work.bodies.len()];
				let mut ws_joints: Vec<Joint> = Vec::new();
				let mut ws_indices: Vec<(usize, usize)> = Vec::new();
				for &(start, end) in &ws_colors.ranges {
					let len = end - start;
					if len >= MIN_RAYON_BUCKET_SIZE {
						ws_joints.clear();
						ws_indices.clear();
						ws_joints.reserve(len);
						ws_indices.reserve(len);
						for &orig_j_idx in &ws_colors.order[start..end] {
							ws_joints.push(work.joints[orig_j_idx].1.clone());
							ws_indices.push(work.joint_indices[orig_j_idx]);
						}
						let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
						ws_joints.par_chunks_mut(chunk).zip(ws_indices.par_chunks(chunk)).for_each(|(js, idxs)| {
							for (joint, &(ia, ib)) in js.iter_mut().zip(idxs.iter()) {
								prepare_and_warm_start_joint_atomic(joint, ia, ib, bodies_ref, vels_ref, delta_time);
							}
						});
						for (&orig_j_idx, j) in ws_colors.order[start..end].iter().zip(ws_joints.drain(..)) {
							work.joints[orig_j_idx].1 = j;
						}
					} else {
						for &orig_j_idx in &ws_colors.order[start..end] {
							let (ia, ib) = work.joint_indices[orig_j_idx];
							prepare_and_warm_start_joint_atomic(
								&mut work.joints[orig_j_idx].1,
								ia,
								ib,
								bodies_ref,
								vels_ref,
								delta_time,
							);
						}
					}
				}
			} else {
				ensure_body_vels(&mut vels_in_atomic, &mut atomic_vels, &mut work.bodies);
				for &(start, end) in &ws_colors.ranges {
					for &orig_j_idx in &ws_colors.order[start..end] {
						let (ia, ib) = work.joint_indices[orig_j_idx];
						prepare_and_warm_start_joint(&mut work.joints[orig_j_idx].1, &mut work.bodies, ia, ib, delta_time);
					}
				}
			}
			#[cfg(not(feature = "parallel"))]
			for &(start, end) in &ws_colors.ranges {
				for &orig_j_idx in &ws_colors.order[start..end] {
					let (ia, ib) = work.joint_indices[orig_j_idx];
					prepare_and_warm_start_joint(&mut work.joints[orig_j_idx].1, &mut work.bodies, ia, ib, delta_time);
				}
			}
		}

		let raw_bs_count = work
			.joints
			.iter()
			.filter(|(_, j)| j.common.is_enabled && !j.common.is_broken && matches!(j.kind, JointKind::BallSocket { .. }))
			.count();
		let raw_dist_count = work
			.joints
			.iter()
			.filter(|(_, j)| {
				j.common.is_enabled
					&& !j.common.is_broken
					&& matches!(j.kind, JointKind::Distance { stiffness, .. } if stiffness >= 0.99)
			})
			.count();
		let use_bs_pcg = raw_bs_count >= 2;
		let use_dist_pcg = raw_dist_count >= 2;

		let mut non_pcg_orig_indices: Vec<usize> = Vec::new();
		for (j_idx, (_, joint)) in work.joints.iter().enumerate() {
			if !joint.common.is_enabled || joint.common.is_broken {
				continue;
			}
			if use_bs_pcg && matches!(joint.kind, JointKind::BallSocket { .. }) {
				continue;
			}
			if use_dist_pcg && matches!(joint.kind, JointKind::Distance { stiffness, .. } if stiffness >= 0.99) {
				continue;
			}
			non_pcg_orig_indices.push(j_idx);
		}

		let mut non_pcg_colored: Option<(ColorBuckets, Vec<ColoredJoint>)> =
			if non_pcg_orig_indices.len() >= COLORING_THRESHOLD {
				let t_col0 = Instant::now();
				let colors = color_constraints(
					work.bodies.len(),
					|idx| work.bodies[idx].is_dynamic,
					non_pcg_orig_indices
						.iter()
						.map(|&j_idx| (j_idx, work.joint_indices[j_idx])),
					non_pcg_orig_indices.len(),
				);
				work.last_vel_coloring_ms += t_col0.elapsed().as_secs_f64() * 1000.0;
				work.last_vel_color_buckets += colors.ranges.len();
				let items: Vec<ColoredJoint> = colors
					.order
					.iter()
					.map(|&orig_j_idx| {
						let (ia, ib) = work.joint_indices[orig_j_idx];
						ColoredJoint {
							orig_j_idx,
							ia,
							ib,
							joint: work.joints[orig_j_idx].1.clone(),
						}
					})
					.collect();
				Some((colors, items))
			} else {
				None
			};

		let mut scratch = core::mem::take(&mut work.pcg_scratch);

		for _ in 0..velocity_iterations {
			solve_contact_buckets(
				&mut cached,
				contact_colors.as_ref(),
				&mut contact_batches,
				&bucket_batch_ranges,
				&mut work.bodies,
				&mut atomic_vels,
				&mut vels_in_atomic,
				true,
				thread_count,
			);

			if use_bs_pcg {
				#[cfg(feature = "parallel")]
				ensure_body_vels(&mut vels_in_atomic, &mut atomic_vels, &mut work.bodies);
				solve_ball_socket_velocity_pcg(&mut work.joints, &work.joint_indices, &mut work.bodies, &mut scratch);
			}
			if use_dist_pcg {
				#[cfg(feature = "parallel")]
				ensure_body_vels(&mut vels_in_atomic, &mut atomic_vels, &mut work.bodies);
				solve_distance_velocity_pcg(&mut work.joints, &work.joint_indices, &mut work.bodies, &mut scratch);
			}

			if let Some((ref colors, ref mut items)) = non_pcg_colored {
				#[cfg(feature = "parallel")]
				if thread_count > 1 && colors.max_bucket_len >= MIN_RAYON_BUCKET_SIZE {
					ensure_atomic_vels(&mut vels_in_atomic, &work.bodies, &mut atomic_vels);
					let bodies_ref: &[SolverBody] = &work.bodies;
					let vels_ref: &[AtomicSolverVel] = &atomic_vels[..work.bodies.len()];
					for &(start, end) in &colors.ranges {
						let len = end - start;
						if len >= MIN_RAYON_BUCKET_SIZE {
							let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
							items[start..end].par_chunks_mut(chunk).for_each(|js| {
								for cj in js {
									solve_joint_velocity_atomic(
										&mut cj.joint,
										cj.ia,
										cj.ib,
										bodies_ref,
										vels_ref,
										delta_time,
									);
								}
							});
						} else {
							for cj in &mut items[start..end] {
								solve_joint_velocity_atomic(
									&mut cj.joint,
									cj.ia,
									cj.ib,
									bodies_ref,
									vels_ref,
									delta_time,
								);
							}
						}
					}
				} else {
					ensure_body_vels(&mut vels_in_atomic, &mut atomic_vels, &mut work.bodies);
					for &(start, end) in &colors.ranges {
						for cj in &mut items[start..end] {
							solve_joint_velocity(&mut cj.joint, &mut work.bodies, cj.ia, cj.ib, delta_time);
						}
					}
				}
				#[cfg(not(feature = "parallel"))]
				for &(start, end) in &colors.ranges {
					for cj in &mut items[start..end] {
						solve_joint_velocity(&mut cj.joint, &mut work.bodies, cj.ia, cj.ib, delta_time);
					}
				}
			} else if !non_pcg_orig_indices.is_empty() {
				#[cfg(feature = "parallel")]
				ensure_body_vels(&mut vels_in_atomic, &mut atomic_vels, &mut work.bodies);
				for &j_idx in &non_pcg_orig_indices {
					let (ia, ib) = work.joint_indices[j_idx];
					solve_joint_velocity(&mut work.joints[j_idx].1, &mut work.bodies, ia, ib, delta_time);
				}
			}
		}

		if let Some((_, items)) = non_pcg_colored {
			for cj in items {
				work.joints[cj.orig_j_idx].1 = cj.joint;
			}
		}

		for _ in 0..2 {
			solve_contact_buckets(
				&mut cached,
				contact_colors.as_ref(),
				&mut contact_batches,
				&bucket_batch_ranges,
				&mut work.bodies,
				&mut atomic_vels,
				&mut vels_in_atomic,
				false,
				thread_count,
			);
		}

		evaluate_joint_reactions_and_breakage(
			&mut work.joints,
			&work.joint_indices,
			&work.bodies,
			delta_time,
			&mut work.broken_events,
		);

		work.pcg_scratch = scratch;
	} else {
		#[cfg(feature = "parallel")]
		let mut unpacked_from_workers = false;
		#[cfg(feature = "parallel")]
		if thread_count > 1
			&& velocity_iterations > 0
			&& rayon::current_thread_index().is_none()
			&& let Some(ref colors) = contact_colors
			&& colors.max_bucket_len >= MIN_RAYON_BUCKET_SIZE
			&& !bucket_batch_ranges.is_empty()
		{
			let num_workers = thread_count.min(rayon::current_num_threads()).max(1);
			if num_workers > 1 {
				ensure_atomic_vels(&mut vels_in_atomic, &work.bodies, &mut atomic_vels);
				let mut worker_batches = core::mem::take(&mut work.worker_batches);
				let mut worker_bucket_ranges = core::mem::take(&mut work.worker_bucket_ranges);
				if worker_batches.len() < num_workers {
					worker_batches.resize_with(num_workers, Vec::new);
				}
				if worker_bucket_ranges.len() < num_workers {
					worker_bucket_ranges.resize_with(num_workers, Vec::new);
				}
				for wb in &mut worker_batches[..num_workers] {
					wb.clear();
				}
				for wr in &mut worker_bucket_ranges[..num_workers] {
					wr.clear();
				}
				for &(b_start, b_end, _, _) in &bucket_batch_ranges {
					let total = b_end - b_start;
					for tid in 0..num_workers {
						let lo = b_start + (tid * total) / num_workers;
						let hi = b_start + ((tid + 1) * total) / num_workers;
						let s_idx = worker_batches[tid].len();
						worker_batches[tid].extend_from_slice(&contact_batches[lo..hi]);
						let e_idx = worker_batches[tid].len();
						worker_bucket_ranges[tid].push((s_idx, e_idx));
					}
				}

				let barrier = SpinBarrier::new(num_workers);
				let barrier_ref = &barrier;
				let bodies_ref: &[SolverBody] = &work.bodies;
				let vels_ref: &[AtomicSolverVel] = &atomic_vels[..work.bodies.len()];
				let bbr: &[(usize, usize, usize, usize)] = &bucket_batch_ranges;
				let total_passes = velocity_iterations + 2;
				let (wb0, wb_rest) = worker_batches[..num_workers].split_first_mut().unwrap();
				let (wr0, wr_rest) = worker_bucket_ranges[..num_workers].split_first().unwrap();

				rayon::scope(|s| {
					for (wb, wr) in wb_rest.iter_mut().zip(wr_rest.iter()) {
						s.spawn(move |_| {
							for pass in 0..total_passes {
								let use_bias = pass < velocity_iterations;
								for &(s_idx, e_idx) in wr {
									for b in &mut wb[s_idx..e_idx] {
										solve_contact_velocity_4wide_atomic(b, vels_ref, use_bias);
									}
									barrier_ref.wait();
								}
							}
						});
					}
					for pass in 0..total_passes {
						let use_bias = pass < velocity_iterations;
						for (&(s_idx, e_idx), &(_, _, tail_start, tail_end)) in wr0.iter().zip(bbr.iter()) {
							for b in &mut wb0[s_idx..e_idx] {
								solve_contact_velocity_4wide_atomic(b, vels_ref, use_bias);
							}
							for pm in &mut cached[tail_start..tail_end] {
								solve_contact_velocity_atomic(pm, bodies_ref, vels_ref, use_bias);
							}
							barrier_ref.wait();
						}
					}
				});

				for wb in &worker_batches[..num_workers] {
					unpack_contact_batches_impulses(wb, &mut cached);
				}
				unpacked_from_workers = true;
				work.worker_batches = worker_batches;
				work.worker_bucket_ranges = worker_bucket_ranges;
			}
		}
		#[cfg(feature = "parallel")]
		let run_fallback = !unpacked_from_workers;
		#[cfg(not(feature = "parallel"))]
		let run_fallback = true;
		if run_fallback {
			for _ in 0..velocity_iterations {
				solve_contact_buckets(
					&mut cached,
					contact_colors.as_ref(),
					&mut contact_batches,
					&bucket_batch_ranges,
					&mut work.bodies,
					&mut atomic_vels,
					&mut vels_in_atomic,
					true,
					thread_count,
				);
			}
			for _ in 0..2 {
				solve_contact_buckets(
					&mut cached,
					contact_colors.as_ref(),
					&mut contact_batches,
					&bucket_batch_ranges,
					&mut work.bodies,
					&mut atomic_vels,
					&mut vels_in_atomic,
					false,
					thread_count,
				);
			}
			if !contact_batches.is_empty() {
				unpack_contact_batches_impulses(&contact_batches, &mut cached);
			}
		}
	}
	if !work.joints.is_empty() && !contact_batches.is_empty() {
		unpack_contact_batches_impulses(&contact_batches, &mut cached);
	}
	#[cfg(feature = "parallel")]
	ensure_body_vels(&mut vels_in_atomic, &mut atomic_vels, &mut work.bodies);
	work.cached_contacts = cached;
	work.contact_batches = contact_batches;
	work.bucket_batch_ranges = bucket_batch_ranges;
	#[cfg(feature = "parallel")]
	{
		work.atomic_vels = atomic_vels;
	}
	work.contact_colors = contact_colors;
	work.active_contact_count = active_count;

	#[cfg(feature = "parallel")]
	if thread_count > 1 && work.bodies.len() >= MIN_RAYON_BUCKET_SIZE {
		let chunk = work
			.bodies
			.len()
			.div_ceil(thread_count.max(1))
			.max(MIN_RAYON_CHUNK_SIZE);
		work.bodies.par_chunks_mut(chunk).for_each(|slice| {
			for sb in slice {
				apply_body_cleanup(sb);
			}
		});
		return;
	}
	for sb in &mut work.bodies {
		apply_body_cleanup(sb);
	}
}

#[cfg(feature = "parallel")]
type ContactBucketScratch = AtomicSolverVel;
#[cfg(not(feature = "parallel"))]
type ContactBucketScratch = ();

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "parallel"), allow(unused_variables, unused_mut))]
fn solve_contact_buckets(
	cached: &mut [PrecomputedManifold],
	contact_colors: Option<&ColorBuckets>,
	contact_batches: &mut [ContactBatch4],
	bucket_batch_ranges: &[(usize, usize, usize, usize)],
	bodies: &mut [SolverBody],
	atomic_vels: &mut Vec<ContactBucketScratch>,
	vels_in_atomic: &mut bool,
	use_bias: bool,
	thread_count: usize,
) {
	if let Some(colors) = contact_colors {
		#[cfg(feature = "parallel")]
		if thread_count > 1 && colors.max_bucket_len >= MIN_RAYON_BUCKET_SIZE {
			ensure_atomic_vels(vels_in_atomic, bodies, atomic_vels);
			let bodies_ref: &[SolverBody] = bodies;
			let vels_ref: &[AtomicSolverVel] = &atomic_vels[..bodies.len()];
			for &(b_start, b_end, tail_start, tail_end) in bucket_batch_ranges {
				let bucket_len = (b_end - b_start) * 4 + (tail_end - tail_start);
				if bucket_len >= MIN_RAYON_BUCKET_SIZE && b_end > b_start {
					let batch_chunk = (b_end - b_start)
						.div_ceil(thread_count.max(1))
						.max((MIN_RAYON_CHUNK_SIZE / 4).max(1));
					contact_batches[b_start..b_end].par_chunks_mut(batch_chunk).for_each(|bs| {
						for b in bs {
							solve_contact_velocity_4wide_atomic(b, vels_ref, use_bias);
						}
					});
				} else {
					for b in &mut contact_batches[b_start..b_end] {
						solve_contact_velocity_4wide_atomic(b, vels_ref, use_bias);
					}
				}
				for pm in &mut cached[tail_start..tail_end] {
					solve_contact_velocity_atomic(pm, bodies_ref, vels_ref, use_bias);
				}
			}
			return;
		}
		#[cfg(feature = "parallel")]
		ensure_body_vels(vels_in_atomic, atomic_vels, bodies);
		for &(b_start, b_end, tail_start, tail_end) in bucket_batch_ranges {
			for b in &mut contact_batches[b_start..b_end] {
				solve_contact_velocity_4wide(b, bodies, use_bias);
			}
			for pm in &mut cached[tail_start..tail_end] {
				solve_contact_velocity(pm, bodies, use_bias);
			}
		}
	} else {
		#[cfg(feature = "parallel")]
		ensure_body_vels(vels_in_atomic, atomic_vels, bodies);
		for pm in cached {
			solve_contact_velocity(pm, bodies, use_bias);
		}
	}
}
