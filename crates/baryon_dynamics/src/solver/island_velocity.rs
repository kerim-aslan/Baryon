// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::coloring::{COLORING_THRESHOLD, ColorBuckets, apply_permutation_in_place, color_constraints};
use super::contact::{prestep_contact, solve_contact_velocity, warm_start_contact_core};
use super::joints::{evaluate_joint_reactions_and_breakage, prepare_and_warm_start_joint, solve_joint_velocity};
use super::pcg::{solve_ball_socket_velocity_pcg, solve_distance_velocity_pcg};
use super::types::{IslandWork, PrecomputedManifold, SolverBody};
#[cfg(feature = "parallel")]
use super::types::VelPair;
use crate::joint::{Joint, JointKind};
use baryon_collision::ContactManifold;
use baryon_core::{LockAxis, PhysicsConstants};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::time::Instant;

#[cfg(feature = "parallel")]
use super::coloring::{MIN_RAYON_BUCKET_SIZE, MIN_RAYON_CHUNK_SIZE};
#[cfg(feature = "parallel")]
use super::contact::solve_contact_velocity_split;
#[cfg(feature = "parallel")]
use super::joints::{prepare_and_warm_start_joint_split, solve_joint_velocity_split};

#[derive(Clone)]
struct ColoredJoint {
	orig_j_idx: usize,
	ia: usize,
	ib: usize,
	joint: Joint,
}

#[cfg(feature = "parallel")]
#[inline]
fn scatter_vel_pairs_to_indices(bodies: &mut [SolverBody], indices: &[(usize, usize)], vel_pairs: &[VelPair]) {
	for (vp, &(ia, ib)) in vel_pairs.iter().zip(indices.iter()) {
		if ia == ib {
			continue;
		}
		if bodies[ia].is_dynamic {
			bodies[ia].linear_velocity = vp.va;
			bodies[ia].angular_velocity = vp.wa;
		}
		if bodies[ib].is_dynamic {
			bodies[ib].linear_velocity = vp.vb;
			bodies[ib].angular_velocity = vp.wb;
		}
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
	let mut vel_pairs = core::mem::take(&mut work.vel_pairs);
	#[cfg(not(feature = "parallel"))]
	let mut vel_pairs: Vec<()> = Vec::new();
	let mut cached = core::mem::take(&mut work.cached_contacts);
	cached.clear();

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
		if vel_pairs.len() < colors.max_bucket_len {
			vel_pairs.resize(colors.max_bucket_len, VelPair::default());
		}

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

		for &(start, end) in &colors.ranges {
			#[cfg(feature = "parallel")]
			let len = end - start;
			#[cfg(feature = "parallel")]
			if thread_count > 1 && len >= MIN_RAYON_BUCKET_SIZE {
				let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
				let bodies_ref = &work.bodies;
				cached[start..end]
					.par_chunks(chunk)
					.zip(vel_pairs[..len].par_chunks_mut(chunk))
					.for_each(|(pms, vps)| {
						for (pm, out_vp) in pms.iter().zip(vps.iter_mut()) {
							let (ba, bb) = (&bodies_ref[pm.idx_a], &bodies_ref[pm.idx_b]);
							let mut vp = VelPair {
								va: ba.linear_velocity,
								wa: ba.angular_velocity,
								vb: bb.linear_velocity,
								wb: bb.angular_velocity,
							};
							warm_start_contact_core(pm, ba, bb, &mut vp.va, &mut vp.wa, &mut vp.vb, &mut vp.wb);
							*out_vp = vp;
						}
					});
				scatter_vel_pairs_to_indices(&mut work.bodies, &work.manifold_indices[start..end], &vel_pairs[..len]);
				continue;
			}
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

	let has_joints = !work.joints.is_empty();
	if has_joints {
		if work.joints.len() < COLORING_THRESHOLD {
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
			if vel_pairs.len() < ws_colors.max_bucket_len {
				vel_pairs.resize(ws_colors.max_bucket_len, VelPair::default());
			}
			#[cfg(feature = "parallel")]
			let mut ws_joints: Vec<Joint> = Vec::new();
			#[cfg(feature = "parallel")]
			let mut ws_indices: Vec<(usize, usize)> = Vec::new();
			for &(start, end) in &ws_colors.ranges {
				#[cfg(feature = "parallel")]
				let len = end - start;
				#[cfg(feature = "parallel")]
				if thread_count > 1 && len >= MIN_RAYON_BUCKET_SIZE {
					ws_joints.clear();
					ws_indices.clear();
					ws_joints.reserve(len);
					ws_indices.reserve(len);
					for &orig_j_idx in &ws_colors.order[start..end] {
						ws_joints.push(work.joints[orig_j_idx].1.clone());
						ws_indices.push(work.joint_indices[orig_j_idx]);
					}
					let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
					let bodies_ref = &work.bodies;
					ws_joints
						.par_chunks_mut(chunk)
						.zip(ws_indices.par_chunks(chunk))
						.zip(vel_pairs[..len].par_chunks_mut(chunk))
						.for_each(|((js, idxs), vps)| {
							for ((joint, &(ia, ib)), out_vp) in js.iter_mut().zip(idxs.iter()).zip(vps.iter_mut()) {
								let (ba, bb) = (&bodies_ref[ia], &bodies_ref[ib]);
								let mut vp = VelPair {
									va: ba.linear_velocity,
									wa: ba.angular_velocity,
									vb: bb.linear_velocity,
									wb: bb.angular_velocity,
								};
								prepare_and_warm_start_joint_split(joint, ia, ib, bodies_ref, &mut vp, delta_time);
								*out_vp = vp;
							}
						});
					scatter_vel_pairs_to_indices(&mut work.bodies, &ws_indices, &vel_pairs[..len]);
					for (&orig_j_idx, j) in ws_colors.order[start..end].iter().zip(ws_joints.drain(..)) {
						work.joints[orig_j_idx].1 = j;
					}
					continue;
				}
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
				#[cfg(feature = "parallel")]
				if vel_pairs.len() < colors.max_bucket_len {
					vel_pairs.resize(colors.max_bucket_len, VelPair::default());
				}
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
				&mut work.bodies,
				&mut vel_pairs,
				true,
				thread_count,
			);

			if use_bs_pcg {
				solve_ball_socket_velocity_pcg(&mut work.joints, &work.joint_indices, &mut work.bodies, &mut scratch);
			}
			if use_dist_pcg {
				solve_distance_velocity_pcg(&mut work.joints, &work.joint_indices, &mut work.bodies, &mut scratch);
			}

			if let Some((ref colors, ref mut items)) = non_pcg_colored {
				for &(start, end) in &colors.ranges {
					#[cfg(feature = "parallel")]
					let len = end - start;
					#[cfg(feature = "parallel")]
					if thread_count > 1 && len >= MIN_RAYON_BUCKET_SIZE {
						let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
						let bodies_ref = &work.bodies;
						items[start..end]
							.par_chunks_mut(chunk)
							.zip(vel_pairs[..len].par_chunks_mut(chunk))
							.for_each(|(js, vps)| {
								for (cj, out_vp) in js.iter_mut().zip(vps.iter_mut()) {
									let (ba, bb) = (&bodies_ref[cj.ia], &bodies_ref[cj.ib]);
									let mut vp = VelPair {
										va: ba.linear_velocity,
										wa: ba.angular_velocity,
										vb: bb.linear_velocity,
										wb: bb.angular_velocity,
									};
									solve_joint_velocity_split(
										&mut cj.joint,
										cj.ia,
										cj.ib,
										bodies_ref,
										&mut vp,
										delta_time,
									);
									*out_vp = vp;
								}
							});
						for (vp, cj) in vel_pairs[..len].iter().zip(&items[start..end]) {
							if cj.ia == cj.ib {
								continue;
							}
							if work.bodies[cj.ia].is_dynamic {
								work.bodies[cj.ia].linear_velocity = vp.va;
								work.bodies[cj.ia].angular_velocity = vp.wa;
							}
							if work.bodies[cj.ib].is_dynamic {
								work.bodies[cj.ib].linear_velocity = vp.vb;
								work.bodies[cj.ib].angular_velocity = vp.wb;
							}
						}
						continue;
					}
					for cj in &mut items[start..end] {
						solve_joint_velocity(&mut cj.joint, &mut work.bodies, cj.ia, cj.ib, delta_time);
					}
				}
			} else {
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
				&mut work.bodies,
				&mut vel_pairs,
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
		for _ in 0..velocity_iterations {
			solve_contact_buckets(
				&mut cached,
				contact_colors.as_ref(),
				&mut work.bodies,
				&mut vel_pairs,
				true,
				thread_count,
			);
		}
		for _ in 0..2 {
			solve_contact_buckets(
				&mut cached,
				contact_colors.as_ref(),
				&mut work.bodies,
				&mut vel_pairs,
				false,
				thread_count,
			);
		}
	}
	work.cached_contacts = cached;
	#[cfg(feature = "parallel")]
	{
		work.vel_pairs = vel_pairs;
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
type ContactBucketScratch = VelPair;
#[cfg(not(feature = "parallel"))]
type ContactBucketScratch = ();

#[cfg_attr(not(feature = "parallel"), allow(unused_variables, unused_mut))]
fn solve_contact_buckets(
	cached: &mut [PrecomputedManifold],
	contact_colors: Option<&ColorBuckets>,
	bodies: &mut [SolverBody],
	vel_pairs: &mut [ContactBucketScratch],
	use_bias: bool,
	thread_count: usize,
) {
	if let Some(colors) = contact_colors {
		for &(start, end) in &colors.ranges {
			#[cfg(feature = "parallel")]
			let len = end - start;
			#[cfg(feature = "parallel")]
			if thread_count > 1 && len >= MIN_RAYON_BUCKET_SIZE {
				let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
				let bodies_ref: &[SolverBody] = bodies;
				cached[start..end]
					.par_chunks_mut(chunk)
					.zip(vel_pairs[..len].par_chunks_mut(chunk))
					.for_each(|(pms, vps)| {
						for (pm, out_vp) in pms.iter_mut().zip(vps.iter_mut()) {
							let ba = &bodies_ref[pm.idx_a];
							let bb = &bodies_ref[pm.idx_b];
							let mut vp = VelPair {
								va: ba.linear_velocity,
								wa: ba.angular_velocity,
								vb: bb.linear_velocity,
								wb: bb.angular_velocity,
							};
							solve_contact_velocity_split(pm, bodies_ref, &mut vp, use_bias);
							*out_vp = vp;
						}
					});
				for (vp, pm) in vel_pairs[..len].iter().zip(&cached[start..end]) {
					if pm.idx_a == pm.idx_b {
						continue;
					}
					if bodies[pm.idx_a].is_dynamic {
						bodies[pm.idx_a].linear_velocity = vp.va;
						bodies[pm.idx_a].angular_velocity = vp.wa;
					}
					if bodies[pm.idx_b].is_dynamic {
						bodies[pm.idx_b].linear_velocity = vp.vb;
						bodies[pm.idx_b].angular_velocity = vp.wb;
					}
				}
				continue;
			}
			for pm in &mut cached[start..end] {
				solve_contact_velocity(pm, bodies, use_bias);
			}
		}
	} else {
		for pm in cached {
			solve_contact_velocity(pm, bodies, use_bias);
		}
	}
}
