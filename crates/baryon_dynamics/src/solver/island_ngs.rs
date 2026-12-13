// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::coloring::{COLORING_THRESHOLD, ColorBuckets, color_constraints};
use super::contact::{NgsManifold, build_ngs_manifold, solve_ngs_manifold};
use super::joints::solve_joint_position_ngs;
use super::pcg::{solve_ball_socket_position_pcg, solve_distance_position_pcg};
use super::types::{IslandWork, SolverBody};
use crate::joint::JointKind;
use crate::storage::BodyStorage;
use baryon_collision::ContactManifold;
use baryon_core::BodyType;
use baryon_math::{Mat3, Pose};
use bumpalo::collections::Vec as BumpVec;

#[cfg(feature = "parallel")]
use super::coloring::{MIN_RAYON_BUCKET_SIZE, MIN_RAYON_CHUNK_SIZE};
#[cfg(feature = "parallel")]
use super::contact::solve_ngs_manifold_split;
#[cfg(feature = "parallel")]
use super::joints::solve_joint_position_ngs_split;
#[cfg(feature = "parallel")]
use super::types::NgsPair;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::time::Instant;

#[derive(Clone, Copy)]
struct ColoredItem {
	idx: usize,
	ia: usize,
	ib: usize,
}

#[cfg(feature = "parallel")]
#[derive(Clone, Copy)]
struct NgsPosePair {
	pose_a: Pose,
	pose_b: Pose,
	changed: bool,
}

#[cfg(feature = "parallel")]
#[inline]
fn scatter_ngs_pose_pairs(poses: &mut [Pose], manifolds: &[NgsManifold], pairs: &[NgsPosePair]) {
	for (nm, np) in manifolds.iter().zip(pairs.iter()) {
		if !np.changed {
			continue;
		}
		if nm.dyn_a {
			poses[nm.idx_a as usize] = np.pose_a;
		}
		if nm.dyn_b {
			poses[nm.idx_b as usize] = np.pose_b;
		}
	}
}

#[cfg(feature = "parallel")]
#[inline]
fn scatter_ngs_pairs(bodies: &mut [SolverBody], items: &[ColoredItem], ngs_pairs: &[NgsPair]) {
	for (np, item) in ngs_pairs.iter().zip(items.iter()) {
		if item.ia == item.ib {
			continue;
		}
		if bodies[item.ia].is_dynamic {
			bodies[item.ia].pose = np.pose_a;
			bodies[item.ia].inv_inertia = np.inv_i_a;
			bodies[item.ia].mass_props.inverse_inertia_tensor = np.inv_i_a;
		}
		if bodies[item.ib].is_dynamic {
			bodies[item.ib].pose = np.pose_b;
			bodies[item.ib].inv_inertia = np.inv_i_b;
			bodies[item.ib].mass_props.inverse_inertia_tensor = np.inv_i_b;
		}
	}
}

#[inline]
fn sync_poses_to_bodies(bodies: &mut [SolverBody], poses: &[Pose]) {
	for (sb, &pose) in bodies.iter_mut().zip(poses.iter()) {
		if sb.is_dynamic && pose.orientation != sb.pose.orientation {
			sb.mass_props
				.update_world_inertia(pose.orientation, BodyType::Dynamic, sb.locked_axes);
			sb.inv_inertia = sb.mass_props.inverse_inertia_tensor;
		}
		sb.pose = pose;
	}
}

#[cfg(feature = "parallel")]
const NGS_MULTI_ISLAND_PAR_MIN_CONSTRAINTS: usize = 64;
#[cfg(feature = "parallel")]
const NGS_BODY_SYNC_PAR_THRESHOLD: usize = 512;

#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
fn sync_island_poses(work: &mut IslandWork, storage: &BodyStorage, inner_threads: usize) {
	#[cfg(feature = "parallel")]
	if inner_threads > 1 && work.bodies.len() >= NGS_BODY_SYNC_PAR_THRESHOLD {
		work.bodies
			.par_iter_mut()
			.zip(work.body_sources.par_iter())
			.for_each(|(sb, &(_, d))| {
				sb.pose = storage.poses[d];
				if sb.is_dynamic {
					let inv_i = storage.masses[d].inverse_inertia_tensor;
					sb.inv_inertia = inv_i;
					sb.mass_props.inverse_inertia_tensor = inv_i;
				}
			});
		return;
	}

	for (sb, &(_, d)) in work.bodies.iter_mut().zip(work.body_sources.iter()) {
		sb.pose = storage.poses[d];
		if sb.is_dynamic {
			let inv_i = storage.masses[d].inverse_inertia_tensor;
			sb.inv_inertia = inv_i;
			sb.mass_props.inverse_inertia_tensor = inv_i;
		}
	}
}

#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
pub(super) fn solve_islands_positions_ngs(
	active_works: &mut [IslandWork],
	storage: &BodyStorage,
	store_manifolds: &[ContactManifold],
	delta_time: f32,
	position_iterations: usize,
	active_constraint_count: usize,
	thread_count: usize,
) {
	#[cfg(feature = "parallel")]
	if thread_count > 1 && active_works.len() > 1 && active_constraint_count >= NGS_MULTI_ISLAND_PAR_MIN_CONSTRAINTS {
		if active_works.len() >= thread_count * 2 {
			active_works.par_iter_mut().for_each(|work| {
				sync_island_poses(work, storage, 1);
				solve_single_island_positions_ngs(work, store_manifolds, delta_time, position_iterations, 1);
			});
		} else {
			let inner_threads = thread_count.div_ceil(active_works.len());
			active_works.par_iter_mut().for_each(|work| {
				sync_island_poses(work, storage, inner_threads);
				solve_single_island_positions_ngs(
					work,
					store_manifolds,
					delta_time,
					position_iterations,
					inner_threads,
				);
			});
		}
		return;
	}

	for work in active_works.iter_mut() {
		sync_island_poses(work, storage, thread_count);
		solve_single_island_positions_ngs(work, store_manifolds, delta_time, position_iterations, thread_count);
	}
}

#[allow(clippy::too_many_lines)]
#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
pub(super) fn solve_single_island_positions_ngs(
	work: &mut IslandWork,
	store_manifolds: &[ContactManifold],
	delta_time: f32,
	position_iterations: usize,
	thread_count: usize,
) {
	work.last_ngs_coloring_ms = 0.0;
	work.last_ngs_color_buckets = 0;
	if delta_time <= 0.0
		|| position_iterations == 0
		|| (work.manifold_store_indices.is_empty() && work.joints.is_empty())
	{
		return;
	}

	let mut bump = core::mem::take(&mut work.scratch_bump);
	bump.reset();
	{
		let reused_contact_colors = work.contact_colors.take();
		let has_contacts = !work.manifold_store_indices.is_empty();
		let mut poses: BumpVec<'_, Pose> =
			BumpVec::with_capacity_in(if has_contacts { work.bodies.len() } else { 0 }, &bump);
		let mut inv_inertias: BumpVec<'_, Mat3> =
			BumpVec::with_capacity_in(if has_contacts { work.bodies.len() } else { 0 }, &bump);
		let mut ngs_manifolds: BumpVec<'_, NgsManifold> = BumpVec::with_capacity_in(
			if has_contacts {
				work.manifold_store_indices.len()
			} else {
				0
			},
			&bump,
		);
		let mut contact_colors_owned: Option<ColorBuckets> = None;

		if has_contacts {
			for sb in &work.bodies {
				poses.push(sb.pose);
				inv_inertias.push(sb.inv_inertia);
			}

			if let Some(ref colors) = reused_contact_colors {
				work.last_ngs_color_buckets += colors.ranges.len();
				for (m_idx, &si) in work.manifold_store_indices.iter().enumerate() {
					let (ia, ib) = work.manifold_indices[m_idx];
					let nm = build_ngs_manifold(&store_manifolds[si], ia, ib, &work.bodies[ia], &work.bodies[ib])
						.unwrap_or_else(|| NgsManifold::inactive(ia, ib));
					ngs_manifolds.push(nm);
				}
			} else {
				let mut raw_manifolds: BumpVec<'_, NgsManifold> =
					BumpVec::with_capacity_in(work.manifold_store_indices.len(), &bump);
				for (m_idx, &si) in work.manifold_store_indices.iter().enumerate() {
					let (ia, ib) = work.manifold_indices[m_idx];
					if let Some(nm) =
						build_ngs_manifold(&store_manifolds[si], ia, ib, &work.bodies[ia], &work.bodies[ib])
					{
						raw_manifolds.push(nm);
					}
				}
				if raw_manifolds.len() >= COLORING_THRESHOLD {
					let t_col0 = Instant::now();
					let colors = color_constraints(
						work.bodies.len(),
						|idx| work.bodies[idx].is_dynamic,
						raw_manifolds
							.iter()
							.enumerate()
							.map(|(idx, nm)| (idx, (nm.idx_a as usize, nm.idx_b as usize))),
						raw_manifolds.len(),
					);
					work.last_ngs_coloring_ms += t_col0.elapsed().as_secs_f64() * 1000.0;
					work.last_ngs_color_buckets += colors.ranges.len();
					for &idx in &colors.order {
						ngs_manifolds.push(raw_manifolds[idx]);
					}
					contact_colors_owned = Some(colors);
				} else {
					ngs_manifolds = raw_manifolds;
				}
			}
		}

		#[cfg(feature = "parallel")]
		let mut ngs_pose_pairs: BumpVec<'_, NgsPosePair> = {
			let max_bucket = reused_contact_colors
				.as_ref()
				.map_or(0, |c| c.max_bucket_len)
				.max(contact_colors_owned.as_ref().map_or(0, |c| c.max_bucket_len));
			let mut pairs = BumpVec::with_capacity_in(max_bucket, &bump);
			pairs.resize(
				max_bucket,
				NgsPosePair {
					pose_a: Pose::IDENTITY,
					pose_b: Pose::IDENTITY,
					changed: false,
				},
			);
			pairs
		};

		let has_joints = !work.joints.is_empty();
		let mut use_bs_pcg = false;
		let mut use_dist_pcg = false;
		let mut non_pcg_indices: BumpVec<'_, usize> = BumpVec::with_capacity_in(work.joints.len(), &bump);
		let mut joint_colored: Option<(ColorBuckets, BumpVec<'_, ColoredItem>)> = None;

		if has_joints {
			let raw_bs_count = work
				.joints
				.iter()
				.filter(|(_, j)| {
					j.common.is_enabled && !j.common.is_broken && matches!(j.kind, JointKind::BallSocket { .. })
				})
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
			use_bs_pcg = raw_bs_count >= 2;
			use_dist_pcg = raw_dist_count >= 2;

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
				non_pcg_indices.push(j_idx);
			}

			if non_pcg_indices.len() >= COLORING_THRESHOLD {
				let t_col0 = Instant::now();
				let colors = color_constraints(
					work.bodies.len(),
					|idx| work.bodies[idx].is_dynamic,
					non_pcg_indices.iter().map(|&j_idx| (j_idx, work.joint_indices[j_idx])),
					non_pcg_indices.len(),
				);
				work.last_ngs_coloring_ms += t_col0.elapsed().as_secs_f64() * 1000.0;
				work.last_ngs_color_buckets += colors.ranges.len();
				let mut items = BumpVec::with_capacity_in(colors.order.len(), &bump);
				for &j_idx in &colors.order {
					let (ia, ib) = work.joint_indices[j_idx];
					items.push(ColoredItem { idx: j_idx, ia, ib });
				}
				joint_colored = Some((colors, items));
			}
		}

		#[cfg(feature = "parallel")]
		let mut ngs_pairs = if has_joints && joint_colored.is_some() {
			let mut pairs = core::mem::take(&mut work.ngs_pairs);
			let max_bucket = joint_colored.as_ref().map_or(0, |(c, _)| c.max_bucket_len);
			if pairs.len() < max_bucket {
				pairs.resize(max_bucket, NgsPair::default());
			}
			Some(pairs)
		} else {
			None
		};

		let mut scratch = if use_bs_pcg || use_dist_pcg {
			Some(core::mem::take(&mut work.pcg_scratch))
		} else {
			None
		};

		let contact_ranges = reused_contact_colors
			.as_ref()
			.or(contact_colors_owned.as_ref())
			.map(|c| c.ranges.as_slice());

		for iter in 0..position_iterations {
			if !ngs_manifolds.is_empty() {
				if let Some(ranges) = contact_ranges {
					for &(start, end) in ranges {
						#[cfg(feature = "parallel")]
						let len = end - start;
						#[cfg(feature = "parallel")]
						if thread_count > 1 && len >= MIN_RAYON_BUCKET_SIZE {
							let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
							let poses_ref: &[Pose] = &poses;
							let inv_i_ref: &[Mat3] = &inv_inertias;
							ngs_manifolds[start..end]
								.par_chunks(chunk)
								.zip(ngs_pose_pairs[..len].par_chunks_mut(chunk))
								.for_each(|(nms, pairs)| {
									for (nm, out_np) in nms.iter().zip(pairs.iter_mut()) {
										let (pose_a, pose_b, changed) =
											solve_ngs_manifold_split(nm, poses_ref, inv_i_ref);
										*out_np = NgsPosePair {
											pose_a,
											pose_b,
											changed,
										};
									}
								});
							scatter_ngs_pose_pairs(&mut poses, &ngs_manifolds[start..end], &ngs_pose_pairs[..len]);
							continue;
						}
						for nm in &ngs_manifolds[start..end] {
							solve_ngs_manifold(nm, &mut poses, &inv_inertias);
						}
					}
				} else {
					for nm in &ngs_manifolds {
						solve_ngs_manifold(nm, &mut poses, &inv_inertias);
					}
				}
			}

			if has_joints {
				if !ngs_manifolds.is_empty() {
					sync_poses_to_bodies(&mut work.bodies, &poses);
				}

				if use_bs_pcg && let Some(ref mut pcg_scratch) = scratch {
					solve_ball_socket_position_pcg(&work.joints, &work.joint_indices, &mut work.bodies, pcg_scratch);
				}
				if use_dist_pcg && let Some(ref mut pcg_scratch) = scratch {
					solve_distance_position_pcg(&work.joints, &work.joint_indices, &mut work.bodies, pcg_scratch);
				}

				if let Some((ref colors, ref items)) = joint_colored {
					for &(start, end) in &colors.ranges {
						#[cfg(feature = "parallel")]
						let len = end - start;
						#[cfg(feature = "parallel")]
						if thread_count > 1
							&& len >= MIN_RAYON_BUCKET_SIZE
							&& let Some(ref mut pairs) = ngs_pairs
						{
							let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
							let bodies_ref = &work.bodies;
							let joints_ref = &work.joints;
							items[start..end]
								.par_chunks(chunk)
								.zip(pairs[..len].par_chunks_mut(chunk))
								.for_each(|(js, nps)| {
									for (item, out_np) in js.iter().zip(nps.iter_mut()) {
										let (ba, bb) = (&bodies_ref[item.ia], &bodies_ref[item.ib]);
										let mut np = NgsPair {
											pose_a: ba.pose,
											inv_i_a: ba.inv_inertia,
											pose_b: bb.pose,
											inv_i_b: bb.inv_inertia,
										};
										solve_joint_position_ngs_split(
											&joints_ref[item.idx].1,
											item.ia,
											item.ib,
											bodies_ref,
											&mut np,
										);
										*out_np = np;
									}
								});
							scatter_ngs_pairs(&mut work.bodies, &items[start..end], &pairs[..len]);
							continue;
						}
						for item in &items[start..end] {
							solve_joint_position_ngs(&work.joints[item.idx].1, &mut work.bodies, item.ia, item.ib);
						}
					}
				} else {
					for &j_idx in &non_pcg_indices {
						let (ia, ib) = work.joint_indices[j_idx];
						solve_joint_position_ngs(&work.joints[j_idx].1, &mut work.bodies, ia, ib);
					}
				}

				if !ngs_manifolds.is_empty() && iter + 1 < position_iterations {
					for (i, sb) in work.bodies.iter().enumerate() {
						poses[i] = sb.pose;
						inv_inertias[i] = sb.inv_inertia;
					}
				}
			}
		}

		if !has_joints && !ngs_manifolds.is_empty() {
			sync_poses_to_bodies(&mut work.bodies, &poses);
		}

		#[cfg(feature = "parallel")]
		if let Some(pairs) = ngs_pairs {
			work.ngs_pairs = pairs;
		}
		if let Some(pcg_scratch) = scratch {
			work.pcg_scratch = pcg_scratch;
		}
		work.contact_colors = reused_contact_colors;
	}
	bump.reset();
	work.scratch_bump = bump;
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::solver::types::SolverBody;
	use baryon_collision::ContactPoint;
	use baryon_core::{BodyHandle, BodyState, BodyType, MassProps, Material, Motion};
	use baryon_math::{Pose, Vec3};

	fn make_work_with_penetration(pen: f32) -> (IslandWork, Vec<ContactManifold>) {
		let mut work = IslandWork::default();
		let dyn_body = SolverBody::from_components(
			BodyHandle::default(),
			&Pose::from_position(Vec3::new(0.0, 1.0 - pen, 0.0)),
			&Motion::default(),
			&MassProps::default(),
			&Material::default(),
			&BodyState::default(),
		);
		let static_body = SolverBody::from_components(
			BodyHandle::default(),
			&Pose::IDENTITY,
			&Motion::default(),
			&MassProps::default(),
			&Material::default(),
			&BodyState {
				body_type: BodyType::Static,
				..BodyState::default()
			},
		);
		work.bodies.push(dyn_body);
		work.bodies.push(static_body);
		work.manifold_indices.push((0, 1));
		work.manifold_store_indices.push(0);

		let mut m = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
		m.normal = Vec3::Y;
		m.penetration = pen;
		m.compute_tangents();
		m.add_contact(ContactPoint {
			world_position: Vec3::new(0.0, 0.5, 0.0),
			local_point_a: Vec3::new(0.0, -0.5, 0.0),
			local_point_b: Vec3::new(0.0, 0.5, 0.0),
			penetration: pen,
			..Default::default()
		});
		(work, vec![m])
	}

	#[test]
	fn island_ngs_reduces_penetration_and_is_deterministic_across_threads() {
		let (mut w1, manifolds) = make_work_with_penetration(0.15);
		let (mut w4, _) = make_work_with_penetration(0.15);
		let y_before = w1.bodies[0].pose.position.y;

		solve_single_island_positions_ngs(&mut w1, &manifolds, 1.0 / 60.0, 6, 1);
		solve_single_island_positions_ngs(&mut w4, &manifolds, 1.0 / 60.0, 6, 4);

		assert!(w1.bodies[0].pose.position.y > y_before + 0.05, "NGS must push penetrating box up");
		assert!(w1.bodies[0].pose.position.is_finite());
		assert_eq!(w1.bodies[0].pose.position.to_array(), w4.bodies[0].pose.position.to_array());
		assert_eq!(w1.bodies[1].pose.position, Vec3::ZERO, "static body must not move");
	}

	#[test]
	fn island_ngs_early_outs_within_slop_without_modifying_pose_or_inertia() {
		let pen = baryon_core::PhysicsConstants::LINEAR_SLOP * 0.5;
		let (mut work, manifolds) = make_work_with_penetration(pen);
		let pose_before = work.bodies[0].pose;
		let inv_i_before = work.bodies[0].inv_inertia;
		let mp_inv_i_before = work.bodies[0].mass_props.inverse_inertia_tensor;

		solve_single_island_positions_ngs(&mut work, &manifolds, 1.0 / 60.0, 4, 1);

		assert_eq!(work.bodies[0].pose, pose_before);
		assert_eq!(work.bodies[0].inv_inertia, inv_i_before);
		assert_eq!(work.bodies[0].mass_props.inverse_inertia_tensor, mp_inv_i_before);
	}

	fn make_dyn_dyn_4contact_work(pen: f32) -> (IslandWork, Vec<ContactManifold>) {
		let mut work = IslandWork::default();
		let mut mp = MassProps::default();
		mp.inverse_local_inertia_tensor = Mat3::from_diagonal(Vec3::new(1.0, 2.0, 3.0));
		mp.update_world_inertia(baryon_math::Quat::IDENTITY, BodyType::Dynamic, baryon_core::LockAxis::empty());

		let body_a = SolverBody::from_components(
			BodyHandle::default(),
			&Pose::from_position(Vec3::new(0.0, 1.0 - pen, 0.0)),
			&Motion::default(),
			&mp,
			&Material::default(),
			&BodyState::default(),
		);
		let body_b = SolverBody::from_components(
			BodyHandle::default(),
			&Pose::IDENTITY,
			&Motion::default(),
			&mp,
			&Material::default(),
			&BodyState::default(),
		);
		work.bodies.push(body_a);
		work.bodies.push(body_b);
		work.manifold_indices.push((0, 1));
		work.manifold_store_indices.push(0);

		let mut m = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
		m.normal = Vec3::Y;
		m.penetration = pen;
		m.compute_tangents();
		let offsets = [
			(Vec3::new(-0.3, -0.5, -0.3), Vec3::new(-0.3, 0.5, -0.3), pen),
			(Vec3::new(0.5, -0.5, -0.3), Vec3::new(0.5, 0.5, -0.3), pen * 0.5),
			(Vec3::new(0.4, -0.5, 0.4), Vec3::new(0.4, 0.5, 0.4), pen * 0.8),
			(Vec3::new(-0.2, -0.5, 0.4), Vec3::new(-0.2, 0.5, 0.4), pen * 0.3),
		];
		for (la, lb, p) in offsets {
			m.add_contact(ContactPoint {
				world_position: Vec3::new(la.x, 0.5, la.z),
				local_point_a: la,
				local_point_b: lb,
				penetration: p,
				..Default::default()
			});
		}
		(work, vec![m])
	}

	#[test]
	fn island_ngs_dyn_dyn_4contact_updates_inertia_and_is_deterministic() {
		let (mut w1, manifolds) = make_dyn_dyn_4contact_work(0.12);
		let (mut w4, _) = make_dyn_dyn_4contact_work(0.12);

		let sep_before = w1.bodies[0].pose.position.y - w1.bodies[1].pose.position.y;
		solve_single_island_positions_ngs(&mut w1, &manifolds, 1.0 / 60.0, 4, 1);
		solve_single_island_positions_ngs(&mut w4, &manifolds, 1.0 / 60.0, 4, 4);

		let sep_after = w1.bodies[0].pose.position.y - w1.bodies[1].pose.position.y;
		assert!(sep_after > sep_before + 0.02, "NGS must separate dynamic bodies");
		assert_eq!(w1.bodies[0].pose.position.to_array(), w4.bodies[0].pose.position.to_array());
		assert_eq!(
			w1.bodies[0].pose.orientation.to_array(),
			w4.bodies[0].pose.orientation.to_array()
		);
		assert_eq!(w1.bodies[1].pose.position.to_array(), w4.bodies[1].pose.position.to_array());
		assert_eq!(
			w1.bodies[1].pose.orientation.to_array(),
			w4.bodies[1].pose.orientation.to_array()
		);

		for sb in &w1.bodies {
			assert_eq!(sb.inv_inertia, sb.mass_props.inverse_inertia_tensor);
			let mut expected = sb.mass_props;
			expected.update_world_inertia(sb.pose.orientation, BodyType::Dynamic, sb.locked_axes);
			assert_eq!(sb.inv_inertia, expected.inverse_inertia_tensor);
		}
	}
}
