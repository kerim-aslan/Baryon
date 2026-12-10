// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::coloring::{COLORING_THRESHOLD, ColorBuckets, color_constraints};
use super::contact::solve_contact_position_ngs;
use super::joints::solve_joint_position_ngs;
use super::pcg::{solve_ball_socket_position_pcg, solve_distance_position_pcg};
use super::types::IslandWork;
use crate::joint::JointKind;
use crate::storage::BodyStorage;
use baryon_collision::ContactManifold;
use bumpalo::collections::Vec as BumpVec;

#[cfg(feature = "parallel")]
use super::coloring::{MIN_RAYON_BUCKET_SIZE, MIN_RAYON_CHUNK_SIZE};
#[cfg(feature = "parallel")]
use super::contact::solve_contact_position_ngs_split;
#[cfg(feature = "parallel")]
use super::joints::solve_joint_position_ngs_split;
#[cfg(feature = "parallel")]
use super::types::{NgsPair, SolverBody};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[derive(Clone, Copy)]
struct ColoredItem {
	idx: usize,
	ia: usize,
	ib: usize,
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

#[cfg(feature = "parallel")]
#[inline]
fn scatter_ngs_pairs_indices(bodies: &mut [SolverBody], indices: &[(usize, usize)], ngs_pairs: &[NgsPair]) {
	for (np, &(ia, ib)) in ngs_pairs.iter().zip(indices.iter()) {
		if ia == ib {
			continue;
		}
		if bodies[ia].is_dynamic {
			bodies[ia].pose = np.pose_a;
			bodies[ia].inv_inertia = np.inv_i_a;
			bodies[ia].mass_props.inverse_inertia_tensor = np.inv_i_a;
		}
		if bodies[ib].is_dynamic {
			bodies[ib].pose = np.pose_b;
			bodies[ib].inv_inertia = np.inv_i_b;
			bodies[ib].mass_props.inverse_inertia_tensor = np.inv_i_b;
		}
	}
}

#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
fn sync_island_poses(work: &mut IslandWork, storage: &BodyStorage, inner_threads: usize) {
	#[cfg(feature = "parallel")]
	if inner_threads > 1 && work.bodies.len() >= 64 {
		work.bodies.par_iter_mut().for_each(|sb| {
			if let Some(d) = storage.dense_index(sb.handle) {
				sb.pose = storage.poses[d];
				if sb.is_dynamic {
					let inv_i = storage.masses[d].inverse_inertia_tensor;
					sb.inv_inertia = inv_i;
					sb.mass_props.inverse_inertia_tensor = inv_i;
				}
			}
		});
		return;
	}

	for sb in &mut work.bodies {
		if let Some(d) = storage.dense_index(sb.handle) {
			sb.pose = storage.poses[d];
			if sb.is_dynamic {
				let inv_i = storage.masses[d].inverse_inertia_tensor;
				sb.inv_inertia = inv_i;
				sb.mass_props.inverse_inertia_tensor = inv_i;
			}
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
	thread_count: usize,
) {
	#[cfg(feature = "parallel")]
	if thread_count > 1 && active_works.len() > 1 {
		let inner_threads = if active_works.len() >= thread_count {
			1
		} else {
			thread_count.div_ceil(active_works.len())
		};
		rayon::scope(|s| {
			for work in active_works.iter_mut() {
				s.spawn(move |_| {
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
		});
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
	if delta_time <= 0.0 {
		return;
	}

	let mut bump = core::mem::take(&mut work.scratch_bump);
	bump.reset();
	{
		let reused_contact_colors = work.contact_colors.take();
		let contact_colored: Option<(ColorBuckets, BumpVec<'_, ColoredItem>)> = if reused_contact_colors.is_some() {
			None
		} else {
			let active_contact_count = work
				.manifold_store_indices
				.iter()
				.filter(|&&si| {
					let m = &store_manifolds[si];
					!m.is_trigger_pair && m.contact_count > 0
				})
				.count();
			if active_contact_count >= COLORING_THRESHOLD {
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
					active_contact_count,
				);
				let mut items = BumpVec::with_capacity_in(colors.order.len(), &bump);
				for &m_idx in &colors.order {
					let (ia, ib) = work.manifold_indices[m_idx];
					items.push(ColoredItem { idx: m_idx, ia, ib });
				}
				Some((colors, items))
			} else {
				None
			}
		};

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
		let use_bs_pcg = raw_bs_count >= 2;
		let use_dist_pcg = raw_dist_count >= 2;

		let mut non_pcg_indices: BumpVec<'_, usize> = BumpVec::with_capacity_in(work.joints.len(), &bump);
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

		let joint_colored: Option<(ColorBuckets, BumpVec<'_, ColoredItem>)> =
			if non_pcg_indices.len() >= COLORING_THRESHOLD {
				let colors = color_constraints(
					work.bodies.len(),
					|idx| work.bodies[idx].is_dynamic,
					non_pcg_indices.iter().map(|&j_idx| (j_idx, work.joint_indices[j_idx])),
					non_pcg_indices.len(),
				);
				let mut items = BumpVec::with_capacity_in(colors.order.len(), &bump);
				for &j_idx in &colors.order {
					let (ia, ib) = work.joint_indices[j_idx];
					items.push(ColoredItem { idx: j_idx, ia, ib });
				}
				Some((colors, items))
			} else {
				None
			};

		#[cfg(feature = "parallel")]
		let mut ngs_pairs = core::mem::take(&mut work.ngs_pairs);
		#[cfg(feature = "parallel")]
		{
			let max_bucket = reused_contact_colors
				.as_ref()
				.map_or(0, |c| c.max_bucket_len)
				.max(contact_colored.as_ref().map_or(0, |(c, _)| c.max_bucket_len))
				.max(joint_colored.as_ref().map_or(0, |(c, _)| c.max_bucket_len));
			if ngs_pairs.len() < max_bucket {
				ngs_pairs.resize(max_bucket, NgsPair::default());
			}
		}

		let mut scratch = core::mem::take(&mut work.pcg_scratch);

		for _ in 0..position_iterations {
			if let Some(ref colors) = reused_contact_colors {
				for &(start, end) in &colors.ranges {
					#[cfg(feature = "parallel")]
					let len = end - start;
					#[cfg(feature = "parallel")]
					if thread_count > 1 && len >= MIN_RAYON_BUCKET_SIZE {
						let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
						let bodies_ref = &work.bodies;
						work.manifold_store_indices[start..end]
							.par_chunks(chunk)
							.zip(work.manifold_indices[start..end].par_chunks(chunk))
							.zip(ngs_pairs[..len].par_chunks_mut(chunk))
							.for_each(|((sis, idxs), nps)| {
								for ((&si, &(ia, ib)), out_np) in sis.iter().zip(idxs.iter()).zip(nps.iter_mut()) {
									let (ba, bb) = (&bodies_ref[ia], &bodies_ref[ib]);
									let mut np = NgsPair {
										pose_a: ba.pose,
										inv_i_a: ba.inv_inertia,
										pose_b: bb.pose,
										inv_i_b: bb.inv_inertia,
									};
									solve_contact_position_ngs_split(&store_manifolds[si], ia, ib, bodies_ref, &mut np);
									*out_np = np;
								}
							});
						scatter_ngs_pairs_indices(
							&mut work.bodies,
							&work.manifold_indices[start..end],
							&ngs_pairs[..len],
						);
						continue;
					}
					for i in start..end {
						let si = work.manifold_store_indices[i];
						let (ia, ib) = work.manifold_indices[i];
						solve_contact_position_ngs(&store_manifolds[si], &mut work.bodies, ia, ib);
					}
				}
			} else if let Some((ref colors, ref items)) = contact_colored {
				for &(start, end) in &colors.ranges {
					#[cfg(feature = "parallel")]
					let len = end - start;
					#[cfg(feature = "parallel")]
					if thread_count > 1 && len >= MIN_RAYON_BUCKET_SIZE {
						let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
						let bodies_ref = &work.bodies;
						let store_indices_ref = &work.manifold_store_indices;
						items[start..end]
							.par_chunks(chunk)
							.zip(ngs_pairs[..len].par_chunks_mut(chunk))
							.for_each(|(cs, nps)| {
								for (item, out_np) in cs.iter().zip(nps.iter_mut()) {
									let (ba, bb) = (&bodies_ref[item.ia], &bodies_ref[item.ib]);
									let mut np = NgsPair {
										pose_a: ba.pose,
										inv_i_a: ba.inv_inertia,
										pose_b: bb.pose,
										inv_i_b: bb.inv_inertia,
									};
									solve_contact_position_ngs_split(
										&store_manifolds[store_indices_ref[item.idx]],
										item.ia,
										item.ib,
										bodies_ref,
										&mut np,
									);
									*out_np = np;
								}
							});
						scatter_ngs_pairs(&mut work.bodies, &items[start..end], &ngs_pairs[..len]);
						continue;
					}
					for item in &items[start..end] {
						let si = work.manifold_store_indices[item.idx];
						solve_contact_position_ngs(&store_manifolds[si], &mut work.bodies, item.ia, item.ib);
					}
				}
			} else {
				for (m_idx, &si) in work.manifold_store_indices.iter().enumerate() {
					let m = &store_manifolds[si];
					if m.is_trigger_pair || m.contact_count == 0 {
						continue;
					}
					let (ia, ib) = work.manifold_indices[m_idx];
					solve_contact_position_ngs(m, &mut work.bodies, ia, ib);
				}
			}

			if use_bs_pcg {
				solve_ball_socket_position_pcg(&work.joints, &work.joint_indices, &mut work.bodies, &mut scratch);
			}
			if use_dist_pcg {
				solve_distance_position_pcg(&work.joints, &work.joint_indices, &mut work.bodies, &mut scratch);
			}

			if let Some((ref colors, ref items)) = joint_colored {
				for &(start, end) in &colors.ranges {
					#[cfg(feature = "parallel")]
					let len = end - start;
					#[cfg(feature = "parallel")]
					if thread_count > 1 && len >= MIN_RAYON_BUCKET_SIZE {
						let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
						let bodies_ref = &work.bodies;
						let joints_ref = &work.joints;
						items[start..end]
							.par_chunks(chunk)
							.zip(ngs_pairs[..len].par_chunks_mut(chunk))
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
						scatter_ngs_pairs(&mut work.bodies, &items[start..end], &ngs_pairs[..len]);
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
		}

		#[cfg(feature = "parallel")]
		{
			work.ngs_pairs = ngs_pairs;
		}
		work.pcg_scratch = scratch;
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
}
