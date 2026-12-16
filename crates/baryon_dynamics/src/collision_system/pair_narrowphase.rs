// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::speculative::try_generate_speculative_contact;
use super::terrain_compound::{process_compound_collision, process_heightfield_collision, process_mesh_collision};
use super::{ManifoldLookup, PairContactSlot};
use crate::body::BodyView;
use baryon_collision::{ClippedManifoldQuery, CollisionInfo, ContactManifold, NarrowPhase, Shape, make_surface_contact};
use baryon_core::{BodyPairKey, BodyType, PhysicsConstants};
use baryon_math::Vec3;

pub(super) fn process_single_pair<M: ManifoldLookup>(
	pair: BodyPairKey,
	body_a: BodyView<'_>,
	body_b: BodyView<'_>,
	old_manifolds: &M,
	delta_time: f32,
	enable_speculative: bool,
	max_speculative_distance: f32,
) -> PairContactSlot {
	let mut slot = PairContactSlot::new(pair);
	if body_a.state.body_type == BodyType::Static && body_b.state.body_type == BodyType::Static {
		return slot;
	}
	if !body_a.collider.filter.collides_with(body_b.collider.filter) {
		return slot;
	}

	let is_mesh_a = matches!(body_a.collider.shape, Shape::StaticMesh(_));
	let is_mesh_b = matches!(body_b.collider.shape, Shape::StaticMesh(_));
	let is_hf_a = matches!(body_a.collider.shape, Shape::Heightfield(_));
	let is_hf_b = matches!(body_b.collider.shape, Shape::Heightfield(_));

	if (is_mesh_a || is_hf_a) && (is_mesh_b || is_hf_b) {
		return slot;
	}

	let is_comp_a = matches!(body_a.collider.shape, Shape::Compound(_));
	let is_comp_b = matches!(body_b.collider.shape, Shape::Compound(_));

	if is_comp_a || is_comp_b {
		process_compound_collision(pair, body_a, body_b, old_manifolds, &mut slot);
	} else if is_mesh_a || is_mesh_b {
		process_mesh_collision(pair, body_a, body_b, is_mesh_b, old_manifolds, &mut slot);
	} else if is_hf_a || is_hf_b {
		process_heightfield_collision(pair, body_a, body_b, is_hf_b, old_manifolds, &mut slot);
	} else if matches!(
		(&body_a.collider.shape, &body_b.collider.shape),
		(Shape::Box { .. }, Shape::Box { .. })
	) {
		process_box_box_collision(pair, body_a, body_b, old_manifolds, &mut slot);
	} else {
		process_convex_collision(pair, body_a, body_b, old_manifolds, &mut slot);
	}

	if slot.manifold.is_none()
		&& (enable_speculative || body_a.state.uses_speculative_contacts() || body_b.state.uses_speculative_contacts())
	{
		try_generate_speculative_contact(pair, body_a, body_b, delta_time, max_speculative_distance, &mut slot);
	}

	slot
}

fn process_box_box_collision<M: ManifoldLookup>(
	pair: BodyPairKey,
	body_a: BodyView<'_>,
	body_b: BodyView<'_>,
	old_manifolds: &M,
	slot: &mut PairContactSlot,
) {
	let (Shape::Box { half_extents: ext_a }, Shape::Box { half_extents: ext_b }) =
		(&body_a.collider.shape, &body_b.collider.shape)
	else {
		return;
	};
	let is_trigger = body_a.collider.is_trigger || body_b.collider.is_trigger;
	let mut manifold = ContactManifold::new(pair.0, pair.1);
	let old_opt = old_manifolds.get_manifold(&pair);
	if NarrowPhase::test_box_box(*ext_a, body_a.pose, *ext_b, body_b.pose, &mut manifold) {
		if manifold.penetration > PhysicsConstants::WAKE_PENETRATION_THRESHOLD {
			slot.mark_wake(pair.0, pair.1);
		}
		manifold.is_trigger_pair = is_trigger;
		if let Some(old) = old_opt {
			manifold.inherit_impulses(old, PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ);
		}
		slot.manifold = Some(manifold);
	} else if let Some(old) = old_opt
		&& old.contact_count > 0
		&& old.penetration >= 0.0
	{
		let mut min_sep = PhysicsConstants::INFINITY;
		let mut max_tan_sq = 0.0_f32;
		for old_cp in &old.contacts[..old.contact_count as usize] {
			let r_a = body_a.pose.orientation * old_cp.local_point_a;
			let r_b = body_b.pose.orientation * old_cp.local_point_b;
			let diff = (body_a.pose.position + r_a) - (body_b.pose.position + r_b);
			let sep = diff.dot(old.normal);
			let tan = diff - old.normal * sep;
			min_sep = min_sep.min(sep);
			max_tan_sq = max_tan_sq.max(tan.length_squared());
		}
		if (-PhysicsConstants::LINEAR_SLOP..PhysicsConstants::LINEAR_SLOP).contains(&min_sep)
			&& max_tan_sq <= PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ
		{
			let mut reused = old.clone();
			reused.is_trigger_pair = is_trigger;
			reused.set_friction_override(None);
			reused.set_restitution_override(None);
			reused.set_rolling_friction_override(None);
			reused.tangent_velocity = Vec3::ZERO;
			reused.penetration = (-min_sep).max(0.0);
			for cp in &mut reused.contacts[..reused.contact_count as usize] {
				cp.penetration = reused.penetration;
				let wa = body_a.pose.transform_point(cp.local_point_a);
				let wb = body_b.pose.transform_point(cp.local_point_b);
				cp.world_position = (wa + wb) * 0.5;
			}
			slot.manifold = Some(reused);
		}
	}
}

fn process_convex_collision<M: ManifoldLookup>(
	pair: BodyPairKey,
	body_a: BodyView<'_>,
	body_b: BodyView<'_>,
	old_manifolds: &M,
	slot: &mut PairContactSlot,
) {
	let is_trigger = body_a.collider.is_trigger || body_b.collider.is_trigger;
	let old_opt = old_manifolds.get_manifold(&pair);
	let is_single_sphere_pair = matches!(
		(&body_a.collider.shape, &body_b.collider.shape),
		(
			Shape::Sphere { .. },
			Shape::Sphere { .. } | Shape::Box { .. } | Shape::Capsule { .. }
		) | (Shape::Box { .. } | Shape::Capsule { .. }, Shape::Sphere { .. })
	);
	let info_opt = match (&body_a.collider.shape, &body_b.collider.shape) {
		(Shape::Sphere { radius: ra }, Shape::Sphere { radius: rb }) => {
			NarrowPhase::test_sphere_sphere(*ra, body_a.pose, *rb, body_b.pose)
		}
		(Shape::Sphere { radius }, Shape::Box { half_extents }) => {
			NarrowPhase::test_sphere_box(*radius, body_a.pose, *half_extents, body_b.pose)
		}
		(Shape::Box { half_extents }, Shape::Sphere { radius }) => {
			NarrowPhase::test_sphere_box(*radius, body_b.pose, *half_extents, body_a.pose).map(|mut info| {
				info.normal = -info.normal;
				info
			})
		}
		(Shape::Capsule { radius: rc, height }, Shape::Sphere { radius: rs }) => {
			NarrowPhase::test_capsule_sphere(*rc, *height, body_a.pose, *rs, body_b.pose)
		}
		(Shape::Sphere { radius: rs }, Shape::Capsule { radius: rc, height }) => {
			NarrowPhase::test_capsule_sphere(*rc, *height, body_b.pose, *rs, body_a.pose).map(|mut info| {
				info.normal = -info.normal;
				info
			})
		}
		(Shape::Capsule { radius: ra, height: ha }, Shape::Capsule { radius: rb, height: hb }) => {
			NarrowPhase::test_capsule_capsule(*ra, *ha, body_a.pose, *rb, *hb, body_b.pose)
		}
		(Shape::Capsule { radius, height }, Shape::Box { half_extents }) => {
			NarrowPhase::test_capsule_box(*radius, *height, body_a.pose, *half_extents, body_b.pose)
		}
		(Shape::Box { half_extents }, Shape::Capsule { radius, height }) => {
			NarrowPhase::test_capsule_box(*radius, *height, body_b.pose, *half_extents, body_a.pose).map(|mut info| {
				info.normal = -info.normal;
				info
			})
		}
		_ => {
			let warm_dir = old_opt.filter(|old| old.contact_count > 0).map(|old| -old.normal);
			if let Some(simplex) = NarrowPhase::gjk_warm(
				&body_a.collider.shape,
				body_a.pose,
				&body_b.collider.shape,
				body_b.pose,
				warm_dir,
			) {
				let mut info = NarrowPhase::epa(
					&simplex,
					&body_a.collider.shape,
					body_a.pose,
					&body_b.collider.shape,
					body_b.pose,
				);
				// EPA normal points A -> B; ContactManifold requires B -> A.
				info.normal = -info.normal;
				Some(info)
			} else if let Some(old) = old_opt
				&& old.contact_count > 0
				&& old.penetration >= 0.0
			{
				let old_cp = old.contacts[0];
				let r_a = body_a.pose.orientation * old_cp.local_point_a;
				let r_b = body_b.pose.orientation * old_cp.local_point_b;
				let diff = (body_a.pose.position + r_a) - (body_b.pose.position + r_b);
				let sep = diff.dot(old.normal);
				let tan_sq = (diff - old.normal * sep).length_squared();
				if (-PhysicsConstants::LINEAR_SLOP..PhysicsConstants::LINEAR_SLOP).contains(&sep)
					&& tan_sq <= PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ
				{
					Some(CollisionInfo {
						has_collision: true,
						normal: old.normal,
						penetration: (-sep).max(0.0),
						contact_point: ((body_a.pose.position + r_a) + (body_b.pose.position + r_b)) * 0.5,
					})
				} else {
					None
				}
			} else {
				None
			}
		}
	};

	if let Some(info) = info_opt {
		if info.penetration > PhysicsConstants::WAKE_PENETRATION_THRESHOLD {
			slot.mark_wake(pair.0, pair.1);
		}
		let mut manifold = ContactManifold::new(pair.0, pair.1);
		manifold.is_trigger_pair = is_trigger;
		manifold.normal = info.normal;
		manifold.penetration = info.penetration;
		manifold.compute_tangents();

		if is_single_sphere_pair {
			manifold.add_contact(make_surface_contact(
				info.contact_point,
				info.normal,
				info.penetration.max(0.0),
				body_a.pose,
				body_b.pose,
				1,
			));
		} else {
			NarrowPhase::build_clipped_manifold(
				ClippedManifoldQuery {
					shape_a: &body_a.collider.shape,
					pose_a: body_a.pose,
					shape_b: &body_b.collider.shape,
					pose_b: body_b.pose,
					normal_b_to_a: info.normal,
					fallback_point: info.contact_point,
					fallback_penetration: info.penetration,
				},
				&mut manifold,
			);
		}

		if let Some(old) = old_opt {
			manifold.inherit_impulses(old, PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ);
		}
		slot.manifold = Some(manifold);
	}
}
