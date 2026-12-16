// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::speculative::try_generate_speculative_contact;
use super::terrain_compound::{process_compound_collision, process_heightfield_collision, process_mesh_collision};
use super::{ManifoldLookup, PairContactSlot};
use crate::body::BodyView;
use baryon_collision::{ClippedManifoldQuery, CollisionInfo, ContactManifold, NarrowPhase, Shape, make_surface_contact};
use baryon_core::{BodyPairKey, BodyType, PhysicsConstants};
use baryon_math::{Vec3, try_normalize_vec3};

const CACHE_MAX_AGE: u8 = 4;
const CACHE_MAX_REL_POS_SQ: f32 = 0.0015 * 0.0015;
// sin(0.025 * 0.5)^2, exact non-transcendental angular delta threshold (~1.4 deg).
const CACHE_MAX_REL_ROT_SIN_HALF_SQ: f32 = 1.562_418_6e-4;
const CACHE_MAX_TANGENT_DRIFT_SQ: f32 = 0.002 * 0.002;
const CACHE_SPECULATIVE_MARGIN: f32 = PhysicsConstants::LINEAR_SLOP;

fn try_reuse_cached_manifold(
	pair: BodyPairKey,
	old: &ContactManifold,
	body_a: BodyView<'_>,
	body_b: BodyView<'_>,
) -> Option<ContactManifold> {
	if old.cache_age >= CACHE_MAX_AGE
		|| old.contact_count == 0
		|| old.is_trigger_pair
		|| body_a.collider.is_trigger
		|| body_b.collider.is_trigger
		|| old.local_normal_a.length_squared() <= 0.5
	{
		return None;
	}

	let (ba, bb) = if old.body_a == pair.0 && old.body_b == pair.1 {
		(body_a, body_b)
	} else if old.body_a == pair.1 && old.body_b == pair.0 {
		(body_b, body_a)
	} else {
		return None;
	};

	if old.cached_shape_rev_a != ba.collider.shape_revision || old.cached_shape_rev_b != bb.collider.shape_revision {
		return None;
	}

	let inv_rot_a = ba.pose.orientation.conjugate();
	let cur_rel_pos = inv_rot_a * (bb.pose.position - ba.pose.position);
	if (cur_rel_pos - old.prev_rel_pos).length_squared() >= CACHE_MAX_REL_POS_SQ {
		return None;
	}

	let cur_rel_rot = inv_rot_a * bb.pose.orientation;
	let dq = old.prev_rel_rot.conjugate() * cur_rel_rot;
	let sin_half_sq = dq.x * dq.x + dq.y * dq.y + dq.z * dq.z;
	if sin_half_sq >= CACHE_MAX_REL_ROT_SIN_HALF_SQ {
		return None;
	}

	let world_normal = try_normalize_vec3(ba.pose.orientation * old.local_normal_a)?;

	let count = old.contact_count as usize;
	let mut new_world_pos = [Vec3::ZERO; 4];
	let mut new_depths = [0.0_f32; 4];
	let mut max_depth = f32::NEG_INFINITY;

	for (i, cp) in old.contacts[..count].iter().enumerate() {
		let pa = ba.pose.transform_point(cp.local_point_a);
		let pb = bb.pose.transform_point(cp.local_point_b);
		// Convention: normal points B -> A, while make_surface_contact places
		// w_a = mid - normal * pen/2 and w_b = mid + normal * pen/2, so w_b - w_a = normal * pen.
		let diff = pb - pa;
		let depth = diff.dot(world_normal);
		if depth <= -CACHE_SPECULATIVE_MARGIN {
			return None;
		}
		let tangent_drift = diff - world_normal * depth;
		if tangent_drift.length_squared() >= CACHE_MAX_TANGENT_DRIFT_SQ {
			return None;
		}
		new_world_pos[i] = (pa + pb) * 0.5;
		new_depths[i] = depth;
		if depth > max_depth {
			max_depth = depth;
		}
	}

	let mut reused = old.clone();
	reused.set_friction_override(None);
	reused.set_restitution_override(None);
	reused.set_rolling_friction_override(None);
	reused.tangent_velocity = Vec3::ZERO;
	reused.normal = world_normal;
	reused.penetration = max_depth;
	reused.cache_age = old.cache_age + 1;

	let normal_changed = world_normal != old.normal;
	if normal_changed {
		reused.compute_tangents();
	}

	for (i, cp) in reused.contacts[..count].iter_mut().enumerate() {
		cp.world_position = new_world_pos[i];
		cp.penetration = new_depths[i];
		cp.velocity_bias = 0.0;
		if normal_changed {
			let old_t = old.tangent1 * cp.tangent_impulse1 + old.tangent2 * cp.tangent_impulse2;
			cp.tangent_impulse1 = old_t.dot(reused.tangent1);
			cp.tangent_impulse2 = old_t.dot(reused.tangent2);
		}
	}

	Some(reused)
}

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

	let old_opt = old_manifolds.get_manifold(&pair);
	if let Some(old) = old_opt
		&& let Some(reused) = try_reuse_cached_manifold(pair, old, body_a, body_b)
	{
		if reused.penetration > PhysicsConstants::WAKE_PENETRATION_THRESHOLD {
			slot.mark_wake(pair.0, pair.1);
		}
		slot.manifold = Some(reused);
		return slot;
	}

	if is_comp_a || is_comp_b {
		process_compound_collision(pair, body_a, body_b, old_opt, &mut slot);
	} else if is_mesh_a || is_mesh_b {
		process_mesh_collision(pair, body_a, body_b, is_mesh_b, old_opt, &mut slot);
	} else if is_hf_a || is_hf_b {
		process_heightfield_collision(pair, body_a, body_b, is_hf_b, old_opt, &mut slot);
	} else if matches!(
		(&body_a.collider.shape, &body_b.collider.shape),
		(Shape::Box { .. }, Shape::Box { .. })
	) {
		process_box_box_collision(pair, body_a, body_b, old_opt, &mut slot);
	} else {
		process_convex_collision(pair, body_a, body_b, old_opt, &mut slot);
	}

	if let Some(ref mut manifold) = slot.manifold
		&& !manifold.is_trigger_pair
		&& manifold.contact_count > 0
		&& manifold.cache_age < CACHE_MAX_AGE
	{
		let (ba, bb) = if manifold.body_a == pair.0 {
			(body_a, body_b)
		} else {
			(body_b, body_a)
		};
		manifold.stamp_cache(ba.pose, bb.pose, ba.collider.shape_revision, bb.collider.shape_revision);
	}

	if slot.manifold.is_none()
		&& (enable_speculative || body_a.state.uses_speculative_contacts() || body_b.state.uses_speculative_contacts())
	{
		try_generate_speculative_contact(pair, body_a, body_b, delta_time, max_speculative_distance, &mut slot);
	}

	slot
}

fn process_box_box_collision(
	pair: BodyPairKey,
	body_a: BodyView<'_>,
	body_b: BodyView<'_>,
	old_opt: Option<&ContactManifold>,
	slot: &mut PairContactSlot,
) {
	let (Shape::Box { half_extents: ext_a }, Shape::Box { half_extents: ext_b }) =
		(&body_a.collider.shape, &body_b.collider.shape)
	else {
		return;
	};
	let is_trigger = body_a.collider.is_trigger || body_b.collider.is_trigger;
	let mut manifold = ContactManifold::new(pair.0, pair.1);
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
			reused.cache_age = CACHE_MAX_AGE;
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

fn process_convex_collision(
	pair: BodyPairKey,
	body_a: BodyView<'_>,
	body_b: BodyView<'_>,
	old_opt: Option<&ContactManifold>,
	slot: &mut PairContactSlot,
) {
	let is_trigger = body_a.collider.is_trigger || body_b.collider.is_trigger;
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

#[cfg(test)]
mod tests {
	use super::*;
	use crate::body::{BodyDesc, BodyRecord};
	use crate::collision_system::ManifoldStore;
	use baryon_core::BodyHandle;
	use baryon_math::{Pose, Quat};
	use slotmap::SlotMap;

	fn make_view(handle: BodyHandle, record: &BodyRecord) -> BodyView<'_> {
		BodyView {
			handle,
			pose: &record.pose,
			motion: record.motion,
			mass_props: record.mass_props,
			material: &record.material,
			state: &record.state,
			collider: &record.collider,
			linkage: None,
		}
	}

	fn make_box_record(pos: Vec3, rot: Quat, body_type: BodyType) -> BodyRecord {
		BodyRecord::from_desc(BodyDesc {
			pose: Pose::new(pos, rot),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			body_type,
			mass: 1.0,
			..Default::default()
		})
		.unwrap()
	}

	#[test]
	fn cache_reuses_within_thresholds_preserves_impulses_and_refreshes_on_fourth_step() {
		let mut handles: SlotMap<BodyHandle, ()> = SlotMap::with_key();
		let h_a = handles.insert(());
		let h_b = handles.insert(());
		let pair = BodyPairKey::new(h_a, h_b);

		let rec_a = make_box_record(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY, BodyType::Static);
		let mut rec_b = make_box_record(Vec3::new(0.0, 0.99, 0.0), Quat::IDENTITY, BodyType::Dynamic);

		let mut store = ManifoldStore::new();
		let slot0 = process_single_pair(
			pair,
			make_view(h_a, &rec_a),
			make_view(h_b, &rec_b),
			&store,
			1.0 / 60.0,
			false,
			2.0,
		);
		let mut m0 = slot0.manifold.expect("initial box-box contact");
		assert_eq!(m0.cache_age, 0);
		assert!(m0.contact_count > 0);
		assert!((m0.penetration - 0.01).abs() < 1e-4);

		// Simulate solver accumulating warm-start impulses.
		for cp in &mut m0.contacts[..m0.contact_count as usize] {
			cp.normal_impulse = 4.5;
			cp.tangent_impulse1 = 0.75;
			cp.tangent_impulse2 = -0.25;
		}
		let s0 = store.next_stamp();
		store.upsert_stamped(pair, m0, s0);

		// Small perturbations (< 1.5 mm linear, < 0.025 rad angular, < 2 mm corner drift)
		// reuse cache for ages 1, 2, 3, 4.
		for expected_age in 1..=4u8 {
			rec_b.pose = Pose::new(
				Vec3::new(0.0001 * f32::from(expected_age), 0.99 - 0.0001 * f32::from(expected_age), 0.0),
				Quat::from_rotation_y(0.0003 * f32::from(expected_age)),
			);
			let slot = process_single_pair(
				pair,
				make_view(h_a, &rec_a),
				make_view(h_b, &rec_b),
				&store,
				1.0 / 60.0,
				false,
				2.0,
			);
			let m = slot.manifold.expect("cached manifold");
			assert_eq!(m.cache_age, expected_age);
			assert!((m.contacts[0].normal_impulse - 4.5).abs() < 1e-5);
			let s = store.next_stamp();
			store.upsert_stamped(pair, m, s);
		}

		// Once old.cache_age == 4, cache_age < 4 fails and forces a full refresh (cache_age == 0).
		let slot_refresh = process_single_pair(
			pair,
			make_view(h_a, &rec_a),
			make_view(h_b, &rec_b),
			&store,
			1.0 / 60.0,
			false,
			2.0,
		);
		let m_refresh = slot_refresh.manifold.expect("refreshed manifold");
		assert_eq!(m_refresh.cache_age, 0);
		assert!((m_refresh.contacts[0].normal_impulse - 4.5).abs() < 1e-4);

		// Verify reuse succeeds again immediately after the forced refresh (age 0 -> 1).
		let s_refresh = store.next_stamp();
		store.upsert_stamped(pair, m_refresh, s_refresh);
		let slot5 = process_single_pair(
			pair,
			make_view(h_a, &rec_a),
			make_view(h_b, &rec_b),
			&store,
			1.0 / 60.0,
			false,
			2.0,
		);
		let m5 = slot5.manifold.expect("reused after refresh");
		assert_eq!(m5.cache_age, 1);
	}

	#[test]
	fn cache_falls_back_on_displacement_rotation_drift_separation_trigger_and_shape_rev() {
		let mut handles: SlotMap<BodyHandle, ()> = SlotMap::with_key();
		let h_a = handles.insert(());
		let h_b = handles.insert(());
		let pair = BodyPairKey::new(h_a, h_b);

		let mut rec_a = make_box_record(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY, BodyType::Static);
		let mut rec_b = make_box_record(Vec3::new(0.0, 0.99, 0.0), Quat::IDENTITY, BodyType::Dynamic);

		let mut store = ManifoldStore::new();
		let slot0 = process_single_pair(
			pair,
			make_view(h_a, &rec_a),
			make_view(h_b, &rec_b),
			&store,
			1.0 / 60.0,
			false,
			2.0,
		);
		let m0 = slot0.manifold.expect("initial contact");
		let s0 = store.next_stamp();
		store.upsert_stamped(pair, m0.clone(), s0);

		// 1. Linear displacement >= 1.5 mm falls back to full narrowphase (cache_age == 0).
		rec_b.pose.position = Vec3::new(0.0016, 0.99, 0.0);
		let m_lin = process_single_pair(
			pair,
			make_view(h_a, &rec_a),
			make_view(h_b, &rec_b),
			&store,
			1.0 / 60.0,
			false,
			2.0,
		)
		.manifold
		.unwrap();
		assert_eq!(m_lin.cache_age, 0);

		// 2. Angular delta >= 0.025 rad falls back to full narrowphase.
		rec_b.pose = Pose::new(Vec3::new(0.0, 0.99, 0.0), Quat::from_rotation_y(0.03));
		let m_rot = process_single_pair(
			pair,
			make_view(h_a, &rec_a),
			make_view(h_b, &rec_b),
			&store,
			1.0 / 60.0,
			false,
			2.0,
		)
		.manifold
		.unwrap();
		assert_eq!(m_rot.cache_age, 0);

		// 3. Separation beyond -speculative_margin (-0.002 m) fails cache validation.
		rec_b.pose = Pose::new(Vec3::new(0.0, 1.005, 0.0), Quat::IDENTITY);
		assert!(try_reuse_cached_manifold(pair, &m0, make_view(h_a, &rec_a), make_view(h_b, &rec_b)).is_none());

		// 4. Tangential drift >= 2 mm fails cache validation even if relative threshold were bypassed.
		let mut m_high_rel = m0.clone();
		rec_b.pose = Pose::new(Vec3::new(0.0021, 0.99, 0.0), Quat::IDENTITY);
		m_high_rel.prev_rel_pos = Vec3::new(0.0021, 0.99, 0.0);
		assert!(try_reuse_cached_manifold(pair, &m_high_rel, make_view(h_a, &rec_a), make_view(h_b, &rec_b)).is_none());

		// 5. Trigger pair never reuses cache.
		rec_b.pose = Pose::new(Vec3::new(0.0, 0.99, 0.0), Quat::IDENTITY);
		rec_a.collider.is_trigger = true;
		assert!(try_reuse_cached_manifold(pair, &m0, make_view(h_a, &rec_a), make_view(h_b, &rec_b)).is_none());
		rec_a.collider.is_trigger = false;

		// 6. Shape revision mismatch invalidates cache.
		rec_b.collider.shape_revision = 1;
		assert!(try_reuse_cached_manifold(pair, &m0, make_view(h_a, &rec_a), make_view(h_b, &rec_b)).is_none());
	}
}
