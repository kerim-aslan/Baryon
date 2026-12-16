// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use baryon_core::BodyHandle;
use baryon_math::{Pose, Quat, Vec3, try_normalize_vec3};

/// Single contact point within a [`ContactManifold`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContactPoint {
	/// World-space contact position.
	pub world_position: Vec3,
	/// Contact point in body A's local space.
	pub local_point_a: Vec3,
	/// Contact point in body B's local space.
	pub local_point_b: Vec3,
	/// Penetration depth (`> 0` indicates overlap, `< 0` indicates speculative gap).
	pub penetration: f32,
	/// Accumulated normal impulse from the velocity solver.
	pub normal_impulse: f32,
	/// Accumulated first tangent friction impulse.
	pub tangent_impulse1: f32,
	/// Accumulated second tangent friction impulse.
	pub tangent_impulse2: f32,
	/// Precomputed restitution / speculative velocity bias.
	pub velocity_bias: f32,
	/// Persistent geometric feature identifier (face/edge/vertex pair) for warm-starting.
	pub feature_id: u64,
}

/// Persistent contact manifold between two bodies (up to 4 reduced contact points).
///
/// Convention: `normal` points from `body_b` toward `body_a` (`B -> A`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContactManifold {
	/// First body in the pair.
	pub body_a: BodyHandle,
	/// Second body in the pair.
	pub body_b: BodyHandle,
	/// Unit contact normal pointing from `body_b` toward `body_a` (`B -> A`).
	pub normal: Vec3,
	/// First orthonormal tangent vector perpendicular to `normal`.
	pub tangent1: Vec3,
	/// Second orthonormal tangent vector perpendicular to `normal` and `tangent1`.
	pub tangent2: Vec3,
	/// Maximum penetration depth across manifold contacts.
	pub penetration: f32,
	/// `true` if either body is a trigger/sensor (no physical solver response).
	pub is_trigger_pair: bool,
	/// Fixed-capacity array of up to 4 active contact points.
	pub contacts: [ContactPoint; 4],
	/// Number of valid points in `contacts`.
	pub contact_count: u8,
	/// Bitflags indicating active per-manifold overrides (bit 0 = friction, bit 1 = restitution, bit 2 = rolling_friction).
	#[cfg_attr(feature = "serde", serde(default))]
	pub override_flags: u8,
	/// Per-manifold friction override value when bit 0 of `override_flags` is set.
	#[cfg_attr(feature = "serde", serde(default))]
	pub friction_override_val: f32,
	/// Per-manifold restitution override value when bit 1 of `override_flags` is set.
	#[cfg_attr(feature = "serde", serde(default))]
	pub restitution_override_val: f32,
	/// Per-manifold rolling friction override value when bit 2 of `override_flags` is set.
	#[cfg_attr(feature = "serde", serde(default))]
	pub rolling_friction_override_val: f32,
	/// Relative surface conveyor velocity supplied by `ContactModify`.
	#[cfg_attr(feature = "serde", serde(default))]
	pub tangent_velocity: Vec3,
	/// Relative position of `body_b` in `body_a`'s local frame at the last full narrowphase refresh.
	#[cfg_attr(feature = "serde", serde(default))]
	pub prev_rel_pos: Vec3,
	/// Relative orientation (`pose_a.orientation.conjugate() * pose_b.orientation`) at the last full refresh.
	#[cfg_attr(feature = "serde", serde(default))]
	pub prev_rel_rot: Quat,
	/// Unit contact normal (`B -> A`) in `body_a`'s local space at the last full refresh.
	#[cfg_attr(feature = "serde", serde(default))]
	pub local_normal_a: Vec3,
	/// Collider shape revision of `body_a` at the last full refresh.
	#[cfg_attr(feature = "serde", serde(default))]
	pub cached_shape_rev_a: u32,
	/// Collider shape revision of `body_b` at the last full refresh.
	#[cfg_attr(feature = "serde", serde(default))]
	pub cached_shape_rev_b: u32,
	/// Consecutive steps this manifold has been reused from cache without a full refresh.
	#[cfg_attr(feature = "serde", serde(default))]
	pub cache_age: u8,
}

impl ContactManifold {
	const OVERRIDE_FRICTION_BIT: u8 = 1 << 0;
	const OVERRIDE_RESTITUTION_BIT: u8 = 1 << 1;
	const OVERRIDE_ROLLING_FRICTION_BIT: u8 = 1 << 2;

	/// Creates an empty manifold for `(body_a, body_b)`.
	#[must_use]
	pub fn new(body_a: BodyHandle, body_b: BodyHandle) -> Self {
		Self {
			body_a,
			body_b,
			normal: Vec3::ZERO,
			tangent1: Vec3::ZERO,
			tangent2: Vec3::ZERO,
			penetration: 0.0,
			is_trigger_pair: false,
			contacts: [ContactPoint::default(); 4],
			contact_count: 0,
			override_flags: 0,
			friction_override_val: 0.0,
			restitution_override_val: 0.0,
			rolling_friction_override_val: 0.0,
			tangent_velocity: Vec3::ZERO,
			prev_rel_pos: Vec3::ZERO,
			prev_rel_rot: Quat::IDENTITY,
			local_normal_a: Vec3::ZERO,
			cached_shape_rev_a: 0,
			cached_shape_rev_b: 0,
			cache_age: 0,
		}
	}

	/// Records the relative transform, local normal, and shape revisions after a full narrowphase refresh.
	#[inline]
	pub fn stamp_cache(&mut self, pose_a: &Pose, pose_b: &Pose, shape_rev_a: u32, shape_rev_b: u32) {
		let inv_rot_a = pose_a.orientation.conjugate();
		self.prev_rel_pos = inv_rot_a * (pose_b.position - pose_a.position);
		self.prev_rel_rot = inv_rot_a * pose_b.orientation;
		self.local_normal_a = inv_rot_a * self.normal;
		self.cached_shape_rev_a = shape_rev_a;
		self.cached_shape_rev_b = shape_rev_b;
		self.cache_age = 0;
	}

	/// Returns the optional per-manifold friction override supplied by `ContactModify`.
	#[inline]
	#[must_use]
	pub const fn friction_override(&self) -> Option<f32> {
		if (self.override_flags & Self::OVERRIDE_FRICTION_BIT) != 0 {
			Some(self.friction_override_val)
		} else {
			None
		}
	}

	/// Sets or clears the per-manifold friction override.
	#[inline]
	pub fn set_friction_override(&mut self, value: Option<f32>) {
		if let Some(v) = value {
			self.override_flags |= Self::OVERRIDE_FRICTION_BIT;
			self.friction_override_val = v;
		} else {
			self.override_flags &= !Self::OVERRIDE_FRICTION_BIT;
			self.friction_override_val = 0.0;
		}
	}

	/// Returns the optional per-manifold restitution override supplied by `ContactModify`.
	#[inline]
	#[must_use]
	pub const fn restitution_override(&self) -> Option<f32> {
		if (self.override_flags & Self::OVERRIDE_RESTITUTION_BIT) != 0 {
			Some(self.restitution_override_val)
		} else {
			None
		}
	}

	/// Sets or clears the per-manifold restitution override.
	#[inline]
	pub fn set_restitution_override(&mut self, value: Option<f32>) {
		if let Some(v) = value {
			self.override_flags |= Self::OVERRIDE_RESTITUTION_BIT;
			self.restitution_override_val = v;
		} else {
			self.override_flags &= !Self::OVERRIDE_RESTITUTION_BIT;
			self.restitution_override_val = 0.0;
		}
	}

	/// Returns the optional per-manifold rolling friction override supplied by `ContactModify`.
	#[inline]
	#[must_use]
	pub const fn rolling_friction_override(&self) -> Option<f32> {
		if (self.override_flags & Self::OVERRIDE_ROLLING_FRICTION_BIT) != 0 {
			Some(self.rolling_friction_override_val)
		} else {
			None
		}
	}

	/// Sets or clears the per-manifold rolling friction override.
	#[inline]
	pub fn set_rolling_friction_override(&mut self, value: Option<f32>) {
		if let Some(v) = value {
			self.override_flags |= Self::OVERRIDE_ROLLING_FRICTION_BIT;
			self.rolling_friction_override_val = v;
		} else {
			self.override_flags &= !Self::OVERRIDE_ROLLING_FRICTION_BIT;
			self.rolling_friction_override_val = 0.0;
		}
	}

	/// Computes an orthonormal tangent basis `(tangent1, tangent2)` from `self.normal`.
	pub fn compute_tangents(&mut self) {
		if self.normal.length_squared() < 1e-10 {
			return;
		}
		let raw_t1 = if self.normal.x.abs() >= 0.57735 {
			Vec3::new(self.normal.y, -self.normal.x, 0.0)
		} else {
			Vec3::new(0.0, self.normal.z, -self.normal.y)
		};
		if let Some(t1) = try_normalize_vec3(raw_t1) {
			self.tangent1 = t1;
			self.tangent2 = self.normal.cross(t1);
		}
	}

	/// Computes an area-proportional metric for a 4-point contact quad.
	#[inline]
	#[must_use]
	pub fn quad_area4_sq(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3) -> f32 {
		let a0 = (p0 - p1).cross(p2 - p3).length_squared();
		let a1 = (p0 - p2).cross(p1 - p3).length_squared();
		let a2 = (p0 - p3).cross(p1 - p2).length_squared();
		a0.max(a1).max(a2)
	}

	/// Inserts `cp` into the manifold, deduplicating nearby points and applying
	/// 5->4 area-maximization reduction while preserving the deepest contact.
	pub fn add_contact(&mut self, cp: ContactPoint) {
		let count = self.contact_count as usize;
		for existing in &mut self.contacts[..count] {
			if (existing.local_point_a - cp.local_point_a).length_squared() < 1e-6 {
				if cp.penetration > existing.penetration {
					let n_imp = existing.normal_impulse;
					let t1_imp = existing.tangent_impulse1;
					let t2_imp = existing.tangent_impulse2;
					*existing = cp;
					existing.normal_impulse = n_imp;
					existing.tangent_impulse1 = t1_imp;
					existing.tangent_impulse2 = t2_imp;
				}
				return;
			}
		}

		if self.contact_count < 4 {
			self.contacts[self.contact_count as usize] = cp;
			self.contact_count += 1;
			return;
		}

		let cand = [
			self.contacts[0],
			self.contacts[1],
			self.contacts[2],
			self.contacts[3],
			cp,
		];
		let mut deepest = 0usize;
		for (i, item) in cand.iter().enumerate().skip(1) {
			if item.penetration > cand[deepest].penetration {
				deepest = i;
			}
		}

		let mut best_area_sq = -1.0_f32;
		let mut best_drop = 4usize;
		for drop in 0..5 {
			if drop == deepest {
				continue;
			}
			let mut pts = [Vec3::ZERO; 4];
			let mut k = 0usize;
			for (i, item) in cand.iter().enumerate() {
				if i != drop {
					pts[k] = item.world_position;
					k += 1;
				}
			}
			let area_sq = Self::quad_area4_sq(pts[0], pts[1], pts[2], pts[3]);
			if area_sq > best_area_sq {
				best_area_sq = area_sq;
				best_drop = drop;
			}
		}

		if best_drop < 4 {
			self.contacts[best_drop] = cp;
		}
	}

	/// Reduces an arbitrary slice of candidate contact points down to at most 4 well-spaced points.
	pub fn reduce_contacts(&mut self, candidates: &[ContactPoint]) {
		self.contact_count = 0;
		if candidates.is_empty() {
			return;
		}
		if candidates.len() <= 4 {
			for &cp in candidates {
				self.add_contact(cp);
			}
			return;
		}

		let mut i0 = 0usize;
		for (i, cp) in candidates.iter().enumerate().skip(1) {
			if cp.penetration > candidates[i0].penetration {
				i0 = i;
			}
		}
		self.add_contact(candidates[i0]);

		let mut i1 = i0;
		let mut max_dist_sq = -1.0_f32;
		for (i, cp) in candidates.iter().enumerate() {
			if i == i0 {
				continue;
			}
			let d_sq = (cp.world_position - candidates[i0].world_position).length_squared();
			if d_sq > max_dist_sq {
				max_dist_sq = d_sq;
				i1 = i;
			}
		}
		if i1 != i0 {
			self.add_contact(candidates[i1]);
		}

		let mut i2 = i0;
		let mut max_tri_sq = -1.0_f32;
		let edge01 = candidates[i1].world_position - candidates[i0].world_position;
		for (i, cp) in candidates.iter().enumerate() {
			if i == i0 || i == i1 {
				continue;
			}
			let tri_sq = edge01
				.cross(cp.world_position - candidates[i0].world_position)
				.length_squared();
			if tri_sq > max_tri_sq {
				max_tri_sq = tri_sq;
				i2 = i;
			}
		}
		if i2 != i0 && i2 != i1 {
			self.add_contact(candidates[i2]);
		}

		let mut i3 = i0;
		let mut max_quad_sq = -1.0_f32;
		for (i, cp) in candidates.iter().enumerate() {
			if i == i0 || i == i1 || i == i2 {
				continue;
			}
			let q_sq = Self::quad_area4_sq(
				candidates[i0].world_position,
				candidates[i1].world_position,
				candidates[i2].world_position,
				cp.world_position,
			);
			if q_sq > max_quad_sq {
				max_quad_sq = q_sq;
				i3 = i;
			}
		}
		if i3 != i0 && i3 != i1 && i3 != i2 {
			self.add_contact(candidates[i3]);
		}
	}

	/// Inherits warm-starting impulses from `old` by matching persistent `feature_id`s
	/// or nearby local-space contact positions when normals remain aligned.
	pub fn inherit_impulses(&mut self, old: &Self, match_radius_sq: f32) {
		if self.normal.dot(old.normal) < 0.90 {
			return;
		}
		let mut used_old = [false; 4];
		let feature_drift_sq = match_radius_sq * 4.0;
		for new_cp in &mut self.contacts[..self.contact_count as usize] {
			let mut best_match: Option<usize> = None;

			if new_cp.feature_id != 0 {
				for (o_idx, old_cp) in old.contacts[..old.contact_count as usize].iter().enumerate() {
					if used_old[o_idx] || old_cp.feature_id != new_cp.feature_id {
						continue;
					}
					let dist_sq_a = (old_cp.local_point_a - new_cp.local_point_a).length_squared();
					let dist_sq_b = (old_cp.local_point_b - new_cp.local_point_b).length_squared();
					if dist_sq_a.min(dist_sq_b) <= feature_drift_sq {
						best_match = Some(o_idx);
						break;
					}
				}
			}

			if best_match.is_none() {
				let mut closest_dist_sq = match_radius_sq;
				for (o_idx, old_cp) in old.contacts[..old.contact_count as usize].iter().enumerate() {
					if used_old[o_idx] {
						continue;
					}
					let dist_sq_a = (old_cp.local_point_a - new_cp.local_point_a).length_squared();
					let dist_sq_b = (old_cp.local_point_b - new_cp.local_point_b).length_squared();
					let dist_sq = dist_sq_a.min(dist_sq_b);
					if dist_sq < closest_dist_sq {
						closest_dist_sq = dist_sq;
						best_match = Some(o_idx);
					}
				}
			}

			if let Some(bm) = best_match {
				used_old[bm] = true;
				let old_t =
					old.tangent1 * old.contacts[bm].tangent_impulse1 + old.tangent2 * old.contacts[bm].tangent_impulse2;
				new_cp.normal_impulse = old.contacts[bm].normal_impulse;
				new_cp.tangent_impulse1 = old_t.dot(self.tangent1);
				new_cp.tangent_impulse2 = old_t.dot(self.tangent2);
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn make_cp(pos: Vec3, pen: f32, fid: u64) -> ContactPoint {
		ContactPoint {
			world_position: pos,
			local_point_a: pos,
			local_point_b: pos,
			penetration: pen,
			feature_id: fid,
			..Default::default()
		}
	}

	#[test]
	fn manifold_reduces_candidates_to_four_preserving_deepest() {
		let mut m = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
		m.normal = Vec3::Y;
		m.compute_tangents();
		let candidates = [
			make_cp(Vec3::new(-1.0, 0.0, -1.0), 0.05, 1),
			make_cp(Vec3::new(1.0, 0.0, -1.0), 0.04, 2),
			make_cp(Vec3::new(1.0, 0.0, 1.0), 0.03, 3),
			make_cp(Vec3::new(-1.0, 0.0, 1.0), 0.06, 4),
			make_cp(Vec3::new(0.0, 0.0, 0.0), 0.25, 5), // deepest
			make_cp(Vec3::new(0.2, 0.0, -0.1), 0.01, 6),
		];
		m.reduce_contacts(&candidates);
		assert_eq!(m.contact_count, 4);
		assert!(
			m.contacts[..m.contact_count as usize].iter().any(|c| c.feature_id == 5),
			"deepest contact must be retained after 4-point reduction"
		);
	}

	#[test]
	fn manifold_inherit_impulses_matches_feature_id_and_rejects_flipped_normal() {
		let mut old = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
		old.normal = Vec3::Y;
		old.compute_tangents();
		let mut cp_old = make_cp(Vec3::new(0.5, 0.0, 0.5), 0.05, 42);
		cp_old.normal_impulse = 12.5;
		cp_old.tangent_impulse1 = 3.0;
		cp_old.tangent_impulse2 = -1.5;
		old.add_contact(cp_old);

		let mut fresh = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
		fresh.normal = Vec3::Y;
		fresh.compute_tangents();
		fresh.add_contact(make_cp(Vec3::new(0.51, 0.0, 0.5), 0.04, 42));
		fresh.inherit_impulses(&old, 0.04);
		assert!((fresh.contacts[0].normal_impulse - 12.5).abs() < 1e-4);

		// Flipped normal must not inherit impulses.
		let mut flipped = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
		flipped.normal = Vec3::NEG_Y;
		flipped.compute_tangents();
		flipped.add_contact(make_cp(Vec3::new(0.5, 0.0, 0.5), 0.04, 42));
		flipped.inherit_impulses(&old, 0.04);
		assert_eq!(flipped.contacts[0].normal_impulse, 0.0);
	}
}
