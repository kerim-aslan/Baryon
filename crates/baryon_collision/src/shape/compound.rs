// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::CompoundChild;
use baryon_core::PhysicsError;
use baryon_math::{Aabb, Mat3, Pose, Vec3};

pub(super) fn validate(children: &[CompoundChild]) -> Result<(), PhysicsError> {
	if children.is_empty() {
		return Err(PhysicsError::DegenerateGeometry);
	}
	for c in children {
		if !c.local_pose.is_finite() {
			return Err(PhysicsError::DegenerateGeometry);
		}
		c.shape.validate()?;
	}
	Ok(())
}

pub(super) fn local_aabb(children: &[CompoundChild]) -> Aabb {
	if children.is_empty() {
		return Aabb::ZERO;
	}
	let mut out = Aabb::EMPTY;
	for child in children {
		let child_aabb = child.shape.compute_local_aabb().transform_by_pose(&child.local_pose);
		out.merge(&child_aabb);
	}
	out
}

pub(super) fn volume_estimate(children: &[CompoundChild]) -> f32 {
	children.iter().map(|c| c.shape.volume_estimate()).sum()
}

pub(super) fn support_point(children: &[CompoundChild], pose: &Pose, world_dir: Vec3) -> Vec3 {
	if children.is_empty() {
		return pose.position;
	}
	let mut max_d = -1e30_f32;
	let mut best_pt = pose.position;
	for child in children {
		let child_pose = pose.compose(&child.local_pose);
		let pt = child.shape.support_point(&child_pose, world_dir);
		let d = pt.dot(world_dir);
		if d > max_d {
			max_d = d;
			best_pt = pt;
		}
	}
	best_pt
}

pub(super) fn compute_inertia(children: &[CompoundChild], total_mass: f32) -> Mat3 {
	if children.is_empty() || total_mass <= 0.0 {
		return Mat3::IDENTITY;
	}

	let mut total_vol = 0.0_f32;
	let mut volumes = Vec::with_capacity(children.len());
	for child in children {
		let vol = child.shape.volume_estimate();
		volumes.push(vol);
		total_vol += vol;
	}

	let mut total_i = Mat3::ZERO;
	for (i, child) in children.iter().enumerate() {
		let m_i = if total_vol > 1e-8 {
			total_mass * (volumes[i] / total_vol)
		} else {
			total_mass / (children.len() as f32)
		};
		if m_i <= 1e-12 {
			continue;
		}
		let i_local = child.shape.compute_inertia_tensor(m_i);
		let r = child.local_pose.orientation_matrix();
		let i_rot = r * i_local * r.transpose();

		// Parallel Axis Theorem relative to the body's local origin Vec3::ZERO.
		let d = child.local_pose.position;
		let parallel_axis = Mat3::from_cols(
			Vec3::new(m_i * (d.y * d.y + d.z * d.z), -m_i * d.x * d.y, -m_i * d.x * d.z),
			Vec3::new(-m_i * d.x * d.y, m_i * (d.x * d.x + d.z * d.z), -m_i * d.y * d.z),
			Vec3::new(-m_i * d.x * d.z, -m_i * d.y * d.z, m_i * (d.x * d.x + d.y * d.y)),
		);
		total_i = total_i + i_rot + parallel_axis;
	}
	total_i
}
