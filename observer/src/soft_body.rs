// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use baryon::collision::{NarrowPhase, Shape};
use baryon::math::{Aabb, Pose, Vec3, fma, safe_div_vec3, try_normalize_vec3};
use baryon::{BodyHandle, BodyType, PhysicsWorld};
use std::collections::BTreeSet;

#[derive(Debug, Clone)]
pub struct RenderSoftBody {
	pub vertices: Vec<Vec3>,
	pub indices: Vec<u32>,
	pub rgba: [u8; 4],
}

struct DistanceConstraint {
	i: usize,
	j: usize,
	rest_len: f32,
}

struct VolumeConstraint {
	i0: usize,
	i1: usize,
	i2: usize,
	i3: usize,
	rest_vol: f32,
}

pub struct SoftBodyXpbd {
	pos: Vec<Vec3>,
	prev_pos: Vec<Vec3>,
	vel: Vec<Vec3>,
	inv_mass: Vec<f32>,
	dist_constraints: Vec<DistanceConstraint>,
	vol_constraints: Vec<VolumeConstraint>,
	surface_indices: Vec<u32>,
	particle_radius: f32,
	dist_compliance: f32,
	vol_compliance: f32,
	damping: f32,
	friction: f32,
	rgba: [u8; 4],
}

impl SoftBodyXpbd {
	#[must_use]
	#[allow(clippy::too_many_arguments)]
	pub fn create_blob(
		center: Vec3,
		dims: [usize; 3],
		spacing: f32,
		total_mass: f32,
		particle_radius: f32,
		dist_compliance: f32,
		vol_compliance: f32,
		rgba: [u8; 4],
	) -> Self {
		let [nx, ny, nz] = dims;
		let count = nx * ny * nz;
		let mut pos = Vec::with_capacity(count);
		let mut prev_pos = Vec::with_capacity(count);
		let vel = vec![Vec3::ZERO; count];
		let particle_inv_mass = (count as f32) / total_mass.max(1e-4);
		let inv_mass = vec![particle_inv_mass; count];

		let half_extent = Vec3::new(
			(nx - 1) as f32 * 0.5 * spacing,
			(ny - 1) as f32 * 0.5 * spacing,
			(nz - 1) as f32 * 0.5 * spacing,
		);

		for iz in 0..nz {
			for iy in 0..ny {
				for ix in 0..nx {
					let local = Vec3::new(ix as f32 * spacing, iy as f32 * spacing, iz as f32 * spacing) - half_extent;
					// Spherize cube grid into an organic rounded amorphous blob
					let u = Vec3::new(
						local.x / half_extent.x.max(1e-4),
						local.y / half_extent.y.max(1e-4),
						local.z / half_extent.z.max(1e-4),
					);
					let u2 = u * u;
					let sx = u.x * fma(-0.5, u2.y + u2.z, 1.0 + (u2.y * u2.z) / 3.0).max(0.0).sqrt();
					let sy = u.y * fma(-0.5, u2.z + u2.x, 1.0 + (u2.z * u2.x) / 3.0).max(0.0).sqrt();
					let sz = u.z * fma(-0.5, u2.x + u2.y, 1.0 + (u2.x * u2.y) / 3.0).max(0.0).sqrt();
					let spherized = Vec3::new(sx * half_extent.x, sy * half_extent.y, sz * half_extent.z);
					let wobble = fma(0.08 * fma(u.x, 2.3, u.y * 1.9).sin(), (u.z * 2.1).cos(), 1.0);
					let p = center + spherized * wobble;
					pos.push(p);
					prev_pos.push(p);
				}
			}
		}

		let idx = |x: usize, y: usize, z: usize| -> usize { (z * ny + y) * nx + x };

		let mut edge_set: BTreeSet<(usize, usize)> = BTreeSet::new();
		let mut add_edge = |a: usize, b: usize| {
			let pair = if a < b { (a, b) } else { (b, a) };
			edge_set.insert(pair);
		};

		let mut vol_constraints = Vec::with_capacity((nx - 1) * (ny - 1) * (nz - 1) * 5);

		for iz in 0..(nz - 1) {
			for iy in 0..(ny - 1) {
				for ix in 0..(nx - 1) {
					let c000 = idx(ix, iy, iz);
					let c100 = idx(ix + 1, iy, iz);
					let c010 = idx(ix, iy + 1, iz);
					let c110 = idx(ix + 1, iy + 1, iz);
					let c001 = idx(ix, iy, iz + 1);
					let c101 = idx(ix + 1, iy, iz + 1);
					let c011 = idx(ix, iy + 1, iz + 1);
					let c111 = idx(ix + 1, iy + 1, iz + 1);

					let tets = if (ix + iy + iz) % 2 == 0 {
						[
							[c000, c100, c110, c101],
							[c000, c110, c010, c011],
							[c000, c011, c001, c101],
							[c111, c110, c101, c011],
							[c000, c110, c101, c011],
						]
					} else {
						[
							[c100, c110, c010, c111],
							[c000, c100, c010, c001],
							[c100, c101, c001, c111],
							[c010, c011, c001, c111],
							[c100, c010, c001, c111],
						]
					};

					for tet in tets {
						for a in 0..4 {
							for b in (a + 1)..4 {
								add_edge(tet[a], tet[b]);
							}
						}
						let mut v = signed_tet_volume(pos[tet[0]], pos[tet[1]], pos[tet[2]], pos[tet[3]]);
						let mut ordered = tet;
						if v < 0.0 {
							ordered.swap(1, 2);
							v = -v;
						}
						if v > 1e-9 {
							vol_constraints.push(VolumeConstraint {
								i0: ordered[0],
								i1: ordered[1],
								i2: ordered[2],
								i3: ordered[3],
								rest_vol: v,
							});
						}
					}
				}
			}
		}

		let dist_constraints: Vec<DistanceConstraint> = edge_set
			.into_iter()
			.map(|(i, j)| DistanceConstraint {
				i,
				j,
				rest_len: (pos[i] - pos[j]).length(),
			})
			.collect();

		let mut surface_indices = Vec::new();
		let mut push_tri = |a: usize, b: usize, c: usize, outward_hint: Vec3| {
			let pa = pos[a];
			let pb = pos[b];
			let pc = pos[c];
			let n = (pb - pa).cross(pc - pa);
			if n.dot(outward_hint) >= 0.0 {
				surface_indices.extend_from_slice(&[a as u32, b as u32, c as u32]);
			} else {
				surface_indices.extend_from_slice(&[a as u32, c as u32, b as u32]);
			}
		};

		for iz in 0..(nz - 1) {
			for iy in 0..(ny - 1) {
				let a = idx(0, iy, iz);
				let b = idx(0, iy + 1, iz);
				let c = idx(0, iy + 1, iz + 1);
				let d = idx(0, iy, iz + 1);
				push_tri(a, c, b, Vec3::NEG_X);
				push_tri(a, d, c, Vec3::NEG_X);

				let a = idx(nx - 1, iy, iz);
				let b = idx(nx - 1, iy + 1, iz);
				let c = idx(nx - 1, iy + 1, iz + 1);
				let d = idx(nx - 1, iy, iz + 1);
				push_tri(a, b, c, Vec3::X);
				push_tri(a, c, d, Vec3::X);
			}
		}
		for iz in 0..(nz - 1) {
			for ix in 0..(nx - 1) {
				let a = idx(ix, 0, iz);
				let b = idx(ix + 1, 0, iz);
				let c = idx(ix + 1, 0, iz + 1);
				let d = idx(ix, 0, iz + 1);
				push_tri(a, b, c, Vec3::NEG_Y);
				push_tri(a, c, d, Vec3::NEG_Y);

				let a = idx(ix, ny - 1, iz);
				let b = idx(ix + 1, ny - 1, iz);
				let c = idx(ix + 1, ny - 1, iz + 1);
				let d = idx(ix, ny - 1, iz + 1);
				push_tri(a, c, b, Vec3::Y);
				push_tri(a, d, c, Vec3::Y);
			}
		}
		for iy in 0..(ny - 1) {
			for ix in 0..(nx - 1) {
				let a = idx(ix, iy, 0);
				let b = idx(ix + 1, iy, 0);
				let c = idx(ix + 1, iy + 1, 0);
				let d = idx(ix, iy + 1, 0);
				push_tri(a, c, b, Vec3::NEG_Z);
				push_tri(a, d, c, Vec3::NEG_Z);

				let a = idx(ix, iy, nz - 1);
				let b = idx(ix + 1, iy, nz - 1);
				let c = idx(ix + 1, iy + 1, nz - 1);
				let d = idx(ix, iy + 1, nz - 1);
				push_tri(a, b, c, Vec3::Z);
				push_tri(a, c, d, Vec3::Z);
			}
		}

		Self {
			pos,
			prev_pos,
			vel,
			inv_mass,
			dist_constraints,
			vol_constraints,
			surface_indices,
			particle_radius,
			dist_compliance,
			vol_compliance,
			damping: 0.05,
			friction: 0.35,
			rgba,
		}
	}

	pub fn set_tuning(&mut self, dist_compliance: f32, vol_compliance: f32, damping: f32, friction: f32) {
		self.dist_compliance = dist_compliance.max(0.0);
		self.vol_compliance = vol_compliance.max(0.0);
		self.damping = damping.clamp(0.0, 2.0);
		self.friction = friction.clamp(0.0, 1.0);
	}

	pub fn apply_velocity_impulse(&mut self, dv: Vec3) {
		for (v, &im) in self.vel.iter_mut().zip(&self.inv_mass) {
			if im > 0.0 {
				*v += dv;
			}
		}
	}

	#[must_use]
	pub fn to_render(&self) -> RenderSoftBody {
		RenderSoftBody {
			vertices: self.pos.clone(),
			indices: self.surface_indices.clone(),
			rgba: self.rgba,
		}
	}

	fn compute_aabb(&self) -> Aabb {
		let mut min = Vec3::splat(f32::MAX);
		let mut max = Vec3::splat(f32::MIN);
		for &p in &self.pos {
			min = min.min(p);
			max = max.max(p);
		}
		let pad = Vec3::splat(self.particle_radius + 0.12);
		Aabb::new(min - pad, max + pad)
	}

	#[cfg(test)]
	pub fn step(&mut self, world: &mut PhysicsWorld, dt: f32, substeps: usize, gravity: Vec3) {
		Self::step_all(std::slice::from_mut(self), world, dt, substeps, gravity);
	}

	pub fn step_all(bodies: &mut [Self], world: &mut PhysicsWorld, dt: f32, substeps: usize, gravity: Vec3) {
		type RigidCandidate = (BodyHandle, Shape, Pose, bool, Vec3);
		if bodies.is_empty() || dt <= 0.0 || substeps == 0 {
			return;
		}
		let sub_dt = dt / (substeps as f32);
		let inv_sub_dt = 1.0 / sub_dt;
		let inv_sub_dt_sq = inv_sub_dt * inv_sub_dt;

		// Broadphase once per frame per soft body against PhysicsWorld
		let mut body_aabbs: Vec<Aabb> = Vec::with_capacity(bodies.len());
		let mut all_candidates: Vec<Vec<RigidCandidate>> = Vec::with_capacity(bodies.len());

		for sb in bodies.iter() {
			let aabb = sb.compute_aabb();
			let center = (aabb.min + aabb.max) * 0.5;
			let half_extents = (aabb.max - aabb.min) * 0.5;
			let handles = world.overlap_box(center, half_extents, Default::default(), u32::MAX);
			let candidates = handles
				.iter()
				.filter_map(|&h| {
					let view = world.body(h).ok()?;
					if view.collider.is_trigger {
						return None;
					}
					Some((
						h,
						view.collider.shape.clone(),
						*view.pose,
						view.body_type() == BodyType::Dynamic,
						view.motion.linear_velocity,
					))
				})
				.collect();
			body_aabbs.push(aabb);
			all_candidates.push(candidates);
		}

		let mut impulse_accum: Vec<(BodyHandle, Vec3, Vec3)> = Vec::new();

		for _ in 0..substeps {
			// 1. Predict + solve internal XPBD constraints for each soft body
			for sb in bodies.iter_mut() {
				let damp_factor = fma(-sb.damping, sub_dt, 1.0).clamp(0.0, 1.0);
				let alpha_d = sb.dist_compliance * inv_sub_dt_sq;
				let alpha_v = sb.vol_compliance * inv_sub_dt_sq;

				for i in 0..sb.pos.len() {
					if sb.inv_mass[i] <= 0.0 {
						continue;
					}
					sb.prev_pos[i] = sb.pos[i];
					sb.vel[i] = (sb.vel[i] + gravity * sub_dt) * damp_factor;
					sb.pos[i] += sb.vel[i] * sub_dt;
				}

				for dc in &sb.dist_constraints {
					let w0 = sb.inv_mass[dc.i];
					let w1 = sb.inv_mass[dc.j];
					let w_sum = w0 + w1;
					if w_sum <= 0.0 {
						continue;
					}
					let diff = sb.pos[dc.i] - sb.pos[dc.j];
					let len = diff.length();
					let Some(dir) = safe_div_vec3(diff, len) else {
						continue;
					};
					let c = len - dc.rest_len;
					let denom = w_sum + alpha_d;
					if denom <= 1e-12 {
						continue;
					}
					let corr = dir * (-c / denom);
					sb.pos[dc.i] += corr * w0;
					sb.pos[dc.j] -= corr * w1;
				}

				for vc in &sb.vol_constraints {
					let p0 = sb.pos[vc.i0];
					let p1 = sb.pos[vc.i1];
					let p2 = sb.pos[vc.i2];
					let p3 = sb.pos[vc.i3];

					let g0 = (p3 - p1).cross(p2 - p1) / 6.0;
					let g1 = (p2 - p0).cross(p3 - p0) / 6.0;
					let g2 = (p3 - p0).cross(p1 - p0) / 6.0;
					let g3 = (p1 - p0).cross(p2 - p0) / 6.0;

					let w0 = sb.inv_mass[vc.i0];
					let w1 = sb.inv_mass[vc.i1];
					let w2 = sb.inv_mass[vc.i2];
					let w3 = sb.inv_mass[vc.i3];

					let w_sum = fma(
						w3,
						g3.length_squared(),
						fma(w2, g2.length_squared(), fma(w1, g1.length_squared(), w0 * g0.length_squared())),
					);
					let denom = w_sum + alpha_v;
					if denom <= 1e-12 {
						continue;
					}

					let vol = signed_tet_volume(p0, p1, p2, p3);
					let c = vol - vc.rest_vol;
					let dl = (-c / denom).clamp(-0.5, 0.5);

					sb.pos[vc.i0] += g0 * (dl * w0);
					sb.pos[vc.i1] += g1 * (dl * w1);
					sb.pos[vc.i2] += g2 * (dl * w2);
					sb.pos[vc.i3] += g3 * (dl * w3);
				}
			}

			// 2. Soft-body <-> Soft-body particle collision (prevents interpenetration)
			for a_idx in 0..bodies.len() {
				for b_idx in (a_idx + 1)..bodies.len() {
					if !body_aabbs[a_idx].intersects(&body_aabbs[b_idx]) {
						continue;
					}
					let (left, right) = bodies.split_at_mut(b_idx);
					let sb_a = &mut left[a_idx];
					let sb_b = &mut right[0];
					let min_dist = sb_a.particle_radius + sb_b.particle_radius;
					let min_dist_sq = min_dist * min_dist;

					for i in 0..sb_a.pos.len() {
						let wa = sb_a.inv_mass[i];
						if wa <= 0.0 {
							continue;
						}
						let pa = sb_a.pos[i];
						for j in 0..sb_b.pos.len() {
							let wb = sb_b.inv_mass[j];
							if wb <= 0.0 {
								continue;
							}
							let diff = pa - sb_b.pos[j];
							let dist_sq = diff.length_squared();
							if dist_sq >= min_dist_sq {
								continue;
							}
							let dist = dist_sq.sqrt();
							let dir = safe_div_vec3(diff, dist).unwrap_or(Vec3::Y);
							let pen = min_dist - dist;
							let w_sum = wa + wb;
							let corr = dir * (pen / w_sum);
							sb_a.pos[i] += corr * wa;
							sb_b.pos[j] -= corr * wb;
						}
					}
				}
			}

			// 3. Soft-body <-> Rigid-body coupling
			for (sb_idx, sb) in bodies.iter_mut().enumerate() {
				let particle_shape = Shape::Sphere {
					radius: sb.particle_radius,
				};
				let candidates = &all_candidates[sb_idx];
				for i in 0..sb.pos.len() {
					if sb.inv_mass[i] <= 0.0 {
						continue;
					}
					let p_pose = Pose::from_position(sb.pos[i]);
					for (handle, shape, body_pose, is_dynamic, body_vel) in candidates {
						if let Some(hit) = NarrowPhase::compute_penetration(&particle_shape, &p_pose, shape, body_pose)
							&& hit.depth > 1e-5
							&& let Some(n) = try_normalize_vec3(hit.normal)
						{
							sb.pos[i] += n * hit.depth;

							let disp = sb.pos[i] - sb.prev_pos[i];
							let body_disp = *body_vel * sub_dt;
							let rel_disp = disp - body_disp;
							let normal_comp = rel_disp.dot(n);
							let tangent_disp = rel_disp - n * normal_comp;
							sb.pos[i] -= tangent_disp * sb.friction;

							if *is_dynamic {
								let particle_mass = 1.0 / sb.inv_mass[i];
								let impulse_on_body = -n * (hit.depth * inv_sub_dt * particle_mass * 0.35);
								if impulse_on_body.is_finite() {
									impulse_accum.push((*handle, impulse_on_body, hit.point));
								}
							}
						}
					}
				}

				for i in 0..sb.pos.len() {
					if sb.inv_mass[i] <= 0.0 {
						continue;
					}
					sb.vel[i] = (sb.pos[i] - sb.prev_pos[i]) * inv_sub_dt;
				}
			}
		}

		for (handle, impulse, point) in impulse_accum {
			if let Ok(mut body) = world.body_mut(handle) {
				let _ = body.apply_impulse_at_point(impulse, point);
			}
		}
	}
}

#[inline]
fn signed_tet_volume(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3) -> f32 {
	((p1 - p0).cross(p2 - p0)).dot(p3 - p0) / 6.0
}
