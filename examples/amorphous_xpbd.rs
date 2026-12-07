// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Headless XPBD amorphous soft-body PoC with two-way rigid-body coupling,
//! timing metrics (µs/step), volume conservation %, and bit-exact determinism check.

#![forbid(unsafe_code)]

use baryon::collision::{NarrowPhase, Shape};
use baryon::math::{Aabb, Pose, Vec3, safe_div_vec3, try_normalize_vec3};
use baryon::{BodyDesc, BodyHandle, BodyType, PhysicsWorld};
use std::collections::BTreeSet;
use std::time::Instant;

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

struct SoftBodyXpbd {
	// SoA particle buffers
	pos: Vec<Vec3>,
	prev_pos: Vec<Vec3>,
	vel: Vec<Vec3>,
	inv_mass: Vec<f32>,
	// Constraints
	dist_constraints: Vec<DistanceConstraint>,
	vol_constraints: Vec<VolumeConstraint>,
	// Parameters
	particle_radius: f32,
	dist_compliance: f32,
	vol_compliance: f32,
	damping: f32,
	friction: f32,
	initial_total_volume: f32,
}

impl SoftBodyXpbd {
	fn create_blob(
		center: Vec3,
		dims: [usize; 3],
		spacing: f32,
		total_mass: f32,
		particle_radius: f32,
		dist_compliance: f32,
		vol_compliance: f32,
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
					// Organic amorphous warp: slightly round corners + subtle asymmetry
					let norm_r = Vec3::new(
						local.x / half_extent.x.max(1e-4),
						local.y / half_extent.y.max(1e-4),
						local.z / half_extent.z.max(1e-4),
					);
					let radial = norm_r.length();
					let blob_scale = if radial > 1e-4 {
						1.0 - 0.14 * (radial - 1.0).max(0.0) + 0.05 * (norm_r.x * 2.1 + norm_r.z * 1.7).sin()
					} else {
						1.0
					};
					let p = center + local * blob_scale;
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

					// Standard 5-tetrahedron decomposition with alternating parity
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

		let mut sb = Self {
			pos,
			prev_pos,
			vel,
			inv_mass,
			dist_constraints,
			vol_constraints,
			particle_radius,
			dist_compliance,
			vol_compliance,
			damping: 0.25,
			friction: 0.45,
			initial_total_volume: 0.0,
		};
		sb.initial_total_volume = sb.total_volume();
		sb
	}

	fn total_volume(&self) -> f32 {
		self.vol_constraints
			.iter()
			.map(|vc| signed_tet_volume(self.pos[vc.i0], self.pos[vc.i1], self.pos[vc.i2], self.pos[vc.i3]))
			.sum()
	}

	fn compute_aabb(&self) -> Aabb {
		let mut min = Vec3::splat(f32::MAX);
		let mut max = Vec3::splat(f32::MIN);
		for &p in &self.pos {
			min = min.min(p);
			max = max.max(p);
		}
		let pad = Vec3::splat(self.particle_radius + 0.08);
		Aabb::new(min - pad, max + pad)
	}

	fn step(&mut self, world: &mut PhysicsWorld, dt: f32, substeps: usize, gravity: Vec3) {
		let sub_dt = dt / (substeps as f32);
		let inv_sub_dt = 1.0 / sub_dt;
		let inv_sub_dt_sq = inv_sub_dt * inv_sub_dt;
		let alpha_d = self.dist_compliance * inv_sub_dt_sq;
		let alpha_v = self.vol_compliance * inv_sub_dt_sq;

		// Broadphase once per frame against PhysicsWorld
		let aabb = self.compute_aabb();
		let center = (aabb.min + aabb.max) * 0.5;
		let half_extents = (aabb.max - aabb.min) * 0.5;
		let candidate_handles = world.overlap_box(center, half_extents, Default::default(), u32::MAX);

		let candidates: Vec<(BodyHandle, Shape, Pose, bool, Vec3)> = candidate_handles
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

		let particle_shape = Shape::Sphere {
			radius: self.particle_radius,
		};
		let mut impulse_accum: Vec<(BodyHandle, Vec3, Vec3)> = Vec::new();
		let damp_factor = (1.0 - self.damping * sub_dt).clamp(0.0, 1.0);

		for _ in 0..substeps {
			// 1. Predict positions
			for i in 0..self.pos.len() {
				if self.inv_mass[i] <= 0.0 {
					continue;
				}
				self.prev_pos[i] = self.pos[i];
				self.vel[i] = (self.vel[i] + gravity * sub_dt) * damp_factor;
				self.pos[i] += self.vel[i] * sub_dt;
			}

			// 2. Solve distance constraints (XPBD)
			for dc in &self.dist_constraints {
				let w0 = self.inv_mass[dc.i];
				let w1 = self.inv_mass[dc.j];
				let w_sum = w0 + w1;
				if w_sum <= 0.0 {
					continue;
				}
				let diff = self.pos[dc.i] - self.pos[dc.j];
				let len = diff.length();
				let Some(dir) = safe_div_vec3(diff, len) else {
					continue;
				};
				let c = len - dc.rest_len;
				let denom = w_sum + alpha_d;
				if denom <= 1e-12 {
					continue;
				}
				let dl = -c / denom;
				let corr = dir * dl;
				self.pos[dc.i] += corr * w0;
				self.pos[dc.j] -= corr * w1;
			}

			// 3. Solve signed tetrahedron volume constraints (XPBD)
			for vc in &self.vol_constraints {
				let p0 = self.pos[vc.i0];
				let p1 = self.pos[vc.i1];
				let p2 = self.pos[vc.i2];
				let p3 = self.pos[vc.i3];

				let g0 = (p3 - p1).cross(p2 - p1) / 6.0;
				let g1 = (p2 - p0).cross(p3 - p0) / 6.0;
				let g2 = (p3 - p0).cross(p1 - p0) / 6.0;
				let g3 = (p1 - p0).cross(p2 - p0) / 6.0;

				let w0 = self.inv_mass[vc.i0];
				let w1 = self.inv_mass[vc.i1];
				let w2 = self.inv_mass[vc.i2];
				let w3 = self.inv_mass[vc.i3];

				let w_sum = w0 * g0.length_squared()
					+ w1 * g1.length_squared()
					+ w2 * g2.length_squared()
					+ w3 * g3.length_squared();
				let denom = w_sum + alpha_v;
				if denom <= 1e-12 {
					continue;
				}

				let vol = signed_tet_volume(p0, p1, p2, p3);
				let c = vol - vc.rest_vol;
				let dl = (-c / denom).clamp(-0.5, 0.5);

				self.pos[vc.i0] += g0 * (dl * w0);
				self.pos[vc.i1] += g1 * (dl * w1);
				self.pos[vc.i2] += g2 * (dl * w2);
				self.pos[vc.i3] += g3 * (dl * w3);
			}

			// 4. Rigid-body coupling (depenetration + two-way impulse + surface friction)
			for i in 0..self.pos.len() {
				if self.inv_mass[i] <= 0.0 {
					continue;
				}
				let p_pose = Pose::from_position(self.pos[i]);
				for (handle, shape, body_pose, is_dynamic, body_vel) in &candidates {
					if let Some(hit) = NarrowPhase::compute_penetration(&particle_shape, &p_pose, shape, body_pose)
						&& hit.depth > 1e-5
						&& let Some(n) = try_normalize_vec3(hit.normal)
					{
						let push = n * hit.depth;
						self.pos[i] += push;

						// Tangential friction on surface
						let disp = self.pos[i] - self.prev_pos[i];
						let body_disp = *body_vel * sub_dt;
						let rel_disp = disp - body_disp;
						let normal_comp = rel_disp.dot(n);
						let tangent_disp = rel_disp - n * normal_comp;
						self.pos[i] -= tangent_disp * self.friction;

						if *is_dynamic {
							let particle_mass = 1.0 / self.inv_mass[i];
							let impulse_on_body = -n * (hit.depth * inv_sub_dt * particle_mass * 0.35);
							if impulse_on_body.is_finite() {
								impulse_accum.push((*handle, impulse_on_body, hit.point));
							}
						}
					}
				}
			}

			// 5. Derive velocities from position deltas
			for i in 0..self.pos.len() {
				if self.inv_mass[i] <= 0.0 {
					continue;
				}
				self.vel[i] = (self.pos[i] - self.prev_pos[i]) * inv_sub_dt;
			}
		}

		// Apply accumulated coupling impulses to dynamic rigid bodies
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

struct SimResult {
	step_times_us: Vec<f64>,
	max_vol_dev_pct: f32,
	final_vol_dev_pct: f32,
	box_final_pos: Vec3,
	final_positions: Vec<Vec3>,
	particle_count: usize,
	dist_count: usize,
	tet_count: usize,
}

fn run_simulation() -> SimResult {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	// Static floor
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(12.0, 0.5, 12.0),
			},
			body_type: BodyType::Static,
			friction: 0.6,
			..Default::default()
		})
		.expect("floor creation succeeds");

	// Dynamic rigid box sitting on the floor, slightly offset so the blob nudges & tilts it
	let rigid_box = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.35, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 2.0,
			friction: 0.5,
			restitution: 0.1,
			..Default::default()
		})
		.expect("dynamic box creation succeeds");

	// 6 x 5 x 6 = 180 particles
	let mut blob = SoftBodyXpbd::create_blob(
		Vec3::new(0.0, 3.0, 0.0),
		[6, 5, 6],
		0.32,
		6.0,
		0.09,
		1.5e-4,
		2.0e-5,
	);

	let dt = 1.0 / 60.0;
	let substeps = 5;
	let gravity = Vec3::new(0.0, -9.81, 0.0);
	let total_frames = 240;

	let mut step_times_us = Vec::with_capacity(total_frames);
	let mut max_vol_dev_pct = 0.0_f32;

	for _ in 0..total_frames {
		let t0 = Instant::now();
		blob.step(&mut world, dt, substeps, gravity);
		let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
		step_times_us.push(elapsed_us);

		world.step(dt);

		let vol = blob.total_volume();
		let dev_pct = ((vol - blob.initial_total_volume).abs() / blob.initial_total_volume) * 100.0;
		max_vol_dev_pct = max_vol_dev_pct.max(dev_pct);
	}

	let final_vol = blob.total_volume();
	let final_vol_dev_pct = ((final_vol - blob.initial_total_volume).abs() / blob.initial_total_volume) * 100.0;
	let box_final_pos = world.body(rigid_box).expect("box alive").pose.position;

	SimResult {
		step_times_us,
		max_vol_dev_pct,
		final_vol_dev_pct,
		box_final_pos,
		final_positions: blob.pos,
		particle_count: blob.inv_mass.len(),
		dist_count: blob.dist_constraints.len(),
		tet_count: blob.vol_constraints.len(),
	}
}

fn main() {
	let r1 = run_simulation();
	let r2 = run_simulation();

	let avg_us: f64 = r1.step_times_us.iter().sum::<f64>() / (r1.step_times_us.len() as f64);
	let min_us = r1.step_times_us.iter().copied().fold(f64::INFINITY, f64::min);
	let max_us = r1.step_times_us.iter().copied().fold(0.0_f64, f64::max);

	let deterministic = r1.box_final_pos.x.to_bits() == r2.box_final_pos.x.to_bits()
		&& r1.box_final_pos.y.to_bits() == r2.box_final_pos.y.to_bits()
		&& r1.box_final_pos.z.to_bits() == r2.box_final_pos.z.to_bits()
		&& r1.final_positions.iter().zip(&r2.final_positions).all(|(a, b)| {
			a.x.to_bits() == b.x.to_bits() && a.y.to_bits() == b.y.to_bits() && a.z.to_bits() == b.z.to_bits()
		});

	println!("=== Baryon XPBD Amorphous Soft-Body PoC ===");
	println!(
		"Mesh: {} particles, {} distance constraints, {} tetrahedra",
		r1.particle_count, r1.dist_count, r1.tet_count
	);
	println!(
		"XPBD step time (5 substeps @ 60 Hz): avg = {:.1} us, min = {:.1} us, max = {:.1} us",
		avg_us, min_us, max_us
	);
	println!(
		"Volume conservation: max deviation = {:.3}%, final deviation = {:.3}%",
		r1.max_vol_dev_pct, r1.final_vol_dev_pct
	);
	println!(
		"Rigid box coupling (start [0.350, 0.500, 0.000]): final = [{:.3}, {:.3}, {:.3}]",
		r1.box_final_pos.x, r1.box_final_pos.y, r1.box_final_pos.z
	);
	println!("Bit-exact determinism across two runs: {}", deterministic);

	assert!(deterministic, "simulation must be bit-exact deterministic");
}
