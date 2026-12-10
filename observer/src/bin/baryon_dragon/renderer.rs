// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use crate::game::{DragonBodyKind, ExplosionRing, terrain_height};
use crate::viewport::DragonViewportShared;
use baryon::Shape;
use baryon::math::{Pose, Quat, Vec3};
use mochi_scene::Vertex;
pub use observer::mochi_engine::RenderSignal;
use observer::mochi_engine::{MochiGpuContext, MochiRenderEvent, build_indexed_triangle_mesh, to_mochi_vec3};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct RenderBody {
	pub pose: Pose,
	pub shape: Shape,
	pub rgba: [u8; 4],
	pub kind: DragonBodyKind,
	pub sliced_mesh: Option<Arc<(Vec<Vec3>, Vec<u32>)>>,
}

#[derive(Debug, Clone)]
pub struct DragonRenderFrame {
	pub bodies: Vec<RenderBody>,
	pub chest_pose: Pose,
	pub wing_phase: f32,
	pub is_breathing_fire: bool,
	pub rings: Vec<(Vec3, bool)>,
	pub explosions: Vec<ExplosionRing>,
}

impl Default for DragonRenderFrame {
	fn default() -> Self {
		Self {
			bodies: Vec::new(),
			chest_pose: Pose::IDENTITY,
			wing_phase: 0.0,
			is_breathing_fire: false,
			rings: Vec::new(),
			explosions: Vec::new(),
		}
	}
}

fn build_valley_terrain_mesh() -> (Vec<Vertex>, Vec<u32>) {
	let nx = 64_usize;
	let nz = 64_usize;
	let cell = 4.2_f32;
	let half_x = (nx - 1) as f32 * cell * 0.5;
	let half_z = (nz - 1) as f32 * cell * 0.5;

	let mut positions = Vec::with_capacity(nx * nz);
	for iz in 0..nz {
		for ix in 0..nx {
			let wx = (ix as f32).mul_add(cell, -half_x) + 20.0;
			let wz = (iz as f32).mul_add(cell, -half_z);
			let wy = terrain_height(wx, wz);
			positions.push(Vec3::new(wx, wy, wz));
		}
	}

	let mut verts = Vec::with_capacity((nx - 1) * (nz - 1) * 6);
	let mut indices = Vec::with_capacity((nx - 1) * (nz - 1) * 6);

	for iz in 0..(nz - 1) {
		for ix in 0..(nx - 1) {
			let i00 = iz * nx + ix;
			let i10 = i00 + 1;
			let i01 = i00 + nx;
			let i11 = i01 + 1;

			for tri in [[i00, i01, i10], [i10, i01, i11]] {
				let p0 = positions[tri[0]];
				let p1 = positions[tri[1]];
				let p2 = positions[tri[2]];
				let n = (p1 - p0).cross(p2 - p0).normalize_or_zero().to_array();
				let avg_y = (p0.y + p1.y + p2.y) / 3.0;
				let col = if avg_y > 8.5 {
					[0.44, 0.46, 0.50, 1.0] // Rocky mountain peaks
				} else if avg_y > 2.2 {
					[0.24, 0.42, 0.20, 1.0] // Hillside forest green
				} else {
					[0.28, 0.52, 0.24, 1.0] // Lush valley meadow
				};
				let base = verts.len() as u32;
				verts.push(Vertex::new(p0.to_array(), n, [0.0, 0.0], col));
				verts.push(Vertex::new(p1.to_array(), n, [1.0, 0.0], col));
				verts.push(Vertex::new(p2.to_array(), n, [0.0, 1.0], col));
				indices.extend_from_slice(&[base, base + 1, base + 2]);
			}
		}
	}

	(verts, indices)
}

fn spawn_dragon_head_details(mochi: &mut MochiGpuContext, head_pose: &Pose, mouth_open: bool) {
	// Tapered snout
	let snout = head_pose.compose(&Pose::from_position(Vec3::new(0.95, 0.08, 0.0)));
	mochi.spawn_box(&snout, Vec3::new(0.55, 0.22, 0.30), [212, 48, 36, 255], true);

	// Lower jaw (drops open when breathing fire!)
	let jaw_angle = if mouth_open { -0.45 } else { -0.05 };
	let jaw = head_pose.compose(&Pose::new(
		Vec3::new(0.75, -0.26, 0.0),
		Quat::from_rotation_z(jaw_angle),
	));
	mochi.spawn_box(&jaw, Vec3::new(0.50, 0.12, 0.25), [168, 30, 28, 255], true);

	// Swept-back golden horns & glowing amber eyes
	for side in [-1.0_f32, 1.0_f32] {
		let horn = head_pose.compose(&Pose::new(
			Vec3::new(-0.35, 0.52, side * 0.38),
			Quat::from_rotation_z(0.55) * Quat::from_rotation_y(side * -0.22),
		));
		mochi.spawn_box(&horn, Vec3::new(0.75, 0.11, 0.11), [232, 178, 52, 255], true);

		let eye = head_pose.compose(&Pose::from_position(Vec3::new(0.55, 0.22, side * 0.36)));
		mochi.spawn_box(&eye, Vec3::new(0.12, 0.09, 0.08), [255, 210, 40, 255], false);
	}
}

pub fn spawn_render_thread(
	latest_frame: Arc<Mutex<Arc<DragonRenderFrame>>>,
	viewport_shared: Arc<Mutex<DragonViewportShared>>,
	render_signal: Arc<RenderSignal>,
	mochi_tx: Sender<MochiRenderEvent>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-dragon-render".to_owned())
		.spawn(move || {
			let mut mochi = match MochiGpuContext::new("Baryon Dragon (Mochi)") {
				Ok(m) => m,
				Err(err) => {
					eprintln!("Mochi init failed: {err}");
					return;
				}
			};
			let mut current_size = (0_u32, 0_u32);
			let mut last_seen_gen = 0_u64;
			let start = Instant::now();
			let mut prev_t = start;

			while let Some(next_gen) = render_signal.wait_for_change(last_seen_gen) {
				last_seen_gen = next_gen;
				let vp = viewport_shared.lock().map(|g| *g).unwrap_or_default();
				let width = vp.width.max(160);
				let height = vp.height.max(120);

				if (width, height) != current_size {
					match mochi.recreate_export_target(width, height) {
						Ok((handle, allocation_size)) => {
							current_size = (width, height);
							let _ = mochi_tx.send(MochiRenderEvent::ExportedTarget {
								handle,
								allocation_size,
								width,
								height,
							});
						}
						Err(err) => {
							eprintln!("Failed to recreate export target: {err}");
							continue;
						}
					}
				}

				let frame = latest_frame.lock().map(|g| Arc::clone(&g)).unwrap_or_default();
				let now = Instant::now();
				let dt = (now - prev_t).as_secs_f32().clamp(0.001, 0.1);
				prev_t = now;
				let time = (now - start).as_secs_f32();

				mochi.begin_frame(false);

				// Render procedural vertex-colored valley terrain
				if let Some(mat) = mochi.get_or_create_material([255, 255, 255, 255], false)
					&& let Some(terrain_mesh) = mochi.get_or_build_ptr_mesh(1, build_valley_terrain_mesh)
				{
					mochi.spawn_mesh_entity(&Pose::IDENTITY, mochi_math::Vec3::ONE, terrain_mesh, mat, false);
				}

				for rec in &frame.bodies {
					if let Some(sliced) = &rec.sliced_mesh {
						let transparent = rec.rgba[3] < 250;
						if let Some(mat) = mochi.get_or_create_material(rec.rgba, transparent) {
							let key = Arc::as_ptr(sliced) as usize;
							if let Some(mesh) = mochi.get_or_build_ptr_mesh(key, || {
								let (verts, idx): (Vec<Vertex>, Vec<u32>) =
									build_indexed_triangle_mesh(&sliced.0, &sliced.1);
								(verts, idx)
							}) {
								mochi.spawn_mesh_entity(&rec.pose, mochi_math::Vec3::ONE, mesh, mat, true);
							}
						}
						continue;
					}
					match &rec.shape {
						Shape::Box { half_extents } => {
							mochi.spawn_box(&rec.pose, *half_extents, rec.rgba, true);
						}
						Shape::Sphere { radius } => {
							if let Some(mat) = mochi.get_or_create_material(rec.rgba, false) {
								let mesh = mochi.get_cached_unit_sphere();
								mochi.spawn_mesh_entity(
									&rec.pose,
									mochi_math::Vec3::new(*radius, *radius, *radius),
									mesh,
									mat,
									true,
								);
							}
						}
						_ => {}
					}

					// Procedural anatomical details on dragon parts
					match rec.kind {
						DragonBodyKind::DragonHead => {
							spawn_dragon_head_details(&mut mochi, &rec.pose, frame.is_breathing_fire);
						}
						DragonBodyKind::DragonTail(idx) => {
							let spike = rec.pose.compose(&Pose::from_position(Vec3::new(0.0, 0.35, 0.0)));
							mochi.spawn_box(&spike, Vec3::new(0.16, 0.22, 0.07), [228, 168, 46, 255], true);
							if idx == 6 {
								let fin = rec.pose.compose(&Pose::from_position(Vec3::new(-0.75, 0.0, 0.0)));
								mochi.spawn_box(&fin, Vec3::new(0.45, 0.06, 0.55), [214, 146, 38, 255], true);
							}
						}
						_ => {}
					}
				}

				// Swept multi-ribbed flapping dragon wings
				let flap = frame.wing_phase.sin() * 0.62;
				for side in [-1.0_f32, 1.0_f32] {
					let inner_rot = Quat::from_rotation_x(side * flap) * Quat::from_rotation_y(side * -0.18);
					let inner_pose = frame.chest_pose.compose(&Pose::new(
						Vec3::new(-0.1, 0.32, side * 2.8),
						inner_rot,
					));
					// Leading wing bone + inner membrane
					mochi.spawn_box(&inner_pose, Vec3::new(1.10, 0.06, 2.15), [148, 24, 28, 255], true);
					let bone = inner_pose.compose(&Pose::from_position(Vec3::new(1.05, 0.06, 0.0)));
					mochi.spawn_box(&bone, Vec3::new(0.14, 0.12, 2.20), [96, 18, 20, 255], true);

					// Outer swept wingtip + claw
					let outer_rot = Quat::from_rotation_x(side * flap * 0.45) * Quat::from_rotation_y(side * -0.25);
					let outer_pose = inner_pose.compose(&Pose::new(
						Vec3::new(-0.45, 0.0, side * 2.35),
						outer_rot,
					));
					mochi.spawn_box(&outer_pose, Vec3::new(0.85, 0.05, 1.75), [212, 128, 36, 255], true);
				}

				{
					let debug = mochi.debug_draw_mut();
					for (rpos, passed) in &frame.rings {
						let col = if *passed {
							[0.3, 0.95, 0.45, 1.0]
						} else {
							[1.0, 0.82, 0.22, 1.0]
						};
						debug.wire_sphere(to_mochi_vec3(*rpos), 3.6, col);
					}
					for ex in &frame.explosions {
						debug.wire_sphere(to_mochi_vec3(ex.center), ex.radius, [1.0, 0.45, 0.12, 1.0]);
					}
				}

				let fwd = frame.chest_pose.transform_vector(Vec3::X).normalize_or_zero();
				let cam_rot = Quat::from_rotation_y(vp.orbit_yaw);
				let behind = cam_rot * (-fwd);
				let eye = frame.chest_pose.position + behind * vp.distance + Vec3::Y * vp.height_offset;
				let target = frame.chest_pose.position + fwd * 8.0 + Vec3::Y * 0.5;

				let _ = mochi.render_look_at(
					eye,
					target,
					56.0,
					260.0,
					[0.42, 0.66, 0.94, 1.0],
					width,
					height,
					time,
					dt,
				);
				wake_ui();
			}
		})
		.expect("failed to spawn baryon-dragon-render thread")
}
