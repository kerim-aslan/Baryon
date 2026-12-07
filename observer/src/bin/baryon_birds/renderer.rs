// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use crate::game::ExplosionRing;
use crate::levels::SLING_POS;
use crate::viewport::BirdsViewportShared;
use baryon::Shape;
use baryon::math::{Pose, Vec3};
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
	pub sliced_mesh: Option<Arc<(Vec<Vec3>, Vec<u32>)>>,
}

#[derive(Debug, Clone, Default)]
pub struct BirdsRenderFrame {
	pub bodies: Vec<RenderBody>,
	pub trajectory: Vec<Vec3>,
	pub sling_bird_pos: Option<Vec3>,
	pub bird_cam_pose: Option<(Vec3, Vec3)>,
	pub explosions: Vec<ExplosionRing>,
}

#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
	pub target: Vec3,
	pub distance: f32,
	pub yaw: f32,
	pub pitch: f32,
}

impl Default for OrbitCamera {
	fn default() -> Self {
		Self {
			target: Vec3::new(0.0, 2.8, 0.0),
			distance: 26.0,
			yaw: 0.0,
			pitch: 0.16,
		}
	}
}

pub fn spawn_render_thread(
	latest_frame: Arc<Mutex<Arc<BirdsRenderFrame>>>,
	viewport_shared: Arc<Mutex<BirdsViewportShared>>,
	render_signal: Arc<RenderSignal>,
	mochi_tx: Sender<MochiRenderEvent>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-birds-render".to_owned())
		.spawn(move || {
			let mut mochi = match MochiGpuContext::new("Baryon Birds (Mochi)") {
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
				let cam = vp.orbit_camera;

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

				mochi.begin_frame(true);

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
				}

				{
					let debug = mochi.debug_draw_mut();
					let base = to_mochi_vec3(Vec3::new(SLING_POS.x, 0.0, SLING_POS.z));
					let fork = to_mochi_vec3(Vec3::new(SLING_POS.x, SLING_POS.y - 0.6, SLING_POS.z));
					let left_tip = to_mochi_vec3(SLING_POS + Vec3::new(0.0, 0.2, -0.55));
					let right_tip = to_mochi_vec3(SLING_POS + Vec3::new(0.0, 0.2, 0.55));
					let wood_col = [0.55, 0.32, 0.14, 1.0];
					debug.line(base, fork, wood_col);
					debug.line(fork, left_tip, wood_col);
					debug.line(fork, right_tip, wood_col);

					if let Some(bpos) = frame.sling_bird_pos {
						let bp = to_mochi_vec3(bpos);
						let band_col = [0.22, 0.16, 0.12, 1.0];
						debug.line(left_tip, bp, band_col);
						debug.line(right_tip, bp, band_col);
					}

					for (idx, pt) in frame.trajectory.iter().enumerate() {
						let r = if idx % 2 == 0 { 0.14 } else { 0.09 };
						debug.wire_sphere(to_mochi_vec3(*pt), r, [1.0, 0.96, 0.88, 1.0]);
					}

					for ex in &frame.explosions {
						debug.wire_sphere(to_mochi_vec3(ex.center), ex.radius, [1.0, 0.55, 0.15, 1.0]);
					}
				}

				let (eye, target) = if vp.bird_pov {
					if let Some((bpos, fwd)) = frame.bird_cam_pose {
						(bpos - fwd * 4.5 + Vec3::Y * 1.4, bpos + fwd * 8.0)
					} else {
						// Looking downrange from behind the slingshot
						(Vec3::new(-21.0, 4.4, 0.0), Vec3::new(8.0, 2.4, 0.0))
					}
				} else {
					let yaw_sin = cam.yaw.sin();
					let yaw_cos = cam.yaw.cos();
					let pitch_cos = cam.pitch.cos();
					let pitch_sin = cam.pitch.sin();
					let eye = cam.target
						+ Vec3::new(yaw_sin * pitch_cos, pitch_sin, yaw_cos * pitch_cos) * cam.distance.max(4.0);
					(eye, cam.target)
				};

				let _ = mochi.render_look_at(
					eye,
					target,
					if vp.bird_pov { 58.0 } else { 45.0 },
					220.0,
					[0.46, 0.72, 0.96, 1.0],
					width,
					height,
					time,
					dt,
				);
				wake_ui();
			}
		})
		.expect("failed to spawn baryon-birds-render thread")
}
