// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::game::{CameraMode, GameHudState, SkidSegment, VisualEffect};
use crate::tracks::{Checkpoint, PropStyle, RoadQuad, RoadStripe};
use crate::viewport::DriveViewportShared;
use baryon::Shape;
use baryon::math::{Mat4, Pose, Vec3, Vec4};
use std::f32::consts::TAU;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct RenderBody {
	pub pose: Pose,
	pub shape: Shape,
	pub style: PropStyle,
	pub sliced_mesh: Option<Arc<(Vec<Vec3>, Vec<u32>)>>,
}

#[derive(Debug, Clone, Copy)]
pub struct RenderWheel {
	pub hardpoint: Vec3,
	pub wheel_center: Vec3,
	pub wheel_pose: Pose,
	pub radius: f32,
	pub width: f32,
	pub compression_ratio: f32,
	pub skid_intensity: f32,
}

#[derive(Debug, Clone)]
pub struct GameRenderFrame {
	pub bodies: Vec<RenderBody>,
	pub player_pose: Pose,
	pub player_forward: Vec3,
	pub player_velocity: Vec3,
	pub wheels: Vec<RenderWheel>,
	pub road_quads: Arc<Vec<RoadQuad>>,
	pub road_stripes: Arc<Vec<RoadStripe>>,
	pub checkpoints: Arc<Vec<Checkpoint>>,
	pub visual_zones: Arc<Vec<(Pose, Vec3, [u8; 3])>>,
	pub visual_effects: Vec<VisualEffect>,
	pub active_cp: usize,
	pub skid_marks: Vec<SkidSegment>,
	pub world_bounds: (Vec3, Vec3),
	pub step_counter: u64,
	pub hud: GameHudState,
}

#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
	pub distance: f32,
	pub yaw: f32,
	pub pitch: f32,
}

impl Default for OrbitCamera {
	fn default() -> Self {
		Self {
			distance: 11.5,
			yaw: 0.55,
			pitch: 0.34,
		}
	}
}

impl OrbitCamera {
	pub fn orbit(&mut self, dx: f32, dy: f32) {
		self.yaw = dx.mul_add(-0.008, self.yaw);
		self.pitch = dy.mul_add(0.008, self.pitch).clamp(-0.1, 1.35);
	}

	pub fn zoom(&mut self, delta: f32) {
		self.distance = (self.distance * delta.mul_add(-0.002, 1.0)).clamp(4.0, 45.0);
	}
}

pub struct ChaseCameraState {
	eye: Vec3,
	target: Vec3,
	initialized: bool,
}

impl Default for ChaseCameraState {
	fn default() -> Self {
		Self {
			eye: Vec3::new(-9.0, 4.0, 0.0),
			target: Vec3::new(3.0, 1.2, 0.0),
			initialized: false,
		}
	}
}

impl ChaseCameraState {
	pub fn update_view_proj(
		&mut self,
		mode: CameraMode,
		orbit: &OrbitCamera,
		frame: &GameRenderFrame,
		dt: f32,
		aspect: f32,
	) -> (Mat4, Vec3) {
		let car_pose = &frame.player_pose;
		let car_forward = frame.player_forward;
		let car_vel = frame.player_velocity;
		let flat_fwd = Vec3::new(car_forward.x, 0.0, car_forward.z).normalize_or_zero();
		let fwd = if flat_fwd.length_squared() > 1e-4 {
			flat_fwd
		} else {
			Vec3::X
		};
		let speed = car_vel.length();

		let (desired_eye, desired_target, fov_deg) = match mode {
			CameraMode::Chase => {
				let lag_dist = (speed * 0.05).min(2.2);
				(
					car_pose.position - fwd * (8.6 + lag_dist) + Vec3::Y * 3.5,
					car_pose.position + fwd * 4.0 + Vec3::Y * 1.1,
					52.0_f32,
				)
			}
			CameraMode::Close => (
				car_pose.position - fwd * 5.6 + Vec3::Y * 2.2,
				car_pose.position + fwd * 4.5 + Vec3::Y * 0.9,
				58.0_f32,
			),
			CameraMode::Hood => {
				let up_w = car_pose.transform_vector(Vec3::Y);
				let f_w = car_pose.transform_vector(Vec3::X);
				(
					car_pose.position + f_w * 0.8 + up_w * 1.15,
					car_pose.position + f_w * 18.0 + up_w * 0.7,
					64.0_f32,
				)
			}
			CameraMode::Orbit => {
				let cp = orbit.pitch.cos();
				let off = Vec3::new(
					orbit.distance * cp * orbit.yaw.sin(),
					orbit.distance * orbit.pitch.sin(),
					orbit.distance * cp * orbit.yaw.cos(),
				);
				(car_pose.position + off, car_pose.position + Vec3::Y * 0.8, 48.0_f32)
			}
		};

		if !self.initialized || matches!(mode, CameraMode::Hood | CameraMode::Orbit) {
			self.eye = desired_eye;
			self.target = desired_target;
			self.initialized = true;
		} else {
			let alpha_eye = 1.0 - (-8.5 * dt.clamp(0.001, 0.05)).exp();
			let alpha_tgt = 1.0 - (-12.0 * dt.clamp(0.001, 0.05)).exp();
			self.eye = self.eye + (desired_eye - self.eye) * alpha_eye;
			self.target = self.target + (desired_target - self.target) * alpha_tgt;
		}

		let shake_mag = frame.hud.camera_shake * 0.35;
		let shake_offset = if shake_mag > 1e-4 {
			let phase = frame.step_counter as f32;
			Vec3::new(
				(phase * 1.9).sin() * shake_mag,
				(phase * 2.7).cos() * shake_mag * 0.8,
				(phase * 3.1).sin() * shake_mag,
			)
		} else {
			Vec3::ZERO
		};

		let eye_shaken = self.eye + shake_offset;
		let tgt_shaken = self.target + shake_offset * 0.5;
		let view = Mat4::look_at_rh(eye_shaken, tgt_shaken, Vec3::Y);
		let proj = Mat4::perspective_rh(fov_deg.to_radians(), aspect.max(0.1), 0.25, 320.0);
		(proj * view, eye_shaken)
	}
}

#[derive(Debug, Clone, Copy)]
struct Rgba(u8, u8, u8, u8);

impl Rgba {
	const fn rgb(r: u8, g: u8, b: u8) -> Self {
		Self(r, g, b, 255)
	}

	#[allow(clippy::self_named_constructors)]
	const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
		Self(r, g, b, a)
	}
}

pub struct SoftFramebuffer {
	pub width: u32,
	pub height: u32,
	pub pixels: Vec<u8>,
	depth: Vec<f32>,
}

impl SoftFramebuffer {
	#[must_use]
	pub fn new(width: u32, height: u32) -> Self {
		let w = width.max(1);
		let h = height.max(1);
		let n = (w as usize) * (h as usize);
		Self {
			width: w,
			height: h,
			pixels: vec![0_u8; n * 4],
			depth: vec![f32::INFINITY; n],
		}
	}

	pub fn resize(&mut self, width: u32, height: u32) {
		let w = width.max(1);
		let h = height.max(1);
		if self.width == w && self.height == h {
			return;
		}
		self.width = w;
		self.height = h;
		let n = (w as usize) * (h as usize);
		self.pixels.resize(n * 4, 0);
		self.depth.resize(n, f32::INFINITY);
	}

	pub fn clear_sky_and_ground(&mut self, slow_mo: bool) {
		self.depth.fill(f32::INFINITY);
		let w = self.width as usize;
		let h = self.height as usize;
		let split = ((h as f32) * 0.42) as usize;
		for y in 0..h {
			let (mut r, mut g, mut b) = if y < split {
				let t = y as f32 / (split.max(1) as f32);
				(
					(42.0_f32.mul_add(t, 16.0)) as u8,
					(36.0_f32.mul_add(t, 24.0)) as u8,
					(44.0_f32.mul_add(t, 52.0)) as u8,
				)
			} else {
				let t = (y - split) as f32 / ((h - split).max(1) as f32);
				(
					((-12.0_f32).mul_add(t, 34.0)) as u8,
					((-14.0_f32).mul_add(t, 42.0)) as u8,
					((-12.0_f32).mul_add(t, 36.0)) as u8,
				)
			};
			if slow_mo {
				r = (r as f32 * 0.72) as u8;
				g = (g as f32 * 0.88) as u8;
				b = (b as f32 * 1.15).min(255.0) as u8;
			}
			let row_start = y * w * 4;
			for x in 0..w {
				let idx = row_start + x * 4;
				self.pixels[idx] = r;
				self.pixels[idx + 1] = g;
				self.pixels[idx + 2] = b;
				self.pixels[idx + 3] = 255;
			}
		}
	}

	#[inline]
	fn plot(&mut self, x: i32, y: i32, z: f32, col: Rgba, write_depth: bool) {
		if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
			return;
		}
		let idx = (y as usize) * (self.width as usize) + (x as usize);
		if z > self.depth[idx] {
			return;
		}
		let p = idx * 4;
		if col.3 == 255 {
			if write_depth {
				self.depth[idx] = z;
			}
			self.pixels[p] = col.0;
			self.pixels[p + 1] = col.1;
			self.pixels[p + 2] = col.2;
			self.pixels[p + 3] = 255;
		} else {
			let a = col.3 as f32 / 255.0;
			let inv = 1.0 - a;
			self.pixels[p] = (col.0 as f32).mul_add(a, self.pixels[p] as f32 * inv) as u8;
			self.pixels[p + 1] = (col.1 as f32).mul_add(a, self.pixels[p + 1] as f32 * inv) as u8;
			self.pixels[p + 2] = (col.2 as f32).mul_add(a, self.pixels[p + 2] as f32 * inv) as u8;
			self.pixels[p + 3] = 255;
		}
	}

	#[inline]
	fn clip_to_screen(&self, c: Vec4) -> [f32; 3] {
		let inv_w = 1.0 / c.w;
		let ndc_x = c.x * inv_w;
		let ndc_y = c.y * inv_w;
		let ndc_z = c.z * inv_w;
		[
			ndc_x.mul_add(0.5, 0.5) * self.width as f32,
			ndc_y.mul_add(-0.5, 0.5) * self.height as f32,
			ndc_z,
		]
	}

	#[inline]
	fn project(&self, vp: Mat4, p: Vec3) -> Option<[f32; 3]> {
		let clip = vp * p.extend(1.0);
		if clip.w <= 0.1 || clip.z < 0.0 || clip.z > clip.w {
			return None;
		}
		Some(self.clip_to_screen(clip))
	}

	fn draw_line_2d(&mut self, a: [f32; 3], b: [f32; 3], col: Rgba, ignore_depth: bool) {
		let dx = b[0] - a[0];
		let dy = b[1] - a[1];
		let steps = dx.abs().max(dy.abs()).ceil() as i32;
		if steps <= 0 {
			let z = if ignore_depth { -1.0 } else { a[2] - 0.0005 };
			self.plot(a[0] as i32, a[1] as i32, z, col, false);
			return;
		}
		let steps = steps.min(2048);
		let inv = 1.0 / (steps as f32);
		for i in 0..=steps {
			let t = i as f32 * inv;
			let x = dx.mul_add(t, a[0]) as i32;
			let y = dy.mul_add(t, a[1]) as i32;
			let z = if ignore_depth {
				-1.0
			} else {
				(b[2] - a[2]).mul_add(t, a[2]) - 0.0004
			};
			self.plot(x, y, z, col, false);
		}
	}

	fn draw_line_3d(&mut self, vp: Mat4, a: Vec3, b: Vec3, col: Rgba, ignore_depth: bool) {
		let mut ca = vp * a.extend(1.0);
		let mut cb = vp * b.extend(1.0);
		let da = ca.z - 0.001;
		let db = cb.z - 0.001;
		if da < 0.0 && db < 0.0 {
			return;
		}
		if da < 0.0 {
			let t = da / (da - db);
			ca = ca + (cb - ca) * t;
		} else if db < 0.0 {
			let t = db / (db - da);
			cb = cb + (ca - cb) * t;
		}
		if ca.w <= 1e-4 || cb.w <= 1e-4 {
			return;
		}
		self.draw_line_2d(self.clip_to_screen(ca), self.clip_to_screen(cb), col, ignore_depth);
	}

	fn fill_circle_2d(&mut self, cx: f32, cy: f32, r: i32, col: Rgba) {
		let cxi = cx as i32;
		let cyi = cy as i32;
		let r2 = r * r;
		for dy in -r..=r {
			for dx in -r..=r {
				if dx * dx + dy * dy <= r2 {
					self.plot(cxi + dx, cyi + dy, -1.0, col, false);
				}
			}
		}
	}

	fn fill_rect_2d(&mut self, x0: i32, y0: i32, w: i32, h: i32, col: Rgba) {
		for y in y0..(y0 + h) {
			for x in x0..(x0 + w) {
				self.plot(x, y, -1.0, col, false);
			}
		}
	}

	fn fill_triangle_2d(&mut self, p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], col: Rgba) {
		let min_x = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as i32;
		let max_x = p0[0].max(p1[0]).max(p2[0]).ceil().min((self.width as i32 - 1) as f32) as i32;
		let min_y = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as i32;
		let max_y = p0[1].max(p1[1]).max(p2[1]).ceil().min((self.height as i32 - 1) as f32) as i32;
		if min_x > max_x || min_y > max_y {
			return;
		}
		let area = (p1[1] - p0[1]).mul_add(-(p2[0] - p0[0]), (p1[0] - p0[0]) * (p2[1] - p0[1]));
		if area.abs() < 1e-4 {
			return;
		}
		let inv_area = 1.0 / area;
		let write_depth = col.3 == 255;

		for y in min_y..=max_y {
			let py = y as f32 + 0.5;
			for x in min_x..=max_x {
				let px = x as f32 + 0.5;
				let w0 = (p1[1] - py).mul_add(-(p2[0] - px), (p1[0] - px) * (p2[1] - py)) * inv_area;
				if w0 < 0.0 {
					continue;
				}
				let w1 = (p2[1] - py).mul_add(-(p0[0] - px), (p2[0] - px) * (p0[1] - py)) * inv_area;
				if w1 < 0.0 {
					continue;
				}
				let w2 = 1.0 - w0 - w1;
				if w2 < 0.0 {
					continue;
				}
				let z = w0.mul_add(p0[2], w1.mul_add(p1[2], w2 * p2[2]));
				self.plot(x, y, z, col, write_depth);
			}
		}
	}

	fn fill_triangle_3d(&mut self, vp: Mat4, a: Vec3, b: Vec3, c: Vec3, col: Rgba) {
		let clips = [vp * a.extend(1.0), vp * b.extend(1.0), vp * c.extend(1.0)];
		let dists = [clips[0].z - 0.002, clips[1].z - 0.002, clips[2].z - 0.002];
		let mut poly = [Vec4::ZERO; 4];
		let mut count = 0_usize;
		for i in 0..3 {
			let j = (i + 1) % 3;
			let ci = clips[i];
			let cj = clips[j];
			let di = dists[i];
			let dj = dists[j];
			if di >= 0.0 {
				poly[count] = ci;
				count += 1;
				if dj < 0.0 {
					let t = di / (di - dj);
					poly[count] = ci + (cj - ci) * t;
					count += 1;
				}
			} else if dj >= 0.0 {
				let t = di / (di - dj);
				poly[count] = ci + (cj - ci) * t;
				count += 1;
			}
		}
		if count < 3 {
			return;
		}
		let p0 = self.clip_to_screen(poly[0]);
		let p1 = self.clip_to_screen(poly[1]);
		let p2 = self.clip_to_screen(poly[2]);
		self.fill_triangle_2d(p0, p1, p2, col);
		if count == 4 {
			let p3 = self.clip_to_screen(poly[3]);
			self.fill_triangle_2d(p0, p2, p3, col);
		}
	}
}

fn style_color(style: PropStyle) -> Rgba {
	match style {
		PropStyle::Ground => Rgba::rgb(48, 56, 62),
		PropStyle::BarrierRed => Rgba::rgb(215, 62, 68),
		PropStyle::BarrierWhite => Rgba::rgb(228, 234, 244),
		PropStyle::Ramp => Rgba::rgb(245, 166, 52),
		PropStyle::Crate => Rgba::rgb(198, 138, 72),
		PropStyle::Seesaw => Rgba::rgb(95, 195, 235),
		PropStyle::Ice => Rgba::rgb(145, 210, 245),
		PropStyle::Terrain => Rgba::rgb(142, 112, 82),
		PropStyle::PlayerChassis => Rgba::rgb(230, 56, 68),
		PropStyle::GlassWall => Rgba::rgba(115, 225, 255, 145),
		PropStyle::ConcreteWall => Rgba::rgb(145, 152, 165),
		PropStyle::CoreMonolith => Rgba::rgb(255, 200, 50),
		PropStyle::GlassShard => Rgba::rgba(135, 235, 255, 175),
		PropStyle::ConcreteShard => Rgba::rgb(160, 165, 175),
		PropStyle::GoldShard => Rgba::rgb(255, 215, 70),
		PropStyle::Cannonball => Rgba::rgb(255, 130, 45),
		PropStyle::WreckingBall => Rgba::rgb(70, 75, 88),
		PropStyle::Buoy => Rgba::rgb(255, 105, 55),
	}
}

fn draw_box_solid(fb: &mut SoftFramebuffer, vp: Mat4, eye: Vec3, pose: &Pose, he: Vec3, base: Rgba, with_edges: bool) {
	let corners = [
		Vec3::new(-he.x, -he.y, -he.z),
		Vec3::new(he.x, -he.y, -he.z),
		Vec3::new(he.x, he.y, -he.z),
		Vec3::new(-he.x, he.y, -he.z),
		Vec3::new(-he.x, -he.y, he.z),
		Vec3::new(he.x, -he.y, he.z),
		Vec3::new(he.x, he.y, he.z),
		Vec3::new(-he.x, he.y, he.z),
	]
	.map(|c| pose.transform_point(c));

	let faces: [([usize; 4], Vec3); 6] = [
		([4, 5, 6, 7], Vec3::Z),
		([1, 0, 3, 2], Vec3::NEG_Z),
		([5, 1, 2, 6], Vec3::X),
		([0, 4, 7, 3], Vec3::NEG_X),
		([3, 7, 6, 2], Vec3::Y),
		([0, 1, 5, 4], Vec3::NEG_Y),
	];
	let light_dir = Vec3::new(0.45, 0.82, 0.35).normalize();
	let edge_col = Rgba::rgba(18, 22, 28, 175);

	for (idxs, local_n) in faces {
		let world_n = pose.orientation * local_n;
		let center = (corners[idxs[0]] + corners[idxs[1]] + corners[idxs[2]] + corners[idxs[3]]) * 0.25;
		if world_n.dot(eye - center) <= 0.0 {
			continue;
		}
		let shade = 0.48_f32.mul_add(world_n.dot(light_dir).max(0.0), 0.52);
		let fill = Rgba::rgba(
			(base.0 as f32 * shade) as u8,
			(base.1 as f32 * shade) as u8,
			(base.2 as f32 * shade) as u8,
			base.3,
		);
		fb.fill_triangle_3d(vp, corners[idxs[0]], corners[idxs[1]], corners[idxs[2]], fill);
		fb.fill_triangle_3d(vp, corners[idxs[0]], corners[idxs[2]], corners[idxs[3]], fill);
		if with_edges {
			fb.draw_line_3d(vp, corners[idxs[0]], corners[idxs[1]], edge_col, false);
			fb.draw_line_3d(vp, corners[idxs[1]], corners[idxs[2]], edge_col, false);
			fb.draw_line_3d(vp, corners[idxs[2]], corners[idxs[3]], edge_col, false);
			fb.draw_line_3d(vp, corners[idxs[3]], corners[idxs[0]], edge_col, false);
		}
	}
}

fn draw_mesh_solid(
	fb: &mut SoftFramebuffer,
	vp: Mat4,
	eye: Vec3,
	pose: &Pose,
	verts: &[Vec3],
	indices: &[u32],
	base: Rgba,
) {
	let light_dir = Vec3::new(0.45, 0.82, 0.35).normalize();
	let edge_col = Rgba::rgba(20, 24, 32, 165);
	for tri in indices.as_chunks::<3>().0 {
		let (Some(&a), Some(&b), Some(&c)) = (
			verts.get(tri[0] as usize),
			verts.get(tri[1] as usize),
			verts.get(tri[2] as usize),
		) else {
			continue;
		};
		let wa = pose.transform_point(a);
		let wb = pose.transform_point(b);
		let wc = pose.transform_point(c);
		let n = (wb - wa).cross(wc - wa).normalize_or_zero();
		let center = (wa + wb + wc) * (1.0 / 3.0);
		if n.dot(eye - center) <= 0.0 {
			continue;
		}
		let shade = 0.48_f32.mul_add(n.dot(light_dir).max(0.0), 0.52);
		let fill = Rgba::rgba(
			(base.0 as f32 * shade) as u8,
			(base.1 as f32 * shade) as u8,
			(base.2 as f32 * shade) as u8,
			base.3,
		);
		fb.fill_triangle_3d(vp, wa, wb, wc, fill);
		fb.draw_line_3d(vp, wa, wb, edge_col, false);
		fb.draw_line_3d(vp, wb, wc, edge_col, false);
		fb.draw_line_3d(vp, wc, wa, edge_col, false);
	}
}

fn draw_wire_circle_3d(fb: &mut SoftFramebuffer, vp: Mat4, center: Vec3, axes: (Vec3, Vec3), radius: f32, col: Rgba) {
	const SEGS: usize = 20;
	let (u, v) = axes;
	let mut prev: Option<Vec3> = None;
	for i in 0..=SEGS {
		let ang = (i as f32 / SEGS as f32) * TAU;
		let pt = center + u * (ang.cos() * radius) + v * (ang.sin() * radius);
		if let Some(a) = prev {
			fb.draw_line_3d(vp, a, pt, col, false);
		}
		prev = Some(pt);
	}
}

fn draw_sphere_wire(fb: &mut SoftFramebuffer, vp: Mat4, pose: &Pose, radius: f32, col: Rgba) {
	let ux = pose.orientation * Vec3::X;
	let uy = pose.orientation * Vec3::Y;
	let uz = pose.orientation * Vec3::Z;
	draw_wire_circle_3d(fb, vp, pose.position, (ux, uy), radius, col);
	draw_wire_circle_3d(fb, vp, pose.position, (ux, uz), radius, col);
	draw_wire_circle_3d(fb, vp, pose.position, (uy, uz), radius, col);
	if let Some(p) = fb.project(vp, pose.position) {
		let px_r = (radius * 5.0).clamp(3.0, 12.0) as i32;
		fb.fill_circle_2d(p[0], p[1], px_r, col);
	}
}

fn draw_player_car(fb: &mut SoftFramebuffer, vp: Mat4, eye: Vec3, frame: &GameRenderFrame) {
	let pose = &frame.player_pose;
	// Lower crimson sports body
	draw_box_solid(
		fb,
		vp,
		eye,
		pose,
		Vec3::new(2.05, 0.30, 0.92),
		Rgba::rgb(225, 48, 62),
		true,
	);
	// Upper cabin
	let cabin_pose = pose.compose(&Pose::from_position(Vec3::new(-0.18, 0.46, 0.0)));
	draw_box_solid(
		fb,
		vp,
		eye,
		&cabin_pose,
		Vec3::new(0.95, 0.24, 0.72),
		Rgba::rgb(52, 92, 138),
		true,
	);
	// Roof-mounted CCD cannon turret + barrel
	let turret_pose = pose.compose(&Pose::from_position(Vec3::new(0.15, 0.78, 0.0)));
	draw_box_solid(
		fb,
		vp,
		eye,
		&turret_pose,
		Vec3::new(0.32, 0.12, 0.24),
		Rgba::rgb(65, 72, 88),
		true,
	);
	let barrel_pose = pose.compose(&Pose::from_position(Vec3::new(0.95, 0.78, 0.0)));
	draw_box_solid(
		fb,
		vp,
		eye,
		&barrel_pose,
		Vec3::new(0.65, 0.06, 0.06),
		Rgba::rgb(245, 165, 55),
		true,
	);

	// Rear GT wing
	let wing_pose = pose.compose(&Pose::from_position(Vec3::new(-1.82, 0.62, 0.0)));
	draw_box_solid(
		fb,
		vp,
		eye,
		&wing_pose,
		Vec3::new(0.22, 0.05, 0.96),
		Rgba::rgb(28, 32, 40),
		true,
	);
	for z in [-0.55_f32, 0.55_f32] {
		let p0 = pose.transform_point(Vec3::new(-1.80, 0.30, z));
		let p1 = pose.transform_point(Vec3::new(-1.82, 0.60, z));
		fb.draw_line_3d(vp, p0, p1, Rgba::rgb(35, 40, 50), false);
	}

	// Headlights & Taillights
	for z in [-0.62_f32, 0.62_f32] {
		let hl = pose.transform_point(Vec3::new(2.07, 0.08, z));
		if let Some(p) = fb.project(vp, hl) {
			fb.fill_circle_2d(p[0], p[1], 3, Rgba::rgb(255, 245, 195));
		}
	}
	let tail_col = if frame.hud.braking || frame.hud.reversing {
		Rgba::rgb(255, 40, 45)
	} else {
		Rgba::rgb(135, 25, 30)
	};
	let tail_r = if frame.hud.braking || frame.hud.reversing { 4 } else { 2 };
	for z in [-0.62_f32, 0.62_f32] {
		let tl = pose.transform_point(Vec3::new(-2.07, 0.12, z));
		if let Some(p) = fb.project(vp, tl) {
			fb.fill_circle_2d(p[0], p[1], tail_r, tail_col);
		}
	}

	if frame.hud.nitro_active {
		for z in [-0.36_f32, 0.36_f32] {
			let exhaust = pose.transform_point(Vec3::new(-2.08, -0.05, z));
			let tip = pose.transform_point(Vec3::new(-3.25, -0.02, z));
			fb.draw_line_3d(vp, exhaust, tip, Rgba::rgb(85, 230, 255), true);
			fb.draw_line_3d(
				vp,
				exhaust,
				pose.transform_point(Vec3::new(-2.75, -0.04, z)),
				Rgba::rgb(255, 185, 65),
				true,
			);
		}
	}

	// 4 spinning & steering wheels
	for w in &frame.wheels {
		let comp = w.compression_ratio.clamp(0.0, 1.0);
		let strut_col = Rgba::rgb(
			(175.0_f32.mul_add(comp, 70.0)) as u8,
			((-130.0_f32).mul_add(comp, 225.0)) as u8,
			((-160.0_f32).mul_add(comp, 210.0)) as u8,
		);
		fb.draw_line_3d(vp, w.hardpoint, w.wheel_center, strut_col, false);

		let axle = w.wheel_pose.orientation * Vec3::Z;
		let u = w.wheel_pose.orientation * Vec3::X;
		let v = w.wheel_pose.orientation * Vec3::Y;
		let half_w = w.width * 0.5;
		let rim_l = w.wheel_center - axle * half_w;
		let rim_r = w.wheel_center + axle * half_w;

		let skid = w.skid_intensity.clamp(0.0, 1.0);
		let tire_col = Rgba::rgb(
			(200.0_f32.mul_add(skid, 45.0)) as u8,
			((-50.0_f32).mul_add(skid, 185.0)) as u8,
			((-150.0_f32).mul_add(skid, 210.0)) as u8,
		);
		const SEGS: usize = 16;
		let mut prev_l: Option<Vec3> = None;
		let mut prev_r: Option<Vec3> = None;
		for s in 0..=SEGS {
			let ang = (s as f32 / SEGS as f32) * TAU;
			let dir = u * ang.cos() + v * ang.sin();
			let pl = rim_l + dir * w.radius;
			let pr = rim_r + dir * w.radius;
			if let (Some(al), Some(ar)) = (prev_l, prev_r) {
				fb.draw_line_3d(vp, al, pl, tire_col, false);
				fb.draw_line_3d(vp, ar, pr, tire_col, false);
			}
			if s % 3 == 0 {
				fb.draw_line_3d(vp, rim_l, pl, Rgba::rgb(175, 185, 200), false);
				fb.draw_line_3d(vp, rim_r, pr, Rgba::rgb(175, 185, 200), false);
				fb.draw_line_3d(vp, pl, pr, tire_col, false);
			}
			prev_l = Some(pl);
			prev_r = Some(pr);
		}
	}
}

fn draw_visual_zones_and_vfx(fb: &mut SoftFramebuffer, vp: Mat4, frame: &GameRenderFrame) {
	for &(pose, he, rgb) in frame.visual_zones.iter() {
		let col = Rgba::rgba(rgb[0], rgb[1], rgb[2], 140);
		let corners = [
			Vec3::new(-he.x, -he.y, -he.z),
			Vec3::new(he.x, -he.y, -he.z),
			Vec3::new(he.x, he.y, -he.z),
			Vec3::new(-he.x, he.y, -he.z),
			Vec3::new(-he.x, -he.y, he.z),
			Vec3::new(he.x, -he.y, he.z),
			Vec3::new(he.x, he.y, he.z),
			Vec3::new(-he.x, he.y, he.z),
		]
		.map(|c| pose.transform_point(c));
		for (i, j) in [
			(0, 1),
			(1, 2),
			(2, 3),
			(3, 0),
			(4, 5),
			(5, 6),
			(6, 7),
			(7, 4),
			(0, 4),
			(1, 5),
			(2, 6),
			(3, 7),
		] {
			fb.draw_line_3d(vp, corners[i], corners[j], col, false);
		}
		if he.y < 0.1 {
			let fill = Rgba::rgba(rgb[0], rgb[1], rgb[2], 70);
			fb.fill_triangle_3d(vp, corners[3], corners[7], corners[6], fill);
			fb.fill_triangle_3d(vp, corners[3], corners[6], corners[2], fill);
		}
	}

	for fx in &frame.visual_effects {
		match *fx {
			VisualEffect::ShockwaveRing {
				center, radius, color, ..
			} => {
				let col = Rgba::rgb(color[0], color[1], color[2]);
				draw_wire_circle_3d(fb, vp, center, (Vec3::X, Vec3::Z), radius, col);
				draw_wire_circle_3d(fb, vp, center + Vec3::Y * 0.4, (Vec3::X, Vec3::Z), radius * 0.85, col);
			}
			VisualEffect::Tracer { a, b, color, .. } => {
				fb.draw_line_3d(vp, a, b, Rgba::rgb(color[0], color[1], color[2]), true);
			}
		}
	}
}

fn draw_checkpoints(fb: &mut SoftFramebuffer, vp: Mat4, frame: &GameRenderFrame) {
	for (i, cp) in frame.checkpoints.iter().enumerate() {
		let is_active = i == frame.active_cp;
		let col = if is_active {
			Rgba::rgb(255, 215, 65)
		} else {
			Rgba::rgba(75, 165, 185, 130)
		};
		let right = cp.forward.cross(Vec3::Y).normalize_or_zero();
		let left_base = cp.position - right * cp.half_width;
		let right_base = cp.position + right * cp.half_width;
		let h = if is_active { cp.height + 0.8 } else { cp.height };
		let left_top = left_base + Vec3::Y * h;
		let right_top = right_base + Vec3::Y * h;
		fb.draw_line_3d(vp, left_base, left_top, col, is_active);
		fb.draw_line_3d(vp, right_base, right_top, col, is_active);
		fb.draw_line_3d(vp, left_top, right_top, col, is_active);
		if is_active {
			fb.draw_line_3d(
				vp,
				left_top - Vec3::Y * 0.4,
				right_top - Vec3::Y * 0.4,
				Rgba::rgb(75, 240, 215),
				true,
			);
		}
	}

	if let Some(cp) = frame.checkpoints.get(frame.active_cp) {
		let dir = Vec3::new(
			cp.position.x - frame.player_pose.position.x,
			0.0,
			cp.position.z - frame.player_pose.position.z,
		)
		.normalize_or_zero();
		if dir.length_squared() > 1e-4 {
			let side = dir.cross(Vec3::Y).normalize_or_zero();
			let base = frame.player_pose.position + Vec3::Y * 2.1;
			let tip = base + dir * 1.4;
			let col = Rgba::rgb(255, 220, 70);
			fb.draw_line_3d(vp, base, tip, col, true);
			fb.draw_line_3d(vp, tip, tip - dir * 0.4 + side * 0.32, col, true);
			fb.draw_line_3d(vp, tip, tip - dir * 0.4 - side * 0.32, col, true);
		}
	}
}

fn draw_minimap(fb: &mut SoftFramebuffer, frame: &GameRenderFrame) {
	if fb.width < 220 || fb.height < 160 {
		return;
	}
	let size = 112_i32;
	let margin = 12_i32;
	let x0 = (fb.width as i32) - size - margin;
	let y0 = margin;
	fb.fill_rect_2d(x0, y0, size, size, Rgba::rgba(14, 18, 28, 185));

	let (bmin, bmax) = frame.world_bounds;
	let span_x = (bmax.x - bmin.x).max(1.0);
	let span_z = (bmax.z - bmin.z).max(1.0);
	let map_pt = |p: Vec3| -> [f32; 3] {
		let nx = ((p.x - bmin.x) / span_x).clamp(0.05, 0.95);
		let nz = ((p.z - bmin.z) / span_z).clamp(0.05, 0.95);
		[
			nx.mul_add((size - 12) as f32, (x0 + 6) as f32),
			nz.mul_add((size - 12) as f32, (y0 + 6) as f32),
			-1.0,
		]
	};

	if frame.checkpoints.len() >= 2 {
		for i in 0..frame.checkpoints.len() {
			let a = map_pt(frame.checkpoints[i].position);
			let b = map_pt(frame.checkpoints[(i + 1) % frame.checkpoints.len()].position);
			fb.draw_line_2d(a, b, Rgba::rgb(90, 120, 150), true);
		}
	}
	if let Some(cp) = frame.checkpoints.get(frame.active_cp) {
		let p = map_pt(cp.position);
		fb.fill_circle_2d(p[0], p[1], 4, Rgba::rgb(255, 215, 65));
	}
	let car_p = map_pt(frame.player_pose.position);
	let car_tip = map_pt(frame.player_pose.position + frame.player_forward * 8.0);
	fb.draw_line_2d(car_p, car_tip, Rgba::rgb(255, 110, 110), true);
	fb.fill_circle_2d(car_p[0], car_p[1], 3, Rgba::rgb(255, 70, 80));
}

pub fn render_game_frame(
	fb: &mut SoftFramebuffer,
	camera: &mut ChaseCameraState,
	mode: CameraMode,
	orbit: &OrbitCamera,
	frame: &GameRenderFrame,
	dt: f32,
) {
	let aspect = fb.width as f32 / (fb.height.max(1) as f32);
	let (vp, eye) = camera.update_view_proj(mode, orbit, frame, dt, aspect);
	fb.clear_sky_and_ground(frame.hud.slow_mo);

	for q in frame.road_quads.iter() {
		let col = Rgba::rgb(q.color[0], q.color[1], q.color[2]);
		fb.fill_triangle_3d(vp, q.corners[0], q.corners[1], q.corners[2], col);
		fb.fill_triangle_3d(vp, q.corners[0], q.corners[2], q.corners[3], col);
	}

	for s in frame.road_stripes.iter() {
		fb.draw_line_3d(vp, s.a, s.b, Rgba::rgb(s.color[0], s.color[1], s.color[2]), false);
	}

	for sk in &frame.skid_marks {
		fb.draw_line_3d(vp, sk.a, sk.b, Rgba::rgba(18, 20, 26, 210), false);
	}

	// Render solid opaque props first, then translucent glass/shards/zones
	for pass in 0..2 {
		for rec in &frame.bodies {
			let col = style_color(rec.style);
			let is_translucent = col.3 < 255;
			if (pass == 0 && is_translucent) || (pass == 1 && !is_translucent) {
				continue;
			}
			if let Some(mesh) = &rec.sliced_mesh {
				draw_mesh_solid(fb, vp, eye, &rec.pose, &mesh.0, &mesh.1, col);
				continue;
			}
			match &rec.shape {
				Shape::Box { half_extents } => {
					let draw_edges = !matches!(rec.style, PropStyle::Ice);
					draw_box_solid(fb, vp, eye, &rec.pose, *half_extents, col, draw_edges);
				}
				Shape::Sphere { radius } => {
					draw_sphere_wire(fb, vp, &rec.pose, *radius, col);
				}
				Shape::Heightfield(hf) => {
					let bounds = hf.bounds();
					hf.query_triangles(&bounds, |tri| {
						let a = rec.pose.transform_point(tri.v0);
						let b = rec.pose.transform_point(tri.v1);
						let c = rec.pose.transform_point(tri.v2);
						if a.distance_squared(frame.player_pose.position) < 95.0 * 95.0 {
							fb.draw_line_3d(vp, a, b, col, false);
							fb.draw_line_3d(vp, b, c, col, false);
							fb.draw_line_3d(vp, c, a, col, false);
						}
					});
				}
				_ => {}
			}
		}
		if pass == 0 {
			draw_player_car(fb, vp, eye, frame);
		}
	}

	draw_visual_zones_and_vfx(fb, vp, frame);
	draw_checkpoints(fb, vp, frame);
	draw_minimap(fb, frame);
}

struct SignalState {
	generation: u64,
	shutdown: bool,
}

pub struct RenderSignal {
	state: Mutex<SignalState>,
	cv: Condvar,
}

impl RenderSignal {
	#[must_use]
	pub fn new() -> Self {
		Self {
			state: Mutex::new(SignalState {
				generation: 1,
				shutdown: false,
			}),
			cv: Condvar::new(),
		}
	}

	pub fn notify(&self) {
		if let Ok(mut guard) = self.state.lock() {
			guard.generation = guard.generation.wrapping_add(1);
			self.cv.notify_one();
		}
	}

	pub fn shutdown(&self) {
		if let Ok(mut guard) = self.state.lock() {
			guard.shutdown = true;
			self.cv.notify_all();
		}
	}

	fn wait_for_change(&self, last_gen: u64) -> Option<u64> {
		let mut guard = self.state.lock().ok()?;
		while !guard.shutdown && guard.generation == last_gen {
			guard = self.cv.wait(guard).ok()?;
		}
		if guard.shutdown { None } else { Some(guard.generation) }
	}
}

impl Default for RenderSignal {
	fn default() -> Self {
		Self::new()
	}
}

pub struct ReadyFramebuffer {
	pub fb: SoftFramebuffer,
	pub generation: u64,
}

impl ReadyFramebuffer {
	#[must_use]
	pub fn new(width: u32, height: u32) -> Self {
		Self {
			fb: SoftFramebuffer::new(width, height),
			generation: 0,
		}
	}
}

pub fn spawn_render_thread(
	signal: Arc<RenderSignal>,
	latest_frame: Arc<Mutex<Arc<GameRenderFrame>>>,
	viewport_shared: Arc<Mutex<DriveViewportShared>>,
	ready_fb: Arc<Mutex<ReadyFramebuffer>>,
	ready_fb_gen: Arc<AtomicU64>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-drive-render".to_owned())
		.spawn(move || {
			let mut back_fb = SoftFramebuffer::new(960, 600);
			let mut chase_cam = ChaseCameraState::default();
			let mut last_seen_gen = 0_u64;
			let mut produced_gen = 0_u64;
			let mut last_render = Instant::now();

			while let Some(next_gen) = signal.wait_for_change(last_seen_gen) {
				last_seen_gen = next_gen;
				let dt = last_render.elapsed().as_secs_f32().clamp(0.004, 0.05);
				last_render = Instant::now();

				let frame = match latest_frame.lock() {
					Ok(guard) => Arc::clone(&guard),
					Err(_) => break,
				};
				let vp = match viewport_shared.lock() {
					Ok(guard) => *guard,
					Err(_) => break,
				};

				back_fb.resize(vp.width.clamp(160, 960), vp.height.clamp(120, 600));
				render_game_frame(
					&mut back_fb,
					&mut chase_cam,
					vp.camera_mode,
					&vp.orbit_camera,
					&frame,
					dt,
				);

				produced_gen = produced_gen.wrapping_add(1);
				if let Ok(mut ready) = ready_fb.lock() {
					std::mem::swap(&mut ready.fb, &mut back_fb);
					ready.generation = produced_gen;
					ready_fb_gen.store(produced_gen, Ordering::Release);
				}

				wake_ui();
			}
		})
		.expect("Failed to spawn baryon-drive-render thread")
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::game::{DriveKeys, GameSimulation};
	use crate::tracks::TrackKind;

	fn crc32(data: &[u8]) -> u32 {
		let mut crc = 0xFFFF_FFFF_u32;
		for &b in data {
			crc ^= u32::from(b);
			for _ in 0..8 {
				let mask = (crc & 1).wrapping_neg();
				crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
			}
		}
		!crc
	}

	fn adler32(data: &[u8]) -> u32 {
		const MOD: u32 = 65_521;
		let mut s1 = 1_u32;
		let mut s2 = 0_u32;
		for &b in data {
			s1 = (s1 + u32::from(b)) % MOD;
			s2 = (s2 + s1) % MOD;
		}
		(s2 << 16) | s1
	}

	fn push_png_chunk(out: &mut Vec<u8>, tag: [u8; 4], payload: &[u8]) {
		out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
		let crc_start = out.len();
		out.extend_from_slice(&tag);
		out.extend_from_slice(payload);
		let crc = crc32(&out[crc_start..]);
		out.extend_from_slice(&crc.to_be_bytes());
	}

	fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
		let stride = (width as usize) * 4;
		let mut raw = Vec::with_capacity((stride + 1) * (height as usize));
		for y in 0..(height as usize) {
			raw.push(0);
			let row_start = y * stride;
			raw.extend_from_slice(&rgba[row_start..row_start + stride]);
		}
		let mut zlib = Vec::with_capacity(raw.len() + 64);
		zlib.push(0x78);
		zlib.push(0x01);
		let mut offset = 0_usize;
		while offset < raw.len() {
			let chunk_len = (raw.len() - offset).min(65_535);
			let is_final = u8::from(offset + chunk_len == raw.len());
			zlib.push(is_final);
			let len_u16 = chunk_len as u16;
			zlib.extend_from_slice(&len_u16.to_le_bytes());
			zlib.extend_from_slice(&(!len_u16).to_le_bytes());
			zlib.extend_from_slice(&raw[offset..offset + chunk_len]);
			offset += chunk_len;
		}
		zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

		let mut png = Vec::with_capacity(zlib.len() + 64);
		png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
		let mut ihdr = Vec::with_capacity(13);
		ihdr.extend_from_slice(&width.to_be_bytes());
		ihdr.extend_from_slice(&height.to_be_bytes());
		ihdr.push(8);
		ihdr.push(6);
		ihdr.push(0);
		ihdr.push(0);
		ihdr.push(0);
		push_png_chunk(&mut png, *b"IHDR", &ihdr);
		push_png_chunk(&mut png, *b"IDAT", &zlib);
		push_png_chunk(&mut png, *b"IEND", &[]);
		png
	}

	#[test]
	fn all_tracks_simulate_driving_drift_nitro_and_render_headlessly() {
		let dt = 1.0 / 60.0;
		for kind in TrackKind::ALL {
			let mut sim = GameSimulation::new(kind);
			let start_pos = sim.world.body(sim.track.vehicle.chassis()).unwrap().pose.position;

			for step in 0..150 {
				let keys = if step < 80 {
					DriveKeys {
						forward: true,
						nitro: true,
						..Default::default()
					}
				} else {
					DriveKeys {
						forward: true,
						left: true,
						handbrake: true,
						..Default::default()
					}
				};
				let _ = sim.step_fixed(keys, dt);
			}

			let after_pos = sim.world.body(sim.track.vehicle.chassis()).unwrap().pose.position;
			assert!(
				after_pos.distance(start_pos) > 10.0,
				"{kind:?} car should drive far from spawn"
			);
			assert!(sim.nitro < 99.0, "{kind:?} nitro should be consumed when active");

			sim.flip_car_upright();
			let flipped_up = sim
				.world
				.body(sim.track.vehicle.chassis())
				.unwrap()
				.pose
				.transform_vector(Vec3::Y);
			assert!(flipped_up.y > 0.99);

			let mut fb = SoftFramebuffer::new(320, 180);
			let mut cam = ChaseCameraState::default();
			let frame = sim.build_render_frame();
			render_game_frame(
				&mut fb,
				&mut cam,
				CameraMode::Chase,
				&OrbitCamera::default(),
				&frame,
				dt,
			);
			let png = encode_rgba_png(fb.width, fb.height, &fb.pixels);
			assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

			let top_px = [fb.pixels[0], fb.pixels[1], fb.pixels[2]];
			let non_bg = fb
				.pixels
				.as_chunks::<4>()
				.0
				.iter()
				.filter(|px| px[0].abs_diff(top_px[0]) > 25 || px[1].abs_diff(top_px[1]) > 25)
				.count();
			assert!(non_bg > 600, "{kind:?} rendered frame should contain track & car");

			sim.respawn_car();
		}
	}

	#[test]
	fn neon_circuit_advances_checkpoints_when_driven() {
		let mut sim = GameSimulation::new(TrackKind::NeonCircuit);
		let dt = 1.0 / 60.0;
		for _ in 0..220 {
			let _ = sim.step_fixed(
				DriveKeys {
					forward: true,
					nitro: true,
					..Default::default()
				},
				dt,
			);
		}
		assert!(
			sim.next_cp > 0,
			"driving straight from NeonCircuit start should pass checkpoint 0, got next_cp={}",
			sim.next_cp
		);
	}

	#[test]
	fn chaos_arena_cannon_fracture_explosion_and_buoyancy_work() {
		let mut sim = GameSimulation::new(TrackKind::ChaosArena);
		let dt = 1.0 / 60.0;

		// Settle 10 steps, then fire CCD cannonball at the glass wall right ahead (-4, 1.8, 0)
		for _ in 0..10 {
			let _ = sim.step_fixed(DriveKeys::default(), dt);
		}
		assert!(sim.fire_cannon(), "cannon must fire when off cooldown");
		for _ in 0..45 {
			let _ = sim.step_fixed(DriveKeys::default(), dt);
		}

		assert!(
			sim.shattered_count >= 1,
			"CCD cannonball should impact and Voronoi-shatter glass wall"
		);
		assert!(sim.chaos_score > 0, "shattering wall must award chaos score");
		assert!(!sim.shard_meshes.is_empty(), "shattered shards must retain 3D meshes");

		// Drive forward near the 2nd glass wall (x = 14) and trigger EMP shockwave
		for _ in 0..145 {
			let _ = sim.step_fixed(
				DriveKeys {
					forward: true,
					..Default::default()
				},
				dt,
			);
		}
		let car_pos = sim.world.body(sim.track.vehicle.chassis()).unwrap().pose.position;
		let blasted = sim.trigger_shockwave();
		assert!(
			blasted > 0,
			"EMP shockwave must blast nearby shards/crates/walls (car_pos={car_pos:?}, shattered={})",
			sim.shattered_count
		);

		let mut fb = SoftFramebuffer::new(320, 180);
		let mut cam = ChaseCameraState::default();
		let frame = sim.build_render_frame();
		render_game_frame(
			&mut fb,
			&mut cam,
			CameraMode::Chase,
			&OrbitCamera::default(),
			&frame,
			dt,
		);
		let png = encode_rgba_png(fb.width, fb.height, &fb.pixels);
		assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
	}
}
