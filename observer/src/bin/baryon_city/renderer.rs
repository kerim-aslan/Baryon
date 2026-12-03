// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::city::{CarStyle, NpcRole, PropStyle, RoadQuad, RoadStripe};
use crate::game::{CameraMode, CityHudState, ShardMeshArc, VisualEffect, compute_on_foot_camera};
use crate::viewport::CityViewportShared;
use baryon::Shape;
use baryon::math::{Mat4, Pose, Quat, Vec3, Vec4};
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
	pub sliced_mesh: Option<ShardMeshArc>,
}

#[derive(Debug, Clone, Copy)]
pub struct RenderWheel {
	pub hardpoint: Vec3,
	pub wheel_center: Vec3,
	pub wheel_pose: Pose,
	pub radius: f32,
	pub width: f32,
	pub skid_intensity: f32,
}

#[derive(Debug, Clone)]
pub struct RenderCar {
	pub pose: Pose,
	pub style: CarStyle,
	pub wheels: Vec<RenderWheel>,
}

#[derive(Debug, Clone, Copy)]
pub struct RenderHumanoid {
	pub position: Vec3,
	pub yaw: f32,
	pub walk_phase: f32,
	pub is_player: bool,
	pub role: NpcRole,
	pub hp_ratio: f32,
}

#[derive(Debug, Clone)]
pub struct CityRenderFrame {
	pub bodies: Vec<RenderBody>,
	pub cars: Vec<RenderCar>,
	pub humanoids: Vec<RenderHumanoid>,
	pub focus_pos: Vec3,
	pub focus_fwd: Vec3,
	pub cam_yaw: f32,
	pub cam_pitch: f32,
	pub road_quads: Arc<Vec<RoadQuad>>,
	pub road_stripes: Arc<Vec<RoadStripe>>,
	pub visual_effects: Vec<VisualEffect>,
	pub waypoint: Option<Vec3>,
	pub patron_pos: Vec3,
	pub enemies: Vec<Vec3>,
	pub car_positions: Vec<(Vec3, CarStyle)>,
	pub world_bounds: (Vec3, Vec3),
	pub step_counter: u64,
	pub hud: CityHudState,
}

pub struct CityCameraState {
	eye: Vec3,
	target: Vec3,
	initialized: bool,
}

impl Default for CityCameraState {
	fn default() -> Self {
		Self {
			eye: Vec3::new(-7.0, 3.0, 12.0),
			target: Vec3::new(3.0, 1.5, 12.0),
			initialized: false,
		}
	}
}

impl CityCameraState {
	pub fn update_view_proj(
		&mut self,
		mode: CameraMode,
		frame: &CityRenderFrame,
		dt: f32,
		aspect: f32,
	) -> (Mat4, Vec3) {
		let (desired_eye, desired_target, fov_deg) = if frame.hud.in_vehicle {
			let flat_fwd = Vec3::new(frame.focus_fwd.x, 0.0, frame.focus_fwd.z).normalize_or_zero();
			let fwd = if flat_fwd.length_squared() > 1e-4 {
				flat_fwd
			} else {
				Vec3::X
			};
			match mode {
				CameraMode::ThirdPerson => (
					frame.focus_pos - fwd * 8.8 + Vec3::Y * 3.6,
					frame.focus_pos + fwd * 4.5 + Vec3::Y * 1.1,
					54.0_f32,
				),
				CameraMode::Close => (
					frame.focus_pos - fwd * 5.6 + Vec3::Y * 2.3,
					frame.focus_pos + fwd * 5.0 + Vec3::Y * 0.9,
					58.0_f32,
				),
				CameraMode::FirstPerson => (
					frame.focus_pos + fwd * 0.9 + Vec3::Y * 1.1,
					frame.focus_pos + fwd * 18.0 + Vec3::Y * 0.7,
					65.0_f32,
				),
			}
		} else {
			let (eye, tgt, _pivot, fov) = compute_on_foot_camera(mode, frame.focus_pos, frame.cam_yaw, frame.cam_pitch);
			(eye, tgt, fov)
		};

		if !self.initialized || !frame.hud.in_vehicle || mode == CameraMode::FirstPerson {
			self.eye = desired_eye;
			self.target = desired_target;
			self.initialized = true;
		} else {
			let a_eye = 1.0 - (-10.0 * dt.clamp(0.001, 0.05)).exp();
			let a_tgt = 1.0 - (-14.0 * dt.clamp(0.001, 0.05)).exp();
			self.eye = self.eye + (desired_eye - self.eye) * a_eye;
			self.target = self.target + (desired_target - self.target) * a_tgt;
		}

		let shake_mag = frame.hud.camera_shake * 0.32;
		let shake_off = if shake_mag > 1e-4 {
			let p = frame.step_counter as f32;
			Vec3::new((p * 2.1).sin(), (p * 2.9).cos() * 0.7, (p * 3.3).sin()) * shake_mag
		} else {
			Vec3::ZERO
		};

		let eye_s = self.eye + shake_off;
		let tgt_s = self.target + shake_off * 0.5;
		let view = Mat4::look_at_rh(eye_s, tgt_s, Vec3::Y);
		let proj = Mat4::perspective_rh(fov_deg.to_radians(), aspect.max(0.1), 0.2, 320.0);
		(proj * view, eye_s)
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
					(85.0_f32.mul_add(t, 38.0)) as u8,
					(52.0_f32.mul_add(t, 44.0)) as u8,
					(32.0_f32.mul_add(t, 92.0)) as u8,
				)
			} else {
				let t = (y - split) as f32 / ((h - split).max(1) as f32);
				(
					((-12.0_f32).mul_add(t, 48.0)) as u8,
					((-14.0_f32).mul_add(t, 54.0)) as u8,
					((-12.0_f32).mul_add(t, 52.0)) as u8,
				)
			};
			if slow_mo {
				r = (r as f32 * 0.75) as u8;
				g = (g as f32 * 0.90) as u8;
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
		[
			(c.x * inv_w).mul_add(0.5, 0.5) * self.width as f32,
			(c.y * inv_w).mul_add(-0.5, 0.5) * self.height as f32,
			c.z * inv_w,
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
		PropStyle::BuildingBlue => Rgba::rgb(68, 108, 165),
		PropStyle::BuildingBrick => Rgba::rgb(155, 86, 72),
		PropStyle::BuildingDark => Rgba::rgb(52, 58, 72),
		PropStyle::BuildingNeon => Rgba::rgb(88, 66, 138),
		PropStyle::GlassWall => Rgba::rgba(115, 225, 255, 145),
		PropStyle::FuelBarrel => Rgba::rgb(225, 52, 48),
		PropStyle::Crate => Rgba::rgb(188, 132, 72),
		PropStyle::Ramp => Rgba::rgb(245, 166, 52),
		PropStyle::GlassShard => Rgba::rgba(135, 235, 255, 175),
		PropStyle::Rocket => Rgba::rgb(255, 145, 45),
		PropStyle::Buoy => Rgba::rgb(255, 105, 55),
		PropStyle::PlayerBody | PropStyle::NpcBody => Rgba::rgb(80, 210, 240),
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
	const SEGS: usize = 16;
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

fn draw_car(fb: &mut SoftFramebuffer, vp: Mat4, eye: Vec3, car: &RenderCar, frame: &CityRenderFrame) {
	let pose = &car.pose;
	let body_col = match car.style {
		CarStyle::SportsCoupe => Rgba::rgb(225, 48, 62),
		CarStyle::PoliceSuv => Rgba::rgb(30, 34, 42),
		CarStyle::GoldMuscle => Rgba::rgb(235, 182, 48),
	};
	let cabin_col = match car.style {
		CarStyle::PoliceSuv => Rgba::rgb(235, 240, 248),
		_ => Rgba::rgb(52, 92, 138),
	};

	draw_box_solid(fb, vp, eye, pose, Vec3::new(2.05, 0.30, 0.92), body_col, true);
	let cabin_pose = pose.compose(&Pose::from_position(Vec3::new(-0.18, 0.46, 0.0)));
	draw_box_solid(fb, vp, eye, &cabin_pose, Vec3::new(0.95, 0.24, 0.72), cabin_col, true);

	if car.style == CarStyle::SportsCoupe {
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
	} else if car.style == CarStyle::PoliceSuv {
		let flash_left = (frame.step_counter / 10).is_multiple_of(2);
		let l_col = if flash_left {
			Rgba::rgb(255, 50, 55)
		} else {
			Rgba::rgb(55, 135, 255)
		};
		let r_col = if flash_left {
			Rgba::rgb(55, 135, 255)
		} else {
			Rgba::rgb(255, 50, 55)
		};
		if let Some(p) = fb.project(vp, pose.transform_point(Vec3::new(-0.15, 0.78, -0.35))) {
			fb.fill_circle_2d(p[0], p[1], 3, l_col);
		}
		if let Some(p) = fb.project(vp, pose.transform_point(Vec3::new(-0.15, 0.78, 0.35))) {
			fb.fill_circle_2d(p[0], p[1], 3, r_col);
		}
	}

	for w in &car.wheels {
		fb.draw_line_3d(vp, w.hardpoint, w.wheel_center, Rgba::rgb(130, 210, 230), false);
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
		draw_wire_circle_3d(fb, vp, rim_l, (u, v), w.radius, tire_col);
		draw_wire_circle_3d(fb, vp, rim_r, (u, v), w.radius, tire_col);
	}
}

fn draw_humanoid(fb: &mut SoftFramebuffer, vp: Mat4, eye: Vec3, h: &RenderHumanoid) {
	let rot = Quat::from_rotation_y(-h.yaw);
	let pose = Pose::new(h.position, rot);

	let (torso_col, leg_col) = if h.is_player {
		(Rgba::rgb(45, 200, 240), Rgba::rgb(40, 52, 74))
	} else {
		match h.role {
			NpcRole::Patron => (Rgba::rgb(245, 195, 55), Rgba::rgb(35, 38, 48)),
			NpcRole::EnemyGuard => (Rgba::rgb(215, 52, 58), Rgba::rgb(42, 32, 34)),
			NpcRole::Pedestrian => (Rgba::rgb(95, 175, 145), Rgba::rgb(65, 72, 85)),
		}
	};

	// Torso
	let torso_pose = pose.compose(&Pose::from_position(Vec3::new(0.0, 1.08, 0.0)));
	draw_box_solid(fb, vp, eye, &torso_pose, Vec3::new(0.18, 0.34, 0.24), torso_col, true);

	// Head
	let head_pose = pose.compose(&Pose::from_position(Vec3::new(0.0, 1.62, 0.0)));
	draw_box_solid(
		fb,
		vp,
		eye,
		&head_pose,
		Vec3::new(0.15, 0.16, 0.15),
		Rgba::rgb(235, 195, 165),
		true,
	);

	// Animated legs
	let swing = h.walk_phase.sin() * 0.25;
	for side in [-1.0_f32, 1.0_f32] {
		let leg_pose = pose.compose(&Pose::from_position(Vec3::new(swing * side, 0.38, side * 0.12)));
		draw_box_solid(fb, vp, eye, &leg_pose, Vec3::new(0.10, 0.36, 0.09), leg_col, false);
	}

	// Held weapon for player & enemy guards
	if h.is_player || h.role == NpcRole::EnemyGuard {
		let gun_a = pose.transform_point(Vec3::new(0.18, 1.18, 0.18));
		let gun_b = pose.transform_point(Vec3::new(0.75, 1.18, 0.18));
		fb.draw_line_3d(vp, gun_a, gun_b, Rgba::rgb(225, 230, 240), false);
	}

	// Floating gold marker above Patron NPC
	if !h.is_player && h.role == NpcRole::Patron {
		let top = h.position + Vec3::Y * 2.55;
		fb.draw_line_3d(vp, h.position + Vec3::Y * 1.95, top, Rgba::rgb(255, 220, 65), true);
		if let Some(p) = fb.project(vp, top) {
			fb.fill_circle_2d(p[0], p[1], 5, Rgba::rgb(255, 215, 55));
		}
	} else if !h.is_player
		&& h.role == NpcRole::EnemyGuard
		&& h.hp_ratio < 1.0
		&& let Some(p) = fb.project(vp, h.position + Vec3::Y * 2.1)
	{
		fb.fill_circle_2d(p[0], p[1], 3, Rgba::rgb(255, 65, 65));
	}
}

fn draw_radar_minimap(fb: &mut SoftFramebuffer, frame: &CityRenderFrame) {
	if fb.width < 220 || fb.height < 160 {
		return;
	}
	let size = 122_i32;
	let margin = 12_i32;
	let x0 = (fb.width as i32) - size - margin;
	let y0 = margin;
	fb.fill_rect_2d(x0, y0, size, size, Rgba::rgba(14, 18, 28, 195));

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

	// Street grid lines
	for coord in [-45.0_f32, 0.0, 45.0] {
		fb.draw_line_2d(
			map_pt(Vec3::new(-90.0, 0.0, coord)),
			map_pt(Vec3::new(90.0, 0.0, coord)),
			Rgba::rgb(68, 76, 94),
			true,
		);
		fb.draw_line_2d(
			map_pt(Vec3::new(coord, 0.0, -90.0)),
			map_pt(Vec3::new(coord, 0.0, 62.0)),
			Rgba::rgb(68, 76, 94),
			true,
		);
	}

	// Cars
	for &(pos, style) in &frame.car_positions {
		let p = map_pt(pos);
		let col = match style {
			CarStyle::PoliceSuv => Rgba::rgb(90, 165, 255),
			CarStyle::GoldMuscle => Rgba::rgb(245, 200, 65),
			CarStyle::SportsCoupe => Rgba::rgb(220, 110, 110),
		};
		fb.fill_circle_2d(p[0], p[1], 2, col);
	}

	// Enemies
	for &ep in &frame.enemies {
		let p = map_pt(ep);
		fb.fill_circle_2d(p[0], p[1], 2, Rgba::rgb(255, 60, 65));
	}

	// Patron
	let pp = map_pt(frame.patron_pos);
	fb.fill_circle_2d(pp[0], pp[1], 3, Rgba::rgb(110, 235, 255));

	// Active Mission Waypoint
	if let Some(wp) = frame.waypoint {
		let p = map_pt(wp);
		fb.fill_circle_2d(p[0], p[1], 4, Rgba::rgb(255, 220, 55));
	}

	// Player arrow
	let cp = map_pt(frame.focus_pos);
	let tip = map_pt(frame.focus_pos + frame.focus_fwd * 10.0);
	fb.draw_line_2d(cp, tip, Rgba::rgb(120, 255, 160), true);
	fb.fill_circle_2d(cp[0], cp[1], 3, Rgba::rgb(100, 250, 145));
}

pub fn render_city_frame(
	fb: &mut SoftFramebuffer,
	camera: &mut CityCameraState,
	mode: CameraMode,
	frame: &CityRenderFrame,
	dt: f32,
) {
	let aspect = fb.width as f32 / (fb.height.max(1) as f32);
	let (vp, eye) = camera.update_view_proj(mode, frame, dt, aspect);
	fb.clear_sky_and_ground(frame.hud.slow_mo);

	for q in frame.road_quads.iter() {
		let col = Rgba::rgb(q.color[0], q.color[1], q.color[2]);
		fb.fill_triangle_3d(vp, q.corners[0], q.corners[1], q.corners[2], col);
		fb.fill_triangle_3d(vp, q.corners[0], q.corners[2], q.corners[3], col);
	}
	for s in frame.road_stripes.iter() {
		fb.draw_line_3d(vp, s.a, s.b, Rgba::rgb(s.color[0], s.color[1], s.color[2]), false);
	}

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
					draw_box_solid(fb, vp, eye, &rec.pose, *half_extents, col, true);
				}
				Shape::Cylinder { radius, half_height } => {
					let he = Vec3::new(*radius, *half_height, *radius);
					draw_box_solid(fb, vp, eye, &rec.pose, he, col, true);
				}
				Shape::Sphere { radius } => {
					let ux = rec.pose.orientation * Vec3::X;
					let uy = rec.pose.orientation * Vec3::Y;
					let uz = rec.pose.orientation * Vec3::Z;
					draw_wire_circle_3d(fb, vp, rec.pose.position, (ux, uy), *radius, col);
					draw_wire_circle_3d(fb, vp, rec.pose.position, (ux, uz), *radius, col);
					if let Some(p) = fb.project(vp, rec.pose.position) {
						fb.fill_circle_2d(p[0], p[1], 4, col);
					}
				}
				_ => {}
			}
		}
		if pass == 0 {
			for car in &frame.cars {
				draw_car(fb, vp, eye, car, frame);
			}
			for h in &frame.humanoids {
				draw_humanoid(fb, vp, eye, h);
			}
		}
	}

	// Mission objective beacon pillar
	if let Some(wp) = frame.waypoint {
		let col = Rgba::rgb(255, 215, 55);
		draw_wire_circle_3d(fb, vp, wp + Vec3::Y * 0.25, (Vec3::X, Vec3::Z), 2.8, col);
		fb.draw_line_3d(vp, wp, wp + Vec3::Y * 18.0, col, true);
	}

	// Tracers & shockwave rings
	for fx in &frame.visual_effects {
		match *fx {
			VisualEffect::Tracer { a, b, color, .. } => {
				fb.draw_line_3d(vp, a, b, Rgba::rgb(color[0], color[1], color[2]), true);
			}
			VisualEffect::ShockwaveRing {
				center, radius, color, ..
			} => {
				let col = Rgba::rgb(color[0], color[1], color[2]);
				draw_wire_circle_3d(fb, vp, center, (Vec3::X, Vec3::Z), radius, col);
			}
		}
	}

	// Centered crosshair when on foot
	if !frame.hud.in_vehicle {
		let cx = (fb.width as f32) * 0.5;
		let cy = (fb.height as f32) * 0.5;
		let ch_col = Rgba::rgb(245, 250, 255);
		fb.draw_line_2d([cx - 7.0, cy, -1.0], [cx - 2.0, cy, -1.0], ch_col, true);
		fb.draw_line_2d([cx + 2.0, cy, -1.0], [cx + 7.0, cy, -1.0], ch_col, true);
		fb.draw_line_2d([cx, cy - 7.0, -1.0], [cx, cy - 2.0, -1.0], ch_col, true);
		fb.draw_line_2d([cx, cy + 2.0, -1.0], [cx, cy + 7.0, -1.0], ch_col, true);
	}

	draw_radar_minimap(fb, frame);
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
	latest_frame: Arc<Mutex<Arc<CityRenderFrame>>>,
	viewport_shared: Arc<Mutex<CityViewportShared>>,
	ready_fb: Arc<Mutex<ReadyFramebuffer>>,
	ready_fb_gen: Arc<AtomicU64>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-city-render".to_owned())
		.spawn(move || {
			let mut back_fb = SoftFramebuffer::new(960, 600);
			let mut cam = CityCameraState::default();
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
				render_city_frame(&mut back_fb, &mut cam, vp.camera_mode, &frame, dt);

				produced_gen = produced_gen.wrapping_add(1);
				if let Ok(mut ready) = ready_fb.lock() {
					std::mem::swap(&mut ready.fb, &mut back_fb);
					ready.generation = produced_gen;
					ready_fb_gen.store(produced_gen, Ordering::Release);
				}

				wake_ui();
			}
		})
		.expect("Failed to spawn baryon-city-render thread")
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::game::{CitySimulation, InputKeys, MissionStage, PlayerMode, WeaponKind};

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
	fn city_walk_shoot_enter_drive_exit_and_mission_flow() {
		let mut sim = CitySimulation::new();
		let dt = 1.0 / 60.0;
		let start_pos = sim.player_pos;

		// 1) Walk east toward Patron NPC at (8.5, 0, 12.0) and jump
		for i in 0..45 {
			let _ = sim.step_fixed(
				InputKeys {
					forward: true,
					jump_or_drift: i == 5,
					..Default::default()
				},
				dt,
			);
		}
		assert!(sim.player_pos.x > start_pos.x + 2.5, "on-foot walk should advance +X");

		// 2) Talk to Patron -> start Mission 1
		let _ = sim.interact();
		assert!(
			matches!(sim.mission, MissionStage::CourierPickup { .. }),
			"talking to Patron must start Mission 1 CourierPickup"
		);

		// 3) Aim toward Glass Storefront at (12, 1.6, 16) and shoot Pistol + RPG
		let glass_dir = (Vec3::new(12.0, 1.6, 16.0) - (sim.player_pos + Vec3::Y * 0.65)).normalize();
		sim.cam_yaw = glass_dir.z.atan2(glass_dir.x);
		sim.cam_pitch = (-glass_dir.y).asin();
		let _ = sim.fire_weapon();
		for _ in 0..20 {
			let _ = sim.step_fixed(InputKeys::default(), dt);
		}
		assert!(!sim.shard_meshes.is_empty(), "pistol hit on glass must Voronoi-shatter");

		sim.weapon = WeaponKind::Rpg;
		sim.fire_cooldown = 0.0;
		let _ = sim.fire_weapon();
		for _ in 0..35 {
			let _ = sim.step_fixed(InputKeys::default(), dt);
		}

		// Render On-Foot frame headlessly
		let mut fb = SoftFramebuffer::new(320, 180);
		let mut cam = CityCameraState::default();
		let frame_foot = sim.build_render_frame();
		render_city_frame(&mut fb, &mut cam, CameraMode::ThirdPerson, &frame_foot, dt);
		assert!(encode_rgba_png(fb.width, fb.height, &fb.pixels).starts_with(b"\x89PNG\r\n\x1a\n"));

		// 4) Walk to Sports Coupe (-4.5, 1.0, 5.5), enter car, drive, exit car
		let car_pos = sim
			.world
			.body(sim.city.vehicles[0].vehicle.chassis())
			.unwrap()
			.pose
			.position;
		sim.player_pos = car_pos + Vec3::new(-2.0, 0.0, 1.5);
		let _ = sim.toggle_vehicle();
		assert_eq!(sim.mode, PlayerMode::Driving(0));

		let car_start = sim
			.world
			.body(sim.city.vehicles[0].vehicle.chassis())
			.unwrap()
			.pose
			.position;
		for _ in 0..90 {
			let _ = sim.step_fixed(
				InputKeys {
					forward: true,
					sprint_or_nitro: true,
					..Default::default()
				},
				dt,
			);
		}
		let car_after = sim
			.world
			.body(sim.city.vehicles[0].vehicle.chassis())
			.unwrap()
			.pose
			.position;
		assert!(car_after.distance(car_start) > 5.0, "driving stolen car must move far");

		let frame_drive = sim.build_render_frame();
		render_city_frame(&mut fb, &mut cam, CameraMode::ThirdPerson, &frame_drive, dt);
		assert!(encode_rgba_png(fb.width, fb.height, &fb.pixels).starts_with(b"\x89PNG\r\n\x1a\n"));

		let _ = sim.toggle_vehicle();
		assert_eq!(sim.mode, PlayerMode::OnFoot);
	}
}
