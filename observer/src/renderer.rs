// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::soft_body::RenderSoftBody;
use baryon::math::{Aabb, Pose, Vec3};
#[cfg(test)]
use baryon::math::{Mat4, Vec4};
use baryon::{BodyHandle, BodyType, PhysicsWorld, RaycastVehicle, Shape, StepProfile, WheelCastMode};
use std::collections::BTreeMap;
#[cfg(test)]
use std::f32::consts::TAU;
use std::sync::Arc;

pub type SlicedMeshMap = BTreeMap<BodyHandle, Arc<(Vec<Vec3>, Vec<u32>)>>;

#[derive(Debug, Clone)]
pub struct RenderBody {
	pub pose: Pose,
	pub shape: Shape,
	pub body_type: BodyType,
	pub is_sleeping: bool,
	pub is_trigger: bool,
	pub linear_velocity: Vec3,
	pub world_aabb: Aabb,
	pub sliced_mesh: Option<Arc<(Vec<Vec3>, Vec<u32>)>>,
}

#[derive(Debug, Clone, Copy)]
pub struct RenderJoint {
	pub pos_a: Vec3,
	pub anchor_a: Vec3,
	pub pos_b: Vec3,
	pub anchor_b: Vec3,
}

#[derive(Debug, Clone, Copy)]
pub struct RenderContact {
	pub position: Vec3,
	pub normal: Vec3,
}

#[derive(Debug, Clone, Copy)]
pub struct RenderWheel {
	pub hardpoint: Vec3,
	pub wheel_center: Vec3,
	pub contact_point: Vec3,
	pub contact_normal: Vec3,
	pub wheel_pose: Pose,
	pub wheel_forward: Vec3,
	pub wheel_right: Vec3,
	pub radius: f32,
	pub width: f32,
	pub is_grounded: bool,
	pub compression_ratio: f32,
	pub skid_intensity: f32,
	pub longitudinal_force: f32,
	pub lateral_force: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct VehicleTelemetry {
	pub speed_kmh: f32,
	pub forward_speed: f32,
	pub grounded_wheels: usize,
	pub total_wheels: usize,
	pub steer_deg: f32,
	pub cast_mode_label: &'static str,
	pub autopilot: bool,
	pub compressions: [f32; 4],
	pub max_skid: f32,
}

#[derive(Debug, Clone)]
pub struct RenderFrameData {
	pub bodies: Vec<RenderBody>,
	pub joints: Vec<RenderJoint>,
	pub contacts: Vec<RenderContact>,
	pub vehicle_wheels: Vec<RenderWheel>,
	pub soft_bodies: Vec<RenderSoftBody>,
	pub vehicle_telemetry: Option<VehicleTelemetry>,
	pub follow_target: Option<Vec3>,
	pub profile: StepProfile,
	pub body_count: usize,
	pub joint_count: usize,
	pub step_counter: u64,
	pub paused: bool,
	pub event_lines: Vec<String>,
}

impl RenderFrameData {
	#[cfg(test)]
	#[must_use]
	pub fn from_world(
		world: &PhysicsWorld,
		sliced_meshes: &SlicedMeshMap,
		step_counter: u64,
		paused: bool,
		event_lines: Vec<String>,
	) -> Self {
		Self::from_world_with_vehicle(world, sliced_meshes, step_counter, paused, event_lines, None, false)
	}

	#[must_use]
	pub fn from_world_with_vehicle(
		world: &PhysicsWorld,
		sliced_meshes: &SlicedMeshMap,
		step_counter: u64,
		paused: bool,
		event_lines: Vec<String>,
		vehicle: Option<&RaycastVehicle>,
		autopilot: bool,
	) -> Self {
		let mut bodies = Vec::with_capacity(world.body_count());
		for view in world.iter_bodies() {
			bodies.push(RenderBody {
				pose: *view.pose,
				shape: view.collider.shape.clone(),
				body_type: view.body_type(),
				is_sleeping: view.is_sleeping(),
				is_trigger: view.collider.is_trigger,
				linear_velocity: view.motion.linear_velocity,
				world_aabb: view.world_aabb(),
				sliced_mesh: sliced_meshes.get(&view.handle).cloned(),
			});
		}

		let mut joints = Vec::with_capacity(world.joint_count());
		for (_, joint) in world.iter_joints() {
			if joint.common.is_broken {
				continue;
			}
			if let (Ok(ba), Ok(bb)) = (world.body(joint.common.body_a), world.body(joint.common.body_b)) {
				let pa = *ba.pose;
				let pb = *bb.pose;
				joints.push(RenderJoint {
					pos_a: pa.position,
					anchor_a: pa.transform_point(joint.common.local_anchor_a),
					pos_b: pb.position,
					anchor_b: pb.transform_point(joint.common.local_anchor_b),
				});
			}
		}

		let mut contacts = Vec::new();
		for m in world.manifolds() {
			for cp in &m.contacts[..m.contact_count] {
				contacts.push(RenderContact {
					position: cp.world_position,
					normal: m.normal,
				});
			}
		}

		let mut vehicle_wheels = Vec::new();
		let mut vehicle_telemetry = None;
		let mut follow_target = None;
		if let Some(veh) = vehicle {
			if let Ok(ch) = world.body(veh.chassis()) {
				follow_target = Some(ch.pose.position);
			}
			let mut compressions = [0.0_f32; 4];
			let mut max_skid = 0.0_f32;
			for (idx, (wd, ws)) in veh.wheels().iter().zip(veh.wheel_states().iter()).enumerate() {
				if idx < 4 {
					compressions[idx] = ws.compression_ratio;
				}
				max_skid = max_skid.max(ws.skid_intensity);
				vehicle_wheels.push(RenderWheel {
					hardpoint: ws.hardpoint_world,
					wheel_center: ws.wheel_center_world,
					contact_point: ws.contact_point,
					contact_normal: ws.contact_normal,
					wheel_pose: ws.wheel_pose,
					wheel_forward: ws.wheel_forward_world,
					wheel_right: ws.wheel_right_world,
					radius: wd.radius,
					width: wd.width,
					is_grounded: ws.is_grounded,
					compression_ratio: ws.compression_ratio,
					skid_intensity: ws.skid_intensity,
					longitudinal_force: ws.longitudinal_force,
					lateral_force: ws.lateral_force,
				});
			}
			let cast_mode_label = match veh.wheels().first().map(|w| w.cast_mode) {
				Some(WheelCastMode::SphereSweep) => "SphereSweep",
				_ => "Raycast",
			};
			let steer_deg = veh
				.wheel_states()
				.iter()
				.zip(veh.wheels().iter())
				.find(|(_, wd)| wd.is_steerable)
				.map_or(0.0, |(ws, _)| ws.steer_angle.to_degrees());
			vehicle_telemetry = Some(VehicleTelemetry {
				speed_kmh: veh.speed_kmh(),
				forward_speed: veh.forward_speed(),
				grounded_wheels: veh.grounded_wheels(),
				total_wheels: veh.wheels().len(),
				steer_deg,
				cast_mode_label,
				autopilot,
				compressions,
				max_skid,
			});
		}

		Self {
			bodies,
			joints,
			contacts,
			vehicle_wheels,
			soft_bodies: Vec::new(),
			vehicle_telemetry,
			follow_target,
			profile: *world.last_step_profile(),
			body_count: world.body_count(),
			joint_count: world.joint_count(),
			step_counter,
			paused,
			event_lines,
		}
	}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
	Default,
	SleepActivity,
	SpeedHeatmap,
}

#[derive(Debug, Clone, Copy)]
pub struct DebugRenderOptions {
	pub show_grid: bool,
	pub show_axes: bool,
	pub show_shapes: bool,
	pub show_aabbs: bool,
	pub show_contacts: bool,
	pub show_velocities: bool,
	pub show_joints: bool,
	pub show_vehicle_debug: bool,
	pub color_mode: ColorMode,
}

impl Default for DebugRenderOptions {
	fn default() -> Self {
		Self {
			show_grid: true,
			show_axes: true,
			show_shapes: true,
			show_aabbs: false,
			show_contacts: true,
			show_velocities: true,
			show_joints: true,
			show_vehicle_debug: true,
			color_mode: ColorMode::Default,
		}
	}
}

#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
	pub target: Vec3,
	pub distance: f32,
	pub yaw: f32,
	pub pitch: f32,
	pub fov_y: f32,
}

impl Default for OrbitCamera {
	fn default() -> Self {
		Self {
			target: Vec3::new(0.0, 2.5, 0.0),
			distance: 16.0,
			yaw: 0.65,
			pitch: 0.35,
			fov_y: 45.0_f32.to_radians(),
		}
	}
}

impl OrbitCamera {
	#[must_use]
	pub fn eye(&self) -> Vec3 {
		let cp = self.pitch.cos();
		let offset = Vec3::new(
			self.distance * cp * self.yaw.sin(),
			self.distance * self.pitch.sin(),
			self.distance * cp * self.yaw.cos(),
		);
		self.target + offset
	}

	#[cfg(test)]
	#[must_use]
	pub fn view_proj(&self, aspect: f32) -> Mat4 {
		let view = Mat4::look_at_rh(self.eye(), self.target, Vec3::Y);
		let proj = Mat4::perspective_rh(self.fov_y, aspect.max(0.1), 0.1, 300.0);
		proj * view
	}

	pub fn orbit(&mut self, dx: f32, dy: f32) {
		self.yaw = dx.mul_add(-0.008, self.yaw);
		self.pitch = (dy.mul_add(0.008, self.pitch)).clamp(-1.45, 1.45);
	}

	pub fn pan(&mut self, dx: f32, dy: f32) {
		let forward = (self.target - self.eye()).normalize_or_zero();
		let right = forward.cross(Vec3::Y).normalize_or_zero();
		let up = right.cross(forward).normalize_or_zero();
		let scale = self.distance * 0.0018;
		self.target -= right * (dx * scale);
		self.target += up * (dy * scale);
	}

	pub fn zoom(&mut self, delta: f32) {
		self.distance = (self.distance * delta.mul_add(-0.002, 1.0)).clamp(1.5, 140.0);
	}

	pub fn reset(&mut self) {
		*self = Self::default();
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

/// CPU Z-buffered software 3D framebuffer rendered to an RGBA8 byte slice for GPU upload.
#[cfg(test)]
pub struct SoftFramebuffer {
	pub width: u32,
	pub height: u32,
	pub pixels: Vec<u8>,
	depth: Vec<f32>,
}

#[cfg(test)]
impl SoftFramebuffer {
	#[must_use]
	pub fn new(width: u32, height: u32) -> Self {
		let w = width.max(1);
		let h = height.max(1);
		let n = (w as usize) * (h as usize);
		Self {
			width: w,
			height: h,
			pixels: vec![0u8; n * 4],
			depth: vec![f32::INFINITY; n],
		}
	}

	#[allow(dead_code)]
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

	pub fn clear(&mut self, top: [u8; 3], bottom: [u8; 3]) {
		self.depth.fill(f32::INFINITY);
		let w = self.width as usize;
		let h = self.height as usize;
		let inv_h = 1.0 / (h.max(1) as f32);
		for y in 0..h {
			let t = y as f32 * inv_h;
			let r = ((bottom[0] as f32 - top[0] as f32).mul_add(t, top[0] as f32)) as u8;
			let g = ((bottom[1] as f32 - top[1] as f32).mul_add(t, top[1] as f32)) as u8;
			let b = ((bottom[2] as f32 - top[2] as f32).mul_add(t, top[2] as f32)) as u8;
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

	fn draw_line_2d(&mut self, a: [f32; 3], b: [f32; 3], col: Rgba, ignore_depth: bool) {
		let dx = b[0] - a[0];
		let dy = b[1] - a[1];
		let steps = dx.abs().max(dy.abs()).ceil() as i32;
		if steps <= 0 {
			let z = if ignore_depth { -1.0 } else { a[2] - 0.0005 };
			self.plot(a[0] as i32, a[1] as i32, z, col, false);
			return;
		}
		let steps = steps.min(4096);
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

	fn fill_triangle(&mut self, p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], col: Rgba) {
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

	#[inline]
	fn project(&self, vp: Mat4, p: Vec3) -> Option<[f32; 3]> {
		let clip: Vec4 = vp * p.extend(1.0);
		if clip.w <= 0.1 {
			return None;
		}
		let inv_w = 1.0 / clip.w;
		let ndc_x = clip.x * inv_w;
		let ndc_y = clip.y * inv_w;
		let ndc_z = clip.z * inv_w;
		if !(0.0..=1.0).contains(&ndc_z) {
			return None;
		}
		let sx = ndc_x.mul_add(0.5, 0.5) * self.width as f32;
		let sy = ndc_y.mul_add(-0.5, 0.5) * self.height as f32;
		Some([sx, sy, ndc_z])
	}

	fn draw_line_3d(&mut self, vp: Mat4, a: Vec3, b: Vec3, col: Rgba, ignore_depth: bool) {
		if let (Some(pa), Some(pb)) = (self.project(vp, a), self.project(vp, b)) {
			self.draw_line_2d(pa, pb, col, ignore_depth);
		}
	}
}

#[must_use]
pub fn body_color_rgba(rec: &RenderBody, mode: ColorMode) -> [u8; 4] {
	let c = body_color(rec, mode);
	[c.0, c.1, c.2, c.3]
}

fn body_color(rec: &RenderBody, mode: ColorMode) -> Rgba {
	if rec.is_trigger {
		return Rgba::rgba(80, 225, 145, 75);
	}
	match mode {
		ColorMode::Default => match rec.body_type {
			BodyType::Static => Rgba::rgb(78, 86, 100),
			BodyType::Kinematic => Rgba::rgb(175, 125, 230),
			BodyType::Dynamic => {
				if rec.is_sleeping {
					Rgba::rgb(78, 134, 184)
				} else {
					Rgba::rgb(240, 158, 72)
				}
			}
		},
		ColorMode::SleepActivity => match rec.body_type {
			BodyType::Static => Rgba::rgb(75, 80, 92),
			BodyType::Kinematic => Rgba::rgb(150, 105, 215),
			BodyType::Dynamic => {
				if rec.is_sleeping {
					Rgba::rgb(68, 124, 216)
				} else {
					Rgba::rgb(78, 216, 118)
				}
			}
		},
		ColorMode::SpeedHeatmap => {
			if rec.body_type != BodyType::Dynamic {
				return Rgba::rgb(75, 80, 92);
			}
			let speed = rec.linear_velocity.length();
			let t = (speed / 20.0).clamp(0.0, 1.0);
			Rgba::rgb(
				(195.0_f32.mul_add(t, 60.0)) as u8,
				((-135.0_f32).mul_add(t, 185.0)) as u8,
				((-195.0_f32).mul_add(t, 225.0)) as u8,
			)
		}
	}
}

#[cfg(test)]
fn draw_box_solid(fb: &mut SoftFramebuffer, vp: Mat4, eye: Vec3, pose: &Pose, he: Vec3, base_color: Rgba) {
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
		let face_center = (corners[idxs[0]] + corners[idxs[1]] + corners[idxs[2]] + corners[idxs[3]]) * 0.25;
		if world_n.dot(eye - face_center) <= 0.0 {
			continue;
		}
		let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
			fb.project(vp, corners[idxs[0]]),
			fb.project(vp, corners[idxs[1]]),
			fb.project(vp, corners[idxs[2]]),
			fb.project(vp, corners[idxs[3]]),
		) else {
			continue;
		};
		let shade = 0.48_f32.mul_add(world_n.dot(light_dir).max(0.0), 0.52);
		let fill = Rgba::rgba(
			(base_color.0 as f32 * shade) as u8,
			(base_color.1 as f32 * shade) as u8,
			(base_color.2 as f32 * shade) as u8,
			base_color.3,
		);
		fb.fill_triangle(p0, p1, p2, fill);
		fb.fill_triangle(p0, p2, p3, fill);
		fb.draw_line_2d(p0, p1, edge_col, false);
		fb.draw_line_2d(p1, p2, edge_col, false);
		fb.draw_line_2d(p2, p3, edge_col, false);
		fb.draw_line_2d(p3, p0, edge_col, false);
	}
}

#[cfg(test)]
fn draw_wire_circle(fb: &mut SoftFramebuffer, vp: Mat4, center: Vec3, axes: (Vec3, Vec3), radius: f32, col: Rgba) {
	const SEGS: usize = 20;
	let (axis_u, axis_v) = axes;
	let mut prev: Option<[f32; 3]> = None;
	for i in 0..=SEGS {
		let ang = (i as f32 / SEGS as f32) * TAU;
		let wp = center + axis_u * (ang.cos() * radius) + axis_v * (ang.sin() * radius);
		let cur = fb.project(vp, wp);
		if let (Some(a), Some(b)) = (prev, cur) {
			fb.draw_line_2d(a, b, col, false);
		}
		prev = cur;
	}
}

#[cfg(test)]
fn draw_mesh_solid(
	fb: &mut SoftFramebuffer,
	vp: Mat4,
	eye: Vec3,
	pose: &Pose,
	verts: &[Vec3],
	indices: &[u32],
	base_color: Rgba,
) {
	let light_dir = Vec3::new(0.45, 0.82, 0.35).normalize();
	let edge_col = Rgba::rgba(18, 22, 28, 175);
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
		let (Some(p0), Some(p1), Some(p2)) = (fb.project(vp, wa), fb.project(vp, wb), fb.project(vp, wc)) else {
			continue;
		};
		let shade = 0.48_f32.mul_add(n.dot(light_dir).max(0.0), 0.52);
		let fill = Rgba::rgba(
			(base_color.0 as f32 * shade) as u8,
			(base_color.1 as f32 * shade) as u8,
			(base_color.2 as f32 * shade) as u8,
			base_color.3,
		);
		fb.fill_triangle(p0, p1, p2, fill);
		fb.draw_line_2d(p0, p1, edge_col, false);
		fb.draw_line_2d(p1, p2, edge_col, false);
		fb.draw_line_2d(p2, p0, edge_col, false);
	}
}

#[cfg(test)]
fn draw_shape(fb: &mut SoftFramebuffer, vp: Mat4, eye: Vec3, shape: &Shape, pose: &Pose, color: Rgba) {
	match shape {
		Shape::Box { half_extents } => {
			draw_box_solid(fb, vp, eye, pose, *half_extents, color);
		}
		Shape::Sphere { radius } => {
			let ux = pose.orientation * Vec3::X;
			let uy = pose.orientation * Vec3::Y;
			let uz = pose.orientation * Vec3::Z;
			draw_wire_circle(fb, vp, pose.position, (ux, uy), *radius, color);
			draw_wire_circle(fb, vp, pose.position, (ux, uz), *radius, color);
			draw_wire_circle(fb, vp, pose.position, (uy, uz), *radius, color);
		}
		Shape::Capsule { radius, height } => {
			let ux = pose.orientation * Vec3::X;
			let uy = pose.orientation * Vec3::Y;
			let uz = pose.orientation * Vec3::Z;
			let half_h = *height * 0.5;
			let top = pose.position + uy * half_h;
			let bot = pose.position - uy * half_h;
			draw_wire_circle(fb, vp, top, (ux, uz), *radius, color);
			draw_wire_circle(fb, vp, bot, (ux, uz), *radius, color);
			draw_wire_circle(fb, vp, top, (ux, uy), *radius, color);
			draw_wire_circle(fb, vp, bot, (ux, uy), *radius, color);
			for dir in [ux, -ux, uz, -uz] {
				fb.draw_line_3d(vp, top + dir * *radius, bot + dir * *radius, color, false);
			}
		}
		Shape::Cylinder { radius, half_height } => {
			let ux = pose.orientation * Vec3::X;
			let uy = pose.orientation * Vec3::Y;
			let uz = pose.orientation * Vec3::Z;
			let top = pose.position + uy * *half_height;
			let bot = pose.position - uy * *half_height;
			draw_wire_circle(fb, vp, top, (ux, uz), *radius, color);
			draw_wire_circle(fb, vp, bot, (ux, uz), *radius, color);
			for dir in [ux, -ux, uz, -uz] {
				fb.draw_line_3d(vp, top + dir * *radius, bot + dir * *radius, color, false);
			}
		}
		Shape::Cone { radius, height } => {
			let ux = pose.orientation * Vec3::X;
			let uy = pose.orientation * Vec3::Y;
			let uz = pose.orientation * Vec3::Z;
			let base = pose.position + uy * Shape::cone_base_y(*height);
			let apex = pose.position + uy * Shape::cone_apex_y(*height);
			draw_wire_circle(fb, vp, base, (ux, uz), *radius, color);
			for dir in [ux, -ux, uz, -uz] {
				fb.draw_line_3d(vp, base + dir * *radius, apex, color, false);
			}
		}
		Shape::Triangle(tri) => {
			let a = pose.transform_point(tri.v0);
			let b = pose.transform_point(tri.v1);
			let c = pose.transform_point(tri.v2);
			fb.draw_line_3d(vp, a, b, color, false);
			fb.draw_line_3d(vp, b, c, color, false);
			fb.draw_line_3d(vp, c, a, color, false);
		}
		Shape::StaticMesh(mesh) => {
			let bounds = mesh.bounds();
			mesh.query_triangles(&bounds, |tri| {
				let a = pose.transform_point(tri.v0);
				let b = pose.transform_point(tri.v1);
				let c = pose.transform_point(tri.v2);
				fb.draw_line_3d(vp, a, b, color, false);
				fb.draw_line_3d(vp, b, c, color, false);
				fb.draw_line_3d(vp, c, a, color, false);
			});
		}
		Shape::Heightfield(hf) => {
			let bounds = hf.bounds();
			hf.query_triangles(&bounds, |tri| {
				let a = pose.transform_point(tri.v0);
				let b = pose.transform_point(tri.v1);
				let c = pose.transform_point(tri.v2);
				fb.draw_line_3d(vp, a, b, color, false);
				fb.draw_line_3d(vp, b, c, color, false);
				fb.draw_line_3d(vp, c, a, color, false);
			});
		}
		Shape::ConvexHull { vertices } => {
			if vertices.len() <= 24 {
				for i in 0..vertices.len() {
					let a = pose.transform_point(vertices[i]);
					for &vb in &vertices[i + 1..] {
						let b = pose.transform_point(vb);
						fb.draw_line_3d(vp, a, b, color, false);
					}
				}
			}
			for v in vertices.iter() {
				if let Some(p) = fb.project(vp, pose.transform_point(*v)) {
					fb.fill_circle_2d(p[0], p[1], 2, color);
				}
			}
		}
		Shape::Compound(children) => {
			for child in children.iter() {
				let child_pose = pose.compose(&child.local_pose);
				draw_shape(fb, vp, eye, &child.shape, &child_pose, color);
			}
		}
	}
}

#[cfg(test)]
pub fn render_frame_to_fb(
	fb: &mut SoftFramebuffer,
	camera: &OrbitCamera,
	frame: &RenderFrameData,
	opts: DebugRenderOptions,
	bg_top: [u8; 3],
	bg_bottom: [u8; 3],
) {
	fb.clear(bg_top, bg_bottom);
	let aspect = fb.width as f32 / (fb.height.max(1) as f32);
	let vp = camera.view_proj(aspect);
	let eye = camera.eye();

	if opts.show_shapes {
		for rec in &frame.bodies {
			if rec.is_trigger {
				continue;
			}
			let color = body_color(rec, opts.color_mode);
			if let Some(mesh) = &rec.sliced_mesh {
				draw_mesh_solid(fb, vp, eye, &rec.pose, &mesh.0, &mesh.1, color);
			} else {
				draw_shape(fb, vp, eye, &rec.shape, &rec.pose, color);
			}
		}
	}

	if opts.show_grid {
		let grid_col = Rgba::rgba(115, 130, 155, 95);
		for i in -16..=16 {
			let f = i as f32;
			fb.draw_line_3d(
				vp,
				Vec3::new(f, 0.008, -16.0),
				Vec3::new(f, 0.008, 16.0),
				grid_col,
				false,
			);
			fb.draw_line_3d(
				vp,
				Vec3::new(-16.0, 0.008, f),
				Vec3::new(16.0, 0.008, f),
				grid_col,
				false,
			);
		}
	}

	if opts.show_axes {
		fb.draw_line_3d(vp, Vec3::ZERO, Vec3::X * 2.5, Rgba::rgb(235, 80, 85), true);
		fb.draw_line_3d(vp, Vec3::ZERO, Vec3::Y * 2.5, Rgba::rgb(85, 220, 105), true);
		fb.draw_line_3d(vp, Vec3::ZERO, Vec3::Z * 2.5, Rgba::rgb(80, 150, 245), true);
	}

	if opts.show_shapes {
		for rec in &frame.bodies {
			if rec.is_trigger {
				let color = body_color(rec, opts.color_mode);
				draw_shape(fb, vp, eye, &rec.shape, &rec.pose, color);
			}
		}
	}

	for rec in &frame.bodies {
		if opts.show_aabbs {
			let aabb = rec.world_aabb;
			let aabb_pose = Pose::from_position(aabb.center());
			let he = aabb.half_extents();
			let c = [
				Vec3::new(-he.x, -he.y, -he.z),
				Vec3::new(he.x, -he.y, -he.z),
				Vec3::new(he.x, he.y, -he.z),
				Vec3::new(-he.x, he.y, -he.z),
				Vec3::new(-he.x, -he.y, he.z),
				Vec3::new(he.x, -he.y, he.z),
				Vec3::new(he.x, he.y, he.z),
				Vec3::new(-he.x, he.y, he.z),
			]
			.map(|v| aabb_pose.transform_point(v));
			let s = Rgba::rgba(225, 215, 90, 180);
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
				fb.draw_line_3d(vp, c[i], c[j], s, false);
			}
		}
		if opts.show_velocities && rec.body_type == BodyType::Dynamic {
			let v = rec.linear_velocity;
			if v.length_squared() > 1e-4 {
				fb.draw_line_3d(
					vp,
					rec.pose.position,
					rec.pose.position + v * 0.25,
					Rgba::rgb(80, 225, 248),
					false,
				);
			}
		}
	}

	if opts.show_joints {
		for j in &frame.joints {
			fb.draw_line_3d(vp, j.pos_a, j.anchor_a, Rgba::rgb(245, 220, 90), true);
			fb.draw_line_3d(vp, j.pos_b, j.anchor_b, Rgba::rgb(245, 220, 90), true);
			fb.draw_line_3d(vp, j.anchor_a, j.anchor_b, Rgba::rgb(255, 120, 220), true);
		}
	}

	if opts.show_contacts {
		for cp in &frame.contacts {
			if let Some(p) = fb.project(vp, cp.position) {
				fb.fill_circle_2d(p[0], p[1], 2, Rgba::rgb(255, 70, 75));
			}
			fb.draw_line_3d(
				vp,
				cp.position,
				cp.position + cp.normal * 0.45,
				Rgba::rgb(255, 105, 105),
				true,
			);
		}
	}

	if opts.show_vehicle_debug {
		draw_vehicle_wheels(fb, vp, &frame.vehicle_wheels);
	}
}

#[cfg(test)]
fn draw_vehicle_wheels(fb: &mut SoftFramebuffer, vp: Mat4, wheels: &[RenderWheel]) {
	for w in wheels {
		let comp = w.compression_ratio.clamp(0.0, 1.0);
		let strut_col = Rgba::rgb(
			(175.0_f32.mul_add(comp, 70.0)) as u8,
			((-130.0_f32).mul_add(comp, 225.0)) as u8,
			((-160.0_f32).mul_add(comp, 210.0)) as u8,
		);
		fb.draw_line_3d(vp, w.hardpoint, w.wheel_center, strut_col, true);

		let axle = w.wheel_pose.orientation * Vec3::Z;
		let u = w.wheel_pose.orientation * Vec3::X;
		let v = w.wheel_pose.orientation * Vec3::Y;
		let half_w = w.width * 0.5;
		let rim_left = w.wheel_center - axle * half_w;
		let rim_right = w.wheel_center + axle * half_w;

		let skid = w.skid_intensity.clamp(0.0, 1.0);
		let tire_col = Rgba::rgb(
			(195.0_f32.mul_add(skid, 55.0)) as u8,
			((-60.0_f32).mul_add(skid, 195.0)) as u8,
			((-150.0_f32).mul_add(skid, 215.0)) as u8,
		);
		draw_wire_circle(fb, vp, rim_left, (u, v), w.radius, tire_col);
		draw_wire_circle(fb, vp, rim_right, (u, v), w.radius, tire_col);

		for s in 0..6 {
			let ang = (s as f32 / 6.0) * TAU;
			let dir = u * ang.cos() + v * ang.sin();
			let rim_pt_l = rim_left + dir * w.radius;
			let rim_pt_r = rim_right + dir * w.radius;
			fb.draw_line_3d(vp, rim_left, rim_pt_l, tire_col, false);
			fb.draw_line_3d(vp, rim_right, rim_pt_r, tire_col, false);
			fb.draw_line_3d(vp, rim_pt_l, rim_pt_r, tire_col, false);
		}

		if w.is_grounded {
			if let Some(p) = fb.project(vp, w.contact_point) {
				fb.fill_circle_2d(p[0], p[1], 3, Rgba::rgb(100, 240, 150));
			}
			fb.draw_line_3d(
				vp,
				w.contact_point,
				w.contact_point + w.contact_normal * 0.55,
				Rgba::rgb(120, 245, 165),
				true,
			);
			let f_vec = (w.wheel_forward * w.longitudinal_force + w.wheel_right * w.lateral_force) * (1.0 / 3500.0);
			if f_vec.length_squared() > 1e-4 {
				fb.draw_line_3d(
					vp,
					w.contact_point,
					w.contact_point + f_vec,
					Rgba::rgb(255, 200, 75),
					true,
				);
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::scenes::{SceneKind, load_scene};
	use std::fs;
	use std::path::Path;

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
		let raw_len = (stride + 1) * (height as usize);
		let mut raw = Vec::with_capacity(raw_len);
		for y in 0..(height as usize) {
			raw.push(0); // filter type 0 (None)
			let row_start = y * stride;
			raw.extend_from_slice(&rgba[row_start..row_start + stride]);
		}

		// Zlib stream using uncompressed stored DEFLATE blocks (RFC 1950 / 1951).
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
		ihdr.push(8); // bit depth
		ihdr.push(6); // color type RGBA
		ihdr.push(0); // compression
		ihdr.push(0); // filter
		ihdr.push(0); // interlace
		push_png_chunk(&mut png, *b"IHDR", &ihdr);
		push_png_chunk(&mut png, *b"IDAT", &zlib);
		push_png_chunk(&mut png, *b"IEND", &[]);
		png
	}

	#[test]
	#[ignore = "Generates README showcase PNGs into docs/assets/ on demand"]
	fn render_showcase_screenshots() {
		let assets_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/assets");
		fs::create_dir_all(&assets_dir).expect("create docs/assets");

		let shots: [(&str, SceneKind, usize, OrbitCamera, DebugRenderOptions); 4] = [
			(
				"newtons_cradle.png",
				SceneKind::NewtonsCradle,
				48,
				OrbitCamera {
					target: Vec3::new(0.0, 3.8, 0.0),
					distance: 13.0,
					yaw: 0.25,
					pitch: 0.20,
					fov_y: 45.0_f32.to_radians(),
				},
				DebugRenderOptions {
					show_joints: true,
					show_contacts: true,
					show_velocities: true,
					..Default::default()
				},
			),
			(
				"wrecking_ball_pyramid.png",
				SceneKind::WreckingBallPyramid,
				95,
				OrbitCamera {
					target: Vec3::new(1.5, 4.2, 0.0),
					distance: 18.0,
					yaw: 0.48,
					pitch: 0.26,
					fov_y: 45.0_f32.to_radians(),
				},
				DebugRenderOptions {
					color_mode: ColorMode::SpeedHeatmap,
					show_joints: true,
					show_contacts: false,
					show_velocities: false,
					..Default::default()
				},
			),
			(
				"spiral_domino_cascade.png",
				SceneKind::SpiralDominoCascade,
				210,
				OrbitCamera {
					target: Vec3::new(0.0, 1.0, 0.0),
					distance: 23.0,
					yaw: 0.65,
					pitch: 0.58,
					fov_y: 45.0_f32.to_radians(),
				},
				DebugRenderOptions {
					color_mode: ColorMode::SpeedHeatmap,
					show_contacts: false,
					show_velocities: false,
					..Default::default()
				},
			),
			(
				"dense_box_pile_1000.png",
				SceneKind::DenseBoxPile1000,
				120,
				OrbitCamera {
					target: Vec3::new(0.0, 3.8, 0.0),
					distance: 22.0,
					yaw: 0.72,
					pitch: 0.42,
					fov_y: 45.0_f32.to_radians(),
				},
				DebugRenderOptions {
					color_mode: ColorMode::SleepActivity,
					show_contacts: false,
					show_velocities: false,
					..Default::default()
				},
			),
		];

		let mut fb = SoftFramebuffer::new(960, 540);
		for (filename, kind, steps, cam, opts) in shots {
			let mut world = PhysicsWorld::new();
			load_scene(&mut world, kind);
			for _ in 0..steps {
				world.step(1.0 / 60.0);
			}
			let empty_meshes = SlicedMeshMap::new();
			let frame = RenderFrameData::from_world(&world, &empty_meshes, steps as u64, false, Vec::new());
			render_frame_to_fb(&mut fb, &cam, &frame, opts, [15, 19, 28], [24, 30, 44]);
			let png = encode_rgba_png(fb.width, fb.height, &fb.pixels);
			fs::write(assets_dir.join(filename), png).expect("write showcase png");
		}
	}

	#[test]
	fn all_scenes_step_and_render_headlessly() {
		let mut world = PhysicsWorld::new();
		let mut fb = SoftFramebuffer::new(160, 120);
		let cam = OrbitCamera::default();
		let opts = DebugRenderOptions {
			show_aabbs: true,
			..Default::default()
		};

		for kind in SceneKind::ALL {
			load_scene(&mut world, kind);
			assert!(world.body_count() > 0, "scene {:?} should spawn bodies", kind);
			world.step(1.0 / 60.0);
			world.step(1.0 / 60.0);
			for view in world.iter_bodies() {
				assert!(view.pose.is_finite(), "non-finite body pose in {:?}", kind);
			}

			let empty_meshes = SlicedMeshMap::new();
			let frame = RenderFrameData::from_world(&world, &empty_meshes, 2, false, vec![kind.name().to_owned()]);
			render_frame_to_fb(&mut fb, &cam, &frame, opts, [17, 21, 30], [26, 31, 43]);
			assert_eq!(fb.pixels.len(), 160 * 120 * 4);
		}
	}

	#[test]
	fn glass_bullet_fracture_renders_shattered_shards_headlessly() {
		use baryon::{BodyType, FractureOptions, Shape, VoronoiPattern};

		let mut world = PhysicsWorld::new();
		load_scene(&mut world, SceneKind::GlassBulletFracture);
		let mut sliced_meshes = SlicedMeshMap::new();
		let mut shattered = false;

		for step in 1..=30_u64 {
			world.step(1.0 / 60.0);
			if !shattered {
				let mut target = None;
				for ev in world.last_contact_impulse_events() {
					if ev.total_normal_impulse < 10.0 {
						continue;
					}
					for h in [ev.body_a, ev.body_b] {
						if let Ok(v) = world.body(h)
							&& v.body_type() == BodyType::Dynamic
							&& matches!(v.collider.shape, Shape::Box { .. })
							&& v.mass_props.mass >= 3.0
						{
							target = Some((h, ev.impact_point));
							break;
						}
					}
					if target.is_some() {
						break;
					}
				}
				if let Some((h, impact_point)) = target {
					let res = world
						.fracture_body(
							h,
							&VoronoiPattern::ImpactClustered {
								impact_point,
								cell_count: 24,
								concentration: 4.0,
								seed: step,
							},
							FractureOptions {
								outward_impulse: 8.0,
								..FractureOptions::default()
							},
						)
						.unwrap()
						.expect("glass pane should fracture");
					for fp in res.pieces {
						sliced_meshes.insert(fp.body, Arc::new((fp.piece.mesh_vertices, fp.piece.mesh_indices)));
					}
					shattered = true;
				}
			}
		}

		assert!(shattered, "bullet must hit and shatter glass pane");
		assert!(sliced_meshes.len() >= 14, "expected >= 14 rendered shard meshes");

		let mut fb = SoftFramebuffer::new(320, 180);
		let cam = OrbitCamera {
			target: Vec3::new(0.0, 1.2, 0.0),
			distance: 6.5,
			yaw: 0.65,
			pitch: 0.25,
			fov_y: 45.0_f32.to_radians(),
		};
		let frame = RenderFrameData::from_world(&world, &sliced_meshes, 30, false, Vec::new());
		render_frame_to_fb(
			&mut fb,
			&cam,
			&frame,
			DebugRenderOptions::default(),
			[15, 19, 28],
			[24, 30, 44],
		);
		let png = encode_rgba_png(fb.width, fb.height, &fb.pixels);
		assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

		// Verify rendered frame has distinct shard pixels (not uniform background).
		let first_px = [fb.pixels[0], fb.pixels[1], fb.pixels[2]];
		let non_bg = fb
			.pixels
			.as_chunks::<4>()
			.0
			.iter()
			.filter(|px| px[0].abs_diff(first_px[0]) > 20 || px[1].abs_diff(first_px[1]) > 20)
			.count();
		assert!(non_bg > 500, "shattered glass shards should be visible in render");
	}

	#[test]
	fn slicing_showcase_renders_sliced_convex_hulls_headlessly() {
		use baryon::math::Plane;
		use baryon::{BodyType, SliceOptions};

		let mut world = PhysicsWorld::new();
		load_scene(&mut world, SceneKind::SlicingShowcase);
		let mut sliced_meshes = SlicedMeshMap::new();

		let targets: Vec<_> = world
			.iter_bodies()
			.filter(|v| v.body_type() == BodyType::Dynamic && !v.collider.is_trigger)
			.map(|v| (v.handle, v.pose.position))
			.collect();
		for (h, pos) in targets {
			let plane = Plane::try_from_point_normal(pos, Vec3::new(0.8, 0.55, 0.25)).unwrap();
			if let Ok(Some(res)) = world.slice_body(
				h,
				plane,
				SliceOptions {
					separation_impulse: 1.2,
					..SliceOptions::default()
				},
			) {
				sliced_meshes.insert(
					res.positive_body,
					Arc::new((res.positive_piece.mesh_vertices, res.positive_piece.mesh_indices)),
				);
				sliced_meshes.insert(
					res.negative_body,
					Arc::new((res.negative_piece.mesh_vertices, res.negative_piece.mesh_indices)),
				);
			}
		}
		assert!(sliced_meshes.len() >= 10, "expected >= 10 sliced convex hull meshes");

		for _ in 0..30 {
			world.step(1.0 / 60.0);
		}

		let mut fb = SoftFramebuffer::new(320, 180);
		let cam = OrbitCamera {
			target: Vec3::new(0.0, 1.0, 0.0),
			distance: 8.0,
			yaw: 0.65,
			pitch: 0.35,
			fov_y: 45.0_f32.to_radians(),
		};
		let frame = RenderFrameData::from_world(&world, &sliced_meshes, 30, false, Vec::new());
		render_frame_to_fb(
			&mut fb,
			&cam,
			&frame,
			DebugRenderOptions::default(),
			[15, 19, 28],
			[24, 30, 44],
		);
		let png = encode_rgba_png(fb.width, fb.height, &fb.pixels);
		assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

		let first_px = [fb.pixels[0], fb.pixels[1], fb.pixels[2]];
		let non_bg = fb
			.pixels
			.as_chunks::<4>()
			.0
			.iter()
			.filter(|px| px[0].abs_diff(first_px[0]) > 20 || px[1].abs_diff(first_px[1]) > 20)
			.count();
		assert!(non_bg > 500, "sliced pieces should be visible in render");
	}

	#[test]
	fn buoyancy_pool_renders_floating_and_sunk_bodies_headlessly() {
		use crate::sim::apply_scene_pre_step;
		use std::collections::VecDeque;

		let mut world = PhysicsWorld::new();
		load_scene(&mut world, SceneKind::BuoyancyPool);
		let mut log = VecDeque::new();

		for step in 0..180_u64 {
			apply_scene_pre_step(&mut world, SceneKind::BuoyancyPool, step, &mut log);
			world.step(1.0 / 60.0);
		}

		let mut has_floating = false;
		let mut has_sunk = false;
		for v in world.iter_bodies() {
			if v.body_type() != baryon::BodyType::Dynamic {
				continue;
			}
			if v.pose.position.y > -0.5 {
				has_floating = true;
			}
			if v.pose.position.y < -3.0 {
				has_sunk = true;
			}
		}
		assert!(has_floating && has_sunk, "pool must show both floating and sunk bodies");

		let mut fb = SoftFramebuffer::new(320, 180);
		let cam = OrbitCamera {
			target: Vec3::new(0.0, -1.0, 0.0),
			distance: 14.0,
			yaw: 0.7,
			pitch: 0.35,
			fov_y: 45.0_f32.to_radians(),
		};
		let frame = RenderFrameData::from_world(&world, &SlicedMeshMap::new(), 180, false, Vec::new());
		render_frame_to_fb(
			&mut fb,
			&cam,
			&frame,
			DebugRenderOptions::default(),
			[15, 19, 28],
			[24, 30, 44],
		);
		let png = encode_rgba_png(fb.width, fb.height, &fb.pixels);
		assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

		let first_px = [fb.pixels[0], fb.pixels[1], fb.pixels[2]];
		let non_bg = fb
			.pixels
			.as_chunks::<4>()
			.0
			.iter()
			.filter(|px| px[0].abs_diff(first_px[0]) > 20 || px[1].abs_diff(first_px[1]) > 20)
			.count();
		assert!(non_bg > 800, "buoyancy pool should be visible in render");
	}

	#[test]
	fn buoyancy_river_current_renders_drifting_shards_headlessly() {
		use crate::sim::apply_scene_pre_step;
		use std::collections::VecDeque;

		let mut world = PhysicsWorld::new();
		load_scene(&mut world, SceneKind::BuoyancyRiverCurrent);
		let mut log = VecDeque::new();

		for step in 0..120_u64 {
			apply_scene_pre_step(&mut world, SceneKind::BuoyancyRiverCurrent, step, &mut log);
			world.step(1.0 / 60.0);
		}

		let drifted = world
			.iter_bodies()
			.any(|v| v.body_type() == baryon::BodyType::Dynamic && v.pose.position.x > -4.0);
		assert!(drifted, "river current should carry floating bodies downstream");

		let mut fb = SoftFramebuffer::new(320, 180);
		let cam = OrbitCamera {
			target: Vec3::new(0.0, -0.5, 0.0),
			distance: 16.0,
			yaw: 0.75,
			pitch: 0.4,
			fov_y: 45.0_f32.to_radians(),
		};
		let frame = RenderFrameData::from_world(&world, &SlicedMeshMap::new(), 120, false, Vec::new());
		render_frame_to_fb(
			&mut fb,
			&cam,
			&frame,
			DebugRenderOptions::default(),
			[15, 19, 28],
			[24, 30, 44],
		);
		let png = encode_rgba_png(fb.width, fb.height, &fb.pixels);
		assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
	}

	#[test]
	fn force_fields_showcase_renders_zero_g_wind_and_explosion_headlessly() {
		use crate::sim::apply_scene_pre_step;
		use std::collections::VecDeque;

		let mut world = PhysicsWorld::new();
		load_scene(&mut world, SceneKind::ForceFieldsShowcase);
		let mut log = VecDeque::new();

		for step in 0..90_u64 {
			apply_scene_pre_step(&mut world, SceneKind::ForceFieldsShowcase, step, &mut log);
			world.step(1.0 / 60.0);
		}

		assert!(
			log.iter().any(|line| line.contains("EXPLOSION")),
			"explosion should fire at step 60 and log event"
		);

		let mut fb = SoftFramebuffer::new(320, 180);
		let cam = OrbitCamera {
			target: Vec3::new(0.0, 2.0, 0.0),
			distance: 18.0,
			yaw: 0.5,
			pitch: 0.3,
			fov_y: 45.0_f32.to_radians(),
		};
		let frame = RenderFrameData::from_world(&world, &SlicedMeshMap::new(), 90, false, Vec::new());
		render_frame_to_fb(
			&mut fb,
			&cam,
			&frame,
			DebugRenderOptions::default(),
			[15, 19, 28],
			[24, 30, 44],
		);
		let png = encode_rgba_png(fb.width, fb.height, &fb.pixels);
		assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
	}

	#[test]
	fn vehicle_test_track_simulates_and_renders_wheels_headlessly() {
		use crate::scenes::load_scene_with_vehicle;
		use crate::sim::compute_vehicle_autopilot;

		let mut world = PhysicsWorld::new();
		let mut vehicle = load_scene_with_vehicle(&mut world, SceneKind::VehicleTestTrack)
			.expect("VehicleTestTrack must spawn a RaycastVehicle");

		let dt = 1.0 / 60.0;
		for step in 0..240_u64 {
			let ctrl = compute_vehicle_autopilot(SceneKind::VehicleTestTrack, step, &vehicle);
			vehicle.set_control(ctrl);
			vehicle.step(&mut world, dt).unwrap();
			world.step(dt);
		}

		let chassis = world.body(vehicle.chassis()).unwrap();
		assert!(
			chassis.pose.position.x > 18.0,
			"vehicle must drive across speed bumps along +X, got x={}",
			chassis.pose.position.x
		);
		assert!(vehicle.grounded_wheels() >= 2);
		assert!(vehicle.wheel_states().iter().any(|w| w.spin_angle > 0.1));

		let mut fb = SoftFramebuffer::new(320, 180);
		let cam = OrbitCamera {
			target: chassis.pose.position,
			distance: 11.0,
			yaw: 0.7,
			pitch: 0.35,
			fov_y: 45.0_f32.to_radians(),
		};
		let frame = RenderFrameData::from_world_with_vehicle(
			&world,
			&SlicedMeshMap::new(),
			240,
			false,
			Vec::new(),
			Some(&vehicle),
			true,
		);
		assert_eq!(frame.vehicle_wheels.len(), 4);
		assert!(frame.vehicle_telemetry.is_some());

		render_frame_to_fb(
			&mut fb,
			&cam,
			&frame,
			DebugRenderOptions::default(),
			[15, 19, 28],
			[24, 30, 44],
		);
		let png = encode_rgba_png(fb.width, fb.height, &fb.pixels);
		assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

		let first_px = [fb.pixels[0], fb.pixels[1], fb.pixels[2]];
		let non_bg = fb
			.pixels
			.as_chunks::<4>()
			.0
			.iter()
			.filter(|px| px[0].abs_diff(first_px[0]) > 20 || px[1].abs_diff(first_px[1]) > 20)
			.count();
		assert!(non_bg > 500, "vehicle chassis and wheels should be visible in render");
	}

	#[test]
	fn vehicle_terrain_slope_simulates_sphere_sweep_and_renders_headlessly() {
		use crate::scenes::load_scene_with_vehicle;
		use crate::sim::compute_vehicle_autopilot;

		let mut world = PhysicsWorld::new();
		let mut vehicle = load_scene_with_vehicle(&mut world, SceneKind::VehicleTerrainSlope)
			.expect("VehicleTerrainSlope must spawn a RaycastVehicle");
		assert_eq!(vehicle.wheels()[0].cast_mode, WheelCastMode::SphereSweep);

		let dt = 1.0 / 60.0;
		for step in 0..180_u64 {
			let ctrl = compute_vehicle_autopilot(SceneKind::VehicleTerrainSlope, step, &vehicle);
			vehicle.set_control(ctrl);
			vehicle.step(&mut world, dt).unwrap();
			world.step(dt);
		}

		let chassis = world.body(vehicle.chassis()).unwrap();
		let up = chassis.pose.transform_vector(Vec3::Y);
		assert!(
			chassis.pose.position.x > -8.0,
			"vehicle must traverse heightfield hills, got x={}",
			chassis.pose.position.x
		);
		assert!(up.y > 0.7, "vehicle must stay upright on terrain, got up={up:?}");

		let mut fb = SoftFramebuffer::new(320, 180);
		let cam = OrbitCamera {
			target: chassis.pose.position,
			distance: 12.0,
			yaw: 0.7,
			pitch: 0.35,
			fov_y: 45.0_f32.to_radians(),
		};
		let frame = RenderFrameData::from_world_with_vehicle(
			&world,
			&SlicedMeshMap::new(),
			180,
			false,
			Vec::new(),
			Some(&vehicle),
			true,
		);
		render_frame_to_fb(
			&mut fb,
			&cam,
			&frame,
			DebugRenderOptions::default(),
			[15, 19, 28],
			[24, 30, 44],
		);
		let png = encode_rgba_png(fb.width, fb.height, &fb.pixels);
		assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
	}

	#[test]
	fn amorphous_soft_body_simulates_and_couples_headlessly() {
		use crate::scenes::load_scene;
		use crate::soft_body::SoftBodyXpbd;

		let mut world = PhysicsWorld::new();
		load_scene(&mut world, SceneKind::AmorphousSoftBody);

		let mut blob = SoftBodyXpbd::create_blob(
			Vec3::new(0.45, 3.2, 0.0),
			[6, 5, 6],
			0.30,
			5.5,
			0.09,
			1.5e-4,
			2.0e-5,
			[56, 208, 192, 255],
		);

		let dt = 1.0 / 60.0;
		for _ in 0..120 {
			blob.step(&mut world, dt, 5, Vec3::new(0.0, -9.81, 0.0));
			world.step(dt);
		}

		let render_sb = blob.to_render();
		assert_eq!(render_sb.vertices.len(), 180);
		assert!(!render_sb.indices.is_empty());
		for v in &render_sb.vertices {
			assert!(v.is_finite(), "soft body vertex must remain finite");
			assert!(v.y > -0.2, "soft body must not fall through floor, got y={}", v.y);
		}
	}
}
