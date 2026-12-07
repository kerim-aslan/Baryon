// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::renderer::{
	ColorMode, DebugRenderOptions, OrbitCamera, RenderBody, RenderFrameData, RenderWheel, body_color_rgba,
};
use baryon::math::{Pose, Vec3 as BVec3};
use baryon::{BodyType, Shape};
use mochi_material::{MaterialInstance, PbrProperties};
use mochi_math::{Quat, Rad, Transform, Vec3, Vec4};
use mochi_rendering::{DebugDraw, RenderingSystem};
use mochi_rhi::{
	Allocator as MochiAllocator, CommandManager as MochiCommandManager, Device as MochiDevice,
	DeviceBuilder as MochiDeviceBuilder, DeviceOptions as MochiDeviceOptions, ExportableTarget,
	ExternalMemoryHandle as MochiExternalMemoryHandle, Format as MochiFormat, Image2Builder, ImageUsage, MsaaSamples,
	PipelineManager as MochiPipelineManager, Uploader as MochiUploader, View2Builder,
};
use mochi_rhi_vk::VkDeviceBuilder;
use mochi_scene::{
	CameraComponent, DirectionalLightComponent, Mesh, MeshRendererComponent, Scene, TransformComponent, Vertex,
};
use nimbus::rhi::ExternalMemoryHandle as NimbusExternalMemoryHandle;
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

pub enum MochiRenderEvent {
	ExportedTarget {
		handle: NimbusExternalMemoryHandle,
		allocation_size: u64,
		width: u32,
		height: u32,
	},
}

#[derive(Hash, Eq, PartialEq, Clone, Copy)]
enum CachedMeshKey {
	UnitBox,
	UnitSphere,
	UnitCylinder,
	UnitCone,
	Capsule(u32, u32),
	Ptr(usize),
}

// Fields are ordered so child GPU resources drop BEFORE `cmdmng`, `alloc`, and `device`.
pub struct MochiGpuContext {
	mesh_cache: HashMap<CachedMeshKey, Arc<Mesh>>,
	material_cache: HashMap<([u8; 4], bool), Arc<MaterialInstance>>,
	depth_view: Option<Box<dyn mochi_rhi::View2>>,
	depth_image: Option<Box<dyn mochi_rhi::Image2>>,
	export_image: Option<Box<dyn ExportableTarget>>,
	scene: Scene,
	rendering: RenderingSystem,
	uploader: Arc<dyn MochiUploader>,
	cmdmng: Arc<dyn MochiCommandManager>,
	alloc: Arc<dyn MochiAllocator>,
	device: Arc<dyn MochiDevice>,
}

impl Drop for MochiGpuContext {
	fn drop(&mut self) {
		self.device.wait_idle();
	}
}

impl MochiGpuContext {
	pub fn new() -> Result<Self, String> {
		let device: Arc<dyn MochiDevice> = VkDeviceBuilder {}
			.new(
				"Baryon Observer (Mochi)",
				0,
				1,
				0,
				MochiDeviceOptions { validation: false },
			)
			.map_err(|e| format!("{e}"))?
			.into();
		let alloc: Arc<dyn MochiAllocator> = device.create_allocator().map_err(|e| format!("{e}"))?.into();
		let pipemng: Arc<dyn MochiPipelineManager> =
			device.create_pipeline_manager().map_err(|e| format!("{e}"))?.into();
		let cmdmng: Arc<dyn MochiCommandManager> = device.create_command_manager().map_err(|e| format!("{e}"))?.into();
		let uploader: Arc<dyn MochiUploader> = device
			.create_uploader(alloc.clone(), cmdmng.clone())
			.map_err(|e| format!("{e}"))?
			.into();
		device.init_descriptor_heap(alloc.as_ref());

		let mut rendering = RenderingSystem::new(cmdmng.as_ref())?;
		rendering.init_pipeline(
			device.as_ref(),
			alloc.as_ref(),
			pipemng.as_ref(),
			uploader.as_ref(),
			MochiFormat::V4Norm8U,
			MochiFormat::Depth32f,
			MsaaSamples::Off,
		);

		Ok(Self {
			mesh_cache: HashMap::new(),
			material_cache: HashMap::new(),
			depth_view: None,
			depth_image: None,
			export_image: None,
			scene: Scene::new(),
			rendering,
			uploader,
			cmdmng,
			alloc,
			device,
		})
	}

	pub fn recreate_export_target(
		&mut self,
		width: u32,
		height: u32,
	) -> Result<(NimbusExternalMemoryHandle, u64), String> {
		self.device.wait_idle();
		self.export_image = None;
		self.depth_view = None;
		self.depth_image = None;

		let export_img = self
			.device
			.create_exportable_target(width, height, MochiFormat::V4Norm8U)
			.map_err(|e| format!("{e}"))?;

		let depth_img = Image2Builder::new(width, height, MochiFormat::Depth32f)
			.usage(ImageUsage::DepthStencilAttachment | ImageUsage::Sampled)
			.build(self.alloc.as_ref());
		let depth_view = View2Builder::new(depth_img.as_ref(), MochiFormat::Depth32f).build(self.alloc.as_ref());

		let handle = match export_img.export_handle().map_err(|e| format!("{e}"))? {
			#[cfg(unix)]
			MochiExternalMemoryHandle::OpaqueFd(fd) => NimbusExternalMemoryHandle::OpaqueFd(fd),
			#[cfg(windows)]
			MochiExternalMemoryHandle::OpaqueWin32(h) => NimbusExternalMemoryHandle::OpaqueWin32(h),
			#[allow(unreachable_patterns)]
			_ => return Err("Unsupported external memory handle for this platform".to_owned()),
		};
		let alloc_size = export_img.allocation_size();

		self.export_image = Some(export_img);
		self.depth_image = Some(depth_img);
		self.depth_view = Some(depth_view);

		Ok((handle, alloc_size))
	}

	#[allow(clippy::too_many_arguments)]
	pub fn render_frame(
		&mut self,
		cam: &OrbitCamera,
		frame: &RenderFrameData,
		opts: DebugRenderOptions,
		is_dark: bool,
		width: u32,
		height: u32,
		time: f32,
		dt: f32,
	) -> Result<(), String> {
		let (Some(export_img), Some(depth_img), Some(depth_view)) =
			(&self.export_image, &self.depth_image, &self.depth_view)
		else {
			return Ok(());
		};

		let render_target = export_img
			.as_render_target(depth_img.as_ref(), depth_view.as_ref(), MochiFormat::Depth32f)
			.map_err(|e| format!("{e}"))?;

		self.scene.world_mut().clear();

		// Key directional light with shadows
		self.scene.spawn((
			TransformComponent(Transform::IDENTITY),
			DirectionalLightComponent {
				color: Vec3::new(1.0, 0.98, 0.94),
				intensity: 2.4,
				direction: Vec3::new(-0.45, -0.82, -0.35).normalize(),
				cast_shadows: true,
			},
		));

		// Subtle fill light from opposite side
		self.scene.spawn((
			TransformComponent(Transform::IDENTITY),
			DirectionalLightComponent {
				color: Vec3::new(0.65, 0.78, 1.0),
				intensity: 0.55,
				direction: Vec3::new(0.6, -0.4, 0.7).normalize(),
				cast_shadows: false,
			},
		));

		let mut debug = std::mem::take(self.rendering.debug_draw_mut());
		debug.clear();
		debug.draw_grid = opts.show_grid;

		if opts.show_shapes {
			for rec in &frame.bodies {
				self.spawn_body(rec, opts.color_mode, &mut debug);
			}
			for sb in &frame.soft_bodies {
				if let Some(material) = self.get_or_create_material(sb.rgba, false) {
					let (verts, indices) = build_indexed_triangle_mesh(&sb.vertices, &sb.indices);
					if !indices.is_empty() {
						let mesh = Mesh::new_with_indices(self.device.as_ref(), self.alloc.as_ref(), &verts, &indices);
						self.spawn_mesh_entity(&Pose::IDENTITY, Vec3::ONE, mesh, material, true);
					}
				}
			}
		}

		populate_debug_overlays(frame, opts, &mut debug);
		*self.rendering.debug_draw_mut() = debug;

		let rotation = Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), Rad { rad: cam.yaw })
			* Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), Rad { rad: -cam.pitch });
		let position = to_mochi_vec3(cam.target) + rotation * Vec3::new(0.0, 0.0, cam.distance.max(0.5));
		let cam_transform = TransformComponent(Transform {
			translation: position,
			rotation,
			scale: Vec3::ONE,
		});

		let clear_color = if is_dark {
			Vec4::new(0.067, 0.082, 0.118, 1.0)
		} else {
			Vec4::new(0.84, 0.87, 0.92, 1.0)
		};

		let camera = CameraComponent {
			fov_deg: cam.fov_y.to_degrees(),
			near: 0.1,
			far: 300.0,
			is_active: true,
			clear_color,
		};

		self.rendering.render_to_target(
			self.cmdmng.as_ref(),
			self.device.as_ref(),
			self.alloc.as_ref(),
			self.uploader.as_ref(),
			render_target.as_ref(),
			width,
			height,
			&self.scene,
			&cam_transform,
			&camera,
			time,
			dt,
		);

		Ok(())
	}

	fn get_or_create_material(&mut self, rgba: [u8; 4], is_trigger: bool) -> Option<Arc<MaterialInstance>> {
		let key = (rgba, is_trigger);
		if let Some(mat) = self.material_cache.get(&key) {
			return Some(Arc::clone(mat));
		}

		let template = if is_trigger {
			self.rendering.transparent_template()?
		} else {
			self.rendering.default_template()?
		};

		let to_lin = |c: u8| ((c as f32) / 255.0).powf(2.2);
		let base_color = Vec4::new(
			to_lin(rgba[0]),
			to_lin(rgba[1]),
			to_lin(rgba[2]),
			(rgba[3] as f32) / 255.0,
		);

		let props = PbrProperties {
			base_color,
			roughness: 0.58,
			metallic: 0.06,
			..PbrProperties::default()
		};
		let mat = MaterialInstance::new(template, props);
		self.material_cache.insert(key, Arc::clone(&mat));
		Some(mat)
	}

	fn get_cached_mesh(&mut self, key: CachedMeshKey) -> Arc<Mesh> {
		if let Some(m) = self.mesh_cache.get(&key) {
			return Arc::clone(m);
		}
		let (verts, indices) = match key {
			CachedMeshKey::UnitBox => build_unit_box(),
			CachedMeshKey::UnitSphere => build_uv_sphere(18, 12),
			CachedMeshKey::UnitCylinder => build_cylinder(20),
			CachedMeshKey::UnitCone => build_cone(20),
			CachedMeshKey::Capsule(r_bits, h_bits) => {
				build_capsule(f32::from_bits(r_bits), f32::from_bits(h_bits), 16, 6)
			}
			CachedMeshKey::Ptr(_) => unreachable!("Ptr meshes are inserted directly"),
		};
		let mesh = Mesh::new_with_indices(self.device.as_ref(), self.alloc.as_ref(), &verts, &indices);
		self.mesh_cache.insert(key, Arc::clone(&mesh));
		mesh
	}

	fn spawn_body(&mut self, rec: &RenderBody, mode: ColorMode, debug: &mut DebugDraw) {
		let rgba = body_color_rgba(rec, mode);
		let Some(material) = self.get_or_create_material(rgba, rec.is_trigger) else {
			return;
		};

		if let Some(sliced) = &rec.sliced_mesh {
			let key = CachedMeshKey::Ptr(Arc::as_ptr(sliced) as usize);
			let mesh = if let Some(cached) = self.mesh_cache.get(&key) {
				Arc::clone(cached)
			} else {
				let (verts, indices) = build_indexed_triangle_mesh(&sliced.0, &sliced.1);
				if indices.is_empty() {
					return;
				}
				let m = Mesh::new_with_indices(self.device.as_ref(), self.alloc.as_ref(), &verts, &indices);
				self.mesh_cache.insert(key, Arc::clone(&m));
				m
			};
			self.spawn_mesh_entity(&rec.pose, Vec3::ONE, mesh, material, !rec.is_trigger);
			return;
		}

		self.spawn_shape(&rec.shape, &rec.pose, material, rgba, !rec.is_trigger, debug);
	}

	fn spawn_shape(
		&mut self,
		shape: &Shape,
		pose: &Pose,
		material: Arc<MaterialInstance>,
		rgba: [u8; 4],
		cast_shadows: bool,
		debug: &mut DebugDraw,
	) {
		match shape {
			Shape::Box { half_extents } => {
				let mesh = self.get_cached_mesh(CachedMeshKey::UnitBox);
				let scale = to_mochi_vec3(*half_extents);
				self.spawn_mesh_entity(pose, scale, mesh, material, cast_shadows);
			}
			Shape::Sphere { radius } => {
				let mesh = self.get_cached_mesh(CachedMeshKey::UnitSphere);
				let scale = Vec3::new(*radius, *radius, *radius);
				self.spawn_mesh_entity(pose, scale, mesh, material, cast_shadows);
			}
			Shape::Capsule { radius, height } => {
				let r = radius.max(0.01);
				let h = height.max(0.01);
				let key = CachedMeshKey::Capsule(r.to_bits(), h.to_bits());
				let mesh = self.get_cached_mesh(key);
				self.spawn_mesh_entity(pose, Vec3::ONE, mesh, material, cast_shadows);
			}
			Shape::Cylinder { radius, half_height } => {
				let mesh = self.get_cached_mesh(CachedMeshKey::UnitCylinder);
				let scale = Vec3::new(*radius, *half_height, *radius);
				self.spawn_mesh_entity(pose, scale, mesh, material, cast_shadows);
			}
			Shape::Cone { radius, height } => {
				let mesh = self.get_cached_mesh(CachedMeshKey::UnitCone);
				let scale = Vec3::new(*radius, *height, *radius);
				self.spawn_mesh_entity(pose, scale, mesh, material, cast_shadows);
			}
			Shape::Triangle(tri) => {
				let (verts, indices) = build_triangle_list(&[[tri.v0, tri.v1, tri.v2]]);
				if !indices.is_empty() {
					let mesh = Mesh::new_with_indices(self.device.as_ref(), self.alloc.as_ref(), &verts, &indices);
					self.spawn_mesh_entity(pose, Vec3::ONE, mesh, material, cast_shadows);
				}
			}
			Shape::StaticMesh(sm) => {
				let key = CachedMeshKey::Ptr(Arc::as_ptr(sm) as usize);
				let mesh = if let Some(cached) = self.mesh_cache.get(&key) {
					Arc::clone(cached)
				} else {
					let bounds = sm.bounds();
					let mut tris = Vec::new();
					sm.query_triangles(&bounds, |tri| {
						tris.push([tri.v0, tri.v1, tri.v2]);
					});
					let (verts, indices) = build_triangle_list(&tris);
					if indices.is_empty() {
						return;
					}
					let m = Mesh::new_with_indices(self.device.as_ref(), self.alloc.as_ref(), &verts, &indices);
					self.mesh_cache.insert(key, Arc::clone(&m));
					m
				};
				self.spawn_mesh_entity(pose, Vec3::ONE, mesh, material, cast_shadows);
			}
			Shape::Heightfield(hf) => {
				let key = CachedMeshKey::Ptr(Arc::as_ptr(hf) as usize);
				let mesh = if let Some(cached) = self.mesh_cache.get(&key) {
					Arc::clone(cached)
				} else {
					let bounds = hf.bounds();
					let mut tris = Vec::new();
					hf.query_triangles(&bounds, |tri| {
						tris.push([tri.v0, tri.v1, tri.v2]);
					});
					let (verts, indices) = build_triangle_list(&tris);
					if indices.is_empty() {
						return;
					}
					let m = Mesh::new_with_indices(self.device.as_ref(), self.alloc.as_ref(), &verts, &indices);
					self.mesh_cache.insert(key, Arc::clone(&m));
					m
				};
				self.spawn_mesh_entity(pose, Vec3::ONE, mesh, material, cast_shadows);
			}
			Shape::ConvexHull { vertices } => {
				let col = rgba_u8_to_f32(rgba);
				if vertices.len() <= 24 {
					for i in 0..vertices.len() {
						let a = to_mochi_vec3(pose.transform_point(vertices[i]));
						for &vb in &vertices[i + 1..] {
							let b = to_mochi_vec3(pose.transform_point(vb));
							debug.line(a, b, col);
						}
					}
				} else {
					for &v in vertices.iter() {
						let p = to_mochi_vec3(pose.transform_point(v));
						debug.wire_sphere(p, 0.03, col);
					}
				}
			}
			Shape::Compound(children) => {
				for child in children.iter() {
					let child_pose = pose.compose(&child.local_pose);
					self.spawn_shape(
						&child.shape,
						&child_pose,
						Arc::clone(&material),
						rgba,
						cast_shadows,
						debug,
					);
				}
			}
		}
	}

	fn spawn_mesh_entity(
		&mut self,
		pose: &Pose,
		scale: Vec3<f32>,
		mesh: Arc<Mesh>,
		material: Arc<MaterialInstance>,
		cast_shadows: bool,
	) {
		let mut mr = MeshRendererComponent::new(mesh, material);
		mr.cast_shadows = cast_shadows;
		self.scene.spawn((
			TransformComponent(Transform {
				translation: to_mochi_vec3(pose.position),
				rotation: to_mochi_quat(pose.orientation),
				scale,
			}),
			mr,
		));
	}
}

fn populate_debug_overlays(frame: &RenderFrameData, opts: DebugRenderOptions, debug: &mut DebugDraw) {
	if opts.show_axes {
		debug.arrow(Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0), 2.5, 0.25, [0.92, 0.31, 0.33, 1.0]);
		debug.arrow(Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0), 2.5, 0.25, [0.33, 0.86, 0.41, 1.0]);
		debug.arrow(Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0), 2.5, 0.25, [0.31, 0.59, 0.96, 1.0]);
	}

	for rec in &frame.bodies {
		if opts.show_aabbs {
			let aabb = rec.world_aabb;
			debug.wire_box(
				to_mochi_vec3(aabb.center()),
				to_mochi_vec3(aabb.half_extents()),
				Quat::IDENTITY,
				[0.88, 0.84, 0.35, 0.75],
			);
		}
		if opts.show_velocities && rec.body_type == BodyType::Dynamic {
			let len = rec.linear_velocity.length();
			if len > 0.01 {
				let dir = to_mochi_vec3(rec.linear_velocity / len);
				debug.arrow(
					to_mochi_vec3(rec.pose.position),
					dir,
					(len * 0.25).min(8.0),
					0.15,
					[0.31, 0.88, 0.97, 1.0],
				);
			}
		}
	}

	if opts.show_joints {
		for j in &frame.joints {
			let pa = to_mochi_vec3(j.pos_a);
			let aa = to_mochi_vec3(j.anchor_a);
			let pb = to_mochi_vec3(j.pos_b);
			let ab = to_mochi_vec3(j.anchor_b);
			debug.line(pa, aa, [0.96, 0.86, 0.35, 1.0]);
			debug.line(pb, ab, [0.96, 0.86, 0.35, 1.0]);
			debug.line(aa, ab, [1.0, 0.47, 0.86, 1.0]);
		}
	}

	if opts.show_contacts {
		for cp in &frame.contacts {
			let pos = to_mochi_vec3(cp.position);
			let norm = to_mochi_vec3(cp.normal);
			debug.wire_sphere(pos, 0.045, [1.0, 0.27, 0.29, 1.0]);
			debug.arrow(pos, norm, 0.45, 0.10, [1.0, 0.41, 0.41, 1.0]);
		}
	}

	if opts.show_vehicle_debug {
		draw_vehicle_wheels(debug, &frame.vehicle_wheels);
	}
}

fn draw_vehicle_wheels(debug: &mut DebugDraw, wheels: &[RenderWheel]) {
	for w in wheels {
		let comp = w.compression_ratio.clamp(0.0, 1.0);
		let strut_col = [
			(175.0_f32.mul_add(comp, 70.0)) / 255.0,
			((-130.0_f32).mul_add(comp, 225.0)) / 255.0,
			((-160.0_f32).mul_add(comp, 210.0)) / 255.0,
			1.0,
		];
		debug.line(to_mochi_vec3(w.hardpoint), to_mochi_vec3(w.wheel_center), strut_col);

		let axle = to_mochi_vec3(w.wheel_pose.orientation * BVec3::Z);
		let u = to_mochi_vec3(w.wheel_pose.orientation * BVec3::X);
		let v = to_mochi_vec3(w.wheel_pose.orientation * BVec3::Y);
		let center = to_mochi_vec3(w.wheel_center);
		let half_w = w.width * 0.5;
		let rim_left = center - axle * half_w;
		let rim_right = center + axle * half_w;

		let skid = w.skid_intensity.clamp(0.0, 1.0);
		let tire_col = [
			(195.0_f32.mul_add(skid, 55.0)) / 255.0,
			((-60.0_f32).mul_add(skid, 195.0)) / 255.0,
			((-150.0_f32).mul_add(skid, 215.0)) / 255.0,
			1.0,
		];
		debug.wire_circle(rim_left, u, v, w.radius, 20, tire_col);
		debug.wire_circle(rim_right, u, v, w.radius, 20, tire_col);

		for s in 0..6 {
			let ang = (s as f32 / 6.0) * TAU;
			let dir = u * ang.cos() + v * ang.sin();
			let rim_pt_l = rim_left + dir * w.radius;
			let rim_pt_r = rim_right + dir * w.radius;
			debug.line(rim_left, rim_pt_l, tire_col);
			debug.line(rim_right, rim_pt_r, tire_col);
			debug.line(rim_pt_l, rim_pt_r, tire_col);
		}

		if w.is_grounded {
			let cp = to_mochi_vec3(w.contact_point);
			let cn = to_mochi_vec3(w.contact_normal);
			debug.wire_sphere(cp, 0.05, [0.39, 0.94, 0.59, 1.0]);
			debug.arrow(cp, cn, 0.45, 0.1, [0.39, 0.94, 0.59, 1.0]);

			let fwd = to_mochi_vec3(w.wheel_forward);
			let right = to_mochi_vec3(w.wheel_right);
			let long_len = (w.longitudinal_force * 0.00025).clamp(-1.8, 1.8);
			if long_len.abs() > 0.02 {
				debug.line(cp, cp + fwd * long_len, [0.31, 0.88, 1.0, 1.0]);
			}
			let lat_len = (w.lateral_force * 0.00025).clamp(-1.8, 1.8);
			if lat_len.abs() > 0.02 {
				debug.line(cp, cp + right * lat_len, [1.0, 0.72, 0.31, 1.0]);
			}
		}
	}
}

#[inline]
fn to_mochi_vec3(v: BVec3) -> Vec3<f32> {
	Vec3::new(v.x, v.y, v.z)
}

#[inline]
fn to_mochi_quat(q: baryon::math::Quat) -> Quat<f32> {
	Quat::new(q.x, q.y, q.z, q.w)
}

#[inline]
fn rgba_u8_to_f32(c: [u8; 4]) -> [f32; 4] {
	[
		c[0] as f32 / 255.0,
		c[1] as f32 / 255.0,
		c[2] as f32 / 255.0,
		c[3] as f32 / 255.0,
	]
}

fn build_unit_box() -> (Vec<Vertex>, Vec<u32>) {
	let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
		(
			[[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]],
			[0.0, 0.0, 1.0],
		),
		(
			[
				[1.0, -1.0, -1.0],
				[-1.0, -1.0, -1.0],
				[-1.0, 1.0, -1.0],
				[1.0, 1.0, -1.0],
			],
			[0.0, 0.0, -1.0],
		),
		(
			[[1.0, -1.0, 1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0]],
			[1.0, 0.0, 0.0],
		),
		(
			[
				[-1.0, -1.0, -1.0],
				[-1.0, -1.0, 1.0],
				[-1.0, 1.0, 1.0],
				[-1.0, 1.0, -1.0],
			],
			[-1.0, 0.0, 0.0],
		),
		(
			[[-1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0]],
			[0.0, 1.0, 0.0],
		),
		(
			[
				[-1.0, -1.0, -1.0],
				[1.0, -1.0, -1.0],
				[1.0, -1.0, 1.0],
				[-1.0, -1.0, 1.0],
			],
			[0.0, -1.0, 0.0],
		),
	];

	let mut verts = Vec::with_capacity(24);
	let mut indices = Vec::with_capacity(36);
	let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

	for (corners, n) in faces {
		let base = verts.len() as u32;
		for (i, pos) in corners.into_iter().enumerate() {
			verts.push(Vertex::new(pos, n, uvs[i], [1.0, 1.0, 1.0, 1.0]));
		}
		indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
	}

	(verts, indices)
}

fn build_uv_sphere(sectors: usize, stacks: usize) -> (Vec<Vertex>, Vec<u32>) {
	let mut verts = Vec::with_capacity((stacks + 1) * (sectors + 1));
	let mut indices = Vec::with_capacity(stacks * sectors * 6);

	for i in 0..=stacks {
		let v = i as f32 / stacks as f32;
		let phi = v * PI;
		let y = phi.cos();
		let r = phi.sin();

		for j in 0..=sectors {
			let u = j as f32 / sectors as f32;
			let theta = u * TAU;
			let x = r * theta.cos();
			let z = r * theta.sin();
			let pos = [x, y, z];
			verts.push(Vertex::new(pos, pos, [u, v], [1.0, 1.0, 1.0, 1.0]));
		}
	}

	let stride = (sectors + 1) as u32;
	for i in 0..stacks as u32 {
		for j in 0..sectors as u32 {
			let a = i * stride + j;
			let b = (i + 1) * stride + j;
			let c = (i + 1) * stride + j + 1;
			let d = i * stride + j + 1;
			indices.extend_from_slice(&[a, b, d, b, c, d]);
		}
	}

	(verts, indices)
}

fn build_cylinder(sectors: usize) -> (Vec<Vertex>, Vec<u32>) {
	let mut verts = Vec::new();
	let mut indices = Vec::new();

	// Side wall
	let side_base = verts.len() as u32;
	for j in 0..=sectors {
		let u = j as f32 / sectors as f32;
		let ang = u * TAU;
		let (x, z) = (ang.cos(), ang.sin());
		verts.push(Vertex::new([x, 1.0, z], [x, 0.0, z], [u, 0.0], [1.0; 4]));
		verts.push(Vertex::new([x, -1.0, z], [x, 0.0, z], [u, 1.0], [1.0; 4]));
	}
	for j in 0..sectors as u32 {
		let a = side_base + j * 2;
		let b = a + 1;
		let c = a + 3;
		let d = a + 2;
		indices.extend_from_slice(&[a, b, d, b, c, d]);
	}

	// Top & bottom caps
	for (y, ny, flip) in [(1.0_f32, 1.0_f32, false), (-1.0_f32, -1.0_f32, true)] {
		let center_idx = verts.len() as u32;
		verts.push(Vertex::new([0.0, y, 0.0], [0.0, ny, 0.0], [0.5, 0.5], [1.0; 4]));
		let ring_base = verts.len() as u32;
		for j in 0..=sectors {
			let ang = (j as f32 / sectors as f32) * TAU;
			let (x, z) = (ang.cos(), ang.sin());
			verts.push(Vertex::new(
				[x, y, z],
				[0.0, ny, 0.0],
				[x.mul_add(0.5, 0.5), z.mul_add(0.5, 0.5)],
				[1.0; 4],
			));
		}
		for j in 0..sectors as u32 {
			if flip {
				indices.extend_from_slice(&[center_idx, ring_base + j, ring_base + j + 1]);
			} else {
				indices.extend_from_slice(&[center_idx, ring_base + j + 1, ring_base + j]);
			}
		}
	}

	(verts, indices)
}

fn build_cone(sectors: usize) -> (Vec<Vertex>, Vec<u32>) {
	let base_y = Shape::cone_base_y(1.0);
	let apex_y = Shape::cone_apex_y(1.0);
	let mut verts = Vec::new();
	let mut indices = Vec::new();

	// Side triangles
	for j in 0..sectors {
		let a0 = (j as f32 / sectors as f32) * TAU;
		let a1 = ((j + 1) as f32 / sectors as f32) * TAU;
		let p0 = BVec3::new(a0.cos(), base_y, a0.sin());
		let p1 = BVec3::new(a1.cos(), base_y, a1.sin());
		let apex = BVec3::new(0.0, apex_y, 0.0);
		let n = (p1 - p0).cross(apex - p0).normalize_or_zero();
		let base = verts.len() as u32;
		verts.push(Vertex::new(p0.to_array(), n.to_array(), [0.0, 1.0], [1.0; 4]));
		verts.push(Vertex::new(p1.to_array(), n.to_array(), [1.0, 1.0], [1.0; 4]));
		verts.push(Vertex::new(apex.to_array(), n.to_array(), [0.5, 0.0], [1.0; 4]));
		indices.extend_from_slice(&[base, base + 2, base + 1]);
	}

	// Base cap
	let center_idx = verts.len() as u32;
	verts.push(Vertex::new([0.0, base_y, 0.0], [0.0, -1.0, 0.0], [0.5, 0.5], [1.0; 4]));
	let ring_base = verts.len() as u32;
	for j in 0..=sectors {
		let ang = (j as f32 / sectors as f32) * TAU;
		let (x, z) = (ang.cos(), ang.sin());
		verts.push(Vertex::new([x, base_y, z], [0.0, -1.0, 0.0], [0.5, 0.5], [1.0; 4]));
	}
	for j in 0..sectors as u32 {
		indices.extend_from_slice(&[center_idx, ring_base + j, ring_base + j + 1]);
	}

	(verts, indices)
}

fn build_capsule(radius: f32, height: f32, sectors: usize, hemi_stacks: usize) -> (Vec<Vertex>, Vec<u32>) {
	let half_h = height * 0.5;
	let total_stacks = hemi_stacks * 2 + 1;
	let mut verts = Vec::with_capacity((total_stacks + 1) * (sectors + 1));
	let mut indices = Vec::with_capacity(total_stacks * sectors * 6);

	let mut push_ring = |y_offset: f32, ring_r: f32, ny: f32, nr: f32, v: f32| {
		for j in 0..=sectors {
			let u = j as f32 / sectors as f32;
			let theta = u * TAU;
			let (ct, st) = (theta.cos(), theta.sin());
			verts.push(Vertex::new(
				[ring_r * ct, y_offset, ring_r * st],
				[nr * ct, ny, nr * st],
				[u, v],
				[1.0; 4],
			));
		}
	};

	// Top hemisphere (pole -> equator at +half_h)
	for i in 0..=hemi_stacks {
		let t = i as f32 / hemi_stacks as f32;
		let phi = t * (PI * 0.5);
		let ny = phi.cos();
		let nr = phi.sin();
		push_ring(ny.mul_add(radius, half_h), nr * radius, ny, nr, t * 0.4);
	}

	// Bottom hemisphere (equator at -half_h -> pole)
	for i in 0..=hemi_stacks {
		let t = i as f32 / hemi_stacks as f32;
		let phi = t.mul_add(PI * 0.5, PI * 0.5);
		let ny = phi.cos();
		let nr = phi.sin();
		push_ring(ny.mul_add(radius, -half_h), nr * radius, ny, nr, t.mul_add(0.4, 0.6));
	}

	let stride = (sectors + 1) as u32;
	let ring_count = (hemi_stacks * 2 + 1) as u32;
	for i in 0..ring_count {
		for j in 0..sectors as u32 {
			let a = i * stride + j;
			let b = (i + 1) * stride + j;
			let c = (i + 1) * stride + j + 1;
			let d = i * stride + j + 1;
			indices.extend_from_slice(&[a, b, d, b, c, d]);
		}
	}

	(verts, indices)
}

fn build_indexed_triangle_mesh(positions: &[BVec3], src_indices: &[u32]) -> (Vec<Vertex>, Vec<u32>) {
	let mut verts = Vec::with_capacity(src_indices.len());
	let mut indices = Vec::with_capacity(src_indices.len());

	for tri in src_indices.as_chunks::<3>().0 {
		let (Some(&a), Some(&b), Some(&c)) = (
			positions.get(tri[0] as usize),
			positions.get(tri[1] as usize),
			positions.get(tri[2] as usize),
		) else {
			continue;
		};
		let n = (b - a).cross(c - a).normalize_or_zero().to_array();
		let base = verts.len() as u32;
		verts.push(Vertex::new(a.to_array(), n, [0.0, 0.0], [1.0; 4]));
		verts.push(Vertex::new(b.to_array(), n, [1.0, 0.0], [1.0; 4]));
		verts.push(Vertex::new(c.to_array(), n, [0.5, 1.0], [1.0; 4]));
		indices.extend_from_slice(&[base, base + 1, base + 2]);
	}

	(verts, indices)
}

fn build_triangle_list(tris: &[[BVec3; 3]]) -> (Vec<Vertex>, Vec<u32>) {
	let mut verts = Vec::with_capacity(tris.len() * 3);
	let mut indices = Vec::with_capacity(tris.len() * 3);

	for [a, b, c] in tris {
		let n = (*b - *a).cross(*c - *a).normalize_or_zero().to_array();
		let base = verts.len() as u32;
		verts.push(Vertex::new(a.to_array(), n, [0.0, 0.0], [1.0; 4]));
		verts.push(Vertex::new(b.to_array(), n, [1.0, 0.0], [1.0; 4]));
		verts.push(Vertex::new(c.to_array(), n, [0.5, 1.0], [1.0; 4]));
		indices.extend_from_slice(&[base, base + 1, base + 2]);
	}

	(verts, indices)
}
