// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use baryon::Shape;
use baryon::math::{Mat3, Pose, Quat as BQuat, Vec3 as BVec3};
use mochi_material::{MaterialInstance, PbrProperties};
use mochi_math::{Quat, Transform, Vec3, Vec4};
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
use nimbus::rhi::{
	CommandManager as NimbusCommandManager, Device as NimbusDevice, ExternalMemoryHandle as NimbusExternalMemoryHandle,
	Format as NimbusFormat, ImportedTexture,
};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::sync::{Arc, Condvar, Mutex};

struct SignalState {
	generation: u64,
	shutdown: bool,
}

/// Thread-safe wakeup signal shared between Nimbus UI, simulation, and the Mochi 3D render worker.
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

	pub fn wait_for_change(&self, last_gen: u64) -> Option<u64> {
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

pub enum MochiRenderEvent {
	ExportedTarget {
		handle: NimbusExternalMemoryHandle,
		allocation_size: u64,
		width: u32,
		height: u32,
	},
}

#[derive(Default)]
pub struct MochiViewportTexture {
	imported: Option<Box<dyn ImportedTexture>>,
	pub texture_id: Option<u32>,
	pub width: u32,
	pub height: u32,
}

impl MochiViewportTexture {
	pub fn import_target(
		&mut self,
		device: &dyn NimbusDevice,
		cmd_mgr: &dyn NimbusCommandManager,
		handle: NimbusExternalMemoryHandle,
		allocation_size: u64,
		width: u32,
		height: u32,
	) -> Result<u32, String> {
		device.wait_idle();
		let existing_tex_id = self.imported.as_ref().map(|t| t.texture_id());
		self.imported = None;

		let imported = device
			.import_external_texture(
				handle,
				allocation_size,
				width,
				height,
				NimbusFormat::V4Norm8U,
				existing_tex_id,
			)
			.map_err(|e| format!("Failed to import Mochi external texture: {e}"))?;

		imported
			.transition_to_shader_read(cmd_mgr)
			.map_err(|e| format!("Failed to transition Mochi texture to shader read: {e}"))?;

		let tex_id = imported.texture_id();
		self.imported = Some(imported);
		self.texture_id = Some(tex_id);
		self.width = width;
		self.height = height;
		Ok(tex_id)
	}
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
	pbr_material_cache: HashMap<(u64, bool), Arc<MaterialInstance>>,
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
	pub fn new(app_name: &str) -> Result<Self, String> {
		let device: Arc<dyn MochiDevice> = VkDeviceBuilder {}
			.new(app_name, 0, 1, 0, MochiDeviceOptions { validation: false })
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
			pbr_material_cache: HashMap::new(),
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

	pub fn begin_frame(&mut self, show_grid: bool) {
		self.scene.world_mut().clear();
		self.rendering.debug_draw_mut().clear();
		self.rendering.debug_draw_mut().draw_grid = show_grid;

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

		// Subtle fill light
		self.scene.spawn((
			TransformComponent(Transform::IDENTITY),
			DirectionalLightComponent {
				color: Vec3::new(0.65, 0.78, 1.0),
				intensity: 0.55,
				direction: Vec3::new(0.6, -0.4, 0.7).normalize(),
				cast_shadows: false,
			},
		));
	}

	pub fn debug_draw_mut(&mut self) -> &mut DebugDraw {
		self.rendering.debug_draw_mut()
	}

	pub fn get_or_create_material(&mut self, rgba: [u8; 4], is_translucent: bool) -> Option<Arc<MaterialInstance>> {
		let key = (rgba, is_translucent);
		if let Some(mat) = self.material_cache.get(&key) {
			return Some(Arc::clone(mat));
		}

		let template = if is_translucent {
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

	pub fn load_raw_rgba8_texture(&mut self, width: u32, height: u32, data: &[u8]) -> Option<u32> {
		let tm = self.rendering.texture_manager_mut()?;
		Some(tm.load_raw_rgba8(
			self.device.as_ref(),
			self.alloc.as_ref(),
			self.uploader.as_ref(),
			width,
			height,
			MochiFormat::V4Norm8U,
			data,
		))
	}

	pub fn get_or_create_pbr_material(
		&mut self,
		key: u64,
		props: PbrProperties,
		is_translucent: bool,
	) -> Option<Arc<MaterialInstance>> {
		let cache_key = (key, is_translucent);
		if let Some(mat) = self.pbr_material_cache.get(&cache_key) {
			return Some(Arc::clone(mat));
		}
		let template = if is_translucent {
			self.rendering.transparent_template()?
		} else {
			self.rendering.default_template()?
		};
		let mat = MaterialInstance::new(template, props);
		self.pbr_material_cache.insert(cache_key, Arc::clone(&mat));
		Some(mat)
	}

	pub fn get_cached_unit_box(&mut self) -> Arc<Mesh> {
		self.get_cached_mesh(CachedMeshKey::UnitBox)
	}

	pub fn get_cached_unit_sphere(&mut self) -> Arc<Mesh> {
		self.get_cached_mesh(CachedMeshKey::UnitSphere)
	}

	pub fn get_cached_unit_cylinder(&mut self) -> Arc<Mesh> {
		self.get_cached_mesh(CachedMeshKey::UnitCylinder)
	}

	pub fn get_cached_unit_cone(&mut self) -> Arc<Mesh> {
		self.get_cached_mesh(CachedMeshKey::UnitCone)
	}

	pub fn get_or_build_ptr_mesh(
		&mut self,
		ptr_key: usize,
		build: impl FnOnce() -> (Vec<Vertex>, Vec<u32>),
	) -> Option<Arc<Mesh>> {
		let key = CachedMeshKey::Ptr(ptr_key);
		if let Some(m) = self.mesh_cache.get(&key) {
			return Some(Arc::clone(m));
		}
		let (verts, indices) = build();
		if indices.is_empty() {
			return None;
		}
		let mesh = Mesh::new_with_indices(self.device.as_ref(), self.alloc.as_ref(), &verts, &indices);
		self.mesh_cache.insert(key, Arc::clone(&mesh));
		Some(mesh)
	}

	pub fn build_raw_mesh(&self, verts: &[Vertex], indices: &[u32]) -> Arc<Mesh> {
		Mesh::new_with_indices(self.device.as_ref(), self.alloc.as_ref(), verts, indices)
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
			CachedMeshKey::Ptr(_) => unreachable!("Ptr meshes use get_or_build_ptr_mesh"),
		};
		let mesh = Mesh::new_with_indices(self.device.as_ref(), self.alloc.as_ref(), &verts, &indices);
		self.mesh_cache.insert(key, Arc::clone(&mesh));
		mesh
	}

	pub fn spawn_mesh_entity(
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

	pub fn spawn_box(&mut self, pose: &Pose, half_extents: BVec3, rgba: [u8; 4], cast_shadows: bool) {
		let is_translucent = rgba[3] < 255;
		let Some(material) = self.get_or_create_material(rgba, is_translucent) else {
			return;
		};
		let mesh = self.get_cached_unit_box();
		self.spawn_mesh_entity(pose, to_mochi_vec3(half_extents), mesh, material, cast_shadows);
	}

	pub fn spawn_cylinder(&mut self, pose: &Pose, radius: f32, half_height: f32, rgba: [u8; 4], cast_shadows: bool) {
		let is_translucent = rgba[3] < 255;
		let Some(material) = self.get_or_create_material(rgba, is_translucent) else {
			return;
		};
		let mesh = self.get_cached_unit_cylinder();
		self.spawn_mesh_entity(
			pose,
			Vec3::new(radius, half_height, radius),
			mesh,
			material,
			cast_shadows,
		);
	}

	pub fn spawn_baryon_shape(
		&mut self,
		shape: &Shape,
		pose: &Pose,
		rgba: [u8; 4],
		is_translucent: bool,
		cast_shadows: bool,
	) {
		let Some(material) = self.get_or_create_material(rgba, is_translucent) else {
			return;
		};
		self.spawn_baryon_shape_with_mat(shape, pose, material, rgba, cast_shadows);
	}

	pub fn spawn_baryon_shape_with_material(
		&mut self,
		shape: &Shape,
		pose: &Pose,
		material: Arc<MaterialInstance>,
		rgba: [u8; 4],
		cast_shadows: bool,
	) {
		self.spawn_baryon_shape_with_mat(shape, pose, material, rgba, cast_shadows);
	}

	fn spawn_baryon_shape_with_mat(
		&mut self,
		shape: &Shape,
		pose: &Pose,
		material: Arc<MaterialInstance>,
		rgba: [u8; 4],
		cast_shadows: bool,
	) {
		match shape {
			Shape::Box { half_extents } => {
				let mesh = self.get_cached_unit_box();
				self.spawn_mesh_entity(pose, to_mochi_vec3(*half_extents), mesh, material, cast_shadows);
			}
			Shape::Sphere { radius } => {
				let mesh = self.get_cached_unit_sphere();
				let scale = Vec3::new(*radius, *radius, *radius);
				self.spawn_mesh_entity(pose, scale, mesh, material, cast_shadows);
			}
			Shape::Capsule { radius, height } => {
				let r = radius.max(0.01);
				let h = height.max(0.01);
				let mesh = self.get_cached_mesh(CachedMeshKey::Capsule(r.to_bits(), h.to_bits()));
				self.spawn_mesh_entity(pose, Vec3::ONE, mesh, material, cast_shadows);
			}
			Shape::Cylinder { radius, half_height } => {
				let mesh = self.get_cached_unit_cylinder();
				self.spawn_mesh_entity(
					pose,
					Vec3::new(*radius, *half_height, *radius),
					mesh,
					material,
					cast_shadows,
				);
			}
			Shape::Cone { radius, height } => {
				let mesh = self.get_cached_unit_cone();
				self.spawn_mesh_entity(pose, Vec3::new(*radius, *height, *radius), mesh, material, cast_shadows);
			}
			Shape::Triangle(tri) => {
				let (verts, indices) = build_triangle_list(&[[tri.v0, tri.v1, tri.v2]]);
				if !indices.is_empty() {
					let mesh = self.build_raw_mesh(&verts, &indices);
					self.spawn_mesh_entity(pose, Vec3::ONE, mesh, material, cast_shadows);
				}
			}
			Shape::StaticMesh(sm) => {
				let ptr = Arc::as_ptr(sm) as usize;
				if let Some(mesh) = self.get_or_build_ptr_mesh(ptr, || {
					let bounds = sm.bounds();
					let mut tris = Vec::new();
					sm.query_triangles(&bounds, |tri| {
						tris.push([tri.v0, tri.v1, tri.v2]);
					});
					build_triangle_list(&tris)
				}) {
					self.spawn_mesh_entity(pose, Vec3::ONE, mesh, material, cast_shadows);
				}
			}
			Shape::Heightfield(hf) => {
				let ptr = Arc::as_ptr(hf) as usize;
				if let Some(mesh) = self.get_or_build_ptr_mesh(ptr, || {
					let bounds = hf.bounds();
					let mut tris = Vec::new();
					hf.query_triangles(&bounds, |tri| {
						tris.push([tri.v0, tri.v1, tri.v2]);
					});
					build_triangle_list(&tris)
				}) {
					self.spawn_mesh_entity(pose, Vec3::ONE, mesh, material, cast_shadows);
				}
			}
			Shape::ConvexHull(hull) => {
				let vertices = hull.vertices();
				let col = rgba_u8_to_f32(rgba);
				let debug = self.rendering.debug_draw_mut();
				if vertices.len() <= 24 {
					for i in 0..vertices.len() {
						let a = to_mochi_vec3(pose.transform_point(vertices[i]));
						for &vb in &vertices[i + 1..] {
							let b = to_mochi_vec3(pose.transform_point(vb));
							debug.line(a, b, col);
						}
					}
				} else {
					for &v in vertices {
						let p = to_mochi_vec3(pose.transform_point(v));
						debug.wire_sphere(p, 0.03, col);
					}
				}
			}
			Shape::Compound(children) => {
				for child in children.iter() {
					let child_pose = pose.compose(&child.local_pose);
					self.spawn_baryon_shape_with_mat(
						&child.shape,
						&child_pose,
						Arc::clone(&material),
						rgba,
						cast_shadows,
					);
				}
			}
		}
	}

	#[allow(clippy::too_many_arguments)]
	pub fn render_look_at(
		&mut self,
		eye: BVec3,
		target: BVec3,
		fov_deg: f32,
		far: f32,
		clear_color: [f32; 4],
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

		let fwd = (target - eye).normalize_or_zero();
		let fwd = if fwd.length_squared() > 1e-6 { fwd } else { BVec3::NEG_Z };
		let right_raw = fwd.cross(BVec3::Y);
		let right = if right_raw.length_squared() > 1e-6 {
			right_raw.normalize()
		} else {
			BVec3::X
		};
		let up = right.cross(fwd).normalize();
		let back = -fwd;
		let rot = BQuat::from_mat3(&Mat3::from_cols(right, up, back));

		let cam_transform = TransformComponent(Transform {
			translation: to_mochi_vec3(eye),
			rotation: to_mochi_quat(rot),
			scale: Vec3::ONE,
		});

		let camera = CameraComponent {
			fov_deg,
			near: 0.1,
			far,
			is_active: true,
			clear_color: Vec4::new(clear_color[0], clear_color[1], clear_color[2], clear_color[3]),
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
}

#[inline]
#[must_use]
pub fn to_mochi_vec3(v: BVec3) -> Vec3<f32> {
	Vec3::new(v.x, v.y, v.z)
}

#[inline]
#[must_use]
pub fn to_mochi_quat(q: BQuat) -> Quat<f32> {
	Quat::new(q.x, q.y, q.z, q.w)
}

#[inline]
#[must_use]
pub fn rgba_u8_to_f32(c: [u8; 4]) -> [f32; 4] {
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

	for i in 0..=hemi_stacks {
		let t = i as f32 / hemi_stacks as f32;
		let phi = t * (PI * 0.5);
		let ny = phi.cos();
		let nr = phi.sin();
		push_ring(ny.mul_add(radius, half_h), nr * radius, ny, nr, t * 0.4);
	}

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

#[must_use]
pub fn build_indexed_triangle_mesh(positions: &[BVec3], src_indices: &[u32]) -> (Vec<Vertex>, Vec<u32>) {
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

#[must_use]
pub fn build_triangle_list(tris: &[[BVec3; 3]]) -> (Vec<Vertex>, Vec<u32>) {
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
