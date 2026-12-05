// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::world_gen::BuildingStyle;
use mochi_material::{MaterialInstance, PbrProperties};
use mochi_math::{Vec3, Vec4};
use observer::mochi_engine::MochiGpuContext;
use std::sync::Arc;

const CC0_SIZE: u32 = 256;
const PROC_SIZE: u32 = 128;

// CC0 1.0 Public Domain PBR textures from Poly Haven (https://polyhaven.com)
static ASPHALT_ALBEDO: &[u8] = include_bytes!("../../../assets/cc0_textures/asphalt_02_albedo.rgba");
static ASPHALT_NORMAL: &[u8] = include_bytes!("../../../assets/cc0_textures/asphalt_02_normal.rgba");
static ASPHALT_ROUGH: &[u8] = include_bytes!("../../../assets/cc0_textures/asphalt_02_rough.rgba");

static BRICK_ALBEDO: &[u8] = include_bytes!("../../../assets/cc0_textures/brick_4_albedo.rgba");
static BRICK_NORMAL: &[u8] = include_bytes!("../../../assets/cc0_textures/brick_4_normal.rgba");
static BRICK_ROUGH: &[u8] = include_bytes!("../../../assets/cc0_textures/brick_4_rough.rgba");

static METAL_ALBEDO: &[u8] = include_bytes!("../../../assets/cc0_textures/metal_plate_02_albedo.rgba");
static METAL_NORMAL: &[u8] = include_bytes!("../../../assets/cc0_textures/metal_plate_02_normal.rgba");
static METAL_ROUGH: &[u8] = include_bytes!("../../../assets/cc0_textures/metal_plate_02_rough.rgba");

static CONCRETE_ALBEDO: &[u8] = include_bytes!("../../../assets/cc0_textures/brushed_concrete_03_albedo.rgba");
static CONCRETE_NORMAL: &[u8] = include_bytes!("../../../assets/cc0_textures/brushed_concrete_03_normal.rgba");
static CONCRETE_ROUGH: &[u8] = include_bytes!("../../../assets/cc0_textures/brushed_concrete_03_rough.rgba");

static WOOD_ALBEDO: &[u8] = include_bytes!("../../../assets/cc0_textures/wood_planks_albedo.rgba");
static WOOD_NORMAL: &[u8] = include_bytes!("../../../assets/cc0_textures/wood_planks_normal.rgba");
static WOOD_ROUGH: &[u8] = include_bytes!("../../../assets/cc0_textures/wood_planks_rough.rgba");

static FABRIC_ALBEDO: &[u8] = include_bytes!("../../../assets/cc0_textures/denim_fabric_albedo.rgba");
static FABRIC_NORMAL: &[u8] = include_bytes!("../../../assets/cc0_textures/denim_fabric_normal.rgba");
static FABRIC_ROUGH: &[u8] = include_bytes!("../../../assets/cc0_textures/denim_fabric_rough.rgba");

pub struct SwingMaterials {
	pub ground: Arc<MaterialInstance>,
	pub glass_tower: Arc<MaterialInstance>,
	pub obsidian_tower: Arc<MaterialInstance>,
	pub steel_tower: Arc<MaterialInstance>,
	pub brick_midrise: Arc<MaterialInstance>,
	pub accent_spire: Arc<MaterialInstance>,
	pub bridge: Arc<MaterialInstance>,
	pub rooftop_prop: Arc<MaterialInstance>,
	pub dynamic_crate: Arc<MaterialInstance>,
	pub destructible_glass: Arc<MaterialInstance>,
	pub hero_red: Arc<MaterialInstance>,
	pub hero_blue: Arc<MaterialInstance>,
}

impl SwingMaterials {
	pub fn for_style(&self, style: BuildingStyle) -> &Arc<MaterialInstance> {
		match style {
			BuildingStyle::GlassTower => &self.glass_tower,
			BuildingStyle::ObsidianTower => &self.obsidian_tower,
			BuildingStyle::SteelTower => &self.steel_tower,
			BuildingStyle::BrickMidrise => &self.brick_midrise,
			BuildingStyle::AccentSpire => &self.accent_spire,
			BuildingStyle::Bridge => &self.bridge,
			BuildingStyle::RooftopProp => &self.rooftop_prop,
			BuildingStyle::DynamicCrate => &self.dynamic_crate,
			BuildingStyle::DestructibleGlass => &self.destructible_glass,
		}
	}
}

fn rough_to_orm(rough_rgba: &[u8], metallic_u8: u8) -> Vec<u8> {
	let mut orm = Vec::with_capacity(rough_rgba.len());
	for px in rough_rgba.chunks_exact(4) {
		orm.push(255); // AO
		orm.push(px[0]); // Roughness
		orm.push(metallic_u8); // Metallic
		orm.push(255);
	}
	orm
}

fn make_cc0_pbr(
	mochi: &mut MochiGpuContext,
	key: u64,
	albedo: &[u8],
	_normal: &[u8],
	rough: &[u8],
	metallic_u8: u8,
	base_color: Vec4<f32>,
	roughness: f32,
	metallic: f32,
	_normal_scale: f32,
) -> Option<Arc<MaterialInstance>> {
	let orm = rough_to_orm(rough, metallic_u8);
	let a_id = mochi.load_raw_rgba8_texture(CC0_SIZE, CC0_SIZE, albedo)?;
	let o_id = mochi.load_raw_rgba8_texture(CC0_SIZE, CC0_SIZE, &orm)?;
	mochi.get_or_create_pbr_material(
		key,
		PbrProperties {
			base_color,
			metallic,
			roughness,
			occlusion: 1.0,
			albedo_texture_id: Some(a_id),
			orm_texture_id: Some(o_id),
			..PbrProperties::default()
		},
		false,
	)
}

#[inline]
fn hash2(x: u32, y: u32) -> f32 {
	let mut n = x.wrapping_mul(374_761_393).wrapping_add(y.wrapping_mul(668_265_263));
	n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
	((n ^ (n >> 16)) & 0xffff) as f32 / 65535.0
}

fn gen_clean_facade_textures(
	cols: u32,
	rows: u32,
	frame_col: [u8; 3],
	glass_col: [u8; 3],
	lit_col: [u8; 3],
	lit_prob: f32,
	seed: u32,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
	let n = PROC_SIZE as usize;
	let mut albedo = Vec::with_capacity(n * n * 4);
	let mut orm = Vec::with_capacity(n * n * 4);
	let mut emissive = Vec::with_capacity(n * n * 4);

	let cell_w = PROC_SIZE / cols;
	let cell_h = PROC_SIZE / rows;
	for y in 0..PROC_SIZE {
		for x in 0..PROC_SIZE {
			let cx = x / cell_w;
			let cy = y / cell_h;
			let lx = x % cell_w;
			let ly = y % cell_h;
			let is_mullion = lx < 2 || ly < 3 || lx + 1 >= cell_w;
			if is_mullion {
				albedo.extend_from_slice(&[frame_col[0], frame_col[1], frame_col[2], 255]);
				orm.extend_from_slice(&[235, 160, 120, 255]);
				emissive.extend_from_slice(&[0, 0, 0, 255]);
			} else {
				let rnd = hash2(cx.wrapping_add(seed * 17), cy.wrapping_add(seed * 31));
				let is_lit = rnd < lit_prob;
				let col = if is_lit { lit_col } else { glass_col };
				albedo.extend_from_slice(&[col[0], col[1], col[2], 255]);
				orm.extend_from_slice(&[255, 42, 165, 255]);
				if is_lit {
					emissive.extend_from_slice(&[lit_col[0], lit_col[1], lit_col[2], 255]);
				} else {
					emissive.extend_from_slice(&[0, 0, 0, 255]);
				}
			}
		}
	}
	(albedo, orm, emissive)
}

fn make_facade_pbr(
	mochi: &mut MochiGpuContext,
	key: u64,
	albedo: &[u8],
	orm: &[u8],
	emissive: &[u8],
	emissive_intensity: f32,
	roughness: f32,
	metallic: f32,
) -> Option<Arc<MaterialInstance>> {
	let a_id = mochi.load_raw_rgba8_texture(PROC_SIZE, PROC_SIZE, albedo)?;
	let o_id = mochi.load_raw_rgba8_texture(PROC_SIZE, PROC_SIZE, orm)?;
	let e_id = mochi.load_raw_rgba8_texture(PROC_SIZE, PROC_SIZE, emissive)?;
	mochi.get_or_create_pbr_material(
		key,
		PbrProperties {
			base_color: Vec4::new_with(1.0, 1.0, 1.0, 1.0),
			emissive: Vec3::new(1.0, 1.0, 1.0),
			emissive_intensity,
			metallic,
			roughness,
			occlusion: 1.0,
			albedo_texture_id: Some(a_id),
			orm_texture_id: Some(o_id),
			emissive_texture_id: Some(e_id),
			..PbrProperties::default()
		},
		false,
	)
}

pub fn build_swing_materials(mochi: &mut MochiGpuContext) -> Option<SwingMaterials> {
	let ground = make_cc0_pbr(
		mochi,
		2001,
		ASPHALT_ALBEDO,
		ASPHALT_NORMAL,
		ASPHALT_ROUGH,
		0,
		Vec4::new_with(1.0, 1.0, 1.0, 1.0),
		0.85,
		0.02,
		0.45,
	)?;

	let brick_midrise = make_cc0_pbr(
		mochi,
		2002,
		BRICK_ALBEDO,
		BRICK_NORMAL,
		BRICK_ROUGH,
		0,
		Vec4::new_with(1.0, 0.92, 0.88, 1.0),
		0.82,
		0.02,
		0.55,
	)?;

	let steel_tower = make_cc0_pbr(
		mochi,
		2003,
		METAL_ALBEDO,
		METAL_NORMAL,
		METAL_ROUGH,
		190,
		Vec4::new_with(0.86, 0.92, 1.0, 1.0),
		0.36,
		0.72,
		0.50,
	)?;

	let obsidian_tower = make_cc0_pbr(
		mochi,
		2004,
		CONCRETE_ALBEDO,
		CONCRETE_NORMAL,
		CONCRETE_ROUGH,
		40,
		Vec4::new_with(0.55, 0.62, 0.74, 1.0),
		0.55,
		0.25,
		0.45,
	)?;

	let bridge = make_cc0_pbr(
		mochi,
		2005,
		CONCRETE_ALBEDO,
		CONCRETE_NORMAL,
		CONCRETE_ROUGH,
		80,
		Vec4::new_with(0.82, 0.86, 0.90, 1.0),
		0.62,
		0.35,
		0.45,
	)?;

	let rooftop_prop = make_cc0_pbr(
		mochi,
		2006,
		METAL_ALBEDO,
		METAL_NORMAL,
		METAL_ROUGH,
		160,
		Vec4::new_with(0.75, 0.72, 0.68, 1.0),
		0.52,
		0.55,
		0.45,
	)?;

	let dynamic_crate = make_cc0_pbr(
		mochi,
		2007,
		WOOD_ALBEDO,
		WOOD_NORMAL,
		WOOD_ROUGH,
		0,
		Vec4::new_with(1.0, 0.95, 0.85, 1.0),
		0.72,
		0.04,
		0.55,
	)?;

	let hero_red = make_cc0_pbr(
		mochi,
		2008,
		FABRIC_ALBEDO,
		FABRIC_NORMAL,
		FABRIC_ROUGH,
		20,
		Vec4::new_with(0.95, 0.14, 0.18, 1.0),
		0.58,
		0.10,
		0.40,
	)?;

	let hero_blue = make_cc0_pbr(
		mochi,
		2009,
		FABRIC_ALBEDO,
		FABRIC_NORMAL,
		FABRIC_ROUGH,
		20,
		Vec4::new_with(0.14, 0.30, 0.82, 1.0),
		0.62,
		0.08,
		0.40,
	)?;

	let (ga, go, ge) = gen_clean_facade_textures(8, 12, [34, 42, 56], [88, 148, 206], [190, 232, 255], 0.18, 1);
	let glass_tower = make_facade_pbr(mochi, 2010, &ga, &go, &ge, 0.45, 0.18, 0.55)?;

	let (aa, ao, ae) = gen_clean_facade_textures(6, 14, [52, 74, 110], [108, 162, 224], [140, 235, 255], 0.25, 4);
	let accent_spire = make_facade_pbr(mochi, 2011, &aa, &ao, &ae, 0.55, 0.22, 0.65)?;

	let destructible_glass = mochi.get_or_create_pbr_material(
		2012,
		PbrProperties {
			base_color: Vec4::new_with(0.55, 0.92, 1.0, 0.58),
			metallic: 0.25,
			roughness: 0.08,
			occlusion: 1.0,
			..PbrProperties::default()
		},
		true,
	)?;

	Some(SwingMaterials {
		ground,
		glass_tower,
		obsidian_tower,
		steel_tower,
		brick_midrise,
		accent_spire,
		bridge,
		rooftop_prop,
		dynamic_crate,
		destructible_glass,
		hero_red,
		hero_blue,
	})
}
