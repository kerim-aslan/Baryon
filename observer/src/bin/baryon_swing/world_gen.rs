// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use baryon::math::{Pose, Vec3};
use baryon::{
	BodyDesc, BodyHandle, BodyType, CollisionFilter, JointDesc, JointHandle, PhysicsWorld, RaycastVehicle,
	RaycastVehicleDesc, Shape, WheelCastMode,
};
use mochi_scene::Vertex;
use std::sync::Arc;

pub const WORLD_LAYER: u32 = 1 << 0;
pub const BUILDING_LAYER: u32 = 1 << 1;
pub const PLAYER_LAYER: u32 = 1 << 2;
pub const PROP_LAYER: u32 = 1 << 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildingStyle {
	GlassTower,
	ObsidianTower,
	SteelTower,
	BrickMidrise,
	AccentSpire,
	Bridge,
	RooftopProp,
	DynamicCrate,
	DestructibleGlass,
}

impl BuildingStyle {
	#[must_use]
	pub const fn rgba(self) -> [u8; 4] {
		match self {
			Self::GlassTower => [66, 118, 178, 255],
			Self::ObsidianTower => [44, 50, 66, 255],
			Self::SteelTower => [102, 114, 130, 255],
			Self::BrickMidrise => [156, 84, 72, 255],
			Self::AccentSpire => [88, 142, 205, 255],
			Self::Bridge => [124, 132, 146, 255],
			Self::RooftopProp => [110, 102, 92, 255],
			Self::DynamicCrate => [212, 148, 66, 255],
			Self::DestructibleGlass => [130, 232, 255, 165],
		}
	}

	const fn static_slot(self) -> Option<usize> {
		match self {
			Self::GlassTower => Some(0),
			Self::ObsidianTower => Some(1),
			Self::SteelTower => Some(2),
			Self::BrickMidrise => Some(3),
			Self::AccentSpire => Some(4),
			Self::Bridge => Some(5),
			Self::RooftopProp => Some(6),
			Self::DynamicCrate | Self::DestructibleGlass => None,
		}
	}

	const fn from_slot(slot: usize) -> Self {
		match slot {
			0 => Self::GlassTower,
			1 => Self::ObsidianTower,
			2 => Self::SteelTower,
			3 => Self::BrickMidrise,
			4 => Self::AccentSpire,
			5 => Self::Bridge,
			_ => Self::RooftopProp,
		}
	}
}

#[derive(Debug, Clone)]
pub struct StaticMeshBatch {
	pub style: BuildingStyle,
	pub mesh: Arc<(Vec<Vertex>, Vec<u32>)>,
}

#[derive(Debug, Clone, Copy)]
pub struct UpdraftZone {
	pub center: Vec3,
	pub half_extents: Vec3,
}

#[derive(Debug, Clone, Copy)]
pub struct SkyRing {
	pub center: Vec3,
	pub radius: f32,
	pub collected: bool,
}

pub struct SwingCity {
	pub dynamic_bodies: Vec<(BodyHandle, BuildingStyle)>,
	pub static_batches: Vec<StaticMeshBatch>,
	pub ground_mesh: Arc<(Vec<Vertex>, Vec<u32>)>,
	pub buildings_minimap: Vec<(Vec3, Vec3)>,
	pub rings: Vec<SkyRing>,
	pub updrafts: Vec<UpdraftZone>,
	pub zero_g_zone: UpdraftZone,
	pub crane_loads: Vec<(JointHandle, BodyHandle, Vec3)>,
	pub vehicles: Vec<(RaycastVehicle, BodyHandle)>,
	pub spawn_pos: Vec3,
}

#[inline]
fn to_lin(c: u8) -> f32 {
	((c as f32) / 255.0).powf(2.2)
}

#[allow(clippy::too_many_arguments)]
fn push_ground_quad(
	verts: &mut Vec<Vertex>,
	indices: &mut Vec<u32>,
	cx: f32,
	cz: f32,
	hx: f32,
	hz: f32,
	y: f32,
	color: [u8; 3],
) {
	let base = verts.len() as u32;
	let col = [to_lin(color[0]), to_lin(color[1]), to_lin(color[2]), 1.0];
	let corners = [
		[cx - hx, y, cz - hz],
		[cx - hx, y, cz + hz],
		[cx + hx, y, cz + hz],
		[cx + hx, y, cz - hz],
	];
	let u_rep = (hx * 2.0 / 8.0).max(1.0);
	let v_rep = (hz * 2.0 / 8.0).max(1.0);
	let uvs = [[0.0, 0.0], [u_rep, 0.0], [u_rep, v_rep], [0.0, v_rep]];
	for i in 0..4 {
		verts.push(Vertex::new(corners[i], [0.0, 1.0, 0.0], uvs[i], col));
	}
	indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn push_box_mesh(verts: &mut Vec<Vertex>, indices: &mut Vec<u32>, center: Vec3, he: Vec3, rgba: [u8; 4]) {
	let col = [1.0, 1.0, 1.0, 1.0];
	let (cx, cy, cz) = (center.x, center.y, center.z);
	let (hx, hy, hz) = (he.x, he.y, he.z);
	let _ = rgba;
	let tile = 14.0_f32;
	let ux = (hx * 2.0 / tile).max(1.0);
	let uy = (hy * 2.0 / tile).max(1.0);
	let uz = (hz * 2.0 / tile).max(1.0);

	let faces: [([f32; 3], [[f32; 3]; 4], [[f32; 2]; 4]); 6] = [
		// +Y top (CCW from +Y)
		(
			[0.0, 1.0, 0.0],
			[
				[cx - hx, cy + hy, cz - hz],
				[cx - hx, cy + hy, cz + hz],
				[cx + hx, cy + hy, cz + hz],
				[cx + hx, cy + hy, cz - hz],
			],
			[[0.0, 0.0], [0.0, uz], [ux, uz], [ux, 0.0]],
		),
		// -Y bottom (CCW from -Y)
		(
			[0.0, -1.0, 0.0],
			[
				[cx - hx, cy - hy, cz - hz],
				[cx + hx, cy - hy, cz - hz],
				[cx + hx, cy - hy, cz + hz],
				[cx - hx, cy - hy, cz + hz],
			],
			[[0.0, 0.0], [ux, 0.0], [ux, uz], [0.0, uz]],
		),
		// +X right (CCW from +X)
		(
			[1.0, 0.0, 0.0],
			[
				[cx + hx, cy - hy, cz + hz],
				[cx + hx, cy - hy, cz - hz],
				[cx + hx, cy + hy, cz - hz],
				[cx + hx, cy + hy, cz + hz],
			],
			[[0.0, uy], [uz, uy], [uz, 0.0], [0.0, 0.0]],
		),
		// -X left (CCW from -X)
		(
			[-1.0, 0.0, 0.0],
			[
				[cx - hx, cy - hy, cz - hz],
				[cx - hx, cy - hy, cz + hz],
				[cx - hx, cy + hy, cz + hz],
				[cx - hx, cy + hy, cz - hz],
			],
			[[0.0, uy], [uz, uy], [uz, 0.0], [0.0, 0.0]],
		),
		// +Z front (CCW from +Z)
		(
			[0.0, 0.0, 1.0],
			[
				[cx - hx, cy - hy, cz + hz],
				[cx + hx, cy - hy, cz + hz],
				[cx + hx, cy + hy, cz + hz],
				[cx - hx, cy + hy, cz + hz],
			],
			[[0.0, uy], [ux, uy], [ux, 0.0], [0.0, 0.0]],
		),
		// -Z back (CCW from -Z)
		(
			[0.0, 0.0, -1.0],
			[
				[cx + hx, cy - hy, cz - hz],
				[cx - hx, cy - hy, cz - hz],
				[cx - hx, cy + hy, cz - hz],
				[cx + hx, cy + hy, cz - hz],
			],
			[[0.0, uy], [ux, uy], [ux, 0.0], [0.0, 0.0]],
		),
	];

	for (norm, pts, uvs) in faces {
		let base = verts.len() as u32;
		for i in 0..4 {
			verts.push(Vertex::new(pts[i], norm, uvs[i], col));
		}
		indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
	}
}

fn hash_u32(mut x: u32) -> u32 {
	x ^= x >> 16;
	x = x.wrapping_mul(0x7feb_352d);
	x ^= x >> 15;
	x = x.wrapping_mul(0x846c_a68b);
	x ^ (x >> 16)
}

fn add_static_box(
	world: &mut PhysicsWorld,
	batch_verts: &mut [Vec<Vertex>; 7],
	batch_indices: &mut [Vec<u32>; 7],
	center: Vec3,
	half_extents: Vec3,
	layer: u32,
	style: BuildingStyle,
) {
	if world
		.create_body(BodyDesc {
			pose: Pose::from_position(center),
			shape: Shape::Box { half_extents },
			body_type: BodyType::Static,
			friction: 0.65,
			restitution: 0.0,
			filter: CollisionFilter {
				layer,
				mask: u32::MAX,
			},
			..Default::default()
		})
		.is_ok()
		&& let Some(slot) = style.static_slot()
	{
		push_box_mesh(
			&mut batch_verts[slot],
			&mut batch_indices[slot],
			center,
			half_extents,
			style.rgba(),
		);
	}
}

pub fn build_swing_city(world: &mut PhysicsWorld) -> SwingCity {
	let mut dynamic_bodies = Vec::with_capacity(64);
	let mut buildings_minimap = Vec::with_capacity(900);
	let mut ground_verts = Vec::with_capacity(16_384);
	let mut ground_indices = Vec::with_capacity(24_576);
	let mut batch_verts: [Vec<Vertex>; 7] = Default::default();
	let mut batch_indices: [Vec<u32>; 7] = Default::default();

	// Huge 3.2 km x 3.2 km ground collider
	let _ = world.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -1.0, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(1600.0, 1.0, 1600.0),
		},
		body_type: BodyType::Static,
		friction: 0.65,
		restitution: 0.0,
		filter: CollisionFilter {
			layer: WORLD_LAYER,
			mask: u32::MAX,
		},
		..Default::default()
	});

	// 26x26 grid = 676 massive skyscraper blocks (~3.0 km x 3.0 km)
	// Avenue spacing = 116m, center-to-center (wide canyons between giant monoliths)
	let step = 116.0_f32;
	let half_grid = 13_i32;
	let road_half = 16.0_f32;
	let span = (half_grid as f32) * step + 60.0;

	// Base asphalt/ground slab visual
	push_ground_quad(&mut ground_verts, &mut ground_indices, 0.0, 0.0, span + 180.0, span + 180.0, 0.0, [135, 142, 154]);

	for i in -half_grid..=half_grid {
		let a = (i as f32) * step;
		push_ground_quad(&mut ground_verts, &mut ground_indices, 0.0, a, span, road_half, 0.02, [165, 170, 180]);
		push_ground_quad(&mut ground_verts, &mut ground_indices, a, 0.0, road_half, span, 0.025, [165, 170, 180]);

		// Dashed yellow center-line quads (merged into ground mesh -> zero debug_draw cost!)
		let mut s = -span + 16.0;
		while s < span - 16.0 {
			push_ground_quad(&mut ground_verts, &mut ground_indices, s, a, 3.8, 0.28, 0.05, [232, 192, 68]);
			push_ground_quad(&mut ground_verts, &mut ground_indices, a, s, 0.28, 3.8, 0.055, [232, 192, 68]);
			s += 22.0;
		}
	}

	// Central Park / Plaza at (0, 0)
	push_ground_quad(&mut ground_verts, &mut ground_indices, 0.0, 0.0, 26.0, 26.0, 0.035, [112, 178, 126]);

	let styles = [
		BuildingStyle::GlassTower,
		BuildingStyle::ObsidianTower,
		BuildingStyle::SteelTower,
		BuildingStyle::BrickMidrise,
	];

	for ix in -half_grid..half_grid {
		for iz in -half_grid..half_grid {
			let bx = (ix as f32 + 0.5) * step;
			let bz = (iz as f32 + 0.5) * step;
			let seed = hash_u32((((ix + 64) as u32) * 31 + ((iz + 64) as u32) * 97 + 17) ^ 0x5a5a);
			let dist_center = (bx * bx + bz * bz).sqrt();

			// Towering Manhattan-scale monoliths (1.8m hero vs 220m-440m skyscrapers!)
			let base_h = if dist_center < 360.0 {
				240.0 + (seed % 180) as f32
			} else if dist_center < 820.0 {
				160.0 + (seed % 150) as f32
			} else if dist_center < 1250.0 {
				110.0 + (seed % 110) as f32
			} else {
				75.0 + (seed % 85) as f32
			};

			// Sidewalk pad around block
			push_ground_quad(&mut ground_verts, &mut ground_indices, bx, bz, 36.0, 36.0, 0.04, [210, 215, 224]);

			let hx = 24.0 + ((seed >> 4) % 90) as f32 * 0.1;
			let hz = 24.0 + ((seed >> 8) % 90) as f32 * 0.1;
			let half_h = base_h * 0.5;
			let style = styles[(seed as usize) % styles.len()];

			add_static_box(
				world,
				&mut batch_verts,
				&mut batch_indices,
				Vec3::new(bx, half_h, bz),
				Vec3::new(hx, half_h, hz),
				BUILDING_LAYER,
				style,
			);
			buildings_minimap.push((Vec3::new(bx, half_h, bz), Vec3::new(hx, half_h, hz)));

			if base_h > 130.0 {
				let crown_h = 22.0 + ((seed >> 12) % 30) as f32;
				let chx = hx * 0.62;
				let chz = hz * 0.62;
				add_static_box(
					world,
					&mut batch_verts,
					&mut batch_indices,
					Vec3::new(bx, base_h + crown_h * 0.5, bz),
					Vec3::new(chx, crown_h * 0.5, chz),
					BUILDING_LAYER,
					BuildingStyle::AccentSpire,
				);

				if base_h > 195.0 {
					let mast_h = 42.0;
					add_static_box(
						world,
						&mut batch_verts,
						&mut batch_indices,
						Vec3::new(bx, base_h + crown_h + mast_h * 0.5, bz),
						Vec3::new(1.5, mast_h * 0.5, 1.5),
						BUILDING_LAYER,
						BuildingStyle::SteelTower,
					);
				}
			} else {
				add_static_box(
					world,
					&mut batch_verts,
					&mut batch_indices,
					Vec3::new(bx + 4.5, base_h + 2.8, bz - 4.0),
					Vec3::new(3.8, 2.8, 3.2),
					BUILDING_LAYER,
					BuildingStyle::RooftopProp,
				);
			}
		}
	}

	// Giant High-Altitude Skybridges across downtown & midtown avenues
	let b_off = step * 0.5;
	let bridges = [
		(Vec3::new(0.0, 68.0, -b_off), Vec3::new(26.0, 2.4, 4.8)),
		(Vec3::new(0.0, 102.0, b_off), Vec3::new(26.0, 2.4, 4.8)),
		(Vec3::new(b_off, 82.0, 0.0), Vec3::new(4.8, 2.4, 26.0)),
		(Vec3::new(-b_off, 74.0, 0.0), Vec3::new(4.8, 2.4, 26.0)),
		(Vec3::new(step, 90.0, -b_off), Vec3::new(26.0, 2.2, 4.2)),
		(Vec3::new(-step, 110.0, b_off), Vec3::new(26.0, 2.2, 4.2)),
		(Vec3::new(0.0, 134.0, step + b_off), Vec3::new(26.0, 2.6, 5.0)),
		(Vec3::new(step + b_off, 96.0, 0.0), Vec3::new(5.0, 2.6, 26.0)),
		(Vec3::new(0.0, 120.0, -(step + b_off)), Vec3::new(26.0, 2.6, 5.0)),
		(Vec3::new(-(step + b_off), 106.0, 0.0), Vec3::new(5.0, 2.6, 26.0)),
	];
	for (pos, half) in bridges {
		add_static_box(
			world,
			&mut batch_verts,
			&mut batch_indices,
			pos,
			half,
			BUILDING_LAYER,
			BuildingStyle::Bridge,
		);
	}

	// Dynamic physics crates to web-pull and fling
	let crate_positions = [
		Vec3::new(8.0, 0.9, 6.0),
		Vec3::new(9.8, 0.9, 6.0),
		Vec3::new(8.9, 2.7, 6.0),
		Vec3::new(8.0, 0.9, 7.8),
		Vec3::new(9.8, 0.9, 7.8),
		Vec3::new(8.9, 2.7, 7.8),
		Vec3::new(-9.0, 0.9, 8.0),
		Vec3::new(-7.2, 0.9, 8.0),
		Vec3::new(-8.1, 2.7, 8.0),
		Vec3::new(-9.0, 0.9, -6.0),
		Vec3::new(-7.2, 0.9, -6.0),
		Vec3::new(-8.1, 2.7, -6.0),
		Vec3::new(5.0, 0.9, 32.0),
		Vec3::new(6.8, 0.9, 32.0),
		Vec3::new(5.9, 2.7, 32.0),
		Vec3::new(-6.0, 0.9, 58.0),
		Vec3::new(-4.2, 0.9, 58.0),
		Vec3::new(-5.1, 2.7, 58.0),
		Vec3::new(4.0, 0.9, 92.0),
		Vec3::new(5.8, 0.9, 92.0),
		Vec3::new(0.0, 72.0, -b_off),
		Vec3::new(3.5, 72.0, -b_off),
		Vec3::new(0.0, 106.0, b_off),
		Vec3::new(-3.5, 106.0, b_off),
	];
	for pos in crate_positions {
		if let Ok(h) = world.create_body(BodyDesc {
			pose: Pose::from_position(pos),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.95),
			},
			body_type: BodyType::Dynamic,
			mass: 24.0,
			friction: 0.55,
			restitution: 0.2,
			linear_damping: 0.04,
			angular_damping: 0.08,
			use_ccd: true,
			filter: CollisionFilter {
				layer: PROP_LAYER,
				mask: u32::MAX,
			},
			..Default::default()
		}) {
			dynamic_bodies.push((h, BuildingStyle::DynamicCrate));
		}
	}

	// 16 High-Altitude Sky Rings forming a grand tour across the huge skyline
	let ring_positions = [
		Vec3::new(0.0, 56.0, 55.0),
		Vec3::new(0.0, 82.0, 145.0),
		Vec3::new(45.0, 108.0, 276.0),
		Vec3::new(92.0, 92.0, 368.0),
		Vec3::new(184.0, 118.0, 276.0),
		Vec3::new(276.0, 96.0, 140.0),
		Vec3::new(276.0, 128.0, 0.0),
		Vec3::new(184.0, 84.0, -184.0),
		Vec3::new(92.0, 104.0, -276.0),
		Vec3::new(0.0, 122.0, -184.0),
		Vec3::new(-92.0, 96.0, -276.0),
		Vec3::new(-276.0, 116.0, -140.0),
		Vec3::new(-276.0, 88.0, 92.0),
		Vec3::new(-184.0, 132.0, 184.0),
		Vec3::new(-92.0, 102.0, 92.0),
		Vec3::new(0.0, 158.0, 0.0),
	];
	let rings = ring_positions
		.into_iter()
		.map(|center| SkyRing {
			center,
			radius: 7.5,
			collected: false,
		})
		.collect();

	// Destructible Glass Monoliths along the central plaza, avenues & rooftops (Voronoi-fracturable!)
	let glass_spots = [
		Vec3::new(0.0, 4.5, 18.0),
		Vec3::new(0.0, 4.5, -18.0),
		Vec3::new(18.0, 4.5, 0.0),
		Vec3::new(-18.0, 4.5, 0.0),
		Vec3::new(0.0, 4.5, 42.0),
		Vec3::new(0.0, 4.5, -42.0),
		Vec3::new(42.0, 4.5, 0.0),
		Vec3::new(-42.0, 4.5, 0.0),
		Vec3::new(14.0, 4.5, 92.0),
		Vec3::new(-14.0, 4.5, -92.0),
	];
	for pos in glass_spots {
		if let Ok(h) = world.create_body(BodyDesc {
			pose: Pose::from_position(pos),
			shape: Shape::Box {
				half_extents: Vec3::new(1.8, 4.5, 0.55),
			},
			body_type: BodyType::Dynamic,
			mass: 75.0,
			friction: 0.7,
			restitution: 0.1,
			linear_damping: 0.25,
			angular_damping: 0.35,
			filter: CollisionFilter {
				layer: PROP_LAYER,
				mask: u32::MAX,
			},
			..Default::default()
		}) {
			dynamic_bodies.push((h, BuildingStyle::DestructibleGlass));
		}
	}

	// 4 Thermal Updraft Wind Columns (Baryon WindFieldDesc)
	let updrafts = vec![
		UpdraftZone {
			center: Vec3::new(0.0, 45.0, 92.0),
			half_extents: Vec3::new(9.0, 45.0, 9.0),
		},
		UpdraftZone {
			center: Vec3::new(0.0, 45.0, -92.0),
			half_extents: Vec3::new(9.0, 45.0, 9.0),
		},
		UpdraftZone {
			center: Vec3::new(92.0, 45.0, 0.0),
			half_extents: Vec3::new(9.0, 45.0, 9.0),
		},
		UpdraftZone {
			center: Vec3::new(-92.0, 45.0, 0.0),
			half_extents: Vec3::new(9.0, 45.0, 9.0),
		},
	];

	// 3 Breakable Suspended Crane Cargo Loads (Baryon Rope + break_force)
	let mut crane_loads = Vec::new();
	let crane_specs = [
		(Vec3::new(0.0, 62.0, 128.0), 16.0_f32),
		(Vec3::new(128.0, 62.0, 0.0), 16.0_f32),
		(Vec3::new(-128.0, 62.0, 0.0), 16.0_f32),
	];
	for (anchor_pos, rope_len) in crane_specs {
		if let Ok(anchor_h) = world.create_body(BodyDesc {
			pose: Pose::from_position(anchor_pos),
			shape: Shape::Sphere { radius: 0.4 },
			body_type: BodyType::Static,
			filter: CollisionFilter {
				layer: WORLD_LAYER,
				mask: 0,
			},
			..Default::default()
		}) && let Ok(load_h) = world.create_body(BodyDesc {
			pose: Pose::from_position(anchor_pos - Vec3::Y * rope_len),
			shape: Shape::Box {
				half_extents: Vec3::splat(1.6),
			},
			body_type: BodyType::Dynamic,
			mass: 90.0,
			friction: 0.6,
			restitution: 0.25,
			linear_damping: 0.05,
			filter: CollisionFilter {
				layer: PROP_LAYER,
				mask: u32::MAX,
			},
			..Default::default()
		}) && let Ok(jh) = world.create_joint(
			JointDesc::rope(anchor_h, load_h, rope_len)
				.with_break_force(1500.0, 1.0e6)
				.with_collide_connected(false),
		) {
			dynamic_bodies.push((load_h, BuildingStyle::DynamicCrate));
			crane_loads.push((jh, load_h, anchor_pos));
		}
	}

	let mut static_batches = Vec::with_capacity(7);
	for i in 0..7 {
		if !batch_indices[i].is_empty() {
			static_batches.push(StaticMeshBatch {
				style: BuildingStyle::from_slot(i),
				mesh: Arc::new((
					std::mem::take(&mut batch_verts[i]),
					std::mem::take(&mut batch_indices[i]),
				)),
			});
		}
	}

	let zero_g_zone = UpdraftZone {
		center: Vec3::new(0.0, 22.0, -64.0),
		half_extents: Vec3::new(13.0, 18.0, 13.0),
	};

	// 2 RaycastVehicle City Cars driving along main avenues
	let mut vehicles = Vec::new();
	for (pos, rot_y) in [
		(Vec3::new(-60.0, 1.2, 92.0), 0.0_f32),
		(Vec3::new(92.0, 1.2, -60.0), std::f32::consts::FRAC_PI_2),
	] {
		if let Ok(chassis) = world.create_body(BodyDesc {
			pose: Pose::new(pos, baryon::math::Quat::from_rotation_y(rot_y)),
			shape: Shape::Box {
				half_extents: Vec3::new(2.1, 0.55, 1.0),
			},
			mass: 1150.0,
			friction: 0.45,
			linear_damping: 0.04,
			angular_damping: 0.12,
			filter: CollisionFilter {
				layer: PROP_LAYER,
				mask: u32::MAX,
			},
			..Default::default()
		}) && let Ok(mut veh) = RaycastVehicle::new(RaycastVehicleDesc::four_wheel_car(chassis))
		{
			veh.set_wheel_cast_mode(WheelCastMode::Raycast);
			vehicles.push((veh, chassis));
		}
	}

	let spawn_pos = Vec3::new(0.0, 115.0, -28.0);

	SwingCity {
		dynamic_bodies,
		static_batches,
		ground_mesh: Arc::new((ground_verts, ground_indices)),
		buildings_minimap,
		rings,
		updrafts,
		zero_g_zone,
		crane_loads,
		vehicles,
		spawn_pos,
	}
}
