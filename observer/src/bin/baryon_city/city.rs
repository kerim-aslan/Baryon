// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use baryon::math::{Aabb, Plane, Pose, Quat, Vec3};
use baryon::{
	AntiRollBarDesc, BodyDesc, BodyHandle, BodyType, BuoyancyFluid, CollisionFilter, PhysicsWorld, RaycastVehicle,
	RaycastVehicleDesc, Shape, TireModel, WheelCastMode,
};
use std::collections::BTreeMap;

pub const WORLD_LAYER: u32 = 1 << 0;
pub const VEHICLE_LAYER: u32 = 1 << 1;
pub const PLAYER_LAYER: u32 = 1 << 2;
pub const PROJECTILE_LAYER: u32 = 1 << 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CarStyle {
	SportsCoupe,
	PoliceSuv,
	GoldMuscle,
}

pub struct ParkedVehicle {
	pub vehicle: RaycastVehicle,
	pub style: CarStyle,
	pub name: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpcRole {
	Patron,
	EnemyGuard,
	Pedestrian,
}

#[derive(Debug, Clone, Copy)]
pub struct NpcState {
	pub role: NpcRole,
	pub body: BodyHandle,
	pub home: Vec3,
	pub position: Vec3,
	pub yaw: f32,
	pub hp: f32,
	pub max_hp: f32,
	pub alive: bool,
	pub fire_cooldown: f32,
	pub walk_phase: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakableKind {
	GlassStorefront,
	FuelBarrel,
	Crate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropStyle {
	Ground,
	BuildingBlue,
	BuildingBrick,
	BuildingDark,
	BuildingNeon,
	GlassWall,
	FuelBarrel,
	Crate,
	Ramp,
	GlassShard,
	Rocket,
	Buoy,
	PlayerBody,
	NpcBody,
}

#[derive(Debug, Clone, Copy)]
pub struct RoadQuad {
	pub corners: [Vec3; 4],
	pub color: [u8; 3],
}

#[derive(Debug, Clone, Copy)]
pub struct RoadStripe {
	pub a: Vec3,
	pub b: Vec3,
	pub color: [u8; 3],
}

pub struct CityData {
	pub player_body: BodyHandle,
	pub player_spawn: Vec3,
	pub vehicles: Vec<ParkedVehicle>,
	pub npcs: Vec<NpcState>,
	pub breakable_bodies: BTreeMap<BodyHandle, BreakableKind>,
	pub prop_styles: BTreeMap<BodyHandle, PropStyle>,
	pub road_quads: Vec<RoadQuad>,
	pub road_stripes: Vec<RoadStripe>,
	pub water_fluid: BuoyancyFluid,
	pub world_bounds: (Vec3, Vec3),
}

fn world_filter() -> CollisionFilter {
	CollisionFilter {
		layer: WORLD_LAYER,
		mask: u32::MAX,
	}
}

fn add_static_box(
	world: &mut PhysicsWorld,
	prop_styles: &mut BTreeMap<BodyHandle, PropStyle>,
	pose: Pose,
	half_extents: Vec3,
	friction: f32,
	style: PropStyle,
) -> BodyHandle {
	let h = world
		.create_body(BodyDesc {
			pose,
			shape: Shape::Box { half_extents },
			body_type: BodyType::Static,
			friction,
			restitution: 0.05,
			filter: world_filter(),
			..Default::default()
		})
		.expect("static city box creation should succeed");
	prop_styles.insert(h, style);
	h
}

fn add_building(
	world: &mut PhysicsWorld,
	prop_styles: &mut BTreeMap<BodyHandle, PropStyle>,
	center_xz: (f32, f32),
	half_xz: (f32, f32),
	height: f32,
	style: PropStyle,
) {
	let half_h = height * 0.5;
	add_static_box(
		world,
		prop_styles,
		Pose::from_position(Vec3::new(center_xz.0, half_h, center_xz.1)),
		Vec3::new(half_xz.0, half_h, half_xz.1),
		0.7,
		style,
	);
}

#[allow(clippy::too_many_arguments)]
fn add_breakable(
	world: &mut PhysicsWorld,
	prop_styles: &mut BTreeMap<BodyHandle, PropStyle>,
	breakable_bodies: &mut BTreeMap<BodyHandle, BreakableKind>,
	pos: Vec3,
	shape: Shape,
	mass: f32,
	kind: BreakableKind,
	style: PropStyle,
) {
	if let Ok(h) = world.create_body(BodyDesc {
		pose: Pose::from_position(pos),
		shape,
		mass,
		friction: 0.55,
		restitution: 0.1,
		filter: world_filter(),
		..Default::default()
	}) {
		prop_styles.insert(h, style);
		breakable_bodies.insert(h, kind);
	}
}

fn spawn_city_car(
	world: &mut PhysicsWorld,
	prop_styles: &mut BTreeMap<BodyHandle, PropStyle>,
	pose: Pose,
	style: CarStyle,
) -> ParkedVehicle {
	let chassis = world
		.create_body(BodyDesc {
			pose,
			shape: Shape::Box {
				half_extents: Vec3::new(2.05, 0.36, 0.92),
			},
			mass: match style {
				CarStyle::PoliceSuv => 1550.0,
				CarStyle::GoldMuscle => 1360.0,
				CarStyle::SportsCoupe => 1240.0,
			},
			friction: 0.35,
			restitution: 0.05,
			linear_damping: 0.02,
			angular_damping: 0.05,
			filter: CollisionFilter {
				layer: VEHICLE_LAYER,
				mask: u32::MAX,
			},
			..Default::default()
		})
		.expect("city vehicle chassis creation should succeed");

	prop_styles.insert(chassis, PropStyle::Ground);

	let mut desc = RaycastVehicleDesc::four_wheel_car(chassis);
	desc.max_engine_force = match style {
		CarStyle::SportsCoupe => 15_500.0,
		CarStyle::GoldMuscle => 14_800.0,
		CarStyle::PoliceSuv => 16_000.0,
	};
	desc.max_reverse_force = 7_500.0;
	desc.max_brake_force = 19_000.0;
	desc.max_handbrake_force = 12_500.0;
	desc.max_speed = match style {
		CarStyle::SportsCoupe => 54.0,
		CarStyle::GoldMuscle => 49.0,
		CarStyle::PoliceSuv => 46.0,
	};
	desc.aero_drag = 0.28;
	desc.aero_downforce = 0.4;
	desc.anti_roll_bars = vec![
		AntiRollBarDesc {
			left_wheel: 0,
			right_wheel: 1,
			stiffness: 10_500.0,
		},
		AntiRollBarDesc {
			left_wheel: 2,
			right_wheel: 3,
			stiffness: 8_500.0,
		},
	];
	let tire = TireModel {
		peak_friction: 1.5,
		lateral_stiffness: 9.0,
		sliding_friction_ratio: 0.72,
		rolling_resistance: 0.015,
		handbrake_lateral_grip_scale: 0.30,
	};
	for w in &mut desc.wheels {
		w.roll_influence = 0.55;
		w.tire = tire;
		w.cast_mode = WheelCastMode::SphereSweep;
	}

	let vehicle = RaycastVehicle::new(desc).expect("city vehicle desc should be valid");
	let name = match style {
		CarStyle::SportsCoupe => "Baryon GT Coupe",
		CarStyle::PoliceSuv => "Metro Police SUV",
		CarStyle::GoldMuscle => "Gold V8 Muscle",
	};

	ParkedVehicle { vehicle, style, name }
}

fn spawn_npc(
	world: &mut PhysicsWorld,
	prop_styles: &mut BTreeMap<BodyHandle, PropStyle>,
	id: usize,
	role: NpcRole,
	pos: Vec3,
	yaw: f32,
) -> NpcState {
	let body = world
		.create_body(BodyDesc {
			pose: Pose::from_position(pos + Vec3::Y * 0.9),
			shape: Shape::Capsule {
				radius: 0.36,
				height: 1.05,
			},
			body_type: BodyType::Kinematic,
			friction: 0.4,
			filter: world_filter(),
			..Default::default()
		})
		.expect("npc body creation should succeed");
	prop_styles.insert(body, PropStyle::NpcBody);
	let max_hp = match role {
		NpcRole::Patron => 999.0,
		NpcRole::EnemyGuard => 70.0,
		NpcRole::Pedestrian => 45.0,
	};
	NpcState {
		role,
		body,
		home: pos,
		position: pos,
		yaw,
		hp: max_hp,
		max_hp,
		alive: true,
		fire_cooldown: (id as f32).mul_add(0.25, 0.8),
		walk_phase: (id as f32) * 1.1,
	}
}

fn add_road_strip(
	road_quads: &mut Vec<RoadQuad>,
	road_stripes: &mut Vec<RoadStripe>,
	x0: f32,
	x1: f32,
	z0: f32,
	z1: f32,
	horizontal: bool,
) {
	road_quads.push(RoadQuad {
		corners: [
			Vec3::new(x0, 0.015, z0),
			Vec3::new(x0, 0.015, z1),
			Vec3::new(x1, 0.015, z1),
			Vec3::new(x1, 0.015, z0),
		],
		color: [38, 42, 52],
	});
	if horizontal {
		let zm = (z0 + z1) * 0.5;
		let mut x = x0 + 2.0;
		while x + 3.0 < x1 {
			road_stripes.push(RoadStripe {
				a: Vec3::new(x, 0.025, zm),
				b: Vec3::new(x + 3.0, 0.025, zm),
				color: [235, 195, 65],
			});
			x += 6.5;
		}
	} else {
		let xm = (x0 + x1) * 0.5;
		let mut z = z0 + 2.0;
		while z + 3.0 < z1 {
			road_stripes.push(RoadStripe {
				a: Vec3::new(xm, 0.025, z),
				b: Vec3::new(xm, 0.025, z + 3.0),
				color: [235, 195, 65],
			});
			z += 6.5;
		}
	}
}

pub fn build_city(world: &mut PhysicsWorld) -> CityData {
	world.clear();
	let mut settings = *world.settings();
	settings.set_gyroscopic_torque(false);
	settings.set_sleeping(true);
	world.set_settings(settings);
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	let mut prop_styles = BTreeMap::new();
	let mut breakable_bodies = BTreeMap::new();
	let mut road_quads = Vec::new();
	let mut road_stripes = Vec::new();

	// Main city ground (z in [-105, 64]) + harbor basin floor (z in [64, 105], y = -3.8)
	add_static_box(
		world,
		&mut prop_styles,
		Pose::from_position(Vec3::new(0.0, -0.5, -20.5)),
		Vec3::new(105.0, 0.5, 84.5),
		0.88,
		PropStyle::Ground,
	);
	add_static_box(
		world,
		&mut prop_styles,
		Pose::from_position(Vec3::new(0.0, -4.3, 84.5)),
		Vec3::new(105.0, 0.5, 20.5),
		0.7,
		PropStyle::Ground,
	);

	// Perimeter boundary walls
	for (pos, he) in [
		(Vec3::new(0.0, 2.0, -98.0), Vec3::new(100.0, 2.0, 1.0)),
		(Vec3::new(0.0, 2.0, 98.0), Vec3::new(100.0, 2.0, 1.0)),
		(Vec3::new(-98.0, 2.0, 0.0), Vec3::new(1.0, 2.0, 100.0)),
		(Vec3::new(98.0, 2.0, 0.0), Vec3::new(1.0, 2.0, 100.0)),
	] {
		add_static_box(
			world,
			&mut prop_styles,
			Pose::from_position(pos),
			he,
			0.4,
			PropStyle::BuildingDark,
		);
	}

	// Avenue street grid (East-West z=0, z=-45, z=45; North-South x=0, x=-45, x=45)
	for cz in [-45.0_f32, 0.0, 45.0] {
		add_road_strip(
			&mut road_quads,
			&mut road_stripes,
			-92.0,
			92.0,
			cz - 7.0,
			cz + 7.0,
			true,
		);
	}
	for cx in [-45.0_f32, 0.0, 45.0] {
		add_road_strip(
			&mut road_quads,
			&mut road_stripes,
			cx - 7.0,
			cx + 7.0,
			-92.0,
			63.0,
			false,
		);
	}

	// Downtown Plaza sidewalk (around (8, 0, 14))
	road_quads.push(RoadQuad {
		corners: [
			Vec3::new(7.0, 0.02, 7.0),
			Vec3::new(7.0, 0.02, 34.0),
			Vec3::new(36.0, 0.02, 34.0),
			Vec3::new(36.0, 0.02, 7.0),
		],
		color: [96, 102, 114],
	});

	// City Skyline Buildings (outside road lanes)
	add_building(
		world,
		&mut prop_styles,
		(24.0, 24.0),
		(10.0, 9.0),
		22.0,
		PropStyle::BuildingBlue,
	);
	add_building(
		world,
		&mut prop_styles,
		(-24.0, 24.0),
		(11.0, 10.0),
		16.0,
		PropStyle::BuildingBrick,
	);
	add_building(
		world,
		&mut prop_styles,
		(-24.0, -24.0),
		(10.0, 10.0),
		26.0,
		PropStyle::BuildingNeon,
	);
	add_building(
		world,
		&mut prop_styles,
		(24.0, -24.0),
		(9.0, 9.0),
		14.0,
		PropStyle::BuildingDark,
	);
	add_building(
		world,
		&mut prop_styles,
		(-68.0, 24.0),
		(11.0, 11.0),
		18.0,
		PropStyle::BuildingBlue,
	);
	add_building(
		world,
		&mut prop_styles,
		(-68.0, -24.0),
		(12.0, 10.0),
		20.0,
		PropStyle::BuildingBrick,
	);
	add_building(
		world,
		&mut prop_styles,
		(-24.0, -68.0),
		(11.0, 10.0),
		24.0,
		PropStyle::BuildingDark,
	);
	add_building(
		world,
		&mut prop_styles,
		(24.0, -68.0),
		(10.0, 10.0),
		19.0,
		PropStyle::BuildingNeon,
	);
	// Warehouse Alley buildings (NE district around x = 66, z = -34)
	add_building(
		world,
		&mut prop_styles,
		(70.0, -26.0),
		(8.0, 9.0),
		10.0,
		PropStyle::BuildingBrick,
	);
	add_building(
		world,
		&mut prop_styles,
		(70.0, -68.0),
		(10.0, 10.0),
		14.0,
		PropStyle::BuildingDark,
	);
	add_building(
		world,
		&mut prop_styles,
		(68.0, 24.0),
		(10.0, 10.0),
		15.0,
		PropStyle::BuildingBlue,
	);

	// Harbor Jump Ramp leading south into Harbor Water (x = 0, z = 58)
	add_static_box(
		world,
		&mut prop_styles,
		Pose::new(Vec3::new(0.0, 0.75, 58.0), Quat::from_rotation_x(-0.22)),
		Vec3::new(4.2, 0.22, 4.5),
		0.85,
		PropStyle::Ramp,
	);
	// Visual Harbor water surface quad (z in [64, 96])
	road_quads.push(RoadQuad {
		corners: [
			Vec3::new(-95.0, -0.02, 64.0),
			Vec3::new(-95.0, -0.02, 96.0),
			Vec3::new(95.0, -0.02, 96.0),
			Vec3::new(95.0, -0.02, 64.0),
		],
		color: [45, 130, 185],
	});

	let water_fluid = BuoyancyFluid {
		surface: Plane {
			normal: Vec3::Y,
			distance: 0.0,
		},
		density: 1000.0,
		flow_velocity: Vec3::new(1.5, 0.0, 0.0),
		linear_drag: 2.2,
		angular_drag: 1.8,
		layer_mask: u32::MAX,
		bounds: Some(Aabb::new(Vec3::new(-95.0, -3.6, 64.0), Vec3::new(95.0, 2.0, 96.0))),
	};

	for (bx, bz) in [(-18.0_f32, 74.0_f32), (-4.0, 78.0), (10.0, 74.0), (26.0, 80.0)] {
		if let Ok(buoy) = world.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(bx, 0.35, bz)),
			shape: Shape::Sphere { radius: 0.7 },
			mass: 440.0,
			filter: world_filter(),
			..Default::default()
		}) {
			prop_styles.insert(buoy, PropStyle::Buoy);
		}
	}

	// Breakable Glass Storefronts & Explosive Red Fuel Barrels (Downtown & Warehouse)
	for (gx, gz) in [(12.0_f32, 16.0_f32), (12.0, 24.0), (-12.0, 18.0)] {
		add_breakable(
			world,
			&mut prop_styles,
			&mut breakable_bodies,
			Pose::from_position(Vec3::new(gx, 1.6, gz)).position,
			Shape::Box {
				half_extents: Vec3::new(0.14, 1.6, 2.6),
			},
			16.0,
			BreakableKind::GlassStorefront,
			PropStyle::GlassWall,
		);
	}
	for (fx, fz) in [
		(10.5_f32, 20.0_f32),
		(14.5, 11.5),
		(-11.0, 23.0),
		(48.0, -30.0),
		(54.0, -36.0),
		(-18.0, 2.0),
	] {
		add_breakable(
			world,
			&mut prop_styles,
			&mut breakable_bodies,
			Vec3::new(fx, 0.65, fz),
			Shape::Cylinder {
				radius: 0.45,
				half_height: 0.65,
			},
			18.0,
			BreakableKind::FuelBarrel,
			PropStyle::FuelBarrel,
		);
	}
	for (cx, cz) in [(18.0_f32, 9.0_f32), (20.0, 9.0), (46.0, -24.0), (50.0, -24.0)] {
		add_breakable(
			world,
			&mut prop_styles,
			&mut breakable_bodies,
			Vec3::new(cx, 0.45, cz),
			Shape::Box {
				half_extents: Vec3::splat(0.45),
			},
			10.0,
			BreakableKind::Crate,
			PropStyle::Crate,
		);
	}

	// 3 Drivable Vehicles parked around the city
	let vehicles = vec![
		spawn_city_car(
			world,
			&mut prop_styles,
			Pose::from_position(Vec3::new(-4.5, 1.0, 5.5)),
			CarStyle::SportsCoupe,
		),
		spawn_city_car(
			world,
			&mut prop_styles,
			Pose::new(Vec3::new(26.0, 1.0, -5.5), Quat::from_rotation_y(std::f32::consts::PI)),
			CarStyle::PoliceSuv,
		),
		spawn_city_car(
			world,
			&mut prop_styles,
			Pose::new(Vec3::new(-28.0, 1.0, 42.0), Quat::from_rotation_y(0.4)),
			CarStyle::GoldMuscle,
		),
	];

	// NPCs: 1 Patron (mission giver), 4 Enemy Guards (Warehouse Alley), 4 Pedestrians
	let npcs = vec![
		spawn_npc(
			world,
			&mut prop_styles,
			0,
			NpcRole::Patron,
			Vec3::new(8.5, 0.0, 12.0),
			-2.4,
		),
		spawn_npc(
			world,
			&mut prop_styles,
			1,
			NpcRole::EnemyGuard,
			Vec3::new(50.0, 0.0, -28.0),
			2.5,
		),
		spawn_npc(
			world,
			&mut prop_styles,
			2,
			NpcRole::EnemyGuard,
			Vec3::new(55.0, 0.0, -33.0),
			2.8,
		),
		spawn_npc(
			world,
			&mut prop_styles,
			3,
			NpcRole::EnemyGuard,
			Vec3::new(50.0, 0.0, -39.0),
			2.2,
		),
		spawn_npc(
			world,
			&mut prop_styles,
			4,
			NpcRole::EnemyGuard,
			Vec3::new(58.0, 0.0, -36.0),
			3.0,
		),
		spawn_npc(
			world,
			&mut prop_styles,
			5,
			NpcRole::Pedestrian,
			Vec3::new(14.0, 0.0, 8.5),
			0.0,
		),
		spawn_npc(
			world,
			&mut prop_styles,
			6,
			NpcRole::Pedestrian,
			Vec3::new(-10.0, 0.0, 12.0),
			1.5,
		),
		spawn_npc(
			world,
			&mut prop_styles,
			7,
			NpcRole::Pedestrian,
			Vec3::new(10.0, 0.0, -10.0),
			3.1,
		),
		spawn_npc(
			world,
			&mut prop_styles,
			8,
			NpcRole::Pedestrian,
			Vec3::new(-12.0, 0.0, -12.0),
			0.7,
		),
	];

	// On-foot player capsule collider (kept synced so city vehicles/debris collide cleanly)
	let player_spawn = Vec3::new(0.0, 1.0, 12.0);
	let player_body = world
		.create_body(BodyDesc {
			pose: Pose::from_position(player_spawn),
			shape: Shape::Capsule {
				radius: 0.35,
				height: 1.0,
			},
			body_type: BodyType::Kinematic,
			filter: CollisionFilter {
				layer: PLAYER_LAYER,
				mask: u32::MAX,
			},
			..Default::default()
		})
		.expect("player capsule creation should succeed");
	prop_styles.insert(player_body, PropStyle::PlayerBody);

	CityData {
		player_body,
		player_spawn,
		vehicles,
		npcs,
		breakable_bodies,
		prop_styles,
		road_quads,
		road_stripes,
		water_fluid,
		world_bounds: (Vec3::new(-95.0, 0.0, -95.0), Vec3::new(95.0, 0.0, 95.0)),
	}
}
