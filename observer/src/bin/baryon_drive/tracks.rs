// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use baryon::collision::HeightfieldData;
use baryon::math::{Aabb, Plane, Pose, Quat, Vec3};
use baryon::{
	AntiRollBarDesc, BodyDesc, BodyHandle, BodyType, BuoyancyFluid, CollisionFilter, FieldRegion, GravityZoneDesc,
	JointDesc, PhysicsWorld, RaycastVehicle, RaycastVehicleDesc, Shape, TireModel, WheelCastMode, WindFieldDesc,
};
use std::collections::BTreeMap;
use std::f32::consts::TAU;
use std::sync::Arc;

pub const WORLD_LAYER: u32 = 1 << 0;
pub const PLAYER_LAYER: u32 = 1 << 1;
pub const PROJECTILE_LAYER: u32 = 1 << 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrackKind {
	#[default]
	ChaosArena,
	NeonCircuit,
	StuntArena,
	CanyonHills,
}

impl TrackKind {
	pub const ALL: [Self; 4] = [Self::ChaosArena, Self::NeonCircuit, Self::StuntArena, Self::CanyonHills];

	#[must_use]
	pub const fn name(self) -> &'static str {
		match self {
			Self::ChaosArena => "Baryon Chaos Arena — Destruction & Physics",
			Self::NeonCircuit => "Neon Circuit — Time Trial & Drift",
			Self::StuntArena => "Stunt Arena — Ramps, Seesaw & Ice",
			Self::CanyonHills => "Canyon Hills — Offroad Rally",
		}
	}

	#[must_use]
	pub const fn short_name(self) -> &'static str {
		match self {
			Self::ChaosArena => "Chaos Arena",
			Self::NeonCircuit => "Neon Circuit",
			Self::StuntArena => "Stunt Arena",
			Self::CanyonHills => "Canyon Hills",
		}
	}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakableKind {
	Glass,
	Concrete,
	CoreMonolith,
}

#[derive(Debug, Clone, Copy)]
pub struct Checkpoint {
	pub position: Vec3,
	pub forward: Vec3,
	pub half_width: f32,
	pub height: f32,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropStyle {
	Ground,
	BarrierRed,
	BarrierWhite,
	Ramp,
	Crate,
	Seesaw,
	Ice,
	Terrain,
	PlayerChassis,
	GlassWall,
	ConcreteWall,
	CoreMonolith,
	GlassShard,
	ConcreteShard,
	GoldShard,
	Cannonball,
	WreckingBall,
	Buoy,
}

#[derive(Debug, Clone, Default)]
pub struct ArenaZones {
	pub water_fluid: Option<BuoyancyFluid>,
	pub zero_g_zone: Option<GravityZoneDesc>,
	pub wind_zone: Option<WindFieldDesc>,
	pub vortex_center: Option<Vec3>,
	pub visual_zones: Vec<(Pose, Vec3, [u8; 3])>,
}

pub struct TrackData {
	pub vehicle: RaycastVehicle,
	pub spawn_pose: Pose,
	pub checkpoints: Vec<Checkpoint>,
	pub road_quads: Vec<RoadQuad>,
	pub road_stripes: Vec<RoadStripe>,
	pub prop_styles: BTreeMap<BodyHandle, PropStyle>,
	pub breakable_bodies: BTreeMap<BodyHandle, BreakableKind>,
	pub zones: ArenaZones,
	pub world_bounds: (Vec3, Vec3),
}

fn world_filter() -> CollisionFilter {
	CollisionFilter {
		layer: WORLD_LAYER,
		mask: u32::MAX,
	}
}

fn spawn_player_car(world: &mut PhysicsWorld, pose: Pose, cast_mode: WheelCastMode) -> RaycastVehicle {
	let chassis = world
		.create_body(BodyDesc {
			pose,
			shape: Shape::Box {
				half_extents: Vec3::new(2.05, 0.36, 0.92),
			},
			mass: 1280.0,
			friction: 0.35,
			restitution: 0.05,
			linear_damping: 0.015,
			angular_damping: 0.04,
			filter: CollisionFilter {
				layer: PLAYER_LAYER,
				mask: u32::MAX,
			},
			..Default::default()
		})
		.expect("player chassis creation should succeed");

	let mut desc = RaycastVehicleDesc::four_wheel_car(chassis);
	desc.max_engine_force = 14_500.0;
	desc.max_reverse_force = 7_000.0;
	desc.max_brake_force = 18_000.0;
	desc.max_handbrake_force = 12_000.0;
	desc.max_speed = 52.0;
	desc.aero_drag = 0.28;
	desc.aero_downforce = 0.45;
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
		rolling_resistance: 0.012,
		handbrake_lateral_grip_scale: 0.28,
	};
	for w in &mut desc.wheels {
		w.roll_influence = 0.55;
		w.tire = tire;
		w.cast_mode = cast_mode;
	}
	RaycastVehicle::new(desc).expect("player vehicle descriptor should be valid")
}

fn yaw_for_forward(fwd_xz: Vec3) -> Quat {
	let flat = Vec3::new(fwd_xz.x, 0.0, fwd_xz.z).normalize_or_zero();
	if flat.length_squared() < 1e-6 {
		return Quat::IDENTITY;
	}
	let yaw = (-flat.z).atan2(flat.x);
	Quat::from_rotation_y(yaw)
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
		.expect("static track box should succeed");
	prop_styles.insert(h, style);
	h
}

fn add_dynamic_crate(
	world: &mut PhysicsWorld,
	prop_styles: &mut BTreeMap<BodyHandle, PropStyle>,
	pos: Vec3,
	half_extent: f32,
	mass: f32,
) {
	if let Ok(h) = world.create_body(BodyDesc {
		pose: Pose::from_position(pos),
		shape: Shape::Box {
			half_extents: Vec3::splat(half_extent),
		},
		mass,
		friction: 0.55,
		restitution: 0.1,
		filter: world_filter(),
		..Default::default()
	}) {
		prop_styles.insert(h, PropStyle::Crate);
	}
}

#[allow(clippy::too_many_arguments)]
fn add_breakable_box(
	world: &mut PhysicsWorld,
	prop_styles: &mut BTreeMap<BodyHandle, PropStyle>,
	breakable_bodies: &mut BTreeMap<BodyHandle, BreakableKind>,
	pose: Pose,
	half_extents: Vec3,
	mass: f32,
	kind: BreakableKind,
	style: PropStyle,
) {
	if let Ok(h) = world.create_body(BodyDesc {
		pose,
		shape: Shape::Box { half_extents },
		mass,
		friction: 0.5,
		restitution: 0.1,
		filter: world_filter(),
		..Default::default()
	}) {
		prop_styles.insert(h, style);
		breakable_bodies.insert(h, kind);
	}
}

fn neon_circuit_point(t: f32) -> Vec3 {
	let x = (10.0_f32).mul_add((2.0 * t).sin(), 68.0 * t.cos());
	let z = (6.0_f32).mul_add((2.0 * t).cos(), 44.0 * t.sin());
	Vec3::new(x, 0.0, z)
}

fn canyon_height(wx: f32, wz: f32) -> f32 {
	(wz * 0.075).cos().mul_add(1.3, (wx * 0.065).sin() * 1.6)
}

pub fn load_track(world: &mut PhysicsWorld, kind: TrackKind, cast_mode: WheelCastMode) -> TrackData {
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
	let mut checkpoints = Vec::new();
	let mut zones = ArenaZones::default();

	match kind {
		TrackKind::ChaosArena => {
			// Split floor around the buoyancy splash lagoon (z in [18, 46], x in [-10, 44])
			// so water has a real 3.8 m deep basin.
			add_static_box(
				world,
				&mut prop_styles,
				Pose::from_position(Vec3::new(0.0, -0.5, -42.0)),
				Vec3::new(105.0, 0.5, 60.0),
				0.88,
				PropStyle::Ground,
			);
			add_static_box(
				world,
				&mut prop_styles,
				Pose::from_position(Vec3::new(0.0, -0.5, 75.5)),
				Vec3::new(105.0, 0.5, 29.5),
				0.88,
				PropStyle::Ground,
			);
			add_static_box(
				world,
				&mut prop_styles,
				Pose::from_position(Vec3::new(-57.5, -0.5, 32.0)),
				Vec3::new(47.5, 0.5, 14.0),
				0.88,
				PropStyle::Ground,
			);
			add_static_box(
				world,
				&mut prop_styles,
				Pose::from_position(Vec3::new(74.5, -0.5, 32.0)),
				Vec3::new(30.5, 0.5, 14.0),
				0.88,
				PropStyle::Ground,
			);
			// Lagoon basin floor at y = -3.8
			add_static_box(
				world,
				&mut prop_styles,
				Pose::from_position(Vec3::new(17.0, -4.3, 32.0)),
				Vec3::new(28.0, 0.5, 15.0),
				0.7,
				PropStyle::Ground,
			);

			// Outer perimeter walls
			for (pos, he) in [
				(Vec3::new(0.0, 1.5, -98.0), Vec3::new(100.0, 1.5, 1.0)),
				(Vec3::new(0.0, 1.5, 98.0), Vec3::new(100.0, 1.5, 1.0)),
				(Vec3::new(-98.0, 1.5, 0.0), Vec3::new(1.0, 1.5, 100.0)),
				(Vec3::new(98.0, 1.5, 0.0), Vec3::new(1.0, 1.5, 100.0)),
			] {
				add_static_box(
					world,
					&mut prop_styles,
					Pose::from_position(pos),
					he,
					0.35,
					PropStyle::BarrierRed,
				);
			}

			// Visual demolition runway
			road_quads.push(RoadQuad {
				corners: [
					Vec3::new(-40.0, 0.015, -6.5),
					Vec3::new(-40.0, 0.015, 6.5),
					Vec3::new(72.0, 0.015, 6.5),
					Vec3::new(72.0, 0.015, -6.5),
				],
				color: [42, 46, 58],
			});
			for x in (-36..70).step_by(6) {
				road_stripes.push(RoadStripe {
					a: Vec3::new(x as f32, 0.025, 0.0),
					b: Vec3::new((x + 3) as f32, 0.025, 0.0),
					color: [240, 195, 70],
				});
			}

			// 1) Demolition Runway: 3 Voronoi Glass Walls + Gold Core Monolith + Concrete Tower
			for gx in [-4.0_f32, 14.0, 34.0] {
				add_breakable_box(
					world,
					&mut prop_styles,
					&mut breakable_bodies,
					Pose::from_position(Vec3::new(gx, 1.8, 0.0)),
					Vec3::new(0.14, 1.8, 3.8),
					18.0,
					BreakableKind::Glass,
					PropStyle::GlassWall,
				);
			}
			add_breakable_box(
				world,
				&mut prop_styles,
				&mut breakable_bodies,
				Pose::from_position(Vec3::new(24.0, 2.2, 0.0)),
				Vec3::new(0.75, 2.2, 0.75),
				35.0,
				BreakableKind::CoreMonolith,
				PropStyle::CoreMonolith,
			);
			for row in 0..4 {
				let cols = 3 - (row / 2);
				for col in 0..cols {
					let z = ((cols - 1) as f32).mul_add(-0.5, col as f32) * 2.1;
					let y = (row as f32).mul_add(1.42, 0.72);
					add_breakable_box(
						world,
						&mut prop_styles,
						&mut breakable_bodies,
						Pose::from_position(Vec3::new(48.0, y, z)),
						Vec3::new(0.7, 0.7, 0.95),
						28.0,
						BreakableKind::Concrete,
						PropStyle::ConcreteWall,
					);
				}
			}

			// 2) Swinging Wrecking Ball at x = 62, z = 0
			if let Ok(gantry) = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(62.0, 11.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.45),
				},
				body_type: BodyType::Static,
				filter: world_filter(),
				..Default::default()
			}) {
				prop_styles.insert(gantry, PropStyle::BarrierWhite);
				let mut prev = gantry;
				for i in 0..5 {
					let is_ball = i == 4;
					let pos = Vec3::new(62.0, (i as f32 + 1.0).mul_add(-1.55, 11.5), 0.0);
					let shape = if is_ball {
						Shape::Sphere { radius: 1.35 }
					} else {
						Shape::Box {
							half_extents: Vec3::new(0.18, 0.65, 0.18),
						}
					};
					if let Ok(link) = world.create_body(BodyDesc {
						pose: Pose::from_position(pos),
						shape,
						mass: if is_ball { 160.0 } else { 4.0 },
						linear_velocity: if is_ball { Vec3::new(0.0, 0.0, 9.5) } else { Vec3::ZERO },
						linear_damping: 0.005,
						angular_damping: 0.01,
						filter: world_filter(),
						..Default::default()
					}) {
						prop_styles.insert(
							link,
							if is_ball {
								PropStyle::WreckingBall
							} else {
								PropStyle::BarrierWhite
							},
						);
						let mut jd = JointDesc::ball_socket(prev, link);
						jd.local_anchor_a = Vec3::new(0.0, -0.75, 0.0);
						jd.local_anchor_b = Vec3::new(0.0, if is_ball { 1.3 } else { 0.75 }, 0.0);
						let _ = world.create_joint(jd);
						prev = link;
					}
				}
			}

			// 3) Zero-G Mega Jump Zone (z = -28)
			add_static_box(
				world,
				&mut prop_styles,
				Pose::new(Vec3::new(8.0, 0.85, -28.0), Quat::from_rotation_z(0.24)),
				Vec3::new(4.5, 0.25, 4.2),
				0.88,
				PropStyle::Ramp,
			);
			let zero_g_center = Vec3::new(28.0, 5.5, -28.0);
			let zero_g_he = Vec3::new(16.0, 5.5, 9.0);
			zones.zero_g_zone = Some(GravityZoneDesc {
				region: FieldRegion::Box {
					center: zero_g_center,
					half_extents: zero_g_he,
					orientation: Quat::IDENTITY,
				},
				acceleration: Vec3::new(0.0, -1.8, 0.0),
				override_world_gravity: true,
				layer_mask: u32::MAX,
			});
			zones
				.visual_zones
				.push((Pose::from_position(zero_g_center), zero_g_he, [160, 105, 255]));
			add_breakable_box(
				world,
				&mut prop_styles,
				&mut breakable_bodies,
				Pose::from_position(Vec3::new(26.0, 4.0, -28.0)),
				Vec3::new(0.14, 1.8, 3.6),
				14.0,
				BreakableKind::Glass,
				PropStyle::GlassWall,
			);
			for i in 0..4 {
				add_dynamic_crate(
					world,
					&mut prop_styles,
					Vec3::new((i as f32).mul_add(3.5, 20.0), 3.6, ((i % 2) as f32).mul_add(3.0, -26.5)),
					0.55,
					8.0,
				);
			}

			// 4) Buoyancy Splash Lagoon (z = +32)
			add_static_box(
				world,
				&mut prop_styles,
				Pose::new(Vec3::new(-13.5, 0.65, 32.0), Quat::from_rotation_z(0.20)),
				Vec3::new(3.8, 0.22, 4.5),
				0.88,
				PropStyle::Ramp,
			);
			let water_bounds = Aabb::new(Vec3::new(-10.0, -3.6, 18.0), Vec3::new(44.0, 2.0, 46.0));
			zones.water_fluid = Some(BuoyancyFluid {
				surface: Plane {
					normal: Vec3::Y,
					distance: 0.0,
				},
				density: 1000.0,
				flow_velocity: Vec3::new(2.2, 0.0, 0.0),
				linear_drag: 2.2,
				angular_drag: 1.8,
				layer_mask: u32::MAX,
				bounds: Some(water_bounds),
			});
			zones.visual_zones.push((
				Pose::from_position(Vec3::new(17.0, -0.02, 32.0)),
				Vec3::new(27.0, 0.04, 14.0),
				[65, 195, 245],
			));
			for (bx, bz) in [(6.0_f32, 26.0_f32), (16.0, 35.0), (28.0, 29.0), (34.0, 37.0)] {
				if let Ok(buoy) = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(bx, 0.3, bz)),
					shape: Shape::Sphere { radius: 0.65 },
					mass: 420.0,
					filter: world_filter(),
					..Default::default()
				}) {
					prop_styles.insert(buoy, PropStyle::Buoy);
				}
			}
			for bx in [10.0_f32, 22.0] {
				if let Ok(plank) = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(bx, 0.25, 32.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(1.4, 0.25, 0.7),
					},
					mass: 450.0,
					filter: world_filter(),
					..Default::default()
				}) {
					prop_styles.insert(plank, PropStyle::Seesaw);
				}
			}

			// 5) Turbo Wind Tunnel (x = 12, z = 12)
			let wind_center = Vec3::new(12.0, 2.2, 12.0);
			let wind_he = Vec3::new(14.0, 2.2, 4.2);
			zones.wind_zone = Some(WindFieldDesc {
				region: FieldRegion::Box {
					center: wind_center,
					half_extents: wind_he,
					orientation: Quat::IDENTITY,
				},
				velocity: Vec3::new(26.0, 1.0, 0.0),
				drag_coefficient: 1.4,
				turbulence: 2.0,
				time: 0.0,
				layer_mask: u32::MAX,
			});
			zones
				.visual_zones
				.push((Pose::from_position(wind_center), wind_he, [95, 245, 195]));
			for i in 0..4 {
				add_dynamic_crate(
					world,
					&mut prop_styles,
					Vec3::new((i as f32).mul_add(3.0, 2.0), 0.6, 12.0),
					0.45,
					4.5,
				);
			}

			// 6) Gravity Vortex Zone (x = -46, z = 0)
			let vortex_c = Vec3::new(-46.0, 4.5, 0.0);
			zones.vortex_center = Some(vortex_c);
			zones
				.visual_zones
				.push((Pose::from_position(vortex_c), Vec3::new(4.0, 4.0, 4.0), [255, 115, 225]));
			for i in 0..6 {
				let ang = (i as f32 / 6.0) * TAU;
				let px = ang.cos().mul_add(7.5, vortex_c.x);
				let pz = ang.sin().mul_add(7.5, vortex_c.z);
				if i % 2 == 0 {
					add_breakable_box(
						world,
						&mut prop_styles,
						&mut breakable_bodies,
						Pose::from_position(Vec3::new(px, 1.0, pz)),
						Vec3::splat(0.65),
						16.0,
						BreakableKind::Concrete,
						PropStyle::ConcreteWall,
					);
				} else {
					add_dynamic_crate(world, &mut prop_styles, Vec3::new(px, 0.8, pz), 0.5, 9.0);
				}
			}

			checkpoints = vec![
				Checkpoint {
					position: Vec3::new(4.0, 0.0, 0.0),
					forward: Vec3::X,
					half_width: 7.5,
					height: 4.5,
				},
				Checkpoint {
					position: Vec3::new(42.0, 0.0, 0.0),
					forward: Vec3::X,
					half_width: 7.5,
					height: 4.5,
				},
				Checkpoint {
					position: Vec3::new(56.0, 0.0, -24.0),
					forward: Vec3::NEG_X,
					half_width: 7.5,
					height: 4.5,
				},
				Checkpoint {
					position: Vec3::new(22.0, 1.0, -28.0),
					forward: Vec3::NEG_X,
					half_width: 8.0,
					height: 6.0,
				},
				Checkpoint {
					position: Vec3::new(-22.0, 0.0, -14.0),
					forward: Vec3::Z,
					half_width: 7.5,
					height: 4.5,
				},
				Checkpoint {
					position: Vec3::new(-22.0, 0.0, 32.0),
					forward: Vec3::X,
					half_width: 7.5,
					height: 4.5,
				},
				Checkpoint {
					position: Vec3::new(28.0, 0.0, 32.0),
					forward: Vec3::NEG_Z,
					half_width: 8.5,
					height: 4.5,
				},
				Checkpoint {
					position: Vec3::new(14.0, 0.0, 12.0),
					forward: Vec3::NEG_X,
					half_width: 7.5,
					height: 4.5,
				},
			];

			let spawn_pose = Pose::from_position(Vec3::new(-24.0, 1.0, 0.0));
			let vehicle = spawn_player_car(world, spawn_pose, cast_mode);
			prop_styles.insert(vehicle.chassis(), PropStyle::PlayerChassis);

			TrackData {
				vehicle,
				spawn_pose,
				checkpoints,
				road_quads,
				road_stripes,
				prop_styles,
				breakable_bodies,
				zones,
				world_bounds: (Vec3::new(-90.0, 0.0, -90.0), Vec3::new(90.0, 0.0, 90.0)),
			}
		}
		TrackKind::NeonCircuit => {
			add_static_box(
				world,
				&mut prop_styles,
				Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
				Vec3::new(140.0, 0.5, 140.0),
				0.88,
				PropStyle::Ground,
			);

			const SEGMENTS: usize = 48;
			let half_road = 8.5_f32;
			let curb_offset = 9.8_f32;
			let mut centers = Vec::with_capacity(SEGMENTS);
			for i in 0..SEGMENTS {
				let t = (i as f32 / SEGMENTS as f32) * TAU;
				centers.push(neon_circuit_point(t));
			}

			for i in 0..SEGMENTS {
				let p0 = centers[i];
				let p1 = centers[(i + 1) % SEGMENTS];
				let p_prev = centers[(i + SEGMENTS - 1) % SEGMENTS];
				let p_next = centers[(i + 2) % SEGMENTS];

				let fwd0 = (p1 - p_prev).normalize_or_zero();
				let fwd1 = (p_next - p0).normalize_or_zero();
				let right0 = fwd0.cross(Vec3::Y).normalize_or_zero();
				let right1 = fwd1.cross(Vec3::Y).normalize_or_zero();

				let y = 0.015;
				let shade = if i % 2 == 0 { [40, 44, 54] } else { [46, 51, 62] };
				road_quads.push(RoadQuad {
					corners: [
						p0 - right0 * half_road + Vec3::Y * y,
						p0 + right0 * half_road + Vec3::Y * y,
						p1 + right1 * half_road + Vec3::Y * y,
						p1 - right1 * half_road + Vec3::Y * y,
					],
					color: shade,
				});

				if i == 0 {
					for lane in -3..=3 {
						let off = right0 * (lane as f32 * 2.1);
						let col = if lane % 2 == 0 { [245, 248, 255] } else { [25, 28, 36] };
						road_stripes.push(RoadStripe {
							a: p0 + off - fwd0 * 0.7 + Vec3::Y * 0.03,
							b: p0 + off + fwd0 * 0.7 + Vec3::Y * 0.03,
							color: col,
						});
					}
				} else if i % 2 == 0 {
					road_stripes.push(RoadStripe {
						a: p0 + Vec3::Y * 0.025,
						b: (p0 + p1) * 0.5 + Vec3::Y * 0.025,
						color: [220, 228, 240],
					});
				}

				let seg_fwd = (p1 - p0).normalize_or_zero();
				let seg_right = seg_fwd.cross(Vec3::Y).normalize_or_zero();
				let seg_len = (p1 - p0).length();
				let seg_rot = yaw_for_forward(seg_fwd);
				let style = if i % 2 == 0 {
					PropStyle::BarrierRed
				} else {
					PropStyle::BarrierWhite
				};

				for side in [-1.0_f32, 1.0_f32] {
					let mid = (p0 + p1) * 0.5 + seg_right * (side * curb_offset) + Vec3::Y * 0.55;
					add_static_box(
						world,
						&mut prop_styles,
						Pose::new(mid, seg_rot),
						Vec3::new(seg_len * 0.52, 0.55, 0.45),
						0.3,
						style,
					);
				}

				if i % 6 == 3 {
					let cone_pos = (p0 + p1) * 0.5 + seg_right * 5.8 + Vec3::Y * 0.45;
					add_dynamic_crate(world, &mut prop_styles, cone_pos, 0.42, 8.0);
				}
			}

			for k in 0..10 {
				let idx = (4 + k * SEGMENTS / 10) % SEGMENTS;
				let p = centers[idx];
				let p_next = centers[(idx + 1) % SEGMENTS];
				let fwd = (p_next - p).normalize_or_zero();
				checkpoints.push(Checkpoint {
					position: p,
					forward: fwd,
					half_width: 8.2,
					height: 4.5,
				});
			}

			let start_p = centers[0];
			let start_fwd = (centers[1] - centers[SEGMENTS - 1]).normalize_or_zero();
			let spawn_pose = Pose::new(start_p + Vec3::Y * 1.0, yaw_for_forward(start_fwd));
			let vehicle = spawn_player_car(world, spawn_pose, cast_mode);
			prop_styles.insert(vehicle.chassis(), PropStyle::PlayerChassis);

			TrackData {
				vehicle,
				spawn_pose,
				checkpoints,
				road_quads,
				road_stripes,
				prop_styles,
				breakable_bodies,
				zones,
				world_bounds: (Vec3::new(-90.0, 0.0, -65.0), Vec3::new(90.0, 0.0, 65.0)),
			}
		}
		TrackKind::StuntArena => {
			add_static_box(
				world,
				&mut prop_styles,
				Pose::from_position(Vec3::new(15.0, -0.5, 0.0)),
				Vec3::new(95.0, 0.5, 95.0),
				0.85,
				PropStyle::Ground,
			);

			for (pos, he) in [
				(Vec3::new(15.0, 1.0, -88.0), Vec3::new(92.0, 1.0, 0.8)),
				(Vec3::new(15.0, 1.0, 88.0), Vec3::new(92.0, 1.0, 0.8)),
				(Vec3::new(-76.0, 1.0, 0.0), Vec3::new(0.8, 1.0, 88.0)),
				(Vec3::new(106.0, 1.0, 0.0), Vec3::new(0.8, 1.0, 88.0)),
			] {
				add_static_box(
					world,
					&mut prop_styles,
					Pose::from_position(pos),
					he,
					0.3,
					PropStyle::BarrierRed,
				);
			}

			road_quads.push(RoadQuad {
				corners: [
					Vec3::new(-28.0, 0.015, -5.0),
					Vec3::new(-28.0, 0.015, 5.0),
					Vec3::new(82.0, 0.015, 5.0),
					Vec3::new(82.0, 0.015, -5.0),
				],
				color: [42, 46, 56],
			});
			for x in (-20..80).step_by(6) {
				road_stripes.push(RoadStripe {
					a: Vec3::new(x as f32, 0.025, 0.0),
					b: Vec3::new((x + 3) as f32, 0.025, 0.0),
					color: [230, 230, 235],
				});
			}

			for bx in [10.0_f32, 14.5, 19.0, 23.5] {
				add_static_box(
					world,
					&mut prop_styles,
					Pose::from_position(Vec3::new(bx, 0.06, 0.0)),
					Vec3::new(0.32, 0.06, 4.2),
					0.85,
					PropStyle::BarrierWhite,
				);
			}

			for (rx, rz, pitch) in [(36.0_f32, 0.0_f32, 0.21_f32), (36.0, -14.0, 0.28), (58.0, 26.0, -0.25)] {
				add_static_box(
					world,
					&mut prop_styles,
					Pose::new(Vec3::new(rx, 0.65, rz), Quat::from_rotation_z(pitch)),
					Vec3::new(3.8, 0.22, 3.2),
					0.88,
					PropStyle::Ramp,
				);
			}

			for row in 0..4 {
				let count = 4 - row;
				for col in 0..count {
					let y = (row as f32).mul_add(0.96, 0.48);
					let z = ((count - 1) as f32).mul_add(-0.5, col as f32) * 1.05;
					add_dynamic_crate(world, &mut prop_styles, Vec3::new(62.0, y, z), 0.46, 12.0);
				}
			}

			add_static_box(
				world,
				&mut prop_styles,
				Pose::from_position(Vec3::new(16.0, 0.02, -34.0)),
				Vec3::new(18.0, 0.02, 16.0),
				0.06,
				PropStyle::Ice,
			);
			road_quads.push(RoadQuad {
				corners: [
					Vec3::new(-2.0, 0.045, -50.0),
					Vec3::new(-2.0, 0.045, -18.0),
					Vec3::new(34.0, 0.045, -18.0),
					Vec3::new(34.0, 0.045, -50.0),
				],
				color: [145, 205, 238],
			});

			add_static_box(
				world,
				&mut prop_styles,
				Pose::from_position(Vec3::new(22.0, 0.3, 22.0)),
				Vec3::new(0.45, 0.3, 2.5),
				0.7,
				PropStyle::BarrierWhite,
			);
			if let Ok(plank) = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(22.0, 0.78, 22.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(6.5, 0.16, 2.4),
				},
				mass: 480.0,
				friction: 0.85,
				filter: world_filter(),
				..Default::default()
			}) {
				prop_styles.insert(plank, PropStyle::Seesaw);
			}

			checkpoints = vec![
				Checkpoint {
					position: Vec3::new(28.0, 0.0, 0.0),
					forward: Vec3::X,
					half_width: 6.5,
					height: 4.5,
				},
				Checkpoint {
					position: Vec3::new(50.0, 0.0, 0.0),
					forward: Vec3::X,
					half_width: 6.5,
					height: 4.5,
				},
				Checkpoint {
					position: Vec3::new(72.0, 0.0, 14.0),
					forward: Vec3::Z,
					half_width: 6.5,
					height: 4.5,
				},
				Checkpoint {
					position: Vec3::new(36.0, 0.0, 22.0),
					forward: Vec3::NEG_X,
					half_width: 6.5,
					height: 4.5,
				},
				Checkpoint {
					position: Vec3::new(4.0, 0.0, 22.0),
					forward: Vec3::NEG_Z,
					half_width: 6.5,
					height: 4.5,
				},
				Checkpoint {
					position: Vec3::new(16.0, 0.0, -34.0),
					forward: Vec3::X,
					half_width: 7.5,
					height: 4.5,
				},
				Checkpoint {
					position: Vec3::new(42.0, 0.0, -28.0),
					forward: Vec3::NEG_X,
					half_width: 7.0,
					height: 4.5,
				},
				Checkpoint {
					position: Vec3::new(-16.0, 0.0, -8.0),
					forward: Vec3::Z,
					half_width: 6.5,
					height: 4.5,
				},
			];

			let spawn_pose = Pose::from_position(Vec3::new(-8.0, 1.0, 0.0));
			let vehicle = spawn_player_car(world, spawn_pose, cast_mode);
			prop_styles.insert(vehicle.chassis(), PropStyle::PlayerChassis);

			TrackData {
				vehicle,
				spawn_pose,
				checkpoints,
				road_quads,
				road_stripes,
				prop_styles,
				breakable_bodies,
				zones,
				world_bounds: (Vec3::new(-70.0, 0.0, -70.0), Vec3::new(95.0, 0.0, 70.0)),
			}
		}
		TrackKind::CanyonHills => {
			let nx = 29_usize;
			let nz = 29_usize;
			let cell = 4.5_f32;
			let half_span = ((nx - 1) as f32) * cell * 0.5;
			let mut heights = Vec::with_capacity(nx * nz);
			for iz in 0..nz {
				let wz = (iz as f32).mul_add(cell, -half_span);
				for ix in 0..nx {
					let wx = (ix as f32).mul_add(cell, -half_span);
					heights.push(canyon_height(wx, wz));
				}
			}
			let hf = HeightfieldData::new(nx, nz, cell, heights, true);
			if let Ok(th) = world.create_body(BodyDesc {
				pose: Pose::IDENTITY,
				shape: Shape::Heightfield(Arc::new(hf)),
				body_type: BodyType::Static,
				friction: 0.82,
				filter: world_filter(),
				..Default::default()
			}) {
				prop_styles.insert(th, PropStyle::Terrain);
			}

			for (pos, he) in [
				(Vec3::new(0.0, 1.5, -60.0), Vec3::new(62.0, 3.0, 0.9)),
				(Vec3::new(0.0, 1.5, 60.0), Vec3::new(62.0, 3.0, 0.9)),
				(Vec3::new(-60.0, 1.5, 0.0), Vec3::new(0.9, 3.0, 62.0)),
				(Vec3::new(60.0, 1.5, 0.0), Vec3::new(0.9, 3.0, 62.0)),
			] {
				add_static_box(
					world,
					&mut prop_styles,
					Pose::from_position(pos),
					he,
					0.35,
					PropStyle::BarrierRed,
				);
			}

			let loop_pts = [
				Vec3::new(0.0, 0.0, -36.0),
				Vec3::new(28.0, 0.0, -28.0),
				Vec3::new(38.0, 0.0, 0.0),
				Vec3::new(28.0, 0.0, 28.0),
				Vec3::new(0.0, 0.0, 36.0),
				Vec3::new(-28.0, 0.0, 28.0),
				Vec3::new(-38.0, 0.0, 0.0),
				Vec3::new(-28.0, 0.0, -28.0),
			];
			for i in 0..loop_pts.len() {
				let p = loop_pts[i];
				let p_next = loop_pts[(i + 1) % loop_pts.len()];
				let h = canyon_height(p.x, p.z);
				let fwd = (p_next - p).normalize_or_zero();
				checkpoints.push(Checkpoint {
					position: Vec3::new(p.x, h, p.z),
					forward: fwd,
					half_width: 7.5,
					height: 4.5,
				});
				add_dynamic_crate(
					world,
					&mut prop_styles,
					Vec3::new(p.x + 4.0, canyon_height(p.x + 4.0, p.z) + 0.6, p.z),
					0.45,
					10.0,
				);
			}

			let start_x = -14.0_f32;
			let start_z = -36.0_f32;
			let start_y = canyon_height(start_x, start_z) + 1.25;
			let start_fwd = (loop_pts[0] - Vec3::new(start_x, 0.0, start_z)).normalize_or_zero();
			let spawn_pose = Pose::new(Vec3::new(start_x, start_y, start_z), yaw_for_forward(start_fwd));
			let vehicle = spawn_player_car(world, spawn_pose, WheelCastMode::SphereSweep);
			prop_styles.insert(vehicle.chassis(), PropStyle::PlayerChassis);

			TrackData {
				vehicle,
				spawn_pose,
				checkpoints,
				road_quads,
				road_stripes,
				prop_styles,
				breakable_bodies,
				zones,
				world_bounds: (Vec3::new(-62.0, 0.0, -62.0), Vec3::new(62.0, 0.0, 62.0)),
			}
		}
	}
}
