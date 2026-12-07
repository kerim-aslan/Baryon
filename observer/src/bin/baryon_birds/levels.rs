// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use baryon::math::{Pose, Vec3};
use baryon::{BodyDesc, BodyHandle, BodyType, JointDesc, PhysicsWorld, Shape};
use std::collections::HashMap;

pub const SLING_POS: Vec3 = Vec3::new(-14.0, 2.8, 0.0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BirdKind {
	Red,
	Yellow,
	BlackBomb,
}

impl BirdKind {
	#[must_use]
	pub const fn label(self) -> &'static str {
		match self {
			Self::Red => "Red (Heavy)",
			Self::Yellow => "Yellow (Turbo)",
			Self::BlackBomb => "Bomb (Explosive)",
		}
	}

	#[must_use]
	pub const fn rgba(self) -> [u8; 4] {
		match self {
			Self::Red => [232, 54, 54, 255],
			Self::Yellow => [245, 206, 48, 255],
			Self::BlackBomb => [42, 44, 52, 255],
		}
	}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockMaterial {
	Ground,
	Wood,
	Glass,
	Stone,
	Tnt,
	Pig,
	Bird(BirdKind),
	Shard,
}

impl BlockMaterial {
	#[must_use]
	pub const fn rgba(self) -> [u8; 4] {
		match self {
			Self::Ground => [72, 138, 66, 255],
			Self::Wood => [186, 124, 62, 255],
			Self::Glass => [138, 218, 245, 210],
			Self::Stone => [128, 134, 144, 255],
			Self::Tnt => [214, 58, 42, 255],
			Self::Pig => [102, 204, 68, 255],
			Self::Bird(b) => b.rgba(),
			Self::Shard => [160, 226, 250, 195],
		}
	}

	#[must_use]
	pub const fn max_hp(self) -> f32 {
		match self {
			Self::Glass => 18.0,
			Self::Wood => 48.0,
			Self::Stone => 115.0,
			Self::Tnt => 12.0,
			Self::Pig => 16.0,
			Self::Ground | Self::Bird(_) | Self::Shard => f32::INFINITY,
		}
	}
}

#[derive(Debug, Clone, Copy)]
pub struct BodyMeta {
	pub material: BlockMaterial,
	pub hp: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LevelKind {
	WoodTower,
	IceFortress,
	TwinTnt,
	StonePyramid,
	DominoBridge,
	HangingWreckingBall,
	MegaCitadel,
}

impl LevelKind {
	pub const ALL: [Self; 7] = [
		Self::WoodTower,
		Self::IceFortress,
		Self::TwinTnt,
		Self::StonePyramid,
		Self::DominoBridge,
		Self::HangingWreckingBall,
		Self::MegaCitadel,
	];

	#[must_use]
	pub const fn bird_queue(self) -> &'static [BirdKind] {
		match self {
			Self::WoodTower => &[BirdKind::Red, BirdKind::Yellow, BirdKind::Red, BirdKind::BlackBomb],
			Self::IceFortress => &[BirdKind::Yellow, BirdKind::Yellow, BirdKind::Red, BirdKind::BlackBomb],
			Self::TwinTnt => &[BirdKind::Red, BirdKind::BlackBomb, BirdKind::Yellow, BirdKind::BlackBomb],
			Self::StonePyramid => &[BirdKind::BlackBomb, BirdKind::Yellow, BirdKind::BlackBomb, BirdKind::Red],
			Self::DominoBridge => &[BirdKind::Yellow, BirdKind::Red, BirdKind::Yellow, BirdKind::BlackBomb],
			Self::HangingWreckingBall => &[BirdKind::Red, BirdKind::Yellow, BirdKind::BlackBomb, BirdKind::Red],
			Self::MegaCitadel => &[
				BirdKind::Yellow,
				BirdKind::BlackBomb,
				BirdKind::Red,
				BirdKind::BlackBomb,
				BirdKind::Yellow,
			],
		}
	}
}

fn spawn_block(
	world: &mut PhysicsWorld,
	meta: &mut HashMap<BodyHandle, BodyMeta>,
	pos: Vec3,
	half: Vec3,
	mat: BlockMaterial,
) {
	let density = match mat {
		BlockMaterial::Glass => 1.1,
		BlockMaterial::Wood => 1.6,
		BlockMaterial::Stone => 3.2,
		BlockMaterial::Tnt => 1.4,
		_ => 1.5,
	};
	let vol = (half.x * 2.0) * (half.y * 2.0) * (half.z * 2.0);
	let mass = (vol * density).max(0.4);
	if let Ok(h) = world.create_body(BodyDesc {
		pose: Pose::from_position(pos),
		shape: Shape::Box { half_extents: half },
		mass,
		friction: 0.55,
		restitution: 0.08,
		..Default::default()
	}) {
		meta.insert(
			h,
			BodyMeta {
				material: mat,
				hp: mat.max_hp(),
			},
		);
	}
}

fn spawn_pig(world: &mut PhysicsWorld, meta: &mut HashMap<BodyHandle, BodyMeta>, pos: Vec3, radius: f32) {
	if let Ok(h) = world.create_body(BodyDesc {
		pose: Pose::from_position(pos),
		shape: Shape::Sphere { radius },
		mass: 1.5,
		friction: 0.45,
		restitution: 0.25,
		..Default::default()
	}) {
		meta.insert(
			h,
			BodyMeta {
				material: BlockMaterial::Pig,
				hp: BlockMaterial::Pig.max_hp(),
			},
		);
	}
}

pub fn build_level(world: &mut PhysicsWorld, level: LevelKind) -> HashMap<BodyHandle, BodyMeta> {
	let mut meta = HashMap::new();

	if let Ok(floor) = world.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(50.0, 0.5, 18.0),
		},
		body_type: BodyType::Static,
		friction: 0.7,
		restitution: 0.1,
		..Default::default()
	}) {
		meta.insert(
			floor,
			BodyMeta {
				material: BlockMaterial::Ground,
				hp: f32::INFINITY,
			},
		);
	}

	match level {
		LevelKind::WoodTower => {
			let x0 = 10.0_f32;
			for z_off in [-1.5_f32, 1.5_f32] {
				spawn_block(
					world,
					&mut meta,
					Vec3::new(x0 - 1.2, 1.0, z_off),
					Vec3::new(0.22, 1.0, 0.35),
					BlockMaterial::Wood,
				);
				spawn_block(
					world,
					&mut meta,
					Vec3::new(x0 + 1.2, 1.0, z_off),
					Vec3::new(0.22, 1.0, 0.35),
					BlockMaterial::Wood,
				);
				spawn_block(
					world,
					&mut meta,
					Vec3::new(x0, 2.2, z_off),
					Vec3::new(1.6, 0.20, 0.45),
					BlockMaterial::Wood,
				);
			}
			spawn_pig(world, &mut meta, Vec3::new(x0, 0.55, 0.0), 0.52);
			spawn_block(
				world,
				&mut meta,
				Vec3::new(x0 - 0.9, 3.2, 0.0),
				Vec3::new(0.20, 0.8, 0.40),
				BlockMaterial::Glass,
			);
			spawn_block(
				world,
				&mut meta,
				Vec3::new(x0 + 0.9, 3.2, 0.0),
				Vec3::new(0.20, 0.8, 0.40),
				BlockMaterial::Glass,
			);
			spawn_block(
				world,
				&mut meta,
				Vec3::new(x0, 4.2, 0.0),
				Vec3::new(1.3, 0.18, 0.50),
				BlockMaterial::Wood,
			);
			spawn_pig(world, &mut meta, Vec3::new(x0, 2.95, 0.0), 0.48);
			spawn_pig(world, &mut meta, Vec3::new(x0 + 3.4, 0.55, 0.0), 0.52);
		}
		LevelKind::IceFortress => {
			let x0 = 10.5_f32;
			for i in 0..3 {
				let x = (i as f32).mul_add(2.4, x0);
				spawn_block(
					world,
					&mut meta,
					Vec3::new(x, 1.1, -0.9),
					Vec3::new(0.22, 1.1, 0.25),
					BlockMaterial::Glass,
				);
				spawn_block(
					world,
					&mut meta,
					Vec3::new(x, 1.1, 0.9),
					Vec3::new(0.22, 1.1, 0.25),
					BlockMaterial::Glass,
				);
				spawn_block(
					world,
					&mut meta,
					Vec3::new(x, 2.4, 0.0),
					Vec3::new(0.85, 0.18, 1.2),
					BlockMaterial::Wood,
				);
				spawn_pig(world, &mut meta, Vec3::new(x, 0.55, 0.0), 0.48);
			}
			spawn_block(
				world,
				&mut meta,
				Vec3::new(x0 + 2.4, 3.3, 0.0),
				Vec3::new(0.25, 0.7, 0.8),
				BlockMaterial::Glass,
			);
			spawn_pig(world, &mut meta, Vec3::new(x0 + 2.4, 4.5, 0.0), 0.50);
		}
		LevelKind::TwinTnt => {
			for (tx, mat) in [(8.5_f32, BlockMaterial::Wood), (14.5_f32, BlockMaterial::Stone)] {
				spawn_block(
					world,
					&mut meta,
					Vec3::new(tx - 1.0, 1.0, 0.0),
					Vec3::new(0.25, 1.0, 0.65),
					mat,
				);
				spawn_block(
					world,
					&mut meta,
					Vec3::new(tx + 1.0, 1.0, 0.0),
					Vec3::new(0.25, 1.0, 0.65),
					mat,
				);
				spawn_block(
					world,
					&mut meta,
					Vec3::new(tx, 2.2, 0.0),
					Vec3::new(1.4, 0.20, 0.75),
					mat,
				);
				spawn_pig(world, &mut meta, Vec3::new(tx, 2.95, 0.0), 0.52);
			}
			spawn_block(
				world,
				&mut meta,
				Vec3::new(11.5, 0.55, 0.0),
				Vec3::splat(0.55),
				BlockMaterial::Tnt,
			);
			spawn_pig(world, &mut meta, Vec3::new(8.5, 0.52, 0.0), 0.48);
			spawn_pig(world, &mut meta, Vec3::new(14.5, 0.52, 0.0), 0.48);
		}
		LevelKind::StonePyramid => {
			let x0 = 11.0_f32;
			for i in 0..4 {
				let z = ((i as f32) - 1.5) * 1.15;
				spawn_block(
					world,
					&mut meta,
					Vec3::new(x0, 0.55, z),
					Vec3::new(0.55, 0.55, 0.45),
					BlockMaterial::Stone,
				);
			}
			spawn_block(
				world,
				&mut meta,
				Vec3::new(x0 + 1.3, 0.55, 0.0),
				Vec3::splat(0.50),
				BlockMaterial::Tnt,
			);
			for i in 0..3 {
				let z = ((i as f32) - 1.0) * 1.15;
				spawn_block(
					world,
					&mut meta,
					Vec3::new(x0, 1.68, z),
					Vec3::new(0.50, 0.55, 0.45),
					BlockMaterial::Wood,
				);
			}
			spawn_pig(world, &mut meta, Vec3::new(x0, 2.75, -0.8), 0.48);
			spawn_pig(world, &mut meta, Vec3::new(x0, 2.75, 0.8), 0.48);
			spawn_pig(world, &mut meta, Vec3::new(x0 + 2.6, 0.55, 0.0), 0.55);
		}
		LevelKind::DominoBridge => {
			// Tall domino pillars leading into a glass cage with TNT & pigs
			for i in 0..6 {
				let x = (i as f32).mul_add(1.85, 5.5);
				spawn_block(
					world,
					&mut meta,
					Vec3::new(x, 1.9, 0.0),
					Vec3::new(0.24, 1.9, 0.85),
					BlockMaterial::Wood,
				);
			}
			let end_x = 17.5_f32;
			spawn_block(
				world,
				&mut meta,
				Vec3::new(end_x, 0.55, 0.0),
				Vec3::splat(0.55),
				BlockMaterial::Tnt,
			);
			spawn_pig(world, &mut meta, Vec3::new(end_x + 1.6, 0.55, -0.9), 0.52);
			spawn_pig(world, &mut meta, Vec3::new(end_x + 1.6, 0.55, 0.9), 0.52);
			spawn_pig(world, &mut meta, Vec3::new(end_x, 1.65, 0.0), 0.48);
		}
		LevelKind::HangingWreckingBall => {
			// Suspended stone pendulum hanging above a glass & wood shelter
			let anchor_pos = Vec3::new(10.5, 9.0, 0.0);
			if let Ok(anchor) = world.create_body(BodyDesc {
				pose: Pose::from_position(anchor_pos),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.35),
				},
				body_type: BodyType::Static,
				..Default::default()
			}) {
				meta.insert(
					anchor,
					BodyMeta {
						material: BlockMaterial::Stone,
						hp: f32::INFINITY,
					},
				);
				if let Ok(ball) = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(7.2, 5.2, 0.0)),
					shape: Shape::Sphere { radius: 0.95 },
					mass: 18.0,
					restitution: 0.2,
					..Default::default()
				}) {
					meta.insert(
						ball,
						BodyMeta {
							material: BlockMaterial::Stone,
							hp: f32::INFINITY,
						},
					);
					let _ = world.create_joint(JointDesc::rope(anchor, ball, 5.1));
				}
			}

			let tx = 12.0_f32;
			spawn_block(
				world,
				&mut meta,
				Vec3::new(tx, 1.1, -1.2),
				Vec3::new(0.25, 1.1, 0.35),
				BlockMaterial::Glass,
			);
			spawn_block(
				world,
				&mut meta,
				Vec3::new(tx, 1.1, 1.2),
				Vec3::new(0.25, 1.1, 0.35),
				BlockMaterial::Glass,
			);
			spawn_block(
				world,
				&mut meta,
				Vec3::new(tx, 2.4, 0.0),
				Vec3::new(0.8, 0.20, 1.6),
				BlockMaterial::Wood,
			);
			spawn_pig(world, &mut meta, Vec3::new(tx, 0.55, 0.0), 0.52);
			spawn_pig(world, &mut meta, Vec3::new(tx + 1.8, 0.55, 0.0), 0.52);
			spawn_pig(world, &mut meta, Vec3::new(tx, 3.15, 0.0), 0.50);
		}
		LevelKind::MegaCitadel => {
			let x0 = 11.5_f32;
			for z in [-2.2_f32, 0.0, 2.2] {
				spawn_block(
					world,
					&mut meta,
					Vec3::new(x0 - 1.5, 1.0, z),
					Vec3::new(0.28, 1.0, 0.40),
					BlockMaterial::Stone,
				);
				spawn_block(
					world,
					&mut meta,
					Vec3::new(x0 + 1.5, 1.0, z),
					Vec3::new(0.28, 1.0, 0.40),
					BlockMaterial::Stone,
				);
				spawn_block(
					world,
					&mut meta,
					Vec3::new(x0, 2.2, z),
					Vec3::new(1.85, 0.22, 0.50),
					BlockMaterial::Wood,
				);
			}
			spawn_block(
				world,
				&mut meta,
				Vec3::new(x0, 0.55, -1.1),
				Vec3::splat(0.50),
				BlockMaterial::Tnt,
			);
			spawn_block(
				world,
				&mut meta,
				Vec3::new(x0, 0.55, 1.1),
				Vec3::splat(0.50),
				BlockMaterial::Tnt,
			);
			spawn_pig(world, &mut meta, Vec3::new(x0, 0.55, 0.0), 0.52);
			spawn_pig(world, &mut meta, Vec3::new(x0, 2.95, -1.8), 0.48);
			spawn_pig(world, &mut meta, Vec3::new(x0, 2.95, 1.8), 0.48);

			// Upper glass penthouse
			spawn_block(
				world,
				&mut meta,
				Vec3::new(x0, 3.3, -0.7),
				Vec3::new(0.25, 0.85, 0.25),
				BlockMaterial::Glass,
			);
			spawn_block(
				world,
				&mut meta,
				Vec3::new(x0, 3.3, 0.7),
				Vec3::new(0.25, 0.85, 0.25),
				BlockMaterial::Glass,
			);
			spawn_block(
				world,
				&mut meta,
				Vec3::new(x0, 4.35, 0.0),
				Vec3::new(0.9, 0.18, 1.1),
				BlockMaterial::Wood,
			);
			spawn_pig(world, &mut meta, Vec3::new(x0, 3.0, 0.0), 0.50);
			spawn_pig(world, &mut meta, Vec3::new(x0 + 3.2, 0.55, 0.0), 0.52);
		}
	}

	meta
}
