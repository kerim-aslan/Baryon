// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Rigid-body dynamics, constraint solving, CCD, islands, sleeping, and spatial queries for Baryon.

#![forbid(unsafe_code)]

mod body;
mod collision_system;
mod events;
mod hierarchy;
mod integrator;
mod island;
mod joint;
mod scratch;
#[cfg(feature = "serde")]
mod snapshot;
mod solver;
mod storage;
mod world;

pub use body::{BodyDesc, BodyRecord, BodyView, ColliderState};
pub use events::{CollisionEvent, ContactImpulseEvent, JointBreakEvent};
pub use joint::{Joint, JointCommon, JointDesc, JointKind, JointKindDesc};
#[cfg(feature = "serde")]
pub use snapshot::WorldSnapshot;
pub use world::{
	AntiRollBarDesc, BodyMut, BuoyancyFluid, BuoyancySample, CharacterContact, CharacterControllerConfig,
	CharacterMoveResult, ContactFilter, ContactFilterContext, ContactModify, ContactModifyContext, ExplosionDesc,
	FieldRegion, ForceFalloff, FractureOptions, FracturePiece, FractureResult, GravityZoneDesc, GroundState, JointMut,
	KinematicCharacterController, PhysicsWorld, QueryFilter, RadialForceFieldDesc, RaycastVehicle, RaycastVehicleDesc,
	SliceJointPolicy, SliceOptions, SliceResult, SolverProfile, StepProfile, TireModel, VehicleControl, WheelCastMode,
	WheelDesc, WheelState, WindFieldDesc,
};

const _: () = {
	const fn assert_send_sync<T: Send + Sync>() {}
	assert_send_sync::<PhysicsWorld>();
};
