// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Baryon: safe (`#![forbid(unsafe_code)]`), deterministic 3D rigid-body physics engine.
//!
//! All math primitives are exposed under [`math`], simulation handles and core value types
//! under [`handles`], shapes and collision queries under [`collision`], and world stepping,
//! body/joint descriptors, and hooks under [`world`].

#![forbid(unsafe_code)]

pub use baryon_math as math;

/// Core simulation handles, value types, flags, settings, constants, and errors.
pub mod handles {
	pub use baryon_core::{
		BodyFlags, BodyHandle, BodyPairKey, BodyState, BodyType, CollisionFilter, JointHandle, Linkage, LockAxis,
		MassProps, Material, Motion, PhysicsConstants, PhysicsError, SimFlags, SimulationSettings,
	};
}

/// Collision shapes, BVH structures, narrowphase primitives, manifolds, spatial query hits, and events.
pub mod collision {
	pub use baryon_collision::{
		ACTIVE_EDGE_01, ACTIVE_EDGE_12, ACTIVE_EDGE_20, ACTIVE_EDGES_ALL, ClosestPointHit, ClippedManifoldQuery,
		CollisionInfo, CompoundChild, ContactManifold, ContactPoint, DepenetrationHit, DepenetrationResult, DynamicBvh,
		HeightfieldData, MAX_SUPPORTING_FACE_VERTS, NarrowPhase, RaycastHit, Shape, Simplex, SliceGeometryLimits,
		SlicePiece, SliceShapesResult, StaticMeshData, SubmergedVolume, SupportingFace, SweepHit, Triangle,
		VoronoiPattern, compute_submerged_volume, compute_submerged_volume_local, fracture_shape,
		generate_voronoi_sites, make_surface_contact, slice_shape, slice_shape_planes,
	};
	pub use baryon_dynamics::{CollisionEvent, ContactImpulseEvent, JointBreakEvent};
}

/// Simulation world, descriptors, scoped mutable guards, contact hooks, and snapshots.
pub mod world {
	#[cfg(feature = "serde")]
	pub use baryon_dynamics::WorldSnapshot;
	pub use baryon_dynamics::{
		AntiRollBarDesc, BodyDesc, BodyMut, BodyRecord, BodyView, BuoyancyFluid, BuoyancySample, CharacterContact,
		CharacterControllerConfig, CharacterMoveResult, ColliderState, ContactFilter, ContactFilterContext,
		ContactModify, ContactModifyContext, ExplosionDesc, FieldRegion, ForceFalloff, FractureOptions, FracturePiece,
		FractureResult, GravityZoneDesc, GroundState, Joint, JointCommon, JointDesc, JointKind, JointKindDesc, JointMut,
		KinematicCharacterController, PhysicsWorld, QueryFilter, RadialForceFieldDesc, RaycastVehicle,
		RaycastVehicleDesc, SliceJointPolicy, SliceOptions, SliceResult, SolverProfile, StepProfile, TireModel,
		VehicleControl, WheelCastMode, WheelDesc, WheelState, WindFieldDesc,
	};
}

#[cfg(feature = "serde")]
pub use baryon_dynamics::WorldSnapshot;
pub use collision::{
	ClosestPointHit, CollisionEvent, ContactImpulseEvent, DepenetrationHit, DepenetrationResult, JointBreakEvent,
	Shape, SliceGeometryLimits, SlicePiece, SliceShapesResult, SubmergedVolume, VoronoiPattern,
};
pub use handles::{
	BodyHandle, BodyType, CollisionFilter, JointHandle, LockAxis, PhysicsConstants, PhysicsError, SimulationSettings,
};
pub use world::{
	AntiRollBarDesc, BodyDesc, BodyMut, BodyView, BuoyancyFluid, BuoyancySample, CharacterContact,
	CharacterControllerConfig, CharacterMoveResult, ExplosionDesc, FieldRegion, ForceFalloff, FractureOptions,
	FracturePiece, FractureResult, GravityZoneDesc, GroundState, JointDesc, JointKind, JointKindDesc, JointMut,
	KinematicCharacterController, PhysicsWorld, QueryFilter, RadialForceFieldDesc, RaycastVehicle, RaycastVehicleDesc,
	SliceJointPolicy, SliceOptions, SliceResult, SolverProfile, StepProfile, TireModel, VehicleControl, WheelCastMode,
	WheelDesc, WheelState, WindFieldDesc,
};
