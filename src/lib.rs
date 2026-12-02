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
		ACTIVE_EDGE_01, ACTIVE_EDGE_12, ACTIVE_EDGE_20, ACTIVE_EDGES_ALL, ClippedManifoldQuery, CollisionInfo,
		CompoundChild, ContactManifold, ContactPoint, DynamicBvh, HeightfieldData, MAX_SUPPORTING_FACE_VERTS,
		NarrowPhase, RaycastHit, Shape, Simplex, SliceGeometryLimits, SlicePiece, SliceShapesResult, StaticMeshData,
		SupportingFace, SweepHit, Triangle, make_surface_contact, slice_shape,
	};
	pub use baryon_dynamics::{CollisionEvent, JointBreakEvent};
}

/// Simulation world, descriptors, scoped mutable guards, contact hooks, and snapshots.
pub mod world {
	#[cfg(feature = "serde")]
	pub use baryon_dynamics::WorldSnapshot;
	pub use baryon_dynamics::{
		BodyDesc, BodyMut, BodyRecord, BodyView, ColliderState, ContactFilter, ContactFilterContext, ContactModify,
		ContactModifyContext, Joint, JointCommon, JointDesc, JointKind, JointKindDesc, JointMut, PhysicsWorld,
		SliceJointPolicy, SliceOptions, SliceResult, StepProfile,
	};
}

#[cfg(feature = "serde")]
pub use baryon_dynamics::WorldSnapshot;
pub use collision::{CollisionEvent, JointBreakEvent, Shape, SliceGeometryLimits, SlicePiece, SliceShapesResult};
pub use handles::{
	BodyHandle, BodyType, CollisionFilter, JointHandle, LockAxis, PhysicsConstants, PhysicsError, SimulationSettings,
};
pub use world::{
	BodyDesc, BodyMut, BodyView, JointDesc, JointKind, JointKindDesc, JointMut, PhysicsWorld, SliceJointPolicy,
	SliceOptions, SliceResult, StepProfile,
};
