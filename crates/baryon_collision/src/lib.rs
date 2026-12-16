// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Collision shapes, dynamic/static bounding volume hierarchies, narrowphase
//! contact generation, contact manifolds, and spatial queries for Baryon.

#![forbid(unsafe_code)]
#![feature(likely_unlikely)]

/// Exact submerged volume and center-of-buoyancy queries for convex and compound shapes.
pub mod buoyancy;
/// Dynamic AVL-balanced AABB tree for broadphase and spatial queries.
pub mod bvh;
/// Deterministic 3D Voronoi and multi-plane convex polyhedron fracture.
pub mod fracture;
/// Persistent 4-point contact manifolds and warm-start impulse inheritance.
pub mod manifold;
/// Narrowphase collision detection, GJK/EPA, SAT/clipping, raycast, overlap, and sweep.
pub mod narrowphase;
/// Spatial query hit structures (`RaycastHit`, `SweepHit`).
pub mod query;
/// Collision shape definitions, inertia tensors, meshes, heightfields, and compounds.
pub mod shape;
/// Deterministic 3D convex polyhedron plane slicing with exact volumetric mass properties.
pub mod slicing;

pub use buoyancy::{SubmergedVolume, compute_submerged_volume, compute_submerged_volume_local};
pub use bvh::{DynamicBvh, PreparedRay};
pub use manifold::{ContactManifold, ContactPoint};
pub use narrowphase::{ClippedManifoldQuery, CollisionInfo, NarrowPhase, Simplex, make_surface_contact};
pub use query::{ClosestPointHit, DepenetrationHit, DepenetrationResult, RaycastHit, SweepHit};
pub use shape::{
	ACTIVE_EDGE_01, ACTIVE_EDGE_12, ACTIVE_EDGE_20, ACTIVE_EDGES_ALL, CompoundChild, ConvexHullData, HeightfieldData,
	MAX_SUPPORTING_FACE_VERTS, Shape, StaticMeshData, SupportingFace, Triangle,
};
pub use fracture::{VoronoiPattern, fracture_shape, generate_voronoi_sites, slice_shape_planes};
pub use slicing::{SliceGeometryLimits, SlicePiece, SliceShapesResult, slice_shape};
