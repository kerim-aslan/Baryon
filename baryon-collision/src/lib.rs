#![forbid(unsafe_code)]

pub mod aabb;
pub mod bvh;
pub mod manifold;
pub mod narrowphase;
pub mod ray;
pub mod shape;
pub mod sweep;

pub use aabb::Aabb;
pub use bvh::DynamicBvh;
pub use manifold::{CollisionEvent, ContactManifold, ContactPoint};
pub use narrowphase::{make_surface_contact, CollisionInfo, NarrowPhase, Simplex};
pub use ray::{Ray, RaycastHit};
pub use shape::{
    CompoundChild, HeightfieldData, Shape, StaticMeshData, SupportingFace, Triangle,
    ACTIVE_EDGES_ALL, ACTIVE_EDGE_01, ACTIVE_EDGE_12, ACTIVE_EDGE_20, MAX_SUPPORTING_FACE_VERTS,
};
pub use sweep::SweepHit;
