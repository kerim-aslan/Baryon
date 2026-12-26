// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-dependency deterministic 3D math library for the Baryon physics engine.

#![forbid(unsafe_code)]
#![cfg_attr(portable_simd_gate, feature(portable_simd))]

mod aabb;
pub mod hint;
mod lanes;
mod mat3;
mod mat4;
mod plane;
mod pose;
mod quat;
mod ray;
mod safe;
mod simd;
mod vec2;
mod vec3;
mod vec4;

pub use aabb::Aabb;
pub use mat3::{DMat3, Mat3, Mat3A, SymMat3};
pub use mat4::Mat4;
pub use plane::Plane;
pub use pose::Pose;
pub use quat::{DQuat, Quat};
pub use ray::Ray;
pub use safe::{
	fma, fma_f64, integrate_quat_delta, orthonormal_basis, safe_div_vec3, solve_sym3, try_inverse_mat3,
	try_normalize_quat, try_normalize_vec3,
};
pub use simd::{F32x4, F32x8, Mask32x4, Mask32x8, Vec3x4, Vec3x8};
pub use vec2::Vec2;
pub use vec3::{DVec3, Vec3, Vec3A};
pub use vec4::Vec4;
