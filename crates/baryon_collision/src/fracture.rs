// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Deterministic 3D Voronoi and multi-plane convex polyhedron fracture.

use crate::shape::{CompoundChild, Shape};
use crate::slicing::{
	CompoundSliceEntry, HalfspaceClipResult, Polyhedron, SliceGeometryLimits, SlicePiece, assemble_compound_piece,
	clip_polyhedron_halfspace, finalize_poly_piece, polyhedron_aabb, polyhedron_contains_point, polyhedron_face_planes,
	polyhedron_min_thickness, shape_to_polyhedron,
};
use baryon_math::{Plane, Pose, Vec3, try_normalize_vec3};
use core::f32::consts::TAU;

/// Site-generation pattern for [`fracture_shape`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VoronoiPattern {
	/// Uniformly distributed sites inside the shape volume.
	Uniform {
		/// Target number of Voronoi cells (`>= 2`).
		cell_count: usize,
		/// Deterministic PRNG seed.
		seed: u64,
	},
	/// Sites clustered more densely near a local-space `impact_point`.
	ImpactClustered {
		/// Impact location in the shape's local coordinate frame.
		impact_point: Vec3,
		/// Target number of Voronoi cells (`>= 2`).
		cell_count: usize,
		/// Radial clustering exponent (`>= 0`, higher values concentrate shards closer to `impact_point`).
		concentration: f32,
		/// Deterministic PRNG seed.
		seed: u64,
	},
	/// Caller-supplied Voronoi seed sites in the shape's local coordinate frame.
	Custom(Vec<Vec3>),
}

/// Deterministic SplitMix64 PRNG for cross-platform reproducible Voronoi site sampling.
struct SplitMix64 {
	state: u64,
}

impl SplitMix64 {
	#[inline]
	const fn new(seed: u64) -> Self {
		Self {
			state: seed ^ 0x9E37_79B9_7F4A_7C15,
		}
	}

	#[inline]
	fn next_u64(&mut self) -> u64 {
		self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
		let mut z = self.state;
		z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
		z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
		z ^ (z >> 31)
	}

	#[inline]
	fn next_f32(&mut self) -> f32 {
		// Use upper 24 bits for uniform [0, 1) float32 mantissa precision.
		((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
	}
}

fn push_shape_polyhedra(shape: &Shape, pose: Pose, out: &mut Vec<Polyhedron>) {
	match shape {
		Shape::Compound(children) => {
			for child in children.iter() {
				let combined = Pose::new(
					pose.transform_point(child.local_pose.position),
					(pose.orientation * child.local_pose.orientation).normalize(),
				);
				push_shape_polyhedra(&child.shape, combined, out);
			}
		}
		_ => {
			if let Some(mut poly) = shape_to_polyhedron(shape) {
				if pose != Pose::IDENTITY {
					for v in &mut poly.vertices {
						*v = pose.transform_point(*v);
					}
				}
				out.push(poly);
			}
		}
	}
}

fn polyhedron_centroid(poly: &Polyhedron) -> Vec3 {
	if poly.vertices.is_empty() {
		return Vec3::ZERO;
	}
	let mut sum = Vec3::ZERO;
	for &v in &poly.vertices {
		sum += v;
	}
	sum / (poly.vertices.len() as f32)
}

fn is_unique_site(sites: &[Vec3], candidate: Vec3, tol_sq: f32) -> bool {
	!sites.iter().any(|&s| (s - candidate).length_squared() <= tol_sq)
}

fn sanitize_limits(limits: SliceGeometryLimits) -> (f32, f32) {
	let min_vol = if limits.min_volume.is_finite() {
		limits.min_volume.max(1e-9)
	} else {
		1e-5
	};
	let min_thick = if limits.min_thickness.is_finite() {
		limits.min_thickness.max(1e-6)
	} else {
		1e-3
	};
	(min_vol, min_thick)
}

/// Generates deterministic local-space Voronoi seed sites for `shape` according to `pattern`.
///
/// Returns an empty vector if `shape` is non-volumetric (`StaticMesh`, `Heightfield`, `Triangle`),
/// if fewer than 2 valid sites can be produced, or if `pattern` parameters are invalid.
#[must_use]
pub fn generate_voronoi_sites(shape: &Shape, pattern: &VoronoiPattern) -> Vec<Vec3> {
	let mut polys = Vec::new();
	push_shape_polyhedra(shape, Pose::IDENTITY, &mut polys);
	if polys.is_empty() {
		return Vec::new();
	}

	let mut min_v = Vec3::splat(f32::INFINITY);
	let mut max_v = Vec3::splat(f32::NEG_INFINITY);
	for poly in &polys {
		let (pmin, pmax) = polyhedron_aabb(poly);
		min_v = min_v.min(pmin);
		max_v = max_v.max(pmax);
	}
	let extent = max_v - min_v;
	let scale = extent.max_element();
	if !scale.is_finite() || scale <= 1e-6 {
		return Vec::new();
	}
	let dedup_tol = (scale * 1e-4).max(1e-4);
	let dedup_tol_sq = dedup_tol * dedup_tol;

	let planes_list: Vec<Vec<(Vec3, f32)>> = polys.iter().map(polyhedron_face_planes).collect();
	let centroids: Vec<Vec3> = polys.iter().map(polyhedron_centroid).collect();
	let is_inside = |p: Vec3| -> bool { planes_list.iter().any(|pl| polyhedron_contains_point(pl, p)) };

	match pattern {
		VoronoiPattern::Custom(raw) => {
			let mut sites = Vec::with_capacity(raw.len());
			for &p in raw {
				if p.is_finite() && is_unique_site(&sites, p, dedup_tol_sq) {
					sites.push(p);
				}
			}
			sites
		}
		&VoronoiPattern::Uniform { cell_count, seed } => {
			if cell_count < 2 {
				return Vec::new();
			}
			let mut rng = SplitMix64::new(seed);
			let mut sites = Vec::with_capacity(cell_count);

			for i in 0..cell_count {
				let mut placed = false;
				for _ in 0..32 {
					let cand = Vec3::new(
						min_v.x + extent.x * rng.next_f32(),
						min_v.y + extent.y * rng.next_f32(),
						min_v.z + extent.z * rng.next_f32(),
					);
					if is_inside(cand) && is_unique_site(&sites, cand, dedup_tol_sq) {
						sites.push(cand);
						placed = true;
						break;
					}
				}
				if !placed {
					let poly_idx = i % polys.len();
					let poly = &polys[poly_idx];
					let center = centroids[poly_idx];
					for _ in 0..8 {
						let v_idx = (rng.next_u64() as usize) % poly.vertices.len();
						let t = 0.1 + 0.8 * rng.next_f32();
						let cand = center.lerp(poly.vertices[v_idx], t);
						if is_unique_site(&sites, cand, dedup_tol_sq) {
							sites.push(cand);
							break;
						}
					}
				}
			}
			sites
		}
		&VoronoiPattern::ImpactClustered {
			impact_point,
			cell_count,
			concentration,
			seed,
		} => {
			if cell_count < 2 || !impact_point.is_finite() || !concentration.is_finite() || concentration < 0.0 {
				return Vec::new();
			}

			let mut max_radius_sq = 0.0_f32;
			for ix in 0..2 {
				for iy in 0..2 {
					for iz in 0..2 {
						let corner = Vec3::new(
							if ix == 0 { min_v.x } else { max_v.x },
							if iy == 0 { min_v.y } else { max_v.y },
							if iz == 0 { min_v.z } else { max_v.z },
						);
						max_radius_sq = max_radius_sq.max((corner - impact_point).length_squared());
					}
				}
			}
			let max_radius = max_radius_sq.sqrt().max(scale * 0.5);
			let exp = 1.0 + concentration.clamp(0.0, 12.0);
			let mut rng = SplitMix64::new(seed);
			let mut sites = Vec::with_capacity(cell_count);

			for i in 0..cell_count {
				let mut placed = false;
				for _ in 0..32 {
					let z = 2.0 * rng.next_f32() - 1.0;
					let phi = TAU * rng.next_f32();
					let r_xy = (1.0 - z * z).max(0.0).sqrt();
					let (s, c) = phi.sin_cos();
					let dir = Vec3::new(r_xy * c, z, r_xy * s);
					let r = max_radius * rng.next_f32().powf(exp);
					let cand = impact_point + dir * r;
					if is_inside(cand) && is_unique_site(&sites, cand, dedup_tol_sq) {
						sites.push(cand);
						placed = true;
						break;
					}
				}
				if !placed {
					let poly_idx = i % polys.len();
					let poly = &polys[poly_idx];
					let center = centroids[poly_idx];
					let anchor = if is_inside(impact_point) { impact_point } else { center };
					for _ in 0..8 {
						let v_idx = (rng.next_u64() as usize) % poly.vertices.len();
						let target = center.lerp(poly.vertices[v_idx], 0.85 * rng.next_f32());
						let t = rng.next_f32().powf(exp);
						let cand = anchor.lerp(target, t);
						if is_inside(cand) && is_unique_site(&sites, cand, dedup_tol_sq) {
							sites.push(cand);
							break;
						}
					}
				}
			}
			sites
		}
	}
}

fn clip_poly_for_voronoi_cell(base: &Polyhedron, cell_idx: usize, sites: &[Vec3]) -> Option<Polyhedron> {
	let s_i = sites[cell_idx];
	let mut neighbors: Vec<(f32, usize)> = Vec::with_capacity(sites.len().saturating_sub(1));
	for (j, &s_j) in sites.iter().enumerate() {
		if j != cell_idx {
			neighbors.push(((s_j - s_i).length_squared(), j));
		}
	}
	neighbors.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

	let mut cell = base.clone();
	for &(_, j) in &neighbors {
		let s_j = sites[j];
		let Some(normal) = try_normalize_vec3(s_j - s_i) else {
			continue;
		};
		let midpoint = (s_i + s_j) * 0.5;
		let Some(bisector) = Plane::try_from_point_normal(midpoint, normal) else {
			continue;
		};
		match clip_polyhedron_halfspace(&cell, bisector) {
			HalfspaceClipResult::Unchanged => {}
			HalfspaceClipResult::Empty => return None,
			HalfspaceClipResult::Clipped(clipped) => {
				cell = clipped;
			}
		}
	}
	Some(cell)
}

/// Fractures `shape` into convex Voronoi shards in `shape`'s local coordinate frame.
///
/// All bisector plane cuts are executed sequentially on an internal polyhedron representation
/// before constructing final `Shape::ConvexHull` pieces and volumetric mass properties.
///
/// Returns an empty vector if `shape` is non-volumetric (`StaticMesh`, `Heightfield`, `Triangle`),
/// if fewer than 2 valid Voronoi sites are produced, or if no valid shards meet `limits`.
#[must_use]
pub fn fracture_shape(shape: &Shape, pattern: &VoronoiPattern, limits: SliceGeometryLimits) -> Vec<SlicePiece> {
	let (min_vol, min_thick) = sanitize_limits(limits);
	let sites = generate_voronoi_sites(shape, pattern);
	if sites.len() < 2 {
		return Vec::new();
	}

	match shape {
		Shape::StaticMesh(_) | Shape::Heightfield(_) | Shape::Triangle(_) => Vec::new(),
		Shape::Compound(_) => {
			let mut polys = Vec::new();
			push_shape_polyhedra(shape, Pose::IDENTITY, &mut polys);
			if polys.is_empty() {
				return Vec::new();
			}
			let mut pieces = Vec::new();
			for i in 0..sites.len() {
				let mut entries: Vec<CompoundSliceEntry> = Vec::new();
				for base_poly in &polys {
					let Some(cell) = clip_poly_for_voronoi_cell(base_poly, i, &sites) else {
						continue;
					};
					if polyhedron_min_thickness(&cell) < min_thick * 0.5 {
						continue;
					}
					if let Some(sub) = finalize_poly_piece(&cell, min_vol * 0.25) {
						entries.push((
							CompoundChild::new(sub.shape, Pose::from_position(sub.local_offset)),
							sub.volume,
							sub.unit_inertia,
							sub.mesh_vertices,
							sub.mesh_indices,
						));
					}
				}
				if !entries.is_empty()
					&& let Some(piece) = assemble_compound_piece(entries, min_vol)
				{
					pieces.push(piece);
				}
			}
			pieces
		}
		_ => {
			let Some(base_poly) = shape_to_polyhedron(shape) else {
				return Vec::new();
			};
			let mut pieces = Vec::with_capacity(sites.len());
			for i in 0..sites.len() {
				let Some(cell) = clip_poly_for_voronoi_cell(&base_poly, i, &sites) else {
					continue;
				};
				if polyhedron_min_thickness(&cell) < min_thick {
					continue;
				}
				if let Some(piece) = finalize_poly_piece(&cell, min_vol) {
					pieces.push(piece);
				}
			}
			pieces
		}
	}
}

/// Sequentially slices `shape` by every plane in `local_planes`, returning all surviving convex shards.
///
/// Cuts are applied directly on the internal polyhedron representation and finalized once after
/// all planes have been processed.
///
/// Returns an empty vector if `shape` is non-volumetric, `local_planes` contains no valid planes,
/// or no surviving pieces satisfy `limits`.
#[must_use]
pub fn slice_shape_planes(shape: &Shape, local_planes: &[Plane], limits: SliceGeometryLimits) -> Vec<SlicePiece> {
	let (min_vol, min_thick) = sanitize_limits(limits);
	let mut planes = Vec::with_capacity(local_planes.len());
	for &p in local_planes {
		if let Some(normal) = try_normalize_vec3(p.normal)
			&& p.distance.is_finite()
		{
			planes.push(Plane {
				normal,
				distance: p.distance,
			});
		}
	}
	if planes.is_empty() {
		return Vec::new();
	}

	match shape {
		Shape::StaticMesh(_) | Shape::Heightfield(_) | Shape::Triangle(_) => Vec::new(),
		Shape::Compound(_) => {
			let mut polys = Vec::new();
			push_shape_polyhedra(shape, Pose::IDENTITY, &mut polys);
			if polys.is_empty() {
				return Vec::new();
			}
			let mut active_groups: Vec<Vec<Polyhedron>> = vec![polys];
			for plane in planes {
				let flipped = Plane {
					normal: -plane.normal,
					distance: -plane.distance,
				};
				let mut next_groups = Vec::with_capacity(active_groups.len() * 2);
				for group in active_groups {
					let mut neg_group = Vec::new();
					let mut pos_group = Vec::new();
					for poly in group {
						match clip_polyhedron_halfspace(&poly, plane) {
							HalfspaceClipResult::Unchanged => neg_group.push(poly.clone()),
							HalfspaceClipResult::Clipped(c) => neg_group.push(c),
							HalfspaceClipResult::Empty => {}
						}
						match clip_polyhedron_halfspace(&poly, flipped) {
							HalfspaceClipResult::Unchanged => pos_group.push(poly),
							HalfspaceClipResult::Clipped(c) => pos_group.push(c),
							HalfspaceClipResult::Empty => {}
						}
					}
					if !neg_group.is_empty() {
						next_groups.push(neg_group);
					}
					if !pos_group.is_empty() {
						next_groups.push(pos_group);
					}
				}
				active_groups = next_groups;
				if active_groups.is_empty() {
					break;
				}
			}

			let mut pieces = Vec::with_capacity(active_groups.len());
			for group in active_groups {
				let mut entries: Vec<CompoundSliceEntry> = Vec::with_capacity(group.len());
				for poly in group {
					if polyhedron_min_thickness(&poly) < min_thick * 0.5 {
						continue;
					}
					if let Some(sub) = finalize_poly_piece(&poly, min_vol * 0.25) {
						entries.push((
							CompoundChild::new(sub.shape, Pose::from_position(sub.local_offset)),
							sub.volume,
							sub.unit_inertia,
							sub.mesh_vertices,
							sub.mesh_indices,
						));
					}
				}
				if !entries.is_empty()
					&& let Some(piece) = assemble_compound_piece(entries, min_vol)
				{
					pieces.push(piece);
				}
			}
			pieces
		}
		_ => {
			let Some(base_poly) = shape_to_polyhedron(shape) else {
				return Vec::new();
			};
			let mut active = vec![base_poly];
			for plane in planes {
				let flipped = Plane {
					normal: -plane.normal,
					distance: -plane.distance,
				};
				let mut next_active = Vec::with_capacity(active.len() * 2);
				for poly in active {
					match clip_polyhedron_halfspace(&poly, plane) {
						HalfspaceClipResult::Unchanged => next_active.push(poly.clone()),
						HalfspaceClipResult::Clipped(c) => next_active.push(c),
						HalfspaceClipResult::Empty => {}
					}
					match clip_polyhedron_halfspace(&poly, flipped) {
						HalfspaceClipResult::Unchanged => next_active.push(poly),
						HalfspaceClipResult::Clipped(c) => next_active.push(c),
						HalfspaceClipResult::Empty => {}
					}
				}
				active = next_active;
				if active.is_empty() {
					break;
				}
			}

			let mut pieces = Vec::with_capacity(active.len());
			for poly in active {
				if polyhedron_min_thickness(&poly) < min_thick {
					continue;
				}
				if let Some(piece) = finalize_poly_piece(&poly, min_vol) {
					pieces.push(piece);
				}
			}
			pieces
		}
	}
}
