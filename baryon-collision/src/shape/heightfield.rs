use super::{is_convex_dihedral, Triangle, ACTIVE_EDGE_01, ACTIVE_EDGE_12, ACTIVE_EDGE_20};
use crate::aabb::Aabb;
use baryon_core::try_normalize_vec3;
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Grid-sampled heightfield terrain shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeightfieldData {
    width_samples: usize,
    length_samples: usize,
    cell_size: f32,
    heights: Vec<f32>,
    bounds: Aabb,
    centered: bool,
}

impl HeightfieldData {
    #[must_use]
    pub fn new(
        nx: usize,
        nz: usize,
        cell_size: f32,
        mut heights: Vec<f32>,
        centered: bool,
    ) -> Self {
        let width_samples = nx.max(2);
        let length_samples = nz.max(2);
        let cell_size = if cell_size.is_finite() && cell_size > 1e-4 {
            cell_size
        } else {
            1.0
        };
        let required = width_samples * length_samples;
        if heights.len() < required {
            heights.resize(required, 0.0);
        }
        for h in &mut heights {
            if !h.is_finite() {
                *h = 0.0;
            }
        }

        let mut min_h = 1e10_f32;
        let mut max_h = -1e10_f32;
        for &h in &heights {
            min_h = min_h.min(h);
            max_h = max_h.max(h);
        }
        if min_h > max_h {
            min_h = 0.0;
            max_h = 0.0;
        }

        let total_w = (width_samples - 1) as f32 * cell_size;
        let total_l = (length_samples - 1) as f32 * cell_size;
        let bounds = if centered {
            let hw = total_w * 0.5;
            let hl = total_l * 0.5;
            Aabb::new(Vec3::new(-hw, min_h, -hl), Vec3::new(hw, max_h, hl))
        } else {
            Aabb::new(Vec3::new(0.0, min_h, 0.0), Vec3::new(total_w, max_h, total_l))
        };

        Self {
            width_samples,
            length_samples,
            cell_size,
            heights,
            bounds,
            centered,
        }
    }

    #[inline]
    #[must_use]
    pub fn bounds(&self) -> Aabb {
        self.bounds
    }

    #[inline]
    #[must_use]
    pub fn width_samples(&self) -> usize {
        self.width_samples
    }

    #[inline]
    #[must_use]
    pub fn length_samples(&self) -> usize {
        self.length_samples
    }

    #[inline]
    #[must_use]
    pub fn cell_size(&self) -> f32 {
        self.cell_size
    }

    #[inline]
    #[must_use]
    pub fn is_centered(&self) -> bool {
        self.centered
    }

    #[inline]
    #[must_use]
    pub fn get_height(&self, x: usize, z: usize) -> f32 {
        let cx = x.min(self.width_samples - 1);
        let cz = z.min(self.length_samples - 1);
        self.heights[cz * self.width_samples + cx]
    }

    #[inline]
    #[must_use]
    pub fn get_vertex(&self, x: usize, z: usize) -> Vec3 {
        let h = self.get_height(x, z);
        let total_w = (self.width_samples - 1) as f32 * self.cell_size;
        let total_l = (self.length_samples - 1) as f32 * self.cell_size;
        let mut vx = x as f32 * self.cell_size;
        let mut vz = z as f32 * self.cell_size;
        if self.centered {
            vx -= total_w * 0.5;
            vz -= total_l * 0.5;
        }
        Vec3::new(vx, h, vz)
    }

    pub fn query_triangles(&self, target_aabb: &Aabb, mut callback: impl FnMut(&Triangle)) {
        self.query_triangles_with_edges(target_aabb, |tri, _| callback(tri));
    }

    pub fn query_triangles_with_edges(
        &self,
        target_aabb: &Aabb,
        mut callback: impl FnMut(&Triangle, u8),
    ) {
        if !self.bounds.intersects(target_aabb) {
            return;
        }
        let total_w = (self.width_samples - 1) as f32 * self.cell_size;
        let total_l = (self.length_samples - 1) as f32 * self.cell_size;
        let offset_x = if self.centered { total_w * 0.5 } else { 0.0 };
        let offset_z = if self.centered { total_l * 0.5 } else { 0.0 };

        let max_i = (self.width_samples - 2) as isize;
        let max_j = (self.length_samples - 2) as isize;

        let i0 = (((target_aabb.min.x + offset_x) / self.cell_size).floor() as isize).clamp(0, max_i)
            as usize;
        let i1 = (((target_aabb.max.x + offset_x) / self.cell_size).floor() as isize).clamp(0, max_i)
            as usize;
        let j0 = (((target_aabb.min.z + offset_z) / self.cell_size).floor() as isize).clamp(0, max_j)
            as usize;
        let j1 = (((target_aabb.max.z + offset_z) / self.cell_size).floor() as isize).clamp(0, max_j)
            as usize;

        let cell_normals = |ci: usize, cj: usize| -> (Option<Vec3>, Option<Vec3>) {
            let v00 = self.get_vertex(ci, cj);
            let v10 = self.get_vertex(ci + 1, cj);
            let v01 = self.get_vertex(ci, cj + 1);
            let v11 = self.get_vertex(ci + 1, cj + 1);
            let n1 = try_normalize_vec3((v01 - v00).cross(v11 - v00));
            let n2 = try_normalize_vec3((v11 - v00).cross(v10 - v00));
            (n1, n2)
        };

        for j in j0..=j1 {
            for i in i0..=i1 {
                let p00 = self.get_vertex(i, j);
                let p10 = self.get_vertex(i + 1, j);
                let p01 = self.get_vertex(i, j + 1);
                let p11 = self.get_vertex(i + 1, j + 1);

                let tri1 = Triangle::new(p00, p01, p11);
                let tri2 = Triangle::new(p00, p11, p10);
                let n1_opt = try_normalize_vec3((p01 - p00).cross(p11 - p00));
                let n2_opt = try_normalize_vec3((p11 - p00).cross(p10 - p00));

                if target_aabb.intersects(&tri1.bounds()) {
                    let mut mask = 0u8;
                    if let Some(n1) = n1_opt {
                        // Edge 01: p00 -> p01 (shared with cell (i-1, j) tri2)
                        if i == 0
                            || cell_normals(i - 1, j)
                                .1
                                .is_none_or(|na| is_convex_dihedral(p00, p01, n1, na))
                        {
                            mask |= ACTIVE_EDGE_01;
                        }
                        // Edge 12: p01 -> p11 (shared with cell (i, j+1) tri2)
                        if j + 1 >= self.length_samples - 1
                            || cell_normals(i, j + 1)
                                .1
                                .is_none_or(|na| is_convex_dihedral(p01, p11, n1, na))
                        {
                            mask |= ACTIVE_EDGE_12;
                        }
                        // Edge 20: p11 -> p00 (diagonal shared with tri2 in same cell)
                        if n2_opt.is_none_or(|na| is_convex_dihedral(p11, p00, n1, na)) {
                            mask |= ACTIVE_EDGE_20;
                        }
                    }
                    callback(&tri1, mask);
                }

                if target_aabb.intersects(&tri2.bounds()) {
                    let mut mask = 0u8;
                    if let Some(n2) = n2_opt {
                        // Edge 01: p00 -> p11 (diagonal shared with tri1)
                        if n1_opt.is_none_or(|na| is_convex_dihedral(p00, p11, n2, na)) {
                            mask |= ACTIVE_EDGE_01;
                        }
                        // Edge 12: p11 -> p10 (shared with cell (i+1, j) tri1)
                        if i + 1 >= self.width_samples - 1
                            || cell_normals(i + 1, j)
                                .0
                                .is_none_or(|na| is_convex_dihedral(p11, p10, n2, na))
                        {
                            mask |= ACTIVE_EDGE_12;
                        }
                        // Edge 20: p10 -> p00 (shared with cell (i, j-1) tri1)
                        if j == 0
                            || cell_normals(i, j - 1)
                                .0
                                .is_none_or(|na| is_convex_dihedral(p10, p00, n2, na))
                        {
                            mask |= ACTIVE_EDGE_20;
                        }
                    }
                    callback(&tri2, mask);
                }
            }
        }
    }
}
