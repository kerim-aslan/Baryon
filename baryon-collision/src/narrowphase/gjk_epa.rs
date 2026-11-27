use super::{CollisionInfo, NarrowPhase, Simplex};
use crate::shape::Shape;
use baryon_core::{try_normalize_vec3, Pose};
use glam::Vec3;

impl NarrowPhase {
    pub fn gjk(
        shape_a: &Shape,
        pose_a: &Pose,
        shape_b: &Shape,
        pose_b: &Pose,
    ) -> Option<Simplex> {
        let mut direction = pose_b.position - pose_a.position;
        if direction.length_squared() < 1e-4 {
            direction = Vec3::X;
        }
        let mut simplex = Simplex::new();
        let sup_a = shape_a.support_point(pose_a, direction);
        let sup_b = shape_b.support_point(pose_b, -direction);
        let support = sup_a - sup_b;

        simplex.push_front_witness(support, sup_a, sup_b);
        direction = -support;

        for _ in 0..64 {
            let sa = shape_a.support_point(pose_a, direction);
            let sb = shape_b.support_point(pose_b, -direction);
            let sup = sa - sb;
            if sup.dot(direction) < -1e-5 {
                return None;
            }
            simplex.push_front_witness(sup, sa, sb);
            if handle_simplex(&mut simplex, &mut direction) {
                return Some(simplex);
            }
        }
        None
    }

    #[must_use]
    pub fn gjk_distance(
        shape_a: &Shape,
        pose_a: &Pose,
        shape_b: &Shape,
        pose_b: &Pose,
    ) -> (f32, Vec3, Vec3) {
        gjk_distance_impl(shape_a, pose_a, shape_b, pose_b)
    }

    /// Expanding Polytope Algorithm returning collision normal pointing **`A -> B`**.
    #[must_use]
    pub fn epa(
        simplex: &Simplex,
        shape_a: &Shape,
        pose_a: &Pose,
        shape_b: &Shape,
        pose_b: &Pose,
    ) -> CollisionInfo {
        let mut vertices = Vec::with_capacity(64);
        build_initial_epa_vertices(simplex, shape_a, pose_a, shape_b, pose_b, &mut vertices);

        let interior_centroid = (vertices[0].minkowski
            + vertices[1].minkowski
            + vertices[2].minkowski
            + vertices[3].minkowski)
            * 0.25;

        let mut faces = Vec::with_capacity(128);
        faces.push(make_epa_face(&vertices, 0, 1, 2, interior_centroid));
        faces.push(make_epa_face(&vertices, 0, 2, 3, interior_centroid));
        faces.push(make_epa_face(&vertices, 0, 3, 1, interior_centroid));
        faces.push(make_epa_face(&vertices, 1, 3, 2, interior_centroid));

        let closest_face = expand_epa_polytope(
            shape_a,
            pose_a,
            shape_b,
            pose_b,
            interior_centroid,
            &mut vertices,
            &mut faces,
        );
        compute_epa_contact_info(&closest_face, &vertices, shape_a, pose_a, shape_b, pose_b)
    }
}

// ==================== GJK / EPA Internals ====================

#[derive(Debug, Clone, Copy)]
struct GjkWitness {
    w: Vec3,
    sup_a: Vec3,
    sup_b: Vec3,
}

fn compute_support(
    shape_a: &Shape,
    pose_a: &Pose,
    shape_b: &Shape,
    pose_b: &Pose,
    dir: Vec3,
) -> GjkWitness {
    let sup_a = shape_a.support_point(pose_a, dir);
    let sup_b = shape_b.support_point(pose_b, -dir);
    GjkWitness {
        w: sup_a - sup_b,
        sup_a,
        sup_b,
    }
}

fn closest_point_on_segment_to_origin(a: Vec3, b: Vec3) -> (Vec3, f32, f32) {
    let ab = b - a;
    let denom = ab.length_squared();
    if denom < 1e-20 {
        return (a, 1.0, 0.0);
    }
    let t = (-a.dot(ab) / denom).clamp(0.0, 1.0);
    (a + ab * t, 1.0 - t, t)
}

fn closest_point_on_triangle_to_origin(a: Vec3, b: Vec3, c: Vec3) -> (Vec3, f32, f32, f32) {
    let ab = b - a;
    let ac = c - a;
    let ap = -a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, 1.0, 0.0, 0.0);
    }

    let bp = -b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, 0.0, 1.0, 0.0);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let t = if denom > 1e-20 { d1 / denom } else { 0.0 };
        return (a + ab * t, 1.0 - t, t, 0.0);
    }

    let cp = -c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, 0.0, 0.0, 1.0);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let t = if denom > 1e-20 { d2 / denom } else { 0.0 };
        return (a + ac * t, 1.0 - t, 0.0, t);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let t = if denom > 1e-20 { (d4 - d3) / denom } else { 0.0 };
        return (b + (c - b) * t, 0.0, 1.0 - t, t);
    }

    let denom = va + vb + vc;
    if denom.abs() < 1e-20 {
        let third = 1.0 / 3.0;
        return ((a + b + c) * third, third, third, third);
    }
    let rv = vb / denom;
    let rw = vc / denom;
    let ru = 1.0 - rv - rw;
    (a + ab * rv + ac * rw, ru, rv, rw)
}

fn origin_inside_tetrahedron(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> bool {
    let mut n0 = (b - a).cross(c - a);
    if n0.dot(d - a) > 0.0 {
        n0 = -n0;
    }
    if n0.dot(-a) > 0.0 {
        return false;
    }
    let mut n1 = (c - a).cross(d - a);
    if n1.dot(b - a) > 0.0 {
        n1 = -n1;
    }
    if n1.dot(-a) > 0.0 {
        return false;
    }
    let mut n2 = (d - a).cross(b - a);
    if n2.dot(c - a) > 0.0 {
        n2 = -n2;
    }
    if n2.dot(-a) > 0.0 {
        return false;
    }
    let mut n3 = (d - b).cross(c - b);
    if n3.dot(a - b) > 0.0 {
        n3 = -n3;
    }
    n3.dot(-b) <= 0.0
}

fn closest_point_on_tetrahedron_to_origin(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    d: Vec3,
) -> (Vec3, f32, f32, f32, f32) {
    if origin_inside_tetrahedron(a, b, c, d) {
        return (Vec3::ZERO, 0.25, 0.25, 0.25, 0.25);
    }
    let mut best_dist_sq = 1e30_f32;
    let mut best = Vec3::ZERO;
    let (mut u, mut v, mut w, mut x) = (1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);

    let triangles = [
        (a, b, c, [true, true, true, false]),
        (a, b, d, [true, true, false, true]),
        (a, c, d, [true, false, true, true]),
        (b, c, d, [false, true, true, true]),
    ];
    for (p0, p1, p2, mask) in triangles {
        let (p, bu, bv, bw) = closest_point_on_triangle_to_origin(p0, p1, p2);
        let dsq = p.length_squared();
        if dsq < best_dist_sq {
            best_dist_sq = dsq;
            best = p;
            let vals = [bu, bv, bw];
            let mut vi = 0;
            let mut res = [0.0_f32; 4];
            for idx in 0..4 {
                if mask[idx] {
                    res[idx] = vals[vi];
                    vi += 1;
                }
            }
            u = res[0];
            v = res[1];
            w = res[2];
            x = res[3];
        }
    }

    let edges = [
        (a, b, 0, 1),
        (a, c, 0, 2),
        (a, d, 0, 3),
        (b, c, 1, 2),
        (b, d, 1, 3),
        (c, d, 2, 3),
    ];
    for (p0, p1, i0, i1) in edges {
        let (pe, eu, ev) = closest_point_on_segment_to_origin(p0, p1);
        let dsq = pe.length_squared();
        if dsq < best_dist_sq {
            best_dist_sq = dsq;
            best = pe;
            let mut res = [0.0_f32; 4];
            res[i0] = eu;
            res[i1] = ev;
            u = res[0];
            v = res[1];
            w = res[2];
            x = res[3];
        }
    }

    (best, u, v, w, x)
}

fn gjk_distance_impl(
    shape_a: &Shape,
    pose_a: &Pose,
    shape_b: &Shape,
    pose_b: &Pose,
) -> (f32, Vec3, Vec3) {
    let mut simplex = [GjkWitness {
        w: Vec3::ZERO,
        sup_a: Vec3::ZERO,
        sup_b: Vec3::ZERO,
    }; 4];

    let init_dir = try_normalize_vec3(pose_a.position - pose_b.position).unwrap_or(Vec3::X);
    simplex[0] = compute_support(shape_a, pose_a, shape_b, pose_b, init_dir);
    let mut n = 1usize;

    const MAX_ITER: usize = 64;
    const CONVERGENCE: f32 = 1e-5;
    const EPSILON: f32 = 1e-8;
    const EPS_R: f32 = 1e-6;

    let mut closest = Vec3::ZERO;
    let (mut bu, mut bv, mut bw, mut bx) = (1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);

    let witness_from_bary = |s: &[GjkWitness; 4], u: f32, v: f32, w: f32, x: f32| -> (Vec3, Vec3) {
        (
            s[0].sup_a * u + s[1].sup_a * v + s[2].sup_a * w + s[3].sup_a * x,
            s[0].sup_b * u + s[1].sup_b * v + s[2].sup_b * w + s[3].sup_b * x,
        )
    };

    for _ in 0..MAX_ITER {
        bu = 1.0;
        bv = 0.0;
        bw = 0.0;
        bx = 0.0;

        match n {
            1 => {
                closest = simplex[0].w;
            }
            2 => {
                let (c, u, v) = closest_point_on_segment_to_origin(simplex[0].w, simplex[1].w);
                closest = c;
                bu = u;
                bv = v;
            }
            3 => {
                let (c, u, v, w) = closest_point_on_triangle_to_origin(
                    simplex[0].w,
                    simplex[1].w,
                    simplex[2].w,
                );
                closest = c;
                bu = u;
                bv = v;
                bw = w;
            }
            _ => {
                if origin_inside_tetrahedron(
                    simplex[0].w,
                    simplex[1].w,
                    simplex[2].w,
                    simplex[3].w,
                ) {
                    return (0.0, simplex[0].sup_a, simplex[0].sup_b);
                }
                let (c, u, v, w, x) = closest_point_on_tetrahedron_to_origin(
                    simplex[0].w,
                    simplex[1].w,
                    simplex[2].w,
                    simplex[3].w,
                );
                closest = c;
                bu = u;
                bv = v;
                bw = w;
                bx = x;
            }
        }

        let dist_sq = closest.length_squared();
        if dist_sq < EPSILON * EPSILON {
            let (pa, pb) = witness_from_bary(&simplex, bu, bv, bw, bx);
            return (0.0, pa, pb);
        }

        let dir = try_normalize_vec3(-closest).unwrap_or(Vec3::X);
        let wnew = compute_support(shape_a, pose_a, shape_b, pose_b, dir);
        let delta = wnew.w.dot(dir) - closest.dot(dir);
        if delta < CONVERGENCE {
            let (pa, pb) = witness_from_bary(&simplex, bu, bv, bw, bx);
            return (dist_sq.sqrt(), pa, pb);
        }

        if simplex[..n]
            .iter()
            .any(|s| (wnew.w - s.w).length_squared() < 1e-10)
        {
            let (pa, pb) = witness_from_bary(&simplex, bu, bv, bw, bx);
            return (dist_sq.sqrt(), pa, pb);
        }

        simplex[n] = wnew;
        n += 1;

        match n {
            4 => {
                if origin_inside_tetrahedron(
                    simplex[0].w,
                    simplex[1].w,
                    simplex[2].w,
                    simplex[3].w,
                ) {
                    return (0.0, simplex[0].sup_a, simplex[0].sup_b);
                }
                let (c, u, v, w, x) = closest_point_on_tetrahedron_to_origin(
                    simplex[0].w,
                    simplex[1].w,
                    simplex[2].w,
                    simplex[3].w,
                );
                closest = c;
                bu = u;
                bv = v;
                bw = w;
                bx = x;
            }
            3 => {
                let (c, u, v, w) = closest_point_on_triangle_to_origin(
                    simplex[0].w,
                    simplex[1].w,
                    simplex[2].w,
                );
                closest = c;
                bu = u;
                bv = v;
                bw = w;
                bx = 0.0;
            }
            2 => {
                let (c, u, v) = closest_point_on_segment_to_origin(simplex[0].w, simplex[1].w);
                closest = c;
                bu = u;
                bv = v;
                bw = 0.0;
                bx = 0.0;
            }
            _ => {}
        }

        let mut new_s = [wnew; 4];
        let mut k = 0usize;
        if bu > EPS_R {
            new_s[k] = simplex[0];
            k += 1;
        }
        if n >= 2 && bv > EPS_R {
            new_s[k] = simplex[1];
            k += 1;
        }
        if n >= 3 && bw > EPS_R {
            new_s[k] = simplex[2];
            k += 1;
        }
        if n >= 4 && bx > EPS_R {
            new_s[k] = simplex[3];
            k += 1;
        }
        if k == 0 {
            new_s[0] = wnew;
            k = 1;
        }
        simplex[..k].copy_from_slice(&new_s[..k]);
        n = k;
    }

    let (pa, pb) = witness_from_bary(&simplex, bu, bv, bw, bx);
    (closest.length(), pa, pb)
}

fn handle_simplex(simplex: &mut Simplex, direction: &mut Vec3) -> bool {
    match simplex.size {
        2 => {
            let a = simplex.points[0];
            let b = simplex.points[1];
            let ab = b - a;
            let ao = -a;
            let cross = ab.cross(ao);
            if cross.length_squared() < 1e-8 {
                let perp = if ab.x.abs() < 0.85 * ab.length() {
                    Vec3::X
                } else {
                    Vec3::Y
                };
                *direction = ab.cross(perp);
                if direction.length_squared() < 1e-8 {
                    *direction = Vec3::Z;
                }
            } else {
                *direction = cross.cross(ab);
            }
            false
        }
        3 => {
            let a = simplex.points[0];
            let b = simplex.points[1];
            let c = simplex.points[2];
            let ab = b - a;
            let ac = c - a;
            let ao = -a;
            let abc = ab.cross(ac);
            if abc.cross(ac).dot(ao) > 0.0 {
                if ac.dot(ao) > 0.0 {
                    simplex.keep_indices(&[0, 2]);
                    *direction = ac.cross(ao).cross(ac);
                } else if ab.dot(ao) > 0.0 {
                    simplex.keep_indices(&[0, 1]);
                    *direction = ab.cross(ao).cross(ab);
                } else {
                    simplex.keep_indices(&[0]);
                    *direction = ao;
                }
            } else if ab.cross(abc).dot(ao) > 0.0 {
                if ab.dot(ao) > 0.0 {
                    simplex.keep_indices(&[0, 1]);
                    *direction = ab.cross(ao).cross(ab);
                } else {
                    simplex.keep_indices(&[0]);
                    *direction = ao;
                }
            } else if abc.dot(ao) > 0.0 {
                *direction = abc;
            } else {
                simplex.keep_indices(&[0, 2, 1]);
                *direction = -abc;
            }
            false
        }
        _ => {
            let a = simplex.points[0];
            let b = simplex.points[1];
            let c = simplex.points[2];
            let d = simplex.points[3];
            let ab = b - a;
            let ac = c - a;
            let ad = d - a;
            let ao = -a;
            let abc = ab.cross(ac);
            let acd = ac.cross(ad);
            let adb = ad.cross(ab);
            if abc.dot(ao) > 0.0 {
                simplex.keep_indices(&[0, 1, 2]);
                return handle_simplex(simplex, direction);
            }
            if acd.dot(ao) > 0.0 {
                simplex.keep_indices(&[0, 2, 3]);
                return handle_simplex(simplex, direction);
            }
            if adb.dot(ao) > 0.0 {
                simplex.keep_indices(&[0, 3, 1]);
                return handle_simplex(simplex, direction);
            }
            true
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct EpaVertex {
    minkowski: Vec3,
    support_a: Vec3,
    support_b: Vec3,
}

#[derive(Debug, Clone, Copy)]
struct EpaFace {
    v1: usize,
    v2: usize,
    v3: usize,
    normal: Vec3,
    distance: f32,
}

fn build_initial_epa_vertices(
    simplex: &Simplex,
    shape_a: &Shape,
    pose_a: &Pose,
    shape_b: &Shape,
    pose_b: &Pose,
    vertices: &mut Vec<EpaVertex>,
) {
    const FALLBACK_AXES: [Vec3; 6] = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];

    for i in 0..simplex.size {
        if simplex.has_witness[i] {
            vertices.push(EpaVertex {
                minkowski: simplex.points[i],
                support_a: simplex.support_a[i],
                support_b: simplex.support_b[i],
            });
        } else {
            let p = simplex.points[i];
            let dir = try_normalize_vec3(p).unwrap_or(FALLBACK_AXES[i % 6]);
            vertices.push(EpaVertex {
                minkowski: p,
                support_a: shape_a.support_point(pose_a, dir),
                support_b: shape_b.support_point(pose_b, -dir),
            });
        }
    }

    if vertices.len() < 4 {
        for &axis in &FALLBACK_AXES {
            if vertices.len() >= 4 {
                break;
            }
            let p_a = shape_a.support_point(pose_a, axis);
            let p_b = shape_b.support_point(pose_b, -axis);
            let p = p_a - p_b;
            if vertices
                .iter()
                .all(|v| (v.minkowski - p).length_squared() >= 1e-6)
            {
                vertices.push(EpaVertex {
                    minkowski: p,
                    support_a: p_a,
                    support_b: p_b,
                });
            }
        }
        while vertices.len() < 4 {
            let base = vertices.first().map_or(Vec3::ZERO, |v| v.minkowski);
            let p = base + FALLBACK_AXES[vertices.len()] * 0.01;
            vertices.push(EpaVertex {
                minkowski: p,
                support_a: p,
                support_b: Vec3::ZERO,
            });
        }
    }
}

fn make_epa_face(
    vertices: &[EpaVertex],
    mut i1: usize,
    mut i2: usize,
    i3: usize,
    interior_centroid: Vec3,
) -> EpaFace {
    let v1 = vertices[i1].minkowski;
    let v2 = vertices[i2].minkowski;
    let v3 = vertices[i3].minkowski;
    let cross = (v2 - v1).cross(v3 - v1);
    let mut n = if let Some(norm) = try_normalize_vec3(cross) {
        norm
    } else {
        let edge = v2 - v1;
        if edge.length_squared() > 1e-12 {
            let perp = if edge.x.abs() < 0.85 * edge.length() {
                Vec3::X
            } else {
                Vec3::Y
            };
            try_normalize_vec3(edge.cross(perp)).unwrap_or(Vec3::Y)
        } else {
            Vec3::Y
        }
    };
    // Orient outward relative to the polytope interior centroid so winding is manifold
    // even if the origin lies on or near a simplex face/edge.
    if n.dot(v1 - interior_centroid) < 0.0 {
        n = -n;
        core::mem::swap(&mut i1, &mut i2);
    }
    let d = n.dot(v1);
    EpaFace {
        v1: i1,
        v2: i2,
        v3: i3,
        normal: n,
        distance: d,
    }
}

fn expand_epa_polytope(
    shape_a: &Shape,
    pose_a: &Pose,
    shape_b: &Shape,
    pose_b: &Pose,
    interior_centroid: Vec3,
    vertices: &mut Vec<EpaVertex>,
    faces: &mut Vec<EpaFace>,
) -> EpaFace {
    let mut closest_face = EpaFace {
        v1: 0,
        v2: 1,
        v3: 2,
        normal: Vec3::Y,
        distance: 0.0,
    };
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(64);

    for _ in 0..48 {
        if faces.is_empty() {
            break;
        }
        let mut min_dist = 1e10_f32;
        let mut closest_idx = 0usize;
        for (i, f) in faces.iter().enumerate() {
            if f.distance < min_dist {
                min_dist = f.distance;
                closest_idx = i;
            }
        }
        closest_face = faces[closest_idx];
        let search_dir = if closest_face.normal.length_squared() >= 1e-8 {
            closest_face.normal
        } else {
            Vec3::Y
        };

        let p_a = shape_a.support_point(pose_a, search_dir);
        let p_b = shape_b.support_point(pose_b, -search_dir);
        let p = p_a - p_b;

        if p.dot(search_dir) - closest_face.distance < 1e-5 {
            break;
        }
        if vertices
            .iter()
            .any(|v| (v.minkowski - p).length_squared() < 1e-10)
        {
            break;
        }

        vertices.push(EpaVertex {
            minkowski: p,
            support_a: p_a,
            support_b: p_b,
        });
        let new_v_idx = vertices.len() - 1;
        edges.clear();

        let add_edge = |edges: &mut Vec<(usize, usize)>, a: usize, b: usize| {
            if let Some(pos) = edges.iter().position(|&(ea, eb)| ea == b && eb == a) {
                edges.swap_remove(pos);
            } else {
                edges.push((a, b));
            }
        };

        let mut i = 0;
        while i < faces.len() {
            if faces[i].normal.dot(p - vertices[faces[i].v1].minkowski) > 0.0 {
                add_edge(&mut edges, faces[i].v1, faces[i].v2);
                add_edge(&mut edges, faces[i].v2, faces[i].v3);
                add_edge(&mut edges, faces[i].v3, faces[i].v1);
                faces.swap_remove(i);
            } else {
                i += 1;
            }
        }

        if edges.is_empty() {
            break;
        }
        for &(ea, eb) in &edges {
            faces.push(make_epa_face(vertices, ea, eb, new_v_idx, interior_centroid));
        }
        if faces.len() > 256 || vertices.len() > 256 {
            break;
        }
    }
    closest_face
}

fn compute_epa_contact_info(
    closest_face: &EpaFace,
    vertices: &[EpaVertex],
    shape_a: &Shape,
    pose_a: &Pose,
    shape_b: &Shape,
    pose_b: &Pose,
) -> CollisionInfo {
    let normal = try_normalize_vec3(closest_face.normal)
        .unwrap_or_else(|| try_normalize_vec3(pose_b.position - pose_a.position).unwrap_or(Vec3::X));

    let penetration = if closest_face.distance.is_finite() && closest_face.distance >= 0.0 {
        closest_face.distance
    } else {
        0.0
    };

    let (p_a, p_b) = if closest_face.v1 < vertices.len()
        && closest_face.v2 < vertices.len()
        && closest_face.v3 < vertices.len()
    {
        let v1 = vertices[closest_face.v1];
        let v2 = vertices[closest_face.v2];
        let v3 = vertices[closest_face.v3];
        let (_, bu, bv, bw) =
            closest_point_on_triangle_to_origin(v1.minkowski, v2.minkowski, v3.minkowski);
        (
            v1.support_a * bu + v2.support_a * bv + v3.support_a * bw,
            v1.support_b * bu + v2.support_b * bv + v3.support_b * bw,
        )
    } else {
        (
            shape_a.support_point(pose_a, normal),
            shape_b.support_point(pose_b, -normal),
        )
    };

    let mut contact_point = (p_a + p_b) * 0.5;
    if !contact_point.is_finite() {
        contact_point = (pose_a.position + pose_b.position) * 0.5;
    }

    CollisionInfo {
        has_collision: true,
        normal,
        penetration,
        contact_point,
    }
}
