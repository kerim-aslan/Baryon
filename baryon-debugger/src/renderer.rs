use baryon_collision::Shape;
use baryon_core::{BodyType, Pose};
use baryon_dynamics::{BodyRecord, PhysicsWorld};
use eframe::egui::{self, Color32, Painter, Pos2, Rect, Stroke};
use glam::{Mat4, Vec3, Vec4};
use std::f32::consts::TAU;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    Default,
    SleepActivity,
    SpeedHeatmap,
}

#[derive(Debug, Clone, Copy)]
pub struct DebugRenderOptions {
    pub show_grid: bool,
    pub show_axes: bool,
    pub show_shapes: bool,
    pub show_aabbs: bool,
    pub show_contacts: bool,
    pub show_velocities: bool,
    pub show_joints: bool,
    pub color_mode: ColorMode,
}

impl Default for DebugRenderOptions {
    fn default() -> Self {
        Self {
            show_grid: true,
            show_axes: true,
            show_shapes: true,
            show_aabbs: false,
            show_contacts: true,
            show_velocities: true,
            show_joints: true,
            color_mode: ColorMode::Default,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::new(0.0, 2.5, 0.0),
            distance: 16.0,
            yaw: 0.65,
            pitch: 0.35,
            fov_y: 45.0_f32.to_radians(),
        }
    }
}

impl OrbitCamera {
    #[must_use]
    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let offset = Vec3::new(
            self.distance * cp * self.yaw.sin(),
            self.distance * self.pitch.sin(),
            self.distance * cp * self.yaw.cos(),
        );
        self.target + offset
    }

    #[must_use]
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let view = Mat4::look_at_rh(self.eye(), self.target, Vec3::Y);
        let proj = Mat4::perspective_rh(self.fov_y, aspect.max(0.1), 0.1, 300.0);
        proj * view
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.008;
        self.pitch = (self.pitch + dy * 0.008).clamp(-1.45, 1.45);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let forward = (self.target - self.eye()).normalize_or_zero();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let scale = self.distance * 0.0018;
        self.target -= right * (dx * scale);
        self.target += up * (dy * scale);
    }

    pub fn zoom(&mut self, delta: f32) {
        self.distance = (self.distance * (1.0 - delta * 0.0015)).clamp(1.5, 120.0);
    }
}

fn project(vp: Mat4, rect: Rect, p: Vec3) -> Option<(Pos2, f32)> {
    let clip: Vec4 = vp * p.extend(1.0);
    if clip.w <= 0.1 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if ndc.z < -1.0 || ndc.z > 1.0 {
        return None;
    }
    let x = rect.left() + (ndc.x * 0.5 + 0.5) * rect.width();
    let y = rect.top() + (0.5 - ndc.y * 0.5) * rect.height();
    Some((Pos2::new(x, y), clip.w))
}

fn draw_line_3d(painter: &Painter, vp: Mat4, rect: Rect, a: Vec3, b: Vec3, stroke: Stroke) {
    if let (Some((pa, _)), Some((pb, _))) = (project(vp, rect, a), project(vp, rect, b)) {
        painter.line_segment([pa, pb], stroke);
    }
}

fn body_color(rec: &BodyRecord, mode: ColorMode) -> Color32 {
    if rec.collider.is_trigger {
        return Color32::from_rgba_unmultiplied(80, 220, 140, 80);
    }
    match mode {
        ColorMode::Default => match rec.state.body_type {
            BodyType::Static => Color32::from_rgb(95, 105, 120),
            BodyType::Kinematic => Color32::from_rgb(170, 120, 220),
            BodyType::Dynamic => {
                if rec.state.is_sleeping {
                    Color32::from_rgb(80, 130, 175)
                } else {
                    Color32::from_rgb(230, 155, 70)
                }
            }
        },
        ColorMode::SleepActivity => match rec.state.body_type {
            BodyType::Static => Color32::from_rgb(85, 90, 100),
            BodyType::Kinematic => Color32::from_rgb(140, 100, 210),
            BodyType::Dynamic => {
                if rec.state.is_sleeping {
                    Color32::from_rgb(70, 120, 210)
                } else {
                    Color32::from_rgb(75, 210, 110)
                }
            }
        },
        ColorMode::SpeedHeatmap => {
            if rec.state.body_type != BodyType::Dynamic {
                return Color32::from_rgb(85, 90, 100);
            }
            let speed = rec.motion.linear_velocity.length();
            let t = (speed / 20.0).clamp(0.0, 1.0);
            Color32::from_rgb(
                (60.0 + 195.0 * t) as u8,
                (180.0 - 130.0 * t) as u8,
                (220.0 - 190.0 * t) as u8,
            )
        }
    }
}

struct DrawQuad {
    depth: f32,
    pts: Vec<Pos2>,
    fill: Color32,
    stroke: Stroke,
}

fn push_box_faces(
    quads: &mut Vec<DrawQuad>,
    vp: Mat4,
    rect: Rect,
    eye: Vec3,
    pose: &Pose,
    he: Vec3,
    base_color: Color32,
) {
    let corners = [
        Vec3::new(-he.x, -he.y, -he.z),
        Vec3::new(he.x, -he.y, -he.z),
        Vec3::new(he.x, he.y, -he.z),
        Vec3::new(-he.x, he.y, -he.z),
        Vec3::new(-he.x, -he.y, he.z),
        Vec3::new(he.x, -he.y, he.z),
        Vec3::new(he.x, he.y, he.z),
        Vec3::new(-he.x, he.y, he.z),
    ]
    .map(|c| pose.transform_point(c));

    let faces: [([usize; 4], Vec3); 6] = [
        ([4, 5, 6, 7], Vec3::Z),
        ([1, 0, 3, 2], Vec3::NEG_Z),
        ([5, 1, 2, 6], Vec3::X),
        ([0, 4, 7, 3], Vec3::NEG_X),
        ([3, 7, 6, 2], Vec3::Y),
        ([0, 1, 5, 4], Vec3::NEG_Y),
    ];
    let light_dir = Vec3::new(0.45, 0.8, 0.35).normalize();

    for (idxs, local_n) in faces {
        let world_n = pose.orientation * local_n;
        let face_center =
            (corners[idxs[0]] + corners[idxs[1]] + corners[idxs[2]] + corners[idxs[3]]) * 0.25;
        // Backface culling in world space.
        if world_n.dot(eye - face_center) <= 0.0 {
            continue;
        }
        let mut pts = Vec::with_capacity(4);
        let mut depth_sum = 0.0_f32;
        let mut visible = true;
        for i in idxs {
            if let Some((p, w)) = project(vp, rect, corners[i]) {
                pts.push(p);
                depth_sum += w;
            } else {
                visible = false;
                break;
            }
        }
        if !visible {
            continue;
        }
        let shade = 0.55 + 0.45 * world_n.dot(light_dir).max(0.0);
        let fill = Color32::from_rgba_unmultiplied(
            (base_color.r() as f32 * shade) as u8,
            (base_color.g() as f32 * shade) as u8,
            (base_color.b() as f32 * shade) as u8,
            base_color.a(),
        );
        quads.push(DrawQuad {
            depth: depth_sum * 0.25,
            pts,
            fill,
            stroke: Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(20, 24, 30, 160)),
        });
    }
}

fn draw_wire_circle(
    painter: &Painter,
    vp: Mat4,
    rect: Rect,
    center: Vec3,
    axes: (Vec3, Vec3),
    radius: f32,
    stroke: Stroke,
) {
    const SEGS: usize = 18;
    let (axis_u, axis_v) = axes;
    let mut prev: Option<Pos2> = None;
    for i in 0..=SEGS {
        let ang = (i as f32 / SEGS as f32) * TAU;
        let wp = center + axis_u * (ang.cos() * radius) + axis_v * (ang.sin() * radius);
        let cur = project(vp, rect, wp).map(|(p, _)| p);
        if let (Some(a), Some(b)) = (prev, cur) {
            painter.line_segment([a, b], stroke);
        }
        prev = cur;
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_shape(
    painter: &Painter,
    quads: &mut Vec<DrawQuad>,
    vp: Mat4,
    rect: Rect,
    eye: Vec3,
    shape: &Shape,
    pose: &Pose,
    color: Color32,
) {
    let wire = Stroke::new(1.5_f32, color);
    match shape {
        Shape::Box { half_extents } => {
            push_box_faces(quads, vp, rect, eye, pose, *half_extents, color);
        }
        Shape::Sphere { radius } => {
            let ux = pose.orientation * Vec3::X;
            let uy = pose.orientation * Vec3::Y;
            let uz = pose.orientation * Vec3::Z;
            draw_wire_circle(painter, vp, rect, pose.position, (ux, uy), *radius, wire);
            draw_wire_circle(painter, vp, rect, pose.position, (ux, uz), *radius, wire);
            draw_wire_circle(painter, vp, rect, pose.position, (uy, uz), *radius, wire);
        }
        Shape::Capsule { radius, height } => {
            let ux = pose.orientation * Vec3::X;
            let uy = pose.orientation * Vec3::Y;
            let uz = pose.orientation * Vec3::Z;
            let half_h = *height * 0.5;
            let top = pose.position + uy * half_h;
            let bot = pose.position - uy * half_h;
            draw_wire_circle(painter, vp, rect, top, (ux, uz), *radius, wire);
            draw_wire_circle(painter, vp, rect, bot, (ux, uz), *radius, wire);
            draw_wire_circle(painter, vp, rect, top, (ux, uy), *radius, wire);
            draw_wire_circle(painter, vp, rect, bot, (ux, uy), *radius, wire);
            for dir in [ux, -ux, uz, -uz] {
                draw_line_3d(painter, vp, rect, top + dir * *radius, bot + dir * *radius, wire);
            }
        }
        Shape::Cylinder {
            radius,
            half_height,
        } => {
            let ux = pose.orientation * Vec3::X;
            let uy = pose.orientation * Vec3::Y;
            let uz = pose.orientation * Vec3::Z;
            let top = pose.position + uy * *half_height;
            let bot = pose.position - uy * *half_height;
            draw_wire_circle(painter, vp, rect, top, (ux, uz), *radius, wire);
            draw_wire_circle(painter, vp, rect, bot, (ux, uz), *radius, wire);
            for dir in [ux, -ux, uz, -uz] {
                draw_line_3d(painter, vp, rect, top + dir * *radius, bot + dir * *radius, wire);
            }
        }
        Shape::Cone { radius, height } => {
            let ux = pose.orientation * Vec3::X;
            let uy = pose.orientation * Vec3::Y;
            let uz = pose.orientation * Vec3::Z;
            let base = pose.position + uy * Shape::cone_base_y(*height);
            let apex = pose.position + uy * Shape::cone_apex_y(*height);
            draw_wire_circle(painter, vp, rect, base, (ux, uz), *radius, wire);
            for dir in [ux, -ux, uz, -uz] {
                draw_line_3d(painter, vp, rect, base + dir * *radius, apex, wire);
            }
        }
        Shape::Triangle(tri) => {
            let a = pose.transform_point(tri.v0);
            let b = pose.transform_point(tri.v1);
            let c = pose.transform_point(tri.v2);
            draw_line_3d(painter, vp, rect, a, b, wire);
            draw_line_3d(painter, vp, rect, b, c, wire);
            draw_line_3d(painter, vp, rect, c, a, wire);
        }
        Shape::StaticMesh(mesh) => {
            let bounds = mesh.bounds();
            mesh.query_triangles(&bounds, |tri| {
                let a = pose.transform_point(tri.v0);
                let b = pose.transform_point(tri.v1);
                let c = pose.transform_point(tri.v2);
                draw_line_3d(painter, vp, rect, a, b, wire);
                draw_line_3d(painter, vp, rect, b, c, wire);
                draw_line_3d(painter, vp, rect, c, a, wire);
            });
        }
        Shape::Heightfield(hf) => {
            let bounds = hf.bounds();
            hf.query_triangles(&bounds, |tri| {
                let a = pose.transform_point(tri.v0);
                let b = pose.transform_point(tri.v1);
                let c = pose.transform_point(tri.v2);
                draw_line_3d(painter, vp, rect, a, b, wire);
                draw_line_3d(painter, vp, rect, b, c, wire);
                draw_line_3d(painter, vp, rect, c, a, wire);
            });
        }
        Shape::ConvexHull { vertices } => {
            for v in vertices {
                if let Some((p, _)) = project(vp, rect, pose.transform_point(*v)) {
                    painter.circle_filled(p, 2.5, color);
                }
            }
        }
        Shape::Compound(children) => {
            for child in children {
                let child_pose = pose.compose(&child.local_pose);
                draw_shape(painter, quads, vp, rect, eye, &child.shape, &child_pose, color);
            }
        }
    }
}

pub fn render_world(
    painter: &Painter,
    rect: Rect,
    camera: &OrbitCamera,
    world: &PhysicsWorld,
    opts: &DebugRenderOptions,
) {
    painter.rect_filled(rect, 0.0, Color32::from_rgb(20, 23, 29));
    let aspect = rect.width() / rect.height().max(1.0);
    let vp = camera.view_proj(aspect);
    let eye = camera.eye();

    // 1. Draw ground/large static floor slabs FIRST so they never occlude objects standing on them.
    let mut floor_quads: Vec<DrawQuad> = Vec::new();
    let is_floor_slab = |rec: &BodyRecord| -> bool {
        if rec.state.body_type != BodyType::Static || rec.collider.is_trigger {
            return false;
        }
        matches!(rec.collider.shape, Shape::Box { half_extents } if half_extents.x >= 5.0 && half_extents.z >= 5.0)
    };
    if opts.show_shapes {
        for (_, rec) in world.iter_bodies() {
            if is_floor_slab(rec) {
                let color = body_color(rec, opts.color_mode);
                draw_shape(
                    painter,
                    &mut floor_quads,
                    vp,
                    rect,
                    eye,
                    &rec.collider.shape,
                    &rec.pose,
                    color,
                );
            }
        }
        floor_quads.sort_by(|a, b| b.depth.total_cmp(&a.depth));
        for q in floor_quads {
            painter.add(egui::Shape::convex_polygon(q.pts, q.fill, q.stroke));
        }
    }

    if opts.show_grid {
        let grid_stroke = Stroke::new(1.0_f32, Color32::from_rgb(48, 55, 68));
        for i in -12..=12 {
            let f = i as f32;
            draw_line_3d(
                painter,
                vp,
                rect,
                Vec3::new(f, 0.005, -12.0),
                Vec3::new(f, 0.005, 12.0),
                grid_stroke,
            );
            draw_line_3d(
                painter,
                vp,
                rect,
                Vec3::new(-12.0, 0.005, f),
                Vec3::new(12.0, 0.005, f),
                grid_stroke,
            );
        }
    }

    if opts.show_axes {
        draw_line_3d(
            painter,
            vp,
            rect,
            Vec3::ZERO,
            Vec3::X * 2.0,
            Stroke::new(2.0_f32, Color32::from_rgb(220, 75, 75)),
        );
        draw_line_3d(
            painter,
            vp,
            rect,
            Vec3::ZERO,
            Vec3::Y * 2.0,
            Stroke::new(2.0_f32, Color32::from_rgb(80, 210, 95)),
        );
        draw_line_3d(
            painter,
            vp,
            rect,
            Vec3::ZERO,
            Vec3::Z * 2.0,
            Stroke::new(2.0_f32, Color32::from_rgb(75, 145, 240)),
        );
    }

    // 2. Collect non-floor bodies sorted back-to-front by camera distance so wireframes & boxes
    // layer cleanly in 3D space.
    let mut sorted_bodies: Vec<(f32, &BodyRecord)> = world
        .iter_bodies()
        .filter(|(_, rec)| !is_floor_slab(rec))
        .map(|(_, rec)| ((rec.pose.position - eye).length_squared(), rec))
        .collect();
    sorted_bodies.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut quads: Vec<DrawQuad> = Vec::new();
    for (_, rec) in &sorted_bodies {
        let color = body_color(rec, opts.color_mode);
        if opts.show_shapes {
            draw_shape(
                painter,
                &mut quads,
                vp,
                rect,
                eye,
                &rec.collider.shape,
                &rec.pose,
                color,
            );
        }
        if opts.show_aabbs {
            let aabb = rec.collider.world_aabb(&rec.pose);
            let aabb_pose = Pose::from_position(aabb.center());
            let he = aabb.half_extents();
            let c = [
                Vec3::new(-he.x, -he.y, -he.z),
                Vec3::new(he.x, -he.y, -he.z),
                Vec3::new(he.x, he.y, -he.z),
                Vec3::new(-he.x, he.y, -he.z),
                Vec3::new(-he.x, -he.y, he.z),
                Vec3::new(he.x, -he.y, he.z),
                Vec3::new(he.x, he.y, he.z),
                Vec3::new(-he.x, he.y, he.z),
            ]
            .map(|v| aabb_pose.transform_point(v));
            let s = Stroke::new(1.0_f32, Color32::from_rgb(200, 200, 80));
            for (i, j) in [
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 4),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
            ] {
                draw_line_3d(painter, vp, rect, c[i], c[j], s);
            }
        }
        if opts.show_velocities && rec.state.body_type == BodyType::Dynamic {
            let v = rec.motion.linear_velocity;
            if v.length_squared() > 1e-4 {
                draw_line_3d(
                    painter,
                    vp,
                    rect,
                    rec.pose.position,
                    rec.pose.position + v * 0.25,
                    Stroke::new(1.5_f32, Color32::from_rgb(80, 225, 245)),
                );
            }
        }
    }

    // Painter's algorithm: sort non-floor polygons back-to-front by camera depth.
    quads.sort_by(|a, b| b.depth.total_cmp(&a.depth));
    for q in quads {
        painter.add(egui::Shape::convex_polygon(q.pts, q.fill, q.stroke));
    }

    if opts.show_joints {
        for (_, joint) in world.iter_joints() {
            if joint.common.is_broken {
                continue;
            }
            if let (Ok(pa), Ok(pb)) = (
                world.body_pose(joint.common.body_a),
                world.body_pose(joint.common.body_b),
            ) {
                let wa = pa.transform_point(joint.common.local_anchor_a);
                let wb = pb.transform_point(joint.common.local_anchor_b);
                draw_line_3d(
                    painter,
                    vp,
                    rect,
                    pa.position,
                    wa,
                    Stroke::new(1.5_f32, Color32::from_rgb(245, 220, 90)),
                );
                draw_line_3d(
                    painter,
                    vp,
                    rect,
                    pb.position,
                    wb,
                    Stroke::new(1.5_f32, Color32::from_rgb(245, 220, 90)),
                );
                draw_line_3d(
                    painter,
                    vp,
                    rect,
                    wa,
                    wb,
                    Stroke::new(2.0_f32, Color32::from_rgb(255, 120, 220)),
                );
            }
        }
    }

    if opts.show_contacts {
        for m in world.manifolds().values() {
            for cp in &m.contacts[..m.contact_count] {
                if let Some((p, _)) = project(vp, rect, cp.world_position) {
                    painter.circle_filled(p, 3.0, Color32::from_rgb(255, 65, 65));
                }
                draw_line_3d(
                    painter,
                    vp,
                    rect,
                    cp.world_position,
                    cp.world_position + m.normal * 0.45,
                    Stroke::new(1.5_f32, Color32::from_rgb(255, 95, 95)),
                );
            }
        }
    }
}
