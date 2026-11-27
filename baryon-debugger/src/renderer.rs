use baryon_collision::{Aabb, Shape};
use baryon_core::{BodyType, Pose};
use baryon_dynamics::{PhysicsWorld, StepProfile};
use glam::{Mat4, Vec3, Vec4};
use std::f32::consts::TAU;

/// Immutable, thread-safe snapshot of a single body for the UI/Render thread.
#[derive(Debug, Clone)]
pub struct RenderBody {
    pub pose: Pose,
    pub shape: Shape,
    pub body_type: BodyType,
    pub is_sleeping: bool,
    pub is_trigger: bool,
    pub linear_velocity: Vec3,
    pub world_aabb: Aabb,
}

/// Immutable snapshot of an active joint for the UI/Render thread.
#[derive(Debug, Clone, Copy)]
pub struct RenderJoint {
    pub pos_a: Vec3,
    pub anchor_a: Vec3,
    pub pos_b: Vec3,
    pub anchor_b: Vec3,
}

/// Immutable snapshot of a contact point + normal for the UI/Render thread.
#[derive(Debug, Clone, Copy)]
pub struct RenderContact {
    pub position: Vec3,
    pub normal: Vec3,
}

/// Decoupled read-only frame snapshot published by the Physics thread and consumed by the UI thread.
#[derive(Debug, Clone)]
pub struct RenderFrameData {
    pub bodies: Vec<RenderBody>,
    pub joints: Vec<RenderJoint>,
    pub contacts: Vec<RenderContact>,
    pub profile: StepProfile,
    pub body_count: usize,
    pub joint_count: usize,
    pub step_counter: u64,
    pub paused: bool,
    pub event_lines: Vec<String>,
}

impl RenderFrameData {
    #[must_use]
    pub fn from_world(
        world: &PhysicsWorld,
        step_counter: u64,
        paused: bool,
        event_lines: Vec<String>,
    ) -> Self {
        let mut bodies = Vec::with_capacity(world.body_count());
        for (_, rec) in world.iter_bodies() {
            bodies.push(RenderBody {
                pose: rec.pose,
                shape: rec.collider.shape.clone(),
                body_type: rec.state.body_type,
                is_sleeping: rec.state.is_sleeping,
                is_trigger: rec.collider.is_trigger,
                linear_velocity: rec.motion.linear_velocity,
                world_aabb: rec.collider.world_aabb(&rec.pose),
            });
        }

        let mut joints = Vec::with_capacity(world.joint_count());
        for (_, joint) in world.iter_joints() {
            if joint.common.is_broken {
                continue;
            }
            if let (Ok(pa), Ok(pb)) = (
                world.body_pose(joint.common.body_a),
                world.body_pose(joint.common.body_b),
            ) {
                joints.push(RenderJoint {
                    pos_a: pa.position,
                    anchor_a: pa.transform_point(joint.common.local_anchor_a),
                    pos_b: pb.position,
                    anchor_b: pb.transform_point(joint.common.local_anchor_b),
                });
            }
        }

        let mut contacts = Vec::new();
        for m in world.manifolds().values() {
            for cp in &m.contacts[..m.contact_count] {
                contacts.push(RenderContact {
                    position: cp.world_position,
                    normal: m.normal,
                });
            }
        }

        Self {
            bodies,
            joints,
            contacts,
            profile: world.last_step_profile().clone(),
            body_count: world.body_count(),
            joint_count: world.joint_count(),
            step_counter,
            paused,
            event_lines,
        }
    }
}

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
        self.distance = (self.distance * (1.0 - delta * 0.002)).clamp(1.5, 140.0);
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[derive(Debug, Clone, Copy)]
struct Rgba(u8, u8, u8, u8);

impl Rgba {
    const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self(r, g, b, 255)
    }

    const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self(r, g, b, a)
    }
}

/// CPU Z-buffered software 3D framebuffer rendered to an RGBA8 byte slice for GPU upload.
pub struct SoftFramebuffer {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
    depth: Vec<f32>,
}

impl SoftFramebuffer {
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let n = (w as usize) * (h as usize);
        Self {
            width: w,
            height: h,
            pixels: vec![0u8; n * 4],
            depth: vec![f32::INFINITY; n],
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.width == w && self.height == h {
            return;
        }
        self.width = w;
        self.height = h;
        let n = (w as usize) * (h as usize);
        self.pixels.resize(n * 4, 0);
        self.depth.resize(n, f32::INFINITY);
    }

    pub fn clear(&mut self, top: [u8; 3], bottom: [u8; 3]) {
        self.depth.fill(f32::INFINITY);
        let w = self.width as usize;
        let h = self.height as usize;
        let inv_h = 1.0 / (h.max(1) as f32);
        for y in 0..h {
            let t = y as f32 * inv_h;
            let r = (top[0] as f32 + (bottom[0] as f32 - top[0] as f32) * t) as u8;
            let g = (top[1] as f32 + (bottom[1] as f32 - top[1] as f32) * t) as u8;
            let b = (top[2] as f32 + (bottom[2] as f32 - top[2] as f32) * t) as u8;
            let row_start = y * w * 4;
            for x in 0..w {
                let idx = row_start + x * 4;
                self.pixels[idx] = r;
                self.pixels[idx + 1] = g;
                self.pixels[idx + 2] = b;
                self.pixels[idx + 3] = 255;
            }
        }
    }

    #[inline]
    fn plot(&mut self, x: i32, y: i32, z: f32, col: Rgba, write_depth: bool) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let idx = (y as usize) * (self.width as usize) + (x as usize);
        if z > self.depth[idx] {
            return;
        }
        let p = idx * 4;
        if col.3 == 255 {
            if write_depth {
                self.depth[idx] = z;
            }
            self.pixels[p] = col.0;
            self.pixels[p + 1] = col.1;
            self.pixels[p + 2] = col.2;
            self.pixels[p + 3] = 255;
        } else {
            let a = col.3 as f32 / 255.0;
            let inv = 1.0 - a;
            self.pixels[p] = (col.0 as f32 * a + self.pixels[p] as f32 * inv) as u8;
            self.pixels[p + 1] = (col.1 as f32 * a + self.pixels[p + 1] as f32 * inv) as u8;
            self.pixels[p + 2] = (col.2 as f32 * a + self.pixels[p + 2] as f32 * inv) as u8;
            self.pixels[p + 3] = 255;
        }
    }

    fn draw_line_2d(&mut self, a: [f32; 3], b: [f32; 3], col: Rgba, ignore_depth: bool) {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let steps = dx.abs().max(dy.abs()).ceil() as i32;
        if steps <= 0 {
            let z = if ignore_depth { -1.0 } else { a[2] - 0.0005 };
            self.plot(a[0] as i32, a[1] as i32, z, col, false);
            return;
        }
        let steps = steps.min(4096);
        let inv = 1.0 / (steps as f32);
        for i in 0..=steps {
            let t = i as f32 * inv;
            let x = (a[0] + dx * t) as i32;
            let y = (a[1] + dy * t) as i32;
            let z = if ignore_depth {
                -1.0
            } else {
                (a[2] + (b[2] - a[2]) * t) - 0.0004
            };
            self.plot(x, y, z, col, false);
        }
    }

    fn fill_circle_2d(&mut self, cx: f32, cy: f32, r: i32, col: Rgba) {
        let cxi = cx as i32;
        let cyi = cy as i32;
        let r2 = r * r;
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r2 {
                    self.plot(cxi + dx, cyi + dy, -1.0, col, false);
                }
            }
        }
    }

    fn fill_triangle(&mut self, p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], col: Rgba) {
        let min_x = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as i32;
        let max_x = p0[0]
            .max(p1[0])
            .max(p2[0])
            .ceil()
            .min((self.width as i32 - 1) as f32) as i32;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as i32;
        let max_y = p0[1]
            .max(p1[1])
            .max(p2[1])
            .ceil()
            .min((self.height as i32 - 1) as f32) as i32;

        if min_x > max_x || min_y > max_y {
            return;
        }

        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        if area.abs() < 1e-4 {
            return;
        }
        let inv_area = 1.0 / area;
        let write_depth = col.3 == 255;

        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let w0 = ((p1[0] - px) * (p2[1] - py) - (p1[1] - py) * (p2[0] - px)) * inv_area;
                if w0 < 0.0 {
                    continue;
                }
                let w1 = ((p2[0] - px) * (p0[1] - py) - (p2[1] - py) * (p0[0] - px)) * inv_area;
                if w1 < 0.0 {
                    continue;
                }
                let w2 = 1.0 - w0 - w1;
                if w2 < 0.0 {
                    continue;
                }
                let z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                self.plot(x, y, z, col, write_depth);
            }
        }
    }

    #[inline]
    fn project(&self, vp: Mat4, p: Vec3) -> Option<[f32; 3]> {
        let clip: Vec4 = vp * p.extend(1.0);
        if clip.w <= 0.1 {
            return None;
        }
        let inv_w = 1.0 / clip.w;
        let ndc_x = clip.x * inv_w;
        let ndc_y = clip.y * inv_w;
        let ndc_z = clip.z * inv_w;
        if !(-1.0..=1.0).contains(&ndc_z) {
            return None;
        }
        let sx = (ndc_x * 0.5 + 0.5) * self.width as f32;
        let sy = (0.5 - ndc_y * 0.5) * self.height as f32;
        Some([sx, sy, ndc_z])
    }

    fn draw_line_3d(&mut self, vp: Mat4, a: Vec3, b: Vec3, col: Rgba, ignore_depth: bool) {
        if let (Some(pa), Some(pb)) = (self.project(vp, a), self.project(vp, b)) {
            self.draw_line_2d(pa, pb, col, ignore_depth);
        }
    }
}

fn body_color(rec: &RenderBody, mode: ColorMode) -> Rgba {
    if rec.is_trigger {
        return Rgba::rgba(80, 225, 145, 75);
    }
    match mode {
        ColorMode::Default => match rec.body_type {
            BodyType::Static => Rgba::rgb(78, 86, 100),
            BodyType::Kinematic => Rgba::rgb(175, 125, 230),
            BodyType::Dynamic => {
                if rec.is_sleeping {
                    Rgba::rgb(78, 134, 184)
                } else {
                    Rgba::rgb(240, 158, 72)
                }
            }
        },
        ColorMode::SleepActivity => match rec.body_type {
            BodyType::Static => Rgba::rgb(75, 80, 92),
            BodyType::Kinematic => Rgba::rgb(150, 105, 215),
            BodyType::Dynamic => {
                if rec.is_sleeping {
                    Rgba::rgb(68, 124, 216)
                } else {
                    Rgba::rgb(78, 216, 118)
                }
            }
        },
        ColorMode::SpeedHeatmap => {
            if rec.body_type != BodyType::Dynamic {
                return Rgba::rgb(75, 80, 92);
            }
            let speed = rec.linear_velocity.length();
            let t = (speed / 20.0).clamp(0.0, 1.0);
            Rgba::rgb(
                (60.0 + 195.0 * t) as u8,
                (185.0 - 135.0 * t) as u8,
                (225.0 - 195.0 * t) as u8,
            )
        }
    }
}

fn draw_box_solid(
    fb: &mut SoftFramebuffer,
    vp: Mat4,
    eye: Vec3,
    pose: &Pose,
    he: Vec3,
    base_color: Rgba,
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
    let light_dir = Vec3::new(0.45, 0.82, 0.35).normalize();
    let edge_col = Rgba::rgba(18, 22, 28, 175);

    for (idxs, local_n) in faces {
        let world_n = pose.orientation * local_n;
        let face_center =
            (corners[idxs[0]] + corners[idxs[1]] + corners[idxs[2]] + corners[idxs[3]]) * 0.25;
        if world_n.dot(eye - face_center) <= 0.0 {
            continue;
        }
        let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
            fb.project(vp, corners[idxs[0]]),
            fb.project(vp, corners[idxs[1]]),
            fb.project(vp, corners[idxs[2]]),
            fb.project(vp, corners[idxs[3]]),
        ) else {
            continue;
        };
        let shade = 0.52 + 0.48 * world_n.dot(light_dir).max(0.0);
        let fill = Rgba::rgba(
            (base_color.0 as f32 * shade) as u8,
            (base_color.1 as f32 * shade) as u8,
            (base_color.2 as f32 * shade) as u8,
            base_color.3,
        );
        fb.fill_triangle(p0, p1, p2, fill);
        fb.fill_triangle(p0, p2, p3, fill);
        fb.draw_line_2d(p0, p1, edge_col, false);
        fb.draw_line_2d(p1, p2, edge_col, false);
        fb.draw_line_2d(p2, p3, edge_col, false);
        fb.draw_line_2d(p3, p0, edge_col, false);
    }
}

fn draw_wire_circle(
    fb: &mut SoftFramebuffer,
    vp: Mat4,
    center: Vec3,
    axes: (Vec3, Vec3),
    radius: f32,
    col: Rgba,
) {
    const SEGS: usize = 20;
    let (axis_u, axis_v) = axes;
    let mut prev: Option<[f32; 3]> = None;
    for i in 0..=SEGS {
        let ang = (i as f32 / SEGS as f32) * TAU;
        let wp = center + axis_u * (ang.cos() * radius) + axis_v * (ang.sin() * radius);
        let cur = fb.project(vp, wp);
        if let (Some(a), Some(b)) = (prev, cur) {
            fb.draw_line_2d(a, b, col, false);
        }
        prev = cur;
    }
}

fn draw_shape(
    fb: &mut SoftFramebuffer,
    vp: Mat4,
    eye: Vec3,
    shape: &Shape,
    pose: &Pose,
    color: Rgba,
) {
    match shape {
        Shape::Box { half_extents } => {
            draw_box_solid(fb, vp, eye, pose, *half_extents, color);
        }
        Shape::Sphere { radius } => {
            let ux = pose.orientation * Vec3::X;
            let uy = pose.orientation * Vec3::Y;
            let uz = pose.orientation * Vec3::Z;
            draw_wire_circle(fb, vp, pose.position, (ux, uy), *radius, color);
            draw_wire_circle(fb, vp, pose.position, (ux, uz), *radius, color);
            draw_wire_circle(fb, vp, pose.position, (uy, uz), *radius, color);
        }
        Shape::Capsule { radius, height } => {
            let ux = pose.orientation * Vec3::X;
            let uy = pose.orientation * Vec3::Y;
            let uz = pose.orientation * Vec3::Z;
            let half_h = *height * 0.5;
            let top = pose.position + uy * half_h;
            let bot = pose.position - uy * half_h;
            draw_wire_circle(fb, vp, top, (ux, uz), *radius, color);
            draw_wire_circle(fb, vp, bot, (ux, uz), *radius, color);
            draw_wire_circle(fb, vp, top, (ux, uy), *radius, color);
            draw_wire_circle(fb, vp, bot, (ux, uy), *radius, color);
            for dir in [ux, -ux, uz, -uz] {
                fb.draw_line_3d(vp, top + dir * *radius, bot + dir * *radius, color, false);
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
            draw_wire_circle(fb, vp, top, (ux, uz), *radius, color);
            draw_wire_circle(fb, vp, bot, (ux, uz), *radius, color);
            for dir in [ux, -ux, uz, -uz] {
                fb.draw_line_3d(vp, top + dir * *radius, bot + dir * *radius, color, false);
            }
        }
        Shape::Cone { radius, height } => {
            let ux = pose.orientation * Vec3::X;
            let uy = pose.orientation * Vec3::Y;
            let uz = pose.orientation * Vec3::Z;
            let base = pose.position + uy * Shape::cone_base_y(*height);
            let apex = pose.position + uy * Shape::cone_apex_y(*height);
            draw_wire_circle(fb, vp, base, (ux, uz), *radius, color);
            for dir in [ux, -ux, uz, -uz] {
                fb.draw_line_3d(vp, base + dir * *radius, apex, color, false);
            }
        }
        Shape::Triangle(tri) => {
            let a = pose.transform_point(tri.v0);
            let b = pose.transform_point(tri.v1);
            let c = pose.transform_point(tri.v2);
            fb.draw_line_3d(vp, a, b, color, false);
            fb.draw_line_3d(vp, b, c, color, false);
            fb.draw_line_3d(vp, c, a, color, false);
        }
        Shape::StaticMesh(mesh) => {
            let bounds = mesh.bounds();
            mesh.query_triangles(&bounds, |tri| {
                let a = pose.transform_point(tri.v0);
                let b = pose.transform_point(tri.v1);
                let c = pose.transform_point(tri.v2);
                fb.draw_line_3d(vp, a, b, color, false);
                fb.draw_line_3d(vp, b, c, color, false);
                fb.draw_line_3d(vp, c, a, color, false);
            });
        }
        Shape::Heightfield(hf) => {
            let bounds = hf.bounds();
            hf.query_triangles(&bounds, |tri| {
                let a = pose.transform_point(tri.v0);
                let b = pose.transform_point(tri.v1);
                let c = pose.transform_point(tri.v2);
                fb.draw_line_3d(vp, a, b, color, false);
                fb.draw_line_3d(vp, b, c, color, false);
                fb.draw_line_3d(vp, c, a, color, false);
            });
        }
        Shape::ConvexHull { vertices } => {
            if vertices.len() <= 24 {
                for i in 0..vertices.len() {
                    let a = pose.transform_point(vertices[i]);
                    for &vb in &vertices[i + 1..] {
                        let b = pose.transform_point(vb);
                        fb.draw_line_3d(vp, a, b, color, false);
                    }
                }
            }
            for v in vertices {
                if let Some(p) = fb.project(vp, pose.transform_point(*v)) {
                    fb.fill_circle_2d(p[0], p[1], 2, color);
                }
            }
        }
        Shape::Compound(children) => {
            for child in children {
                let child_pose = pose.compose(&child.local_pose);
                draw_shape(fb, vp, eye, &child.shape, &child_pose, color);
            }
        }
    }
}

pub fn render_frame_to_fb(
    fb: &mut SoftFramebuffer,
    camera: &OrbitCamera,
    frame: &RenderFrameData,
    opts: &DebugRenderOptions,
    bg_top: [u8; 3],
    bg_bottom: [u8; 3],
) {
    fb.clear(bg_top, bg_bottom);
    let aspect = fb.width as f32 / (fb.height.max(1) as f32);
    let vp = camera.view_proj(aspect);
    let eye = camera.eye();

    // 1. Opaque bodies first (Z-buffer handles exact occlusion)
    if opts.show_shapes {
        for rec in &frame.bodies {
            if rec.is_trigger {
                continue;
            }
            let color = body_color(rec, opts.color_mode);
            draw_shape(fb, vp, eye, &rec.shape, &rec.pose, color);
        }
    }

    // 2. Ground grid
    if opts.show_grid {
        let grid_col = Rgba::rgba(115, 130, 155, 95);
        for i in -16..=16 {
            let f = i as f32;
            fb.draw_line_3d(
                vp,
                Vec3::new(f, 0.008, -16.0),
                Vec3::new(f, 0.008, 16.0),
                grid_col,
                false,
            );
            fb.draw_line_3d(
                vp,
                Vec3::new(-16.0, 0.008, f),
                Vec3::new(16.0, 0.008, f),
                grid_col,
                false,
            );
        }
    }

    // 3. World axes
    if opts.show_axes {
        fb.draw_line_3d(vp, Vec3::ZERO, Vec3::X * 2.5, Rgba::rgb(235, 80, 85), true);
        fb.draw_line_3d(vp, Vec3::ZERO, Vec3::Y * 2.5, Rgba::rgb(85, 220, 105), true);
        fb.draw_line_3d(vp, Vec3::ZERO, Vec3::Z * 2.5, Rgba::rgb(80, 150, 245), true);
    }

    // 4. Translucent trigger volumes
    if opts.show_shapes {
        for rec in &frame.bodies {
            if rec.is_trigger {
                let color = body_color(rec, opts.color_mode);
                draw_shape(fb, vp, eye, &rec.shape, &rec.pose, color);
            }
        }
    }

    // 5. AABBs and Velocities
    for rec in &frame.bodies {
        if opts.show_aabbs {
            let aabb = rec.world_aabb;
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
            let s = Rgba::rgba(225, 215, 90, 180);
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
                fb.draw_line_3d(vp, c[i], c[j], s, false);
            }
        }
        if opts.show_velocities && rec.body_type == BodyType::Dynamic {
            let v = rec.linear_velocity;
            if v.length_squared() > 1e-4 {
                fb.draw_line_3d(
                    vp,
                    rec.pose.position,
                    rec.pose.position + v * 0.25,
                    Rgba::rgb(80, 225, 248),
                    false,
                );
            }
        }
    }

    // 6. Joints
    if opts.show_joints {
        for j in &frame.joints {
            fb.draw_line_3d(vp, j.pos_a, j.anchor_a, Rgba::rgb(245, 220, 90), true);
            fb.draw_line_3d(vp, j.pos_b, j.anchor_b, Rgba::rgb(245, 220, 90), true);
            fb.draw_line_3d(vp, j.anchor_a, j.anchor_b, Rgba::rgb(255, 120, 220), true);
        }
    }

    // 7. Contacts & Normals
    if opts.show_contacts {
        for cp in &frame.contacts {
            if let Some(p) = fb.project(vp, cp.position) {
                fb.fill_circle_2d(p[0], p[1], 2, Rgba::rgb(255, 70, 75));
            }
            fb.draw_line_3d(
                vp,
                cp.position,
                cp.position + cp.normal * 0.45,
                Rgba::rgb(255, 105, 105),
                true,
            );
        }
    }
}
