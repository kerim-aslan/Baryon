#![forbid(unsafe_code)]

mod renderer;
mod scenes;

use baryon_collision::{CollisionEvent, Shape};
use baryon_core::{Pose, SimulationSettings};
use baryon_dynamics::{PhysicsWorld, WorldSnapshot};
use glam::Vec3;
use nimbus::core::{
    Application, BoxConstraints, ButtonState, Cursor, DrawCtx, EventCtx, EventResponse,
    InputEvent, LayoutCtx, MethodTable, MouseButton, ObjectID, PropertyCtx, PropertyError,
    PropertyValue, Widget, WidgetRegistry, Window,
};
use nimbus::math::{Color, Rect, Vec2};
use nimbus::render2d::{Canvas2D, RectShape};
use nimbus::rhi_ash::{Allocator, CommandManager, Device, Image2, ImageView2, Sampler2};
use nimbus::theme::{ElevationTokens, Monet, MonetRole, RadiusTokens, StrokeTokens, Theme};
use nimbus::ui::{
    Button, MultiProgressBar, ProgressSegment, SpinBox, Switch, Text, Toast, ToastKind,
};
use nimbus_rhi::format::Format;
use nimbus_rhi::image::{Image2Desc, ImageTiling, ImageUsage};
use nimbus_rhi::manager::allocator::{AllocationCreate, AllocationLocation};
use nimbus_rhi::sampler::{SamplerAddressMode, SamplerFilter};
use nimbus_rhi::types::MsaaSamples;
use renderer::{
    render_frame_to_fb, ColorMode, DebugRenderOptions, OrbitCamera, RenderFrameData,
    SoftFramebuffer,
};
use scenes::{load_scene, SceneKind};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone)]
struct CommandSender {
    tx: Sender<PhysicsCommand>,
    sent: Arc<AtomicU64>,
}

impl CommandSender {
    fn send(&self, cmd: PhysicsCommand) {
        self.sent.fetch_add(1, Ordering::Release);
        let _ = self.tx.send(cmd);
    }
}

enum PhysicsCommand {
    TogglePause,
    SingleStep,
    ResetScene,
    SelectScene(SceneKind),
    SaveSnapshot,
    LoadSnapshot,
    DropBox,
    DropSphere,
    SetSimSpeed(f32),
    SetSleeping(bool),
    SetSpeculative(bool),
    SetGyro(bool),
    SetVelIters(usize),
    SetThreads(usize),
    Shutdown,
}

enum UiNotice {
    SyncSettings {
        settings: SimulationSettings,
        scene: SceneKind,
    },
    PauseChanged(bool),
    Toast {
        title: String,
        message: String,
        kind: ToastKind,
    },
}

struct ViewportShared {
    camera: OrbitCamera,
    width: u32,
    height: u32,
}

impl Default for ViewportShared {
    fn default() -> Self {
        Self {
            camera: OrbitCamera::default(),
            width: 840,
            height: 640,
        }
    }
}

struct UiLocalState {
    opts: DebugRenderOptions,
    is_dark: bool,
    palette_idx: i32,
}

impl Default for UiLocalState {
    fn default() -> Self {
        Self {
            opts: DebugRenderOptions::default(),
            is_dark: true,
            palette_idx: 0,
        }
    }
}

fn push_event_log(log: &mut VecDeque<String>, msg: String) {
    if log.len() >= 18 {
        log.pop_front();
    }
    log.push_back(msg);
}

fn step_physics_world(
    world: &mut PhysicsWorld,
    step_counter: &mut u64,
    event_log: &mut VecDeque<String>,
    dt: f32,
) {
    world.step(dt);
    *step_counter += 1;
    let sc = *step_counter;

    let events: Vec<String> = world
        .last_collision_events()
        .iter()
        .take(6)
        .map(|ev| match ev {
            CollisionEvent::CollisionEnter { body_a, body_b, .. } => {
                format!("[#{}] Enter {:?} <-> {:?}", sc, body_a, body_b)
            }
            CollisionEvent::CollisionExit { body_a, body_b } => {
                format!("[#{}] Exit  {:?} <-> {:?}", sc, body_a, body_b)
            }
            CollisionEvent::TriggerEnter { body_a, body_b } => {
                format!("[#{}] Trig+ {:?} <- {:?}", sc, body_a, body_b)
            }
            CollisionEvent::TriggerExit { body_a, body_b } => {
                format!("[#{}] Trig- {:?} <- {:?}", sc, body_a, body_b)
            }
        })
        .collect();
    for msg in events {
        push_event_log(event_log, msg);
    }

    let breaks: Vec<String> = world
        .last_joint_break_events()
        .iter()
        .map(|ev| {
            format!(
                "[#{}] JOINT BROKEN {:?} (imp={:.1})",
                sc, ev.joint, ev.break_impulse
            )
        })
        .collect();
    for msg in breaks {
        push_event_log(event_log, msg);
    }
}

fn spawn_physics_thread(
    cmd_rx: Receiver<PhysicsCommand>,
    ui_tx: Sender<UiNotice>,
    latest_frame: Arc<Mutex<Arc<RenderFrameData>>>,
    done_cmd_seq: Arc<AtomicU64>,
) -> thread::JoinHandle<()> {
    thread::Builder::new()
        .name("baryon-physics".to_owned())
        .spawn(move || {
            let mut world = PhysicsWorld::new();
            let mut current_scene = SceneKind::BoxStacking;
            load_scene(&mut world, current_scene);

            let mut paused = false;
            let mut sim_speed = 1.0_f32;
            let mut saved_snapshot: Option<WorldSnapshot> = None;
            let mut event_log: VecDeque<String> = VecDeque::with_capacity(32);
            let mut step_counter = 0_u64;
            push_event_log(&mut event_log, format!("Loaded: {}", current_scene.name()));

            let publish = |w: &PhysicsWorld,
                           sc: u64,
                           is_paused: bool,
                           log: &VecDeque<String>,
                           slot: &Arc<Mutex<Arc<RenderFrameData>>>| {
                let snap = Arc::new(RenderFrameData::from_world(
                    w,
                    sc,
                    is_paused,
                    log.iter().cloned().collect(),
                ));
                if let Ok(mut guard) = slot.lock() {
                    *guard = snap;
                }
            };

            let _ = ui_tx.send(UiNotice::SyncSettings {
                settings: world.settings().clone(),
                scene: current_scene,
            });
            publish(&world, step_counter, paused, &event_log, &latest_frame);

            let mut last_tick = Instant::now();
            let target_frame = Duration::from_micros(16_667);

            loop {
                // Drain all pending UI commands without blocking when running,
                // or sleep gently waiting for a command when paused.
                let mut should_exit = false;
                let mut state_mutated = false;

                let first_cmd = if paused {
                    match cmd_rx.recv_timeout(Duration::from_millis(16)) {
                        Ok(cmd) => Some(cmd),
                        Err(mpsc::RecvTimeoutError::Timeout) => None,
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            should_exit = true;
                            None
                        }
                    }
                } else {
                    match cmd_rx.try_recv() {
                        Ok(cmd) => Some(cmd),
                        Err(mpsc::TryRecvError::Empty) => None,
                        Err(mpsc::TryRecvError::Disconnected) => {
                            should_exit = true;
                            None
                        }
                    }
                };

                let mut pending = Vec::new();
                if let Some(c) = first_cmd {
                    pending.push(c);
                }
                while let Ok(c) = cmd_rx.try_recv() {
                    pending.push(c);
                }

                let pending_count = pending.len() as u64;
                for cmd in pending {
                    match cmd {
                        PhysicsCommand::TogglePause => {
                            paused = !paused;
                            last_tick = Instant::now();
                            let _ = ui_tx.send(UiNotice::PauseChanged(paused));
                            state_mutated = true;
                        }
                        PhysicsCommand::SingleStep => {
                            paused = true;
                            let _ = ui_tx.send(UiNotice::PauseChanged(true));
                            let dt = world.settings().fixed_time_step;
                            step_physics_world(&mut world, &mut step_counter, &mut event_log, dt);
                            state_mutated = true;
                        }
                        PhysicsCommand::ResetScene => {
                            load_scene(&mut world, current_scene);
                            event_log.clear();
                            step_counter = 0;
                            saved_snapshot = None;
                            push_event_log(
                                &mut event_log,
                                format!("Reset: {}", current_scene.name()),
                            );
                            last_tick = Instant::now();
                            let _ = ui_tx.send(UiNotice::SyncSettings {
                                settings: world.settings().clone(),
                                scene: current_scene,
                            });
                            let _ = ui_tx.send(UiNotice::Toast {
                                title: "Scene Reset".to_owned(),
                                message: current_scene.name().to_owned(),
                                kind: ToastKind::Info,
                            });
                            state_mutated = true;
                        }
                        PhysicsCommand::SelectScene(scene) => {
                            current_scene = scene;
                            load_scene(&mut world, current_scene);
                            event_log.clear();
                            step_counter = 0;
                            saved_snapshot = None;
                            push_event_log(
                                &mut event_log,
                                format!("Loaded: {}", current_scene.name()),
                            );
                            last_tick = Instant::now();
                            let _ = ui_tx.send(UiNotice::SyncSettings {
                                settings: world.settings().clone(),
                                scene: current_scene,
                            });
                            let _ = ui_tx.send(UiNotice::Toast {
                                title: "Scene Loaded".to_owned(),
                                message: current_scene.name().to_owned(),
                                kind: ToastKind::Info,
                            });
                            state_mutated = true;
                        }
                        PhysicsCommand::SaveSnapshot => {
                            saved_snapshot = Some(world.save_snapshot());
                            push_event_log(&mut event_log, "Snapshot saved.".to_owned());
                            let _ = ui_tx.send(UiNotice::Toast {
                                title: "Snapshot Saved".to_owned(),
                                message: "Current physics state captured.".to_owned(),
                                kind: ToastKind::Success,
                            });
                            state_mutated = true;
                        }
                        PhysicsCommand::LoadSnapshot => {
                            if let Some(snap) = saved_snapshot.as_ref() {
                                world.load_snapshot(snap);
                                push_event_log(&mut event_log, "Snapshot restored.".to_owned());
                                let _ = ui_tx.send(UiNotice::Toast {
                                    title: "Snapshot Restored".to_owned(),
                                    message: "World state restored from snapshot.".to_owned(),
                                    kind: ToastKind::Info,
                                });
                            } else {
                                let _ = ui_tx.send(UiNotice::Toast {
                                    title: "No Snapshot".to_owned(),
                                    message: "Save a snapshot first.".to_owned(),
                                    kind: ToastKind::Warning,
                                });
                            }
                            state_mutated = true;
                        }
                        PhysicsCommand::DropBox => {
                            let _ = world.create_body(
                                Pose::from_position(Vec3::new(0.0, 8.0, 0.0)),
                                Shape::Box {
                                    half_extents: Vec3::splat(0.45),
                                },
                            );
                            push_event_log(&mut event_log, "Dropped Box at (0, 8, 0)".to_owned());
                            state_mutated = true;
                        }
                        PhysicsCommand::DropSphere => {
                            let _ = world.create_body(
                                Pose::from_position(Vec3::new(0.2, 8.0, 0.0)),
                                Shape::Sphere { radius: 0.45 },
                            );
                            push_event_log(
                                &mut event_log,
                                "Dropped Sphere at (0.2, 8, 0)".to_owned(),
                            );
                            state_mutated = true;
                        }
                        PhysicsCommand::SetSimSpeed(v) => {
                            sim_speed = v.clamp(0.1, 2.0);
                        }
                        PhysicsCommand::SetSleeping(v) => {
                            let mut cfg = world.settings().clone();
                            cfg.enable_sleeping = v;
                            world.set_settings(cfg);
                        }
                        PhysicsCommand::SetSpeculative(v) => {
                            let mut cfg = world.settings().clone();
                            cfg.enable_speculative_contacts = v;
                            world.set_settings(cfg);
                        }
                        PhysicsCommand::SetGyro(v) => {
                            let mut cfg = world.settings().clone();
                            cfg.enable_gyroscopic_torque = v;
                            world.set_settings(cfg);
                        }
                        PhysicsCommand::SetVelIters(v) => {
                            let mut cfg = world.settings().clone();
                            cfg.velocity_iterations = v.clamp(4, 40);
                            world.set_settings(cfg);
                        }
                        PhysicsCommand::SetThreads(v) => {
                            let mut cfg = world.settings().clone();
                            cfg.thread_count = v.clamp(1, 8);
                            world.set_settings(cfg);
                        }
                        PhysicsCommand::Shutdown => {
                            should_exit = true;
                        }
                    }
                }

                if should_exit {
                    break;
                }

                if !paused {
                    let now = Instant::now();
                    let real_dt = (now - last_tick).as_secs_f32().clamp(0.0, 0.05);
                    if real_dt >= 0.004 {
                        last_tick = now;
                        let dt = real_dt * sim_speed;
                        if dt > 0.0 {
                            step_physics_world(&mut world, &mut step_counter, &mut event_log, dt);
                            state_mutated = true;
                        }
                    }
                }

                if state_mutated {
                    publish(&world, step_counter, paused, &event_log, &latest_frame);
                }

                if pending_count > 0 {
                    done_cmd_seq.fetch_add(pending_count, Ordering::Release);
                }

                if !paused {
                    let elapsed = last_tick.elapsed();
                    if elapsed < target_frame {
                        thread::sleep((target_frame - elapsed).min(Duration::from_millis(4)));
                    }
                }
            }
        })
        .expect("Failed to spawn baryon-physics thread")
}

/// Custom Nimbus widget hosting the 3D GPU-backed physics framebuffer with full LMB/RMB/MMB/Scroll camera control.
struct PhysicsViewportWidget {
    viewport_shared: Arc<Mutex<ViewportShared>>,
    gpu_tex: Option<GpuViewportTexture>,
    texture_id: Option<u32>,
    corner_radius: f32,
    border_width: f32,
    shadow_blur: f32,
    drag_button: Option<MouseButton>,
    last_pointer: Vec2<f32>,
    last_bounds: Cell<Rect<f32>>,
}

impl PhysicsViewportWidget {
    fn new(viewport_shared: Arc<Mutex<ViewportShared>>) -> Self {
        Self {
            viewport_shared,
            gpu_tex: None,
            texture_id: None,
            corner_radius: 16.0,
            border_width: 1.5,
            shadow_blur: 8.0,
            drag_button: None,
            last_pointer: Vec2::ZERO,
            last_bounds: Cell::new(Rect::ZERO),
        }
    }
}

impl Widget for PhysicsViewportWidget {
    fn layout(&mut self, _ctx: &mut LayoutCtx, constraints: BoxConstraints) -> Vec2<f32> {
        let w = if constraints.max_width.is_finite() {
            constraints.max_width
        } else {
            640.0
        };
        let h = if constraints.max_height.is_finite() {
            constraints.max_height
        } else {
            480.0
        };
        let size = constraints.constrain(Vec2::new(w.max(64.0), h.max(64.0)));
        if let Ok(mut vp) = self.viewport_shared.lock() {
            vp.width = (size.x as u32).clamp(160, 1280);
            vp.height = (size.y as u32).clamp(120, 960);
        }
        size
    }

    fn draw(&self, ctx: &DrawCtx, canvas: &mut Canvas2D) {
        self.last_bounds.set(ctx.bounds);
        let monet = &ctx.theme.monet;
        let border_col = monet[MonetRole::SurfaceOutline];

        if let Some(tex_id) = self.texture_id {
            let mut shape = RectShape::new(ctx.bounds, Color::WHITE)
                .radius(self.corner_radius)
                .texture(tex_id);
            if self.border_width > 0.0 {
                shape = shape.border(border_col, self.border_width);
            }
            if self.shadow_blur > 0.0 {
                shape = shape.shadow(
                    monet[MonetRole::Shadow],
                    Vec2::new(0.0, 4.0),
                    self.shadow_blur,
                );
            }
            canvas.draw(shape);
        } else {
            let shape = RectShape::new(ctx.bounds, monet[MonetRole::SurfaceContainerLowest])
                .radius(self.corner_radius)
                .border(border_col, self.border_width);
            canvas.draw(shape);
        }
    }

    fn cursor(&self) -> Cursor {
        if self.drag_button.is_some() {
            Cursor::Grabbing
        } else {
            Cursor::Grab
        }
    }

    fn handle_event(&mut self, ctx: &mut EventCtx, event: &InputEvent) -> EventResponse {
        match event {
            InputEvent::PointerButton {
                button,
                state,
                position,
            } => match state {
                ButtonState::Pressed => {
                    if matches!(
                        button,
                        MouseButton::Left | MouseButton::Right | MouseButton::Middle
                    ) {
                        self.drag_button = Some(*button);
                        self.last_pointer = *position;
                        ctx.request_redraw();
                        return EventResponse::Handled;
                    }
                }
                ButtonState::Released => {
                    if self.drag_button == Some(*button) {
                        self.drag_button = None;
                        ctx.request_redraw();
                        return EventResponse::Handled;
                    }
                }
            },
            InputEvent::PointerMoved { position } => {
                if let Some(btn) = self.drag_button {
                    let dx = position.x - self.last_pointer.x;
                    let dy = position.y - self.last_pointer.y;
                    self.last_pointer = *position;
                    if let Ok(mut vp) = self.viewport_shared.lock() {
                        match btn {
                            MouseButton::Left => vp.camera.orbit(dx, dy),
                            MouseButton::Right | MouseButton::Middle => vp.camera.pan(dx, dy),
                            _ => {}
                        }
                    }
                    ctx.request_redraw();
                    return EventResponse::Handled;
                }
            }
            InputEvent::PointerScroll { delta } => {
                if delta.y.abs() > 0.0 {
                    if let Ok(mut vp) = self.viewport_shared.lock() {
                        vp.camera.zoom(delta.y * 12.0);
                    }
                    ctx.request_redraw();
                    return EventResponse::Handled;
                }
            }
            _ => {}
        }
        EventResponse::Ignored
    }

    fn set_property(
        &mut self,
        key: &str,
        value: &PropertyValue,
        _ctx: &PropertyCtx,
    ) -> Result<(), PropertyError> {
        match key {
            "corner_radius" => self.corner_radius = value.expect_f32()?,
            "border_width" => self.border_width = value.expect_f32()?,
            "shadow_blur" => self.shadow_blur = value.expect_f32()?,
            _ => return Err(PropertyError::NotFound),
        }
        Ok(())
    }
}

struct GpuViewportTexture {
    // Drop order matters in Rust (top-to-bottom):
    // sampler & view before image, and image before allocator!
    #[allow(dead_code)]
    sampler: Sampler2,
    #[allow(dead_code)]
    view: ImageView2,
    image: Image2,
    allocator: Allocator,
    texture_id: u32,
    width: u32,
    height: u32,
}

impl GpuViewportTexture {
    fn new(device: &Device, width: u32, height: u32) -> Self {
        let allocator = Allocator::new(device);
        let (image, view, sampler, texture_id) =
            Self::create_resources(device, &allocator, width, height);
        Self {
            sampler,
            view,
            image,
            allocator,
            texture_id,
            width,
            height,
        }
    }

    fn create_resources(
        device: &Device,
        allocator: &Allocator,
        width: u32,
        height: u32,
    ) -> (Image2, ImageView2, Sampler2, u32) {
        let desc = Image2Desc {
            width: width.max(1),
            height: height.max(1),
            format: Format::V4Norm8U,
            usage: ImageUsage::Sampled | ImageUsage::TransferDst,
            tiling: ImageTiling::Optimal,
            create: AllocationCreate::empty(),
            location: AllocationLocation::PreferDevice,
            samples: MsaaSamples::Off,
        };
        let image = allocator.alloc_image2(&desc);
        let view = device
            .create_image_view(&image, Format::V4Norm8U)
            .expect("Failed to create viewport image view");
        let sampler = allocator.alloc_sampler2(
            [SamplerAddressMode::ClampToEdge; 3],
            SamplerFilter::Linear,
            SamplerFilter::Linear,
        );
        let texture_id = device.write_texture_descriptor(&view, &sampler);
        (image, view, sampler, texture_id)
    }

    fn ensure_size(&mut self, device: &Device, width: u32, height: u32) -> bool {
        let w = width.max(1);
        let h = height.max(1);
        if self.width == w && self.height == h {
            return false;
        }
        device.wait_idle();
        let (image, view, sampler, texture_id) =
            Self::create_resources(device, &self.allocator, w, h);
        self.sampler = sampler;
        self.view = view;
        self.image = image;
        self.texture_id = texture_id;
        self.width = w;
        self.height = h;
        true
    }

    fn upload(&self, device: &Device, cmd_manager: &CommandManager, pixels: &[u8]) {
        let _ = device.upload_image_data(
            &self.allocator,
            cmd_manager.raw(),
            &self.image,
            self.width,
            self.height,
            pixels,
        );
    }
}

fn make_monet(palette: i32, is_dark: bool) -> Monet {
    match palette {
        1 => Monet::new(
            Color::from_oklch(0.68, 0.14, 65.0),
            Color::from_oklch(0.56, 0.05, 65.0),
            Color::from_oklch(0.54, 0.07, 300.0),
            is_dark,
        ),
        2 => Monet::new(
            Color::from_oklch(0.64, 0.13, 148.0),
            Color::from_oklch(0.56, 0.05, 135.0),
            Color::from_oklch(0.62, 0.10, 95.0),
            is_dark,
        ),
        3 => Monet::new(
            Color::from_oklch(0.66, 0.15, 355.0),
            Color::from_oklch(0.58, 0.06, 330.0),
            Color::from_oklch(0.62, 0.11, 35.0),
            is_dark,
        ),
        _ => Monet::new(
            Color::from_oklch(0.66, 0.14, 240.0),
            Color::from_oklch(0.58, 0.06, 215.0),
            Color::from_oklch(0.62, 0.11, 175.0),
            is_dark,
        ),
    }
}

#[derive(Clone, Copy)]
struct UiNodes {
    viewport: Option<ObjectID>,
    status_badge: Option<ObjectID>,
    btn_play_pause: Option<ObjectID>,
    scene_desc: Option<ObjectID>,
    speed_label: Option<ObjectID>,
    sw_sleeping: Option<ObjectID>,
    sw_speculative: Option<ObjectID>,
    sw_gyro: Option<ObjectID>,
    spin_vel_iters: Option<ObjectID>,
    spin_threads: Option<ObjectID>,
    profiler_bar: Option<ObjectID>,
    prof_counts: Option<ObjectID>,
    prof_manifolds: Option<ObjectID>,
    prof_total: Option<ObjectID>,
    prof_integrator: Option<ObjectID>,
    prof_collision: Option<ObjectID>,
    prof_solver: Option<ObjectID>,
    event_lines: [Option<ObjectID>; 10],
}

fn sync_settings_widgets(
    tree: &mut nimbus::core::UiTree,
    nodes: UiNodes,
    s: &SimulationSettings,
    desc: &str,
) {
    if let Some(id) = nodes.sw_sleeping {
        if let Some(sw) = tree.get_widget_mut::<Switch>(id) {
            sw.checked = s.enable_sleeping;
        }
    }
    if let Some(id) = nodes.sw_speculative {
        if let Some(sw) = tree.get_widget_mut::<Switch>(id) {
            sw.checked = s.enable_speculative_contacts;
        }
    }
    if let Some(id) = nodes.sw_gyro {
        if let Some(sw) = tree.get_widget_mut::<Switch>(id) {
            sw.checked = s.enable_gyroscopic_torque;
        }
    }
    if let Some(id) = nodes.spin_vel_iters {
        if let Some(sp) = tree.get_widget_mut::<SpinBox>(id) {
            sp.value = s.velocity_iterations as i64;
        }
    }
    if let Some(id) = nodes.spin_threads {
        if let Some(sp) = tree.get_widget_mut::<SpinBox>(id) {
            sp.value = s.thread_count as i64;
        }
    }
    if let Some(id) = nodes.scene_desc {
        if let Some(txt) = tree.get_widget_mut::<Text>(id) {
            txt.text = desc.to_owned();
        }
    }
}

fn update_ui_readouts(tree: &mut nimbus::core::UiTree, nodes: UiNodes, frame: &RenderFrameData) {
    let p = &frame.profile;
    if let Some(id) = nodes.status_badge {
        if let Some(txt) = tree.get_widget_mut::<Text>(id) {
            let mode = if frame.paused { "PAUSED" } else { "LIVE  " };
            txt.text = format!(
                "{} | Step: {:05} | {:05.2} ms",
                mode, frame.step_counter, p.total_ms
            );
        }
    }
    if let Some(id) = nodes.prof_counts {
        if let Some(txt) = tree.get_widget_mut::<Text>(id) {
            txt.text = format!(
                "Bodies: {:4} | Joints: {:2} | Isl: {:2}",
                frame.body_count, frame.joint_count, p.island_count
            );
        }
    }
    if let Some(id) = nodes.prof_manifolds {
        if let Some(txt) = tree.get_widget_mut::<Text>(id) {
            txt.text = format!(
                "Man: {:4} (Pts: {:4}) | BP: {:4}",
                p.manifold_count, p.contact_count, p.broadphase_pair_count
            );
        }
    }
    if let Some(id) = nodes.prof_total {
        if let Some(txt) = tree.get_widget_mut::<Text>(id) {
            txt.text = format!("Total: {:.3} ms", p.total_ms);
        }
    }
    if let Some(id) = nodes.prof_integrator {
        if let Some(txt) = tree.get_widget_mut::<Text>(id) {
            txt.text = format!(
                "Integ: {:.3} ms | CCD: {:.3} ms",
                p.integrator_ms, p.ccd_ms
            );
        }
    }
    if let Some(id) = nodes.prof_collision {
        if let Some(txt) = tree.get_widget_mut::<Text>(id) {
            txt.text = format!(
                "Broad: {:.3} ms | Narr: {:.3} ms",
                p.broadphase_ms, p.narrowphase_ms
            );
        }
    }
    if let Some(id) = nodes.prof_solver {
        if let Some(txt) = tree.get_widget_mut::<Text>(id) {
            txt.text = format!(
                "Isl:   {:.3} ms | Solv: {:.3} ms",
                p.island_ms, p.solver_ms
            );
        }
    }
    if let Some(id) = nodes.profiler_bar {
        if let Some(bar) = tree.get_widget_mut::<MultiProgressBar>(id) {
            let total = (p.total_ms as f32).max(0.05);
            bar.max = Some(total);
            bar.segments = vec![
                ProgressSegment::new(
                    (p.integrator_ms + p.ccd_ms) as f32,
                    Some(Color::new(0.32, 0.78, 0.96, 1.0)),
                ),
                ProgressSegment::new(
                    p.broadphase_ms as f32,
                    Some(Color::new(0.42, 0.85, 0.55, 1.0)),
                ),
                ProgressSegment::new(
                    p.narrowphase_ms as f32,
                    Some(Color::new(0.95, 0.72, 0.30, 1.0)),
                ),
                ProgressSegment::new(
                    (p.island_ms + p.solver_ms) as f32,
                    Some(Color::new(0.95, 0.42, 0.46, 1.0)),
                ),
            ];
        }
    }
    for (slot, id_opt) in nodes.event_lines.iter().enumerate() {
        if let Some(id) = *id_opt {
            if let Some(txt) = tree.get_widget_mut::<Text>(id) {
                let line = frame
                    .event_lines
                    .iter()
                    .rev()
                    .nth(slot)
                    .map(|s| {
                        if s.len() > 32 {
                            format!("{}..", &s[..30])
                        } else {
                            s.clone()
                        }
                    })
                    .unwrap_or_else(|| " ".to_owned());
                txt.text = line;
            }
        }
    }
}

fn main() {
    nimbus::except::start();

    // Decoupled Physics Thread <-> UI/Render Thread channels & double-buffered frame snapshot.
    let (raw_cmd_tx, cmd_rx) = mpsc::channel::<PhysicsCommand>();
    let sent_cmd_seq = Arc::new(AtomicU64::new(0));
    let done_cmd_seq = Arc::new(AtomicU64::new(0));
    let cmd_tx = CommandSender {
        tx: raw_cmd_tx,
        sent: sent_cmd_seq.clone(),
    };
    let (ui_tx, ui_rx) = mpsc::channel::<UiNotice>();
    let initial_frame = Arc::new(RenderFrameData {
        bodies: Vec::new(),
        joints: Vec::new(),
        contacts: Vec::new(),
        profile: Default::default(),
        body_count: 0,
        joint_count: 0,
        step_counter: 0,
        paused: false,
        event_lines: Vec::new(),
    });
    let latest_frame = Arc::new(Mutex::new(initial_frame));
    let physics_handle = spawn_physics_thread(
        cmd_rx,
        ui_tx,
        latest_frame.clone(),
        done_cmd_seq.clone(),
    );

    let ui_state = Rc::new(RefCell::new(UiLocalState::default()));
    let viewport_shared = Arc::new(Mutex::new(ViewportShared::default()));
    let vp_for_widget = viewport_shared.clone();

    {
        let mut registry = WidgetRegistry::global().write().unwrap();
        nimbus::ui::register_widgets(&mut registry);
        registry.register("baryon::viewport", move || {
            Box::new(PhysicsViewportWidget::new(vp_for_widget.clone()))
        });
    }

    let theme = Theme {
        elevation: ElevationTokens::default(),
        radius: RadiusTokens::default(),
        stroke: StrokeTokens::default(),
        monet: make_monet(0, true),
    };

    let mut app = Application::new(theme);
    let app_theme = app.theme.clone();
    let app_tasks = app.task_queue();

    let main_handle = app.create_window(Window::new(
        "Baryon 3D Physics Debugger (Nimbus)",
        1480,
        880,
    ));
    let main_window = app.window_mut(main_handle).unwrap();
    let tasks = main_window.task_queue();

    let nodes_cell = Rc::new(Cell::new(UiNodes {
        viewport: None,
        status_badge: None,
        btn_play_pause: None,
        scene_desc: None,
        speed_label: None,
        sw_sleeping: None,
        sw_speculative: None,
        sw_gyro: None,
        spin_vel_iters: None,
        spin_threads: None,
        profiler_bar: None,
        prof_counts: None,
        prof_manifolds: None,
        prof_total: None,
        prof_integrator: None,
        prof_collision: None,
        prof_solver: None,
        event_lines: [None; 10],
    }));

    let mut events = MethodTable::new();

    // Transport & World actions (non-blocking channel sends to Physics thread)
    {
        let tx = cmd_tx.clone();
        events.register("TogglePause", move || {
            let _ = tx.send(PhysicsCommand::TogglePause);
        });
    }
    {
        let tx = cmd_tx.clone();
        events.register("SingleStep", move || {
            let _ = tx.send(PhysicsCommand::SingleStep);
        });
    }
    {
        let tx = cmd_tx.clone();
        events.register("ResetScene", move || {
            let _ = tx.send(PhysicsCommand::ResetScene);
        });
    }
    {
        let tx = cmd_tx.clone();
        events.register("SaveSnapshot", move || {
            let _ = tx.send(PhysicsCommand::SaveSnapshot);
        });
    }
    {
        let tx = cmd_tx.clone();
        events.register("LoadSnapshot", move || {
            let _ = tx.send(PhysicsCommand::LoadSnapshot);
        });
    }
    {
        let tx = cmd_tx.clone();
        events.register("DropBox", move || {
            let _ = tx.send(PhysicsCommand::DropBox);
        });
    }
    {
        let tx = cmd_tx.clone();
        events.register("DropSphere", move || {
            let _ = tx.send(PhysicsCommand::DropSphere);
        });
    }
    {
        let vp_cam = viewport_shared.clone();
        events.register("ResetCamera", move || {
            if let Ok(mut vp) = vp_cam.lock() {
                vp.camera.reset();
            }
        });
    }
    {
        let tx = cmd_tx.clone();
        events.register("SelectScene", move |idx: usize, _label: String| {
            if let Some(&scene) = SceneKind::ALL.get(idx) {
                let _ = tx.send(PhysicsCommand::SelectScene(scene));
            }
        });
    }

    // Simulation Controls
    {
        let tx = cmd_tx.clone();
        let tq = tasks.clone();
        let nc = nodes_cell.clone();
        events.register("SetSimSpeed", move |val: f32| {
            let clamped = val.clamp(0.1, 2.0);
            let _ = tx.send(PhysicsCommand::SetSimSpeed(clamped));
            let lbl_id = nc.get().speed_label;
            tq.push_tree(move |tree| {
                if let Some(id) = lbl_id {
                    if let Some(txt) = tree.get_widget_mut::<Text>(id) {
                        txt.text = format!("Speed: {:.2}x", clamped);
                    }
                }
            });
        });
    }
    {
        let tx = cmd_tx.clone();
        events.register("ToggleSleeping", move |checked: bool| {
            let _ = tx.send(PhysicsCommand::SetSleeping(checked));
        });
    }
    {
        let tx = cmd_tx.clone();
        events.register("ToggleSpeculative", move |checked: bool| {
            let _ = tx.send(PhysicsCommand::SetSpeculative(checked));
        });
    }
    {
        let tx = cmd_tx.clone();
        events.register("ToggleGyro", move |checked: bool| {
            let _ = tx.send(PhysicsCommand::SetGyro(checked));
        });
    }
    {
        let tx = cmd_tx.clone();
        events.register("SetVelIters", move |val: i64| {
            let _ = tx.send(PhysicsCommand::SetVelIters(val.clamp(4, 40) as usize));
        });
    }
    {
        let tx = cmd_tx.clone();
        events.register("SetThreads", move |val: i64| {
            let _ = tx.send(PhysicsCommand::SetThreads(val.clamp(1, 8) as usize));
        });
    }

    // Visualization Controls (purely UI/Render-side)
    {
        let st = ui_state.clone();
        events.register("SetColorMode", move |idx: i32, _label: String| {
            st.borrow_mut().opts.color_mode = match idx {
                1 => ColorMode::SleepActivity,
                2 => ColorMode::SpeedHeatmap,
                _ => ColorMode::Default,
            };
        });
    }
    {
        let st = ui_state.clone();
        events.register("ToggleGrid", move |v: bool| {
            st.borrow_mut().opts.show_grid = v;
        });
    }
    {
        let st = ui_state.clone();
        events.register("ToggleAxes", move |v: bool| {
            st.borrow_mut().opts.show_axes = v;
        });
    }
    {
        let st = ui_state.clone();
        events.register("ToggleShapes", move |v: bool| {
            st.borrow_mut().opts.show_shapes = v;
        });
    }
    {
        let st = ui_state.clone();
        events.register("ToggleAabbs", move |v: bool| {
            st.borrow_mut().opts.show_aabbs = v;
        });
    }
    {
        let st = ui_state.clone();
        events.register("ToggleContacts", move |v: bool| {
            st.borrow_mut().opts.show_contacts = v;
        });
    }
    {
        let st = ui_state.clone();
        events.register("ToggleVelocities", move |v: bool| {
            st.borrow_mut().opts.show_velocities = v;
        });
    }
    {
        let st = ui_state.clone();
        events.register("ToggleJoints", move |v: bool| {
            st.borrow_mut().opts.show_joints = v;
        });
    }

    // Theme Controls
    {
        let st = ui_state.clone();
        let atq = app_tasks.clone();
        events.register("ChangePalette", move |idx: i32, _label: String| {
            let dark = {
                let mut s = st.borrow_mut();
                s.palette_idx = idx;
                s.is_dark
            };
            atq.push_theme(move |theme| {
                theme.monet = make_monet(idx, dark);
            });
        });
    }
    {
        let st = ui_state.clone();
        let atq = app_tasks.clone();
        events.register("ChangeThemeMode", move |idx: i32, _label: String| {
            let dark = idx == 0;
            let pal = {
                let mut s = st.borrow_mut();
                s.is_dark = dark;
                s.palette_idx
            };
            atq.push_theme(move |theme| {
                theme.monet = make_monet(pal, dark);
            });
        });
    }

    let scene = nimbus::qdl::load_into_tree(
        include_str!("debugger.qdl"),
        main_window.tree_mut(),
        &app_theme,
        &events,
    )
    .expect("Failed to load debugger.qdl");

    let nodes = UiNodes {
        viewport: scene.named_nodes.get("physics_viewport").copied(),
        status_badge: scene.named_nodes.get("status_badge").copied(),
        btn_play_pause: scene.named_nodes.get("btn_play_pause").copied(),
        scene_desc: scene.named_nodes.get("scene_desc").copied(),
        speed_label: scene.named_nodes.get("speed_label").copied(),
        sw_sleeping: scene.named_nodes.get("sw_sleeping").copied(),
        sw_speculative: scene.named_nodes.get("sw_speculative").copied(),
        sw_gyro: scene.named_nodes.get("sw_gyro").copied(),
        spin_vel_iters: scene.named_nodes.get("spin_vel_iters").copied(),
        spin_threads: scene.named_nodes.get("spin_threads").copied(),
        profiler_bar: scene.named_nodes.get("profiler_bar").copied(),
        prof_counts: scene.named_nodes.get("prof_counts").copied(),
        prof_manifolds: scene.named_nodes.get("prof_manifolds").copied(),
        prof_total: scene.named_nodes.get("prof_total").copied(),
        prof_integrator: scene.named_nodes.get("prof_integrator").copied(),
        prof_collision: scene.named_nodes.get("prof_collision").copied(),
        prof_solver: scene.named_nodes.get("prof_solver").copied(),
        event_lines: [
            scene.named_nodes.get("ev_0").copied(),
            scene.named_nodes.get("ev_1").copied(),
            scene.named_nodes.get("ev_2").copied(),
            scene.named_nodes.get("ev_3").copied(),
            scene.named_nodes.get("ev_4").copied(),
            scene.named_nodes.get("ev_5").copied(),
            scene.named_nodes.get("ev_6").copied(),
            scene.named_nodes.get("ev_7").copied(),
            scene.named_nodes.get("ev_8").copied(),
            scene.named_nodes.get("ev_9").copied(),
        ],
    };
    nodes_cell.set(nodes);

    // UI/Render Pre-Render Loop: grabs the latest published RenderFrameData in O(1) without blocking physics.
    let ui_render = ui_state.clone();
    let vp_render = viewport_shared.clone();
    let frame_slot = latest_frame.clone();
    let mut fb = SoftFramebuffer::new(840, 640);

    app.set_on_pre_render(move |device, cmd_manager, window| {
        // Apply any pending notifications from the Physics thread.
        while let Ok(notice) = ui_rx.try_recv() {
            match notice {
                UiNotice::SyncSettings { settings, scene } => {
                    sync_settings_widgets(
                        window.tree_mut(),
                        nodes,
                        &settings,
                        scene.description(),
                    );
                }
                UiNotice::PauseChanged(paused) => {
                    if let Some(id) = nodes.btn_play_pause {
                        if let Some(btn) = window.tree_mut().get_widget_mut::<Button>(id) {
                            btn.label = if paused { "Play" } else { "Pause" }.to_owned();
                        }
                    }
                }
                UiNotice::Toast {
                    title,
                    message,
                    kind,
                } => {
                    Toast::builder()
                        .title(title)
                        .message(message)
                        .kind(kind)
                        .show(window.tree_mut());
                }
            }
        }

        // O(1) Arc clone of the latest physics snapshot (lock held only for pointer clone).
        let frame = {
            let guard = frame_slot.lock().unwrap();
            Arc::clone(&*guard)
        };

        let (camera, vw, vh) = {
            let vp = vp_render.lock().unwrap();
            (vp.camera, vp.width.max(160), vp.height.max(120))
        };
        fb.resize(vw, vh);

        let (opts, is_dark) = {
            let s = ui_render.borrow();
            (s.opts, s.is_dark)
        };
        let (bg_top, bg_bottom) = if is_dark {
            ([17, 21, 30], [26, 31, 43])
        } else {
            ([225, 232, 242], [206, 216, 230])
        };

        render_frame_to_fb(&mut fb, &camera, &frame, &opts, bg_top, bg_bottom);

        if let Some(vp_id) = nodes.viewport {
            if let Some(vp) = window
                .tree_mut()
                .get_widget_mut::<PhysicsViewportWidget>(vp_id)
            {
                let tex = vp
                    .gpu_tex
                    .get_or_insert_with(|| GpuViewportTexture::new(device, vw, vh));
                tex.ensure_size(device, vw, vh);
                tex.upload(device, cmd_manager, &fb.pixels);
                vp.texture_id = Some(tex.texture_id);
            }
        }

        update_ui_readouts(window.tree_mut(), nodes, &frame);

        // Keep UI refreshing while physics is live or while commands are still in-flight (e.g. Step/Drop while paused).
        if !frame.paused
            || done_cmd_seq.load(Ordering::Acquire) < sent_cmd_seq.load(Ordering::Acquire)
        {
            window.tree.needs_redraw = true;
        }
    });

    if let Err(e) = app.run() {
        eprintln!("Baryon Debugger exited with error: {e}");
    }

    cmd_tx.send(PhysicsCommand::Shutdown);
    let _ = physics_handle.join();
}
