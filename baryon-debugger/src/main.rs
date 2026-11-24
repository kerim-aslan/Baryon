#![forbid(unsafe_code)]

mod renderer;
mod scenes;

use baryon_collision::{CollisionEvent, Shape};
use baryon_core::Pose;
use baryon_dynamics::{PhysicsWorld, WorldSnapshot};
use eframe::egui;
use glam::Vec3;
use renderer::{render_world, ColorMode, DebugRenderOptions, OrbitCamera};
use scenes::{load_scene, SceneKind};
use std::collections::VecDeque;

struct DebuggerApp {
    world: PhysicsWorld,
    current_scene: SceneKind,
    camera: OrbitCamera,
    opts: DebugRenderOptions,
    paused: bool,
    sim_speed: f32,
    saved_snapshot: Option<WorldSnapshot>,
    event_log: VecDeque<String>,
    step_counter: u64,
}

impl DebuggerApp {
    fn new() -> Self {
        let mut world = PhysicsWorld::new();
        let current_scene = SceneKind::BoxStacking;
        load_scene(&mut world, current_scene);
        Self {
            world,
            current_scene,
            camera: OrbitCamera::default(),
            opts: DebugRenderOptions::default(),
            paused: false,
            sim_speed: 1.0,
            saved_snapshot: None,
            event_log: VecDeque::with_capacity(64),
            step_counter: 0,
        }
    }

    fn reload_scene(&mut self, scene: SceneKind) {
        self.current_scene = scene;
        load_scene(&mut self.world, scene);
        self.event_log.clear();
        self.step_counter = 0;
        self.saved_snapshot = None;
    }

    fn push_log(&mut self, msg: String) {
        if self.event_log.len() >= 60 {
            self.event_log.pop_front();
        }
        self.event_log.push_back(msg);
    }

    fn step_world(&mut self, dt: f32) {
        self.world.step(dt);
        self.step_counter += 1;

        let events: Vec<String> = self
            .world
            .last_collision_events()
            .iter()
            .map(|ev| match ev {
                CollisionEvent::CollisionEnter { body_a, body_b, .. } => {
                    format!("[STEP {}] Collision Enter: {:?} <-> {:?}", self.step_counter, body_a, body_b)
                }
                CollisionEvent::CollisionExit { body_a, body_b } => {
                    format!("[STEP {}] Collision Exit: {:?} <-> {:?}", self.step_counter, body_a, body_b)
                }
                CollisionEvent::TriggerEnter { body_a, body_b } => {
                    format!("[STEP {}] Trigger Enter: {:?} <- {:?}", self.step_counter, body_a, body_b)
                }
                CollisionEvent::TriggerExit { body_a, body_b } => {
                    format!("[STEP {}] Trigger Exit: {:?} <- {:?}", self.step_counter, body_a, body_b)
                }
            })
            .collect();
        for msg in events {
            self.push_log(msg);
        }

        let breaks: Vec<String> = self
            .world
            .last_joint_break_events()
            .iter()
            .map(|ev| {
                format!(
                    "[STEP {}] JOINT BROKEN {:?} (imp={:.2})",
                    self.step_counter, ev.joint, ev.break_impulse
                )
            })
            .collect();
        for msg in breaks {
            self.push_log(msg);
        }
    }
}

impl eframe::App for DebuggerApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.paused {
            // Use real wall-clock frame delta (clamped to prevent spiral of death) instead of
            // stepping a full 1/60s on every unthrottled repaint.
            let real_dt = ctx.input(|i| i.stable_dt).clamp(0.0, 0.05);
            let dt = real_dt * self.sim_speed;
            if dt > 0.0 {
                self.step_world(dt);
            }
            ctx.request_repaint();
        }

        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui
                    .button(if self.paused { "Play" } else { "Pause" })
                    .clicked()
                {
                    self.paused = !self.paused;
                }
                if ui.button("Step").clicked() {
                    self.paused = true;
                    let dt = self.world.settings().fixed_time_step;
                    self.step_world(dt);
                }
                if ui.button("Reset").clicked() {
                    self.reload_scene(self.current_scene);
                }
                ui.separator();
                if ui.button("Save Snapshot").clicked() {
                    self.saved_snapshot = Some(self.world.save_snapshot());
                    self.push_log("Snapshot saved.".to_owned());
                }
                if ui
                    .add_enabled(self.saved_snapshot.is_some(), egui::Button::new("Load Snapshot"))
                    .clicked()
                {
                    if let Some(snap) = &self.saved_snapshot {
                        self.world.load_snapshot(snap);
                        self.push_log("Snapshot restored.".to_owned());
                    }
                }
                ui.separator();
                if ui.button("Drop Box").clicked() {
                    let _ = self.world.create_body(
                        Pose::from_position(Vec3::new(0.0, 8.0, 0.0)),
                        Shape::Box {
                            half_extents: Vec3::splat(0.45),
                        },
                    );
                }
                if ui.button("Drop Sphere").clicked() {
                    let _ = self.world.create_body(
                        Pose::from_position(Vec3::new(0.2, 8.0, 0.0)),
                        Shape::Sphere { radius: 0.45 },
                    );
                }
                ui.separator();
                ui.label(format!("Step: {}", self.step_counter));
            });
        });

        egui::SidePanel::left("controls")
            .default_width(270.0)
            .show(ctx, |ui| {
                ui.heading("Scenes");
                egui::ScrollArea::vertical()
                    .max_height(260.0)
                    .show(ui, |ui| {
                        for scene in SceneKind::ALL {
                            if ui
                                .selectable_label(self.current_scene == scene, scene.name())
                                .clicked()
                            {
                                self.reload_scene(scene);
                            }
                        }
                    });
                ui.small(self.current_scene.description());
                ui.separator();

                ui.heading("Simulation");
                ui.add(egui::Slider::new(&mut self.sim_speed, 0.1..=2.0).text("Speed"));
                let mut settings = self.world.settings().clone();
                let mut changed = false;
                changed |= ui
                    .checkbox(&mut settings.enable_sleeping, "Enable Sleeping")
                    .changed();
                changed |= ui
                    .checkbox(
                        &mut settings.enable_speculative_contacts,
                        "Speculative Contacts",
                    )
                    .changed();
                changed |= ui
                    .checkbox(&mut settings.enable_gyroscopic_torque, "Gyroscopic Torque")
                    .changed();
                let mut v_iters = settings.velocity_iterations as u32;
                if ui
                    .add(egui::Slider::new(&mut v_iters, 4..=40).text("Vel Iters"))
                    .changed()
                {
                    settings.velocity_iterations = v_iters as usize;
                    changed = true;
                }
                let mut threads = settings.thread_count as u32;
                if ui
                    .add(egui::Slider::new(&mut threads, 1..=8).text("Threads"))
                    .changed()
                {
                    settings.thread_count = threads as usize;
                    changed = true;
                }
                if changed {
                    self.world.set_settings(settings);
                }

                ui.separator();
                ui.heading("Visualization");
                ui.checkbox(&mut self.opts.show_grid, "Grid");
                ui.checkbox(&mut self.opts.show_axes, "World Axes");
                ui.checkbox(&mut self.opts.show_shapes, "Shapes");
                ui.checkbox(&mut self.opts.show_aabbs, "AABBs");
                ui.checkbox(&mut self.opts.show_contacts, "Contacts & Normals");
                ui.checkbox(&mut self.opts.show_velocities, "Velocities");
                ui.checkbox(&mut self.opts.show_joints, "Joints");

                ui.horizontal(|ui| {
                    ui.label("Color:");
                    ui.selectable_value(&mut self.opts.color_mode, ColorMode::Default, "Default");
                    ui.selectable_value(
                        &mut self.opts.color_mode,
                        ColorMode::SleepActivity,
                        "Sleep",
                    );
                    ui.selectable_value(
                        &mut self.opts.color_mode,
                        ColorMode::SpeedHeatmap,
                        "Speed",
                    );
                });
            });

        egui::SidePanel::right("inspector")
            .default_width(290.0)
            .show(ctx, |ui| {
                let p = self.world.last_step_profile();
                ui.heading("Profiler");
                ui.label(format!("Bodies: {}", self.world.body_count()));
                ui.label(format!("Joints: {}", self.world.joint_count()));
                ui.label(format!("Islands: {}", p.island_count));
                ui.label(format!(
                    "Manifolds: {} (Contacts: {})",
                    p.manifold_count, p.contact_count
                ));
                ui.label(format!("Broadphase Pairs: {}", p.broadphase_pair_count));
                ui.separator();
                ui.label(format!("Total:       {:.3} ms", p.total_ms));
                ui.label(format!("Integrator:  {:.3} ms", p.integrator_ms));
                ui.label(format!("CCD:         {:.3} ms", p.ccd_ms));
                ui.label(format!("Broadphase:  {:.3} ms", p.broadphase_ms));
                ui.label(format!("Narrowphase: {:.3} ms", p.narrowphase_ms));
                ui.label(format!("Island:      {:.3} ms", p.island_ms));
                ui.label(format!("Solver:      {:.3} ms", p.solver_ms));
                ui.separator();
                ui.heading("Event Log");
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for line in self.event_log.iter().rev() {
                        ui.small(line);
                    }
                });
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            let (response, painter) =
                ui.allocate_painter(ui.available_size(), egui::Sense::click_and_drag());

            if response.dragged_by(egui::PointerButton::Primary) {
                let delta = response.drag_delta();
                self.camera.orbit(delta.x, delta.y);
            } else if response.dragged_by(egui::PointerButton::Secondary)
                || response.dragged_by(egui::PointerButton::Middle)
            {
                let delta = response.drag_delta();
                self.camera.pan(delta.x, delta.y);
            }
            if response.hovered() {
                let scroll = ctx.input(|i| i.raw_scroll_delta.y);
                if scroll.abs() > 0.0 {
                    self.camera.zoom(scroll);
                }
            }

            render_world(&painter, response.rect, &self.camera, &self.world, &self.opts);
        });
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Baryon 3D Physics Debugger (Rust)")
            .with_inner_size([1440.0, 860.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Baryon 3D Physics Debugger",
        options,
        Box::new(|_cc| Ok(Box::new(DebuggerApp::new()))),
    )
}
