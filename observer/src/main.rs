// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Baryon Observer: decoupled visual debugger and telemetry tool built on `baryon` and `nimbus`.

#![forbid(unsafe_code)]

mod mochi_bridge;
mod render_worker;
mod renderer;
mod scenes;
mod sim;
mod soft_body;
mod viewport;
mod zen_bar;

use baryon::{SimulationSettings, WheelCastMode};
use mochi_bridge::MochiRenderEvent;
use nimbus::core::{Application, MethodTable, ObjectID, UiTree, WidgetRegistry, WindowBuilder};
use nimbus::ext::gizmo::{CameraViewPreset, GizmoCamera, OrientationGizmo, Rad, Vec3 as GizmoVec3};
use nimbus::math::Color;
use nimbus::theme::{ElevationTokens, Monet, RadiusTokens, StrokeTokens, Theme, ThemeSubscription};
use nimbus::ui::{Button, MultiProgressBar, ProgressSegment, SpinBox, Switch, Text, Toast};
use render_worker::{RenderSignal, spawn_render_thread};
use renderer::{ColorMode, RenderFrameData};
use scenes::SceneKind;
use sim::{CommandSender, PhysicsCommand, UiNotice, spawn_physics_thread};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, TryLockError, mpsc};
use viewport::{ObserverViewportWidget, ViewportShared};
use zen_bar::{FitWidth, ZenAutoHideBar};

#[derive(Default)]
struct UiLocalState {
	/// 0 = Auto (System), 1 = Dark, 2 = Light
	theme_mode: i32,
	/// 0 = Auto (System), 1 = Ocean, 2 = Amber, 3 = Forest, 4 = Rose
	palette_idx: i32,
}

fn make_monet(palette: i32, is_dark: bool) -> Monet {
	match palette {
		2 => Monet::new(
			Color::from_oklch(0.68, 0.14, 65.0),
			Color::from_oklch(0.56, 0.05, 65.0),
			Color::from_oklch(0.54, 0.07, 300.0),
			is_dark,
		),
		3 => Monet::new(
			Color::from_oklch(0.64, 0.13, 148.0),
			Color::from_oklch(0.56, 0.05, 135.0),
			Color::from_oklch(0.62, 0.10, 95.0),
			is_dark,
		),
		4 => Monet::new(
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
	zen_topbar: Option<ObjectID>,
	viewport: Option<ObjectID>,
	viewport_gizmo: Option<ObjectID>,
	status_badge: Option<ObjectID>,
	btn_play_pause: Option<ObjectID>,
	scene_desc: Option<ObjectID>,
	speed_label: Option<ObjectID>,
	bullet_speed_label: Option<ObjectID>,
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
	veh_throttle_label: Option<ObjectID>,
	veh_steer_label: Option<ObjectID>,
	veh_speed: Option<ObjectID>,
	veh_state: Option<ObjectID>,
	veh_susp: Option<ObjectID>,
	event_lines: [Option<ObjectID>; 10],
}

fn sync_settings_widgets(tree: &mut UiTree, nodes: &UiNodes, s: &SimulationSettings, desc: &str) {
	if let Some(id) = nodes.sw_sleeping
		&& let Some(sw) = tree.get_widget_mut::<Switch>(id)
	{
		sw.checked = s.sleeping_enabled();
	}
	if let Some(id) = nodes.sw_speculative
		&& let Some(sw) = tree.get_widget_mut::<Switch>(id)
	{
		sw.checked = s.speculative_contacts_enabled();
	}
	if let Some(id) = nodes.sw_gyro
		&& let Some(sw) = tree.get_widget_mut::<Switch>(id)
	{
		sw.checked = s.gyroscopic_torque_enabled();
	}
	if let Some(id) = nodes.spin_vel_iters
		&& let Some(sp) = tree.get_widget_mut::<SpinBox>(id)
	{
		sp.value = s.velocity_iterations as i64;
	}
	if let Some(id) = nodes.spin_threads
		&& let Some(sp) = tree.get_widget_mut::<SpinBox>(id)
	{
		sp.value = s.thread_count as i64;
	}
	if let Some(id) = nodes.scene_desc
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = desc.to_owned();
	}
}

fn update_ui_readouts(tree: &mut UiTree, nodes: &UiNodes, frame: &RenderFrameData) {
	let p = &frame.profile;
	if let Some(id) = nodes.status_badge
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		let mode = if frame.paused { "PAUSED" } else { "LIVE  " };
		txt.text = format!("{} | Step: {:05} | {:05.2} ms", mode, frame.step_counter, p.total_ms);
	}
	if let Some(id) = nodes.prof_counts
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = format!(
			"Bodies: {:4} | Joints: {:2} | Isl: {:2}",
			frame.body_count, frame.joint_count, p.island_count
		);
	}
	if let Some(id) = nodes.prof_manifolds
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = format!(
			"Man: {:4} (Pts: {:4}) | BP: {:4}",
			p.manifold_count, p.contact_count, p.broadphase_pair_count
		);
	}
	if let Some(id) = nodes.prof_total
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = format!("Total: {:.3} ms", p.total_ms);
	}
	if let Some(id) = nodes.prof_integrator
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = format!("Integ: {:.3} ms | CCD: {:.3} ms", p.integrator_ms, p.ccd_ms);
	}
	if let Some(id) = nodes.prof_collision
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = format!("Broad: {:.3} ms | Narr: {:.3} ms", p.broadphase_ms, p.narrowphase_ms);
	}
	if let Some(id) = nodes.prof_solver
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = format!("Isl:   {:.3} ms | Solv: {:.3} ms", p.island_ms, p.solver_ms);
	}
	if let Some(vt) = frame.vehicle_telemetry {
		if let Some(id) = nodes.veh_speed
			&& let Some(txt) = tree.get_widget_mut::<Text>(id)
		{
			txt.text = format!("Speed: {:5.1} km/h ({:4.1} m/s)", vt.speed_kmh, vt.forward_speed);
		}
		if let Some(id) = nodes.veh_state
			&& let Some(txt) = tree.get_widget_mut::<Text>(id)
		{
			let mode = if vt.autopilot { "Auto" } else { "Manual" };
			txt.text = format!(
				"W:{}/{} | {:.1} deg | {} ({})",
				vt.grounded_wheels, vt.total_wheels, vt.steer_deg, vt.cast_mode_label, mode
			);
		}
		if let Some(id) = nodes.veh_susp
			&& let Some(txt) = tree.get_widget_mut::<Text>(id)
		{
			txt.text = format!(
				"C:[{:.2},{:.2},{:.2},{:.2}] Sk:{:.2}",
				vt.compressions[0], vt.compressions[1], vt.compressions[2], vt.compressions[3], vt.max_skid
			);
		}
	} else {
		if let Some(id) = nodes.veh_speed
			&& let Some(txt) = tree.get_widget_mut::<Text>(id)
		{
			txt.text = "Speed: -- km/h (-- m/s)".to_owned();
		}
		if let Some(id) = nodes.veh_state
			&& let Some(txt) = tree.get_widget_mut::<Text>(id)
		{
			txt.text = "No active vehicle in scene".to_owned();
		}
		if let Some(id) = nodes.veh_susp
			&& let Some(txt) = tree.get_widget_mut::<Text>(id)
		{
			txt.text = "Comp: [--, --, --, --] | Skid: --".to_owned();
		}
	}
	if let Some(id) = nodes.profiler_bar
		&& let Some(bar) = tree.get_widget_mut::<MultiProgressBar>(id)
	{
		let total = (p.total_ms as f32).max(0.05);
		bar.max = Some(total);
		bar.segments = vec![
			ProgressSegment::new(
				(p.integrator_ms + p.ccd_ms) as f32,
				Some(Color::new(0.32, 0.78, 0.96, 1.0)),
			),
			ProgressSegment::new(p.broadphase_ms as f32, Some(Color::new(0.42, 0.85, 0.55, 1.0))),
			ProgressSegment::new(p.narrowphase_ms as f32, Some(Color::new(0.95, 0.72, 0.30, 1.0))),
			ProgressSegment::new(
				(p.island_ms + p.solver_ms) as f32,
				Some(Color::new(0.95, 0.42, 0.46, 1.0)),
			),
		];
	}
	for (slot, id_opt) in nodes.event_lines.iter().enumerate() {
		if let Some(id) = *id_opt
			&& let Some(txt) = tree.get_widget_mut::<Text>(id)
		{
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

fn main() {
	nimbus::except::start();

	let (raw_cmd_tx, cmd_rx) = mpsc::channel::<PhysicsCommand>();
	let cmd_tx = CommandSender::new(raw_cmd_tx);
	let (ui_tx, ui_rx) = mpsc::channel::<UiNotice>();

	let initial_frame = Arc::new(RenderFrameData {
		bodies: Vec::new(),
		joints: Vec::new(),
		contacts: Vec::new(),
		vehicle_wheels: Vec::new(),
		soft_bodies: Vec::new(),
		vehicle_telemetry: None,
		follow_target: None,
		profile: Default::default(),
		body_count: 0,
		joint_count: 0,
		step_counter: 0,
		paused: false,
		event_lines: Vec::new(),
	});
	let latest_frame = Arc::new(Mutex::new(initial_frame));
	let sim_gen = Arc::new(AtomicU64::new(0));
	let render_signal = Arc::new(RenderSignal::new());
	let (mochi_tx, mochi_rx) = mpsc::channel::<MochiRenderEvent>();

	let ui_state = Rc::new(RefCell::new(UiLocalState::default()));
	let viewport_shared = Arc::new(Mutex::new(ViewportShared::default()));
	let vp_for_widget = Arc::clone(&viewport_shared);
	let signal_for_widget = Arc::clone(&render_signal);

	{
		let mut registry = WidgetRegistry::global().write().unwrap();
		nimbus::ui::register_widgets(&mut registry);
		nimbus::ext::dock::register_widgets(&mut registry);
		nimbus::ext::gizmo::register_widgets(&mut registry);
		registry.register("observer::zen_bar", || Box::new(ZenAutoHideBar::default()));
		registry.register("observer::fit_width", || Box::new(FitWidth));
		registry.register("observer::viewport", move || {
			Box::new(ObserverViewportWidget::new(
				Arc::clone(&vp_for_widget),
				Arc::clone(&signal_for_widget),
			))
		});
	}

	let initial_monet = Monet::from_system().unwrap_or_else(|| make_monet(1, true));
	if let Ok(mut vp) = viewport_shared.lock() {
		vp.is_dark = initial_monet.surface.main.r < 0.5;
	}

	let theme = Theme {
		elevation: ElevationTokens::default(),
		radius: RadiusTokens::default(),
		stroke: StrokeTokens::default(),
		monet: initial_monet,
	};

	let mut app = Application::new(theme);
	let app_theme = app.theme;
	let app_tasks = app.task_queue();

	let main_handle = app.create_window(WindowBuilder::new("Baryon Observer", 1520, 920).frameless().build());
	let main_window = app.window_mut(main_handle).unwrap();
	let tasks = main_window.task_queue();

	let wake_ui: Arc<dyn Fn() + Send + Sync> = {
		let tq = tasks.clone();
		Arc::new(move || {
			tq.push_tree(|tree| {
				tree.needs_redraw = true;
			});
		})
	};

	let physics_handle = spawn_physics_thread(
		cmd_rx,
		ui_tx,
		Arc::clone(&latest_frame),
		Arc::clone(&sim_gen),
		Arc::clone(&render_signal),
		Arc::clone(&wake_ui),
	);
	let render_handle = spawn_render_thread(
		Arc::clone(&render_signal),
		Arc::clone(&latest_frame),
		Arc::clone(&viewport_shared),
		mochi_tx,
		wake_ui,
	);

	let nodes_cell = Rc::new(Cell::new(UiNodes {
		zen_topbar: None,
		viewport: None,
		viewport_gizmo: None,
		status_badge: None,
		btn_play_pause: None,
		scene_desc: None,
		speed_label: None,
		bullet_speed_label: None,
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
		veh_throttle_label: None,
		veh_steer_label: None,
		veh_speed: None,
		veh_state: None,
		veh_susp: None,
		event_lines: [None; 10],
	}));

	let mut events = MethodTable::new();

	{
		let tx = cmd_tx.clone();
		events.register("TogglePause", move || tx.send(PhysicsCommand::TogglePause));
	}
	{
		let tx = cmd_tx.clone();
		events.register("SingleStep", move || tx.send(PhysicsCommand::SingleStep));
	}
	{
		let tx = cmd_tx.clone();
		events.register("ResetScene", move || tx.send(PhysicsCommand::ResetScene));
	}
	{
		let tx = cmd_tx.clone();
		events.register("SaveSnapshot", move || tx.send(PhysicsCommand::SaveSnapshot));
	}
	{
		let tx = cmd_tx.clone();
		events.register("LoadSnapshot", move || tx.send(PhysicsCommand::LoadSnapshot));
	}
	{
		let tx = cmd_tx.clone();
		events.register("DropBox", move || tx.send(PhysicsCommand::DropBox));
	}
	{
		let tx = cmd_tx.clone();
		events.register("DropSphere", move || tx.send(PhysicsCommand::DropSphere));
	}
	{
		let tx = cmd_tx.clone();
		events.register("SliceBodies", move || tx.send(PhysicsCommand::SliceBodies));
	}
	{
		let tx = cmd_tx.clone();
		events.register("FractureBodies", move || tx.send(PhysicsCommand::FractureBodies));
	}
	{
		let tx = cmd_tx.clone();
		events.register("FireBullet", move || tx.send(PhysicsCommand::FireBullet));
	}
	{
		let tx = cmd_tx.clone();
		events.register("SoftForward", move || tx.send(PhysicsCommand::SoftNudge(baryon::math::Vec3::new(5.5, 0.0, 0.0))));
	}
	{
		let tx = cmd_tx.clone();
		events.register("SoftBack", move || tx.send(PhysicsCommand::SoftNudge(baryon::math::Vec3::new(-5.5, 0.0, 0.0))));
	}
	{
		let tx = cmd_tx.clone();
		events.register("SoftLeft", move || tx.send(PhysicsCommand::SoftNudge(baryon::math::Vec3::new(0.0, 0.0, -5.5))));
	}
	{
		let tx = cmd_tx.clone();
		events.register("SoftRight", move || tx.send(PhysicsCommand::SoftNudge(baryon::math::Vec3::new(0.0, 0.0, 5.5))));
	}
	{
		let tx = cmd_tx.clone();
		events.register("SoftHop", move || tx.send(PhysicsCommand::SoftNudge(baryon::math::Vec3::new(0.0, 5.5, 0.0))));
	}
	{
		let tx = cmd_tx.clone();
		events.register("SetSoftDist", move |val: f32| tx.send(PhysicsCommand::SetSoftDist(val)));
	}
	{
		let tx = cmd_tx.clone();
		events.register("SetSoftVol", move |val: f32| tx.send(PhysicsCommand::SetSoftVol(val)));
	}
	{
		let tx = cmd_tx.clone();
		events.register("SetSoftDamping", move |val: f32| tx.send(PhysicsCommand::SetSoftDamping(val)));
	}
	{
		let tx = cmd_tx.clone();
		events.register("SetSoftFriction", move |val: f32| tx.send(PhysicsCommand::SetSoftFriction(val)));
	}
	{
		let vp_cam = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		events.register("ResetCamera", move || {
			if let Ok(mut vp) = vp_cam.lock() {
				vp.camera.reset();
			}
			sig.notify();
		});
	}
	{
		let tx = cmd_tx.clone();
		events.register("SelectScene", move |idx: usize, _label: String| {
			if let Some(&scene) = SceneKind::ALL.get(idx) {
				tx.send(PhysicsCommand::SelectScene(scene));
			}
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("SetSimSpeed", move |val: f32| {
			let clamped = val.clamp(0.1, 2.0);
			tx.send(PhysicsCommand::SetSimSpeed(clamped));
			let lbl_id = nc.get().speed_label;
			tq.push_tree(move |tree| {
				if let Some(id) = lbl_id
					&& let Some(txt) = tree.get_widget_mut::<Text>(id)
				{
					txt.text = format!("Speed: {:.2}x", clamped);
				}
			});
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("SetBulletSpeed", move |val: f32| {
			let clamped = val.clamp(5.0, 250.0);
			tx.send(PhysicsCommand::SetBulletSpeed(clamped));
			let lbl_id = nc.get().bullet_speed_label;
			tq.push_tree(move |tree| {
				if let Some(id) = lbl_id
					&& let Some(txt) = tree.get_widget_mut::<Text>(id)
				{
					txt.text = format!("Bullet: {:.0} m/s", clamped);
				}
			});
		});
	}
	{
		let tx = cmd_tx.clone();
		events.register("SetVehicleDriveMode", move |idx: i32, _label: String| {
			tx.send(PhysicsCommand::SetVehicleAutopilot(idx == 0));
		});
	}
	{
		let tx = cmd_tx.clone();
		events.register("SetVehicleCastMode", move |idx: i32, _label: String| {
			let mode = if idx == 1 {
				WheelCastMode::SphereSweep
			} else {
				WheelCastMode::Raycast
			};
			tx.send(PhysicsCommand::SetVehicleCastMode(mode));
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("SetVehicleThrottle", move |val: f32| {
			let clamped = val.clamp(-1.0, 1.0);
			tx.send(PhysicsCommand::SetVehicleThrottle(clamped));
			let lbl_id = nc.get().veh_throttle_label;
			tq.push_tree(move |tree| {
				if let Some(id) = lbl_id
					&& let Some(txt) = tree.get_widget_mut::<Text>(id)
				{
					txt.text = format!("Throttle: {:.2}", clamped);
				}
			});
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("SetVehicleSteer", move |val: f32| {
			let clamped = val.clamp(-1.0, 1.0);
			tx.send(PhysicsCommand::SetVehicleSteer(clamped));
			let lbl_id = nc.get().veh_steer_label;
			tq.push_tree(move |tree| {
				if let Some(id) = lbl_id
					&& let Some(txt) = tree.get_widget_mut::<Text>(id)
				{
					txt.text = format!("Steer: {:.2}", clamped);
				}
			});
		});
	}
	{
		let tx = cmd_tx.clone();
		events.register("ToggleVehicleBrake", move |checked: bool| {
			tx.send(PhysicsCommand::SetVehicleBrake(checked));
		});
	}
	{
		let tx = cmd_tx.clone();
		events.register("ToggleVehicleHandbrake", move |checked: bool| {
			tx.send(PhysicsCommand::SetVehicleHandbrake(checked));
		});
	}
	{
		let vp = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		events.register("ToggleFollowCam", move |checked: bool| {
			if let Ok(mut shared) = vp.lock() {
				shared.follow_vehicle = checked;
			}
			sig.notify();
		});
	}
	{
		let tx = cmd_tx.clone();
		events.register("ToggleSleeping", move |checked: bool| {
			tx.send(PhysicsCommand::SetSleeping(checked));
		});
	}
	{
		let tx = cmd_tx.clone();
		events.register("ToggleSpeculative", move |checked: bool| {
			tx.send(PhysicsCommand::SetSpeculative(checked));
		});
	}
	{
		let tx = cmd_tx.clone();
		events.register("ToggleGyro", move |checked: bool| {
			tx.send(PhysicsCommand::SetGyro(checked));
		});
	}
	{
		let tx = cmd_tx.clone();
		events.register("SetVelIters", move |val: i64| {
			tx.send(PhysicsCommand::SetVelIters(val.clamp(4, 40) as usize));
		});
	}
	{
		let tx = cmd_tx.clone();
		events.register("SetThreads", move |val: i64| {
			tx.send(PhysicsCommand::SetThreads(val.clamp(1, 8) as usize));
		});
	}
	{
		let vp = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		events.register("SetColorMode", move |idx: i32, _label: String| {
			if let Ok(mut shared) = vp.lock() {
				shared.opts.color_mode = match idx {
					1 => ColorMode::SleepActivity,
					2 => ColorMode::SpeedHeatmap,
					_ => ColorMode::Default,
				};
			}
			sig.notify();
		});
	}
	{
		let vp = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		events.register("ToggleGrid", move |v: bool| {
			if let Ok(mut shared) = vp.lock() {
				shared.opts.show_grid = v;
			}
			sig.notify();
		});
	}
	{
		let vp = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		events.register("ToggleAxes", move |v: bool| {
			if let Ok(mut shared) = vp.lock() {
				shared.opts.show_axes = v;
			}
			sig.notify();
		});
	}
	{
		let vp = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		events.register("ToggleShapes", move |v: bool| {
			if let Ok(mut shared) = vp.lock() {
				shared.opts.show_shapes = v;
			}
			sig.notify();
		});
	}
	{
		let vp = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		events.register("ToggleAabbs", move |v: bool| {
			if let Ok(mut shared) = vp.lock() {
				shared.opts.show_aabbs = v;
			}
			sig.notify();
		});
	}
	{
		let vp = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		events.register("ToggleContacts", move |v: bool| {
			if let Ok(mut shared) = vp.lock() {
				shared.opts.show_contacts = v;
			}
			sig.notify();
		});
	}
	{
		let vp = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		events.register("ToggleVelocities", move |v: bool| {
			if let Ok(mut shared) = vp.lock() {
				shared.opts.show_velocities = v;
			}
			sig.notify();
		});
	}
	{
		let vp = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		events.register("ToggleJoints", move |v: bool| {
			if let Ok(mut shared) = vp.lock() {
				shared.opts.show_joints = v;
			}
			sig.notify();
		});
	}
	{
		let vp = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		events.register("ToggleVehicleDebug", move |v: bool| {
			if let Ok(mut shared) = vp.lock() {
				shared.opts.show_vehicle_debug = v;
			}
			sig.notify();
		});
	}
	let theme_sub: Rc<RefCell<Option<ThemeSubscription>>> = Rc::new(RefCell::new(None));
	let apply_theme_selection = {
		let app_tasks = app_tasks;
		let theme_sub = Rc::clone(&theme_sub);
		let vp = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		move |pal: i32, mode: i32| {
			if pal == 0 || mode == 0 {
				let queue = app_tasks.clone();
				let vp_cb = Arc::clone(&vp);
				let sig_cb = Arc::clone(&sig);
				*theme_sub.borrow_mut() = Some(Monet::subscribe(move |sys_monet, _| {
					let is_dark = match mode {
						1 => true,
						2 => false,
						_ => sys_monet.surface.main.r < 0.5,
					};
					let monet = if pal == 0 {
						if mode == 0 {
							sys_monet
						} else {
							Monet::from_seed(sys_monet.primary.fixed, is_dark)
						}
					} else {
						make_monet(pal, is_dark)
					};
					if let Ok(mut shared) = vp_cb.lock() {
						shared.is_dark = is_dark;
					}
					sig_cb.notify();
					queue.push_theme(move |theme| {
						theme.monet = monet;
					});
				}));
			} else {
				*theme_sub.borrow_mut() = None;
				let is_dark = mode == 1;
				if let Ok(mut shared) = vp.lock() {
					shared.is_dark = is_dark;
				}
				sig.notify();
				app_tasks.push_theme(move |theme| {
					theme.monet = make_monet(pal, is_dark);
				});
			}
		}
	};

	apply_theme_selection(0, 0);

	{
		let tx = cmd_tx.clone();
		let vp_cam = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		let st = Rc::clone(&ui_state);
		let apply_theme = apply_theme_selection;
		let tq_menu = tasks.clone();
		let nc_menu = Rc::clone(&nodes_cell);
		events.register("OnMenuAction", move |action: String, _menu: String| {
			match action.as_str() {
				"ToggleCompactBar" => {
					let bar_id = nc_menu.get().zen_topbar;
					tq_menu.push_tree(move |tree| {
						if let Some(id) = bar_id
							&& let Some(bar) = tree.get_widget_mut::<ZenAutoHideBar>(id)
						{
							let next = !bar.pinned;
							bar.set_pinned(next);
							tree.needs_layout = true;
							tree.needs_redraw = true;
						}
					});
				}
				"TogglePause" => tx.send(PhysicsCommand::TogglePause),
				"SingleStep" => tx.send(PhysicsCommand::SingleStep),
				"ResetScene" => tx.send(PhysicsCommand::ResetScene),
				"SaveSnapshot" => tx.send(PhysicsCommand::SaveSnapshot),
				"LoadSnapshot" => tx.send(PhysicsCommand::LoadSnapshot),
				"DropBox" => tx.send(PhysicsCommand::DropBox),
				"DropSphere" => tx.send(PhysicsCommand::DropSphere),
				"SliceBodies" => tx.send(PhysicsCommand::SliceBodies),
				"FractureBodies" => tx.send(PhysicsCommand::FractureBodies),
				"FireBullet" => tx.send(PhysicsCommand::FireBullet),
				"ResetCamera" => {
					if let Ok(mut vp) = vp_cam.lock() {
						vp.camera.reset();
					}
					sig.notify();
				}
				"ThemeModeAuto" | "ThemeModeDark" | "ThemeModeLight" => {
					let mode = match action.as_str() {
						"ThemeModeDark" => 1,
						"ThemeModeLight" => 2,
						_ => 0,
					};
					let pal = {
						let mut s = st.borrow_mut();
						s.theme_mode = mode;
						s.palette_idx
					};
					apply_theme(pal, mode);
				}
				"ThemePalAuto" | "ThemePalOcean" | "ThemePalAmber" | "ThemePalForest" | "ThemePalRose" => {
					let pal = match action.as_str() {
						"ThemePalOcean" => 1,
						"ThemePalAmber" => 2,
						"ThemePalForest" => 3,
						"ThemePalRose" => 4,
						_ => 0,
					};
					let mode = {
						let mut s = st.borrow_mut();
						s.palette_idx = pal;
						s.theme_mode
					};
					apply_theme(pal, mode);
				}
				_ => {}
			}
		});
	}
	{
		let vp = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("GizmoCameraSnap", move |preset: String| {
			let (yaw, pitch) = match preset.as_str() {
				"Right" => CameraViewPreset::Right.orbit_angles(),
				"Left" => CameraViewPreset::Left.orbit_angles(),
				"Top" => CameraViewPreset::Top.orbit_angles(),
				"Bottom" => CameraViewPreset::Bottom.orbit_angles(),
				"Back" => CameraViewPreset::Back.orbit_angles(),
				_ => CameraViewPreset::Front.orbit_angles(),
			};
			if let Ok(mut shared) = vp.lock() {
				shared.camera.yaw = yaw;
				shared.camera.pitch = pitch.clamp(-1.45, 1.45);
			}
			sig.notify();
			let gizmo_id = nc.get().viewport_gizmo;
			tq.push_tree(move |tree| {
				if let Some(id) = gizmo_id
					&& let Some(orient) = tree.get_widget_mut::<OrientationGizmo>(id)
				{
					let cam = GizmoCamera::from_orbit(
						GizmoVec3::ZERO,
						5.0,
						yaw,
						pitch.clamp(-1.45, 1.45),
						Rad::new(std::f32::consts::FRAC_PI_4),
						1.0,
					);
					orient.animate_camera(cam);
				}
			});
		});
	}
	{
		let vp = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		let tq = tasks;
		let nc = Rc::clone(&nodes_cell);
		events.register("GizmoCameraOrbit", move |dyaw: f32, dpitch: f32| {
			let (yaw, pitch) = if let Ok(mut shared) = vp.lock() {
				shared.camera.yaw += dyaw;
				shared.camera.pitch = (shared.camera.pitch + dpitch).clamp(-1.45, 1.45);
				(shared.camera.yaw, shared.camera.pitch)
			} else {
				return;
			};
			sig.notify();
			let gizmo_id = nc.get().viewport_gizmo;
			tq.push_tree(move |tree| {
				if let Some(id) = gizmo_id
					&& let Some(orient) = tree.get_widget_mut::<OrientationGizmo>(id)
				{
					let cam = GizmoCamera::from_orbit(
						GizmoVec3::ZERO,
						5.0,
						yaw,
						pitch,
						Rad::new(std::f32::consts::FRAC_PI_4),
						1.0,
					);
					orient.set_camera(cam);
				}
			});
		});
	}

	let scene = nimbus::qdl::load_into_tree(
		include_str!("observer.qdl"),
		main_window.tree_mut(),
		&app_theme,
		&events,
	)
	.expect("Failed to load observer.qdl");

	let nodes = UiNodes {
		zen_topbar: scene.named_nodes.get("zen_topbar").copied(),
		viewport: scene.named_nodes.get("physics_viewport").copied(),
		viewport_gizmo: scene.named_nodes.get("viewport_gizmo").copied(),
		status_badge: scene.named_nodes.get("status_badge").copied(),
		btn_play_pause: scene.named_nodes.get("btn_play_pause").copied(),
		scene_desc: scene.named_nodes.get("scene_desc").copied(),
		speed_label: scene.named_nodes.get("speed_label").copied(),
		bullet_speed_label: scene.named_nodes.get("bullet_speed_label").copied(),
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
		veh_throttle_label: scene.named_nodes.get("veh_throttle_label").copied(),
		veh_steer_label: scene.named_nodes.get("veh_steer_label").copied(),
		veh_speed: scene.named_nodes.get("veh_speed").copied(),
		veh_state: scene.named_nodes.get("veh_state").copied(),
		veh_susp: scene.named_nodes.get("veh_susp").copied(),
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

	let mut last_ui_sim_gen = 0_u64;
	let mut last_gizmo_angles: Option<(f32, f32)> = None;

	app.set_on_pre_render(move |device, cmd_manager, window| {
		if let Some(bar_id) = nodes.zen_topbar {
			let mut is_hovering_bar = false;
			let mut cur = window.tree().hovered_node;
			while let Some(id) = cur {
				if id == bar_id {
					is_hovering_bar = true;
					break;
				}
				cur = window.tree().parent(id);
			}
			if let Some(bar) = window.tree_mut().get_widget_mut::<ZenAutoHideBar>(bar_id) {
				let prev_anim = bar.is_animating();
				bar.set_hovered(is_hovering_bar);
				if prev_anim || bar.is_animating() {
					window.tree_mut().needs_layout = true;
					window.tree_mut().needs_redraw = true;
				}
			}
		}
		while let Ok(notice) = ui_rx.try_recv() {
			match notice {
				UiNotice::SyncSettings { settings, scene } => {
					sync_settings_widgets(window.tree_mut(), &nodes, &settings, scene.description());
				}
				UiNotice::PauseChanged(paused) => {
					if let Some(id) = nodes.btn_play_pause
						&& let Some(btn) = window.tree_mut().get_widget_mut::<Button>(id)
					{
						btn.label = if paused { "Play" } else { "Pause" }.to_owned();
					}
				}
				UiNotice::Toast { title, message, kind } => {
					Toast::builder()
						.title(title)
						.message(message)
						.kind(kind)
						.show(window.tree_mut());
				}
			}
		}

		// Import any newly exported Mochi Vulkan render target (only sent on resize/init).
		let mut latest_export = None;
		while let Ok(ev) = mochi_rx.try_recv() {
			match ev {
				MochiRenderEvent::ExportedTarget {
					handle,
					allocation_size,
					width,
					height,
				} => {
					latest_export = Some((handle, allocation_size, width, height));
				}
			}
		}
		if let Some((handle, allocation_size, width, height)) = latest_export
			&& let Some(vp_id) = nodes.viewport
			&& let Some(vp) = window.tree_mut().get_widget_mut::<ObserverViewportWidget>(vp_id)
		{
			match vp
				.mochi_tex
				.import_target(device, cmd_manager, handle, allocation_size, width, height)
			{
				Ok(tex_id) => {
					vp.texture_id = Some(tex_id);
					window.tree_mut().needs_redraw = true;
				}
				Err(err) => {
					eprintln!("Failed to import Mochi viewport texture: {err}");
				}
			}
		}

		// Sync OrientationGizmo with viewport camera when user orbits the 3D scene.
		if let Some(gizmo_id) = nodes.viewport_gizmo
			&& let Ok(shared) = viewport_shared.lock()
		{
			let angles = (shared.camera.yaw, shared.camera.pitch);
			let changed = last_gizmo_angles
				.map(|(y, p)| (y - angles.0).abs() > 1e-4 || (p - angles.1).abs() > 1e-4)
				.unwrap_or(true);
			if changed && let Some(orient) = window.tree_mut().get_widget_mut::<OrientationGizmo>(gizmo_id) {
				last_gizmo_angles = Some(angles);
				let cam = GizmoCamera::from_orbit(
					GizmoVec3::ZERO,
					5.0,
					angles.0,
					angles.1,
					Rad::new(std::f32::consts::FRAC_PI_4),
					1.0,
				);
				orient.set_camera(cam);
			}
		}

		// Update profiler & event readouts only when Baryon actually published a newer step.
		let cur_sim_gen = sim_gen.load(Ordering::Acquire);
		if cur_sim_gen != last_ui_sim_gen {
			match latest_frame.try_lock() {
				Ok(guard) => {
					let frame = Arc::clone(&guard);
					drop(guard);
					last_ui_sim_gen = cur_sim_gen;
					update_ui_readouts(window.tree_mut(), &nodes, &frame);
				}
				Err(TryLockError::WouldBlock) => {
					window.tree.needs_redraw = true;
				}
				Err(TryLockError::Poisoned(_)) => {}
			}
		}
	});

	if let Err(e) = app.run() {
		eprintln!("Baryon Observer exited with error: {e}");
	}

	cmd_tx.send(PhysicsCommand::Shutdown);
	render_signal.shutdown();
	let _ = render_handle.join();
	let _ = physics_handle.join();
}
