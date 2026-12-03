// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Baryon Drive: playable 3D physics action racer built on `baryon`'s `RaycastVehicle`,
//! Voronoi fracture, CCD projectiles, explosions, buoyancy, and force fields.

#![forbid(unsafe_code)]

mod game;
mod renderer;
mod tracks;
mod viewport;

use baryon::WheelCastMode;
use baryon::math::{Pose, Vec3};
use game::{CameraMode, CommandSender, DriveKeys, GameCommand, GameHudState, GameNotice, spawn_game_thread};
use nimbus::core::{Application, MethodTable, ObjectID, UiTree, WidgetRegistry, Window};
use nimbus::math::Color;
use nimbus::theme::{ElevationTokens, Monet, RadiusTokens, StrokeTokens, Theme};
use nimbus::ui::{Button, MultiProgressBar, ProgressSegment, Text, Toast};
use renderer::{GameRenderFrame, ReadyFramebuffer, RenderSignal, SoftFramebuffer, spawn_render_thread};
use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, TryLockError, mpsc};
use tracks::TrackKind;
use viewport::{DriveViewportShared, DriveViewportWidget, GpuViewportTexture};

#[derive(Clone, Copy)]
struct HudNodes {
	viewport: Option<ObjectID>,
	btn_camera: Option<ObjectID>,
	btn_pause: Option<ObjectID>,
	btn_slowmo: Option<ObjectID>,
	hud_speed: Option<ObjectID>,
	hud_wheels: Option<ObjectID>,
	hud_nitro_label: Option<ObjectID>,
	hud_nitro: Option<ObjectID>,
	hud_lap: Option<ObjectID>,
	hud_drift: Option<ObjectID>,
	hud_chaos: Option<ObjectID>,
	hud_weapons: Option<ObjectID>,
}

fn format_lap_time(secs: f32) -> String {
	let mins = (secs / 60.0).floor() as u32;
	let rem = (mins as f32).mul_add(-60.0, secs);
	format!("{mins:02}:{rem:04.1}")
}

fn update_hud(tree: &mut UiTree, nodes: &HudNodes, hud: &GameHudState) {
	if let Some(id) = nodes.hud_speed
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = format!(
			"{:3.0} km/h | GEAR {} ({:2.0}% RPM)",
			hud.speed_kmh,
			hud.gear_label,
			hud.rpm_ratio * 100.0
		);
	}
	if let Some(id) = nodes.hud_wheels
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		let paused_tag = if hud.paused { " | PAUSED" } else { "" };
		let slow_tag = if hud.slow_mo { " | SLOW-MO" } else { "" };
		txt.text = format!(
			"Wheels: {}/4 | {} | {}{}{}",
			hud.grounded_wheels, hud.cast_mode_label, hud.track_name, slow_tag, paused_tag
		);
	}
	if let Some(id) = nodes.hud_nitro_label
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		let tag = if hud.nitro_active { " BOOST!" } else { "" };
		txt.text = format!("NITRO {:3.0}%{}", hud.nitro_ratio * 100.0, tag);
	}
	if let Some(id) = nodes.hud_nitro
		&& let Some(bar) = tree.get_widget_mut::<MultiProgressBar>(id)
	{
		bar.max = Some(1.0);
		let col = if hud.nitro_active {
			Color::new(0.25, 0.90, 1.00, 1.0)
		} else {
			Color::new(0.32, 0.72, 0.96, 1.0)
		};
		bar.segments = vec![
			ProgressSegment::new(hud.nitro_ratio.clamp(0.0, 1.0), Some(col)),
			ProgressSegment::new(
				(1.0 - hud.nitro_ratio).clamp(0.0, 1.0),
				Some(Color::new(0.18, 0.21, 0.28, 1.0)),
			),
		];
	}
	if let Some(id) = nodes.hud_lap
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		let cur = format_lap_time(hud.lap_time_s);
		let best = hud.best_lap_s.map_or_else(|| "--:--.-".to_owned(), format_lap_time);
		txt.text = format!(
			"LAP {} | CP {}/{} | {} | BEST {}",
			hud.lap,
			hud.checkpoint_idx + 1,
			hud.total_checkpoints.max(1),
			cur,
			best
		);
	}
	if let Some(id) = nodes.hud_drift
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		if hud.is_drifting {
			txt.text = format!("DRIFT +{}! | SCORE {}", hud.drift_combo, hud.total_drift_score);
		} else {
			txt.text = format!("DRIFT +0 | SCORE {}", hud.total_drift_score);
		}
	}
	if let Some(id) = nodes.hud_chaos
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = format!(
			"CHAOS {} | x{} | SHARDS {}",
			hud.chaos_score, hud.chaos_combo, hud.shattered_count
		);
	}
	if let Some(id) = nodes.hud_weapons
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		let can = if hud.cannon_ready { "READY" } else { "RELOAD" };
		let bls = if hud.blast_ready { "READY" } else { "CHARGE" };
		let vtx = if hud.vortex_enabled { "ON" } else { "OFF" };
		txt.text = format!("Cannon: {can} | Blast: {bls} | Vortex: {vtx}");
	}
}

fn focus_viewport(tree: &mut UiTree, vp: Option<ObjectID>) {
	if let Some(id) = vp {
		tree.focused_node = Some(id);
	}
}

fn main() {
	nimbus::except::start();

	let (raw_cmd_tx, cmd_rx) = mpsc::channel::<GameCommand>();
	let cmd_tx = CommandSender::new(raw_cmd_tx);
	let (ui_tx, ui_rx) = mpsc::channel::<GameNotice>();

	let drive_keys = Arc::new(Mutex::new(DriveKeys::default()));
	let initial_frame = Arc::new(GameRenderFrame {
		bodies: Vec::new(),
		player_pose: Pose::IDENTITY,
		player_forward: Vec3::X,
		player_velocity: Vec3::ZERO,
		wheels: Vec::new(),
		road_quads: Arc::new(Vec::new()),
		road_stripes: Arc::new(Vec::new()),
		checkpoints: Arc::new(Vec::new()),
		visual_zones: Arc::new(Vec::new()),
		visual_effects: Vec::new(),
		active_cp: 0,
		skid_marks: Vec::new(),
		world_bounds: (Vec3::new(-90.0, 0.0, -90.0), Vec3::new(90.0, 0.0, 90.0)),
		step_counter: 0,
		hud: GameHudState {
			speed_kmh: 0.0,
			gear_label: "N",
			rpm_ratio: 0.14,
			nitro_ratio: 1.0,
			nitro_active: false,
			braking: false,
			reversing: false,
			is_drifting: false,
			lap: 1,
			checkpoint_idx: 0,
			total_checkpoints: 8,
			lap_time_s: 0.0,
			best_lap_s: None,
			drift_combo: 0,
			total_drift_score: 0,
			chaos_score: 0,
			chaos_combo: 1,
			shattered_count: 0,
			slow_mo: false,
			vortex_enabled: true,
			cannon_ready: true,
			blast_ready: true,
			camera_shake: 0.0,
			grounded_wheels: 4,
			cast_mode_label: "SphereSweep",
			track_name: "Chaos Arena",
			paused: false,
		},
	});
	let latest_frame = Arc::new(Mutex::new(initial_frame));
	let sim_gen = Arc::new(AtomicU64::new(0));
	let render_signal = Arc::new(RenderSignal::new());
	let ready_fb = Arc::new(Mutex::new(ReadyFramebuffer::new(960, 600)));
	let ready_fb_gen = Arc::new(AtomicU64::new(0));
	let viewport_shared = Arc::new(Mutex::new(DriveViewportShared::default()));

	let monet = Monet::from_system().unwrap_or_else(|| {
		Monet::new(
			Color::from_oklch(0.66, 0.15, 355.0),
			Color::from_oklch(0.60, 0.10, 215.0),
			Color::from_oklch(0.66, 0.12, 85.0),
			true,
		)
	});
	let theme = Theme {
		elevation: ElevationTokens::default(),
		radius: RadiusTokens::default(),
		stroke: StrokeTokens::default(),
		monet,
	};

	let mut app = Application::new(theme);
	let app_theme = app.theme;
	let main_handle = app.create_window(Window::new("Baryon Drive — Chaos Physics Action", 1400, 880));
	let main_window = app.window_mut(main_handle).unwrap();
	let tasks = main_window.task_queue();

	let wake_ui: Arc<dyn Fn() + Send + Sync> = {
		let tq = tasks.clone();
		Arc::new(move || {
			tq.push_tree(|_| {});
		})
	};

	let nodes_cell = Rc::new(Cell::new(HudNodes {
		viewport: None,
		btn_camera: None,
		btn_pause: None,
		btn_slowmo: None,
		hud_speed: None,
		hud_wheels: None,
		hud_nitro_label: None,
		hud_nitro: None,
		hud_lap: None,
		hud_drift: None,
		hud_chaos: None,
		hud_weapons: None,
	}));

	{
		let keys_w = Arc::clone(&drive_keys);
		let tx_w = cmd_tx.clone();
		let vp_w = Arc::clone(&viewport_shared);
		let sig_w = Arc::clone(&render_signal);
		let ui_tx_cam = ui_tx.clone();
		let wake_cam = Arc::clone(&wake_ui);
		let mut registry = WidgetRegistry::global().write().unwrap();
		nimbus::ui::register_widgets(&mut registry);
		registry.register("baryon_drive::viewport", move || {
			let ui_tx_inner = ui_tx_cam.clone();
			let wake_inner = Arc::clone(&wake_cam);
			Box::new(DriveViewportWidget::new(
				Arc::clone(&keys_w),
				tx_w.clone(),
				Arc::clone(&vp_w),
				Arc::clone(&sig_w),
				Arc::new(move |mode| {
					let _ = ui_tx_inner.send(GameNotice::CameraChanged(mode));
					wake_inner();
				}),
			))
		});
	}

	let game_handle = spawn_game_thread(
		cmd_rx,
		ui_tx,
		drive_keys,
		Arc::clone(&latest_frame),
		Arc::clone(&sim_gen),
		Arc::clone(&render_signal),
		Arc::clone(&wake_ui),
	);
	let render_handle = spawn_render_thread(
		Arc::clone(&render_signal),
		Arc::clone(&latest_frame),
		Arc::clone(&viewport_shared),
		Arc::clone(&ready_fb),
		Arc::clone(&ready_fb_gen),
		wake_ui,
	);

	let mut events = MethodTable::new();
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("SelectTrack", move |idx: usize, _label: String| {
			if let Some(&kind) = TrackKind::ALL.get(idx) {
				tx.send(GameCommand::SelectTrack(kind));
			}
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("FireCannon", move || {
			tx.send(GameCommand::FireCannon);
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("TriggerShockwave", move || {
			tx.send(GameCommand::TriggerShockwave);
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("ToggleSlowMo", move || {
			tx.send(GameCommand::ToggleSlowMo);
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}
	{
		let vp_cam = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("CycleCamera", move || {
			let mut next_mode = CameraMode::Chase;
			if let Ok(mut vp) = vp_cam.lock() {
				vp.camera_mode = vp.camera_mode.next();
				next_mode = vp.camera_mode;
			}
			sig.notify();
			let n = nc.get();
			tq.push_tree(move |tree| {
				if let Some(id) = n.btn_camera
					&& let Some(btn) = tree.get_widget_mut::<Button>(id)
				{
					btn.label = format!("Cam: {}", next_mode.label());
				}
				focus_viewport(tree, n.viewport);
			});
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("SetCastMode", move |idx: i32, _label: String| {
			let mode = if idx == 1 {
				WheelCastMode::Raycast
			} else {
				WheelCastMode::SphereSweep
			};
			tx.send(GameCommand::SetCastMode(mode));
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("FlipCar", move || {
			tx.send(GameCommand::FlipCar);
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("ResetCar", move || {
			tx.send(GameCommand::ResetCar);
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("RestartTrack", move || {
			tx.send(GameCommand::RestartTrack);
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks;
		let nc = Rc::clone(&nodes_cell);
		events.register("TogglePause", move || {
			tx.send(GameCommand::TogglePause);
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}

	let scene = nimbus::qdl::load_into_tree(include_str!("drive.qdl"), main_window.tree_mut(), &app_theme, &events)
		.expect("Failed to load drive.qdl");

	let nodes = HudNodes {
		viewport: scene.named_nodes.get("game_viewport").copied(),
		btn_camera: scene.named_nodes.get("btn_camera").copied(),
		btn_pause: scene.named_nodes.get("btn_pause").copied(),
		btn_slowmo: scene.named_nodes.get("btn_slowmo").copied(),
		hud_speed: scene.named_nodes.get("hud_speed").copied(),
		hud_wheels: scene.named_nodes.get("hud_wheels").copied(),
		hud_nitro_label: scene.named_nodes.get("hud_nitro_label").copied(),
		hud_nitro: scene.named_nodes.get("hud_nitro").copied(),
		hud_lap: scene.named_nodes.get("hud_lap").copied(),
		hud_drift: scene.named_nodes.get("hud_drift").copied(),
		hud_chaos: scene.named_nodes.get("hud_chaos").copied(),
		hud_weapons: scene.named_nodes.get("hud_weapons").copied(),
	};
	nodes_cell.set(nodes);
	focus_viewport(main_window.tree_mut(), nodes.viewport);

	let mut staging_fb = SoftFramebuffer::new(960, 600);
	let mut last_uploaded_fb_gen = 0_u64;
	let mut last_ui_sim_gen = 0_u64;

	app.set_on_pre_render(move |device, _cmd_manager, window| {
		while let Ok(notice) = ui_rx.try_recv() {
			match notice {
				GameNotice::Toast { title, message, kind } => {
					Toast::builder()
						.title(title)
						.message(message)
						.kind(kind)
						.show(window.tree_mut());
				}
				GameNotice::PauseChanged(paused) => {
					if let Some(id) = nodes.btn_pause
						&& let Some(btn) = window.tree_mut().get_widget_mut::<Button>(id)
					{
						btn.label = if paused { "Resume" } else { "Pause" }.to_owned();
					}
				}
				GameNotice::SlowMoChanged(slow) => {
					if let Some(id) = nodes.btn_slowmo
						&& let Some(btn) = window.tree_mut().get_widget_mut::<Button>(id)
					{
						btn.label = if slow { "Slow-Mo: ON" } else { "Slow-Mo (T)" }.to_owned();
					}
				}
				GameNotice::CameraChanged(mode) => {
					if let Some(id) = nodes.btn_camera
						&& let Some(btn) = window.tree_mut().get_widget_mut::<Button>(id)
					{
						btn.label = format!("Cam: {}", mode.label());
					}
				}
				GameNotice::TrackChanged => {
					focus_viewport(window.tree_mut(), nodes.viewport);
				}
			}
		}

		let cur_fb_gen = ready_fb_gen.load(Ordering::Acquire);
		if cur_fb_gen != last_uploaded_fb_gen {
			match ready_fb.try_lock() {
				Ok(mut ready) => {
					std::mem::swap(&mut staging_fb, &mut ready.fb);
					last_uploaded_fb_gen = ready.generation;
					drop(ready);

					if let Some(vp_id) = nodes.viewport
						&& let Some(vp) = window.tree_mut().get_widget_mut::<DriveViewportWidget>(vp_id)
					{
						let tex = vp.gpu_tex.get_or_insert_with(|| {
							GpuViewportTexture::new(device, staging_fb.width, staging_fb.height)
						});
						tex.ensure_size(device, staging_fb.width, staging_fb.height);
						tex.upload(&staging_fb.pixels);
						vp.texture_id = Some(tex.texture_id);
					}
				}
				Err(TryLockError::WouldBlock) => {
					window.tree.needs_redraw = true;
				}
				Err(TryLockError::Poisoned(_)) => {}
			}
		}

		let cur_sim_gen = sim_gen.load(Ordering::Acquire);
		if cur_sim_gen != last_ui_sim_gen {
			match latest_frame.try_lock() {
				Ok(guard) => {
					let frame = Arc::clone(&guard);
					drop(guard);
					last_ui_sim_gen = cur_sim_gen;
					update_hud(window.tree_mut(), &nodes, &frame.hud);
				}
				Err(TryLockError::WouldBlock) => {
					window.tree.needs_redraw = true;
				}
				Err(TryLockError::Poisoned(_)) => {}
			}
		}
	});

	if let Err(e) = app.run() {
		eprintln!("Baryon Drive exited with error: {e}");
	}

	cmd_tx.send(GameCommand::Shutdown);
	render_signal.shutdown();
	let _ = render_handle.join();
	let _ = game_handle.join();
}
