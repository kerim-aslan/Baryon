// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Baryon Swing: Spider-Man-style 3D web-swinging sandbox built on `baryon` and `nimbus`.

#![deny(unsafe_code)]
#![allow(clippy::suboptimal_flops)]

mod game;
#[allow(unsafe_code)]
mod mouse_lock;
mod renderer;
mod textures;
mod viewport;
mod world_gen;

use baryon::math::Vec3;
use game::{
	CameraMode, CommandSender, HeroState, InputKeys, SwingCommand, SwingHudState, SwingNotice, spawn_game_thread,
};
use nimbus::core::{Application, MethodTable, ObjectID, UiTree, WidgetRegistry, Window};
use nimbus::math::Color;
use nimbus::theme::{ElevationTokens, Monet, RadiusTokens, StrokeTokens, Theme};
use nimbus::ui::{Button, Text, Toast};
use observer::mochi_engine::MochiRenderEvent;
use renderer::{RenderHero, RenderSignal, SwingRenderFrame, spawn_render_thread};
use world_gen::UpdraftZone;
use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, TryLockError, mpsc};
use viewport::{SwingViewportShared, SwingViewportWidget};

#[derive(Clone, Copy)]
struct HudNodes {
	viewport: Option<ObjectID>,
	btn_camera: Option<ObjectID>,
	btn_pause: Option<ObjectID>,
	btn_slowmo: Option<ObjectID>,
	hud_speed: Option<ObjectID>,
	hud_alt: Option<ObjectID>,
	hud_rings: Option<ObjectID>,
	hud_score: Option<ObjectID>,
	hud_state: Option<ObjectID>,
}

fn update_hud(tree: &mut UiTree, nodes: &HudNodes, hud: &SwingHudState) {
	if let Some(id) = nodes.hud_speed
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = format!("{:3.0} km/h", hud.speed_kmh);
	}
	if let Some(id) = nodes.hud_alt
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = format!("ALT: {:2.0} m", hud.altitude_m);
	}
	if let Some(id) = nodes.hud_rings
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = format!("HALKA: {}/{}", hud.rings_collected, hud.rings_total);
	}
	if let Some(id) = nodes.hud_score
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		if hud.combo > 1 {
			txt.text = format!("SKOR: {} (x{})", hud.score, hud.combo);
		} else {
			txt.text = format!("SKOR: {}", hud.score);
		}
	}
	if let Some(id) = nodes.hud_state
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		let web_str = if hud.holding_prop {
			"KUTU TUTULUYOR (BIRAK -> FIRLAT!)"
		} else if hud.target_is_prop {
			"KUTU HEDEFLENDI (SOL TIK -> CEK)"
		} else if hud.web_taut {
			"AG GERGIN"
		} else if hud.web_attached {
			"AG GEVSEK"
		} else if hud.has_target {
			"AG HAZIR"
		} else {
			"HEDEF YOK"
		};
		let paused = if hud.paused { " | PAUSED" } else { "" };
		let slow = if hud.slow_mo { " | SLOW-MO" } else { "" };
		txt.text = format!(
			"{} | {} | {:.1}s{}{}",
			hud.state.label(),
			web_str,
			hud.elapsed_s,
			slow,
			paused
		);
	}
}

fn focus_viewport(tree: &mut UiTree, vp: Option<ObjectID>) {
	if let Some(id) = vp {
		tree.focused_node = Some(id);
	}
}

fn main() {
	nimbus::except::start();

	let (raw_cmd_tx, cmd_rx) = mpsc::channel::<SwingCommand>();
	let cmd_tx = CommandSender::new(raw_cmd_tx);
	let (ui_tx, ui_rx) = mpsc::channel::<SwingNotice>();

	let input_keys = Arc::new(Mutex::new(InputKeys::default()));
	let initial_frame = Arc::new(SwingRenderFrame {
		bodies: Vec::new(),
		static_batches: Arc::new(Vec::new()),
		ground_mesh: Arc::new((Vec::new(), Vec::new())),
		hero: RenderHero {
			position: Vec3::new(0.0, 78.0, -24.0),
			velocity: Vec3::ZERO,
			yaw: std::f32::consts::FRAC_PI_2,
			walk_phase: 0.0,
			flip_timer: 0.0,
			state: HeroState::Airborne,
			active_web: None,
			grabbed_prop: None,
		},
		cam_eye: Vec3::new(0.0, 80.0, -32.0),
		cam_yaw: std::f32::consts::FRAC_PI_2,
		cam_pitch: 0.06,
		preview_anchor: None,
		preview_is_prop: false,
		zip_visual: None,
		rings: Vec::new(),
		ring_bursts: Vec::new(),
		shockwave_bursts: Vec::new(),
		updrafts: Vec::new(),
		zero_g_zone: UpdraftZone {
			center: Vec3::ZERO,
			half_extents: Vec3::ONE,
		},
		active_vortex: None,
		vehicles: Vec::new(),
		crane_cables: Vec::new(),
		buildings_minimap: Arc::new(Vec::new()),
		hud: SwingHudState {
			state: HeroState::Airborne,
			speed_kmh: 0.0,
			altitude_m: 78.0,
			score: 0,
			combo: 0,
			rings_collected: 0,
			rings_total: 16,
			web_attached: false,
			web_taut: false,
			has_target: false,
			target_is_prop: false,
			holding_prop: false,
			slow_mo: false,
			paused: false,
			elapsed_s: 0.0,
		},
	});
	let latest_frame = Arc::new(Mutex::new(initial_frame));
	let sim_gen = Arc::new(AtomicU64::new(0));
	let render_signal = Arc::new(RenderSignal::new());
	let (mochi_tx, mochi_rx) = mpsc::channel::<MochiRenderEvent>();
	let viewport_shared = Arc::new(Mutex::new(SwingViewportShared::default()));

	let monet = Monet::from_system().unwrap_or_else(|| {
		Monet::new(
			Color::from_oklch(0.62, 0.20, 25.0),
			Color::from_oklch(0.58, 0.14, 245.0),
			Color::from_oklch(0.72, 0.14, 85.0),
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
	let main_handle = app.create_window(Window::new("Baryon Swing — Web-Swinging Sandbox", 1420, 880));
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

	let nodes_cell = Rc::new(Cell::new(HudNodes {
		viewport: None,
		btn_camera: None,
		btn_pause: None,
		btn_slowmo: None,
		hud_speed: None,
		hud_alt: None,
		hud_rings: None,
		hud_score: None,
		hud_state: None,
	}));

	{
		let keys_w = Arc::clone(&input_keys);
		let tx_w = cmd_tx.clone();
		let vp_w = Arc::clone(&viewport_shared);
		let sig_w = Arc::clone(&render_signal);
		let ui_tx_cam = ui_tx.clone();
		let wake_cam = Arc::clone(&wake_ui);
		let mut registry = WidgetRegistry::global().write().unwrap();
		nimbus::ui::register_widgets(&mut registry);
		registry.register("baryon_swing::viewport", move || {
			let ui_tx_inner = ui_tx_cam.clone();
			let wake_inner = Arc::clone(&wake_cam);
			Box::new(SwingViewportWidget::new(
				Arc::clone(&keys_w),
				tx_w.clone(),
				Arc::clone(&vp_w),
				Arc::clone(&sig_w),
				Arc::new(move |mode| {
					let _ = ui_tx_inner.send(SwingNotice::CameraChanged(mode));
					wake_inner();
				}),
			))
		});
	}

	let game_handle = spawn_game_thread(
		cmd_rx,
		ui_tx,
		input_keys,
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

	let mut events = MethodTable::new();
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("ToggleSlowMo", move || {
			tx.send(SwingCommand::ToggleSlowMo);
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}
	{
		let vp_cam = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("CycleCamera", move || {
			let mut next_mode = CameraMode::DynamicChase;
			if let Ok(mut vp) = vp_cam.lock() {
				vp.camera_mode = vp.camera_mode.next();
				next_mode = vp.camera_mode;
			}
			tx.send(SwingCommand::SetCameraMode(next_mode));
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
		events.register("Respawn", move || {
			tx.send(SwingCommand::Respawn);
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("ResetCourse", move || {
			tx.send(SwingCommand::ResetCourse);
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks;
		let nc = Rc::clone(&nodes_cell);
		events.register("TogglePause", move || {
			tx.send(SwingCommand::TogglePause);
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}

	let scene = nimbus::qdl::load_into_tree(include_str!("swing.qdl"), main_window.tree_mut(), &app_theme, &events)
		.expect("Failed to load swing.qdl");

	let nodes = HudNodes {
		viewport: scene.named_nodes.get("swing_viewport").copied(),
		btn_camera: scene.named_nodes.get("btn_camera").copied(),
		btn_pause: scene.named_nodes.get("btn_pause").copied(),
		btn_slowmo: scene.named_nodes.get("btn_slowmo").copied(),
		hud_speed: scene.named_nodes.get("hud_speed").copied(),
		hud_alt: scene.named_nodes.get("hud_alt").copied(),
		hud_rings: scene.named_nodes.get("hud_rings").copied(),
		hud_score: scene.named_nodes.get("hud_score").copied(),
		hud_state: scene.named_nodes.get("hud_state").copied(),
	};
	nodes_cell.set(nodes);
	focus_viewport(main_window.tree_mut(), nodes.viewport);

	let mut last_ui_sim_gen = 0_u64;

	app.set_on_pre_render(move |device, cmd_manager, window| {
		if let Some(vp_id) = nodes.viewport
			&& let Some(vp) = window.tree_mut().get_widget_mut::<SwingViewportWidget>(vp_id)
		{
			vp.poll_locked_mouse();
		}

		while let Ok(notice) = ui_rx.try_recv() {
			match notice {
				SwingNotice::Toast { title, message, kind } => {
					Toast::builder()
						.title(title)
						.message(message)
						.kind(kind)
						.show(window.tree_mut());
				}
				SwingNotice::PauseChanged(paused) => {
					if let Some(id) = nodes.btn_pause
						&& let Some(btn) = window.tree_mut().get_widget_mut::<Button>(id)
					{
						btn.label = if paused { "Resume" } else { "Pause" }.to_owned();
					}
				}
				SwingNotice::SlowMoChanged(slow) => {
					if let Some(id) = nodes.btn_slowmo
						&& let Some(btn) = window.tree_mut().get_widget_mut::<Button>(id)
					{
						btn.label = if slow { "Slow-Mo: ON" } else { "Slow-Mo (T)" }.to_owned();
					}
				}
				SwingNotice::CameraChanged(mode) => {
					if let Some(id) = nodes.btn_camera
						&& let Some(btn) = window.tree_mut().get_widget_mut::<Button>(id)
					{
						btn.label = format!("Cam: {}", mode.label());
					}
				}
			}
		}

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
			&& let Some(vp) = window.tree_mut().get_widget_mut::<SwingViewportWidget>(vp_id)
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
					eprintln!("Failed to import Mochi Swing texture: {err}");
				}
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
					if let Some(vp_id) = nodes.viewport
						&& let Some(vp) = window.tree_mut().get_widget_mut::<SwingViewportWidget>(vp_id)
					{
						vp.hud_frame = Some(frame);
					}
				}
				Err(TryLockError::WouldBlock) => {
					window.tree.needs_redraw = true;
				}
				Err(TryLockError::Poisoned(_)) => {}
			}
		}
	});

	if let Err(e) = app.run() {
		eprintln!("Baryon Swing exited with error: {e}");
	}

	cmd_tx.send(SwingCommand::Shutdown);
	render_signal.shutdown();
	let _ = render_handle.join();
	let _ = game_handle.join();
}
