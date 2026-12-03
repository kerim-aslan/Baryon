// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Baryon City: GTA-style open-world 3D physics action sandbox built on `baryon` and `nimbus`.

#![deny(unsafe_code)]

mod city;
mod game;
#[allow(unsafe_code)]
mod mouse_lock;
mod renderer;
mod viewport;

use baryon::math::Vec3;
use game::{CameraMode, CityCommand, CityHudState, CityNotice, CommandSender, InputKeys, WeaponKind, spawn_game_thread};
use nimbus::core::{Application, MethodTable, ObjectID, UiTree, WidgetRegistry, Window};
use nimbus::math::Color;
use nimbus::theme::{ElevationTokens, Monet, RadiusTokens, StrokeTokens, Theme};
use nimbus::ui::{Button, Text, Toast};
use renderer::{CityRenderFrame, ReadyFramebuffer, RenderSignal, SoftFramebuffer, spawn_render_thread};
use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, TryLockError, mpsc};
use viewport::{CityViewportShared, CityViewportWidget, GpuViewportTexture};

#[derive(Clone, Copy)]
struct HudNodes {
	viewport: Option<ObjectID>,
	btn_camera: Option<ObjectID>,
	btn_pause: Option<ObjectID>,
	btn_slowmo: Option<ObjectID>,
	hud_cash: Option<ObjectID>,
	hud_wanted: Option<ObjectID>,
	hud_hp: Option<ObjectID>,
	hud_mode: Option<ObjectID>,
	hud_hint: Option<ObjectID>,
	hud_mission_title: Option<ObjectID>,
	hud_mission_detail: Option<ObjectID>,
}

fn update_hud(tree: &mut UiTree, nodes: &HudNodes, hud: &CityHudState) {
	if let Some(id) = nodes.hud_cash
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = format!("${}", hud.cash);
	}
	if let Some(id) = nodes.hud_wanted
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		let mut stars = String::with_capacity(5);
		for i in 0..5 {
			stars.push(if i < hud.wanted_stars { '*' } else { '-' });
		}
		txt.text = format!("WANTED: {stars}");
	}
	if let Some(id) = nodes.hud_hp
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = format!("HP: {:3.0}", hud.hp);
	}
	if let Some(id) = nodes.hud_mode
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		let paused = if hud.paused { " | PAUSED" } else { "" };
		let nitro = if hud.nitro_active { " | NITRO" } else { "" };
		let brake = if hud.braking { " | FREN" } else { "" };
		txt.text = format!(
			"{} | {:3.0} km/h | {}{}{}{}",
			hud.mode_label, hud.speed_kmh, hud.weapon_label, nitro, brake, paused
		);
	}
	if let Some(id) = nodes.hud_hint
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = hud.hint.to_owned();
	}
	if let Some(id) = nodes.hud_mission_title
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = format!("GOREV: {}", hud.mission_title);
	}
	if let Some(id) = nodes.hud_mission_detail
		&& let Some(txt) = tree.get_widget_mut::<Text>(id)
	{
		txt.text = hud.mission_detail.to_owned();
	}
}

fn focus_viewport(tree: &mut UiTree, vp: Option<ObjectID>) {
	if let Some(id) = vp {
		tree.focused_node = Some(id);
	}
}

fn main() {
	nimbus::except::start();

	let (raw_cmd_tx, cmd_rx) = mpsc::channel::<CityCommand>();
	let cmd_tx = CommandSender::new(raw_cmd_tx);
	let (ui_tx, ui_rx) = mpsc::channel::<CityNotice>();

	let input_keys = Arc::new(Mutex::new(InputKeys::default()));
	let initial_frame = Arc::new(CityRenderFrame {
		bodies: Vec::new(),
		cars: Vec::new(),
		humanoids: Vec::new(),
		focus_pos: Vec3::new(0.0, 1.0, 12.0),
		focus_fwd: Vec3::X,
		cam_yaw: 0.0,
		cam_pitch: 0.12,
		road_quads: Arc::new(Vec::new()),
		road_stripes: Arc::new(Vec::new()),
		visual_effects: Vec::new(),
		waypoint: None,
		patron_pos: Vec3::new(8.5, 0.0, 12.0),
		enemies: Vec::new(),
		car_positions: Vec::new(),
		world_bounds: (Vec3::new(-95.0, 0.0, -95.0), Vec3::new(95.0, 0.0, 95.0)),
		step_counter: 0,
		hud: CityHudState {
			mode_label: "YAYA",
			in_vehicle: false,
			speed_kmh: 0.0,
			weapon_label: "Pistol",
			hp: 100.0,
			cash: 0,
			wanted_stars: 0,
			mission_title: "Gorev Yok",
			mission_detail: "Patron'a (M) git ve [E]'ye bas",
			hint: "[WASD] Yuru | [Sol Tik / G] Ates | [F] Arac | [E] Patron",
			slow_mo: false,
			paused: false,
			camera_shake: 0.0,
			braking: false,
			nitro_active: false,
		},
	});
	let latest_frame = Arc::new(Mutex::new(initial_frame));
	let sim_gen = Arc::new(AtomicU64::new(0));
	let render_signal = Arc::new(RenderSignal::new());
	let ready_fb = Arc::new(Mutex::new(ReadyFramebuffer::new(960, 600)));
	let ready_fb_gen = Arc::new(AtomicU64::new(0));
	let viewport_shared = Arc::new(Mutex::new(CityViewportShared::default()));

	let monet = Monet::from_system().unwrap_or_else(|| {
		Monet::new(
			Color::from_oklch(0.66, 0.15, 320.0),
			Color::from_oklch(0.60, 0.11, 200.0),
			Color::from_oklch(0.68, 0.13, 85.0),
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
	let main_handle = app.create_window(Window::new("Baryon City — Open World Sandbox", 1420, 880));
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
		hud_cash: None,
		hud_wanted: None,
		hud_hp: None,
		hud_mode: None,
		hud_hint: None,
		hud_mission_title: None,
		hud_mission_detail: None,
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
		registry.register("baryon_city::viewport", move || {
			let ui_tx_inner = ui_tx_cam.clone();
			let wake_inner = Arc::clone(&wake_cam);
			Box::new(CityViewportWidget::new(
				Arc::clone(&keys_w),
				tx_w.clone(),
				Arc::clone(&vp_w),
				Arc::clone(&sig_w),
				Arc::new(move |mode| {
					let _ = ui_tx_inner.send(CityNotice::CameraChanged(mode));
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
		Arc::clone(&ready_fb),
		Arc::clone(&ready_fb_gen),
		wake_ui,
	);

	let mut events = MethodTable::new();
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("SelectWeapon", move |idx: i32, _label: String| {
			let w = match idx {
				1 => WeaponKind::Smg,
				2 => WeaponKind::Rpg,
				_ => WeaponKind::Pistol,
			};
			tx.send(CityCommand::SelectWeapon(w));
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("ToggleVehicle", move || {
			tx.send(CityCommand::ToggleVehicle);
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("Interact", move || {
			tx.send(CityCommand::Interact);
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let nc = Rc::clone(&nodes_cell);
		events.register("ToggleSlowMo", move || {
			tx.send(CityCommand::ToggleSlowMo);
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
			let mut next_mode = CameraMode::ThirdPerson;
			if let Ok(mut vp) = vp_cam.lock() {
				vp.camera_mode = vp.camera_mode.next();
				next_mode = vp.camera_mode;
			}
			tx.send(CityCommand::SetCameraMode(next_mode));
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
		events.register("RestartCity", move || {
			tx.send(CityCommand::RestartCity);
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}
	{
		let tx = cmd_tx.clone();
		let tq = tasks;
		let nc = Rc::clone(&nodes_cell);
		events.register("TogglePause", move || {
			tx.send(CityCommand::TogglePause);
			let vp = nc.get().viewport;
			tq.push_tree(move |tree| focus_viewport(tree, vp));
		});
	}

	let scene = nimbus::qdl::load_into_tree(include_str!("city.qdl"), main_window.tree_mut(), &app_theme, &events)
		.expect("Failed to load city.qdl");

	let nodes = HudNodes {
		viewport: scene.named_nodes.get("city_viewport").copied(),
		btn_camera: scene.named_nodes.get("btn_camera").copied(),
		btn_pause: scene.named_nodes.get("btn_pause").copied(),
		btn_slowmo: scene.named_nodes.get("btn_slowmo").copied(),
		hud_cash: scene.named_nodes.get("hud_cash").copied(),
		hud_wanted: scene.named_nodes.get("hud_wanted").copied(),
		hud_hp: scene.named_nodes.get("hud_hp").copied(),
		hud_mode: scene.named_nodes.get("hud_mode").copied(),
		hud_hint: scene.named_nodes.get("hud_hint").copied(),
		hud_mission_title: scene.named_nodes.get("hud_mission_title").copied(),
		hud_mission_detail: scene.named_nodes.get("hud_mission_detail").copied(),
	};
	nodes_cell.set(nodes);
	focus_viewport(main_window.tree_mut(), nodes.viewport);

	let mut staging_fb = SoftFramebuffer::new(960, 600);
	let mut last_uploaded_fb_gen = 0_u64;
	let mut last_ui_sim_gen = 0_u64;

	app.set_on_pre_render(move |device, _cmd_manager, window| {
		if let Some(vp_id) = nodes.viewport
			&& let Some(vp) = window.tree_mut().get_widget_mut::<CityViewportWidget>(vp_id)
		{
			vp.poll_locked_mouse();
		}

		while let Ok(notice) = ui_rx.try_recv() {
			match notice {
				CityNotice::Toast { title, message, kind } => {
					Toast::builder()
						.title(title)
						.message(message)
						.kind(kind)
						.show(window.tree_mut());
				}
				CityNotice::PauseChanged(paused) => {
					if let Some(id) = nodes.btn_pause
						&& let Some(btn) = window.tree_mut().get_widget_mut::<Button>(id)
					{
						btn.label = if paused { "Resume" } else { "Pause" }.to_owned();
					}
				}
				CityNotice::SlowMoChanged(slow) => {
					if let Some(id) = nodes.btn_slowmo
						&& let Some(btn) = window.tree_mut().get_widget_mut::<Button>(id)
					{
						btn.label = if slow { "Slow-Mo: ON" } else { "Slow-Mo (T)" }.to_owned();
					}
				}
				CityNotice::CameraChanged(mode) => {
					if let Some(id) = nodes.btn_camera
						&& let Some(btn) = window.tree_mut().get_widget_mut::<Button>(id)
					{
						btn.label = format!("Cam: {}", mode.label());
					}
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
						&& let Some(vp) = window.tree_mut().get_widget_mut::<CityViewportWidget>(vp_id)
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
		eprintln!("Baryon City exited with error: {e}");
	}

	cmd_tx.send(CityCommand::Shutdown);
	render_signal.shutdown();
	let _ = render_handle.join();
	let _ = game_handle.join();
}
