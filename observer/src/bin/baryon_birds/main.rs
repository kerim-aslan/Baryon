// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Baryon Birds: 3D slingshot destruction game built on `baryon` and `nimbus`.

#![forbid(unsafe_code)]

mod game;
mod levels;
mod renderer;
mod viewport;

use game::{BirdsCommand, BirdsNotice, CommandSender, spawn_physics_thread};
use levels::LevelKind;
use nimbus::core::{Application, MethodTable, ObjectID, WidgetRegistry, Window};
use nimbus::math::Color;
use nimbus::theme::{ElevationTokens, Monet, RadiusTokens, StrokeTokens, Theme};
use nimbus::ui::{Button, Text};
use observer::mochi_engine::MochiRenderEvent;
use renderer::{BirdsRenderFrame, RenderSignal, spawn_render_thread};
use std::cell::Cell;
use std::rc::Rc;
use std::sync::{Arc, Mutex, mpsc};
use viewport::{BirdsViewportShared, BirdsViewportWidget};

const BIRDS_QDL: &str = include_str!("birds.qdl");

fn main() {
	nimbus::except::start();

	let (raw_cmd_tx, cmd_rx) = mpsc::channel::<BirdsCommand>();
	let cmd_tx = CommandSender::new(raw_cmd_tx);
	let (ui_tx, ui_rx) = mpsc::channel::<BirdsNotice>();
	let (mochi_tx, mochi_rx) = mpsc::channel::<MochiRenderEvent>();

	let latest_frame = Arc::new(Mutex::new(Arc::new(BirdsRenderFrame::default())));
	let viewport_shared = Arc::new(Mutex::new(BirdsViewportShared::default()));
	let render_signal = Arc::new(RenderSignal::new());

	let monet = Monet::from_system().unwrap_or_else(|| {
		Monet::new(
			Color::from_oklch(0.66, 0.15, 15.0),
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
	let main_handle = app.create_window(Window::new("Baryon Birds — Slingshot Physics", 1280, 780));
	let main_window = app.window_mut(main_handle).expect("main window created");
	let tasks = main_window.task_queue();

	let wake_ui: Arc<dyn Fn() + Send + Sync> = {
		let tq = tasks.clone();
		Arc::new(move || {
			tq.push_tree(|tree| {
				tree.needs_redraw = true;
			});
		})
	};

	let cam_btn_cell = Rc::new(Cell::new(None::<ObjectID>));
	let on_toggle_cam: Arc<dyn Fn(bool) + Send + Sync> = {
		let tq = tasks.clone();
		Arc::new(move |_bird_pov: bool| {
			tq.push_tree(|tree| {
				tree.needs_redraw = true;
			});
		})
	};

	{
		let vp_cmd = cmd_tx.clone();
		let vp_shared = Arc::clone(&viewport_shared);
		let vp_sig = Arc::clone(&render_signal);
		let cb = Arc::clone(&on_toggle_cam);
		let mut registry = WidgetRegistry::global().write().unwrap();
		nimbus::ui::register_widgets(&mut registry);
		registry.register("baryon::birds_viewport", move || {
			Box::new(BirdsViewportWidget::new(
				vp_cmd.clone(),
				Arc::clone(&vp_shared),
				Arc::clone(&vp_sig),
				Arc::clone(&cb),
			))
		});
	}

	let viewport_id_cell = Rc::new(Cell::new(None::<ObjectID>));
	let mut events = MethodTable::new();
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let vp_cell = Rc::clone(&viewport_id_cell);
		events.register("SelectLevel", move |idx: i32, _label: String| {
			if idx >= 0
				&& let Some(&lvl) = LevelKind::ALL.get(idx as usize)
			{
				tx.send(BirdsCommand::SelectLevel(lvl));
			}
			let vp = vp_cell.get();
			tq.push_tree(move |tree| {
				if let Some(id) = vp {
					tree.focused_node = Some(id);
				}
			});
		});
	}
	{
		let tx = cmd_tx.clone();
		events.register("TriggerAbility", move || tx.send(BirdsCommand::TriggerAbility));
	}
	{
		let tx = cmd_tx.clone();
		events.register("NextBird", move || tx.send(BirdsCommand::NextBird));
	}
	{
		let tx = cmd_tx.clone();
		events.register("ResetLevel", move || tx.send(BirdsCommand::ResetLevel));
	}
	{
		let vp_shared = Arc::clone(&viewport_shared);
		let sig = Arc::clone(&render_signal);
		let tq = tasks;
		let btn_cell = Rc::clone(&cam_btn_cell);
		events.register("ToggleCamera", move || {
			let bird_pov = if let Ok(mut vp) = vp_shared.lock() {
				vp.bird_pov = !vp.bird_pov;
				vp.bird_pov
			} else {
				true
			};
			sig.notify();
			let bid = btn_cell.get();
			tq.push_tree(move |tree| {
				if let Some(id) = bid
					&& let Some(btn) = tree.get_widget_mut::<Button>(id)
				{
					btn.label = if bird_pov {
						"Cam: Bird-POV (C)"
					} else {
						"Cam: Orbit (C)"
					}
					.to_owned();
				}
			});
		});
	}

	let scene = nimbus::qdl::load_into_tree(BIRDS_QDL, main_window.tree_mut(), &app_theme, &events)
		.expect("Failed to load birds.qdl");
	let hud_status_id = scene.named_nodes.get("hud_status").copied();
	let viewport_id = scene.named_nodes.get("viewport").copied();
	cam_btn_cell.set(scene.named_nodes.get("btn_cam").copied());
	viewport_id_cell.set(viewport_id);
	if let Some(id) = viewport_id {
		main_window.tree_mut().focused_node = Some(id);
	}

	let sim_handle = spawn_physics_thread(
		cmd_rx,
		ui_tx,
		Arc::clone(&latest_frame),
		Arc::clone(&render_signal),
		Arc::clone(&wake_ui),
	);
	let render_handle = spawn_render_thread(
		Arc::clone(&latest_frame),
		Arc::clone(&viewport_shared),
		Arc::clone(&render_signal),
		mochi_tx,
		Arc::clone(&wake_ui),
	);

	app.set_on_pre_render(move |device, cmd_manager, window| {
		while let Ok(notice) = ui_rx.try_recv() {
			match notice {
				BirdsNotice::HudUpdate {
					score,
					pigs_left,
					birds_left,
					current_bird,
					won,
					lost,
				} => {
					if let Some(id) = hud_status_id
						&& let Some(txt) = window.tree_mut().get_widget_mut::<Text>(id)
					{
						let state_str = if won {
							"YOU WIN! (Press R)"
						} else if lost {
							"OUT OF BIRDS! (Press R)"
						} else {
							current_bird.map_or("None", |b| b.label())
						};
						txt.text = format!("Score: {score} | Pigs: {pigs_left} | Birds: {birds_left} | {state_str}");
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
			&& let Some(vp_id) = viewport_id
			&& let Some(vp) = window.tree_mut().get_widget_mut::<BirdsViewportWidget>(vp_id)
		{
			match vp
				.mochi_tex
				.import_target(device, cmd_manager, handle, allocation_size, width, height)
			{
				Ok(tex_id) => {
					vp.texture_id = Some(tex_id);
					window.tree_mut().needs_redraw = true;
				}
				Err(err) => eprintln!("Failed to import Mochi Birds texture: {err}"),
			}
		}
	});

	if let Err(e) = app.run() {
		eprintln!("Baryon Birds exited with error: {e}");
	}

	cmd_tx.send(BirdsCommand::Shutdown);
	render_signal.shutdown();
	let _ = sim_handle.join();
	let _ = render_handle.join();
}
