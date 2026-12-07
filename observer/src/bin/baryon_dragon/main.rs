// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Baryon Dragon: articulated 3D dragon flight & fire-breath destruction simulation.

#![forbid(unsafe_code)]

mod game;
mod renderer;
mod viewport;

use game::{CommandSender, DragonCommand, DragonKeys, DragonNotice, spawn_physics_thread};
use nimbus::core::{Application, MethodTable, WidgetRegistry, Window};
use nimbus::math::Color;
use nimbus::theme::{ElevationTokens, Monet, RadiusTokens, StrokeTokens, Theme};
use nimbus::ui::Text;
use observer::mochi_engine::MochiRenderEvent;
use renderer::{DragonRenderFrame, RenderSignal, spawn_render_thread};
use std::rc::Rc;
use std::sync::{Arc, Mutex, mpsc};
use viewport::{DragonViewportShared, DragonViewportWidget};

const DRAGON_QDL: &str = include_str!("dragon.qdl");

fn main() {
	nimbus::except::start();

	let (raw_cmd_tx, cmd_rx) = mpsc::channel::<DragonCommand>();
	let cmd_tx = CommandSender::new(raw_cmd_tx);
	let (ui_tx, ui_rx) = mpsc::channel::<DragonNotice>();
	let (mochi_tx, mochi_rx) = mpsc::channel::<MochiRenderEvent>();

	let keys_shared = Arc::new(Mutex::new(DragonKeys::default()));
	let latest_frame = Arc::new(Mutex::new(Arc::new(DragonRenderFrame::default())));
	let viewport_shared = Arc::new(Mutex::new(DragonViewportShared::default()));
	let render_signal = Arc::new(RenderSignal::new());

	let monet = Monet::from_system().unwrap_or_else(|| {
		Monet::new(
			Color::from_oklch(0.66, 0.15, 25.0),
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
	let main_handle = app.create_window(Window::new("Baryon Dragon — Flight & Fire Breath", 1280, 780));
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

	{
		let keys_w = Arc::clone(&keys_shared);
		let vp_cmd = cmd_tx.clone();
		let vp_shared = Arc::clone(&viewport_shared);
		let vp_sig = Arc::clone(&render_signal);
		let mut registry = WidgetRegistry::global().write().unwrap();
		nimbus::ui::register_widgets(&mut registry);
		registry.register("baryon::dragon_viewport", move || {
			Box::new(DragonViewportWidget::new(
				Arc::clone(&keys_w),
				vp_cmd.clone(),
				Arc::clone(&vp_shared),
				Arc::clone(&vp_sig),
			))
		});
	}

	let viewport_id_cell = Rc::new(std::cell::Cell::new(None::<nimbus::core::ObjectID>));
	let mut events = MethodTable::new();
	{
		let tx = cmd_tx.clone();
		let tq = tasks.clone();
		let vp_cell = Rc::clone(&viewport_id_cell);
		events.register("ToggleFire", move || {
			tx.send(DragonCommand::ToggleFire);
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
		let tq = tasks;
		let vp_cell = Rc::clone(&viewport_id_cell);
		events.register("ResetWorld", move || {
			tx.send(DragonCommand::ResetWorld);
			let vp = vp_cell.get();
			tq.push_tree(move |tree| {
				if let Some(id) = vp {
					tree.focused_node = Some(id);
				}
			});
		});
	}

	let scene = nimbus::qdl::load_into_tree(DRAGON_QDL, main_window.tree_mut(), &app_theme, &events)
		.expect("Failed to load dragon.qdl");
	let hud_status_id = scene.named_nodes.get("hud_status").copied();
	let viewport_id = scene.named_nodes.get("viewport").copied();
	viewport_id_cell.set(viewport_id);
	if let Some(id) = viewport_id {
		main_window.tree_mut().focused_node = Some(id);
	}

	let sim_handle = spawn_physics_thread(
		Arc::clone(&keys_shared),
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
				DragonNotice::HudUpdate {
					speed_kmh,
					altitude,
					score,
				} => {
					if let Some(id) = hud_status_id
						&& let Some(txt) = window.tree_mut().get_widget_mut::<Text>(id)
					{
						txt.text = format!("Speed: {speed_kmh:.0} km/h | Alt: {altitude:.1} m | Score: {score}");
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
			&& let Some(vp) = window.tree_mut().get_widget_mut::<DragonViewportWidget>(vp_id)
		{
			match vp
				.mochi_tex
				.import_target(device, cmd_manager, handle, allocation_size, width, height)
			{
				Ok(tex_id) => {
					vp.texture_id = Some(tex_id);
					window.tree_mut().needs_redraw = true;
				}
				Err(err) => eprintln!("Failed to import Mochi Dragon texture: {err}"),
			}
		}
	});

	if let Err(e) = app.run() {
		eprintln!("Baryon Dragon exited with error: {e}");
	}

	cmd_tx.send(DragonCommand::Shutdown);
	render_signal.shutdown();
	let _ = sim_handle.join();
	let _ = render_handle.join();
}
