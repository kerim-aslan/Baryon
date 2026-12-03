// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::mochi_bridge::{MochiGpuContext, MochiRenderEvent};
use crate::renderer::RenderFrameData;
use crate::viewport::ViewportShared;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

struct SignalState {
	generation: u64,
	shutdown: bool,
}

/// Thread-safe wakeup signal shared between Nimbus UI, Baryon physics, and the 3D render worker.
pub struct RenderSignal {
	state: Mutex<SignalState>,
	cv: Condvar,
}

impl RenderSignal {
	#[must_use]
	pub fn new() -> Self {
		Self {
			state: Mutex::new(SignalState {
				generation: 1,
				shutdown: false,
			}),
			cv: Condvar::new(),
		}
	}

	/// Marks the scene or viewport dirty and wakes the render worker.
	pub fn notify(&self) {
		if let Ok(mut guard) = self.state.lock() {
			guard.generation = guard.generation.wrapping_add(1);
			self.cv.notify_one();
		}
	}

	/// Requests the render worker to exit cleanly.
	pub fn shutdown(&self) {
		if let Ok(mut guard) = self.state.lock() {
			guard.shutdown = true;
			self.cv.notify_all();
		}
	}

	fn wait_for_change(&self, last_gen: u64) -> Option<u64> {
		let mut guard = self.state.lock().ok()?;
		while !guard.shutdown && guard.generation == last_gen {
			guard = self.cv.wait(guard).ok()?;
		}
		if guard.shutdown { None } else { Some(guard.generation) }
	}
}

impl Default for RenderSignal {
	fn default() -> Self {
		Self::new()
	}
}

/// Spawns the dedicated Mochi Vulkan 3D render thread (`baryon-observer-mochi`).
///
/// Keeps Mochi 3D rendering completely off the Nimbus UI thread and off the Baryon physics thread.
/// Automatically coalesces intermediate physics/camera updates so the worker always renders the
/// latest state without falling behind in a queue.
pub fn spawn_render_thread(
	signal: Arc<RenderSignal>,
	latest_frame: Arc<Mutex<Arc<RenderFrameData>>>,
	viewport_shared: Arc<Mutex<ViewportShared>>,
	event_tx: Sender<MochiRenderEvent>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-observer-mochi".to_owned())
		.spawn(move || {
			let mut mochi = match MochiGpuContext::new() {
				Ok(ctx) => ctx,
				Err(err) => {
					eprintln!("Failed to initialize Mochi graphics engine: {err}");
					return;
				}
			};

			let mut current_size: (u32, u32) = (0, 0);
			let mut last_seen_gen = 0_u64;
			let start_time = Instant::now();
			let mut last_frame_time = start_time;

			while let Some(next_gen) = signal.wait_for_change(last_seen_gen) {
				last_seen_gen = next_gen;

				let frame = match latest_frame.lock() {
					Ok(guard) => Arc::clone(&guard),
					Err(_) => break,
				};

				let vp = match viewport_shared.lock() {
					Ok(guard) => *guard,
					Err(_) => break,
				};

				let vw = vp.width.max(160);
				let vh = vp.height.max(120);

				if (vw, vh) != current_size {
					match mochi.recreate_export_target(vw, vh) {
						Ok((handle, allocation_size)) => {
							current_size = (vw, vh);
							let _ = event_tx.send(MochiRenderEvent::ExportedTarget {
								handle,
								allocation_size,
								width: vw,
								height: vh,
							});
						}
						Err(err) => {
							eprintln!("Mochi failed to recreate exportable target ({vw}x{vh}): {err}");
							continue;
						}
					}
				}

				let mut cam = vp.camera;
				if vp.follow_vehicle
					&& let Some(target) = frame.follow_target
				{
					cam.target = target;
				}

				let now = Instant::now();
				let time = (now - start_time).as_secs_f32();
				let dt = (now - last_frame_time).as_secs_f32().clamp(0.001, 0.1);
				last_frame_time = now;

				if let Err(err) = mochi.render_frame(&cam, &frame, vp.opts, vp.is_dark, vw, vh, time, dt) {
					eprintln!("Mochi render_frame error: {err}");
					continue;
				}

				wake_ui();
			}

			drop(mochi);
		})
		.expect("Failed to spawn baryon-observer-mochi thread")
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn render_signal_notifies_and_shuts_down() {
		let signal = RenderSignal::new();
		assert_eq!(signal.wait_for_change(0), Some(1));
		signal.notify();
		assert_eq!(signal.wait_for_change(1), Some(2));
		signal.shutdown();
		assert_eq!(signal.wait_for_change(2), None);
	}
}
