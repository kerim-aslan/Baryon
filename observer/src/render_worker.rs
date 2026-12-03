// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::renderer::{RenderFrameData, SoftFramebuffer, render_frame_to_fb};
use crate::viewport::ViewportShared;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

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

/// Double-buffered pixel exchange slot between the 3D render worker and the Nimbus UI thread.
///
/// The mutex is only ever held for an O(1) `std::mem::swap` of `SoftFramebuffer`, so neither
/// thread blocks the other during rasterization or GPU upload.
pub struct ReadyFramebuffer {
	pub fb: SoftFramebuffer,
	pub generation: u64,
}

impl ReadyFramebuffer {
	#[must_use]
	pub fn new(width: u32, height: u32) -> Self {
		Self {
			fb: SoftFramebuffer::new(width, height),
			generation: 0,
		}
	}
}

/// Spawns the dedicated 3D software rasterization thread (`baryon-observer-render`).
///
/// Keeps CPU 3D rendering completely off the Nimbus UI thread and off the Baryon physics thread.
/// Automatically coalesces intermediate physics/camera updates so the worker always renders the
/// latest state without falling behind in a queue.
pub fn spawn_render_thread(
	signal: Arc<RenderSignal>,
	latest_frame: Arc<Mutex<Arc<RenderFrameData>>>,
	viewport_shared: Arc<Mutex<ViewportShared>>,
	ready_fb: Arc<Mutex<ReadyFramebuffer>>,
	ready_fb_gen: Arc<AtomicU64>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-observer-render".to_owned())
		.spawn(move || {
			let mut back_fb = SoftFramebuffer::new(840, 640);
			let mut last_seen_gen = 0_u64;
			let mut produced_gen = 0_u64;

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
				back_fb.resize(vw, vh);

				let (bg_top, bg_bottom) = if vp.is_dark {
					([17, 21, 30], [26, 31, 43])
				} else {
					([225, 232, 242], [206, 216, 230])
				};

				let mut cam = vp.camera;
				if vp.follow_vehicle
					&& let Some(target) = frame.follow_target
				{
					cam.target = target;
				}
				render_frame_to_fb(&mut back_fb, &cam, &frame, vp.opts, bg_top, bg_bottom);

				produced_gen = produced_gen.wrapping_add(1);
				if let Ok(mut ready) = ready_fb.lock() {
					std::mem::swap(&mut ready.fb, &mut back_fb);
					ready.generation = produced_gen;
					ready_fb_gen.store(produced_gen, Ordering::Release);
				}

				wake_ui();
			}
		})
		.expect("Failed to spawn baryon-observer-render thread")
}

#[cfg(test)]
mod tests {
	use super::*;
	use std::sync::atomic::AtomicUsize;
	use std::time::{Duration, Instant};

	#[test]
	fn render_worker_produces_frame_and_shuts_down() {
		let signal = Arc::new(RenderSignal::new());
		let latest_frame = Arc::new(Mutex::new(Arc::new(RenderFrameData {
			bodies: Vec::new(),
			joints: Vec::new(),
			contacts: Vec::new(),
			vehicle_wheels: Vec::new(),
			vehicle_telemetry: None,
			follow_target: None,
			profile: Default::default(),
			body_count: 0,
			joint_count: 0,
			step_counter: 1,
			paused: false,
			event_lines: Vec::new(),
		})));
		let viewport_shared = Arc::new(Mutex::new(ViewportShared {
			width: 320,
			height: 240,
			..ViewportShared::default()
		}));
		let ready_fb = Arc::new(Mutex::new(ReadyFramebuffer::new(320, 240)));
		let ready_fb_gen = Arc::new(AtomicU64::new(0));
		let wake_count = Arc::new(AtomicUsize::new(0));
		let wake_count_cb = Arc::clone(&wake_count);

		let handle = spawn_render_thread(
			Arc::clone(&signal),
			latest_frame,
			viewport_shared,
			Arc::clone(&ready_fb),
			Arc::clone(&ready_fb_gen),
			Arc::new(move || {
				wake_count_cb.fetch_add(1, Ordering::Relaxed);
			}),
		);

		let deadline = Instant::now() + Duration::from_secs(3);
		while ready_fb_gen.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
			thread::sleep(Duration::from_millis(5));
		}

		assert!(ready_fb_gen.load(Ordering::Acquire) >= 1);
		assert!(wake_count.load(Ordering::Relaxed) >= 1);
		{
			let ready = ready_fb.lock().unwrap();
			assert_eq!(ready.fb.width, 320);
			assert_eq!(ready.fb.height, 240);
			assert_eq!(ready.fb.pixels.len(), 320 * 240 * 4);
		}

		signal.shutdown();
		handle.join().expect("render worker thread should exit cleanly");
	}
}
