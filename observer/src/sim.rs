// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::render_worker::RenderSignal;
use crate::renderer::{RenderFrameData, SlicedMeshMap};
use crate::scenes::{SceneKind, load_scene};
use baryon::math::{Plane, Pose, Vec3};
use baryon::{
	BodyDesc, BodyHandle, BodyType, CollisionEvent, PhysicsWorld, Shape, SimulationSettings, SliceOptions,
	WorldSnapshot,
};
use nimbus::ui::ToastKind;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone)]
pub struct CommandSender {
	tx: Sender<PhysicsCommand>,
}

impl CommandSender {
	#[must_use]
	pub const fn new(tx: Sender<PhysicsCommand>) -> Self {
		Self { tx }
	}

	pub fn send(&self, cmd: PhysicsCommand) {
		let _ = self.tx.send(cmd);
	}
}

pub enum PhysicsCommand {
	TogglePause,
	SingleStep,
	ResetScene,
	SelectScene(SceneKind),
	SaveSnapshot,
	LoadSnapshot,
	DropBox,
	DropSphere,
	SliceBodies,
	SetSimSpeed(f32),
	SetSleeping(bool),
	SetSpeculative(bool),
	SetGyro(bool),
	SetVelIters(usize),
	SetThreads(usize),
	Shutdown,
}

pub enum UiNotice {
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

fn push_event_log(log: &mut VecDeque<String>, msg: String) {
	if log.len() >= 18 {
		log.pop_front();
	}
	log.push_back(msg);
}

fn step_physics_world(world: &mut PhysicsWorld, step_counter: &mut u64, event_log: &mut VecDeque<String>, dt: f32) {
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
		.map(|ev| format!("[#{}] JOINT BROKEN {:?} (imp={:.1})", sc, ev.joint, ev.break_impulse))
		.collect();
	for msg in breaks {
		push_event_log(event_log, msg);
	}
}

pub fn spawn_physics_thread(
	cmd_rx: Receiver<PhysicsCommand>,
	ui_tx: Sender<UiNotice>,
	latest_frame: Arc<Mutex<Arc<RenderFrameData>>>,
	sim_gen: Arc<AtomicU64>,
	render_signal: Arc<RenderSignal>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-observer-sim".to_owned())
		.spawn(move || {
			let mut world = PhysicsWorld::new();
			let mut current_scene = SceneKind::BoxStacking;
			load_scene(&mut world, current_scene);

			let mut paused = false;
			let mut sim_speed = 1.0_f32;
			let mut saved_snapshot: Option<WorldSnapshot> = None;
			let mut sliced_meshes = SlicedMeshMap::new();
			let mut slice_counter = 0_u64;
			let mut event_log: VecDeque<String> = VecDeque::with_capacity(32);
			let mut step_counter = 0_u64;
			push_event_log(&mut event_log, format!("Loaded: {}", current_scene.name()));

			let send_notice = |notice: UiNotice| {
				let _ = ui_tx.send(notice);
				wake_ui();
			};

			let publish =
				|w: &PhysicsWorld, meshes: &SlicedMeshMap, sc: u64, is_paused: bool, log: &VecDeque<String>| {
					let snap = Arc::new(RenderFrameData::from_world(
						w,
						meshes,
						sc,
						is_paused,
						log.iter().cloned().collect(),
					));
					if let Ok(mut guard) = latest_frame.lock() {
						*guard = snap;
					}
					sim_gen.fetch_add(1, Ordering::Release);
					render_signal.notify();
				};

			send_notice(UiNotice::SyncSettings {
				settings: *world.settings(),
				scene: current_scene,
			});
			publish(&world, &sliced_meshes, step_counter, paused, &event_log);

			let mut last_tick = Instant::now();
			let target_frame = Duration::from_micros(16_667);

			loop {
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

				for cmd in pending {
					match cmd {
						PhysicsCommand::TogglePause => {
							paused = !paused;
							last_tick = Instant::now();
							send_notice(UiNotice::PauseChanged(paused));
							state_mutated = true;
						}
						PhysicsCommand::SingleStep => {
							paused = true;
							send_notice(UiNotice::PauseChanged(true));
							let dt = world.settings().fixed_time_step;
							step_physics_world(&mut world, &mut step_counter, &mut event_log, dt);
							state_mutated = true;
						}
						PhysicsCommand::ResetScene => {
							load_scene(&mut world, current_scene);
							event_log.clear();
							sliced_meshes.clear();
							slice_counter = 0;
							step_counter = 0;
							saved_snapshot = None;
							push_event_log(&mut event_log, format!("Reset: {}", current_scene.name()));
							last_tick = Instant::now();
							send_notice(UiNotice::SyncSettings {
								settings: *world.settings(),
								scene: current_scene,
							});
							send_notice(UiNotice::Toast {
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
							sliced_meshes.clear();
							slice_counter = 0;
							step_counter = 0;
							saved_snapshot = None;
							push_event_log(&mut event_log, format!("Loaded: {}", current_scene.name()));
							last_tick = Instant::now();
							send_notice(UiNotice::SyncSettings {
								settings: *world.settings(),
								scene: current_scene,
							});
							send_notice(UiNotice::Toast {
								title: "Scene Loaded".to_owned(),
								message: current_scene.name().to_owned(),
								kind: ToastKind::Info,
							});
							state_mutated = true;
						}
						PhysicsCommand::SaveSnapshot => {
							saved_snapshot = Some(world.save_snapshot());
							push_event_log(&mut event_log, "Snapshot saved.".to_owned());
							send_notice(UiNotice::Toast {
								title: "Snapshot Saved".to_owned(),
								message: "Current physics state captured.".to_owned(),
								kind: ToastKind::Success,
							});
							state_mutated = true;
						}
						PhysicsCommand::LoadSnapshot => {
							if let Some(snap) = saved_snapshot.as_ref() {
								world.load_snapshot(snap);
								sliced_meshes.clear();
								push_event_log(&mut event_log, "Snapshot restored.".to_owned());
								send_notice(UiNotice::Toast {
									title: "Snapshot Restored".to_owned(),
									message: "World state restored from snapshot.".to_owned(),
									kind: ToastKind::Info,
								});
							} else {
								send_notice(UiNotice::Toast {
									title: "No Snapshot".to_owned(),
									message: "Save a snapshot first.".to_owned(),
									kind: ToastKind::Warning,
								});
							}
							state_mutated = true;
						}
						PhysicsCommand::DropBox => {
							let _ = world.create_body(BodyDesc {
								pose: Pose::from_position(Vec3::new(0.0, 8.0, 0.0)),
								shape: Shape::Box {
									half_extents: Vec3::splat(0.45),
								},
								..Default::default()
							});
							push_event_log(&mut event_log, "Dropped Box at (0, 8, 0)".to_owned());
							state_mutated = true;
						}
						PhysicsCommand::DropSphere => {
							let _ = world.create_body(BodyDesc {
								pose: Pose::from_position(Vec3::new(0.2, 8.0, 0.0)),
								shape: Shape::Sphere { radius: 0.45 },
								..Default::default()
							});
							push_event_log(&mut event_log, "Dropped Sphere at (0.2, 8, 0)".to_owned());
							state_mutated = true;
						}
						PhysicsCommand::SliceBodies => {
							let dynamic_targets: Vec<(BodyHandle, Vec3, f32)> = world
								.iter_bodies()
								.filter(|v| v.body_type() == BodyType::Dynamic && !v.collider.is_trigger)
								.map(|v| (v.handle, v.pose.position, v.mass_props.mass))
								.collect();
							if !dynamic_targets.is_empty() {
								let normals = [
									Vec3::new(1.0, 0.55, 0.0),
									Vec3::new(-0.4, 1.0, 0.45),
									Vec3::new(0.0, 0.25, 1.0),
									Vec3::new(0.85, -0.35, 0.4),
									Vec3::X,
								];
								let cut_normal = normals[(slice_counter as usize) % normals.len()];
								slice_counter += 1;
								let mut cut_count = 0_usize;
								for (h, pos, mass) in dynamic_targets {
									let Some(plane) = Plane::try_from_point_normal(pos, cut_normal) else {
										continue;
									};
									let opts = SliceOptions {
										separation_impulse: (mass * 0.35).min(1.6),
										..SliceOptions::default()
									};
									if let Ok(Some(res)) = world.slice_body(h, plane, opts) {
										sliced_meshes.remove(&h);
										if !matches!(res.positive_piece.shape, Shape::Box { .. }) {
											sliced_meshes.insert(
												res.positive_body,
												Arc::new((
													res.positive_piece.mesh_vertices,
													res.positive_piece.mesh_indices,
												)),
											);
										}
										if !matches!(res.negative_piece.shape, Shape::Box { .. }) {
											sliced_meshes.insert(
												res.negative_body,
												Arc::new((
													res.negative_piece.mesh_vertices,
													res.negative_piece.mesh_indices,
												)),
											);
										}
										cut_count += 1;
									}
								}
								if cut_count > 0 {
									push_event_log(
										&mut event_log,
										format!("Sliced {} bodies (+{} pcs)", cut_count, cut_count),
									);
									send_notice(UiNotice::Toast {
										title: "Sliced!".to_owned(),
										message: format!("Split {} bodies into {} pieces.", cut_count, cut_count * 2),
										kind: ToastKind::Success,
									});
									state_mutated = true;
								}
							}
						}
						PhysicsCommand::SetSimSpeed(v) => {
							sim_speed = v.clamp(0.1, 2.0);
						}
						PhysicsCommand::SetSleeping(v) => {
							let mut cfg = *world.settings();
							cfg.set_sleeping(v);
							world.set_settings(cfg);
						}
						PhysicsCommand::SetSpeculative(v) => {
							let mut cfg = *world.settings();
							cfg.set_speculative_contacts(v);
							world.set_settings(cfg);
						}
						PhysicsCommand::SetGyro(v) => {
							let mut cfg = *world.settings();
							cfg.set_gyroscopic_torque(v);
							world.set_settings(cfg);
						}
						PhysicsCommand::SetVelIters(v) => {
							let mut cfg = *world.settings();
							cfg.velocity_iterations = v.clamp(4, 40);
							world.set_settings(cfg);
						}
						PhysicsCommand::SetThreads(v) => {
							let mut cfg = *world.settings();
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
					publish(&world, &sliced_meshes, step_counter, paused, &event_log);
				}

				if !paused {
					let elapsed = last_tick.elapsed();
					if elapsed < target_frame {
						thread::sleep((target_frame - elapsed).min(Duration::from_millis(4)));
					} else {
						// Heavy physics step: yield briefly so Nimbus UI and the 3D render worker never starve.
						thread::sleep(Duration::from_millis(2));
					}
				}
			}
		})
		.expect("Failed to spawn baryon-observer-sim thread")
}
