// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::render_worker::RenderSignal;
use crate::renderer::{RenderFrameData, SlicedMeshMap};
use crate::scenes::{KccRig, SceneKind, load_scene_full};
use baryon::math::{Aabb, Plane, Pose, Quat, Vec3};
use baryon::{
	BodyDesc, BodyHandle, BodyType, BuoyancyFluid, CollisionEvent, ExplosionDesc, FieldRegion, ForceFalloff,
	FractureOptions, GravityZoneDesc, PhysicsWorld, RadialForceFieldDesc, RaycastVehicle, Shape, SimulationSettings,
	SliceOptions, VehicleControl, VoronoiPattern, WheelCastMode, WindFieldDesc, WorldSnapshot,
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
	FractureBodies,
	FireBullet,
	SetBulletSpeed(f32),
	SetSimSpeed(f32),
	SetSleeping(bool),
	SetSpeculative(bool),
	SetGyro(bool),
	SetVelIters(usize),
	SetThreads(usize),
	SetVehicleAutopilot(bool),
	SetVehicleThrottle(f32),
	SetVehicleSteer(f32),
	SetVehicleBrake(bool),
	SetVehicleHandbrake(bool),
	SetVehicleCastMode(WheelCastMode),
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

pub(crate) fn apply_scene_pre_step(
	world: &mut PhysicsWorld,
	current_scene: SceneKind,
	step_counter: u64,
	event_log: &mut VecDeque<String>,
) {
	match current_scene {
		SceneKind::BuoyancyPool => {
			let fluid = BuoyancyFluid {
				surface: Plane {
					normal: Vec3::Y,
					distance: 0.0,
				},
				density: 1000.0,
				linear_drag: 2.5,
				angular_drag: 2.0,
				bounds: Some(Aabb::new(Vec3::new(-10.0, -4.0, -10.0), Vec3::new(10.0, 2.0, 10.0))),
				..Default::default()
			};
			let _ = world.apply_buoyancy(&fluid);
		}
		SceneKind::BuoyancyRiverCurrent => {
			let river = BuoyancyFluid {
				surface: Plane {
					normal: Vec3::Y,
					distance: 0.0,
				},
				density: 1000.0,
				flow_velocity: Vec3::new(3.5, 0.0, 0.0),
				linear_drag: 2.2,
				angular_drag: 1.5,
				bounds: Some(Aabb::new(Vec3::new(-14.0, -3.0, -6.0), Vec3::new(14.0, 2.0, 6.0))),
				..Default::default()
			};
			let _ = world.apply_buoyancy(&river);
		}
		SceneKind::ForceFieldsShowcase => {
			let _ = world.apply_gravity_zone(&GravityZoneDesc {
				region: FieldRegion::Box {
					center: Vec3::new(-12.0, 2.5, 0.0),
					half_extents: Vec3::new(2.5, 2.5, 2.5),
					orientation: Quat::IDENTITY,
				},
				acceleration: Vec3::ZERO,
				override_world_gravity: true,
				layer_mask: u32::MAX,
			});
			let _ = world.apply_wind_field(&WindFieldDesc {
				region: FieldRegion::Box {
					center: Vec3::new(0.0, 2.0, 0.0),
					half_extents: Vec3::new(2.5, 2.0, 2.5),
					orientation: Quat::IDENTITY,
				},
				velocity: Vec3::new(0.0, 2.0, 10.0),
				drag_coefficient: 1.6,
				turbulence: 2.0,
				time: (step_counter as f32) * (1.0 / 60.0),
				layer_mask: u32::MAX,
			});
			let _ = world.apply_radial_force_field(&RadialForceFieldDesc {
				center: Vec3::new(12.0, 3.5, 0.0),
				radius: 4.5,
				strength: -22.0,
				falloff: ForceFalloff::Constant,
				acceleration_mode: true,
				layer_mask: u32::MAX,
			});
			if step_counter % 180 == 60
				&& let Ok(affected) = world.apply_explosion(&ExplosionDesc {
					center: Vec3::new(11.8, 0.6, 0.0),
					radius: 4.5,
					impulse: 28.0,
					upwards_lift: 1.2,
					falloff: ForceFalloff::Linear,
					layer_mask: u32::MAX,
					occlusion_mask: u32::MAX,
				}) {
				push_event_log(
					event_log,
					format!("[#{}] EXPLOSION hit {} bodies", step_counter, affected.len()),
				);
			}
		}
		_ => {}
	}
}

pub(crate) fn compute_vehicle_autopilot(
	scene: SceneKind,
	step_counter: u64,
	vehicle: &RaycastVehicle,
) -> VehicleControl {
	let speed = vehicle.forward_speed();
	match scene {
		SceneKind::VehicleTestTrack => {
			// Phase 0: settle briefly; Phase 1: drive straight over speed bumps & ramp;
			// Phase 2: slalom weave; Phase 3: brake & handbrake turn; Phase 4: cruise back.
			let phase = step_counter % 780;
			if phase < 25 {
				VehicleControl::default()
			} else if phase < 230 {
				let throttle = if speed < 18.0 { 0.85 } else { 0.35 };
				VehicleControl {
					throttle,
					steer: 0.0,
					..Default::default()
				}
			} else if phase < 410 {
				let weave = ((phase - 230) as f32 * 0.065).sin() * 0.52;
				VehicleControl {
					throttle: if speed < 15.0 { 0.7 } else { 0.25 },
					steer: weave,
					..Default::default()
				}
			} else if phase < 470 {
				VehicleControl {
					brake: 0.9,
					..Default::default()
				}
			} else if phase < 560 {
				VehicleControl {
					throttle: 0.55,
					steer: 0.85,
					handbrake: if phase < 515 { 0.7 } else { 0.0 },
					..Default::default()
				}
			} else {
				VehicleControl {
					throttle: if speed < 16.0 { 0.75 } else { 0.3 },
					steer: ((phase - 560) as f32 * 0.03).sin() * 0.35,
					..Default::default()
				}
			}
		}
		SceneKind::VehicleTerrainSlope => {
			if step_counter < 20 {
				VehicleControl::default()
			} else {
				let t = (step_counter - 20) as f32 * 0.028;
				let steer = t.sin() * 0.42;
				let throttle = if speed < 14.0 { 0.75 } else { 0.35 };
				VehicleControl {
					throttle,
					steer,
					..Default::default()
				}
			}
		}
		_ => VehicleControl::default(),
	}
}

fn step_kcc_rig(
	world: &mut PhysicsWorld,
	scene: SceneKind,
	rig: &mut KccRig,
	step_counter: u64,
	dt: f32,
	event_log: &mut VecDeque<String>,
) {
	rig.sim_time += dt;
	let standing = Shape::Capsule {
		radius: 0.35,
		height: 1.0,
	};
	let crouched = Shape::Capsule {
		radius: 0.35,
		height: 0.3,
	};

	if let Some(pb) = rig.platform_body {
		let px = (rig.sim_time * 1.1).sin() * 2.8;
		let py = (rig.sim_time * 0.9).sin().mul_add(0.20, 0.42);
		let rot = Quat::from_rotation_y(rig.sim_time * 0.75);
		if let Ok(mut pm) = world.body_mut(pb) {
			let _ = pm.set_pose(Pose::new(Vec3::new(px, py, 0.0), rot));
		}
	}

	let (wish_horiz, jump) = match scene {
		SceneKind::KccStairsAndRamp => {
			let phase = step_counter % 440;
			let vx = if phase < 220 { 4.2 } else { -4.2 };
			(Vec3::new(vx, 0.0, 0.0), false)
		}
		SceneKind::KccMovingPlatform => {
			let jump = step_counter % 240 == 120;
			(Vec3::ZERO, jump)
		}
		SceneKind::KccPushAndCorner => {
			let phase = step_counter % 360;
			let vx = if phase < 240 { 3.8 } else { -2.2 };
			(Vec3::new(vx, 0.0, 0.0), false)
		}
		SceneKind::KccCrouchTunnel => {
			let phase = step_counter % 320;
			let vx = if phase < 160 { 3.6 } else { -3.6 };
			let x = rig.controller.position().x;
			let near_tunnel = x.abs() < 2.6;
			if near_tunnel && !rig.crouched {
				if let Ok(true) = rig.controller.try_set_shape(world, crouched) {
					rig.crouched = true;
					push_event_log(event_log, format!("[#{step_counter}] KCC crouched (tunnel)"));
				}
			} else if rig.crouched {
				if x.abs() < 1.2 && step_counter.is_multiple_of(45) {
					if let Ok(false) = rig.controller.try_set_shape(world, standing) {
						push_event_log(
							event_log,
							format!("[#{step_counter}] KCC uncrouch blocked by 1.25m ceiling"),
						);
					}
				} else if !near_tunnel
					&& let Ok(true) = rig.controller.try_set_shape(world, standing)
				{
					rig.crouched = false;
					push_event_log(event_log, format!("[#{step_counter}] KCC uncrouched (clear)"));
				}
			}
			(Vec3::new(vx, 0.0, 0.0), false)
		}
		_ => (Vec3::ZERO, false),
	};

	if rig.controller.is_grounded() {
		rig.vy = if jump { 5.8 } else { -2.0 };
	} else {
		rig.vy = (-18.0_f32).mul_add(dt, rig.vy).max(-22.0);
	}

	let disp = Vec3::new(wish_horiz.x * dt, rig.vy * dt, wish_horiz.z * dt);
	let res = rig.controller.move_character(world, disp, dt);
	if res.stepped_up && step_counter.is_multiple_of(12) {
		push_event_log(
			event_log,
			format!("[#{step_counter}] KCC step-up (y={:.2}m)", res.pose.position.y),
		);
	}
}

#[allow(clippy::too_many_arguments)]
fn step_physics_world(
	world: &mut PhysicsWorld,
	current_scene: SceneKind,
	active_vehicle: &mut Option<RaycastVehicle>,
	active_kcc: &mut Option<KccRig>,
	vehicle_autopilot: bool,
	manual_control: VehicleControl,
	sliced_meshes: &mut SlicedMeshMap,
	step_counter: &mut u64,
	pre_step_accum: &mut f32,
	event_log: &mut VecDeque<String>,
	dt: f32,
) {
	if matches!(
		current_scene,
		SceneKind::BuoyancyPool
			| SceneKind::BuoyancyRiverCurrent
			| SceneKind::ForceFieldsShowcase
			| SceneKind::VehicleTestTrack
			| SceneKind::VehicleTerrainSlope
			| SceneKind::KccStairsAndRamp
			| SceneKind::KccMovingPlatform
			| SceneKind::KccPushAndCorner
			| SceneKind::KccCrouchTunnel
	) {
		*pre_step_accum += dt;
		let fixed_dt = world.settings().fixed_time_step;
		let mut sub_left = world.settings().max_sub_steps;
		while *pre_step_accum >= fixed_dt && sub_left > 0 {
			sub_left -= 1;
			*pre_step_accum -= fixed_dt;
			apply_scene_pre_step(world, current_scene, *step_counter, event_log);
			if let Some(veh) = active_vehicle.as_mut() {
				let ctrl = if vehicle_autopilot {
					compute_vehicle_autopilot(current_scene, *step_counter, veh)
				} else {
					manual_control
				};
				veh.set_control(ctrl);
				let _ = veh.step(world, fixed_dt);
			}
			if let Some(rig) = active_kcc.as_mut() {
				step_kcc_rig(world, current_scene, rig, *step_counter, fixed_dt, event_log);
			}
			world.step(fixed_dt);
			*step_counter += 1;
		}
		if sub_left == 0 {
			*pre_step_accum = 0.0;
		}
		return;
	}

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

	if matches!(
		current_scene,
		SceneKind::VoronoiFracture | SceneKind::GlassBulletFracture
	) && world.body_count() < 120
	{
		let (impulse_threshold, base_cells, concentration) = if current_scene == SceneKind::GlassBulletFracture {
			(10.0, 12_usize, 4.0)
		} else {
			(55.0, 8_usize, 2.5)
		};
		let mut shatter_targets: Vec<(BodyHandle, Vec3, Vec3, f32)> = Vec::new();
		for ev in world.last_contact_impulse_events() {
			if ev.total_normal_impulse < impulse_threshold {
				continue;
			}
			for h in [ev.body_a, ev.body_b] {
				if let Ok(v) = world.body(h)
					&& v.body_type() == BodyType::Dynamic
					&& !v.collider.is_trigger
					&& matches!(v.collider.shape, Shape::Box { .. })
					&& v.mass_props.mass >= 3.0
					&& !shatter_targets.iter().any(|&(bh, _, _, _)| bh == h)
				{
					let push_dir = if h == ev.body_a { ev.normal } else { -ev.normal };
					shatter_targets.push((h, ev.impact_point, push_dir, ev.total_normal_impulse));
				}
			}
		}
		for (h, impact_point, push_dir, imp) in shatter_targets {
			let excess = (imp - impulse_threshold).max(0.0);
			let cell_count = (base_cells + (excess * 0.35) as usize).clamp(base_cells, 28);
			let pattern = VoronoiPattern::ImpactClustered {
				impact_point,
				cell_count,
				concentration,
				seed: sc,
			};
			let opts = FractureOptions {
				outward_impulse: 0.0,
				..FractureOptions::default()
			};
			if let Ok(Some(res)) = world.fracture_body(h, &pattern, opts) {
				sliced_meshes.remove(&h);
				let count = res.pieces.len();
				for fp in res.pieces {
					if let Ok(mut shard) = world.body_mut(fp.body) {
						let dist = (shard.pose().position - impact_point).length();
						let falloff = 1.0 / (dist * dist).mul_add(4.0, 1.0);
						let _ = shard.apply_linear_impulse(push_dir * (excess * 0.15 * falloff));
					}
					sliced_meshes.insert(fp.body, Arc::new((fp.piece.mesh_vertices, fp.piece.mesh_indices)));
				}
				push_event_log(
					event_log,
					format!("[#{}] IMPACT SHATTER {:?} -> {} shards (imp={:.1})", sc, h, count, imp),
				);
			}
		}
	}
}

fn apply_initial_bullet_speed(world: &mut PhysicsWorld, scene: SceneKind, bullet_speed: f32) {
	if scene != SceneKind::GlassBulletFracture {
		return;
	}
	let bullets: Vec<BodyHandle> = world
		.iter_bodies()
		.filter(|v| v.body_type() == BodyType::Dynamic && matches!(v.collider.shape, Shape::Sphere { .. }))
		.map(|v| v.handle)
		.collect();
	for h in bullets {
		if let Ok(mut b) = world.body_mut(h) {
			let _ = b.set_linear_velocity(Vec3::new(bullet_speed, 0.0, 0.0));
		}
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
			let (mut active_vehicle, mut active_kcc) = load_scene_full(&mut world, current_scene);
			let mut vehicle_autopilot = true;
			let mut manual_vehicle_control = VehicleControl::default();

			let mut paused = false;
			let mut sim_speed = 1.0_f32;
			let mut bullet_speed = 90.0_f32;
			let mut saved_snapshot: Option<WorldSnapshot> = None;
			let mut sliced_meshes = SlicedMeshMap::new();
			let mut slice_counter = 0_u64;
			let mut fracture_counter = 0_u64;
			let mut event_log: VecDeque<String> = VecDeque::with_capacity(32);
			let mut step_counter = 0_u64;
			let mut pre_step_accum = 0.0_f32;
			push_event_log(&mut event_log, format!("Loaded: {}", current_scene.name()));

			let send_notice = |notice: UiNotice| {
				let _ = ui_tx.send(notice);
				wake_ui();
			};

			let publish = |w: &PhysicsWorld,
			               meshes: &SlicedMeshMap,
			               sc: u64,
			               is_paused: bool,
			               log: &VecDeque<String>,
			               veh: Option<&RaycastVehicle>,
			               kcc: Option<&KccRig>,
			               autopilot: bool| {
				let mut frame = RenderFrameData::from_world_with_vehicle(
					w,
					meshes,
					sc,
					is_paused,
					log.iter().cloned().collect(),
					veh,
					autopilot,
				);
				if let Some(rig) = kcc {
					frame.attach_kcc(&rig.controller);
				}
				let snap = Arc::new(frame);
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
			publish(
				&world,
				&sliced_meshes,
				step_counter,
				paused,
				&event_log,
				active_vehicle.as_ref(),
				active_kcc.as_ref(),
				vehicle_autopilot,
			);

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
							step_physics_world(
								&mut world,
								current_scene,
								&mut active_vehicle,
								&mut active_kcc,
								vehicle_autopilot,
								manual_vehicle_control,
								&mut sliced_meshes,
								&mut step_counter,
								&mut pre_step_accum,
								&mut event_log,
								dt,
							);
							state_mutated = true;
						}
						PhysicsCommand::ResetScene => {
							let (v, k) = load_scene_full(&mut world, current_scene);
							active_vehicle = v;
							active_kcc = k;
							apply_initial_bullet_speed(&mut world, current_scene, bullet_speed);
							event_log.clear();
							sliced_meshes.clear();
							slice_counter = 0;
							fracture_counter = 0;
							step_counter = 0;
							pre_step_accum = 0.0;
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
							let (v, k) = load_scene_full(&mut world, current_scene);
							active_vehicle = v;
							active_kcc = k;
							apply_initial_bullet_speed(&mut world, current_scene, bullet_speed);
							event_log.clear();
							sliced_meshes.clear();
							slice_counter = 0;
							fracture_counter = 0;
							step_counter = 0;
							pre_step_accum = 0.0;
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
						PhysicsCommand::FractureBodies => {
							let dynamic_targets: Vec<(BodyHandle, f32)> = world
								.iter_bodies()
								.filter(|v| {
									v.body_type() == BodyType::Dynamic
										&& !v.collider.is_trigger
										&& v.mass_props.mass >= 0.4
								})
								.map(|v| (v.handle, v.mass_props.mass))
								.collect();
							if !dynamic_targets.is_empty() && world.body_count() < 160 {
								fracture_counter += 1;
								let pattern = VoronoiPattern::Uniform {
									cell_count: 8,
									seed: 100 + fracture_counter,
								};
								let mut shattered = 0_usize;
								let mut total_shards = 0_usize;
								for (h, mass) in dynamic_targets {
									let opts = FractureOptions {
										outward_impulse: (mass * 0.6).min(4.0),
										..FractureOptions::default()
									};
									if let Ok(Some(res)) = world.fracture_body(h, &pattern, opts) {
										sliced_meshes.remove(&h);
										total_shards += res.pieces.len();
										for fp in res.pieces {
											sliced_meshes.insert(
												fp.body,
												Arc::new((fp.piece.mesh_vertices, fp.piece.mesh_indices)),
											);
										}
										shattered += 1;
									}
								}
								if shattered > 0 {
									push_event_log(
										&mut event_log,
										format!("Fractured {} bodies -> {} shards", shattered, total_shards),
									);
									send_notice(UiNotice::Toast {
										title: "Fractured!".to_owned(),
										message: format!(
											"Shattered {} bodies into {} Voronoi shards.",
											shattered, total_shards
										),
										kind: ToastKind::Success,
									});
									state_mutated = true;
								}
							}
						}
						PhysicsCommand::FireBullet => {
							let _ = world.create_body(BodyDesc {
								pose: Pose::from_position(Vec3::new(-6.0, 1.35, 0.0)),
								shape: Shape::Sphere { radius: 0.08 },
								mass: 0.5,
								linear_velocity: Vec3::new(bullet_speed, 0.0, 0.0),
								gravity_scale: 0.0,
								use_ccd: true,
								..Default::default()
							});
							push_event_log(&mut event_log, format!("Fired CCD Bullet at {:.0} m/s", bullet_speed));
							state_mutated = true;
						}
						PhysicsCommand::SetBulletSpeed(v) => {
							bullet_speed = v.clamp(5.0, 250.0);
							if current_scene == SceneKind::GlassBulletFracture {
								let bullets: Vec<BodyHandle> = world
									.iter_bodies()
									.filter(|b| {
										b.body_type() == BodyType::Dynamic
											&& matches!(b.collider.shape, Shape::Sphere { .. })
											&& b.pose.position.x < -0.1
									})
									.map(|b| b.handle)
									.collect();
								for h in bullets {
									if let Ok(mut b) = world.body_mut(h) {
										let _ = b.set_linear_velocity(Vec3::new(bullet_speed, 0.0, 0.0));
									}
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
						PhysicsCommand::SetVehicleAutopilot(enabled) => {
							vehicle_autopilot = enabled;
							push_event_log(
								&mut event_log,
								format!("Vehicle mode: {}", if enabled { "Autopilot" } else { "Manual" }),
							);
							state_mutated = true;
						}
						PhysicsCommand::SetVehicleThrottle(v) => {
							manual_vehicle_control.throttle = v.clamp(-1.0, 1.0);
							state_mutated = true;
						}
						PhysicsCommand::SetVehicleSteer(v) => {
							manual_vehicle_control.steer = v.clamp(-1.0, 1.0);
							state_mutated = true;
						}
						PhysicsCommand::SetVehicleBrake(pressed) => {
							manual_vehicle_control.brake = if pressed { 1.0 } else { 0.0 };
							state_mutated = true;
						}
						PhysicsCommand::SetVehicleHandbrake(pressed) => {
							manual_vehicle_control.handbrake = if pressed { 1.0 } else { 0.0 };
							state_mutated = true;
						}
						PhysicsCommand::SetVehicleCastMode(mode) => {
							if let Some(veh) = active_vehicle.as_mut() {
								veh.set_wheel_cast_mode(mode);
								push_event_log(&mut event_log, format!("Wheel cast: {mode:?}"));
								state_mutated = true;
							}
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
							step_physics_world(
								&mut world,
								current_scene,
								&mut active_vehicle,
								&mut active_kcc,
								vehicle_autopilot,
								manual_vehicle_control,
								&mut sliced_meshes,
								&mut step_counter,
								&mut pre_step_accum,
								&mut event_log,
								dt,
							);
							state_mutated = true;
						}
					}
				}

				if state_mutated {
					publish(
						&world,
						&sliced_meshes,
						step_counter,
						paused,
						&event_log,
						active_vehicle.as_ref(),
						active_kcc.as_ref(),
						vehicle_autopilot,
					);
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
