// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{PhysicsWorld, QueryFilter};
use baryon_collision::Shape;
use baryon_core::{BodyHandle, BodyType, PhysicsError};
use baryon_math::{Pose, Quat, Vec3, try_normalize_vec3};
use std::f32::consts::{PI, TAU};

/// Wheel-to-ground spatial query strategy used by [`RaycastVehicle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WheelCastMode {
	/// Single ray cast downward from the suspension hardpoint (`length = rest_length + radius`).
	#[default]
	Raycast,
	/// Continuous sphere sweep of `radius` downward from the suspension hardpoint (`length = rest_length`).
	SphereSweep,
}

/// Tire grip, cornering stiffness, rolling resistance, and handbrake drift parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TireModel {
	/// Peak tire-to-ground friction multiplier (combined with ground `Material::friction`).
	pub peak_friction: f32,
	/// Cornering stiffness multiplier converting slip angle (rad) into lateral force curve response.
	pub lateral_stiffness: f32,
	/// Asymptotic sliding friction ratio relative to peak grip (`(0.2, 1.0]`).
	pub sliding_friction_ratio: f32,
	/// Rolling resistance coefficient proportional to normal suspension load (`>= 0`).
	pub rolling_resistance: f32,
	/// Lateral grip multiplier applied to handbrake-equipped wheels when handbrake is engaged (`[0, 1]`).
	pub handbrake_lateral_grip_scale: f32,
}

impl Default for TireModel {
	#[inline]
	fn default() -> Self {
		Self {
			peak_friction: 1.4,
			lateral_stiffness: 8.0,
			sliding_friction_ratio: 0.75,
			rolling_resistance: 0.015,
			handbrake_lateral_grip_scale: 0.35,
		}
	}
}

/// Configuration for a single wheel and its spring-damper suspension strut.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WheelDesc {
	/// Suspension attachment hardpoint in the chassis body's local frame (m).
	pub local_attachment: Vec3,
	/// Wheel outer radius (m, `> 0`).
	pub radius: f32,
	/// Visual/debug tire width (m, `> 0`).
	pub width: f32,
	/// Unloaded free length of the suspension strut from hardpoint to wheel center (m, `> 0`).
	pub suspension_rest_length: f32,
	/// Minimum compressed strut length before hitting the progressive bump stop (m, `>= 0`).
	pub suspension_min_length: f32,
	/// Hooke spring stiffness (N/m, `> 0`).
	pub suspension_stiffness: f32,
	/// Damper coefficient during suspension compression (`v_susp < 0`, N·s/m, `>= 0`).
	pub compression_damping: f32,
	/// Damper coefficient during suspension rebound (`v_susp >= 0`, N·s/m, `>= 0`).
	pub rebound_damping: f32,
	/// Maximum normal force clamped per wheel (N, `>= 0`).
	pub max_suspension_force: f32,
	/// Roll moment arm blend in `[0, 1]` (`0` = CoM height, `1` = ground contact patch).
	pub roll_influence: f32,
	/// Tire traction and slip parameters.
	pub tire: TireModel,
	/// Ground-detection cast mode (`Raycast` or `SphereSweep`).
	pub cast_mode: WheelCastMode,
	/// Whether steering input rotates this wheel around `local_up`.
	pub is_steerable: bool,
	/// Multiplier applied to `steer * max_steer_angle` (use negative values for rear-wheel steering).
	pub steer_multiplier: f32,
	/// Maximum steering lock angle in radians (`>= 0`).
	pub max_steer_angle: f32,
	/// Share of total engine drive force routed to this wheel (`>= 0`).
	pub drive_torque_fraction: f32,
	/// Share of total service brake force routed to this wheel (`>= 0`).
	pub brake_torque_fraction: f32,
	/// Share of total handbrake force routed to this wheel (`>= 0`).
	pub handbrake_fraction: f32,
}

impl Default for WheelDesc {
	#[inline]
	fn default() -> Self {
		Self {
			local_attachment: Vec3::ZERO,
			radius: 0.38,
			width: 0.24,
			suspension_rest_length: 0.55,
			suspension_min_length: 0.12,
			suspension_stiffness: 32_000.0,
			compression_damping: 3_200.0,
			rebound_damping: 4_400.0,
			max_suspension_force: 65_000.0,
			roll_influence: 0.6,
			tire: TireModel::default(),
			cast_mode: WheelCastMode::Raycast,
			is_steerable: false,
			steer_multiplier: 1.0,
			max_steer_angle: 0.55,
			drive_torque_fraction: 0.0,
			brake_torque_fraction: 0.25,
			handbrake_fraction: 0.0,
		}
	}
}

/// Sway / anti-roll bar coupling compression between two wheels on an axle.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AntiRollBarDesc {
	/// Index of the left wheel in [`RaycastVehicleDesc::wheels`].
	pub left_wheel: usize,
	/// Index of the right wheel in [`RaycastVehicleDesc::wheels`].
	pub right_wheel: usize,
	/// Differential roll stiffness (N/m of compression difference).
	pub stiffness: f32,
}

/// Driver control inputs applied each simulation step.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VehicleControl {
	/// Accelerator / reverse throttle in `[-1.0, 1.0]`.
	pub throttle: f32,
	/// Service brake pedal in `[0.0, 1.0]`.
	pub brake: f32,
	/// Handbrake / drift lever in `[0.0, 1.0]`.
	pub handbrake: f32,
	/// Steering input in `[-1.0, 1.0]` (`+1.0` steers left around `+local_up`, `-1.0` right).
	pub steer: f32,
}

/// Top-level descriptor used to construct a [`RaycastVehicle`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RaycastVehicleDesc {
	/// Dynamic rigid body acting as the vehicle chassis (automatically excluded from wheel queries).
	pub chassis: BodyHandle,
	/// Forward direction in chassis local space (default `+X`).
	pub local_forward: Vec3,
	/// Upward direction in chassis local space (default `+Y`).
	pub local_up: Vec3,
	/// Peak forward drive force summed across unit `drive_torque_fraction` (N, `>= 0`).
	pub max_engine_force: f32,
	/// Peak reverse drive force summed across unit `drive_torque_fraction` (N, `>= 0`).
	pub max_reverse_force: f32,
	/// Peak service brake force summed across unit `brake_torque_fraction` (N, `>= 0`).
	pub max_brake_force: f32,
	/// Peak handbrake force summed across unit `handbrake_fraction` (N, `>= 0`).
	pub max_handbrake_force: f32,
	/// Forward top-speed governor (m/s, `>= 0`; `f32::INFINITY` disables).
	pub max_speed: f32,
	/// Quadratic aerodynamic drag coefficient (N·s^2/m^2, `>= 0`).
	pub aero_drag: f32,
	/// Quadratic aerodynamic downforce coefficient along `-up` (N·s^2/m^2, `>= 0`).
	pub aero_downforce: f32,
	/// Spatial query filter for wheel rays/sweeps (chassis is always excluded automatically).
	pub query_filter: QueryFilter,
	/// Wheel and suspension definitions.
	pub wheels: Vec<WheelDesc>,
	/// Optional anti-roll bars linking pairs of wheels.
	pub anti_roll_bars: Vec<AntiRollBarDesc>,
}

impl RaycastVehicleDesc {
	/// Builds a balanced 4-wheel all-wheel-drive car preset suitable for a ~1300 kg chassis
	/// with half-extents around `(2.0, 0.35, 0.9)`.
	///
	/// Wheel indices: `0 = FL`, `1 = FR`, `2 = RL`, `3 = RR`.
	#[must_use]
	pub fn four_wheel_car(chassis: BodyHandle) -> Self {
		let front_left = WheelDesc {
			local_attachment: Vec3::new(1.35, -0.15, -0.88),
			is_steerable: true,
			max_steer_angle: 0.55,
			drive_torque_fraction: 0.25,
			brake_torque_fraction: 0.3,
			handbrake_fraction: 0.0,
			..WheelDesc::default()
		};
		let front_right = WheelDesc {
			local_attachment: Vec3::new(1.35, -0.15, 0.88),
			is_steerable: true,
			max_steer_angle: 0.55,
			drive_torque_fraction: 0.25,
			brake_torque_fraction: 0.3,
			handbrake_fraction: 0.0,
			..WheelDesc::default()
		};
		let rear_left = WheelDesc {
			local_attachment: Vec3::new(-1.35, -0.15, -0.88),
			is_steerable: false,
			drive_torque_fraction: 0.25,
			brake_torque_fraction: 0.2,
			handbrake_fraction: 0.5,
			..WheelDesc::default()
		};
		let rear_right = WheelDesc {
			local_attachment: Vec3::new(-1.35, -0.15, 0.88),
			is_steerable: false,
			drive_torque_fraction: 0.25,
			brake_torque_fraction: 0.2,
			handbrake_fraction: 0.5,
			..WheelDesc::default()
		};

		Self {
			chassis,
			local_forward: Vec3::X,
			local_up: Vec3::Y,
			max_engine_force: 10_000.0,
			max_reverse_force: 5_500.0,
			max_brake_force: 14_000.0,
			max_handbrake_force: 10_000.0,
			max_speed: 42.0,
			aero_drag: 0.35,
			aero_downforce: 0.25,
			query_filter: QueryFilter::solid_only(),
			wheels: vec![front_left, front_right, rear_left, rear_right],
			anti_roll_bars: vec![
				AntiRollBarDesc {
					left_wheel: 0,
					right_wheel: 1,
					stiffness: 8_000.0,
				},
				AntiRollBarDesc {
					left_wheel: 2,
					right_wheel: 3,
					stiffness: 6_500.0,
				},
			],
		}
	}
}

/// Per-wheel runtime telemetry and visual transform produced by [`RaycastVehicle::step`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WheelState {
	/// `true` if the wheel cast struck a valid ground surface this step.
	pub is_grounded: bool,
	/// Handle of the ground body beneath this wheel, if grounded.
	pub ground_body: Option<BodyHandle>,
	/// World-space suspension hardpoint position.
	pub hardpoint_world: Vec3,
	/// World-space wheel center position.
	pub wheel_center_world: Vec3,
	/// World-space tire-ground contact patch position.
	pub contact_point: Vec3,
	/// World-space unit ground surface normal at `contact_point`.
	pub contact_normal: Vec3,
	/// World-space wheel forward direction projected onto the ground plane.
	pub wheel_forward_world: Vec3,
	/// World-space wheel right direction projected onto the ground plane.
	pub wheel_right_world: Vec3,
	/// World-space pose of the visual wheel mesh (including steering and spin).
	pub wheel_pose: Pose,
	/// Current strut length from hardpoint to wheel center (m).
	pub suspension_length: f32,
	/// Current spring compression `rest_length - suspension_length` (m).
	pub compression: f32,
	/// Normalized compression in `[0, 1]` relative to available travel.
	pub compression_ratio: f32,
	/// Suspension extension velocity (`< 0` compressing, `> 0` rebounding, m/s).
	pub suspension_velocity: f32,
	/// Final normal suspension force applied along `contact_normal` (N).
	pub suspension_force: f32,
	/// Applied longitudinal tire force along `wheel_forward_world` (N).
	pub longitudinal_force: f32,
	/// Applied lateral tire force along `wheel_right_world` (N).
	pub lateral_force: f32,
	/// Current steering angle around `local_up` (rad).
	pub steer_angle: f32,
	/// Accumulated wheel spin angle around `local_right` (rad, `[0, 2*PI)`).
	pub spin_angle: f32,
	/// Visual wheel spin rate around axle (rad/s).
	pub angular_velocity: f32,
	/// Longitudinal contact-patch velocity relative to ground (m/s).
	pub forward_speed: f32,
	/// Lateral contact-patch velocity relative to ground (m/s).
	pub lateral_speed: f32,
	/// Tire slip angle in radians.
	pub slip_angle: f32,
	/// Normalized combined horizontal force ratio in `[0, 1]` (`1.0` = sliding at friction circle limit).
	pub skid_intensity: f32,
}

/// Raycast / sphere-sweep vehicle controller driving suspension, anti-roll bars, and tire friction
/// directly on a dynamic [`PhysicsWorld`] chassis body.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RaycastVehicle {
	desc: RaycastVehicleDesc,
	local_forward: Vec3,
	local_up: Vec3,
	local_right: Vec3,
	control: VehicleControl,
	wheel_states: Vec<WheelState>,
	forward_speed: f32,
}

fn validate_wheel_desc(wheel: &WheelDesc) -> Result<(), PhysicsError> {
	if !wheel.local_attachment.is_finite()
		|| !wheel.radius.is_finite()
		|| wheel.radius <= 0.0
		|| !wheel.width.is_finite()
		|| wheel.width <= 0.0
		|| !wheel.suspension_rest_length.is_finite()
		|| wheel.suspension_rest_length <= 0.0
		|| !wheel.suspension_min_length.is_finite()
		|| wheel.suspension_min_length < 0.0
		|| wheel.suspension_min_length >= wheel.suspension_rest_length
		|| !wheel.suspension_stiffness.is_finite()
		|| wheel.suspension_stiffness <= 0.0
		|| !wheel.compression_damping.is_finite()
		|| wheel.compression_damping < 0.0
		|| !wheel.rebound_damping.is_finite()
		|| wheel.rebound_damping < 0.0
		|| !wheel.max_suspension_force.is_finite()
		|| wheel.max_suspension_force < 0.0
		|| !wheel.roll_influence.is_finite()
		|| !(0.0..=1.0).contains(&wheel.roll_influence)
		|| !wheel.steer_multiplier.is_finite()
		|| !wheel.max_steer_angle.is_finite()
		|| wheel.max_steer_angle < 0.0
		|| !wheel.drive_torque_fraction.is_finite()
		|| wheel.drive_torque_fraction < 0.0
		|| !wheel.brake_torque_fraction.is_finite()
		|| wheel.brake_torque_fraction < 0.0
		|| !wheel.handbrake_fraction.is_finite()
		|| wheel.handbrake_fraction < 0.0
	{
		return Err(PhysicsError::InvalidValue("invalid wheel descriptor"));
	}

	let t = &wheel.tire;
	if !t.peak_friction.is_finite()
		|| t.peak_friction < 0.0
		|| !t.lateral_stiffness.is_finite()
		|| t.lateral_stiffness < 0.0
		|| !t.sliding_friction_ratio.is_finite()
		|| !(0.0..=1.0).contains(&t.sliding_friction_ratio)
		|| !t.rolling_resistance.is_finite()
		|| t.rolling_resistance < 0.0
		|| !t.handbrake_lateral_grip_scale.is_finite()
		|| !(0.0..=1.0).contains(&t.handbrake_lateral_grip_scale)
	{
		return Err(PhysicsError::InvalidValue("invalid tire model parameters"));
	}

	Ok(())
}

fn validate_and_basis(desc: &RaycastVehicleDesc) -> Result<(Vec3, Vec3, Vec3), PhysicsError> {
	let Some(up) = try_normalize_vec3(desc.local_up) else {
		return Err(PhysicsError::InvalidValue("degenerate vehicle local_up"));
	};
	let Some(fwd_raw) = try_normalize_vec3(desc.local_forward) else {
		return Err(PhysicsError::InvalidValue("degenerate vehicle local_forward"));
	};
	let Some(right) = try_normalize_vec3(fwd_raw.cross(up)) else {
		return Err(PhysicsError::InvalidValue(
			"vehicle local_forward and local_up are parallel",
		));
	};
	let forward = up.cross(right).normalize();

	if !desc.max_engine_force.is_finite()
		|| desc.max_engine_force < 0.0
		|| !desc.max_reverse_force.is_finite()
		|| desc.max_reverse_force < 0.0
		|| !desc.max_brake_force.is_finite()
		|| desc.max_brake_force < 0.0
		|| !desc.max_handbrake_force.is_finite()
		|| desc.max_handbrake_force < 0.0
		|| desc.max_speed.is_nan()
		|| desc.max_speed < 0.0
		|| !desc.aero_drag.is_finite()
		|| desc.aero_drag < 0.0
		|| !desc.aero_downforce.is_finite()
		|| desc.aero_downforce < 0.0
	{
		return Err(PhysicsError::InvalidValue("invalid vehicle force or aero parameters"));
	}

	if desc.wheels.is_empty() {
		return Err(PhysicsError::InvalidValue("vehicle must have at least one wheel"));
	}
	for w in &desc.wheels {
		validate_wheel_desc(w)?;
	}
	for bar in &desc.anti_roll_bars {
		if bar.left_wheel >= desc.wheels.len()
			|| bar.right_wheel >= desc.wheels.len()
			|| bar.left_wheel == bar.right_wheel
			|| !bar.stiffness.is_finite()
			|| bar.stiffness < 0.0
		{
			return Err(PhysicsError::InvalidValue("invalid anti-roll bar descriptor"));
		}
	}

	Ok((forward, up, right))
}

#[derive(Clone, Copy)]
struct WheelSample {
	is_grounded: bool,
	ground_body: Option<BodyHandle>,
	hardpoint_world: Vec3,
	contact_point: Vec3,
	contact_normal: Vec3,
	suspension_length: f32,
	compression: f32,
	compression_ratio: f32,
	suspension_velocity: f32,
	suspension_force: f32,
	v_rel: Vec3,
}

impl RaycastVehicle {
	/// Constructs a new [`RaycastVehicle`] after validating geometry, suspension, tire, and anti-roll parameters.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if basis vectors are degenerate/parallel, `wheels` is empty,
	/// any numeric parameter is out of range/non-finite, or an anti-roll bar references invalid wheel indices.
	pub fn new(desc: RaycastVehicleDesc) -> Result<Self, PhysicsError> {
		let (local_forward, local_up, local_right) = validate_and_basis(&desc)?;
		let wheel_states = desc
			.wheels
			.iter()
			.map(|w| WheelState {
				suspension_length: w.suspension_rest_length,
				wheel_forward_world: local_forward,
				wheel_right_world: local_right,
				..WheelState::default()
			})
			.collect();
		Ok(Self {
			desc,
			local_forward,
			local_up,
			local_right,
			control: VehicleControl::default(),
			wheel_states,
			forward_speed: 0.0,
		})
	}

	/// Returns the chassis [`BodyHandle`].
	#[inline]
	#[must_use]
	pub const fn chassis(&self) -> BodyHandle {
		self.desc.chassis
	}

	/// Borrows the vehicle descriptor.
	#[inline]
	#[must_use]
	pub const fn desc(&self) -> &RaycastVehicleDesc {
		&self.desc
	}

	/// Returns the current sanitized driver control state.
	#[inline]
	#[must_use]
	pub const fn control(&self) -> VehicleControl {
		self.control
	}

	/// Updates driver controls (`throttle`, `brake`, `handbrake`, `steer`), clamping and sanitizing inputs.
	pub fn set_control(&mut self, control: VehicleControl) {
		self.control = VehicleControl {
			throttle: if control.throttle.is_finite() {
				control.throttle.clamp(-1.0, 1.0)
			} else {
				0.0
			},
			brake: if control.brake.is_finite() {
				control.brake.clamp(0.0, 1.0)
			} else {
				0.0
			},
			handbrake: if control.handbrake.is_finite() {
				control.handbrake.clamp(0.0, 1.0)
			} else {
				0.0
			},
			steer: if control.steer.is_finite() {
				control.steer.clamp(-1.0, 1.0)
			} else {
				0.0
			},
		};
	}

	/// Switches [`WheelCastMode`] for every wheel on this vehicle.
	pub fn set_wheel_cast_mode(&mut self, mode: WheelCastMode) {
		for wheel in &mut self.desc.wheels {
			wheel.cast_mode = mode;
		}
	}

	/// Borrows the wheel descriptors.
	#[inline]
	#[must_use]
	pub fn wheels(&self) -> &[WheelDesc] {
		&self.desc.wheels
	}

	/// Returns a mutable reference to the wheel descriptor at `index`, if present.
	#[inline]
	pub fn wheel_mut(&mut self, index: usize) -> Option<&mut WheelDesc> {
		self.desc.wheels.get_mut(index)
	}

	/// Borrows the anti-roll bar descriptors.
	#[inline]
	#[must_use]
	pub fn anti_roll_bars(&self) -> &[AntiRollBarDesc] {
		&self.desc.anti_roll_bars
	}

	/// Returns a mutable slice of the anti-roll bar descriptors.
	#[inline]
	pub fn anti_roll_bars_mut(&mut self) -> &mut [AntiRollBarDesc] {
		&mut self.desc.anti_roll_bars
	}

	/// Borrows the latest per-wheel telemetry and poses.
	#[inline]
	#[must_use]
	pub fn wheel_states(&self) -> &[WheelState] {
		&self.wheel_states
	}

	/// Returns the chassis longitudinal speed along `local_forward` (m/s).
	#[inline]
	#[must_use]
	pub const fn forward_speed(&self) -> f32 {
		self.forward_speed
	}

	/// Returns the chassis longitudinal speed in km/h.
	#[inline]
	#[must_use]
	pub fn speed_kmh(&self) -> f32 {
		self.forward_speed * 3.6
	}

	/// Returns the number of wheels currently in contact with ground.
	#[inline]
	#[must_use]
	pub fn grounded_wheels(&self) -> usize {
		self.wheel_states.iter().filter(|w| w.is_grounded).count()
	}

	/// Returns the orthonormalized chassis local forward direction.
	#[inline]
	#[must_use]
	pub const fn local_forward(&self) -> Vec3 {
		self.local_forward
	}

	/// Returns the orthonormalized chassis local up direction.
	#[inline]
	#[must_use]
	pub const fn local_up(&self) -> Vec3 {
		self.local_up
	}

	/// Returns the orthonormalized chassis local right direction (`forward × up`).
	#[inline]
	#[must_use]
	pub const fn local_right(&self) -> Vec3 {
		self.local_right
	}

	/// Evaluates suspension casts, anti-roll bars, tire friction forces, and aerodynamic drag,
	/// accumulating forces onto the chassis and any dynamic ground bodies.
	///
	/// Call this right before [`PhysicsWorld::step`] for each fixed simulation step `dt`.
	///
	/// # Errors
	///
	/// Returns [`PhysicsError::InvalidValue`] if `dt` is non-finite or `<= 0`, or if the chassis
	/// is not [`BodyType::Dynamic`]; returns [`PhysicsError::BodyNotFound`] if the chassis handle
	/// is no longer alive.
	pub fn step(&mut self, world: &mut PhysicsWorld, dt: f32) -> Result<(), PhysicsError> {
		if !dt.is_finite() || dt <= 0.0 {
			return Err(PhysicsError::InvalidValue(
				"vehicle step dt must be positive and finite",
			));
		}

		let (pose, v_c, w_c, mass_props) = {
			let chassis_view = world.body(self.desc.chassis)?;
			if chassis_view.body_type() != BodyType::Dynamic {
				return Err(PhysicsError::InvalidValue("vehicle chassis must be Dynamic"));
			}
			(
				*chassis_view.pose,
				chassis_view.motion.linear_velocity,
				chassis_view.motion.angular_velocity,
				*chassis_view.mass_props,
			)
		};

		let up_w = pose.transform_vector(self.local_up);
		let fwd_w = pose.transform_vector(self.local_forward);
		let right_w = pose.transform_vector(self.local_right);
		let down_w = -up_w;
		self.forward_speed = v_c.dot(fwd_w);

		let filter = self.desc.query_filter.with_exclude_body(self.desc.chassis);
		let world_gravity = world.acceleration_field();
		let mut samples: Vec<WheelSample> = Vec::with_capacity(self.desc.wheels.len());

		// Pass 1: Wheel ground casts and vertical spring-damper forces.
		for (i, wheel) in self.desc.wheels.iter().enumerate() {
			let hp = pose.transform_point(wheel.local_attachment);
			let prev = self.wheel_states[i];

			let cast_hit: Option<(f32, Vec3, Vec3, Option<BodyHandle>)> = match wheel.cast_mode {
				WheelCastMode::Raycast => {
					let ray_len = wheel.suspension_rest_length + wheel.radius;
					world
						.raycast_filtered(hp, down_w, ray_len, filter)
						.map(|hit| (hit.distance - wheel.radius, hit.position, hit.normal, hit.body))
				}
				WheelCastMode::SphereSweep => {
					let sphere = Shape::Sphere { radius: wheel.radius };
					world
						.sweep_shape_filtered(
							&sphere,
							&Pose::from_position(hp),
							down_w,
							wheel.suspension_rest_length,
							filter,
						)
						.map(|hit| {
							let cp = if hit.distance > 1e-4 {
								hit.point
							} else {
								hp + down_w * wheel.radius
							};
							(hit.distance, cp, hit.normal, hit.body)
						})
				}
			};

			let valid_hit = cast_hit.filter(|&(_, _, normal, _)| normal.dot(up_w) > 0.1);
			if let Some((raw_len, contact_point, contact_normal, ground_body)) = valid_hit {
				let susp_len = raw_len.clamp(wheel.suspension_min_length, wheel.suspension_rest_length);
				let compression = (wheel.suspension_rest_length - susp_len).max(0.0);
				let travel = (wheel.suspension_rest_length - wheel.suspension_min_length).max(1e-4);
				let compression_ratio = (compression / travel).clamp(0.0, 1.0);

				let bump_pen = if raw_len < wheel.suspension_min_length {
					(wheel.suspension_min_length - raw_len).min(wheel.radius)
				} else {
					0.0
				};
				let f_bump = 4.0 * wheel.suspension_stiffness * bump_pen;

				let r_contact = contact_point - pose.position;
				let v_chassis_pt = v_c + w_c.cross(r_contact);
				let v_ground_pt = ground_body.and_then(|gb| world.body(gb).ok()).map_or(Vec3::ZERO, |gv| {
					let r_g = contact_point - gv.pose.position;
					gv.motion.linear_velocity + gv.motion.angular_velocity.cross(r_g)
				});
				let v_rel = v_chassis_pt - v_ground_pt;

				let v_susp = if prev.is_grounded {
					(susp_len - prev.suspension_length) / dt
				} else {
					v_rel.dot(up_w)
				};

				let rn = r_contact.cross(up_w);
				let k_n = mass_props.inverse_mass + rn.dot(mass_props.inverse_inertia_tensor * rn);
				let m_eff_n = if k_n > 1e-8 { k_n.recip() } else { 0.0 };

				let raw_c = if v_susp < 0.0 {
					wheel.compression_damping
				} else {
					wheel.rebound_damping
				};
				let c_eff = raw_c.min(0.9 * m_eff_n / dt);
				let f_susp = (wheel.suspension_stiffness * compression + f_bump - c_eff * v_susp)
					.clamp(0.0, wheel.max_suspension_force);

				samples.push(WheelSample {
					is_grounded: true,
					ground_body,
					hardpoint_world: hp,
					contact_point,
					contact_normal,
					suspension_length: susp_len,
					compression,
					compression_ratio,
					suspension_velocity: v_susp,
					suspension_force: f_susp,
					v_rel,
				});
			} else {
				samples.push(WheelSample {
					is_grounded: false,
					ground_body: None,
					hardpoint_world: hp,
					contact_point: hp + down_w * (wheel.suspension_rest_length + wheel.radius),
					contact_normal: up_w,
					suspension_length: wheel.suspension_rest_length,
					compression: 0.0,
					compression_ratio: 0.0,
					suspension_velocity: 0.0,
					suspension_force: 0.0,
					v_rel: Vec3::ZERO,
				});
			}
		}

		// Pass 2: Anti-roll bars redistribute suspension load between paired wheels.
		let mut arb_delta = vec![0.0_f32; self.desc.wheels.len()];
		for bar in &self.desc.anti_roll_bars {
			let l = bar.left_wheel;
			let r = bar.right_wheel;
			let comp_l = if samples[l].is_grounded {
				samples[l].compression
			} else {
				0.0
			};
			let comp_r = if samples[r].is_grounded {
				samples[r].compression
			} else {
				0.0
			};
			let arb = (comp_r - comp_l) * bar.stiffness;
			if samples[r].is_grounded {
				arb_delta[r] += arb;
			}
			if samples[l].is_grounded {
				arb_delta[l] -= arb;
			}
		}
		for (i, sample) in samples.iter_mut().enumerate() {
			if sample.is_grounded {
				sample.suspension_force =
					(sample.suspension_force + arb_delta[i]).clamp(0.0, self.desc.wheels[i].max_suspension_force);
			}
		}

		// Pass 3: Tire longitudinal/lateral forces, Kamm friction circle, and force accumulation.
		let grounded_count = samples.iter().filter(|s| s.is_grounded).count();
		let n_g = (grounded_count as f32).max(1.0);

		let mut total_chassis_force = Vec3::ZERO;
		let mut total_chassis_torque = Vec3::ZERO;
		let mut ground_reactions: Vec<(BodyHandle, Vec3, Vec3)> = Vec::new();

		for (i, wheel) in self.desc.wheels.iter().enumerate() {
			let sample = samples[i];
			let prev = self.wheel_states[i];

			let steer = if wheel.is_steerable {
				self.control.steer * wheel.max_steer_angle * wheel.steer_multiplier
			} else {
				0.0
			};
			let steer_rot = Quat::from_axis_angle(up_w, steer);
			let wf_raw = steer_rot * fwd_w;
			let wr_raw = steer_rot * right_w;

			let (wheel_fwd, wheel_right, f_long, f_lat, v_long, v_lat, slip_angle, skid_intensity, ang_vel) =
				if sample.is_grounded {
					let n = sample.contact_normal;
					let wheel_fwd = try_normalize_vec3(wf_raw - n * wf_raw.dot(n)).unwrap_or(wf_raw);
					let wheel_right = try_normalize_vec3(wheel_fwd.cross(n)).unwrap_or(wr_raw);

					let v_long = sample.v_rel.dot(wheel_fwd);
					let v_lat = sample.v_rel.dot(wheel_right);

					let com_to_c = sample.contact_point - pose.position;
					let p_app = sample.contact_point - up_w * (up_w.dot(com_to_c) * (1.0 - wheel.roll_influence));
					let r_app = p_app - pose.position;

					let r_long = r_app.cross(wheel_fwd);
					let k_long = mass_props.inverse_mass + r_long.dot(mass_props.inverse_inertia_tensor * r_long);
					let m_share_long = if k_long > 1e-8 { k_long.recip() / n_g } else { 0.0 };

					let r_lat = r_app.cross(wheel_right);
					let k_lat = mass_props.inverse_mass + r_lat.dot(mass_props.inverse_inertia_tensor * r_lat);
					let m_share_lat = if k_lat > 1e-8 { k_lat.recip() / n_g } else { 0.0 };

					let mu_surface = sample
						.ground_body
						.and_then(|gb| world.body(gb).ok())
						.map_or(0.6, |gv| gv.material.friction);
					let f_normal = sample.suspension_force;
					let f_max = (f_normal * wheel.tire.peak_friction * mu_surface).max(0.0);

					// Longitudinal drive + braking + rolling resistance
					let f_drive = if self.control.throttle > 0.0 {
						let speed_factor = if self.desc.max_speed.is_finite() && self.desc.max_speed > 0.0 {
							(1.0 - (v_long / self.desc.max_speed).clamp(0.0, 1.0)).max(0.0)
						} else {
							1.0
						};
						self.control.throttle * self.desc.max_engine_force * wheel.drive_torque_fraction * speed_factor
					} else if self.control.throttle < 0.0 {
						let rev_max = self.desc.max_speed * 0.45;
						let speed_factor = if rev_max.is_finite() && rev_max > 0.0 {
							(1.0 - (-v_long / rev_max).clamp(0.0, 1.0)).max(0.0)
						} else {
							1.0
						};
						self.control.throttle * self.desc.max_reverse_force * wheel.drive_torque_fraction * speed_factor
					} else {
						0.0
					};

					let brake_cap = self.control.brake * self.desc.max_brake_force * wheel.brake_torque_fraction
						+ self.control.handbrake * self.desc.max_handbrake_force * wheel.handbrake_fraction;
					let resist_cap = brake_cap + wheel.tire.rolling_resistance * f_normal;
					let f_stop_long = -v_long * m_share_long / dt;
					let f_hill = if brake_cap > 0.0 && self.control.throttle.abs() < 1e-3 && v_long.abs() < 0.3 {
						-world_gravity.dot(wheel_fwd) * (mass_props.mass / n_g)
					} else {
						0.0
					};
					let f_resist = (f_stop_long + f_hill).clamp(-resist_cap, resist_cap);
					let mut f_long = if brake_cap > 0.0 && self.control.throttle.abs() < 1e-3 {
						f_resist
					} else {
						f_drive + f_resist
					};

					// Lateral cornering force (Pacejka-like shape with sliding asymptote)
					let v_ref = v_long.abs().max(1.5);
					let slip_angle = (-v_lat).atan2(v_ref);
					let sr = wheel.tire.sliding_friction_ratio.clamp(0.2, 1.0);
					let shape_c = (2.0 / PI) * (PI - sr.asin());
					let hb_scale = if wheel.handbrake_fraction > 0.0 {
						1.0 - (1.0 - wheel.tire.handbrake_lateral_grip_scale) * self.control.handbrake
					} else {
						1.0
					};
					let f_lat_raw =
						(f_max * hb_scale) * (shape_c * (wheel.tire.lateral_stiffness * slip_angle).atan()).sin();

					let f_lat_slope = if v_lat.abs() < 0.3 {
						-world_gravity.dot(wheel_right) * (mass_props.mass / n_g)
					} else {
						0.0
					};
					let f_lat_stop = -v_lat * m_share_lat / dt + f_lat_slope;
					let mut f_lat = f_lat_raw.clamp(f_lat_stop.min(0.0), f_lat_stop.max(0.0));

					// Kamm's friction circle
					let f_horiz_sq = f_long * f_long + f_lat * f_lat;
					let skid_intensity = if f_max > 1e-6 {
						let f_horiz = f_horiz_sq.sqrt();
						if f_horiz > f_max {
							let scale = f_max / f_horiz;
							f_long *= scale;
							f_lat *= scale;
							1.0
						} else {
							(f_horiz / f_max).clamp(0.0, 1.0)
						}
					} else {
						f_long = 0.0;
						f_lat = 0.0;
						0.0
					};

					let f_susp_vec = n * f_normal;
					let f_tire_vec = wheel_fwd * f_long + wheel_right * f_lat;
					let r_contact = sample.contact_point - pose.position;

					total_chassis_force += f_susp_vec + f_tire_vec;
					total_chassis_torque += r_contact.cross(f_susp_vec) + r_app.cross(f_tire_vec);

					if let Some(gb) = sample.ground_body {
						ground_reactions.push((gb, -(f_susp_vec + f_tire_vec), sample.contact_point));
					}

					let ang_vel = if self.control.handbrake > 0.5 && wheel.handbrake_fraction > 0.0 {
						0.0
					} else {
						v_long / wheel.radius
					};

					(
						wheel_fwd,
						wheel_right,
						f_long,
						f_lat,
						v_long,
						v_lat,
						slip_angle,
						skid_intensity,
						ang_vel,
					)
				} else {
					let ang_vel = prev.angular_velocity * (1.0 - 2.0 * dt).max(0.0)
						+ self.control.throttle * wheel.drive_torque_fraction * 25.0 * dt;
					(wf_raw, wr_raw, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ang_vel)
				};

			let spin_angle = (prev.spin_angle + ang_vel * dt).rem_euclid(TAU);
			let wheel_center_world = sample.hardpoint_world + down_w * sample.suspension_length;
			let wheel_pose = Pose::new(
				wheel_center_world,
				pose.orientation
					* Quat::from_axis_angle(self.local_up, steer)
					* Quat::from_axis_angle(self.local_right, -spin_angle),
			);

			self.wheel_states[i] = WheelState {
				is_grounded: sample.is_grounded,
				ground_body: sample.ground_body,
				hardpoint_world: sample.hardpoint_world,
				wheel_center_world,
				contact_point: sample.contact_point,
				contact_normal: sample.contact_normal,
				wheel_forward_world: wheel_fwd,
				wheel_right_world: wheel_right,
				wheel_pose,
				suspension_length: sample.suspension_length,
				compression: sample.compression,
				compression_ratio: sample.compression_ratio,
				suspension_velocity: sample.suspension_velocity,
				suspension_force: sample.suspension_force,
				longitudinal_force: f_long,
				lateral_force: f_lat,
				steer_angle: steer,
				spin_angle,
				angular_velocity: ang_vel,
				forward_speed: v_long,
				lateral_speed: v_lat,
				slip_angle,
				skid_intensity,
			};
		}

		// Aerodynamic drag & downforce
		let aero_drag_force = -v_c * (v_c.length() * self.desc.aero_drag);
		let aero_down_force = -up_w * (self.forward_speed * self.forward_speed * self.desc.aero_downforce);
		total_chassis_force += aero_drag_force + aero_down_force;

		if total_chassis_force.is_finite() && total_chassis_torque.is_finite() {
			let mut chassis_mut = world.body_mut(self.desc.chassis)?;
			chassis_mut.apply_force(total_chassis_force)?;
			chassis_mut.apply_torque(total_chassis_torque)?;
		}

		for (gb, reaction_force, point) in ground_reactions {
			if reaction_force.is_finite()
				&& let Ok(mut gm) = world.body_mut(gb)
				&& gm.view().body_type() == BodyType::Dynamic
			{
				let _ = gm.apply_force_at_point(reaction_force, point);
			}
		}

		Ok(())
	}
}
