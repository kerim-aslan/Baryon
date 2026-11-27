use crate::hierarchy::step_hierarchy_world;
use crate::integrator::{integrate_positions_world, integrate_velocities_world};
use baryon_core::SimulationSettings;
use baryon_ecs::{Schedule, SystemOrdering, World as EcsWorld};
use glam::Vec3;

/// ECS resource holding the global acceleration field (e.g. gravity) in m/s^2.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AccelerationField(pub Vec3);

/// ECS resource holding the substep/integration delta time in seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicsTimeStep(pub f32);

impl Default for PhysicsTimeStep {
    fn default() -> Self {
        Self(1.0 / 60.0)
    }
}

/// ECS system that integrates linear and angular velocities for all dynamic,
/// awake physics entities using [`SimulationSettings`], [`AccelerationField`],
/// and [`PhysicsTimeStep`] resources.
pub fn integrate_velocities_system(world: &mut EcsWorld) {
    let settings = world
        .resource::<SimulationSettings>()
        .cloned()
        .unwrap_or_default();
    let acc = world
        .resource::<AccelerationField>()
        .copied()
        .unwrap_or_default()
        .0;
    let dt = world
        .resource::<PhysicsTimeStep>()
        .copied()
        .unwrap_or_default()
        .0;
    if !dt.is_finite() || dt <= 0.0 {
        return;
    }
    integrate_velocities_world(
        world,
        acc,
        settings.enable_gyroscopic_torque,
        dt,
        settings.thread_count,
    );
}

/// ECS system that integrates positions and orientations for all active
/// non-static physics entities using [`SimulationSettings`] and
/// [`PhysicsTimeStep`] resources.
pub fn integrate_positions_system(world: &mut EcsWorld) {
    let settings = world
        .resource::<SimulationSettings>()
        .cloned()
        .unwrap_or_default();
    let dt = world
        .resource::<PhysicsTimeStep>()
        .copied()
        .unwrap_or_default()
        .0;
    if !dt.is_finite() || dt <= 0.0 {
        return;
    }
    integrate_positions_world(world, dt, settings.thread_count);
}

/// ECS system that propagates parent-to-child [`baryon_core::Linkage`] poses
/// deterministically across entities carrying [`baryon_core::BodyHandle`].
pub fn step_hierarchy_system(world: &mut EcsWorld) {
    step_hierarchy_world(world);
}

/// Builds a deterministic ECS [`Schedule`] running velocity integration,
/// position integration, and hierarchy propagation in order.
#[must_use]
pub fn build_integrator_schedule() -> Schedule {
    let mut schedule = Schedule::new();
    schedule.add_stage("physics");
    let _ = schedule.add_system("physics", ("integrate_velocities", integrate_velocities_system));
    let _ = schedule.add_system_ordered(
        "physics",
        ("integrate_positions", integrate_positions_system),
        SystemOrdering::after("integrate_velocities"),
    );
    let _ = schedule.add_system_ordered(
        "physics",
        ("step_hierarchy", step_hierarchy_system),
        SystemOrdering::after("integrate_positions"),
    );
    schedule
}
