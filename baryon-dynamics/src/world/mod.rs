mod bodies;
mod hooks;
mod joints;
mod queries;
mod snapshot_io;
mod step;

pub use hooks::{ContactFilter, ContactFilterContext, ContactModify, ContactModifyContext};

use crate::body::{BodyDesc, BodyRecord, ColliderState};
use crate::island::IslandBuilder;
use crate::joint::{Joint, JointBreakEvent};
use crate::systems::{AccelerationField, PhysicsTimeStep};
use baryon_collision::{CollisionEvent, ContactManifold, DynamicBvh};
use baryon_core::{
    BodyHandle, BodyPairKey, BodyState, JointHandle, Linkage, MassProps, Material, Motion, Pose,
    SimulationSettings,
};
use baryon_ecs::{EcsError, Entity, Schedule, World as EcsWorld};
use glam::Vec3;
use slotmap::{Key, SecondaryMap, SlotMap};
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

static DEFAULT_SETTINGS: SimulationSettings = SimulationSettings {
    fixed_time_step: 1.0 / 60.0,
    max_sub_steps: 8,
    velocity_iterations: 12,
    position_iterations: 4,
    broad_phase_velocity_expansion: 0.02,
    sleep_linear_threshold: 0.05,
    sleep_angular_threshold: 0.05,
    time_to_sleep: 0.5,
    enable_sleeping: true,
    enable_substepping: false,
    substep_count: 1,
    enable_speculative_contacts: false,
    max_speculative_distance: 2.0,
    enable_gyroscopic_torque: false,
    thread_count: 1,
};

static DEFAULT_PROFILE: StepProfile = StepProfile {
    integrator_ms: 0.0,
    ccd_ms: 0.0,
    broadphase_ms: 0.0,
    narrowphase_ms: 0.0,
    island_ms: 0.0,
    solver_ms: 0.0,
    total_ms: 0.0,
    island_count: 0,
    manifold_count: 0,
    contact_count: 0,
    broadphase_pair_count: 0,
};

/// Reconstructs a `SlotMap<BodyHandle, V>` preserving exact `BodyHandle` slot indices
/// and generations.
pub(super) fn reconstruct_slotmap<V>(
    items: impl IntoIterator<Item = (BodyHandle, V)>,
    mut make_placeholder: impl FnMut() -> V,
) -> SlotMap<BodyHandle, V> {
    let mut entries: Vec<(u32, BodyHandle, Option<V>)> = items
        .into_iter()
        .map(|(h, v)| ((h.data().as_ffi() & 0xFFFF_FFFF) as u32, h, Some(v)))
        .collect();
    if entries.is_empty() {
        return SlotMap::with_key();
    }
    entries.sort_unstable_by_key(|(idx, _, _)| *idx);
    let max_idx = entries.last().map_or(0, |(idx, _, _)| *idx);
    let mut map: SlotMap<BodyHandle, V> = SlotMap::with_capacity_and_key(max_idx as usize);
    let mut to_remove: Vec<BodyHandle> = Vec::new();
    let mut cursor = 0usize;

    for slot_idx in 1..=max_idx {
        let mut k = map.insert(make_placeholder());
        if cursor < entries.len() && entries[cursor].0 == slot_idx {
            let target_h = entries[cursor].1;
            let target_ver = (target_h.data().as_ffi() >> 32) as u32;
            if target_ver != 0 && (target_ver & 1) == 1 {
                while k != target_h {
                    let cur_ver = (k.data().as_ffi() >> 32) as u32;
                    if cur_ver >= target_ver {
                        break;
                    }
                    map.remove(k);
                    k = map.insert(make_placeholder());
                }
            }
            if let Some(val) = entries[cursor].2.take() {
                if let Some(dst) = map.get_mut(k) {
                    *dst = val;
                }
            }
            cursor += 1;
        } else {
            to_remove.push(k);
        }
    }
    for k in to_remove {
        map.remove(k);
    }
    map
}

/// Profiling breakdown of the last `PhysicsWorld::step`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepProfile {
    pub integrator_ms: f64,
    pub ccd_ms: f64,
    pub broadphase_ms: f64,
    pub narrowphase_ms: f64,
    pub island_ms: f64,
    pub solver_ms: f64,
    pub total_ms: f64,
    pub island_count: usize,
    pub manifold_count: usize,
    pub contact_count: usize,
    pub broadphase_pair_count: usize,
}

/// Top-level Baryon physics simulation world backed by [`baryon_ecs::World`].
pub struct PhysicsWorld {
    ecs: EcsWorld,
    handle_to_entity: SlotMap<BodyHandle, Entity>,
    bodies_cache: OnceLock<SlotMap<BodyHandle, BodyRecord>>,
    joints: SlotMap<JointHandle, Joint>,
    body_to_joints: SecondaryMap<BodyHandle, Vec<JointHandle>>,
    bvh: DynamicBvh<BodyHandle>,
    manifolds: BTreeMap<BodyPairKey, ContactManifold>,
    island_builder: IslandBuilder,
    accumulator: f32,
    max_body_capacity: Option<usize>,
    last_collision_events: Vec<CollisionEvent>,
    last_joint_break_events: Vec<JointBreakEvent>,
    contact_filter: Option<Arc<dyn ContactFilter>>,
    contact_modify: Option<Arc<dyn ContactModify>>,
}

impl std::fmt::Debug for PhysicsWorld {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhysicsWorld")
            .field("body_count", &self.handle_to_entity.len())
            .field("joint_count", &self.joints.len())
            .field("manifold_count", &self.manifolds.len())
            .field("accumulator", &self.accumulator)
            .field("max_body_capacity", &self.max_body_capacity)
            .field("has_contact_filter", &self.contact_filter.is_some())
            .field("has_contact_modify", &self.contact_modify.is_some())
            .finish()
    }
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for PhysicsWorld {
    fn clone(&self) -> Self {
        let mut ecs = EcsWorld::new();
        ecs.insert_resource(self.settings().clone());
        ecs.insert_resource(*self.last_step_profile());
        ecs.insert_resource(AccelerationField(self.acceleration_field()));
        ecs.insert_resource(PhysicsTimeStep(self.settings().fixed_time_step));
        ecs.register_event::<CollisionEvent>();
        ecs.register_event::<JointBreakEvent>();
        if let Some(src) = self.ecs.events::<CollisionEvent>() {
            if let Some(dst) = ecs.events_mut::<CollisionEvent>() {
                *dst = src.clone();
            }
        }
        if let Some(src) = self.ecs.events::<JointBreakEvent>() {
            if let Some(dst) = ecs.events_mut::<JointBreakEvent>() {
                *dst = src.clone();
            }
        }

        let mut handle_to_entity = self.handle_to_entity.clone();
        for (handle, entity_slot) in &mut handle_to_entity {
            let old_entity = *entity_slot;
            let new_entity = ecs.spawn();
            let _ = ecs.insert(new_entity, handle);
            if let Some(&v) = self.ecs.get::<Pose>(old_entity) {
                let _ = ecs.insert(new_entity, v);
            }
            if let Some(&v) = self.ecs.get::<Motion>(old_entity) {
                let _ = ecs.insert(new_entity, v);
            }
            if let Some(&v) = self.ecs.get::<MassProps>(old_entity) {
                let _ = ecs.insert(new_entity, v);
            }
            if let Some(&v) = self.ecs.get::<Material>(old_entity) {
                let _ = ecs.insert(new_entity, v);
            }
            if let Some(&v) = self.ecs.get::<BodyState>(old_entity) {
                let _ = ecs.insert(new_entity, v);
            }
            if let Some(v) = self.ecs.get::<ColliderState>(old_entity) {
                let _ = ecs.insert(new_entity, v.clone());
            }
            if let Some(&v) = self.ecs.get::<Linkage>(old_entity) {
                let _ = ecs.insert(new_entity, v);
            }
            *entity_slot = new_entity;
        }

        Self {
            ecs,
            handle_to_entity,
            bodies_cache: OnceLock::new(),
            joints: self.joints.clone(),
            body_to_joints: self.body_to_joints.clone(),
            bvh: self.bvh.clone(),
            manifolds: self.manifolds.clone(),
            island_builder: self.island_builder.clone(),
            accumulator: self.accumulator,
            max_body_capacity: self.max_body_capacity,
            last_collision_events: self.last_collision_events.clone(),
            last_joint_break_events: self.last_joint_break_events.clone(),
            contact_filter: self.contact_filter.clone(),
            contact_modify: self.contact_modify.clone(),
        }
    }
}

impl PhysicsWorld {
    #[must_use]
    pub fn new() -> Self {
        let mut ecs = EcsWorld::new();
        let settings = SimulationSettings::default();
        ecs.insert_resource(PhysicsTimeStep(settings.fixed_time_step));
        ecs.insert_resource(settings);
        ecs.insert_resource(StepProfile::default());
        ecs.insert_resource(AccelerationField(Vec3::ZERO));
        ecs.register_event::<CollisionEvent>();
        ecs.register_event::<JointBreakEvent>();

        Self {
            ecs,
            handle_to_entity: SlotMap::with_key(),
            bodies_cache: OnceLock::new(),
            joints: SlotMap::with_key(),
            body_to_joints: SecondaryMap::new(),
            bvh: DynamicBvh::new(),
            manifolds: BTreeMap::new(),
            island_builder: IslandBuilder::new(),
            accumulator: 0.0,
            max_body_capacity: None,
            last_collision_events: Vec::new(),
            last_joint_break_events: Vec::new(),
            contact_filter: None,
            contact_modify: None,
        }
    }

    #[inline]
    pub(super) fn invalidate_body_cache(&mut self) {
        if self.bodies_cache.get_mut().is_some() {
            self.bodies_cache.take();
        }
    }

    pub(super) fn build_body_records_snapshot(&self) -> SlotMap<BodyHandle, BodyRecord> {
        let poses = self.ecs.sparse_set::<Pose>();
        let motions = self.ecs.sparse_set::<Motion>();
        let masses = self.ecs.sparse_set::<MassProps>();
        let materials = self.ecs.sparse_set::<Material>();
        let states = self.ecs.sparse_set::<BodyState>();
        let colliders = self.ecs.sparse_set::<ColliderState>();
        let linkages = self.ecs.sparse_set::<Linkage>();

        let items = self.handle_to_entity.iter().filter_map(|(handle, &entity)| {
            let pose = poses.and_then(|c| c.get(entity)).copied()?;
            let motion = motions.and_then(|c| c.get(entity)).copied()?;
            let mass_props = masses.and_then(|c| c.get(entity)).copied()?;
            let material = materials.and_then(|c| c.get(entity)).copied()?;
            let state = states.and_then(|c| c.get(entity)).copied()?;
            let collider = colliders.and_then(|c| c.get(entity)).cloned()?;
            let linkage = linkages.and_then(|c| c.get(entity)).copied();
            Some((
                handle,
                BodyRecord {
                    pose,
                    motion,
                    mass_props,
                    material,
                    state,
                    collider,
                    linkage,
                },
            ))
        });

        reconstruct_slotmap(items, || {
            BodyRecord::from_desc(BodyDesc::default()).expect("default BodyDesc is valid")
        })
    }

    #[must_use]
    pub fn ecs_world(&self) -> &EcsWorld {
        &self.ecs
    }

    pub fn ecs_world_mut(&mut self) -> &mut EcsWorld {
        self.invalidate_body_cache();
        &mut self.ecs
    }

    #[must_use]
    pub fn body_entity(&self, handle: BodyHandle) -> Option<Entity> {
        self.handle_to_entity.get(handle).copied()
    }

    #[must_use]
    pub fn entity_body(&self, entity: Entity) -> Option<BodyHandle> {
        let &handle = self.ecs.get::<BodyHandle>(entity)?;
        if self.handle_to_entity.get(handle) == Some(&entity) {
            Some(handle)
        } else {
            None
        }
    }

    pub fn run_schedule(&mut self, schedule: &mut Schedule) -> Result<(), EcsError> {
        self.invalidate_body_cache();
        schedule.run(&mut self.ecs)
    }

    pub fn step_with_schedule(
        &mut self,
        delta_time: f32,
        pre_step: Option<&mut Schedule>,
        post_step: Option<&mut Schedule>,
    ) -> Result<(), EcsError> {
        self.invalidate_body_cache();
        if let Some(pre) = pre_step {
            pre.run(&mut self.ecs)?;
        }
        self.step(delta_time);
        if let Some(post) = post_step {
            post.run(&mut self.ecs)?;
        }
        Ok(())
    }

    #[must_use]
    pub fn settings(&self) -> &SimulationSettings {
        self.ecs
            .resource::<SimulationSettings>()
            .unwrap_or(&DEFAULT_SETTINGS)
    }

    pub fn set_settings(&mut self, mut settings: SimulationSettings) {
        settings.fixed_time_step = settings.fixed_time_step.max(1e-5);
        settings.max_sub_steps = settings.max_sub_steps.max(1);
        settings.substep_count = settings.substep_count.max(1);
        self.ecs
            .insert_resource(PhysicsTimeStep(settings.fixed_time_step));
        self.ecs.insert_resource(settings);
    }

    pub fn set_acceleration_field(&mut self, acceleration: Vec3) {
        if acceleration.is_finite() {
            self.ecs.insert_resource(AccelerationField(acceleration));
        }
    }

    #[must_use]
    pub fn acceleration_field(&self) -> Vec3 {
        self.ecs
            .resource::<AccelerationField>()
            .map_or(Vec3::ZERO, |a| a.0)
    }

    pub fn set_max_body_capacity(&mut self, cap: Option<usize>) {
        self.max_body_capacity = cap;
    }

    /// Registers (or clears with `None`) a pre-narrowphase contact filter callback.
    pub fn set_contact_filter(&mut self, filter: Option<Box<dyn ContactFilter>>) {
        self.contact_filter = filter.map(Arc::from);
    }

    /// Registers (or clears with `None`) a post-narrowphase contact modification callback.
    pub fn set_contact_modify(&mut self, modify: Option<Box<dyn ContactModify>>) {
        self.contact_modify = modify.map(Arc::from);
    }

    #[must_use]
    pub fn body_count(&self) -> usize {
        self.handle_to_entity.len()
    }

    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.joints.len()
    }

    #[must_use]
    pub fn is_body_alive(&self, handle: BodyHandle) -> bool {
        self.handle_to_entity.contains_key(handle)
    }

    #[must_use]
    pub fn last_step_profile(&self) -> &StepProfile {
        self.ecs
            .resource::<StepProfile>()
            .unwrap_or(&DEFAULT_PROFILE)
    }

    #[must_use]
    pub fn last_collision_events(&self) -> &[CollisionEvent] {
        &self.last_collision_events
    }

    #[must_use]
    pub fn last_joint_break_events(&self) -> &[JointBreakEvent] {
        &self.last_joint_break_events
    }

    #[must_use]
    pub fn bvh_update_leaf_calls(&self) -> u64 {
        self.bvh.update_leaf_calls()
    }

    /// Clears all bodies, joints, manifolds, and BVH nodes while preserving settings.
    pub fn clear(&mut self) {
        self.invalidate_body_cache();
        self.handle_to_entity.clear();
        self.ecs.clear();
        self.ecs.clear_all_events();
        self.ecs.insert_resource(StepProfile::default());
        self.joints.clear();
        self.body_to_joints.clear();
        self.bvh.clear();
        self.manifolds.clear();
        self.accumulator = 0.0;
        self.last_collision_events.clear();
        self.last_joint_break_events.clear();
    }

    pub fn iter_bodies(&self) -> impl Iterator<Item = (BodyHandle, &BodyRecord)> {
        self.bodies_cache
            .get_or_init(|| self.build_body_records_snapshot())
            .iter()
    }

    pub fn iter_joints(&self) -> impl Iterator<Item = (JointHandle, &Joint)> {
        self.joints.iter()
    }

    #[must_use]
    pub fn manifolds(&self) -> &BTreeMap<BodyPairKey, ContactManifold> {
        &self.manifolds
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::systems::build_integrator_schedule;
    use baryon_collision::Shape;
    use baryon_core::Pose;

    #[test]
    fn ecs_integration_handles_mapping_cache_clone_snapshot_and_schedule() {
        #[derive(Debug, Clone, Copy, PartialEq)]
        struct Tag(u32);

        let mut world = PhysicsWorld::new();
        world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

        let h1 = world
            .create_body(
                Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
                Shape::Sphere { radius: 0.5 },
            )
            .unwrap();
        let h2 = world
            .create_body(
                Pose::from_position(Vec3::new(2.0, 5.0, 0.0)),
                Shape::Sphere { radius: 0.5 },
            )
            .unwrap();
        let h3 = world
            .create_body(
                Pose::from_position(Vec3::new(4.0, 5.0, 0.0)),
                Shape::Sphere { radius: 0.5 },
            )
            .unwrap();

        // Create sparse slot + bumped generation to exercise reconstruct_slotmap.
        world.destroy_body(h1).unwrap();
        let h4 = world
            .create_body(
                Pose::from_position(Vec3::new(6.0, 5.0, 0.0)),
                Shape::Sphere { radius: 0.5 },
            )
            .unwrap();
        assert_ne!(h1, h4);
        assert!(!world.is_body_alive(h1));
        assert!(world.is_body_alive(h4));

        // Bidirectional BodyHandle <-> Entity mapping & custom ECS components.
        let e2 = world.body_entity(h2).unwrap();
        assert_eq!(world.entity_body(e2), Some(h2));
        let _ = world.ecs_world_mut().insert(e2, Tag(42));
        assert_eq!(world.ecs_world().get::<Tag>(e2), Some(&Tag(42)));

        // Cache invalidation on step & mutation.
        assert_eq!(world.iter_bodies().count(), 3);
        let mut sched = build_integrator_schedule();
        world.run_schedule(&mut sched).unwrap();
        assert!(world.body_position(h2).unwrap().y < 5.0);
        let cached_y = world
            .iter_bodies()
            .find(|(h, _)| *h == h2)
            .unwrap()
            .1
            .pose
            .position
            .y;
        assert_eq!(cached_y, world.body_position(h2).unwrap().y);

        // Clone independence & handle preservation.
        let mut cloned = world.clone();
        assert_eq!(cloned.body_count(), 3);
        assert!(cloned.is_body_alive(h2));
        assert!(!cloned.is_body_alive(h1));
        cloned.set_body_position(h3, Vec3::new(10.0, 10.0, 10.0)).unwrap();
        assert_ne!(
            world.body_position(h3).unwrap(),
            cloned.body_position(h3).unwrap()
        );

        // Snapshot save/load exact BodyHandle preservation (index + generation).
        let snap = world.save_snapshot();
        let mut restored = PhysicsWorld::new();
        restored.load_snapshot(&snap);
        assert_eq!(restored.body_count(), 3);
        assert!(!restored.is_body_alive(h1));
        assert!(restored.is_body_alive(h2));
        assert!(restored.is_body_alive(h3));
        assert!(restored.is_body_alive(h4));
        assert_eq!(
            restored.body_position(h2).unwrap(),
            world.body_position(h2).unwrap()
        );
        assert_eq!(
            restored.body_entity(h4).and_then(|e| restored.entity_body(e)),
            Some(h4)
        );
    }
}
