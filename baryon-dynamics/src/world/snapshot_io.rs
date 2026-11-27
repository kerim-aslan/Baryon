use super::{reconstruct_slotmap, PhysicsWorld, StepProfile};
use crate::joint::JointBreakEvent;
use crate::snapshot::WorldSnapshot;
use crate::systems::{AccelerationField, PhysicsTimeStep};
use baryon_collision::CollisionEvent;
use baryon_ecs::Entity;

impl PhysicsWorld {
    // ==================== Snapshots ====================

    #[must_use]
    pub fn save_snapshot(&self) -> WorldSnapshot {
        let bodies = self
            .bodies_cache
            .get_or_init(|| self.build_body_records_snapshot())
            .clone();
        WorldSnapshot {
            bodies,
            joints: self.joints.clone(),
            body_to_joints: self.body_to_joints.clone(),
            bvh: self.bvh.clone(),
            manifolds: self.manifolds.clone(),
            settings: self.settings().clone(),
            acceleration_field: self.acceleration_field(),
            accumulator: self.accumulator,
            max_body_capacity: self.max_body_capacity,
        }
    }

    pub fn load_snapshot(&mut self, snapshot: &WorldSnapshot) {
        self.invalidate_body_cache();
        self.handle_to_entity.clear();
        self.ecs.clear();
        self.ecs.clear_all_events();
        self.ecs.register_event::<CollisionEvent>();
        self.ecs.register_event::<JointBreakEvent>();

        let mut settings = snapshot.settings.clone();
        settings.fixed_time_step = settings.fixed_time_step.max(1e-5);
        settings.max_sub_steps = settings.max_sub_steps.max(1);
        settings.substep_count = settings.substep_count.max(1);
        self.ecs
            .insert_resource(PhysicsTimeStep(settings.fixed_time_step));
        self.ecs.insert_resource(settings);
        self.ecs
            .insert_resource(AccelerationField(snapshot.acceleration_field));
        self.ecs.insert_resource(StepProfile::default());

        let mut entries = Vec::with_capacity(snapshot.bodies.len());
        for (handle, rec) in &snapshot.bodies {
            let entity = self.ecs.spawn();
            let _ = self.ecs.insert(entity, handle);
            let _ = self.ecs.insert(entity, rec.pose);
            let _ = self.ecs.insert(entity, rec.motion);
            let _ = self.ecs.insert(entity, rec.mass_props);
            let _ = self.ecs.insert(entity, rec.material);
            let _ = self.ecs.insert(entity, rec.state);
            let _ = self.ecs.insert(entity, rec.collider.clone());
            if let Some(linkage) = rec.linkage {
                let _ = self.ecs.insert(entity, linkage);
            }
            entries.push((handle, entity));
        }
        self.handle_to_entity = reconstruct_slotmap(entries, || Entity::from_bits(0));

        self.joints = snapshot.joints.clone();
        self.body_to_joints = snapshot.body_to_joints.clone();
        self.bvh = snapshot.bvh.clone();
        self.manifolds = snapshot.manifolds.clone();
        self.accumulator = snapshot.accumulator;
        self.max_body_capacity = snapshot.max_body_capacity;
        self.last_collision_events.clear();
        self.last_joint_break_events.clear();
    }
}
