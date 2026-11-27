mod broadphase;
mod ccd;
mod pair_narrowphase;
mod speculative;
mod terrain_compound;

pub use broadphase::{sync_bvh_for_queries, sync_dirty_entities, update_broadphase};
pub(crate) use broadphase::{
    sync_bvh_for_queries_ecs, sync_dirty_entities_ecs, update_broadphase_ecs,
};
pub use ccd::{apply_ccd_pass, apply_ccd_pass_with_filter};
pub(crate) use ccd::apply_ccd_pass_ecs;

use crate::body::{wake_state, BodyRecord, BodyRef, ColliderState};
use crate::world::{ContactFilter, ContactFilterContext, ContactModify, ContactModifyContext};
use baryon_collision::{CollisionEvent, ContactManifold};
use baryon_core::{BodyHandle, BodyPairKey, BodyState, BodyType, Material, Motion, Pose};
use baryon_ecs::{Entity, World as EcsWorld};
use rayon::prelude::*;
use slotmap::SlotMap;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct PairContactSlot {
    pub key: BodyPairKey,
    pub manifold: Option<ContactManifold>,
    pub wake_a: Option<BodyHandle>,
    pub wake_b: Option<BodyHandle>,
}

impl PairContactSlot {
    pub(super) fn new(key: BodyPairKey) -> Self {
        Self {
            key,
            manifold: None,
            wake_a: None,
            wake_b: None,
        }
    }

    pub(super) fn mark_wake(&mut self, a: BodyHandle, b: BodyHandle) {
        self.wake_a = Some(a);
        self.wake_b = Some(b);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn step_collision_detection(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    pairs: &[BodyPairKey],
    old_manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    delta_time: f32,
    enable_speculative: bool,
    max_speculative_distance: f32,
    thread_count: usize,
) -> (BTreeMap<BodyPairKey, ContactManifold>, Vec<CollisionEvent>) {
    let slots: Vec<PairContactSlot> = if thread_count > 1 && pairs.len() >= 64 {
        pairs
            .par_iter()
            .map(|&pair| {
                pair_narrowphase::process_single_pair(
                    pair,
                    bodies,
                    old_manifolds,
                    delta_time,
                    enable_speculative,
                    max_speculative_distance,
                )
            })
            .collect()
    } else {
        pairs
            .iter()
            .map(|&pair| {
                pair_narrowphase::process_single_pair(
                    pair,
                    bodies,
                    old_manifolds,
                    delta_time,
                    enable_speculative,
                    max_speculative_distance,
                )
            })
            .collect()
    };

    let mut new_manifolds: BTreeMap<BodyPairKey, ContactManifold> = BTreeMap::new();
    for slot in slots {
        if let Some(wa) = slot.wake_a {
            if let Some(b) = bodies.get_mut(wa) {
                if b.state.is_sleeping {
                    b.wake();
                }
            }
        }
        if let Some(wb) = slot.wake_b {
            if let Some(b) = bodies.get_mut(wb) {
                if b.state.is_sleeping {
                    b.wake();
                }
            }
        }
        if let Some(manifold) = slot.manifold {
            new_manifolds.insert(slot.key, manifold);
        }
    }

    // Preserve persistent manifolds for sleeping/static pairs skipped by broadphase:
    // avoids bogus CollisionExit/TriggerExit events on sleep and retains warm-start impulses.
    for (key, old_m) in old_manifolds {
        if new_manifolds.contains_key(key) {
            continue;
        }
        let (Some(ba), Some(bb)) = (bodies.get(old_m.body_a), bodies.get(old_m.body_b)) else {
            continue;
        };
        let a_inactive = ba.state.body_type == BodyType::Static || ba.state.is_sleeping;
        let b_inactive = bb.state.body_type == BodyType::Static || bb.state.is_sleeping;
        if a_inactive && b_inactive {
            new_manifolds.insert(*key, old_m.clone());
        }
    }

    let mut events = Vec::new();
    for (key, manifold) in &new_manifolds {
        if !old_manifolds.contains_key(key) {
            if manifold.is_trigger_pair {
                events.push(CollisionEvent::TriggerEnter {
                    body_a: manifold.body_a,
                    body_b: manifold.body_b,
                });
            } else {
                events.push(CollisionEvent::CollisionEnter {
                    body_a: manifold.body_a,
                    body_b: manifold.body_b,
                    manifold: Box::new(manifold.clone()),
                });
            }
        }
    }
    for (key, old_m) in old_manifolds {
        if !new_manifolds.contains_key(key) {
            if old_m.is_trigger_pair {
                events.push(CollisionEvent::TriggerExit {
                    body_a: old_m.body_a,
                    body_b: old_m.body_b,
                });
            } else {
                events.push(CollisionEvent::CollisionExit {
                    body_a: old_m.body_a,
                    body_b: old_m.body_b,
                });
            }
        }
    }

    (new_manifolds, events)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_collision_detection_ecs(
    ecs: &mut EcsWorld,
    handle_to_entity: &SlotMap<BodyHandle, Entity>,
    pairs: &[BodyPairKey],
    old_manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    delta_time: f32,
    enable_speculative: bool,
    max_speculative_distance: f32,
    thread_count: usize,
    contact_filter: Option<&dyn ContactFilter>,
    contact_modify: Option<&dyn ContactModify>,
) -> (BTreeMap<BodyPairKey, ContactManifold>, Vec<CollisionEvent>) {
    let slots: Vec<PairContactSlot> = {
        let (Some(poses), Some(motions), Some(materials), Some(states), Some(colliders)) = (
            ecs.sparse_set::<Pose>(),
            ecs.sparse_set::<Motion>(),
            ecs.sparse_set::<Material>(),
            ecs.sparse_set::<BodyState>(),
            ecs.sparse_set::<ColliderState>(),
        ) else {
            return (BTreeMap::new(), Vec::new());
        };

        let run_pair = |pair: BodyPairKey| -> PairContactSlot {
            let (Some(&ea), Some(&eb)) = (handle_to_entity.get(pair.0), handle_to_entity.get(pair.1))
            else {
                return PairContactSlot::new(pair);
            };
            let (
                Some(pose_a),
                Some(motion_a),
                Some(mat_a),
                Some(state_a),
                Some(col_a),
                Some(pose_b),
                Some(motion_b),
                Some(mat_b),
                Some(state_b),
                Some(col_b),
            ) = (
                poses.get(ea),
                motions.get(ea),
                materials.get(ea),
                states.get(ea),
                colliders.get(ea),
                poses.get(eb),
                motions.get(eb),
                materials.get(eb),
                states.get(eb),
                colliders.get(eb),
            )
            else {
                return PairContactSlot::new(pair);
            };

            if state_a.body_type == BodyType::Static && state_b.body_type == BodyType::Static {
                return PairContactSlot::new(pair);
            }
            if !col_a.filter.collides_with(col_b.filter) {
                return PairContactSlot::new(pair);
            }
            if let Some(filter) = contact_filter {
                let ctx = ContactFilterContext {
                    body_a: pair.0,
                    body_b: pair.1,
                    pose_a,
                    pose_b,
                    motion_a,
                    motion_b,
                    material_a: mat_a,
                    material_b: mat_b,
                    collider_a: col_a,
                    collider_b: col_b,
                    state_a,
                    state_b,
                };
                if !filter.should_collide(&ctx) {
                    return PairContactSlot::new(pair);
                }
            }

            let mut slot = pair_narrowphase::process_single_pair_refs(
                pair,
                BodyRef {
                    pose: pose_a,
                    motion: motion_a,
                    state: state_a,
                    collider: col_a,
                },
                BodyRef {
                    pose: pose_b,
                    motion: motion_b,
                    state: state_b,
                    collider: col_b,
                },
                old_manifolds,
                delta_time,
                enable_speculative,
                max_speculative_distance,
            );

            if let (Some(modify), Some(manifold)) = (contact_modify, slot.manifold.as_mut()) {
                let (pa, pb, ma, mb, mata, matb, sa, sb) = if manifold.body_a == pair.0 {
                    (
                        pose_a, pose_b, motion_a, motion_b, mat_a, mat_b, state_a, state_b,
                    )
                } else {
                    (
                        pose_b, pose_a, motion_b, motion_a, mat_b, mat_a, state_b, state_a,
                    )
                };
                let mut ctx = ContactModifyContext {
                    pair,
                    manifold,
                    pose_a: pa,
                    pose_b: pb,
                    motion_a: ma,
                    motion_b: mb,
                    material_a: mata,
                    material_b: matb,
                    state_a: sa,
                    state_b: sb,
                };
                if !modify.modify_contacts(&mut ctx) {
                    return PairContactSlot::new(pair);
                }
            }

            slot
        };

        if thread_count > 1 && pairs.len() >= 64 {
            pairs.par_iter().map(|&pair| run_pair(pair)).collect()
        } else {
            pairs.iter().map(|&pair| run_pair(pair)).collect()
        }
    };

    let mut new_manifolds: BTreeMap<BodyPairKey, ContactManifold> = BTreeMap::new();
    if let Some(states) = ecs.sparse_set_mut::<BodyState>() {
        for slot in slots {
            if let Some(wa) = slot.wake_a {
                if let Some(&entity) = handle_to_entity.get(wa) {
                    if let Some(st) = states.get_mut(entity) {
                        if st.is_sleeping {
                            wake_state(st);
                        }
                    }
                }
            }
            if let Some(wb) = slot.wake_b {
                if let Some(&entity) = handle_to_entity.get(wb) {
                    if let Some(st) = states.get_mut(entity) {
                        if st.is_sleeping {
                            wake_state(st);
                        }
                    }
                }
            }
            if let Some(manifold) = slot.manifold {
                new_manifolds.insert(slot.key, manifold);
            }
        }
    }

    if let Some(states) = ecs.sparse_set::<BodyState>() {
        for (key, old_m) in old_manifolds {
            if new_manifolds.contains_key(key) {
                continue;
            }
            let (Some(&ea), Some(&eb)) = (
                handle_to_entity.get(old_m.body_a),
                handle_to_entity.get(old_m.body_b),
            ) else {
                continue;
            };
            let (Some(sa), Some(sb)) = (states.get(ea), states.get(eb)) else {
                continue;
            };
            let a_inactive = sa.body_type == BodyType::Static || sa.is_sleeping;
            let b_inactive = sb.body_type == BodyType::Static || sb.is_sleeping;
            if a_inactive && b_inactive {
                new_manifolds.insert(*key, old_m.clone());
            }
        }
    }

    let mut events = Vec::new();
    for (key, manifold) in &new_manifolds {
        if !old_manifolds.contains_key(key) {
            if manifold.is_trigger_pair {
                events.push(CollisionEvent::TriggerEnter {
                    body_a: manifold.body_a,
                    body_b: manifold.body_b,
                });
            } else {
                events.push(CollisionEvent::CollisionEnter {
                    body_a: manifold.body_a,
                    body_b: manifold.body_b,
                    manifold: Box::new(manifold.clone()),
                });
            }
        }
    }
    for (key, old_m) in old_manifolds {
        if !new_manifolds.contains_key(key) {
            if old_m.is_trigger_pair {
                events.push(CollisionEvent::TriggerExit {
                    body_a: old_m.body_a,
                    body_b: old_m.body_b,
                });
            } else {
                events.push(CollisionEvent::CollisionExit {
                    body_a: old_m.body_a,
                    body_b: old_m.body_b,
                });
            }
        }
    }

    (new_manifolds, events)
}

#[cfg(test)]
mod tests {
    use crate::body::BodyDesc;
    use crate::world::{
        ContactFilter, ContactFilterContext, ContactModify, ContactModifyContext, PhysicsWorld,
    };
    use baryon_collision::{CollisionEvent, Shape};
    use baryon_core::{BodyPairKey, BodyType, Pose};
    use glam::Vec3;

    struct RejectOnePair(BodyPairKey);
    impl ContactFilter for RejectOnePair {
        fn should_collide(&self, ctx: &ContactFilterContext<'_>) -> bool {
            assert!(ctx.body_a <= ctx.body_b);
            BodyPairKey::new(ctx.body_a, ctx.body_b) != self.0
        }
    }

    struct ConveyorModify {
        reject_pair: Option<BodyPairKey>,
        tangent_vel: Vec3,
    }
    impl ContactModify for ConveyorModify {
        fn modify_contacts(&self, ctx: &mut ContactModifyContext<'_>) -> bool {
            if self.reject_pair == Some(ctx.pair) {
                return false;
            }
            ctx.manifold.friction_override = Some(2.0);
            ctx.manifold.restitution_override = Some(0.0);
            ctx.manifold.rolling_friction_override = Some(0.1);
            ctx.manifold.tangent_velocity = self.tangent_vel;
            true
        }
    }

    #[test]
    fn hooks_filter_modify_discard_and_determinism() {
        let mut w = PhysicsWorld::new();
        w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
        let floor = w
            .create_body_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
                shape: Shape::Box {
                    half_extents: Vec3::new(20.0, 0.5, 20.0),
                },
                body_type: BodyType::Static,
                ..Default::default()
            })
            .unwrap();
        let box_filtered = w
            .create_body_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(-3.0, 0.45, 0.0)),
                shape: Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
                ..Default::default()
            })
            .unwrap();
        let box_conveyor = w
            .create_body_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(0.0, 0.45, 0.0)),
                shape: Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
                ..Default::default()
            })
            .unwrap();
        let box_discarded = w
            .create_body_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(3.0, 0.45, 0.0)),
                shape: Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
                ..Default::default()
            })
            .unwrap();

        w.set_contact_filter(Some(Box::new(RejectOnePair(BodyPairKey::new(
            box_filtered,
            floor,
        )))));
        w.set_contact_modify(Some(Box::new(ConveyorModify {
            reject_pair: Some(BodyPairKey::new(box_discarded, floor)),
            tangent_vel: Vec3::new(4.0, 0.0, 0.0),
        })));

        for _ in 0..25 {
            w.step(1.0 / 60.0);
        }

        // Filtered and discarded boxes fall freely through floor; conveyor box moves in +X.
        assert!(w.body_position(box_filtered).unwrap().y < 0.0);
        assert!(w.body_position(box_discarded).unwrap().y < 0.0);
        assert!(w.body_position(box_conveyor).unwrap().y > 0.4);
        assert!(w.body_position(box_conveyor).unwrap().x.abs() > 0.05);
        assert!(!w.last_collision_events().iter().any(|ev| matches!(
            ev,
            CollisionEvent::CollisionEnter { body_a, body_b, .. }
            if BodyPairKey::new(*body_a, *body_b) == BodyPairKey::new(box_discarded, floor)
                || BodyPairKey::new(*body_a, *body_b) == BodyPairKey::new(box_filtered, floor)
        )));

        // Clearing ContactModify must reset overrides even on slop-reused manifolds.
        w.set_contact_modify(None);
        w.step(1.0 / 60.0);
        let conveyor_manifold = w
            .manifolds()
            .get(&BodyPairKey::new(box_conveyor, floor))
            .unwrap();
        assert_eq!(conveyor_manifold.friction_override, None);
        assert_eq!(conveyor_manifold.restitution_override, None);
        assert_eq!(conveyor_manifold.rolling_friction_override, None);
        assert_eq!(conveyor_manifold.tangent_velocity, Vec3::ZERO);

        // Determinism test across >64 colliding pairs with hooks active.
        let build_many = |threads: usize| -> PhysicsWorld {
            let mut world = PhysicsWorld::new();
            let mut s = world.settings().clone();
            s.thread_count = threads;
            world.set_settings(s);
            world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
            let _fl = world
                .create_body_desc(BodyDesc {
                    pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
                    shape: Shape::Box {
                        half_extents: Vec3::new(100.0, 0.5, 100.0),
                    },
                    body_type: BodyType::Static,
                    ..Default::default()
                })
                .unwrap();
            for i in 0..80 {
                world
                    .create_body_desc(BodyDesc {
                        pose: Pose::from_position(Vec3::new(i as f32 * 1.5, 0.45, 0.0)),
                        shape: Shape::Box {
                            half_extents: Vec3::splat(0.5),
                        },
                        ..Default::default()
                    })
                    .unwrap();
            }
            world.set_contact_modify(Some(Box::new(ConveyorModify {
                reject_pair: None,
                tangent_vel: Vec3::new(2.0, 0.0, 0.0),
            })));
            world
        };
        let mut w1 = build_many(1);
        let mut w4 = build_many(4);
        for _ in 0..5 {
            w1.step(1.0 / 60.0);
            w4.step(1.0 / 60.0);
        }
        for ((_, r1), (_, r4)) in w1.iter_bodies().zip(w4.iter_bodies()) {
            assert_eq!(
                r1.pose.position.to_array().map(f32::to_bits),
                r4.pose.position.to_array().map(f32::to_bits)
            );
            assert_eq!(
                r1.motion.linear_velocity.to_array().map(f32::to_bits),
                r4.motion.linear_velocity.to_array().map(f32::to_bits)
            );
        }
    }
}
