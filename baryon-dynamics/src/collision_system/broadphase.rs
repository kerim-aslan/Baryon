use crate::body::{wake_state, BodyRecord, ColliderState};
use baryon_collision::{Aabb, DynamicBvh};
use baryon_core::{BodyHandle, BodyPairKey, BodyState, BodyType, CollisionFilter, Motion, Pose};
use baryon_ecs::{Entity, World as EcsWorld};
use glam::Vec3;
use rayon::prelude::*;
use slotmap::{Key, SlotMap};

pub fn sync_dirty_entities(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    ordered_handles: &[BodyHandle],
    bvh: &mut DynamicBvh<BodyHandle>,
) {
    let mut to_wake: Vec<BodyHandle> = Vec::new();
    for &h in ordered_handles {
        let Some(body) = bodies.get(h) else {
            continue;
        };
        if !body.collider.aabb_dirty {
            continue;
        }
        if let Some(node_idx) = body.collider.tree_node {
            if let Some(old_aabb) = bvh.node_aabb(node_idx) {
                let query = old_aabb.expanded(Vec3::splat(0.05));
                bvh.query_aabb(&query, |other| {
                    if other != h {
                        to_wake.push(other);
                    }
                });
            }
        }
    }
    for wh in to_wake {
        if let Some(b) = bodies.get_mut(wh) {
            b.wake();
        }
    }

    for &h in ordered_handles {
        let Some(body) = bodies.get_mut(h) else {
            continue;
        };
        if !body.collider.aabb_dirty {
            continue;
        }
        body.collider.aabb_dirty = false;
        let world_aabb = body.collider.world_aabb(&body.pose);
        if let Some(node_idx) = body.collider.tree_node {
            body.collider.tree_node = Some(bvh.update_leaf(node_idx, &world_aabb));
        } else {
            body.collider.tree_node = Some(bvh.insert_leaf(h, &world_aabb));
        }
    }
}

/// Refreshes BVH leaf bounds for active bodies so `&self` spatial queries see up-to-date
/// post-NGS poses without waking sleeping neighbors.
pub fn sync_bvh_for_queries(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    ordered_handles: &[BodyHandle],
    bvh: &mut DynamicBvh<BodyHandle>,
) {
    for &h in ordered_handles {
        let Some(body) = bodies.get_mut(h) else {
            continue;
        };
        if body.state.body_type == BodyType::Static || body.state.is_sleeping {
            continue;
        }
        body.collider.aabb_dirty = false;
        let world_aabb = body.collider.world_aabb(&body.pose);
        if let Some(node_idx) = body.collider.tree_node {
            body.collider.tree_node = Some(bvh.update_leaf(node_idx, &world_aabb));
        } else {
            body.collider.tree_node = Some(bvh.insert_leaf(h, &world_aabb));
        }
    }
}

pub fn update_broadphase(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    ordered_handles: &[BodyHandle],
    bvh: &mut DynamicBvh<BodyHandle>,
    velocity_expansion: f32,
) -> Vec<BodyPairKey> {
    let mut active_moving: Vec<BodyHandle> = Vec::new();
    for &h in ordered_handles {
        let Some(body) = bodies.get_mut(h) else {
            continue;
        };
        if body.state.body_type == BodyType::Static || body.state.is_sleeping {
            continue;
        }
        let world_aabb = body.collider.world_aabb(&body.pose);
        let disp = body.motion.linear_velocity * velocity_expansion;
        if let Some(node_idx) = body.collider.tree_node {
            body.collider.tree_node = Some(bvh.update_leaf_with_displacement(
                node_idx,
                &world_aabb,
                disp,
            ));
        } else {
            let mut expanded = world_aabb;
            if disp.x > 0.0 {
                expanded.max.x += disp.x;
            } else {
                expanded.min.x += disp.x;
            }
            if disp.y > 0.0 {
                expanded.max.y += disp.y;
            } else {
                expanded.min.y += disp.y;
            }
            if disp.z > 0.0 {
                expanded.max.z += disp.z;
            } else {
                expanded.min.z += disp.z;
            }
            body.collider.tree_node = Some(bvh.insert_leaf(h, &expanded));
        }
        active_moving.push(h);
    }

    let mut pairs: Vec<BodyPairKey> = Vec::with_capacity(active_moving.len() * 4);
    for &h in &active_moving {
        let Some(body_a) = bodies.get(h) else {
            continue;
        };
        let Some(node_idx) = body_a.collider.tree_node else {
            continue;
        };
        let Some(query_aabb) = bvh.node_aabb(node_idx) else {
            continue;
        };
        bvh.query_aabb(&query_aabb, |other| {
            if other == h {
                return;
            }
            let Some(body_b) = bodies.get(other) else {
                return;
            };
            if body_a.state.body_type == BodyType::Static
                && body_b.state.body_type == BodyType::Static
            {
                return;
            }
            if !body_a.collider.filter.collides_with(body_b.collider.filter) {
                return;
            }
            pairs.push(BodyPairKey::new(h, other));
        });
    }

    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

pub(crate) fn sync_dirty_entities_ecs(
    ecs: &mut EcsWorld,
    handle_to_entity: &SlotMap<BodyHandle, Entity>,
    ordered_handles: &[BodyHandle],
    bvh: &mut DynamicBvh<BodyHandle>,
) {
    let mut to_wake: Vec<BodyHandle> = Vec::new();
    if let Some(colliders) = ecs.sparse_set::<ColliderState>() {
        for &h in ordered_handles {
            let Some(&entity) = handle_to_entity.get(h) else {
                continue;
            };
            let Some(collider) = colliders.get(entity) else {
                continue;
            };
            if !collider.aabb_dirty {
                continue;
            }
            if let Some(node_idx) = collider.tree_node {
                if let Some(old_aabb) = bvh.node_aabb(node_idx) {
                    let query = old_aabb.expanded(Vec3::splat(0.05));
                    bvh.query_aabb(&query, |other| {
                        if other != h {
                            to_wake.push(other);
                        }
                    });
                }
            }
        }
    }
    if !to_wake.is_empty() {
        if let Some(states) = ecs.sparse_set_mut::<BodyState>() {
            for wh in to_wake {
                if let Some(&entity) = handle_to_entity.get(wh) {
                    if let Some(st) = states.get_mut(entity) {
                        wake_state(st);
                    }
                }
            }
        }
    }

    if let Ok((Some(poses), Some(mut colliders))) =
        ecs.sparse_sets_mut::<(&Pose, &mut ColliderState)>()
    {
        for &h in ordered_handles {
            let Some(&entity) = handle_to_entity.get(h) else {
                continue;
            };
            let (Some(pose), Some(collider)) = (poses.get(entity), colliders.get_mut(entity)) else {
                continue;
            };
            if !collider.aabb_dirty {
                continue;
            }
            collider.aabb_dirty = false;
            let world_aabb = collider.world_aabb(pose);
            if let Some(node_idx) = collider.tree_node {
                collider.tree_node = Some(bvh.update_leaf(node_idx, &world_aabb));
            } else {
                collider.tree_node = Some(bvh.insert_leaf(h, &world_aabb));
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SyncBvhBody {
    handle: BodyHandle,
    entity: Entity,
    world_aabb: Aabb,
    needs_bvh_update: bool,
    clear_dirty: bool,
}

/// Refreshes BVH leaf bounds for active bodies so `&self` spatial queries see up-to-date
/// post-NGS poses without waking sleeping neighbors.
pub(crate) fn sync_bvh_for_queries_ecs(
    ecs: &mut EcsWorld,
    handle_to_entity: &SlotMap<BodyHandle, Entity>,
    ordered_handles: &[BodyHandle],
    bvh: &mut DynamicBvh<BodyHandle>,
    thread_count: usize,
) {
    if ordered_handles.is_empty() {
        return;
    }
    let (Some(states), Some(poses), Some(colliders)) = (
        ecs.sparse_set::<BodyState>(),
        ecs.sparse_set::<Pose>(),
        ecs.sparse_set::<ColliderState>(),
    ) else {
        return;
    };

    let check_one = |&h: &BodyHandle| -> Option<SyncBvhBody> {
        let &entity = handle_to_entity.get(h)?;
        let state = states.get(entity)?;
        if state.body_type == BodyType::Static || state.is_sleeping {
            return None;
        }
        let pose = poses.get(entity)?;
        let collider = colliders.get(entity)?;
        let world_aabb = collider.world_aabb(pose);
        let contained = collider
            .tree_node
            .and_then(|node_idx| bvh.node_aabb(node_idx))
            .is_some_and(|fat| fat.contains(&world_aabb));
        let needs_bvh_update = !contained;
        let clear_dirty = collider.aabb_dirty;
        if !needs_bvh_update && !clear_dirty {
            return None;
        }
        Some(SyncBvhBody {
            handle: h,
            entity,
            world_aabb,
            needs_bvh_update,
            clear_dirty,
        })
    };

    let updates: Vec<SyncBvhBody> = if thread_count > 1 && ordered_handles.len() >= 256 {
        ordered_handles.par_iter().filter_map(check_one).collect()
    } else {
        ordered_handles.iter().filter_map(check_one).collect()
    };

    if updates.is_empty() {
        return;
    }

    if let Some(colliders_mut) = ecs.sparse_set_mut::<ColliderState>() {
        for item in updates {
            let Some(collider) = colliders_mut.get_mut(item.entity) else {
                continue;
            };
            if item.clear_dirty {
                collider.aabb_dirty = false;
            }
            if item.needs_bvh_update {
                if let Some(node_idx) = collider.tree_node {
                    collider.tree_node = Some(bvh.update_leaf(node_idx, &item.world_aabb));
                } else {
                    collider.tree_node = Some(bvh.insert_leaf(item.handle, &item.world_aabb));
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct BroadphaseBodyMeta {
    handle: BodyHandle,
    is_active_moving: bool,
    is_valid: bool,
    has_node: bool,
    filter: CollisionFilter,
    query_aabb: Aabb,
}

#[derive(Clone, Copy)]
struct ExtractedBroadphaseBody {
    meta: BroadphaseBodyMeta,
    world_aabb: Aabb,
    disp: Vec3,
    needs_bvh_update: bool,
}

#[inline]
fn resolve_dense_idx(
    other: BodyHandle,
    meta: &[BroadphaseBodyMeta],
    slot_to_dense: &[u32],
    ordered_handles: &[BodyHandle],
) -> Option<usize> {
    if !slot_to_dense.is_empty() {
        let slot_idx = (other.data().as_ffi() & 0xFFFF_FFFF) as usize;
        let &dense = slot_to_dense.get(slot_idx)?;
        if dense == u32::MAX {
            return None;
        }
        let d = dense as usize;
        if meta.get(d).is_some_and(|m| m.handle == other) {
            Some(d)
        } else {
            None
        }
    } else {
        ordered_handles.binary_search(&other).ok()
    }
}

#[inline]
fn expand_aabb_by_displacement(world_aabb: Aabb, disp: Vec3) -> Aabb {
    let mut expanded = world_aabb;
    if disp.x > 0.0 {
        expanded.max.x += disp.x;
    } else {
        expanded.min.x += disp.x;
    }
    if disp.y > 0.0 {
        expanded.max.y += disp.y;
    } else {
        expanded.min.y += disp.y;
    }
    if disp.z > 0.0 {
        expanded.max.z += disp.z;
    } else {
        expanded.min.z += disp.z;
    }
    expanded
}

#[inline]
fn query_broadphase_one(
    dense_a: usize,
    meta: &[BroadphaseBodyMeta],
    slot_to_dense: &[u32],
    ordered_handles: &[BodyHandle],
    bvh: &DynamicBvh<BodyHandle>,
    out: &mut Vec<BodyPairKey>,
) {
    let ma = &meta[dense_a];
    bvh.query_aabb(&ma.query_aabb, |other| {
        if other == ma.handle {
            return;
        }
        let Some(dense_b) = resolve_dense_idx(other, meta, slot_to_dense, ordered_handles) else {
            return;
        };
        let mb = &meta[dense_b];
        if !mb.is_valid {
            return;
        }
        // Half-pair pruning: if both bodies are active, only the smaller handle emits the pair.
        if mb.is_active_moving && ma.handle > mb.handle {
            return;
        }
        if !ma.filter.collides_with(mb.filter) {
            return;
        }
        out.push(BodyPairKey::new(ma.handle, mb.handle));
    });
}

pub(crate) fn update_broadphase_ecs(
    ecs: &mut EcsWorld,
    handle_to_entity: &SlotMap<BodyHandle, Entity>,
    ordered_handles: &[BodyHandle],
    bvh: &mut DynamicBvh<BodyHandle>,
    velocity_expansion: f32,
    thread_count: usize,
) -> Vec<BodyPairKey> {
    if ordered_handles.is_empty() {
        return Vec::new();
    }

    let max_slot_idx = ordered_handles
        .iter()
        .map(|h| (h.data().as_ffi() & 0xFFFF_FFFF) as usize)
        .max()
        .unwrap_or(0);
    let slot_to_dense = if max_slot_idx <= ordered_handles.len().saturating_mul(8).max(4096) {
        let mut table = vec![u32::MAX; max_slot_idx + 1];
        for (dense_idx, &h) in ordered_handles.iter().enumerate() {
            let slot_idx = (h.data().as_ffi() & 0xFFFF_FFFF) as usize;
            table[slot_idx] = dense_idx as u32;
        }
        table
    } else {
        Vec::new()
    };

    // Phase 1: Parallel extraction and fat-AABB containment check.
    let extracted: Vec<ExtractedBroadphaseBody> = {
        let (Some(states), Some(poses), Some(motions), Some(colliders)) = (
            ecs.sparse_set::<BodyState>(),
            ecs.sparse_set::<Pose>(),
            ecs.sparse_set::<Motion>(),
            ecs.sparse_set::<ColliderState>(),
        ) else {
            return Vec::new();
        };

        let extract_one = |&h: &BodyHandle| -> ExtractedBroadphaseBody {
            let invalid = ExtractedBroadphaseBody {
                meta: BroadphaseBodyMeta {
                    handle: h,
                    is_active_moving: false,
                    is_valid: false,
                    has_node: false,
                    filter: CollisionFilter::default(),
                    query_aabb: Aabb::default(),
                },
                world_aabb: Aabb::default(),
                disp: Vec3::ZERO,
                needs_bvh_update: false,
            };
            let Some(&entity) = handle_to_entity.get(h) else {
                return invalid;
            };
            let (Some(state), Some(pose), Some(motion), Some(collider)) = (
                states.get(entity),
                poses.get(entity),
                motions.get(entity),
                colliders.get(entity),
            ) else {
                return invalid;
            };

            let is_active_moving = state.body_type != BodyType::Static && !state.is_sleeping;
            if !is_active_moving {
                let fat = collider.tree_node.and_then(|n| bvh.node_aabb(n));
                return ExtractedBroadphaseBody {
                    meta: BroadphaseBodyMeta {
                        handle: h,
                        is_active_moving: false,
                        is_valid: true,
                        has_node: fat.is_some(),
                        filter: collider.filter,
                        query_aabb: fat.unwrap_or_default(),
                    },
                    world_aabb: Aabb::default(),
                    disp: Vec3::ZERO,
                    needs_bvh_update: false,
                };
            }

            let world_aabb = collider.world_aabb(pose);
            let disp = motion.linear_velocity * velocity_expansion;
            if let Some(node_idx) = collider.tree_node {
                if let Some(fat) = bvh.node_aabb(node_idx) {
                    if fat.contains(&world_aabb) {
                        return ExtractedBroadphaseBody {
                            meta: BroadphaseBodyMeta {
                                handle: h,
                                is_active_moving: true,
                                is_valid: true,
                                has_node: true,
                                filter: collider.filter,
                                query_aabb: fat,
                            },
                            world_aabb,
                            disp,
                            needs_bvh_update: false,
                        };
                    }
                }
            }

            ExtractedBroadphaseBody {
                meta: BroadphaseBodyMeta {
                    handle: h,
                    is_active_moving: true,
                    is_valid: true,
                    has_node: collider.tree_node.is_some(),
                    filter: collider.filter,
                    query_aabb: Aabb::default(),
                },
                world_aabb,
                disp,
                needs_bvh_update: true,
            }
        };

        if thread_count > 1 && ordered_handles.len() >= 256 {
            ordered_handles.par_iter().map(extract_one).collect()
        } else {
            ordered_handles.iter().map(extract_one).collect()
        }
    };

    // Phase 2: Sequential deterministic BVH leaf updates in `ordered_handles` order (dirty/escaped only).
    let mut any_bvh_update = false;
    let mut meta = Vec::with_capacity(extracted.len());
    for ext in &extracted {
        if ext.needs_bvh_update {
            any_bvh_update = true;
        }
        meta.push(ext.meta);
    }

    if any_bvh_update {
        if let Some(colliders) = ecs.sparse_set_mut::<ColliderState>() {
            for (i, ext) in extracted.iter().enumerate() {
                if !ext.needs_bvh_update {
                    continue;
                }
                let Some(&entity) = handle_to_entity.get(ext.meta.handle) else {
                    continue;
                };
                let Some(collider) = colliders.get_mut(entity) else {
                    continue;
                };
                let new_node = if let Some(node_idx) = collider.tree_node {
                    bvh.update_leaf_with_displacement(node_idx, &ext.world_aabb, ext.disp)
                } else {
                    let expanded = expand_aabb_by_displacement(ext.world_aabb, ext.disp);
                    bvh.insert_leaf(ext.meta.handle, &expanded)
                };
                collider.tree_node = Some(new_node);
                meta[i].has_node = true;
                meta[i].query_aabb = bvh.node_aabb(new_node).unwrap_or(ext.world_aabb);
            }
        }
    }

    let mut active_indices: Vec<u32> = Vec::with_capacity(meta.len());
    for (i, m) in meta.iter().enumerate() {
        if m.is_valid && m.is_active_moving && m.has_node {
            active_indices.push(i as u32);
        }
    }
    if active_indices.is_empty() {
        return Vec::new();
    }

    // Phase 3: Parallel read-only `&DynamicBvh::query_aabb` with half-pair pruning & deterministic sort.
    if thread_count > 1 && active_indices.len() >= 128 {
        let chunk_size = active_indices
            .len()
            .div_ceil(thread_count.max(1) * 4)
            .clamp(32, 256);
        let chunks: Vec<Vec<BodyPairKey>> = active_indices
            .par_chunks(chunk_size)
            .map(|chunk| {
                let mut local = Vec::with_capacity(chunk.len() * 4);
                for &da in chunk {
                    query_broadphase_one(
                        da as usize,
                        &meta,
                        &slot_to_dense,
                        ordered_handles,
                        bvh,
                        &mut local,
                    );
                }
                local
            })
            .collect();
        let total_len: usize = chunks.iter().map(Vec::len).sum();
        let mut pairs = Vec::with_capacity(total_len);
        for chunk in chunks {
            pairs.extend(chunk);
        }
        pairs.par_sort_unstable();
        pairs.dedup();
        pairs
    } else {
        let mut pairs = Vec::with_capacity(active_indices.len() * 4);
        for &da in &active_indices {
            query_broadphase_one(
                da as usize,
                &meta,
                &slot_to_dense,
                ordered_handles,
                bvh,
                &mut pairs,
            );
        }
        pairs.sort_unstable();
        pairs.dedup();
        pairs
    }
}

#[cfg(test)]
mod tests {
    use crate::body::BodyDesc;
    use crate::world::PhysicsWorld;
    use baryon_collision::Shape;
    use baryon_core::{BodyType, Pose};
    use glam::Vec3;

    #[test]
    fn parallel_broadphase_is_bit_identical_with_churn_and_sleep() {
        let build_world = |threads: usize| -> PhysicsWorld {
            let mut w = PhysicsWorld::new();
            let mut settings = w.settings().clone();
            settings.thread_count = threads;
            w.set_settings(settings);
            w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

            let _floor = w
                .create_body_desc(BodyDesc {
                    pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
                    shape: Shape::Box {
                        half_extents: Vec3::new(50.0, 0.5, 50.0),
                    },
                    body_type: BodyType::Static,
                    ..Default::default()
                })
                .unwrap();

            let mut to_remove = Vec::new();
            for i in 0..360 {
                let x = (i % 12) as f32 * 0.9;
                let y = 0.6 + (i / 12) as f32 * 0.95;
                let z = ((i / 3) % 4) as f32 * 0.9;
                let h = w
                    .create_body_desc(BodyDesc {
                        pose: Pose::from_position(Vec3::new(x, y, z)),
                        shape: Shape::Box {
                            half_extents: Vec3::splat(0.5),
                        },
                        linear_velocity: Vec3::new(0.1 * ((i % 3) as f32 - 1.0), -0.5, 0.0),
                        ..Default::default()
                    })
                    .unwrap();
                if i % 7 == 0 {
                    to_remove.push(h);
                }
            }
            for h in to_remove {
                w.destroy_body(h).unwrap();
            }
            for i in 0..50 {
                w.create_body_desc(BodyDesc {
                    pose: Pose::from_position(Vec3::new(i as f32 * 0.8, 2.0, 1.5)),
                    shape: Shape::Sphere { radius: 0.5 },
                    ..Default::default()
                })
                .unwrap();
            }
            w
        };

        let mut w1 = build_world(1);
        let mut w4 = build_world(4);
        for _ in 0..5 {
            w1.step(1.0 / 60.0);
            w4.step(1.0 / 60.0);
            assert_eq!(
                w1.last_step_profile().broadphase_pair_count,
                w4.last_step_profile().broadphase_pair_count
            );
        }

        let b1: Vec<_> = w1.iter_bodies().map(|(_, r)| r.clone()).collect();
        let b4: Vec<_> = w4.iter_bodies().map(|(_, r)| r.clone()).collect();
        assert_eq!(b1.len(), b4.len());
        for (r1, r4) in b1.iter().zip(b4.iter()) {
            assert_eq!(
                r1.pose.position.to_array().map(f32::to_bits),
                r4.pose.position.to_array().map(f32::to_bits)
            );
            assert_eq!(
                r1.pose.orientation.to_array().map(f32::to_bits),
                r4.pose.orientation.to_array().map(f32::to_bits)
            );
        }
    }
}
