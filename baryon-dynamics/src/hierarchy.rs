use crate::body::{BodyRecord, ColliderState};
use baryon_core::{BodyHandle, BodyState, Linkage, MassProps, Motion, Pose};
use baryon_ecs::{Entity, World as EcsWorld};
use slotmap::SlotMap;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Deterministic, cycle-safe parent-to-child world pose propagation.
pub fn step_hierarchy(bodies: &mut SlotMap<BodyHandle, BodyRecord>, ordered_handles: &[BodyHandle]) {
    let mut children_map: BTreeMap<BodyHandle, Vec<BodyHandle>> = BTreeMap::new();
    let mut roots: Vec<BodyHandle> = Vec::new();
    let mut potential_roots: BTreeSet<BodyHandle> = BTreeSet::new();

    for &h in ordered_handles {
        let Some(body) = bodies.get(h) else {
            continue;
        };
        let Some(linkage) = body.linkage else {
            continue;
        };
        if let Some(parent) = linkage.parent {
            children_map.entry(parent).or_default().push(h);
            if bodies
                .get(parent)
                .and_then(|p| p.linkage)
                .and_then(|l| l.parent)
                .is_none()
            {
                potential_roots.insert(parent);
            }
        } else {
            roots.push(h);
        }
    }

    if children_map.is_empty() {
        return;
    }

    for pr in potential_roots {
        roots.push(pr);
    }

    let mut visited: BTreeSet<BodyHandle> = BTreeSet::new();
    let mut queue: VecDeque<BodyHandle> = VecDeque::new();
    for root in roots {
        if visited.insert(root) {
            queue.push_back(root);
        }
    }

    while let Some(current) = queue.pop_front() {
        let Some((parent_pose, parent_lin_vel, parent_ang_vel)) = bodies.get(current).map(|b| {
            (
                b.pose,
                b.motion.linear_velocity,
                b.motion.angular_velocity,
            )
        }) else {
            continue;
        };
        let Some(children) = children_map.get(&current) else {
            continue;
        };
        for &child in children {
            if !visited.insert(child) {
                continue; // Guard against cycles
            }
            if let Some(child_rec) = bodies.get_mut(child) {
                if let Some(linkage) = child_rec.linkage {
                    let new_pos = parent_pose.transform_point(linkage.local_position);
                    let world_offset = new_pos - parent_pose.position;
                    child_rec.pose = Pose::new(
                        new_pos,
                        parent_pose.orientation * linkage.local_orientation,
                    );
                    child_rec.motion.linear_velocity =
                        parent_lin_vel + parent_ang_vel.cross(world_offset);
                    child_rec.motion.angular_velocity = parent_ang_vel;
                    child_rec.collider.aabb_dirty = true;
                    child_rec.update_world_inertia();
                    queue.push_back(child);
                }
            }
        }
    }
}

/// Deterministic, cycle-safe parent-to-child world pose propagation directly over ECS storage.
pub(crate) fn step_hierarchy_ecs(
    ecs: &mut EcsWorld,
    handle_to_entity: &SlotMap<BodyHandle, Entity>,
    ordered_handles: &[BodyHandle],
) {
    let (children_map, roots) = {
        let Some(linkages) = ecs.sparse_set::<Linkage>() else {
            return;
        };
        if linkages.is_empty() {
            return;
        }
        let mut children_map: BTreeMap<BodyHandle, Vec<BodyHandle>> = BTreeMap::new();
        let mut roots: Vec<BodyHandle> = Vec::new();
        let mut potential_roots: BTreeSet<BodyHandle> = BTreeSet::new();

        for &h in ordered_handles {
            let Some(&entity) = handle_to_entity.get(h) else {
                continue;
            };
            let Some(linkage) = linkages.get(entity) else {
                continue;
            };
            if let Some(parent) = linkage.parent {
                children_map.entry(parent).or_default().push(h);
                let parent_has_parent = handle_to_entity
                    .get(parent)
                    .and_then(|&pe| linkages.get(pe))
                    .and_then(|l| l.parent)
                    .is_some();
                if !parent_has_parent {
                    potential_roots.insert(parent);
                }
            } else {
                roots.push(h);
            }
        }

        if children_map.is_empty() {
            return;
        }
        for pr in potential_roots {
            roots.push(pr);
        }
        (children_map, roots)
    };

    let Ok((
        Some(linkages),
        Some(mut poses),
        Some(mut motions),
        Some(mut colliders),
        Some(mut masses),
        Some(states),
    )) = ecs.sparse_sets_mut::<(
        &Linkage,
        &mut Pose,
        &mut Motion,
        &mut ColliderState,
        &mut MassProps,
        &BodyState,
    )>()
    else {
        return;
    };

    let mut visited: BTreeSet<BodyHandle> = BTreeSet::new();
    let mut queue: VecDeque<BodyHandle> = VecDeque::new();
    for root in roots {
        if visited.insert(root) {
            queue.push_back(root);
        }
    }

    while let Some(current) = queue.pop_front() {
        let Some(&cur_ent) = handle_to_entity.get(current) else {
            continue;
        };
        let Some((parent_pose, parent_lin_vel, parent_ang_vel)) =
            poses.get(cur_ent).zip(motions.get(cur_ent)).map(|(p, m)| {
                (*p, m.linear_velocity, m.angular_velocity)
            })
        else {
            continue;
        };
        let Some(children) = children_map.get(&current) else {
            continue;
        };
        for &child in children {
            if !visited.insert(child) {
                continue; // Guard against cycles
            }
            let Some(&child_ent) = handle_to_entity.get(child) else {
                continue;
            };
            let Some(linkage) = linkages.get(child_ent).copied() else {
                continue;
            };
            if let (Some(pose), Some(motion), Some(collider), Some(mass), Some(state)) = (
                poses.get_mut(child_ent),
                motions.get_mut(child_ent),
                colliders.get_mut(child_ent),
                masses.get_mut(child_ent),
                states.get(child_ent),
            ) {
                let new_pos = parent_pose.transform_point(linkage.local_position);
                let world_offset = new_pos - parent_pose.position;
                *pose = Pose::new(
                    new_pos,
                    parent_pose.orientation * linkage.local_orientation,
                );
                motion.linear_velocity = parent_lin_vel + parent_ang_vel.cross(world_offset);
                motion.angular_velocity = parent_ang_vel;
                collider.aabb_dirty = true;
                mass.update_world_inertia(pose.orientation, state.body_type, state.locked_axes);
                queue.push_back(child);
            }
        }
    }
}

/// Deterministic, cycle-safe parent-to-child propagation for standalone ECS worlds
/// containing [`BodyHandle`] and [`Linkage`] components.
pub(crate) fn step_hierarchy_world(ecs: &mut EcsWorld) {
    let mut ordered: Vec<(BodyHandle, Entity)> = Vec::new();
    {
        let (Some(handles), Some(linkages)) =
            (ecs.sparse_set::<BodyHandle>(), ecs.sparse_set::<Linkage>())
        else {
            return;
        };
        if linkages.is_empty() {
            return;
        }
        for (&ent, &handle) in handles.entities().iter().zip(handles.as_slice().iter()) {
            ordered.push((handle, ent));
        }
    }
    ordered.sort_unstable_by_key(|(h, _)| *h);

    let mut handle_map: BTreeMap<BodyHandle, Entity> = BTreeMap::new();
    for (h, ent) in ordered {
        handle_map.insert(h, ent);
    }

    let (children_map, roots) = {
        let Some(linkages) = ecs.sparse_set::<Linkage>() else {
            return;
        };
        let mut children_map: BTreeMap<BodyHandle, Vec<BodyHandle>> = BTreeMap::new();
        let mut roots: Vec<BodyHandle> = Vec::new();
        let mut potential_roots: BTreeSet<BodyHandle> = BTreeSet::new();

        for (&h, &ent) in &handle_map {
            let Some(linkage) = linkages.get(ent) else {
                continue;
            };
            if let Some(parent) = linkage.parent {
                children_map.entry(parent).or_default().push(h);
                let parent_has_parent = handle_map
                    .get(&parent)
                    .and_then(|&pe| linkages.get(pe))
                    .and_then(|l| l.parent)
                    .is_some();
                if !parent_has_parent {
                    potential_roots.insert(parent);
                }
            } else {
                roots.push(h);
            }
        }

        if children_map.is_empty() {
            return;
        }
        for pr in potential_roots {
            roots.push(pr);
        }
        (children_map, roots)
    };

    let Ok((
        Some(linkages),
        Some(mut poses),
        Some(mut motions),
        Some(mut colliders),
        Some(mut masses),
        Some(states),
    )) = ecs.sparse_sets_mut::<(
        &Linkage,
        &mut Pose,
        &mut Motion,
        &mut ColliderState,
        &mut MassProps,
        &BodyState,
    )>()
    else {
        return;
    };

    let mut visited: BTreeSet<BodyHandle> = BTreeSet::new();
    let mut queue: VecDeque<BodyHandle> = VecDeque::new();
    for root in roots {
        if visited.insert(root) {
            queue.push_back(root);
        }
    }

    while let Some(current) = queue.pop_front() {
        let Some(&cur_ent) = handle_map.get(&current) else {
            continue;
        };
        let Some((parent_pose, parent_lin_vel, parent_ang_vel)) =
            poses.get(cur_ent).zip(motions.get(cur_ent)).map(|(p, m)| {
                (*p, m.linear_velocity, m.angular_velocity)
            })
        else {
            continue;
        };
        let Some(children) = children_map.get(&current) else {
            continue;
        };
        for &child in children {
            if !visited.insert(child) {
                continue;
            }
            let Some(&child_ent) = handle_map.get(&child) else {
                continue;
            };
            let Some(linkage) = linkages.get(child_ent).copied() else {
                continue;
            };
            if let (Some(pose), Some(motion), Some(collider), Some(mass), Some(state)) = (
                poses.get_mut(child_ent),
                motions.get_mut(child_ent),
                colliders.get_mut(child_ent),
                masses.get_mut(child_ent),
                states.get(child_ent),
            ) {
                let new_pos = parent_pose.transform_point(linkage.local_position);
                let world_offset = new_pos - parent_pose.position;
                *pose = Pose::new(
                    new_pos,
                    parent_pose.orientation * linkage.local_orientation,
                );
                motion.linear_velocity = parent_lin_vel + parent_ang_vel.cross(world_offset);
                motion.angular_velocity = parent_ang_vel;
                collider.aabb_dirty = true;
                mass.update_world_inertia(pose.orientation, state.body_type, state.locked_axes);
                queue.push_back(child);
            }
        }
    }
}
