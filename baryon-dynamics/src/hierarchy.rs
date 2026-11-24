use crate::body::BodyRecord;
use baryon_core::{BodyHandle, Pose};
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
        let Some(parent_pose) = bodies.get(current).map(|b| b.pose) else {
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
                    child_rec.pose = Pose::new(
                        parent_pose.transform_point(linkage.local_position),
                        parent_pose.orientation * linkage.local_orientation,
                    );
                    child_rec.collider.aabb_dirty = true;
                    child_rec.update_world_inertia();
                    queue.push_back(child);
                }
            }
        }
    }
}
