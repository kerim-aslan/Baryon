use crate::body::{BodyRecord, BodyRef, ColliderState};
use crate::world::{ContactFilter, ContactFilterContext};
use baryon_collision::{Aabb, DynamicBvh, NarrowPhase, Shape};
use baryon_core::{
    integrate_quat_delta, BodyHandle, BodyPairKey, BodyState, BodyType, LockAxis, MassProps,
    Material, Motion, PhysicsConstants, Pose,
};
use baryon_ecs::{Entity, World as EcsWorld};
use glam::{Quat, Vec3};
use slotmap::SlotMap;

struct CcdUpdate {
    handle: BodyHandle,
    new_pos: Vec3,
    new_orientation: Quat,
    new_vel: Vec3,
}

#[derive(Clone, Copy)]
struct CcdBody<'a> {
    body: BodyRef<'a>,
    material: &'a Material,
}

#[inline]
fn effective_linear_velocity(motion: &Motion, locked: LockAxis) -> Vec3 {
    let mut v = motion.linear_velocity;
    if locked.contains(LockAxis::LINEAR_X) {
        v.x = 0.0;
    }
    if locked.contains(LockAxis::LINEAR_Y) {
        v.y = 0.0;
    }
    if locked.contains(LockAxis::LINEAR_Z) {
        v.z = 0.0;
    }
    v
}

#[inline]
fn effective_angular_velocity(motion: &Motion, locked: LockAxis) -> Vec3 {
    let mut w = motion.angular_velocity;
    if locked.contains(LockAxis::ANGULAR_X) {
        w.x = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Y) {
        w.y = 0.0;
    }
    if locked.contains(LockAxis::ANGULAR_Z) {
        w.z = 0.0;
    }
    w
}

#[inline]
fn rotational_max_radius(shape: &Shape, local_pose: &Pose) -> f32 {
    if matches!(shape, Shape::Sphere { .. }) && local_pose.position.length_squared() < 1e-12 {
        return 0.0;
    }
    let aabb = shape.compute_local_aabb().transform_by_pose(local_pose);
    aabb.min.abs().max(aabb.max.abs()).length()
}

#[inline]
fn is_identity_pose(p: &Pose) -> bool {
    p.position.length_squared() < 1e-12 && p.orientation.abs_diff_eq(Quat::IDENTITY, 1e-6)
}

fn flatten_compound_local<'a>(shape: &'a Shape, local_pose: Pose, out: &mut Vec<(&'a Shape, Pose)>) {
    if let Shape::Compound(children) = shape {
        for c in children {
            flatten_compound_local(&c.shape, local_pose.compose(&c.local_pose), out);
        }
    } else {
        out.push((shape, local_pose));
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_ccd_update<'a, F>(
    h: BodyHandle,
    body: CcdBody<'a>,
    get_body: F,
    bvh: &DynamicBvh<BodyHandle>,
    acceleration_field: Vec3,
    delta_time: f32,
    contact_filter: Option<&dyn ContactFilter>,
) -> Option<CcdUpdate>
where
    F: Fn(BodyHandle) -> Option<CcdBody<'a>>,
{
    if body.body.state.body_type != BodyType::Dynamic
        || !body.body.state.use_ccd
        || body.body.state.is_sleeping
        || body.body.collider.is_trigger
        || matches!(
            body.body.collider.shape,
            Shape::StaticMesh(_) | Shape::Heightfield(_)
        )
    {
        return None;
    }

    let eff_lin_a = effective_linear_velocity(body.body.motion, body.body.state.locked_axes);
    let eff_ang_a = effective_angular_velocity(body.body.motion, body.body.state.locked_axes);
    let lin_sq = eff_lin_a.length_squared();
    let ang_sq = eff_ang_a.length_squared();
    if lin_sq < 1e-8 && ang_sq < 1e-8 {
        return None;
    }

    let lin_speed_a = lin_sq.sqrt();
    let ang_speed_a = ang_sq.sqrt();
    let rot_radius_a = rotational_max_radius(&body.body.collider.shape, &Pose::IDENTITY);
    let motion_dist = (lin_speed_a + ang_speed_a * rot_radius_a) * delta_time;
    if body.body.state.ccd_motion_threshold > 0.0
        && motion_dist < body.body.state.ccd_motion_threshold
    {
        return None;
    }

    let current_aabb = body.body.collider.world_aabb(body.body.pose);
    let bounding_radius_a = current_aabb.half_extents().length();
    let min_motion = if body.body.state.ccd_motion_threshold > 0.0 {
        body.body.state.ccd_motion_threshold
    } else {
        (bounding_radius_a * 0.25).min(0.05)
    };
    if motion_dist < min_motion {
        return None;
    }

    let end_pose_a = Pose::new(
        body.body.pose.position + eff_lin_a * delta_time,
        integrate_quat_delta(body.body.pose.orientation, eff_ang_a * delta_time),
    );
    let end_aabb = body.body.collider.world_aabb(&end_pose_a);
    let theta_a = ang_speed_a * delta_time;
    let sweep_aabb = if ang_speed_a > 1e-6 && rot_radius_a > 0.0 {
        if theta_a >= std::f32::consts::FRAC_PI_2 {
            let p_min = body.body.pose.position.min(end_pose_a.position);
            let p_max = body.body.pose.position.max(end_pose_a.position);
            Aabb::new(
                p_min - Vec3::splat(rot_radius_a),
                p_max + Vec3::splat(rot_radius_a),
            )
            .merged(&current_aabb)
            .merged(&end_aabb)
        } else {
            let sagitta = rot_radius_a * (1.0 - (0.5 * theta_a).cos()) + 1e-4;
            current_aabb
                .merged(&end_aabb)
                .expanded(Vec3::splat(sagitta))
        }
    } else {
        current_aabb.merged(&end_aabb)
    };

    let mut comp_a_buf = Vec::new();
    let single_a = [(&body.body.collider.shape, Pose::IDENTITY)];
    let sub_a: &[(&Shape, Pose)] = if matches!(body.body.collider.shape, Shape::Compound(_)) {
        flatten_compound_local(&body.body.collider.shape, Pose::IDENTITY, &mut comp_a_buf);
        &comp_a_buf
    } else {
        &single_a
    };
    let mut comp_b_buf = Vec::new();

    let mut time_of_impact = delta_time;
    let mut has_collision = false;

    bvh.query_aabb(&sweep_aabb, |obstacle| {
        if obstacle == h {
            return;
        }
        let Some(obs) = get_body(obstacle) else {
            return;
        };
        if obs.body.collider.is_trigger
            || !body
                .body
                .collider
                .filter
                .collides_with(obs.body.collider.filter)
        {
            return;
        }
        if let Some(filter) = contact_filter {
            let pair = BodyPairKey::new(h, obstacle);
            let (ca, cb) = if pair.0 == h { (body, obs) } else { (obs, body) };
            let ctx = ContactFilterContext {
                body_a: pair.0,
                body_b: pair.1,
                pose_a: ca.body.pose,
                pose_b: cb.body.pose,
                motion_a: ca.body.motion,
                motion_b: cb.body.motion,
                material_a: ca.material,
                material_b: cb.material,
                collider_a: ca.body.collider,
                collider_b: cb.body.collider,
                state_a: ca.body.state,
                state_b: cb.body.state,
            };
            if !filter.should_collide(&ctx) {
                return;
            }
        }

        let (eff_lin_b, eff_ang_b) =
            if obs.body.state.body_type == BodyType::Static || obs.body.state.is_sleeping {
                (Vec3::ZERO, Vec3::ZERO)
            } else {
                (
                    effective_linear_velocity(obs.body.motion, obs.body.state.locked_axes),
                    effective_angular_velocity(obs.body.motion, obs.body.state.locked_axes),
                )
            };
        let ang_speed_b = eff_ang_b.length();
        let rel_lin = eff_lin_a - eff_lin_b;
        let rel_lin_speed = rel_lin.length();

        let mut check_convex_toi = |sa: &Shape,
                                    lp_a: &Pose,
                                    id_a: bool,
                                    r_max_a: f32,
                                    sb: &Shape,
                                    lp_b: &Pose,
                                    r_max_b: f32| {
            let max_closing = rel_lin_speed + ang_speed_a * r_max_a + ang_speed_b * r_max_b;
            if max_closing < 0.001 {
                return;
            }
            let id_b = is_identity_pose(lp_b);
            let mut current_time = 0.0_f32;
            let mut last_total_closing = max_closing;
            const MAX_CCD_ITERS: usize = 64;
            for iter in 0..MAX_CCD_ITERS {
                let body_pose_a = Pose::new(
                    body.body.pose.position + eff_lin_a * current_time,
                    integrate_quat_delta(body.body.pose.orientation, eff_ang_a * current_time),
                );
                let cur_pose_a = if id_a {
                    body_pose_a
                } else {
                    body_pose_a.compose(lp_a)
                };
                let body_pose_b = Pose::new(
                    obs.body.pose.position + eff_lin_b * current_time,
                    integrate_quat_delta(obs.body.pose.orientation, eff_ang_b * current_time),
                );
                let cur_pose_b = if id_b {
                    body_pose_b
                } else {
                    body_pose_b.compose(lp_b)
                };

                let (dist, p_a, p_b) =
                    NarrowPhase::gjk_distance(sa, &cur_pose_a, sb, &cur_pose_b);
                let target_slop = 0.5 * PhysicsConstants::LINEAR_SLOP;
                if dist <= target_slop {
                    if iter == 0 {
                        // Already touching/overlapping at t=0 (e.g. sliding on a floor): let
                        // discrete narrowphase + solver handle it without freezing sliding.
                        break;
                    }
                    // Started separated at t=0 and conservatively advanced to contact.
                    let touch_speed = last_total_closing.max(1e-3);
                    let touch_time = (current_time
                        + (dist + PhysicsConstants::LINEAR_SLOP) / touch_speed)
                        .min(delta_time);
                    if touch_time < time_of_impact {
                        time_of_impact = touch_time;
                        has_collision = true;
                    }
                    break;
                }

                let normal = baryon_core::try_normalize_vec3(p_a - p_b)
                    .unwrap_or_else(|| baryon_core::try_normalize_vec3(-rel_lin).unwrap_or(Vec3::Y));
                let lin_closing = -rel_lin.dot(normal);
                let rot_closing = eff_ang_a.cross(normal).length() * r_max_a
                    + eff_ang_b.cross(normal).length() * r_max_b;
                let total_closing = lin_closing + rot_closing;
                if total_closing <= 1e-4 {
                    break;
                }
                last_total_closing = total_closing;
                let dt_step = (dist / total_closing).max(1e-7);
                current_time += dt_step;
                if current_time >= time_of_impact {
                    break;
                }
            }
        };

        let single_b = [(&obs.body.collider.shape, Pose::IDENTITY)];
        let sub_b: &[(&Shape, Pose)] = if matches!(obs.body.collider.shape, Shape::Compound(_)) {
            comp_b_buf.clear();
            flatten_compound_local(&obs.body.collider.shape, Pose::IDENTITY, &mut comp_b_buf);
            &comp_b_buf
        } else {
            &single_b
        };

        for &(sa, ref lp_a) in sub_a {
            if matches!(sa, Shape::StaticMesh(_) | Shape::Heightfield(_)) {
                continue;
            }
            let r_max_a = rotational_max_radius(sa, lp_a);
            let id_a = is_identity_pose(lp_a);
            for &(sb, ref lp_b) in sub_b {
                match sb {
                    Shape::StaticMesh(mesh) => {
                        let obs_sub_pose = obs.body.pose.compose(lp_b);
                        let inv_obs = obs_sub_pose.try_inverse().unwrap_or(Pose::IDENTITY);
                        let mut qaabb = sweep_aabb
                            .transform_by_pose(&inv_obs)
                            .expanded(Vec3::splat(1e-3));
                        if eff_lin_b.length_squared() > 1e-8 || ang_speed_b > 1e-4 {
                            let b_rad = rotational_max_radius(sb, lp_b);
                            let margin = (eff_lin_b.length() + ang_speed_b * b_rad) * delta_time;
                            qaabb = qaabb.expanded(Vec3::splat(margin));
                        }
                        mesh.query_triangles(&qaabb, |tri| {
                            let tri_shape = Shape::Triangle(*tri);
                            let r_max_b = if ang_speed_b < 1e-4 {
                                0.0
                            } else {
                                rotational_max_radius(&tri_shape, lp_b)
                            };
                            check_convex_toi(sa, lp_a, id_a, r_max_a, &tri_shape, lp_b, r_max_b);
                        });
                    }
                    Shape::Heightfield(hf) => {
                        let obs_sub_pose = obs.body.pose.compose(lp_b);
                        let inv_obs = obs_sub_pose.try_inverse().unwrap_or(Pose::IDENTITY);
                        let mut qaabb = sweep_aabb
                            .transform_by_pose(&inv_obs)
                            .expanded(Vec3::splat(1e-3));
                        if eff_lin_b.length_squared() > 1e-8 || ang_speed_b > 1e-4 {
                            let b_rad = rotational_max_radius(sb, lp_b);
                            let margin = (eff_lin_b.length() + ang_speed_b * b_rad) * delta_time;
                            qaabb = qaabb.expanded(Vec3::splat(margin));
                        }
                        hf.query_triangles(&qaabb, |tri| {
                            let tri_shape = Shape::Triangle(*tri);
                            let r_max_b = if ang_speed_b < 1e-4 {
                                0.0
                            } else {
                                rotational_max_radius(&tri_shape, lp_b)
                            };
                            check_convex_toi(sa, lp_a, id_a, r_max_a, &tri_shape, lp_b, r_max_b);
                        });
                    }
                    _ => {
                        let r_max_b = rotational_max_radius(sb, lp_b);
                        check_convex_toi(sa, lp_a, id_a, r_max_a, sb, lp_b, r_max_b);
                    }
                }
            }
        }
    });

    if has_collision && time_of_impact < delta_time {
        let safe_time = time_of_impact.max(0.0);
        let remaining = delta_time - safe_time;
        let mut new_vel = body.body.motion.linear_velocity
            - acceleration_field * (body.body.motion.gravity_scale * remaining);
        let locked = body.body.state.locked_axes;
        if locked.contains(LockAxis::LINEAR_X) {
            new_vel.x = 0.0;
        }
        if locked.contains(LockAxis::LINEAR_Y) {
            new_vel.y = 0.0;
        }
        if locked.contains(LockAxis::LINEAR_Z) {
            new_vel.z = 0.0;
        }
        let new_pos = body.body.pose.position + new_vel * safe_time;
        let new_orientation = integrate_quat_delta(body.body.pose.orientation, eff_ang_a * safe_time);
        Some(CcdUpdate {
            handle: h,
            new_pos,
            new_orientation,
            new_vel,
        })
    } else {
        None
    }
}

/// Runs conservative-advancement CCD deterministically across all active dynamic CCD bodies.
pub fn apply_ccd_pass(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    ordered_handles: &[BodyHandle],
    bvh: &DynamicBvh<BodyHandle>,
    acceleration_field: Vec3,
    delta_time: f32,
) {
    apply_ccd_pass_with_filter(
        bodies,
        ordered_handles,
        bvh,
        acceleration_field,
        delta_time,
        None,
    );
}

/// Runs conservative-advancement CCD deterministically with an optional [`ContactFilter`].
pub fn apply_ccd_pass_with_filter(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    ordered_handles: &[BodyHandle],
    bvh: &DynamicBvh<BodyHandle>,
    acceleration_field: Vec3,
    delta_time: f32,
    contact_filter: Option<&dyn ContactFilter>,
) {
    let mut updates: Vec<CcdUpdate> = Vec::new();
    for &h in ordered_handles {
        let Some(body) = bodies.get(h) else {
            continue;
        };
        let ccd_body = CcdBody {
            body: body.as_ref(),
            material: &body.material,
        };
        if let Some(up) = compute_ccd_update(
            h,
            ccd_body,
            |obs_h| {
                bodies.get(obs_h).map(|b| CcdBody {
                    body: b.as_ref(),
                    material: &b.material,
                })
            },
            bvh,
            acceleration_field,
            delta_time,
            contact_filter,
        ) {
            updates.push(up);
        }
    }

    for up in updates {
        if let Some(body) = bodies.get_mut(up.handle) {
            body.pose.position = up.new_pos;
            body.pose.orientation = up.new_orientation;
            body.motion.linear_velocity = up.new_vel;
            body.state.ccd_integrated = true;
            body.collider.aabb_dirty = true;
            body.update_world_inertia();
        }
    }
}

pub(crate) fn apply_ccd_pass_ecs(
    ecs: &mut EcsWorld,
    handle_to_entity: &SlotMap<BodyHandle, Entity>,
    ordered_handles: &[BodyHandle],
    bvh: &DynamicBvh<BodyHandle>,
    acceleration_field: Vec3,
    delta_time: f32,
    contact_filter: Option<&dyn ContactFilter>,
) {
    let mut updates: Vec<CcdUpdate> = Vec::new();
    if let (Some(poses), Some(motions), Some(materials), Some(states), Some(colliders)) = (
        ecs.sparse_set::<Pose>(),
        ecs.sparse_set::<Motion>(),
        ecs.sparse_set::<Material>(),
        ecs.sparse_set::<BodyState>(),
        ecs.sparse_set::<ColliderState>(),
    ) {
        let get_ref = |bh: BodyHandle| -> Option<CcdBody<'_>> {
            let &entity = handle_to_entity.get(bh)?;
            Some(CcdBody {
                body: BodyRef {
                    pose: poses.get(entity)?,
                    motion: motions.get(entity)?,
                    state: states.get(entity)?,
                    collider: colliders.get(entity)?,
                },
                material: materials.get(entity)?,
            })
        };
        for &h in ordered_handles {
            let Some(body) = get_ref(h) else {
                continue;
            };
            if let Some(up) = compute_ccd_update(
                h,
                body,
                get_ref,
                bvh,
                acceleration_field,
                delta_time,
                contact_filter,
            ) {
                updates.push(up);
            }
        }
    }

    if !updates.is_empty() {
        if let Ok((
            Some(mut poses),
            Some(mut motions),
            Some(mut masses),
            Some(mut states),
            Some(mut colliders),
        )) = ecs.sparse_sets_mut::<(
            &mut Pose,
            &mut Motion,
            &mut MassProps,
            &mut BodyState,
            &mut ColliderState,
        )>() {
            for up in updates {
                let Some(&entity) = handle_to_entity.get(up.handle) else {
                    continue;
                };
                if let (Some(pose), Some(motion), Some(mass_props), Some(state), Some(collider)) = (
                    poses.get_mut(entity),
                    motions.get_mut(entity),
                    masses.get_mut(entity),
                    states.get_mut(entity),
                    colliders.get_mut(entity),
                ) {
                    pose.position = up.new_pos;
                    pose.orientation = up.new_orientation;
                    motion.linear_velocity = up.new_vel;
                    state.ccd_integrated = true;
                    collider.aabb_dirty = true;
                    mass_props.update_world_inertia(
                        pose.orientation,
                        state.body_type,
                        state.locked_axes,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::body::BodyDesc;
    use crate::world::{ContactFilter, ContactFilterContext, PhysicsWorld};
    use baryon_collision::{CompoundChild, Shape, StaticMeshData};
    use baryon_core::{BodyHandle, BodyPairKey, BodyType, Pose};
    use glam::Vec3;
    use std::sync::Arc;

    struct RejectPairFilter(BodyPairKey);
    impl ContactFilter for RejectPairFilter {
        fn should_collide(&self, ctx: &ContactFilterContext<'_>) -> bool {
            assert!(ctx.body_a <= ctx.body_b);
            BodyPairKey::new(ctx.body_a, ctx.body_b) != self.0
        }
    }

    fn run_rod_vs_wall(filter_wall: bool, ang_speed: f32) -> Vec3 {
        let mut world = PhysicsWorld::new();
        let wall = world
            .create_body_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(0.0, 0.0, 1.0)),
                shape: Shape::Box {
                    half_extents: Vec3::new(5.0, 2.0, 0.02),
                },
                body_type: BodyType::Static,
                ..Default::default()
            })
            .unwrap();

        let rod = world
            .create_body_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(0.0, 0.0, 0.0)),
                shape: Shape::Box {
                    half_extents: Vec3::new(2.0, 0.05, 0.05),
                },
                angular_velocity: Vec3::new(0.0, -ang_speed, 0.0),
                linear_damping: 0.0,
                angular_damping: 0.0,
                use_ccd: true,
                ..Default::default()
            })
            .unwrap();

        if filter_wall {
            world.set_contact_filter(Some(Box::new(RejectPairFilter(BodyPairKey::new(
                rod, wall,
            )))));
        }

        world.step(1.0 / 60.0);
        let pose = world.body_pose(rod).unwrap();
        pose.transform_point(Vec3::new(2.0, 0.0, 0.0))
    }

    #[test]
    fn rotational_ccd_prevents_tunneling_and_respects_contact_filter() {
        let tip_blocked = run_rod_vs_wall(false, 40.0);
        assert!(
            tip_blocked.z > 0.5 && tip_blocked.z < 1.05 && tip_blocked.x > 0.0,
            "rod tip tunneled or did not rotate toward wall: tip = {:?}",
            tip_blocked
        );

        let tip_filtered = run_rod_vs_wall(true, 40.0);
        assert!(
            tip_filtered.z > 1.15,
            "filtered rod should sweep freely past wall: tip = {:?}",
            tip_filtered
        );

        // Large-angle sweep (theta >= PI in a single step: 220 rad/s * 1/60 = 3.67 rad > PI).
        let tip_large_angle = run_rod_vs_wall(false, 220.0);
        assert!(
            tip_large_angle.z > 0.5 && tip_large_angle.z < 1.05 && tip_large_angle.x > 0.0,
            "large-angle rod tunneled through wall: tip = {:?}",
            tip_large_angle
        );
    }

    #[test]
    fn rotational_ccd_compound_vs_static_mesh() {
        let mut world = PhysicsWorld::new();
        let verts = [
            Vec3::new(-5.0, -2.0, 1.0),
            Vec3::new(5.0, -2.0, 1.0),
            Vec3::new(5.0, 2.0, 1.0),
            Vec3::new(-5.0, 2.0, 1.0),
        ];
        let indices = [0u32, 1, 2, 0, 2, 3];
        let mesh = Arc::new(StaticMeshData::new(&verts, &indices).unwrap());
        let _wall = world
            .create_body_desc(BodyDesc {
                pose: Pose::IDENTITY,
                shape: Shape::StaticMesh(mesh),
                body_type: BodyType::Static,
                ..Default::default()
            })
            .unwrap();

        let prop: BodyHandle = world
            .create_body_desc(BodyDesc {
                pose: Pose::IDENTITY,
                shape: Shape::Compound(vec![
                    CompoundChild {
                        local_pose: Pose::from_position(Vec3::new(1.2, 0.0, 0.0)),
                        shape: Box::new(Shape::Box {
                            half_extents: Vec3::new(0.8, 0.05, 0.05),
                        }),
                    },
                    CompoundChild {
                        local_pose: Pose::from_position(Vec3::new(-1.2, 0.0, 0.0)),
                        shape: Box::new(Shape::Box {
                            half_extents: Vec3::new(0.8, 0.05, 0.05),
                        }),
                    },
                ]),
                angular_velocity: Vec3::new(0.0, -45.0, 0.0),
                linear_damping: 0.0,
                angular_damping: 0.0,
                use_ccd: true,
                ..Default::default()
            })
            .unwrap();

        world.step(1.0 / 60.0);
        let pose = world.body_pose(prop).unwrap();
        let tip_world = pose.transform_point(Vec3::new(2.0, 0.0, 0.0));
        assert!(
            tip_world.z > 0.5 && tip_world.z < 1.05 && tip_world.x > 0.0,
            "compound propeller tunneled through mesh wall: tip = {:?}",
            tip_world
        );
    }

    #[test]
    fn spinning_cube_on_floor_not_frozen_and_ccd_flag_resets() {
        let mut world = PhysicsWorld::new();
        world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
        let _floor = world
            .create_body_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
                shape: Shape::Box {
                    half_extents: Vec3::new(10.0, 0.5, 10.0),
                },
                body_type: BodyType::Static,
                ..Default::default()
            })
            .unwrap();

        let cube = world
            .create_body_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
                shape: Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
                angular_velocity: Vec3::new(0.0, 12.0, 0.0),
                use_ccd: true,
                ..Default::default()
            })
            .unwrap();

        let initial_rot = world.body_pose(cube).unwrap().orientation;
        for _ in 0..5 {
            world.step(1.0 / 60.0);
        }
        let final_pose = world.body_pose(cube).unwrap();
        assert!(
            final_pose.orientation.angle_between(initial_rot) > 0.2,
            "spinning cube on floor should rotate freely"
        );
        let state = world
            .ecs_world()
            .get::<baryon_core::BodyState>(world.body_entity(cube).unwrap())
            .unwrap();
        assert!(!state.ccd_integrated);
    }
}
