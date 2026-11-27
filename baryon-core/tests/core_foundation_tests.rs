use baryon_core::{
    integrate_quat_delta, safe_div_vec3, try_inverse_mat3, try_normalize_quat, try_normalize_vec3,
    BodyHandle, BodyPairKey, BodyType, CollisionFilter, LockAxis, MassProps, Material,
    PhysicsConstants, Pose, SimulationSettings,
};
use glam::{Mat3, Quat, Vec3};
use slotmap::SlotMap;

#[test]
fn constants_and_settings_invariants() {
    assert_eq!(PhysicsConstants::LINEAR_SLOP, 0.005);
    assert_eq!(PhysicsConstants::POSITION_CORRECTION_FACTOR, 0.25);
    assert_eq!(PhysicsConstants::MAX_LINEAR_CORRECTION, 0.2);
    assert_eq!(PhysicsConstants::MAX_ANGULAR_CORRECTION, 0.25);
    assert_eq!(PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ, 0.0025);
    assert_eq!(PhysicsConstants::ROLLING_FRICTION_COEFFICIENT, 0.0);

    let s = SimulationSettings::default();
    assert!((s.fixed_time_step - 1.0 / 60.0).abs() < 1e-6);
    assert_eq!(s.max_speculative_distance, 2.0);
    assert_eq!(Material::default().rolling_friction, 0.0);
}

#[test]
fn safe_math_and_small_sphere_inertia_inverse() {
    assert!(try_normalize_vec3(Vec3::ZERO).is_none());
    assert!(try_normalize_vec3(Vec3::new(f32::NAN, 0.0, 0.0)).is_none());
    assert!(try_normalize_vec3(Vec3::new(f32::INFINITY, 0.0, 0.0)).is_none());

    assert!(try_normalize_quat(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)).is_none());
    assert!(try_normalize_quat(Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0)).is_none());

    assert!(safe_div_vec3(Vec3::ONE, 0.0).is_none());
    assert!(safe_div_vec3(Vec3::ONE, f32::NAN).is_none());
    assert_eq!(safe_div_vec3(Vec3::new(4.0, -6.0, 2.0), 2.0), Some(Vec3::new(2.0, -3.0, 1.0)));

    // 50 g, 5 cm sphere: I = 0.4 * 0.05 * 0.05^2 = 5e-5, det(I) = 1.25e-13.
    // Must NOT be falsely rejected as singular!
    let small_i = Mat3::from_diagonal(Vec3::splat(5e-5));
    let inv = try_inverse_mat3(small_i).expect("50g/5cm sphere inertia must invert cleanly");
    let prod = small_i * inv;
    for r in 0..3 {
        for c in 0..3 {
            let expected = if r == c { 1.0 } else { 0.0 };
            assert!((prod.col(c)[r] - expected).abs() < 1e-5);
        }
    }

    // Rank-2 singular matrix and NaN matrix must return None.
    let singular = Mat3::from_diagonal(Vec3::new(1.0, 1.0, 0.0));
    assert!(try_inverse_mat3(singular).is_none());
    let nan_mat = Mat3::from_diagonal(Vec3::new(1.0, f32::NAN, 1.0));
    assert!(try_inverse_mat3(nan_mat).is_none());
}

#[test]
fn integrate_quat_delta_and_pose_group_laws() {
    // Small angle (Taylor branch) and finite angle (sin/angle branch).
    let q0 = Quat::IDENTITY;
    let q_small = integrate_quat_delta(q0, Vec3::new(0.0, 1e-5, 0.0));
    assert!((q_small.length() - 1.0).abs() < 1e-6);
    assert!((q_small.to_axis_angle().1 - 1e-5).abs() < 1e-7);

    let q_big = integrate_quat_delta(q0, Vec3::new(0.0, 1.0, 0.0));
    assert!((q_big.length() - 1.0).abs() < 1e-6);
    assert!((q_big.to_axis_angle().1 - 1.0).abs() < 1e-5);

    let p = Pose::new(
        Vec3::new(3.0, -2.5, 1.25),
        Quat::from_euler(glam::EulerRot::YXZ, 0.7, -0.4, 1.1),
    );
    let inv = p.try_inverse().expect("valid pose inverse");
    let id = p.compose(&inv);
    assert!(id.position.length() < 1e-5);
    assert!(id.orientation.angle_between(Quat::IDENTITY) < 1e-5);

    let pt = Vec3::new(-1.2, 4.3, 0.8);
    let rt = p.inverse_transform_point(p.transform_point(pt));
    assert!((rt - pt).length() < 1e-5);
}

#[test]
fn generational_handles_32bit_filter_and_axis_locks() {
    let mut map: SlotMap<BodyHandle, i32> = SlotMap::with_key();
    let a = map.insert(1);
    let b1 = map.insert(2);
    let key1 = BodyPairKey::new(a, b1);
    map.remove(b1);
    let b2 = map.insert(3);
    let key2 = BodyPairKey::new(a, b2);
    assert_ne!(b1, b2);
    assert_ne!(key1, key2);

    let high_a = CollisionFilter {
        layer: 1 << 31,
        mask: 1 << 30,
    };
    let high_b = CollisionFilter {
        layer: 1 << 30,
        mask: 1 << 31,
    };
    assert!(high_a.collides_with(high_b));

    let mut mp = MassProps::default();
    mp.set_local_inertia(Mat3::from_diagonal(Vec3::new(2.0, 3.0, 5.0)))
        .unwrap();
    mp.update_world_inertia(
        Quat::from_rotation_z(0.6),
        BodyType::Dynamic,
        LockAxis::LOCK_2D,
    );
    // Lock2D freezes ANGULAR_X and ANGULAR_Y, leaving only ANGULAR_Z = 1/I_zz = 0.2.
    assert_eq!(mp.inverse_inertia_tensor.x_axis, Vec3::ZERO);
    assert_eq!(mp.inverse_inertia_tensor.y_axis, Vec3::ZERO);
    assert_eq!(mp.inverse_inertia_tensor.z_axis.x, 0.0);
    assert_eq!(mp.inverse_inertia_tensor.z_axis.y, 0.0);
    assert!((mp.inverse_inertia_tensor.z_axis.z - 0.2).abs() < 1e-5);

    // Off-axis rotation around Y couples local X/Z: exact constrained subspace inverse is 1/(n^T I n).
    let angle = 0.6_f32;
    mp.update_world_inertia(
        Quat::from_rotation_y(angle),
        BodyType::Dynamic,
        LockAxis::LOCK_2D,
    );
    let expected_izz = 2.0 * angle.sin().powi(2) + 5.0 * angle.cos().powi(2);
    assert_eq!(mp.inverse_inertia_tensor.x_axis, Vec3::ZERO);
    assert_eq!(mp.inverse_inertia_tensor.y_axis, Vec3::ZERO);
    assert!((mp.inverse_inertia_tensor.z_axis.z - 1.0 / expected_izz).abs() < 1e-5);
}
