use baryon_collision::{NarrowPhase, Shape, Simplex};
use baryon_core::{PhysicsError, Pose};
use baryon_dynamics::PhysicsWorld;
use glam::{Mat3, Vec3};

fn is_valid_normal(n: Vec3) -> bool {
    n.is_finite() && (n.length() - 1.0).abs() < 1e-2
}

#[test]
fn degenerate_and_tangent_narrowphase_cases() {
    // 1. Concentric spheres
    let sa = Shape::Sphere { radius: 1.0 };
    let sb = Shape::Sphere { radius: 0.5 };
    let simplex = NarrowPhase::gjk(&sa, &Pose::IDENTITY, &sb, &Pose::IDENTITY).unwrap();
    let info = NarrowPhase::epa(&simplex, &sa, &Pose::IDENTITY, &sb, &Pose::IDENTITY);
    assert!(info.has_collision && info.contact_point.is_finite() && is_valid_normal(info.normal));
    assert!(info.penetration > 0.0);

    // 2. Concentric boxes
    let p_box = Pose::from_position(Vec3::new(1.0, 2.0, 3.0));
    let ba = Shape::Box {
        half_extents: Vec3::ONE,
    };
    let bb = Shape::Box {
        half_extents: Vec3::splat(0.5),
    };
    let simplex = NarrowPhase::gjk(&ba, &p_box, &bb, &p_box).unwrap();
    let info = NarrowPhase::epa(&simplex, &ba, &p_box, &bb, &p_box);
    assert!(info.has_collision && info.contact_point.is_finite() && is_valid_normal(info.normal));
    assert!(info.penetration > 0.0);

    // 3. Concentric capsule and box
    let cap = Shape::Capsule {
        radius: 0.5,
        height: 1.0,
    };
    let simplex = NarrowPhase::gjk(&cap, &Pose::IDENTITY, &bb, &Pose::IDENTITY).unwrap();
    let info = NarrowPhase::epa(&simplex, &cap, &Pose::IDENTITY, &bb, &Pose::IDENTITY);
    assert!(info.has_collision && info.contact_point.is_finite() && is_valid_normal(info.normal));

    // 4. Capsule-Sphere tangent (1mm pen)
    let sph = Shape::Sphere { radius: 0.5 };
    let p_tan = Pose::from_position(Vec3::new(0.999, 0.0, 0.0));
    let simplex = NarrowPhase::gjk(&cap, &Pose::IDENTITY, &sph, &p_tan).unwrap();
    let info = NarrowPhase::epa(&simplex, &cap, &Pose::IDENTITY, &sph, &p_tan);
    assert!(info.has_collision && info.contact_point.is_finite() && is_valid_normal(info.normal));
    assert!(info.normal.x > 0.9);

    // 5. Capsule tip tangent
    let p_tip = Pose::from_position(Vec3::new(0.0, 1.499, 0.0));
    let simplex = NarrowPhase::gjk(&cap, &Pose::IDENTITY, &sph, &p_tip).unwrap();
    let info = NarrowPhase::epa(&simplex, &cap, &Pose::IDENTITY, &sph, &p_tip);
    assert!(info.has_collision && info.contact_point.is_finite() && is_valid_normal(info.normal));
    assert!(info.normal.y > 0.9);

    // 6. Hull-Box corner-to-corner
    let hull = Shape::ConvexHull {
        vertices: vec![
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(1.0, 1.0, -1.0),
            Vec3::new(-1.0, 1.0, -1.0),
            Vec3::new(-1.0, -1.0, 1.0),
            Vec3::new(1.0, -1.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(-1.0, 1.0, 1.0),
        ],
    };
    let p_corner = Pose::from_position(Vec3::splat(1.998));
    let simplex = NarrowPhase::gjk(&ba, &Pose::IDENTITY, &hull, &p_corner).unwrap();
    let info = NarrowPhase::epa(&simplex, &ba, &Pose::IDENTITY, &hull, &p_corner);
    assert!(info.has_collision && info.contact_point.is_finite() && is_valid_normal(info.normal));
    assert!(info.penetration > 0.0);

    // 7. Full step with concentric dynamic bodies: no NaNs
    let mut world = PhysicsWorld::new();
    let b1 = world.create_body(Pose::IDENTITY, ba.clone()).unwrap();
    let b2 = world.create_body(Pose::IDENTITY, bb.clone()).unwrap();
    for _ in 0..5 {
        world.step(1.0 / 60.0);
    }
    assert!(world.body_position(b1).unwrap().is_finite());
    assert!(world.body_position(b2).unwrap().is_finite());
    assert!(world.body_linear_velocity(b1).unwrap().is_finite());
    assert!(world.body_linear_velocity(b2).unwrap().is_finite());

    // 8 & 9. Simplex < 4 and coplanar simplex passed to EPA
    let mut s_small = Simplex::new();
    s_small.push_front(Vec3::X);
    s_small.push_front(Vec3::Y);
    let info = NarrowPhase::epa(
        &s_small,
        &sa,
        &Pose::IDENTITY,
        &sa,
        &Pose::from_position(Vec3::new(0.5, 0.0, 0.0)),
    );
    if info.has_collision {
        assert!(is_valid_normal(info.normal));
    }

    let mut s_flat = Simplex::new();
    s_flat.assign_points(&[
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        Vec3::new(1.0, 1.0, 0.0),
    ]);
    let info = NarrowPhase::epa(
        &s_flat,
        &sa,
        &Pose::IDENTITY,
        &sa,
        &Pose::from_position(Vec3::new(0.5, 0.0, 0.0)),
    );
    if info.has_collision {
        assert!(is_valid_normal(info.normal) && info.contact_point.is_finite());
    }

    // 10. Flat 2D hull vs box
    let flat_hull = Shape::ConvexHull {
        vertices: vec![
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(-1.0, 1.0, 0.0),
        ],
    };
    if let Some(sx) = NarrowPhase::gjk(
        &flat_hull,
        &Pose::IDENTITY,
        &ba,
        &Pose::from_position(Vec3::new(0.0, 0.0, 0.5)),
    ) {
        let info = NarrowPhase::epa(
            &sx,
            &flat_hull,
            &Pose::IDENTITY,
            &ba,
            &Pose::from_position(Vec3::new(0.0, 0.0, 0.5)),
        );
        assert!(is_valid_normal(info.normal) && info.contact_point.is_finite());
    }

    // 11 & 12. Exact tangent and coincident boxes
    if let Some(sx) = NarrowPhase::gjk(
        &sa,
        &Pose::IDENTITY,
        &sa,
        &Pose::from_position(Vec3::new(2.0, 0.0, 0.0)),
    ) {
        let info = NarrowPhase::epa(
            &sx,
            &sa,
            &Pose::IDENTITY,
            &sa,
            &Pose::from_position(Vec3::new(2.0, 0.0, 0.0)),
        );
        assert!(is_valid_normal(info.normal) && info.contact_point.is_finite());
    }
    let sx = NarrowPhase::gjk(&ba, &p_box, &ba, &p_box).unwrap();
    let info = NarrowPhase::epa(&sx, &ba, &p_box, &ba, &p_box);
    assert!(
        info.has_collision
            && is_valid_normal(info.normal)
            && info.contact_point.is_finite()
            && info.penetration > 0.0
    );
}

#[test]
fn rust_safety_errors_without_panics() {
    let mut world = PhysicsWorld::new();
    let b = world
        .create_body(Pose::IDENTITY, Shape::Sphere { radius: 0.5 })
        .unwrap();

    assert_eq!(
        world.set_body_mass(b, 0.0),
        Err(PhysicsError::InvalidValue("mass must be positive and finite"))
    );
    assert_eq!(
        world.set_body_mass(b, f32::NAN),
        Err(PhysicsError::InvalidValue("mass must be positive and finite"))
    );
    assert_eq!(
        world.set_body_local_inertia(b, Mat3::ZERO),
        Err(PhysicsError::SingularInertiaTensor)
    );
    assert_eq!(
        world.create_body(Pose::IDENTITY, Shape::Sphere { radius: -1.0 }),
        Err(PhysicsError::DegenerateGeometry)
    );
    assert_eq!(
        world.set_body_parent(b, Some(b), Vec3::ZERO, glam::Quat::IDENTITY),
        Err(PhysicsError::CycleDetected)
    );

    world.destroy_body(b).unwrap();
    assert_eq!(world.body_position(b), Err(PhysicsError::BodyNotFound));

    world.set_max_body_capacity(Some(1));
    world
        .create_body(Pose::IDENTITY, Shape::Sphere { radius: 0.5 })
        .unwrap();
    assert_eq!(
        world.create_body(Pose::IDENTITY, Shape::Sphere { radius: 0.5 }),
        Err(PhysicsError::CapacityExceeded)
    );
}
