use baryon_collision::{Shape, StaticMeshData};
use baryon_core::{BodyType, Pose};
use baryon_dynamics::PhysicsWorld;
use glam::{Quat, Vec3};
use std::f32::consts::FRAC_PI_4;
use std::sync::Arc;

#[test]
fn high_speed_bullet_vs_thin_wall() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::ZERO);

    let wall = world
        .create_body(
            Pose::from_position(Vec3::new(5.0, 0.0, 0.0)),
            Shape::Box {
                half_extents: Vec3::new(0.025, 2.0, 2.0),
            },
        )
        .unwrap();
    world.set_body_type(wall, BodyType::Static).unwrap();

    let bullet = world
        .create_body(
            Pose::from_position(Vec3::ZERO),
            Shape::Sphere { radius: 0.1 },
        )
        .unwrap();
    world.set_body_ccd(bullet, true).unwrap();
    world
        .set_body_linear_velocity(bullet, Vec3::new(100.0, 0.0, 0.0))
        .unwrap();

    for _ in 0..10 {
        world.step(1.0 / 60.0);
        let pos = world.body_position(bullet).unwrap();
        assert!(pos.x <= 5.05, "Bullet tunneled through wall: x={}", pos.x);
    }
    let final_pos = world.body_position(bullet).unwrap();
    assert!(final_pos.x <= 5.05);
}

#[test]
fn rotated_thin_wall() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::ZERO);

    let wall_pose = Pose::new(
        Vec3::new(4.0, 0.0, 0.0),
        Quat::from_axis_angle(Vec3::Y, FRAC_PI_4),
    );
    let wall = world
        .create_body(
            wall_pose,
            Shape::Box {
                half_extents: Vec3::new(0.03, 2.0, 2.0),
            },
        )
        .unwrap();
    world.set_body_type(wall, BodyType::Static).unwrap();

    let box_body = world
        .create_body(
            Pose::IDENTITY,
            Shape::Box {
                half_extents: Vec3::splat(0.15),
            },
        )
        .unwrap();
    world.set_body_ccd(box_body, true).unwrap();
    world
        .set_body_linear_velocity(box_body, Vec3::new(60.0, 0.0, 0.0))
        .unwrap();

    let wall_normal = wall_pose.orientation * Vec3::X;
    for _ in 0..10 {
        world.step(1.0 / 60.0);
        let pos = world.body_position(box_body).unwrap();
        let plane_dist = (pos - wall_pose.position).dot(wall_normal);
        assert!(
            plane_dist <= 0.3,
            "Box penetrated rotated wall: plane_dist={plane_dist}"
        );
    }
    let final_pos = world.body_position(box_body).unwrap();
    let plane_dist = (final_pos - wall_pose.position).dot(wall_normal);
    assert!(plane_dist <= 0.2, "Final plane_dist={plane_dist}");
}

#[test]
fn dynamic_head_on_collision() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::ZERO);

    let body_a = world
        .create_body(
            Pose::from_position(Vec3::new(-3.0, 0.0, 0.0)),
            Shape::Sphere { radius: 0.2 },
        )
        .unwrap();
    world.set_body_ccd(body_a, true).unwrap();
    world
        .set_body_linear_velocity(body_a, Vec3::new(50.0, 0.0, 0.0))
        .unwrap();

    let body_b = world
        .create_body(
            Pose::from_position(Vec3::new(3.0, 0.0, 0.0)),
            Shape::Sphere { radius: 0.2 },
        )
        .unwrap();
    world.set_body_ccd(body_b, true).unwrap();
    world
        .set_body_linear_velocity(body_b, Vec3::new(-50.0, 0.0, 0.0))
        .unwrap();

    for _ in 0..10 {
        world.step(1.0 / 60.0);
        let pa = world.body_position(body_a).unwrap();
        let pb = world.body_position(body_b).unwrap();
        assert!(
            pa.x <= pb.x,
            "Dynamic bodies tunneled through each other: a={} b={}",
            pa.x,
            pb.x
        );
    }
}

#[test]
fn static_mesh_floor_tunneling() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::ZERO);

    let verts = vec![
        Vec3::new(-10.0, 0.0, -10.0),
        Vec3::new(10.0, 0.0, -10.0),
        Vec3::new(10.0, 0.0, 10.0),
        Vec3::new(-10.0, 0.0, 10.0),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    let mesh = Arc::new(StaticMeshData::new(&verts, &indices).unwrap());

    let floor = world
        .create_body(Pose::IDENTITY, Shape::StaticMesh(mesh))
        .unwrap();
    world.set_body_type(floor, BodyType::Static).unwrap();

    let falling = world
        .create_body(
            Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
            Shape::Sphere { radius: 0.2 },
        )
        .unwrap();
    world.set_body_ccd(falling, true).unwrap();
    world
        .set_body_linear_velocity(falling, Vec3::new(0.0, -80.0, 0.0))
        .unwrap();

    for _ in 0..10 {
        world.step(1.0 / 60.0);
        let pos = world.body_position(falling).unwrap();
        assert!(pos.y >= -0.1, "Sphere tunneled through static mesh: y={}", pos.y);
    }
    assert!(world.body_position(falling).unwrap().y >= -0.05);
}
