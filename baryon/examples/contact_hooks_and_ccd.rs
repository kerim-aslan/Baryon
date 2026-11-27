//! Demonstrates `ContactFilter`, `ContactModify`, and Rotational CCD in `baryon`.

use baryon::prelude::*;

struct IgnorePairFilter {
    a: BodyHandle,
    b: BodyHandle,
}

impl ContactFilter for IgnorePairFilter {
    fn should_collide(&self, ctx: &ContactFilterContext<'_>) -> bool {
        !((ctx.body_a == self.a && ctx.body_b == self.b)
            || (ctx.body_a == self.b && ctx.body_b == self.a))
    }
}

struct LowFrictionModify;

impl ContactModify for LowFrictionModify {
    fn modify_contacts(&self, ctx: &mut ContactModifyContext<'_>) -> bool {
        ctx.manifold.friction_override = Some(0.05);
        true
    }
}

fn main() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::ZERO);

    // 1. Rotational CCD: fast-spinning bar near a thin static wall
    let wall = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 0.0, 2.2)),
            shape: Shape::Box {
                half_extents: Vec3::new(3.0, 2.0, 0.03),
            },
            body_type: BodyType::Static,
            ..Default::default()
        })
        .unwrap();

    let bar = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::ZERO),
            shape: Shape::Box {
                half_extents: Vec3::new(2.5, 0.1, 0.1),
            },
            angular_velocity: Vec3::new(0.0, 45.0, 0.0),
            use_ccd: true,
            ..Default::default()
        })
        .unwrap();

    // 2. Ghost body filtered out by ContactFilter
    let ghost = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 0.0, 0.0)),
            shape: Shape::Sphere { radius: 0.3 },
            linear_velocity: Vec3::new(0.0, 0.0, 20.0),
            use_ccd: true,
            ..Default::default()
        })
        .unwrap();

    world.set_contact_filter(Some(Box::new(IgnorePairFilter {
        a: ghost,
        b: wall,
    })));
    world.set_contact_modify(Some(Box::new(LowFrictionModify)));

    for _ in 0..15 {
        world.step(1.0 / 60.0);
    }

    println!(
        "Spinning bar orientation={:?}, ghost z={:.2} m (passed through filtered wall)",
        world.body_orientation(bar).unwrap(),
        world.body_position(ghost).unwrap().z
    );
}
