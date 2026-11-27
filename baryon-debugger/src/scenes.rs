use baryon_collision::{CompoundChild, Shape, StaticMeshData};
use baryon_core::{BodyType, LockAxis, Pose};
use baryon_dynamics::{JointKind, PhysicsWorld};
use glam::{Quat, Vec3};
use std::f32::consts::FRAC_PI_4;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneKind {
    BoxStacking,
    TunnelingCcd,
    RestitutionBounce,
    HeavyChainPcg,
    JointBreakage,
    RevoluteAndPrismatic,
    SpringAndConeTwist,
    CompoundAndPrimitives,
    DzhanibekovGyro,
    StaticMeshFloor,
    TriggerSensors,
    MultiIslandStress,
    DenseBoxPile1000,
    HeadOnCollision1000,
    Ccd850Mps,
    SqueezeAndDepenetration,
}

impl SceneKind {
    pub const ALL: [Self; 16] = [
        Self::BoxStacking,
        Self::TunnelingCcd,
        Self::Ccd850Mps,
        Self::RestitutionBounce,
        Self::HeavyChainPcg,
        Self::JointBreakage,
        Self::RevoluteAndPrismatic,
        Self::SpringAndConeTwist,
        Self::CompoundAndPrimitives,
        Self::DzhanibekovGyro,
        Self::StaticMeshFloor,
        Self::TriggerSensors,
        Self::MultiIslandStress,
        Self::DenseBoxPile1000,
        Self::HeadOnCollision1000,
        Self::SqueezeAndDepenetration,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::BoxStacking => "Box Stacking Tower (n=10)",
            Self::TunnelingCcd => "High-Speed CCD Tunneling",
            Self::Ccd850Mps => "850 m/s Supersonic CCD",
            Self::RestitutionBounce => "Restitution Bounce Showcase",
            Self::HeavyChainPcg => "Heavy Chain (BallSocket PCG)",
            Self::JointBreakage => "Joint Breakage (Cantilever)",
            Self::RevoluteAndPrismatic => "Revolute Hinge & Prismatic Slider",
            Self::SpringAndConeTwist => "Spring Suspension & ConeTwist",
            Self::CompoundAndPrimitives => "Compound & Mixed Primitives",
            Self::DzhanibekovGyro => "Dzhanibekov Effect (RK4 Gyro)",
            Self::StaticMeshFloor => "StaticMesh Floor & Primitives",
            Self::TriggerSensors => "Trigger Sensors & Events",
            Self::MultiIslandStress => "Multi-Island Parallel Stress",
            Self::DenseBoxPile1000 => "Dense Box Pile (1000 Boxes)",
            Self::HeadOnCollision1000 => "Head-On Collision (500 vs 500)",
            Self::SqueezeAndDepenetration => "Squeeze & Depenetration Stress",
        }
    }

    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::BoxStacking => "10-box aligned tower testing SAT clipping, warm-starting and split-impulse stability.",
            Self::TunnelingCcd => "100 m/s sphere and 60 m/s box against thin walls verifying conservative-advancement CCD.",
            Self::Ccd850Mps => "850 m/s (~14.2m/frame!) sphere & box vs 4cm thin walls. Tip: use Step or Speed=0.10 to watch impact.",
            Self::RestitutionBounce => "Spheres dropped from 6m with restitution 0.0, 0.5, 0.8 and 1.0.",
            Self::HeavyChainPcg => "6-link BallSocket chain with a heavy 50kg wrecking ball solved via Block-Jacobi PCG.",
            Self::JointBreakage => "Cantilever Fixed joint that snaps under heavy load and drops freely.",
            Self::RevoluteAndPrismatic => "Motorized Revolute hinge and limited Prismatic slider side by side.",
            Self::SpringAndConeTwist => "Soft damped Spring mass and ConeTwist pendulum with swing/twist limits.",
            Self::CompoundAndPrimitives => "Compound dumbbell, capsule, cylinder, cone, and convex hull falling onto a floor.",
            Self::DzhanibekovGyro => "Zero-G T-handle spinning around its intermediate inertia axis (RK4 gyroscopic torque).",
            Self::StaticMeshFloor => "Triangulated SAH BVH StaticMesh terrain with rolling spheres and boxes.",
            Self::TriggerSensors => "Falling bodies passing through a trigger sensor volume, logging enter/exit events.",
            Self::MultiIslandStress => "Multiple independent box stacks showcasing multi-island solving and sleep.",
            Self::DenseBoxPile1000 => "10x10x10 dense box pile testing grounded bottom-up sleep, NGS stability, and zero center jitter.",
            Self::HeadOnCollision1000 => "500 vs 500 boxes launched head-on at +-25 m/s from a distance to stress active collisions before settling.",
            Self::SqueezeAndDepenetration => "4 squeeze rigs side-by-side: 10-box chain compression, 5-box overlap, tight static vise, and 45-deg V-funnel.",
        }
    }
}

fn add_ground(world: &mut PhysicsWorld, half_w: f32) {
    if let Ok(ground) = world.create_body(
        Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
        Shape::Box {
            half_extents: Vec3::new(half_w, 0.5, half_w),
        },
    ) {
        let _ = world.set_body_type(ground, BodyType::Static);
        let _ = world.set_body_material(ground, 0.6, 0.0);
    }
}

pub fn load_scene(world: &mut PhysicsWorld, kind: SceneKind) {
    world.clear();
    let mut settings = world.settings().clone();
    settings.enable_gyroscopic_torque = false;
    settings.enable_sleeping = true;
    world.set_settings(settings);
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

    match kind {
        SceneKind::BoxStacking => {
            add_ground(world, 15.0);
            for i in 0..10 {
                if let Ok(b) = world.create_body(
                    Pose::from_position(Vec3::new(0.0, 0.5 + i as f32, 0.0)),
                    Shape::Box {
                        half_extents: Vec3::splat(0.5),
                    },
                ) {
                    let _ = world.set_body_material(b, 0.6, 0.0);
                }
            }
        }
        SceneKind::TunnelingCcd => {
            world.set_acceleration_field(Vec3::ZERO);
            if let Ok(wall) = world.create_body(
                Pose::from_position(Vec3::new(4.0, 1.5, -1.5)),
                Shape::Box {
                    half_extents: Vec3::new(0.03, 2.0, 1.2),
                },
            ) {
                let _ = world.set_body_type(wall, BodyType::Static);
            }
            if let Ok(bullet) = world.create_body(
                Pose::from_position(Vec3::new(-4.0, 1.5, -1.5)),
                Shape::Sphere { radius: 0.2 },
            ) {
                let _ = world.set_body_ccd(bullet, true);
                let _ = world.set_body_material(bullet, 0.2, 0.6);
                let _ = world.set_body_linear_velocity(bullet, Vec3::new(80.0, 0.0, 0.0));
            }
            if let Ok(rot_wall) = world.create_body(
                Pose::new(
                    Vec3::new(4.0, 1.5, 1.8),
                    Quat::from_axis_angle(Vec3::Y, FRAC_PI_4),
                ),
                Shape::Box {
                    half_extents: Vec3::new(0.03, 2.0, 1.5),
                },
            ) {
                let _ = world.set_body_type(rot_wall, BodyType::Static);
            }
            if let Ok(box_b) = world.create_body(
                Pose::from_position(Vec3::new(-4.0, 1.5, 1.8)),
                Shape::Box {
                    half_extents: Vec3::splat(0.25),
                },
            ) {
                let _ = world.set_body_ccd(box_b, true);
                let _ = world.set_body_linear_velocity(box_b, Vec3::new(50.0, 0.0, 0.0));
            }
        }
        SceneKind::Ccd850Mps => {
            world.set_acceleration_field(Vec3::ZERO);
            // 4 cm thin straight wall at x=4, z=-2
            if let Ok(wall) = world.create_body(
                Pose::from_position(Vec3::new(4.0, 1.5, -2.0)),
                Shape::Box {
                    half_extents: Vec3::new(0.02, 2.5, 2.0),
                },
            ) {
                let _ = world.set_body_type(wall, BodyType::Static);
            }
            // Backstop wall at x=-12 so bounced sphere stays in view
            if let Ok(back_wall) = world.create_body(
                Pose::from_position(Vec3::new(-12.0, 1.5, -2.0)),
                Shape::Box {
                    half_extents: Vec3::new(0.2, 2.5, 2.5),
                },
            ) {
                let _ = world.set_body_type(back_wall, BodyType::Static);
            }
            if let Ok(bullet) = world.create_body(
                Pose::from_position(Vec3::new(-8.0, 1.5, -2.0)),
                Shape::Sphere { radius: 0.2 },
            ) {
                let _ = world.set_body_ccd(bullet, true);
                let _ = world.set_body_material(bullet, 0.2, 0.8);
                let _ = world.set_body_linear_velocity(bullet, Vec3::new(850.0, 0.0, 0.0));
            }

            // 4 cm thin 45-deg rotated wall at x=4, z=2.5
            if let Ok(rot_wall) = world.create_body(
                Pose::new(
                    Vec3::new(4.0, 1.5, 2.5),
                    Quat::from_axis_angle(Vec3::Y, FRAC_PI_4),
                ),
                Shape::Box {
                    half_extents: Vec3::new(0.02, 2.5, 3.0),
                },
            ) {
                let _ = world.set_body_type(rot_wall, BodyType::Static);
            }
            if let Ok(box_bullet) = world.create_body(
                Pose::from_position(Vec3::new(-8.0, 1.5, 2.5)),
                Shape::Box {
                    half_extents: Vec3::splat(0.25),
                },
            ) {
                let _ = world.set_body_ccd(box_bullet, true);
                let _ = world.set_body_material(box_bullet, 0.2, 0.5);
                let _ = world.set_body_linear_velocity(box_bullet, Vec3::new(850.0, 0.0, 0.0));
            }
        }
        SceneKind::RestitutionBounce => {
            add_ground(world, 15.0);
            for (idx, e) in [0.0_f32, 0.5, 0.8, 1.0].into_iter().enumerate() {
                let x = (idx as f32 - 1.5) * 2.2;
                if let Ok(ball) = world.create_body(
                    Pose::from_position(Vec3::new(x, 6.0, 0.0)),
                    Shape::Sphere { radius: 0.45 },
                ) {
                    let _ = world.set_body_material(ball, 0.0, e);
                    let _ = world.set_body_damping(ball, 0.0, 0.0);
                }
            }
        }
        SceneKind::HeavyChainPcg => {
            add_ground(world, 15.0);
            let Ok(anchor) = world.create_body(
                Pose::from_position(Vec3::new(0.0, 9.0, 0.0)),
                Shape::Box {
                    half_extents: Vec3::splat(0.25),
                },
            ) else {
                return;
            };
            let _ = world.set_body_type(anchor, BodyType::Static);
            let mut prev = anchor;
            for i in 1..=6 {
                let is_last = i == 6;
                let shape = if is_last {
                    Shape::Sphere { radius: 0.65 }
                } else {
                    Shape::Box {
                        half_extents: Vec3::new(0.45, 0.15, 0.15),
                    }
                };
                // Place wrecking ball center cleanly past link 5 without initial overlap.
                let x_pos = if is_last { i as f32 + 0.15 } else { i as f32 };
                if let Ok(link) = world.create_body(
                    Pose::from_position(Vec3::new(x_pos, 9.0, 0.0)),
                    shape,
                ) {
                    let _ = world.set_body_mass(link, if is_last { 50.0 } else { 1.0 });
                    let pivot = Vec3::new(i as f32 - 0.5, 9.0, 0.0);
                    if let Ok(jh) = world.create_ball_socket_joint(prev, link, pivot) {
                        let _ = world.set_joint_collide_connected(jh, false);
                    }
                    prev = link;
                }
            }
        }
        SceneKind::JointBreakage => {
            add_ground(world, 15.0);
            let Ok(anchor) = world.create_body(
                Pose::from_position(Vec3::new(0.0, 6.0, 0.0)),
                Shape::Box {
                    half_extents: Vec3::splat(0.3),
                },
            ) else {
                return;
            };
            let _ = world.set_body_type(anchor, BodyType::Static);
            if let Ok(beam) = world.create_body(
                Pose::from_position(Vec3::new(1.5, 6.0, 0.0)),
                Shape::Box {
                    half_extents: Vec3::new(1.0, 0.2, 0.2),
                },
            ) {
                let _ = world.set_body_mass(beam, 15.0);
                if let Ok(j) = world.create_fixed_joint(anchor, beam) {
                    let _ = world.set_joint_collide_connected(j, false);
                    let _ = world.set_joint_break_force(j, 300.0, 1e10);
                }
            }
            if let Ok(weight) = world.create_body(
                Pose::from_position(Vec3::new(2.2, 8.5, 0.0)),
                Shape::Sphere { radius: 0.45 },
            ) {
                let _ = world.set_body_mass(weight, 20.0);
            }
        }
        SceneKind::RevoluteAndPrismatic => {
            add_ground(world, 15.0);
            if let (Ok(base), Ok(arm)) = (
                world.create_body(
                    Pose::from_position(Vec3::new(-3.0, 4.0, 0.0)),
                    Shape::Box {
                        half_extents: Vec3::splat(0.25),
                    },
                ),
                world.create_body(
                    Pose::from_position(Vec3::new(-1.5, 4.0, 0.0)),
                    Shape::Box {
                        half_extents: Vec3::new(1.0, 0.15, 0.15),
                    },
                ),
            ) {
                let _ = world.set_body_type(base, BodyType::Static);
                if let Ok(j) = world.create_revolute_joint(
                    base,
                    arm,
                    Vec3::ZERO,
                    Vec3::new(-1.5, 0.0, 0.0),
                    Vec3::Z,
                    Vec3::Z,
                ) {
                    let _ = world.set_joint_collide_connected(j, false);
                    if let Ok(joint) = world.joint_mut(j) {
                        if let JointKind::Revolute {
                            enable_motor,
                            motor_speed,
                            max_motor_torque,
                            ..
                        } = &mut joint.kind
                        {
                            *enable_motor = true;
                            *motor_speed = 3.0;
                            *max_motor_torque = 40.0;
                        }
                    }
                }
            }

            if let (Ok(rail), Ok(slider)) = (
                world.create_body(
                    Pose::from_position(Vec3::new(3.0, 4.0, 0.0)),
                    Shape::Box {
                        half_extents: Vec3::new(2.0, 0.15, 0.15),
                    },
                ),
                world.create_body(
                    Pose::from_position(Vec3::new(3.0, 5.2, 0.0)),
                    Shape::Box {
                        half_extents: Vec3::splat(0.4),
                    },
                ),
            ) {
                let _ = world.set_body_type(rail, BodyType::Static);
                if let Ok(j) = world.create_prismatic_joint(
                    rail,
                    slider,
                    Vec3::new(0.0, 1.2, 0.0),
                    Vec3::ZERO,
                    Vec3::X,
                ) {
                    let _ = world.set_joint_collide_connected(j, false);
                    if let Ok(joint) = world.joint_mut(j) {
                        if let JointKind::Prismatic {
                            enable_limits,
                            lower_limit,
                            upper_limit,
                            enable_motor,
                            motor_speed,
                            max_motor_force,
                            ..
                        } = &mut joint.kind
                        {
                            *enable_limits = true;
                            *lower_limit = -1.5;
                            *upper_limit = 1.5;
                            *enable_motor = true;
                            *motor_speed = 2.0;
                            *max_motor_force = 30.0;
                        }
                    }
                }
            }
        }
        SceneKind::SpringAndConeTwist => {
            add_ground(world, 15.0);
            if let (Ok(top), Ok(bob)) = (
                world.create_body(
                    Pose::from_position(Vec3::new(-2.5, 7.0, 0.0)),
                    Shape::Box {
                        half_extents: Vec3::splat(0.25),
                    },
                ),
                world.create_body(
                    Pose::from_position(Vec3::new(-2.5, 4.0, 0.0)),
                    Shape::Sphere { radius: 0.45 },
                ),
            ) {
                let _ = world.set_body_type(top, BodyType::Static);
                let _ = world.set_body_mass(bob, 2.0);
                let _ = world.create_spring_joint(top, bob, Vec3::ZERO, Vec3::ZERO, 2.0, 80.0, 3.0);
            }

            if let (Ok(top2), Ok(pend)) = (
                world.create_body(
                    Pose::from_position(Vec3::new(2.5, 7.0, 0.0)),
                    Shape::Box {
                        half_extents: Vec3::splat(0.25),
                    },
                ),
                world.create_body(
                    Pose::from_position(Vec3::new(2.5, 5.0, 0.0)),
                    Shape::Capsule {
                        radius: 0.25,
                        height: 1.4,
                    },
                ),
            ) {
                let _ = world.set_body_type(top2, BodyType::Static);
                let _ = world.set_body_linear_velocity(pend, Vec3::new(4.0, 0.0, 2.0));
                if let Ok(j) = world.create_cone_twist_joint(
                    top2,
                    pend,
                    Vec3::ZERO,
                    Vec3::new(0.0, 2.0, 0.0),
                    Vec3::NEG_Y,
                    Vec3::NEG_Y,
                    0.6,
                    -0.4,
                    0.4,
                ) {
                    let _ = world.set_joint_collide_connected(j, false);
                }
            }
        }
        SceneKind::CompoundAndPrimitives => {
            add_ground(world, 15.0);
            let dumbbell = Shape::Compound(vec![
                CompoundChild::new(
                    Shape::Sphere { radius: 0.4 },
                    Pose::from_position(Vec3::new(-0.8, 0.0, 0.0)),
                ),
                CompoundChild::new(
                    Shape::Box {
                        half_extents: Vec3::new(0.8, 0.12, 0.12),
                    },
                    Pose::IDENTITY,
                ),
                CompoundChild::new(
                    Shape::Sphere { radius: 0.4 },
                    Pose::from_position(Vec3::new(0.8, 0.0, 0.0)),
                ),
            ]);
            let _ = world.create_body(Pose::from_position(Vec3::new(-3.0, 4.0, 0.0)), dumbbell);
            let _ = world.create_body(
                Pose::from_position(Vec3::new(-1.0, 4.5, 0.0)),
                Shape::Capsule {
                    radius: 0.35,
                    height: 1.0,
                },
            );
            let _ = world.create_body(
                Pose::from_position(Vec3::new(1.0, 4.5, 0.0)),
                Shape::Cylinder {
                    radius: 0.45,
                    half_height: 0.5,
                },
            );
            let _ = world.create_body(
                Pose::from_position(Vec3::new(3.0, 4.5, 0.0)),
                Shape::Cone {
                    radius: 0.5,
                    height: 1.2,
                },
            );
            let _ = world.create_body(
                Pose::from_position(Vec3::new(5.0, 4.5, 0.0)),
                Shape::ConvexHull {
                    vertices: vec![
                        Vec3::new(0.55, 0.0, 0.0),
                        Vec3::new(-0.55, 0.0, 0.0),
                        Vec3::new(0.0, 0.65, 0.0),
                        Vec3::new(0.0, -0.65, 0.0),
                        Vec3::new(0.0, 0.0, 0.55),
                        Vec3::new(0.0, 0.0, -0.55),
                    ],
                },
            );
        }
        SceneKind::DzhanibekovGyro => {
            world.set_acceleration_field(Vec3::ZERO);
            let mut s = world.settings().clone();
            s.enable_gyroscopic_torque = true;
            s.enable_sleeping = false;
            world.set_settings(s);

            let t_shape = Shape::Compound(vec![
                CompoundChild::new(
                    Shape::Box {
                        half_extents: Vec3::new(1.2, 0.15, 0.15),
                    },
                    Pose::IDENTITY,
                ),
                CompoundChild::new(
                    Shape::Box {
                        half_extents: Vec3::new(0.15, 0.7, 0.15),
                    },
                    Pose::from_position(Vec3::new(0.0, 0.7, 0.0)),
                ),
            ]);
            if let Ok(b) = world.create_body(Pose::from_position(Vec3::new(0.0, 3.0, 0.0)), t_shape)
            {
                let _ = world.set_body_damping(b, 0.0, 0.0);
                let _ = world.set_body_gyroscopic_torque(b, true);
                let _ = world.set_body_angular_velocity(b, Vec3::new(0.2, 12.0, 0.1));
            }
        }
        SceneKind::StaticMeshFloor => {
            let verts = vec![
                Vec3::new(-10.0, 0.0, -10.0),
                Vec3::new(10.0, 0.0, -10.0),
                Vec3::new(10.0, 0.0, 10.0),
                Vec3::new(-10.0, 0.0, 10.0),
                Vec3::new(0.0, 1.2, 0.0),
            ];
            let indices = vec![0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4];
            if let Ok(mesh) = StaticMeshData::new(&verts, &indices) {
                if let Ok(floor) = world.create_body(Pose::IDENTITY, Shape::StaticMesh(Arc::new(mesh)))
                {
                    let _ = world.set_body_type(floor, BodyType::Static);
                }
            }
            for i in 0..6 {
                let x = (i as f32 - 2.5) * 1.4;
                let _ = world.create_body(
                    Pose::from_position(Vec3::new(x, 4.5, 0.3)),
                    Shape::Sphere { radius: 0.4 },
                );
            }
        }
        SceneKind::TriggerSensors => {
            add_ground(world, 15.0);
            if let Ok(zone) = world.create_body(
                Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
                Shape::Box {
                    half_extents: Vec3::new(2.0, 1.0, 2.0),
                },
            ) {
                let _ = world.set_body_type(zone, BodyType::Static);
                let _ = world.set_body_trigger(zone, true);
            }
            for i in 0..3 {
                if let Ok(b) = world.create_body(
                    Pose::from_position(Vec3::new((i as f32 - 1.0) * 1.0, 5.0 + i as f32, 0.0)),
                    Shape::Sphere { radius: 0.4 },
                ) {
                    let _ = world.set_body_locked_axes(b, LockAxis::NONE);
                }
            }
        }
        SceneKind::MultiIslandStress => {
            add_ground(world, 25.0);
            for ix in -2..=2 {
                for iz in -1..=1 {
                    let cx = ix as f32 * 3.5;
                    let cz = iz as f32 * 3.5;
                    for h in 0..5 {
                        if let Ok(b) = world.create_body(
                            Pose::from_position(Vec3::new(cx, 0.5 + h as f32, cz)),
                            Shape::Box {
                                half_extents: Vec3::splat(0.45),
                            },
                        ) {
                            let _ = world.set_body_material(b, 0.6, 0.0);
                        }
                    }
                }
            }
        }
        SceneKind::DenseBoxPile1000 => {
            add_ground(world, 35.0);
            let spacing = 1.02_f32;
            for y in 0..10 {
                for z in 0..10 {
                    for x in 0..10 {
                        let px = (x as f32 - 4.5) * spacing;
                        let pz = (z as f32 - 4.5) * spacing;
                        let py = 0.505 + (y as f32) * 1.005;
                        if let Ok(b) = world.create_body(
                            Pose::from_position(Vec3::new(px, py, pz)),
                            Shape::Box {
                                half_extents: Vec3::splat(0.5),
                            },
                        ) {
                            let _ = world.set_body_material(b, 0.6, 0.0);
                        }
                    }
                }
            }
        }
        SceneKind::HeadOnCollision1000 => {
            let mut settings = world.settings().clone();
            settings.thread_count = 4;
            world.set_settings(settings);
            add_ground(world, 60.0);
            let spacing = 1.05_f32;
            let half_gap = 8.0_f32;
            for y in 0..10 {
                for z in 0..10 {
                    for x in 0..10 {
                        let is_left = x < 5;
                        let px = if is_left {
                            -half_gap - ((4 - x) as f32) * spacing
                        } else {
                            half_gap + ((x - 5) as f32) * spacing
                        };
                        let pz = (z as f32 - 4.5) * spacing;
                        let py = 0.55 + (y as f32) * spacing;
                        let vx = if is_left { 25.0 } else { -25.0 };
                        if let Ok(b) = world.create_body(
                            Pose::from_position(Vec3::new(px, py, pz)),
                            Shape::Box {
                                half_extents: Vec3::splat(0.5),
                            },
                        ) {
                            let _ = world.set_body_material(b, 0.6, 0.2);
                            let _ = world.set_body_linear_velocity(b, Vec3::new(vx, 0.0, 0.0));
                        }
                    }
                }
            }
        }
        SceneKind::SqueezeAndDepenetration => {
            add_ground(world, 35.0);

            // 1. Chain Compression (z = -7): 10 boxes in a row + 1 overlapping box spawned right in the center
            let z_chain = -7.0_f32;
            for i in 0..10 {
                let x = (i as f32 - 4.5) * 1.01;
                if let Ok(b) = world.create_body(
                    Pose::from_position(Vec3::new(x, 0.5, z_chain)),
                    Shape::Box {
                        half_extents: Vec3::splat(0.5),
                    },
                ) {
                    let _ = world.set_body_material(b, 0.6, 0.0);
                }
            }
            if let Ok(wedge_box) = world.create_body(
                Pose::from_position(Vec3::new(0.0, 0.5, z_chain)),
                Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
            ) {
                let _ = world.set_body_material(wedge_box, 0.6, 0.0);
            }

            // 2. Overlap Depenetration (z = -2): 5 boxes spawned heavily overlapping at the same spot
            let z_overlap = -2.0_f32;
            let offsets = [
                Vec3::new(0.0, 0.5, z_overlap),
                Vec3::new(0.15, 0.55, z_overlap + 0.05),
                Vec3::new(-0.12, 0.52, z_overlap - 0.08),
                Vec3::new(0.05, 0.60, z_overlap - 0.15),
                Vec3::new(-0.08, 0.58, z_overlap + 0.14),
            ];
            for pos in offsets {
                if let Ok(b) = world.create_body(
                    Pose::from_position(pos),
                    Shape::Box {
                        half_extents: Vec3::splat(0.5),
                    },
                ) {
                    let _ = world.set_body_material(b, 0.5, 0.0);
                }
            }

            // 3. Static Vise (z = +3): two static walls 1.90m apart squeezing two 1.0m boxes (10cm over-squeezed)
            let z_vise = 3.0_f32;
            for x in [-1.45_f32, 1.45_f32] {
                if let Ok(wall) = world.create_body(
                    Pose::from_position(Vec3::new(x, 1.5, z_vise)),
                    Shape::Box {
                        half_extents: Vec3::new(0.5, 1.5, 1.5),
                    },
                ) {
                    let _ = world.set_body_type(wall, BodyType::Static);
                    let _ = world.set_body_material(wall, 0.4, 0.0);
                }
            }
            for (x, y) in [(-0.45_f32, 0.5_f32), (0.45_f32, 0.52_f32)] {
                if let Ok(b) = world.create_body(
                    Pose::from_position(Vec3::new(x, y, z_vise)),
                    Shape::Box {
                        half_extents: Vec3::splat(0.5),
                    },
                ) {
                    let _ = world.set_body_material(b, 0.4, 0.0);
                }
            }

            // 4. 45-deg V-Funnel Wedge (z = +9): 18 boxes dropped into a tight V-shaped static chute
            let z_funnel = 9.0_f32;
            for (x, angle) in [(-2.2_f32, -FRAC_PI_4), (2.2_f32, FRAC_PI_4)] {
                if let Ok(ramp) = world.create_body(
                    Pose::new(
                        Vec3::new(x, 2.5, z_funnel),
                        Quat::from_axis_angle(Vec3::Z, angle),
                    ),
                    Shape::Box {
                        half_extents: Vec3::new(3.0, 0.25, 2.2),
                    },
                ) {
                    let _ = world.set_body_type(ramp, BodyType::Static);
                    let _ = world.set_body_material(ramp, 0.5, 0.0);
                }
            }
            for i in 0..18 {
                let row = i / 3;
                let col = i % 3;
                if let Ok(b) = world.create_body(
                    Pose::from_position(Vec3::new(
                        (col as f32 - 1.0) * 1.05,
                        3.0 + row as f32 * 1.08,
                        z_funnel + ((i % 2) as f32 - 0.5) * 0.25,
                    )),
                    Shape::Box {
                        half_extents: Vec3::splat(0.45),
                    },
                ) {
                    let _ = world.set_body_material(b, 0.5, 0.0);
                }
            }
        }
    }
}
