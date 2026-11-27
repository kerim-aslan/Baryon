//! Demonstrates `baryon::ecs` (entities, components, filtered queries, resources, events,
//! and scheduled systems) working alongside `PhysicsWorld`.

use baryon::ecs::prelude::*;
use baryon::prelude::*;

#[derive(Debug, Clone, Copy)]
struct TagDynamic;

#[derive(Debug, Clone, Copy)]
struct SimBody(BodyHandle);

#[derive(Debug, Clone, Copy)]
struct StepCounter(u32);

#[derive(Debug, Clone, Copy)]
struct HeightSample {
    entity: Entity,
    y: f32,
}

fn main() {
    let mut ecs = EcsWorld::new();
    let mut physics = PhysicsWorld::new();
    physics.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

    physics
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::new(10.0, 0.5, 10.0),
            },
            body_type: BodyType::Static,
            ..Default::default()
        })
        .unwrap();

    let body = physics
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 4.0, 0.0)),
            shape: Shape::Sphere { radius: 0.5 },
            ..Default::default()
        })
        .unwrap();

    let entity = ecs.spawn();
    ecs.insert(entity, SimBody(body)).unwrap();
    ecs.insert(entity, TagDynamic).unwrap();
    ecs.insert_resource(StepCounter(0));
    ecs.register_event::<HeightSample>();

    let mut schedule = Schedule::new();
    schedule.add_stage("update");
    schedule
        .add_system(
            "update",
            ("count_steps", |w: &mut EcsWorld| {
                if let Some(counter) = w.resource_mut::<StepCounter>() {
                    counter.0 += 1;
                }
            }),
        )
        .unwrap();

    let mut cursor = EventCursor::<HeightSample>::default();
    let mut last_sample = None;
    for _ in 0..60 {
        physics.step(1.0 / 60.0);
        schedule.run(&mut ecs).unwrap();

        let samples: Vec<HeightSample> = ecs
            .query_filtered::<(Entity, &SimBody), With<TagDynamic>>()
            .filter_map(|(e, sb)| {
                physics
                    .body_position(sb.0)
                    .ok()
                    .map(|p| HeightSample { entity: e, y: p.y })
            })
            .collect();
        for s in samples {
            ecs.send_event(s);
        }
        if let Some(ev) = ecs.events::<HeightSample>() {
            for s in cursor.read(ev) {
                last_sample = Some(*s);
            }
        }
        ecs.update_all_events();
    }

    let steps = ecs.resource::<StepCounter>().unwrap().0;
    let sample = last_sample.expect("at least one height sample event");
    println!(
        "Ran {steps} ECS steps; entity {:?} physics body at y={:.3} m",
        sample.entity, sample.y
    );
}
