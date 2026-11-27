#![forbid(unsafe_code)]

use baryon_ecs::prelude::*;

#[derive(Debug, Clone, PartialEq)]
struct BodyPos([f32; 3]);

#[derive(Debug, Clone, PartialEq)]
struct BodyVel([f32; 3]);

#[derive(Debug, Clone, PartialEq)]
struct StepCount(u32);

#[derive(Debug, Clone, PartialEq)]
struct Collided(Entity, Entity);

fn assert_send_sync<T: Send + Sync>() {}

struct SimSnapshot {
    entities: Vec<u64>,
    rows: Vec<(u64, [f32; 3], [f32; 3])>,
    events: Vec<(u64, u64)>,
    steps: u32,
}

fn run_simulation_scenario() -> SimSnapshot {
    let mut world = World::new();
    world.insert_resource(StepCount(0));
    world.insert_resource(Commands::new());
    world.register_event::<Collided>();

    let mut initial_entities = Vec::new();
    for i in 0..16u32 {
        let e = world.spawn();
        world
            .insert(e, BodyPos([i as f32 * 0.5, 1.0, -(i as f32)]))
            .unwrap();
        world
            .insert(e, BodyVel([0.25, -0.5 + (i % 3) as f32, 0.125]))
            .unwrap();
        initial_entities.push(e);
    }

    // Despawn every 3rd entity to exercise SparseSet swap-remove & generational recycling
    for (idx, &e) in initial_entities.iter().enumerate() {
        if idx % 3 == 0 {
            assert!(world.despawn(e));
        }
    }

    let mut schedule = Schedule::new();
    schedule.add_stage("spawn_cmd");
    schedule.add_stage("integrate");
    schedule.add_stage("events");

    schedule
        .add_system(
            "spawn_cmd",
            ("spawner", |w: &mut World| {
                let step = w.resource::<StepCount>().unwrap().0;
                if step < 3 {
                    let cmds = w.resource_mut::<Commands>().unwrap();
                    let p = cmds.spawn();
                    cmds.insert(p, BodyPos([step as f32, 2.0, 3.0]));
                    cmds.insert(p, BodyVel([1.0, 0.0, -1.0]));
                }
            }),
        )
        .unwrap();

    schedule
        .add_system(
            "integrate",
            ("integrator", |w: &mut World| {
                w.query_for_each_mut::<(&mut BodyPos, &BodyVel), _>(|(pos, vel)| {
                    for k in 0..3 {
                        pos.0[k] += vel.0[k] * 0.016;
                    }
                })
                .unwrap();
            }),
        )
        .unwrap();

    schedule
        .add_system_ordered(
            "events",
            ("emitter", |w: &mut World| {
                let ents = w.entities().to_vec();
                if ents.len() >= 2 {
                    w.send_event(Collided(ents[0], ents[1]));
                }
                w.resource_mut::<StepCount>().unwrap().0 += 1;
            }),
            SystemOrdering::before("advance_events"),
        )
        .unwrap();

    schedule
        .add_system(
            "events",
            ("advance_events", |w: &mut World| {
                w.update_all_events();
            }),
        )
        .unwrap();

    for _ in 0..5 {
        schedule.run(&mut world).unwrap();
    }

    let entities_bits = world.entities().iter().map(|e| e.to_bits()).collect();
    let rows = world
        .query::<(Entity, &BodyPos, &BodyVel)>()
        .map(|(e, p, v)| (e.to_bits(), p.0, v.0))
        .collect();
    let evs = world
        .events::<Collided>()
        .unwrap()
        .iter()
        .map(|c| (c.0.to_bits(), c.1.to_bits()))
        .collect();
    let steps = world.resource::<StepCount>().unwrap().0;

    SimSnapshot {
        entities: entities_bits,
        rows,
        events: evs,
        steps,
    }
}

#[test]
fn world_is_send_sync_and_bit_identical_across_independent_runs() {
    assert_send_sync::<World>();
    assert_send_sync::<Commands>();
    assert_send_sync::<Schedule>();
    assert_send_sync::<Events<Collided>>();

    let run_a = run_simulation_scenario();
    let run_b = run_simulation_scenario();

    assert_eq!(run_a.entities, run_b.entities);
    assert_eq!(run_a.steps, run_b.steps);
    assert_eq!(run_a.events, run_b.events);
    assert_eq!(run_a.rows.len(), run_b.rows.len());

    for (a, b) in run_a.rows.iter().zip(run_b.rows.iter()) {
        assert_eq!(a.0, b.0);
        for k in 0..3 {
            assert_eq!(a.1[k].to_bits(), b.1[k].to_bits());
            assert_eq!(a.2[k].to_bits(), b.2[k].to_bits());
        }
    }
}

#[test]
fn schedule_auto_flush_can_be_disabled() {
    let mut world = World::new();
    world.insert_resource(Commands::new());

    let mut schedule = Schedule::new();
    schedule.set_auto_flush_commands(false);
    schedule.add_stage("s1");
    schedule.add_stage("s2");

    schedule
        .add_system("s1", |w: &mut World| {
            w.resource_mut::<Commands>().unwrap().spawn();
        })
        .unwrap();
    schedule
        .add_system("s2", |w: &mut World| {
            assert_eq!(w.entity_count(), 0);
        })
        .unwrap();

    schedule.run(&mut world).unwrap();
    assert_eq!(world.entity_count(), 0);

    let mut cmds = world.remove_resource::<Commands>().unwrap();
    cmds.apply(&mut world);
    assert_eq!(world.entity_count(), 1);
}
