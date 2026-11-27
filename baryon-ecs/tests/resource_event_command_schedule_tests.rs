#![forbid(unsafe_code)]

use baryon_ecs::prelude::*;

#[derive(Debug, Clone, PartialEq)]
struct Gravity(f32);

#[derive(Debug, Clone, PartialEq)]
struct Name(&'static str);

#[derive(Debug, Clone, PartialEq)]
struct Health(i32);

#[derive(Debug, Clone, PartialEq)]
struct TraceLog(Vec<&'static str>);

#[derive(Debug, Clone, PartialEq)]
struct Ping(u32);

#[derive(Debug, Clone, PartialEq, Default)]
struct Tick;

#[test]
fn resources_crud_and_get_or_insert() {
    let mut world = World::new();
    assert!(!world.has_resource::<Gravity>());
    assert_eq!(world.insert_resource(Gravity(-9.81)), None);
    assert!(world.has_resource::<Gravity>());
    assert_eq!(world.resource::<Gravity>(), Some(&Gravity(-9.81)));

    assert_eq!(world.insert_resource(Gravity(-3.72)), Some(Gravity(-9.81)));
    if let Some(g) = world.resource_mut::<Gravity>() {
        g.0 = -1.62;
    }
    assert_eq!(world.resource::<Gravity>(), Some(&Gravity(-1.62)));
    assert_eq!(world.remove_resource::<Gravity>(), Some(Gravity(-1.62)));
    assert!(!world.has_resource::<Gravity>());

    let g = world.get_or_insert_resource_with(|| Gravity(-9.81));
    assert_eq!(g.0, -9.81);
    assert_eq!(world.resources().len(), 1);
    world.resources_mut().clear();
    assert!(world.resources().is_empty());
}

#[test]
fn events_double_buffering_cursors_early_break_and_clear() {
    let mut world = World::new();
    assert!(matches!(
        world.try_events::<Ping>(),
        Err(EcsError::UnregisteredEvent { .. })
    ));
    assert!(matches!(
        world.try_update_events::<Ping>(),
        Err(EcsError::UnregisteredEvent { .. })
    ));

    world.register_event::<Ping>();
    world.register_event::<Tick>();

    let mut c1 = EventCursor::<Ping>::new();
    let mut c2 = EventCursor::<Ping>::new();

    // Frame 0: send 3 events
    world.send_event(Ping(1));
    world.send_event(Ping(2));
    world.send_event(Ping(3));
    assert_eq!(world.events::<Ping>().unwrap().len(), 3);

    // c1 reads only 1 item and breaks early -> remaining 2 stay unread
    {
        let events = world.events::<Ping>().unwrap();
        let mut reader = EventReader::new(events, &mut c1);
        assert_eq!(reader.len(), 3);
        let first = reader.read().next().cloned();
        assert_eq!(first, Some(Ping(1)));
        assert_eq!(reader.len(), 2);
    }

    // Frame 1: update_events moves frame 0 events to `previous`
    world.update_events::<Ping>();
    world.send_event(Ping(4));
    {
        let events = world.events::<Ping>().unwrap();
        let rest_c1: Vec<u32> = c1.read(events).map(|p| p.0).collect();
        assert_eq!(rest_c1, vec![2, 3, 4]);
        let all_c2: Vec<u32> = c2.read(events).map(|p| p.0).collect();
        assert_eq!(all_c2, vec![1, 2, 3, 4]);
    }

    // Frame 2 & 3: drop frame 0, then drop frame 1
    world.update_events::<Ping>();
    assert_eq!(
        world
            .events::<Ping>()
            .unwrap()
            .iter()
            .map(|p| p.0)
            .collect::<Vec<_>>(),
        vec![4]
    );
    world.update_events::<Ping>();
    assert!(world.events::<Ping>().unwrap().is_empty());

    // Missed events clamping when cursor falls behind >2 updates
    let mut lagging = EventCursor::<Ping>::new();
    world.send_event(Ping(10));
    world.update_all_events();
    world.send_event(Ping(11));
    world.update_all_events();
    world.send_event(Ping(12));
    world.update_all_events();
    // Ping(10) and Ping(11) were dropped; Ping(12) is in previous
    {
        let events = world.events::<Ping>().unwrap();
        assert_eq!(lagging.missed_events(events), 6); // 1,2,3,4,10,11 were dropped before oldest_event_id
        let seen: Vec<u32> = lagging.read(events).map(|p| p.0).collect();
        assert_eq!(seen, vec![12]);
        assert_eq!(lagging.missed_events(events), 0);
    }

    // clear() advances previous_start so existing cursors still read subsequent events!
    if let Some(ev) = world.events_mut::<Ping>() {
        let mut w = EventWriter::new(ev);
        w.send(Ping(20));
    }
    world.clear_all_events();
    world.send_event(Ping(21));
    {
        let events = world.events::<Ping>().unwrap();
        let seen_c1: Vec<u32> = c1.read(events).map(|p| p.0).collect();
        assert_eq!(seen_c1, vec![21]);
    }
}

#[test]
fn commands_placeholder_resolution_multi_batch_and_dead_resilience() {
    let mut world = World::new();
    let existing = world.spawn();
    let doomed = world.spawn();
    world.insert(existing, Health(10)).unwrap();

    let mut cmds = Commands::new();
    let p1 = cmds.spawn();
    cmds.insert(p1, Name("alpha"));
    cmds.insert(p1, Health(100));

    let mut p2_builder = cmds.spawn_entity();
    let p2 = p2_builder.id();
    p2_builder.insert(Name("beta")).insert(Health(50)).remove::<Health>();

    let p3 = cmds.spawn();
    cmds.insert(p3, Name("gamma"));
    cmds.despawn(p3);

    cmds.entity(existing).insert(Name("existing"));
    cmds.despawn(doomed);
    cmds.insert(doomed, Health(999)); // safely ignored
    cmds.insert_resource(Gravity(-9.81));

    assert_eq!(cmds.len(), 14);
    cmds.apply(&mut world);
    assert!(cmds.is_empty());

    let r1 = cmds.resolved(p1).unwrap();
    let r2 = cmds.resolved(p2).unwrap();
    let r3 = cmds.resolved(p3).unwrap();
    assert!(world.is_alive(r1));
    assert!(world.is_alive(r2));
    assert!(!world.is_alive(r3));
    assert!(!world.is_alive(doomed));
    assert_eq!(world.get::<Name>(r1), Some(&Name("alpha")));
    assert_eq!(world.get::<Health>(r1), Some(&Health(100)));
    assert_eq!(world.get::<Name>(r2), Some(&Name("beta")));
    assert_eq!(world.get::<Health>(r2), None);
    assert_eq!(world.get::<Name>(existing), Some(&Name("existing")));
    assert_eq!(world.resource::<Gravity>(), Some(&Gravity(-9.81)));

    // Clear discards queued spawns without aliasing later batch
    let discarded = cmds.spawn();
    cmds.clear();
    let p4 = cmds.spawn();
    cmds.insert(p4, Name("delta"));
    cmds.remove_resource::<Gravity>();
    cmds.apply(&mut world);

    assert_eq!(cmds.resolved(discarded), None);
    let r4 = cmds.resolved(p4).unwrap();
    assert_eq!(world.get::<Name>(r4), Some(&Name("delta")));
    assert!(!world.has_resource::<Gravity>());
}

struct StructSystem;

impl System for StructSystem {
    fn name(&self) -> &str {
        "struct_sys"
    }

    fn run(&mut self, world: &mut World) {
        world.resource_mut::<TraceLog>().unwrap().0.push("struct_sys");
        world.resource_mut::<Commands>().unwrap().spawn_entity().insert(Health(7));
    }
}

#[test]
fn schedule_ordering_cycles_errors_and_commands_auto_flush() {
    let mut world = World::new();
    world.insert_resource(TraceLog(Vec::new()));
    world.insert_resource(Commands::new());

    let mut schedule = Schedule::new();
    schedule.add_stage("early");
    schedule.add_stage("late");

    // Duplicate edges (`a before b` and `b after a`) + tie-breaking
    schedule
        .add_system_ordered(
            "early",
            ("b", |w: &mut World| {
                w.resource_mut::<TraceLog>().unwrap().0.push("b");
            }),
            SystemOrdering::after("a"),
        )
        .unwrap();
    schedule
        .add_system_ordered("early", StructSystem, SystemOrdering::after("b"))
        .unwrap();
    schedule
        .add_system_ordered(
            "early",
            ("a", |w: &mut World| {
                w.resource_mut::<TraceLog>().unwrap().0.push("a");
            }),
            SystemOrdering::none().and_before("b"),
        )
        .unwrap();

    // Late stage observes entity spawned via Commands in early stage because of auto-flush
    schedule
        .add_system(
            "late",
            ("observer", |w: &mut World| {
                let count = w.query::<&Health>().count();
                if count == 1 {
                    w.resource_mut::<TraceLog>().unwrap().0.push("late_saw_entity");
                }
            }),
        )
        .unwrap();

    schedule.build().unwrap();
    schedule.run(&mut world).unwrap();

    assert_eq!(
        world.resource::<TraceLog>().unwrap().0,
        vec!["a", "b", "struct_sys", "late_saw_entity"]
    );

    // StageNotFound
    assert!(matches!(
        schedule.add_system("missing", |_w: &mut World| {}),
        Err(EcsError::StageNotFound(_))
    ));

    // UnknownSystem
    let mut bad_unknown = Schedule::new();
    bad_unknown.add_stage("s");
    bad_unknown
        .add_system_ordered("s", ("x", |_w: &mut World| {}), SystemOrdering::after("nope"))
        .unwrap();
    assert!(matches!(
        bad_unknown.build(),
        Err(EcsError::UnknownSystem { .. })
    ));

    // Cycle detection (2-node and self-cycle)
    let mut bad_cycle = Schedule::new();
    bad_cycle.add_stage("s");
    bad_cycle
        .add_system_ordered("s", ("x", |_w: &mut World| {}), SystemOrdering::before("y"))
        .unwrap();
    bad_cycle
        .add_system_ordered("s", ("y", |_w: &mut World| {}), SystemOrdering::before("x"))
        .unwrap();
    assert!(matches!(
        bad_cycle.build(),
        Err(EcsError::ScheduleCycle { .. })
    ));

    let mut self_cycle = Schedule::new();
    self_cycle.add_stage("s");
    self_cycle
        .add_system_ordered("s", ("x", |_w: &mut World| {}), SystemOrdering::after("x"))
        .unwrap();
    assert!(matches!(
        self_cycle.build(),
        Err(EcsError::ScheduleCycle { .. })
    ));
}
