#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use baryon_ecs::prelude::*;

#[derive(Debug, Clone, PartialEq)]
struct Pos {
    x: f32,
    y: f32,
}

#[derive(Debug, Clone, PartialEq)]
struct Vel {
    dx: f32,
    dy: f32,
}

#[derive(Debug, Clone, PartialEq)]
struct Mass(f32);

#[derive(Debug, Clone, PartialEq)]
struct TagA;

#[derive(Debug, Clone, PartialEq)]
struct TagB;

#[derive(Debug, Clone, PartialEq)]
struct C1(i32);
#[derive(Debug, Clone, PartialEq)]
struct C2(i32);
#[derive(Debug, Clone, PartialEq)]
struct C3(i32);
#[derive(Debug, Clone, PartialEq)]
struct C4(i32);
#[derive(Debug, Clone, PartialEq)]
struct C5(i32);
#[derive(Debug, Clone, PartialEq)]
struct C6(i32);
#[derive(Debug, Clone, PartialEq)]
struct C7(i32);
#[derive(Debug, Clone, PartialEq)]
struct C8(i32);

struct DropCounter(Arc<AtomicUsize>);

impl Drop for DropCounter {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn entity_spawn_despawn_generational_aba_and_clear() {
    let mut world = World::new();
    assert_eq!(world.entity_count(), 0);
    assert!(world.entities().is_empty());

    let e1 = world.spawn();
    let e2 = world.spawn();
    assert_eq!(e1.index(), 0);
    assert_eq!(e1.generation(), 1);
    assert_eq!(e2.index(), 1);
    assert_eq!(e2.generation(), 1);
    assert_eq!(format!("{e1}"), "0v1");
    assert_eq!(Entity::from_bits(e1.to_bits()), e1);
    assert_eq!(world.entity_count(), 2);
    assert!(world.is_alive(e1));
    assert!(world.is_alive(e2));

    // Double despawn & null/out-of-range despawn
    assert!(world.despawn(e1));
    assert!(!world.despawn(e1));
    assert!(!world.is_alive(e1));
    assert!(!world.despawn(Entity::from_bits(0)));
    assert!(!world.despawn(Entity::from_bits((1u64 << 32) | 999)));

    // Recycled slot increments generation, rejecting stale e1
    let e3 = world.spawn();
    assert_eq!(e3.index(), e1.index());
    assert_eq!(e3.generation(), 2);
    assert_ne!(e3, e1);
    assert!(!world.is_alive(e1));
    assert!(world.is_alive(e3));

    // World::clear increments slot generations so old handles remain invalid
    world.clear();
    assert_eq!(world.entity_count(), 0);
    assert!(!world.is_alive(e2));
    assert!(!world.is_alive(e3));

    let f1 = world.spawn();
    let f2 = world.spawn();
    assert_eq!(f1.index(), 0);
    assert_eq!(f1.generation(), 3);
    assert_eq!(f2.index(), 1);
    assert_eq!(f2.generation(), 2);
    assert!(!world.is_alive(e2));
    assert!(!world.is_alive(e3));
}

#[test]
fn sparse_set_standalone_rejects_stale_generation_and_compacts() {
    let mut alloc = EntityAllocator::new();
    let e1 = alloc.spawn();
    let e2 = alloc.spawn();
    let e3 = alloc.spawn();

    let mut set = SparseSet::new();
    assert_eq!(set.insert(e1, 10), None);
    assert_eq!(set.insert(e2, 20), None);
    assert_eq!(set.insert(e3, 30), None);
    assert_eq!(set.insert(e1, 15), Some(10));
    assert_eq!(set.len(), 3);

    // Swap-remove e1 moves e3 into slot 0
    assert_eq!(set.remove(e1), Some(15));
    assert_eq!(set.len(), 2);
    assert_eq!(set.entities(), &[e3, e2]);
    assert_eq!(set.as_slice(), &[30, 20]);

    // Recycle e1's slot with a new generation
    assert!(alloc.despawn(e1));
    let e1_reborn = alloc.spawn();
    assert_eq!(e1_reborn.index(), e1.index());
    assert_ne!(e1_reborn.generation(), e1.generation());

    assert_eq!(set.insert(e1_reborn, 100), None);
    assert!(set.has(e1_reborn));
    assert!(!set.has(e1));
    assert_eq!(set.get(e1), None);
    assert_eq!(set.get_mut(e1), None);
    assert_eq!(set.remove(e1), None);
    assert_eq!(set.get(e1_reborn), Some(&100));
}

#[test]
fn world_component_crud_despawn_drop_and_columns() {
    let mut world = World::new();
    let drops = Arc::new(AtomicUsize::new(0));

    let e1 = world.spawn();
    let e2 = world.spawn();
    let e3 = world.spawn();
    assert!(world.despawn(e3));
    assert_eq!(
        world.insert(e3, Pos { x: 0.0, y: 0.0 }),
        Err(EcsError::DeadEntity(e3))
    );

    assert_eq!(world.insert(e1, Pos { x: 1.0, y: 2.0 }), Ok(None));
    assert_eq!(world.insert(e1, Vel { dx: 3.0, dy: 4.0 }), Ok(None));
    assert!(world
        .insert(e1, DropCounter(Arc::clone(&drops)))
        .unwrap()
        .is_none());

    assert_eq!(world.insert(e2, Pos { x: 5.0, y: 6.0 }), Ok(None));
    assert_eq!(world.insert(e2, Vel { dx: 7.0, dy: 8.0 }), Ok(None));

    assert!(world.has::<Pos>(e1));
    assert_eq!(world.get::<Pos>(e1), Some(&Pos { x: 1.0, y: 2.0 }));
    if let Some(p) = world.get_mut::<Pos>(e1) {
        p.x = 10.0;
    }
    assert_eq!(world.get::<Pos>(e1), Some(&Pos { x: 10.0, y: 2.0 }));

    // Despawn drops all attached components
    assert!(world.despawn(e1));
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert!(!world.has::<Pos>(e1));
    assert_eq!(world.entities_with::<Pos>(), &[e2]);

    // column_pair_mut borrow conflict & happy path
    assert_eq!(
        world.column_pair_mut::<Pos, Pos>().unwrap_err(),
        EcsError::BorrowConflict {
            component: std::any::type_name::<Pos>(),
        }
    );
    assert!(world.column_pair_mut::<Pos, Mass>().unwrap().is_none());

    let ((pe, ps), (ve, vs)) = world.column_pair_mut::<Pos, Vel>().unwrap().unwrap();
    assert_eq!(pe, &[e2]);
    assert_eq!(ve, &[e2]);
    ps[0].x += vs[0].dx;
    vs[0].dy += 1.0;
    assert_eq!(world.get::<Pos>(e2), Some(&Pos { x: 12.0, y: 6.0 }));
    assert_eq!(world.get::<Vel>(e2), Some(&Vel { dx: 7.0, dy: 9.0 }));
}

#[test]
fn columns_mut_eight_tuple_and_conflicts() {
    let mut world = World::new();
    let e = world.spawn();
    world.insert(e, C1(1)).unwrap();
    world.insert(e, C2(2)).unwrap();
    world.insert(e, C3(3)).unwrap();
    world.insert(e, C4(4)).unwrap();
    world.insert(e, C5(5)).unwrap();
    world.insert(e, C6(6)).unwrap();
    world.insert(e, C7(7)).unwrap();
    world.insert(e, C8(8)).unwrap();

    // Shared duplicate &C1 allowed alongside mutable others
    let (s1a, s1b) = world.columns_mut::<(&C1, &C1)>().unwrap();
    assert_eq!(s1a.unwrap().1, &[C1(1)]);
    assert_eq!(s1b.unwrap().1, &[C1(1)]);

    // Conflict checks even when mixed with other types
    assert!(matches!(
        world.columns_mut::<(&C1, &mut C1)>(),
        Err(EcsError::BorrowConflict { .. })
    ));
    assert!(matches!(
        world.columns_mut::<(&mut TagA, &mut TagA)>(),
        Err(EcsError::BorrowConflict { .. })
    ));

    let (c1, c2, c3, c4, c5, c6, c7, c8) = world
        .columns_mut::<(&C1, &mut C2, &C3, &mut C4, &C5, &mut C6, &C7, &mut C8)>()
        .unwrap();
    c2.unwrap().1[0].0 += c1.unwrap().1[0].0;
    c4.unwrap().1[0].0 += c3.unwrap().1[0].0;
    c6.unwrap().1[0].0 += c5.unwrap().1[0].0;
    c8.unwrap().1[0].0 += c7.unwrap().1[0].0;

    assert_eq!(world.get::<C2>(e), Some(&C2(3)));
    assert_eq!(world.get::<C4>(e), Some(&C4(7)));
    assert_eq!(world.get::<C6>(e), Some(&C6(11)));
    assert_eq!(world.get::<C8>(e), Some(&C8(15)));
}

#[test]
fn queries_eight_tuples_filters_and_smallest_column_driving() {
    let mut world = World::new();

    // Create 20 entities with Pos, only 2 with TagA (smallest driving column)
    let mut all = Vec::new();
    for i in 0..20 {
        let e = world.spawn();
        world
            .insert(
                e,
                Pos {
                    x: i as f32,
                    y: 0.0,
                },
            )
            .unwrap();
        world.insert(e, C1(i)).unwrap();
        world.insert(e, C2(i * 2)).unwrap();
        world.insert(e, C3(i * 3)).unwrap();
        world.insert(e, C4(i * 4)).unwrap();
        world.insert(e, C5(i * 5)).unwrap();
        world.insert(e, C6(i * 6)).unwrap();
        if i == 5 || i == 12 {
            world.insert(e, TagA).unwrap();
            world.insert(e, Vel { dx: 1.0, dy: 2.0 }).unwrap();
        }
        if i == 12 {
            world.insert(e, TagB).unwrap();
        }
        all.push(e);
    }

    // 8-tuple read query
    let results: Vec<_> = world
        .query::<(Entity, &Pos, &C1, &C2, &C3, &C4, &C5, Option<&TagB>)>()
        .collect();
    assert_eq!(results.len(), 20);
    assert_eq!(results[12].0, all[12]);
    assert_eq!(results[12].7, Some(&TagB));
    assert_eq!(results[5].7, None);

    // Smallest column driving order: With<TagA> without TagB matches only all[5]
    let filtered: Vec<Entity> = world
        .query_filtered::<Entity, (With<Pos>, With<TagA>, Without<TagB>)>()
        .collect();
    assert_eq!(filtered, vec![all[5]]);

    // query_for_each & query_filtered_for_each
    let mut sum = 0.0;
    world.query_filtered_for_each::<&Pos, With<TagA>, _>(|p| sum += p.x);
    assert_eq!(sum, 17.0);

    // Mutable filtered query
    world
        .query_filtered_for_each_mut::<(&mut Pos, &Vel, Option<&mut C6>), (With<TagA>, Without<TagB>), _>(
            |(pos, vel, c6)| {
                pos.x += vel.dx;
                pos.y += vel.dy;
                if let Some(c6) = c6 {
                    c6.0 += 100;
                }
            },
        )
        .unwrap();
    assert_eq!(world.get::<Pos>(all[5]), Some(&Pos { x: 6.0, y: 2.0 }));
    assert_eq!(world.get::<C6>(all[5]), Some(&C6(130)));
    assert_eq!(world.get::<Pos>(all[12]), Some(&Pos { x: 12.0, y: 0.0 }));

    // single_mut iterator
    for (ent, m) in world.query_single_mut::<C1>() {
        if ent == all[0] {
            m.0 = 999;
        }
    }
    assert_eq!(world.get::<C1>(all[0]), Some(&C1(999)));
    assert_eq!(world.query_single_mut::<Mass>().count(), 0);
}

#[test]
fn query_borrow_conflicts_and_filter_interactions() {
    let mut world = World::new();
    let e = world.spawn();
    world.insert(e, Pos { x: 1.0, y: 2.0 }).unwrap();

    // Direct conflicts
    assert!(matches!(
        world.query_for_each_mut::<(&mut Pos, &mut Pos), _>(|_| {}),
        Err(EcsError::BorrowConflict { .. })
    ));
    assert!(matches!(
        world.query_for_each_mut::<(&Pos, &mut Pos), _>(|_| {}),
        Err(EcsError::BorrowConflict { .. })
    ));
    assert!(matches!(
        world.query_for_each_mut::<(Option<&mut Pos>, &Pos), _>(|_| {}),
        Err(EcsError::BorrowConflict { .. })
    ));

    // Even when column does not exist yet
    assert!(matches!(
        world.query_for_each_mut::<(&mut Mass, &mut Mass), _>(|_| {}),
        Err(EcsError::BorrowConflict { .. })
    ));

    // Option<&mut T> conflicting with With<T> / Without<T>
    assert!(matches!(
        world.query_filtered_for_each_mut::<Option<&mut Pos>, With<Pos>, _>(|_| {}),
        Err(EcsError::BorrowConflict { .. })
    ));
    assert!(matches!(
        world.query_filtered_for_each_mut::<Option<&mut Pos>, Without<Pos>, _>(|_| {}),
        Err(EcsError::BorrowConflict { .. })
    ));

    // Required &mut T with With<T> is valid (non-conflicting); with Without<T> yields 0 matches
    let mut hits = 0usize;
    world
        .query_filtered_for_each_mut::<&mut Pos, With<Pos>, _>(|p| {
            p.x += 1.0;
            hits += 1;
        })
        .unwrap();
    assert_eq!(hits, 1);
    assert_eq!(world.get::<Pos>(e), Some(&Pos { x: 2.0, y: 2.0 }));

    let mut without_hits = 0usize;
    world
        .query_filtered_for_each_mut::<&mut Pos, Without<Pos>, _>(|_| {
            without_hits += 1;
        })
        .unwrap();
    assert_eq!(without_hits, 0);

    // Invalid query conflict + Without<Pos> still reports BorrowConflict
    assert!(matches!(
        world.query_filtered_for_each_mut::<(&mut Pos, &mut Pos), Without<Pos>, _>(|_| {}),
        Err(EcsError::BorrowConflict { .. })
    ));
}
