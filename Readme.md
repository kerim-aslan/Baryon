# Baryon Physics Engine (Rust)

Baryon is a safe (`#![forbid(unsafe_code)]`), deterministic, modular **3D rigid-body physics engine and custom ECS** written in pure Rust.

---

## Workspace Structure

The workspace is organized into 6 crates with a clean, one-way dependency graph:

- **`baryon`**: Single-dependency facade crate re-exporting `core`, `collision`, `dynamics`, `ecs`, `glam`, and `baryon::prelude::*`, plus runnable examples under `baryon/examples/`.
- **`baryon-ecs`**: Zero-external-ECS, `#![forbid(unsafe_code)]` Entity Component System featuring generational `Entity` handles, tightly packed SoA `SparseSet<T>` columns, type-safe read/mutable queries with `With<T>`/`Without<T>` filters, `Resources`, double-buffered `Events<E>`, deferred `Commands`, and deterministic topological `Schedule`/`SystemStage` execution.
- **`baryon-core`**: Generation-safe `BodyHandle`/`JointHandle`/`BodyPairKey`, scale-invariant safe math helpers, `f64` SO(3) quaternion integration, `LockAxis`, 32-bit `CollisionFilter`, `SimulationSettings`, `PhysicsConstants`, and `PhysicsError`.
- **`baryon-collision`**: Modular geometry & narrowphase (`shape/`, `narrowphase/`), 10 shape types (`Sphere`, `Box`, `Capsule`, `Cylinder`, `Cone`, `ConvexHull`, `Triangle`, 8-bin SAH BVH `StaticMesh`, `Heightfield`, nested `Compound`), active-edge ghost-collision filtering, `DynamicBvh`, GJK/EPA + SAT/clipping, 5→4 area-maximizing `ContactManifold`, and conservative-advancement `raycast`/`overlap`/`sweep` queries.
- **`baryon-dynamics`**: ECS-backed `PhysicsWorld` (`world/`, `collision_system/`, `solver/`), 7 joint types (`Distance`, `Revolute`, `Fixed`, `BallSocket`, `Prismatic`, `Spring`, `ConeTwist`) with breakage events, zero-copy parallel integrator with optional `f64` RK4 gyroscopic torque, multi-core `DynamicBvh` broadphase, linear & **rotational CCD**, `ContactFilter` & `ContactModify` hooks, Post-Integration NGS + Newton-PCG + **Graph Coloring** intra-island parallel solver, grounded bottom-up sleep, and JSON-serializable `WorldSnapshot`.
- **`baryon-debugger`**: Interactive 3D visual debugger built with `eframe`/`egui` (15 built-in scenes including 1000-box dense piles, 500v500 head-on collisions, and 850 m/s supersonic CCD, live `StepProfile`, event log, and snapshot save/load).

---

## Quick Start

Add `baryon` as a single dependency:

```toml
[dependencies]
baryon = { path = "baryon" }
```

```rust
use baryon::prelude::*;

fn main() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

    world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::new(20.0, 0.5, 20.0),
            },
            body_type: BodyType::Static,
            friction: 0.6,
            ..Default::default()
        })
        .unwrap();

    let sphere = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
            shape: Shape::Sphere { radius: 0.5 },
            ..Default::default()
        })
        .unwrap();

    for _ in 0..60 {
        world.step(1.0 / 60.0);
    }

    let pos = world.body_position(sphere).unwrap();
    println!("Sphere height: {:.3} m", pos.y);
}
```

---

## Build, Test, Docs & Examples

### Lint & Static Analysis
```bash
cargo clippy --workspace --all-targets -- -D warnings
```

### Run Test Suite
```bash
cargo test --workspace
```

Core integration test suites:
- `baryon-ecs/tests/`: `entity_storage_query_tests`, `resource_event_command_schedule_tests`, `determinism_and_edge_cases_tests`
- `baryon-core/tests/`: `core_foundation_tests`
- `baryon-collision/tests/`: `collision_verification_tests`
- `baryon-dynamics/tests/`: `integrator_and_newtonian`, `contact_friction_restitution`, `joints_and_chains`, `stacking_ccd_and_sleep`, `determinism_queries_hierarchy`
- `baryon/tests/`: `facade_api`, `performance_stress` (`--release -- --ignored --nocapture`)

### Generate API Documentation
```bash
cargo doc --workspace --no-deps
```

### Run Examples
```bash
cargo run -p baryon --example basic_stacking
cargo run -p baryon --example ecs_integration
cargo run -p baryon --example contact_hooks_and_ccd
```

### Launch 3D Visual Debugger
```bash
cargo run -p baryon-debugger --release
```

Camera controls:
- **Left-drag**: Orbit
- **Right / middle-drag**: Pan
- **Scroll wheel**: Zoom

---

## License

Licensed under **GNU General Public License v3.0 (GPLv3)**. See [LICENSE](LICENSE) for details.
