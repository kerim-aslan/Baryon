# Baryon Physics Engine

[![Rust 2024](https://img.shields.io/badge/rust-2024-orange.svg)](https://doc.rust-lang.org/edition-guide/rust-2024/)
[![Unsafe Forbidden](https://img.shields.io/badge/unsafe-forbid-brightgreen.svg)](https://doc.rust-lang.org/nomicon/meet-safe-and-unsafe.html)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0--only-blue.svg)](LICENSE)

**English** | [Türkçe](README.tr.md)

**Baryon** is a safe (`#![forbid(unsafe_code)]`), deterministic, multi-core **3D rigid-body physics engine** written in pure Rust (`2024` edition), paired with **Observer**, a standalone 3D visual debugger and telemetry tool built on [Nimbus](https://github.com/Jixoid/Nimbus).

- **100% Safe Rust:** `#![forbid(unsafe_code)]` across the entire workspace and debugger.
- **Bit-Exact Determinism (`1T == NT`):** Graph-colored intra-island solving guarantees identical results between single-threaded and multi-threaded runs.
- **High-Precision Solver:** Post-integration Nonlinear Gauss-Seidel (NGS) position solver, Block-Jacobi PCG for heavy joint chains, warm-started SAT/clipping + GJK/EPA manifolds, and `f64` RK4 gyroscopic torque.
- **Zero-Tunneling CCD:** Linear and rotational continuous collision detection with speculative contacts and active-edge ghost-collision filtering.

---

## Visual Showcase

Rendered directly with Baryon Observer's 3D viewport (`cargo test --manifest-path observer/Cargo.toml --release -- --ignored render_showcase_screenshots`):

| Newton's Cradle (Elastic Momentum & Distance Joints) | Wrecking Ball vs Box Pyramid (BallSocket Chain + CCD) |
| :---: | :---: |
| ![Newton's Cradle](docs/assets/newtons_cradle.png) | ![Wrecking Ball vs Pyramid](docs/assets/wrecking_ball_pyramid.png) |
| **Spiral Domino Cascade** | **Dense Box Pile (Sleep & NGS Stability)** |
| ![Spiral Domino Cascade](docs/assets/spiral_domino_cascade.png) | ![Dense Box Pile](docs/assets/dense_box_pile_1000.png) |

---

## Verified Capabilities

Core physical properties verified by [`tests/showcase_accuracy.rs`](tests/showcase_accuracy.rs) and the workspace test suite:

- **Kinematic Exactness & Friction:** Semi-implicit Euler integration matches analytical free-fall kinematics, while inclined-plane static and kinetic Coulomb friction hold without unintended drift.
- **Deep Stack Stability & Sleeping:** Tall vertical box towers and dense multi-layer piles settle cleanly with grounded bottom-up sleeping and minimal sag.
- **Extreme Mass-Ratio Chains:** Block-Jacobi PCG keeps heavy multi-link `BallSocket` chains tightly constrained even under high mass ratios.
- **Continuous Collision Detection (CCD):** High-speed projectiles and rotating bodies are swept against thin walls and static meshes without tunneling.
- **Multi-Core Bit Determinism:** Single-threaded and multi-threaded simulations produce bit-identical body poses and orientations.

---

## Workspace Structure

```text
.
├── src/lib.rs                  # Top-level `baryon` facade (math, handles, collision, world)
├── crates/
│   ├── baryon_math/            # Custom Vec2/Vec3/Vec4, Quat, Mat3/Mat4, Pose, Aabb, Ray, Plane
│   ├── baryon_core/            # Generational handles, SimulationSettings, LockAxis, CollisionFilter
│   ├── baryon_collision/       # 10 shapes, SAH BVH StaticMesh, DynamicBvh, GJK/EPA, SAT, queries
│   └── baryon_dynamics/        # SoA BodyStorage, PhysicsWorld, 7 joint types, CCD, NGS + PCG solver
├── tests/                      # Root integration, boundary, scenario, and showcase accuracy tests
├── examples/                   # Runnable examples (hello_stack, joints_pendulum, queries_and_hooks)
├── xtask/                      # CI runner (license, fmt, clippy, test, doc, observer)
└── observer/                   # Standalone 3-thread 3D visual debugger (Nimbus UI + Baryon + SW 3D)
```

---

## Quick Start

Add `baryon` to your `Cargo.toml`:

```toml
[dependencies]
baryon = { path = "." }
```

```rust
use baryon::math::{Pose, Vec3};
use baryon::{BodyDesc, BodyType, PhysicsWorld, Shape};

fn main() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(10.0, 0.5, 10.0),
			},
			body_type: BodyType::Static,
			friction: 0.6,
			..Default::default()
		})
		.expect("static floor");

	let sphere = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			..Default::default()
		})
		.expect("dynamic sphere");

	for _ in 0..60 {
		world.step(1.0 / 60.0);
	}

	let view = world.body(sphere).expect("sphere alive");
	println!("Sphere height: {:.3} m", view.pose.position.y);
}
```

---

## Build, Tests & Observer

### Run Showcase & Full CI
```bash
# Showcase physical accuracy & determinism tests
cargo test --test showcase_accuracy

# Full workspace CI (SPDX headers, fmt, clippy, tests, rustdoc, and observer)
cargo xtask ci
```

### Run Examples
```bash
cargo run --example hello_stack
cargo run --example joints_pendulum
cargo run --example queries_and_hooks
```

### Launch Baryon Observer (3D Visual Debugger)
Observer runs Nimbus UI, Baryon simulation, and 3D software rasterization on three decoupled threads:

```bash
cargo run --manifest-path observer/Cargo.toml --release
```

Camera controls:
- **Left-drag:** Orbit
- **Right / middle-drag:** Pan
- **Scroll wheel:** Zoom

---

## Notes & License

- *Developed with AI assistance.*
- Licensed under **GNU General Public License v3.0 (`GPL-3.0-only`)**. See [LICENSE](LICENSE) for details.
