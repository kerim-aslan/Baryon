# Baryon Physics Engine (Rust)

Baryon, tamamen güvenli (`#![forbid(unsafe_code)]`), deterministik ve modüler bir **Rust 3D fizik simülasyon motoru**dur.

---

## Workspace Yapısı

Proje 4 crate'ten oluşan bir Cargo Workspace olarak yapılandırılmıştır:

- **`baryon-core`**: `slotmap` tabanlı generational `BodyHandle`/`JointHandle` anahtarları, `BodyPairKey`, `glam` güvenli matematik yardımcıları, `LockAxis` (`bitflags`), 32-bit `CollisionFilter`, `SimulationSettings`, `PhysicsConstants`, `PhysicsError` (`thiserror`).
- **`baryon-collision`**: 10 geometrik şekilli `Shape` enum'ı (`Sphere`, `Box`, `Capsule`, `Cylinder`, `Cone`, `ConvexHull`, `Triangle`, 8-bin SAH BVH'li `StaticMesh`, `Heightfield`, `Compound`), `Option<u32>` indeksli `DynamicBvh`, GJK/EPA + SAT/clipping narrowphase, 5→4 alan-maksimizasyonlu `ContactManifold` + warm-start, `raycast` / `overlap` / `sweep` sorguları.
- **`baryon-dynamics`**: `PhysicsWorld`, `BodyDesc`/`BodyRecord`, 7 eklem tipi (`Distance`, `Revolute`, `Fixed`, `BallSocket`, `Prismatic`, `Spring`, `ConeTwist`) için ayrı `SlotMap<JointHandle, Joint>` deposu ve `body_to_joints` adjacency temizliği, SO(3) exp-map + opsiyonel RK4 jiroskopik tork integratörü, Union-Find tabanlı uyku/ada sistemi, `rayon` paralel deterministik Sequential Impulses + PCG çözücüsü, spekülatif temas + muhafazakâr CCD, döngü-güvenli hiyerarşi ve `serde` tabanlı `WorldSnapshot`.
- **`baryon-debugger`**: `eframe` / `egui` ile sıfırdan Rust dilinde yazılmış interaktif 3D görsel hata ayıklayıcı (12 yerleşik test sahnesi, yörünge/pan/zoom kamerası, AABB/temas/normal/hız/eklem katmanları, canlı `StepProfile` profilleyici, olay günlüğü ve snapshot kaydet/yükle).

---

## Gereksinimler

- **Rust & Cargo** (2021 edition destekleyen güncel Rust araç zinciri)

---

## Kurulum, Test ve Çalıştırma

### 1. Derleme ve Statik Analiz (Clippy)
```bash
cargo clippy --workspace --all-targets -- -D warnings
```

### 2. Otomatik Test Paketi
```bash
cargo test --workspace
```

Test paketi 7 entegrasyon test dosyasını (25 senaryo) içerir:
- `tunneling_tests` (CCD & spekülatif temas)
- `tower_stability_tests` (kule stabilitesi)
- `restitution_tests` (esneklik & sekme)
- `sleep_tests` (uyku & uyanma)
- `joint_breakage_tests` (eklem kırılması ve tüm 7 eklem tipi)
- `degenerate_narrowphase_tests` (dejenere geometri & panic-free matematik)
- `determinism_and_architecture_tests` (deterministik snapshot, paralel tutarlılık, generational handle güvenliği)

### 3. 3D Görsel Hata Ayıklayıcı (`baryon-debugger`)
```bash
cargo run -p baryon-debugger --release
```

Kamera kontrolleri:
- **Sol tık sürükle**: Orbit (döndür)
- **Sağ / orta tık sürükle**: Pan (kaydır)
- **Tekerlek**: Zoom

---

## Minimal Kullanım Örneği

```rust
use baryon_collision::Shape;
use baryon_core::{BodyType, Pose};
use baryon_dynamics::{BodyDesc, PhysicsWorld};
use glam::Vec3;

fn main() {
    let mut world = PhysicsWorld::default();

    let mut ground = BodyDesc::new(Shape::Box {
        half_extents: Vec3::new(20.0, 0.5, 20.0),
    });
    ground.body_type = BodyType::Static;
    ground.pose = Pose::from_position(Vec3::new(0.0, -0.5, 0.0));
    world.create_body(ground);

    let mut sphere = BodyDesc::new(Shape::Sphere { radius: 0.5 });
    sphere.pose = Pose::from_position(Vec3::new(0.0, 5.0, 0.0));
    let handle = world.create_body(sphere);

    for _ in 0..60 {
        world.step(1.0 / 60.0);
    }

    let pose = world.body_pose(handle).expect("body exists");
    println!("Sphere height: {:.3} m", pose.position.y);
}
```

---

## Lisans

Bu proje **GNU General Public License v3.0 (GPLv3)** ile lisanslanmıştır. Detaylar için [LICENSE](LICENSE) dosyasına bakabilirsiniz.
