# Baryon Fizik Motoru

[![Rust 2024](https://img.shields.io/badge/rust-2024-orange.svg)](https://doc.rust-lang.org/edition-guide/rust-2024/)
[![Unsafe Forbidden](https://img.shields.io/badge/unsafe-forbid-brightgreen.svg)](https://doc.rust-lang.org/nomicon/meet-safe-and-unsafe.html)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0--only-blue.svg)](LICENSE)

[English](Readme.md) | **Türkçe**

**Baryon**, saf Rust (`2024` edition) ile geliştirilmiş, güvenli (`#![forbid(unsafe_code)]`), deterministik ve çok çekirdekli bir **3B katı cisim fizik motorudur**. Yanında [Nimbus](https://github.com/Jixoid/Nimbus) arayüzü üzerine kurulu bağımsız 3B görsel hata ayıklayıcı ve telemetri aracı **Observer** ile birlikte gelir.

- **%100 Güvenli Rust:** Tüm çalışma alanı ve görsel hata ayıklayıcı boyunca `#![forbid(unsafe_code)]` uygulanır.
- **Bit Düzeyinde Determinizm (`1T == NT`):** Ada içi graph coloring çözücüsü, tek çekirdekli ve çok çekirdekli çalıştırmalarda birebir aynı sonuçları garanti eder.
- **Yüksek Hassasiyetli Çözücü:** Entegrasyon sonrası Nonlinear Gauss-Seidel (NGS) pozisyon çözücüsü, ağır eklem zincirleri için Block-Jacobi PCG, warm-start destekli SAT/clipping + GJK/EPA manifoldları ve `f64` RK4 jiroskopik tork içerir.
- **Tünellemesiz CCD:** Spekülatif temaslar ve aktif-kenar (hayalet çarpışma) filtrelemesi ile doğrusal ve açısal sürekli çarpışma algılama (CCD) sunar.

---

## Görsel Vitrin

Doğrudan Baryon Observer'ın 3B görüntüleyicisi ile üretilmiştir (`cargo test --manifest-path observer/Cargo.toml --release -- --ignored render_showcase_screenshots`):

| Newton Beşiği (Esnek Momentum ve Distance Eklemleri) | Yıkım Topu ve Kutu Piramidi (BallSocket Zinciri + CCD) |
| :---: | :---: |
| ![Newton Beşiği](docs/assets/newtons_cradle.png) | ![Yıkım Topu ve Kutu Piramidi](docs/assets/wrecking_ball_pyramid.png) |
| **Spiral Domino Şelalesi** | **Yoğun Kutu Yığını (Uyku ve NGS Kararlılığı)** |
| ![Spiral Domino Şelalesi](docs/assets/spiral_domino_cascade.png) | ![Yoğun Kutu Yığını](docs/assets/dense_box_pile_1000.png) |

---

## Doğrulanmış Yetenekler

[`tests/showcase_accuracy.rs`](tests/showcase_accuracy.rs) ve çalışma alanı test paketi tarafından doğrulanan temel fiziksel özellikler:

- **Kinematik Doğruluk ve Sürtünme:** Yarı-örtük Euler entegrasyonu analitik serbest düşüşle örtüşür; eğik düzlemde statik ve kinetik Coulomb sürtünmesi istenmeyen kayma olmadan korunur.
- **Derin Yığın Kararlılığı ve Uyku Sistemi:** Yüksek kutu kuleleri ve yoğun çok katmanlı yığınlar, tabandan yukarı uyku (bottom-up sleep) mekanizmasıyla çökmeden ve titremeden dengelenir.
- **Yüksek Kütle Oranlı Zincirler:** Block-Jacobi PCG çözücüsü, yüksek kütle farklarına sahip çok halkalı `BallSocket` zincirlerini sıkı biçimde bir arada tutar.
- **Sürekli Çarpışma Algılama (CCD):** Yüksek hızlı cisimler ve dönen yapılar, ince duvarlar ile statik ağlar içinden tünellemeden durdurulur.
- **Çok Çekirdekli Bit Determinizmi:** Tek ve çok çekirdekli simülasyonlar bit düzeyinde özdeş konum ve yönelimler üretir.

---

## Çalışma Alanı Yapısı

```text
.
├── src/lib.rs                  # Üst düzey `baryon` cephesi (math, handles, collision, world)
├── crates/
│   ├── baryon_math/            # Özel Vec2/Vec3/Vec4, Quat, Mat3/Mat4, Pose, Aabb, Ray, Plane
│   ├── baryon_core/            # Nesil-güvenli handle'lar, SimulationSettings, LockAxis, CollisionFilter
│   ├── baryon_collision/       # 10 şekil, SAH BVH StaticMesh, DynamicBvh, GJK/EPA, SAT, sorgular
│   └── baryon_dynamics/        # SoA BodyStorage, PhysicsWorld, 7 eklem türü, CCD, NGS + PCG çözücü
├── tests/                      # Entegrasyon, sınır, senaryo ve vitrin doğruluk testleri
├── examples/                   # Çalıştırılabilir örnekler (hello_stack, joints_pendulum, queries_and_hooks)
├── xtask/                      # CI koşucusu (lisans, fmt, clippy, test, doc, observer)
└── observer/                   # Bağımsız 3-thread 3B görsel hata ayıklayıcı (Nimbus UI + Baryon + SW 3D)
```

---

## Hızlı Başlangıç

`Cargo.toml` dosyanıza `baryon` ekleyin:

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
		.expect("statik zemin");

	let sphere = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			..Default::default()
		})
		.expect("dinamik küre");

	for _ in 0..60 {
		world.step(1.0 / 60.0);
	}

	let view = world.body(sphere).expect("küre yaşıyor");
	println!("Küre yüksekliği: {:.3} m", view.pose.position.y);
}
```

---

## Derleme, Testler ve Observer

### Vitrin Testleri ve Tam CI
```bash
# Fiziksel doğruluk ve determinizm vitrin testleri
cargo test --test showcase_accuracy

# Tam çalışma alanı CI kontrolü (SPDX başlıkları, fmt, clippy, testler, rustdoc ve observer)
cargo xtask ci
```

### Örnekleri Çalıştırma
```bash
cargo run --example hello_stack
cargo run --example joints_pendulum
cargo run --example queries_and_hooks
```

### Baryon Observer'ı Başlatma (3B Görsel Hata Ayıklayıcı)
Observer; Nimbus arayüzünü, Baryon simülasyonunu ve 3B yazılım rasterizasyonunu birbirinden bağımsız üç ayrı thread üzerinde çalıştırır:

```bash
cargo run --manifest-path observer/Cargo.toml --release
```

Kamera kontrolleri:
- **Sol tuş sürükleme:** Döndürme (Orbit)
- **Sağ / orta tuş sürükleme:** Kaydırma (Pan)
- **Tekerlek:** Yakınlaştırma / Uzaklaştırma (Zoom)

---

## Notlar ve Lisans

- *Yapay zeka (AI) yardımıyla geliştirilmiştir.*
- **GNU General Public License v3.0 (`GPL-3.0-only`)** ile lisanslanmıştır. Ayrıntılar için [LICENSE](LICENSE) dosyasına bakın.
