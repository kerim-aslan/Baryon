# Baryon — 4-Engine Comparison & Benchmark Suite (PEEL / Jolt / SimBenchmark)

Bu klasör, **Baryon (Safe Rust)** motorunu **JoltPhysics v5.7.0**, **NVIDIA PhysX v5.13.0 (CPU-Only / CUDA kapalı)** ve **Bullet3 v3.27 (MT)** ile aynı makinede birebir karşılaştırmak için tek komutluk ortamı içerir.

## İçerik
- `cpp/scale_jolt.cpp`, `cpp/scale_physx.cpp`, `cpp/scale_bullet.cpp`: `JoltPhysicsMulticoreScaling.pdf` ile birebir **ConvexVsMesh** (484 cisim → 2048 üçgen arazi, 1..N thread, Discrete & CCD, 4+1 eşit çözücü iterasyonu).
- `cpp/bench_jolt.cpp`, `cpp/bench_physx.cpp`, `cpp/bench_bullet.cpp`: 4 standart sahne (`dense_pile_1000`, `pyramid_3d`, `tall_stack_20`, `multi_island_grid`) + 10.000 raycast.
- `run_compare.ps1`: Tüm 4 motoru sırayla çalıştırır ve `docs/baryon_benchmark_report.html` grafikli raporunu günceller.
- `build_report.ps1`: JSON sonuçlarından çevrimdışı etkileşimli HTML raporunu üretir.

## Çalıştırma
```powershell
powershell -ExecutionPolicy Bypass -File benchmarks/compare_4_engines/run_compare.ps1
```

## Observer & Doğruluk Testleri
- Yeni eklenen 6 PEEL / Jolt / SimBenchmark sahnesini **Observer** içinde canlı açıp deneyebilirsiniz (`cargo run --manifest-path observer/Cargo.toml --release`).
- Doğruluk ve 1T==4T bit-determinizm testleri:
  ```powershell
  cargo test --release --test benchmark_suites
  ```
