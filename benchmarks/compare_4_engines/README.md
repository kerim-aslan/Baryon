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
Harici C++ motor ikilileri varsayılan olarak `benchmarks/compare_4_engines/bin` altında aranır; farklı bir dizin için `$env:BENCH_CPP_DIR` veya `-BinDir` kullanabilirsiniz.

## Faz Kırılımlı Darboğaz Matrisi (`cargo xtask perf`)
4 motor karşılaştırması toplam adım süresini (`total_ms`) verir; darboğazın hangi alt sistemde olduğunu görmek için `StepProfile` tabanlı izole matris koşucusunu kullanın:
```powershell
# Tüm izole sahneleri 250/1000 cisim ve 1/4 thread ile çalıştırıp referans kaydet
cargo xtask perf -- --scene all --sizes 250,1000 --threads 1,4 --save target/perf_baseline.json

# Değişiklik sonrası baseline ile farkları (p50 ve faz bazlı delta) kıyasla
cargo xtask perf -- --scene all --sizes 250,1000 --threads 1,4 --compare target/perf_baseline.json

# samply / flamegraph için tek sahneyi sürekli döndür
cargo xtask perf -- --scene mesh_slide --sizes 1000 --threads 4 --seconds 5
```
*Kalibrasyon notu:* Motorlar arası süreleri yorumlarken yalnız `ms` değil, uyanık cisim sayısı (`awake`), aday çift (`pairs`) ve aktif temas (`cont`) sayaçlarını da birlikte kontrol edin (ör. erken uyutma farkları toplam süreyi dramatik biçimde değiştirebilir).

## Observer & Doğruluk Testleri
- Yeni eklenen 6 PEEL / Jolt / SimBenchmark sahnesini **Observer** içinde canlı açıp deneyebilirsiniz (`cargo run --manifest-path observer/Cargo.toml --release`).
- Doğruluk ve 1T==4T bit-determinizm testleri:
  ```powershell
  cargo test --release --test benchmark_suites
  ```
