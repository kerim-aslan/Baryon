param(
    [int]$MaxThreads = [int]$env:NUMBER_OF_PROCESSORS,
    [string]$BinDir = "C:\Users\Kerim Aslan\.gemini\antigravity\brain\1a72b9ce-96a6-4719-b1a3-5eddd4761008\scratch\bench_cpp"
)

$ErrorActionPreference = "Stop"
$repoRoot = Resolve-Path "$PSScriptRoot\..\.."
Push-Location $repoRoot

Write-Host "=== [1/5] Baryon Head-to-Head + 1..${MaxThreads}T ConvexVsMesh (Safe Rust --release) ===" -ForegroundColor Cyan
cargo test --manifest-path observer/Cargo.toml --release --bin observer run_baryon_head_to_head_suite -- --ignored --nocapture
cargo test --manifest-path observer/Cargo.toml --release --bin observer run_baryon_multicore_scaling_suite -- --ignored --nocapture

if (Test-Path "$BinDir\scale_jolt.exe") {
    Write-Host "=== [2/5] JoltPhysics v5.7.0 ===" -ForegroundColor Green
    & "$BinDir\bench_jolt.exe" "$BinDir\jolt_results.json"
    & "$BinDir\scale_jolt.exe" "$BinDir\scale_jolt.json" $MaxThreads
}
if (Test-Path "$BinDir\scale_physx.exe") {
    Write-Host "=== [3/5] NVIDIA PhysX v5.13.0 (CPU-Only) ===" -ForegroundColor Magenta
    & "$BinDir\bench_physx.exe" "$BinDir\physx_results.json"
    & "$BinDir\scale_physx.exe" "$BinDir\scale_physx.json" $MaxThreads
}
if (Test-Path "$BinDir\scale_bullet.exe") {
    Write-Host "=== [4/5] Bullet3 v3.27 (MT) ===" -ForegroundColor Yellow
    & "$BinDir\bench_bullet.exe" "$BinDir\bullet_results.json"
    & "$BinDir\scale_bullet.exe" "$BinDir\scale_bullet.json" $MaxThreads
}

Write-Host "=== [5/5] Building Interactive HTML Report ===" -ForegroundColor Cyan
& "$PSScriptRoot\build_report.ps1"
Pop-Location
Write-Host "Done! Open docs\baryon_benchmark_report.html in your browser." -ForegroundColor Green
