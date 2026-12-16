param(
    [int]$MaxThreads = [int]$env:NUMBER_OF_PROCESSORS,
    [string]$BinDir = $(if ($env:BENCH_CPP_DIR) { $env:BENCH_CPP_DIR } else { Join-Path $PSScriptRoot "bin" }),
    [switch]$SkipBaryon,
    [string]$ReportOut = (Join-Path $PSScriptRoot "report.html")
)

$ErrorActionPreference = "Stop"
$repoRoot = Resolve-Path "$PSScriptRoot\..\.."
Push-Location $repoRoot

if (-not $SkipBaryon) {
    Write-Host "=== [1/5] Baryon Head-to-Head + 1..${MaxThreads}T ConvexVsMesh (Safe Rust --release) ===" -ForegroundColor Cyan
    $pgoProfile = Join-Path $repoRoot "target\pgo-data\merged.profdata"
    $hasPgo = Test-Path $pgoProfile
    $prevEncodedRustflags = $env:CARGO_ENCODED_RUSTFLAGS
    $prevRustflags = $env:RUSTFLAGS
    try {
        if ($hasPgo) {
            $pgoFlags = @(
                "-C",
                "target-feature=+sse4.1,+sse4.2,+avx,+avx2,+bmi1,+bmi2,+popcnt,+lzcnt,-fma",
                "-Z",
                "tune-cpu=native",
                "-Z",
                "location-detail=none",
                "-Cprofile-use=$pgoProfile"
            ) -join [char]0x1f
            Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
            $env:CARGO_ENCODED_RUSTFLAGS = $pgoFlags
            Write-Host "Using PGO profile: $pgoProfile" -ForegroundColor DarkCyan
        }
        cargo test --release --test benchmark_suites run_baryon_head_to_head_suite -- --ignored --nocapture
        if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
        cargo test --release --test benchmark_suites run_baryon_multicore_scaling_suite -- --ignored --nocapture
        if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
    } finally {
        if ($null -eq $prevEncodedRustflags) {
            Remove-Item Env:CARGO_ENCODED_RUSTFLAGS -ErrorAction SilentlyContinue
        } else {
            $env:CARGO_ENCODED_RUSTFLAGS = $prevEncodedRustflags
        }
        if ($null -eq $prevRustflags) {
            Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
        } else {
            $env:RUSTFLAGS = $prevRustflags
        }
    }
} else {
    Write-Host "=== [1/5] Skipping Baryon (-SkipBaryon specified) ===" -ForegroundColor DarkGray
}

if (Test-Path "$BinDir\scale_jolt.exe") {
    Write-Host "=== [2/5] JoltPhysics v5.7.0 ===" -ForegroundColor Green
    & "$BinDir\bench_jolt.exe" "$BinDir\jolt_results.json"
    if ($LASTEXITCODE -ne 0) { Write-Warning "bench_jolt.exe exited with code $LASTEXITCODE; continuing with any existing JSON output." }
    & "$BinDir\scale_jolt.exe" "$BinDir\scale_jolt.json" $MaxThreads
    if ($LASTEXITCODE -ne 0) { Write-Warning "scale_jolt.exe exited with code $LASTEXITCODE; continuing with any existing JSON output." }
} else {
    Write-Host "=== [2/5] Skipping JoltPhysics (binaries not found in $BinDir; set `$env:BENCH_CPP_DIR or pass -BinDir) ===" -ForegroundColor DarkGray
}
if (Test-Path "$BinDir\scale_physx.exe") {
    Write-Host "=== [3/5] NVIDIA PhysX v5.13.0 (CPU-Only) ===" -ForegroundColor Magenta
    & "$BinDir\bench_physx.exe" "$BinDir\physx_results.json"
    if ($LASTEXITCODE -ne 0) { Write-Warning "bench_physx.exe exited with code $LASTEXITCODE; continuing with any existing JSON output." }
    & "$BinDir\scale_physx.exe" "$BinDir\scale_physx.json" $MaxThreads
    if ($LASTEXITCODE -ne 0) { Write-Warning "scale_physx.exe exited with code $LASTEXITCODE; continuing with any existing JSON output." }
} else {
    Write-Host "=== [3/5] Skipping NVIDIA PhysX (binaries not found in $BinDir) ===" -ForegroundColor DarkGray
}
if (Test-Path "$BinDir\scale_bullet.exe") {
    Write-Host "=== [4/5] Bullet3 v3.27 (MT) ===" -ForegroundColor Yellow
    & "$BinDir\bench_bullet.exe" "$BinDir\bullet_results.json"
    if ($LASTEXITCODE -ne 0) { Write-Warning "bench_bullet.exe exited with code $LASTEXITCODE; continuing with any existing JSON output." }
    & "$BinDir\scale_bullet.exe" "$BinDir\scale_bullet.json" $MaxThreads
    if ($LASTEXITCODE -ne 0) { Write-Warning "scale_bullet.exe exited with code $LASTEXITCODE; continuing with any existing JSON output." }
} else {
    Write-Host "=== [4/5] Skipping Bullet3 (binaries not found in $BinDir) ===" -ForegroundColor DarkGray
}

Write-Host "=== [5/5] Building Interactive HTML Report ===" -ForegroundColor Cyan
python "$PSScriptRoot\generate_report.py" --bin-dir "$BinDir" --docs-dir "$repoRoot\docs" --output "$ReportOut"
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }

$allJsonPresent = (Test-Path "$repoRoot\docs\scale_baryon.json") -and
                  (Test-Path "$repoRoot\docs\baryon_h2h_results.json") -and
                  (Test-Path "$BinDir\scale_jolt.json") -and
                  (Test-Path "$BinDir\jolt_results.json") -and
                  (Test-Path "$BinDir\scale_physx.json") -and
                  (Test-Path "$BinDir\physx_results.json") -and
                  (Test-Path "$BinDir\scale_bullet.json") -and
                  (Test-Path "$BinDir\bullet_results.json")

$builtLegacy = $false
if ($allJsonPresent) {
    & "$PSScriptRoot\build_report.ps1" -BinDir $BinDir
    if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
    $builtLegacy = $true
}

Pop-Location
if ($builtLegacy) {
    Write-Host "Done! Open $ReportOut (and docs\baryon_benchmark_report.html) in your browser." -ForegroundColor Green
} else {
    Write-Host "Done! Open $ReportOut in your browser." -ForegroundColor Green
}
