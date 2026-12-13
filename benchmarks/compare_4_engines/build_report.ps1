param(
    [string]$BinDir = $(if ($env:BENCH_CPP_DIR) { $env:BENCH_CPP_DIR } else { Join-Path $PSScriptRoot "bin" })
)
$scratch = $BinDir

$scaleJolt   = Get-Content "$scratch\scale_jolt.json" -Raw -Encoding UTF8
$scalePhysX  = Get-Content "$scratch\scale_physx.json" -Raw -Encoding UTF8
$scaleBaryon = Get-Content "c:\Users\Kerim Aslan\Desktop\Baryon\docs\scale_baryon.json" -Raw -Encoding UTF8
$scaleBullet = Get-Content "$scratch\scale_bullet.json" -Raw -Encoding UTF8
$scaleBundle = "[`n$scaleJolt,`n$scalePhysX,`n$scaleBaryon,`n$scaleBullet`n]"

$baryonH2H  = Get-Content "c:\Users\Kerim Aslan\Desktop\Baryon\docs\baryon_h2h_results.json" -Raw -Encoding UTF8
$joltJson   = Get-Content "$scratch\jolt_results.json" -Raw -Encoding UTF8
$physxJson  = Get-Content "$scratch\physx_results.json" -Raw -Encoding UTF8
$bulletJson = Get-Content "$scratch\bullet_results.json" -Raw -Encoding UTF8
$h2hBundle  = "[`n$joltJson,`n$physxJson,`n$baryonH2H,`n$bulletJson`n]"

$outPath = "c:\Users\Kerim Aslan\Desktop\Baryon\docs\baryon_benchmark_report.html"

$html = @'
<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Jolt-Stili Çoklu Çekirdek Ölçeklenme &amp; 4 Motor Karşılaştırması</title>
<style>
  :root {
    --bg: #090d16;
    --surface: #111827;
    --surface2: #172033;
    --border: #25334d;
    --text: #e6edf7;
    --muted: #93a4c3;
    --jolt: #34d399;
    --physx: #a78bfa;
    --baryon: #38bdf8;
    --bullet: #fb923c;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: radial-gradient(circle at 18% 0%, #15223d 0%, var(--bg) 48%);
    color: var(--text);
    line-height: 1.55;
    padding: 28px 22px 64px;
  }
  .container { max-width: 1340px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 20px; margin-bottom: 24px;
  }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
  .pill {
    font-size: 11.5px; font-weight: 700; padding: 4px 10px; border-radius: 999px;
    background: rgba(56,189,248,0.12); color: #38bdf8; border: 1px solid rgba(56,189,248,0.3);
  }
  .pill.green { background: rgba(52,211,153,0.12); color: #34d399; border-color: rgba(52,211,153,0.3); }
  .pill.purple { background: rgba(167,139,250,0.12); color: #a78bfa; border-color: rgba(167,139,250,0.3); }
  .pill.amber { background: rgba(251,146,60,0.12); color: #fb923c; border-color: rgba(251,146,60,0.3); }
  h1 { font-size: 28px; letter-spacing: -0.4px; }
  .subtitle { color: var(--muted); font-size: 14px; margin-top: 4px; }
  .meta { text-align: right; font-size: 12px; color: var(--muted); }

  .verdict-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 16px; margin-bottom: 24px;
  }
  .vcard {
    background: linear-gradient(180deg, var(--surface) 0%, #0e1422 100%);
    border: 1px solid var(--border); border-top: 3px solid var(--jolt);
    border-radius: 14px; padding: 16px 18px;
  }
  .vcard.physx { border-top-color: var(--physx); }
  .vcard.baryon { border-top-color: var(--baryon); }
  .vcard.bullet { border-top-color: var(--bullet); }
  .vcard .rank { font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); }
  .vcard h3 { font-size: 18px; margin: 4px 0 6px; }
  .vcard p { font-size: 13px; color: #cbd5e1; }
  .vcard .stat { margin-top: 10px; font-size: 12px; font-family: ui-monospace, Consolas, monospace; color: var(--muted); }

  section {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 16px; padding: 22px; margin-bottom: 22px;
  }
  section h2 { font-size: 19px; margin-bottom: 4px; }
  section .desc { font-size: 13.5px; color: var(--muted); margin-bottom: 16px; }

  .hero-scene {
    display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 18px; align-items: center;
    margin-bottom: 18px; background: var(--surface2); border: 1px solid var(--border);
    border-radius: 12px; padding: 14px;
  }
  @media (max-width: 900px) { .hero-scene { grid-template-columns: 1fr; } }
  .hero-scene img { width: 100%; border-radius: 8px; border: 1px solid var(--border); cursor: zoom-in; display: block; }
  .hero-scene ul { margin-left: 18px; font-size: 13px; color: #cbd5e1; display: flex; flex-direction: column; gap: 6px; }

  .controls {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 16px; padding: 10px 14px;
    background: var(--surface2); border: 1px solid var(--border); border-radius: 12px;
  }
  .legend-toggles { display: flex; flex-wrap: wrap; gap: 10px; }
  .eng-btn {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 12px; border-radius: 8px; cursor: pointer;
    background: rgba(255,255,255,0.03); border: 1px solid var(--border);
    color: var(--text); font-size: 12.5px; font-weight: 600; user-select: none;
  }
  .eng-btn.off { opacity: 0.35; text-decoration: line-through; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }

  .mode-group { display: flex; gap: 6px; flex-wrap: wrap; }
  .mode-btn {
    padding: 5px 11px; border-radius: 7px; border: 1px solid var(--border);
    background: transparent; color: var(--muted); cursor: pointer; font-size: 12px; font-weight: 600;
  }
  .mode-btn.active { background: rgba(56,189,248,0.18); color: #38bdf8; border-color: #38bdf8; }

  .charts-2x2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 18px; }
  @media (max-width: 960px) { .charts-2x2 { grid-template-columns: 1fr; } }

  .chart-card {
    background: var(--surface2); border: 1px solid var(--border);
    border-radius: 12px; padding: 14px 16px;
  }
  .chart-card h3 { font-size: 14.5px; margin-bottom: 2px; }
  .chart-card .csub { font-size: 12px; color: var(--muted); margin-bottom: 10px; }
  canvas { width: 100%; display: block; }

  .tooltip {
    position: fixed; pointer-events: none; z-index: 999; display: none;
    background: rgba(9,13,22,0.96); border: 1px solid #3b4f75; border-radius: 10px;
    padding: 10px 12px; font-size: 12px; box-shadow: 0 10px 28px rgba(0,0,0,0.55);
    min-width: 220px;
  }
  .tooltip .tt-title { font-weight: 700; margin-bottom: 6px; color: #e2e8f0; border-bottom: 1px solid #25334d; padding-bottom: 4px; }
  .tooltip .tt-row { display: flex; justify-content: space-between; gap: 12px; margin: 3px 0; font-family: ui-monospace, Consolas, monospace; }

  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 11.5px; text-transform: uppercase; background: rgba(23,32,51,0.7); }
  .num { font-variant-numeric: tabular-nums; font-family: ui-monospace, Consolas, monospace; }
  .win { color: #34d399; font-weight: 700; }
  .sec { color: #38bdf8; font-weight: 600; }

  .lightbox {
    position: fixed; inset: 0; background: rgba(5,8,15,0.92);
    display: none; align-items: center; justify-content: center; z-index: 1000; padding: 24px;
  }
  .lightbox.open { display: flex; }
  .lightbox img { max-width: 95vw; max-height: 90vh; border-radius: 12px; border: 1px solid var(--border); }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <div class="badges">
        <span class="pill green">JoltPhysicsMulticoreScaling.pdf Metodolojisi</span>
        <span class="pill purple">PhysX: CPU-Only (CUDA/GPU Hızlandırma KAPALI)</span>
        <span class="pill">4+1 Eşit Çözücü İterasyonu</span>
        <span class="pill amber">Intel 12 Mantıksal Çekirdek (1T..12T)</span>
      </div>
      <h1>4 Fizik Motoru Çoklu Çekirdek Ölçeklenme Raporu (1–12 Thread)</h1>
      <p class="subtitle">Jorrit Rouwé'nin <code>JoltPhysicsMulticoreScaling.pdf</code> çalışmasındaki <strong>ConvexVsMesh</strong> (484 dışbükey cisim &rarr; 2048 üçgen dalgalı arazi) testinin <strong>JoltPhysics 5.7</strong>, <strong>PhysX 5.13 (CPU-Only)</strong>, <strong>Baryon (Safe Rust)</strong> ve <strong>Bullet3 3.27 (MT)</strong> üzerindeki birebir canlı sonuçları.</p>
    </div>
    <div class="meta">
      <div>Derleyici: <strong>Clang 22.1.4 (-O3)</strong> &bull; <strong>Rust 2024 (--release)</strong></div>
      <div>Mod: <strong>Discrete (CCD Kapalı) &amp; CCD Açık (1 Pass)</strong></div>
      <div>Her thread sayısı 2 kez çalıştırılıp en iyi değer alındı</div>
    </div>
  </header>

  <div class="verdict-grid">
    <div class="vcard">
      <div class="rank">🥇 1. Sıra — Her Thread Sayısında Lider</div>
      <h3 style="color:var(--jolt)">JoltPhysics v5.7.0</h3>
      <p>1T'de <strong>1,403 adım/sn</strong>, 5T'de <strong>2,736 adım/sn</strong> ile açık ara 1. sırada. CCD (LinearCast) açıldığında neredeyse <strong>%0 performans kaybı</strong> (2,734 adım/sn) — PDF'teki bulgu birebir doğrulandı.</p>
      <div class="stat">1T: 1403 • Peak (5T): 2736 • 12T: 1600 steps/s</div>
    </div>
    <div class="vcard physx">
      <div class="rank">🥈 2. Sıra — Güçlü CPU (GPU Kapalı)</div>
      <h3 style="color:var(--physx)">NVIDIA PhysX v5.13.0 (CPU-Only)</h3>
      <p>CUDA donanım hızlandırması tamamen kapalıyken 1T'de <strong>902</strong>, 3T'de <strong>1,745 adım/sn</strong>. PDF'teki gibi CCD açıkken belirgin ceza alıyor (3T'de %22, 10T'de %49 düşüş).</p>
      <div class="stat">1T: 902 • Peak (3T): 1745 • 12T: 1446 steps/s</div>
    </div>
    <div class="vcard baryon">
      <div class="rank">🥉 3. Sıra — Bullet3'ü 5&times;'e Kadar Geçiyor</div>
      <h3 style="color:var(--baryon)">Baryon (100% Safe Rust)</h3>
      <p>1T'de (<strong>534</strong>) ve zirvede (2T: <strong>835 adım/sn</strong>) Bullet3'ü geçiyor. Asıl fark çok çekirdekte: 6–12 thread arasında <strong>575–682 adım/sn</strong> ile kararlı kalıp 12T'de Bullet3'ü <strong>5.1&times;</strong> geride bırakıyor!</p>
      <div class="stat">1T: 534 • Peak (2T): 835 • 12T: 575 steps/s</div>
    </div>
    <div class="vcard bullet">
      <div class="rank">4. Sıra — Yüksek Thread'de Kilit Çöküşü</div>
      <h3 style="color:var(--bullet)">Bullet3 v3.27 (MT)</h3>
      <p>2–4 thread'de <strong>800 adım/sn</strong>'ye çıksa da 5 thread sonrasında <code>btSpinMutex</code> çekişmesi nedeniyle sert çöküyor ve 12T'de <strong>112 adım/sn</strong>'ye düşüyor (1T'den 4.4&times; daha yavaş!).</p>
      <div class="stat">1T: 489 • Peak (2T): 800 • 12T: 112 steps/s</div>
    </div>
  </div>

  <section>
    <h2>1. JoltPhysicsMulticoreScaling.pdf — ConvexVsMesh Test Düzeneği &amp; 1–12 Thread Grafikleri</h2>
    <p class="desc">Aşağıdaki 3D görüntü Baryon'un bu testteki gerçek simülasyon karesidir (484 cisim: kutu, küre, kapsül &rarr; 2048 üçgen dalgalı arazi). Sağdaki iki grafik PDF'in 7., 8. ve 9. sayfalarındaki grafiklerin birebir karşılığıdır.</p>

    <div class="hero-scene">
      <img src="benchmark_assets/scale_convex_vs_mesh.png" alt="ConvexVsMesh 484 shapes on 2048-triangle terrain" onclick="openLightbox(this.src)" />
      <div>
        <h3 style="font-size:15.5px; margin-bottom:8px;">Adil Karşılaştırma Kuralları (PDF Sayfa 7 ile Birebir)</h3>
        <ul>
          <li><strong>Sahne:</strong> 22&times;22 = <strong>484</strong> dışbükey cisim (Kutu, Küre, Kapsül) + 32&times;32 = <strong>2048 üçgen</strong> dalgalı statik arazi, 300 adım (5 sn @ 60 Hz).</li>
          <li><strong>PhysX Donanım Hızlandırma:</strong> Derleme (<code>DISABLE_CUDA_PHYSX</code>) ve çalışma zamanında <strong>tamamen kapalı (CPU-Only)</strong>.</li>
          <li><strong>Çözücü İterasyonları:</strong> PhysX <code>4 pos + 1 vel</code>, Jolt <code>4 vel + 1 pos</code>, Baryon <code>4 vel + 1 pos</code>, Bullet3 <code>5 iterasyon</code>.</li>
          <li><strong>CCD Modu:</strong> PhysX <code>ccdMaxPasses = 1</code>, Jolt <code>LinearCast</code>, Baryon <code>use_ccd = true</code>, Bullet3 swept sphere CCD.</li>
          <li><strong>Not (Hibrit CPU):</strong> Intel 12 mantıksal çekirdekli hibrit mimaride (P-core + E-core + SMT) 5–6 thread sonrası E-core/SMT geçişi tüm motorlarda ölçeklenmeyi etkiler.</li>
        </ul>
      </div>
    </div>

    <div class="controls">
      <div class="legend-toggles" id="legendToggles"></div>
      <div class="mode-group">
        <button class="mode-btn active" id="ccdBoth" onclick="setCcdMode('both')">Discrete + CCD</button>
        <button class="mode-btn" id="ccdDisc" onclick="setCcdMode('discrete')">Sadece Discrete (Düz)</button>
        <button class="mode-btn" id="ccdOnly" onclick="setCcdMode('ccd')">Sadece CCD (Kesikli)</button>
      </div>
    </div>

    <div class="charts-2x2">
      <div class="chart-card">
        <h3>A) Mutlak Performans: Steps / Second vs Num Threads (PDF s.7 &amp; s.9)</h3>
        <div class="csub">Yüksek = daha hızlı &bull; Düz çizgi = Discrete (CCD kapalı), Kesikli çizgi = CCD açık</div>
        <canvas id="scalingAbsChart" height="300"></canvas>
      </div>
      <div class="chart-card">
        <h3>B) Göreli Çoklu Çekirdek Ölçeklenmesi: Speedup vs 1 Thread (PDF s.8)</h3>
        <div class="csub">Her motor kendi 1-thread hızına (1.0&times;) normalize edilmiştir (Discrete)</div>
        <canvas id="scalingRelChart" height="300"></canvas>
      </div>
    </div>
  </section>

  <section>
    <h2>2. 1–12 Thread Detaylı Steps/Second Tablosu (Discrete / CCD)</h2>
    <p class="desc">Her thread sayısında en yüksek adım/saniye (steps/s) değeri yeşil ile vurgulanmıştır.</p>
    <div style="overflow-x:auto;">
      <table id="scaleTable">
        <thead>
          <tr>
            <th>Threads</th>
            <th style="color:var(--jolt)">Jolt Discrete</th>
            <th style="color:var(--jolt)">Jolt CCD</th>
            <th style="color:var(--physx)">PhysX CPU Discrete</th>
            <th style="color:var(--physx)">PhysX CPU CCD</th>
            <th style="color:var(--baryon)">Baryon Discrete</th>
            <th style="color:var(--baryon)">Baryon CCD</th>
            <th style="color:var(--bullet)">Bullet3 MT Discrete</th>
            <th style="color:var(--bullet)">Bullet3 MT CCD</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>3. Ek Birebir Sahneler — Adım Adım Frame Time Çizgi Grafikleri (4 Thread, ms)</h2>
    <p class="desc">Aynı 4 motorun (PhysX CPU-Only) 1000-kutu yığın, 3D piramit yıkımı, çoklu adacık ve 20'li kule sahnelerindeki adım adım (ms) zaman serileri (düşük = daha hızlı).</p>
    <div class="charts-2x2">
      <div class="chart-card">
        <h3>Dense 1000-Box Pile (1001 Gövde, 180 Adım)</h3>
        <div class="csub">Jolt 0.37ms &bull; PhysX(CPU) 0.40ms &bull; Baryon 1.99ms &bull; Bullet3 2.09ms</div>
        <canvas id="line_dense_pile_1000" height="230"></canvas>
      </div>
      <div class="chart-card">
        <h3>3D Pyramid &amp; Wrecking Ball (206 Gövde, 180 Adım)</h3>
        <div class="csub">PhysX(CPU) 0.36ms &bull; Jolt 0.50ms &bull; Bullet3 0.77ms &bull; Baryon 1.50ms</div>
        <canvas id="line_pyramid_3d" height="230"></canvas>
      </div>
      <div class="chart-card">
        <h3>Multi-Island 25&times;10 Grid (251 Gövde, 180 Adım)</h3>
        <div class="csub">Jolt 0.09ms &bull; PhysX(CPU) 0.21ms &bull; Baryon 0.22ms &bull; Bullet3 0.38ms</div>
        <canvas id="line_multi_island_grid" height="230"></canvas>
      </div>
      <div class="chart-card">
        <h3>10,000 Raycast Verimi (Milyon Işın / sn — yüksek daha iyi)</h3>
        <div class="csub">PhysX(CPU) 2.67M/s &bull; Jolt 2.19M/s &bull; Baryon 1.72M/s &bull; Bullet3 0.07M/s</div>
        <canvas id="raycastBar" height="230"></canvas>
      </div>
    </div>
  </section>
</div>

<div class="tooltip" id="tooltip"></div>
<div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
  <img id="lightboxImg" src="" alt="Önizleme" />
</div>

<script>
const SCALE = __SCALE_JSON__;
const H2H   = __H2H_JSON__;

const COLORS = ['#34d399', '#a78bfa', '#38bdf8', '#fb923c'];
const SHORT  = ['JoltPhysics 5.7', 'PhysX 5.13 (CPU)', 'Baryon (Safe Rust)', 'Bullet3 3.27 (MT)'];
const VISIBLE = [true, true, true, true];
let ccdMode = 'both';

const legEl = document.getElementById('legendToggles');
SHORT.forEach((name, i) => {
  const btn = document.createElement('button');
  btn.className = 'eng-btn';
  btn.innerHTML = `<span class="dot" style="background:${COLORS[i]}"></span>${name}`;
  btn.onclick = () => {
    VISIBLE[i] = !VISIBLE[i];
    btn.classList.toggle('off', !VISIBLE[i]);
    drawAll();
  };
  legEl.appendChild(btn);
});

function setCcdMode(m) {
  ccdMode = m;
  document.getElementById('ccdBoth').classList.toggle('active', m === 'both');
  document.getElementById('ccdDisc').classList.toggle('active', m === 'discrete');
  document.getElementById('ccdOnly').classList.toggle('active', m === 'ccd');
  drawAll();
}

const tt = document.getElementById('tooltip');

function drawScalingAbs() {
  const c = document.getElementById('scalingAbsChart');
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth || 580, H = 300;
  c.width = W * dpr; c.height = H * dpr;
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const N = SCALE[0].discrete_sps.length;
  let maxV = 500;
  SCALE.forEach((e, i) => {
    if (!VISIBLE[i]) return;
    if (ccdMode !== 'ccd') for (const v of e.discrete_sps) if (v > maxV) maxV = v;
    if (ccdMode !== 'discrete') for (const v of e.ccd_sps) if (v > maxV) maxV = v;
  });
  maxV = Math.ceil(maxV / 500) * 500;

  const padL = 54, padR = 16, padT = 16, padB = 32;
  const cw = W - padL - padR, ch = H - padT - padB;
  const xMap = i => padL + (i / (N - 1)) * cw;
  const yMap = v => padT + ch - (v / maxV) * ch;

  // Grid
  ctx.strokeStyle = 'rgba(148,163,184,0.14)';
  ctx.fillStyle = '#93a4c3';
  ctx.font = '11px ui-monospace, Consolas, monospace';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 5; i++) {
    const v = (maxV / 5) * i;
    const y = yMap(v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText(Math.round(v), padL - 7, y + 4);
  }
  ctx.textAlign = 'center';
  for (let i = 0; i < N; i++) {
    const x = xMap(i);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + ch); ctx.stroke();
    ctx.fillText(i + 1, x, H - 14);
  }
  ctx.fillStyle = '#cbd5e1';
  ctx.fillText('Num Threads', padL + cw / 2, H - 2);

  // Lines + Markers
  SCALE.forEach((e, idx) => {
    if (!VISIBLE[idx]) return;
    const drawCurve = (arr, dashed) => {
      ctx.beginPath();
      if (dashed) ctx.setLineDash([5, 4]); else ctx.setLineDash([]);
      arr.forEach((v, i) => {
        const x = xMap(i), y = yMap(v);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = COLORS[idx];
      ctx.lineWidth = dashed ? 1.8 : 2.5;
      ctx.stroke();
      ctx.setLineDash([]);
      arr.forEach((v, i) => {
        ctx.fillStyle = COLORS[idx];
        ctx.beginPath();
        ctx.arc(xMap(i), yMap(v), dashed ? 2.5 : 3.5, 0, Math.PI * 2);
        ctx.fill();
      });
    };
    if (ccdMode !== 'ccd') drawCurve(e.discrete_sps, false);
    if (ccdMode !== 'discrete') drawCurve(e.ccd_sps, true);
  });

  c.onmousemove = (ev) => {
    const rect = c.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const idx = Math.max(0, Math.min(N - 1, Math.round(((mx - padL) / cw) * (N - 1))));
    let html = `<div class="tt-title">${idx + 1} Thread — Steps / Second</div>`;
    SCALE.forEach((e, i) => {
      if (!VISIBLE[i]) return;
      const d = e.discrete_sps[idx].toFixed(0);
      const cc = e.ccd_sps[idx].toFixed(0);
      html += `<div class="tt-row"><span style="color:${COLORS[i]}">● ${SHORT[i]}</span><b>${d} / ${cc}</b></div>`;
    });
    html += `<div style="font-size:10.5px;color:#93a4c3;margin-top:4px;">Format: Discrete / CCD</div>`;
    tt.innerHTML = html;
    tt.style.display = 'block';
    tt.style.left = Math.min(window.innerWidth - 250, ev.clientX + 14) + 'px';
    tt.style.top = Math.max(10, ev.clientY - 20) + 'px';
  };
  c.onmouseleave = () => { tt.style.display = 'none'; };
}

function drawScalingRel() {
  const c = document.getElementById('scalingRelChart');
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth || 580, H = 300;
  c.width = W * dpr; c.height = H * dpr;
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const N = SCALE[0].discrete_sps.length;
  const rels = SCALE.map(e => e.discrete_sps.map(v => v / e.discrete_sps[0]));
  let maxV = 2.2;
  rels.forEach((arr, i) => {
    if (!VISIBLE[i]) return;
    for (const v of arr) if (v > maxV) maxV = v;
  });
  maxV = Math.ceil(maxV * 2) / 2;

  const padL = 48, padR = 16, padT = 16, padB = 32;
  const cw = W - padL - padR, ch = H - padT - padB;
  const xMap = i => padL + (i / (N - 1)) * cw;
  const yMap = v => padT + ch - (v / maxV) * ch;

  ctx.strokeStyle = 'rgba(148,163,184,0.14)';
  ctx.fillStyle = '#93a4c3';
  ctx.font = '11px ui-monospace, Consolas, monospace';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 5; i++) {
    const v = (maxV / 5) * i;
    const y = yMap(v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText(v.toFixed(1) + '×', padL - 6, y + 4);
  }
  // 1.0x baseline
  ctx.strokeStyle = 'rgba(251,191,36,0.45)';
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(padL, yMap(1.0)); ctx.lineTo(W - padR, yMap(1.0)); ctx.stroke();
  ctx.setLineDash([]);

  ctx.textAlign = 'center';
  ctx.fillStyle = '#93a4c3';
  for (let i = 0; i < N; i++) {
    ctx.fillText(i + 1, xMap(i), H - 14);
  }
  ctx.fillStyle = '#cbd5e1';
  ctx.fillText('Num Threads', padL + cw / 2, H - 2);

  rels.forEach((arr, idx) => {
    if (!VISIBLE[idx]) return;
    ctx.beginPath();
    arr.forEach((v, i) => {
      const x = xMap(i), y = yMap(v);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = COLORS[idx];
    ctx.lineWidth = 2.4;
    ctx.stroke();
    arr.forEach((v, i) => {
      ctx.fillStyle = COLORS[idx];
      ctx.beginPath();
      ctx.arc(xMap(i), yMap(v), 3.4, 0, Math.PI * 2);
      ctx.fill();
    });
  });

  c.onmousemove = (ev) => {
    const rect = c.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const idx = Math.max(0, Math.min(N - 1, Math.round(((mx - padL) / cw) * (N - 1))));
    let html = `<div class="tt-title">${idx + 1} Thread — Speedup vs 1T</div>`;
    rels.forEach((arr, i) => {
      if (!VISIBLE[i]) return;
      html += `<div class="tt-row"><span style="color:${COLORS[i]}">● ${SHORT[i]}</span><b>${arr[idx].toFixed(2)}×</b></div>`;
    });
    tt.innerHTML = html;
    tt.style.display = 'block';
    tt.style.left = Math.min(window.innerWidth - 240, ev.clientX + 14) + 'px';
    tt.style.top = Math.max(10, ev.clientY - 20) + 'px';
  };
  c.onmouseleave = () => { tt.style.display = 'none'; };
}

function drawSceneLine(sceneId) {
  const c = document.getElementById('line_' + sceneId);
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth || 560, H = 230;
  c.width = W * dpr; c.height = H * dpr;
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const seriesList = H2H.map(eng => eng.scenes.find(s => s.id === sceneId).series_ms);
  const steps = seriesList[0].length;
  let maxV = 0.05;
  seriesList.forEach((s, idx) => {
    if (!VISIBLE[idx]) return;
    for (const v of s) if (v > maxV) maxV = v;
  });
  maxV *= 1.12;

  const padL = 48, padR = 14, padT = 12, padB = 24;
  const cw = W - padL - padR, ch = H - padT - padB;
  ctx.strokeStyle = 'rgba(148,163,184,0.14)';
  ctx.fillStyle = '#93a4c3';
  ctx.font = '11px ui-monospace, Consolas, monospace';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const v = (maxV / 4) * i;
    const y = padT + ch - (v / maxV) * ch;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText(v.toFixed(2), padL - 6, y + 4);
  }
  seriesList.forEach((s, idx) => {
    if (!VISIBLE[idx]) return;
    ctx.beginPath();
    s.forEach((v, i) => {
      const x = padL + (i / (steps - 1)) * cw;
      const y = padT + ch - (v / maxV) * ch;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = COLORS[idx];
    ctx.lineWidth = idx === 2 ? 2.3 : 1.8;
    ctx.stroke();
  });
}

function drawRaycastBar() {
  const c = document.getElementById('raycastBar');
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth || 560, H = 230;
  c.width = W * dpr; c.height = H * dpr;
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const vals = H2H.map(e => e.raycast.rays_per_sec / 1e6);
  const maxV = Math.max(...vals) * 1.2;
  const padL = 135, padR = 72, padT = 18, padB = 18;
  const cw = W - padL - padR, ch = H - padT - padB;
  const rowH = ch / vals.length;

  vals.forEach((v, i) => {
    const y = padT + i * rowH;
    ctx.fillStyle = '#e2e8f0';
    ctx.font = '12px system-ui';
    ctx.textAlign = 'right';
    ctx.fillText(SHORT[i], padL - 10, y + rowH * 0.56);
    const w = Math.max(5, (v / maxV) * cw);
    ctx.fillStyle = COLORS[i];
    ctx.fillRect(padL, y + rowH * 0.22, w, rowH * 0.52);
    ctx.fillStyle = '#e2e8f0';
    ctx.font = 'bold 12px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(`${v.toFixed(2)}M/s`, padL + w + 8, y + rowH * 0.56);
  });
}

// Populate 1..12T Table
const stBody = document.querySelector('#scaleTable tbody');
const N = SCALE[0].discrete_sps.length;
for (let i = 0; i < N; i++) {
  const ds = SCALE.map(e => e.discrete_sps[i]);
  const cs = SCALE.map(e => e.ccd_sps[i]);
  const maxD = Math.max(...ds), maxC = Math.max(...cs);
  let tr = `<tr><td class="num"><strong>${i + 1}T</strong></td>`;
  for (let ei = 0; ei < 4; ei++) {
    tr += `<td class="num ${ds[ei] === maxD ? 'win' : ''}">${ds[ei].toFixed(1)}</td>`;
    tr += `<td class="num ${cs[ei] === maxC ? 'win' : ''}">${cs[ei].toFixed(1)}</td>`;
  }
  tr += '</tr>';
  stBody.innerHTML += tr;
}

function openLightbox(src) {
  document.getElementById('lightboxImg').src = src;
  document.getElementById('lightbox').classList.add('open');
}

function drawAll() {
  drawScalingAbs();
  drawScalingRel();
  drawSceneLine('dense_pile_1000');
  drawSceneLine('pyramid_3d');
  drawSceneLine('multi_island_grid');
  drawRaycastBar();
}
window.addEventListener('resize', drawAll);
drawAll();
</script>
</body>
</html>
'@

$finalHtml = $html.Replace('__SCALE_JSON__', $scaleBundle).Replace('__H2H_JSON__', $h2hBundle)
Set-Content -Path $outPath -Value $finalHtml -Encoding UTF8
Write-Output "Updated Jolt-style report: $outPath ($((Get-Item $outPath).Length) bytes)"
