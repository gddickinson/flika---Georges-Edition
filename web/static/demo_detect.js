// Demo tab 1: ThunderSTORM-style spot detection (wavelet filter, std threshold, local maxima) on a 64 x 64 frame.
import { slider } from './core.js';
import { wavelet, threshold, localMax } from './spt_engine.js';
import { checkDetection } from './verify.js';
import { spotsImage } from './demo_sim.js';
import { drawImage, css } from './plot.js';
import { badge, caseSelect, fmt } from './demo.js';

// Detected peaks matched to true spots within 2 px (each true spot used once, nearest first).
function match(peaks, truth, tol = 2) {
  const used = new Set();
  let hits = 0;
  for (const [r, c] of peaks) {
    let best = -1, bd = tol;
    truth.forEach(([y, x], i) => { const d = Math.hypot(y - r, x - c); if (!used.has(i) && d <= bd) { bd = d; best = i; } });
    if (best >= 0) { used.add(best); hits++; }
  }
  return hits;
}

export function render(host, data) {
  const cases = data.detection;
  host.innerHTML = `<div class="demo-grid"><div class="panel">${caseSelect('d-case', cases)}
    <div id="d-ctl" class="ctls"></div><div id="d-rand" class="ctls"></div></div>
    <div class="panel"><div id="d-badge"></div><div id="d-kv" class="kvs"></div>
    <p class="legend"><i style="background:${css('--accent3')}"></i>true spot (circle) <i style="background:${css('--accent')}"></i>detected (cross)</p></div></div>
    <div class="panel canv"><figure><canvas id="d-raw" aria-label="Raw frame with true and detected spots"></canvas>
      <figcaption>Raw frame (photons, Poisson noise): circles are the true positions, crosses the detections.</figcaption></figure>
    <figure><canvas id="d-f1" aria-label="Wavelet-filtered frame"></canvas>
      <figcaption>Wavelet-filtered image (what the threshold and the local-maximum search see).</figcaption></figure></div>`;
  const $ = id => host.querySelector('#' + id);
  const st = { k: 0, scale: cases[0].scale, factor: cases[0].factor, n: 12, photons: 260, seed: 7 };
  let img = null;
  const ctl = $('d-ctl'), rnd = $('d-rand');
  const sScale = slider(ctl, { id: 'd-scale', label: 'Wavelet scale', min: 1, max: 3, value: st.scale }, v => { st.scale = v; run(); });
  const sFac = slider(ctl, { id: 'd-fac', label: 'Threshold: k x std(Wave.F1), k =', min: 0.5, max: 4, step: 0.5, value: st.factor, fmt: v => v.toFixed(1) },
    v => { st.factor = v; run(); });
  slider(rnd, { id: 'd-n', label: 'Spots', min: 2, max: 40, value: st.n }, v => { st.n = v; regen(); });
  slider(rnd, { id: 'd-ph', label: 'Photons per spot', min: 40, max: 800, step: 20, value: st.photons }, v => { st.photons = v; regen(); });
  slider(rnd, { id: 'd-seed', label: 'Random seed', min: 1, max: 99, value: st.seed }, v => { st.seed = v; regen(); });

  function regen() { img = spotsImage(st.seed, st.n, st.photons); run(); }
  function pick() {
    const v = $('d-case').value;
    rnd.hidden = v !== 'random';
    if (v === 'random') { // defaults of ThunderSTORMDetector: scale 2, std(Wave.F1)
      st.k = null; sScale.value = 2; sScale.dispatchEvent(new Event('input'));
      sFac.value = 1; sFac.dispatchEvent(new Event('input')); regen(); return;
    }
    st.k = +v; const c = cases[st.k];
    st.scale = c.scale; st.factor = c.factor;
    sScale.value = c.scale; sScale.dispatchEvent(new Event('input'));
    sFac.value = c.factor; sFac.dispatchEvent(new Event('input'));
    img = c;
    run();
  }
  function run() {
    if (!img) return;
    const c = st.k === null ? null : cases[st.k];
    const fixtureAsSaved = c && st.scale === c.scale && st.factor === c.factor;
    let f1, t, peaks, res = null;
    if (fixtureAsSaved) ({ f1, t, peaks } = res = checkDetection(c));
    else {
      f1 = wavelet(img.image, img.h, img.w, st.scale, 3);
      t = threshold(f1, st.factor);
      peaks = localMax(f1, img.h, img.w, t);
    }
    const hits = match(peaks, img.truth);
    $('d-badge').innerHTML = badge(res);
    $('d-kv').innerHTML = [[img.truth.length, 'true spots'], [peaks.length, 'detected'], [hits, 'within 2 px of a true spot'],
      [peaks.length - hits, 'extra detections'], [fmt(t, 2), 'threshold (wavelet units)']]
      .map(([v, k]) => `<div><b>${v}</b><span>${k}</span></div>`).join('');
    drawImage($('d-raw'), img.image, img.h, img.w, { marks: [
      { pts: img.truth, color: css('--accent3'), kind: 'circle' }, { pts: peaks, color: css('--accent'), kind: 'cross' }] });
    drawImage($('d-f1'), f1, img.h, img.w, { marks: [{ pts: peaks, color: css('--accent'), kind: 'cross' }] });
  }
  $('d-case').addEventListener('change', pick);
  pick();
}
