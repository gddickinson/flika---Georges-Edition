// Seeded generators for the demo's "random" inputs, made in the browser (same recipes as
// scripts/make_demo_fixture.py, but with a JavaScript random generator, so the numbers differ from the fixture).
import { rng } from './core.js';

function normal(r) { // Box-Muller
  const u = 1 - r(), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function poisson(r, lam) {
  if (lam > 60) return Math.max(0, Math.round(lam + Math.sqrt(lam) * normal(r)));
  const L = Math.exp(-lam);
  let k = 0, p = 1;
  do { k++; p *= r(); } while (p > L);
  return k - 1;
}

// Gaussian spots (sigma 1.3 px) on a background of 20 photons, Poisson noise; returns {image, h, w, truth}.
export function spotsImage(seed, n = 12, photons = 260, h = 64, w = 64, sigma = 1.3, bg = 20, margin = 6) {
  const r = rng(seed), truth = [];
  for (let i = 0; i < n; i++) truth.push([margin + r() * (h - 2 * margin), margin + r() * (w - 2 * margin)]);
  const image = new Array(h * w), amp = photons / (2 * Math.PI * sigma * sigma);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let lam = bg;
    for (const [ty, tx] of truth) lam += amp * Math.exp(-((y - ty) ** 2 + (x - tx) ** 2) / (2 * sigma * sigma));
    image[y * w + x] = poisson(r, lam);
  }
  return { image, h, w, truth };
}

// n random walks in a 40 x 40 px field over 30 frames (step std sqrt(2D) per axis), 10% of detections dropped.
export function walkers(seed, n = 8, D = 0.6, frames = 30, size = 40, pMiss = 0.1) {
  const r = rng(seed), rows = [];
  for (let k = 0; k < n; k++) {
    const start = Math.floor(r() * Math.floor(frames / 3));
    const len = Math.floor(frames / 2) + Math.floor(r() * (frames - start - Math.floor(frames / 2) + 1));
    let x = 5 + r() * (size - 10), y = 5 + r() * (size - 10);
    for (let f = start; f < start + len; f++) {
      if (r() >= pMiss) rows.push([f, +x.toFixed(4), +y.toFixed(4)]);
      x += Math.sqrt(2 * D) * normal(r); y += Math.sqrt(2 * D) * normal(r);
    }
  }
  return rows.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
}

// A 300-frame fluorescence trace: baseline 100, four transients (exponential decay, tau 12 frames), Gaussian noise.
export function calciumTrace(seed, noise = 2, n = 300, f0 = 100, tau = 12) {
  const r = rng(seed), ev = [[60, 0.8], [140, 0.5], [150, 0.6], [230, 1.2]];
  return Array.from({ length: n }, (_, t) => {
    let f = f0;
    for (const [t0, a] of ev) if (t >= t0) f += f0 * a * Math.exp(-(t - t0) / tau);
    return +(f + noise * normal(r)).toFixed(4);
  });
}
