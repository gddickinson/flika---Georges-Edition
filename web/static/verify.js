// Runs the JavaScript ports on one fixture case (tests/fixtures/demo_cases.json) and compares with the outputs saved
// from flika's Python functions. Used by engines.test.mjs (Node) and by the demo page ("matches the Python" badge).
import { wavelet, threshold, localMax, linkParticles, msdSingle, msdEnsemble, fitMsdLinear } from './spt_engine.js';
import { computeDff, detectEvents, calciumStats } from './calcium_engine.js';

const TOL = 1e-9;
export const close = (a, b, tol = TOL) => (a === null && b === null)
  || (typeof a === 'number' && typeof b === 'number' && Math.abs(a - b) <= tol * Math.max(1, Math.abs(a), Math.abs(b)));
const allClose = (a, b) => a.length === b.length && a.every((v, i) => close(v, b[i]));
const sameJSON = (a, b) => JSON.stringify(a) === JSON.stringify(b);

export function checkDetection(c) {
  const f1 = wavelet(c.image, c.h, c.w, c.scale, 3);
  let sum = 0, abs = 0;
  for (const v of f1) { sum += v; abs += Math.abs(v); }
  const sample = [];
  for (let i = 0; i < f1.length; i += 97) sample.push(f1[i]);
  const t = threshold(f1, c.factor);
  const peaks = localMax(f1, c.h, c.w, t);
  const checks = {
    'wavelet image': close(sum, c.f1_sum, 1e-7) && close(abs, c.f1_abs_sum) && allClose(sample, c.f1_sample),
    threshold: close(t, c.threshold),
    'detected peaks': sameJSON(peaks, c.peaks),
  };
  return { ok: Object.values(checks).every(Boolean), checks, f1, t, peaks };
}

export function checkLinking(c) {
  const tracks = linkParticles(c.locs, c.max_distance, c.max_gap);
  const checks = { tracks: sameJSON(tracks, c.tracks), 'per-track MSD and D': true, 'ensemble MSD and D': true };
  const long = [];
  tracks.forEach((t, k) => {
    if (t.length < 4) return;
    const pos = t.map(i => c.locs[i].slice(1, 3)), r = msdSingle(pos), want = c.msd[String(k)];
    long.push(pos);
    if (!want || !sameJSON(r.lags, want.lags) || !allClose(r.msd, want.msd) || !sameJSON(r.counts, want.counts)
      || !close(fitMsdLinear(r.lags, r.msd), want.D)) checks['per-track MSD and D'] = false;
  });
  const e = msdEnsemble(long);
  if (!sameJSON(e.lags, c.ensemble.lags) || !allClose(e.mean, c.ensemble.mean) || !allClose(e.sem, c.ensemble.sem)
    || !close(fitMsdLinear(e.lags, e.mean), c.ensemble.D)) checks['ensemble MSD and D'] = false;
  return { ok: Object.values(checks).every(Boolean), checks, tracks, ensemble: e };
}

export function checkCalcium(c) {
  const dff = computeDff(c.trace, c.baseline_frames, c.method);
  const events = detectEvents(dff, c.threshold, c.min_duration, c.min_interval);
  const stats = calciumStats(events);
  const evOk = events.length === c.events.length && events.every((e, i) => Object.keys(c.events[i])
    .every(k => close(e[k], c.events[i][k])));
  const checks = { 'dF/F trace': allClose(dff, c.dff), events: evOk,
    statistics: Object.keys(c.stats).every(k => close(stats[k], c.stats[k])) };
  return { ok: Object.values(checks).every(Boolean), checks, dff, events, stats };
}
