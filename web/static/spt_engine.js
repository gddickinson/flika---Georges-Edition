// JavaScript ports of four small pieces of flika's single-particle pipeline, kept line-for-line close to the Python:
//   wavelet()       flika/spt/detection/thunderstorm.py  WaveletFilter.apply (a trous B-spline, np.convolve 'same')
//   threshold()     compute_threshold_expression for '<k>*std(Wave.F1)' (population std, as np.std)
//   localMax()      LocalMaximumDetector.detect (skimage peak_local_max, min_distance 1, border 3)
//   linkParticles() flika/spt/linking/greedy_linker.py  link_particles(method='iterative')
//   msdSingle(), msdEnsemble(), fitMsdLinear()  flika/utils/msd.py
// engines.test.mjs checks every function against tests/fixtures/demo_cases.json (written by the Python originals).

// np.convolve(x, h, mode='same') for len(x) >= len(h): the centred len(x) samples of the full convolution.
export function convolveSame(x, h) {
  const n = x.length, L = h.length, off = (L - 1) >> 1, out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const m = i + off;                      // index into the full convolution
    let s = 0;
    for (let k = 0; k < L; k++) { const j = m - k; if (j >= 0 && j < n) s += h[k] * x[j]; }
    out[i] = s;
  }
  return out;
}

// WaveletFilter(scale, order).apply(image): returns the last wavelet plane (approximation_{j} - approximation_{j+1}).
export function wavelet(img, h, w, scale = 2, order = 3) {
  const base = order === 1 ? [0.25, 0.5, 0.25] : [1 / 16, 1 / 4, 3 / 8, 1 / 4, 1 / 16];
  let approx = Float64Array.from(img), wave = new Float64Array(h * w);
  for (let j = 0; j < scale; j++) {
    const step = 2 ** j, kern = new Float64Array((base.length - 1) * step + 1);
    base.forEach((v, k) => { kern[k * step] = v; });
    const temp = new Float64Array(h * w), next = new Float64Array(h * w);
    for (let r = 0; r < h; r++) temp.set(convolveSame(approx.subarray(r * w, r * w + w), kern), r * w);
    const col = new Float64Array(h);
    for (let c = 0; c < w; c++) {
      for (let r = 0; r < h; r++) col[r] = temp[r * w + c];
      const out = convolveSame(col, kern);
      for (let r = 0; r < h; r++) next[r * w + c] = out[r];
    }
    for (let i = 0; i < h * w; i++) wave[i] = approx[i] - next[i];
    approx = next;
  }
  return wave;
}

export function mean(a) { let s = 0; for (const v of a) s += v; return s / a.length; }
export function std(a) { const m = mean(a); let s = 0; for (const v of a) s += (v - m) * (v - m); return Math.sqrt(s / a.length); }
export const threshold = (f1, factor = 1) => factor * std(f1);

// peak_local_max(image, min_distance=1, threshold_abs=t, exclude_border=3): 3x3 maximum filter (edges 'nearest'),
// pixel equal to its local max and > t, not within 3 px of the edge; highest first. Returns [[row, col], ...].
export function localMax(img, h, w, t, border = 3) {
  const at = (r, c) => img[Math.min(h - 1, Math.max(0, r)) * w + Math.min(w - 1, Math.max(0, c))];
  const cand = [];
  let allEqual = true;
  for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) {
    let m = -Infinity;
    for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) m = Math.max(m, at(r + dr, c + dc));
    const v = img[r * w + c];
    if (v !== m) { allEqual = false; continue; }
    if (v > t && r >= border && r < h - border && c >= border && c < w - border) cand.push([r, c, v]);
  }
  if (allEqual) return [];
  cand.sort((a, b) => b[2] - a[2]);           // stable, like argsort(-intensity, kind='stable')
  return cand.map(([r, c]) => [r, c]);
}

// link_particles(locs, max_distance, max_gap) with the iterative method. locs: [[frame, x, y], ...].
// Returns tracks as lists of row indices into locs (min_track_length 1).
export function linkParticles(locs, maxDistance = 5, maxGap = 1) {
  if (!locs.length) return [];
  const frameOf = locs.map(l => Math.trunc(l[0]));
  const frames = [...new Set(frameOf)].sort((a, b) => a - b), maxFrame = frames[frames.length - 1];
  const idxByFrame = Array.from({ length: maxFrame + 1 }, () => []);
  frameOf.forEach((f, i) => idxByFrame[f].push(i));
  const remaining = idxByFrame.map(ix => ix.map(() => true));
  const tracks = [];
  for (const f of frames) {
    for (let local = 0; local < idxByFrame[f].length; local++) {
      if (!remaining[f][local]) continue;
      remaining[f][local] = false;
      const start = idxByFrame[f][local], track = [start], queue = [start];
      while (queue.length) {
        const cur = queue.shift(), pt = locs[cur], cf = frameOf[cur];
        for (let dt = 1; dt < maxGap + 2; dt++) {
          const nf = cf + dt;
          if (nf > maxFrame) break;
          let best = -1, bestD = Infinity;
          idxByFrame[nf].forEach((gi, li) => {
            if (!remaining[nf][li]) return;
            const dx = locs[gi][1] - pt[1], dy = locs[gi][2] - pt[2], d = Math.sqrt(dx * dx + dy * dy);
            if (d < bestD) { bestD = d; best = li; }
          });
          if (best >= 0 && bestD < maxDistance) {
            remaining[nf][best] = false;
            const nxt = idxByFrame[nf][best];
            track.push(nxt); queue.push(nxt);
            break;
          }
        }
      }
      tracks.push(track);
    }
  }
  return tracks;
}

// msd_single_track(positions, max_lag=None): lags 1..min(max(n//4, 2), n-1).
export function msdSingle(pos, maxLag = null) {
  const n = pos.length;
  if (n < 2) return { lags: [], msd: [], counts: [] };
  const top = Math.min(maxLag ?? Math.max(Math.floor(n / 4), 2), n - 1);
  const lags = [], msd = [], counts = [];
  for (let lag = 1; lag <= top; lag++) {
    let s = 0;
    for (let i = lag; i < n; i++) {
      const dx = pos[i][0] - pos[i - lag][0], dy = pos[i][1] - pos[i - lag][1];
      s += dx * dx + dy * dy;
    }
    lags.push(lag); msd.push(s / (n - lag)); counts.push(n - lag);
  }
  return { lags, msd, counts };
}

// msd_ensemble(tracks): count-weighted mean MSD per lag and its standard error.
export function msdEnsemble(tracksPos, maxLag = null) {
  const byLag = new Map();
  for (const pos of tracksPos) {
    if (pos.length < 2) continue;
    const r = msdSingle(pos, maxLag);
    r.lags.forEach((lag, i) => { if (!byLag.has(lag)) byLag.set(lag, []); byLag.get(lag).push([r.msd[i], r.counts[i]]); });
  }
  const lags = [...byLag.keys()].sort((a, b) => a - b), meanOut = [], sem = [];
  for (const lag of lags) {
    const e = byLag.get(lag), W = e.reduce((s, [, c]) => s + c, 0);
    if (W > 0) {
      const wm = e.reduce((s, [v, c]) => s + v * c, 0) / W;
      const se = e.length > 1 ? Math.sqrt(e.reduce((s, [v, c]) => s + c * (v - wm) ** 2, 0) / W / e.length) : 0;
      meanOut.push(wm); sem.push(se);
    } else { meanOut.push(0); sem.push(0); }
  }
  return { lags, mean: meanOut, sem };
}

// fit_msd_linear(lags, msd, ndim=2): slope of a least-squares line through the first <= 10 points / (2 ndim), >= 0.
export function fitMsdLinear(lags, msd, ndim = 2) {
  if (lags.length < 2) return 0;
  const n = Math.min(lags.length, 10), x = lags.slice(0, n), y = msd.slice(0, n);
  const mx = mean(x), my = mean(y);
  let sxy = 0, sxx = 0;
  for (let i = 0; i < n; i++) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) ** 2; }
  return Math.max(sxy / sxx / (2 * ndim), 0);
}
