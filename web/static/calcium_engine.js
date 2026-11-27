// JavaScript port of the pure calcium-imaging functions in flika/process/calcium.py:
//   computeDff()      compute_dff(trace, baseline_frames=slice(0, nBase), baseline_method, percentile=10)
//   detectEvents()    detect_calcium_events(trace, threshold, min_duration, min_interval)
//   calciumStats()    compute_calcium_stats(events)
// engines.test.mjs checks them against tests/fixtures/demo_cases.json (written by the Python originals).
import { mean, std } from './spt_engine.js';

function median(a) {
  const s = [...a].sort((x, y) => x - y), n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}
// np.percentile with the default 'linear' method.
function percentile(a, q) {
  const s = [...a].sort((x, y) => x - y), pos = (s.length - 1) * q / 100, lo = Math.floor(pos), hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

export function computeDff(trace, nBase = null, method = 'mean', pct = 10) {
  const n = trace.length;
  const base = trace.slice(0, nBase ?? Math.max(1, Math.floor(n / 10)));
  const F0 = method === 'median' ? median(base) : method === 'percentile' ? percentile(base, pct) : mean(base);
  if (Math.abs(F0) < 1e-12) return trace.map(() => 0);
  return trace.map(v => (v - F0) / F0);
}

// Runs of frames above threshold x (std of the first 10% of the trace, at least 3 frames); a run shorter than
// minDuration is dropped, and so is one starting less than minInterval frames after the last accepted event's end.
export function detectEvents(trace, threshold = 2, minDuration = 3, minInterval = 5) {
  const n = trace.length;
  if (n < minDuration) return [];
  let sd = std(trace.slice(0, Math.max(3, Math.floor(n / 10))));
  if (sd < 1e-12) sd = std(trace);
  if (sd < 1e-12) return [];
  const t = threshold * sd, events = [];
  let i = 0;
  while (i < n) {
    if (!(trace[i] > t)) { i++; continue; }
    const start = i;
    while (i < n && trace[i] > t) i++;
    const end = i - 1, duration = end - start + 1;
    if (duration < minDuration) continue;
    if (events.length && start - events[events.length - 1].end < minInterval) continue;
    let peak = start;
    for (let k = start + 1; k <= end; k++) if (trace[k] > trace[peak]) peak = k;
    let area = 0;
    for (let k = start; k < end; k++) area += (trace[k] + trace[k + 1]) / 2;
    events.push({ start, peak, end, amplitude: trace[peak], duration, rise_time: peak - start,
      decay_time: end - peak, area });
  }
  return events;
}

export function calciumStats(events) {
  if (!events.length) {
    return { n_events: 0, mean_amplitude: null, mean_duration: null, mean_rise_time: null, mean_decay_time: null,
      mean_area: null, frequency: 0, mean_interval: null };
  }
  const m = k => mean(events.map(e => e[k]));
  const intervals = events.slice(1).map((e, i) => e.start - events[i].end);
  const span = events[events.length - 1].end - events[0].start + 1;
  return { n_events: events.length, mean_amplitude: m('amplitude'), mean_duration: m('duration'),
    mean_rise_time: m('rise_time'), mean_decay_time: m('decay_time'), mean_area: m('area'),
    frequency: span > 0 ? events.length / span : 0, mean_interval: intervals.length ? mean(intervals) : null };
}
