// Demo tab 3: calcium dF/F (baseline = first 30 frames) and transient detection on a 300-frame trace.
import { slider, esc, list } from './core.js';
import { computeDff, detectEvents, calciumStats } from './calcium_engine.js';
import { std } from './spt_engine.js';
import { checkCalcium } from './verify.js';
import { calciumTrace } from './demo_sim.js';
import { linePlot, css } from './plot.js';
import { badge, caseSelect, fmt } from './demo.js';

const METHODS = ['mean', 'median', 'percentile'];

export function render(host, data) {
  const cases = data.calcium;
  host.innerHTML = `<div class="demo-grid"><div class="panel">${caseSelect('c-case', cases)}
    <label for="c-method">Baseline F0 (first 30 frames)</label><select id="c-method">${list(METHODS, m => `<option>${m}</option>`)}</select>
    <div id="c-ctl" class="ctls"></div><div id="c-rand" class="ctls"></div></div>
    <div class="panel"><div id="c-badge"></div><div id="c-kv" class="kvs"></div></div></div>
    <div class="panel"><canvas id="c-plot" class="plot" aria-label="dF/F trace with threshold and detected events"></canvas>
    <p class="small mute">dF/F trace (green), threshold = k x std of the first 30 frames of dF/F (dashed), detected events shaded.</p>
    <div class="scroll"><table><thead><tr><th>#</th><th>Start</th><th>Peak</th><th>End</th><th>Amplitude</th><th>Duration</th>
    <th>Rise</th><th>Decay</th><th>Area</th></tr></thead><tbody id="c-ev"></tbody></table></div></div>`;
  const $ = id => host.querySelector('#' + id);
  const st = { k: 0, method: 'mean', thr: 2, mind: 3, mini: 5, noise: 3, seed: 5 };
  let trace = null;
  const ctl = $('c-ctl'), rnd = $('c-rand');
  const s = {
    thr: slider(ctl, { id: 'c-thr', label: 'Threshold k (x std)', min: 0.5, max: 8, step: 0.5, value: st.thr, fmt: v => v.toFixed(1) }, v => { st.thr = v; run(); }),
    mind: slider(ctl, { id: 'c-mind', label: 'min_duration (frames)', min: 1, max: 20, value: st.mind }, v => { st.mind = v; run(); }),
    mini: slider(ctl, { id: 'c-mini', label: 'min_interval (frames)', min: 0, max: 30, value: st.mini }, v => { st.mini = v; run(); }),
  };
  slider(rnd, { id: 'c-noise', label: 'Noise (F units, baseline 100)', min: 0.5, max: 15, step: 0.5, value: st.noise, fmt: v => v.toFixed(1) },
    v => { st.noise = v; regen(); });
  slider(rnd, { id: 'c-seed', label: 'Random seed', min: 1, max: 99, value: st.seed }, v => { st.seed = v; regen(); });
  const set = (sl, v) => { sl.value = v; sl.dispatchEvent(new Event('input')); };

  function regen() { trace = calciumTrace(st.seed, st.noise); run(); }
  function pick() {
    const v = $('c-case').value;
    rnd.hidden = v !== 'random';
    if (v === 'random') { // detect_calcium_events defaults: threshold 2, min_duration 3, min_interval 5
      st.k = null; st.method = 'mean'; $('c-method').value = 'mean';
      set(s.thr, 2); set(s.mind, 3); set(s.mini, 5); regen(); return;
    }
    st.k = +v; const c = cases[st.k];
    st.method = c.method; $('c-method').value = c.method;
    set(s.thr, c.threshold); set(s.mind, c.min_duration); set(s.mini, c.min_interval);
    trace = c.trace;
    run();
  }
  function run() {
    if (!trace) return;
    const c = st.k === null ? null : cases[st.k];
    const asSaved = c && st.method === c.method && st.thr === c.threshold && st.mind === c.min_duration && st.mini === c.min_interval;
    let dff, events, stats, res = null;
    if (asSaved) ({ dff, events, stats } = res = checkCalcium(c));
    else {
      dff = computeDff(trace, 30, st.method);
      events = detectEvents(dff, st.thr, st.mind, st.mini);
      stats = calciumStats(events);
    }
    const sd = std(dff.slice(0, Math.max(3, Math.floor(dff.length / 10))));
    $('c-badge').innerHTML = badge(res);
    $('c-kv').innerHTML = [[stats.n_events, 'events (4 transients simulated, two 10 frames apart)'],
      [fmt(stats.mean_amplitude), 'mean amplitude (dF/F)'], [fmt(stats.mean_duration, 1), 'mean duration (frames)'],
      [fmt(stats.mean_interval, 1), 'mean interval (frames)']]
      .map(([v, k]) => `<div><b>${v}</b><span>${esc(k)}</span></div>`).join('');
    linePlot($('c-plot'), [{ x: dff.map((_, i) => i), y: dff, color: css('--accent'), width: 1.2 }], {
      xlabel: 'frame', ylabel: 'dF/F', hlines: [{ y: st.thr * sd, color: css('--accent2') }],
      bands: events.map(e => ({ x0: e.start, x1: e.end, color: 'rgba(88,180,255,.18)' })) });
    $('c-ev').innerHTML = events.length ? list(events, (e, i) => `<tr><td>${i + 1}</td><td>${e.start}</td><td>${e.peak}</td>
      <td>${e.end}</td><td>${fmt(e.amplitude)}</td><td>${e.duration}</td><td>${e.rise_time}</td><td>${e.decay_time}</td>
      <td>${fmt(e.area, 2)}</td></tr>`) : '<tr><td colspan="9" class="mute">No events.</td></tr>';
  }
  $('c-case').addEventListener('change', pick);
  $('c-method').addEventListener('change', e => { st.method = e.target.value; run(); });
  pick();
}
