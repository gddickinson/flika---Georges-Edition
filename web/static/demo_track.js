// Demo tab 2: greedy nearest-neighbour linking of random walks, then per-track and ensemble MSD with a linear fit.
import { slider } from './core.js';
import { linkParticles, msdSingle, msdEnsemble, fitMsdLinear } from './spt_engine.js';
import { checkLinking } from './verify.js';
import { walkers } from './demo_sim.js';
import { drawTracks, linePlot, css } from './plot.js';
import { badge, caseSelect, fmt } from './demo.js';

export function render(host, data) {
  const cases = data.linking;
  host.innerHTML = `<div class="demo-grid"><div class="panel">${caseSelect('t-case', cases)}
    <div id="t-ctl" class="ctls"></div><div id="t-rand" class="ctls"></div></div>
    <div class="panel"><div id="t-badge"></div><div id="t-kv" class="kvs"></div></div></div>
    <div class="panel canv"><figure><canvas id="t-field" aria-label="Linked tracks"></canvas>
      <figcaption>Linked tracks in the 40 x 40 px field, one colour per track (single dots: one-point tracks).</figcaption></figure>
    <figure><canvas id="t-msd" class="plot" aria-label="Ensemble MSD against lag"></canvas>
      <figcaption>Ensemble MSD of tracks with 4 or more points (dots); dashed: 4·D·lag with D from the fitted slope of the first 10 lags.</figcaption></figure></div>`;
  const $ = id => host.querySelector('#' + id);
  const st = { k: 0, maxd: cases[0].max_distance, gap: cases[0].max_gap, n: 8, D: 0.6, seed: 3 };
  let locs = null, Dtrue = null;
  const ctl = $('t-ctl'), rnd = $('t-rand');
  const sD = slider(ctl, { id: 't-maxd', label: 'max_distance (px)', min: 1, max: 10, step: 0.5, value: st.maxd, fmt: v => v.toFixed(1) },
    v => { st.maxd = v; run(); });
  const sG = slider(ctl, { id: 't-gap', label: 'max_gap (frames)', min: 0, max: 4, value: st.gap }, v => { st.gap = v; run(); });
  slider(rnd, { id: 't-n', label: 'Particles', min: 1, max: 25, value: st.n }, v => { st.n = v; regen(); });
  slider(rnd, { id: 't-D', label: 'True D (px²/frame)', min: 0.1, max: 3, step: 0.1, value: st.D, fmt: v => v.toFixed(1) },
    v => { st.D = v; regen(); });
  slider(rnd, { id: 't-seed', label: 'Random seed', min: 1, max: 99, value: st.seed }, v => { st.seed = v; regen(); });

  function regen() { locs = walkers(st.seed, st.n, st.D); Dtrue = st.D; run(); }
  function pick() {
    const v = $('t-case').value;
    rnd.hidden = v !== 'random';
    if (v === 'random') { // link_particles defaults: max_distance 5, max_gap 1
      st.k = null; sD.value = 5; sD.dispatchEvent(new Event('input'));
      sG.value = 1; sG.dispatchEvent(new Event('input')); regen(); return;
    }
    st.k = +v; const c = cases[st.k];
    sD.value = c.max_distance; sD.dispatchEvent(new Event('input'));
    sG.value = c.max_gap; sG.dispatchEvent(new Event('input'));
    locs = c.locs; Dtrue = c.D_true;
    run();
  }
  function run() {
    if (!locs) return;
    const c = st.k === null ? null : cases[st.k];
    const asSaved = c && st.maxd === c.max_distance && st.gap === c.max_gap;
    let tracks, ens, res = null;
    const long = () => tracks.filter(t => t.length >= 4).map(t => t.map(i => locs[i].slice(1, 3)));
    if (asSaved) ({ tracks, ensemble: ens } = res = checkLinking(c));
    else { tracks = linkParticles(locs, st.maxd, st.gap); ens = msdEnsemble(long()); }
    const L = long(), D = fitMsdLinear(ens.lags, ens.mean);
    const perD = L.map(p => { const r = msdSingle(p); return fitMsdLinear(r.lags, r.msd); });
    const med = perD.length ? [...perD].sort((a, b) => a - b)[Math.floor(perD.length / 2)] : null;
    $('t-badge').innerHTML = badge(res);
    $('t-kv').innerHTML = [[locs.length, 'localisations'], [tracks.length, 'tracks'], [L.length, 'tracks with 4+ points'],
      [fmt(D), 'D from ensemble MSD'], [fmt(med), 'median per-track D'], [fmt(Dtrue, 1), 'true D used to simulate']]
      .map(([v, k]) => `<div><b>${v}</b><span>${k}</span></div>`).join('');
    drawTracks($('t-field'), tracks.map(t => t.map(i => locs[i].slice(1, 3))));
    const n = Math.min(ens.lags.length, 10);
    linePlot($('t-msd'), [
      { x: ens.lags, y: ens.mean, color: css('--accent'), dots: true },
      { x: ens.lags.slice(0, n), y: ens.lags.slice(0, n).map(l => 4 * D * l), color: css('--accent2'), dash: [6, 4] },
    ], { xlabel: 'lag (frames)', ylabel: 'MSD (px²)' });
  }
  $('t-case').addEventListener('change', pick);
  pick();
}
