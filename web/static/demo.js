// Demo page: three tabs (detection, tracking, calcium), each running JavaScript ports of flika functions. Inputs are
// either fixture cases (with the outputs of flika's own Python saved next to them, compared live) or random inputs
// generated in the browser. Route: #/demo or #/demo/<tab>.
import { route, app, api, esc, list } from './core.js';

const TABS = [['detect', 'Spot detection', () => import('./demo_detect.js')],
  ['track', 'Tracking + MSD', () => import('./demo_track.js')],
  ['calcium', 'Calcium events', () => import('./demo_calcium.js')]];

// "Matches flika's Python" badge for a verify.js result, or a neutral note when there is no Python reference.
export function badge(res) {
  if (!res) return '<span class="badge na">No Python reference for these inputs or settings: JavaScript result only</span>';
  const parts = Object.entries(res.checks).map(([k, ok]) => `${esc(k)} ${ok ? 'same' : 'DIFFERENT'}`).join(' · ');
  return `<span class="badge ${res.ok ? 'ok' : 'bad'}">${res.ok ? 'Identical to flika\'s Python' : 'Differs from the Python'}: ${parts}</span>`;
}

// <select> of fixture cases plus a "random" entry; returns its HTML. Value: index or 'random'.
export const caseSelect = (id, cases) => `<label for="${id}">Input</label><select id="${id}">
  ${list(cases, (c, i) => `<option value="${i}">Fixture ${i + 1}: ${esc(c.name)}</option>`)}
  <option value="random">Random, generated in your browser</option></select>`;

export const fmt = (v, d = 3) => v === null || v === undefined || Number.isNaN(v) ? '-' : (+v).toFixed(d);

route('demo', async (args) => {
  const data = await api('/demo');
  const tab = TABS.find(t => t[0] === args[0]) || TABS[0];
  app().innerHTML = `<p class="kicker">Interactive demo</p><h1>Detect, track, measure</h1>
  <p class="lead">Three pieces of flika's analysis code, ported to JavaScript and running in your browser. The fixture
  inputs come with the results of flika's own Python functions (taken from the source by
  <code>scripts/make_demo_fixture.py</code>), and the page compares them as it runs; change a setting or pick a random
  input to explore beyond them.</p>
  <div class="seg" role="tablist" aria-label="Demo">${list(TABS, ([id, label]) =>
    `<button type="button" role="tab" data-tab="${id}" class="${id === tab[0] ? 'on' : ''}" aria-selected="${id === tab[0]}">${esc(label)}</button>`)}</div>
  <div id="demo-host"></div>
  <p class="small mute">Fixture written with numpy ${esc(data.generated_with.numpy)}, scipy ${esc(data.generated_with.scipy)},
  scikit-image ${esc(data.generated_with['scikit-image'])}. Sources: <a href="#/how">How it works</a>.</p>`;
  app().querySelectorAll('[data-tab]').forEach(b => b.addEventListener('click', () => {
    history.replaceState(null, '', '#/demo/' + b.dataset.tab);
    show(b.dataset.tab, data);
  }));
  await show(tab[0], data);
});

async function show(id, data) {
  const t = TABS.find(x => x[0] === id);
  app().querySelectorAll('[data-tab]').forEach(b => {
    b.classList.toggle('on', b.dataset.tab === id); b.setAttribute('aria-selected', b.dataset.tab === id);
  });
  const mod = await t[2]();
  mod.render(document.getElementById('demo-host'), data);
}
