// Node test: the JavaScript ports give the same results as flika's Python functions on every fixture case
// (tests/fixtures/demo_cases.json, written by scripts/make_demo_fixture.py from the flika source).
// Run: node web/static/engines.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { checkDetection, checkLinking, checkCalcium } from './verify.js';
import { convolveSame, localMax, linkParticles, msdSingle } from './spt_engine.js';
import { detectEvents } from './calcium_engine.js';

const data = JSON.parse(readFileSync(new URL('../../tests/fixtures/demo_cases.json', import.meta.url)));
let n = 0;
for (const [kind, fn] of [['detection', checkDetection], ['linking', checkLinking], ['calcium', checkCalcium]]) {
  for (const c of data[kind]) {
    const r = fn(c);
    assert.ok(r.ok, `${kind} / ${c.name}: ${JSON.stringify(r.checks)}`);
    n++;
  }
}
// hand checks
assert.deepEqual([...convolveSame([1, 2, 3, 4], [1, 1, 1])], [3, 6, 9, 7]);            // np.convolve(..., 'same')
assert.deepEqual(localMax(new Float64Array(49).fill(1), 7, 7, 0, 0), []);              // flat image: no peaks
assert.deepEqual(linkParticles([[0, 0, 0], [1, 1, 0], [3, 2, 0]], 5, 1), [[0, 1, 2]]); // gap of one frame closed
assert.deepEqual(linkParticles([[0, 0, 0], [1, 6, 0]], 5, 1), [[0], [1]]);              // too far: two tracks
assert.deepEqual(msdSingle([[0, 0], [1, 0], [2, 0], [3, 0]]).msd, [1, 4]);             // n//4 = 1 -> at least 2 lags
assert.equal(detectEvents([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).length, 0);   // flat trace: no events
console.log(`engines ok (${n} fixture cases identical to the Python)`);
