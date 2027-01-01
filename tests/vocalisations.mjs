import assert from 'node:assert/strict';
import {createAligner} from '../align.js';
import {spell} from '../words.js';

// "La la la" and "la la la la la" in turn, with a longer breath only after the three, as in a song whose "la"s came out one early.
const SUNG = [[1533, 1579, 1629], [1699, 1747, 1791, 1819, 1863], [1911, 1961, 2009], [2079, 2127, 2171, 2197, 2245],
  [2295, 2339, 2389], [2461, 2509, 2553, 2581, 2625]].map((line) => line.map((at) => Math.round((at - 1400) / 2)));
const FRAMES = 700;

function starts(lines, early, prior) {
  const lp = new Float32Array(FRAMES * 29).fill(-7);
  for (let frame = 0; frame < FRAMES; frame++) lp[frame * 29] = -0.01;
  const [l, a] = spell('la');
  for (const at of SUNG.flat()) {
    lp[at * 29 + l] = lp[(at + 2) * 29 + a] = -0.1;
    lp[at * 29] = lp[(at + 2) * 29] = -2.3;
  }
  const decoder = createAligner(lines.map((count, i) => ({time: SUNG[i][0] * 0.02 - early, words: Array(count).fill(spell('la'))})), FRAMES, 29, prior);
  decoder.add(lp, Array(FRAMES).fill(false), Array(FRAMES).fill(1));
  return decoder.finish().map((words) => Math.round((words[0].start - 0.015) / 0.02));
}

const right = SUNG.map(([at]) => at);
assert.deepEqual(starts([3, 5, 3, 5, 3, 5], 0), right);
// Timestamps a little early, and "la"s written at the end that are not sung: they must not push the other lines out of place.
for (const extra of [0, 1, 2]) {
  for (const prior of [3, 8]) assert.deepEqual(starts([3, 5, 3, 5, 3, 5 + extra], 0.35, prior).slice(0, 4), right.slice(0, 4), `${extra} extra, prior ${prior}`);
}
