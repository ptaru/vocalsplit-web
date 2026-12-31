import assert from 'node:assert/strict';
import {createAligner} from '../align.js';
import {spell} from '../words.js';

// The later O is clearer. A long wait for it should only win for a timed vocalisation.
function second(word, time) {
  const words = [spell(word), spell('o')];
  const lp = new Float32Array(100 * 29).fill(-10);
  for (let frame = 0; frame < 100; frame++) lp[frame * 29] = -0.01;
  words[0].forEach((letter, i) => { lp[(10 + i) * 29 + letter] = -0.01; });
  lp[20 * 29 + words[1][0]] = -0.4;
  lp[80 * 29 + words[1][0]] = -0.01;
  const decoder = createAligner([{time, words}], 100, 29);
  for (const start of [0, 50]) {
    decoder.add(lp.slice(start * 29, (start + 50) * 29), Array(50).fill(false), Array(50).fill(1));
  }
  return decoder.finish()[0][1].start;
}

assert.equal(second('b', 0.2), 0.4 + 0.015);
assert.equal(second('o', 0.2), 1.6 + 0.015);
assert.equal(second('bo', 0.2), 0.4 + 0.015);
for (const word of ['ho', 'oho', 'hoho']) assert.equal(second(word, 0.2), 1.6 + 0.015);
assert.equal(second('o', null), 0.4 + 0.015);
