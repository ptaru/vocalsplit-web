import assert from 'node:assert/strict';
import {createAligner} from '../align.js';
import {isCopied, spell, split} from '../words.js';

for (const text of ['one two (one two)', 'One two, (one two!)', 'చిలిపి తలపు (చిలిపి తలపు)']) assert(isCopied(split(text)), text);
for (const text of ['one two one two', '(one two) one two', 'one two (one too)', 'one (one two)', '(one two)', 'one two']) assert(!isCopied(split(text)), text);

// Letters are heard where `sung` says, and the next line follows.
function align(first, sung, copied = true) {
  const lines = [{time: 0.2, words: split(first).map(spell), copied}, {time: 3, words: [spell('end')]}];
  const lp = new Float32Array(200 * 29).fill(-10), heard = [...sung, ['end', 150]];
  for (let frame = 0; frame < 200; frame++) lp[frame * 29] = -0.01;
  for (const [word, at] of heard) spell(word).forEach((letter, i) => { lp[(at + 2 * i) * 29 + letter] = -0.001; lp[(at + 2 * i) * 29] = -8; });
  const quiet = Array(200).fill(false), squares = Array(200).fill(1), aligner = createAligner(lines, 200, 29);
  let early = [];
  for (let at = 0; at < 200; at += 50) {
    aligner.add(lp.slice(at * 29, (at + 50) * 29), quiet.slice(0, 50), squares.slice(0, 50));
    if (!aligner.done) early = aligner.settled();
  }
  const found = aligner.finish();
  assert.deepEqual(early, found.slice(0, early.length));
  return found.map((line) => line.map(({start}) => Math.round((start - 0.015) / 0.02)));
}
const text = 'west bank (west bank)', once = [['west', 20], ['bank', 40]];
// A copy that is not sung lights up with the words it repeats, and one that is sung keeps its place.
assert.deepEqual(align(text, once), [[20, 40, 20, 40], [150]]);
assert.deepEqual(align(text, [...once, ['west', 80], ['bank', 100]]), [[20, 40, 80, 100], [150]]);
assert.notDeepEqual(align(text, once, false)[0], [20, 40, 20, 40]);
