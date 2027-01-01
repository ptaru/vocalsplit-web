// WordSync's made-up songs, which its own versions and VidCore are tested with too: all must give the same times. And whether the aligner is
// still WordSync's (see sync-wordsync.sh).
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { createQuiet } from '../align.js';
import { closing, isCopied, spell } from '../words.js';
import { createVoices, haveVoices } from '../voices.js';

const folder = new URL('cases/', import.meta.url), read = (name) => JSON.parse(readFileSync(new URL(name, folder), 'utf8'));
const expected = read('expected.json'), early = read('expected-early.json');

for (const name of readdirSync(folder).filter((file) => file.endsWith('.json') && !file.startsWith('expected'))) {
  {
    const song = read(name), { frames } = song;
    const lines = song.lines.map(({ time, words, backing }) => ({ time, backing, closing: backing ? null : closing(words.map((word) => `${word} `)), copied: isCopied(words), words: words.map(spell) }));
    const width = haveVoices(lines) ? 64 : 32, heard = new Float32Array(frames * width);
    [song.lead, song.backing].slice(0, width / 32).forEach(({ letters, starts, ends }, voice) => {
      const at = (frame, k) => frame * width + voice * 32 + k;
      for (let frame = 0; frame < frames; frame++) {
        heard.fill(-10, at(frame, 0), at(frame, 29));
        heard[at(frame, 0)] = -0.01;
        heard.fill(-4, at(frame, 29), at(frame, 32));
      }
      for (const [frame, k, value] of letters) heard[at(frame, k)] = value;
      for (const [frame, value] of starts) heard[at(frame, 29)] = value;
      for (const [frame, value] of ends) heard[at(frame, 30)] = value;
    });
    const powers = Array(frames).fill(1e-6);
    for (const [from, to, power] of song.loud) for (let frame = Math.max(0, from); frame < Math.min(frames, to); frame++) powers[frame] += power;
    const voices = createVoices(lines, frames), quiet = powers.map(createQuiet());
    const same = (found, wanted) => {
      assert.deepEqual(found.map((words) => words.length), wanted.map((words) => words.length));
      found.flat().forEach(({ start, end }, i) => {
        const [first, last] = wanted.flat()[i];
        assert(Math.abs(start - first) < 0.001 && Math.abs(end - last) < 0.001, `word ${i}: ${start} to ${end}, not ${first} to ${last}`);
      });
    };
    for (let from = 0; from < frames - 1; from += 150) {
      const to = Math.min(frames - 1, from + 150);
      voices.add(heard.subarray(from * width, to * width), quiet.slice(from, to), powers.slice(from, to));
    }
    const key = name.slice(0, -5);
    if (early[key]) same((voices.early() ?? []).filter(Boolean), early[key]);
    voices.add(heard.subarray((frames - 1) * width), quiet.slice(-1), powers.slice(-1));
    const { found } = voices.settle(new Float32Array(frames * 320));
    if (expected[key]) same(found, expected[key]);
    else assert.equal(found, null);
  }
}

const sync = spawnSync(fileURLToPath(new URL('../sync-wordsync.sh', import.meta.url)), ['--check'], { encoding: 'utf8' });
assert.equal(sync.status, 0, sync.stdout);
console.log('cases: ok');
