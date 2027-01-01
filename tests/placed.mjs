import assert from 'node:assert/strict';
import {createAligner} from '../align.js';
import {createVoices} from '../voices.js';
import {createLyrics} from '../lyrics.js';

// Ten lines of three words, a letter each, 4 s apart. As VidCore's placesLinesWithoutTimestampsEarly.
const FRAMES = 2200, LATE = 0.047;
const tokens = Array.from({length: 30}, (_, i) => (i * 7) % 26 + 3), at = (i) => 100 + Math.floor(i / 3) * 200 + (i % 3) * 30;
function hear(width) {
  const out = new Float32Array(FRAMES * width).fill(-10);
  for (let i = 0; i < FRAMES; i++) { out[i * width] = -0.01; if (width > 29) out.fill(0, i * width + 29, (i + 1) * width); }
  tokens.forEach((token, i) => { for (let f = at(i); f < at(i) + 5; f++) { out[f * width] = -10; out[f * width + token] = -0.01; } });
  return out;
}
const lyrics = (letters) => Array.from({length: 10}, (_, i) => ({time: null, words: letters.slice(3 * i, 3 * i + 3).map((letter) => [letter])}));
function placed(lines, frames, size, placing = true) {
  const aligner = createAligner(lines, FRAMES, 29, undefined, placing), heard = hear(29);
  for (let from = 0; from < frames; from += size) {
    const to = Math.min(frames, from + size), count = to - from;
    aligner.add(heard.slice(from * 29, to * 29), Array(count).fill(false), Array(count).fill(1));
  }
  return aligner.placed();
}
const found = placed(lyrics(tokens), 1500, 100);
assert(found.length >= 4 && found.length < 8);
found.forEach(([{start}], i) => assert(Math.abs(start - at(3 * i) * 0.02 - 0.015) < 0.05));
for (const size of [37, 1500]) assert.deepEqual(placed(lyrics(tokens), 1500, size), found, 'however the audio arrives');
assert.equal(placed(lyrics(tokens), 1500, 100, false).length, 0);
assert.equal(placed(lyrics(tokens.toReversed()), 2100, 100).length, 0, 'another song\'s');

// The whole song's answer is the same as if nothing had been placed, and a line waits for those above it.
{
  const voices = createVoices(lyrics(tokens), FRAMES), heard = hear(32);
  let early = null;
  for (let from = 0; from < FRAMES; from += 500) {
    const to = Math.min(FRAMES, from + 500), count = to - from;
    voices.add(heard.subarray(from * 32, to * 32), Array(count).fill(false), Array(count).fill(1));
    if (!voices.done) early = voices.early() ?? early;
  }
  const known = early.findIndex((words) => !words);
  assert(known >= 4 && early.slice(known).every((words) => !words));
  const whole = voices.settle(new Float32Array(FRAMES * 320)).found;
  assert.equal(whole.length, 10);
  whole.forEach(([{start}], i) => assert(Math.abs(start - at(3 * i) * 0.02 - 0.015 + LATE) < 0.03));
}

// With every third line a backing vocal, lines are still placed early, and the whole song's answer is the same.
{
  const own = hear(32), isBacking = (i) => i % 3 === 1, heard = new Float32Array(FRAMES * 64).fill(-10);
  for (let i = 0; i < FRAMES; i++) for (const voice of [0, 1]) {
    const line = Math.floor((i - 100) / 200), sings = i >= 100 && line < 10 && isBacking(line) === !!voice, to = i * 64 + voice * 32;
    if (sings) heard.set(own.subarray(i * 32, (i + 1) * 32), to);
    else { heard[to] = -0.01; heard.fill(0, to + 29, to + 32); }
  }
  const voices = createVoices(lyrics(tokens).map((line, i) => ({...line, backing: isBacking(i)})), FRAMES);
  let early = null;
  for (let from = 0; from < FRAMES; from += 500) {
    const to = Math.min(FRAMES, from + 500), count = to - from;
    voices.add(heard.subarray(from * 64, to * 64), Array(count).fill(false), Array(count).fill(1));
    if (!voices.done) early = voices.early() ?? early;
  }
  assert(early?.filter(Boolean).length >= 4);
  const whole = voices.settle(new Float32Array(FRAMES * 320)).found;
  whole.forEach(([{start}], i) => assert(Math.abs(start - at(3 * i) * 0.02 - 0.015 + LATE) < 0.03));
  early.forEach((words, i) => assert(!words || Math.abs(words[0].start - whole[i][0].start) < 0.03));
}

// On the page, lines without a place come last, are never lit, and can't be jumped to. The last with one goes out when it is over.
{
  class Element {
    children = []; classes = new Set(); style = {setProperty() {}}; offsetTop = 0; clientHeight = 0; offsetWidth = 10; text = '';
    classList = {add: (...n) => n.forEach((x) => this.classes.add(x)), remove: (...n) => n.forEach((x) => this.classes.delete(x)),
      contains: (n) => this.classes.has(n), toggle: (n, on) => (on ? this.classes.add(n) : this.classes.delete(n))};
    set className(names) { this.classes = new Set(names.split(' ')); }
    set textContent(text) { this.children = []; this.text = text; }
    get textContent() { return this.text + this.children.map((child) => child.textContent ?? child).join(''); }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.text = ''; this.children = children; }
    setAttribute() {} removeAttribute() {} addEventListener() {} scrollTo() {}
  }
  globalThis.document = {createElement: () => new Element()};
  globalThis.getComputedStyle = () => ({fontSize: '10px'});
  const page = new Element(), jumps = [], view = createLyrics(page, {seek: (time) => jumps.push(time)});
  const lit = (time) => { view.update(time); return page.children.filter(({classes}) => classes.has('current')).map(({textContent}) => textContent.trim()); };
  const word = (text, start) => [{text, start, end: start + 1, letters: [start]}];
  view.set([{time: 0, text: 'a'}, {time: Infinity, text: 'b'}]);
  view.time(0, word('a', 0));
  assert.deepEqual([lit(0.5), lit(1.5), lit(1e4)], [['a'], [], []]);
  page.children.forEach((row) => row.onclick());
  assert.deepEqual(jumps, [0]);
  const rows = page.children;
  assert(view.move([{time: 0, text: 'a'}, {time: 5, text: 'b'}]));
  view.time(1, word('b', 5));
  assert.equal(page.children, rows, 'the rows were made again');
  assert.deepEqual(lit(5.5), ['b']);
  assert(!view.move([{time: 0, text: 'b'}, {time: 5, text: 'a'}]), 'other lines');
}
console.log('placed: ok');
