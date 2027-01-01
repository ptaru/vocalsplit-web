import assert from 'node:assert/strict';
import {createLyrics, place} from '../lyrics.js';
import {createWordSync} from '../words.js';

// Just enough of a page to see what a line is made of.
class Element {
  children = []; styles = {}; attributes = {}; offsetTop = 0; clientHeight = 0; scrollTop = 0; offsetWidth = 10; text = '';
  classes = new Set();
  style = {setProperty: (name, value) => { this.styles[name] = value; }};
  classList = {
    add: (...names) => names.forEach((name) => this.classes.add(name)),
    remove: (...names) => names.forEach((name) => this.classes.delete(name)),
    contains: (name) => this.classes.has(name),
    toggle: (name, on) => (on ? this.classes.add(name) : this.classes.delete(name)),
  };
  set className(names) { this.classes = new Set(names.split(' ')); }
  set textContent(text) { this.children = []; this.text = text; }
  get textContent() { return this.text + this.children.map((child) => child.textContent ?? child).join(''); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.text = ''; this.children = children; }
  setAttribute(name, value) { this.attributes[name] = value; }
  removeAttribute(name) { delete this.attributes[name]; }
  addEventListener() {}
  scrollTo() {}
}
globalThis.document = {createElement: () => new Element()};
globalThis.getComputedStyle = () => ({fontSize: '10px'});

const words = (...times) => times.map(([text, start, end]) => ({text, start, end, letters: [start]}));
const lit = (page) => page.children.filter(({classes}) => classes.has('current')).map(({textContent}) => textContent.trim());
const spans = (row) => row.children.filter(({classes}) => classes?.has('word'));
const song = [{time: 0, text: 'Red blue'}, {time: 4, text: '(Ooh ooh)'}, {time: 8, text: 'Green'}];
const show = (alone) => {
  const page = new Element(), lyrics = createLyrics(page, {seek() {}});
  lyrics.set(song);
  lyrics.time(0, words(['Red ', 0, 1], ['blue', 1, 6]));
  lyrics.time(1, words(['(Ooh ', 2.5, 3], ['ooh)', 3, 4.5]), alone);
  lyrics.time(2, words(['Green', 8, 9]));
  return {page, lyrics, at: (time) => { lyrics.update(time); return lit(page); }};
};

// A sure line, or one that was not judged, shows when its words are sung, and they light up.
for (const alone of [null, undefined]) {
  const {page, at} = show(alone);
  assert.deepEqual(at(2.4), ['Red blue']);
  assert.deepEqual(at(2.8), ['Red blue', '(Ooh ooh)']);
  assert(page.children[1].classes.has('timed'));
  const [first, second] = spans(page.children[1]);
  assert(first.styles['--sung'] > 0 && second.styles['--sung'] === 0);
}

// An unsure one shows at its own time, over the lead, whole and for as long as its words would last.
{
  const {page, at} = show(4);
  assert.deepEqual(at(3.9), ['Red blue']);
  assert.deepEqual(at(4), ['Red blue', '(Ooh ooh)']);
  assert.deepEqual(at(5.9), ['Red blue', '(Ooh ooh)']);
  assert.equal(page.children[1].textContent, '(Ooh ooh)');
  assert.equal(spans(page.children[1]).length, 0);
  assert(!page.children[1].classes.has('timed'));
  // The lead still lights up.
  assert.equal(spans(page.children[0]).length, 2);
  assert(spans(page.children[0])[1].styles['--sung'] > 0);
  assert.deepEqual(at(8.5), ['Green']);
}

// A line that was sung by its words before it was judged only changes once it is over.
{
  const {page, lyrics, at} = show(null);
  at(3);
  lyrics.time(1, words(['(Ooh ', 2.5, 3], ['ooh)', 3, 4.5]), 4);
  assert.equal(spans(page.children[1]).length, 2);
  at(8.5);
  assert.equal(spans(page.children[1]).length, 0);
}

// Brackets that end a line fill over its lead words. The line stays lit until both are over.
{
  const line = (whole) => {
    const page = new Element(), lyrics = createLyrics(page, {seek() {}});
    lyrics.set([{time: 0, text: 'Red blue (ooh)'}, {time: 4, text: 'Green'}]);
    const held = {held: true};
    const [red, blue, ooh] = words(['Red ', 0, 1], ['blue ', 1, 6], ['(ooh)', 2, 5]);
    lyrics.time(0, [red, {...blue, ...held}, whole ? {...ooh, ...(whole === 'lost' && {start: undefined, end: undefined, letters: undefined}), whole: true} : ooh]);
    lyrics.time(1, words(['Green', 4, 7]));
    return {row: page.children[0], at: (time) => { lyrics.update(time); return lit(page); }};
  };
  const {row, at} = line(false);
  at(3);
  const fills = spans(row).map(({styles}) => styles['--sung']);
  assert(fills[0] === 1 && fills[1] > 0 && fills[1] < 1 && fills[2] > 0 && fills[2] < 1);
  // The held word's line only fades around it once the brackets are over too.
  assert.deepEqual(at(4.5), ['Red blue (ooh)', 'Green']);
  assert(!row.classes.has('holding'));
  at(5.5);
  assert(row.classes.has('holding'));
  assert.deepEqual(at(6.5), ['Green']);

  // Unsure ones are bright with the line, and the lead's words still fill.
  for (const whole of [true, 'lost']) {
    const {row, at} = line(whole);
    assert.deepEqual(at(0.5), ['Red blue (ooh)']);
    const [red, blue, ooh] = spans(row).map(({styles}) => styles['--sung']);
    assert(red > 0 && red < 1 && blue === 0 && ooh === 1);
    assert.deepEqual(at(5.5), ['Red blue (ooh)', 'Green']);
    assert.deepEqual(at(6.5), ['Green']);
  }
}

// Lines stay in order: one shown whole does not wait for the lead, or show after the next line has begun.
{
  const lines = (alone) => [
    {time: 0, alone: null, words: words(['a', 0, 9])}, {time: 5, backing: true, alone, words: words(['b', 1, 2])}, {time: 10, alone: null, words: words(['c', 10, 11])}];
  const at = (some) => { place(some); return some.map((line) => line.at); };
  assert.deepEqual(at(lines(null)), [0, 1, 10]);
  assert.deepEqual(at(lines(5)), [0, 5, 10]);
  assert.deepEqual(at(lines(12)), [0, 10, 10]);
}

// The page gets a time for unsure lines only, moved with the others.
{
  Object.defineProperty(globalThis, 'navigator', {value: {gpu: {}}, configurable: true});
  let worker;
  globalThis.Worker = class { constructor() { worker = this; } postMessage() {} terminate() {} };
  const shown = [], sync = createWordSync((...line) => shown.push(line.toSpliced(1, 1)));
  await sync.start(song, 1);
  const times = [{start: 1, end: 2}, {start: 2, end: 3}];
  worker.onmessage({data: {type: 'lines', ignored: false, offset: 0.5, lines: [[0, times, null], [1, times, false], [1, times, true]]}});
  assert.deepEqual(shown, [[0, null], [1, 4.5], [1, null]]);

  // Unsure brackets that end a line are whole, with or without times, and the line is as it was. The original text says where they are,
  // though the Latin has none.
  const got = [], other = createWordSync((...line) => got.push(line));
  await other.start([{time: 0, text: 'तू मिल (तू जा)'}], 1);
  const four = [1, 2, 3, 4].map((start) => ({start, end: start + 1}));
  for (const [times, sure] of [[four, false], [four.slice(0, 2), false], [four, true], [four, null]]) {
    worker.onmessage({data: {type: 'lines', ignored: false, offset: 0.5, lines: [[0, times, sure]]}});
  }
  assert.deepEqual(got.map(([index, words, alone]) => [index, alone, words.map(({whole}) => !!whole)]), [
    [0, null, [false, false, true, true]], [0, null, [false, false, true, true]], [0, null, [false, false, false, false]], [0, null, [false, false, false, false]]]);
  assert.deepEqual(got[0][1].map(({text}) => text.trim()), ['तू', 'मिल', '(तू', 'जा)']);
  assert(got[0][1].every(({latin}) => /^[(]?[a-zāīū]+[)]?$/i.test(latin.trim())));

  // Lyrics without timestamps are replaced as a whole. Lines without a place yet come last, and all go back to plain if the song does not fit.
  const replaced = [], plain = ['[Verse]', 'one', 'two'].map((text) => ({time: null, text}));
  const third = createWordSync(() => assert.fail('shown line by line'), () => {}, (...all) => replaced.push(all));
  const send = (complete, ...lines) => worker.onmessage({data: {type: 'lines', ignored: false, offset: 0, complete, lines: lines.map(([i, start]) => [i, [{start, end: start + 1}], null])}});
  await third.start(plain, 1);
  send(false, [0, 3]);
  assert.deepEqual(replaced[0].map((part, i) => (i === 1 ? part.length : part)), [[{time: 3, text: 'one'}, {time: Infinity, text: 'two'}], 2, false]);
  worker.onmessage({data: {type: 'error', detail: 'no fit'}});
  assert.deepEqual(replaced[1], [plain, [], true]);
  await third.start(plain, 1);
  send(false, [0, 3]);
  send(true, [0, 3], [1, 5]);
  worker.onmessage({data: {type: 'error', detail: 'too late to matter'}});
  assert.equal(replaced.length, 4);
  assert.deepEqual(replaced[3][0].map(({time}) => time), [3, 5]);
}
