import assert from 'node:assert/strict';
import {createAligner} from '../align.js';
import {createVoices, earlier, haveVoices, isSure, judge} from '../voices.js';
import {closing, isBacking, isCopied, spell, split} from '../words.js';

const FRAMES = 400, LATE = 0.047, LATE_BACKING = 0.055, BIAS = 0.015;
const near = (a, b, most = 1e-6) => assert(Math.abs(a - b) < most, `${a} is not ${b}`);
const at = (frame) => frame * 0.02 + BIAS;

// What the network would give for letters heard for two frames each, and events that are certain in some frames.
function hear(lead, backing, {starts = [], ends = []} = {}, width = 64) {
  const out = new Float32Array(FRAMES * width);
  [lead, backing].slice(0, width / 32).forEach((sung, voice) => {
    for (let frame = 0; frame < FRAMES; frame++) {
      const row = frame * width + voice * 32;
      out.fill(-10, row, row + 29);
      out[row] = -0.01;
      out.fill(-3, row + 29, row + 32);
    }
    for (const [word, first] of sung) spell(word).forEach((letter, i) => {
      for (const frame of [first + 2 * i, first + 2 * i + 1]) {
        out[frame * width + voice * 32] = -8;
        out[frame * width + voice * 32 + letter] = -0.001;
      }
    });
  });
  for (const frame of starts) out[frame * width + 29] = 8;
  for (const frame of ends) out[frame * width + 30] = 8;
  return out;
}

const line = (time, text) => ({time, words: text.replace(/[()]/g, '').split(' ').map(spell), backing: isBacking(text), closing: closing(split(text)), copied: isCopied(split(text))});

// Aligns in two pieces, the first long enough for the last line to have begun.
function align(lines, heard, squares = Array(FRAMES).fill(1)) {
  const voices = createVoices(lines, FRAMES), width = heard.length / FRAMES, quiet = Array(FRAMES).fill(false);
  assert.equal(width, haveVoices(lines) ? 64 : 32);
  let early = null;
  for (const [from, to] of [[0, 380], [380, 400]]) {
    voices.add(heard.subarray(from * width, to * width), quiet.slice(from, to), squares.slice(from, to));
    if (!voices.done) early = voices.early();
  }
  const {found, sure, offset} = voices.settle(new Float32Array(FRAMES * 320));
  return {found, early, sure, offset};
}

// Only lines that are wholly in brackets are backing vocals.
for (const text of ['(Ooh)', ' (ooh, ooh) (ah)!', '（ああ）']) assert(isBacking(text), text);
for (const text of ['Red (ooh)', '(ooh) blue', '(ooh', '((ooh))', '()', '', 'Red', `${'()'.repeat(1000)}x`]) assert(!isBacking(text), text.slice(0, 20));

// A word starts where its start is heard, though its first letter is as clear later. The score is read a frame early.
{
  const lines = [{time: 1, words: [spell('a'), spell('b')], backing: false}];
  const clear = (starts) => align(lines, hear([['a', 50], ['b', 70], ['b', 90]], [], {starts}, 32)).found[0][1].start;
  near(clear([49, 69]), at(70) - LATE);
  near(clear([49, 89]), at(90) - LATE);
}

// Before a pause, a word ends where its end is heard, within reach of where it grows quiet.
{
  const lines = [line(1, 'a b'), line(6, 'c')], sung = [['a', 50], ['b', 70], ['c', 300]];
  const squares = Array.from({length: FRAMES}, (_, i) => (i >= 50 && i < 100) || i >= 300 ? 1 : 1e-6);
  const end = (ends) => align(lines, hear(sung, [], {ends}, 32), squares).found[0][1].end;
  near(end([110]), at(110) + 0.02);
  near(end([95]), at(95) + 0.02);
  // One that is seconds away is another's.
  assert(end([250]) < at(110));
  // Without scores for ends, loudness decides.
  const plain = createAligner(lines, FRAMES, 29), letters = new Float32Array(FRAMES * 29), heard = hear(sung, [], {}, 32);
  for (let i = 0; i < FRAMES; i++) letters.set(heard.subarray(i * 32, i * 32 + 29), i * 29);
  plain.add(letters, Array(FRAMES).fill(false), squares);
  near(plain.finish()[0][1].end, 101 * 0.02 + 0.04, 0.021);
}

// A backing line over the last three words of a lead line, then another lead line.
const lead = [['a', 50], ['b', 75], ['c', 100], ['d', 125], ['e', 150], ['h', 250], ['i', 275]], backing = [['f', 90], ['g', 112]];
const song = [line(1, 'a b c d e'), line(1.8, '(f g)'), line(5, 'h i')];
{
  const squares = Array.from({length: FRAMES}, (_, i) => (i >= 50 && i < 170) || i >= 250 ? 1 : 1e-6);
  const {found, early} = align(song, hear(lead, backing), squares);
  found[0].forEach(({start}, k) => near(start, at([50, 75, 100, 125, 150][k]) - LATE));
  // The lead's words come first in the backing's pass, which can take a frame of it.
  found[1].forEach(({start}, k) => near(start, at([90, 112][k]) - LATE_BACKING, 0.021));
  found[2].forEach(({start}, k) => near(start, at([250, 275][k]) - LATE));
  assert(found[0][4].end > found[1][0].start && found[0][4].start > found[1][1].start, 'the backing line cuts the lead short');
  assert(found[1][1].end > found[0][3].start, 'the lead cuts the backing line short');
  assert.deepEqual(early[0].map(({start}) => start), found[0].map(({start}) => start), 'the lead was different early');
  assert(early[1], 'the backing line was not found early');
  // One pass must end the first line before the second.
  const one = align(song.map((own) => ({...own, backing: false})), hear([...lead, ...backing], [], {}, 32)).found;
  assert.notDeepEqual(one[0].map(({start}) => start), found[0].map(({start}) => start));
}

// Songs with one voice take one pass, whichever it is.
for (const voice of [false, true]) {
  const lines = [song[0], song[2]].map((own) => ({...own, backing: voice}));
  assert(!haveVoices(lines));
  near(align(lines, hear(lead, [], {}, 32)).found[0][4].start, at(150) - LATE);
}

// Without timestamps nothing is shown early in a song this short, and the lead line is still whole. The lyrics must fit better than they do backwards.
{
  const lines = song.map((own) => ({...own, time: null})), {found, early} = align(lines, hear(lead, backing));
  assert.equal(early, null);
  found[0].forEach(({start}, k) => near(start, at([50, 75, 100, 125, 150][k]) - LATE));
  assert.equal(found[1].length, 2);
}

// Backing lines that do not fit have no words, and the lead keeps its own.
{
  const crowd = {time: 1.8, words: Array.from({length: 500}, (_, i) => spell(i % 2 ? 'f' : 'g')), backing: true};
  assert.deepEqual(align([song[0], crowd, song[2]], hear(lead, backing)).found.map((words) => words.length), [5, 0, 2]);
}

// Each voice moves by its own lateness, and its ends only for its own next word. A break in one that the other sings in is none.
{
  const word = (start, end, afterBreak) => [{start, end, letters: [start], score: -1, afterBreak}];
  const lines = [false, true, false, true].map((own) => ({backing: own}));
  const moved = earlier([word(1, 2, false), word(10, 14, true), word(12, 13, true), word(30, 31, true)], lines);
  assert.deepEqual(moved.map(([{afterBreak}]) => afterBreak), [false, true, false, true]);
  near(moved[0][0].start, 1 - LATE);
  near(moved[1][0].start, 10 - LATE_BACKING);
  assert.equal(moved[1][0].end, 14);
  // A gap too short to see is closed.
  near(earlier([word(1, 1.94, false), word(2, 3, false)], [{}, {}])[0][0].end, 2 - LATE);
  assert.equal(earlier([word(1, 1.8, false), undefined, word(2, 3, false)], [{}, {}, {}])[0][0].end, 1.8);
}

// A backing line is sure if its letters are heard near its timestamp. Its times are the same either way.
{
  const heard = hear(lead, backing);
  assert.deepEqual(align(song, heard).sure, [null, true, null]);
  const unsung = [song[0], line(1.8, '(jump quick)'), song[2]], {found, sure} = align(unsung, heard);
  assert.deepEqual(sure, [null, false, null]);
  assert.equal(found[1].length, 2);
  // Not judged without timestamps, with one voice, or without words.
  assert.deepEqual(align(song.map((own) => ({...own, time: null})), heard).sure, [null, null, null]);
  for (const voice of [false, true]) {
    assert.deepEqual(align([song[0], song[2]].map((own) => ({...own, backing: voice})), hear(lead, [], {}, 32)).sure, [null, null]);
  }
  assert.deepEqual(judge([found[0], [], found[2]], song).sure, [null, null, null]);
}

// The rule itself: 5.37 + 0.79 x score - 2.99 x seconds away, up to 3, is at least 0.97.
{
  const words = (start, ...scores) => scores.map((score) => ({start, end: start + 1, score}));
  assert(isSure(words(10, -2), 10.9) && !isSure(words(10, -2), 11) && !isSure(words(10, -2), 9));
  assert(isSure(words(10, -5.5), 10) && !isSure(words(10, -5.6), 10));
  assert(isSure(words(10, -1, -9), 10), 'words do not count the same');
  assert(isSure(words(10, 6), 1000), 'the distance has no limit');

  // The timestamps are all a second early, but for one line. It takes five lead lines to tell.
  const some = (count) => {
    const lines = Array.from({length: count}, (_, i) => ({time: 10 * i, backing: false})), found = lines.map(({time}, i) => words(time + (i ? 1 : 3), -1));
    return judge([...found, words(101.5, -1), words(99.7, -1)], [...lines, {time: 100, backing: true}, {time: 100, backing: true}]);
  };
  assert.deepEqual(some(5), {sure: [null, null, null, null, null, true, false], offset: 1});
  assert.deepEqual(some(4), {sure: [null, null, null, null, false, true], offset: 0});
  // An even number of lines has its median between two. Lines are not moved for less than the aligner would correct.
  const lines = Array.from({length: 6}, (_, i) => ({time: 10 * i, backing: false})), starts = [0, 0, 0.1, 0.3, 0.6, 0.6];
  const found = lines.map(({time}, i) => words(time + starts[i], -1));
  // Up to 1.2 s away is near enough, once 0.2 is allowed for.
  assert.deepEqual(judge([...found, words(101.42, -1), words(101.38, -1)], [...lines, {time: 100, backing: true}, {time: 100, backing: true}]),
    {sure: [null, null, null, null, null, null, false, true], offset: 0});
}

// Brackets that end a line are backing vocals, if the lead sings before them. Others are left to the lead.
for (const [text, first] of [['come home (come home)', 2], ['come (oh) (hey)!', 1], ['come - home (oh)', 2], ['come （oh）', 1], ['come （ああ）', null], ['तू मिल (तू मिल)', 2],
  ['come (oh) home', null], ['(come) home', null], ['(oh yeah)', null], ['come home', null], ['come (oh', null], ['come home (...)', null],
  ['run(ning)', null], ['- (oh)', null], ['(I) come (oh)', null], ['', null]]) assert.equal(closing(split(text)), first, text);

// The lead's words are found without them, so they can be sung over it. Timed or not.
{
  const lead = [['a', 50], ['b', 75], ['c', 150], ['h', 250], ['i', 275]], backing = [['f', 160], ['g', 180]];
  for (const time of [1, null]) {
    const lines = [line(time, 'a b c (f g)'), line(time && 5, 'h i')];
    assert(haveVoices(lines));
    const {found, sure, early} = align(lines, hear(lead, backing));
    [50, 75, 150].forEach((frame, k) => near(found[0][k].start, at(frame) - LATE));
    [160, 180].forEach((frame, k) => near(found[0][k + 3].start, at(frame) - LATE_BACKING));
    assert(found[0][2].end > found[0][3].start, 'the brackets cut the lead short');
    [250, 275].forEach((frame, k) => near(found[1][k].start, at(frame) - LATE));
    assert.deepEqual(sure, [time && true, null]);
    if (time) assert.deepEqual(early[0].map(({start}) => start), found[0].map(({start}) => start));
    else assert.equal(early, null);
  }
  // Nobody sings these.
  const {found, sure} = align([line(1, 'a b c (jump quick)'), line(5, 'h i')], hear(lead, backing));
  assert.deepEqual([found[0].length, sure], [5, [false, null]]);
  // If they do not fit, the lead's words are there without them.
  const crowd = {...line(1, 'a b c (f)'), words: [...'abc'].map(spell).concat(Array.from({length: 500}, (_, i) => spell(i % 2 ? 'f' : 'g')))};
  const lost = align([crowd, line(5, 'h i')], hear(lead, backing));
  assert.deepEqual([lost.found.map((words) => words.length), lost.sure], [[3, 2], [false, null]]);
}

// A copy in brackets that is not sung has the times of the words it repeats, which are the lead's too.
{
  const sung = [['west', 50], ['bank', 75], ['h', 250]], {found} = align([line(1, 'west bank (west bank)'), line(5, 'h')], hear(sung, []));
  near(found[0][0].start, at(50) - LATE);
  near(found[0][2].start, at(50) - LATE_BACKING);
  near(found[0][3].start, at(75) - LATE_BACKING);
}

// Brackets are judged by their own words' score, but by where the whole line starts.
{
  const word = (start, score) => ({start, end: start + 1, score}), lines = [{time: 10, backing: false, closing: 1}];
  assert.deepEqual(judge([[word(10, -9), word(14, -1)]], lines, [10]).sure, [true]);
  assert.deepEqual(judge([[word(10, -1), word(14, -9)]], lines, [10]).sure, [false]);
  assert.deepEqual(judge([[word(10, -1), word(14, -1)]], lines, [12]).sure, [false]);
}

// The first of the brackets does not end the lead's last word, whichever comes first, and no break follows a line that either still sings.
{
  const word = (start, end, afterBreak) => ({start, end, letters: [start], score: -1, afterBreak});
  const lines = [{backing: false, closing: 1}, {backing: false, closing: null}];
  const moved = earlier([[word(1, 9, false), word(2, 3)], [word(12, 13, true)]], lines);
  assert.deepEqual(moved[0].map(({end}) => end), [9, 3]);
  assert.equal(moved[1][0].afterBreak, false);
}
