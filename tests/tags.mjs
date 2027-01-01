import assert from 'node:assert/strict';
import {embeddedLyrics, findLyrics} from '../lrclib.js';
import {readTags} from '../tags.js';

const latin1 = (text) => Uint8Array.from(text, (c) => c.charCodeAt(0));
const utf8 = (text) => new TextEncoder().encode(text);
const utf16 = (text, big = false) => {
  const bytes = new Uint8Array(new Uint16Array([0xfeff, ...[...text].map((c) => c.charCodeAt(0))]).buffer);
  if (big) for (let i = 0; i < bytes.length; i += 2) [bytes[i], bytes[i + 1]] = [bytes[i + 1], bytes[i]];
  return bytes;
};
const join = (...parts) => Uint8Array.from(parts.flatMap((part) => [...(typeof part === 'string' ? latin1(part) : part)]));
const big = (n) => [n >>> 24, n >>> 16 & 255, n >>> 8 & 255, n & 255];
const little = (n) => big(n).reverse();
const safe = (n) => [n >> 21 & 127, n >> 14 & 127, n >> 7 & 127, n & 127];
const frame = (version, id, data, flags = 0) => version === 2 ? join(id, big(data.length).slice(1), data)
  : join(id, version === 4 ? safe(data.length) : big(data.length), [0, flags], data);
const id3 = (version, frames, flags = 0) => join('ID3', [version, 0, flags], safe(join(...frames).length), ...frames);
const unsynchronise = (bytes) => Uint8Array.from([...bytes].flatMap((x) => (x === 0xff ? [x, 0] : [x])));
const lyrics = async (bytes) => (await readTags(new Blob([bytes]))).lyrics;

const WORDS = 'Señor one\nTwo Ā';
const uslt = (encoding, encode) => join([encoding], 'eng', encode('note'), encoding % 3 ? [0, 0] : [0], encode(WORDS));
for (const version of [2, 3, 4]) {
  const id = version === 2 ? 'ULT' : 'USLT';
  assert.equal(await lyrics(id3(version, [frame(version, id, uslt(1, utf16))])), WORDS);
  assert.equal(await lyrics(id3(version, [frame(version, id, uslt(1, (text) => utf16(text, true)))])), WORDS);
  assert.equal(await lyrics(id3(version, [frame(version, id, uslt(3, utf8))])), WORDS);
}
assert.equal(await lyrics(id3(3, [unsynchronise(frame(3, 'USLT', uslt(1, utf16)))], 0x80)), WORDS);
assert.equal(await lyrics(id3(4, [frame(4, 'USLT', join(safe(99), unsynchronise(uslt(1, utf16))), 3)])), WORDS);
assert.equal(await lyrics(id3(3, [frame(3, 'TXXX', join([0], 'SYNCEDLYRICS', [0], '[00:01.00]One'))])), '[00:01.00]One');
assert.equal(await lyrics(id3(3, [frame(3, 'TXXX', join([0], 'comment', [0], 'One'))])), undefined);

// Synchronised lyrics, by line and by syllable, are kept over the others whichever comes first.
const sylt = (...parts) => frame(3, 'SYLT', join([0], 'eng', [2, 1], [0], ...parts.flatMap(([text, ms]) => [text, [0], big(ms)])));
const plain = frame(3, 'USLT', join([0], 'eng', [0], 'One two\nThree'));
const expected = [[1, 'One two'], [62.5, 'Three']];
for (const timed of [sylt(['One two', 1000], ['Three', 62500]), sylt(['One ', 1000], ['two', 1500], ['\nThree', 62500]),
  sylt(['One ', 1000], ['two\n', 1500], ['Three', 62500])]) {
  for (const frames of [[plain, timed], [timed, plain]]) {
    const lines = embeddedLyrics(await readTags(new Blob([id3(3, frames)])));
    assert.deepEqual(lines.map(({time, text}) => [time, text]), expected);
  }
}

// FLAC and MP4.
const comment = utf8(`lyrics=${WORDS}`);
const block = join(little(0), little(1), little(comment.length), comment);
assert.equal(await lyrics(join('fLaC', [0x84], big(block.length).slice(1), block)), WORDS);
const box = (name, ...data) => join(big(8 + join(...data).length), name, ...data);
const item = box('\u00a9lyr', box('data', big(1), big(0), utf8(WORDS)));
assert.equal(await lyrics(join(box('ftyp', 'M4A '), box('moov', box('udta', box('meta', big(0), box('ilst', item)))))), WORDS);

// Variants of LRC and of line breaks.
const read = (text) => embeddedLyrics({lyrics: text})?.map(({time, text}) => [time, text]);
assert.deepEqual(read('\uFEFF[ar:X]\r\n[00:01.00]<00:01.00>One <00:01.50>two\r\n[01:02:50]Three'), expected);
assert.deepEqual(read('One\rTwo'), [[null, 'One'], [null, 'Two']]);
assert.equal(embeddedLyrics({}), null);
assert.equal(embeddedLyrics({lyrics: ' \n'}), null);

// Timed lyrics in a file need no search; untimed ones only give way to timed ones, and survive a failed search.
const stored = {};
globalThis.localStorage = new Proxy(stored, {get: (all, name) => ({
  getItem: (id) => all[id] ?? null, setItem: (id, value) => { all[id] = value; },
})[name] ?? all[name]});
let records = [], searches = 0;
globalThis.fetch = async () => {
  searches++;
  if (!records) throw new Error('offline');
  return {ok: true, json: async () => records};
};
const find = async (title, text) => (await findLyrics({title, artist: 'A', lyrics: text}, '', Promise.resolve(100), new AbortController().signal))
  ?.map(({time, text}) => [time, text]);
const record = (title, synced) => ({trackName: title, artistName: 'A', duration: 100, plainLyrics: 'Theirs', syncedLyrics: synced});

assert.deepEqual(await find('S', '[00:01.00]Mine'), [[1, 'Mine']]);
assert.equal(searches, 0);
records = [record('S', '[00:02.00]Theirs')];
for (let i = 0; i < 2; i++) assert.deepEqual(await find('S', 'Mine'), [[2, 'Theirs']]); // also from the cache
records = [record('P', null)];
for (let i = 0; i < 2; i++) assert.deepEqual(await find('P', 'Mine'), [[null, 'Mine']]);
assert.deepEqual(await find('P'), [[null, 'Theirs']]); // the file's own are not cached
records = null;
assert.deepEqual(await find('Q', 'Mine'), [[null, 'Mine']]);
assert.equal(await find('Q'), undefined);
