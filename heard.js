// Local demo, not published: greedy decoding of WordSync's letters, without any lyrics, beside where the app's aligner puts them.
import { CTX_FRAMES, FRAMES, STEP_FRAMES, WINDOW, createLetters } from './letters.js';
import { createResampler } from './wordsync.js';
import { LETTERS, VOICE } from './voices.js';
import { findLyrics, parse } from './lrclib.js';
import { readTags } from './tags.js';
import { closing, createWordSync, isBacking, split } from './words.js';

const $ = (id) => document.getElementById(id);
const PAUSE = 0.6; // seconds without a new letter that end a word, as a start is not always heard after them
const CHARS = ['', ' ', '?', ...'abcdefghijklmnopqrstuvwxyz'];
let words = [], network = null;
let song = null; // { name, blob, stereo, lead, back }

const separate = (left, right) => new Promise((resolve, reject) => {
  const worker = new Worker('./worker.js', { type: 'module' });
  const out = [new Float32Array(left.length), new Float32Array(left.length)];
  const fail = (detail) => { worker.terminate(); reject(new Error(detail)); };
  worker.onerror = (event) => fail(event.message);
  worker.onmessage = ({ data }) => {
    if (data.type === 'status') $('status').textContent = data.text;
    if (data.type === 'audio') {
      out[0].set(data.left, data.start);
      out[1].set(data.right, data.start);
      $('status').textContent = `Separating vocals ${data.index}/${data.count}…`;
    }
    if (data.type === 'error') fail(data.detail);
    if (data.type === 'done') { worker.terminate(); resolve(out); }
  };
  worker.postMessage({ left: left.slice(), right: right.slice() });
});

// Both voices' log-probabilities, frames x VOICE each.
async function listen(vocals) {
  network ??= await createLetters(true);
  const total = Math.floor((vocals.length - 400) / 320) + 1;
  const lead = new Float32Array(total * VOICE), back = new Float32Array(total * VOICE);
  for (let done = 0; done < total;) {
    const start = Math.max(0, done - CTX_FRAMES), skip = done - start;
    const last = start + FRAMES >= total;
    const take = Math.min(total - done, last ? FRAMES - skip : STEP_FRAMES);
    const out = await network(vocals.subarray(start * 320, start * 320 + WINDOW));
    for (let i = 0; i < take; i++) {
      const from = (skip + i) * 2 * VOICE;
      lead.set(out.subarray(from, from + VOICE), (done + i) * VOICE);
      back.set(out.subarray(from + VOICE, from + 2 * VOICE), (done + i) * VOICE);
    }
    done += take;
    $('status').textContent = `Listening ${Math.round((100 * done) / total)}%…`;
  }
  return [lead, back];
}

// CTC greedy: the likeliest letter of each frame, repeats merged, blanks dropped.
function decode(scores, late) {
  const found = [];
  let raw = '', word = null, previous = 0, starting = false;
  const end = () => { if (word) found.push(word); word = null; };
  for (let f = 0; f * VOICE < scores.length; f++) {
    let best = 0;
    for (let k = 1; k < LETTERS; k++) if (scores[f * VOICE + k] > scores[f * VOICE + best]) best = k;
    raw += best === 0 ? '·' : CHARS[best];
    const time = Math.max(0, f * 0.02 + 0.015 - late), sure = Math.exp(scores[f * VOICE + best]);
    // The network seldom writes spaces: its score for a word starting, a frame early at times, says more.
    if (scores[f * VOICE + LETTERS] > 0) starting = true;
    if (best === 1) end();
    else if (best && best !== previous) {
      if (starting || (word && time - word.end > PAUSE)) end();
      starting = false;
      word ??= { text: '', start: time, sure: 0, letters: [] };
      word.letters.push(time);
      word.text += CHARS[best];
      word.sure += sure;
      word.end = time + 0.02;
    }
    previous = best;
  }
  end();
  for (const w of found) w.sure /= w.text.length;
  return { found, raw };
}

const stamp = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;
function row(box, time) {
  const div = box.appendChild(document.createElement('div'));
  div.className = 'row';
  div.appendChild(document.createElement('time')).textContent = stamp(time);
  return div.appendChild(document.createElement('div'));
}


function add(box, word, text, sure, title) {
  const span = box.appendChild(document.createElement('span'));
  span.className = 'w';
  span.textContent = text;
  span.style.opacity = 0.25 + 0.75 * sure;
  span.title = `${word.start.toFixed(2)} s, ${title}`;
  span.onclick = () => { $('player').currentTime = word.start; $('player').play(); };
  words.push({ start: word.start, end: word.end, span });
  return span;
}
const addHeard = (box, word) => add(box, word, word.text, word.sure ** 2, `${Math.round(100 * word.sure)}% sure`);

// Without lyrics: a new line after a pause.
function render(box, found) {
  box.textContent = found.length ? '' : 'Nothing heard.';
  let line = null, over = 0;
  for (const word of found) {
    if (!line || word.start - over > 0.7) line = row(box, word.start);
    addHeard(line, word);
    over = word.end;
  }
}

/** Runs the app's own word sync, unchanged, over the whole song: { lines: [{ time, text, words, alone }], ignored }. */
async function align(lines, [left, right]) {
  const placed = lines.map((line) => ({ ...line, words: null, alone: null }));
  let result = { lines: placed, ignored: false }, sync;
  const Original = globalThis.Worker;
  try {
    await new Promise((resolve, reject) => {
      // Word sync does not say when it is done, so this listens in on its worker.
      globalThis.Worker = class extends Original {
        constructor(...args) {
          super(...args);
          this.addEventListener('message', ({ data }) => {
            if (data.type === 'done') setTimeout(resolve);
            if (data.type === 'error') reject(new Error(data.detail));
          });
          this.addEventListener('error', (event) => reject(new Error(event.message)));
        }
      };
      sync = createWordSync(
        (index, words, alone) => Object.assign(placed[index], { words, alone }),
        () => {},
        (lines, words, complete) => { if (complete) result = { lines: lines.map((line, i) => ({ ...line, words: words[i], alone: null })), ignored: true }; },
      );
      sync.start(lines, left.length).then((wanted) => {
        if (!wanted) throw new Error('word sync turns these lyrics down');
        const step = 4 * 44100;
        for (let at = 0; at < left.length; at += step) sync.add(left.subarray(at, at + step), right.subarray(at, at + step));
      }).catch(reject);
    });
  } finally {
    globalThis.Worker = Original;
    sync?.stop();
  }
  return result;
}

const NEAR = 0.15; // seconds between a letter heard and one placed that still count as the same
const syllables = (text) => text.match(/[aeiouy\u00C0-\u024F]+/gi)?.length ?? 0; // roughly
const span = (words) => `${words[0].start.toFixed(2)}–${words.at(-1).letters.at(-1).toFixed(2)} s`;

function compare({ lines, ignored }) {
  const box = $('lines');
  box.textContent = '';
  // The app listens for backing vocals only if the lyrics have any. Without them, those scores mean nothing.
  const voices = lines.some(({ text }) => isBacking(text) || closing(split(text)) !== null);
  const heard = [...song.lead.found.map((word) => ({ ...word, behind: false })), ...(voices ? song.back.found.map((word) => ({ ...word, behind: true })) : [])]
    .sort((a, b) => a.start - b.start);
  const all = lines.flatMap(({ words }) => words ?? []);
  const placedLetters = all.flatMap(({ letters }) => letters), heardLetters = heard.flatMap(({ letters }) => letters);
  const isNear = (at, others) => others.some((other) => Math.abs(at - other) <= NEAR);
  const rows = lines.filter(({ text }) => text).map((line) => ({ ...line, from: line.words?.[0]?.start ?? line.time ?? 0, heard: [] }))
    .sort((a, b) => a.from - b.from);
  rows.unshift({ from: -Infinity, heard: [], text: null });
  for (const word of heard) rows.findLast(({ from }) => from <= word.start + 0.1).heard.push(word);
  let dropped = 0, squeezed = 0;
  for (const { from, time, text, words: placed, alone, heard } of rows) {
    if (text === null && !heard.length) continue;
    const line = box.appendChild(document.createElement('div'));
    line.className = 'line';
    const cell = (tag = 'div') => line.appendChild(document.createElement(tag));
    cell('time').textContent = stamp(Math.max(0, text === null ? heard[0].start : from));
    const left = cell(), middle = cell(), right = cell();
    for (const word of heard) {
      const shown = addHeard(left, word);
      shown.classList.toggle('behind', word.behind);
      // Each letter on its own, as a word can be dropped in part.
      shown.textContent = '';
      word.letters.forEach((at, i) => {
        const letter = shown.appendChild(document.createElement('span'));
        letter.textContent = word.text[i];
        if (isNear(at, placedLetters)) return;
        letter.className = 'lost';
        dropped++;
      });
    }
    if (heard.length) left.appendChild(document.createElement('small')).textContent = span(heard);
    for (const word of placed ?? []) {
      // A held word's letters are spread evenly, not where they were heard.
      const lost = !word.held && word.letters.filter((at) => isNear(at, heardLetters)).length < word.letters.length / 2;
      add(middle, word, word.text.trim(), Math.exp(word.score / 3), `${(word.end - word.start).toFixed(2)} s long, score ${word.score.toFixed(1)}`)
        .classList.toggle('lost', lost);
      squeezed += lost;
    }
    if (text === null) continue;
    if (!placed?.length) middle.textContent = 'not placed';
    else middle.appendChild(document.createElement('small')).textContent = span(placed);
    if (alone !== null) middle.appendChild(document.createElement('small')).textContent = 'unsure, so the app shows the line whole';
    right.textContent = text;
    right.appendChild(document.createElement('small')).textContent =
      `${time === null ? '' : `stamped ${time.toFixed(2)} s · `}${syllables(text)} syllables written, ${syllables(heard.map((word) => word.text).join(' '))} heard`;
  }
  $('plain').hidden = true;
  $('table').hidden = false;
  $('verdict').textContent = `${dropped} of ${heardLetters.length} heard letters have no lyric on them; ${squeezed} of ${all.length} lyric words are where little was heard.`
    + (ignored ? ' The aligner placed the lines from the audio, not by their own timestamps.' : '');
}

const controls = [...document.querySelectorAll('input, button')];
async function work(task) {
  for (const control of controls) control.disabled = true;
  try {
    await task();
  } catch (error) {
    console.error(error);
    $('status').textContent = `Failed: ${error.message}`;
  }
  for (const control of controls) control.disabled = !song && (control.id === 'lyrics' || control.id === 'find');
}

function clear() {
  words = [];
  for (const id of ['lead', 'back', 'lines', 'verdict']) $(id).textContent = '';
  $('table').hidden = true;
  $('plain').hidden = false;
}

async function useLyrics(lines) {
  clear();
  $('status').textContent = 'Aligning…';
  try {
    compare(await align(lines, song.stereo));
    $('status').textContent = 'Done.';
  } catch (error) {
    clear();
    render($('lead'), song.lead.found);
    render($('back'), song.back.found);
    throw error;
  }
}

// Timestamped, or else plain.
function read(text) {
  const timed = parse(text);
  return timed.some((line) => line.text) ? timed : text.trim().split('\n').map((line) => ({ time: null, text: line.trim() }));
}

async function open(blob, name, lyrics = null) {
  song = null;
  clear();
  $('raw').textContent = '';
  $('lyrics').value = '';
  $('status').textContent = 'Reading…';
  const decoded = await new OfflineAudioContext(2, 1, 44100).decodeAudioData(await blob.arrayBuffer());
  let stereo = [decoded.getChannelData(0), decoded.getChannelData(decoded.numberOfChannels > 1 ? 1 : 0)];
  if (!$('mix').checked) stereo = await separate(...stereo);
  const mono = stereo[0].map((x, i) => (x + stereo[1][i]) / 2);
  const [lead, back] = (await listen(Float32Array.from(createResampler(mono.length).add(mono)))).map((scores, i) => decode(scores, i ? 0.055 : 0.047));
  song = { blob, name, stereo, lead, back };
  $('raw').textContent = lead.raw;
  URL.revokeObjectURL($('player').src);
  $('player').src = URL.createObjectURL(blob);
  if (lyrics) return useLyrics(read(lyrics));
  render($('lead'), lead.found);
  render($('back'), back.found);
  $('status').textContent = `Heard ${lead.found.length} lead and ${back.found.length} backing words. Add lyrics to see where the aligner puts them.`;
}

$('player').ontimeupdate = () => {
  const now = $('player').currentTime;
  for (const { span, start, end } of words) span.classList.toggle('now', now >= start && now < Math.max(end, start + 0.15));
};
$('file').onchange = () => {
  const file = $('file').files[0];
  if (file) work(() => open(file, file.name.replace(/\.[^.]+$/, '')));
};
$('lyrics').onchange = () => {
  const file = $('lyrics').files[0];
  if (file) work(async () => useLyrics(read(await file.text())));
};
$('find').onclick = () => work(async () => {
  $('status').textContent = 'Searching LRCLIB…';
  const tags = await readTags(song.blob).catch(() => ({}));
  const lines = await findLyrics(tags, song.name, Promise.resolve(song.stereo[0].length / 44100), new AbortController().signal);
  if (!lines) throw new Error('LRCLIB has no lyrics for this song, or did not answer');
  await useLyrics(lines);
});
for (const button of document.querySelectorAll('[data-song]')) {
  button.onclick = () => work(async () => {
    const get = (type) => fetch(`./example/${button.dataset.song}.${type}`);
    await open(await (await get('opus')).blob(), button.dataset.song, await (await get('lrc')).text());
  });
}
