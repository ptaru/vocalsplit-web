// Finds words that are held while the next line is already being sung over them, by following their notes.
// A false overlap looks far worse than a missed one, so only clear ones count. VidCore has a port, HeldWords.swift.

const RATE = 16000, SIZE = 2048, BIN = RATE / SIZE;
const FRAME = 0.02; // seconds between spectra
const BEFORE = -3; // the frame before the next line that shows the held note alone, clear of the line's first sound
const LOW = 180, HIGH = 1800; // Hz
const NEAR = 14; // decibels below the loudest partial that still counts as loud
const DROP = 11; // decibels a held partial may fall
const DRIFT = 0.03; // how far its pitch may move in a frame, as a fraction (half a semitone),
const STRAY = 0.05; // and in all, unlike a melody's
const MISSES = 4; // frames it may be lost for
const LEAST = 20; // frames into the next line that a partial must last
const LATEST = 5; // seconds between the word and the next line
const LONGEST = 6; // seconds into the next line
const SQUEEZED = 0.15, AHEAD = 9; // seconds between them that are too few, and how many 0.05 s steps later to look then, from 0.1 s
const BREATH = 18; // decibels between the loudest and quietest 50 ms up to the next line, from which there is a breath
// Signs of a second voice: the share of frames with a loud pitch that was not there before, and seconds that it stays on one note.
const FRESH = 0.4, SETTLED = 0.4;
// One of them can be weaker if the held note is very steady, with no breath at all: `cents` that its pitch strays, and decibels.
const STEADY = { fresh: 0.3, settled: 0.15, kept: 0.95, cents: 16, level: -3, change: 3, breath: 8 };

const cos = Float64Array.from({ length: SIZE / 2 }, (_, i) => Math.cos((2 * Math.PI * i) / SIZE));
const sin = Float64Array.from({ length: SIZE / 2 }, (_, i) => Math.sin((2 * Math.PI * i) / SIZE));
const hann = Float64Array.from({ length: SIZE }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / SIZE));

function spectrum(audio, middle) { // decibels
  const re = new Float64Array(SIZE), im = new Float64Array(SIZE), from = Math.round(middle * RATE) - SIZE / 2;
  for (let i = 0, j = 0; i < SIZE; i++) {
    re[j] = (audio[from + i] ?? 0) * hann[i];
    let bit = SIZE >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
  }
  for (let size = 2; size <= SIZE; size *= 2) {
    for (let start = 0; start < SIZE; start += size) {
      for (let k = 0; k < size / 2; k++) {
        const w = (k * SIZE) / size, a = start + k, b = a + size / 2;
        const x = re[b] * cos[w] + im[b] * sin[w], y = im[b] * cos[w] - re[b] * sin[w];
        re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y;
      }
    }
  }
  return Float64Array.from({ length: SIZE / 2 }, (_, i) => 10 * Math.log10(re[i] ** 2 + im[i] ** 2 + 1e-9));
}

function peaks(levels) { // [{ pitch, level }], between bins
  const found = [];
  for (let i = Math.floor(LOW / BIN); i < HIGH / BIN; i++) {
    const [a, b, c] = [levels[i - 1], levels[i], levels[i + 1]];
    if (b > a && b >= c) found.push({ pitch: (i + (a - c) / (2 * (a - 2 * b + c))) * BIN, level: b });
  }
  return within(found, 30);
}

const loudest = (list) => Math.max(...list.map(({ level }) => level));
const within = (list, decibels) => {
  const top = loudest(list);
  return list.filter(({ level }) => level > top - decibels);
};
const power = (list) => list.reduce((sum, { level }) => sum + 10 ** (level / 10), 0);
const mean = (values) => values.reduce((a, b) => a + b, 0) / (values.length || 1);

// Whether a partial is one of the first 12 harmonics of `note`.
function belongs(pitch, note, tolerance) {
  const harmonic = Math.round(pitch / note);
  return harmonic >= 1 && harmonic <= 12 && Math.abs(pitch / (harmonic * note) - 1) < tolerance;
}

// The one note that explains most of the power: { pitch, share, count } of its partials.
function note(list) {
  const total = power(list);
  let best = { pitch: 0, share: 0, count: 0 };
  for (const { pitch: partial } of list) {
    for (let harmonic = 1; harmonic <= 5; harmonic++) {
      const pitch = partial / harmonic;
      if (pitch < 90 || pitch > 900) continue;
      const own = list.filter((other) => belongs(other.pitch, pitch, 0.025));
      const share = power(own) / total - 0.02 * harmonic; // else half the pitch would do as well
      if (share > best.share) best = { pitch, share, count: own.length };
    }
  }
  return best;
}

// The frame in which the note sung just before the next line stops, and the share of frames until then with a loud pitch that was
// not there before: { end, fresh }, or null if nothing is held over the line.
// `look` gives the partials of each frame, counted from the start of that line.
function follow(look, limit) {
  const first = look(BEFORE);
  const tracks = within(first, NEAR).map(({ pitch, level }) => ({ pitch, level, own: pitch, end: BEFORE, missed: 0 }));
  let fresh = [];
  for (let frame = BEFORE + 1; frame < limit && tracks.some(({ missed }) => missed < MISSES); frame++) {
    const now = look(frame);
    if (frame > 0) fresh.push(within(now, NEAR).some(({ pitch }) => !first.some((old) => Math.abs(pitch / old.pitch - 1) < 0.04)));
    for (const track of tracks) {
      if (track.missed >= MISSES) continue;
      const match = now.filter(({ pitch, level }) => Math.abs(pitch / track.pitch - 1) < DRIFT && level > track.level - DROP)
        .sort((a, b) => Math.abs(a.pitch - track.pitch) - Math.abs(b.pitch - track.pitch))[0];
      if (!match || Math.abs(match.pitch / track.own - 1) > STRAY) {
        track.missed++;
        continue;
      }
      track.missed = 0;
      track.pitch = match.pitch;
      track.end = frame;
    }
  }
  // Harmonics end together, and one alone could be chance.
  const end = tracks.map((track) => track.end).filter((frame) => frame >= LEAST).sort((a, b) => b - a)[1];
  if (end === undefined) return null;
  fresh = fresh.slice(0, end - 1);
  return { end, fresh: fresh.filter(Boolean).length / fresh.length };
}

// Whether it is one clean voice until the next line, whose note then stays steady and loud under a second voice that settles
// on a note of its own. Chosen on 48 songs, with the middles of lines, where nothing can overlap, to show false ones.
function isClear(look, from, { end, fresh }, breath) {
  const strong = (frame) => within(look(frame), 20);
  const before = [];
  for (let frame = Math.min(BEFORE, Math.max(from, -15)); frame <= BEFORE; frame++) before.push(strong(frame));
  const alone = before.map(note), held = alone.at(-1).pitch;
  const mine = (list) => list.filter(({ pitch }) => belongs(pitch, held, 0.03));
  const start = power(mine(before.at(-1)));
  const levels = [], cents = [];
  let kept = 0, last = 0, run = 0, longest = 0;
  for (let frame = 0; frame < end; frame++) {
    const all = strong(frame), own = mine(all), rest = all.filter((partial) => !own.includes(partial));
    levels.push(10 * Math.log10((power(own) + 1e-9) / (start + 1e-9)));
    if (own.length >= 2) kept++;
    if (own.length) cents.push(1200 * Math.log2(own[0].pitch / (Math.round(own[0].pitch / held) * held)));
    const other = rest.length ? note(rest) : null;
    const second = other?.count >= 2 && power(rest) > 0.03 * power(all) ? other.pitch : 0;
    const same = second && last && [1, 2, 0.5].some((octave) => Math.abs((second * octave) / last - 1) < 0.06);
    run = same ? run + 1 : second ? 1 : 0;
    longest = Math.max(longest, run);
    last = second;
  }
  const third = Math.max(1, Math.floor(end / 3));
  const settled = longest * FRAME, stray = Math.sqrt(mean(cents.map((x) => x * x))), level = mean(levels);
  const change = Math.abs(mean(levels.slice(-third)) - mean(levels.slice(0, third)));
  if (end * FRAME < 0.6 || mean(alone.map(({ share }) => share)) < 0.8) return false;
  if (kept < 0.9 * end || stray >= 20 || level <= -6 || change >= 6) return false;
  if (fresh >= FRESH && settled >= SETTLED) return true;
  return (fresh >= FRESH || settled >= SETTLED) && fresh >= STEADY.fresh && settled >= STEADY.settled && kept >= STEADY.kept * end
    && stray < STEADY.cents && level > STEADY.level && change < STEADY.change && breath < STEADY.breath;
}

// Decibels between the loudest and quietest 50 ms from the word until the next line. A breath between them makes it large.
function dip(audio, from, to) {
  const levels = [], step = RATE / 20;
  for (let at = Math.round(from * RATE); at + step <= to * RATE; at += step) {
    levels.push(10 * Math.log10(loudness(audio, at, step) + 1e-9));
  }
  return levels.length ? Math.max(...levels) - Math.min(...levels) : 0;
}

function loudness(audio, at, count) {
  let sum = 0;
  for (let i = at; i < at + count; i++) sum += audio[i] ** 2;
  return sum / count;
}

/**
 * `lines` as from align.js, with the last word of a line made longer, and marked `held`, if its note goes on over the next line.
 * `audio` is the song's vocals at 16 kHz.
 */
export function hold(lines, audio) {
  return lines.map((words, i) => {
    const last = words.at(-1), next = lines[i + 1]?.[0].start;
    if (next === undefined) return words;
    // A held note can hide where the next line starts, which is then put too early, and leaves the word too short to follow.
    const tries = next - last.start < SQUEEZED ? AHEAD : 0;
    for (let k = 0; k <= tries; k++) {
      const found = extend(words, k ? next + 0.05 * (k + 1) : next, lines[i + 2]?.[0].start ?? Infinity, audio);
      if (found) return found;
    }
    return words;
  });
}

// The line with its last word held over the next, which starts at `next`, or null. `after` is when the one after that does.
function extend(words, next, after, audio) {
  const last = words.at(-1);
  if (next - last.start > LATEST || next + BEFORE * FRAME <= last.start) return null;
  const breath = dip(audio, last.start, next);
  if (breath >= BREATH) return null;
  const seen = new Map();
  const look = (frame) => {
    if (!seen.has(frame)) seen.set(frame, peaks(spectrum(audio, next + frame * FRAME)));
    return seen.get(frame);
  };
  // Not into the line after.
  const limit = Math.min(audio.length / RATE, after, next + LONGEST);
  const over = follow(look, Math.ceil((limit - next) / FRAME));
  if (!over || !isClear(look, Math.ceil((last.start + 0.04 - next) / FRAME), over, breath)) return null;
  // Its letters were heard as it began. It fills evenly instead, the last letter getting half the width of the others.
  const until = next + over.end * FRAME, length = until - last.start, count = last.letters.length;
  const letters = last.letters.map((_, k) => last.start + (length * k) / (count - 0.5));
  return [...words.slice(0, -1), { ...last, end: until, letters, held: true }];
}
