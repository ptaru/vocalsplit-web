// Times the words of both voices, from what the network hears. As WordAligner+Backing.swift does.
// Backing vocals can be sung over the lead, but the aligner follows one line at a time. So the lead's lines get a pass of their own,
// on the lead's scores. The backing's come from a pass over every line, on scores of both: alone they drift, but the lead's words
// hold them in place. Brackets that end a line are backing vocals too: the lead's pass leaves them out, and the other has the whole line
// in order.
import { areSteady, createAligner, seemRight, FIRM, LARGEST, OFFSET } from './align.js';
import { hold } from './held.js';

// Values for each frame: 29 letters, then scores for a word's start, its end, and its being sung again. The lead's, then the backing's.
export const LETTERS = 29, VOICE = 32;
const WEIGHT = 2; // how much the log chance of a word's start counts beside the letters'. It is read a frame earlier
const LEAST = -6; // the lowest log chance, so one bad frame cannot rule anything out
const LATE = 0.047, LATE_BACKING = 0.055; // seconds that the network hears words late
const FLICKER = 0.06; // seconds between two words, below which the first is held until the next
const PAUSE = 5; // seconds without words that make a break, as in align.js
// The log odds that a backing line is well placed: BASE, plus FITS x its words' mean score, less AWAY for each second between its
// start and its timestamp, up to FARTHEST. From SURE on it counts as sure. A lower SURE keeps more lines, and more mistakes.
const BASE = 5.37, FITS = 0.79, AWAY = 2.99, FARTHEST = 3;
const SURE = 0.97;
const ENOUGH = 5; // lead lines that can show how far the timestamps are out as a whole

const chance = (score) => Math.max(LEAST, -Math.log1p(Math.exp(-score)));

/**
 * Turns the network's frames, in order, into scores for the aligner: { letters, starts, ends } of the lead, and of both voices. `clear` is the
 * latter for lines placed early: silent only when neither voice sings, and letters as clear as the voice that sings them. In `both`, one
 * voice's letters are no likelier than the other's silence. That is right for a whole song, but early on, lines are only placed if they
 * explain the letters heard.
 */
function createScorer(hasVoices, places) {
  const before = {}; // the last frame's chance of a start
  const score = (name, count, letters, chanceOf) => {
    const starts = new Float32Array(count), ends = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const now = chanceOf(i, 0);
      starts[i] = WEIGHT * (before[name] ?? now);
      before[name] = now;
      ends[i] = chanceOf(i, 1);
    }
    return { letters, starts, ends };
  };
  return (frames) => {
    const width = hasVoices ? 2 * VOICE : VOICE, count = frames.length / width;
    const own = new Float32Array(count * LETTERS), both = hasVoices && new Float32Array(count * LETTERS), clear = both && places && new Float32Array(count * LETTERS);
    for (let i = 0; i < count; i++) {
      for (let k = 0; k < LETTERS; k++) {
        const a = own[i * LETTERS + k] = frames[i * width + k];
        if (!both) continue;
        const b = frames[i * width + VOICE + k];
        both[i * LETTERS + k] = Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b))) - Math.LN2;
        if (clear) clear[i * LETTERS + k] = k ? Math.max(a, b) : Math.min(a, b);
      }
    }
    const lead = (i, event) => chance(frames[i * width + LETTERS + event]);
    const voices = both && score('both', count, both, (i, event) => Math.max(lead(i, event), chance(frames[i * width + VOICE + LETTERS + event])));
    return { own: score('own', count, own, lead), both: voices, clear: clear && { ...voices, letters: clear } };
  };
}

const isClosed = ({ closing }) => (closing ?? null) !== null;
const leading = (words, line) => (isClosed(line) ? words.slice(0, line.closing) : words);

/**
 * The passes that `lines` need: one, or one for each voice if they have both. `aligned` and `used` are places in the song. A line in
 * which brackets close is used by both: its first words come from the lead's, and those from `closing` on from the backing's.
 */
function passes(lines) {
  const every = [...lines.keys()], lead = every.filter((i) => !lines[i].backing);
  if (!lead.length || (lead.length === every.length && !lines.some(isClosed))) return [{ aligned: every, used: every, scores: 'own' }];
  return [{ aligned: lead, used: lead, scores: 'own' }, { aligned: every, used: every.filter((i) => lines[i].backing || isClosed(lines[i])), scores: 'both' }];
}

// Each line's words from what the two passes found of it. Nothing until all of them are known.
function join(lead, behind, lines) {
  return Array.from(lines, (line, i) => (isClosed(line) ? lead[i] && behind[i] && [...lead[i], ...behind[i].slice(line.closing)] : lead[i] ?? behind[i]));
}

/** Whether `lines` need the network's scores for backing vocals. */
export const haveVoices = (lines) => passes(lines).length > 1;

// The words `late` seconds earlier. Ends come from the audio's loudness, so they stay, unless the next word now starts first, or
// very soon after. `found` has nothing for lines not known yet.
function shift(found, late) {
  return found.map((words, i) => words?.map((word, k) => {
    // The words of a copy that was not sung have the times of the first half, so the next word may be further on.
    const next = words.slice(k + 1).find(({ start }) => start > word.start)?.start ?? found[i + 1]?.[0]?.start;
    const start = Math.max(0, word.start - late), latest = next === undefined ? Infinity : Math.max(start, next - late);
    return { ...word, start, end: latest - word.end < FLICKER ? latest : word.end, letters: word.letters.map((at) => Math.max(0, at - late)) };
  }));
}

/** The same for two voices, which do not cut each other short. A break in one that the other sings in is none. */
export function earlier(found, lines) {
  if (!haveVoices(lines)) return shift(found, LATE);
  const lead = [...lines.keys()].filter((i) => !lines[i].backing), behind = [...lines.keys()].filter((i) => lines[i].backing || isClosed(lines[i]));
  const result = [];
  shift(lead.map((i) => found[i] && leading(found[i], lines[i])), LATE).forEach((words, k) => { result[lead[k]] = words; });
  shift(behind.map((i) => found[i]?.slice(lines[i].closing ?? 0)), LATE_BACKING).forEach((words, k) => {
    const i = behind[k];
    result[i] = words && [...(result[i] ?? []), ...words];
  });
  let over = -Infinity;
  for (const words of result) {
    if (!words?.length) continue;
    if (words[0].afterBreak && words[0].start < over + PAUSE) words[0].afterBreak = false;
    over = Math.max(over, ...words.map(({ end }) => end)); // the lead can outlast the brackets
  }
  return result;
}

/**
 * Whether backing words are likely to be in the right place. `time` is the timestamp of their line, corrected as a whole, and `start`
 * when the line begins.
 */
export function isSure(words, time, start = words[0].start) {
  const score = words.reduce((sum, word) => sum + word.score, 0) / words.length;
  return BASE + FITS * score - AWAY * Math.min(FARTHEST, Math.abs(start - time)) >= SURE;
}

/**
 * Judges the backing vocals by the final times of the words: { sure, offset }. `sure` is null for lines that are not judged: the lead's,
 * those without words or timestamps, and all of a song with one voice. `offset` is what to add to the timestamps to show lines by them.
 * `begins` is when lines that end in brackets begin in the pass that the brackets come from.
 */
export function judge(found, lines, begins = []) {
  if (lines[0].time === null || !haveVoices(lines)) return { sure: lines.map(() => null), offset: 0 };
  // From the timestamps as given, so this includes any correction that the aligner made.
  const gaps = lines.flatMap(({ time, backing }, i) => (!backing && found[i]?.length ? [found[i][0].start - time] : [])).sort((a, b) => a - b);
  const middle = gaps.length >> 1, half = gaps.length % 2 ? gaps[middle] : (gaps[middle - 1] + gaps[middle]) / 2;
  const shift = gaps.length < ENOUGH ? 0 : half;
  return {
    sure: lines.map((line, i) => {
      const words = line.backing || isClosed(line) ? found[i]?.slice(line.closing ?? 0) : null;
      return words?.length ? isSure(words, line.time + shift, begins[i]) : null;
    }),
    offset: Math.abs(shift) < OFFSET ? 0 : shift, // as the aligner does, since lines usually show a little before they are sung
  };
}

/**
 * Aligns a song while its audio arrives. `lines` are as in align.js, and `backing` if they are backing vocals. `closing` is the first
 * word of the brackets that end a line, if any. `frames` is the length of the song.
 */
export function createVoices(lines, frames) {
  const timed = lines[0].time !== null, plan = passes(lines);
  // Lyrics without timestamps can take hundreds of megabytes. So while lines are placed early, the whole song's passes wait, and if that
  // would take too much itself, nothing is.
  const letters = lines.reduce((sum, { words }) => sum + words.flat().length, 0), places = !timed && frames * letters * plan.length <= LARGEST;
  const score = createScorer(plan.length > 1, places);
  const voices = plan.map(({ aligned, used, scores }, i) => {
    // Without its brackets, no line has a copy in them.
    const own = aligned.map((line) => (!i && isClosed(lines[line]) ? { ...lines[line], words: leading(lines[line].words, lines[line]), copied: false } : lines[line]));
    const create = (prior) => createAligner(own, frames, LETTERS, prior);
    // For the same reason, those come one after the other.
    if (!timed) return { aligned, used, scores, own, create, usual: i || places ? null : create(), firm: null, late: [], early: places ? createAligner(own, frames, LETTERS, undefined, true) : null };
    // Lines shown early come from `firm` once the timestamps prove steady, as the whole song's will.
    return { aligned, used, scores, own, usual: create(), firm: create(FIRM) };
  });
  const times = voices.map(() => []); // words that each pass found early, by line. They are kept: later audio cannot change them, or only should at the end
  let received = 0;

  return {
    get done() { return received >= frames; },

    /** Adds the network's frames, whether each is quiet, and each one's mean square. */
    add(heard, quiet, squares) {
      const scores = score(heard);
      received += quiet.length;
      for (const { usual, firm, early, late, scores: name } of voices) {
        const { letters, starts, ends } = scores[name], piece = [letters, quiet, squares, starts, ends];
        if (usual) usual.add(...piece);
        else late.push(piece);
        if (received < frames) firm?.add(...piece);
        if (received < frames) early?.add(name === 'both' ? scores.clear.letters : letters, quiet, squares, starts, ends);
      }
    },

    /**
     * The words of each line that later audio cannot change, with nothing for the others. Null if there are none, or the timestamps may be
     * wrong. Without timestamps, the first lines that are probably right, which the whole song may still move.
     */
    early() {
      if (!timed) {
        for (const [k, { aligned, used, early }] of voices.entries())
          early?.placed().forEach((words, i) => { if (used.includes(aligned[i])) times[k][aligned[i]] ??= words; });
        // None shows before those above it, which the other voice's pass may still be placing.
        const found = join(times[0], times[1] ?? [], lines), count = found.findIndex((words) => !words);
        return count ? earlier(found.map((words, i) => (count < 0 || i < count ? words : undefined)), lines) : null;
      }
      for (const [k, { aligned, used, own, usual, firm }] of voices.entries()) {
        // Judged on the same words as the whole song will be, so that it comes to the same answer.
        const settled = usual.settled();
        (areSteady(settled, own) ? firm.settled() : settled).forEach((words, i) => { if (used.includes(aligned[i])) times[k][aligned[i]] ??= words; });
      }
      const found = join(times[0], times[1] ?? [], lines);
      // With wrong timestamps they still could be.
      return seemRight(found, lines) ? earlier(found, lines) : null;
    },

    /**
     * Every line, once all the audio is in: { found, ignored }, as in align.js, with { sure, offset } from `judge`. If only the backing
     * vocals do not fit, they have no words, and lines that end in them are not sure. If the timestamps are ignored, no line is
     * judged. `vocals` are the song's, at 16 kHz.
     */
    settle(vocals) {
      const each = voices.map(() => []);
      for (const voice of voices) voice.early = null;
      let ignored = false;
      for (const [i, voice] of voices.entries()) {
        let result = null;
        try {
          if (!voice.usual) {
            voice.usual = voice.create();
            for (const piece of voice.late) voice.usual.add(...piece);
          }
          result = voice.usual.settle();
        } catch (error) {
          if (!i) throw error; // too long without timestamps
        }
        voice.usual = voice.firm = voice.late = null;
        if (!result?.found) {
          if (!i) return { found: null, ignored: false };
          continue;
        }
        ignored ||= result.ignored;
        for (const line of voice.used) each[i][line] = result.found[voice.aligned.indexOf(line)];
      }
      const [lead, behind = []] = each;
      // If only one of the passes moved a line, its brackets may be far from the rest.
      lines.forEach((line, i) => { if (isClosed(line) && behind[i] && !behind[i][0].moved !== !lead[i][0].moved) delete behind[i]; });
      const isLost = (line, i) => isClosed(line) && !behind[i];
      const found = join(lead, behind, lines).map((words, i) => words ?? (isLost(lines[i], i) ? lead[i] : []));
      const moved = earlier(found, lines);
      // Backing vocals over the lead are found as such, so only the lead's words are looked at for held ones.
      const { used } = plan[0];
      // None are before brackets that end a line, which are often sung over the next.
      hold(used.map((line) => leading(moved[line], lines[line])), vocals).forEach((words, k) => { if (!isClosed(lines[used[k]])) moved[used[k]] = words; });
      const begins = lines.map((line, i) => (isClosed(line) && behind[i] ? Math.max(0, behind[i][0].start - LATE_BACKING) : undefined));
      const { sure, offset } = ignored ? { sure: lines.map(() => null), offset: 0 } : judge(moved, lines, begins);
      return { found: moved, ignored, sure: sure.map((is, i) => (isLost(lines[i], i) ? false : is)), offset };
    },
  };
}
