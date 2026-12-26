// Finds when each word of line-synced lyrics is sung, from the probability of each letter over time.
// One Viterbi pass over the song, in which a line may only start near its timestamp, if it has one. Port of VidCore's WordAligner.swift.

const EARLY = 2, LATE = 2.5; // seconds a line may start before or after its timestamp
const TAIL = 1.5; // seconds a line may run past the next one's timestamp
const PRIOR = 3; // cost of each second between a line's timestamp and its start
// Cost of each frame between words that is neither silent nor in the lyrics. Free between lines without timestamps, which
// often leave out repeats: the lines around one would stretch over it.
const SKIP = 5;
const FIT = -2.6; // mean score of the words below which lyrics without timestamps are taken for another song's
const DOUBT = -1.6; // mean score below which timestamps may be wrong, so the lyrics are also tried without them
const GAIN = 0.3; // and by how much that must improve it for them to be ignored
const LARGEST = 1e8; // frames x letters that lyrics without timestamps may take, at two bytes each
const FLOOR = -12; // log-probabilities are raised to this, so one bad frame cannot rule out a path
const STRETCH = 2, SLACK = 2; // a line lasts at most SLACK seconds + STRETCH x its length at the song's median pace
const HUSH = 0.5; // cost of each quiet frame inside a word, which would otherwise stretch over the breath after a phrase
const QUIET = 12; // decibels below the loud parts of the vocals so far
const OFFSET = 0.4; // seconds the timestamps must be out by, as a whole, to be corrected
const LINGER = 0.1; // seconds a word lasts after its last letter was heard, unless the next begins
const BREAK = 5; // seconds without words that make a break, when at least
const EMPTY = 0.6; // of it is quiet
const BLANK = 0;
const IMPOSSIBLE = -1e9;
export const FRAME = 0.02; // seconds

/** Tells quiet frames from sung ones. Takes each frame's mean square, in order. */
export function createQuiet() {
  const counts = new Array(61).fill(0); // frames at each level, from -60 dB
  let total = 0, before = 0;
  return (power) => {
    const level = 10 * Math.log10((power + before) / 2 + 1e-12);
    before = power;
    if (level > -60) {
      counts[Math.min(60, Math.floor(level + 60))]++;
      total++;
    }
    // A fifth of the frames so far are louder than this.
    let loud = 60;
    for (let above = counts[60]; loud > 0 && above < total / 5; above += counts[loud]) loud--;
    return level < loud - 60 - QUIET;
  };
}

const mean = (found) => {
  const words = found.flat();
  return words.reduce((sum, word) => sum + word.score, 0) / words.length;
};

/** Whether the first lines suggest that the lyrics and their timestamps are the song's. */
export const seemRight = (found) => mean(found) >= FIT;

// The lines with their timestamps moved by however far most of them were out, or null if they were about right. Lines
// such as "la la la" fit in many places, so they have no say.
function correct(lines, found) {
  const gaps = lines.flatMap(({ time, words }, i) => (new Set(words.map(String)).size > 2 ? [found[i][0].start - time] : []))
    .sort((a, b) => a - b);
  const offset = gaps[gaps.length >> 1];
  if (gaps.length < 5 || Math.abs(offset) < OFFSET) return null;
  return lines.map(({ time, words }) => ({ time: time + offset, words }));
}

/**
 * `lines` are [{ time, words }] in order, each word a list of letter ids and neither ever empty. Every time is null if the
 * lyrics have none. `frames` is the length of the whole song. Audio can be added as it arrives, and `settled` returns the lines that no later audio can change.
 */
export function createAligner(lines, frames, classes) {
  const tokens = [], wordOf = [], lineOf = [], startsLine = [], lineEnds = [];
  let wordCount = 0;
  lines.forEach(({ words }, line) => {
    words.forEach((word, position) => {
      word.forEach((token, letter) => {
        tokens.push(token);
        wordOf.push(wordCount);
        lineOf.push(line);
        startsLine.push(position === 0 && letter === 0);
      });
      wordCount++;
    });
    lineEnds.push(2 * tokens.length); // the state after the line's last letter
  });
  const count = tokens.length, states = 2 * count + 1, timed = lines[0].time !== null;
  if (!timed && frames * count > LARGEST) throw new Error('The song is too long for lyrics without timestamps');
  const { first, last } = timed ? limits(lines, lineOf, startsLine, frames)
    : { first: tokens.map(() => 0), last: tokens.map(() => frames) };
  const expiry = first.map((_, i) => i).sort((a, b) => last[a] - last[b]);

  // Even states are the gaps around the letters; 2k + 1 is letter k.
  const score = new Float32Array(states).fill(IMPOSSIBLE);
  score[0] = 0;
  // Only the states a finished path could be in are visited and stored.
  let steps = new Uint8Array(timed ? 65536 : frames * states), used = 0;
  const rowStart = [], rowLow = [], values = [], hushed = [], pieces = [];
  let expired = 0, opened = 0, low = 0, time = 0, fits = true;

  const step = (state, at) => steps[rowStart[at] + state - rowLow[at]];

  // Follows the path in `state` after frame `end - 1` back to the start.
  function trace(state, end, lineCount) {
    const begins = new Array(wordCount).fill(0), ends = begins.slice(), heard = begins.slice(), total = begins.slice();
    const sung = new Array(count); // each letter's first frame
    for (let at = end - 1; at >= 0; at--) {
      if (state % 2) {
        const token = state >> 1, word = wordOf[token];
        if (!heard[word]) ends[word] = at + 1;
        begins[word] = sung[token] = at;
        heard[word]++;
        total[word] += Math.max(FLOOR, values[at][tokens[token]]);
      }
      state -= step(state, at);
    }
    let next = 0, letter = 0;
    const found = lines.slice(0, lineCount).map(({ words }) => words.map((ids) => {
      const word = { start: begins[next] * FRAME, end: ends[next] * FRAME, score: total[next] / heard[next],
        letters: ids.map(() => sung[letter++] * FRAME) };
      next++;
      return word;
    }));
    // The network hears letters as they begin, so words end too soon.
    for (const words of found) words.forEach((word, i) => { word.end = Math.min(word.end + LINGER, words[i + 1]?.start ?? Infinity); });
    // Breaks the lyrics may not mark. What is sung in a gap that is not quiet is missing from the lyrics.
    found.forEach((words, i) => {
      // Before the first line, dots only say that the lyrics have yet to start.
      if (!i) return void (words[0].afterBreak = words[0].start >= BREAK);
      const from = found[i - 1]?.at(-1).end, to = words[0].start;
      const gap = hushed.slice(Math.round(from / FRAME), Math.round(to / FRAME));
      words[0].afterBreak = to - from >= BREAK && gap.filter(Boolean).length >= EMPTY * gap.length;
    });
    return found;
  }

  // The same audio again, for other timestamps or none.
  function retry(others) {
    if (others[0].time === null && frames * count > LARGEST) return null;
    const again = createAligner(others, frames, classes);
    for (const [probabilities, quiet] of pieces) again.add(probabilities, quiet);
    return again.finish();
  }

  return {
    get done() { return time >= frames; },

    /** Adds frames of `classes` values each, and whether each is quiet. */
    add(probabilities, quiet) {
      pieces.push([probabilities, quiet]);
      if (!fits) return void (time += probabilities.length / classes);
      const begin = time, stop = Math.min(frames, begin + probabilities.length / classes);
      for (; time < stop; time++) {
        const previousLow = low;
        while (expired < count && last[expiry[expired]] <= time) {
          // A path must be past every letter whose time is up.
          low = Math.max(low, 2 * expiry[expired] + 2);
          expired++;
        }
        while (opened < count && first[opened] <= time) opened++;
        const high = Math.min(states - 1, 2 * opened);
        rowStart.push(used);
        rowLow.push(low);
        if (low > high) {
          fits = false;
          time = stop;
          return;
        }

        const at = (time - begin) * classes, row = probabilities.slice(at, at + classes);
        values.push(row);
        hushed.push(!!quiet[time - begin]);
        let loudest = FLOOR;
        for (const value of row) if (value > loudest) loudest = value;
        const hush = quiet[time - begin] ? HUSH : 0;
        const silence = Math.max(FLOOR, row[BLANK]), other = Math.max(silence, Math.fround(loudest - SKIP));
        const betweenLines = timed ? other : loudest;

        if (used + high - low + 1 > steps.length) {
          const larger = new Uint8Array(steps.length * 2 + states);
          larger.set(steps);
          steps = larger;
        }
        const base = used - low;
        used += high - low + 1;
        // Downwards, so the states below still hold the previous frame.
        for (let state = high; state >= low; state--) {
          let best = score[state], move = 0, emission;
          if (state % 2) {
            const token = state >> 1;
            if (time < first[token] || time >= last[token]) {
              score[state] = IMPOSSIBLE;
              continue;
            }
            let one = time === 0 && token === 0 ? 0 : score[state - 1];
            let two = token > 0 && tokens[token] !== tokens[token - 1] ? score[state - 2] : IMPOSSIBLE;
            if (timed && startsLine[token]) {
              const cost = PRIOR * Math.abs(time - lines[lineOf[token]].time / FRAME) * FRAME;
              one = Math.fround(one - cost);
              two = Math.fround(two - cost);
            }
            if (one > best) { best = one; move = 1; }
            if (two > best) { best = two; move = 2; }
            emission = Math.fround(Math.max(FLOOR, row[tokens[token]]) - hush);
          } else {
            if (state > 0 && score[state - 1] > best) { best = score[state - 1]; move = 1; }
            const next = state >> 1;
            emission = next === 0 || next === count || startsLine[next] ? betweenLines
              : wordOf[next] !== wordOf[next - 1] ? other
              : Math.fround(silence - hush);
          }
          score[state] = best + emission;
          steps[base + state] = move;
        }
        // Only now, as this frame could still be reached from a letter sung until the last one.
        for (let state = previousLow; state < low; state++) score[state] = IMPOSSIBLE;
      }
    },

    /** Every line, once all the audio is in. Null if the lyrics cannot fit it, or do not seem to be the song's. */
    finish() {
      if (time < frames || !fits) return null;
      const state = score[states - 1] >= score[states - 2] ? states - 1 : states - 2;
      if (score[state] <= IMPOSSIBLE / 2) return null;
      const found = trace(state, time, lines.length);
      return timed || mean(found) >= FIT ? found : null;
    },

    /**
     * `finish`, but allowing for wrong timestamps: { found, moved, ignored }. `moved` is whether they were all early or late,
     * and `ignored` whether they fit so badly that `found` comes from the audio alone.
     */
    settle() {
      const first = this.finish(), shifted = first && timed && correct(lines, first);
      const again = shifted && retry(shifted), found = again || first;
      if (timed && !(found && mean(found) >= DOUBT)) {
        const free = retry(lines.map(({ words }) => ({ time: null, words })));
        if (free && !(found && mean(free) < mean(found) + GAIN)) return { found: free, moved: false, ignored: true };
      }
      return { found, moved: !!again, ignored: false };
    },

    /** The first lines, as far as every path that is still possible agrees on them. */
    settled() {
      if (!fits) return [];
      let live = [];
      for (let state = 0; state < states; state++) if (score[state] > IMPOSSIBLE / 2) live.push(state);
      let at = time;
      while (live.length > 1 && at > 0) {
        at--;
        live = [...new Set(live.map((state) => state - step(state, at)))];
      }
      if (live.length !== 1) return [];
      const passed = lineEnds.findIndex((end) => end > live[0]);
      return trace(live[0], at, passed < 0 ? lines.length : passed);
    },
  };
}

// The frames in which each letter may be sung.
function limits(lines, lineOf, startsLine, frames) {
  const starts = lines.map(({ time }) => time / FRAME);
  const ends = starts.map((_, i) => (i + 1 < starts.length ? starts[i + 1] + TAIL / FRAME : frames));
  if (lines.length > 2) {
    const lengths = lines.map(({ words }) => words.reduce((sum, word) => sum + word.length, 0));
    const paces = starts.slice(1).map((next, i) => (next - starts[i]) / lengths[i]).sort((a, b) => a - b);
    const middle = paces.length >> 1;
    const pace = paces.length % 2 ? paces[middle] : (paces[middle - 1] + paces[middle]) / 2;
    ends.forEach((end, i) => { ends[i] = Math.min(end, starts[i] + SLACK / FRAME + STRETCH * pace * lengths[i]); });
  }
  const first = [], last = [];
  lineOf.forEach((line, i) => {
    const begin = Math.max(0, Math.trunc(starts[line] - EARLY / FRAME), first.at(-1) ?? 0);
    const end = startsLine[i] ? starts[line] + LATE / FRAME : ends[line];
    first.push(begin);
    last.push(Math.max(begin + 3, Math.min(frames, Math.ceil(end) + 1)));
  });
  return { first, last };
}
