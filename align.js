// Finds when each word of line-synced lyrics is sung, from the probability of each letter over time.
// One Viterbi pass over the song, in which a line may only start near its timestamp, if it has one. The same as WordAligner.swift.

const EARLY = 2, LATE = 2.5; // seconds a line may start before or after its timestamp
const TAIL = 1.5; // seconds a line may run past the next one's timestamp
const SPILL = 2; // cost for each second a timed line runs past the next one's timestamp
const PRIOR = 3; // cost of each second between a line's timestamp and its start
// The same once the song is over, if the lines' median deviation from the usual gap to their timestamps is under STEADY seconds.
// Under a held note, few letters are heard, and lines would drift from good timestamps.
export const FIRM = 8;
const STEADY = 0.2;
// Prefer a space heard between words. From 3 up, words shrink.
const SPACE_BONUS = 1.5;
// A small cost per second keeps a line from stretching across an omitted intro or ad-lib.
// Timed vocalisations can have long pauses, so leave those gaps alone.
const APART = 1;
const VOCALISATION = /^(?:u*o+h*|a+w+|a+h+a*h*|ahha|(?:la|na)+|who+a+h*|wo+a+h*|hey+|uh+|yeah+|o*(?:ho+)+h*)$/;
function isVocalisation(word) {
  return VOCALISATION.test(Array.from(word, id => 'abcdefghijklmnopqrstuvwxyz'[id - 3] ?? '?').join(''));
}
// Lines of vocalisations in a row fit as well a syllable early or late, so there the longer breaths between them show where each
// starts: a second without a letter before it is worth this much, and no more than LONG seconds are.
const BREATHS = 12, LONG = 1;
// Some lyrics write a line twice, the second time in brackets, though it is sung once. Skipping the copy costs this much for each
// of its letters, so it is kept if it is heard.
const COPY = 4.5;
// The first lines wait for the rest if their words' mean score is below this, in case their timestamps are wrong.
const FIT = -4.2;
// Wrong timestamps also force lines into places that do not suit them, so how far each is from its own varies. The median
// deviation of that in seconds, over the last RECENT lines, counts this much against the score. Fewer than three cannot show it.
const WOBBLE = 2, RECENT = 12, FIT_ALONE = -3.5;
// How much better lyrics without timestamps must fit than the same letters backwards. Else they are taken for another song's.
// The score alone cannot tell, as it depends more on how clearly the singer can be heard.
const ORDER = 0.42;
// The same for ignoring timestamps. More, as lyrics that leave out a verse can fit it better than the lines they do have.
const SURE = 0.6;
const DOUBT = -2.3; // mean score below which timestamps may be wrong, so the lyrics are also tried without them
const GAIN = 0.3; // and by how much that must improve it for them to be ignored,
const AGREE = 0.4; // unless this share of the lines still starts within a second of them. Lines may fit a repeat of theirs better
// Mean score below which a line is not where its timestamp says, though the others may be: some copies stamp the first line after an
// instrumental where that begins. It is then looked for anywhere between its neighbours, and moves there if its score gets better by REGAIN.
const LOST = -4, REGAIN = 2;
const LOOSE = 0.1; // share of lines over a second from where their timestamps put them, above which other copies' are tried
export const LARGEST = 1e8; // frames x letters that lyrics without timestamps may take, at two bytes each
const FLOOR = -12; // log-probabilities are raised to this, so one bad frame cannot rule out a path
const STRETCH = 2, SLACK = 2; // a line lasts at most SLACK seconds + STRETCH x its length at the song's median pace
const HUSH = 0.25; // cost of each quiet frame inside a word, which would otherwise stretch over the breath after a phrase
const QUIET = 12; // decibels below the loud parts of the vocals so far
export const OFFSET = 0.4; // seconds the timestamps must be out by, as a whole, to be corrected
const FALL = 8, FALL_LAST = 10; // decibels below its loudest at which a word has ended, and the last word of a line
const LINGER = 0.04; // seconds a word lasts after that
// Before a pause, a word ends in the frame near there that is likeliest to be its end. SPREAD seconds away cost as much as being
// e times less likely, it may be up to REACH seconds later, and SETTLE seconds are added once it is found.
const SPREAD = 0.8, REACH = 2, SETTLE = 0.02;
const HOLD = 8; // seconds after its last letter was heard that a word may be held. If a line's last word is louder for longer,
const UNSURE = 0.1; // it is another voice or an echo, and the word gets this instead
const BREAK = 5; // seconds without words that make a break, when at least
const EMPTY = 0.6; // of it is quiet
// Lines of lyrics without timestamps can be placed before the song is over, though later audio may still prove them wrong. For that,
// each frame with a letter costs MISSED unless a word explains it, or the best path so far would be to place nothing. It is looked at
// every LOOK seconds. A line is placed once it ended WAIT seconds ago and has moved no more than STILL since the last look, if the lines
// gain at least SHARE of what explaining every letter since the first would. Another song's do not. As EarlyPlacement.swift.
const MISSED = 4, LOOK = 3.28, WAIT = 3, STILL = 0.3, SHARE = 0.5;
const BLANK = 0, SPACE = 1;
const IMPOSSIBLE = -1e9;
const BIAS = 0.015; // seconds into the song that the first frame stands for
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

const median = (values) => values.sort((a, b) => a - b)[values.length >> 1];

// The median deviation of the gaps between lines and their timestamps, over the last `count`.
function unsteadiness(found, lines, count = Infinity) {
  const gaps = found.map((words, i) => words[0].start - lines[i].time).slice(-count), middle = median(gaps);
  return median(gaps.map((gap) => Math.abs(gap - middle)));
}

// The share of lines more than a second from where their timestamps put them, allowing for a shift of them all.
function looseness(found, lines) {
  const gaps = found.map((words, i) => words[0].start - lines[i].time), middle = median([...gaps]);
  return gaps.filter((gap) => Math.abs(gap - middle) > 1).length / gaps.length;
}

/** Whether the lines found so far suggest that their timestamps are right. `found` has nothing for the others. */
export function seemRight(found, lines) {
  const [some, stamps] = known(found, lines);
  if (some.length < 3) return some.length > 0 && mean(some) >= FIT_ALONE;
  return mean(some) - WOBBLE * unsteadiness(some, stamps, RECENT) >= FIT;
}

/** Whether they are as close to their timestamps as FIRM needs. */
export function areSteady(found, lines) {
  const [some, stamps] = known(found, lines);
  return some.length >= 3 && unsteadiness(some, stamps) < STEADY
    && Math.abs(median(some.map(([{ start }], i) => start - stamps[i].time))) < OFFSET;
}

const known = (found, lines) => {
  const places = [...lines.keys()].filter((i) => found[i]?.length);
  return [places.map((i) => found[i]), places.map((i) => lines[i])];
};

// The lines with their timestamps moved by however far most of them were out, or null if they were about right. Lines
// such as "la la la" fit in many places, so they have no say.
function correct(lines, found) {
  const gaps = lines.flatMap(({ time, words }, i) => (new Set(words.map(String)).size > 2 ? [found[i][0].start - time] : []))
    .sort((a, b) => a - b);
  const offset = gaps[gaps.length >> 1];
  if (gaps.length < 5 || Math.abs(offset) < OFFSET) return null;
  return lines.map(({ time, words, copied }) => ({ time: time + offset, words, copied }));
}

/**
 * `lines` are [{ time, words }] in order, each word a list of letter ids and neither ever empty. Every time is null if the
 * lyrics have none. `copied` is whether the second half of the words is a copy of the first that may not be sung. If it is not,
 * its words get the times of the first. `frames` is the length of the whole song. Audio can be added as it arrives, and `settled` returns the lines that no later audio can change.
 * `prior` is as PRIOR. With `placing`, lyrics without timestamps are `placed` as the audio arrives, and `finish` is not the song's answer.
 */
export function createAligner(lines, frames, classes, prior = PRIOR, placing = false) {
  const tokens = [], wordOf = [], lineOf = [], startsLine = [], startsWord = [], lineEnds = [];
  const skips = new Map(); // from the state after a copy to the one before it
  let wordCount = 0;
  lines.forEach(({ words, copied }, line) => {
    const begin = tokens.length;
    words.forEach((word, position) => {
      word.forEach((token, letter) => {
        tokens.push(token);
        wordOf.push(wordCount);
        lineOf.push(line);
        startsLine.push(position === 0 && letter === 0);
        startsWord.push(letter === 0);
      });
      wordCount++;
    });
    lineEnds.push(2 * tokens.length); // the state after the line's last letter
    const span = tokens.length - begin;
    // Vocalisations and single words often do repeat. Steps are stored in a byte each.
    if (copied && span % 2 === 0 && !words.every(isVocalisation) && new Set(words.map(String)).size > 1 && span < 256)
      skips.set(2 * tokens.length, 2 * (begin + span / 2));
  });
  const count = tokens.length, states = 2 * count + 1, timed = lines[0].time !== null;
  const vocal = lines.map(({ words }) => timed && words.every(isVocalisation));
  const follows = vocal.map((is, i) => is && i > 0 && vocal[i - 1]);
  const apart = vocal.map((is) => (is ? 0 : Math.fround(APART * FRAME)));
  const nextLine = timed ? lines.map((_, i) => (i + 1 < lines.length ? lines[i + 1].time / FRAME : frames)) : null;
  const spillCost = Math.fround(SPILL * FRAME);
  if (!timed && frames * count > LARGEST) throw new Error('The song is too long for lyrics without timestamps');
  const { first, last } = timed ? limits(lines, lineOf, startsLine, frames)
    : { first: tokens.map(() => 0), last: tokens.map(() => frames) };
  const expiry = first.map((_, i) => i).sort((a, b) => last[a] - last[b]);

  // Even states are the gaps around the letters; 2k + 1 is letter k.
  const score = new Float32Array(states).fill(IMPOSSIBLE);
  score[0] = 0;
  // Only the states a finished path could be in are visited and stored.
  let steps = new Uint8Array(timed ? 65536 : frames * states), used = 0;
  const rowStart = [], rowLow = [], values = [], hushed = [], powers = [], closing = [], pieces = [];
  let expired = 0, opened = 0, low = 0, time = 0, fits = true, unheard = 0; // frames since a letter was the likeliest
  // The lines placed, where each started at the last look, and how many of the frames before each had a letter as the likeliest.
  const placed = [], lettersBefore = [0];
  let lastStarts = null;
  let clarity = 0; // how likely the letters last traced are against the likeliest in the same frames, as a mean log ratio

  const step = (state, at) => steps[rowStart[at] + state - rowLow[at]];

  // The mean power of a frame and the ones beside it.
  const power = (at) => (powers[Math.max(0, at - 1)] + powers[at] + powers[Math.min(frames - 1, at + 1)]) / 3;

  // When a word ends: soon after it falls well below its loudest, or as the next word starts. The network hears letters as they
  // begin, so it cannot tell. `begin` is the word's first frame, `last` its last letter's, and `heard` the one after the last in
  // which it was heard. `next` is the next word's first, or undefined if all that is known is that it is `reached` or later.
  // Null if later audio could change it.
  function ending(begin, last, heard, next, reached, isLast) {
    const known = next !== undefined || time >= frames, latest = next === undefined ? frames * FRAME : next * FRAME + BIAS;
    const limit = (end) => Math.min(Math.max(end, begin * FRAME + BIAS + 2 * FRAME), latest);
    const stop = Math.min(frames, next ?? frames), until = Math.min(stop, heard + HOLD / FRAME);
    const least = 10 ** (-(isLast ? FALL_LAST : FALL) / 10);
    let loudest = 0, end = isLast && until < stop ? limit(heard * FRAME + BIAS + UNSURE) : latest;
    for (let at = begin; at < until; at++) {
      if ((at + 1 >= time && time < frames) || (!known && at >= reached)) return null;
      const now = power(at);
      loudest = Math.max(loudest, now);
      if (at > last && now < loudest * least) {
        end = limit(at * FRAME + LINGER);
        break;
      }
    }
    if (!known && end > reached * FRAME) return null;
    return closing.length ? likeliest(end, begin, last, latest, known ? frames : reached) : end;
  }

  // The likeliest end near `end`, where the word's loudness fell. Null if later audio could change it.
  function likeliest(end, begin, last, latest, reached) {
    const seconds = (at) => at * FRAME + BIAS, frame = (time) => (time - BIAS) / FRAME;
    const low = Math.ceil(frame(Math.max(seconds(last), seconds(begin) + 2 * FRAME)));
    const high = Math.min(Math.floor(frame(Math.min(latest, end + REACH))), frames - 1);
    const now = Math.min(Math.max(0, Math.round(frame(end))), frames - 1);
    if (Math.max(high, now) >= Math.min(reached, time)) return null;
    let best = end, most = closing[now];
    for (let at = low; at <= high && low < high; at++) {
      const value = closing[at] - Math.abs(seconds(at) - end) / SPREAD;
      if (value > most) { best = seconds(at); most = value; }
    }
    return Math.min(best + SETTLE, latest);
  }

  // Follows the path in `state` after frame `end - 1` back to the start. Stops before a line whose end is not certain yet.
  function trace(state, end, lineCount) {
    const begins = new Array(wordCount).fill(0), ends = begins.slice(), heard = begins.slice(), total = begins.slice();
    const sung = new Array(count); // each letter's first frame
    let behind = 0, letters = 0;
    for (let at = end - 1; at >= 0; at--) {
      if (state % 2) {
        const token = state >> 1, word = wordOf[token];
        if (!heard[word]) ends[word] = at + 1;
        begins[word] = sung[token] = at;
        heard[word]++;
        const value = Math.max(FLOOR, values[at][tokens[token]]);
        total[word] += value;
        behind += value - Math.max(...values[at]);
        letters++;
      }
      state -= step(state, at);
    }
    clarity = behind / letters;
    let next = 0, letter = 0;
    const found = [];
    for (const { words } of lines.slice(0, lineCount)) {
      // The words of a copy that was skipped were not heard.
      const silent = heard.slice(next, next + words.length).filter((n) => !n).length, spoken = words.slice(0, words.length - silent);
      const after = next + words.length;
      const line = spoken.map((ids, i) => {
        const start = begins[next] * FRAME + BIAS, isLast = i === spoken.length - 1;
        const letters = ids.map(() => sung[letter++]);
        const follower = isLast ? after : next + 1, following = heard[follower] ? begins[follower] : undefined;
        const word = { start, end: ending(begins[next], letters.at(-1), ends[next], following, end, isLast),
          score: total[next] / heard[next], letters: letters.map((at) => at * FRAME + BIAS) };
        next++;
        return word;
      });
      if (line.some((word) => word.end === null)) break;
      if (silent) {
        next = after;
        letter += words.slice(spoken.length).flat().length;
        line.push(...line.map((word) => ({ ...word })));
      }
      found.push(line);
    }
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

  // Places the lines that are probably right by now.
  function look() {
    let state = 0;
    for (let i = 1; i < states; i++) if (score[i] > score[state]) state = i;
    const passed = lineEnds.findIndex((end) => end > state);
    const found = trace(state, time, passed < 0 ? lines.length : passed), before = lastStarts;
    lastStarts = found.map(([{ start }]) => start);
    // The path can go back behind lines already placed, and then on again.
    if (!before || Math.min(found.length, before.length) <= placed.length) return;
    const begin = Math.min(time, Math.max(0, Math.trunc(found[0][0].start / FRAME)));
    if (score[state] - score[0] < SHARE * MISSED * Math.max(1, lettersBefore[time] - lettersBefore[begin])) return;
    for (let i = placed.length; i < Math.min(found.length, before.length); i++) {
      if (found[i].at(-1).end > time * FRAME - WAIT || Math.abs(before[i] - found[i][0].start) > STILL) return;
      placed.push(found[i]);
    }
  }

  // The same audio again, for other timestamps or none, or another `prior`.
  function retry(others, prior) {
    if (others[0].time === null && frames * count > LARGEST) return null;
    const again = createAligner(others, frames, classes, prior);
    for (const piece of pieces) again.add(...piece);
    const found = again.finish();
    return found && { found, clarity: again.clarity };
  }

  // `found` with each run of LOST lines placed by the audio alone, between the lines around it, if that suits them far better.
  function regained(found, stamps) {
    const index = (seconds) => Math.min(frames, Math.max(0, Math.round(seconds / FRAME)));
    const isLost = found.map((words) => mean([words]) < LOST), endOf = (words) => Math.max(...words.map(({ end }) => end));
    const starts = isLost.includes(true) && pieces[0][3] ? pieces.flatMap((piece) => [...piece[3]]) : null;
    const result = [...found];
    for (let next = 0; next < found.length; next++) {
      const first = next;
      while (isLost[next]) next++;
      if (next === first) continue;
      const begin = first ? index(endOf(found[first - 1])) : 0, stop = next < found.length ? index(found[next][0].start - BIAS) : frames;
      const some = stamps.slice(first, next).map(({ words, copied }) => ({ time: null, words, copied }));
      if (begin >= stop || (stop - begin) * some.flatMap(({ words }) => words.flat()).length > LARGEST) continue;
      const letters = new Float32Array((stop - begin) * classes);
      for (let at = begin; at < stop; at++) letters.set(values[at], (at - begin) * classes);
      const free = createAligner(some, stop - begin, classes);
      free.add(letters, hushed.slice(begin, stop), powers.slice(begin, stop), starts?.slice(begin, stop), closing.slice(begin, stop));
      const better = free.finish(), offset = begin * FRAME;
      if (!better || mean(better) < mean(found.slice(first, next)) + REGAIN) continue;
      better.forEach((words, i) => {
        result[first + i] = words.map((word) => ({ ...word, start: word.start + offset, end: word.end + offset, letters: word.letters.map((at) => at + offset) }));
        result[first + i][0].moved = true;
      });
      // The pauses around them are others now.
      for (let i = first; i <= Math.min(next, found.length - 1); i++) {
        const from = i ? endOf(result[i - 1]) : 0, [word, ...rest] = result[i], gap = hushed.slice(index(from), index(word.start));
        const afterBreak = word.start - from >= BREAK && (!i || (gap.length > 0 && gap.filter(Boolean).length >= EMPTY * gap.length));
        result[i] = [{ ...word, afterBreak }, ...rest];
      }
    }
    return result;
  }

  // Whether lyrics that were aligned without timestamps are the song's.
  function belong(clarity, least) {
    const backwards = retry(lines.map(({ words }) => ({ time: null, words: words.map((word) => word.toReversed()).reverse() })).reverse());
    return !backwards || clarity - backwards.clarity >= least;
  }

  return {
    get done() { return time >= frames; },
    get clarity() { return clarity; },

    /**
     * Adds frames of `classes` values each, whether each is quiet, and each one's mean square. If the network hears where words
     * start and end, also what a word gains by starting in each, and the log chance of one ending there.
     */
    add(probabilities, quiet, squares, starts, ends = []) {
      if (!placing) pieces.push([probabilities, quiet, squares, starts, ends]);
      powers.push(...squares);
      closing.push(...ends);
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
        const hush = quiet[time - begin] ? HUSH : 0, breath = BREATHS * Math.min(LONG, unheard * FRAME);
        const isLetter = loudest > row[BLANK] && loudest > row[SPACE];
        unheard = isLetter ? 0 : unheard + 1;
        // Inside a word too, or a path could wait there for free.
        const missed = placing && isLetter ? MISSED : 0;
        const silence = Math.max(FLOOR, row[BLANK]), between = Math.max(Math.fround(loudest - missed), Math.fround(row[SPACE] + SPACE_BONUS));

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
              const line = lineOf[token];
              const cost = prior * Math.abs(time - lines[line].time / FRAME) * FRAME - (follows[line] ? breath : 0);
              one = Math.fround(one - cost);
              two = Math.fround(two - cost);
            }
            if (starts && startsWord[token]) {
              one = Math.fround(one + starts[time - begin]);
              two = Math.fround(two + starts[time - begin]);
            }
            if (one > best) { best = one; move = 1; }
            if (two > best) { best = two; move = 2; }
            const over = timed && time > nextLine[lineOf[token]] ? spillCost : 0;
            emission = Math.fround(Math.fround(Math.max(FLOOR, row[tokens[token]]) - hush) - over);
          } else {
            if (state > 0 && score[state - 1] > best) { best = score[state - 1]; move = 1; }
            const before = skips.get(state);
            if (before !== undefined) {
              const skip = Math.fround(score[before] - COPY * (state - before) / 2);
              if (skip > best) { best = skip; move = state - before; }
            }
            const next = state >> 1;
            if (next === 0 || next === count || lineOf[next] !== lineOf[next - 1]) emission = between;
            else {
              const over = timed && time > nextLine[lineOf[next]] ? spillCost : 0;
              emission = Math.fround(Math.fround(wordOf[next] === wordOf[next - 1] ? silence - hush - missed : between - apart[lineOf[next]]) - over);
            }
          }
          score[state] = best + emission;
          steps[base + state] = move;
        }
        // Only now, as this frame could still be reached from a letter sung until the last one.
        for (let state = previousLow; state < low; state++) score[state] = IMPOSSIBLE;
        if (!placing) continue;
        lettersBefore.push(lettersBefore.at(-1) + isLetter);
        if ((time + 1) % Math.round(LOOK / FRAME) || time + 1 === frames) continue;
        time++; // the frame is over
        look();
        time--;
      }
    },

    /** The first lines of lyrics without timestamps, as far as they are probably right. They stay as they are. */
    placed() { return placed; },

    /** Every line, once all the audio is in. Null if the lyrics cannot fit it. Can only be called once. */
    finish() {
      if (time < frames || !fits) return null;
      const state = score[states - 1] >= score[states - 2] ? states - 1 : states - 2;
      if (score[state] <= IMPOSSIBLE / 2) return null;
      const found = trace(state, time, lines.length);
      steps = null; // up to 200 MB, and `belong` needs as much again
      return found;
    },

    /**
     * `finish`, but allowing for wrong timestamps: { found, ignored }. `ignored` is whether they fit so badly that `found`
     * comes from the audio alone, or from the timestamps in another copy of the lyrics (a line's `others`). `found` is null
     * for another song's lyrics.
     */
    settle() {
      const own = this.settleOwn();
      if (!timed || (own.found && !own.ignored && looseness(own.found, lines) <= LOOSE)) return own;
      let best = own, least = LOOSE;
      for (const k of (lines[0].others ?? []).keys()) {
        const stamps = lines.map(({ words, others, copied }) => ({ time: others[k], words, copied })), light = retry(stamps)?.found;
        const found = light && ((unsteadiness(light, stamps) < STEADY && retry(stamps, FIRM)?.found) || light);
        // The audio must agree with them too.
        if (!found || (own.found && mean(found) < mean(own.found) - (own.ignored ? GAIN : 0))) continue;
        const loose = looseness(found, stamps);
        if (loose < least) [best, least] = [{ found, ignored: true }, loose];
      }
      return best;
    },

    /** The same with these timestamps only. */
    settleOwn() {
      const first = this.finish(), shifted = first && timed && correct(lines, first);
      if (first && !timed) return { found: belong(clarity, ORDER) ? first : null, ignored: false };
      const again = shifted && retry(shifted)?.found, found = again || first, stamps = again ? shifted : lines;
      if (timed && !(found && mean(found) >= DOUBT)) {
        const free = retry(lines.map(({ words, copied }) => ({ time: null, words, copied })));
        const near = free?.found.filter(([{ start }], i) => Math.abs(start - stamps[i].time) < 1).length;
        const worse = free && !(found && (mean(free.found) < mean(found) + GAIN || near >= AGREE * lines.length));
        if (worse && belong(free.clarity, SURE)) return { found: free.found, ignored: true };
      }
      const steady = found && unsteadiness(found, stamps) < STEADY;
      const held = (steady && retry(stamps, FIRM)?.found) || found;
      return { found: held && regained(held, stamps), ignored: false };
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
