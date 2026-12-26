// Finds when each word is sung, while the vocals are still being separated.
import { createAligner, createQuiet, seemRight } from './align.js';
import { CLASSES, FRAMES, WINDOW, createLetters } from './letters.js';

const STEP = 102400, CONTEXT = 160; // samples between windows, and the frames each shares with the one before
const UP = 160, DOWN = 441; // 44.1 to 16 kHz

/** Resamples to 16 kHz as the audio arrives. */
export function createResampler(length) {
  const HALF = 48; // input samples either side
  const cutoff = 0.95 * (UP / DOWN), beta = 9;
  const bessel = (x) => {
    let sum = 1, term = 1;
    for (let k = 1; term > 1e-10 * sum; k++) sum += term *= (x / (2 * k)) ** 2;
    return sum;
  };
  // A Kaiser-windowed sinc for each of the 160 positions between two input samples.
  const filters = Array.from({ length: UP }, (_, phase) => {
    const taps = Float32Array.from({ length: 2 * HALF }, (_, i) => {
      const x = i - HALF + 1 - phase / UP, edge = x / HALF;
      if (Math.abs(edge) >= 1) return 0;
      const sinc = x === 0 ? cutoff : Math.sin(Math.PI * cutoff * x) / (Math.PI * x);
      return sinc * bessel(beta * Math.sqrt(1 - edge * edge)) / bessel(beta);
    });
    const sum = taps.reduce((a, b) => a + b);
    return taps.map((tap) => tap / sum);
  });
  const total = Math.ceil((length * UP) / DOWN);
  // `kept` starts at input sample `base`; silence comes before and after the song.
  let kept = new Float32Array(HALF), base = -HALF, received = 0, made = 0;

  return {
    total,
    add(input) {
      received += input.length;
      const tail = received >= length ? HALF + 1 : 0;
      const joined = new Float32Array(kept.length + input.length + tail);
      joined.set(kept);
      joined.set(input, kept.length);
      const out = [];
      for (; made < total; made++) {
        const at = Math.floor((made * DOWN) / UP), start = at - HALF + 1 - base;
        if (start + 2 * HALF > joined.length) break;
        const taps = filters[(made * DOWN) % UP];
        let sum = 0;
        for (let i = 0; i < 2 * HALF; i++) sum += joined[start + i] * taps[i];
        out.push(sum);
      }
      const drop = Math.max(0, Math.floor((made * DOWN) / UP) - HALF + 1 - base);
      kept = joined.slice(drop);
      base += drop;
      return out;
    },
  };
}

async function start({ length, lines }) {
  const resampler = createResampler(length);
  const frames = Math.max(0, Math.floor((resampler.total - 400) / 320) + 1);
  const letters = await createLetters();
  const aligner = createAligner(lines, frames, CLASSES), isQuiet = createQuiet();
  const audio = new Float32Array(WINDOW); // from the start of the next window
  let filled = 0, received = 0, window = 0, shown = 0, busy = 0, waiting = [];

  const show = (all) => {
    if (all.length > shown) postMessage({ type: 'lines', first: shown, lines: all.slice(shown) });
    shown = Math.max(shown, all.length);
  };

  async function run() {
    const skip = window++ ? CONTEXT : 0;
    const values = (await letters(audio.subarray(0, filled))).subarray(skip * CLASSES);
    const quiet = Array.from({ length: values.length / CLASSES }, (_, i) => {
      const from = (skip + i) * 320;
      return isQuiet(audio.subarray(from, Math.min(filled, from + 400)).reduce((sum, x) => sum + x * x, 0) / 400);
    });
    aligner.add(values, quiet);
    audio.copyWithin(0, STEP);
    filled = Math.max(0, filled - STEP);
    if (aligner.done) {
      const { found, moved, ignored } = aligner.settle();
      if (!found) throw new Error('The lyrics do not fit the song');
      if (moved || ignored) postMessage({ type: 'lines', first: 0, lines: found, ignored });
      else show(found);
    } else if (lines[0].time !== null) { // else they could be anywhere until the song is over
      const settled = aligner.settled();
      // With wrong timestamps they still could be.
      if (settled.length && seemRight(settled)) show(settled);
    }
  }

  return async (input) => {
    const began = performance.now(), before = window;
    received += input.length;
    waiting = waiting.concat(resampler.add(input));
    while (waiting.length && !aligner.done) {
      const take = waiting.splice(0, WINDOW - filled);
      audio.set(take, filled);
      filled += take.length;
      if (filled === WINDOW) await run();
    }
    while (received >= length && !aligner.done) await run();
    busy += (performance.now() - began) / 1000;
    // Audio aligned for each second of work, without the waits for vocals.
    const covered = Math.min(length / 44100, (window * STEP + CONTEXT * 320) / 16000);
    if (window > before) postMessage({ type: 'speed', speed: covered / busy });
    if (aligner.done) postMessage({ type: 'done' });
  };
}

// The first message has the lyrics and the rest the vocals. Each waits for the one before.
let queue = null;
if (globalThis.WorkerGlobalScope) onmessage = ({ data }) => {
  const fail = (error) => {
    postMessage({ type: 'error', detail: String(error?.message ?? error) });
    return new Promise(() => {}); // the page ends this worker
  };
  queue = queue ? queue.then(async (add) => { await add(data); return add; }).catch(fail) : start(data).catch(fail);
};
