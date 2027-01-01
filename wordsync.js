// Finds when each word is sung, while the vocals are still being separated.
import { createQuiet } from './align.js';
import { CTX_FRAMES, FRAMES, STEP_FRAMES, WINDOW, createLetters } from './letters.js';
import { createVoices, haveVoices } from './voices.js';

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
  const frames = resampler.total < 400 ? 0 : Math.floor((resampler.total - 400) / 320) + 1;
  const letters = await createLetters(haveVoices(lines));
  const voices = createVoices(lines, frames), isQuiet = createQuiet();
  const audio = new Float32Array(WINDOW); // from winStart
  const vocals = new Float32Array(resampler.total);
  let filled = 0, received = 0, winStart = 0, emitted = 0, windowCount = 0, heard = 0, busy = 0, waiting = [];
  const shown = []; // the words of each line as last sent, and whether they are sure, in JSON

  // Sends the lines whose words are new or have changed, as later ones and the whole song can do.
  // Only the whole song's are judged.
  // Lyrics without timestamps come as a whole each time, as the page puts the lines that have no place yet after the rest.
  const isTimed = lines[0].time !== null;
  const show = (found, ignored = false, sure = [], offset = 0, complete = false) => {
    const lines = [];
    let isNew = complete;
    found.forEach((words, i) => {
      const text = words?.length ? JSON.stringify([words, sure[i] ?? null]) : undefined;
      if (!text) return;
      const isSame = text === shown[i];
      if (isSame && !ignored && isTimed) return;
      isNew ||= !isSame;
      shown[i] = text;
      lines.push([i, words, sure[i] ?? null]);
    });
    if (lines.length && (isNew || ignored)) postMessage({ type: 'lines', lines, ignored, offset, complete });
  };

  async function run() {
    windowCount++;
    const startFrame = winStart / 320;
    const skip = emitted - startFrame;
    const remaining = frames - emitted;
    const isLast = received >= length && startFrame + FRAMES >= frames;
    const take = isLast ? Math.min(remaining, FRAMES - skip) : Math.min(remaining, STEP_FRAMES);
    const full = await letters(audio.subarray(0, filled));
    const width = full.length / FRAMES;
    const squares = Array.from({ length: take }, (_, i) => {
      const from = (skip + i) * 320;
      return audio.subarray(from, Math.min(filled, from + 400)).reduce((sum, x) => sum + x * x, 0) / 400;
    });
    voices.add(full.subarray(skip * width, (skip + take) * width), squares.map(isQuiet), squares);
    emitted += take;
    const nextStartFrame = Math.max(0, emitted - CTX_FRAMES);
    const advance = (nextStartFrame - startFrame) * 320;
    audio.copyWithin(0, advance);
    filled = Math.max(0, filled - advance);
    winStart = nextStartFrame * 320;
    if (voices.done) {
      const { found, ignored, sure, offset } = voices.settle(vocals);
      if (!found) throw new Error('The lyrics do not fit the song');
      show(found, ignored, sure, offset, true);
    } else {
      const found = voices.early();
      if (found) show(found);
    }
  }

  return async (input) => {
    const began = performance.now(), before = windowCount;
    received += input.length;
    const added = resampler.add(input);
    vocals.set(added, heard);
    heard += added.length;
    waiting = waiting.concat(added);
    while (waiting.length && !voices.done) {
      const take = waiting.splice(0, WINDOW - filled);
      audio.set(take, filled);
      filled += take.length;
      if (filled === WINDOW) await run();
    }
    while (received >= length && !voices.done) await run();
    busy += (performance.now() - began) / 1000;
    // Audio aligned for each second of work, without the waits for vocals.
    const covered = Math.min(length / 44100, emitted * 0.02);
    if (windowCount > before) postMessage({ type: 'speed', speed: covered / busy });
    if (voices.done) postMessage({ type: 'done' });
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
