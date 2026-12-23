// Separates a song in chunks, streaming the finished audio back.
import { stft, istft } from './dsp.js';
import { createEngine, KERNEL_NAMES, kernelName } from './engine.js';

// 176 frames is 4 s. Others are for memory experiments.
let FRAMES, CHUNK, OVERLAP, STEP;
function setFrames(frames) {
  FRAMES = frames;
  CHUNK = frames === 176 ? 176400 : (frames - 3) * 1024;
  OVERLAP = Math.round(CHUNK * 0.18);
  STEP = CHUNK - OVERLAP;
}

let engine, backend, profiling;
const CHIP = 'This device’s graphics chip couldn’t run the model.';
// Shown on failure; the error itself is logged.
let problem;

// Cached by content hash.
async function fetchWeights() {
  const index = await (await fetch(new URL('./models/weights.json', import.meta.url), { cache: 'no-cache' })).json();
  const url = new URL(`./models/weights.bin?v=${index.hash}`, import.meta.url);
  // Unavailable without a secure context.
  const cache = self.caches ? await caches.open('stemsplit-weights') : null;
  let response = await cache?.match(url);
  if (!response) {
    response = await fetch(url, { cache: 'no-cache' });
    if (!response.ok) throw new Error(`weights.bin: HTTP ${response.status}`);
    if (cache) {
      for (const old of await cache.keys()) await cache.delete(old);
      await cache.put(url, response.clone());
      await caches.delete('stemsplit-v1'); // from earlier builds
    }
  }
  return { weights: await response.arrayBuffer(), tensors: index.tensors };
}

async function load() {
  problem = 'WebGPU can’t be used here right now.';
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const f16 = adapter.features.has('shader-f16');
  backend = `webgpu ${f16 ? 'fp16' : 'fp32'}`;
  postMessage({ type: 'status', text: `Loading model (${backend})…` });
  const info = adapter.info ?? {};
  const tuneKey = encodeURIComponent(`${info.vendor ?? ''}|${info.architecture ?? ''}|${info.device ?? ''}|${f16 ? 'f16' : 'f32'}|v4`);
  const tuneUrl = new URL(`./__tune/${tuneKey}`, import.meta.url);
  const tuneCache = self.caches ? await caches.open('stemsplit-tune') : null;
  const cachedTile = tuneCache ? await (await tuneCache.match(tuneUrl))?.text() : null;
  problem = 'The model couldn’t be downloaded.';
  const { weights, tensors } = await fetchWeights();
  problem = CHIP;
  engine = await createEngine(adapter, FRAMES, weights, tensors, profiling ? 'profile' : false, cachedTile || null);
  if (tuneCache && !cachedTile && engine.tileConfig) {
    await tuneCache.put(tuneUrl, new Response(engine.tileConfig));
  }
}

// Per-kernel GPU and per-step host time for one chunk.
async function report() {
  const silence = new Float32Array(CHUNK);
  const time = async (f) => { const t = performance.now(); await f(); return Math.round(performance.now() - t); };
  let spec, out;
  const lines = [
    `tile ${engine.tileConfig} (tune ${engine.tuneMs}ms), ${engine.batch} steps at once`,
    `stft ${await time(() => { spec = stft(silence, silence, FRAMES); })}ms`,
    `gpu round trip ${await time(async () => { out = await engine.run(spec); })}ms`,
    `istft ${await time(() => istft(out, FRAMES, CHUNK))}ms`,
  ];
  try {
    const names = KERNEL_NAMES(), sum = {};
    for (const row of await engine.profile()) {
      const kernel = kernelName(engine, names, row);
      sum[kernel] = (sum[kernel] ?? 0) + row.ms;
    }
    const all = Object.entries(sum).sort((a, b) => b[1] - a[1]);
    lines.push(`gpu kernels ${all.reduce((s, [, ms]) => s + ms, 0).toFixed(0)}ms`,
      ...all.slice(0, 8).map(([kernel, ms]) => `  ${kernel} ${ms.toFixed(1)}`));
  } catch (error) {
    lines.push(`no GPU timestamps: ${error.message}`);
  }
  postMessage({ type: 'status', text: lines.join('\n') });
}

async function separate(left, right) {
  const total = left.length;
  const count = 1 + Math.ceil(Math.max(0, total - CHUNK) / STEP);
  const ramp = Float32Array.from({ length: OVERLAP }, (_, i) =>
    0.5 * (1 - Math.cos((Math.PI * i) / (OVERLAP - 1))));
  const bounds = (index) => [index * STEP, Math.min(total, index * STEP + CHUNK)];
  const prepare = (index) => {
    const [start, end] = bounds(index);
    return stft(left.subarray(start, end), right.subarray(start, end), FRAMES);
  };
  // The previous chunk's weighted tail.
  let tail = null;
  const began = performance.now();

  const finish = (index, out) => {
    const [start, end] = bounds(index);
    const last = index === count - 1;
    const voc = istft(out, FRAMES, CHUNK);
    // Final up to the next chunk's start.
    const ready = last ? end - start : STEP;
    const done = voc.map((x, c) => {
      const part = x.slice(0, ready);
      // The ramps sum to 1.
      if (tail) {
        const n = Math.min(OVERLAP, ready);
        for (let i = 0; i < n; i++) part[i] = part[i] * ramp[i] + tail[c][i];
      }
      return part;
    });
    tail = last ? null : voc.map((x) => {
      const t = new Float32Array(OVERLAP);
      for (let i = 0; i < OVERLAP; i++) t[i] = x[STEP + i] * ramp[OVERLAP - 1 - i];
      return t;
    });
    const seconds = (performance.now() - began) / 1000;
    postMessage({
      type: 'audio', start, left: done[0], right: done[1], index: index + 1, count,
      speed: (start + ready) / 44100 / seconds, backend,
    }, [done[0].buffer, done[1].buffer]);
  };

  // Meanwhile, invert the previous chunk and transform the next.
  let spec = prepare(0), previous = null;
  for (let index = 0; index < count; index++) {
    const pending = engine.run(spec);
    if (previous) finish(index - 1, previous);
    spec = index + 1 < count ? prepare(index + 1) : null;
    previous = await pending;
  }
  finish(count - 1, previous);
}

onmessage = async ({ data }) => {
  try {
    setFrames(data.frames ?? 176);
    profiling = data.profile;
    if (!engine) await load();
    problem = CHIP;
    await separate(data.left, data.right);
    if (profiling) await report();
    postMessage({ type: 'done' });
  } catch (error) {
    console.error(error);
    postMessage({ type: 'error', text: problem, detail: String(error?.message ?? error) });
  }
};
