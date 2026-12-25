// The networks' weights: downloaded packed, unpacked while they arrive, and kept unpacked for later visits.
import { unpackLevels } from './unpack.js';

const CACHE = 'stemsplit-weights';
// The hash changes with the file, so a saved copy is never used with a different one.
export const SEPARATOR = './models/separator.bin?v=635aa2e451a4708a';
export const WORDSYNC = './models/wordsync.bin?v=cc15d3b9d7428653';

/** Returns { weights, tensors }: FP16 values as the shaders read them, and { name: [byte offset, count] }. */
export async function loadWeights(file) {
  const key = new URL(`${file}&unpacked`, import.meta.url);
  // Unavailable without a secure context.
  const cache = self.caches ? await caches.open(CACHE) : null;
  const saved = await cache?.match(key);
  if (saved) return read(await saved.arrayBuffer());
  const response = await fetch(new URL(file, import.meta.url), { cache: 'no-cache' });
  if (!response.ok) throw new Error(`${key.pathname}: HTTP ${response.status}`);
  const buffer = write(layOut(await unpackLevels(response.body)));
  if (cache) {
    try {
      for (const old of await cache.keys()) {
        const { pathname } = new URL(old.url);
        // Older versions of this file, and the format before it.
        if (pathname === key.pathname || pathname.endsWith('/weights.bin')) await cache.delete(old);
      }
      await cache.put(key, new Response(buffer));
    } catch (error) {
      console.warn('The unpacked weights could not be saved', error); // Storage may be full.
    }
  }
  return read(buffer);
}

/** Turns levels into { name: Uint16Array }, in blocks of 4 channels. */
function layOut(packed) {
  const tensors = {}, steps = packed.steps.levels;
  let next = 0;
  for (const [name, { shape, rest: [layout], levels }] of Object.entries(packed)) {
    if (name === 'steps' || name.endsWith('.c')) continue;
    if (name.endsWith('.r')) {
      // A large convolution: a step for each output channel (32nds of an octave) and for each input (quarters).
      const base = name.slice(0, -2), columns = packed[`${base}.c`].levels, weight = packed[`${base}.weight`];
      const rowStep = Float64Array.from(levels, (v) => 2 ** ((v + steps[next]) / 32));
      const columnStep = Float64Array.from(columns, (v) => 2 ** ((v + steps[next + 1]) / 4));
      next += 2;
      const values = Float32Array.from(weight.levels, (v, i) =>
        v && v * rowStep[Math.floor(i / columns.length)] * columnStep[i % columns.length]);
      place(tensors, `${base}.weight`, values, weight.rest[0]);
    } else if (!packed[name.replace(/weight$/, 'r')] || !name.endsWith('.weight')) {
      const step = 2 ** (steps[next++] / 4), values = Float32Array.from(levels, (v) => v * step);
      place(tensors, name, values, name.endsWith('.dw.weight') ? [shape[0], shape[1], 1] : layout);
    }
  }
  return tensors;
}

/** Tiles [output, input, kernel] values as mat4x4 blocks, one tensor for each upsampling phase. */
function place(tensors, name, values, layout) {
  if (!layout) { tensors[name] = toHalf(values); return; }
  const [outputs, kernel, phases] = layout, row = values.length / outputs, inputs = row / kernel, across = Math.min(inputs, 4);
  for (let phase = 0; phase < phases; phase++) {
    const tiled = new Float32Array(Math.ceil(outputs / phases / 4) * 4 * row);
    for (let o = 0; o < outputs / phases; o++) {
      const from = (o * phases + phase) * row, block = (o >> 2) * row * 4;
      for (let i = 0; i < inputs; i++) {
        for (let k = 0; k < kernel; k++) {
          tiled[block + (((i >> 2) * kernel + k) * across + (i & 3)) * 4 + (o & 3)] = values[from + i * kernel + k];
        }
      }
    }
    tensors[phases > 1 || name.includes('.up_convs.') ? `${name}.${phase}` : name] = toHalf(tiled);
  }
}

/** One buffer: the length of the JSON index, the index, then the tensors on 16-byte boundaries. */
function write(tensors) {
  const index = {};
  let size = 0;
  for (const [name, values] of Object.entries(tensors)) {
    index[name] = [size, values.length];
    size += Math.ceil(values.byteLength / 16) * 16;
  }
  const json = new TextEncoder().encode(JSON.stringify(index)), start = Math.ceil((4 + json.length) / 16) * 16;
  const bytes = new Uint8Array(start + size);
  new DataView(bytes.buffer).setUint32(0, json.length);
  bytes.set(json, 4);
  for (const [name, values] of Object.entries(tensors)) bytes.set(new Uint8Array(values.buffer), start + index[name][0]);
  return bytes.buffer;
}

function read(buffer) {
  const length = new DataView(buffer).getUint32(0), start = Math.ceil((4 + length) / 16) * 16;
  const tensors = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  for (const entry of Object.values(tensors)) entry[0] += start;
  return { weights: buffer, tensors };
}

const scratchFloat = new Float32Array(1), scratchBits = new Uint32Array(scratchFloat.buffer);

// Float16Array is not available everywhere.
export function toHalf(values) {
  const out = new Uint16Array(values.length);
  for (let i = 0; i < values.length; i++) {
    scratchFloat[0] = values[i];
    const bits = scratchBits[0], sign = (bits >>> 16) & 0x8000;
    const exponent = ((bits >>> 23) & 255) - 112, mantissa = bits & 0x7fffff;
    if (exponent >= 31) out[i] = sign | 0x7bff;
    else if (exponent <= 0) out[i] = sign | Math.round(Math.abs(values[i]) * 2 ** 24);
    else out[i] = sign + (((exponent << 10) | (mantissa >>> 13)) + ((mantissa >>> 12) & 1));
  }
  return out;
}
