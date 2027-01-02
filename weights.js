// The networks' weights: downloaded packed, unpacked while they arrive, and kept unpacked for later visits.
import { unpackLevels } from './unpack.js';

const CACHE = 'stemsplit-weights';
// The hash changes with the file, so a saved copy is never used with a different one.
export const VOCALSPLIT = './models/vocalsplit.weightpack?v=f535ca74c759e088';
export const WORDSYNC = './models/wordsync.weightpack?v=6d57d3dc9c014ecd';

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
        // Older versions of this file, and the files before these names and formats.
        if (pathname === key.pathname || /\/(weights|separator|wordsync)\.bin$/.test(pathname)) await cache.delete(old);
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
      const rows = levels.length, cols = columns.length;
      const rowStep = new Float64Array(rows), columnStep = new Float64Array(cols);
      const rShift = steps[next], cShift = steps[next + 1];
      for (let r = 0; r < rows; r++) rowStep[r] = 2 ** ((levels[r] + rShift) / 32);
      for (let c = 0; c < cols; c++) columnStep[c] = 2 ** ((columns[c] + cShift) / 4);
      next += 2;
      const src = weight.levels, values = new Float32Array(src.length);
      for (let r = 0, idx = 0; r < rows; r++) {
        const rs = rowStep[r];
        for (let c = 0; c < cols; c++, idx++) {
          const v = src[idx];
          if (v) values[idx] = v * rs * columnStep[c];
        }
      }
      // `.flat` is a convolution over 5 frames, packed as [output, input x kernel].
      place(tensors, `${base}.weight`, values, base.endsWith('.flat') ? [rows, 5, 1] : weight.rest[0]);
    } else if (!packed[name.replace(/weight$/, 'r')] || !name.endsWith('.weight')) {
      const step = 2 ** (steps[next++] / 4), values = new Float32Array(levels.length);
      for (let i = 0; i < levels.length; i++) values[i] = levels[i] * step;
      place(tensors, name, values, name.endsWith('.dw.weight') ? [shape[0], shape[1], 1] : layout);
    }
  }
  return tensors;
}

/** Tiles [output, input, kernel] values as mat4x4 blocks, one tensor for each upsampling phase. */
function place(tensors, name, values, layout) {
  const half = toHalf(values);
  if (!layout) { tensors[name] = half; return; }
  const [outputs, kernel, phases] = layout, row = half.length / outputs, inputs = row / kernel, across = Math.min(inputs, 4);
  const outCount = outputs / phases, kStride = across * 4;
  for (let phase = 0; phase < phases; phase++) {
    const tiled = new Uint16Array(Math.ceil(outCount / 4) * 4 * row);
    for (let o = 0; o < outCount; o++) {
      const from = (o * phases + phase) * row, block = (o >> 2) * row * 4 + (o & 3);
      if (kernel === 1) {
        for (let i = 0; i < inputs; i++) {
          const v = half[from + i];
          if (v) tiled[block + ((i >> 2) * across + (i & 3)) * 4] = v;
        }
      } else {
        for (let i = 0; i < inputs; i++) {
          const src = from + i * kernel;
          let dst = block + ((i >> 2) * kernel * across + (i & 3)) * 4;
          for (let k = 0; k < kernel; k++, dst += kStride) {
            const v = half[src + k];
            if (v) tiled[dst] = v;
          }
        }
      }
    }
    tensors[phases > 1 || name.includes('.up_convs.') ? `${name}.${phase}` : name] = tiled;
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

// Float16Array is not available everywhere.
export function toHalf(values) {
  const f32 = values instanceof Float32Array ? values : Float32Array.from(values);
  const u32 = new Uint32Array(f32.buffer, f32.byteOffset, f32.length);
  const out = new Uint16Array(f32.length);
  for (let i = 0; i < f32.length; i++) {
    const bits = u32[i];
    if (bits === 0) continue;
    const sign = (bits >>> 16) & 0x8000;
    const exponent = ((bits >>> 23) & 255) - 112, mantissa = bits & 0x7fffff;
    if (exponent >= 31) out[i] = sign | 0x7bff;
    else if (exponent <= 0) out[i] = sign | Math.round(Math.abs(f32[i]) * 16777216);
    else out[i] = sign + (((exponent << 10) | (mantissa >>> 13)) + ((mantissa >>> 12) & 1));
  }
  return out;
}
