// Weights packed by pack.mjs: every number is an integer level, coded with an adaptive binary arithmetic coder whose
// probabilities come from mixing several context models. Integer arithmetic only, so every browser decodes the same.

// Logistic squash and its inverse in 12-bit fixed point, by interpolation (no Math.exp, which differs between engines).
const KNOTS = [1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047, 2549, 2994, 3348, 3607, 3785, 3901,
  3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094];
const SQUASH = new Int32Array(4096), STRETCH = new Int32Array(4096);
for (let x = -2048; x < 2048; x++) {
  const w = x & 127, i = (x >> 7) + 16;
  SQUASH[x + 2048] = (KNOTS[i] * (128 - w) + KNOTS[i + 1] * w + 64) >> 7;
}
for (let x = -2048, at = 0; x < 2048; x++) for (const v = SQUASH[x + 2048]; at <= v; at++) STRETCH[at] = x;
STRETCH.fill(2047, SQUASH[4095] + 1);
const RATE = Int32Array.from({ length: 256 }, (_, n) => Math.floor(65536 / (n + 1.6)));

const INPUTS = 5, BINS = 48, CONTEXTS = 1024;

/** The shared model. `code(bit)` is the coder's step: it takes a 16-bit probability of 1 and returns the bit. */
export class Levels {
  constructor(coder) {
    this.coder = coder;
    this.p = new Uint16Array(INPUTS * CONTEXTS * BINS).fill(32768);
    this.n = new Uint8Array(INPUTS * CONTEXTS * BINS);
    this.w = new Int32Array(64 * BINS * INPUTS).fill(65536 * 0.3);
    this.at = new Int32Array(INPUTS);
    this.st = new Int32Array(INPUTS);
    this.set = 0;
  }

  bit(bin, value) {
    const { p, n, w, at, st } = this, first = (this.set * BINS + bin) * INPUTS;
    let dot = 0;
    for (let i = 0; i < INPUTS; i++) {
      st[i] = STRETCH[p[at[i] + bin] >> 4];
      dot += w[first + i] * st[i];
    }
    dot = Math.round(dot / 65536);
    const mixed = SQUASH[(dot < -2047 ? -2047 : dot > 2047 ? 2047 : dot) + 2048];
    const bit = this.coder.code(mixed << 4, value);
    const error = ((bit << 12) - mixed) * 6;
    for (let i = 0; i < INPUTS; i++) {
      w[first + i] += (st[i] * error + 512) >> 10;
      const k = at[i] + bin;
      p[k] += (((bit ? 65535 : 0) - p[k]) * RATE[n[k]]) / 65536;
      if (n[k] < 250) n[k]++;
    }
    return bit;
  }

  /** One level: zero, sign, size class, then the bits below the leading one. */
  level(value) {
    const size = Math.abs(value), length = 32 - Math.clz32(size);
    if (!this.bit(0, size ? 1 : 0)) return 0;
    const negative = this.coder.code(32768, value < 0 ? 1 : 0);
    let bits = 1;
    while (bits < 15 && this.bit(bits, length > bits ? 1 : 0)) bits++;
    let result = 1;
    for (let i = bits - 2; i >= 0; i--) {
      const known = bits - 2 - i, bit = (size >> i) & 1;
      // The top two bits after the leading one are modelled, the rest are noise.
      const got = known === 0 ? this.bit(15 + bits, bit) : known === 1 ? this.bit(30 + Math.min(bits, 8) * 2 + (result & 1), bit)
        : this.coder.code(32768, bit);
      result = result * 2 + got;
    }
    return negative ? -result : result;
  }

  /** Codes `rows` x `columns` levels in place. `kind` keeps the statistics of different sorts of tensor apart. */
  table(levels, rows, columns, kind) {
    this.set = kind;
    const { at } = this, above = new Int32Array(columns), column = new Int32Array(columns).fill(-1);
    let overall = 256, previous = -1;
    const base = (i, context) => (i * CONTEXTS + (context & (CONTEXTS - 1))) * BINS;
    for (let r = 0, k = 0; r < rows; r++) {
      let row = previous < 0 ? overall : previous, one = 0, two = 0;
      for (let c = 0; c < columns; c++, k++) {
        const col = column[c] < 0 ? overall : column[c], up = above[c];
        const expected = Math.floor((row * col) / (overall + 1));
        at[0] = base(0, bucket(expected, 3) + 128 * (kind & 7));
        at[1] = base(1, bucket(row, 1) * 32 + bucket(col, 1));
        at[2] = base(2, Math.min(one, 7) * 128 + Math.min(two, 7) * 16 + Math.min(up & 15, 15));
        at[3] = base(3, bucket(expected, 1) * 16 + Math.min(one + two + up, 15));
        at[4] = base(4, bucket(row, 3) + 128 * (kind & 7));
        const value = this.level(levels[k]);
        levels[k] = value;
        const size = Math.min(value < 0 ? -value : value, 4095), scaled = size << 8;
        two = one; one = size; above[c] = size;
        row += (scaled - row) >> 5;
        column[c] = column[c] < 0 ? (col * 3 + scaled) >> 2 : col + ((scaled - col) >> (r < 8 ? 3 : r < 32 ? 4 : 5));
        overall += (scaled - overall) >> 10;
      }
      previous = row;
    }
    return levels;
  }
}

/** Logarithm in steps of 1 / 2^fraction octaves. */
function bucket(x, fraction) {
  const v = x + 4, top = 31 - Math.clz32(v);
  return ((top - 2) << fraction) + ((top >= fraction ? v >> (top - fraction) : v << (fraction - top)) & ((1 << fraction) - 1));
}

class Decoder {
  constructor(bytes, at) {
    this.bytes = bytes; this.at = at + 4; this.low = 0; this.high = 0xffffffff;
    this.x = new DataView(bytes.buffer, bytes.byteOffset).getUint32(at);
  }

  code(p) {
    const range = this.high - this.low, middle = this.low + Math.floor(range / 65536) * p + (((range % 65536) * p) >>> 16);
    const bit = this.x <= middle ? 1 : 0;
    if (bit) this.high = middle; else this.low = middle + 1;
    while (((this.low ^ this.high) & 0xff000000) === 0) {
      this.low = (this.low << 8) >>> 0;
      this.high = ((this.high << 8) | 255) >>> 0;
      this.x = ((this.x << 8) | (this.bytes[this.at++] ?? 0)) >>> 0;
    }
    return bit;
  }
}

/**
 * Packed bytes, or a stream of them, to { name: { shape, levels, rest } }. The file is a 2-byte header length, a deflated JSON
 * list of [name, shape, kind, end, ...rest], then the coded levels. A tensor needs the first `end` coded bytes, so decoding
 * keeps up with a download.
 */
export async function unpackLevels(source) {
  const reader = (source instanceof Uint8Array ? new Blob([source]).stream() : source).getReader();
  let bytes = new Uint8Array(65536), have = 0;
  const need = async (count) => {
    while (have < count) {
      const { done, value } = await reader.read();
      if (done) throw new Error('The packed file ends early');
      if (have + value.length > bytes.length) {
        const larger = new Uint8Array(Math.max(have + value.length, bytes.length * 2));
        larger.set(bytes.subarray(0, have));
        bytes = larger;
      }
      bytes.set(value, have);
      have += value.length;
    }
  };
  await need(2);
  const start = 2 + bytes[0] * 256 + bytes[1];
  await need(start);
  const header = new Blob([bytes.slice(2, start)]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
  const list = await new Response(header).json(), result = {};
  await need(start + 4);
  const decoder = new Decoder(bytes, start), model = new Levels(decoder);
  for (const [name, shape, kind, end, ...rest] of list) {
    await need(start + end);
    decoder.bytes = bytes;
    const count = shape.reduce((a, b) => a * b, 1);
    result[name] = { shape, rest, levels: model.table(new Int16Array(count), shape[0], count / shape[0], kind) };
  }
  return result;
}
