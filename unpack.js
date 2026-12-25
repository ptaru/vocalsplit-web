// Weights packed by pack.mjs: every number is an integer level, coded with an adaptive binary arithmetic coder whose
// probabilities come from mixing several context models. Integer arithmetic only, so every browser decodes the same.

// Logistic squash and its inverse in 12-bit fixed point, by interpolation (no Math.exp, which differs between engines).
const KNOTS = [1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047, 2549, 2994, 3348, 3607, 3785, 3901,
  3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094];
const SQUASH = new Uint16Array(4096), STRETCH = new Int16Array(4096);
for (let x = -2048; x < 2048; x++) {
  const w = x & 127, i = (x >> 7) + 16;
  SQUASH[x + 2048] = (KNOTS[i] * (128 - w) + KNOTS[i + 1] * w + 64) >> 7;
}
for (let x = -2048, at = 0; x < 2048; x++) for (const v = SQUASH[x + 2048]; at <= v; at++) STRETCH[at] = x;
STRETCH.fill(2047, SQUASH[4095] + 1);
const RATE = Uint16Array.from({ length: 256 }, (_, n) => Math.floor(65536 / (n + 1.6)));

const INPUTS = 5, BINS = 48, CONTEXTS = 1024;
const W_INIT = Math.trunc(65536 / INPUTS);

/** Deterministic stable row order sorted by per-row step size, so adjacent rows share similar scale. */
function orderBySteps(rSteps, rows) {
  const order = Int32Array.from({ length: rows }, (_, i) => i);
  order.sort((a, b) => rSteps[a] - rSteps[b] || a - b);
  return order;
}

/** The shared model. `code(bit)` is the coder's step: it takes a 16-bit probability of 1 and returns the bit. */
export class Levels {
  constructor(coder) {
    this.coder = coder;
    // Transposed by bin so the hot bins stay in L1 cache, with (p << 16) | n packed into one 32-bit word.
    this.pn = new Int32Array(BINS * INPUTS * CONTEXTS).fill(32768 << 16);
    this.w = new Int32Array(64 * BINS * INPUTS).fill(W_INIT);
    this.at = new Int32Array(INPUTS);
    this.set = 0;
  }

  bit(bin, value) {
    const { pn, w, at } = this, first = (this.set * BINS + bin) * INPUTS, bOff = bin * 5120;
    const k0 = bOff + at[0], k1 = bOff + 1024 + at[1], k2 = bOff + 2048 + at[2], k3 = bOff + 3072 + at[3], k4 = bOff + 4096 + at[4];
    const v0 = pn[k0], v1 = pn[k1], v2 = pn[k2], v3 = pn[k3], v4 = pn[k4];
    const s0 = STRETCH[v0 >>> 20], s1 = STRETCH[v1 >>> 20], s2 = STRETCH[v2 >>> 20], s3 = STRETCH[v3 >>> 20], s4 = STRETCH[v4 >>> 20];
    const dot = w[first] * s0 + w[first + 1] * s1 + w[first + 2] * s2 + w[first + 3] * s3 + w[first + 4] * s4;
    const mixed = SQUASH[dot < -134119424 ? 1 : dot >= 134119424 ? 4095 : (dot + 134250496) >> 16];
    const bit = this.coder.code(mixed << 4, value);
    const error = (bit << 12) - mixed;
    w[first]     += (s0 * error + 4096) >> 13;
    w[first + 1] += (s1 * error + 4096) >> 13;
    w[first + 2] += (s2 * error + 4096) >> 13;
    w[first + 3] += (s3 * error + 4096) >> 13;
    w[first + 4] += (s4 * error + 4096) >> 13;
    const tgt = bit ? 65535 : 0;
    let n = v0 & 255; pn[k0] = (((v0 & -65536) + Math.imul(tgt - (v0 >>> 16), RATE[n])) & -65536) | (n < 250 ? n + 1 : 250);
    n = v1 & 255;     pn[k1] = (((v1 & -65536) + Math.imul(tgt - (v1 >>> 16), RATE[n])) & -65536) | (n < 250 ? n + 1 : 250);
    n = v2 & 255;     pn[k2] = (((v2 & -65536) + Math.imul(tgt - (v2 >>> 16), RATE[n])) & -65536) | (n < 250 ? n + 1 : 250);
    n = v3 & 255;     pn[k3] = (((v3 & -65536) + Math.imul(tgt - (v3 >>> 16), RATE[n])) & -65536) | (n < 250 ? n + 1 : 250);
    n = v4 & 255;     pn[k4] = (((v4 & -65536) + Math.imul(tgt - (v4 >>> 16), RATE[n])) & -65536) | (n < 250 ? n + 1 : 250);
    return bit;
  }

  /** One level: zero, sign, size class, then the bits below the leading one. */
  level(value) {
    const size = value < 0 ? -value : value, length = 32 - Math.clz32(size);
    if (!this.bit(0, size ? 1 : 0)) return 0;
    const negative = this.coder.code(32768, value < 0 ? 1 : 0);
    let bits = 1;
    while (bits < 15 && this.bit(bits, length > bits ? 1 : 0)) bits++;
    let result = 1;
    if (bits >= 2) {
      result = 2 | this.bit(15 + bits, (size >> (bits - 2)) & 1);
      if (bits >= 3) {
        result = (result << 1) | this.bit(30 + (bits < 8 ? bits : 8) * 2 + (result & 1), (size >> (bits - 3)) & 1);
        for (let i = bits - 4; i >= 0; i--) {
          result = (result << 1) | this.coder.code(32768, (size >> i) & 1);
        }
      }
    }
    return negative ? -result : result;
  }

  /**
   * Codes `rows` x `columns` levels in place. `kind` keeps the statistics of different sorts of tensor apart.
   * When per-row/column step levels (`rSteps`, `cSteps`) are supplied, rows are coded in sorted step order and the
   * known step pair feeds context 4.
   */
  table(levels, rows, columns, kind, rSteps = null, cSteps = null) {
    this.set = kind;
    const { at } = this, above = new Int32Array(columns), column = new Int32Array(columns);
    const useRC = Boolean(rSteps && cSteps && rSteps.length === rows && cSteps.length === columns);
    const rowOrder = useRC ? orderBySteps(rSteps, rows) : null;
    const cQ = useRC ? Uint8Array.from(cSteps, (v) => Math.max(0, Math.min(15, (v + 16) >> 1))) : null;
    const kindOff = (kind & 7) << 7;
    let overall = 256, previous = -1;
    for (let ri = 0; ri < rows; ri++) {
      const r = rowOrder ? rowOrder[ri] : ri, rowBase = r * columns;
      const rBase = useRC ? 512 + (Math.max(0, Math.min(31, (rSteps[r] + 64) >> 2)) << 4) : 0;
      let row = previous < 0 ? overall : previous, one = 0, two = 0, prev2 = 0;
      const firstRow = ri === 0, colShift = ri < 8 ? 3 : ri < 32 ? 4 : 5;
      for (let c = 0; c < columns; c++) {
        const k = rowBase + c;
        const col = firstRow ? overall : column[c], up = above[c];
        const expected = ((row * col) / (overall + 1)) >>> 0;
        const ev = (expected + 4) << 1, et = 31 - Math.clz32(ev), bExp3 = ((et - 3) << 3) | ((ev >> (et - 3)) & 7);
        const rv = (row + 4) << 1, rt = 31 - Math.clz32(rv), bRow3 = ((rt - 3) << 3) | ((rv >> (rt - 3)) & 7);
        const cv = col + 4, ct = 31 - Math.clz32(cv), bCol1 = ((ct - 2) << 1) | ((cv >> (ct - 1)) & 1);
        at[0] = (bExp3 + kindOff) & 1023;
        at[1] = (((bRow3 >> 2) << 5) + bCol1) & 1023;
        at[2] = prev2 | (up & 15);
        const s3 = one + two + up;
        at[3] = (((bExp3 >> 2) << 4) + (s3 < 15 ? s3 : 15)) & 1023;
        at[4] = useRC ? rBase + cQ[c] : (bRow3 + kindOff) & 1023;
        const value = this.level(levels[k]);
        levels[k] = value;
        const mag = value < 0 ? -value : value, size = mag < 4095 ? mag : 4095, scaled = size << 8;
        two = one; one = size; above[c] = size;
        prev2 = ((size < 7 ? size : 7) << 7) | ((prev2 >> 3) & 112);
        row += (scaled - row) >> (c < 8 ? 3 : c < 32 ? 4 : 5);
        column[c] = firstRow ? (col * 3 + scaled) >> 2 : col + ((scaled - col) >> colShift);
        overall += (scaled - overall) >> 10;
      }
      previous = row;
    }
    return levels;
  }
}

class Decoder {
  constructor(bytes, at) {
    this.bytes = bytes; this.at = at + 4; this.low = 0; this.high = 0xffffffff;
    this.x = new DataView(bytes.buffer, bytes.byteOffset).getUint32(at);
  }

  code(p) {
    const range = this.high - this.low;
    const middle = (this.low + Math.imul(range >>> 16, p) + (Math.imul(range & 0xffff, p) >>> 16)) >>> 0;
    const bit = this.x <= middle ? 1 : 0;
    if (bit) this.high = middle; else this.low = (middle + 1) >>> 0;
    while (((this.low ^ this.high) & 0xff000000) === 0) {
      this.low = (this.low << 8) >>> 0;
      this.high = ((this.high << 8) | 255) >>> 0;
      this.x = ((this.x << 8) | (this.bytes[this.at++] ?? 0)) >>> 0;
    }
    return bit;
  }
}

// Inline WebAssembly MVP decoder for `unpackLevels`: exact same integer algorithm as `Levels` + `Decoder`,
// with paired [bin0, bin1] cache layout, native 64-bit dot/range math, and branchless 1-byte renormalization.
const OFF_SQUASH = 0x00000;  // 4096 * u16 (8 KB)
const OFF_STRETCH = 0x02000; // 4096 * i16 (8 KB)
const OFF_RATE = 0x04000;    // 256 * u16  (512 B)
const OFF_STATE = 0x04200;   // [low, high, x, pos] * u32
const OFF_W = 0x04210;       // 64 * 48 * 5 * i32 (60 KB)
const OFF_PN = 0x14000;      // [bin0, bin1] paired (40 KB), then bins 2..47 (920 KB)
const OFF_HEAP = OFF_PN + BINS * INPUTS * CONTEXTS * 4;

let wasmModule = null;

function getWasmModule() {
  if (wasmModule !== null) return wasmModule;
  if (typeof WebAssembly !== 'object') return (wasmModule = false);

  const uleb = (n) => { const o = []; do { let b = n & 127; n >>>= 7; if (n) b |= 128; o.push(b); } while (n); return o; };
  const sleb = (n) => {
    const o = [];
    for (;;) {
      let b = n & 127; n >>= 7;
      if ((n === 0 && !(b & 64)) || (n === -1 && (b & 64))) { o.push(b); return o; }
      o.push(b | 128);
    }
  };
  const sleb64 = (n) => {
    let v = BigInt(n); const o = [];
    for (;;) {
      let b = Number(v & 127n); v >>= 7n;
      if ((v === 0n && !(b & 64)) || (v === -1n && (b & 64))) { o.push(b); return o; }
      o.push(b | 128);
    }
  };
  const sec = (id, body) => [id, ...uleb(body.length), ...body];
  const str = (s) => [s.length, ...[...s].map((ch) => ch.charCodeAt(0))];

  const I32 = 0x7f, I64 = 0x7e;
  const OP = {
    block: 0x02, loop: 0x03, if_: 0x04, else_: 0x05, end: 0x0b, br: 0x0c, br_if: 0x0d, call: 0x10,
    select: 0x1b, local_get: 0x20, local_set: 0x21, local_tee: 0x22,
    i32_load: 0x28, i32_load8_u: 0x2d, i32_load16_s: 0x2e, i32_load16_u: 0x2f,
    i32_store: 0x36, i64_store: 0x37, i32_store16: 0x3b,
    i32_const: 0x41, i64_const: 0x42,
    i32_eqz: 0x45, i32_eq: 0x46, i32_lt_s: 0x48, i32_lt_u: 0x49, i32_le_u: 0x4d, i32_ge_s: 0x4e,
    i64_lt_s: 0x53, i64_ge_s: 0x59,
    i32_clz: 0x67, i32_add: 0x6a, i32_sub: 0x6b, i32_mul: 0x6c,
    i32_and: 0x71, i32_or: 0x72, i32_xor: 0x73, i32_shl: 0x74, i32_shr_s: 0x75, i32_shr_u: 0x76,
    i64_add: 0x7c, i64_mul: 0x7e, i64_div_u: 0x80, i64_shr_s: 0x87, i64_shr_u: 0x88,
    i32_wrap_i64: 0xa7, i64_extend_i32_s: 0xac, i64_extend_i32_u: 0xad,
  };

  const hotStride = CONTEXTS * 8; // 8 bytes per (i, ctx) for paired [bin0, bin1]
  const offBin1 = OFF_PN + 4;
  const restBias = OFF_PN + INPUTS * hotStride - 2 * INPUTS * CONTEXTS * 4;

  const emitter = () => {
    const c = [];
    const emit = (...xs) => { for (const x of xs) c.push(x); };
    const i32c = (v) => emit(OP.i32_const, ...sleb(v));
    const i64c = (v) => emit(OP.i64_const, ...sleb64(v));
    const get = (i) => emit(OP.local_get, ...uleb(i));
    const set = (i) => emit(OP.local_set, ...uleb(i));
    const tee = (i) => emit(OP.local_tee, ...uleb(i));
    const ld32 = (off = 0) => emit(OP.i32_load, 2, ...uleb(off));
    const ld16s = (off = 0) => emit(OP.i32_load16_s, 1, ...uleb(off));
    const ld16u = (off = 0) => emit(OP.i32_load16_u, 1, ...uleb(off));
    const ld8u = (off = 0) => emit(OP.i32_load8_u, 0, ...uleb(off));
    const st32 = (off = 0) => emit(OP.i32_store, 2, ...uleb(off));
    const st64 = (off = 0) => emit(OP.i64_store, 3, ...uleb(off));
    const st16 = (off = 0) => emit(OP.i32_store16, 1, ...uleb(off));
    const renorm = (low, high, x, pos, pBytes, cond) => {
      // Branchless 1-byte shift covers 99.8% of bits; rare loop handles multi-byte shifts.
      get(low); get(high); emit(OP.i32_xor); i32c(0x01000000); emit(OP.i32_lt_u); set(cond);
      get(low); i32c(8); emit(OP.i32_shl); get(low); get(cond); emit(OP.select); set(low);
      get(high); i32c(8); emit(OP.i32_shl); i32c(255); emit(OP.i32_or); get(high); get(cond); emit(OP.select); set(high);
      get(x); i32c(8); emit(OP.i32_shl); get(pBytes); get(pos); emit(OP.i32_add); ld8u(0); emit(OP.i32_or);
      get(x); get(cond); emit(OP.select); set(x);
      get(pos); get(cond); emit(OP.i32_add); set(pos);
      get(low); get(high); emit(OP.i32_xor); i32c(0x01000000); emit(OP.i32_lt_u);
      emit(OP.if_, 0x40, OP.loop, 0x40);
        get(low); i32c(8); emit(OP.i32_shl); set(low);
        get(high); i32c(8); emit(OP.i32_shl); i32c(255); emit(OP.i32_or); set(high);
        get(x); i32c(8); emit(OP.i32_shl); get(pBytes); get(pos); emit(OP.i32_add); ld8u(0); emit(OP.i32_or); set(x);
        get(pos); i32c(1); emit(OP.i32_add); set(pos);
        get(low); get(high); emit(OP.i32_xor); i32c(0x01000000); emit(OP.i32_lt_u, OP.br_if, 0);
      emit(OP.end, OP.end);
    };
    const pnStore = (addrLoc, baseOff, vLoc, tgt, n) => {
      get(vLoc); i32c(255); emit(OP.i32_and); set(n);
      get(addrLoc);
      get(vLoc); i32c(-65536); emit(OP.i32_and);
      get(tgt); get(vLoc); i32c(16); emit(OP.i32_shr_u, OP.i32_sub);
      get(n); i32c(1); emit(OP.i32_shl); ld16u(OFF_RATE);
      emit(OP.i32_mul, OP.i32_add);
      i32c(-65536); emit(OP.i32_and);
      get(n); i32c(1); emit(OP.i32_add); i32c(250); get(n); i32c(250); emit(OP.i32_lt_s, OP.select);
      emit(OP.i32_or);
      st32(baseOff);
    };
    const squashAndCode = (dot, mixed, low, high, x, pos, pBytes, mid, bit, cond) => {
      i32c(1); i32c(4095); get(dot); i64c(134250496); emit(OP.i64_add); i64c(16); emit(OP.i64_shr_s, OP.i32_wrap_i64);
      get(dot); i64c(134119424); emit(OP.i64_ge_s, OP.select);
      get(dot); i64c(-134119424); emit(OP.i64_lt_s, OP.select);
      i32c(1); emit(OP.i32_shl); ld16u(OFF_SQUASH); set(mixed);
      get(low); get(high); get(low); emit(OP.i32_sub, OP.i64_extend_i32_u);
      get(mixed); emit(OP.i64_extend_i32_u, OP.i64_mul); i64c(12); emit(OP.i64_shr_u, OP.i32_wrap_i64, OP.i32_add); set(mid);
      get(x); get(mid); emit(OP.i32_le_u); set(bit);
      get(mid); get(high); get(bit); emit(OP.select); set(high);
      get(low); get(mid); i32c(1); emit(OP.i32_add); get(bit); emit(OP.select); set(low);
      renorm(low, high, x, pos, pBytes, cond);
    };
    return { c, emit, i32c, i64c, get, set, tee, ld32, ld16s, ld16u, ld8u, st32, st64, st16, renorm, pnStore, squashAndCode };
  };

  // Function 1: cold helper for bins >= 2 (called only when |level| >= 2, keeping the hot loop compact).
  let coldBody;
  {
    const e = emitter();
    const { emit, i32c, get, set, tee, ld32, ld16s, st32, renorm, pnStore, squashAndCode } = e;
    const c0 = 0, c1 = 1, c2 = 2, c3 = 3, c4 = 4, wBase = 5, pBytes = 6;
    let nl = 7; const L = () => nl++;
    const low = L(), high = L(), x = L(), pos = L();
    const bits = L(), result = L(), stage = L(), bin = L(), tmp = L(), wPtr = L();
    const k0 = L(), k1 = L(), k2 = L(), k3 = L(), k4 = L();
    const v0 = L(), v1 = L(), v2 = L(), v3 = L(), v4 = L();
    const s0 = L(), s1 = L(), s2 = L(), s3 = L(), s4 = L();
    const mixed = L(), mid = L(), bit = L(), err = L(), tgt = L(), n = L(), cond = L(), iLoop = L();
    const numI32 = nl - 7, dot = nl++;

    i32c(OFF_STATE); ld32(0); set(low); i32c(OFF_STATE); ld32(4); set(high);
    i32c(OFF_STATE); ld32(8); set(x); i32c(OFF_STATE); ld32(12); set(pos);
    i32c(2); set(bits); i32c(1); set(result); i32c(0); set(stage);

    emit(OP.block, 0x40, OP.loop, 0x40);
      get(stage); emit(OP.i32_eqz);
      emit(OP.if_, 0x40); get(bits); set(bin);
      emit(OP.else_);
        get(stage); i32c(1); emit(OP.i32_eq);
        emit(OP.if_, 0x40); get(bits); i32c(15); emit(OP.i32_add); set(bin);
        emit(OP.else_);
          get(bits); i32c(8); get(bits); i32c(8); emit(OP.i32_lt_s, OP.select);
          i32c(1); emit(OP.i32_shl); i32c(30); emit(OP.i32_add);
          get(result); i32c(1); emit(OP.i32_and, OP.i32_add); set(bin);
        emit(OP.end);
      emit(OP.end);

      get(bin); i32c(20480); emit(OP.i32_mul); i32c(restBias); emit(OP.i32_add); set(tmp);
      get(tmp); get(c0); emit(OP.i32_add); tee(k0); ld32(0); tee(v0); i32c(20); emit(OP.i32_shr_u); i32c(1); emit(OP.i32_shl); ld16s(OFF_STRETCH); set(s0);
      get(tmp); get(c1); emit(OP.i32_add); i32c(4096); emit(OP.i32_add); tee(k1); ld32(0); tee(v1); i32c(20); emit(OP.i32_shr_u); i32c(1); emit(OP.i32_shl); ld16s(OFF_STRETCH); set(s1);
      get(tmp); get(c2); emit(OP.i32_add); i32c(8192); emit(OP.i32_add); tee(k2); ld32(0); tee(v2); i32c(20); emit(OP.i32_shr_u); i32c(1); emit(OP.i32_shl); ld16s(OFF_STRETCH); set(s2);
      get(tmp); get(c3); emit(OP.i32_add); i32c(12288); emit(OP.i32_add); tee(k3); ld32(0); tee(v3); i32c(20); emit(OP.i32_shr_u); i32c(1); emit(OP.i32_shl); ld16s(OFF_STRETCH); set(s3);
      get(tmp); get(c4); emit(OP.i32_add); i32c(16384); emit(OP.i32_add); tee(k4); ld32(0); tee(v4); i32c(20); emit(OP.i32_shr_u); i32c(1); emit(OP.i32_shl); ld16s(OFF_STRETCH); set(s4);

      get(wBase); get(bin); i32c(20); emit(OP.i32_mul, OP.i32_add); set(wPtr);
      get(wPtr); ld32(0); emit(OP.i64_extend_i32_s); get(s0); emit(OP.i64_extend_i32_s, OP.i64_mul);
      get(wPtr); ld32(4); emit(OP.i64_extend_i32_s); get(s1); emit(OP.i64_extend_i32_s, OP.i64_mul, OP.i64_add);
      get(wPtr); ld32(8); emit(OP.i64_extend_i32_s); get(s2); emit(OP.i64_extend_i32_s, OP.i64_mul, OP.i64_add);
      get(wPtr); ld32(12); emit(OP.i64_extend_i32_s); get(s3); emit(OP.i64_extend_i32_s, OP.i64_mul);
      get(wPtr); ld32(16); emit(OP.i64_extend_i32_s); get(s4); emit(OP.i64_extend_i32_s, OP.i64_mul, OP.i64_add);
      emit(OP.i64_add); set(dot);

      squashAndCode(dot, mixed, low, high, x, pos, pBytes, mid, bit, cond);

      get(bit); i32c(12); emit(OP.i32_shl); get(mixed); emit(OP.i32_sub); set(err);
      for (const [off, s] of [[0, s0], [4, s1], [8, s2], [12, s3], [16, s4]]) {
        get(wPtr); get(wPtr); ld32(off); get(s); get(err); emit(OP.i32_mul); i32c(4096); emit(OP.i32_add); i32c(13); emit(OP.i32_shr_s, OP.i32_add); st32(off);
      }
      i32c(65535); i32c(0); get(bit); emit(OP.select); set(tgt);
      pnStore(k0, 0, v0, tgt, n); pnStore(k1, 0, v1, tgt, n); pnStore(k2, 0, v2, tgt, n); pnStore(k3, 0, v3, tgt, n); pnStore(k4, 0, v4, tgt, n);

      get(stage); emit(OP.i32_eqz);
      emit(OP.if_, 0x40);
        get(bit); emit(OP.if_, 0x40); get(bits); i32c(1); emit(OP.i32_add); tee(bits); i32c(15); emit(OP.i32_lt_s, OP.br_if, 2); emit(OP.end);
        i32c(1); set(stage); emit(OP.br, 1);
      emit(OP.else_);
        get(stage); i32c(1); emit(OP.i32_eq);
        emit(OP.if_, 0x40);
          i32c(2); get(bit); emit(OP.i32_or); set(result);
          get(bits); i32c(3); emit(OP.i32_lt_s, OP.br_if, 3);
          i32c(2); set(stage); emit(OP.br, 2);
        emit(OP.else_);
          get(result); i32c(1); emit(OP.i32_shl); get(bit); emit(OP.i32_or); set(result);
          get(bits); i32c(4); emit(OP.i32_sub); set(iLoop);
          emit(OP.block, 0x40, OP.loop, 0x40);
            get(iLoop); i32c(0); emit(OP.i32_lt_s, OP.br_if, 1);
            get(low); get(high); get(low); emit(OP.i32_sub); i32c(1); emit(OP.i32_shr_u, OP.i32_add); set(mid);
            get(x); get(mid); emit(OP.i32_le_u); set(tmp);
            get(mid); get(high); get(tmp); emit(OP.select); set(high);
            get(low); get(mid); i32c(1); emit(OP.i32_add); get(tmp); emit(OP.select); set(low);
            renorm(low, high, x, pos, pBytes, cond);
            get(result); i32c(1); emit(OP.i32_shl); get(tmp); emit(OP.i32_or); set(result);
            get(iLoop); i32c(1); emit(OP.i32_sub); set(iLoop);
            emit(OP.br, 0);
          emit(OP.end, OP.end);
          emit(OP.br, 3);
        emit(OP.end);
      emit(OP.end);
    emit(OP.end, OP.end);

    i32c(OFF_STATE); get(low); st32(0); i32c(OFF_STATE); get(high); st32(4);
    i32c(OFF_STATE); get(x); st32(8); i32c(OFF_STATE); get(pos); st32(12);
    get(result); emit(OP.end);
    const ld = [2, ...uleb(numI32), I32, 1, I64];
    coldBody = [...uleb(ld.length + e.c.length), ...ld, ...e.c];
  }

  // Function 0: table(levelsPtr, rows, columns, kind, bytesPtr, colAbovePtr, rowOrderPtr, rBasePtr, cQPtr)
  let mainBody;
  {
    const e = emitter();
    const { emit, i32c, i64c, get, set, tee, ld32, ld16s, ld8u, st32, st64, st16, renorm, pnStore, squashAndCode } = e;
    const pLevels = 0, pRows = 1, pCols = 2, pKind = 3, pBytes = 4, pCa = 5, pRowOrder = 6, pRBase = 7, pCQ = 8;
    let nl = 9; const L = () => nl++;
    const low = L(), high = L(), x = L(), pos = L();
    const overall = L(), prev = L(), kindOff = L(), wBase = L(), rowStride = L();
    const r = L(), colIdx = L(), kPtr = L(), row = L(), one = L(), two = L(), prev2 = L(), colShift = L(), firstRow = L(), rBase = L();
    const col = L(), up = L(), expected = L(), bExp3 = L(), bRow3 = L(), bCol1 = L(), tmp = L(), tmp2 = L(), caPtr = L();
    const c0 = L(), c1 = L(), c2 = L(), c3 = L(), c4 = L();
    const v0 = L(), v1 = L(), v2 = L(), v3 = L(), v4 = L();
    const s0 = L(), s1 = L(), s2 = L(), s3 = L(), s4 = L();
    const w00 = L(), w01 = L(), w02 = L(), w03 = L(), w04 = L();
    const mixed = L(), mid = L(), bit = L(), err = L(), tgt = L(), n = L(), cond = L();
    const size = L(), neg = L(), result = L(), scaled = L();
    const numI32 = nl - 9, dot = nl++;

    const hotBit = (baseOff, useRegW) => {
      if (useRegW) {
        get(w01); emit(OP.i64_extend_i32_s); get(s1); emit(OP.i64_extend_i32_s, OP.i64_mul);
        get(w02); emit(OP.i64_extend_i32_s); get(s2); emit(OP.i64_extend_i32_s, OP.i64_mul, OP.i64_add);
        get(w04); emit(OP.i64_extend_i32_s); get(s4); emit(OP.i64_extend_i32_s, OP.i64_mul, OP.i64_add);
        get(w00); emit(OP.i64_extend_i32_s); get(s0); emit(OP.i64_extend_i32_s, OP.i64_mul);
        get(w03); emit(OP.i64_extend_i32_s); get(s3); emit(OP.i64_extend_i32_s, OP.i64_mul, OP.i64_add);
      } else {
        get(wBase); ld32(24); emit(OP.i64_extend_i32_s); get(s1); emit(OP.i64_extend_i32_s, OP.i64_mul);
        get(wBase); ld32(28); emit(OP.i64_extend_i32_s); get(s2); emit(OP.i64_extend_i32_s, OP.i64_mul, OP.i64_add);
        get(wBase); ld32(36); emit(OP.i64_extend_i32_s); get(s4); emit(OP.i64_extend_i32_s, OP.i64_mul, OP.i64_add);
        get(wBase); ld32(20); emit(OP.i64_extend_i32_s); get(s0); emit(OP.i64_extend_i32_s, OP.i64_mul);
        get(wBase); ld32(32); emit(OP.i64_extend_i32_s); get(s3); emit(OP.i64_extend_i32_s, OP.i64_mul, OP.i64_add);
      }
      emit(OP.i64_add); set(dot);
      squashAndCode(dot, mixed, low, high, x, pos, pBytes, mid, bit, cond);
      get(bit); i32c(12); emit(OP.i32_shl); get(mixed); emit(OP.i32_sub); set(err);
      if (useRegW) {
        for (const [w, s] of [[w00, s0], [w01, s1], [w02, s2], [w03, s3], [w04, s4]]) {
          get(w); get(s); get(err); emit(OP.i32_mul); i32c(4096); emit(OP.i32_add); i32c(13); emit(OP.i32_shr_s, OP.i32_add); set(w);
        }
      } else {
        for (const [off, s] of [[20, s0], [24, s1], [28, s2], [32, s3], [36, s4]]) {
          get(wBase); get(wBase); ld32(off); get(s); get(err); emit(OP.i32_mul); i32c(4096); emit(OP.i32_add); i32c(13); emit(OP.i32_shr_s, OP.i32_add); st32(off);
        }
      }
      i32c(65535); i32c(0); get(bit); emit(OP.select); set(tgt);
      pnStore(c0, baseOff, v0, tgt, n);
      pnStore(c1, baseOff + hotStride, v1, tgt, n);
      pnStore(c2, baseOff + 2 * hotStride, v2, tgt, n);
      pnStore(c3, baseOff + 3 * hotStride, v3, tgt, n);
      pnStore(c4, baseOff + 4 * hotStride, v4, tgt, n);
    };

    i32c(OFF_STATE); ld32(0); set(low); i32c(OFF_STATE); ld32(4); set(high);
    i32c(OFF_STATE); ld32(8); set(x); i32c(OFF_STATE); ld32(12); set(pos);
    get(pKind); i32c(7); emit(OP.i32_and); i32c(7); emit(OP.i32_shl); set(kindOff);
    get(pKind); i32c(960); emit(OP.i32_mul); i32c(OFF_W); emit(OP.i32_add); set(wBase);
    get(pCols); i32c(1); emit(OP.i32_shl); set(rowStride);
    get(wBase); ld32(0); set(w00); get(wBase); ld32(4); set(w01); get(wBase); ld32(8); set(w02); get(wBase); ld32(12); set(w03); get(wBase); ld32(16); set(w04);

    // Zero interleaved [above, column] buffer.
    i32c(0); set(colIdx);
    emit(OP.block, 0x40, OP.loop, 0x40);
      get(colIdx); get(pCols); emit(OP.i32_ge_s, OP.br_if, 1);
      get(pCa); get(colIdx); i32c(3); emit(OP.i32_shl, OP.i32_add); i64c(0); st64(0);
      get(colIdx); i32c(1); emit(OP.i32_add); set(colIdx);
      emit(OP.br, 0);
    emit(OP.end, OP.end);

    i32c(256); set(overall); i32c(-1); set(prev); get(pLevels); set(kPtr); i32c(0); set(r);
    emit(OP.block, 0x40, OP.loop, 0x40);
      get(r); get(pRows); emit(OP.i32_ge_s, OP.br_if, 1);
      get(pRowOrder);
      emit(OP.if_, 0x40);
        // Write this sorted row directly into its original row slot, and load its precomputed step base.
        get(pLevels); get(pRowOrder); get(r); i32c(2); emit(OP.i32_shl, OP.i32_add); ld32(0); get(rowStride); emit(OP.i32_mul, OP.i32_add); set(kPtr);
        get(pRBase); get(r); i32c(2); emit(OP.i32_shl, OP.i32_add); ld32(0); set(rBase);
      emit(OP.end);
      get(overall); get(prev); get(prev); i32c(0); emit(OP.i32_lt_s, OP.select); set(row);
      i32c(0); set(one); i32c(0); set(two); i32c(0); set(prev2);
      i32c(3); i32c(4); i32c(5); get(r); i32c(32); emit(OP.i32_lt_s, OP.select); get(r); i32c(8); emit(OP.i32_lt_s, OP.select); set(colShift);
      get(r); emit(OP.i32_eqz); set(firstRow);

      get(pCa); set(caPtr); i32c(0); set(colIdx);
      emit(OP.block, 0x40, OP.loop, 0x40);
        get(colIdx); get(pCols); emit(OP.i32_ge_s, OP.br_if, 1);

        get(caPtr); ld32(0); set(up);
        get(overall); get(caPtr); ld32(4); get(firstRow); emit(OP.select); set(col);

        // Start 64-bit divide early; compute independent contexts (c1, c2, c4) and load their entries while it runs.
        get(row); emit(OP.i64_extend_i32_u);
        get(col); emit(OP.i64_extend_i32_u, OP.i64_mul);
        get(overall); i32c(1); emit(OP.i32_add, OP.i64_extend_i32_u, OP.i64_div_u, OP.i32_wrap_i64);
        set(expected);

        get(row); i32c(4); emit(OP.i32_add); i32c(1); emit(OP.i32_shl); tee(tmp2);
        i32c(28); get(tmp2); emit(OP.i32_clz, OP.i32_sub); tee(tmp);
        i32c(3); emit(OP.i32_shl); get(tmp2); get(tmp); emit(OP.i32_shr_u); i32c(7); emit(OP.i32_and, OP.i32_or); set(bRow3);

        get(col); i32c(4); emit(OP.i32_add); tee(tmp2);
        i32c(29); get(tmp2); emit(OP.i32_clz, OP.i32_sub); tee(tmp);
        i32c(1); emit(OP.i32_shl); get(tmp2); get(tmp); i32c(1); emit(OP.i32_add, OP.i32_shr_u); i32c(1); emit(OP.i32_and, OP.i32_or); set(bCol1);

        get(bRow3); i32c(2); emit(OP.i32_shr_u); i32c(5); emit(OP.i32_shl); get(bCol1); emit(OP.i32_add); i32c(1023); emit(OP.i32_and); i32c(3); emit(OP.i32_shl); tee(c1);
        ld32(OFF_PN + hotStride); tee(v1); i32c(20); emit(OP.i32_shr_u); i32c(1); emit(OP.i32_shl); ld16s(OFF_STRETCH); set(s1);

        get(prev2); get(up); i32c(15); emit(OP.i32_and, OP.i32_or); i32c(3); emit(OP.i32_shl); tee(c2);
        ld32(OFF_PN + 2 * hotStride); tee(v2); i32c(20); emit(OP.i32_shr_u); i32c(1); emit(OP.i32_shl); ld16s(OFF_STRETCH); set(s2);

        get(pRowOrder);
        emit(OP.if_, 0x40);
          get(rBase); get(pCQ); get(colIdx); emit(OP.i32_add); ld8u(0); emit(OP.i32_add); i32c(3); emit(OP.i32_shl); set(c4);
        emit(OP.else_);
          get(bRow3); get(kindOff); emit(OP.i32_add); i32c(1023); emit(OP.i32_and); i32c(3); emit(OP.i32_shl); set(c4);
        emit(OP.end);
        get(c4); ld32(OFF_PN + 4 * hotStride); tee(v4); i32c(20); emit(OP.i32_shr_u); i32c(1); emit(OP.i32_shl); ld16s(OFF_STRETCH); set(s4);

        get(expected); i32c(4); emit(OP.i32_add); i32c(1); emit(OP.i32_shl); tee(tmp2);
        i32c(28); get(tmp2); emit(OP.i32_clz, OP.i32_sub); tee(tmp);
        i32c(3); emit(OP.i32_shl); get(tmp2); get(tmp); emit(OP.i32_shr_u); i32c(7); emit(OP.i32_and, OP.i32_or); set(bExp3);

        get(bExp3); get(kindOff); emit(OP.i32_add); i32c(1023); emit(OP.i32_and); i32c(3); emit(OP.i32_shl); tee(c0);
        ld32(OFF_PN); tee(v0); i32c(20); emit(OP.i32_shr_u); i32c(1); emit(OP.i32_shl); ld16s(OFF_STRETCH); set(s0);

        get(bExp3); i32c(2); emit(OP.i32_shr_u); i32c(4); emit(OP.i32_shl);
        get(one); get(two); emit(OP.i32_add); get(up); emit(OP.i32_add); tee(tmp); i32c(15); get(tmp); i32c(15); emit(OP.i32_lt_s, OP.select, OP.i32_add);
        i32c(1023); emit(OP.i32_and); i32c(3); emit(OP.i32_shl); tee(c3);
        ld32(OFF_PN + 3 * hotStride); tee(v3); i32c(20); emit(OP.i32_shr_u); i32c(1); emit(OP.i32_shl); ld16s(OFF_STRETCH); set(s3);

        // Bin 0 (zero vs non-zero).
        hotBit(OFF_PN, true);

        i32c(0); set(size);
        get(bit);
        emit(OP.if_, 0x40);
          // Sign bit (p = 32768).
          get(low); get(high); get(low); emit(OP.i32_sub); i32c(1); emit(OP.i32_shr_u, OP.i32_add); set(mid);
          get(x); get(mid); emit(OP.i32_le_u); set(neg);
          get(mid); get(high); get(neg); emit(OP.select); set(high);
          get(low); get(mid); i32c(1); emit(OP.i32_add); get(neg); emit(OP.select); set(low);
          renorm(low, high, x, pos, pBytes, cond);

          // Bin 1 (|level| > 1), paired in the same cache lines as bin 0.
          get(c0); ld32(offBin1); tee(v0); i32c(20); emit(OP.i32_shr_u); i32c(1); emit(OP.i32_shl); ld16s(OFF_STRETCH); set(s0);
          get(c1); ld32(offBin1 + hotStride); tee(v1); i32c(20); emit(OP.i32_shr_u); i32c(1); emit(OP.i32_shl); ld16s(OFF_STRETCH); set(s1);
          get(c2); ld32(offBin1 + 2 * hotStride); tee(v2); i32c(20); emit(OP.i32_shr_u); i32c(1); emit(OP.i32_shl); ld16s(OFF_STRETCH); set(s2);
          get(c3); ld32(offBin1 + 3 * hotStride); tee(v3); i32c(20); emit(OP.i32_shr_u); i32c(1); emit(OP.i32_shl); ld16s(OFF_STRETCH); set(s3);
          get(c4); ld32(offBin1 + 4 * hotStride); tee(v4); i32c(20); emit(OP.i32_shr_u); i32c(1); emit(OP.i32_shl); ld16s(OFF_STRETCH); set(s4);
          hotBit(offBin1, false);

          i32c(1); set(result);
          get(bit);
          emit(OP.if_, 0x40);
            i32c(OFF_STATE); get(low); st32(0); i32c(OFF_STATE); get(high); st32(4);
            i32c(OFF_STATE); get(x); st32(8); i32c(OFF_STATE); get(pos); st32(12);
            get(c0); i32c(1); emit(OP.i32_shr_u); get(c1); i32c(1); emit(OP.i32_shr_u);
            get(c2); i32c(1); emit(OP.i32_shr_u); get(c3); i32c(1); emit(OP.i32_shr_u);
            get(c4); i32c(1); emit(OP.i32_shr_u); get(wBase); get(pBytes);
            emit(OP.call, 1); set(result);
            i32c(OFF_STATE); ld32(0); set(low); i32c(OFF_STATE); ld32(4); set(high);
            i32c(OFF_STATE); ld32(8); set(x); i32c(OFF_STATE); ld32(12); set(pos);
          emit(OP.end);

          get(kPtr); i32c(0); get(result); emit(OP.i32_sub); get(result); get(neg); emit(OP.select); st16(0);
          get(result); i32c(4095); get(result); i32c(4095); emit(OP.i32_lt_s, OP.select); set(size);
        emit(OP.else_);
          get(kPtr); i32c(0); st16(0);
        emit(OP.end);

        get(size); i32c(8); emit(OP.i32_shl); set(scaled);
        get(one); set(two); get(size); set(one);
        get(size); i32c(7); get(size); i32c(7); emit(OP.i32_lt_s, OP.select); i32c(7); emit(OP.i32_shl);
        get(prev2); i32c(3); emit(OP.i32_shr_u); i32c(112); emit(OP.i32_and, OP.i32_or); set(prev2);
        get(caPtr); get(size); st32(0);
        // Fast row warmup (c < 8 ? 3 : c < 32 ? 4 : 5), matching column warmup.
        get(row); get(scaled); get(row); emit(OP.i32_sub);
        i32c(3); i32c(4); i32c(5); get(colIdx); i32c(32); emit(OP.i32_lt_s, OP.select); get(colIdx); i32c(8); emit(OP.i32_lt_s, OP.select);
        emit(OP.i32_shr_s, OP.i32_add); set(row);
        get(firstRow);
        emit(OP.if_, 0x40);
          get(caPtr); get(col); i32c(3); emit(OP.i32_mul); get(scaled); emit(OP.i32_add); i32c(2); emit(OP.i32_shr_s); st32(4);
        emit(OP.else_);
          get(caPtr); get(col); get(scaled); get(col); emit(OP.i32_sub); get(colShift); emit(OP.i32_shr_s, OP.i32_add); st32(4);
        emit(OP.end);
        get(overall); get(scaled); get(overall); emit(OP.i32_sub); i32c(10); emit(OP.i32_shr_s, OP.i32_add); set(overall);

        get(caPtr); i32c(8); emit(OP.i32_add); set(caPtr);
        get(kPtr); i32c(2); emit(OP.i32_add); set(kPtr);
        get(colIdx); i32c(1); emit(OP.i32_add); set(colIdx);
        emit(OP.br, 0);
      emit(OP.end, OP.end);

      get(row); set(prev);
      get(r); i32c(1); emit(OP.i32_add); set(r);
      emit(OP.br, 0);
    emit(OP.end, OP.end);

    get(wBase); get(w00); st32(0); get(wBase); get(w01); st32(4); get(wBase); get(w02); st32(8); get(wBase); get(w03); st32(12); get(wBase); get(w04); st32(16);
    i32c(OFF_STATE); get(low); st32(0); i32c(OFF_STATE); get(high); st32(4);
    i32c(OFF_STATE); get(x); st32(8); i32c(OFF_STATE); get(pos); st32(12);
    emit(OP.end);
    const ld = [2, ...uleb(numI32), I32, 1, I64];
    mainBody = [...uleb(ld.length + e.c.length), ...ld, ...e.c];
  }

  const typeSec = sec(1, [2, 0x60, 9, I32, I32, I32, I32, I32, I32, I32, I32, I32, 0, 0x60, 7, I32, I32, I32, I32, I32, I32, I32, 1, I32]);
  const importSec = sec(2, [1, ...str('e'), ...str('m'), 0x02, 0x00, ...uleb(17)]);
  const funcSec = sec(3, [2, 0, 1]);
  const exportSec = sec(7, [1, ...str('t'), 0x00, 0]);
  const codeSec = sec(10, [2, ...mainBody, ...coldBody]);
  const binary = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, ...typeSec, ...importSec, ...funcSec, ...exportSec, ...codeSec]);
  try {
    return (wasmModule = new WebAssembly.Module(binary));
  } catch {
    return (wasmModule = false);
  }
}

function stepPair(result, name, rows, cols) {
  if (!name.endsWith('.weight')) return null;
  const base = name.slice(0, -7);
  const r = result[`${base}.r`]?.levels, c = result[`${base}.c`]?.levels;
  return r && c && r.length === rows && c.length === cols ? [r, c] : null;
}

/**
 * Packed bytes, or a stream of them, to { name: { shape, levels, rest } }. The file is a 2-byte header length, a deflated JSON
 * list of [name, shape, kind, end, ...rest], then the coded levels. A tensor needs the first `end` coded bytes, so decoding
 * keeps up with a download.
 */
export async function unpackLevels(source) {
  const direct = source instanceof Uint8Array;
  const reader = direct ? null : source.getReader();
  let bytes = direct ? source : new Uint8Array(65536), have = direct ? source.length : 0;
  let need = async (count) => {
    if (direct) {
      if (have < count) throw new Error('The packed file ends early');
      return;
    }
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

  const mod = getWasmModule();
  if (!mod) {
    await need(start + 4);
    const decoder = new Decoder(bytes, start), model = new Levels(decoder);
    for (const [name, shape, kind, end, ...rest] of list) {
      await need(start + end);
      decoder.bytes = bytes;
      const count = shape.reduce((a, b) => a * b, 1), rows = shape[0], cols = rows ? count / rows : 0;
      const rc = stepPair(result, name, rows, cols);
      result[name] = { shape, rest, levels: model.table(new Int16Array(count), rows, cols, kind, rc?.[0], rc?.[1]) };
    }
    return result;
  }

  let totalEnd = 0, maxCount = 0, maxRows = 0, maxCols = 0;
  for (const [, shape, , end] of list) {
    if (end > totalEnd) totalEnd = end;
    const count = shape.reduce((a, b) => a * b, 1);
    if (count > maxCount) maxCount = count;
    const rows = shape[0], cols = rows ? count / rows : 0;
    if (rows > maxRows) maxRows = rows;
    if (cols > maxCols) maxCols = cols;
  }
  const caOff = OFF_HEAP;
  const rowOrderOff = (caOff + maxCols * 8 + 15) & ~15;
  const rBaseOff = (rowOrderOff + maxRows * 4 + 15) & ~15;
  const cQOff = (rBaseOff + maxRows * 4 + 15) & ~15;
  const bytesOff = (cQOff + maxCols + 15) & ~15;
  const bytesCap = Math.max(have, start + totalEnd, start + 4) + 32;
  const levelsOff = (bytesOff + bytesCap + 15) & ~15;
  const pages = Math.max(17, Math.ceil((levelsOff + maxCount * 2 + 64) / 65536));
  const memory = new WebAssembly.Memory({ initial: pages });
  const { t: decodeTable } = new WebAssembly.Instance(mod, { e: { m: memory } }).exports;
  const buf = memory.buffer;

  new Uint16Array(buf, OFF_SQUASH, 4096).set(SQUASH);
  new Int16Array(buf, OFF_STRETCH, 4096).set(STRETCH);
  new Uint16Array(buf, OFF_RATE, 256).set(RATE);
  new Int32Array(buf, OFF_W, 64 * BINS * INPUTS).fill(W_INIT);
  new Int32Array(buf, OFF_PN, BINS * INPUTS * CONTEXTS).fill(32768 << 16);

  const wasmBytes = new Uint8Array(buf, bytesOff, bytesCap);
  wasmBytes.set(bytes.subarray(0, Math.min(have, bytesCap)));
  bytes = null;

  need = async (count) => {
    if (direct) {
      if (have < count) throw new Error('The packed file ends early');
      return;
    }
    while (have < count) {
      const { done, value } = await reader.read();
      if (done) throw new Error('The packed file ends early');
      const take = Math.min(value.length, bytesCap - have);
      if (take > 0) wasmBytes.set(value.subarray(0, take), have);
      have += value.length;
    }
  };

  await need(start + 4);
  const state = new Uint32Array(buf, OFF_STATE, 4);
  state[0] = 0;
  state[1] = 0xffffffff;
  state[2] = new DataView(buf, bytesOff + start, 4).getUint32(0);
  state[3] = start + 4;

  const rowOrderView = new Int32Array(buf, rowOrderOff, maxRows);
  const rBaseView = new Int32Array(buf, rBaseOff, maxRows);
  const cQView = new Uint8Array(buf, cQOff, maxCols);

  for (const [name, shape, kind, end, ...rest] of list) {
    await need(start + end);
    const count = shape.reduce((a, b) => a * b, 1), rows = shape[0], cols = rows ? count / rows : 0;
    if (count > 0) {
      const rc = stepPair(result, name, rows, cols);
      if (rc) {
        const [rSteps, cSteps] = rc, order = orderBySteps(rSteps, rows);
        rowOrderView.set(order);
        for (let ri = 0; ri < rows; ri++) rBaseView[ri] = 512 + (Math.max(0, Math.min(31, (rSteps[order[ri]] + 64) >> 2)) << 4);
        for (let c = 0; c < cols; c++) cQView[c] = Math.max(0, Math.min(15, (cSteps[c] + 16) >> 1));
        decodeTable(levelsOff, rows, cols, kind, bytesOff, caOff, rowOrderOff, rBaseOff, cQOff);
      } else {
        decodeTable(levelsOff, rows, cols, kind, bytesOff, caOff, 0, 0, 0);
      }
    }
    result[name] = { shape, rest, levels: new Int16Array(buf, levelsOff, count).slice() };
  }
  return result;
}
