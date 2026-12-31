// WordSync 4 on WebGPU: 12 s of 16 kHz vocals to the log-probability of 29 letters every 20 ms, and scores for words starting and
// ending there, for the lead and for backing vocals. It has the layout of Mimia S6.
// Host computes the 80-bin normalized log-mel spectrogram in float32; WebGPU runs the 2D subsampling convs and 8 Conformer
// blocks in [time][channels / 4] of vec4. Weights: see models/WORDSYNC-NOTICE.
import { finished } from './gpu.js';
import { LETTERS, VOICE } from './voices.js';
import { WORDSYNC, loadWeights } from './weights.js';

export const FRAMES = 600;
export const WINDOW = 192160; // samples (600 * 320 + 160)
export const STEP_FRAMES = 500, CTX_FRAMES = 50;
const MEL_FRAMES = 1199, MEL_BINS = 80, FFT_N = 512, WIN_LEN = 400, HOP = 160;
const LAYERS = 8, MIDDLE = 4; // the backing vocals' scores come from the blocks up to here and from the last
const DIM_BLOCKS = 48, HEADS = 4, HEAD_BLOCKS = 12; // 192 = 48 * 4, 48 = 12 * 4
const SLICE = 4096;

const header = (params, bindings) => `
struct P { ${params.map((p) => `${p}: u32`).join(', ')} }
@group(0) @binding(0) var<uniform> p: P;
${bindings.map(([name, type, mode], i) =>
    `@group(0) @binding(${i + 1}) var<storage, ${mode ?? 'read'}> ${name}: array<${type}>;`).join('\n')}
`;

const SILU = `fn silu(x: vec4f) -> vec4f { return x / (1.0 + exp(-x)); }`;

// 2D subsampling conv 1: [1199, 80, 1] -> [600, 39, sub_ch], kernel 3x3, stride (2, 2), pad (1, 0), SiLU.
// Stores output as [t][f][c] so conv 2 reads contiguous channel vectors.
const SUB_C1 = header(['co', 'unused1', 'unused2', 'unused3'], [['mel', 'f32'], ['weight', 'F'], ['bias', 'F'], ['dst', 'F', 'read_write']]) + `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let tf = id.x; let c = id.y;
  if (tf >= ${FRAMES * 39}u || c >= p.co) { return; }
  let t = tf / 39u; let f = tf % 39u;
  var acc = f32(bias[c]);
  let wBase = c * 9u;
  for (var kt = 0u; kt < 3u; kt++) {
    let ti = i32(t * 2u + kt) - 1;
    if (ti >= 0 && ti < ${MEL_FRAMES}) {
      let row = u32(ti) * ${MEL_BINS}u + f * 2u;
      for (var kf = 0u; kf < 3u; kf++) {
        acc += mel[row + kf] * f32(weight[wBase + kt * 3u + kf]);
      }
    }
  }
  dst[tf * p.co + c] = F(acc / (1.0 + exp(-acc)));
}`;

const range = (n) => Array.from({ length: n }, (_, i) => i);

// 2D subsampling conv 2: [600, 39, ci] -> [600, co, 19] flattened to [t][co * 19], kernel 3x3, stride (1, 2), pad (1, 0), SiLU.
// 4 blocks of 4 output channels per thread. ci and co are in blocks, and weights are [co][tap][ci] of mat4x4.
const SUB_C2 = header(['ci', 'co', 'unused1', 'unused2'], [['src', 'V'], ['weight', 'M'], ['bias', 'V'], ['dst', 'F', 'read_write']]) + `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let tf = id.x; let c0 = id.y * 4u;
  if (tf >= ${FRAMES * 19}u || c0 >= p.co) { return; }
  let t = tf / 19u; let f = tf % 19u;
  ${range(4).map((c) => `let w${c} = min(c0 + ${c}u, p.co - 1u) * 9u * p.ci; var o${c} = V(0.0);`).join('\n  ')}
  for (var kt = 0u; kt < 3u; kt++) {
    if (t + kt < 1u || t + kt > ${FRAMES}u) { continue; }
    let sBase = ((t + kt - 1u) * 39u + f * 2u) * p.ci;
    let kBase = kt * 3u * p.ci;
    // The 3 taps along frequency are next to each other.
    for (var i = 0u; i < 3u * p.ci; i++) {
      let a = src[sBase + i];
      ${range(4).map((c) => `o${c} += weight[w${c} + kBase + i] * a;`).join(' ')}
    }
  }
  let at = t * p.co * 76u + f;
  ${range(4).map((c) => `if (c0 + ${c}u < p.co) {
    let v = vec4f(o${c}) + vec4f(bias[c0 + ${c}u]);
    let y = V(v / (1.0 + exp(-v)));
    for (var j = 0u; j < 4u; j++) { dst[at + ((c0 + ${c}u) * 4u + j) * 19u] = y[j]; }
  }`).join('\n  ')}
}`;

// 1x1 linear / pointwise convolution over time, or one over `kernel` frames: NX positions x NC blocks of 4 channels per thread.
const NX = 4, NC = 4;
const CONV1 = (epilogue, kernel = 1) => {
  const X = range(NX), C = range(NC), K = range(kernel), ROWS = range(NX + kernel - 1), wide = kernel > 1;
  const store = {
    none: 'dst[at] = o;',
    silu: 'dst[at] = V(silu(vec4f(o)));',
    add: 'dst[at] += o;',
    add_half: 'dst[at] += V(vec4f(o) * 0.5);',
    add_silu: 'dst[at] += V(silu(vec4f(o)));',
  }[epilogue];
  const row = (r) => (wide ? `let r${r} = min(x0 + ${r}u - min(x0 + ${r}u, ${kernel >> 1}u), last); let on${r} = x0 + ${r}u >= ${kernel >> 1}u && x0 + ${r}u - ${kernel >> 1}u <= last;`
    : `let r${r} = min(x0 + ${r}u, last);`);
  const load = (r) => `let a${r} = ${wide ? `select(V(0.0), src[r${r} * p.ci + i], on${r})` : `src[r${r} * p.ci + i]`};`;
  return header(['start', 'count', 'ci', 'co'], [['src', 'V'], ['weight', 'M'], ['bias', 'V'], ['dst', 'V', 'read_write']])
    + (epilogue.endsWith('silu') ? SILU : '') + `
fn store(x: u32, c: u32, o: V) {
  if (x >= p.start + p.count || c >= p.co) { return; }
  let at = x * p.co + c;
  ${store}
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let x0 = p.start + id.x * ${NX}u;
  let c0 = id.y * ${NC}u;
  let last = p.start + p.count - 1u;
  if (x0 > last || c0 >= p.co) { return; }
  ${ROWS.map(row).join('\n  ')}
  ${C.map((c) => `let w${c} = min(c0 + ${c}u, p.co - 1u) * p.ci${wide ? ` * ${kernel}u` : ''};`).join('\n  ')}
  ${X.map((x) => C.map((c) => `var o${x}${c} = V(0.0);`).join(' ')).join('\n  ')}
  for (var i = 0u; i < p.ci; i++) {
    ${ROWS.map(load).join('\n    ')}
    ${K.flatMap((k) => C.map((c) => `{ let m = weight[w${c} + i${wide ? ` * ${kernel}u + ${k}u` : ''}]; ${X.map((x) => `o${x}${c} += m * a${x + k};`).join(' ')} }`)).join('\n    ')}
  }
  ${C.map((c) => `{ let b = bias[min(c0 + ${c}u, p.co - 1u)]; ${X.map((x) => `store(x0 + ${x}u, c0 + ${c}u, o${x}${c} + b);`).join(' ')} }`).join('\n  ')}
}`;
};

const NORM = (inPlace, epilogue) => header(['start', 'count', 'c', 'eps'], [['scale', 'V'], ['shift', 'V'],
  ...(inPlace ? [] : [['src', 'V']]), ['dst', 'V', 'read_write']]) + (epilogue ? SILU : '') + `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= p.count) { return; }
  let at = (p.start + id.x) * p.c;
  var sum = vec4f(0.0);
  for (var c = 0u; c < p.c; c++) { sum += vec4f(${inPlace ? 'dst' : 'src'}[at + c]); }
  let n = f32(p.c * 4u);
  let mean = dot(sum, vec4f(1.0)) / n;
  var square = 0.0;
  for (var c = 0u; c < p.c; c++) { let d = vec4f(${inPlace ? 'dst' : 'src'}[at + c]) - mean; square += dot(d, d); }
  let gain = inverseSqrt(square / n + bitcast<f32>(p.eps));
  for (var c = 0u; c < p.c; c++) {
    let v = (vec4f(${inPlace ? 'dst' : 'src'}[at + c]) - mean) * gain * vec4f(scale[c]) + vec4f(shift[c]);
    dst[at + c] = V(${epilogue ? 'silu(v)' : 'v'});
  }
}`;

// In-place rotary embedding on Q (blocks 0..47) and K (blocks 48..95), also scaling Q by 1/sqrt(48).
const ROPE = header(['frames', 'u1', 'u2', 'u3'], [['cosSin', 'vec4f'], ['qkv', 'V', 'read_write']]) + `
@compute @workgroup_size(16, 4)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let f = id.x; let b = id.y;
  if (f >= p.frames || b >= ${DIM_BLOCKS * 2}u) { return; }
  let d = b % ${HEAD_BLOCKS}u;
  let cs = cosSin[f * ${HEAD_BLOCKS}u + d]; // (cos0, sin0, cos1, sin1)
  let at = f * ${DIM_BLOCKS * 3}u + b;
  let v = vec4f(qkv[at]);
  var r = vec4f(v.x * cs.x - v.y * cs.y, v.x * cs.y + v.y * cs.x, v.z * cs.z - v.w * cs.w, v.z * cs.w + v.w * cs.z);
  if (b < ${DIM_BLOCKS}u) { r *= 0.14433756729740643; }
  qkv[at] = V(r);
}`;

// Full 600-frame bidirectional attention, 4 heads x 48 channels (12 vec4), in three passes with fp32 scores: 6x faster than one.
// scores: [head][query][key block of 4]. Each thread computes 4 queries x 8 keys.
const KEY_BLOCKS = range(2), QUERIES = range(4), VALUES = range(3);
const ATTEND_SCORES = header(['frames', 'u1', 'u2', 'u3'], [['qkv', 'V'], ['scores', 'vec4f', 'read_write']]) + `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let q0 = id.x * 4u; let b0 = id.y * 2u;
  let blocks = p.frames / 4u;
  if (q0 >= p.frames || b0 >= blocks) { return; }
  let hOff = id.z * ${HEAD_BLOCKS}u;
  ${QUERIES.map((i) => `let qAt${i} = (q0 + ${i}u) * ${DIM_BLOCKS * 3}u + hOff;`).join('\n  ')}
  ${range(8).map((i) => `let kAt${i} = min(b0 * 4u + ${i}u, p.frames - 1u) * ${DIM_BLOCKS * 3}u + ${DIM_BLOCKS}u + hOff;`).join('\n  ')}
  ${QUERIES.map((i) => KEY_BLOCKS.map((b) => `var s${i}${b} = vec4f(0.0);`).join(' ')).join('\n  ')}
  for (var d = 0u; d < ${HEAD_BLOCKS}u; d++) {
    ${KEY_BLOCKS.map((b) => `let keys${b} = mat4x4f(${range(4).map((i) => `vec4f(qkv[kAt${b * 4 + i} + d])`).join(', ')});`).join('\n    ')}
    ${QUERIES.map((i) => `{ let q = vec4f(qkv[qAt${i} + d]); ${KEY_BLOCKS.map((b) => `s${i}${b} += q * keys${b};`).join(' ')} }`).join('\n    ')}
  }
  ${QUERIES.map((i) => `{
    let at = (id.z * p.frames + q0 + ${i}u) * blocks + b0;
    scores[at] = s${i}0;
    if (b0 + 1u < blocks) { scores[at + 1u] = s${i}1; }
  }`).join('\n  ')}
}`;

// Softmax in place. 16 threads share each query.
const ATTEND_SOFTMAX = header(['frames', 'u1', 'u2', 'u3'], [['scores', 'vec4f', 'read_write']]) + `
var<workgroup> part: array<f32, 16>;
@compute @workgroup_size(16)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let blocks = p.frames / 4u;
  let at = (wid.y * p.frames + wid.x) * blocks;
  var v: array<vec4f, ${Math.ceil(FRAMES / 64)}>;
  var top = vec4f(-1e30);
  for (var i = 0u; lid.x + i * 16u < blocks; i++) { v[i] = scores[at + lid.x + i * 16u]; top = max(top, v[i]); }
  part[lid.x] = max(max(top.x, top.y), max(top.z, top.w));
  workgroupBarrier();
  var most = part[0];
  for (var i = 1u; i < 16u; i++) { most = max(most, part[i]); }
  workgroupBarrier();
  var sum = 0.0;
  for (var i = 0u; lid.x + i * 16u < blocks; i++) { v[i] = exp(v[i] - most); sum += dot(v[i], vec4f(1.0)); }
  part[lid.x] = sum;
  workgroupBarrier();
  var total = 0.0;
  for (var i = 0u; i < 16u; i++) { total += part[i]; }
  for (var i = 0u; lid.x + i * 16u < blocks; i++) { scores[at + lid.x + i * 16u] = v[i] / total; }
}`;

// The values' weighted sum: 4 queries x 3 blocks of 4 channels per thread.
const ATTEND_SUM = header(['frames', 'u1', 'u2', 'u3'], [['scores', 'vec4f'], ['qkv', 'V'], ['dst', 'V', 'read_write']]) + `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let q0 = id.x * 4u; let c0 = id.y * 3u;
  if (q0 >= p.frames || c0 >= ${DIM_BLOCKS}u) { return; }
  let blocks = p.frames / 4u;
  let row = (c0 / ${HEAD_BLOCKS}u * p.frames + q0) * blocks;
  ${VALUES.map((c) => `var o${c} = mat4x4f();`).join(' ')}
  for (var b = 0u; b < blocks; b++) {
    let w = mat4x4f(scores[row + b], scores[row + blocks + b], scores[row + 2u * blocks + b], scores[row + 3u * blocks + b]);
    let v = b * ${DIM_BLOCKS * 12}u + ${DIM_BLOCKS * 2}u + c0;
    ${VALUES.map((c) => `o${c} += mat4x4f(${range(4).map((k) => `vec4f(qkv[v + ${k * DIM_BLOCKS * 3 + c}u])`).join(', ')}) * w;`).join('\n    ')}
  }
  for (var i = 0u; i < 4u; i++) {
    let at = (q0 + i) * ${DIM_BLOCKS}u + c0;
    ${VALUES.map((c) => `dst[at + ${c}u] = V(o${c}[i]);`).join(' ')}
  }
}`;

// GLU + symmetric 15-tap depthwise conv (padding 7). LayerNorm + SiLU follows in a separate NORM pass.
const DEPTHWISE = header(['c', 'u1', 'u2', 'u3'], [['src', 'V'], ['weight', 'V'], ['bias', 'V'], ['dst', 'V', 'read_write']]) + `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let f = id.x; let c = id.y;
  if (f >= ${FRAMES}u || c >= p.c) { return; }
  var o = vec4f(bias[c]);
  for (var t = 0u; t < 15u; t++) {
    let fi = i32(f) + i32(t) - 7;
    if (fi >= 0 && fi < ${FRAMES}) {
      let at = u32(fi) * p.c * 2u + c;
      o += vec4f(src[at]) / (1.0 + exp(-vec4f(src[at + p.c]))) * vec4f(weight[c * 15u + t]);
    }
  }
  dst[f * p.c + c] = V(o);
}`;

// Copies channels into a wider tensor, from block `at` of each frame on.
const PLACE = header(['c', 'wide', 'at', 'u1'], [['src', 'V'], ['dst', 'V', 'read_write']]) + `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${FRAMES}u || id.y >= p.c) { return; }
  dst[id.x * p.wide + p.at + id.y] = src[id.x * p.c + id.y];
}`;

// One voice's letters and scores for each frame, from place `at` on: the log-softmax of the letters, then three scores as they are.
// `cased`: 55 logits (blank, space, unk, a-z, A-Z), merged to 29 via logaddexp.
const SCORES = (cased) => header(['c', 'wide', 'at', 'u1'], [['src', 'V'], ['events', 'V'], ['dst', 'f32', 'read_write']]) + `
fn logit(f: u32, i: u32) -> f32 { return f32(src[f * p.c + i / 4u][i % 4u]); }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let f = id.x;
  if (f >= ${FRAMES}u) { return; }
  var v: array<f32, ${LETTERS}>;
  for (var i = 0u; i < ${LETTERS}u; i++) { v[i] = logit(f, i); }
  ${cased ? `for (var i = 3u; i < ${LETTERS}u; i++) {
    let b = logit(f, 26u + i);
    v[i] = max(v[i], b) + log(1.0 + exp(-abs(v[i] - b)));
  }` : ''}
  var top = -1e30;
  for (var i = 0u; i < ${LETTERS}u; i++) { top = max(top, v[i]); }
  var total = 0.0;
  for (var i = 0u; i < ${LETTERS}u; i++) { total += exp(v[i] - top); }
  let norm = top + log(total);
  let at = f * p.wide + p.at;
  for (var i = 0u; i < ${LETTERS}u; i++) { dst[at + i] = v[i] - norm; }
  for (var i = 0u; i < ${VOICE - LETTERS}u; i++) { dst[at + ${LETTERS}u + i] = f32(events[f][i]); }
}`;

const floatBits = (value) => new Uint32Array(new Float32Array([value]).buffer)[0];

/** Resolves samples to normalised log-mel frames: Hann^2 windows, 512-point FFTs and a sparse mel filterbank. */
function createMelFrontend(fbFlat) {
  const hann = Float64Array.from({ length: WIN_LEN }, (_, n) => Math.sin((n * Math.PI) / WIN_LEN) ** 2);
  // The filterbank's 477 weights that are not zero, of 257 x 80.
  const bins = [], bands = [], gains = [];
  for (let k = 0; k <= FFT_N / 2; k++) {
    for (let m = 0; m < MEL_BINS; m++) {
      const gain = fbFlat[k * MEL_BINS + m];
      if (gain) { bins.push(k); bands.push(m); gains.push(gain); }
    }
  }
  const count = bins.length, bin = Uint16Array.from(bins), band = Uint8Array.from(bands), gain = Float64Array.from(gains);

  const reversed = Uint16Array.from({ length: FFT_N }, (_, i) => {
    let r = 0;
    for (let bit = 1; bit < FFT_N; bit <<= 1) r = (r << 1) | (i & bit ? 1 : 0);
    return r;
  });
  const cos = Float64Array.from({ length: FFT_N }, (_, i) => Math.cos((-2 * Math.PI * i) / FFT_N));
  const sin = Float64Array.from({ length: FFT_N }, (_, i) => Math.sin((-2 * Math.PI * i) / FFT_N));
  const re = new Float64Array(FFT_N), im = new Float64Array(FFT_N);

  // In place, on values in bit-reversed order: one pass of radix 2, then four of radix 4.
  function transform() {
    for (let i = 0; i < FFT_N; i += 2) {
      const r = re[i + 1], q = im[i + 1];
      re[i + 1] = re[i] - r; im[i + 1] = im[i] - q;
      re[i] += r; im[i] += q;
    }
    for (let h = 2; h < FFT_N; h *= 4) {
      const stride = FFT_N / (4 * h);
      for (let j = 0; j < h; j++) {
        const c1 = cos[j * stride], s1 = sin[j * stride], c2 = cos[2 * j * stride], s2 = sin[2 * j * stride];
        const c3 = cos[3 * j * stride], s3 = sin[3 * j * stride];
        for (let a = j; a < FFT_N; a += 4 * h) {
          const b = a + h, c = b + h, d = c + h;
          const br = re[b] * c2 - im[b] * s2, bi = re[b] * s2 + im[b] * c2;
          const cr = re[c] * c1 - im[c] * s1, ci = re[c] * s1 + im[c] * c1;
          const dr = re[d] * c3 - im[d] * s3, di = re[d] * s3 + im[d] * c3;
          const pr = re[a] + br, pi = im[a] + bi, qr = re[a] - br, qi = im[a] - bi;
          const ur = cr + dr, ui = ci + di, vr = cr - dr, vi = ci - di;
          re[a] = pr + ur; im[a] = pi + ui;
          re[c] = pr - ur; im[c] = pi - ui;
          re[b] = qr + vi; im[b] = qi - vr;
          re[d] = qr - vi; im[d] = qi + vr;
        }
      }
    }
  }

  const even = new Float64Array(FFT_N / 2 + 1), odd = new Float64Array(FFT_N / 2 + 1), sums = new Float64Array(MEL_BINS);
  const mel = new Float32Array(MEL_FRAMES * MEL_BINS), mean = new Float64Array(MEL_BINS);

  function finish(power, frame) {
    sums.fill(0);
    for (let i = 0; i < count; i++) sums[band[i]] += power[bin[i]] * gain[i];
    for (let m = 0; m < MEL_BINS; m++) {
      const value = Math.log(sums[m] + 1e-6);
      mel[frame * MEL_BINS + m] = value;
      mean[m] += value;
    }
  }

  return (samples) => {
    let sum = 0, square = 0;
    for (let i = 0; i < WINDOW; i++) sum += samples[i];
    const middle = sum / WINDOW;
    for (let i = 0; i < WINDOW; i++) square += (samples[i] - middle) ** 2;
    const scale = 1 / Math.sqrt(square / WINDOW + 1e-5);

    mean.fill(0);
    // Two frames at a time, as the real and imaginary parts of one transform.
    for (let frame = 0; frame < MEL_FRAMES; frame += 2) {
      const from = frame * HOP, paired = frame + 1 < MEL_FRAMES;
      re.fill(0);
      im.fill(0);
      for (let n = 0; n < WIN_LEN; n++) {
        const at = reversed[n], weight = scale * hann[n];
        re[at] = (samples[from + n] - middle) * weight;
        if (paired) im[at] = (samples[from + HOP + n] - middle) * weight;
      }
      transform();
      for (let k = 0; k <= FFT_N / 2; k++) {
        const other = (FFT_N - k) % FFT_N, a = re[k], b = im[k], c = re[other], d = im[other];
        even[k] = ((a + c) ** 2 + (b - d) ** 2) / 4;
        odd[k] = ((b + d) ** 2 + (c - a) ** 2) / 4;
      }
      finish(even, frame);
      if (paired) finish(odd, frame + 1);
    }
    for (let m = 0; m < MEL_BINS; m++) mean[m] /= MEL_FRAMES;
    for (let i = 0; i < mel.length; i++) mel[i] -= mean[i % MEL_BINS];
    return mel;
  };
}

/**
 * Resolves to run(samples), which takes up to WINDOW samples and resolves to FRAMES x VOICE values, or twice as many with the backing
 * vocals' after the lead's in each frame, if `hasVoices`.
 */
export async function createLetters(hasVoices = true) {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const { weights, tensors } = await loadWeights(WORDSYNC);
  const f16 = adapter.features.has('shader-f16'), bytes = f16 ? 2 : 4;
  const device = await adapter.requestDevice({ requiredFeatures: f16 ? ['shader-f16'] : [] });
  device.pushErrorScope('validation');
  const prelude = `${f16 ? 'enable f16;\n' : ''}alias F = ${f16 ? 'f16' : 'f32'};\nalias V = vec4<F>;\nalias M = mat4x4<F>;`;

  const { STORAGE, COPY_DST, COPY_SRC, UNIFORM, MAP_READ } = GPUBufferUsage;
  const upload = (data) => {
    const buffer = device.createBuffer({ size: Math.ceil(data.byteLength / 16) * 16, usage: STORAGE | COPY_DST });
    device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  };
  const getHalf = (name) => {
    const [at, count] = tensors[name] ?? (() => { throw new Error(`missing weight ${name}`); })();
    return new Uint16Array(weights, at, count);
  };
  const W = (name) => {
    const [at, count] = tensors[name] ?? (() => { throw new Error(`missing weight ${name}`); })();
    const padded = Math.ceil(count / 4) * 4;
    const raw = new Uint16Array(weights, at, count);
    if (f16) {
      const buf = new Uint16Array(padded);
      buf.set(raw);
      return upload(buf);
    }
    const f32 = new Float32Array(padded);
    for (let i = 0; i < count; i++) f32[i] = widen(raw[i]);
    return upload(f32);
  };
  const alloc = (elements) => device.createBuffer({ size: Math.ceil(elements * bytes / 16) * 16, usage: STORAGE });

  // Build host mel frontend from unpacked mel.fb
  const fbHalf = getHalf('backbone.mel.fb');
  const fbF32 = Float32Array.from(fbHalf, widen);
  const computeMel = createMelFrontend(fbF32);

  // Precompute RoPE cos/sin table: [600, 12] of vec4f (cos0, sin0, cos1, sin1)
  const cosSinData = new Float32Array(FRAMES * HEAD_BLOCKS * 4);
  for (let f = 0; f < FRAMES; f++) {
    for (let d = 0; d < HEAD_BLOCKS; d++) {
      const t0 = f * 10000 ** (-(2 * d) / 24), t1 = f * 10000 ** (-(2 * d + 1) / 24);
      const off = (f * HEAD_BLOCKS + d) * 4;
      cosSinData[off] = Math.cos(t0); cosSinData[off + 1] = Math.sin(t0);
      cosSinData[off + 2] = Math.cos(t1); cosSinData[off + 3] = Math.sin(t1);
    }
  }
  const cosSinBuf = upload(cosSinData);

  const pipelines = new Map(), steps = [];
  function step(code, params, buffers, x, y = 1, z = 1) {
    if (!pipelines.has(code)) {
      const module = device.createShaderModule({ code: prelude + code });
      pipelines.set(code, device.createComputePipeline({ layout: 'auto', compute: { module } }));
    }
    const pipeline = pipelines.get(code);
    const uniform = device.createBuffer({ size: 16, usage: UNIFORM | COPY_DST });
    device.queue.writeBuffer(uniform, 0, new Uint32Array(params));
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
      entries: [uniform, ...buffers].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    steps.push({ pipeline, group, x, y, z });
  }
  const slices = (positions, f) => {
    for (let start = 0; start < positions; start += SLICE) f(start, Math.min(SLICE, positions - start));
  };
  function linear(name, src, dst, ci, co, epilogue = 'none', kernel = 1) {
    const code = CONV1(epilogue, kernel);
    const buffers = [src, W(`${name}.weight`), W(`${name}.bias`), dst];
    slices(FRAMES, (start, count) =>
      step(code, [start, count, ci, co], buffers, Math.ceil(count / NX / 8), Math.ceil(co / NC / 8)));
  }
  function norm(name, src, dst, epilogue = false, width = DIM_BLOCKS) {
    const buffers = [W(`${name}.weight`), W(`${name}.bias`), ...(src ? [src] : []), dst];
    slices(FRAMES, (start, count) =>
      step(NORM(!src, epilogue), [start, count, width, floatBits(1e-5)], buffers, Math.ceil(count / 64)));
  }

  // Dynamic subsampling width (64 for thin_m / full S6, 32 for thin_xs) and max FFN width
  const subCh = tensors['backbone.sub.c2.bias'][1];
  const subFlatBlocks = (subCh * 19) / 4;
  let maxWideBlocks = DIM_BLOCKS * 3; // 144 (for QKV = 576)
  for (let i = 0; i < LAYERS; i++) {
    for (const m of ['ff1', 'ff2']) {
      maxWideBlocks = Math.max(maxWideBlocks, Math.ceil(tensors[`backbone.blocks.${i}.${m}.a.bias`][1] / 4));
    }
  }

  const melBuf = device.createBuffer({ size: MEL_FRAMES * MEL_BINS * 4, usage: STORAGE | COPY_DST });
  const sub1 = alloc(FRAMES * 39 * subCh);
  const sub2 = alloc(FRAMES * subCh * 19);
  const x = alloc(FRAMES * DIM_BLOCKS * 4);
  const normed = alloc(FRAMES * DIM_BLOCKS * 4);
  const wide = alloc(FRAMES * maxWideBlocks * 4);
  const mixed = alloc(FRAMES * DIM_BLOCKS * 4);
  const attention = device.createBuffer({ size: HEADS * FRAMES * FRAMES * 4, usage: STORAGE });

  step(SUB_C1, [subCh, 0, 0, 0], [melBuf, W('backbone.sub.c1.weight'), W('backbone.sub.c1.bias'), sub1],
    Math.ceil((FRAMES * 39) / 8), Math.ceil(subCh / 8));
  // From [output][input][tap] to mat4x4 blocks.
  const subWeight = getHalf('backbone.sub.c2.weight'), subBlocks = subCh / 4, tiled = new Uint16Array(subWeight.length);
  for (let o = 0, from = 0; o < subCh; o++) {
    for (let i = 0; i < subCh; i++) {
      for (let k = 0; k < 9; k++, from++) {
        tiled[(((o >> 2) * 9 + k) * subBlocks + (i >> 2)) * 16 + (i & 3) * 4 + (o & 3)] = subWeight[from];
      }
    }
  }
  step(SUB_C2, [subBlocks, subBlocks, 0, 0], [sub1, upload(f16 ? tiled : Float32Array.from(tiled, widen)), W('backbone.sub.c2.bias'), sub2],
    Math.ceil((FRAMES * 19) / 64), Math.ceil(subBlocks / 4));
  linear('backbone.sub.out', sub2, x, subFlatBlocks, DIM_BLOCKS);

  const feedForward = (prefix) => {
    const blocks = Math.ceil(tensors[`${prefix}.a.bias`][1] / 4);
    norm(`${prefix}.ln`, x, normed);
    linear(`${prefix}.a`, normed, wide, DIM_BLOCKS, blocks, 'silu');
    linear(`${prefix}.b`, wide, x, blocks, DIM_BLOCKS, 'add_half');
  };

  // The middle and last blocks' outputs, side by side.
  const joined = hasVoices && alloc(FRAMES * DIM_BLOCKS * 8);
  const place = (at) => step(PLACE, [DIM_BLOCKS, DIM_BLOCKS * 2, at, 0], [x, joined], Math.ceil(FRAMES / 8), Math.ceil(DIM_BLOCKS / 8));

  for (let i = 0; i < LAYERS; i++) {
    const b = `backbone.blocks.${i}`;
    feedForward(`${b}.ff1`);
    norm(`${b}.att.ln`, x, normed);
    linear(`${b}.att.qkv`, normed, wide, DIM_BLOCKS, DIM_BLOCKS * 3);
    step(ROPE, [FRAMES, 0, 0, 0], [cosSinBuf, wide], Math.ceil(FRAMES / 16), Math.ceil((DIM_BLOCKS * 2) / 4));
    step(ATTEND_SCORES, [FRAMES, 0, 0, 0], [wide, attention], Math.ceil(FRAMES / 32), Math.ceil(FRAMES / 64), HEADS);
    step(ATTEND_SOFTMAX, [FRAMES, 0, 0, 0], [attention], FRAMES, HEADS);
    step(ATTEND_SUM, [FRAMES, 0, 0, 0], [attention, wide, mixed], Math.ceil(FRAMES / 32), Math.ceil(DIM_BLOCKS / 24));
    linear(`${b}.att.o`, mixed, x, DIM_BLOCKS, DIM_BLOCKS, 'add');
    norm(`${b}.conv.ln`, x, normed);
    linear(`${b}.conv.pw1`, normed, wide, DIM_BLOCKS, DIM_BLOCKS * 2);
    step(DEPTHWISE, [DIM_BLOCKS, 0, 0, 0], [wide, W(`${b}.conv.dw.weight`), W(`${b}.conv.dw.bias`), mixed],
      Math.ceil(FRAMES / 8), Math.ceil(DIM_BLOCKS / 8));
    norm(`${b}.conv.norm`, null, mixed, true);
    linear(`${b}.conv.pw2`, mixed, x, DIM_BLOCKS, DIM_BLOCKS, 'add');
    feedForward(`${b}.ff2`);
    norm(`${b}.ln`, null, x);
    if (hasVoices && i === MIDDLE - 1) place(0);
  }

  const width = hasVoices ? 2 * VOICE : VOICE, size = FRAMES * width * 4;
  const out = device.createBuffer({ size, usage: STORAGE | COPY_SRC }), events = alloc(FRAMES * 4);
  const scores = (cased, at) =>
    step(SCORES(cased), [cased ? 14 : 8, width, at, 0], [mixed, events, out], Math.ceil(FRAMES / 64));
  norm('events.norm', x, normed);
  linear('events.mix.flat', normed, wide, DIM_BLOCKS, 16, 'silu', 5);
  linear('events.out', wide, events, 16, 1);
  linear('backbone.head', x, mixed, DIM_BLOCKS, 14);
  scores(true, 0);
  if (hasVoices) {
    place(DIM_BLOCKS);
    norm('back.norm', null, joined, false, DIM_BLOCKS * 2);
    linear('back.join.flat', joined, x, DIM_BLOCKS * 2, DIM_BLOCKS, 'silu', 5);
    norm('back.after', x, normed);
    linear('back.mix.flat', normed, x, DIM_BLOCKS, DIM_BLOCKS, 'add_silu', 5);
    linear('back.letters', x, mixed, DIM_BLOCKS, 8);
    linear('back.events', x, events, DIM_BLOCKS, 1);
    scores(false, VOICE);
  }
  const readback = device.createBuffer({ size, usage: COPY_DST | MAP_READ });

  const problem = await device.popErrorScope();
  if (problem) throw new Error(problem.message);

  const input = new Float32Array(WINDOW);
  return async (audio) => {
    input.fill(0);
    input.set(audio.subarray(0, Math.min(audio.length, WINDOW)));
    const mel = computeMel(input);
    device.queue.writeBuffer(melBuf, 0, mel);
    // A submission for each step, so the separator can work in between.
    for (const { pipeline, group, x: across, y, z } of steps) {
      const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(across, y, z);
      pass.end();
      device.queue.submit([encoder.finish()]);
    }
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(out, 0, readback, 0, size);
    device.queue.submit([encoder.finish()]);
    await finished(device, readback.mapAsync(GPUMapMode.READ));
    const result = new Float32Array(readback.getMappedRange()).slice();
    readback.unmap();
    return result;
  };
}

function widen(h) {
  const e = (h >> 10) & 31, m = h & 1023, sign = h & 0x8000 ? -1 : 1;
  return e === 0 ? sign * m * 2 ** -24 : sign * (1 + m / 1024) * 2 ** (e - 15);
}
