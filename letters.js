// The network inside VidCore WordSync, on WebGPU: 9.6 s of 16 kHz vocals to the log-probability of 29 letters every 20 ms.
// Tensors are [time][channels / 4] of vec4. Weights: see models/WORDSYNC-NOTICE.
import { WORDSYNC, loadWeights } from './weights.js';

export const FRAMES = 480, CLASSES = 29;
export const WINDOW = 153680; // samples
const CONVS = [[3, 2], [3, 2], [3, 2], [3, 2], [2, 2], [2, 2]]; // kernel, stride; after the first
const LAYERS = 7, CHUNK = 32, KEYS = 160; // a frame attends to its own chunk of 32 and the 4 before it
// Positions a dispatch computes at most, so a slow GPU is never held up for long.
const SLICE = 4096;

const header = (params, bindings) => `
struct P { ${params.map((p) => `${p}: u32`).join(', ')} }
@group(0) @binding(0) var<uniform> p: P;
${bindings.map(([name, type, mode], i) =>
    `@group(0) @binding(${i + 1}) var<storage, ${mode ?? 'read'}> ${name}: array<${type}>;`).join('\n')}
`;

const GELU = `
fn gelu(x: vec4f) -> vec4f {
  let a = abs(x) * 0.7071067811865476;
  let t = 1.0 / (1.0 + 0.5 * a);
  var q = vec4f(0.17087277);
  q = q * t - 0.82215223;
  q = q * t + 1.48851587;
  q = q * t - 1.13520398;
  q = q * t + 0.27886807;
  q = q * t - 0.18628806;
  q = q * t + 0.09678418;
  q = q * t + 0.37409196;
  q = q * t + 1.00002368;
  let erf = sign(x) * (1.0 - t * exp(-a * a - 1.26551223 + t * q));
  return 0.5 * x * (1.0 + erf);
}`;

// The first convolution: 10 samples, every 5.
const FIRST = header(['start', 'count', 'co'], [['samples', 'f32'], ['weight', 'V'], ['dst', 'V', 'read_write']]) + `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= p.count || id.y >= p.co) { return; }
  let x = p.start + id.x;
  var o = vec4f(0.0);
  // The weights are grouped by sample within a step.
  for (var i = 0u; i < 10u; i++) { o += samples[x * 5u + (i % 2u) * 5u + i / 2u] * vec4f(weight[id.y * 10u + i]); }
  dst[x * p.co + id.y] = V(o);
}`;

// A convolution over time. Each thread computes NX positions x NC blocks of channels, sharing the loads.
const range = (n) => Array.from({ length: n }, (_, i) => i);
const NX = 4, NC = 4;
const CONV = (kernel, stride, epilogue) => {
  const X = range(NX), C = range(NC);
  const store = { none: 'dst[at] = o;', gelu: 'dst[at] = V(gelu(vec4f(o)));', add: 'dst[at] += o;' }[epilogue];
  return header(['start', 'count', 'ci', 'co'], [['src', 'V'], ['weight', 'M'], ['bias', 'V'], ['dst', 'V', 'read_write']])
    + (epilogue === 'gelu' ? GELU : '') + `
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
  let taps = p.ci * ${kernel}u;
  ${X.map((x) => `let r${x} = min(x0 + ${x}u, last) * ${stride}u;`).join('\n  ')}
  ${C.map((c) => `let w${c} = min(c0 + ${c}u, p.co - 1u) * taps;`).join('\n  ')}
  ${X.map((x) => C.map((c) => `var o${x}${c} = V(0.0);`).join(' ')).join('\n  ')}
  for (var i = 0u; i < p.ci; i++) {
    for (var k = 0u; k < ${kernel}u; k++) {
      let w = i * ${kernel}u + k;
      ${X.map((x) => `let a${x} = src[(r${x} + k) * p.ci + i];`).join('\n      ')}
      ${C.map((c) => `{ let m = weight[w${c} + w]; ${X.map((x) => `o${x}${c} += m * a${x};`).join(' ')} }`).join('\n      ')}
    }
  }
  ${C.map((c) => `{ let b = biasAt(c0 + ${c}u); ${X.map((x) => `store(x0 + ${x}u, c0 + ${c}u, o${x}${c} + b);`).join(' ')} }`).join('\n  ')}
}`;
};
const BIAS = 'fn biasAt(c: u32) -> V { return bias[min(c, p.co - 1u)]; }';
const NO_BIAS = 'fn biasAt(c: u32) -> V { return V(0.0) * bias[0]; }';

const NORM = (inPlace, epilogue) => header(['start', 'count', 'c', 'eps'], [['scale', 'V'], ['shift', 'V'],
  ...(inPlace ? [] : [['src', 'V']]), ['dst', 'V', 'read_write']]) + (epilogue ? GELU : '') + `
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
    dst[at + c] = V(${epilogue ? 'gelu(v)' : 'v'});
  }
}`;

// 4 heads of 64 channels: queries, then keys, then values. `rel` holds each head's bias by distance.
const ATTEND = header(['frames'], [['src', 'V'], ['rel', 'F'], ['dst', 'V', 'read_write']]) + `
@compute @workgroup_size(16, 4)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let f = id.x; let head = id.y;
  if (f >= p.frames) { return; }
  let first = i32(f / ${CHUNK}u) * ${CHUNK} - ${KEYS - CHUNK};
  let oldest = u32(max(0, -first));
  var q: array<vec4f, 16>;
  for (var d = 0u; d < 16u; d++) { q[d] = vec4f(src[f * 192u + head * 16u + d]) * 0.125; }
  var score: array<f32, ${KEYS}>;
  var top = -1e30;
  for (var k = oldest; k < ${KEYS}u; k++) {
    let at = u32(first + i32(k)) * 192u + 64u + head * 16u;
    var s = f32(rel[head * 191u + f % ${CHUNK}u + ${KEYS - 1}u - k]);
    for (var d = 0u; d < 16u; d++) { s += dot(q[d], vec4f(src[at + d])); }
    score[k] = s;
    top = max(top, s);
  }
  var total = 0.0;
  var o: array<vec4f, 16>;
  for (var k = oldest; k < ${KEYS}u; k++) {
    let w = exp(score[k] - top);
    total += w;
    let at = u32(first + i32(k)) * 192u + 128u + head * 16u;
    for (var d = 0u; d < 16u; d++) { o[d] += w * vec4f(src[at + d]); }
  }
  for (var d = 0u; d < 16u; d++) { dst[f * 64u + head * 16u + d] = V(o[d] / total); }
}`;

// Gated channels, then 15 frames of each, ending at this one.
const DEPTHWISE = header(['c'], [['src', 'V'], ['weight', 'V'], ['bias', 'V'], ['dst', 'V', 'read_write']]) + GELU + `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let f = id.x; let c = id.y;
  if (f >= ${FRAMES}u || c >= p.c) { return; }
  var o = vec4f(bias[c]);
  for (var t = 14u - min(f, 14u); t < 15u; t++) {
    let at = (f + t - 14u) * p.c * 2u + c;
    o += vec4f(src[at]) / (1.0 + exp(-vec4f(src[at + p.c]))) * vec4f(weight[c * 15u + t]);
  }
  dst[f * p.c + c] = V(gelu(o));
}`;

const LOG_SOFTMAX = header(['c'], [['src', 'V'], ['dst', 'f32', 'read_write']]) + `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let f = id.x;
  if (f >= ${FRAMES}u) { return; }
  var v: array<f32, ${CLASSES}>;
  var top = -1e30;
  for (var i = 0u; i < ${CLASSES}u; i++) { v[i] = f32(src[f * p.c + i / 4u][i % 4u]); top = max(top, v[i]); }
  var total = 0.0;
  for (var i = 0u; i < ${CLASSES}u; i++) { total += exp(v[i] - top); }
  for (var i = 0u; i < ${CLASSES}u; i++) { dst[f * ${CLASSES}u + i] = v[i] - top - log(total); }
}`;

const floatBits = (value) => new Uint32Array(new Float32Array([value]).buffer)[0];

/** Resolves to run(samples), which takes up to WINDOW samples and resolves to FRAMES x CLASSES values. */
export async function createLetters() {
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
  const W = (name) => {
    const [at, count] = tensors[name] ?? (() => { throw new Error(`missing weight ${name}`); })();
    const half = new Uint16Array(weights, at, count + (count & 1)); // writes are in steps of 4 bytes
    return upload(f16 ? half : Float32Array.from(half, widen));
  };
  const alloc = (positions, blocks) => device.createBuffer({ size: positions * blocks * 4 * bytes, usage: STORAGE });

  const pipelines = new Map(), steps = [];
  function step(code, params, buffers, x, y = 1) {
    if (!pipelines.has(code)) {
      const module = device.createShaderModule({ code: prelude + code });
      pipelines.set(code, device.createComputePipeline({ layout: 'auto', compute: { module } }));
    }
    const pipeline = pipelines.get(code);
    const uniform = device.createBuffer({ size: 16, usage: UNIFORM | COPY_DST });
    device.queue.writeBuffer(uniform, 0, new Uint32Array(params));
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
      entries: [uniform, ...buffers].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    steps.push({ pipeline, group, x, y });
  }
  const slices = (positions, f) => {
    for (let start = 0; start < positions; start += SLICE) f(start, Math.min(SLICE, positions - start));
  };
  const dummy = upload(new Float32Array(4));
  // `ci` and `co` count blocks of 4 channels.
  function conv(name, src, dst, positions, ci, co, { kernel = 1, stride = 1, epilogue = 'none', bias = true } = {}) {
    const code = CONV(kernel, stride, epilogue) + (bias ? BIAS : NO_BIAS);
    const buffers = [src, W(`${name}.weight`), bias ? W(`${name}.bias`) : dummy, dst];
    slices(positions, (start, count) =>
      step(code, [start, count, ci, co], buffers, Math.ceil(count / NX / 8), Math.ceil(co / NC / 8)));
  }
  function norm(name, src, dst, positions, c, { epilogue = false, eps = 1e-5 } = {}) {
    const buffers = [W(`${name}.w`), W(`${name}.b`), ...(src ? [src] : []), dst];
    slices(positions, (start, count) =>
      step(NORM(!src, epilogue), [start, count, c, floatBits(eps)], buffers, Math.ceil(count / 64)));
  }

  const samples = device.createBuffer({ size: WINDOW * 4, usage: STORAGE | COPY_DST });
  let positions = WINDOW / 5 - 1;
  let from = alloc(positions, 96), to = alloc(positions >> 1, 96);
  const first = [samples, W('convs.0.weight'), from];
  slices(positions, (start, count) => step(FIRST, [start, count, 96], first, Math.ceil(count / 8), 12));
  norm('norms.0', null, from, positions, 96, { epilogue: true, eps: 1e-5 * 4096 });
  CONVS.forEach(([kernel, stride], i) => {
    positions = Math.floor((positions - kernel) / stride) + 1;
    conv(`convs.${i + 1}`, from, to, positions, 96, 96, { kernel, stride, bias: false });
    norm(`norms.${i + 1}`, null, to, positions, 96, { epilogue: true });
    [from, to] = [to, from];
  });

  const x = alloc(FRAMES, 64), normed = alloc(FRAMES, 64), wide = alloc(FRAMES, 192), mixed = alloc(FRAMES, 64);
  conv('proj', from, x, FRAMES, 96, 64);
  const feedForward = (name, before, hidden) => {
    const blocks = Math.ceil(tensors[`${name}1.bias`][1] / 4);
    norm(before, x, normed, FRAMES, 64);
    conv(`${name}1`, normed, hidden, FRAMES, 64, blocks, { epilogue: 'gelu' });
    conv(`${name}2`, hidden, x, FRAMES, blocks, 64, { epilogue: 'add' });
  };
  for (let i = 0; i < LAYERS; i++) {
    const layer = `layers.${i}`;
    feedForward(`${layer}.a`, `${layer}.n1`, wide);
    norm(`${layer}.na`, x, normed, FRAMES, 64);
    conv(`${layer}.qkv`, normed, wide, FRAMES, 64, 192);
    step(ATTEND, [FRAMES], [wide, W(`${layer}.rel`), mixed], FRAMES / 16);
    conv(`${layer}.out`, mixed, x, FRAMES, 64, 64, { epilogue: 'add' });
    norm(`${layer}.nc`, x, normed, FRAMES, 64);
    conv(`${layer}.p1`, normed, wide, FRAMES, 64, 128);
    step(DEPTHWISE, [64], [wide, W(`${layer}.dw.weight`), W(`${layer}.dw.bias`), mixed], FRAMES / 8, 8);
    conv(`${layer}.p2`, mixed, x, FRAMES, 64, 64, { epilogue: 'add' });
    feedForward(`${layer}.b`, `${layer}.n2`, wide);
    norm(`${layer}.nf`, null, x, FRAMES, 64);
  }
  conv('ctc', x, mixed, FRAMES, 64, 8);
  const size = FRAMES * CLASSES * 4;
  const out = device.createBuffer({ size, usage: STORAGE | COPY_SRC });
  step(LOG_SOFTMAX, [8], [mixed, out], Math.ceil(FRAMES / 64));
  const readback = device.createBuffer({ size, usage: COPY_DST | MAP_READ });
  const problem = await device.popErrorScope();
  if (problem) throw new Error(problem.message);

  const input = new Float32Array(WINDOW);
  return async (audio) => {
    input.fill(0);
    input.set(audio);
    device.queue.writeBuffer(samples, 0, input);
    // A submission for each step, so the separator can work in between.
    for (const { pipeline, group, x: across, y } of steps) {
      const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(across, y);
      pass.end();
      device.queue.submit([encoder.finish()]);
    }
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(out, 0, readback, 0, size);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(readback.getMappedRange()).slice();
    readback.unmap();
    return result;
  };
}

function widen(h) {
  const e = (h >> 10) & 31, m = h & 1023, sign = h & 0x8000 ? -1 : 1;
  return e === 0 ? sign * m * 2 ** -24 : sign * (1 + m / 1024) * 2 ** (e - 15);
}
