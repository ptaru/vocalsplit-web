// WebGPU runtime for VocalSplit. Weights: see models/LICENSE.
// Tensors are [freq][time][channels / 4] of vec4. Dispatches are recorded once and replayed per chunk.

const HEADS = 8, DIM_HEAD = 64, INNER4 = (HEADS * DIM_HEAD) / 4;
const DIMS = [16, 32, 64, 128];
const RATES = [0.05, 0.2, 0.2, 0.2, 0.35];
const STRIDES = [1, 2, 4, 6, 10];
const KERNELS = [3, 2, 4, 6, 10];
const FREQ = 2048;
const EPS = 1e-8;

// ---------------------------------------------------------------- shaders

const header = (params, bindings) => `
struct P { ${params.map((p) => `${p}: u32`).join(', ')} }
@group(0) @binding(0) var<uniform> p: P;
${bindings.map(([name, type, mode], i) =>
  `@group(0) @binding(${i + 1}) var<storage, ${mode ?? 'read'}> ${name}: array<${type}>;`).join('\n')}
`;

const main = (body) => `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let n = id.x + id.y * groups.x * 64u;
  if (n >= p.count) { return; }
  ${body}
}`;

// Each thread computes TILE positions x TILE channel blocks, sharing the loads.
const range = (n) => Array.from({ length: n }, (_, i) => i);
const tileKit = (NX, NC) => {
  const X = range(NX), C = range(NC);
  return {
    eachX: (f) => X.map(f).join('\n  '),
    eachC: (f) => C.map(f).join('\n  '),
    products: C.map((j) => `{ let m = weight[w${j} + k]; ${X.map((i) => `o${i}${j} += m * a${i};`).join(' ')} }`).join('\n      '),
    convProducts: C.map((c) => `{ let m = weight[w${c} + k * taps + i * p.kw + j]; ${X.map((x) => `o${x}${c} += m * a${x};`).join(' ')} }`).join('\n      '),
    declare: X.map((i) => C.map((j) => `var o${i}${j} = V(0.0);`).join(' ')).join('\n  '),
  };
};

const ERF4_FN = `
// Exact GELU, to about 1e-7.
fn erf4(x: vec4f) -> vec4f {
  let a = abs(x);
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
  let poly = -a * a - 1.26551223 + t * q;
  return sign(x) * (1.0 - t * exp(poly));
}`;

// 1x1 convolution. epilogue: 'none' | 'gelu' | 'add_inplace' | 'add_src'
const POINTWISE = (NX, NC, epilogue = 'none') => {
  const { eachX, eachC, products, declare } = tileKit(NX, NC);
  const bindings = [['src', 'V'], ['weight', 'M'], ['bias', 'V'], ['dst', 'V', 'read_write']];
  if (epilogue === 'add_src') bindings.push(['res', 'V']);
  const writeExpr = (i, j) => {
    const idx = `(p.outAt + x0 + ${i}u) * p.co + c0 + ${j}u`;
    if (epilogue === 'gelu') {
      return `let v = vec4f(o${i}${j} + b); dst[${idx}] = V(0.5 * v * (1.0 + erf4(v * 0.7071067811865476)));`;
    }
    if (epilogue === 'add_inplace') {
      return `dst[${idx}] = dst[${idx}] + (o${i}${j} + b);`;
    }
    if (epilogue === 'add_src') {
      return `dst[${idx}] = res[${idx}] + (o${i}${j} + b);`;
    }
    return `dst[${idx}] = o${i}${j} + b;`;
  };
  return header(['count', 'positions', 'ci', 'co', 'inAt', 'outAt', 'hasBias'], bindings) +
    (epilogue === 'gelu' ? ERF4_FN : '') + `
@compute @workgroup_size(64, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let x0 = id.x * ${NX}u;
  if (x0 >= p.positions) { return; }
  let c0 = id.y * ${NC}u;
  ${eachX((i) => `let r${i} = (p.inAt + min(x0 + ${i}u, p.positions - 1u)) * p.ci;`)}
  ${eachC((j) => `let w${j} = min(c0 + ${j}u, p.co - 1u) * p.ci;`)}
  ${declare}
  for (var k = 0u; k < p.ci; k++) {
    ${eachX((i) => `let a${i} = src[r${i} + k];`)}
    ${products}
  }
  ${eachC((j) => `if (c0 + ${j}u < p.co) {
    var b = V(0.0);
    if (p.hasBias == 1u) { b = bias[c0 + ${j}u]; }
    ${eachX((i) => `if (x0 + ${i}u < p.positions) { ${writeExpr(i, j)} }`)}
  }`)}
}`;
};

const POINTWISE_SMEM = (NX, NC, epilogue = 'none') => {
  const { eachX, eachC, products, declare } = tileKit(NX, NC);
  const WG = 64, TK = 4, POS_TILE = WG * NX;
  const bindings = [['src', 'V'], ['weight', 'M'], ['bias', 'V'], ['dst', 'V', 'read_write']];
  if (epilogue === 'add_src') bindings.push(['res', 'V']);
  const writeExpr = (i, j) => {
    const idx = `(p.outAt + x0 + ${i}u) * p.co + c0 + ${j}u`;
    if (epilogue === 'gelu') {
      return `let v = vec4f(o${i}${j} + b); dst[${idx}] = V(0.5 * v * (1.0 + erf4(v * 0.7071067811865476)));`;
    }
    if (epilogue === 'add_inplace') {
      return `dst[${idx}] = dst[${idx}] + (o${i}${j} + b);`;
    }
    if (epilogue === 'add_src') {
      return `dst[${idx}] = res[${idx}] + (o${i}${j} + b);`;
    }
    return `dst[${idx}] = o${i}${j} + b;`;
  };
  return header(['count', 'positions', 'ci', 'co', 'inAt', 'outAt', 'hasBias'], bindings) +
    (epilogue === 'gelu' ? ERF4_FN : '') + `
var<workgroup> aTile: array<V, ${POS_TILE * TK}>;

@compute @workgroup_size(${WG}, 1)
fn main(
  @builtin(global_invocation_id) id: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(workgroup_id) wid: vec3u,
) {
  let xBase = wid.x * ${POS_TILE}u;
  let x0 = id.x * ${NX}u;
  let c0 = wid.y * ${NC}u;
  let isActive = x0 < p.positions;
  ${eachC((j) => `let w${j} = min(c0 + ${j}u, p.co - 1u) * p.ci;`)}
  ${declare}
  let lk = lid.x % ${TK}u;
  let lpos0 = lid.x / ${TK}u;
  let loads = ${POS_TILE * TK / WG}u;
  let rowsPerStep = ${WG / TK}u;
  for (var kBase = 0u; kBase < p.ci; kBase += ${TK}u) {
    let k = kBase + lk;
    let kValid = k < p.ci;
    for (var m = 0u; m < loads; m++) {
      let lp = lpos0 + m * rowsPerStep;
      let gx = xBase + lp;
      var val = V(0.0);
      if (kValid && gx < p.positions) {
        val = src[(p.inAt + gx) * p.ci + k];
      }
      aTile[lp * ${TK}u + lk] = val;
    }
    workgroupBarrier();
    let kLimit = min(${TK}u, p.ci - kBase);
    for (var kk = 0u; kk < kLimit; kk++) {
      let k = kBase + kk;
      ${eachX((i) => `let a${i} = aTile[(lid.x * ${NX}u + ${i}u) * ${TK}u + kk];`)}
      ${products}
    }
    workgroupBarrier();
  }
  if (!isActive) { return; }
  ${eachC((j) => `if (c0 + ${j}u < p.co) {
    var b = V(0.0);
    if (p.hasBias == 1u) { b = bias[c0 + ${j}u]; }
    ${eachX((i) => `if (x0 + ${i}u < p.positions) { ${writeExpr(i, j)} }`)}
  }`)}
}`;
};

// The same, with 4 lanes sharing source blocks by subgroupShuffle.
const POINTWISE_SG = (NX, NC, epilogue = 'none') => {
  const { eachX, eachC, products, declare } = tileKit(NX, NC);
  const bindings = [['src', 'V'], ['weight', 'M'], ['bias', 'V'], ['dst', 'V', 'read_write']];
  if (epilogue === 'add_src') bindings.push(['res', 'V']);
  const writeExpr = (i, j) => {
    const idx = `(p.outAt + x0 + ${i}u) * p.co + c0 + ${j}u`;
    if (epilogue === 'gelu') {
      return `let v = vec4f(o${i}${j} + b); dst[${idx}] = V(0.5 * v * (1.0 + erf4(v * 0.7071067811865476)));`;
    }
    if (epilogue === 'add_inplace') {
      return `dst[${idx}] = dst[${idx}] + (o${i}${j} + b);`;
    }
    if (epilogue === 'add_src') {
      return `dst[${idx}] = res[${idx}] + (o${i}${j} + b);`;
    }
    return `dst[${idx}] = o${i}${j} + b;`;
  };
  return header(['count', 'positions', 'ci', 'co', 'inAt', 'outAt', 'hasBias'], bindings) +
    (epilogue === 'gelu' ? ERF4_FN : '') + `
@compute @workgroup_size(4, 16)
fn main(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(subgroup_invocation_id) sgId: u32,
) {
  let lc = lid.x;
  let x0 = (wid.x * 16u + lid.y) * ${NX}u;
  let c0 = (wid.y * 4u + lc) * ${NC}u;
  let isActive = x0 < p.positions && c0 < p.co;
  let baseLane = sgId & ~3u;
  ${eachX((i) => `let r${i} = (p.inAt + min(x0 + ${i}u, p.positions - 1u)) * p.ci;`)}
  ${eachC((j) => `let w${j} = min(c0 + ${j}u, p.co - 1u) * p.ci;`)}
  ${declare}
  for (var kBase = 0u; kBase < p.ci; kBase += 4u) {
    let kLoad = kBase + lc;
    let kOk = kLoad < p.ci && x0 < p.positions;
    ${eachX((i) => `let s${i} = select(V(0.0), src[r${i} + kLoad], kOk);`)}
    let kEnd = min(4u, p.ci - kBase);
    for (var kk = 0u; kk < kEnd; kk++) {
      let k = kBase + kk;
      let lane = baseLane + kk;
      ${eachX((i) => `let a${i} = subgroupShuffle(s${i}, lane);`)}
      ${products}
    }
  }
  if (!isActive) { return; }
  ${eachC((j) => `if (c0 + ${j}u < p.co) {
    var b = V(0.0);
    if (p.hasBias == 1u) { b = bias[c0 + ${j}u]; }
    ${eachX((i) => `if (x0 + ${i}u < p.positions) { ${writeExpr(i, j)} }`)}
  }`)}
}`;
};

const wg2D = (across, cTiles) => [Math.ceil(across / 64), cTiles];
const wgSG = (across, cTiles) => [Math.ceil(across / 16), Math.ceil(cTiles / 4)];

const POINTWISE_CONFIGS = {
  '2x8': { nx: 2, nc: 8, build: POINTWISE, wg: wg2D },
  '2x4': { nx: 2, nc: 4, build: POINTWISE, wg: wg2D },
  '4x4': { nx: 4, nc: 4, build: POINTWISE, wg: wg2D },
  '2x8-smem': { nx: 2, nc: 8, build: POINTWISE_SMEM, wg: wg2D },
  '2x8-sg': { nx: 2, nc: 8, build: POINTWISE_SG, wg: wgSG },
  '2x4-sg': { nx: 2, nc: 4, build: POINTWISE_SG, wg: wgSG },
};

async function tunePointwise(device, prelude, f16, hasSubgroups) {
  const candidates = f16
    ? (hasSubgroups ? ['2x8', '2x4', '4x4', '2x8-smem', '2x8-sg'] : ['2x8', '2x4', '4x4', '2x8-smem'])
    : (hasSubgroups ? ['2x4', '4x4', '2x8', '2x4-sg'] : ['2x4', '4x4', '2x8']);
  const bytes = f16 ? 2 : 4;
  // The top shapes, over 60% of 1x1 time.
  const shapes = [
    { positions: 3738, ci: 64, co: 386, reps: 2 },
    { positions: 7392, ci: 32, co: 386, reps: 2 },
    { positions: 3738, ci: 256, co: 64, reps: 2 },
  ];
  const maxPos = Math.max(...shapes.map((s) => s.positions));
  const maxCi = Math.max(...shapes.map((s) => s.ci));
  const maxCo = Math.max(...shapes.map((s) => s.co));
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  const src = device.createBuffer({ size: maxPos * maxCi * 4 * bytes, usage });
  const weight = device.createBuffer({ size: maxCo * maxCi * 16 * bytes, usage });
  const bias = device.createBuffer({ size: maxCo * 4 * bytes, usage });
  const dst = device.createBuffer({ size: maxPos * maxCo * 4 * bytes, usage });
  const uniforms = shapes.map(() => device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
  const hasTS = device.features.has('timestamp-query');
  const set = hasTS ? device.createQuerySet({ type: 'timestamp', count: 2 }) : null;
  const resolve = hasTS ? device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
  const readback = hasTS ? device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : null;
  let best = candidates[0], bestMs = Infinity;
  try {
    for (const name of candidates) {
      const { nx, nc, build, wg } = POINTWISE_CONFIGS[name];
      const module = device.createShaderModule({ code: prelude + build(nx, nc, 'none') });
      const pipe = device.createComputePipeline({ layout: 'auto', compute: { module } });
      const runs = shapes.map((s, i) => {
        const across = Math.ceil(s.positions / nx), cTiles = Math.ceil(s.co / nc);
        device.queue.writeBuffer(uniforms[i], 0, new Uint32Array([across * cTiles, s.positions, s.ci, s.co, 0, 0, 1]));
        const group = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [uniforms[i], src, weight, bias, dst].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        const [wgX, wgY] = wg(across, cTiles);
        return { group, wgX, wgY, reps: s.reps };
      });
      const submit = (timed) => {
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass(timed && hasTS ? { timestampWrites: { querySet: set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined);
        pass.setPipeline(pipe);
        for (const r of runs) {
          pass.setBindGroup(0, r.group);
          for (let k = 0; k < r.reps; k++) pass.dispatchWorkgroups(r.wgX, r.wgY);
        }
        pass.end();
        if (timed && hasTS) {
          enc.resolveQuerySet(set, 0, 2, resolve, 0);
          enc.copyBufferToBuffer(resolve, 0, readback, 0, 16);
        }
        device.queue.submit([enc.finish()]);
      };
      submit(false);
      await device.queue.onSubmittedWorkDone();
      let ms;
      if (hasTS) {
        submit(true);
        await readback.mapAsync(GPUMapMode.READ);
        const t = new BigUint64Array(readback.getMappedRange());
        ms = Number(t[1] - t[0]) / 1e6;
        readback.unmap();
      } else {
        const t0 = performance.now();
        submit(true);
        await device.queue.onSubmittedWorkDone();
        ms = performance.now() - t0;
      }
      if (ms < bestMs) { bestMs = ms; best = name; }
    }
  } finally {
    src.destroy();
    weight.destroy();
    bias.destroy();
    dst.destroy();
    for (const u of uniforms) u.destroy();
    set?.destroy();
    resolve?.destroy();
    readback?.destroy();
  }
  return best;
}

// General convolution, tiled along time. Output rows may be strided and interleaved.
const CONV = (NX, NC) => { const { eachX, eachC, convProducts, declare } = tileKit(NX, NC); return header(
  ['count', 'w', 'ci', 'co', 'kh', 'kw', 'stride', 'padY', 'padX', 'inY', 'inRows',
    'outY', 'outStride', 'outPhase', 'outCrop', 'outRows', 'hasBias'],
  [['src', 'V'], ['weight', 'M'], ['bias', 'V'], ['dst', 'V', 'read_write']]) + main(`
  let across = (p.w + ${NX - 1}u) / ${NX}u;
  let tiles = (p.co + ${NC - 1}u) / ${NC}u;
  let x0 = (n % across) * ${NX}u;
  let c0 = ((n / across) % tiles) * ${NC}u;
  let row = n / (across * tiles);
  let y = i32(row * p.outStride + p.outPhase) - i32(p.outCrop);
  if (y < 0 || y >= i32(p.outRows)) { return; }
  let taps = p.kh * p.kw;
  ${eachC((j) => `let w${j} = min(c0 + ${j}u, p.co - 1u) * p.ci * taps;`)}
  ${declare}
  for (var i = 0u; i < p.kh; i++) {
    let sy = i32(row * p.stride + i) - i32(p.padY);
    if (sy < 0 || sy >= i32(p.inRows)) { continue; }
    let line = (p.inY + u32(sy)) * p.w;
    for (var j = 0u; j < p.kw; j++) {
      ${eachX((i) => `let s${i} = i32(x0 + ${i}u + j) - i32(p.padX);
      let in${i} = s${i} >= 0 && s${i} < i32(p.w);
      let at${i} = (line + u32(clamp(s${i}, 0, i32(p.w) - 1))) * p.ci;`)}
      for (var k = 0u; k < p.ci; k++) {
        ${eachX((i) => `let a${i} = select(V(0.0), src[at${i} + k], in${i});`)}
        ${convProducts}
      }
    }
  }
  ${eachC((j) => `if (c0 + ${j}u < p.co) {
    var b = V(0.0);
    if (p.hasBias == 1u) { b = bias[c0 + ${j}u]; }
    ${eachX((i) => `if (x0 + ${i}u < p.w) { dst[((p.outY + u32(y)) * p.w + x0 + ${i}u) * p.co + c0 + ${j}u] = o${i}${j} + b; }`)}
  }`)}`); };

// Depthwise (1, K) convolution.
const DEPTHWISE = header(['count', 'w', 'c', 'k', 'inY'],
  [['src', 'V'], ['weight', 'V'], ['bias', 'V'], ['dst', 'V', 'read_write']]) + main(`
  let c = n % p.c;
  let x = (n / p.c) % p.w;
  let row = n / (p.c * p.w);
  var sum = vec4f(bias[c]);
  for (var j = 0u; j < p.k; j++) {
    let sx = i32(x + j) - i32(p.k / 2u);
    if (sx < 0 || sx >= i32(p.w)) { continue; }
    sum += vec4f(weight[c * p.k + j]) * vec4f(src[((p.inY + row) * p.w + u32(sx)) * p.c + c]);
  }
  dst[n] = V(sum);`);

// Channel LayerNorm.
const LAYERNORM = header(['count', 'c'], [['src', 'V'], ['dst', 'V', 'read_write']]) + main(`
  var sum = 0.0;
  for (var k = 0u; k < p.c; k++) { sum += dot(vec4f(src[n * p.c + k]), vec4f(1.0)); }
  let mean = sum / f32(p.c * 4u);
  var sq = 0.0;
  for (var k = 0u; k < p.c; k++) { let d = vec4f(src[n * p.c + k]) - mean; sq += dot(d, d); }
  let scale = inverseSqrt(sq / f32(p.c * 4u) + 1e-6);
  for (var k = 0u; k < p.c; k++) {
    dst[n * p.c + k] = V((vec4f(src[n * p.c + k]) - mean) * scale);
  }`);

// RMS norm over channels, with an optional gamma.
const RMSNORM = header(['count', 'c', 'hasGamma'],
  [['src', 'V'], ['gamma', 'V'], ['dst', 'V', 'read_write']]) + `
var<workgroup> redSq: array<f32, 32>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let pos = wid.x;
  let t = lid.x;
  let base = pos * p.c;
  var sq = 0.0;
  var v0 = vec4f(0.0);
  var v1 = vec4f(0.0);
  if (t < p.c) {
    v0 = vec4f(src[base + t]);
    sq += dot(v0, v0);
  }
  if (t + 32u < p.c) {
    v1 = vec4f(src[base + t + 32u]);
    sq += dot(v1, v1);
  }
  for (var k = t + 64u; k < p.c; k += 32u) {
    let v = vec4f(src[base + k]);
    sq += dot(v, v);
  }
  redSq[t] = sq;
  workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) {
    if (t < s) { redSq[t] += redSq[t + s]; }
    workgroupBarrier();
  }
  let scale = inverseSqrt(redSq[0] / f32(p.c * 4u) + ${EPS});
  if (t < p.c) {
    var v = v0 * scale;
    if (p.hasGamma == 1u) { v *= vec4f(gamma[t]); }
    dst[base + t] = V(v);
  }
  if (t + 32u < p.c) {
    var v = v1 * scale;
    if (p.hasGamma == 1u) { v *= vec4f(gamma[t + 32u]); }
    dst[base + t + 32u] = V(v);
  }
  for (var k = t + 64u; k < p.c; k += 32u) {
    var v = vec4f(src[base + k]) * scale;
    if (p.hasGamma == 1u) { v *= vec4f(gamma[k]); }
    dst[base + k] = V(v);
  }
}`;

// The same with subgroups.
const RMSNORM_SG = header(['count', 'c', 'hasGamma'],
  [['src', 'V'], ['gamma', 'V'], ['dst', 'V', 'read_write']]) + `
var<workgroup> redSq: array<f32, 8>;
@compute @workgroup_size(32)
fn main(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(subgroup_invocation_id) sgId: u32,
  @builtin(subgroup_size) sgSize: u32,
) {
  let pos = wid.x;
  let t = lid.x;
  let base = pos * p.c;
  var sq = 0.0;
  var v0 = vec4f(0.0);
  var v1 = vec4f(0.0);
  if (t < p.c) {
    v0 = vec4f(src[base + t]);
    sq += dot(v0, v0);
  }
  if (t + 32u < p.c) {
    v1 = vec4f(src[base + t + 32u]);
    sq += dot(v1, v1);
  }
  for (var k = t + 64u; k < p.c; k += 32u) {
    let v = vec4f(src[base + k]);
    sq += dot(v, v);
  }
  var totalSq = subgroupAdd(sq);
  if (sgSize < 32u) {
    let sgIdx = t / sgSize;
    if (sgId == 0u) { redSq[sgIdx] = totalSq; }
    workgroupBarrier();
    let numSg = 32u / sgSize;
    totalSq = 0.0;
    for (var i = 0u; i < numSg; i++) { totalSq += redSq[i]; }
  }
  let scale = inverseSqrt(totalSq / f32(p.c * 4u) + ${EPS});
  if (t < p.c) {
    var v = v0 * scale;
    if (p.hasGamma == 1u) { v *= vec4f(gamma[t]); }
    dst[base + t] = V(v);
  }
  if (t + 32u < p.c) {
    var v = v1 * scale;
    if (p.hasGamma == 1u) { v *= vec4f(gamma[t + 32u]); }
    dst[base + t + 32u] = V(v);
  }
  for (var k = t + 64u; k < p.c; k += 32u) {
    var v = vec4f(src[base + k]) * scale;
    if (p.hasGamma == 1u) { v *= vec4f(gamma[k]); }
    dst[base + k] = V(v);
  }
}`;

// GroupNorm with one group, in f32.
const STATS = header(['count', 'size'], [['src', 'V'], ['partial', 'vec2f', 'read_write']]) + main(`
  var total = vec2f(0.0);
  for (var i = n * 256u; i < min(p.size, n * 256u + 256u); i++) {
    let v = vec4f(src[i]);
    total += vec2f(dot(v, vec4f(1.0)), dot(v, v));
  }
  partial[n] = total;`);

const TOTAL = header(['count', 'parts', 'size'],
  [['partial', 'vec2f'], ['stats', 'vec2f', 'read_write']]) + main(`
  var total = vec2f(0.0);
  for (var i = 0u; i < p.parts; i++) { total += partial[i]; }
  let mean = total.x / f32(p.size * 4u);
  let variance = max(total.y / f32(p.size * 4u) - mean * mean, 0.0);
  stats[0] = vec2f(mean, inverseSqrt(variance + 1e-5));`);

const GROUPNORM = header(['count', 'c'],
  [['src', 'V'], ['stats', 'vec2f'], ['gain', 'V'], ['shift', 'V'], ['dst', 'V', 'read_write']]) + main(`
  let c = n % p.c;
  let s = stats[0];
  dst[n] = V((vec4f(src[n]) - s.x) * s.y * vec4f(gain[c]) + vec4f(shift[c]));`);

const GELU = header(['count', 'offset'], [['dst', 'V', 'read_write']]) + ERF4_FN + main(`
  let v = vec4f(dst[p.offset + n]);
  dst[p.offset + n] = V(0.5 * v * (1.0 + erf4(v * 0.7071067811865476)));`);

const ADD = header(['count'],
  [['a', 'V'], ['b', 'V'], ['dst', 'V', 'read_write']]) + main(`
  dst[n] = a[n] + b[n];`);

const ADD_ROWS = header(['count', 'offset'],
  [['a', 'V'], ['dst', 'V', 'read_write']]) + main(`
  dst[p.offset + n] = dst[p.offset + n] + a[n];`);

const GLU = header(['count', 'c'], [['src', 'V'], ['dst', 'V', 'read_write']]) + main(`
  let c = n % p.c;
  let at = (n / p.c) * p.c * 2u;
  let gate = 0.5 + 0.5 * tanh(0.5 * vec4f(src[at + p.c + c]));
  dst[n] = V(vec4f(src[at + c]) * gate);`);

// Between the host's planar f32 [4][freq][time] and the packed layout.
const PACK = header(['count'], [['src', 'f32'], ['dst', 'V', 'read_write']]) + main(`
  dst[n] = V(vec4f(src[n], src[p.count + n], src[2u * p.count + n], src[3u * p.count + n]));`);

// Final GLU, complex multiply with the mixture, and unpack.
const MASK = header(['count'], [['src', 'V'], ['spec', 'V'], ['dst', 'f32', 'read_write']]) + main(`
  let m = vec4f(src[2u * n]) * (0.5 + 0.5 * tanh(0.5 * vec4f(src[2u * n + 1u])));
  let s = vec4f(spec[n]);
  dst[n] = s.x * m.x - s.y * m.y;
  dst[p.count + n] = s.x * m.y + s.y * m.x;
  dst[2u * p.count + n] = s.z * m.z - s.w * m.w;
  dst[3u * p.count + n] = s.z * m.w + s.w * m.z;`);

// In-place RoPE in qkv: [q, k, v, gates]. The rotated pair is computed here, not projected.
const ROPE = header(['count', 'w', 'alongFreq'],
  [['qkv', 'V', 'read_write'], ['cosine', 'V'], ['sine', 'V']]) + `
const I = ${INNER4}u;
const C = ${3 * INNER4 + HEADS / 4}u;
` + main(`
  let c = n % (2u * I);
  let pos = n / (2u * I);
  var at = pos % p.w;
  if (p.alongFreq == 1u) { at = pos / p.w; }
  let half = c / I;
  let i = c % I;
  let at4 = pos * C + half * I + i;
  let qv = vec4f(qkv[at4]);
  let rot = vec4f(-qv.y, qv.x, -qv.w, qv.z);
  qkv[at4] = V(qv * vec4f(cosine[at * I + i]) + rot * vec4f(sine[at * I + i]));`);

// Two passes through a score buffer: 7x faster than one on the A19 Pro.
// scores: [sequence x head][query][key block of 4]
const SCORES = header(['count', 'w', 'h', 'alongFreq'],
  [['qkv', 'V'], ['scores', 'V', 'read_write']]) + `
const I = ${INNER4}u;
const D = ${DIM_HEAD / 4}u;
const C = ${3 * INNER4 + HEADS / 4}u;
` + main(`
  var len = p.w; var other = p.h;
  if (p.alongFreq == 1u) { len = p.h; other = p.w; }
  let blocks = (len + 3u) / 4u;
  let q0 = (n % blocks) * 4u;
  let k0 = ((n / blocks) % blocks) * 4u;
  let group = n / (blocks * blocks);
  let head = group % ${HEADS}u;
  let seq = group / ${HEADS}u;
  var base = seq * p.w; var step = 1u;
  if (p.alongFreq == 1u) { base = seq; step = p.w; }
  var q: vec4u; var k: vec4u;
  for (var i = 0u; i < 4u; i++) {
    q[i] = (base + min(q0 + i, len - 1u) * step) * C + head * D;
    k[i] = (base + min(k0 + i, len - 1u) * step) * C + I + head * D;
  }
  var s0 = V(0.0); var s1 = V(0.0); var s2 = V(0.0); var s3 = V(0.0);
  for (var d = 0u; d < D; d++) {
    let keys = M(qkv[k.x + d], qkv[k.y + d], qkv[k.z + d], qkv[k.w + d]);
    s0 += qkv[q.x + d] * keys;
    s1 += qkv[q.y + d] * keys;
    s2 += qkv[q.z + d] * keys;
    s3 += qkv[q.w + d] * keys;
  }
  // Mask keys past the end.
  let valid = vec4u(k0, k0 + 1u, k0 + 2u, k0 + 3u) < vec4u(len);
  let none = V(-10000.0);
  if (q0 < len) { scores[(group * len + q0) * blocks + k0 / 4u] = select(none, s0, valid); }
  if (q0 + 1u < len) { scores[(group * len + q0 + 1u) * blocks + k0 / 4u] = select(none, s1, valid); }
  if (q0 + 2u < len) { scores[(group * len + q0 + 2u) * blocks + k0 / 4u] = select(none, s2, valid); }
  if (q0 + 3u < len) { scores[(group * len + q0 + 3u) * blocks + k0 / 4u] = select(none, s3, valid); }`);

// 4 threads share score loads and exp().
const APPLY = header(['quads', 'w', 'h', 'alongFreq'],
  [['scores', 'V'], ['qkv', 'V'], ['dst', 'V', 'read_write']]) + `
const I = ${INNER4}u;
const D = ${DIM_HEAD / 4}u;
const C = ${3 * INNER4 + HEADS / 4}u;
var<workgroup> smTop: array<vec4f, 64>;
var<workgroup> smW: array<vec4f, 256>;
@compute @workgroup_size(4, 16)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let dIdx = lid.x;
  let qy = lid.y;
  let d0 = dIdx * 4u;
  let quad = wid.x * 16u + qy;
  let validQuad = quad < p.quads;
  var len = p.w;
  if (p.alongFreq == 1u) { len = p.h; }
  let blocks = (len + 3u) / 4u;
  let q0 = (quad % blocks) * 4u;
  let group = quad / blocks;
  let head = group % ${HEADS}u;
  let seq = group / ${HEADS}u;
  var base = seq * p.w; var step = 1u;
  if (p.alongFreq == 1u) { base = seq; step = p.w; }
  var row: vec4u;
  if (validQuad) {
    for (var i = 0u; i < 4u; i++) { row[i] = (group * len + min(q0 + i, len - 1u)) * blocks; }
  }
  var top = vec4f(-1e30);
  if (validQuad) {
    for (var b = dIdx; b < blocks; b += 4u) {
      let m = mat4x4f(vec4f(scores[row.x + b]), vec4f(scores[row.y + b]), vec4f(scores[row.z + b]), vec4f(scores[row.w + b]));
      let t = transpose(m);
      top = max(top, max(max(t[0], t[1]), max(t[2], t[3])));
    }
  }
  smTop[qy * 4u + dIdx] = top;
  workgroupBarrier();
  let tBase = qy * 4u;
  top = max(max(smTop[tBase], smTop[tBase + 1u]), max(smTop[tBase + 2u], smTop[tBase + 3u]));
  var total = vec4f(0.0);
  var o0 = M(); var o1 = M(); var o2 = M(); var o3 = M();
  for (var bBase = 0u; bBase < blocks; bBase += 4u) {
    let bLoad = bBase + dIdx;
    if (validQuad && bLoad < blocks) {
      // weights[k][q]
      let e = transpose(mat4x4f(exp(vec4f(scores[row.x + bLoad]) - top.x), exp(vec4f(scores[row.y + bLoad]) - top.y),
                                exp(vec4f(scores[row.z + bLoad]) - top.z), exp(vec4f(scores[row.w + bLoad]) - top.w)));
      for (var i = 0u; i < 4u; i++) {
        let j = bLoad * 4u + i;
        if (j < len) {
          total += e[i];
          smW[(qy * 4u + dIdx) * 4u + i] = e[i];
        } else {
          smW[(qy * 4u + dIdx) * 4u + i] = vec4f(0.0);
        }
      }
    }
    workgroupBarrier();
    if (validQuad) {
      let bkEnd = min(4u, blocks - bBase);
      for (var bk = 0u; bk < bkEnd; bk++) {
        let b = bBase + bk;
        for (var i = 0u; i < 4u; i++) {
          let j = b * 4u + i;
          if (j >= len) { break; }
          let w = V(smW[(qy * 4u + bk) * 4u + i]);
          let value = (base + j * step) * C + 2u * I + head * D + d0;
          let v0 = qkv[value]; let v1 = qkv[value + 1u]; let v2 = qkv[value + 2u]; let v3 = qkv[value + 3u];
          o0 += M(v0 * w.x, v0 * w.y, v0 * w.z, v0 * w.w);
          o1 += M(v1 * w.x, v1 * w.y, v1 * w.z, v1 * w.w);
          o2 += M(v2 * w.x, v2 * w.y, v2 * w.z, v2 * w.w);
          o3 += M(v3 * w.x, v3 * w.y, v3 * w.z, v3 * w.w);
        }
      }
    }
    workgroupBarrier();
  }
  smTop[tBase + dIdx] = total;
  workgroupBarrier();
  if (!validQuad) { return; }
  total = smTop[tBase] + smTop[tBase + 1u] + smTop[tBase + 2u] + smTop[tBase + 3u];
  for (var i = 0u; i < 4u; i++) {
    if (q0 + i >= len) { break; }
    let pos = base + (q0 + i) * step;
    let gates = vec4f(qkv[pos * C + 3u * I + head / 4u]);
    let scale = 8.0 * (0.5 + 0.5 * tanh(0.5 * gates[head % 4u])) / total[i];
    let at = pos * I + head * D + d0;
    dst[at] = V(vec4f(o0[i]) * scale);
    dst[at + 1u] = V(vec4f(o1[i]) * scale);
    dst[at + 2u] = V(vec4f(o2[i]) * scale);
    dst[at + 3u] = V(vec4f(o3[i]) * scale);
  }
}`;

// Orthonormal real DFT along time: real parts, then imaginary.
const DFT = header(['count', 'c', 't', 'k'],
  [['src', 'V'], ['wr', 'f32'], ['wi', 'f32'], ['dst', 'V', 'read_write']]) + main(`
  let c = n % p.c;
  let bin = (n / p.c) % p.k;
  let row = n / (p.c * p.k);
  var re = vec4f(0.0); var im = vec4f(0.0);
  for (var t = 0u; t < p.t; t++) {
    let v = vec4f(src[(row * p.t + t) * p.c + c]);
    re += v * wr[t * p.k + bin];
    im += v * wi[t * p.k + bin];
  }
  let at = (row * p.k + bin) * p.c * 2u;
  dst[at + c] = V(re);
  dst[at + p.c + c] = V(im);`);

const IDFT = header(['count', 'c', 't', 'k'],
  [['src', 'V'], ['wr', 'f32'], ['wi', 'f32'], ['dst', 'V', 'read_write']]) + main(`
  let c = n % p.c;
  let t = (n / p.c) % p.t;
  let row = n / (p.c * p.t);
  var sum = vec4f(0.0);
  for (var bin = 0u; bin < p.k; bin++) {
    let at = (row * p.k + bin) * p.c * 2u;
    sum += vec4f(src[at + c]) * wr[bin * p.t + t] + vec4f(src[at + p.c + c]) * wi[bin * p.t + t];
  }
  dst[n] = V(sum);`);

export const KERNEL_NAMES = () => new Map([[SCORES, 'attention'], [APPLY, 'attention'], [ROPE, 'rope'], [PACK, 'pack'], [DEPTHWISE, 'depthwise'], [LAYERNORM, 'layernorm'],
  [RMSNORM, 'rmsnorm'], [RMSNORM_SG, 'rmsnorm'], [STATS, 'stats'], [TOTAL, 'total'], [GROUPNORM, 'groupnorm'], [GELU, 'gelu'], [ADD, 'add'],
  [ADD_ROWS, 'addrows'], [GLU, 'glu'], [MASK, 'mask'], [DFT, 'dft'], [IDFT, 'idft']]);

export function kernelName(engine, names, row) {
  if (engine.pointwiseShaders.has(row.code)) return 'conv 1x1';
  if (row.code === engine.convShader) return `conv ${row.params[4]}x${row.params[5]}`;
  return names.get(row.code) ?? 'attention';
}

// ---------------------------------------------------------------- runtime

// Limits for one submission, well inside GPU watchdogs.
const SUBMISSION_MS = 400, MAX_BATCH = 160;

export async function createEngine(adapter, frames, weights, index, debug = false, preferredTile = null) {
  const f16 = adapter.features.has('shader-f16');
  const hasSubgroups = adapter.features.has('subgroups');
  const features = f16 ? ['shader-f16'] : [];
  if (hasSubgroups) features.push('subgroups');
  if ((debug === 'profile' || !preferredTile) && adapter.features.has('timestamp-query')) features.push('timestamp-query');
  const device = await adapter.requestDevice({ requiredFeatures: features });
  const bytes = f16 ? 2 : 4; // per value
  const prelude = `${f16 ? 'enable f16;\n' : ''}${hasSubgroups ? 'enable subgroups;\n' : ''}alias F = ${f16 ? 'f16' : 'f32'};
alias V = vec4<F>;
alias M = mat4x4<F>;`;
  device.pushErrorScope('validation');

  let tileConfig = preferredTile && POINTWISE_CONFIGS[preferredTile] ? preferredTile : null;
  let tuneMs = 0;
  if (!tileConfig) {
    const t0 = performance.now();
    tileConfig = await tunePointwise(device, prelude, f16, hasSubgroups);
    tuneMs = Math.round(performance.now() - t0);
  }
  const { nx: tileX, nc: tileC, build: buildPointwise, wg: pointwiseWg } = POINTWISE_CONFIGS[tileConfig];
  const pointwiseShader = buildPointwise(tileX, tileC, 'none');
  const pointwiseGeluShader = buildPointwise(tileX, tileC, 'gelu');
  const pointwiseAddInplaceShader = buildPointwise(tileX, tileC, 'add_inplace');
  const pointwiseAddSrcShader = buildPointwise(tileX, tileC, 'add_src');
  const pointwiseShaders = new Set([pointwiseShader, pointwiseGeluShader, pointwiseAddInplaceShader, pointwiseAddSrcShader]);
  const convTileC = f16 ? 8 : 4;
  const convShader = CONV(2, convTileC);

  let allocated = 0;
  const makeBuffer = (size, usage) => {
    allocated += size;
    return device.createBuffer({ size, usage });
  };
  const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const upload = (data) => {
    const buffer = makeBuffer(Math.max(16, Math.ceil(data.byteLength / 16) * 16), STORAGE);
    device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  };

  // Deflated FP16, or 8-bit levels with per-channel scales and optional outliers.
  weights = await new Response(new Blob([weights]).stream()
    .pipeThrough(new DecompressionStream('deflate-raw'))).arrayBuffer();
  const expand = ([at, count, group, scalesAt, largeAt, large = 0]) => {
    const padded = Math.ceil(count / 8) * 8;
    if (group === undefined) return new Uint16Array(weights, at, padded).slice();
    const levels = new Int8Array(weights, at, count);
    const scales = new Float32Array(weights, scalesAt, (count / group) * 4);
    const values = new Float32Array(padded);
    const scale = (i) => scales[Math.floor(i / group) * 4 + (i % 4)];
    for (let i = 0; i < count; i++) values[i] = levels[i] * scale(i);
    const pairs = new Int32Array(weights, largeAt ?? 0, 2 * large);
    for (let j = 0; j < pairs.length; j += 2) values[pairs[j]] = pairs[j + 1] * scale(pairs[j]);
    return toHalf(values);
  };
  const widen = (h) => {
    const e = (h >> 10) & 31, m = h & 1023, sign = h & 0x8000 ? -1 : 1;
    if (e === 0) return sign * m * 2 ** -24;
    return sign * (1 + m / 1024) * 2 ** (e - 15);
  };
  const QKV_OLD = 5 * INNER4 + HEADS / 4, QKV_NEW = 3 * INNER4 + HEADS / 4;
  const cache = new Map();
  const W = (name) => {
    if (!cache.has(name)) {
      const entry = index[name];
      if (!entry) throw new Error(`missing weight ${name}`);
      let slice = expand(entry);
      // Drop the duplicated q_rot/k_rot blocks.
      if (name.endsWith('.qkv.weight') || name.endsWith('.qkv.bias')) {
        const count = entry[1];
        if (count % QKV_OLD === 0) {
          const per = count / QKV_OLD;
          const pruned = new Uint16Array(Math.ceil((QKV_NEW * per) / 8) * 8);
          const take = [
            [0, INNER4],
            [2 * INNER4, 3 * INNER4],
            [4 * INNER4, QKV_OLD],
          ];
          let dst = 0;
          for (const [s, e] of take) {
            pruned.set(slice.subarray(s * per, e * per), dst);
            dst += (e - s) * per;
          }
          slice = pruned;
        }
      }
      cache.set(name, upload(f16 ? slice : Float32Array.from(slice, widen)));
    }
    return cache.get(name);
  };
  const dummy = upload(new Float32Array(16));
  // Buffers are assigned after recording, from tensor lifetimes.
  const scratch = [];
  const steps = [];
  const alloc = (values) => {
    const item = { size: Math.ceil((values * bytes) / 16) * 16, born: steps.length, died: Infinity };
    scratch.push(item);
    return item;
  };
  const taps = new Map();
  const tap = (name, t) => { if (debug) taps.set(name, t); };
  const release = (...buffers) => {
    if (debug === true) return; // keep every tensor readable
    for (const item of buffers) item.died = steps.length;
  };

  const pipelines = new Map();
  const pipeline = (code) => {
    if (!pipelines.has(code)) {
      const module = device.createShaderModule({ code: prelude + code });
      pipelines.set(code, device.createComputePipeline({ layout: 'auto', compute: { module } }));
    }
    return pipelines.get(code);
  };

  const run = (code, params, buffers, wg) => {
    if (wg) {
      steps.push({ code, params, buffers, x: wg[0], y: wg[1] });
    } else {
      const workgroups = Math.ceil(params[0] / 64);
      const x = Math.min(workgroups, 32768);
      steps.push({ code, params, buffers, x, y: Math.ceil(workgroups / x) });
    }
  };

  // Largest first, into the first buffer free throughout.
  function plan() {
    const slots = [];
    for (const item of [...scratch].sort((a, b) => b.size - a.size)) {
      let slot = slots.find((s) => s.items.every((o) => o.died <= item.born || item.died <= o.born));
      if (!slot) slots.push(slot = { size: item.size, items: [] });
      slot.items.push(item);
    }
    for (const slot of slots) {
      const buffer = makeBuffer(slot.size, STORAGE);
      for (const item of slot.items) item.buffer = buffer;
    }
  }
  const real = (b) => (b instanceof GPUBuffer ? b : b.buffer);

  function bind({ code, params, buffers, x, y }) {
    const pipe = pipeline(code);
    const uniform = makeBuffer(Math.max(16, Math.ceil(params.length / 4) * 16),
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(uniform, 0, new Uint32Array(params));
    const group = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [uniform, ...buffers.map(real)].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    return [pipe, group, x, y, code, params];
  }

  // { buf, h, w, c }, c in blocks of 4 channels.
  const tensor = (h, w, c) => ({ buf: alloc(h * w * c * 4), h, w, c });

  function conv(src, out, weight, bias, o = {}) {
    const { kh = 1, kw = 1, stride = 1, padY = 0, padX = 0, inY = 0, inRows = src.h,
      outY = 0, outStride = 1, phase = 0, crop = 0, outRows = out.h,
      rows = Math.floor((inRows + 2 * padY - kh) / stride) + 1, epilogue = 'none', residual = null } = o;
    const buffers = [src.buf, W(weight), bias ? W(bias) : dummy, out.buf];
    const plain = kh === 1 && kw === 1 && stride === 1 && !padY && !padX && outStride === 1 && !crop;
    if (plain) {
      const positions = Math.min(rows, outRows) * src.w;
      let shader = pointwiseShader;
      if (epilogue === 'gelu') shader = pointwiseGeluShader;
      else if (epilogue === 'add_inplace') shader = pointwiseAddInplaceShader;
      else if (epilogue === 'add_src') {
        shader = pointwiseAddSrcShader;
        buffers.push(residual.buf);
      }
      const across = Math.ceil(positions / tileX), cTiles = Math.ceil(out.c / tileC);
      run(shader, [across * cTiles, positions, src.c, out.c, inY * src.w,
        outY * src.w, bias ? 1 : 0], buffers, pointwiseWg(across, cTiles));
    } else {
      run(convShader, [rows * Math.ceil(src.w / 2) * Math.ceil(out.c / convTileC), src.w, src.c, out.c, kh, kw, stride, padY, padX,
        inY, inRows, outY, outStride, phase, crop, outRows, bias ? 1 : 0], buffers);
    }
    return out;
  }
  const pointwise = (src, channels, name, bias = true, o = {}) =>
    conv(src, tensor(src.h, src.w, channels / 4), `${name}.weight`, bias && `${name}.bias`, o);

  const unary = (code, src, params, extra = [], wg) => {
    const out = tensor(src.h, src.w, src.c);
    run(code, params, [src.buf, ...extra, out.buf], wg);
    return out;
  };
  const rms = (src, gamma) => {
    const pos = src.h * src.w;
    return unary(hasSubgroups ? RMSNORM_SG : RMSNORM, src, [pos, src.c, gamma ? 1 : 0], [gamma ? W(gamma) : dummy], [pos, 1]);
  };
  const gelu = (t, y = 0, rows = t.h) =>
    run(GELU, [rows * t.w * t.c, y * t.w * t.c], [t.buf]);
  const add = (a, b) => {
    const out = tensor(a.h, a.w, a.c);
    run(ADD, [a.h * a.w * a.c], [a.buf, b.buf, out.buf]);
    return out;
  };

  function groupNorm(x, name) {
    const size = x.h * x.w * x.c, parts = Math.ceil(size / 256);
    const partial = makeBuffer(parts * 8, STORAGE), stats = makeBuffer(16, STORAGE);
    run(STATS, [parts, size], [x.buf, partial]);
    run(TOTAL, [1, parts, size], [partial, stats]);
    return unary(GROUPNORM, x, [size, x.c], [stats, W(`${name}.weight`), W(`${name}.bias`)]);
  }

  const tables = new Map();
  const rope = (length) => {
    if (!tables.has(length)) {
      const cos = new Float32Array(length * INNER4 * 4), sin = new Float32Array(cos.length);
      for (let t = 0; t < length; t++) {
        for (let i = 0; i < HEADS * DIM_HEAD; i++) {
          const angle = t / 10000 ** ((2 * Math.floor((i % DIM_HEAD) / 2)) / DIM_HEAD);
          cos[t * INNER4 * 4 + i] = Math.cos(angle);
          sin[t * INNER4 * 4 + i] = Math.sin(angle);
        }
      }
      const pack = (data) => upload(f16 ? toHalf(data) : data);
      tables.set(length, [pack(cos), pack(sin)]);
    }
    return tables.get(length);
  };
  const T = frames, K = T / 2 + 1;
  const dft = (inverse) => {
    const a = new Float32Array(T * K), b = new Float32Array(T * K);
    for (let t = 0; t < T; t++) {
      for (let k = 0; k < K; k++) {
        const angle = (2 * Math.PI * ((t * k) % T)) / T, s = 1 / Math.sqrt(T);
        if (!inverse) {
          a[t * K + k] = Math.cos(angle) * s;
          b[t * K + k] = -Math.sin(angle) * s;
        } else {
          const mult = k === 0 || k === K - 1 ? 1 : 2;
          a[k * T + t] = mult * Math.cos(angle) * s;
          b[k * T + t] = -mult * Math.sin(angle) * s;
        }
      }
    }
    return [upload(a), upload(b)];
  };
  const forward = dft(false), backward = dft(true);

  function transformer(x, name, alongFreq) {
    const norm = rms(x);
    const qkv = pointwise(norm, 4 * (3 * INNER4 + HEADS / 4), `${name}.qkv`);
    release(norm.buf);
    const o = tensor(x.h, x.w, INNER4);
    const length = alongFreq ? x.h : x.w;
    run(ROPE, [x.h * x.w * 2 * INNER4, x.w, alongFreq ? 1 : 0], [qkv.buf, ...rope(length)]);
    const other = alongFreq ? x.w : x.h, axis = alongFreq ? 1 : 0;
    const blocks = Math.ceil(length / 4);
    const quads = blocks * HEADS * other;
    const scores = { buf: alloc(HEADS * other * length * blocks * 4) };
    run(SCORES, [blocks * blocks * HEADS * other, x.w, x.h, axis], [qkv.buf, scores.buf]);
    run(APPLY, [quads, x.w, x.h, axis], [scores.buf, qkv.buf, o.buf], [Math.ceil(quads / 16), 1]);
    release(scores.buf, qkv.buf);
    const y = pointwise(o, x.c * 4, `${name}.to_out`, false, { epilogue: 'add_src', residual: x });
    release(o.buf);
    const n2 = rms(y);
    const up = pointwise(n2, x.c * 16, `${name}.up`, true, { epilogue: 'gelu' });
    release(n2.buf);
    const z = pointwise(up, x.c * 4, `${name}.down`, true, { epilogue: 'add_src', residual: y });
    release(up.buf, y.buf);
    const result = rms(z, `${name}.out_gamma`);
    release(z.buf);
    return result;
  }

  // ---- input: [2048][T][L re, L im, R re, R im] ----
  const hostBytes = FREQ * T * 16; // planar f32
  const hostIn = makeBuffer(hostBytes, STORAGE), hostOut = makeBuffer(hostBytes, STORAGE);
  const spec = tensor(FREQ, T, 1);
  run(PACK, [FREQ * T], [hostIn, spec.buf]);
  let x = pointwise(spec, DIMS[0], 'first_conv', false);
  tap('first_conv', x);

  // ---- encoder ----
  const skips = [];
  for (let level = 0; level < 3; level++) {
    const prefix = `encoder.${level}`, cout = DIMS[level + 1], fr = x.h;
    const edges = [0];
    let cumulative = 0;
    for (let i = 0; i < 4; i++) { cumulative += RATES[i]; edges.push(Math.ceil(fr * cumulative)); }
    edges.push(fr);
    const bands = STRIDES.map((stride, i) => {
      const cur = edges[i + 1] - edges[i], kernel = KERNELS[i];
      const pad = stride === 1 ? kernel - stride : (stride - (cur % stride)) % stride;
      return { stride, kernel, cur, start: edges[i], padY: Math.floor(pad / 2),
        rows: Math.floor((cur + pad - kernel) / stride) + 1 };
    });
    const full = tensor(bands.reduce((s, b) => s + b.rows, 0), T, cout / 4);
    let at = 0;
    bands.forEach((b, i) => {
      const name = `${prefix}.SDlayer.convs.${i}`;
      conv(x, full, `${name}.weight`, `${name}.bias`, { kh: b.kernel, stride: b.stride, padY: b.padY,
        inY: b.start, inRows: b.cur, outY: at, outRows: b.rows, rows: b.rows });
      b.at = at;
      at += b.rows;
    });
    release(x.buf);
    bands.forEach((b, i) => {
      for (let layer = 0; layer < 3; layer++) {
        const name = `${prefix}.conv_modules.${i}.layers.${layer}`;
        const a = tensor(b.rows, T, full.c);
        run(DEPTHWISE, [b.rows * T * full.c, T, full.c, 3, b.at],
          [full.buf, W(`${name}.dw.weight`), W(`${name}.dw.bias`), a.buf]);
        const n = unary(LAYERNORM, a, [b.rows * T, a.c]);
        const h = pointwise(n, cout * 4, `${name}.pw1`, true, { epilogue: 'gelu' });
        conv(h, full, `${name}.pw2.weight`, `${name}.pw2.bias`,
          { rows: b.rows, outY: b.at, outRows: b.rows, epilogue: 'add_inplace' });
        release(a.buf, n.buf, h.buf);
      }
      gelu(full, b.at, b.rows);
    });
    x = conv(full, tensor(full.h, T, cout / 4), `${prefix}.globalconv.weight`,
      `${prefix}.globalconv.bias`, { kh: 3, kw: 3, padY: 1, padX: 1 });
    tap(`${prefix}.full`, full);
    tap(`${prefix}.globalconv`, x);
    skips.push({ full, lengths: bands.map((b) => b.rows), origins: bands.map((b) => b.cur) });
  }

  // ---- dual-path separation network ----
  for (let i = 0; i < 6; i++) {
    const prefix = `separation_net.dp_modules.${i}`;
    for (const [j, layer] of ['freq_layer', 'time_layer'].entries()) {
      const n = groupNorm(x, `${prefix}.norm_layers.${j}`);
      const out = transformer(n, `${prefix}.${layer}`, j === 0);
      const sum = add(x, out);
      release(x.buf, n.buf, out.buf);
      x = sum;
      tap(`${prefix}.${j}`, x);
    }
    const inverse = i % 2 === 1;
    const y = inverse ? tensor(x.h, T, x.c / 2) : tensor(x.h, K, x.c * 2);
    const c = inverse ? y.c : x.c;
    run(inverse ? IDFT : DFT, [x.h * y.w * c, c, T, K],
      [x.buf, ...(inverse ? backward : forward), y.buf]);
    release(x.buf);
    x = y;
    tap(`separation_net.feature_conversion.${i}`, x);
  }

  // ---- vocals decoder ----
  for (let level = 0; level < 3; level++) {
    const prefix = `decoders.vocals.${level}`;
    const { full, lengths, origins } = skips[2 - level];
    const sum = add(x, full);
    release(x.buf, full.buf);
    const fused = conv(sum, tensor(sum.h, T, sum.c * 2), `${prefix}.0.conv.weight`,
      `${prefix}.0.conv.bias`, { kh: 3, kw: 3, padY: 1, padX: 1 });
    release(sum.buf);
    const gated = tensor(fused.h, T, fused.c / 2);
    run(GLU, [gated.h * T * gated.c, gated.c], [fused.buf, gated.buf]);
    release(fused.buf);

    const channels = level === 2 ? 8 : DIMS[2 - level];
    const out = tensor(origins.reduce((s, n) => s + n, 0), T, channels / 4);
    let inY = 0, outY = 0;
    STRIDES.forEach((stride, i) => {
      const kernel = KERNELS[i], rows = lengths[i], top = Math.floor((kernel - 1) / 2);
      const crop = Math.floor(Math.abs(origins[i] - rows * stride) / 2);
      for (let phase = 0; phase < stride; phase++) {
        const name = `${prefix}.1.up_convs.${i}`;
        conv(gated, out, `${name}.weight.${phase}`, `${name}.bias.${phase}`, { kh: kernel,
          padY: top, inY, inRows: rows, rows, outY, outStride: stride, phase, crop,
          outRows: origins[i] });
      }
      inY += rows;
      outY += origins[i];
    });
    release(gated.buf);
    x = out;
    tap(`decoders.vocals.${level}`, x);
  }

  run(MASK, [FREQ * T], [x.buf, spec.buf, hostOut]);

  plan();
  const commands = steps.map(bind);
  let batch = 0; // steps per submission, found by the first run
  const staging = makeBuffer(hostBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
  const error = await device.popErrorScope();
  if (error) throw new Error(error.message);

  return {
    allocated,
    tileConfig,
    tuneMs,
    taps,
    convShader,
    pointwiseShader,
    pointwiseShaders,
    destroy: () => device.destroy(),
    // GPU ms per dispatch.
    async profile() {
      const n = commands.length;
      const set = device.createQuerySet({ type: 'timestamp', count: 2 * n });
      const resolve = device.createBuffer({ size: 16 * n, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      const copy = device.createBuffer({ size: 16 * n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const encoder = device.createCommandEncoder();
      commands.forEach(([pipe, group, x, y], i) => {
        const pass = encoder.beginComputePass({ timestampWrites: { querySet: set, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
        pass.setPipeline(pipe);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(x, y);
        pass.end();
      });
      encoder.resolveQuerySet(set, 0, 2 * n, resolve, 0);
      encoder.copyBufferToBuffer(resolve, 0, copy, 0, 16 * n);
      device.queue.submit([encoder.finish()]);
      await copy.mapAsync(GPUMapMode.READ);
      const t = new BigUint64Array(copy.getMappedRange());
      return commands.map((c, i) => ({ code: c[4], params: c[5], ms: Number(t[2 * i + 1] - t[2 * i]) / 1e6 }));
    },
    async read(t) {
      const n = t.h * t.w * t.c * 4 * bytes;
      const copy = makeBuffer(n, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(real(t.buf), 0, copy, 0, n);
      device.queue.submit([encoder.finish()]);
      await copy.mapAsync(GPUMapMode.READ);
      const data = copy.getMappedRange();
      return f16 ? Float32Array.from(new Uint16Array(data), widen) : new Float32Array(data.slice(0));
    },
    steps: commands.length,
    get batch() { return batch; },
    // [4][2048][T] in and out. Submits before the first await, so the caller can prepare the next chunk.
    async run(input) {
      device.queue.writeBuffer(hostIn, 0, input);
      // Watchdogs reset the device after about 2 s, so the first run finds how many steps fit.
      const timing = !batch;
      let size = batch || 8, slowest = 0; // ms per step
      for (let start = 0, end; start < commands.length; start = end) {
        end = Math.min(start + size, commands.length);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        for (const [pipe, group, x, y] of commands.slice(start, end)) {
          pass.setPipeline(pipe);
          pass.setBindGroup(0, group);
          pass.dispatchWorkgroups(x, y);
        }
        pass.end();
        if (end === commands.length) encoder.copyBufferToBuffer(hostOut, 0, staging, 0, hostBytes);
        const submitted = performance.now();
        device.queue.submit([encoder.finish()]);
        if (!timing) continue;
        await device.queue.onSubmittedWorkDone();
        const ms = performance.now() - submitted;
        // Too few steps to judge by.
        if (end - start >= 8) slowest = Math.max(slowest, ms / (end - start));
        if (ms < SUBMISSION_MS / 4) size = Math.min(size * 2, MAX_BATCH);
        else if (ms > SUBMISSION_MS) size = Math.max(size >> 1, 4);
      }
      if (timing) batch = Math.max(4, Math.min(MAX_BATCH, Math.floor(SUBMISSION_MS / slowest)));
      await staging.mapAsync(GPUMapMode.READ);
      const out = new Float32Array(staging.getMappedRange().slice(0));
      staging.unmap();
      return out;
    },
  };
}

const scratchFloat = new Float32Array(1), scratchBits = new Uint32Array(scratchFloat.buffer);

// Float16Array is not available everywhere.
function toHalf(values) {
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
