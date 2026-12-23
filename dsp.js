// STFT/iSTFT matching StemSplit's STFTProcessor.swift.
export const NFFT = 4096;
export const HOP = 1024;
export const NFREQ = NFFT / 2;
const PAD = NFFT - HOP;

const hann = Float32Array.from({ length: NFFT }, (_, k) =>
  0.5 * (1 - Math.cos((2 * Math.PI * (k + 1)) / (NFFT + 1))));

const cos = new Float32Array(NFFT);
const sin = new Float32Array(NFFT);
for (let i = 0; i < NFFT; i++) {
  cos[i] = Math.cos((2 * Math.PI * i) / NFFT);
  sin[i] = Math.sin((2 * Math.PI * i) / NFFT);
}
// Digit reversal for the radix-4 FFT.
const rev4 = new Uint16Array(NFFT);
for (let i = 0; i < NFFT; i++) {
  let x = i, r = 0;
  for (let s = 0; s < 6; s++) { r = (r << 2) | (x & 3); x >>= 2; }
  rev4[i] = r;
}

const fftRe = new Float32Array(NFFT);
const fftIm = new Float32Array(NFFT);

// In-place and unscaled; sign is -1 forward, +1 inverse.
function fft(re, im, sign) {
  for (let i = 0; i < NFFT; i++) {
    const j = rev4[i];
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 4; len <= NFFT; len <<= 2) {
    const q = len >> 2, step = NFFT / len;
    for (let i = 0; i < NFFT; i += len) {
      for (let k = 0; k < q; k++) {
        const idx1 = k * step, idx2 = idx1 + idx1, idx3 = idx2 + idx1;
        const i0 = i + k, i1 = i0 + q, i2 = i1 + q, i3 = i2 + q;
        const x0r = re[i0], x0i = im[i0];
        const w1r = cos[idx1], w1i = sign * sin[idx1];
        const x1r = re[i1] * w1r - im[i1] * w1i, x1i = re[i1] * w1i + im[i1] * w1r;
        const w2r = cos[idx2], w2i = sign * sin[idx2];
        const x2r = re[i2] * w2r - im[i2] * w2i, x2i = re[i2] * w2i + im[i2] * w2r;
        const w3r = cos[idx3], w3i = sign * sin[idx3];
        const x3r = re[i3] * w3r - im[i3] * w3i, x3i = re[i3] * w3i + im[i3] * w3r;
        const t0r = x0r + x2r, t0i = x0i + x2i;
        const t1r = x0r - x2r, t1i = x0i - x2i;
        const t2r = x1r + x3r, t2i = x1i + x3i;
        const t3r = x1r - x3r, t3i = x1i - x3i;
        re[i0] = t0r + t2r; im[i0] = t0i + t2i;
        re[i1] = t1r - sign * t3i; im[i1] = t1i + sign * t3r;
        re[i2] = t0r - t2r; im[i2] = t0i - t2i;
        re[i3] = t1r + sign * t3i; im[i3] = t1i - sign * t3r;
      }
    }
  }
}

// Left is the real part and right the imaginary, so one FFT does both.

// Returns [4, 2048, frames]: L re, L im, R re, R im.
export function stft(left, right, frames) {
  const plane = NFREQ * frames;
  const out = new Float32Array(4 * plane);
  const re = fftRe, im = fftIm;
  const leftLen = left.length, rightLen = right.length;
  for (let t = 0; t < frames; t++) {
    const start = t * HOP - PAD;
    for (let k = 0; k < NFFT; k++) {
      const n = start + k;
      re[k] = n >= 0 && n < leftLen ? left[n] * hann[k] : 0;
      im[k] = n >= 0 && n < rightLen ? right[n] * hann[k] : 0;
    }
    fft(re, im, -1);
    for (let f = 0; f < NFREQ; f++) {
      const g = (NFFT - f) % NFFT, i = f * frames + t;
      out[i] = (re[f] + re[g]) * 0.5;
      out[plane + i] = (im[f] - im[g]) * 0.5;
      out[2 * plane + i] = (im[f] + im[g]) * 0.5;
      out[3 * plane + i] = (re[g] - re[f]) * 0.5;
    }
  }
  return out;
}

export function istft(spec, frames, length) {
  const plane = NFREQ * frames;
  const total = (frames - 1) * HOP + NFFT;
  const left = new Float32Array(total), right = new Float32Array(total), env = new Float32Array(total);
  const re = fftRe, im = fftIm;
  const invN = 1 / NFFT;
  for (let t = 0; t < frames; t++) {
    re[0] = spec[t]; im[0] = spec[2 * plane + t];
    re[NFREQ] = 0; im[NFREQ] = 0;
    for (let f = 1; f < NFREQ; f++) {
      const i = f * frames + t;
      const lr = spec[i], li = spec[plane + i];
      const rr = spec[2 * plane + i], ri = spec[3 * plane + i];
      re[f] = lr - ri; im[f] = li + rr;
      re[NFFT - f] = lr + ri; im[NFFT - f] = rr - li;
    }
    fft(re, im, 1);
    const base = t * HOP;
    for (let k = 0; k < NFFT; k++) {
      const n = base + k, hk = hann[k], s = hk * invN;
      left[n] += re[k] * s;
      right[n] += im[k] * s;
      env[n] += hk * hk;
    }
  }
  const outL = new Float32Array(length), outR = new Float32Array(length);
  for (let n = 0; n < length; n++) {
    const inv = 1 / env[PAD + n];
    outL[n] = left[PAD + n] * inv;
    outR[n] = right[PAD + n] * inv;
  }
  return [outL, outR];
}
