// In-place Gaussian blur of an ImageData, extending its edges.
export function blur({ data, width, height }, sigma) {
  const reach = Math.ceil(3 * sigma);
  const kernel = Array.from({ length: 2 * reach + 1 }, (_, i) => Math.exp(-((i - reach) ** 2) / (2 * sigma ** 2)));
  const total = kernel.reduce((sum, weight) => sum + weight, 0);
  const pass = (from, to, count, step, lines, stride) => {
    for (let line = 0; line < lines; line++) {
      for (let i = 0; i < count; i++) {
        for (let c = 0; c < 4; c++) {
          let sum = 0;
          for (let k = -reach; k <= reach; k++) {
            const at = Math.min(count - 1, Math.max(0, i + k));
            sum += kernel[k + reach] * from[4 * (line * stride + at * step) + c];
          }
          to[4 * (line * stride + i * step) + c] = sum / total;
        }
      }
    }
  };
  const across = new Float32Array(data.length);
  pass(data, across, width, 1, height, width);
  pass(across, data, height, width, width, 1);
}
