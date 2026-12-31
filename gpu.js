// Shared by the two networks.

// Firefox for iOS is WebKit, and names itself FxiOS.
const FIREFOX = /\bFirefox\//.test(navigator.userAgent);

/**
 * Resolves as `promise` does, which waits for the GPU. Firefox only looks for finished work every 100 ms, or when more is
 * submitted, so there it gets empty submissions meanwhile.
 */
export async function finished(device, promise) {
  if (!FIREFOX) return promise;
  let waiting = true;
  const stop = () => { waiting = false; };
  promise.then(stop, stop);
  while (waiting) {
    await new Promise((resolve) => { setTimeout(resolve, 4); });
    if (waiting) device.queue.submit([]);
  }
  return promise;
}
