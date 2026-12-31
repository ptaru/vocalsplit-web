// Network first; the saved copies are only for offline.
const CACHE = 'vocalsplit-page';
// What the page needs to start. The rest is saved when used.
const FILES = ['./', 'style.css', 'manifest.webmanifest', 'icons/180.png', 'icons/192.png',
  'align.js', 'app.js', 'audio.js', 'bar.js', 'blur.js', 'dsp.js', 'engine.js', 'export.js', 'gpu.js', 'guide.js', 'held.js',
  'karaoke.js', 'letters.js', 'lrclib.js', 'lyrics.js', 'tags.js', 'unpack.js', 'voices.js', 'weights.js', 'words.js', 'wordsync.js',
  'worker.js'];

// Cloudflare redirects about.html to about, and browsers refuse saved redirects.
const key = (url) => url.replace(/\.html(?=$|\?)/, '');
const save = async (url, response) => {
  const { status, headers } = response;
  const copy = response.redirected ? new Response(response.body, { status, headers }) : response;
  await (await caches.open(CACHE)).put(key(url), copy);
};

addEventListener('install', (event) => {
  skipWaiting();
  event.waitUntil(Promise.all(FILES.map(async (file) => {
    const response = await fetch(file);
    if (response.status !== 200) throw new Error(`${file}: HTTP ${response.status}`);
    await save(new URL(file, location.href).href, response);
  })));
});
addEventListener('activate', (event) => event.waitUntil(clients.claim()));

addEventListener('fetch', (event) => {
  const { request } = event;
  const url = new URL(request.url);
  // worker.js caches the weights.
  if (request.method !== 'GET' || url.origin !== location.origin || /\.(weightpack|wav)$/.test(url.pathname)) return;
  const answer = fetch(request);
  event.waitUntil(answer.then(async (response) => {
    const copy = response.status === 200 && response.clone();
    if (copy) await save(request.url, copy);
  }).catch(() => {}));
  event.respondWith(answer.catch(async (error) => {
    const saved = await caches.match(key(request.url), { cacheName: CACHE, ignoreSearch: true });
    if (saved) return saved;
    throw error;
  }));
});
