import { createPlayer } from './audio.js';
import { exportStem } from './export.js';
import { createBar } from './bar.js';
import { blur } from './blur.js';
import { createKaraoke } from './karaoke.js';
import { createGuide } from './guide.js';
import { embeddedLyrics, findLyrics, parse } from './lrclib.js';
import { createLyrics } from './lyrics.js';
import { readTags } from './tags.js';
import { createWordSync } from './words.js';

const SKIP = 10;
// Unbreakable spaces keep each sentence whole when they wrap.
const note = () => ['Audio processed on-device.', ...(findsLyrics ? ['Lyrics found on LRCLIB by title and artist.'] : [])]
  .map((sentence) => sentence.replaceAll(' ', '\u00a0').replaceAll('-', '-\u2060')).join(' ');
const $ = (id) => document.getElementById(id);
const stems = document.querySelectorAll('#menu [data-stem]');

let coverURL = null;
let shown = { blob: null, picture: $('placeholder'), scene: document.querySelector('.scene') };
const placeholder = $('placeholder').cloneNode(true);
let scrubTime = null;
let loading = false;
let generation = 0;
let opening = null; // AbortController of the song
let lookup = null; // AbortController of its lyrics search
let song = null; // what to look up lyrics by, and whether untimed ones are showing; null for an example
let findsLyrics = true;
let artworkPreferred = false;
let autoplay = true;
let unsupported = false;
let example = false; // whether an example is open

const clock = (seconds) => {
  const s = Math.floor(seconds);
  const tail = `${String(s % 60).padStart(2, '0')}`;
  return s < 3600 ? `${Math.floor(s / 60)}:${tail}`
    : `${Math.floor(s / 3600)}:${String(Math.floor(s / 60) % 60).padStart(2, '0')}:${tail}`;
};

const player = createPlayer({ update: render, ended: render });

// With karaoke on, the playhead stays within what is separated.
const limit = (time) => {
  const { ready, duration, error } = player.state;
  const bounded = karaoke.active && !error && !(duration > 0 && ready >= duration - 0.01);
  return bounded ? Math.min(time, Math.max(ready - 0.5, 0)) : time;
};
const seek = (time) => player.seek(limit(time));

const karaoke = createKaraoke($('karaoke'), {
  isReady: () => {
    const { ready, duration, error } = player.state;
    return !error && duration > 0 && ready >= Math.min(duration, player.time + 1) - 0.01;
  },
  progress: () => Math.min(1, player.state.ready / (player.time + 1 || 1)),
  setGain: (gain) => { player.vocalGain = gain; },
  activate: () => {
    player.unlock();
    // Goes back to the separated part if ahead of it.
    if (player.state.ready > 0 && player.time > player.state.ready) seek(player.time);
  },
});

const timeline = createBar($('timeline'), {
  step: 5,
  text: clock,
  change: (value) => {
    scrubTime = limit(value);
    renderTime();
    return scrubTime;
  },
  end: () => {
    if (scrubTime !== null) player.seek(scrubTime);
    scrubTime = null;
  },
  speed: (name) => { $('speed').textContent = name; },
});

const guide = createGuide({ open: $('note-open'), karaoke: $('note-karaoke'), slow: $('note-slow'),
  export: $('note-export'), about: $('note-about') }, () => renderGuide());
const exportable = () => !stems[0].disabled;
const renderGuide = () => {
  // Opening the menu shows the stems, so the note is done.
  if ((exportable() || guide.shown('export')) && !$('menu').hidden) guide.finish('export');
  guide.update({
    empty: empty(),
    loaded: player.loaded,
    karaoke: karaoke.active,
    slow: player.state.slow,
    separated: exportable(),
    playing: player.playing,
    failed: unsupported || !!player.state.error,
  });
};

const lyrics = createLyrics($('lyrics'), { seek });
const LEAD = 0.15; // seconds that words light up before they are heard, chosen by a blind listening test
const showLyricsAt = (time) => lyrics.update(time - player.lag + LEAD);

let wordSpeed = 0; // times real time; 0 until known
const wordSync = createWordSync((line, words, alone) => lyrics.time(line, words, alone), (speed) => {
  wordSpeed = speed;
  render();
}, (lines, words, complete) => {
  // Lyrics that had no timestamps, or wrong ones. Without, lines are placed from the start of the song on, so further in they would come
  // too late and be wrong too often.
  if (!complete && player.time > OPENING + 2 * (performance.now() - syncedAt) / 1000) return;
  const isMoved = lyrics.move(lines);
  // The current line comes first, as breaks open up around it.
  if (!isMoved) {
    onScreen = lines;
    lyrics.set(lines);
  }
  showLyricsAt(player.time);
  words.forEach((line, i) => { if (line) lyrics.time(i, line); });
  showLyricsAt(player.time);
  if (isMoved) return;
  lyrics.show();
  addSpellings(lines);
});
const OPENING = 10; // seconds into a song that count as its start
let syncedAt = 0; // when word sync was last started, in ms
let onScreen = null; // the lines given to `lyrics`
let heard = null; // segments given to word sync; null while it is off
async function syncWords(lines) {
  heard = null;
  wordSpeed = 0;
  wordSync.stop();
  if (!lines?.length || !player.loaded) return;
  const current = generation;
  if (await wordSync.start(lines, player.length) && current === generation) {
    heard = 0;
    syncedAt = performance.now();
    listen();
  }
}
function listen() {
  const { segments, state } = player;
  // A GPU that only just keeps up finishes separating first.
  if (heard === null || (state.speed < 3 && state.ready < state.duration - 0.01)) return;
  for (; heard < segments.length; heard++) {
    const { buffer } = segments[heard];
    wordSync.add(buffer.getChannelData(0), buffer.getChannelData(1));
  }
}

function placeArt() {
  const art = $('art');
  const small = document.body.classList.contains('lyrics-shown');
  let translate = '', transform = '';
  if (small) {
    const stage = $('stage').getBoundingClientRect(), row = $('heading').getBoundingClientRect();
    const side = parseFloat(getComputedStyle(art).getPropertyValue('--thumbnail'));
    const x = row.left + side / 2 - (stage.left + art.offsetLeft + art.offsetWidth / 2);
    const y = row.top + row.height / 2 - (stage.top + art.offsetTop + art.offsetHeight / 2);
    translate = `${x}px ${y}px`;
    transform = `scale(${side / art.offsetWidth})`;
  }
  Object.assign(art.style, { translate, transform });
}
const artPlacer = new ResizeObserver(placeArt);
artPlacer.observe($('stage'));
artPlacer.observe($('controls')); // a message in it moves the heading

function showLyrics() {
  const shown = document.body.classList.contains('has-lyrics') && !artworkPreferred;
  document.body.classList.toggle('lyrics-shown', shown);
  renderArt();
  placeArt();
  if (shown) lyrics.show();
}

const empty = () => !player.loaded && !loading;
function renderArt() {
  const { classList } = document.body;
  $('art').disabled = !empty() && !classList.contains('has-lyrics');
  $('art').setAttribute('aria-label', empty() ? 'Open a song'
    : classList.contains('lyrics-shown') ? 'Show artwork' : 'Show lyrics');
}

function setLyrics(lines) {
  document.body.classList.toggle('has-lyrics', lines !== null);
  document.body.classList.remove('can-romanise');
  onScreen = lines;
  lyrics.set(lines);
  showLyricsAt(player.time);
  showLyrics();
  if (lines) addSpellings(lines);
  syncWords(lines);
}

// Those in the file show even if finding lyrics is off.
async function addLyrics() {
  lookup?.abort();
  lookup = new AbortController();
  const { signal } = lookup, { tags, name, length } = song;
  const show = (lines) => {
    const isUntimed = lines !== null && lines[0].time === null;
    // Untimed ones can be on screen already.
    if (signal.aborted || (song.untimed && (isUntimed || !lines))) return;
    song.untimed = isUntimed;
    setLyrics(lines);
  };
  show(await (findsLyrics ? findLyrics(tags, name, length, signal, show)
    : length.then(() => embeddedLyrics(tags), () => null))); // word sync needs the song
}

// Indian scripts, Korean, Chinese, Cyrillic and Greek.
const FOREIGN = /[\u0900-\u0D7F\uAC00-\uD7A3\p{Script=Han}\p{Script=Cyrillic}\p{Script=Greek}]/u;

async function addSpellings(lines) {
  const texts = lines.map(({ text }) => text);
  if (!texts.some((text) => FOREIGN.test(text))) return;
  const spellings = await import('./romanise.js').then(({ romanise }) => romanise(texts)).catch(() => null);
  if (!spellings || lines !== onScreen) return;
  lyrics.romanise(spellings);
  document.body.classList.add('can-romanise');
  lyrics.show();
}

function renderTime() {
  const { duration } = player.state;
  const time = scrubTime ?? player.time;
  if (!timeline.active) timeline.set(time, duration);
  showLyricsAt(time);
  $('elapsed').textContent = clock(time);
  $('remaining').textContent = `−${clock(Math.max(0, duration - time))}`;
}

function render() {
  const { duration, ready, status, error } = player.state;
  document.body.classList.toggle('playing', player.playing);
  document.body.classList.toggle('empty', empty());
  renderArt();
  $('play').setAttribute('aria-label', player.playing ? 'Pause' : 'Play');
  for (const id of ['play', 'back', 'forward']) $(id).disabled = !player.loaded;
  $('karaoke').classList.toggle('disabled', !player.loaded || unsupported || !!error);
  $('unsupported').hidden = !unsupported || !empty();
  $('silent').hidden = !player.state.silent;
  $('timeline').classList.toggle('disabled', !player.loaded);
  timeline.setReady(duration ? Math.min(1, ready / duration) : 0);
  if (error && karaoke.active) karaoke.reset();
  for (const button of stems) button.disabled = !!error || !(duration > 0 && ready >= duration - 0.01);
  $('status').textContent = error ? `Karaoke unavailable: ${error}`
    : loading ? (example ? 'Loading the example…' : 'Decoding…')
    : !player.loaded ? note()
    : status + (wordSpeed ? ` · word sync ${wordSpeed.toFixed(wordSpeed < 10 ? 1 : 0)}×` : '');
  $('credit').hidden = !example || loading || !!error;
  // Beside an error, "what?" would seem to be about it.
  const link = $('about').firstElementChild, words = error ? 'how it works' : 'what?';
  if (link.textContent !== words) link.textContent = words;
  karaoke.refresh();
  renderTime();
  renderGuide();
  listen();
}

function frame() {
  if (player.playing || karaoke.active) {
    karaoke.refresh();
    renderTime();
    renderGuide();
  }
  requestAnimationFrame(frame);
}

// `known`: an example's tags and lyrics.
async function open(file, known = null) {
  const current = ++generation;
  player.unload();
  karaoke.reset();
  opening?.abort();
  lookup?.abort();
  song = null;
  setLyrics(null);
  timeline.cancel();
  scrubTime = null;
  loading = true;
  example = known !== null;

  const name = file.name.replace(/\.[^.]+$/, '');
  $('name').textContent = file.name;
  fitName();
  $('format').textContent = file.name.includes('.') ? file.name.split('.').pop().toUpperCase() : '';
  render();

  // The last song's title and cover stay up until the tags are read.
  const data = file.arrayBuffer();
  data.catch(() => {}); // awaited below
  const lines = known?.lyrics();
  const tags = known ?? await readTags(file);
  if (current !== generation) return;
  $('title').textContent = tags.title || name;
  $('details').textContent = [tags.artist, tags.album].filter(Boolean).join(' · ');
  showCover(known ? known.cover() : tags.cover, tags, name);

  opening = new AbortController();
  const { signal } = opening;
  try {
    const length = data.then((bytes) => {
      signal.throwIfAborted();
      return player.load(bytes);
    });
    if (!known) {
      song = { tags, name, length, untimed: false };
      addLyrics();
    }
    await length;
    if (current !== generation) return;
    loading = false;
    if (known) player.seek(known.start);
    if (autoplay && (!known?.linked || player.allowed)) player.play();
    render();
    if (!known) return;
    const found = await lines;
    if (current === generation) setLyrics(found);
  } catch {
    if (current !== generation) return;
    opening.abort();
    lookup?.abort();
    song = null;
    loading = false;
    render();
    $('status').textContent = known ? 'The example could not be loaded.'
      : 'This browser could not decode that file.';
  }
}

// Starts on the bar before the singing.
const DISCIPLINE = { title: 'Discipline', audio: 'discipline.opus', art: 'cover.jpg', words: 'discipline.lrc', start: 19.7 };
const ECHOPLEX = { title: 'Echoplex', audio: 'echoplex.opus', art: 'echoplex.jpg', words: 'echoplex.lrc', start: 0 };

// `linked`: opened by a link, so sound may need a tap first.
function openExample({ title, audio, art, words, start }, linked = false) {
  player.unlock();
  const get = async (path) => {
    const response = await fetch(`example/${path}`);
    if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
    return response;
  };
  open({
    name: `${title}.opus`,
    arrayBuffer: async () => (await get(audio)).arrayBuffer(),
  }, {
    title,
    artist: 'Nine Inch Nails',
    album: 'The Slip',
    start,
    linked,
    cover: () => get(art).then((response) => response.blob()).catch(() => null),
    lyrics: () => get(words).then((response) => response.text()).then(parse).catch(() => null),
  });
}

async function showCover(cover, tags, name) {
  const current = generation;
  let blob = await cover ?? null;
  let url = blob && URL.createObjectURL(blob);
  let picture = Object.assign(new Image(), { alt: '', className: 'picture' });
  if (blob) {
    picture.src = url;
    await picture.decode().catch(() => {
      URL.revokeObjectURL(url);
      blob = url = null;
    });
  }
  const scene = await createScene(blob);
  if (current !== generation) {
    if (url) URL.revokeObjectURL(url);
    return;
  }
  if (!blob) picture = placeholder.cloneNode(true);
  if (coverURL) URL.revokeObjectURL(coverURL);
  coverURL = url;
  if (blob || shown.blob) {
    fade(shown.picture, picture);
    fade(shown.scene, scene.element);
    shown = { blob, picture, scene: scene.element };
    setEdges(scene.top, scene.bottom);
  }
  if ('mediaSession' in navigator) {
    navigator.mediaSession.metadata = new MediaMetadata({
      title: tags.title || name, artist: tags.artist ?? '', album: tags.album ?? '',
      artwork: coverURL ? [{ src: coverURL }] : [],
    });
  }
}

// The new one goes underneath, so the page never shows through.
function fade(from, to) {
  from.before(to);
  from.animate({ opacity: [1, 0] }, { duration: 460, easing: 'ease-in-out', fill: 'forwards' })
    .finished.then(() => from.remove());
}

// Blurred once, small: iPhone Safari can redraw a CSS blur every frame, at 3/4 s each.
async function createScene(blob) {
  const element = Object.assign(document.createElement('div'), { className: 'scene' });
  const bitmap = blob && await createImageBitmap(blob, { resizeWidth: 64, resizeQuality: 'high' }).catch(() => null);
  if (!bitmap) return { element };
  const { width, height } = bitmap;
  const canvas = Object.assign(document.createElement('canvas'), { width, height });
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0);
  const image = context.getImageData(0, 0, width, height);
  const { data } = image;
  const average = [0, 1, 2].map((c) =>
    data.reduce((sum, v, i) => sum + (i % 4 === c ? v : 0), 0) / (data.length / 4));
  // Matches the gradient over the cover.
  const shaded = (shade) => `rgb(${average.map((v) => Math.round(v * shade)).join(', ')})`;
  const top = shaded(0.55), bottom = shaded(0.26);
  blur(image, 0.07 * Math.min(width, height));
  context.putImageData(image, 0, 0);
  element.append(canvas);
  element.style.setProperty('--top', top);
  element.style.setProperty('--bottom', bottom);
  return { element, top, bottom };
}

// Without arguments, restores the defaults.
function setEdges(top = '', bottom = '') {
  const root = document.documentElement;
  root.style.setProperty('--top', top);
  root.style.setProperty('--bottom', bottom);
  document.body.style.backgroundColor = top;
  // Safari samples a bar's colour at load, and when a fixed strip is added on that edge.
  for (const old of document.querySelectorAll('.edge')) old.remove();
  for (const side of ['top', 'bottom']) {
    const strip = document.createElement('div');
    strip.className = 'edge';
    strip.style[side] = '0';
    strip.style.background = `var(--${side})`;
    document.body.append(strip);
  }
}

// Marks the link if it wrapped to its own line.
function placeAbout() {
  const about = $('about');
  about.classList.remove('wrapped');
  const line = [...$('status').getClientRects()].at(-1), link = about.firstElementChild.getClientRects()[0];
  about.classList.toggle('wrapped', !!line && !!link && link.top >= line.bottom - 1);
}
new MutationObserver(placeAbout).observe($('status'), { childList: true });
new ResizeObserver(placeAbout).observe($('footer'));

const toggle = () => (player.playing ? player.pause() : player.play());
$('play').onclick = toggle;
$('back').onclick = () => seek(player.time - SKIP);
$('forward').onclick = () => seek(player.time + SKIP);
$('art').onclick = () => {
  if (empty()) return choose();
  artworkPreferred = !artworkPreferred;
  showLyrics();
};
// Safari cuts off the end of the name's capsule unless it is a whole number of pixels wide.
function fitName() {
  const capsule = $('file-name');
  capsule.style.width = '';
  capsule.style.width = `${Math.ceil(capsule.getBoundingClientRect().width)}px`;
}
fitName();
addEventListener('resize', fitName);
function showMenu(open) {
  // Measured each time, as the font size can change.
  const items = $('menu').querySelector('.items');
  $('menu').style.setProperty('--width', `${items.offsetWidth}px`);
  $('menu').style.setProperty('--height', `${items.offsetHeight}px`);
  $('menu').hidden = !open;
  $('more').setAttribute('aria-expanded', open);
  renderGuide();
}
$('more').onclick = () => showMenu($('menu').hidden);
addEventListener('pointerdown', (event) => {
  if (!event.target.closest('#more-slot')) showMenu(false);
});
for (const button of stems) {
  button.onclick = () => {
    showMenu(false);
    const { stem, name } = button.dataset;
    exportStem(player.stem(stem), `${$('title').textContent} (${name})`).catch((error) => {
      console.warn('Could not export', error);
      $('status').textContent = `Could not export the ${stem}.`;
    });
  };
}
function setAutoplay(on) {
  autoplay = on;
  $('autoplay').setAttribute('aria-checked', on);
}
$('autoplay').onclick = () => {
  setAutoplay(!autoplay);
  try {
    localStorage.setItem('autoplay', autoplay);
  } catch {}
};
try {
  setAutoplay(localStorage.getItem('autoplay') !== 'false');
} catch {}
function setFindsLyrics(on) {
  findsLyrics = on;
  $('find-lyrics').setAttribute('aria-checked', on);
}
$('find-lyrics').onclick = () => {
  setFindsLyrics(!findsLyrics);
  if (!findsLyrics) lookup?.abort();
  if (song && (!document.body.classList.contains('has-lyrics') || (findsLyrics && song.untimed))) addLyrics();
  render();
  try {
    localStorage.setItem('find-lyrics', findsLyrics);
  } catch {}
};
try {
  setFindsLyrics(localStorage.getItem('find-lyrics') !== 'false');
} catch {}
function setRomanised(on) {
  $('romanise').setAttribute('aria-pressed', on);
  lyrics.showRomanised(on);
}
$('romanise').onclick = () => {
  const on = $('romanise').getAttribute('aria-pressed') !== 'true';
  setRomanised(on);
  try {
    localStorage.setItem('romanise', on);
  } catch {}
};
try {
  setRomanised(localStorage.getItem('romanise') === 'true');
} catch {}
async function choose() {
  player.unlock();
  // Chrome on Android asks for the microphone if a file input takes audio. This picker does not.
  if (window.showOpenFilePicker && /Android/.test(navigator.userAgent)) {
    try {
      const [handle] = await showOpenFilePicker({
        types: [{ description: 'Songs', accept: { 'audio/*': $('file').accept.split(',') } }],
      });
      return open(await handle.getFile());
    } catch (error) {
      if (error.name === 'AbortError') return;
    }
  }
  $('file').click();
}
// The installed app has no tabs, so it uses a sheet.
$('about').onclick = (event) => {
  guide.finish('about');
  if (!matchMedia('(display-mode: standalone)').matches) return;
  event.preventDefault();
  $('sheet').querySelector('iframe').src = 'about.html';
  $('sheet').showModal();
};
$('sheet').querySelector('button').onclick = () => $('sheet').close();
$('open').onclick = choose;
$('example').onclick = () => openExample(DISCIPLINE);
$('titles').onclick = () => {
  if (empty()) choose();
};
$('file').onchange = () => {
  const [file] = $('file').files;
  $('file').value = '';
  if (file) open(file);
};
// Cancelling touchend stops Safari's double-tap zoom but also the click, so click here.
let touched = { x: 0, y: 0 };
document.addEventListener('touchstart', (event) => {
  const { clientX: x, clientY: y } = event.touches[0];
  touched = { x, y };
}, { passive: true });
document.addEventListener('touchend', (event) => {
  const { clientX, clientY } = event.changedTouches[0];
  if (event.target.closest('#lyrics') && Math.hypot(clientX - touched.x, clientY - touched.y) > 10) return;
  event.preventDefault();
  const button = event.target.closest('button, a, .empty #titles');
  // Not if the finger slid off.
  if (button?.contains(document.elementFromPoint(clientX, clientY))) button.click();
}, { passive: false });
addEventListener('dragover', (event) => event.preventDefault());
addEventListener('drop', (event) => {
  event.preventDefault();
  const [file] = event.dataTransfer.files;
  if (file) open(file);
});
addEventListener('keydown', (event) => {
  if (event.code === 'Space' && !event.target.closest('button, [role=slider]') && player.loaded) {
    event.preventDefault();
    toggle();
  }
});
if ('mediaSession' in navigator) {
  for (const [action, handler] of [['play', () => player.play()], ['pause', () => player.pause()],
    ['seekbackward', () => seek(player.time - SKIP)], ['seekforward', () => seek(player.time + SKIP)]]) {
    navigator.mediaSession.setActionHandler(action, handler);
  }
}

async function checkSupport() {
  if (await navigator.gpu?.requestAdapter().catch(() => null)) return;
  const [title, text] = navigator.gpu
    ? ['Vocals can’t be turned down here', 'VocalSplit needs WebGPU, which your browser can’t use on this device. Songs still play.']
    : /iPhone|iPad/.test(navigator.userAgent) || (/Mac/.test(navigator.userAgent) && navigator.maxTouchPoints > 1)
      ? ['Update iOS to turn down vocals', 'VocalSplit needs WebGPU, which comes with iOS 26 and iPadOS 26. Until then, songs only play.']
      : ['Update your browser to turn down vocals', 'VocalSplit needs WebGPU, which this browser doesn’t have. Try the latest Chrome or Edge. Until then, songs only play.'];
  $('unsupported').querySelector('strong').textContent = title;
  $('unsupported').querySelector('p').textContent = text;
  unsupported = true;
  render();
}
checkSupport();

navigator.serviceWorker?.register('sw.js').catch((error) => console.warn('No offline support', error));

setEdges();
render();
frame();

// Linked from 404.html.
if (location.hash === '#echoplex') {
  history.replaceState(null, '', location.pathname);
  openExample(ECHOPLEX, true);
}
