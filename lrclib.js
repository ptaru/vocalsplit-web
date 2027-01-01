// Lyrics from the file's tags, or from lrclib.net: at most two searches a song, one at a time, and cached.

const SEARCH = 'https://lrclib.net/api/search';
const RETRY_MISS = 7 * 24 * 3600e3;
const TRIES = 4; // for each search, when LRCLIB is busy
const FULL = 0.75; // share of the best coverage below which lyrics leave out part of the song
const PATIENCE = 3000; // ms before untimed lyrics show while a search for timed ones goes on
const OTHERS = 5; // at most this many other sets of timestamps are kept
const CACHE = 'lyrics3:'; // raise this when other lyrics would be chosen

let retryAfter = 0;
let queue = Promise.resolve();

// Notes about the upload or release, not the song.
const NOTE = /official|video|audio|lyric|visuali[sz]er|remaster|\b(hd|hq|4k)\b|kbps|soundtrack|\bost\b|^from |feat\.?|\bft\.|\.(com|net|org|in)\b/i;

const clean = (title) => title
  .replace(/\s*[([{]([^)\]}]*)[)\]}]/g, (all, inner) => (NOTE.test(inner) ? '' : all))
  .replace(/\s+(-|\|)\s+[^-|]*(remaster|official|version|soundtrack|\.com)[^-|]*$/i, '')
  .replace(/\s+(feat\.?|ft\.)\s.*$/i, '')
  .trim() || title;

const key = (text) => (text ?? '').normalize('NFKD').replace(/[\u0300-\u036f]/g, '')
  .toLowerCase().replace(/[^\p{L}\p{M}\p{N}]/gu, '');

const names = (artist) => (artist ?? '').split(/[,;/&]|\s(?:feat\.?|ft\.?|featuring|x)\s/i)
  .map(key).filter(Boolean);

// From the tags, or an "Artist - Title" file name.
function describe(tags, filename) {
  if (tags.title) return { title: clean(tags.title), artist: tags.artist ?? '', album: tags.album ?? '' };
  const parts = filename.replace(/_/g, ' ').replace(/^\d{1,3}[\s.)-]+/, '').split(/\s+[-–—]\s+/);
  return parts.length > 1
    ? { title: clean(parts.slice(1).join(' - ')), artist: parts[0], album: '' }
    : { title: clean(parts[0]), artist: tags.artist ?? '', album: '' };
}

// How many stretches of ten seconds have a line that begins in them.
const coverage = (lyrics) => new Set(parse(lyrics).filter(({ text }) => text).map(({ time }) => Math.floor(time / 10))).size;

// Prefers timed lyrics, then the artist, then those that don't leave out part of the song, then the closest length.
function best(records, song, duration) {
  const title = key(song.title), album = key(song.album), artists = names(song.artist);
  const matches = [];
  for (const record of records) {
    if (record.instrumental || !(record.syncedLyrics || record.plainLyrics)) continue;
    if (key(clean(record.trackName ?? '')) !== title) continue;
    const gap = Math.abs(duration - record.duration);
    const theirs = names(record.artistName);
    const credited = artists.some((a) => theirs.some((b) => a.includes(b) || b.includes(a)));
    const sameAlbum = album !== '' && key(record.albumName) === album;
    // The less else agrees, the closer the length must be.
    if (!(gap <= (credited ? 5 : sameAlbum ? 4 : 2))) continue;
    matches.push({ record, gap, tier: (record.syncedLyrics ? 0 : 2) + (credited ? 0 : 1), covered: coverage(record.syncedLyrics ?? '') });
  }
  const tier = Math.min(...matches.map((match) => match.tier)), equal = matches.filter((match) => match.tier === tier);
  const most = Math.max(...equal.map(({ covered }) => covered));
  const [found, ...rest] = equal.filter(({ covered }) => covered >= FULL * most).sort((a, b) => a.gap - b.gap);
  if (!found) return null;
  const { syncedLyrics: synced, plainLyrics: plain } = found.record;
  return { synced, plain, others: synced ? otherTimes(synced, rest.map(({ record }) => record.syncedLyrics)) : [] };
}

// The timestamps that other copies of the same lines have, as those of the chosen one may be wrong.
function otherTimes(synced, copies) {
  const sung = (lyrics) => parse(lyrics).filter(({ text }) => text);
  const own = sung(synced), kept = [own.map(({ time }) => time)];
  for (const copy of copies) {
    const lines = sung(copy);
    if (lines.length !== own.length || kept.length > OTHERS) continue;
    if (lines.filter(({ text }, i) => key(text) === key(own[i].text)).length < 0.8 * own.length) continue;
    const times = lines.map(({ time }) => time);
    if (!kept.some((known) => known.every((time, i) => Math.abs(time - times[i]) < 0.5))) kept.push(times);
  }
  return kept.slice(1);
}

// Seconds or a date, and a minute if it is missing. Up to 30% more, as LRCLIB asks, so that not everyone returns at once.
function pause(header) {
  const text = header?.trim() || '60', seconds = Number(text);
  const wait = Number.isFinite(seconds) ? seconds * 1000 : Date.parse(text) - Date.now();
  return Math.max(1000, Number.isFinite(wait) ? wait : 60e3) * (1 + 0.3 * Math.random());
}

const wait = (ms, signal) => new Promise((resolve, reject) => {
  const stop = () => {
    clearTimeout(timer);
    reject(signal.reason);
  };
  const timer = setTimeout(() => {
    signal.removeEventListener('abort', stop);
    resolve();
  }, ms);
  signal.addEventListener('abort', stop, { once: true });
});

// Waits when LRCLIB asks, for as long as the song is open.
async function search(query, signal) {
  for (let left = TRIES; ; left--) {
    while (Date.now() < retryAfter) {
      signal.throwIfAborted();
      await wait(Math.min(retryAfter - Date.now(), 60e3), signal);
    }
    signal.throwIfAborted();
    const response = await fetch(`${SEARCH}?${new URLSearchParams(query)}`, {
      signal: AbortSignal.any([signal, AbortSignal.timeout(12000)]),
    });
    if (response.ok) return response.json();
    const isBusy = response.status === 429 || response.status === 503;
    if (isBusy) retryAfter = Date.now() + pause(response.headers.get('Retry-After'));
    if (!isBusy || left <= 1) throw new Error(`LRCLIB answered ${response.status}`);
  }
}

// "[mm:ss.xx] words"; an empty line is a break.
export function parse(lrc) {
  const offset = Number(/\[offset:\s*([+-]?\d+)\]/i.exec(lrc)?.[1] ?? 0) / 1000;
  const lines = [];
  for (const row of lrc.split('\n')) {
    const [, stamps, text] = /^((?:\[\d+:\d+(?:\.\d+)?\])+)(.*)$/.exec(row.trim()) ?? [];
    for (const [, m, s] of stamps?.matchAll(/\[(\d+):([\d.]+)\]/g) ?? []) {
      lines.push({ time: Math.max(0, m * 60 + Number(s) - offset), text: text.trim() });
    }
  }
  return lines.sort((a, b) => a.time - b.time);
}

// `others` are a line's times in other copies of the lyrics.
const lines = ({ synced, plain, others = [] } = {}) => {
  const timed = synced ? parse(synced) : [];
  let sung = 0;
  if (timed.some((line) => line.text)) {
    for (const line of timed) {
      if (!line.text) continue;
      line.others = others.map((times) => times[sung]);
      sung++;
    }
    return timed;
  }
  return plain ? plain.trim().split('\n').map((text) => ({ time: null, text: text.trim() })) : null;
};

// Lyrics from a file's tags, as LRC or plain text, in the form that `lines` takes. Also rewrites LRC's variants.
function embedded(lyrics) {
  const text = (lyrics ?? '').replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n')
    .replace(/<\d+:\d+(?:[.:]\d+)?>/g, '') // times of words
    .replace(/\[(\d+:\d+):(\d+)\]/g, '[$1.$2]');
  return { synced: text, plain: text.trim() };
}
export const embeddedLyrics = (tags) => lines(embedded(tags.lyrics));

// `length` is a promise for the duration. `own` are untimed lyrics from the file, which only timed ones replace.
async function lookup(song, length, signal, meanwhile, own) {
  const key = JSON.stringify([song.title, song.artist, song.album]).slice(0, -1);
  const queries = [];
  if (song.artist) queries.push({ track_name: song.title, artist_name: song.artist });
  // Catches artists credited differently.
  queries.push({ q: song.title });

  // Only waits for the duration if an answer may be cached.
  let known = true;
  try {
    known = Object.keys(localStorage).some((id) => id.startsWith(`${CACHE}${key},`));
  } catch {}
  let first = known ? null : search(queries[0], signal);
  first?.catch(() => {}); // awaited later, if at all
  const duration = await length;
  signal.throwIfAborted();

  const id = `${CACHE}${key},${Math.round(duration)}]`;
  try {
    const saved = JSON.parse(localStorage.getItem(id));
    if (saved?.found) return saved.found.synced ? saved.found : own ?? saved.found;
    if (saved && Date.now() - saved.at < RETRY_MISS) return own;
  } catch {}

  let found = null, isSure = true, isShown = false;
  for (const query of queries) {
    signal.throwIfAborted();
    const plain = found, untimed = own ?? plain;
    const timer = untimed && !isShown && setTimeout(() => {
      isShown = true;
      if (!signal.aborted) meanwhile(untimed);
    }, PATIENCE);
    try {
      found = best(await (first ?? search(query, signal)), song, duration);
    } catch (error) {
      if (!untimed) throw error;
      isSure = false; // there may be timed ones
    } finally {
      clearTimeout(timer);
    }
    first = null;
    // Plain lyrics will do if neither search has timed ones.
    if (found?.synced) break;
    found = plain ?? found;
  }
  if (isSure) try {
    localStorage.setItem(id, JSON.stringify(found ? { found } : { at: Date.now() }));
  } catch {}
  return found?.synced ? found : own ?? found;
}

// Timed lyrics in the tags need no search. Resolves to [{ time, text, others }] (null time if untimed) or null. Never rejects.
// `meanwhile` gets untimed lyrics if finding out whether there are timed ones takes long.
export function findLyrics(tags, filename, length, signal, meanwhile = () => {}) {
  const song = describe(tags, filename), mine = embeddedLyrics(tags);
  if (mine && mine[0].time !== null) return length.then(() => mine, () => null);
  const own = mine && { plain: embedded(tags.lyrics).plain };
  const result = queue.then(async () => lines(await lookup(song, length, signal, (plain) => meanwhile(lines(plain)), own) ?? undefined))
    .catch(() => null);
  queue = result;
  return result;
}
