// Lyrics from lrclib.net: at most two requests a song, one at a time, and cached.

const SEARCH = 'https://lrclib.net/api/search';
const RETRY_MISS = 7 * 24 * 3600e3;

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

// Prefers timed lyrics, then the artist, then the closest length.
function best(records, song, duration) {
  const title = key(song.title), album = key(song.album), artists = names(song.artist);
  let found = null;
  for (const record of records) {
    if (record.instrumental || !(record.syncedLyrics || record.plainLyrics)) continue;
    if (key(clean(record.trackName ?? '')) !== title) continue;
    const gap = Math.abs(duration - record.duration);
    const theirs = names(record.artistName);
    const credited = artists.some((a) => theirs.some((b) => a.includes(b) || b.includes(a)));
    const sameAlbum = album !== '' && key(record.albumName) === album;
    // The less else agrees, the closer the length must be.
    if (!(gap <= (credited ? 5 : sameAlbum ? 4 : 2))) continue;
    const rank = [record.syncedLyrics ? 0 : 1, credited ? 0 : 1, gap];
    const better = !found || rank.some((v, i) => v < found.rank[i]
      && rank.slice(0, i).every((w, j) => w === found.rank[j]));
    if (better) found = { rank, record };
  }
  return found && { synced: found.record.syncedLyrics, plain: found.record.plainLyrics };
}

async function search(query, signal) {
  if (Date.now() < retryAfter) throw new Error('LRCLIB asked us to wait');
  const response = await fetch(`${SEARCH}?${new URLSearchParams(query)}`, {
    signal: AbortSignal.any([signal, AbortSignal.timeout(12000)]),
  });
  if (response.status === 429 || response.status === 503) {
    retryAfter = Date.now() + 1000 * (Number(response.headers.get('Retry-After')) || 60);
  }
  if (!response.ok) throw new Error(`LRCLIB answered ${response.status}`);
  return response.json();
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

const lines = ({ synced, plain } = {}) => {
  const timed = synced ? parse(synced) : [];
  if (timed.some((line) => line.text)) return timed;
  return plain ? plain.trim().split('\n').map((text) => ({ time: null, text: text.trim() })) : null;
};

// `length` is a promise for the duration.
async function lookup(song, length, signal) {
  const key = JSON.stringify([song.title, song.artist, song.album]).slice(0, -1);
  const queries = [];
  if (song.artist) queries.push({ track_name: song.title, artist_name: song.artist });
  // Catches artists credited differently.
  queries.push({ q: song.title });

  // Only waits for the duration if an answer may be cached.
  let known = true;
  try {
    known = Object.keys(localStorage).some((id) => id.startsWith(`lyrics:${key},`));
  } catch {}
  let first = known ? null : search(queries[0], signal);
  first?.catch(() => {}); // awaited later, if at all
  const duration = await length;
  signal.throwIfAborted();

  const id = `lyrics:${key},${Math.round(duration)}]`;
  try {
    const saved = JSON.parse(localStorage.getItem(id));
    if (saved?.found) return saved.found;
    if (saved && Date.now() - saved.at < RETRY_MISS) return null;
  } catch {}

  let found = null;
  for (const query of queries) {
    signal.throwIfAborted();
    const plain = found;
    try {
      found = best(await (first ?? search(query, signal)), song, duration);
    } catch (error) {
      if (!plain) throw error;
    }
    first = null;
    // Plain lyrics will do if neither search has timed ones.
    if (found?.synced) break;
    found = plain ?? found;
  }
  try {
    localStorage.setItem(id, JSON.stringify(found ? { found } : { at: Date.now() }));
  } catch {}
  return found;
}

// Resolves to [{ time, text }] (null time if untimed) or null. Never rejects.
export function findLyrics(tags, filename, length, signal) {
  const song = describe(tags, filename);
  const result = queue.then(async () => lines(await lookup(song, length, signal) ?? undefined))
    .catch(() => null);
  queue = result;
  return result;
}
