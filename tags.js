// Tags, lyrics and cover from MP3, M4A, FLAC, Ogg, WAV, AIFF and CAF; an empty object if unreadable.

const latin1 = (bytes) => new TextDecoder('latin1').decode(bytes);
const utf8 = (bytes) => new TextDecoder().decode(bytes);
const image = (bytes) => new Blob([bytes], { type: bytes[0] === 0x89 ? 'image/png' : 'image/jpeg' });
const uint = (b, at, n) => b.subarray(at, at + n).reduce((v, x) => v * 256 + x, 0);

export async function readTags(file) {
  const read = async (start, end) => new Uint8Array(await file.slice(start, end).arrayBuffer());
  try {
    const head = await read(0, 12);
    if (latin1(head.subarray(0, 3)) === 'ID3') return id3(await read(0, 10 + synchsafe(head, 6)));
    if (latin1(head.subarray(0, 4)) === 'fLaC') return await flac(read);
    if (latin1(head.subarray(4, 8)) === 'ftyp') return await mp4(read, file.size);
    if (latin1(head.subarray(0, 4)) === 'OggS') return await ogg(read);
    if (latin1(head.subarray(0, 4)) === 'RIFF') return await chunked(read, file.size, true);
    if (latin1(head.subarray(0, 4)) === 'FORM') return await chunked(read, file.size, false);
    if (latin1(head.subarray(0, 4)) === 'caff') return await caf(read, file.size);
  } catch (error) {
    console.warn('Could not read tags', error);
  }
  return {};
}

const synchsafe = (b, at) => (b[at] << 21) | (b[at + 1] << 14) | (b[at + 2] << 7) | b[at + 3];

// Timed lyrics are kept over untimed ones, and otherwise the first.
const isTimed = (lyrics) => /^\s*\[\d+:\d/m.test(lyrics);
function addLyrics(tags, lyrics) {
  if (lyrics?.trim() && (!tags.lyrics || (isTimed(lyrics) && !isTimed(tags.lyrics)))) tags.lyrics = lyrics;
}
const LYRICS = /^(un)?(synced)? ?lyrics$/i; // what taggers call them where names are free

function decode(bytes, encoding) {
  const isBig = encoding === 2 || (encoding === 1 && bytes[0] === 0xfe && bytes[1] === 0xff);
  return new TextDecoder(isBig ? 'utf-16be' : ['latin1', 'utf-16'][encoding] ?? 'utf-8').decode(bytes);
}
const text = (bytes) => decode(bytes.subarray(1), bytes[0]).split('\0')[0];

// Where the text that starts at `i` ends, and where what follows it starts.
function terminated(b, i, encoding) {
  if (encoding === 1 || encoding === 2) {
    while (i + 1 < b.length && (b[i] || b[i + 1])) i += 2;
    return [i, i + 2];
  }
  const end = b.indexOf(0, i);
  return end < 0 ? [b.length, b.length] : [end, end + 1];
}

// A zero is put after each 0xFF in some tags, so that players don't take it for audio.
const resynchronise = (b) => b.filter((x, i) => x || b[i - 1] !== 0xff);

// Synchronised lyrics as LRC: encoding, language, unit, type, description, then each text and its time. They can be lines, or
// syllables with a line break at the start of each line.
function sylt(b) {
  if (b[4] !== 2 || b[5] !== 1) return null; // only milliseconds, and only lyrics
  const parts = [];
  for (let at = terminated(b, 6, b[0])[1]; at < b.length;) {
    const [end, next] = terminated(b, at, b[0]);
    if (next + 4 > b.length) break;
    parts.push({ words: decode(b.subarray(at, end), b[0]).replace(/\r\n?/g, '\n'), time: uint(b, next, 4) / 1000 });
    at = next + 4;
  }
  const areLines = !parts.some(({ words }) => words.includes('\n'));
  const lines = [];
  let isNew = true;
  for (const { words, time } of parts) {
    words.split('\n').forEach((piece, i) => {
      if (i || areLines) isNew = true;
      if (!piece && !areLines) return;
      if (isNew) lines.push({ time, words: '' });
      lines.at(-1).words += piece;
      isNew = false;
    });
  }
  return lines.map(({ time, words }) => `[${Math.floor(time / 60)}:${(time % 60).toFixed(3)}]${words}`).join('\n');
}

function id3(b) {
  const version = b[3], short = version === 2;
  if (b[5] & 0x80 && version < 4) b = resynchronise(b);
  const names = short
    ? { TT2: 'title', TP1: 'artist', TAL: 'album', PIC: 'cover', ULT: 'lyrics', SLT: 'timed', TXX: 'other' }
    : { TIT2: 'title', TPE1: 'artist', TALB: 'album', APIC: 'cover', USLT: 'lyrics', SYLT: 'timed', TXXX: 'other' };
  const tags = {};
  let at = 10;
  if (b[5] & 0x40) at += version === 4 ? synchsafe(b, 10) : uint(b, 10, 4) + 4;
  const header = short ? 6 : 10;
  while (at + header <= b.length && b[at]) {
    const id = latin1(b.subarray(at, at + (short ? 3 : 4)));
    const size = short ? uint(b, at + 3, 3) : version === 4 ? synchsafe(b, at + 4) : uint(b, at + 4, 4);
    let data = b.subarray(at + header, at + header + size);
    if (version === 4) {
      const flags = b[at + 9];
      if (flags & 1) data = data.subarray(4); // its length
      if (flags & 2) data = resynchronise(data);
    }
    const key = names[id];
    if (key === 'cover') {
      // encoding, MIME type (3 letters in v2.2), picture type, description, data
      let i = short ? 4 : data.indexOf(0, 1) + 1;
      tags.cover = image(data.slice(terminated(data, i + 1, data[0])[1]));
    } else if (key === 'lyrics') {
      // encoding, language, description, lyrics
      addLyrics(tags, decode(data.subarray(terminated(data, 4, data[0])[1]), data[0]).split('\0')[0]);
    } else if (key === 'timed') {
      addLyrics(tags, sylt(data));
    } else if (key === 'other') {
      const [end, next] = terminated(data, 1, data[0]);
      if (LYRICS.test(decode(data.subarray(1, end), data[0]))) addLyrics(tags, decode(data.subarray(next), data[0]).split('\0')[0]);
    } else if (key) {
      tags[key] = text(data);
    }
    at += header + size;
  }
  return tags;
}

async function flac(read) {
  const tags = {};
  for (let at = 4, last = false; !last;) {
    const head = await read(at, at + 4);
    if (head.length < 4) break;
    last = head[0] >= 0x80;
    const type = head[0] & 0x7f, size = uint(head, 1, 3);
    if (type === 4) Object.assign(tags, comments(await read(at + 4, at + 4 + size)));
    if (type === 6) tags.cover = picture(await read(at + 4, at + 4 + size));
    at += 4 + size;
  }
  return tags;
}

// Vendor string, then a count of KEY=value strings.
function comments(b) {
  const view = new DataView(b.buffer, b.byteOffset, b.length), tags = {};
  let i = 4 + view.getUint32(0, true);
  const count = view.getUint32(i, true);
  i += 4;
  for (let n = 0; n < count; n++) {
    const length = view.getUint32(i, true);
    const [key, ...value] = utf8(b.subarray(i + 4, i + 4 + length)).split('=');
    const name = { TITLE: 'title', ARTIST: 'artist', ALBUM: 'album' }[key.toUpperCase()];
    if (name) tags[name] = value.join('=');
    if (LYRICS.test(key)) addLyrics(tags, value.join('='));
    if (key.toUpperCase() === 'METADATA_BLOCK_PICTURE') {
      tags.cover = picture(Uint8Array.from(atob(value.join('=')), (c) => c.charCodeAt(0)));
    }
    i += 4 + length;
  }
  return tags;
}

// type, MIME type, description, four dimensions, image
function picture(b) {
  const view = new DataView(b.buffer, b.byteOffset, b.length);
  let i = 8 + view.getUint32(4);
  i += 4 + view.getUint32(i) + 16;
  return image(b.slice(i + 4, i + 4 + view.getUint32(i)));
}

// The second packet, which may span pages.
async function ogg(read) {
  const parts = [];
  for (let at = 0, packet = 0; packet < 2;) {
    const head = await read(at, at + 27 + 255);
    if (latin1(head.subarray(0, 4)) !== 'OggS') return {};
    let from = at + 27 + head[26];
    for (const size of head.subarray(27, 27 + head[26])) {
      if (packet === 1) parts.push([from, from + size]);
      from += size;
      if (size < 255 && ++packet === 2) break;
    }
    at += 27 + head[26] + head.subarray(27, 27 + head[26]).reduce((sum, size) => sum + size, 0);
  }
  // One read per page.
  const runs = [];
  for (const [from, to] of parts) {
    if (runs.at(-1)?.[1] === from) runs.at(-1)[1] = to;
    else runs.push([from, to]);
  }
  const b = new Uint8Array(await new Blob(await Promise.all(runs.map((run) => read(...run)))).arrayBuffer());
  if (latin1(b.subarray(0, 8)) === 'OpusTags') return comments(b.subarray(8));
  if (latin1(b.subarray(1, 7)) === 'vorbis') return comments(b.subarray(7));
  return {};
}

// Chunks are padded to an even length; one may be an ID3 tag.
async function chunked(read, length, little) {
  const tags = {};
  for (let at = 12; at + 8 <= length;) {
    const head = await read(at, at + 12);
    const id = latin1(head.subarray(0, 4)), size = new DataView(head.buffer).getUint32(4, little);
    const data = () => read(at + 8, at + 8 + size);
    if (id.toUpperCase() === 'ID3 ') return { ...tags, ...id3(await data()) };
    if (id === 'LIST' && latin1(head.subarray(8, 12)) === 'INFO') Object.assign(tags, info(await data()));
    const name = { NAME: 'title', AUTH: 'artist' }[id];
    if (name && !little) tags[name] = plain(await data());
    at += 8 + size + size % 2;
  }
  return tags;
}

const plain = (bytes) => utf8(bytes).split('\0')[0].trim();

function info(b) {
  const view = new DataView(b.buffer), tags = {};
  for (let at = 4; at + 8 <= b.length;) {
    const size = view.getUint32(at + 4, true);
    const name = { INAM: 'title', IART: 'artist', IPRD: 'album' }[latin1(b.subarray(at, at + 4))];
    if (name) tags[name] = plain(b.subarray(at + 8, at + 8 + size));
    at += 8 + size + size % 2;
  }
  return tags;
}

async function caf(read, length) {
  for (let at = 8; at + 12 <= length;) {
    const head = await read(at, at + 12);
    // Size -1: the rest of the file.
    const size = Number(new DataView(head.buffer).getBigInt64(4));
    if (size < 0) break;
    if (latin1(head.subarray(0, 4)) === 'info') {
      const words = utf8((await read(at + 12, at + 12 + size)).subarray(4)).split('\0');
      const tags = {};
      for (let i = 0; i + 1 < words.length; i += 2) {
        if (['title', 'artist', 'album', 'lyrics'].includes(words[i])) tags[words[i]] = words[i + 1];
      }
      return tags;
    }
    at += 12 + size;
  }
  return {};
}

async function mp4(read, length) {
  // Skips the audio.
  for (let at = 0; at + 8 <= length;) {
    const head = await read(at, at + 16);
    let size = uint(head, 0, 4);
    if (size === 1) size = uint(head, 8, 8);
    if (size === 0) size = length - at;
    if (size < 8) break;
    if (latin1(head.subarray(4, 8)) === 'moov') return ilst(await read(at, at + size));
    at += size;
  }
  return {};
}

function boxes(b) {
  const found = {};
  for (let at = 0; at + 8 <= b.length;) {
    const size = uint(b, at, 4);
    if (size < 8) break;
    found[latin1(b.subarray(at + 4, at + 8))] = b.subarray(at + 8, at + size);
    at += size;
  }
  return found;
}

function ilst(moov) {
  const udta = boxes(moov.subarray(8)).udta;
  const meta = udta && boxes(udta).meta;
  const list = meta && boxes(meta.subarray(4)).ilst;
  if (!list) return {};
  const items = boxes(list), tags = {};
  // Data box: type, locale, value.
  const value = (name) => items[name] && boxes(items[name]).data?.slice(8);
  for (const [name, key] of [['\u00a9nam', 'title'], ['\u00a9ART', 'artist'], ['\u00a9alb', 'album'],
    ['\u00a9lyr', 'lyrics']]) {
    const bytes = value(name);
    if (bytes) tags[key] = utf8(bytes);
  }
  const cover = value('covr');
  if (cover) tags.cover = image(cover);
  return tags;
}
