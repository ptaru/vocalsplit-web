// Splits lyrics into words, and has a worker find when each is sung.

// WordSync's letters: 0 is blank, 1 is space, 2 is unknown, and 3..28 are a..z. Apostrophes are stripped.
const LETTERS = new Map([...'abcdefghijklmnopqrstuvwxyz'].map((letter, i) => [letter, i + 3]));
const UNKNOWN = 2;
// What NFKD leaves alone.
const LATIN = { ß: 'ss', æ: 'ae', œ: 'oe', ø: 'o', đ: 'd', ð: 'd', þ: 'th', ł: 'l', ı: 'i', '’': '', '‘': '', 'ʼ': '' };
// Arabic (with Persian and Urdu) and Hebrew mostly leave out their vowels, which is enough to find a word but no help in
// singing it, so these are never shown. The same as Apple's Any-Latin, which VidCore uses.
const CONSONANTS = new Map(Object.entries({
  a: 'اٵ\u064E\u064B\u05B2\u05B7\u05B8', i: '\u0650\u064D\u05B4', u: '\u064F\u064C\u05BB', e: 'ې\u05B0\u05B1\u05B5\u05B6', o: '\u05B3\u05B9',
  b: 'بٻב', p: 'پפף', t: 'تةطٹټٽתט', th: 'ثٺٿ', j: 'جڄ', ch: 'چڇ', h: 'حهہۃەהח', kh: 'خ', d: 'دضڈډڊڏד', dh: 'ذڌڍ', r: 'رڑړڙר',
  z: 'زظזצץ', zh: 'ژږ', s: 'سصښסש', sh: 'ش', gh: 'غ', f: 'ف', ph: 'ڦ', v: 'ڤۋ', q: 'قק', k: 'كکڪכך', g: 'گګڳג', ng: 'ڭ', l: 'لל',
  m: 'مמם', n: 'نڃڱڻڼנן', w: 'وו', y: 'يىیי', ay: 'ۍ', ww: 'װ', wy: 'ױ', yy: 'ײ', ai: 'ے', bh: 'ڀ', dz: 'ځ', ts: 'څ', "'": 'אע׳',
}).flatMap(([latin, letters]) => [...letters].map((letter) => [letter, latin])));

export function spell(word) {
  const plain = word.toLowerCase().normalize('NFKD').replace(/[ßæœøđðþłı’‘ʼ]/g, (letter) => LATIN[letter])
    // A vowel mark and its long letter are one sound.
    .replace(/(\u064E)ا|(\u0650)ي|(\u064F)و/g, '$1$2$3')
    .replace(/[\u0590-\u05FF\u0600-\u06FF]/g, (letter) => CONSONANTS.get(letter) ?? '');
  const ids = [...plain].map((letter) => LETTERS.get(letter)).filter(Boolean);
  return ids.length ? ids : [UNKNOWN];
}

// Written without spaces: Thai, Lao, Burmese, Khmer, kana and Han.
const UNSPACED = /[\u0E00-\u0EFF\u1000-\u109F\u1780-\u17FF\u3041-\u30FF\p{Script=Han}]/u;
const segmenter = globalThis.Intl?.Segmenter && new Intl.Segmenter(undefined, { granularity: 'word' });

/** Words that join up to the line again. Spaces and punctuation go with the word before them, or the first word. */
export function split(text) {
  const pieces = (text.match(/^\s+|\S+\s*/g) ?? []).flatMap((piece) =>
    (UNSPACED.test(piece) && segmenter ? [...segmenter.segment(piece)].map(({ segment }) => segment) : [piece]));
  const words = [];
  let opening = '';
  for (const piece of pieces) {
    if (/[\p{L}\p{N}]/u.test(piece)) {
      words.push(opening + piece);
      opening = '';
    } else if (words.length) words[words.length - 1] += piece;
    else opening += piece;
  }
  return words;
}

/** Whether the second half of a line's words is the first again, in brackets. */
export function isCopied(words) {
  const half = words.length / 2, second = words.slice(half).join('').trim();
  const plain = (some) => some.join('').toLowerCase().replace(/[^\p{L}\p{M}\p{N}]/gu, '');
  return Number.isInteger(half) && half > 0 && /^[(（][^()（）]*[)）]\p{P}*$/u.test(second) && !/[()（）]/.test(words.slice(0, half).join(''))
    && plain(words.slice(0, half)) === plain(words.slice(half));
}

/** Whether a line is a backing vocal: all of it is in brackets, as in "(Ooh) (ooh)!". The lead can be sung under it. */
export function isBacking(text) {
  return /^(?:[^\p{L}\p{N}()（）]*[(（][^()（）]*[)）])+[^\p{L}\p{N}()（）]*$/u.test(text) && /[\p{L}\p{N}]/u.test(text);
}

/**
 * The first of the words in the brackets that end a line, as in "Come home (come home)", or null. They are backing vocals. Brackets
 * elsewhere are often sung by the lead. `words` as from `split`.
 */
export function closing(words) {
  const text = words.join('').trimEnd(), found = /\s((?:[(（][^()（）]*[)）][^\p{L}\p{N}()（）]*)+)$/u.exec(text);
  if (!found || !/[\p{L}\p{N}]/u.test(found[1])) return null;
  const before = text.slice(0, found.index);
  if (/[()（）]/.test(before) || !/[\p{L}\p{N}]/u.test(before)) return null;
  let at = 0;
  const first = words.findIndex((word) => (at += word.length) > found.index + 1);
  return at - words[first].length === found.index + 1 ? first : null; // else they begin inside a word
}

/**
 * `show(line, words, alone)` gets each line's index and its words, [{ text, latin, start, end, letters }]. `alone` is null, or when to
 * show the line whole, if it is a backing vocal whose words are unlikely to be in the right place.
 * If only the brackets that end a line are, their words are `whole` instead, and may have no times. Lines come roughly in order, and
 * again if their times change. A line's last word is `held` if it goes on over the next line. Lyrics without timestamps, or whose timestamps are
 * wrong, go to `replace(lines, words, complete)` instead: only the lines that are sung, now [{ time, text }], and the words of each. Lyrics
 * without timestamps can do so several times before they are `complete`. Lines that have no place yet then come last, with an infinite time
 * and no words. If the lyrics do not fit the song after all, `lines` are those given to `start`. `measure(speed)` gets seconds of
 * audio aligned a second.
 */
export function createWordSync(show, measure = () => {}, replace = () => {}) {
  let worker = null, run = 0;

  function stop() {
    run++;
    worker?.terminate();
    worker = null;
  }

  return {
    stop,

    /** `lines` as from lrclib.js, and `length` in samples. Resolves to whether vocals are wanted. */
    async start(lines, length) {
      stop();
      const current = run, timed = lines[0]?.time !== null;
      let isPartial = false; // whether lines were placed that the whole song has not confirmed
      const withdraw = () => { if (isPartial) replace(lines, [], true); };
      // Plain lyrics often name the parts of the song, such as [Chorus].
      const parts = lines.map(({ text }) => (!timed && /^\[.*\]$/.test(text) ? [] : split(text))), flat = parts.flat().map((word) => word.trim());
      if (!flat.length || !navigator.gpu) return false;
      // Romanised together, as kana anywhere in a song decides how its Han characters are read.
      const [latin, said] = flat.some((word) => /[^\p{Script=Latin}\p{Script=Common}\p{M}]/u.test(word))
        ? await import('./romanise.js').then(({ romanise }) => Promise.all([romanise(flat), romanise(flat, true)])).catch(() => []) : [];
      if (current !== run) return false;
      const ids = flat.map((word, i) => spell(said?.[i] ?? word));
      // Mostly in a script that cannot be spelt, such as Japanese.
      if (ids.filter(([id]) => id === UNKNOWN).length > flat.length / 2) return false;

      let next = 0;
      const wanted = lines.map(({ time, others }, index) => ({ index, time, others, copied: isCopied(parts[index]), backing: isBacking(lines[index].text), closing: closing(parts[index]), words: parts[index].map((text) => {
        const word = { text, latin: latin?.[next] ?? null, ids: ids[next] };
        next++;
        return word;
      }) })).filter(({ words }) => words.length);

      worker = new Worker('./wordsync.js', { type: 'module' });
      worker.onerror = (event) => {
        console.warn('Word sync stopped', event.message);
        stop();
        withdraw();
      };
      worker.onmessage = ({ data }) => {
        if (data.type === 'lines') {
          const found = data.lines.map(([i, times, sure]) => {
            const { index, time, closing, words } = wanted[i];
            return {
              index,
              alone: sure === false && closing === null ? Math.max(0, time + data.offset) : null,
              words: words.map(({ text, latin }, k) => ({ text, latin, ...times[k], ...(sure === false && closing !== null && k >= closing && { whole: true }) })),
            };
          });
          if (timed && !data.ignored) for (const { index, words, alone } of found) show(index, words, alone);
          else {
            // After a break, a line shows shortly before it is sung.
            const placed = found.map(({ index, words }) => (
              { time: Math.max(0, words[0].start - (words[0].afterBreak ? 1 : 0)), text: lines[index].text, words }));
            placed.sort((a, b) => a.time - b.time); // backing vocals can come before the line above them
            isPartial = !timed && !data.complete;
            if (isPartial) {
              const known = new Set(found.map(({ index }) => index));
              for (const { index } of wanted) if (!known.has(index)) placed.push({ time: Infinity, text: lines[index].text });
            }
            replace(placed.map(({ time, text }) => ({ time, text })), placed.map(({ words }) => words), !isPartial);
          }
        } else if (data.type === 'speed') {
          measure(data.speed);
        } else {
          // Line sync or plain text stays wherever there are no words.
          if (data.type === 'error') console.warn('Word sync stopped:', data.detail);
          stop();
          if (data.type === 'error') withdraw();
        }
      };
      worker.postMessage({ length, lines: wanted.map(({ time, others, copied, backing, closing, words }) => ({ time, others, copied, backing, closing, words: words.map(({ ids }) => ids) })) });
      return true;
    },

    /** The next piece of the vocals, in order. */
    add(left, right) {
      if (!worker) return;
      const mono = new Float32Array(left.length);
      for (let i = 0; i < mono.length; i++) mono[i] = (left[i] + right[i]) / 2;
      worker.postMessage(mono, [mono.buffer]);
    },
  };
}
