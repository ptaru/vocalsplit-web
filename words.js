// Splits lyrics into words, and has a worker find when each is sung.

// The network's letters, from 1 up. 0 is silence, and 28 stands for a word it cannot spell, such as a number.
const LETTERS = new Map([..."aienoutsrmkldghybpwcvjzf'qx"].map((letter, i) => [letter, i + 1]));
const UNKNOWN = 28;
// What NFKD leaves alone.
const LATIN = { ß: 'ss', æ: 'ae', œ: 'oe', ø: 'o', đ: 'd', ð: 'd', þ: 'th', ł: 'l', ı: 'i', '’': "'", '‘': "'", 'ʼ': "'" };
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

/**
 * `show(line, words)` gets each line's index and its words, [{ text, latin, start, end, letters }]. Lines come in order, and all
 * of them again if the timestamps turn out to be early or late as a whole. Lyrics without timestamps, or whose timestamps are
 * wrong, go to `replace(lines, words)` instead, once: only the lines that are sung, now [{ time, text }], and the words of each. `measure(speed)` gets seconds of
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
      // Plain lyrics often name the parts of the song, such as [Chorus].
      const parts = lines.map(({ text }) => (!timed && /^\[.*\]$/.test(text) ? [] : split(text))), flat = parts.flat().map((word) => word.trim());
      if (!flat.length || !navigator.gpu) return false;
      // Romanised together, as kana anywhere in a song decides how its Han characters are read.
      const latin = flat.some((word) => /[^\p{Script=Latin}\p{Script=Common}\p{M}]/u.test(word))
        ? await import('./romanise.js').then(({ romanise }) => romanise(flat)).catch(() => null) : null;
      if (current !== run) return false;
      const ids = flat.map((word, i) => spell(latin?.[i] ?? word));
      // Mostly in a script that cannot be spelt, such as Japanese.
      if (ids.filter(([id]) => id === UNKNOWN).length > flat.length / 2) return false;

      let next = 0;
      const wanted = lines.map(({ time }, index) => ({ index, time, words: parts[index].map((text) => {
        const word = { text, latin: latin?.[next] ?? null, ids: ids[next] };
        next++;
        return word;
      }) })).filter(({ words }) => words.length);

      worker = new Worker('./wordsync.js', { type: 'module' });
      worker.onerror = (event) => {
        console.warn('Word sync stopped', event.message);
        stop();
      };
      worker.onmessage = ({ data }) => {
        if (data.type === 'lines') {
          const found = data.lines.map((times, i) => (
            wanted[data.first + i].words.map(({ text, latin }, k) => ({ text, latin, ...times[k] }))));
          if (timed && !data.ignored) found.forEach((words, i) => show(wanted[data.first + i].index, words));
          else {
            // After a break, a line shows shortly before it is sung.
            replace(found.map(([{ start, afterBreak }], i) => (
              { time: Math.max(0, start - (afterBreak ? 1 : 0)), text: lines[wanted[i].index].text })), found);
          }
        } else if (data.type === 'speed') {
          measure(data.speed);
        } else {
          // Line sync or plain text stays wherever there are no words.
          if (data.type === 'error') console.warn('Word sync stopped:', data.detail);
          stop();
        }
      };
      worker.postMessage({ length, lines: wanted.map(({ time, words }) => ({ time, words: words.map(({ ids }) => ids) })) });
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
