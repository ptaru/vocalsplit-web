// Splits line-synced lyrics into words, and has a worker find when each is sung.

// The network's letters, from 1 up. 0 is silence, and 28 stands for a word it cannot spell, such as a number.
const LETTERS = new Map([..."aienoutsrmkldghybpwcvjzf'qx"].map((letter, i) => [letter, i + 1]));
const UNKNOWN = 28;
// What NFKD leaves alone.
const LATIN = { ß: 'ss', æ: 'ae', œ: 'oe', ø: 'o', đ: 'd', ð: 'd', þ: 'th', ł: 'l', ı: 'i', '’': "'", '‘': "'", 'ʼ': "'" };

export function spell(word) {
  const plain = word.toLowerCase().normalize('NFKD').replace(/[ßæœøđðþłı’‘ʼ]/g, (letter) => LATIN[letter]);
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
 * of them again if the timestamps turn out to be early or late as a whole. `measure(speed)` gets seconds of audio aligned a second.
 */
export function createWordSync(show, measure = () => {}) {
  let worker = null, run = 0;

  function stop() {
    run++;
    worker?.terminate();
    worker = null;
  }

  return {
    stop,

    /** `lines` as from lrclib.js and `length` in samples. Resolves to whether vocals are wanted. */
    async start(lines, length) {
      stop();
      const current = run;
      const parts = lines.map(({ text }) => split(text)), flat = parts.flat().map((word) => word.trim());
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
          data.lines.forEach((times, i) => {
            const { index, words } = wanted[data.first + i];
            show(index, words.map(({ text, latin }, k) => ({ text, latin, ...times[k] })));
          });
        } else if (data.type === 'speed') {
          measure(data.speed);
        } else {
          // Line sync stays wherever there are no words.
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
