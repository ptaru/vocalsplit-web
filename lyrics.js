import { isBacking } from './words.js';

const FOCUS = 0.28; // height of the current line, as a fraction
const REST = 0.5; // seconds from a line's last word to the dots of a break
const BROWSE = 3000; // ms after scrolling before following again

const SMOOTH = 0.1; // seconds either side

// How much of a word has been sung, paced by when each letter starts, so a held one holds the fill. Letters can be a few
// hundredths of a second apart, so the pace is averaged over a moment, and less of one near the ends of the word.
function sung({ start, end, letters }, time) {
  if (time < start + 0.001) return 0;
  if (time > end - 0.001) return 1;
  const share = (i) => Math.min(1, i / (letters.length - 0.5)); // the last letter gets half
  const area = (until) => letters.reduce((sum, from, i) => {
    const to = letters[i + 1] ?? end, past = Math.min(until, to) - from;
    return past > 0 ? sum + past * (share(i) + (share(i + 1) - share(i)) * past / (to - from) / 2) : sum;
  }, 0);
  const reach = Math.min(SMOOTH, time - start, end - time);
  return (area(time + reach) - area(time - reach)) / (2 * reach);
}

// A word sung for much longer than others of its length, as far as is known by then, swells letter by letter.
const LONG = [[1, 2], [0.65, 2.3]]; // at least so many seconds, and times the usual: shorter ones must stand out more
const PACE = 0.078; // usual seconds a letter, until enough of the song is known. A word counts as 1.5 letters more
const usual = ({ letters }) => letters.length + 1.5;
const WAVE = 0.65; // share of the word that each letter swells for
// Scripts whose letters join up move a word at a time.
const JOINED = /[\p{Script=Arabic}\p{Script=Syriac}\p{Script=Devanagari}\p{Script=Bengali}\p{Script=Gurmukhi}\p{Script=Mongolian}]/u;
const clusters = globalThis.Intl?.Segmenter && new Intl.Segmenter(undefined, { granularity: 'grapheme' });

// Moves the letters of a long word, and fills them. Each has its own mask, as one over the word would cut off the glow.
function swell(element, word, time) {
  const all = [...element.children], size = parseFloat(getComputedStyle(element).fontSize);
  if (!element.offsetWidth) return; // the other spelling is showing
  const width = all.reduce((sum, letter) => sum + letter.offsetWidth, 0) / size - 2 * PAD * all.length;
  const edge = sung(word, time) * (width + 0.35), length = word.end - word.start;
  const strength = Math.min(1, 0.5 + (length - 1) / 3); // all of it from 2.5 seconds
  let left = 0;
  all.forEach((letter, i) => {
    const wide = letter.offsetWidth / size - 2 * PAD;
    const from = all.length > 1 ? (1 - WAVE) * i / (all.length - 1) : (1 - WAVE) / 2;
    const at = Math.min(1, Math.max(0, ((time - word.start) / length - from) / WAVE));
    const swell = strength * Math.min(1, 1.2 / wide) * Math.sin(Math.PI * at) ** 2; // wide ones would run into others
    letter.style.setProperty('--edge', `${PAD + edge - left}em`);
    letter.style.setProperty('--glow', strength * Math.min(1, Math.max(0, (edge - left) / (wide + 0.35))));
    letter.style.setProperty('--swell', swell);
    letter.style.setProperty('--aside', swell * ((left + wide / 2) / width - 0.5));
    left += wide;
  });
}
const PAD = 0.6; // em around each letter for its glow, as in style.css

const RTL = '\\u0590-\\u08FF\\uFB1D-\\uFDFF\\uFE70-\\uFEFC';
const BEGINS_RTL = new RegExp(`^\\P{L}*[${RTL}]`, 'u'), HAS_RTL = new RegExp(`[${RTL}]`), HAS_LTR = new RegExp(`(?![${RTL}])\\p{L}`, 'u');
// By the first letter, as dir="auto" would skip words with a direction of their own.
const direction = (text) => (BEGINS_RTL.test(text) ? 'rtl' : 'ltr');

// When all of a line's words are over, if they are known. The last to end can be before the brackets that end the line, as those can be
// sung over it. A line shown whole lasts as long as its words would.
const over = ({ words, alone }) => {
  if (!words) return undefined;
  const end = Math.max(...words.map(({ end = 0 }) => end));
  return alone === null ? end : alone + end - words[0].start;
};

/**
 * Sets when each line shows, `at`: from its timestamp, but not before the last one's words are over, nor after its own first word.
 * A line with an `alone` time shows then, whatever its words say.
 */
export function place(lines) {
  let until = 0, next = Infinity;
  for (const line of lines) {
    // After a break, a line only shows once it is about to be sung.
    line.at = line.alone ?? Math.max(line.time, until, line.words?.[0].afterBreak ? line.words[0].start - 1 : 0);
    // A lead line can outlast the backing vocals after it.
    until = Math.max(line.backing ? until : 0, over(line) ?? 0);
  }
  for (const line of [...lines].reverse()) line.at = next = Math.min(next, line.at, line.alone ?? line.words?.[0].start ?? Infinity);
}

export function createLyrics(element, { seek }) {
  let lines = [], rows = [], active = -1, now = 0, browsedAt = -BROWSE, settle = 0;
  let given = []; // the lines given to `set`, without the breaks added here
  let lit = new Set(); // the rows being sung
  const later = new Map(); // better times for lines that were being sung when they came

  for (const type of ['touchstart', 'touchmove', 'wheel']) {
    element.addEventListener(type, browse, { passive: true });
  }

  function browse() {
    browsedAt = performance.now();
    element.classList.add('browsing');
    clearTimeout(settle);
    settle = setTimeout(() => {
      element.classList.remove('browsing');
      follow('smooth');
    }, BROWSE);
  }

  function resume() {
    clearTimeout(settle);
    element.classList.remove('browsing');
    browsedAt = -BROWSE;
  }

  function focus() {
    rows.forEach((row, i) => {
      const distance = active < 0 ? 0 : Math.min(4, Math.abs(i - active));
      const blur = distance && (0.9 + distance * 0.85) * (i < active ? 1.6 : 1);
      row.style.setProperty('--blur', `${2 * blur}px`);
      row.classList.toggle('sharp', !distance);
      row.style.setProperty('--fade', distance ? 0.55 - distance * 0.1 : 0.72);
    });
  }

  // Whether words of line `i` are being sung. A line stays lit until its last word is over, as singers can begin the next one early,
  // and backing vocals are sung over the lead.
  // Nothing else says when the last line that has a place yet is over.
  const isLast = (i) => lines[i + 1]?.at === Infinity && over(lines[i]) <= now;
  const isLit = (i) => (i === active && !isLast(i)) || (i < active && over(lines[i]) > now);

  // Words as they are sung, or dots during a break.
  function fill(time) {
    const row = rows[active], places = [...lines.keys()].filter(isLit), bright = new Set(places.map((i) => rows[i]));
    for (const old of lit) if (!bright.has(old)) old.classList.remove('current', 'holding');
    lit = bright;
    for (const i of places) {
      rows[i].classList.add('current');
      // The rest of its line fades while a word is held over a later one of the same voice.
      // Not while brackets after it are still being sung.
      const words = lines[i].words ?? [], held = words.findIndex((word) => word.held);
      const holding = held >= 0 && words.slice(held + 1).every(({ whole, end }) => whole || end <= time) && lines.slice(i + 1, active + 1).some(({ backing }) => !backing);
      rows[i].classList.toggle('holding', holding);
      if (holding) rows[i].classList.add('held-over');
      for (const { element, word } of lines[i].spans ?? []) {
        element.style.setProperty('--sung', sung(word, time));
        if (word.isLong) swell(element, word, time);
      }
    }
    if (!row?.classList.contains('gap') || !lines[active + 1]) return;
    const progress = (time - lines[active].at) / (lines[active + 1].at - lines[active].at);
    [...row.children].forEach((dot, i) => {
      dot.style.setProperty('--filled', Math.min(1, Math.max(0, progress * 3 - i)));
    });
  }

  function draw(i) {
    const { text, latin } = lines[i], words = lines[i].alone === null ? lines[i].words : undefined;
    const spans = [];
    // Spaces stay outside the words, which would swallow them.
    const timed = (key) => {
      const base = rows[i].dir, pieces = [];
      let run = null, space = '';
      words.forEach((word, k) => {
        const content = word[key] ?? word.text, element = document.createElement('span');
        element.className = word.held ? 'word held' : 'word';
        element.dir = direction(content);
        element.textContent = content.trim();
        if (word.isLong) {
          element.classList.add('long');
          const letters = clusters && element.dir === 'ltr' && !JOINED.test(content) ? [...clusters.segment(content.trim())].map(({ segment }) => segment) : [content.trim()];
          element.replaceChildren(...letters.map((text) => {
            const letter = document.createElement('span');
            letter.className = 'letter';
            letter.textContent = text;
            return letter;
          }));
        }
        if (word.whole) element.style.setProperty('--sung', 1); // bright as soon as the line is
        else spans.push({ element, word });
        // Neighbours that run against the line, such as English in Arabic, stay in their own order.
        const joins = run?.dir === element.dir;
        if (joins) run.append(space, element);
        else {
          pieces.push(space);
          run = element.dir === base ? null : document.createElement('span');
          if (run) {
            run.dir = element.dir;
            run.append(element);
          }
          pieces.push(run ?? element);
        }
        space = (key === 'latin' ? k + 1 < words.length : /\s$/.test(content)) ? ' ' : '';
      });
      return [...pieces, space];
    };
    const original = words ? timed('text') : [text || ' '];
    const parts = !latin ? original
      : [['latin', words ? timed('latin') : [latin]], ['original', original]].map(([name, content]) => {
        const span = document.createElement('span');
        span.className = name;
        span.append(...content);
        if (name === 'latin') span.setAttribute('aria-hidden', true); // the original is read out already
        return span;
      });
    rows[i].replaceChildren(...parts);
    rows[i].classList.toggle('timed', !!words);
    // Or it could be read out letter by letter.
    if (words?.some(({ isLong }) => isLong)) rows[i].setAttribute('aria-label', text);
    else rows[i].removeAttribute('aria-label');
    lines[i].spans = words && spans;
  }

  function markLong(words) {
    const paces = given.flatMap((line) => line.words ?? []).filter(({ whole }) => !whole).map((word) => (word.end - word.start) / usual(word)).sort((a, b) => a - b);
    const pace = paces.length < 20 ? PACE : paces[paces.length >> 1];
    for (const word of words) {
      if (word.whole) continue;
      const length = word.end - word.start;
      word.isLong = LONG.some(([seconds, times]) => length >= seconds && length >= times * pace * usual(word));
    }
  }

  function gapRow() {
    const row = document.createElement('button');
    // Always takes up its space, so lines do not jump.
    row.className = 'gap';
    row.dir = element.classList.contains('rtl') ? 'rtl' : 'ltr';
    row.setAttribute('aria-label', 'Instrumental break');
    row.append(...Array.from({ length: 3 }, () => document.createElement('span')));
    return row;
  }

  // Shows the break that word sync found before line `i`, from the last word or the start of the song on, whether or not
  // the lyrics mark it.
  function addBreak(i) {
    const marked = lines[i - 1]?.text === '' ? lines[i - 1] : null, before = lines[marked ? i - 2 : i - 1];
    if (before && !before.words) return;
    const time = before ? over(before) + REST : 0;
    if (marked) {
      marked.time = time;
      return;
    }
    const line = { time, at: time, text: '', found: true, alone: null }, row = gapRow(), next = rows[i];
    row.onclick = () => {
      resume();
      seek(line.at);
    };
    const top = next.offsetTop;
    lines.splice(i, 0, line);
    rows.splice(i, 0, row);
    next.before(row);
    if (i <= active) {
      // Above the current line, which stays where it is.
      active++;
      element.scrollTop += next.offsetTop - top;
      if (performance.now() - browsedAt >= BROWSE) follow('smooth');
    } else if (!matchMedia('(prefers-reduced-motion)').matches) {
      row.animate([{ height: 0, paddingBlock: 0 }, { height: `${row.offsetHeight}px` }], { duration: 380, easing: 'ease-in-out' });
    }
    focus();
  }

  function follow(behavior) {
    const row = rows[Math.max(0, active)];
    if (row) element.scrollTo({ top: row.offsetTop - element.clientHeight * FOCUS, behavior });
  }

  function retime(index, words, alone) {
    const line = given[index], i = lines.indexOf(line);
    line.words = words;
    line.alone = alone;
    markLong(words);
    draw(i);
    if (words[0].afterBreak && alone === null) addBreak(i);
    else if (lines[i - 1]?.found && i - 1 > active) {
      // Better times have closed the gap.
      lines.splice(i - 1, 1);
      rows.splice(i - 1, 1)[0].remove();
      focus();
    }
    place(lines);
  }

  return {
    set(next) {
      later.clear();
      given = lines = (next ?? []).map((line) => ({ ...line, at: line.time, backing: isBacking(line.text), alone: null }));
      lit = new Set();
      active = -1;
      now = 0;
      resume();
      const timed = lines.length > 0 && lines[0].time !== null;
      // The wait for the first line is a break too.
      if (timed && lines[0].time > 0) {
        lines = [{ time: 0, at: 0, text: '', alone: null }, ...(lines[0].text ? lines : lines.slice(1))];
      }
      element.classList.toggle('plain', !timed);
      // The whole song keeps to one side, whichever way most of its lines run, and lines that mix directions run that way too.
      const written = lines.filter(({ text }) => text);
      const main = written.filter(({ text }) => direction(text) === 'rtl').length > written.length / 2 ? 'rtl' : 'ltr';
      element.classList.toggle('rtl', main === 'rtl');
      rows = lines.map((line) => {
        const { text } = line;
        const row = timed && !text ? gapRow() : document.createElement(timed ? 'button' : 'div');
        if (!timed || text) {
          row.textContent = text || ' ';
          row.dir = HAS_RTL.test(text) && HAS_LTR.test(text) ? main : direction(text);
        }
        if (timed) row.onclick = () => {
          if (line.at === Infinity) return; // it has no place yet
          resume();
          seek(line.at);
        };
        return row;
      });
      element.replaceChildren(...rows);
      element.scrollTop = 0;
      if (timed) focus();
    },

    /** Gives the same lines other times, without losing the reader's place. False if they are not the same. */
    move(next) {
      if (!given.length || given[0].time === null || next.length !== given.length || next.some(({ text }, i) => text !== given[i].text)) return false;
      next.forEach(({ time }, i) => { given[i].time = time; });
      place(lines);
      return true;
    },

    update(time) {
      now = time;
      if (!rows.length || lines[0].time === null) return;
      let next = -1;
      while (next + 1 < lines.length && lines[next + 1].at <= time) next++;
      if (next === active) return fill(time);
      rows[next]?.classList.remove('held-over');
      active = next;
      for (const [index, [words, alone]] of later) {
        if (isLit(lines.indexOf(given[index]))) continue;
        later.delete(index);
        retime(index, words, alone);
      }
      focus();
      fill(time);
      if (performance.now() - browsedAt >= BROWSE) follow('smooth');
    },

    // One spelling or null per line given to `set`.
    romanise(spellings) {
      spellings.forEach((latin, i) => {
        if (!latin) return;
        given[i].latin = latin;
        draw(lines.indexOf(given[i]));
      });
    },

    // When each word of a line is sung: [{ text, latin, start, end, letters, afterBreak }]. If `alone` is a time, the line shows whole
    // from then on instead, without lighting up each word. Words that are `whole` are bright as soon as the line is.
    // A line that is being sung keeps its first times until it is not, so that its words do not jump.
    time(index, words, alone = null) {
      later.delete(index);
      if (given[index].words && isLit(lines.indexOf(given[index]))) later.set(index, [words, alone]);
      else retime(index, words, alone);
    },

    // Line heights have changed.
    showRomanised(on) {
      element.classList.toggle('romanised', on);
      resume();
      follow('instant');
    },

    show() { follow('instant'); },
  };
}
