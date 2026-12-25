const FOCUS = 0.28; // height of the current line, as a fraction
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

export function createLyrics(element, { seek }) {
  let lines = [], rows = [], active = -1, now = 0, browsedAt = -BROWSE, settle = 0;
  let added = 0; // 1 if a first break was added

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

  // Words as they are sung, or dots during a break.
  function fill(time) {
    const row = rows[active];
    // The line before stays lit until its last word is over, as singers can begin the next one early.
    const isOver = !(lines[active - 1]?.words?.at(-1).end > time);
    if (active > 0) rows[active - 1].classList.toggle('current', !isOver);
    for (const { element, word } of [...(isOver ? [] : lines[active - 1].spans), ...(lines[active]?.spans ?? [])]) {
      element.style.setProperty('--sung', sung(word, time));
    }
    if (!row?.classList.contains('gap') || !lines[active + 1]) return;
    const progress = (time - lines[active].at) / (lines[active + 1].at - lines[active].at);
    [...row.children].forEach((dot, i) => {
      dot.style.setProperty('--filled', Math.min(1, Math.max(0, progress * 3 - i)));
    });
  }

  function draw(i) {
    const { text, latin, words } = lines[i];
    const spans = [];
    // Spaces stay outside the words, which would swallow them.
    const timed = (key) => words.flatMap((word, k) => {
      const content = word[key] ?? word.text, element = document.createElement('span');
      element.className = 'word';
      element.textContent = content.trim();
      spans.push({ element, word });
      const space = key === 'latin' ? k + 1 < words.length : /\s$/.test(content);
      return space ? [element, ' '] : [element];
    });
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
    lines[i].spans = words && spans;
  }

  // A line shows from its timestamp, but not before the last one's words are over, nor after its own first word.
  function place() {
    let over = 0, next = Infinity;
    lines.forEach((line) => {
      line.at = Math.max(line.time, over);
      over = line.words?.at(-1).end ?? 0;
    });
    for (const line of [...lines].reverse()) line.at = next = Math.min(next, line.at, line.words?.[0].start ?? Infinity);
  }

  function follow(behavior) {
    const row = rows[Math.max(0, active)];
    if (row) element.scrollTo({ top: row.offsetTop - element.clientHeight * FOCUS, behavior });
  }

  return {
    set(next) {
      lines = next ?? [];
      active = -1;
      now = 0;
      resume();
      const timed = lines.length > 0 && lines[0].time !== null;
      // The wait for the first line is a break too.
      if (timed && lines[0].time > 0) {
        lines = [{ time: 0, text: '' }, ...(lines[0].text ? lines : lines.slice(1))];
      }
      element.classList.toggle('plain', !timed);
      lines = lines.map((line) => ({ ...line, at: line.time }));
      added = lines.length - (next?.length ?? 0);
      rows = lines.map((line) => {
        const { text } = line;
        const row = document.createElement(timed ? 'button' : 'div');
        if (timed && !text) {
          // Always takes up its space, so lines do not jump.
          row.className = 'gap';
          row.setAttribute('aria-label', 'Instrumental break');
          row.append(...Array.from({ length: 3 }, () => {
            const dot = document.createElement('span');
            dot.textContent = '•';
            return dot;
          }));
        } else {
          row.textContent = text || ' ';
        }
        if (timed) row.onclick = () => {
          resume();
          seek(line.at);
        };
        return row;
      });
      element.replaceChildren(...rows);
      element.scrollTop = 0;
      if (timed) focus();
    },

    update(time) {
      now = time;
      if (!rows.length || lines[0].time === null) return;
      let next = -1;
      while (next + 1 < lines.length && lines[next + 1].at <= time) next++;
      if (next === active) return fill(time);
      for (const row of [rows[active - 1], rows[active]]) row?.classList.remove('current');
      rows[next]?.classList.add('current');
      active = next;
      focus();
      fill(time);
      if (performance.now() - browsedAt >= BROWSE) follow('smooth');
    },

    // One spelling or null per line given to `set`.
    romanise(spellings) {
      spellings.forEach((latin, i) => {
        if (!latin) return;
        lines[i + added].latin = latin;
        draw(i + added);
      });
    },

    // When each word of a line is sung: [{ text, latin, start, end, letters }]. Lines already begun keep their first times.
    time(index, words) {
      const line = lines[index + added];
      if (line.words && Math.min(line.at, line.words[0].start, words[0].start) <= now) return;
      line.words = words;
      draw(index + added);
      place();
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
