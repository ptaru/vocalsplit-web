const FOCUS = 0.28; // height of the current line, as a fraction
const BROWSE = 3000; // ms after scrolling before following again

export function createLyrics(element, { seek }) {
  let lines = [], rows = [], active = -1, browsedAt = -BROWSE, settle = 0;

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

  // Dots that fill during a break.
  function fill(time) {
    const row = rows[active];
    if (!row?.classList.contains('gap') || !lines[active + 1]) return;
    const progress = (time - lines[active].time) / (lines[active + 1].time - lines[active].time);
    [...row.children].forEach((dot, i) => {
      dot.style.setProperty('--filled', Math.min(1, Math.max(0, progress * 3 - i)));
    });
  }

  function words(text, latin) {
    if (!latin) return [text || ' '];
    return [['latin', latin], ['original', text]].map(([name, content]) => {
      const span = document.createElement('span');
      span.className = name;
      span.textContent = content;
      if (name === 'latin') span.setAttribute('aria-hidden', true); // the original is read out already
      return span;
    });
  }

  function follow(behavior) {
    const row = rows[Math.max(0, active)];
    if (row) element.scrollTo({ top: row.offsetTop - element.clientHeight * FOCUS, behavior });
  }

  return {
    set(next) {
      lines = next ?? [];
      active = -1;
      resume();
      const timed = lines.length > 0 && lines[0].time !== null;
      // The wait for the first line is a break too.
      if (timed && lines[0].time > 0) {
        lines = [{ time: 0, text: '' }, ...(lines[0].text ? lines : lines.slice(1))];
      }
      element.classList.toggle('plain', !timed);
      rows = lines.map(({ time, text }) => {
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
          row.append(...words(text));
        }
        if (timed) row.onclick = () => {
          resume();
          seek(time);
        };
        return row;
      });
      element.replaceChildren(...rows);
      element.scrollTop = 0;
      if (timed) focus();
    },

    update(time) {
      if (!rows.length || lines[0].time === null) return;
      let next = -1;
      while (next + 1 < lines.length && lines[next + 1].time <= time) next++;
      if (next === active) return fill(time);
      rows[active]?.classList.remove('current');
      rows[next]?.classList.add('current');
      active = next;
      focus();
      fill(time);
      if (performance.now() - browsedAt >= BROWSE) follow('smooth');
    },

    // One spelling or null per line given to `set`.
    romanise(spellings) {
      const added = lines.length - spellings.length; // the added first break
      spellings.forEach((latin, i) => {
        if (latin) rows[i + added].replaceChildren(...words(lines[i + added].text, latin));
      });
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
