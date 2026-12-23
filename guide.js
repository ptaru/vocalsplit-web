// Notes that point at the controls in turn, each until followed once.
const KEY = 'guide';
const STAY = 12000; // ms the last note stays
const PATIENCE = 15000; // ms before mentioning stems that are not ready

export function createGuide(notes, refresh) {
  let done = [];
  try {
    done = JSON.parse(localStorage.getItem(KEY)) ?? [];
  } catch {}

  let loadedAt = null;

  function finish(name) {
    if (done.includes(name)) return;
    done.push(name);
    try {
      localStorage.setItem(KEY, JSON.stringify(done));
    } catch {}
  }

  for (const name of ['karaoke', 'slow', 'export', 'about']) {
    notes[name].onclick = () => {
      finish(name);
      refresh();
    };
  }

  const show = (name, on) => notes[name].classList.toggle('shown', on);
  const shown = (name) => notes[name].classList.contains('shown');

  return {
    finish,
    shown,
    update({ empty, loaded, karaoke, slow, separated, playing, failed }) {
      if (loaded && loadedAt === null) {
        loadedAt = performance.now();
        setTimeout(refresh, PATIENCE);
      } else if (!loaded) loadedAt = null;
      const late = loaded && !failed && slow !== null && performance.now() - loadedAt >= PATIENCE;
      if (!empty) finish('open');
      if (karaoke) finish('karaoke');
      show('open', empty && !done.includes('open'));
      // Stays while paused, once shown.
      show('karaoke', !empty && !failed && !done.includes('karaoke') && (shown('karaoke') || playing));
      // Pausing is what it asks for.
      if (shown('slow') && !playing) finish('slow');
      show('slow', slow && playing && done.includes('karaoke') && !done.includes('slow'));
      show('export', (separated || late) && !shown('slow') && done.includes('karaoke') && !done.includes('export'));
      const text = separated ? 'You can save the stems' : 'You can save the stems once separated';
      const label = notes.export.firstElementChild;
      if (label.textContent !== text) label.textContent = text;
      // Skipped, and not marked as seen, while the link is hidden in index.html.
      const last = !notes.about.closest('[hidden]') && loaded && !failed && done.includes('karaoke') && done.includes('export')
        && !done.includes('about');
      if (last && !shown('about')) {
        setTimeout(() => {
          finish('about');
          show('about', false);
        }, STAY);
      }
      show('about', last);
    },
  };
}
