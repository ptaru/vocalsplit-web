// Port of VidCore's VocalSlider.

const START = 0.25; // about -24 dB
const HEIGHT = 104;
const GROW_DELAY = 90; // ms, so a tap does not flash it larger
const BELOW_TOP = 0.999; // reaching the top turns karaoke off only on release
const gainFor = (level) => level * level;

export function createKaraoke(element, { isReady, progress, setGain, activate }) {
  const fill = element.querySelector('.level');
  const ring = element.querySelector('.ring');
  const arc = element.querySelector('.arc');
  const glyph = element.querySelector('.glyph');

  let active = false, level = 1, shown = 1;
  let tween = 0, press = null, loadingSince = 0, growing = 0;

  // Only for a finger, which would cover it.
  function magnify(on) {
    clearTimeout(growing);
    element.classList.toggle('touched', on);
  }

  const expanded = () => active && isReady();

  function render() {
    const open = expanded();
    const slow = active && !open && performance.now() - loadingSince > 1000;
    element.classList.toggle('expanded', open);
    ring.style.display = slow ? '' : 'none';
    glyph.style.display = slow ? 'none' : '';
    if (slow) arc.style.strokeDashoffset = 100 - 100 * progress();
    fill.style.height = `${(open ? shown : 1) * 100}%`;
    element.setAttribute('aria-label', open ? 'Vocals' : active ? 'Cancel karaoke' : 'Turn on karaoke');
    element.setAttribute('aria-pressed', active);
    element.setAttribute('aria-valuetext', `${Math.round(shown * 100)}%`);
    setGain(open ? gainFor(shown) : 1);
  }

  function glide(to, { delay = 0, done = () => {} } = {}) {
    cancelAnimationFrame(tween);
    const from = shown, began = performance.now() + delay;
    const step = (now) => {
      const t = Math.min(1, Math.max(0, (now - began) / 500));
      shown = from + (to - from) * t * t * (3 - 2 * t);
      render();
      if (t < 1) tween = requestAnimationFrame(step);
      else done();
    };
    tween = requestAnimationFrame(step);
  }

  let waiting = false; // on, but not yet separated here

  function turnOn() {
    cancelAnimationFrame(tween);
    active = true;
    waiting = true;
    level = START;
    shown = 1;
    loadingSince = performance.now();
    activate();
    refresh();
  }

  function turnOff() {
    waiting = false;
    const finish = () => {
      active = false;
      shown = level = 1;
      render();
    };
    if (expanded()) glide(1, { done: finish });
    else finish();
  }

  const toggle = () => (active ? turnOff() : turnOn());

  function refresh() {
    if (waiting && isReady()) {
      waiting = false;
      // Opens at full first.
      glide(level, { delay: 300 });
    }
    render();
  }

  function set(value) {
    cancelAnimationFrame(tween);
    waiting = false;
    level = shown = Math.min(BELOW_TOP, Math.max(0, value));
    render();
  }

  element.addEventListener('pointerdown', (event) => {
    if (event.button !== 0) return;
    element.setPointerCapture(event.pointerId);
    const finger = event.pointerType !== 'mouse';
    press = { id: event.pointerId, y: event.clientY, travel: 0, from: shown, dragged: false, finger };
    clearTimeout(growing);
    if (finger) growing = setTimeout(magnify, GROW_DELAY, true);
  });

  element.addEventListener('pointermove', (event) => {
    if (press?.id !== event.pointerId) return;
    // Measured as drawn, to keep pace while magnified.
    const scale = element.getBoundingClientRect().width / element.offsetWidth;
    press.travel += (press.y - event.clientY) / scale;
    press.y = event.clientY;
    if (!press.dragged && Math.abs(press.travel) < 4) return;
    if (!press.dragged && !active) {
      turnOn();
      press.from = 1;
    }
    if (!press.dragged && press.finger) magnify(true);
    press.dragged = true;
    if (expanded()) set(press.from + press.travel / HEIGHT);
  });

  const release = (event) => {
    if (press?.id !== event.pointerId) return;
    const { dragged } = press;
    press = null;
    magnify(false);
    if (event.type === 'pointercancel') return;
    if (!dragged) toggle();
    else if (level >= BELOW_TOP) turnOff();
  };
  element.addEventListener('pointerup', release);
  element.addEventListener('pointercancel', release);

  element.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      event.stopPropagation();
      toggle();
    } else if (expanded() && (event.key === 'ArrowUp' || event.key === 'ArrowDown')) {
      event.preventDefault();
      set(level + (event.key === 'ArrowUp' ? 0.05 : -0.05));
    }
  });

  element.addEventListener('wheel', (event) => {
    if (!expanded()) return;
    event.preventDefault();
    set(level - event.deltaY / HEIGHT / 2);
  }, { passive: false });

  return {
    refresh,
    get active() { return active; },
    reset() {
      cancelAnimationFrame(tween);
      active = waiting = false;
      level = shown = 1;
      render();
    },
  };
}
