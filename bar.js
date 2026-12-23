// Port of VidCore's RelativeSlider: fingers drag relatively, a mouse sets the value directly.

const SPEEDS = [[180, 0.125, 'Fine scrubbing'], [120, 0.25, 'Quarter-speed scrubbing'],
  [60, 0.5, 'Half-speed scrubbing'], [0, 1, '']];
const DECELERATION = 0.99; // per ms

export function createBar(element, { step, text, begin = () => {}, change, end = () => {}, speed = () => {} }) {
  element.classList.add('bar');
  element.tabIndex = 0;
  element.setAttribute('role', 'slider');
  element.innerHTML = '<div class="track"><div class="ready"></div><div class="fill"></div></div>';
  const fill = element.querySelector('.fill');
  const ready = element.querySelector('.ready');

  let value = 0, max = 1;
  let drag = null, coast = 0;

  const draw = () => {
    fill.style.width = `${(value / max) * 100}%`;
    element.setAttribute('aria-valuemax', Math.round(max * 100) / 100);
    element.setAttribute('aria-valuenow', Math.round(value * 100) / 100);
    element.setAttribute('aria-valuetext', text(value));
  };

  // `change` returns the value it accepted.
  const apply = (target) => {
    const clamped = Math.min(max, Math.max(0, target));
    if (clamped !== value) {
      value = change(clamped) ?? clamped;
      draw();
    }
  };

  const finish = () => {
    cancelAnimationFrame(coast);
    coast = 0;
    if (!drag) return;
    drag = null;
    element.classList.remove('active');
    speed('');
    end(value);
  };

  element.addEventListener('pointerdown', (event) => {
    if (element.classList.contains('disabled') || event.button !== 0) return;
    element.setPointerCapture(event.pointerId);
    cancelAnimationFrame(coast);
    if (!drag) begin();
    drag = { id: event.pointerId, x: event.clientX, down: true, velocity: 0, time: event.timeStamp };
    element.classList.add('active');
    if (event.pointerType === 'mouse') point(event);
  });

  const point = (event) => {
    const box = element.getBoundingClientRect();
    apply(((event.clientX - box.left) / box.width) * max);
  };

  element.addEventListener('pointermove', (event) => {
    if (!drag?.down || drag.id !== event.pointerId) return;
    if (event.pointerType === 'mouse') return point(event);
    const box = element.getBoundingClientRect();
    const above = Math.max(0, box.top + box.height / 2 - event.clientY);
    const [, rate, name] = SPEEDS.find(([distance]) => above >= distance);
    speed(name);
    const moved = event.clientX - drag.x;
    const elapsed = Math.max(event.timeStamp - drag.time, 4);
    drag.velocity = 0.5 * drag.velocity + 0.5 * (moved / elapsed);
    drag.rate = rate;
    drag.x = event.clientX;
    drag.time = event.timeStamp;
    apply(value + (moved / box.width) * max * rate);
  });

  const release = (event) => {
    if (!drag?.down || drag.id !== event.pointerId) return;
    drag.down = false;
    const fling = event.type === 'pointerup' && event.pointerType !== 'mouse'
      && event.timeStamp - drag.time < 70 && Math.abs(drag.velocity) > 0.18;
    if (!fling) return finish();
    const width = element.getBoundingClientRect().width;
    const limit = width * 0.25;
    const fastest = limit * -Math.log(DECELERATION);
    let velocity = Math.sign(drag.velocity) * Math.min(Math.abs(drag.velocity), fastest);
    let last = performance.now(), travelled = 0;
    const glide = (now) => {
      const elapsed = Math.max(0, now - last);
      last = now;
      const distance = velocity * elapsed;
      velocity *= DECELERATION ** elapsed;
      travelled += Math.abs(distance);
      apply(value + (distance / width) * max * drag.rate);
      if (Math.abs(velocity) < 0.02 || travelled >= limit) return finish();
      coast = requestAnimationFrame(glide);
    };
    coast = requestAnimationFrame(glide);
  };
  element.addEventListener('pointerup', release);
  element.addEventListener('pointercancel', release);

  element.addEventListener('keydown', (event) => {
    const direction = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[event.key];
    if (!direction || element.classList.contains('disabled')) return;
    event.preventDefault();
    begin();
    apply(value + direction * step);
    end(value);
  });

  return {
    get active() { return drag !== null; },
    set(next, range = max) {
      max = range || 1;
      value = Math.min(max, Math.max(0, next));
      draw();
    },
    setReady(fraction) { ready.style.width = `${fraction * 100}%`; },
    cancel: finish,
  };
}
