// The original plays whole; separated vocals are added at gain - 1, so 0 leaves the instrumental.

export const RATE = 44100;

export function createPlayer({ update, ended }) {
  let context, vocals;
  let mix = null;
  let segments = [];
  let worker = null;
  let playing = false;
  let position = 0, startedAt = 0; // song seconds, context time
  let sources = [];
  let vocalLevel = 1;
  // After an iOS interruption the context may never work again.
  let broken = false;
  let loads = 0;

  // `slow` is null until known.
  const state = { duration: 0, ready: 0, speed: 0, slow: null, status: '', error: '' };

  // Must first run inside a tap.
  function unlock() {
    if (broken) {
      context.onstatechange = null;
      context.close().catch(() => {});
      context = null;
      broken = false;
    }
    if (!context) {
      // Plays with the silent switch on.
      if (navigator.audioSession) navigator.audioSession.type = 'playback';
      context = new AudioContext({ sampleRate: RATE });
      vocals = context.createGain();
      vocals.gain.value = vocalLevel - 1;
      vocals.connect(context.destination);
      let ran = false;
      context.onstatechange = () => {
        // Nothing here suspends it, so this is an interruption.
        if (context.state === 'running') ran = true;
        else if (ran) interrupted();
      };
    }
    if (context.state !== 'running') context.resume();
  }

  function interrupted() {
    broken = true;
    if (playing) halt();
  }

  function halt() {
    position = now();
    playing = false;
    stop();
    update();
  }

  // A context can claim to run while its clock stands still.
  function watch() {
    const watched = context;
    const from = watched.currentTime;
    setTimeout(() => {
      if (playing && context === watched && watched.currentTime === from) interrupted();
    }, 1000);
  }

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && playing) watch();
  });

  // Safari can go silent until the tab is closed, so leave it no audio to clean up.
  addEventListener('pagehide', () => {
    if (!context) return;
    interrupted();
    context.close().catch(() => {});
  });

  const now = () => playing
    ? Math.min(state.duration, position + Math.max(0, context.currentTime - startedAt))
    : position;

  function stop() {
    for (const source of sources) {
      source.onended = null;
      source.stop();
      source.disconnect();
    }
    sources = [];
  }

  function source(buffer, target, when, offset) {
    const node = context.createBufferSource();
    node.buffer = buffer;
    node.connect(target);
    node.start(when, offset);
    sources.push(node);
    return node;
  }

  function schedule({ start, buffer }) {
    const begin = start / RATE;
    const at = Math.max(begin, position, position + context.currentTime - startedAt);
    if (at >= begin + buffer.duration) return;
    source(buffer, vocals, startedAt + at - position, at - begin);
  }

  function start() {
    startedAt = context.currentTime + 0.03;
    source(mix, context.destination, startedAt, position).onended = () => {
      stop();
      playing = false;
      position = state.duration;
      ended();
    };
    segments.forEach(schedule);
  }

  function separate() {
    worker = new Worker('./worker.js', { type: 'module' });
    const fail = (text) => {
      state.error = text;
      update();
    };
    worker.onerror = () => fail('The separation worker failed to start.');
    worker.onmessage = ({ data }) => {
      if (data.type === 'status') state.status = data.text;
      if (data.type === 'error') return fail(data.text);
      if (data.type === 'audio') {
        const buffer = new AudioBuffer({ numberOfChannels: 2, length: data.left.length, sampleRate: RATE });
        buffer.copyToChannel(data.left, 0);
        buffer.copyToChannel(data.right, 1);
        const segment = { start: data.start, buffer };
        segments.push(segment);
        state.ready = (data.start + data.left.length) / RATE;
        state.speed = data.speed;
        // The first chunk is too early to tell.
        const behind = data.speed < 0.95;
        if (data.index > 1) state.slow = behind && data.index < data.count;
        state.status = `${data.backend} · ${data.speed.toFixed(behind ? 1 : 0)}× real time${
          state.slow ? ', too slow to keep up' : ''}`;
        if (playing) schedule(segment);
      }
      update();
    };
    worker.postMessage({ left: mix.getChannelData(0), right: mix.getChannelData(1) });
  }

  return {
    state,
    unlock,
    get playing() { return playing; },
    // Whether sound is allowed.
    get allowed() { return context?.state === 'running'; },
    get loaded() { return mix !== null; },
    get length() { return mix?.length ?? 0; }, // samples
    // The separated vocals so far, as [{ start, buffer }].
    get segments() { return segments; },
    get time() { return now(); },

    // Rejects if another song was opened meanwhile.
    async load(data) {
      this.unload();
      const load = loads;
      // Decoding in an offline context also resamples.
      const audio = await new OfflineAudioContext(2, 1, RATE).decodeAudioData(data);
      if (load !== loads) throw new Error('Superseded');
      mix = new AudioBuffer({ numberOfChannels: 2, length: audio.length, sampleRate: RATE });
      mix.copyToChannel(audio.getChannelData(0), 0);
      mix.copyToChannel(audio.getChannelData(Math.min(1, audio.numberOfChannels - 1)), 1);
      state.duration = mix.duration;
      separate();
      update();
      return mix.duration;
    },

    unload() {
      loads++;
      stop();
      worker?.terminate();
      worker = null;
      mix = null;
      segments = [];
      playing = false;
      position = 0;
      Object.assign(state, { duration: 0, ready: 0, speed: 0, slow: null, status: '', error: '' });
    },

    play() {
      if (!mix || playing) return;
      unlock();
      if (position >= state.duration) position = 0;
      playing = true;
      start();
      watch();
      update();
    },

    // 'vocals' or 'instrumental', as [left, right].
    stem(name) {
      const channels = [0, 1].map((c) => {
        const vocal = new Float32Array(mix.length);
        for (const { start, buffer } of segments) {
          vocal.set(buffer.getChannelData(c).subarray(0, mix.length - start), start);
        }
        if (name === 'vocals') return vocal;
        const original = mix.getChannelData(c);
        for (let i = 0; i < vocal.length; i++) vocal[i] = original[i] - vocal[i];
        return vocal;
      });
      return channels;
    },

    pause() {
      if (playing) halt();
    },

    seek(time) {
      position = Math.min(state.duration, Math.max(0, time));
      if (playing) {
        stop();
        start();
      }
      update();
    },

    set vocalGain(value) {
      vocalLevel = value;
      if (vocals) vocals.gain.setTargetAtTime(value - 1, context.currentTime, 0.015);
    },
  };
}
