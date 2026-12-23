// Exports a stem as 16-bit WAV: the share sheet on touch devices, a download elsewhere.

import { RATE } from './audio.js';

function wav([left, right]) {
  const data = left.length * 4;
  const view = new DataView(new ArrayBuffer(44 + data));
  const tag = (at, text) => [...text].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  tag(0, 'RIFF');
  view.setUint32(4, 36 + data, true);
  tag(8, 'WAVEfmt ');
  view.setUint32(16, 16, true); // format chunk size
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 2, true); // channels
  view.setUint32(24, RATE, true);
  view.setUint32(28, RATE * 4, true);
  view.setUint16(32, 4, true);
  view.setUint16(34, 16, true);
  tag(36, 'data');
  view.setUint32(40, data, true);
  const samples = new Int16Array(view.buffer, 44);
  [left, right].forEach((channel, c) => {
    for (let i = 0; i < channel.length; i++) {
      samples[2 * i + c] = Math.max(-32768, Math.min(32767, Math.round(channel[i] * 32768)));
    }
  });
  return view.buffer;
}

// The share sheet needs a tap, with the encoding already done.
export async function exportStem(channels, name) {
  const file = new File([wav(channels)], `${name.replace(/[/\\:]/g, '-')}.wav`, { type: 'audio/wav' });
  if (matchMedia('(pointer: coarse)').matches && navigator.canShare?.({ files: [file] })) {
    try {
      await navigator.share({ files: [file] });
    } catch (error) {
      if (error.name !== 'AbortError') throw error;
    }
    return;
  }
  const link = document.createElement('a');
  link.href = URL.createObjectURL(file);
  link.download = file.name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}
