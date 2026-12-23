// Port of VidCore's LyricsRomanisation.swift, for singing along. No Japanese: kanji need a large dictionary.

const INDIAN = ['devanagari', 'bengali', 'gurmukhi', 'gujarati', 'odia', 'tamil', 'telugu', 'kannada', 'malayalam'];

function scriptOf(character) {
  const code = character.codePointAt(0);
  if ([0x964, 0x965, 0x970].includes(code)) return null; // shared punctuation
  if (code >= 0x900 && code < 0xD80) return INDIAN[(code - 0x900) >> 7];
  if (code >= 0xAC00 && code <= 0xD7A3) return 'hangul';
  if (code === 0x30FB) return null; // katakana middle dot
  if (code >= 0x3041 && code <= 0x30FF) return 'kana';
  return /\p{Script=Han}/u.test(character) ? 'han' : null;
}

const PUNCTUATION = {
  '、': ', ', '，': ', ', '。': '. ', '！': '! ', '？': '? ', '　': ' ', '・': ' ', '：': ': ',
  '（': ' (', '）': ') ', '「': ' “', '」': '” ', '『': ' “', '』': '” ', '।': '.', '॥': '.', '॰': '.',
};

// One entry a line (null if nothing to romanise), or null if none has any.
export async function romanise(lines) {
  let kana = 0, han = 0;
  for (const character of lines.join('')) {
    const script = scriptOf(character);
    if (script === 'kana') kana++;
    else if (script === 'han') han++;
  }
  // Kana means the Han characters are Japanese.
  const japanese = kana > 0 && kana * 10 >= han;
  const chinese = han > 0 && !japanese ? await loadChinese() : null;
  const result = lines.map((line) => romaniseLine(line, chinese));
  return result.some((line) => line !== null) ? result : null;
}

function romaniseLine(line, chinese) {
  let output = '', run = '', script = null, changed = false;
  function flush() {
    if (!script) output += run;
    else if (run) {
      // Chinese has no spaces.
      if (script === 'han' && /[\p{L}\p{N}]$/u.test(output)) output += ' ';
      output += script === 'han' ? chinese(run) : script === 'hangul' ? korean(run) : indian(run, script);
      changed = true;
    }
    run = '';
  }
  // Joiners are silent.
  for (const character of line.normalize('NFC').replace(/[\u200B-\u200D]/g, '')) {
    let next = scriptOf(character);
    if (next === 'kana' || (next === 'han' && !chinese)) next = null;
    if (next !== script) {
      const wasHan = script === 'han';
      flush();
      script = next;
      if (wasHan && /[\p{L}\p{N}]/u.test(character)) output += ' ';
    }
    run += next ? character : PUNCTUATION[character] ?? character;
  }
  flush();
  return changed ? output.trim().replace(/\s+/g, ' ') : null;
}

// MARK: Indian languages

// These Unicode blocks share a layout, so one ISO 15919 table serves all.
const SOUNDS = new Map(Object.entries({
  0x05: 'a ā i ī u ū r̥ l̥ ĕ e ē ai ŏ o ō au',
  0x15: 'k kh g gh ṅ c ch j jh ñ ṭ ṭh ḍ ḍh ṇ t th d dh n ṉ p ph b bh m y r ṟ l ḷ ḻ v ś ṣ s h',
  0x3E: 'ā i ī u ū r̥ r̥̄ ĕ e ē ai ŏ o ō au',
  0x60: 'r̥̄ l̥̄ l̥ l̥̄',
}).flatMap(([start, sounds]) => sounds.split(' ').map((sound, i) => [Number(start) + i, sound])));
// With a dot below.
const DOTTED = { k: 'q', kh: 'ḵẖ', g: 'ġ', j: 'z', ḍ: 'ṛ', ḍh: 'ṛh', ph: 'f', y: 'ẏ', s: 'ś' };
// Outside the shared layout.
const EXTRA = {
  ৎ: 't', ৰ: 'r', ৱ: 'w', ੜ: 'ṛ', ୟ: 'ẏ', ୱ: 'ẇ', ೞ: 'ḻ', ॲ: 'æ',
  ൺ: 'ṇ', ൻ: 'n', ർ: 'r', ൽ: 'l', ൾ: 'ḷ', ൿ: 'k',
};
const VOWEL = /^([aāiīuūeēoōĕŏæ]|ai|au|[rl]̥̄?)$/u;

const isVowel = (sound) => !!sound?.vowel;
const isConsonant = (sound) => !!sound && !sound.vowel && !sound.nasal && !sound.breaks;

function split(word, script) {
  const sounds = [], anusvaras = new Set();
  const add = (text) => sounds.push({ text, vowel: VOWEL.test(text), nasal: text === 'ṁ', breaks: !/^\p{L}/u.test(text) });
  // A consonant has an "a" unless a vowel sign or virama follows.
  let inherent = false, doubled = false;
  const settle = () => {
    if (inherent) add('a');
    inherent = false;
  };
  for (const character of word) {
    const at = character.codePointAt(0) & 0x7F;
    if (EXTRA[character]) {
      settle();
      add(EXTRA[character]);
      inherent = 'ৰৱੜୟୱೞ'.includes(character);
    } else if (script === 'gurmukhi' && at === 0x71) {
      settle();
      doubled = true; // addak
    } else if (at === 0x4D) {
      inherent = false;
    } else if (at === 0x3C) {
      const last = sounds.at(-1);
      if (inherent) last.text = DOTTED[last.text] ?? last.text;
    } else if (at <= 0x02 || (script === 'gurmukhi' && at === 0x70)) {
      settle();
      add('ṁ');
      if (at !== 0x01) anusvaras.add(sounds.at(-1));
    } else if (at === 0x03) {
      settle();
      add('ḥ');
    } else if (at >= 0x15 && at <= 0x39 && SOUNDS.has(at)) {
      settle();
      const sound = script === 'gurmukhi' && at === 0x33 ? 'ḷ' : SOUNDS.get(at);
      if (doubled) add(sound[0]);
      doubled = false;
      add(sound);
      inherent = true;
    } else if (at >= 0x3E && at <= 0x4C || at === 0x62 || at === 0x63) {
      inherent = false;
      add(SOUNDS.get(at));
    } else if (at === 0x57 && script === 'malayalam') {
      inherent = false;
      add('au');
    } else if (SOUNDS.has(at)) {
      settle();
      add(SOUNDS.get(at));
    } else if (at === 0x50) {
      settle();
      add('ō');
      add('m');
    } else if (at >= 0x66 && at <= 0x6F) {
      settle();
      add(String(at - 0x66));
    }
  }
  settle();
  // A consonant before another; always "ng" in Bengali.
  if (script !== 'bengali') sounds.forEach((sound, i) => {
    if (anusvaras.has(sound) && isConsonant(sounds[i + 1])) {
      Object.assign(sound, { text: /^[pbm]/.test(sounds[i + 1].text) ? 'm' : 'n', nasal: false });
    }
  });
  return sounds;
}

// Drops the silent "a": nāma is naam, cāhatā is chahta.
function dropSilentVowels(sounds, medial) {
  if (sounds.at(-1)?.text === 'a' && sounds.filter(isVowel).length > 1 && isConsonant(sounds.at(-2))) {
    // "mitra" needs its final vowel; "dosta" does not.
    const last = sounds.at(-2).text;
    const cluster = isConsonant(sounds.at(-3)) && sounds.at(-3).text !== last;
    if (!cluster || !['r', 'l', 'v', 'y', 'm', 'n', 'ṇ'].includes(last)) sounds.pop();
  }
  if (!medial || sounds.length <= 4) return;
  for (let i = sounds.length - 3; i >= 2; i--) {
    if (sounds[i].text === 'a' && isConsonant(sounds[i - 1]) && isVowel(sounds[i - 2])
      && isConsonant(sounds[i + 1]) && isVowel(sounds[i + 2])) sounds.splice(i, 1);
  }
}

// Tamil's voicing depends on position.
function voiceTamilStops(sounds) {
  const original = sounds.map((sound) => ({ ...sound }));
  original.forEach(({ text }, i) => {
    const previous = original[i - 1];
    const afterNasal = ['ṅ', 'ñ', 'ṇ', 'n', 'ṉ', 'm'].includes(previous?.text);
    const second = previous?.text === text;
    const doubled = second || original[i + 1]?.text === text;
    const soft = !doubled && (afterNasal || isVowel(previous) || ['r', 'l', 'ḷ', 'ḻ', 'y'].includes(previous?.text));
    let sound = text;
    if (text === 'k' && soft) sound = 'g';
    else if (text === 'ṭ' && soft) sound = 'ḍ';
    else if (text === 'p' && soft) sound = 'b';
    else if (text === 't') sound = doubled ? (second ? 'th' : 't') : soft ? 'dh' : 'th';
    else if (text === 'c' && afterNasal) sound = 'j';
    else if (text === 'c' && !doubled && (!previous || soft)) sound = 's';
    else if (text === 'ṟ' && doubled) sound = second ? 'r' : 't';
    else if (text === 'ṟ' && afterNasal) sound = 'dr';
    sounds[i].text = sound;
  });
}

const unaccented = (text) => text.normalize('NFD').replace(/\p{M}/gu, '');

function indian(word, script) {
  const sounds = split(word, script);
  const northern = ['devanagari', 'gurmukhi', 'gujarati'].includes(script);
  const bengali = script === 'bengali', malayalam = script === 'malayalam';
  if (northern || bengali) dropSilentVowels(sounds, northern);
  if (script === 'tamil') voiceTamilStops(sounds);

  return sounds.map(({ text }, i) => {
    const next = sounds[i + 1], previous = sounds[i - 1];
    const final = !next || next.breaks;
    // Long vowels are doubled inside a word.
    const short = final || bengali || next.nasal;
    switch (text) {
      case 'a': return bengali ? 'o' : 'a';
      case 'ā': return (short ? 'a' : 'aa') + (['e', 'ē'].includes(next?.text) ? 'y' : '');
      // "mēṁ" is "mein", "hamēṁ" is "hamein".
      case 'ē': return script === 'devanagari' && next?.nasal && i + 2 === sounds.length ? 'ei' : 'e';
      case 'ṛ': return northern ? 'd' : 'r';
      case 'ṛh': return northern ? 'dh' : 'rh';
      case 'i': return isVowel(next) ? 'iy' : 'i';
      case 'ī': return isVowel(next) ? 'iy' : short ? 'i' : 'ee';
      case 'ū': return short ? 'u' : 'oo';
      case 'r̥': case 'r̥̄': return ['telugu', 'kannada', 'odia'].includes(script) ? 'ru' : 'ri';
      case 'ṁ':
        if (bengali) return /^[kg]/.test(next?.text) ? 'n' : 'ng';
        return final && !northern ? 'm' : 'n';
      // "bachcha" is "baccha".
      case 'c': return ['c', 'ch'].includes(next?.text) ? 'c' : 'ch';
      case 'ch': return previous?.text === 'c' ? 'ch' : 'chh';
      case 'ś': case 'ṣ': return 'sh';
      case 'ḻ': return 'zh';
      case 'j': return next?.text === 'ñ' && !malayalam ? 'g' : 'j';
      case 'ñ': return previous?.text === 'j' && (northern || bengali) ? 'y' : 'n';
      case 't': return malayalam && next?.text !== 't' ? 'th' : 't';
      case 'ṟ': return malayalam && (['n', 'ṉ', 'ṟ'].includes(previous?.text) || next?.text === 'ṟ') ? 't' : 'r';
      default: return unaccented(text);
    }
  }).join('');
}

// MARK: Korean

// Revised Romanisation as spoken: 같이 is gachi, 한국말 is hangungmal.
const ONSETS = ['g', 'kk', 'n', 'd', 'tt', 'r', 'm', 'b', 'pp', 's', 'ss', '', 'j', 'jj', 'ch', 'k', 't', 'p', 'h'];
const VOWELS = ['a', 'ae', 'ya', 'yae', 'eo', 'e', 'yeo', 'ye', 'o', 'wa', 'wae', 'oe', 'yo', 'u', 'wo', 'we',
  'wi', 'yu', 'eu', 'ui', 'i'];
// Final consonants: what stays, and what links to a following vowel.
const LINKS = {
  1: [0, 0], 2: [0, 1], 3: [1, 9], 4: [0, 2], 5: [4, 12], 6: [0, 2], 7: [0, 3], 8: [0, 5], 9: [8, 0],
  10: [8, 6], 11: [8, 7], 12: [8, 9], 13: [8, 16], 14: [8, 17], 15: [0, 5], 16: [0, 6], 17: [0, 7],
  18: [17, 9], 19: [0, 9], 20: [0, 10], 22: [0, 12], 23: [0, 14], 24: [0, 15], 25: [0, 16], 26: [0, 17], 27: [0, 11],
};
// Finals with nothing to link to.
const CODAS = ['', 'k', 'k', 'k', 'n', 'n', 'n', 't', 'l', 'k', 'm', 'l', 'l', 'l', 'p', 'l', 'm', 'p', 'p', 't',
  't', 'ng', 't', 't', 'k', 't', 'p', 't'];

function korean(word) {
  const syllables = [...word].map((character) => {
    const index = character.codePointAt(0) - 0xAC00;
    return { onset: Math.floor(index / 588), vowel: Math.floor((index % 588) / 28), final: index % 28 };
  });
  let result = '';
  syllables.forEach((current, i) => {
    result += current.onset === 5 && result.endsWith('l') ? 'l' : ONSETS[current.onset];
    result += VOWELS[current.vowel];
    const next = syllables[i + 1];
    if (!next) {
      result += CODAS[current.final];
      return;
    }
    let { final } = current, { onset } = next;
    const link = LINKS[final];
    const joined = link && { 0: 15, 3: 16, 7: 17, 9: 16, 12: 14, 14: 14, 16: 16 }[link[1]];
    if (onset === 11 && link) {
      [final, onset] = link;
      if (next.vowel === 20) onset = { 3: 12, 16: 14 }[onset] ?? onset;
    } else if (onset === 18 && joined) {
      // Stop + h is aspirated.
      final = link[0];
      onset = joined === 16 && next.vowel === 20 && link[1] === 3 ? 14 : joined;
    } else if ([6, 15, 27].includes(final)) {
      final = { 6: 4, 15: 8, 27: onset === 2 ? 4 : 0 }[final];
      onset = { 0: 15, 3: 16, 12: 14, 9: 10 }[onset] ?? onset;
    }
    let coda = final === 9 && onset === 0 ? 'l' : CODAS[final];
    if (onset === 5) {
      // ㄹ is n after finals other than ㄴ and ㄹ.
      if (coda === 'n') coda = 'l';
      else if (coda && coda !== 'l') onset = 2;
    } else if (onset === 2 && coda === 'l') onset = 5;
    if (onset === 2 || onset === 6) coda = { k: 'ng', t: 'n', p: 'm' }[coda] ?? coda;
    result += coda;
    next.onset = onset;
  });
  return result;
}

// MARK: Chinese

// Pinyin without tones.
let loading = null;
function loadChinese() {
  loading ??= import('./pinyin.js').then(({ READINGS, PHRASES }) => {
    const readings = new Map();
    for (const [, reading, characters] of READINGS.matchAll(/([a-zü]+)([^a-zü]+)/g)) {
      for (const character of characters) readings.set(character, reading);
    }
    const phrases = new Map(PHRASES.trim().split(/\s+/).map((entry) => {
      const [, phrase, reading] = /^([^a-zü]+)(.+)$/.exec(entry);
      return [phrase, reading.split("'")];
    }));
    const longest = Math.max(...[...phrases.keys()].map((phrase) => phrase.length));
    const words = globalThis.Intl?.Segmenter && new Intl.Segmenter('zh', { granularity: 'word' });

    return (text) => {
      const characters = [...text];
      const sounds = characters.map((character) => readings.get(character) ?? character);
      // Longest phrase first.
      for (let i = 0; i < characters.length; i++) {
        for (let length = Math.min(longest, characters.length - i); length > 0; length--) {
          const found = phrases.get(characters.slice(i, i + length).join(''));
          if (!found) continue;
          found.forEach((sound, j) => { sounds[i + j] = sound; });
          i += length - 1;
          break;
        }
      }
      if (!words) return sounds.join(' ');
      let at = 0, before = 0;
      return [...words.segment(text)].map(({ segment }) => {
        const { length } = [...segment];
        const word = sounds.slice(at, at += length);
        // An adverb after a whole word or doubled character; otherwise "ground".
        if (segment === '地' && before > 1) word[0] = 'de';
        else if (/(.)\1地$/u.test(segment)) word[length - 1] = 'de';
        before = length;
        return word.join('');
      }).join(' ');
    };
  }).catch((error) => {
    loading = null; // retry with the next song
    throw error;
  });
  return loading;
}
