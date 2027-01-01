// Port of VidCore's LyricsRomanisation.swift, for singing along. No Japanese: kanji need a large dictionary.

import { expandRepeats, thaiOrLao } from './thai.js';

const INDIAN = ['devanagari', 'bengali', 'gurmukhi', 'gujarati', 'odia', 'tamil', 'telugu', 'kannada', 'malayalam'];

function scriptOf(character) {
  const code = character.codePointAt(0);
  if ([0x964, 0x965, 0x970].includes(code)) return null; // shared punctuation
  if (code >= 0xD80 && code < 0xE00) return 'sinhala';
  if ([0xE2F, 0xE3F, 0xE4F, 0xE5A, 0xE5B, 0xEAF, 0x10FB].includes(code)) return null; // punctuation
  if (code >= 0xE00 && code < 0xF00) return code < 0xE80 ? 'thai' : 'lao';
  if (code >= 0x531 && code <= 0x587 && ![0x557, 0x558, 0x559, 0x560].includes(code)) return 'armenian';
  if (code >= 0x780 && code < 0x7C0) return 'thaana';
  if ((code >= 0x10A0 && code < 0x1100) || (code >= 0x1C90 && code < 0x1CC0) || (code >= 0x2D00 && code < 0x2D30)) return 'georgian';
  if (code >= 0x900 && code < 0xD80) return INDIAN[(code - 0x900) >> 7];
  if (code === 0x37E || code === 0x387 || (code >= 0x482 && code <= 0x489)) return null; // punctuation and signs
  if ((code >= 0x370 && code < 0x400) || (code >= 0x1F00 && code < 0x2000)) return 'greek';
  if (code >= 0x400 && code < 0x530) return 'cyrillic';
  if (code >= 0xAC00 && code <= 0xD7A3) return 'hangul';
  if (code === 0x30FB) return null; // katakana middle dot
  if (code >= 0x3041 && code <= 0x30FF) return 'kana';
  return /\p{Script=Han}/u.test(character) ? 'han' : null;
}

const PUNCTUATION = {
  '、': ', ', '，': ', ', '。': '. ', '！': '! ', '？': '? ', '　': ' ', '・': ' ', '：': ': ',
  '（': ' (', '）': ') ', '「': ' “', '」': '” ', '『': ' “', '』': '” ', '।': '.', '॥': '.', '॰': '.', 'ฯ': '', '։': '.', '،': ',', '؟': '?',
};

// Written without spaces between words, so text beside it can run straight on.
const isUnspaced = (script) => ['han', 'thai', 'lao'].includes(script);

// One entry a line (null if nothing to romanise), or null if none has any. `forSync` spells some sounds that are left out on
// screen.
export async function romanise(lines, forSync = false) {
  let kana = 0, han = 0;
  for (const character of lines.join('')) {
    const script = scriptOf(character);
    if (script === 'kana') kana++;
    else if (script === 'han') han++;
  }
  // Kana means the Han characters are Japanese.
  const japanese = kana > 0 && kana * 10 >= han;
  const chinese = han > 0 && !japanese ? await loadChinese() : null;
  const language = cyrillicLanguage(lines);
  const result = lines.map((line, i) => romaniseLine(expandRepeats(line, lines[i - 1]), chinese, language, forSync));
  return result.some((line) => line !== null) ? result : null;
}

function romaniseLine(line, chinese, language, forSync) {
  // The Ukrainian and Belarusian apostrophe does the work of a Russian ъ.
  if (language === 'ukrainian' || language === 'belarusian') line = line.replace(/(?<=[\u0400-\u052F])['’ʼ](?=[\u0400-\u052F])/g, 'ъ');
  const isGreek = [...line].some((character) => scriptOf(character) === 'greek');
  let output = '', run = '', script = null, changed = false;
  function flush() {
    if (!script) output += run;
    else if (run) {
      if (isUnspaced(script) && /[\p{L}\p{N}]$/u.test(output)) output += ' ';
      output += script === 'han' ? chinese(run) : script === 'hangul' ? korean(run)
        : script === 'cyrillic' ? cyrillic(run, language, forSync) : script === 'greek' ? greek(run)
          : script === 'thai' || script === 'lao' ? thaiOrLao(run, script === 'lao') : script === 'armenian' ? armenian(run)
            : script === 'georgian' ? georgian(run) : script === 'thaana' ? dhivehi(run) : indian(run, script);
      changed = true;
    }
    run = '';
  }
  // Joiners are silent.
  for (const character of line.normalize('NFC').replace(/[\u200B-\u200D]/g, '')) {
    let next = scriptOf(character);
    // Accents go with the letter before.
    if (!next && (script === 'greek' || script === 'cyrillic') && /\p{M}/u.test(character)) next = script;
    if (next === 'kana' || (next === 'han' && !chinese)) next = null;
    if (next !== script) {
      const wasUnspaced = isUnspaced(script);
      flush();
      script = next;
      if (wasUnspaced && /[\p{L}\p{N}]/u.test(character)) output += ' ';
    }
    // A Greek question mark looks like a semicolon.
    run += next ? character : isGreek && character === ';' ? '?' : PUNCTUATION[character] ?? character;
  }
  flush();
  return changed ? output.trim().replace(/\s+/g, ' ') : null;
}

// MARK: Cyrillic

const CYRILLIC = {
  а: 'a', б: 'b', в: 'v', г: 'g', д: 'd', ж: 'zh', з: 'z', и: 'i', й: 'y', к: 'k', л: 'l', м: 'm', н: 'n', о: 'o', п: 'p',
  р: 'r', с: 's', т: 't', у: 'u', ф: 'f', х: 'kh', ц: 'ts', ч: 'ch', ш: 'sh', щ: 'shch', ы: 'y', э: 'e', і: 'i', ї: 'yi',
  є: 'ye', ґ: 'g', ѐ: 'e', ѝ: 'i', ј: 'y', љ: 'ly', њ: 'ny', ђ: 'dj', ћ: 'ch', џ: 'j', ѓ: 'gy', ќ: 'ky', ѕ: 'dz', ә: 'a',
  ғ: 'gh', қ: 'q', ң: 'ng', ө: 'o', ұ: 'u', ү: 'u', һ: 'h', ҳ: 'h', ҷ: 'j', җ: 'j', ӣ: 'i', ӯ: 'u',
};
const WITH_SH = ['что', 'чтоб', 'чтобы', 'ничто', 'конечно', 'скучно'];
const WITH_G = ['ого', 'много', 'немного', 'намного', 'ненамного', 'строго', 'дорого', 'недорого', 'убого', 'лого'];

// Told from letters the others lack. Serbian stands for Macedonian too, and the rest, such as Kazakh, read like Russian.
function cyrillicLanguage(lines) {
  const text = lines.join('\n').toLowerCase().normalize('NFC');
  if (/[әғқңөұүһҳҷҗӣӯ]/.test(text)) return 'other';
  if (/[јљњђћџѓќѕ]/.test(text)) return 'serbian';
  if (/ў/.test(text) || (/і/.test(text) && /ы/.test(text))) return 'belarusian';
  if (/[іїєґ]/.test(text)) return 'ukrainian';
  // Russian only has ъ before these.
  return /ъ(?![еёюя])/.test(text) && !/[ыэё]/.test(text) ? 'bulgarian' : 'russian';
}

const isUpper = (letter) => letter !== undefined && /\p{Lu}/u.test(letter);

// All capitals only among others.
function cased(latin, letters, i) {
  if (!isUpper(letters[i])) return latin;
  return isUpper(letters[i - 1]) || isUpper(letters[i + 1]) ? latin.toUpperCase() : latin.slice(0, 1).toUpperCase() + latin.slice(1);
}

function cyrillicLetter(letter, before, after, language, forSync) {
  const hushed = /[жшчщ]/.test(before ?? ''), is = (...languages) => languages.includes(language);
  switch (letter) {
    case 'е':
      if (is('ukrainian', 'bulgarian', 'serbian')) return 'e';
      // As it is said, which word sync needs to find "ne" and "mne", but it reads wrong.
      if (forSync && is('russian') && !/[жшчщц]/.test(before ?? '')) return 'ye';
      return !before || /[аеёиоуыэюяіїєәөұүӣӯьъ]/.test(before) ? 'ye' : 'e';
    case 'ё': return hushed ? 'o' : 'yo';
    case 'ю': return hushed ? 'u' : 'yu';
    case 'я': return hushed ? 'a' : 'ya';
    case 'ь': return after === 'о' || after === 'и' ? 'y' : '';
    case 'ъ': return is('bulgarian') ? 'a' : '';
    case 'ў': return is('belarusian') ? 'w' : 'o';
    case 'и': return is('ukrainian') ? 'y' : 'i';
    case 'г': return is('ukrainian', 'belarusian') ? 'h' : 'g';
    case 'х': return is('bulgarian', 'serbian') ? 'h' : 'kh';
    case 'щ': return is('bulgarian') ? 'sht' : 'shch';
    default: return CYRILLIC[letter] ?? letter;
  }
}

function cyrillic(run, language, forSync) {
  const letters = [...run.replace(/[\u0300\u0301]/g, '')], lower = letters.map((letter) => letter.toLowerCase());
  const word = lower.join('');
  // The endings -ого and -его, and "сегодня".
  const withV = word.startsWith('сегодня') ? 2 : /[ое]го$/.test(word) && !WITH_G.includes(word) ? lower.length - 2 : -1;
  let output = '';
  lower.forEach((letter, i) => {
    let latin = cyrillicLetter(letter, lower[i - 1], lower[i + 1], language, forSync);
    if (language === 'russian') {
      if (letter === 'ч' && WITH_SH.includes(word)) latin = 'sh';
      if (letter === 'г' && i === withV) latin = 'v';
    }
    // As in "novye" and "novy".
    if (/y$/i.test(output) && latin[0] === 'y') latin = latin.slice(1);
    output += cased(latin, letters, i);
  });
  return output;
}

// MARK: Greek

const GREEK = {
  α: 'a', β: 'v', γ: 'g', δ: 'd', ε: 'e', ζ: 'z', η: 'i', θ: 'th', ι: 'i', κ: 'k', λ: 'l', μ: 'm', ν: 'n', ξ: 'x', ο: 'o',
  π: 'p', ρ: 'r', σ: 's', τ: 't', υ: 'i', φ: 'f', χ: 'h', ψ: 'ps', ω: 'o',
};
// First in a word, and later.
const GREEK_PAIRS = {
  μπ: ['b', 'mb'], ντ: ['d', 'nd'], γκ: ['g', 'ng'], γγ: ['ng', 'ng'], γχ: ['nh', 'nh'], γξ: ['nx', 'nx'],
};
const GREEK_VOWEL = /[αεηιουω]/;

// The sound that starts at a letter, and how many letters it takes.
function greekSound(letters, i) {
  const { base, accented } = letters[i], next = letters[i + 1], follower = letters[i + 2]?.base;
  const single = GREEK[base] ?? base;
  if (!next) return [single, 1];
  const pair = base + next.base;
  if (GREEK_PAIRS[pair]) return [GREEK_PAIRS[pair][i === 0 ? 0 : 1], 2];
  if (base === 'γ') return [GREEK_VOWEL.test(next.base) && /^(i$|e)/.test(greekSound(letters, i + 1)[0]) ? 'y' : single, 1];
  // An accent or a diaeresis keeps two vowels apart.
  if (accented || next.separate) return [single, 1];
  if (pair === 'αι') return ['e', 2];
  if (['ει', 'οι', 'υι'].includes(pair)) return ['i', 2];
  if (pair === 'ου') return ['ou', 2];
  if (['αυ', 'ευ', 'ηυ'].includes(pair)) {
    if (follower === 'φ' || follower === 'β') return [single, 2]; // the same sound again
    return [single + (!follower || /[θκξπστφχψ]/.test(follower) ? 'f' : 'v'), 2];
  }
  return [single, 1];
}

// As it is said today.
function greek(run) {
  const letters = [], cases = [];
  for (const character of run.normalize('NFD')) {
    const last = letters.at(-1);
    if (/[\u0300\u0301\u0342]/.test(character)) { if (last) last.accented = true; }
    else if (character === '\u0308') { if (last) last.separate = true; }
    else if (!/[\u0313\u0314\u0345\u0304\u0306]/.test(character)) {
      const base = character.toLowerCase();
      letters.push({ base: base === 'ς' ? 'σ' : base, accented: false, separate: false });
      cases.push(character);
    }
  }
  let output = '';
  for (let i = 0; i < letters.length;) {
    const [latin, length] = greekSound(letters, i);
    output += cased(latin, cases, i);
    i += length;
    if (latin !== 'y' || i >= letters.length) continue;
    // The y takes over an unstressed i before another vowel, as in "yati" for γιατί.
    const [glide, taken] = greekSound(letters, i), end = i + taken;
    if (glide === 'i' && !letters.slice(i, end).some(({ accented }) => accented) && GREEK_VOWEL.test(letters[end]?.base ?? '')) i = end;
  }
  return output;
}

// MARK: Armenian and Georgian

const ARMENIAN = {
  ա: 'a', բ: 'b', գ: 'g', դ: 'd', ե: 'e', զ: 'z', է: 'e', ը: 'y', թ: 't', ժ: 'zh', ի: 'i', լ: 'l', խ: 'kh', ծ: 'ts', կ: 'k', հ: 'h',
  ձ: 'dz', ղ: 'gh', ճ: 'ch', մ: 'm', յ: 'y', ն: 'n', շ: 'sh', ո: 'o', չ: 'ch', պ: 'p', ջ: 'j', ռ: 'r', ս: 's', վ: 'v', տ: 't',
  ր: 'r', ց: 'ts', ւ: 'v', փ: 'p', ք: 'k', օ: 'o', ֆ: 'f',
};
// Words that don't begin as others with their letter do: "who", "and" and the forms of "to be".
const ARMENIAN_WORDS = { ով: 'ov', և: 'yev', եմ: 'em', ենք: 'enk', եք: 'ek', են: 'en' };

// As in the east.
function armenian(run) {
  // The marks for stress and questions sit inside a word, on the vowel that is stressed.
  const ending = (run.includes('՝') ? ',' : '') + (run.includes('՞') ? '?' : '');
  const letters = [...run.replace(/[՚-՟]/g, '').replace(/եւ/g, 'և')], lower = letters.map((letter) => letter.toLowerCase());
  const word = lower.join('');
  if (ARMENIAN_WORDS[word]) return ARMENIAN_WORDS[word] + ending;
  let output = '';
  for (let i = 0; i < letters.length; i++) {
    const letter = lower[i];
    let latin = ARMENIAN[letter] ?? letter;
    if (letter === 'ո' && lower[i + 1] === 'ւ') latin = 'u';
    else if (letter === 'և') latin = !i || /[աեէըիոօւ]/.test(lower[i - 1]) ? 'yev' : 'ev';
    else if (!i && letter === 'ե') latin = 'ye';
    else if (!i && letter === 'ո') latin = 'vo';
    output += cased(latin, letters, i);
    if (latin === 'u') i++;
  }
  return output + ending;
}

const GEORGIAN = {
  ა: 'a', ბ: 'b', გ: 'g', დ: 'd', ე: 'e', ვ: 'v', ზ: 'z', თ: 't', ი: 'i', კ: 'k', ლ: 'l', მ: 'm', ნ: 'n', ო: 'o', პ: 'p', ჟ: 'zh',
  რ: 'r', ს: 's', ტ: 't', უ: 'u', ფ: 'p', ქ: 'k', ღ: 'gh', ყ: 'q', შ: 'sh', ჩ: 'ch', ც: 'ts', ძ: 'dz', წ: 'ts', ჭ: 'ch', ხ: 'kh',
  ჯ: 'j', ჰ: 'h',
};
const georgian = (run) => [...run.toLowerCase()].map((letter) => GEORGIAN[letter] ?? letter).join('');

// MARK: Dhivehi

// From U+0780, in the usual Latin spelling of the Maldives, as in "dhivehi" and "raajje".
const THAANA = ['h', 'sh', 'n', 'r', 'b', 'lh', 'k', '', 'v', 'm', 'f', 'dh', 'th', 'l', 'g', 'gn', 's', 'd', 'z', 't', 'y', 'p', 'j', 'ch',
  'th', 'h', 'kh', 'dh', 'z', 'sh', 's', 'dh', 't', 'z', '', 'gh', 'q', 'w', 'a', 'aa', 'i', 'ee', 'u', 'oo', 'e', 'ey', 'o', 'oa'];
const SUKUN = '\u07B0';

function dhivehi(run) {
  const letters = [...run];
  let output = '', doubles = false;
  letters.forEach((letter, i) => {
    const at = letter.codePointAt(0) - 0x780, isVowel = at >= 0x26 && at < 0x30;
    if (letter === SUKUN) return;
    let sound = letter === '\u07B1' ? 'n' : THAANA[at];
    if (sound === undefined) output += letter;
    else if (isVowel) output += sound;
    else {
      if (doubles) sound = sound.slice(0, 1) + sound;
      doubles = false;
      if (letters[i + 1] === SUKUN) {
        const isLast = i + 2 >= letters.length;
        // Without a vowel, these double the consonant after them, or end the word in a breath.
        if (letter === 'އ' || letter === 'ށ') {
          sound = isLast ? 'h' : '';
          doubles = !isLast;
        } else if (letter === 'ތ') {
          const afterI = output.endsWith('i');
          sound = isLast ? (afterI ? 'y' : 'iy') : afterI ? '' : 'i';
          doubles = !isLast;
        }
      }
      output += sound;
    }
  });
  return output;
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
const VOWEL = /^([aāiīuūeēoōĕŏæǣ]|ai|au|[rl]̥̄?)$/u;

const isVowel = (sound) => !!sound?.vowel;
const isConsonant = (sound) => !!sound && !sound.vowel && !sound.nasal && !sound.breaks;

// Sinhala has a layout of its own.
const SINHALA = new Map(Object.entries({
  0xD85: 'a ā æ ǣ i ī u ū ṛ ṝ ḷ ḹ e ē ai o ō au',
  0xD9A: 'k kh g gh ṅ n̆g c ch j jh ñ gn n̆j ṭ ṭh ḍ ḍh ṇ n̆ḍ t th d dh n - n̆d p ph b bh m m̆b y r - l - - v ś ṣ s h ḷ f',
  0xDCF: 'ā æ ǣ i ī u - ū - ṛ e ē ai o ō au ḷ',
  0xDF2: 'ṝ ḹ',
}).flatMap(([start, sounds]) => sounds.split(' ').map((sound, i) => [Number(start) + i, sound])));

function splitSinhala(word) {
  const sounds = [];
  const add = (text) => sounds.push({ text, vowel: VOWEL.test(text), nasal: text === 'ṁ', breaks: !/^\p{L}/u.test(text) });
  let inherent = false;
  const settle = () => {
    if (inherent) add('a');
    inherent = false;
  };
  for (const character of word) {
    const code = character.codePointAt(0), sound = SINHALA.get(code);
    if (code === 0xDCA) inherent = false;
    else if (code >= 0xDCF && sound) {
      inherent = false;
      add(sound);
    } else {
      settle();
      const isConsonant = code >= 0xD9A && code < 0xDCA && sound;
      // A nasal that begins a stop is a sound of its own.
      const parts = isConsonant && /^[nm]̆/.test(sound) ? [sound[0], sound.slice(2)] : isConsonant && sound === 'gn' ? ['g', 'n'] : [sound ?? { 0xD82: 'ṁ', 0xD83: 'ḥ' }[code] ?? character];
      parts.forEach(add);
      inherent = !!isConsonant;
    }
  }
  settle();
  return sounds;
}

function split(word, script) {
  if (script === 'sinhala') return splitSinhala(word);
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
      case 'ṛ': case 'ṝ': return script === 'sinhala' ? 'ru' : northern ? 'd' : 'r'; // a vowel in Sinhala
      case 'æ': case 'ǣ': return 'ae';
      case 'v': return script === 'sinhala' ? 'w' : 'v';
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
      case 't': return (malayalam || script === 'sinhala') && next?.text !== 't' ? 'th' : 't';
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
