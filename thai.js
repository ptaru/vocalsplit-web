// Port of VidCore's ThaiRomanisation.swift: Thai and Lao as they sound. The Royal Institute's spelling without tones, except "j"
// for จ, which it writes as "ch".
//
// Thai leaves out some vowels and writes others before, above or around their consonant, so where each syllable begins depends on
// the whole word. `read` takes the cheapest way to split a text. The browser finds the words, but it cuts up names and words it
// doesn't know, so a syllable may run over the end of one at a cost. It also takes some phrases for one word, so syllables are
// written apart, as karaoke does. Only one without a written vowel joins the next, as in "sanuk".
//
// Word sync uses these spellings too. VidCore keeps the system's for Thai, which browsers don't have; both place words equally well.

const table = (rows) => new Map(Object.entries(rows).flatMap(([letters, latin]) => [...letters].map((letter) => [letter, latin])));
// A consonant must end the syllable. 1 is for one that can, and 0 for none.
const NEEDED = 2;

// `rimes` are by the vowel written before the consonants, or a space if there is none: what follows the consonants that begin a
// syllable, how it sounds, whether a consonant ends it, and its cost.
const THAI = {
  tones: /[\u0E48-\u0E4B]/, silencer: '\u0E4C',
  initials: table({ ก: 'k', ขฃคฅฆ: 'kh', ง: 'ng', จ: 'j', ฉชฌ: 'ch', ซศษส: 's', ญย: 'y', ฎด: 'd', ฏต: 't', ฐฑฒถทธ: 'th',
    ณน: 'n', บ: 'b', ป: 'p', ผพภ: 'ph', ฝฟ: 'f', ม: 'm', ร: 'r', ลฬ: 'l', ว: 'w', หฮ: 'h', อ: '' }),
  finals: table({ กขคฆ: 'k', ง: 'ng', จชซฌฎฏฐฑฒดตถทธศษส: 't', บปผพฟภ: 'p', ญณนรลฬ: 'n', ม: 'm', ย: 'y', ว: 'w' }),
  rimes: {
    ' ': [['ัวะ', 'ua', 0], ['ัว', 'ua', 0], ['ั', 'a', 2], ['รร', 'a', 1], ['ำ', 'am', 0], ['ะ', 'a', 0], ['า', 'a', 1], ['ิ',
      'i', 1], ['ี', 'i', 1], ['ึ', 'ue', 1], ['ือ', 'ue', 0], ['ื', 'ue', 2], ['ุ', 'u', 1], ['ู', 'u', 1], ['็อ', 'o', 2],
      ['อ', 'o', 1], ['ว', 'ua', 2], ['', 'o', 2, 0.6], ['', 'a', 0, 1]],
    'เ': [['ียะ', 'ia', 0], ['ีย', 'ia', 1], ['ือะ', 'uea', 0], ['ือ', 'uea', 1], ['ิ', 'oe', 2], ['อะ', 'oe', 0], ['อ', 'oe',
      1], ['าะ', 'o', 0], ['า', 'ao', 0], ['ะ', 'e', 0], ['็', 'e', 2], ['', 'e', 1]],
    'แ': [['ะ', 'ae', 0], ['็', 'ae', 2], ['', 'ae', 1]],
    'โ': [['ะ', 'o', 0], ['', 'o', 1]],
    'ไ': [['ย', 'ai', 0, 0.1], ['', 'ai', 0]],
    'ใ': [['', 'ai', 0]],
  },
};
// Lao writes every vowel.
const LAO = {
  tones: /[\u0EC8-\u0ECB]/, silencer: '\u0ECC',
  initials: table({ ກ: 'k', ຂຄ: 'kh', ງ: 'ng', ຈ: 'j', ສຊ: 's', ຍ: 'ny', ດ: 'd', ຕ: 't', ຖທ: 'th', ນ: 'n', ບ: 'b', ປ: 'p',
    ຜພ: 'ph', ຝຟ: 'f', ມ: 'm', ຢ: 'y', ຣ: 'r', ລ: 'l', ວ: 'v', ຫຮ: 'h', ອ: '' }),
  finals: table({ ກ: 'k', ງ: 'ng', ດ: 't', ບ: 'p', ນ: 'n', ມ: 'm', ຍຽ: 'y', ວ: 'w', ຟ: 'f', ຣລ: 'n' }),
  rimes: {
    ' ': [['ົວະ', 'ua', 0], ['ົວ', 'ua', 0], ['ົ', 'o', 2], ['ັ', 'a', 2], ['ຳ', 'am', 0], ['ໍາ', 'am', 0], ['ະ', 'a', 0],
      ['າ', 'a', 1], ['ິ', 'i', 1], ['ີ', 'i', 1], ['ຶ', 'ue', 1], ['ື', 'ue', 1], ['ຸ', 'u', 1], ['ູ', 'u', 1], ['ໍ', 'o', 1],
      ['ັອ', 'o', 2], ['ອ', 'o', 2], ['ວ', 'ua', 2], ['ຽ', 'ia', 2]],
    'ເ': [['ັຍ', 'ia', 0], ['ຍ', 'ia', 0], ['ຶອ', 'uea', 1], ['ືອ', 'uea', 1], ['ິ', 'oe', 1], ['ີ', 'oe', 1], ['ົາ', 'ao', 0],
      ['າະ', 'o', 0], ['ະ', 'e', 0], ['ັ', 'e', 2], ['', 'e', 1]],
    'ແ': [['ະ', 'ae', 0], ['ັ', 'ae', 2], ['', 'ae', 1]],
    'ໂ': [['ະ', 'o', 0], ['', 'o', 1]],
    'ໄ': [['', 'ai', 0]],
    'ໃ': [['', 'ai', 0]],
  },
};
const CLUSTERS = { ก: 'รลว', ข: 'รลว', ค: 'รลว', ต: 'ร', ป: 'รล', พ: 'รล', ผ: 'ล', บ: 'รล', ด: 'ร', ฟ: 'รล' };
// Written as the letters they stand for.
const WRITTEN = { ฤ: 'รึ', ໜ: 'ຫນ', ໝ: 'ຫມ', '\u0EBC': 'ລ' };
// Words that don't sound as they are spelt. They are also found inside longer ones.
const IRREGULAR = Object.entries({
  ก็: 'ko', จริง: 'jing', โทร: 'tho', เพชร: 'phet', สามารถ: 'samat', พลัง: 'phalang', ปรารถนา: 'prat thana', ทรมาน: 'thoraman',
  ธรรมชาติ: 'thammachat', ธรรมดา: 'thammada', เหตุ: 'het', อังกฤษ: 'ang krit', 'ผลไม้': 'phonlamai', ภูมิ: 'phum',
  ปกติ: 'pakati', ชนบท: 'chonnabot', วิทยุ: 'witthayu', พรหม: 'phrom', เกียรติ: 'kiat', บริ: 'bori', กษัตริย์: 'kasat',
  สุขภาพ: 'sukkhaphap', เผชิญ: 'phachoen', รัฐบาล: 'ratthaban', ศีรษะ: 'sisa', นิทรา: 'nitthra', จันทรา: 'janthra',
  จินตนา: 'jintana', อนุ: 'anu',
}).map(([word, latin]) => ({ ...lettersOf([word], THAI), latin }));

// A word's letters, without those that are silenced, and whether each carries a tone mark. That is always the last consonant
// before the vowel's sound. `ends` has whether a word ends before each letter, and one more for the end.
function lettersOf(words, { tones, silencer, initials }) {
  const letters = [], toned = [], counts = [];
  const drop = () => { toned.pop(); return letters.pop(); };
  for (const word of words) {
    for (const character of word) {
      if (tones.test(character)) {
        const last = letters.findLastIndex((letter) => initials.has(letter));
        if (last >= 0) toned[last] = true;
      } else if (character === silencer) {
        // It silences the consonant before it with any vowel on it, and a second consonant in จันทร์ and ศาสตร์.
        while (letters.length && !initials.has(letters.at(-1))) drop();
        if (drop() === 'ร' && letters.length > 2 && 'ตทด'.includes(letters.at(-1)) && initials.has(letters.at(-2))) drop();
      } else {
        const digit = /[\u0E50-\u0E59\u0ED0-\u0ED9]/.test(character) ? String((character.codePointAt(0) & 0x7F) - 0x50) : null;
        for (const letter of digit ?? WRITTEN[character] ?? character) {
          letters.push(letter);
          toned.push(false);
        }
      }
    }
    counts.push(letters.length);
  }
  const ends = Array(letters.length + 1).fill(false);
  counts.forEach((end, i) => {
    const start = counts[i - 1] ?? 0;
    if (end > letters.length) return;
    ends[end] = true;
    // A consonant on its own may well belong to the word before.
    if (end === start + 1 && start > 0 && letters[start] !== 'ณ' && initials.has(letters[start])) ends[start] = false;
  });
  ends[letters.length] = true;
  return { letters, toned, ends };
}

const startsWith = (list, at, part) => part.every((item, i) => list[at + i] === item);

// The consonants that can begin a syllable: [how many, how they sound, cost].
function onsets(letters, toned, at, afterVowel, script) {
  const first = letters[at], next = letters[at + 1], { initials } = script;
  if (!initials.has(first)) return [];
  const sound = initials.get(first), second = initials.get(next), found = [[1, sound, 0]];
  if (toned[at] || second === undefined) return found;
  if (script === LAO) {
    if (first === 'ຫ' && 'ງຍນມຣລວ'.includes(next)) found.push([2, second, 0]);
    if (next === 'ວ' && 'ກຂຄ'.includes(first)) found.push([2, `${sound}w`, 0]);
    return found;
  }
  const isSonorant = 'งญณนมยรลว'.includes(next);
  if (first === 'ห' && isSonorant) found.push([2, second, 0]);
  // Only อย่า, อยู่, อย่าง and อยาก.
  if (first === 'อ' && next === 'ย' && (toned[at + 1] || startsWith(letters, at + 2, ['า', 'ก']))) found.push([2, 'y', 0]);
  // In a compound such as แอบรัก, the first of the two ends the syllable before, but not in กว่า and ความ.
  if (CLUSTERS[first]?.includes(next)) found.push([2, sound + second, next === 'ว' && letters[at + 2] === 'า' ? 0 : 0.1]);
  else if (next === 'ร' && 'ทสศซ'.includes(first)) found.push([2, 's', 0]);
  // Two syllables share the vowel's sign, as in เสมอ and แสดง.
  else if (afterVowel && 'กขจฉตถผฝสศอ'.includes(first)) found.push([2, `${sound}a${second}`, isSonorant ? 0.8 : 1.5]);
  return found;
}

function closed(vowel, final, hasMarks) {
  if (final === 'y') return vowel === 'e' && !hasMarks ? 'oei' : `${vowel}i`;
  if (final === 'w') return vowel === 'i' ? 'iw' : `${vowel}o`;
  return vowel + final;
}

// Gives `found(end, latin, joins, cost)` every syllable that can begin at `start`.
function syllables(letters, toned, ends, start, script, found) {
  const { initials, finals, rimes } = script;
  const lead = rimes[letters[start]] ? letters[start] : null, first = lead ? start + 1 : start;
  for (const [length, onset, onsetCost] of onsets(letters, toned, first, !!lead, script)) {
    const after = first + length;
    for (const [written, vowel, final, rimeCost = 0] of rimes[lead ?? ' ']) {
      const marks = [...written], end = after + marks.length, cost = onsetCost + rimeCost;
      // The vowel "ua" and the "o" of รร are written with consonants, which have no tone mark there.
      if (!startsWith(letters, after, marks) || toned.slice(after, end).includes(true)) continue;
      if (final !== NEEDED) {
        // An unwritten "a" needs something after it, unless it is a word such as ณ.
        const isBare = !lead && !marks.length;
        if (!isBare || (!toned[after - 1] && length === 1 && (!ends[end] || ends[start] || !start))) {
          // Most consonants on their own are cut from a word that the browser doesn't know. Few words begin with one of these and an
          // unwritten vowel, so it more likely ends the syllable before.
          const cut = isBare && ends[end] && letters[start] !== 'ณ' ? 0.5 : 0, rare = isBare && 'งนมยรลวอ'.includes(letters[start]) ? 0.2 : 0;
          found(end, onset + (written === 'รร' ? 'an' : vowel), isBare, cost + cut + rare);
        }
      }
      const ending = finals.get(letters[end]);
      if (!final || toned[end] || !ending) continue;
      const latin = onset + closed(vowel, ending, marks.length > 0);
      found(end + 1, latin, false, cost);
      if (script === LAO || !ends[end + 2]) continue;
      const last = letters[end + 1];
      if (initials.has(last)) {
        // Silent, as in มิตร and พุทธ. Others, such as อักษร, usually have another syllable.
        const isUsual = (last === 'ร' && 'ตท'.includes(letters[end])) || (finals.get(last) === 't' && ending === 't');
        found(end + 2, latin, false, cost + (isUsual ? 0.3 : 2.5));
      } else if ('ิุ'.includes(last) && letters[end] === 'ต' && (lead || ['า', 'ั'].includes(marks[0]))) {
        found(end + 2, latin, false, cost + 0.3); // ชาติ and เหตุ
      }
    }
  }
}

function read(words, script) {
  const { letters, toned, ends } = lettersOf(words, script);
  // The cheapest spelling from each letter on.
  const best = Array(letters.length + 1).fill({ cost: 0, latin: [] });
  for (let start = letters.length - 1; start >= 0; start--) {
    // Anything that can't be read costs more than any way to read it.
    const unread = script.initials.get(letters[start]) ?? (/[0-9]/.test(letters[start]) ? letters[start] : '');
    let cheapest = { cost: best[start + 1].cost + 10, latin: [[unread, true], ...best[start + 1].latin] };
    const add = (end, latin, joins, cost) => {
      const total = best[end].cost + cost + 1 + (ends.slice(start + 1, end).includes(true) ? 2.1 : 0);
      if (total < cheapest.cost) cheapest = { cost: total, latin: [[latin, joins], ...best[end].latin] };
    };
    syllables(letters, toned, ends, start, script, add);
    if (script === THAI) for (const known of IRREGULAR) {
      if (startsWith(letters, start, known.letters) && startsWith(toned, start, known.toned)) add(start + known.letters.length, known.latin, false, -0.1);
    }
    best[start] = cheapest;
  }
  let text = '', joins = true;
  for (const [latin, next] of best[0].latin) {
    if (!joins) text += ' ';
    else if (/[aeiou]$/.test(text) && /^[aeiou]/.test(latin)) text += '-'; // as in "sa-at"
    text += latin;
    joins = next;
  }
  return text.trim();
}

const segmenter = globalThis.Intl?.Segmenter && new Intl.Segmenter('th', { granularity: 'word' });
const wordsIn = (text) => (segmenter ? [...segmenter.segment(text)].map(({ segment }) => segment) : [text]);

export const thaiOrLao = (text, isLao) => read(wordsIn(text), isLao ? LAO : THAI);

const REPEAT = /[ๆໆ]/, LETTER = /(?![ๆໆ])[\u0E01-\u0EDF]/;

// The text with each repeat sign replaced by the word it repeats, which for one at the start is the last of `previous`.
export function expandRepeats(text, previous = '') {
  if (!REPEAT.test(text)) return text;
  let last = wordsIn(previous).findLast((word) => LETTER.test(word)) ?? '', output = '';
  for (const piece of wordsIn(text).flatMap((word) => word.split(/([ๆໆ])/)).filter(Boolean)) {
    if (REPEAT.test(piece)) output += !output || /\s$/.test(output) ? last : ` ${last}`;
    else {
      output += piece;
      if (LETTER.test(piece)) last = piece;
    }
  }
  return output;
}
