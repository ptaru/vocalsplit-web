import assert from 'node:assert/strict';
import {romanise} from '../romanise.js';

// The same spellings as VidCore's LyricsRomanisationTests.
const check = async (...cases) => {
  for (const [text, latin] of cases) assert.equal((await romanise([text]))?.[0] ?? null, latin, text);
};

// What was there before the scripts below.
await check(['ఎక్కడో పుట్టి', 'ekkado putti'], ['दिल चाहता है', 'dil chaahta hai'], ['같이 좋아', 'gachi joa'], ['月亮', 'yueliang'],
  ['Я люблю тебя, Москва', 'Ya lyublyu tebya, Moskva'], ['Γεια σου, και ναι', 'Ya sou, ke ne'], ['Hello café', null], ['حبيبي', null], ['אהבה', null]);

await check(['Սեր իմ, աչքեր', 'Ser im, achker'], ['քո երազ', 'ko yeraz'], ['ոսկի որ սիրո', 'voski vor siro'], ['ով և եմ', 'ov yev em'],
  ['ինչո՞ւ սիրո՛ւմ եմ։', 'inchu? sirum em.'], ['Երևան Ուկրաինա Չեխիա', 'Yerevan Ukraina Chekhia']);
await check(['სიყვარული, ჩემი გული', 'siqvaruli, chemi guli'], ['წვიმა ღამე ჭირი', 'tsvima ghame chiri']);
await check(['ආදරය ඔබ', 'aadaraya oba'], ['හදවත වතුර', 'hadawatha wathura'], ['අත්තම්මා', 'atthamma'], ['ඇස් රෑ', 'aes rae'],
  ['ලංකා', 'lanka'], ['කෘෂි', 'krushi']);
await check(['ދިވެހި ލޯބި', 'dhivehi loabi'], ['ރާއްޖެ', 'raajje'], ['އަހަރެން', 'aharen'], ['ހިތް ރަށް', 'hiy rah']);

// Thai: unwritten vowels, silent letters, vowels around their consonants, and irregular words.
await check(['สนุก สบาย ถนน ขนม', 'sanuk sabai thanon khanom'], ['เสมอ แสดง เจริญ เวลา', 'samoe sadaeng jaroen we la'],
  ['จันทร์ ศาสตร์ ศักดิ์ ทุกข์', 'jan sat sak thuk'], ['ชาติ มิตร พุทธ', 'chat mit phut'], ['เธอ เดิน เลย เงิน', 'thoe doen loei ngoen'],
  ['ความจริง ก็เพราะว่า', 'khwam jing ko phro wa'], ['พลัง พลั้ง', 'phalang phlang'], ['ฉันรักเธอ', 'chan rak thoe'],
  ['Babyเธอ love', 'Baby thoe love'], ['จริงๆ เบา ๆ', 'jing jing bao bao'], ['กรุงเทพฯ ๒๕', 'krung thep 25']);
// Compounds, and words that are cut in the wrong place.
await check(['เป็นคนที่เคยแอบรัก', 'pen khon thi khoei aep rak'], ['ทุกวัน ดีกว่า', 'thuk wan di kwa'], ['มีด', 'mit'], ['ขออนุญาต', 'kho anu yat'], ['เฮอร์ไมโอนี่', 'hoe mai o ni']);
// A repeat sign may be a word of its own.
assert.deepEqual(await romanise(['ดี จริง', 'ๆ']), ['di jing', 'jing']);

await check(['ຂ້ອຍຮັກເຈົ້າ', 'khoi hak jao'], ['ສະບາຍດີ', 'sa bai di'], ['ເມືອງລາວ', 'mueang lao'], ['ຫຼາຍ ໝູ່ ຄວາມ', 'lai mu khwam'],
  ['ຍິ້ມໆ', 'nyim nyim'], ['ເອ\u200Bສະ\u200Bວາ', 'e sa va']);
console.log('Romanisation matches VidCore');
