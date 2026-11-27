import { PreprocessingConfig, PreprocessingStages } from '../types/absa';

const INDONESIAN_SLANG_DICT: Record<string, string> = {
  yg: 'yang',
  yng: 'yang',
  dgn: 'dengan',
  dg: 'dengan',
  utk: 'untuk',
  tuk: 'untuk',
  krn: 'karena',
  karna: 'karena',
  krena: 'karena',
  tdk: 'tidak',
  gak: 'tidak',
  ga: 'tidak',
  gk: 'tidak',
  nggak: 'tidak',
  ngga: 'tidak',
  nda: 'tidak',
  ndak: 'tidak',
  tak: 'tidak',
  enggak: 'tidak',
  engga: 'tidak',
  g: 'tidak',
  tp: 'tapi',
  tpi: 'tapi',
  sdh: 'sudah',
  udh: 'sudah',
  uda: 'sudah',
  udah: 'sudah',
  blm: 'belum',
  blum: 'belum',
  blom: 'belum',
  lg: 'lagi',
  lgi: 'lagi',
  jg: 'juga',
  jga: 'juga',
  sy: 'saya',
  sya: 'saya',
  aku: 'saya',
  aq: 'saya',
  gw: 'saya',
  gue: 'saya',
  km: 'kamu',
  kmu: 'kamu',
  lu: 'kamu',
  loe: 'kamu',
  dr: 'dari',
  dri: 'dari',
  dlm: 'dalam',
  sm: 'sama',
  sma: 'sama',
  pake: 'pakai',
  pke: 'pakai',
  pk: 'pakai',
  bgt: 'banget',
  bngt: 'banget',
  bnyak: 'banyak',
  bnyk: 'banyak',
  byk: 'banyak',
  klo: 'kalau',
  kl: 'kalau',
  klau: 'kalau',
  kalo: 'kalau',
  kalau: 'kalau',
  bs: 'bisa',
  bsa: 'bisa',
  bisa2: 'bisa',
  apk: 'aplikasi',
  app: 'aplikasi',
  apps: 'aplikasi',
  apl: 'aplikasi',
  aplikasinya: 'aplikasi',
  eror: 'error',
  err: 'error',
  lemot: 'lambat',
  lelet: 'lambat',
  lola: 'lambat',
  bgs: 'bagus',
  bgus: 'bagus',
  mantap: 'bagus',
  mantul: 'bagus',
  keren: 'bagus',
  oke: 'baik',
  ok: 'baik',
  sip: 'baik',
  good: 'bagus',
  nice: 'bagus',
  bad: 'buruk',
  jelek: 'buruk',
  jlek: 'buruk',
  parah: 'buruk',
  ancur: 'hancur',
  ribet: 'rumit',
  ruwet: 'rumit',
  susah: 'sulit',
  ssh: 'sulit',
  gampang: 'mudah',
  gmpang: 'mudah',
  smg: 'semoga',
  smga: 'semoga',
  mhn: 'mohon',
  tlg: 'tolong',
  tlng: 'tolong',
  bikin: 'buat',
  bkn: 'bukan',
  gini: 'begini',
  gt: 'begitu',
  gitu: 'begitu',
  gmn: 'bagaimana',
  gimana: 'bagaimana',
  knp: 'kenapa',
  knpa: 'kenapa',
  ap: 'apa',
  pa: 'apa',
  aja: 'saja',
  aj: 'saja',
  sj: 'saja',
  doang: 'saja',
  cuman: 'cuma',
  cmn: 'cuma',
  cm: 'cuma',
  skrg: 'sekarang',
  skrang: 'sekarang',
  skg: 'sekarang',
  ntr: 'nanti',
  ntar: 'nanti',
  bbrp: 'beberapa',
  brp: 'berapa',
  dpt: 'dapat',
  dapet: 'dapat',
  msuk: 'masuk',
  msk: 'masuk',
  kluar: 'keluar',
  buka: 'buka',
  kbuka: 'terbuka',
  kebuka: 'terbuka',
  sertif: 'sertifikat',
  sertipikat: 'sertifikat',
  vksn: 'vaksin',
  vaksinnya: 'vaksin',
  donlod: 'unduh',
  download: 'unduh',
  instal: 'pasang',
  install: 'pasang',
  apdet: 'perbarui',
  update: 'perbarui',
  login: 'masuk',
  log: 'masuk',
  signin: 'masuk',
  daftar: 'daftar',
  registrasi: 'daftar',
  regis: 'daftar',
  scan: 'pindai',
  checkin: 'masuk',
  barcode: 'kode',
  qr: 'kode',
  nik: 'nik',
  ktp: 'ktp',
  hp: 'ponsel',
  hape: 'ponsel',
  sinyal: 'jaringan',
  koneksi: 'jaringan',
  loading: 'muat',
  bug: 'kesalahan',
  bugs: 'kesalahan',
  crash: 'henti',
  force: 'paksa',
  close: 'tutup',
  fc: 'henti',
  blank: 'kosong',
  putih: 'kosong',
  bantu: 'bantu',
  bermanfaat: 'manfaat',
  guna: 'guna',
  berguna: 'guna',
  membantu: 'bantu',
  puas: 'puas',
  kecewa: 'kecewa',
  kesel: 'kesal',
  emosi: 'kesal',
  bintang: 'nilai',
  kasih: 'beri',
  ksh: 'beri',
  trs: 'terus',
  trus: 'terus',
  mulu: 'terus',
  melulu: 'terus',
  padahal: 'padahal',
  pdhl: 'padahal',
  emg: 'memang',
  emang: 'memang',
  mmg: 'memang',
  bener: 'benar',
  bnr: 'benar',
  benerin: 'perbaiki',
  perbaikin: 'perbaiki',
  fix: 'perbaiki',
  tolonglah: 'tolong',
  mohonlah: 'mohon',
  plis: 'tolong',
  please: 'tolong',
  thx: 'terima kasih',
  thanks: 'terima kasih',
  makasih: 'terima kasih',
  mksh: 'terima kasih',
  tq: 'terima kasih',
  min: 'admin',
  mimin: 'admin',
  dev: 'pengembang',
  developer: 'pengembang',
};

const NEGATION_WORDS = new Set([
  'tidak',
  'bukan',
  'jangan',
  'belum',
  'kurang',
  'tanpa',
  'anti',
  'gagal',
  'susah',
  'sulit',
]);

const INDONESIAN_STOPWORDS = new Set([
  'yang',
  'dan',
  'di',
  'ke',
  'dari',
  'ini',
  'itu',
  'untuk',
  'pada',
  'dengan',
  'adalah',
  'sebagai',
  'atau',
  'juga',
  'akan',
  'sudah',
  'telah',
  'bisa',
  'dapat',
  'ada',
  'saya',
  'aku',
  'kamu',
  'kita',
  'kami',
  'mereka',
  'dia',
  'nya',
  'lah',
  'kah',
  'pun',
  'saja',
  'hanya',
  'lagi',
  'masih',
  'sangat',
  'sekali',
  'banget',
  'lebih',
  'paling',
  'sama',
  'oleh',
  'karena',
  'sehingga',
  'jika',
  'kalau',
  'bila',
  'ketika',
  'saat',
  'waktu',
  'agar',
  'supaya',
  'tentang',
  'dalam',
  'luar',
  'atas',
  'bawah',
  'antara',
  'semua',
  'setiap',
  'beberapa',
  'banyak',
  'sedikit',
  'selalu',
  'sering',
  'pernah',
  'baru',
  'lama',
  'harus',
  'mau',
  'ingin',
  'perlu',
  'hal',
  'cara',
  'apa',
  'siapa',
  'mana',
  'bagaimana',
  'kenapa',
  'mengapa',
  'kapan',
  'berapa',
  'ya',
  'iya',
  'sih',
  'dong',
  'deh',
  'kok',
  'nih',
  'tuh',
  'mah',
  'kan',
  'yak',
  'yaitu',
  'yakni',
  'bahwa',
  'tersebut',
  'bagi',
  'secara',
  'seperti',
  'namun',
  'tetapi',
  'tapi',
  'padahal',
  'sedangkan',
  'melainkan',
  'serta',
  'maupun',
  'hingga',
  'sampai',
  'sejak',
  'selama',
  'setelah',
  'sebelum',
  'sesudah',
  'lalu',
  'kemudian',
  'terus',
  'pun',
  'para',
  'si',
  'sang',
  'buah',
  'orang',
  'buat',
  'jadi',
  'menjadi',
  'memang',
  'bahkan',
  'apalagi',
  'misal',
  'misalnya',
  'contoh',
  'sekitar',
  'cukup',
  'terlalu',
  'agak',
  'hampir',
  'kali',
  'pertama',
  'kedua',
  'ketiga',
  'lain',
  'lainnya',
  'dll',
  'dsb',
  'dst',
]);

// Lightweight Indonesian suffix/prefix stemmer (Nazief-Adriani inspired for fast client-side ABSA)
export function stemIndonesianWord(word: string): string {
  if (word.length <= 4) return word;
  let w = word;

  // Step 1: Particles (-lah, -kah, -tah, -pun)
  w = w.replace(/(lah|kah|tah|pun)$/, '');
  if (w.length <= 4) return w;

  // Step 2: Possessive pronouns (-ku, -mu, -nya)
  w = w.replace(/(ku|mu|nya)$/, '');
  if (w.length <= 4) return w;

  // Step 3: Derivation suffixes (-kan, -an, -i)
  if (w.endsWith('kan') && w.length > 6) {
    w = w.slice(0, -3);
  } else if (w.endsWith('an') && w.length > 5) {
    w = w.slice(0, -2);
  } else if (w.endsWith('i') && w.length > 5 && !w.endsWith('si') && !w.endsWith('ti')) {
    w = w.slice(0, -1);
  }

  if (w.length <= 4) return w;

  // Step 4: Common prefixes (meng-, meny-, mem-, men-, me-, peng-, peny-, pem-, pen-, pe-, di-, ke-, ter-, ber-, se-)
  if (w.startsWith('meng') && w.length > 7) {
    w = w.slice(4);
  } else if (w.startsWith('meny') && w.length > 7) {
    w = 's' + w.slice(4);
  } else if (w.startsWith('mem') && w.length > 6) {
    w = w.slice(3);
  } else if (w.startsWith('men') && w.length > 6) {
    w = w.slice(3);
  } else if (w.startsWith('me') && w.length > 6) {
    w = w.slice(2);
  } else if (w.startsWith('peng') && w.length > 7) {
    w = w.slice(4);
  } else if (w.startsWith('peny') && w.length > 7) {
    w = 's' + w.slice(4);
  } else if (w.startsWith('pem') && w.length > 6) {
    w = w.slice(3);
  } else if (w.startsWith('pen') && w.length > 6) {
    w = w.slice(3);
  } else if (w.startsWith('ber') && w.length > 6) {
    w = w.slice(3);
  } else if (w.startsWith('ter') && w.length > 6) {
    w = w.slice(3);
  } else if (w.startsWith('di') && w.length > 5) {
    w = w.slice(2);
  } else if (w.startsWith('ke') && w.length > 5) {
    w = w.slice(2);
  } else if (w.startsWith('se') && w.length > 5) {
    w = w.slice(2);
  }

  return w.length >= 3 ? w : word;
}

export function runPreprocessingPipeline(
  rawText: string,
  config: PreprocessingConfig
): PreprocessingStages {
  const original = rawText ?? '';

  // 1. Case Folding
  const afterCaseFolding = config.caseFolding ? original.toLowerCase() : original;

  // 2. Cleaning
  let afterCleaning = afterCaseFolding;
  if (config.cleaning) {
    afterCleaning = afterCleaning
      .replace(/https?:\/\/\S+|www\.\S+/gi, ' ')
      .replace(/[@#][\w-]+/g, ' ')
      .replace(/&[a-z]+;/gi, ' ')
      .replace(/[\r\n\t]+/g, ' ');

    if (config.removeNumbers) {
      afterCleaning = afterCleaning.replace(/\d+/g, ' ');
    }

    afterCleaning = afterCleaning
      .replace(/[^a-zA-Z0-9\s]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  } else {
    afterCleaning = afterCleaning.replace(/\s+/g, ' ').trim();
  }

  // Collapse repeated characters like "baguuuusss" -> "bagus" (max 2 -> 1 or 2)
  const collapseRepeated = (token: string) => token.replace(/(.)\1{2,}/g, '$1');

  // 3. Normalization
  let tokens = afterCleaning.length > 0 ? afterCleaning.split(/\s+/) : [];
  if (config.normalization) {
    tokens = tokens.flatMap((t) => {
      const collapsed = collapseRepeated(t);
      const mapped = INDONESIAN_SLANG_DICT[t] ?? INDONESIAN_SLANG_DICT[collapsed] ?? collapsed;
      return mapped.split(/\s+/);
    });
  }
  const afterNormalization = tokens.join(' ');

  // 4. Stopword Removal
  if (config.stopwordRemoval) {
    tokens = tokens.filter((t) => {
      if (t.length <= 1) return false;
      if (config.preserveNegations && NEGATION_WORDS.has(t.toLowerCase())) return true;
      return !INDONESIAN_STOPWORDS.has(t.toLowerCase());
    });
  } else {
    tokens = tokens.filter((t) => t.length > 0);
  }
  const afterStopwords = tokens.join(' ');

  // 5. Stemming
  if (config.stemming) {
    tokens = tokens.map((t) => {
      if (config.preserveNegations && NEGATION_WORDS.has(t.toLowerCase())) {
        return t;
      }
      return stemIndonesianWord(t.toLowerCase());
    });
  }
  const afterStemming = tokens.join(' ');

  return {
    original,
    afterCaseFolding,
    afterCleaning,
    afterNormalization,
    afterStopwords,
    afterStemming,
    tokens: tokens.filter((t) => t.length > 0),
  };
}

const RE_URL = /https?:\/\/\S+|www\.\S+/gi;
const RE_MENTION = /[@#][\w-]+/g;
const RE_ENTITY = /&[a-z]+;/gi;
const RE_WS = /[\r\n\t]+/g;
const RE_NUM = /\d+/g;
const RE_NON_ALNUM = /[^a-zA-Z0-9\s]/g;
const RE_REPEAT = /(.)\1{2,}/g;
const RE_LOWER_ALNUM_SPACE = /^[a-z0-9\s]+$/;
const RE_ALNUM_SPACE = /^[a-zA-Z0-9\s]+$/;

export function fastPreprocessRow(
  rawText: string,
  config: PreprocessingConfig,
  isPreprocessedColumn: boolean
): { finalText: string; tokenCount: number } {
  if (!rawText) return { finalText: '', tokenCount: 0 };

  let text = rawText;

  // Ultra-fast path when input is already from the dataset's `preprocess` column
  // and only standard lowercase/cleaning is needed
  if (
    isPreprocessedColumn &&
    !config.stemming &&
    !config.normalization &&
    !config.stopwordRemoval &&
    !config.removeNumbers &&
    RE_LOWER_ALNUM_SPACE.test(text)
  ) {
    const cleaned = config.caseFolding ? text.toLowerCase().trim() : text.trim();
    if (!cleaned) return { finalText: '', tokenCount: 0 };
    let count = 1;
    let inSpace = false;
    for (let i = 0; i < cleaned.length; i++) {
      if (cleaned.charCodeAt(i) <= 32) {
        if (!inSpace) inSpace = true;
      } else if (inSpace) {
        count++;
        inSpace = false;
      }
    }
    return { finalText: cleaned, tokenCount: count };
  }

  if (config.caseFolding) {
    text = text.toLowerCase();
  }

  if (config.cleaning) {
    // Skip 4 expensive regex passes if text only has ASCII alnum + whitespace
    if (!RE_ALNUM_SPACE.test(text)) {
      text = text
        .replace(RE_URL, ' ')
        .replace(RE_MENTION, ' ')
        .replace(RE_ENTITY, ' ')
        .replace(RE_WS, ' ')
        .replace(RE_NON_ALNUM, ' ');
    }
    if (config.removeNumbers) {
      // Only run number regex if a digit is actually present
      for (let i = 0; i < text.length; i++) {
        const ch = text.charCodeAt(i);
        if (ch >= 48 && ch <= 57) {
          text = text.replace(RE_NUM, ' ');
          break;
        }
      }
    }
  }

  // Zero-array-split whitespace token scan
  let finalText = '';
  let tokenCount = 0;
  const len = text.length;
  let start = -1;

  for (let i = 0; i <= len; i++) {
    const isSpace = i === len || text.charCodeAt(i) <= 32;
    if (!isSpace) {
      if (start === -1) start = i;
    } else if (start !== -1) {
      let tok = text.slice(start, i);
      start = -1;

      if (config.normalization) {
        const collapsed = tok.replace(RE_REPEAT, '$1');
        const mapped = INDONESIAN_SLANG_DICT[tok] ?? INDONESIAN_SLANG_DICT[collapsed];
        if (mapped) {
          const spaceIdx = mapped.indexOf(' ');
          if (spaceIdx !== -1) {
            const p1 = mapped.slice(0, spaceIdx);
            const p2 = mapped.slice(spaceIdx + 1);
            const r1 = processSingleToken(p1, config, true);
            if (r1) {
              finalText = tokenCount === 0 ? r1 : finalText + ' ' + r1;
              tokenCount++;
            }
            const r2 = processSingleToken(p2, config, true);
            if (r2) {
              finalText = tokenCount === 0 ? r2 : finalText + ' ' + r2;
              tokenCount++;
            }
            continue;
          }
          tok = mapped;
        } else {
          tok = collapsed;
        }
      }

      const processed = processSingleToken(tok, config, config.caseFolding);
      if (processed) {
        finalText = tokenCount === 0 ? processed : finalText + ' ' + processed;
        tokenCount++;
      }
    }
  }

  return { finalText, tokenCount };
}

function processSingleToken(
  tok: string,
  config: PreprocessingConfig,
  alreadyLower: boolean
): string {
  if (!tok) return '';
  const lower = alreadyLower ? tok : tok.toLowerCase();
  if (config.stopwordRemoval) {
    if (tok.length <= 1) return '';
    if (!(config.preserveNegations && NEGATION_WORDS.has(lower))) {
      if (INDONESIAN_STOPWORDS.has(lower)) return '';
    }
  }
  if (config.stemming) {
    if (config.preserveNegations && NEGATION_WORDS.has(lower)) {
      return tok;
    }
    return stemIndonesianWord(lower);
  }
  return tok;
}
