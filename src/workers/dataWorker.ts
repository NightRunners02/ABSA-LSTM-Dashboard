import Papa from 'papaparse';
import {
  ClassificationPrediction,
  ColumnMapping,
  DatasetValidationReport,
  OverviewSummary,
  PreparedTrainingPayload,
  PreprocessingConfig,
  PreprocessingSummary,
  ProcessedRowPreview,
  RawCsvMeta,
  ReviewRecord,
} from '../types/absa';
import {
  autoDetectColumnMapping,
  detectHeaderDelimiter,
} from '../utils/csvParser';
import { fastPreprocessRow, runPreprocessingPipeline } from '../utils/preprocessing';
import { isNegativeLabel, isPositiveLabel } from '../utils/formatters';

interface PredArrayStore {
  testPositions: Int32Array;
  aspectIds: Int32Array;
  actualLabelIds: Int32Array;
  predLabelIds: Uint8Array;
  predConfidences: Float32Array;
  labels: string[];
  aspects: string[];
  totalCount: number;
  correctTotal: number;
}

interface WorkerState {
  meta: RawCsvMeta | null;
  headers: string[];
  columns: string[][];
  totalRawRows: number;
  mapping: ColumnMapping;
  activeIndices: Int32Array;
  duplicateFlags: Uint8Array;
  missingFlags: Uint8Array; // bitmask: 1=comment, 2=preprocess, 4=sentiment, 8=aspect, 16=empty
  preprocessingConfig: PreprocessingConfig;
  processedTexts: string[];
  tokenCounts: Uint16Array;
  usedSources: Uint8Array; // 1 = preprocess, 0 = comment
  vocabSummary: PreprocessingSummary | null;
  validationReport: DatasetValidationReport | null;
  overviewSummary: OverviewSummary | null;
  // Legacy object store (fallback) + fast TypedArray store
  predictions: ClassificationPrediction[];
  pendingTestPositions: Int32Array | null;
  pendingTestAspectIds: Int32Array | null;
  pendingTestLabelIds: Int32Array | null;
  pendingLabels: string[];
  pendingAspects: string[];
  predStore: PredArrayStore | null;
  // Query caches so paging through 500k+ rows or 100k+ predictions is O(1) instant
  datasetSearchCache: { key: string; indices: Int32Array } | null;
  predFilterCache: { key: string; indices: Int32Array; correctCount: number } | null;
  supabaseStreamMeta: {
    fileName: string;
    fileSizeBytes: number;
    detectedDelimiter: string;
    headers: string[];
    columns: string[][];
    expectedRows: number;
    loadedCount: number;
    cIdx: number;
    pIdx: number;
    sIdx: number;
    aIdx: number;
    columnMapping?: Partial<ColumnMapping>;
  } | null;
}

const state: WorkerState = {
  meta: null,
  headers: [],
  columns: [],
  totalRawRows: 0,
  mapping: { comment: '', preprocess: '', sentiment: '', aspect: '' },
  activeIndices: new Int32Array(0),
  duplicateFlags: new Uint8Array(0),
  missingFlags: new Uint8Array(0),
  preprocessingConfig: {
    inputSource: 'prefer_preprocess',
    caseFolding: true,
    cleaning: true,
    removeNumbers: true,
    normalization: true,
    stopwordRemoval: true,
    preserveNegations: true,
    stemming: false,
  },
  processedTexts: [],
  tokenCounts: new Uint16Array(0),
  usedSources: new Uint8Array(0),
  vocabSummary: null,
  validationReport: null,
  overviewSummary: null,
  predictions: [],
  pendingTestPositions: null,
  pendingTestAspectIds: null,
  pendingTestLabelIds: null,
  pendingLabels: [],
  pendingAspects: [],
  predStore: null,
  datasetSearchCache: null,
  predFilterCache: null,
  supabaseStreamMeta: null,
};

// Ultra-fast zero-closure 53-bit dual-hash for instant duplicate detection across 500k+ rows
function fastDualHash(a: string, b: string, c: string): number {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;

  const aLen = a.length;
  for (let i = 0; i < aLen; i++) {
    const code = a.charCodeAt(i);
    const low = code >= 65 && code <= 90 ? code + 32 : code;
    h1 = Math.imul(h1 ^ low, 0x01000193);
    h2 = Math.imul(h2 ^ low ^ (i & 0xff), 0x85ebca6b);
  }
  h1 ^= 0xff;
  const bLen = b.length;
  for (let i = 0; i < bLen; i++) {
    const code = b.charCodeAt(i);
    const low = code >= 65 && code <= 90 ? code + 32 : code;
    h1 = Math.imul(h1 ^ low, 0x01000193);
    h2 = Math.imul(h2 ^ low ^ (i & 0xff), 0x85ebca6b);
  }
  h1 ^= 0xff;
  const cLen = c.length;
  for (let i = 0; i < cLen; i++) {
    const code = c.charCodeAt(i);
    const low = code >= 65 && code <= 90 ? code + 32 : code;
    h1 = Math.imul(h1 ^ low, 0x01000193);
    h2 = Math.imul(h2 ^ low ^ (i & 0xff), 0x85ebca6b);
  }
  return (h1 >>> 0) * 2097152 + (h2 & 0x1fffff);
}

function getColumnArray(colName: string): string[] | null {
  if (!colName) return null;
  const idx = state.headers.indexOf(colName);
  return idx >= 0 ? state.columns[idx] : null;
}

function getCellValue(col: string[] | null, rowIdx: number): string {
  if (!col) return '';
  return col[rowIdx] ?? '';
}

function recomputeValidationAndOverview(): void {
  if (!state.meta) return;
  state.datasetSearchCache = null;

  const commentCol = getColumnArray(state.mapping.comment);
  const preprocessCol = getColumnArray(state.mapping.preprocess);
  const sentimentCol = getColumnArray(state.mapping.sentiment);
  const aspectCol = getColumnArray(state.mapping.aspect);

  const n = state.activeIndices.length;
  const dupFlags = new Uint8Array(state.totalRawRows);
  const missFlags = new Uint8Array(state.totalRawRows);
  const seen = new Set<number>();

  let emptyRowCount = 0;
  let missingCommentCount = 0;
  let missingPreprocessCount = 0;
  let missingSentimentCount = 0;
  let missingAspectCount = 0;
  let duplicateRowCount = 0;
  let validRows = 0;

  const sentimentDistribution: Record<string, number> = {};
  const aspectDistribution: Record<string, number> = {};
  const aspectSentimentMap = new Map<string, { total: number; counts: Record<string, number> }>();

  for (let i = 0; i < n; i++) {
    const rIdx = state.activeIndices[i];
    const comment = commentCol ? (commentCol[rIdx] ?? '') : '';
    const preprocess = preprocessCol ? (preprocessCol[rIdx] ?? '') : '';
    const sentiment = sentimentCol ? (sentimentCol[rIdx] ?? '') : '';
    const aspect = aspectCol ? (aspectCol[rIdx] ?? '') : '';

    let m = 0;
    if (!comment) {
      missingCommentCount++;
      m |= 1;
    }
    if (state.mapping.preprocess && !preprocess) {
      missingPreprocessCount++;
      m |= 2;
    }
    if (!sentiment) {
      missingSentimentCount++;
      m |= 4;
    }
    if (!aspect) {
      missingAspectCount++;
      m |= 8;
    }
    if (!comment && !preprocess && !sentiment && !aspect) {
      emptyRowCount++;
      m |= 16;
    }
    missFlags[rIdx] = m;

    if ((comment.length > 0 || preprocess.length > 0) && sentiment.length > 0 && aspect.length > 0) {
      validRows++;
    }

    if (comment || preprocess) {
      const h = fastDualHash(comment || preprocess, aspect, sentiment);
      if (seen.has(h)) {
        dupFlags[rIdx] = 1;
        duplicateRowCount++;
      } else {
        seen.add(h);
      }
    }

    if (sentiment) {
      sentimentDistribution[sentiment] = (sentimentDistribution[sentiment] ?? 0) + 1;
    }
    if (aspect) {
      aspectDistribution[aspect] = (aspectDistribution[aspect] ?? 0) + 1;
      let entry = aspectSentimentMap.get(aspect);
      if (!entry) {
        entry = { total: 0, counts: {} };
        aspectSentimentMap.set(aspect, entry);
      }
      entry.total++;
      if (sentiment) {
        entry.counts[sentiment] = (entry.counts[sentiment] ?? 0) + 1;
      }
    }
  }

  state.duplicateFlags = dupFlags;
  state.missingFlags = missFlags;

  const uniqueSentiments = Object.keys(sentimentDistribution).sort(
    (a, b) => sentimentDistribution[b] - sentimentDistribution[a]
  );
  const uniqueAspects = Object.keys(aspectDistribution).sort(
    (a, b) => aspectDistribution[b] - aspectDistribution[a]
  );

  const totalWithSent = Object.values(sentimentDistribution).reduce((s, v) => s + v, 0);
  const invalidOrRareLabels = uniqueSentiments.filter((label) => {
    const count = sentimentDistribution[label];
    const ratio = totalWithSent > 0 ? count / totalWithSent : 0;
    return label.length > 24 || (uniqueSentiments.length > 2 && count < 5 && ratio < 0.01);
  });

  state.validationReport = {
    fileName: state.meta.fileName,
    fileSizeBytes: state.meta.fileSizeBytes,
    detectedDelimiter: state.meta.detectedDelimiter,
    totalRows: n,
    originalTotalRows: state.totalRawRows,
    validRows,
    columns: state.headers,
    emptyRowCount,
    missingCommentCount,
    missingPreprocessCount,
    missingSentimentCount,
    missingAspectCount,
    duplicateRowCount,
    malformedRowCount: state.meta.malformedRowCount,
    sentimentDistribution,
    aspectDistribution,
    uniqueSentiments,
    uniqueAspects,
    invalidOrRareLabels,
  };

  let positiveCount = 0;
  let negativeCount = 0;
  for (const label of uniqueSentiments) {
    if (isPositiveLabel(label)) positiveCount += sentimentDistribution[label] ?? 0;
    else if (isNegativeLabel(label)) negativeCount += sentimentDistribution[label] ?? 0;
  }

  const recentReviews: ReviewRecord[] = [];
  const recentLimit = Math.min(6, n);
  for (let i = 0; i < recentLimit; i++) {
    recentReviews.push(buildReviewRecord(state.activeIndices[i]));
  }

  state.overviewSummary = {
    totalReviews: n,
    positiveCount,
    negativeCount,
    aspectSentimentCounts: uniqueAspects.map((asp) => {
      const e = aspectSentimentMap.get(asp)!;
      return { aspect: asp, total: e.total, counts: e.counts };
    }),
    recentReviews,
  };
}

function buildReviewRecord(rIdx: number): ReviewRecord {
  const commentCol = getColumnArray(state.mapping.comment);
  const preprocessCol = getColumnArray(state.mapping.preprocess);
  const sentimentCol = getColumnArray(state.mapping.sentiment);
  const aspectCol = getColumnArray(state.mapping.aspect);

  const m = state.missingFlags[rIdx] ?? 0;
  const missingFields: string[] = [];
  if (m & 1) missingFields.push('comment');
  if (m & 2) missingFields.push('preprocess');
  if (m & 4) missingFields.push('sentiment');
  if (m & 8) missingFields.push('aspect');

  return {
    id: rIdx + 1,
    comment: getCellValue(commentCol, rIdx),
    preprocess: getCellValue(preprocessCol, rIdx),
    sentiment: getCellValue(sentimentCol, rIdx),
    aspect: getCellValue(aspectCol, rIdx),
    isDuplicate: state.duplicateFlags[rIdx] === 1,
    missingFields,
  };
}

function accumulateVocab(text: string, vocabFreq: Map<string, number>): void {
  let pos = 0;
  const len = text.length;
  while (pos < len) {
    const space = text.indexOf(' ', pos);
    if (space === -1) {
      const tok = text.slice(pos);
      if (tok) vocabFreq.set(tok, (vocabFreq.get(tok) ?? 0) + 1);
      break;
    }
    if (space > pos) {
      const tok = text.slice(pos, space);
      vocabFreq.set(tok, (vocabFreq.get(tok) ?? 0) + 1);
    }
    pos = space + 1;
  }
}

function getInitialPreviewRows(limit = 15): ReviewRecord[] {
  const count = Math.min(limit, state.activeIndices.length);
  const rows: ReviewRecord[] = [];
  for (let i = 0; i < count; i++) {
    rows.push(buildReviewRecord(state.activeIndices[i]));
  }
  return rows;
}

function recomputePreprocessing(
  requestId: number,
  postProgress: boolean
): void {
  const commentCol = getColumnArray(state.mapping.comment);
  const preprocessCol = getColumnArray(state.mapping.preprocess);
  const cfg = state.preprocessingConfig;
  const n = state.activeIndices.length;

  const processedTexts = new Array<string>(n);
  const tokenCounts = new Uint16Array(n);
  const usedSources = new Uint8Array(n);

  const vocabFreq = new Map<string, number>();
  let totalTokens = 0;
  let fromPreprocess = 0;
  let fromComment = 0;
  let lastProgressTs = performance.now();

  // For massive datasets (197k+ rows), sample for top-20 vocabulary frequency so it generates in <15ms
  const sampleStep = n > 100000 ? 40 : n > 50000 ? 15 : 1;

  for (let i = 0; i < n; i++) {
    const rIdx = state.activeIndices[i];
    const pre = preprocessCol ? (preprocessCol[rIdx] ?? '') : '';
    const com = commentCol ? (commentCol[rIdx] ?? '') : '';
    const usePre = cfg.inputSource === 'prefer_preprocess' && pre.length > 0;
    const rawText = usePre ? pre : com;

    let res = fastPreprocessRow(rawText, cfg, usePre);
    if (res.tokenCount === 0 && usePre && rawText.length > 0) {
      const fallback = fastPreprocessRow(
        rawText,
        {
          ...cfg,
          stopwordRemoval: false,
          stemming: false,
          normalization: false,
          removeNumbers: false,
        },
        true
      );
      if (fallback.tokenCount > 0) {
        res = fallback;
      }
    }
    const finalText = res.finalText;
    const tokenCount = res.tokenCount;

    processedTexts[i] = finalText === rawText ? rawText : finalText;
    tokenCounts[i] = tokenCount > 65535 ? 65535 : tokenCount;
    usedSources[i] = usePre ? 1 : 0;

    if (usePre) fromPreprocess++;
    else fromComment++;

    totalTokens += tokenCount;
    if (finalText.length > 0 && i % sampleStep === 0) {
      accumulateVocab(processedTexts[i], vocabFreq);
    }

    if (postProgress && (i & 16383) === 0 && i > 0) {
      const now = performance.now();
      if (now - lastProgressTs >= 100) {
        lastProgressTs = now;
        self.postMessage({
          id: requestId,
          type: 'PROGRESS',
          phase: `Menyiapkan tokenisasi (${i.toLocaleString('id-ID')} / ${n.toLocaleString('id-ID')})...`,
          progress: 70 + Math.round((i / n) * 28),
        });
      }
    }
  }

  state.processedTexts = processedTexts;
  state.tokenCounts = tokenCounts;
  state.usedSources = usedSources;

  const topVocab = Array.from(vocabFreq.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 20)
    .map(([token, count]) => ({
      token,
      count: sampleStep > 1 ? count * sampleStep : count,
    }));

  state.vocabSummary = {
    totalRows: n,
    vocabSize: Math.round(vocabFreq.size * (sampleStep > 1 ? 1.5 : 1.0)),
    totalTokens,
    avgLength: n > 0 ? totalTokens / n : 0,
    fromPreprocess,
    fromComment,
    topVocab,
  };
}

function seededRandom(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function shuffleIntArray(arr: number[], seed: number): number[] {
  const copy = arr.slice();
  const rand = seededRandom(seed);
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    const tmp = copy[i];
    copy[i] = copy[j];
    copy[j] = tmp;
  }
  return copy;
}

function stratifiedSplitIndices(
  indices: number[],
  keyFn: (pos: number) => string,
  secondRatio: number,
  seed: number
): { primary: number[]; secondary: number[] } {
  const groups = new Map<string, number[]>();
  for (let i = 0; i < indices.length; i++) {
    const pos = indices[i];
    const k = keyFn(pos);
    let list = groups.get(k);
    if (!list) {
      list = [];
      groups.set(k, list);
    }
    list.push(pos);
  }

  const primary: number[] = [];
  const secondary: number[] = [];

  for (const groupItems of groups.values()) {
    const shuffled = shuffleIntArray(groupItems, seed);
    if (shuffled.length === 1) {
      primary.push(shuffled[0]);
      continue;
    }
    const secCount = Math.max(1, Math.round(shuffled.length * secondRatio));
    const clampedSec = Math.min(secCount, shuffled.length - 1);
    for (let j = 0; j < clampedSec; j++) secondary.push(shuffled[j]);
    for (let j = clampedSec; j < shuffled.length; j++) primary.push(shuffled[j]);
  }

  if (secondary.length === 0 && primary.length >= 2) {
    const shuffledAll = shuffleIntArray(primary, seed + 3);
    const fallbackCount = Math.max(
      1,
      Math.min(shuffledAll.length - 1, Math.round(shuffledAll.length * secondRatio))
    );
    return {
      primary: shuffledAll.slice(fallbackCount),
      secondary: shuffledAll.slice(0, fallbackCount),
    };
  }

  return {
    primary: shuffleIntArray(primary, seed + 1),
    secondary: shuffleIntArray(secondary, seed + 2),
  };
}

function prepareTrainingPayload(params: {
  maxWords: number;
  maxSeqLen: number;
  testSplit: number;
  validationSplit: number;
  maxTrainSamples: number;
}): PreparedTrainingPayload {
  const { maxWords, maxSeqLen, testSplit, validationSplit, maxTrainSamples } = params;
  const commentCol = getColumnArray(state.mapping.comment);
  const sentimentCol = getColumnArray(state.mapping.sentiment);
  const aspectCol = getColumnArray(state.mapping.aspect);

  const validPositions: number[] = [];
  const labelCounts: Record<string, number> = {};
  const aspectCounts: Record<string, number> = {};
  const datasetAspectSentMap = new Map<string, { total: number; counts: Record<string, number> }>();

  for (let i = 0; i < state.activeIndices.length; i++) {
    const rIdx = state.activeIndices[i];
    const sent = getCellValue(sentimentCol, rIdx);
    const asp = getCellValue(aspectCol, rIdx);
    const text = state.processedTexts[i];

    if (!sent || !asp || !text || state.tokenCounts[i] === 0) continue;

    validPositions.push(i);
    labelCounts[sent] = (labelCounts[sent] ?? 0) + 1;
    aspectCounts[asp] = (aspectCounts[asp] ?? 0) + 1;

    let aspEntry = datasetAspectSentMap.get(asp);
    if (!aspEntry) {
      aspEntry = { total: 0, counts: {} };
      datasetAspectSentMap.set(asp, aspEntry);
    }
    aspEntry.total++;
    aspEntry.counts[sent] = (aspEntry.counts[sent] ?? 0) + 1;
  }

  if (validPositions.length < 15) {
    throw new Error(
      'Minimal diperlukan 15 baris data valid (memiliki teks, aspek, dan sentimen) untuk melatih model LSTM.'
    );
  }

  const labels = Object.keys(labelCounts).sort((a, b) => labelCounts[b] - labelCounts[a]);
  const aspects = Object.keys(aspectCounts).sort((a, b) => aspectCounts[b] - aspectCounts[a]);

  if (labels.length < 2) {
    throw new Error(
      `Dataset hanya memiliki ${labels.length} label sentimen (${labels.join(', ')}). Klasifikasi membutuhkan minimal 2 kelas sentimen.`
    );
  }

  const labelIndex = new Map<string, number>();
  labels.forEach((l, idx) => labelIndex.set(l, idx));

  const keyFn = (pos: number) => {
    const rIdx = state.activeIndices[pos];
    return `${getCellValue(aspectCol, rIdx)}|||${getCellValue(sentimentCol, rIdx)}`;
  };

  let workingPositions = validPositions;
  if (maxTrainSamples > 0 && validPositions.length > maxTrainSamples) {
    const ratio = maxTrainSamples / validPositions.length;
    const { secondary } = stratifiedSplitIndices(validPositions, keyFn, ratio, 7);
    workingPositions = secondary;
  }

  const { primary: trainPool, secondary: testPos } = stratifiedSplitIndices(
    workingPositions,
    keyFn,
    testSplit,
    42
  );

  const { primary: trainPos, secondary: valPos } = stratifiedSplitIndices(
    trainPool,
    keyFn,
    validationSplit,
    108
  );

  const vocabulary: Record<string, number> = {
    '<PAD>': 0,
    '<UNK>': 1,
  };
  const vocabLookup = new Map<string, number>();
  vocabLookup.set('<PAD>', 0);
  vocabLookup.set('<UNK>', 1);

  const aspectVocab: Record<string, number> = {};
  let nextId = 2;

  aspects.forEach((asp, idx) => {
    aspectVocab[asp] = idx;
    const aspToken = `__asp_${asp.toLowerCase().replace(/\s+/g, '_')}__`;
    vocabulary[aspToken] = nextId;
    vocabLookup.set(aspToken, nextId);
    nextId++;
  });

  // Zero-array-split vocabulary scan
  const freq = new Map<string, number>();
  for (let i = 0; i < trainPos.length; i++) {
    const text = state.processedTexts[trainPos[i]];
    let pos = 0;
    const len = text.length;
    while (pos < len) {
      const space = text.indexOf(' ', pos);
      if (space === -1) {
        const tok = text.slice(pos);
        if (tok) freq.set(tok, (freq.get(tok) ?? 0) + 1);
        break;
      }
      if (space > pos) {
        const tok = text.slice(pos, space);
        freq.set(tok, (freq.get(tok) ?? 0) + 1);
      }
      pos = space + 1;
    }
  }

  const sortedWords = Array.from(freq.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, Math.max(10, maxWords - nextId));

  for (const [word] of sortedWords) {
    if (!vocabLookup.has(word)) {
      vocabulary[word] = nextId;
      vocabLookup.set(word, nextId);
      nextId++;
    }
  }
  const vocabSize = nextId;

  const aspectTokenIds: Record<string, number> = {};
  for (const asp of aspects) {
    const aspToken = `__asp_${asp.toLowerCase().replace(/\s+/g, '_')}__`;
    aspectTokenIds[asp] = vocabLookup.get(aspToken) ?? 1;
  }

  const encodeSubset = (positions: number[]) => {
    const count = positions.length;
    const seqFlat = new Int32Array(count * maxSeqLen);
    const aspIds = new Int32Array(count);
    const lblIds = new Int32Array(count);

    for (let i = 0; i < count; i++) {
      const pos = positions[i];
      const rIdx = state.activeIndices[pos];
      const asp = getCellValue(aspectCol, rIdx);
      const sent = getCellValue(sentimentCol, rIdx);

      aspIds[i] = aspectVocab[asp] ?? 0;
      lblIds[i] = labelIndex.get(sent) ?? 0;

      const offset = i * maxSeqLen;
      seqFlat[offset] = aspectTokenIds[asp] ?? 1;

      const text = state.processedTexts[pos];
      let cursor = 1;
      let tPos = 0;
      const len = text.length;
      while (tPos < len && cursor < maxSeqLen) {
        const space = text.indexOf(' ', tPos);
        if (space === -1) {
          const tok = text.slice(tPos);
          if (tok) {
            seqFlat[offset + cursor] = vocabLookup.get(tok) ?? 1;
            cursor++;
          }
          break;
        }
        if (space > tPos) {
          const tok = text.slice(tPos, space);
          seqFlat[offset + cursor] = vocabLookup.get(tok) ?? 1;
          cursor++;
        }
        tPos = space + 1;
      }
    }

    return { seqFlat, aspIds, lblIds };
  };

  const trainEncoded = encodeSubset(trainPos);
  const valEncoded = encodeSubset(valPos);
  const testEncoded = encodeSubset(testPos);

  // Retain test positions in worker so we avoid cloning 100k+ review strings back & forth!
  state.pendingTestPositions = Int32Array.from(testPos);
  state.pendingTestAspectIds = testEncoded.aspIds.slice();
  state.pendingTestLabelIds = testEncoded.lblIds.slice();
  state.pendingLabels = labels;
  state.pendingAspects = aspects;

  // Send only top 10 test sample metadata rows for quick overview/simulation previews
  const previewLimit = Math.min(10, testPos.length);
  const previewTestMeta = [];
  for (let i = 0; i < previewLimit; i++) {
    const pos = testPos[i];
    const rIdx = state.activeIndices[pos];
    const origComment = getCellValue(commentCol, rIdx);
    const processedText = state.processedTexts[pos];
    previewTestMeta.push({
      id: rIdx + 1,
      review: origComment || processedText,
      processedText,
      aspect: getCellValue(aspectCol, rIdx),
      actualSentiment: getCellValue(sentimentCol, rIdx),
    });
  }

  const datasetAspectBase = aspects.map((asp) => {
    const e = datasetAspectSentMap.get(asp)!;
    return {
      aspect: asp,
      totalDatasetCount: e.total,
      datasetSentimentCounts: e.counts,
    };
  });

  return {
    labels,
    aspects,
    vocabulary,
    vocabSize,
    aspectVocab,
    trainSize: trainPos.length,
    valSize: valPos.length,
    testSize: testPos.length,
    maxSeqLen,
    trainSeqFlat: trainEncoded.seqFlat,
    trainAspectIds: trainEncoded.aspIds,
    trainLabelIds: trainEncoded.lblIds,
    valSeqFlat: valEncoded.seqFlat,
    valAspectIds: valEncoded.aspIds,
    valLabelIds: valEncoded.lblIds,
    testSeqFlat: testEncoded.seqFlat,
    testAspectIds: testEncoded.aspIds,
    testLabelIds: testEncoded.lblIds,
    previewTestMeta,
    datasetAspectBase,
  };
}

async function handleParseCsv(
  requestId: number,
  file: File,
  delimiterOverride: 'auto' | ',' | ';' | '\t'
) {
  if (file.size === 0) {
    throw new Error('File CSV kosong.');
  }

  state.datasetSearchCache = null;
  state.predFilterCache = null;
  state.predStore = null;
  state.predictions = [];
  state.pendingTestPositions = null;
  state.pendingTestAspectIds = null;
  state.pendingTestLabelIds = null;
  state.pendingLabels = [];
  state.pendingAspects = [];
  state.vocabSummary = null;
  state.processedTexts = [];

  self.postMessage({
    id: requestId,
    type: 'PROGRESS',
    phase: 'Mendeteksi struktur & membaca file CSV...',
    progress: 5,
  });

  const headSliceText = await file.slice(0, 32768).text();
  const cleanHead =
    headSliceText.charCodeAt(0) === 0xfeff ? headSliceText.slice(1) : headSliceText;
  const delimiter =
    delimiterOverride === 'auto' ? detectHeaderDelimiter(cleanHead) : delimiterOverride;

  let headers: string[] = [];
  let columns: string[][] = [];
  let totalRows = 0;
  let malformedRowCount = 0;
  let parsedHeader = false;
  let bytesProcessed = 0;
  let lastProgressTs = performance.now();

  await new Promise<void>((resolve, reject) => {
    Papa.parse<string[]>(file, {
      header: false,
      delimiter,
      quoteChar: '"',
      escapeChar: '"',
      skipEmptyLines: 'greedy',
      chunkSize: 20 * 1024 * 1024, // 20MB streaming chunks for maximum 200k-500k+ CSV throughput
      chunk: (results) => {
        const rows = results.data;
        const rowsLen = rows.length;
        let numCols = headers.length;
        for (let r = 0; r < rowsLen; r++) {
          const row = rows[r];
          if (!parsedHeader) {
            parsedHeader = true;
            if (row.length > 0 && row[0].charCodeAt(0) === 0xfeff) {
              row[0] = row[0].slice(1);
            }
            headers = row.map((h, idx) => {
              const trimmed = (h ?? '').trim();
              return trimmed.length > 0 ? trimmed : `col_${idx}`;
            });
            numCols = headers.length;
            columns = headers.map(() => []);
            continue;
          }

          if (row.length !== numCols) {
            malformedRowCount++;
          }

          if (numCols === 4) {
            const c0 = row[0];
            const c1 = row[1];
            const c2 = row[2];
            const c3 = row[3];
            columns[0].push(c0 ? (c0.charCodeAt(0) <= 32 || c0.charCodeAt(c0.length - 1) <= 32 ? c0.trim() : c0) : '');
            columns[1].push(c1 ? (c1.charCodeAt(0) <= 32 || c1.charCodeAt(c1.length - 1) <= 32 ? c1.trim() : c1) : '');
            columns[2].push(c2 ? (c2.charCodeAt(0) <= 32 || c2.charCodeAt(c2.length - 1) <= 32 ? c2.trim() : c2) : '');
            columns[3].push(c3 ? (c3.charCodeAt(0) <= 32 || c3.charCodeAt(c3.length - 1) <= 32 ? c3.trim() : c3) : '');
          } else {
            for (let c = 0; c < numCols; c++) {
              const cell = row[c];
              if (!cell) {
                columns[c].push('');
              } else {
                columns[c].push(
                  cell.charCodeAt(0) <= 32 || cell.charCodeAt(cell.length - 1) <= 32
                    ? cell.trim()
                    : cell
                );
              }
            }
          }
          totalRows++;
        }

        bytesProcessed = results.meta.cursor ?? bytesProcessed;
        const now = performance.now();
        if (now - lastProgressTs >= 120) {
          lastProgressTs = now;
          const pct = Math.min(65, Math.max(8, Math.round((bytesProcessed / file.size) * 60) + 5));
          self.postMessage({
            id: requestId,
            type: 'PROGRESS',
            phase: `Membaca CSV (${totalRows.toLocaleString('id-ID')} baris)...`,
            progress: pct,
          });
        }
      },
      complete: () => resolve(),
      error: (err: Error) => reject(new Error(`Gagal mem-parsing CSV: ${err.message}`)),
    });
  });

  if (headers.length === 0 || totalRows === 0) {
    throw new Error('File CSV tidak memiliki header atau baris data yang valid.');
  }

  state.meta = {
    fileName: file.name,
    fileSizeBytes: file.size,
    detectedDelimiter: delimiter,
    headers,
    malformedRowCount,
  };
  state.headers = headers;
  state.columns = columns;
  state.totalRawRows = totalRows;
  state.mapping = autoDetectColumnMapping(headers);
  state.predictions = [];
  state.predStore = null;

  const activeIndices = new Int32Array(totalRows);
  for (let i = 0; i < totalRows; i++) activeIndices[i] = i;
  state.activeIndices = activeIndices;

  self.postMessage({
    id: requestId,
    type: 'PROGRESS',
    phase: `Memvalidasi ${totalRows.toLocaleString('id-ID')} baris & mendeteksi duplikat...`,
    progress: 68,
  });

  recomputeValidationAndOverview();
  recomputePreprocessing(requestId, true);

  self.postMessage({
    id: requestId,
    type: 'RESULT',
    payload: {
      meta: state.meta,
      mapping: state.mapping,
      report: state.validationReport,
      overview: state.overviewSummary,
      preprocessingSummary: state.vocabSummary,
      initialPreviewRows: getInitialPreviewRows(15),
    },
  });
}

self.onmessage = async (event: MessageEvent) => {
  const msg = event.data;
  const { id, type } = msg;

  try {
    switch (type) {
      case 'PARSE_CSV': {
        await handleParseCsv(id, msg.file, msg.delimiter);
        break;
      }

      case 'SET_MAPPING': {
        state.mapping = msg.mapping;
        recomputeValidationAndOverview();
        recomputePreprocessing(id, false);
        self.postMessage({
          id,
          type: 'RESULT',
          payload: {
            mapping: state.mapping,
            report: state.validationReport,
            overview: state.overviewSummary,
            preprocessingSummary: state.vocabSummary,
            initialPreviewRows: getInitialPreviewRows(15),
          },
        });
        break;
      }

      case 'CLEAN_MISSING': {
        const next: number[] = [];
        for (let i = 0; i < state.activeIndices.length; i++) {
          const rIdx = state.activeIndices[i];
          const m = state.missingFlags[rIdx];
          const hasText = (m & 1) === 0 || (state.mapping.preprocess && (m & 2) === 0);
          const hasSent = (m & 4) === 0;
          const hasAsp = (m & 8) === 0;
          if (hasText && hasSent && hasAsp) next.push(rIdx);
        }
        state.activeIndices = new Int32Array(next);
        recomputeValidationAndOverview();
        recomputePreprocessing(id, false);
        self.postMessage({
          id,
          type: 'RESULT',
          payload: {
            report: state.validationReport,
            overview: state.overviewSummary,
            preprocessingSummary: state.vocabSummary,
            initialPreviewRows: getInitialPreviewRows(15),
          },
        });
        break;
      }

      case 'CLEAN_DUPLICATES': {
        const next: number[] = [];
        for (let i = 0; i < state.activeIndices.length; i++) {
          const rIdx = state.activeIndices[i];
          if (state.duplicateFlags[rIdx] === 0) next.push(rIdx);
        }
        state.activeIndices = new Int32Array(next);
        recomputeValidationAndOverview();
        recomputePreprocessing(id, false);
        self.postMessage({
          id,
          type: 'RESULT',
          payload: {
            report: state.validationReport,
            overview: state.overviewSummary,
            preprocessingSummary: state.vocabSummary,
            initialPreviewRows: getInitialPreviewRows(15),
          },
        });
        break;
      }

      case 'EXCLUDE_LABELS': {
        const excludeSet = new Set<string>(msg.labels as string[]);
        const sentimentCol = getColumnArray(state.mapping.sentiment);
        const next: number[] = [];
        for (let i = 0; i < state.activeIndices.length; i++) {
          const rIdx = state.activeIndices[i];
          const sent = getCellValue(sentimentCol, rIdx);
          if (!excludeSet.has(sent)) next.push(rIdx);
        }
        state.activeIndices = new Int32Array(next);
        recomputeValidationAndOverview();
        recomputePreprocessing(id, false);
        self.postMessage({
          id,
          type: 'RESULT',
          payload: {
            report: state.validationReport,
            overview: state.overviewSummary,
            preprocessingSummary: state.vocabSummary,
            initialPreviewRows: getInitialPreviewRows(15),
          },
        });
        break;
      }

      case 'RESET_DATASET': {
        const activeIndices = new Int32Array(state.totalRawRows);
        for (let i = 0; i < state.totalRawRows; i++) activeIndices[i] = i;
        state.activeIndices = activeIndices;
        recomputeValidationAndOverview();
        recomputePreprocessing(id, false);
        self.postMessage({
          id,
          type: 'RESULT',
          payload: {
            report: state.validationReport,
            overview: state.overviewSummary,
            preprocessingSummary: state.vocabSummary,
            initialPreviewRows: getInitialPreviewRows(15),
          },
        });
        break;
      }

      case 'SET_PREPROCESSING': {
        state.preprocessingConfig = msg.config;
        recomputePreprocessing(id, false);
        self.postMessage({
          id,
          type: 'RESULT',
          payload: {
            preprocessingSummary: state.vocabSummary,
          },
        });
        break;
      }

      case 'QUERY_DATASET_PAGE': {
        const { page, pageSize, search } = msg as {
          page: number;
          pageSize: number;
          search: string;
        };
        const q = (search ?? '').trim().toLowerCase();

        if (!q) {
          const total = state.activeIndices.length;
          const totalPages = Math.max(1, Math.ceil(total / pageSize));
          const safePage = Math.min(Math.max(1, page), totalPages);
          const start = (safePage - 1) * pageSize;
          const end = Math.min(total, start + pageSize);
          const rows: ReviewRecord[] = [];
          for (let i = start; i < end; i++) {
            rows.push(buildReviewRecord(state.activeIndices[i]));
          }
          self.postMessage({
            id,
            type: 'RESULT',
            payload: { rows, totalFiltered: total, page: safePage, totalPages },
          });
          break;
        }

        let matched: Int32Array;
        if (state.datasetSearchCache && state.datasetSearchCache.key === q) {
          matched = state.datasetSearchCache.indices;
        } else {
          const commentCol = getColumnArray(state.mapping.comment);
          const preprocessCol = getColumnArray(state.mapping.preprocess);
          const sentimentCol = getColumnArray(state.mapping.sentiment);
          const aspectCol = getColumnArray(state.mapping.aspect);
          const temp: number[] = [];

          const matchedSentiments = new Set(
            (state.validationReport?.uniqueSentiments ?? []).filter((s) =>
              s.toLowerCase().includes(q)
            )
          );
          const matchedAspects = new Set(
            (state.validationReport?.uniqueAspects ?? []).filter((a) =>
              a.toLowerCase().includes(q)
            )
          );

          for (let i = 0; i < state.activeIndices.length; i++) {
            const rIdx = state.activeIndices[i];
            const sent = getCellValue(sentimentCol, rIdx);
            const asp = getCellValue(aspectCol, rIdx);
            if (matchedSentiments.has(sent) || matchedAspects.has(asp)) {
              temp.push(rIdx);
              continue;
            }
            const com = getCellValue(commentCol, rIdx);
            if (com && com.toLowerCase().includes(q)) {
              temp.push(rIdx);
              continue;
            }
            const pre = getCellValue(preprocessCol, rIdx);
            if (pre && pre.toLowerCase().includes(q)) {
              temp.push(rIdx);
            }
          }
          matched = new Int32Array(temp);
          state.datasetSearchCache = { key: q, indices: matched };
        }

        const total = matched.length;
        const totalPages = Math.max(1, Math.ceil(total / pageSize));
        const safePage = Math.min(Math.max(1, page), totalPages);
        const start = (safePage - 1) * pageSize;
        const end = Math.min(total, start + pageSize);
        const rows: ReviewRecord[] = [];
        for (let i = start; i < end; i++) {
          rows.push(buildReviewRecord(matched[i]));
        }

        self.postMessage({
          id,
          type: 'RESULT',
          payload: { rows, totalFiltered: total, page: safePage, totalPages },
        });
        break;
      }

      case 'QUERY_PREPROCESS_PAGE': {
        const { page, pageSize, inspectIndex } = msg as {
          page: number;
          pageSize: number;
          inspectIndex: number;
        };
        const total = state.activeIndices.length;
        const totalPages = Math.max(1, Math.ceil(total / pageSize));
        const safePage = Math.min(Math.max(1, page), totalPages);
        const start = (safePage - 1) * pageSize;
        const end = Math.min(total, start + pageSize);

        const commentCol = getColumnArray(state.mapping.comment);
        const preprocessCol = getColumnArray(state.mapping.preprocess);
        const sentimentCol = getColumnArray(state.mapping.sentiment);
        const aspectCol = getColumnArray(state.mapping.aspect);

        const rows: ProcessedRowPreview[] = [];
        for (let i = start; i < end; i++) {
          const rIdx = state.activeIndices[i];
          rows.push({
            id: rIdx + 1,
            originalComment: getCellValue(commentCol, rIdx),
            datasetPreprocess: getCellValue(preprocessCol, rIdx),
            finalText: state.processedTexts[i] ?? '',
            tokenCount: state.tokenCounts[i] ?? 0,
            usedSource: state.usedSources[i] === 1 ? 'preprocess' : 'comment',
            sentiment: getCellValue(sentimentCol, rIdx),
            aspect: getCellValue(aspectCol, rIdx),
          });
        }

        let inspectSample = null;
        if (total > 0) {
          const safeIdx = Math.min(Math.max(0, inspectIndex), total - 1);
          const rIdx = state.activeIndices[safeIdx];
          const record = buildReviewRecord(rIdx);
          const inputText =
            state.preprocessingConfig.inputSource === 'prefer_preprocess' &&
            record.preprocess.length > 0
              ? record.preprocess
              : record.comment;
          const stages = runPreprocessingPipeline(inputText, state.preprocessingConfig);
          inspectSample = {
            index: safeIdx,
            record,
            stages,
          };
        }

        self.postMessage({
          id,
          type: 'RESULT',
          payload: { rows, totalRows: total, page: safePage, totalPages, inspectSample },
        });
        break;
      }

      case 'GET_SYNC_BATCH': {
        const { offset = 0, limit = 500 } = msg as {
          offset: number;
          limit: number;
        };
        const total = state.activeIndices.length;
        const start = Math.max(0, offset);
        const end = Math.min(total, start + limit);
        const commentCol = getColumnArray(state.mapping.comment);
        const preprocessCol = getColumnArray(state.mapping.preprocess);
        const sentimentCol = getColumnArray(state.mapping.sentiment);
        const aspectCol = getColumnArray(state.mapping.aspect);

        const rows: Array<{
          row_number: number;
          comment: string;
          preprocess: string;
          sentiment: string;
          aspect: string;
          is_duplicate: boolean;
        }> = [];
        for (let i = start; i < end; i++) {
          const rIdx = state.activeIndices[i];
          rows.push({
            row_number: i + 1,
            comment: commentCol ? (commentCol[rIdx] ?? '') : '',
            preprocess: preprocessCol ? (preprocessCol[rIdx] ?? '') : '',
            sentiment: sentimentCol ? (sentimentCol[rIdx] ?? '') : '',
            aspect: aspectCol ? (aspectCol[rIdx] ?? '') : '',
            is_duplicate: state.duplicateFlags[rIdx] === 1,
          });
        }

        self.postMessage({
          id,
          type: 'RESULT',
          payload: { rows, totalRows: total, nextOffset: end },
        });
        break;
      }

      case 'PREPARE_TRAINING_DATA': {
        const payload = prepareTrainingPayload(msg.params);
        const transferables: Transferable[] = [
          payload.trainSeqFlat.buffer,
          payload.trainAspectIds.buffer,
          payload.trainLabelIds.buffer,
          payload.valSeqFlat.buffer,
          payload.valAspectIds.buffer,
          payload.valLabelIds.buffer,
          payload.testSeqFlat.buffer,
          payload.testAspectIds.buffer,
          payload.testLabelIds.buffer,
        ];
        self.postMessage({ id, type: 'RESULT', payload }, { transfer: transferables });
        break;
      }

      case 'SET_PREDICTIONS': {
        state.predictions = Array.isArray(msg.predictions) ? msg.predictions : [];
        state.predStore = null;
        state.predFilterCache = null;
        self.postMessage({ id, type: 'RESULT', payload: { count: state.predictions.length } });
        break;
      }

      case 'SET_PREDICTION_ARRAYS': {
        const predLabelIds = msg.predLabelIds as Uint8Array;
        const predConfidences = msg.predConfidences as Float32Array;
        const testPositions = state.pendingTestPositions;
        const aspectIds = state.pendingTestAspectIds;
        const actualLabelIds = state.pendingTestLabelIds;

        if (!testPositions || !aspectIds || !actualLabelIds) {
          throw new Error('Metadata posisi testing belum tersedia di worker.');
        }

        const totalCount = predLabelIds.length;
        let correctTotal = 0;
        for (let i = 0; i < totalCount; i++) {
          if (predLabelIds[i] === actualLabelIds[i]) correctTotal++;
        }

        state.predStore = {
          testPositions,
          aspectIds,
          actualLabelIds,
          predLabelIds,
          predConfidences,
          labels: state.pendingLabels,
          aspects: state.pendingAspects,
          totalCount,
          correctTotal,
        };
        state.predictions = [];
        state.predFilterCache = null;

        self.postMessage({ id, type: 'RESULT', payload: { count: totalCount } });
        break;
      }

      case 'QUERY_PREDICTIONS_PAGE': {
        const {
          page = 1,
          pageSize = 20,
          search = '',
          aspectFilter = 'ALL',
          sentimentFilter = 'ALL',
          statusFilter = 'ALL',
        } = msg as {
          page?: number;
          pageSize?: number;
          search?: string;
          aspectFilter?: string;
          sentimentFilter?: string;
          statusFilter?: 'ALL' | 'CORRECT' | 'INCORRECT';
        };

        const q = search.trim().toLowerCase();
        const store = state.predStore;

        if (store) {
          const commentCol = getColumnArray(state.mapping.comment);
          const buildPredRow = (testIdx: number): ClassificationPrediction => {
            const pos = store.testPositions[testIdx];
            const rIdx = state.activeIndices[pos];
            const origComment = getCellValue(commentCol, rIdx);
            const processedText = state.processedTexts[pos] ?? '';
            const actualSentiment = store.labels[store.actualLabelIds[testIdx]] ?? '';
            const predictedSentiment = store.labels[store.predLabelIds[testIdx]] ?? '';
            const aspect = store.aspects[store.aspectIds[testIdx]] ?? '';
            return {
              id: rIdx + 1,
              review: origComment || processedText,
              processedText,
              aspect,
              actualSentiment,
              predictedSentiment,
              confidence: Math.max(0, store.predConfidences[testIdx] ?? 0),
              isCorrect: store.predLabelIds[testIdx] === store.actualLabelIds[testIdx],
            };
          };

          // O(1) fast-path when no filters are active
          if (
            !q &&
            aspectFilter === 'ALL' &&
            sentimentFilter === 'ALL' &&
            statusFilter === 'ALL'
          ) {
            const totalFiltered = store.totalCount;
            const totalPages = Math.max(1, Math.ceil(totalFiltered / pageSize));
            const safePage = Math.min(Math.max(1, page), totalPages);
            const start = (safePage - 1) * pageSize;
            const end = Math.min(totalFiltered, start + pageSize);
            const rows: ClassificationPrediction[] = [];
            for (let i = start; i < end; i++) {
              rows.push(buildPredRow(i));
            }
            self.postMessage({
              id,
              type: 'RESULT',
              payload: {
                rows,
                totalFiltered,
                correctFiltered: store.correctTotal,
                totalAll: store.totalCount,
                page: safePage,
                totalPages,
              },
            });
            break;
          }

          const filterKey = `${aspectFilter}\u0001${sentimentFilter}\u0001${statusFilter}\u0001${q}`;
          let matchedIndices: Int32Array;
          let correctFiltered: number;

          if (state.predFilterCache && state.predFilterCache.key === filterKey) {
            matchedIndices = state.predFilterCache.indices;
            correctFiltered = state.predFilterCache.correctCount;
          } else {
            const targetAspId =
              aspectFilter === 'ALL' ? -1 : store.aspects.indexOf(aspectFilter);
            const targetSentId =
              sentimentFilter === 'ALL' ? -1 : store.labels.indexOf(sentimentFilter);

            const temp: number[] = [];
            let corr = 0;

            const procIsLower = state.preprocessingConfig.caseFolding;
            for (let i = 0; i < store.totalCount; i++) {
              if (targetAspId !== -1 && store.aspectIds[i] !== targetAspId) continue;
              const actId = store.actualLabelIds[i];
              const predId = store.predLabelIds[i];
              if (
                targetSentId !== -1 &&
                actId !== targetSentId &&
                predId !== targetSentId
              ) {
                continue;
              }
              const isCorr = actId === predId;
              if (statusFilter === 'CORRECT' && !isCorr) continue;
              if (statusFilter === 'INCORRECT' && isCorr) continue;

              if (q) {
                const pos = store.testPositions[i];
                const proc = state.processedTexts[pos] ?? '';
                const procMatches = procIsLower
                  ? proc.includes(q)
                  : proc.toLowerCase().includes(q);
                if (!procMatches) {
                  const rIdx = state.activeIndices[pos];
                  const rev = getCellValue(commentCol, rIdx);
                  if (!rev || !rev.toLowerCase().includes(q)) {
                    continue;
                  }
                }
              }

              temp.push(i);
              if (isCorr) corr++;
            }

            matchedIndices = new Int32Array(temp);
            correctFiltered = corr;
            state.predFilterCache = {
              key: filterKey,
              indices: matchedIndices,
              correctCount: correctFiltered,
            };
          }

          const totalFiltered = matchedIndices.length;
          const totalPages = Math.max(1, Math.ceil(totalFiltered / pageSize));
          const safePage = Math.min(Math.max(1, page), totalPages);
          const start = (safePage - 1) * pageSize;
          const end = Math.min(totalFiltered, start + pageSize);
          const rows: ClassificationPrediction[] = [];
          for (let i = start; i < end; i++) {
            rows.push(buildPredRow(matchedIndices[i]));
          }

          self.postMessage({
            id,
            type: 'RESULT',
            payload: {
              rows,
              totalFiltered,
              correctFiltered,
              totalAll: store.totalCount,
              page: safePage,
              totalPages,
            },
          });
          break;
        }

        // Legacy fallback if state.predictions was populated
        const preds = state.predictions;
        const matched: number[] = [];
        let correctFiltered = 0;

        for (let i = 0; i < preds.length; i++) {
          const p = preds[i];
          if (aspectFilter !== 'ALL' && p.aspect !== aspectFilter) continue;
          if (
            sentimentFilter !== 'ALL' &&
            p.actualSentiment !== sentimentFilter &&
            p.predictedSentiment !== sentimentFilter
          ) {
            continue;
          }
          if (statusFilter === 'CORRECT' && !p.isCorrect) continue;
          if (statusFilter === 'INCORRECT' && p.isCorrect) continue;
          if (
            q &&
            !p.review.toLowerCase().includes(q) &&
            !p.processedText.toLowerCase().includes(q)
          ) {
            continue;
          }
          matched.push(i);
          if (p.isCorrect) correctFiltered++;
        }

        const totalFiltered = matched.length;
        const totalPages = Math.max(1, Math.ceil(totalFiltered / pageSize));
        const safePage = Math.min(Math.max(1, page), totalPages);
        const start = (safePage - 1) * pageSize;
        const end = Math.min(totalFiltered, start + pageSize);
        const rows: ClassificationPrediction[] = [];
        for (let i = start; i < end; i++) {
          rows.push(preds[matched[i]]);
        }

        self.postMessage({
          id,
          type: 'RESULT',
          payload: {
            rows,
            totalFiltered,
            correctFiltered,
            totalAll: preds.length,
            page: safePage,
            totalPages,
          },
        });
        break;
      }

      case 'EXPORT_PREDICTIONS_CSV': {
        const {
          search = '',
          aspectFilter = 'ALL',
          sentimentFilter = 'ALL',
          statusFilter = 'ALL',
        } = msg as {
          search?: string;
          aspectFilter?: string;
          sentimentFilter?: string;
          statusFilter?: 'ALL' | 'CORRECT' | 'INCORRECT';
        };

        const q = search.trim().toLowerCase();
        const exportRows: Array<Record<string, string | number>> = [];
        let rowNum = 1;

        const store = state.predStore;
        if (store) {
          const commentCol = getColumnArray(state.mapping.comment);
          const targetAspId =
            aspectFilter === 'ALL' ? -1 : store.aspects.indexOf(aspectFilter);
          const targetSentId =
            sentimentFilter === 'ALL' ? -1 : store.labels.indexOf(sentimentFilter);

          for (let i = 0; i < store.totalCount; i++) {
            if (targetAspId !== -1 && store.aspectIds[i] !== targetAspId) continue;
            const actId = store.actualLabelIds[i];
            const predId = store.predLabelIds[i];
            if (
              targetSentId !== -1 &&
              actId !== targetSentId &&
              predId !== targetSentId
            ) {
              continue;
            }
            const isCorr = actId === predId;
            if (statusFilter === 'CORRECT' && !isCorr) continue;
            if (statusFilter === 'INCORRECT' && isCorr) continue;

            const pos = store.testPositions[i];
            const rIdx = state.activeIndices[pos];
            const rev = getCellValue(commentCol, rIdx);
            const proc = state.processedTexts[pos] ?? '';
            if (q && !rev.toLowerCase().includes(q) && !proc.toLowerCase().includes(q)) {
              continue;
            }

            exportRows.push({
              No: rowNum++,
              Review: rev || proc,
              Aspect: store.aspects[store.aspectIds[i]] ?? '',
              Actual_Sentiment: store.labels[actId] ?? '',
              Predicted_Sentiment: store.labels[predId] ?? '',
              Confidence: Number((store.predConfidences[i] ?? 0).toFixed(4)),
              Status: isCorr ? 'Correct' : 'Incorrect',
            });
          }
        } else {
          const preds = state.predictions;
          for (let i = 0; i < preds.length; i++) {
            const p = preds[i];
            if (aspectFilter !== 'ALL' && p.aspect !== aspectFilter) continue;
            if (
              sentimentFilter !== 'ALL' &&
              p.actualSentiment !== sentimentFilter &&
              p.predictedSentiment !== sentimentFilter
            ) {
              continue;
            }
            if (statusFilter === 'CORRECT' && !p.isCorrect) continue;
            if (statusFilter === 'INCORRECT' && p.isCorrect) continue;
            if (
              q &&
              !p.review.toLowerCase().includes(q) &&
              !p.processedText.toLowerCase().includes(q)
            ) {
              continue;
            }
            exportRows.push({
              No: rowNum++,
              Review: p.review,
              Aspect: p.aspect,
              Actual_Sentiment: p.actualSentiment,
              Predicted_Sentiment: p.predictedSentiment,
              Confidence: Number((Number.isFinite(Number(p.confidence)) ? Number(p.confidence) : 0).toFixed(4)),
              Status: p.isCorrect ? 'Correct' : 'Incorrect',
            });
          }
        }

        const csvText = '\uFEFF' + Papa.unparse(exportRows, { quotes: true });
        self.postMessage({
          id,
          type: 'RESULT',
          payload: { csvText, count: exportRows.length },
        });
        break;
      }

      case 'GET_ALL_PREDICTIONS': {
        const { maxRows = 50000 } = msg as { maxRows?: number };
        const cap = Math.max(1, Math.floor(maxRows));
        const store = state.predStore;

        if (store) {
          const commentCol = getColumnArray(state.mapping.comment);
          const limit = Math.min(store.totalCount, cap);
          const rows: ClassificationPrediction[] = [];
          for (let i = 0; i < limit; i++) {
            const pos = store.testPositions[i];
            const rIdx = state.activeIndices[pos];
            const origComment = getCellValue(commentCol, rIdx);
            const processedText = state.processedTexts[pos] ?? '';
            const actualSentiment = store.labels[store.actualLabelIds[i]] ?? '';
            const predictedSentiment = store.labels[store.predLabelIds[i]] ?? '';
            const aspect = store.aspects[store.aspectIds[i]] ?? '';
            rows.push({
              id: rIdx + 1,
              review: origComment || processedText,
              processedText,
              aspect,
              actualSentiment,
              predictedSentiment,
              confidence: Math.max(0, Number(store.predConfidences[i] ?? 0)),
              isCorrect: store.predLabelIds[i] === store.actualLabelIds[i],
            });
          }
          self.postMessage({
            id,
            type: 'RESULT',
            payload: { rows, totalCount: store.totalCount },
          });
          break;
        }

        const preds = state.predictions.slice(0, cap);
        self.postMessage({
          id,
          type: 'RESULT',
          payload: { rows: preds, totalCount: state.predictions.length },
        });
        break;
      }

      case 'LOAD_SUPABASE_ROWS': {
        const {
          fileName,
          fileSizeBytes = 0,
          detectedDelimiter = ',',
          headers: rawHeaders,
          rows: rawRows,
          columnMapping,
        } = msg as {
          fileName: string;
          fileSizeBytes?: number;
          detectedDelimiter?: string;
          headers?: string[];
          rows: Array<{
            comment?: string;
            preprocess?: string;
            sentiment?: string;
            aspect?: string;
          }>;
          columnMapping?: Partial<ColumnMapping>;
        };

        state.datasetSearchCache = null;
        state.predFilterCache = null;
        state.predStore = null;
        state.predictions = [];
        state.pendingTestPositions = null;
        state.pendingTestAspectIds = null;
        state.pendingTestLabelIds = null;
        state.pendingLabels = [];
        state.pendingAspects = [];
        state.vocabSummary = null;
        state.processedTexts = [];

        const headers =
          rawHeaders && rawHeaders.length >= 4
            ? rawHeaders
            : ['comment', 'preprocess', 'sentiment', 'aspect'];

        const totalRows = rawRows.length;
        const columns: string[][] = headers.map(() => new Array<string>(totalRows));

        // Map known 4 fields cleanly to headers or auto-detected positions
        const colIdxComment = headers.indexOf(columnMapping?.comment || 'comment');
        const colIdxPre = headers.indexOf(columnMapping?.preprocess || 'preprocess');
        const colIdxSent = headers.indexOf(columnMapping?.sentiment || 'sentiment');
        const colIdxAsp = headers.indexOf(columnMapping?.aspect || 'aspect');

        const cIdx = colIdxComment >= 0 ? colIdxComment : 0;
        const pIdx = colIdxPre >= 0 ? colIdxPre : headers.length > 1 ? 1 : -1;
        const sIdx = colIdxSent >= 0 ? colIdxSent : headers.length > 2 ? 2 : -1;
        const aIdx = colIdxAsp >= 0 ? colIdxAsp : headers.length > 3 ? 3 : -1;

        for (let c = 0; c < headers.length; c++) {
          if (c !== cIdx && c !== pIdx && c !== sIdx && c !== aIdx) {
            columns[c].fill('');
          }
        }

        for (let i = 0; i < totalRows; i++) {
          const r = rawRows[i];
          if (cIdx >= 0) columns[cIdx][i] = r.comment ?? '';
          if (pIdx >= 0) columns[pIdx][i] = r.preprocess ?? '';
          if (sIdx >= 0) columns[sIdx][i] = r.sentiment ?? '';
          if (aIdx >= 0) columns[aIdx][i] = r.aspect ?? '';
        }

        const detectedMapping = autoDetectColumnMapping(headers);
        state.meta = {
          fileName,
          fileSizeBytes,
          detectedDelimiter,
          headers,
          malformedRowCount: 0,
        };
        state.headers = headers;
        state.columns = columns;
        state.totalRawRows = totalRows;
        state.mapping = {
          comment: columnMapping?.comment && headers.includes(columnMapping.comment)
            ? columnMapping.comment
            : detectedMapping.comment || headers[cIdx] || '',
          preprocess: columnMapping?.preprocess && headers.includes(columnMapping.preprocess)
            ? columnMapping.preprocess
            : detectedMapping.preprocess || (pIdx >= 0 ? headers[pIdx] : ''),
          sentiment: columnMapping?.sentiment && headers.includes(columnMapping.sentiment)
            ? columnMapping.sentiment
            : detectedMapping.sentiment || (sIdx >= 0 ? headers[sIdx] : ''),
          aspect: columnMapping?.aspect && headers.includes(columnMapping.aspect)
            ? columnMapping.aspect
            : detectedMapping.aspect || (aIdx >= 0 ? headers[aIdx] : ''),
        };

        const activeIndices = new Int32Array(totalRows);
        for (let i = 0; i < totalRows; i++) activeIndices[i] = i;
        state.activeIndices = activeIndices;

        recomputeValidationAndOverview();
        recomputePreprocessing(id, false);

        self.postMessage({
          id,
          type: 'RESULT',
          payload: {
            meta: state.meta,
            mapping: state.mapping,
            report: state.validationReport,
            overview: state.overviewSummary,
            preprocessingSummary: state.vocabSummary,
            initialPreviewRows: getInitialPreviewRows(15),
          },
        });
        break;
      }

      case 'BEGIN_SUPABASE_STREAM': {
        const {
          fileName,
          fileSizeBytes = 0,
          detectedDelimiter = ',',
          headers: rawHeaders,
          expectedRows = 0,
          columnMapping,
        } = msg as {
          fileName: string;
          fileSizeBytes?: number;
          detectedDelimiter?: string;
          headers?: string[];
          expectedRows?: number;
          columnMapping?: Partial<ColumnMapping>;
        };

        state.datasetSearchCache = null;
        state.predFilterCache = null;
        state.predStore = null;
        state.predictions = [];
        state.pendingTestPositions = null;
        state.pendingTestAspectIds = null;
        state.pendingTestLabelIds = null;
        state.pendingLabels = [];
        state.pendingAspects = [];
        state.vocabSummary = null;
        state.processedTexts = [];

        const headers =
          rawHeaders && rawHeaders.length >= 4
            ? rawHeaders
            : ['comment', 'preprocess', 'sentiment', 'aspect'];

        const preallocLen = Math.max(0, expectedRows);
        const columns: string[][] = headers.map(() =>
          preallocLen > 0 ? new Array<string>(preallocLen) : []
        );

        const colIdxComment = headers.indexOf(columnMapping?.comment || 'comment');
        const colIdxPre = headers.indexOf(columnMapping?.preprocess || 'preprocess');
        const colIdxSent = headers.indexOf(columnMapping?.sentiment || 'sentiment');
        const colIdxAsp = headers.indexOf(columnMapping?.aspect || 'aspect');

        const cIdx = colIdxComment >= 0 ? colIdxComment : 0;
        const pIdx = colIdxPre >= 0 ? colIdxPre : headers.length > 1 ? 1 : -1;
        const sIdx = colIdxSent >= 0 ? colIdxSent : headers.length > 2 ? 2 : -1;
        const aIdx = colIdxAsp >= 0 ? colIdxAsp : headers.length > 3 ? 3 : -1;

        if (preallocLen > 0) {
          for (let c = 0; c < headers.length; c++) {
            if (c !== cIdx && c !== pIdx && c !== sIdx && c !== aIdx) {
              columns[c].fill('');
            }
          }
        }

        state.supabaseStreamMeta = {
          fileName,
          fileSizeBytes,
          detectedDelimiter,
          headers,
          columns,
          expectedRows: preallocLen,
          loadedCount: 0,
          cIdx,
          pIdx,
          sIdx,
          aIdx,
          columnMapping,
        };

        self.postMessage({ id, type: 'RESULT', payload: { ready: true } });
        break;
      }

      case 'PUSH_SUPABASE_ROW_CHUNK': {
        const stream = state.supabaseStreamMeta;
        if (!stream) {
          throw new Error('Stream dataset Supabase belum diinisialisasi.');
        }
        const chunk = msg.rows as Array<{
          row_number?: number;
          comment?: string;
          preprocess?: string;
          sentiment?: string;
          aspect?: string;
        }>;

        const { columns, headers, cIdx, pIdx, sIdx, aIdx, expectedRows } = stream;
        for (let i = 0; i < chunk.length; i++) {
          const r = chunk[i];
          const rn = Number(r.row_number ?? 0);
          if (expectedRows > 0 && rn >= 1 && rn <= expectedRows) {
            const targetIdx = rn - 1;
            for (let c = 0; c < headers.length; c++) {
              if (c === cIdx) columns[c][targetIdx] = r.comment ?? '';
              else if (c === pIdx) columns[c][targetIdx] = r.preprocess ?? '';
              else if (c === sIdx) columns[c][targetIdx] = r.sentiment ?? '';
              else if (c === aIdx) columns[c][targetIdx] = r.aspect ?? '';
              else if (columns[c][targetIdx] === undefined) columns[c][targetIdx] = '';
            }
          } else {
            const appendIdx = columns[0]?.length ?? 0;
            for (let c = 0; c < headers.length; c++) {
              if (c === cIdx) columns[c][appendIdx] = r.comment ?? '';
              else if (c === pIdx) columns[c][appendIdx] = r.preprocess ?? '';
              else if (c === sIdx) columns[c][appendIdx] = r.sentiment ?? '';
              else if (c === aIdx) columns[c][appendIdx] = r.aspect ?? '';
              else columns[c][appendIdx] = '';
            }
          }
          stream.loadedCount++;
        }

        self.postMessage({
          id,
          type: 'RESULT',
          payload: { loadedCount: stream.loadedCount },
        });
        break;
      }

      case 'FINALIZE_SUPABASE_STREAM': {
        const stream = state.supabaseStreamMeta;
        if (!stream) {
          throw new Error('Stream dataset Supabase tidak ditemukan.');
        }

        const {
          fileName,
          fileSizeBytes,
          detectedDelimiter,
          headers,
          columns,
          expectedRows,
          loadedCount,
          cIdx,
          pIdx,
          sIdx,
          aIdx,
          columnMapping,
        } = stream;
        state.supabaseStreamMeta = null;

        // Compact undefined holes if fewer rows were received than preallocated,
        // and guarantee identical column lengths with no undefined holes.
        const maxColLen = columns.reduce((mx, col) => Math.max(mx, col.length), 0);
        const refIdx = cIdx >= 0 ? cIdx : pIdx >= 0 ? pIdx : sIdx >= 0 ? sIdx : aIdx >= 0 ? aIdx : 0;
        const refCol = columns[refIdx] ?? columns[0];
        if (expectedRows > 0 && refCol && loadedCount < maxColLen) {
          const denseIdx: number[] = [];
          for (let i = 0; i < maxColLen; i++) {
            const hasAny =
              refCol[i] !== undefined ||
              columns.some((col) => col[i] !== undefined);
            if (hasAny) denseIdx.push(i);
          }
          for (let c = 0; c < headers.length; c++) {
            const compacted = new Array<string>(denseIdx.length);
            for (let j = 0; j < denseIdx.length; j++) {
              compacted[j] = columns[c][denseIdx[j]] ?? '';
            }
            columns[c] = compacted;
          }
        } else {
          for (let c = 0; c < headers.length; c++) {
            const col = columns[c];
            if (col.length < maxColLen) {
              col.length = maxColLen;
            }
            for (let i = 0; i < maxColLen; i++) {
              if (col[i] === undefined) col[i] = '';
            }
          }
        }

        const totalRows = columns[0]?.length ?? loadedCount;
        const detectedMapping = autoDetectColumnMapping(headers);
        state.meta = {
          fileName,
          fileSizeBytes,
          detectedDelimiter,
          headers,
          malformedRowCount: 0,
        };
        state.headers = headers;
        state.columns = columns;
        state.totalRawRows = totalRows;
        state.mapping = {
          comment:
            columnMapping?.comment && headers.includes(columnMapping.comment)
              ? columnMapping.comment
              : detectedMapping.comment || headers[cIdx] || '',
          preprocess:
            columnMapping?.preprocess && headers.includes(columnMapping.preprocess)
              ? columnMapping.preprocess
              : detectedMapping.preprocess || (pIdx >= 0 ? headers[pIdx] : ''),
          sentiment:
            columnMapping?.sentiment && headers.includes(columnMapping.sentiment)
              ? columnMapping.sentiment
              : detectedMapping.sentiment || (sIdx >= 0 ? headers[sIdx] : ''),
          aspect:
            columnMapping?.aspect && headers.includes(columnMapping.aspect)
              ? columnMapping.aspect
              : detectedMapping.aspect || (aIdx >= 0 ? headers[aIdx] : ''),
        };

        const activeIndices = new Int32Array(totalRows);
        for (let i = 0; i < totalRows; i++) activeIndices[i] = i;
        state.activeIndices = activeIndices;

        recomputeValidationAndOverview();
        recomputePreprocessing(id, true);

        self.postMessage({
          id,
          type: 'RESULT',
          payload: {
            meta: state.meta,
            mapping: state.mapping,
            report: state.validationReport,
            overview: state.overviewSummary,
            preprocessingSummary: state.vocabSummary,
            initialPreviewRows: getInitialPreviewRows(15),
          },
        });
        break;
      }

      case 'EXPORT_DATASET_CSV': {
        if (!state.meta || state.headers.length === 0) {
          throw new Error('Tidak ada dataset aktif untuk diekspor.');
        }

        const delimiter = state.meta.detectedDelimiter || ',';
        const escapeCell = (val: string): string => {
          if (
            val.includes('"') ||
            val.includes('\n') ||
            val.includes('\r') ||
            val.includes(delimiter)
          ) {
            return `"${val.replace(/"/g, '""')}"`;
          }
          return val;
        };

        const numCols = state.headers.length;
        const n = state.activeIndices.length;
        const lines: string[] = new Array<string>(n + 1);
        lines[0] = state.headers.map(escapeCell).join(delimiter);

        for (let i = 0; i < n; i++) {
          const rIdx = state.activeIndices[i];
          const cells: string[] = new Array<string>(numCols);
          for (let c = 0; c < numCols; c++) {
            cells[c] = escapeCell(state.columns[c][rIdx] ?? '');
          }
          lines[i + 1] = cells.join(delimiter);
        }

        const csvText = lines.join('\r\n');
        self.postMessage({
          id,
          type: 'RESULT',
          payload: {
            csvText,
            rowCount: n,
            fileName: state.meta.fileName,
          },
        });
        break;
      }

      case 'CLEAR_PREDICTIONS': {
        state.predFilterCache = null;
        state.predStore = null;
        state.predictions = [];
        state.pendingTestPositions = null;
        state.pendingTestAspectIds = null;
        state.pendingTestLabelIds = null;
        state.pendingLabels = [];
        state.pendingAspects = [];
        self.postMessage({ id, type: 'RESULT', payload: { cleared: true } });
        break;
      }

      case 'CLEAR_DATASET': {
        state.meta = null;
        state.headers = [];
        state.columns = [];
        state.totalRawRows = 0;
        state.mapping = { comment: '', preprocess: '', sentiment: '', aspect: '' };
        state.activeIndices = new Int32Array(0);
        state.duplicateFlags = new Uint8Array(0);
        state.missingFlags = new Uint8Array(0);
        state.processedTexts = [];
        state.tokenCounts = new Uint16Array(0);
        state.usedSources = new Uint8Array(0);
        state.vocabSummary = null;
        state.validationReport = null;
        state.overviewSummary = null;
        state.predFilterCache = null;
        state.datasetSearchCache = null;
        state.predStore = null;
        state.predictions = [];
        state.pendingTestPositions = null;
        state.pendingTestAspectIds = null;
        state.pendingTestLabelIds = null;
        state.pendingLabels = [];
        state.pendingAspects = [];
        self.postMessage({ id, type: 'RESULT', payload: { cleared: true } });
        break;
      }

      default:
        throw new Error(`Unknown worker action: ${type}`);
    }
  } catch (err) {
    self.postMessage({
      id,
      type: 'ERROR',
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
