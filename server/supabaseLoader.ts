import crypto from 'node:crypto';
import os from 'node:os';
import { createClient, type SupabaseClient } from '@supabase/supabase-js';
import Papa from 'papaparse';
import type { LstmConfig, PreprocessingConfig } from '../src/types/absa';
import { fastPreprocessRow } from './preprocessing';
import { createSeededRng, encodeTokenIds } from './sparseAbsaLstm';
import type {
  PreparedServerDataset,
  SkippedRowsBreakdown,
  TrainingSplitSummary,
} from './types';

export interface ServerSupabaseContext {
  client: SupabaseClient | null;
  url: string;
  keyMode: 'anon' | 'none';
}

function normalizeUrl(raw: string): string {
  const cleaned = raw.trim().replace(/^["']+|["']+$/g, '').replace(/\/+$/, '');
  return cleaned.replace(/\/(rest|auth|storage|functions)\/v1$/i, '');
}

export function getServerSupabaseClient(): ServerSupabaseContext {
  const url = normalizeUrl(process.env.VITE_SUPABASE_URL || '');
  const anonKey = (process.env.VITE_SUPABASE_ANON_KEY || '').trim().replace(/^["']+|["']+$/g, '');

  if (!url || !anonKey) {
    return { client: null, url: '', keyMode: 'none' };
  }

  return {
    client: createClient(url, anonKey, {
      auth: { persistSession: false, autoRefreshToken: false },
    }),
    url,
    keyMode: 'anon',
  };
}

interface CompactValidRow {
  rowNumber: number;
  comment: string;
  processedText: string;
  sentiment: string;
  aspect: string;
}

interface CachedPreprocessedDataset {
  cacheKey: string;
  datasetId: string;
  datasetVersion: number;
  totalDatasetRows: number;
  rows: CompactValidRow[];
  skipped: SkippedRowsBreakdown;
  labelDistribution: Record<string, number>;
  aspectDistribution: Record<string, number>;
  dataSource: 'absa_dataset_rows' | 'storage_csv';
  cachedAt: number;
}

// Keep at most 1 compact preprocessed dataset in memory to guard server RAM
let activeDatasetCache: CachedPreprocessedDataset | null = null;

export function clearServerDatasetCache(datasetId?: string) {
  if (!datasetId || activeDatasetCache?.datasetId === datasetId) {
    activeDatasetCache = null;
  }
}

export function buildPreprocessingCacheKey(
  datasetId: string,
  datasetVersion: number,
  pre: PreprocessingConfig
): string {
  const hash = crypto
    .createHash('sha256')
    .update(JSON.stringify({ datasetId, datasetVersion, pre }))
    .digest('hex')
    .slice(0, 16);
  return `${datasetId}:v${datasetVersion}:${hash}`;
}

export function getMemorySnapshotMb(): { rssMb: number; freeMb: number; totalMb: number } {
  const mem = process.memoryUsage();
  return {
    rssMb: Math.round((mem.rss / (1024 * 1024)) * 10) / 10,
    freeMb: Math.round((os.freemem() / (1024 * 1024)) * 10) / 10,
    totalMb: Math.round((os.totalmem() / (1024 * 1024)) * 10) / 10,
  };
}

/**
 * Exact Hamilton / largest-remainder stratified sampling.
 * Guarantees that when validRows >= requestedCount, the returned array has
 * EXACTLY `requestedCount` indices, preserving sentiment×aspect proportions.
 */
export function exactStratifiedSampleIndices(
  rows: CompactValidRow[],
  requestedCount: number,
  seed: number
): number[] {
  const n = rows.length;
  if (requestedCount <= 0 || requestedCount >= n) {
    const all = new Array<number>(n);
    for (let i = 0; i < n; i++) all[i] = i;
    return all;
  }

  const rng = createSeededRng(seed);
  const groups = new Map<string, number[]>();
  for (let i = 0; i < n; i++) {
    const key = `${rows[i].sentiment}|||${rows[i].aspect}`;
    let g = groups.get(key);
    if (!g) {
      g = [];
      groups.set(key, g);
    }
    g.push(i);
  }

  // Deterministic Fisher-Yates shuffle inside each stratum
  const entries = Array.from(groups.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  const quotas: Array<{ key: string; indices: number[]; floor: number; frac: number }> = [];
  let sumFloor = 0;

  for (const [key, indices] of entries) {
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = indices[i];
      indices[i] = indices[j];
      indices[j] = tmp;
    }
    const exact = (indices.length / n) * requestedCount;
    const fl = Math.min(indices.length, Math.floor(exact));
    quotas.push({ key, indices, floor: fl, frac: exact - fl });
    sumFloor += fl;
  }

  // Distribute remaining seats to largest fractional remainders (respecting stratum capacity)
  let remaining = requestedCount - sumFloor;
  quotas.sort((a, b) => {
    if (b.frac !== a.frac) return b.frac - a.frac;
    return a.key.localeCompare(b.key);
  });

  const allocations = quotas.map((q) => q.floor);
  let idx = 0;
  let guard = 0;
  while (remaining > 0 && guard < quotas.length * 4) {
    if (allocations[idx] < quotas[idx].indices.length) {
      allocations[idx]++;
      remaining--;
    }
    idx = (idx + 1) % quotas.length;
    guard++;
  }

  const picked: number[] = [];
  for (let g = 0; g < quotas.length; g++) {
    const take = allocations[g];
    const indices = quotas[g].indices;
    for (let i = 0; i < take; i++) {
      picked.push(indices[i]);
    }
  }

  // Final deterministic shuffle
  for (let i = picked.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = picked[i];
    picked[i] = picked[j];
    picked[j] = tmp;
  }

  return picked;
}

/**
 * Exact reproducible 3-way stratified split (default 80% Train / 10% Validation / 10% Testing)
 * using Hamilton / largest-remainder allocation per (sentiment, aspect) group.
 */
export function exactThreeWayStratifiedSplit(
  rows: CompactValidRow[],
  selectedIndices: number[],
  trainRatio: number,
  valRatio: number,
  testRatio: number,
  seed: number
): { train: number[]; val: number[]; test: number[] } {
  const rng = createSeededRng(seed + 101);
  const total = selectedIndices.length;

  const targetTest = Math.max(1, Math.round(total * testRatio));
  const targetVal = Math.max(1, Math.round(total * valRatio));
  const targetTrain = Math.max(1, total - targetVal - targetTest);

  const groups = new Map<string, number[]>();
  for (let i = 0; i < total; i++) {
    const rowIdx = selectedIndices[i];
    const key = `${rows[rowIdx].sentiment}|||${rows[rowIdx].aspect}`;
    let g = groups.get(key);
    if (!g) {
      g = [];
      groups.set(key, g);
    }
    g.push(rowIdx);
  }

  const train: number[] = [];
  const val: number[] = [];
  const test: number[] = [];
  const leftover: number[] = [];

  const sortedGroups = Array.from(groups.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  for (const [, indices] of sortedGroups) {
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = indices[i];
      indices[i] = indices[j];
      indices[j] = tmp;
    }

    const gLen = indices.length;
    if (gLen <= 2) {
      for (const id of indices) leftover.push(id);
      continue;
    }

    const gTest = Math.floor(gLen * testRatio);
    const gVal = Math.floor(gLen * valRatio);
    const gTrain = Math.floor(gLen * trainRatio);

    let p = 0;
    for (let k = 0; k < gTest; k++) test.push(indices[p++]);
    for (let k = 0; k < gVal; k++) val.push(indices[p++]);
    for (let k = 0; k < gTrain; k++) train.push(indices[p++]);
    while (p < gLen) leftover.push(indices[p++]);
  }

  // Shuffle leftover items and fill exact targets
  for (let i = leftover.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = leftover[i];
    leftover[i] = leftover[j];
    leftover[j] = tmp;
  }

  for (const rowIdx of leftover) {
    if (test.length < targetTest) {
      test.push(rowIdx);
    } else if (val.length < targetVal) {
      val.push(rowIdx);
    } else if (train.length < targetTrain) {
      train.push(rowIdx);
    } else {
      train.push(rowIdx);
    }
  }

  // Shuffle each split deterministically
  const shuffle = (arr: number[]) => {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
  };
  shuffle(train);
  shuffle(val);
  shuffle(test);

  return { train, val, test };
}

async function fetchWithRetry<T>(
  fn: () => Promise<T>,
  label: string,
  maxRetries = 3,
  timeoutMs = 25000
): Promise<T> {
  let lastErr: unknown = null;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const result = await Promise.race([
        fn(),
        new Promise<never>((_, reject) =>
          setTimeout(() => reject(new Error(`Timeout (${timeoutMs}ms) saat ${label}`)), timeoutMs)
        ),
      ]);
      return result;
    } catch (err) {
      lastErr = err;
      if (attempt < maxRetries) {
        const delay = 600 * Math.pow(2, attempt);
        await new Promise((resolve) => setTimeout(resolve, delay));
      }
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(`Gagal ${label}`);
}

interface DatasetMetaInfo {
  datasetId: string;
  legacyId: string | null;
  fileName: string;
  expectedTotalRows: number;
  storageBucket: string | null;
  storagePath: string | null;
  detectedDelimiter: string;
}

async function resolveDatasetMeta(
  client: SupabaseClient,
  datasetId: string,
  datasetVersion: number
): Promise<DatasetMetaInfo> {
  const { data: ds, error: dsErr } = await client
    .from('datasets')
    .select('id, legacy_absa_dataset_id, file_name, total_rows, detected_delimiter')
    .eq('id', datasetId)
    .maybeSingle();

  if (dsErr) {
    let hostHint = '';
    try {
      const raw = normalizeUrl(process.env.VITE_SUPABASE_URL || '');
      const u = new URL(raw);
      hostHint = ` [host=${u.host}, path=${u.pathname}]`;
    } catch {
      hostHint = ' [invalid-url]';
    }
    throw new Error(`Gagal membaca metadata tabel datasets: ${dsErr.message}${hostHint}`);
  }

  let legacyId: string | null =
    ds && typeof ds.legacy_absa_dataset_id === 'string' ? ds.legacy_absa_dataset_id : null;
  let fileName: string = ds?.file_name || 'dataset.csv';
  let expectedTotalRows = Number(ds?.total_rows ?? 0);
  let detectedDelimiter: string = ds?.detected_delimiter || ';';
  let storageBucket: string | null = null;
  let storagePath: string | null = null;

  if (!ds) {
    const { data: leg, error: legErr } = await client
      .from('absa_datasets')
      .select('id, file_name, total_rows, detected_delimiter')
      .eq('id', datasetId)
      .maybeSingle();
    if (legErr && legErr.code !== 'PGRST205') {
      throw new Error(`Gagal membaca metadata tabel absa_datasets: ${legErr.message}`);
    }
    if (leg) {
      legacyId = leg.id;
      fileName = leg.file_name || fileName;
      expectedTotalRows = Number(leg.total_rows ?? 0);
      detectedDelimiter = leg.detected_delimiter || detectedDelimiter;
    }
  }

  // Resolve version-specific storage file from dataset_files
  const { data: verFile, error: vfErr } = await client
    .from('dataset_files')
    .select('storage_bucket, storage_path')
    .eq('dataset_id', datasetId)
    .eq('version_number', datasetVersion)
    .maybeSingle();
  if (vfErr && vfErr.code !== 'PGRST205') {
    throw new Error(`Gagal membaca referensi dataset_files: ${vfErr.message}`);
  }
  if (verFile?.storage_path) {
    storageBucket = verFile.storage_bucket || 'absa-datasets';
    storagePath = verFile.storage_path;
  }

  return {
    datasetId,
    legacyId,
    fileName,
    expectedTotalRows,
    storageBucket,
    storagePath,
    detectedDelimiter,
  };
}

function emptySkipped(): SkippedRowsBreakdown {
  return {
    emptyCommentOrText: 0,
    missingSentiment: 0,
    missingAspect: 0,
    emptyAfterPreprocessing: 0,
    duplicateRowNumber: 0,
    malformedOrFailed: 0,
    totalSkipped: 0,
  };
}

function finalizeSkipped(s: SkippedRowsBreakdown): SkippedRowsBreakdown {
  s.totalSkipped =
    s.emptyCommentOrText +
    s.missingSentiment +
    s.missingAspect +
    s.emptyAfterPreprocessing +
    s.duplicateRowNumber +
    s.malformedOrFailed;
  return s;
}

function processSingleRawRow(
  raw: {
    rowNumber: number;
    comment: string;
    preprocess: string;
    sentiment: string;
    aspect: string;
  },
  preConfig: PreprocessingConfig,
  seenRowNumbers: Set<number>,
  skipped: SkippedRowsBreakdown,
  rowsOut: CompactValidRow[],
  labelDistribution: Record<string, number>,
  aspectDistribution: Record<string, number>
) {
  if (raw.rowNumber > 0) {
    if (seenRowNumbers.has(raw.rowNumber)) {
      skipped.duplicateRowNumber++;
      return;
    }
    seenRowNumbers.add(raw.rowNumber);
  }

  const comment = (raw.comment ?? '').trim();
  const preprocess = (raw.preprocess ?? '').trim();
  const sentiment = (raw.sentiment ?? '').trim();
  const aspect = (raw.aspect ?? '').trim();

  if (!comment && !preprocess) {
    skipped.emptyCommentOrText++;
    return;
  }
  if (!sentiment) {
    skipped.missingSentiment++;
    return;
  }
  if (!aspect) {
    skipped.missingAspect++;
    return;
  }

  const preferPre = preConfig.inputSource === 'prefer_preprocess' && preprocess.length > 0;
  const sourceText = preferPre ? preprocess : comment || preprocess;
  const { finalText, tokenCount } = fastPreprocessRow(sourceText, preConfig, preferPre);
  if (!finalText || tokenCount === 0) {
    skipped.emptyAfterPreprocessing++;
    return;
  }

  rowsOut.push({
    rowNumber: raw.rowNumber,
    comment: comment.length > 320 ? comment.slice(0, 320) : comment,
    processedText: finalText,
    sentiment,
    aspect,
  });
  labelDistribution[sentiment] = (labelDistribution[sentiment] ?? 0) + 1;
  aspectDistribution[aspect] = (aspectDistribution[aspect] ?? 0) + 1;
}

export interface LoadDatasetProgress {
  phase: 'loading_data' | 'preprocessing';
  message: string;
  batchesLoaded: number;
  totalBatchesEstimate: number;
  loadedRows: number;
  totalDatasetRows: number;
  progressPct: number;
}

export async function loadAndPrepareServerDataset(params: {
  datasetId: string;
  datasetVersion: number;
  sampleScope: number; // 0 = Full Dataset
  randomSeed: number;
  config: LstmConfig;
  preprocessingConfig: PreprocessingConfig;
  cancelCheck?: () => boolean;
  onProgress?: (p: LoadDatasetProgress) => void;
}): Promise<PreparedServerDataset> {
  const {
    datasetId,
    datasetVersion,
    sampleScope,
    randomSeed,
    config,
    preprocessingConfig,
    cancelCheck,
    onProgress,
  } = params;

  const { client } = getServerSupabaseClient();
  if (!client) {
    throw new Error('Konfigurasi Supabase server belum tersedia (VITE_SUPABASE_URL / VITE_SUPABASE_ANON_KEY).');
  }

  const maxMemoryMb = 3072;
  const cacheKey = buildPreprocessingCacheKey(datasetId, datasetVersion, preprocessingConfig);
  let cached: CachedPreprocessedDataset | null =
    activeDatasetCache && activeDatasetCache.cacheKey === cacheKey ? activeDatasetCache : null;

  const cacheHit = Boolean(cached);

  if (!cached) {
    const meta = await resolveDatasetMeta(client, datasetId, datasetVersion);
    const batchSize = 1000;
    const candidateIds = Array.from(new Set([meta.datasetId, meta.legacyId].filter(Boolean) as string[]));

    // Pick candidate ID that actually has rows for this version
    let activeRowDatasetId: string | null = null;
    let exactRowCount = 0;

    for (const cid of candidateIds) {
      const { count } = await fetchWithRetry(
        async () =>
          client
            .from('absa_dataset_rows')
            .select('id', { count: 'exact', head: true })
            .eq('dataset_id', cid)
            .eq('dataset_version', datasetVersion),
        `menghitung jumlah baris absa_dataset_rows (${cid})`
      );
      if ((count ?? 0) > exactRowCount) {
        exactRowCount = count ?? 0;
        activeRowDatasetId = cid;
      }
    }

    const rowsOut: CompactValidRow[] = [];
    const seenRowNumbers = new Set<number>();
    const skipped = emptySkipped();
    const labelDistribution: Record<string, number> = {};
    const aspectDistribution: Record<string, number> = {};
    let totalReadRows = 0;
    let dataSource: 'absa_dataset_rows' | 'storage_csv' = 'absa_dataset_rows';

    // Use absa_dataset_rows via ID keyset pagination whenever it exists and matches expected count
    const canUseRowsTable =
      activeRowDatasetId !== null &&
      exactRowCount > 0 &&
      (meta.expectedTotalRows === 0 || exactRowCount >= meta.expectedTotalRows * 0.99 || !meta.storagePath);

    if (canUseRowsTable && activeRowDatasetId) {
      const totalBatchesEst = Math.max(1, Math.ceil(exactRowCount / batchSize));
      let lastId = 0;
      let batchNum = 0;

      while (true) {
        if (cancelCheck?.()) throw new Error('JOB_CANCELLED');

        const mem = getMemorySnapshotMb();
        if (mem.rssMb > maxMemoryMb * 0.92) {
          throw new Error(
            `Batas aman memori server hampir tercapai (${mem.rssMb.toFixed(0)} MB / ${maxMemoryMb} MB). Gunakan cakupan sampel lebih kecil atau aktifkan Python Trainer server.`
          );
        }

        const page = await fetchWithRetry(async () => {
          const { data, error } = await client
            .from('absa_dataset_rows')
            .select('id, row_number, comment, preprocess, sentiment, aspect')
            .eq('dataset_id', activeRowDatasetId!)
            .eq('dataset_version', datasetVersion)
            .gt('id', lastId)
            .order('id', { ascending: true })
            .limit(batchSize);
          if (error) throw new Error(error.message);
          return data ?? [];
        }, `membaca batch ke-${batchNum + 1} (id > ${lastId})`);

        if (page.length === 0) break;
        batchNum++;

        for (let i = 0; i < page.length; i++) {
          const r = page[i] as {
            id: number;
            row_number: number;
            comment: string;
            preprocess: string;
            sentiment: string;
            aspect: string;
          };
          lastId = Number(r.id);
          totalReadRows++;
          processSingleRawRow(
            {
              rowNumber: Number(r.row_number ?? totalReadRows),
              comment: r.comment,
              preprocess: r.preprocess,
              sentiment: r.sentiment,
              aspect: r.aspect,
            },
            preprocessingConfig,
            seenRowNumbers,
            skipped,
            rowsOut,
            labelDistribution,
            aspectDistribution
          );
        }

        const pct = Math.min(24, Math.round((totalReadRows / Math.max(1, exactRowCount)) * 22) + 2);
        onProgress?.({
          phase: 'loading_data',
          message: `Membaca Supabase (Keyset ID) batch ${batchNum}/${totalBatchesEst} · ${totalReadRows.toLocaleString('id-ID')} / ${exactRowCount.toLocaleString('id-ID')} baris (${rowsOut.length.toLocaleString('id-ID')} valid)...`,
          batchesLoaded: batchNum,
          totalBatchesEstimate: totalBatchesEst,
          loadedRows: totalReadRows,
          totalDatasetRows: exactRowCount,
          progressPct: pct,
        });

        if (page.length < batchSize) break;
      }

      if (totalReadRows < exactRowCount) {
        throw new Error(
          `Pembacaan dataset tidak lengkap: hanya terbaca ${totalReadRows.toLocaleString('id-ID')} dari ${exactRowCount.toLocaleString('id-ID')} baris di absa_dataset_rows.`
        );
      }
    } else if (meta.storageBucket && meta.storagePath) {
      dataSource = 'storage_csv';
      onProgress?.({
        phase: 'loading_data',
        message: `Mengunduh CSV asli "${meta.fileName}" (v${datasetVersion}) dari Supabase Storage...`,
        batchesLoaded: 0,
        totalBatchesEstimate: 1,
        loadedRows: 0,
        totalDatasetRows: meta.expectedTotalRows,
        progressPct: 4,
      });

      const { data: blob, error: dlErr } = await fetchWithRetry(
        async () => client.storage.from(meta.storageBucket!).download(meta.storagePath!),
        `mengunduh CSV ${meta.fileName} dari Storage`,
        2,
        60000
      );
      if (dlErr || !blob) {
        throw new Error(`Gagal mengunduh CSV dari Supabase Storage: ${dlErr?.message || 'File kosong'}`);
      }

      const csvText = await blob.text();
      if (cancelCheck?.()) throw new Error('JOB_CANCELLED');

      onProgress?.({
        phase: 'preprocessing',
        message: `Parsing & preprocessing CSV "${meta.fileName}" di server...`,
        batchesLoaded: 1,
        totalBatchesEstimate: 1,
        loadedRows: 0,
        totalDatasetRows: meta.expectedTotalRows,
        progressPct: 14,
      });

      let rowIdx = 0;
      const parsed = Papa.parse<Record<string, string>>(csvText, {
        header: true,
        delimiter: meta.detectedDelimiter || ';',
        skipEmptyLines: true,
        step: (result) => {
          rowIdx++;
          const d = result.data || {};
          const keys = Object.keys(d);
          const pick = (cands: string[]) => {
            for (const c of cands) {
              const found = keys.find((k) => k.toLowerCase().trim() === c);
              if (found) return String(d[found] ?? '');
            }
            return '';
          };
          totalReadRows++;
          processSingleRawRow(
            {
              rowNumber: rowIdx,
              comment: pick(['comment', 'review', 'ulasan', 'text', 'content']),
              preprocess: pick(['preprocess', 'preprocessed', 'clean_text', 'cleaned']),
              sentiment: pick(['sentiment', 'sentimen', 'label']),
              aspect: pick(['aspect', 'aspek', 'category', 'kategori']),
            },
            preprocessingConfig,
            seenRowNumbers,
            skipped,
            rowsOut,
            labelDistribution,
            aspectDistribution
          );
        },
      });
      if (parsed.errors.length > 0) {
        skipped.malformedOrFailed += parsed.errors.length;
      }
    } else {
      throw new Error(
        `Dataset "${meta.fileName}" (v${datasetVersion}) tidak memiliki baris di absa_dataset_rows maupun file CSV di Supabase Storage.`
      );
    }

    seenRowNumbers.clear();
    finalizeSkipped(skipped);

    if (rowsOut.length < 10) {
      throw new Error(
        `Baris valid terlalu sedikit (${rowsOut.length} baris) setelah validasi & preprocessing.`
      );
    }

    cached = {
      cacheKey,
      datasetId,
      datasetVersion,
      totalDatasetRows: totalReadRows,
      rows: rowsOut,
      skipped,
      labelDistribution,
      aspectDistribution,
      dataSource,
      cachedAt: Date.now(),
    };
    activeDatasetCache = cached;
  } else {
    onProgress?.({
      phase: 'preprocessing',
      message: `Menggunakan cache preprocessing server (${cached.rows.length.toLocaleString('id-ID')} baris siap pakai)...`,
      batchesLoaded: 1,
      totalBatchesEstimate: 1,
      loadedRows: cached.totalDatasetRows,
      totalDatasetRows: cached.totalDatasetRows,
      progressPct: 22,
    });
  }

  // Enforce exact requested sampleScope (0 = Full Dataset)
  const validRows = cached.rows.length;
  const effectiveSampleCount =
    sampleScope > 0 ? Math.min(validRows, Math.floor(sampleScope)) : validRows;

  onProgress?.({
    phase: 'preprocessing',
    message:
      sampleScope > 0 && sampleScope < validRows
        ? `Stratified sampling tepat ${effectiveSampleCount.toLocaleString('id-ID')} baris & split 80/10/10 (seed ${randomSeed})...`
        : `Split 80/10/10 seluruh ${effectiveSampleCount.toLocaleString('id-ID')} baris valid (seed ${randomSeed})...`,
    batchesLoaded: 1,
    totalBatchesEstimate: 1,
    loadedRows: cached.totalDatasetRows,
    totalDatasetRows: cached.totalDatasetRows,
    progressPct: 25,
  });

  const selectedIndices = exactStratifiedSampleIndices(
    cached.rows,
    effectiveSampleCount,
    randomSeed
  );

  // Strict 80% Train / 10% Validation / 10% Testing reproducible split
  const { train: trainIdx, val: valIdx, test: testIdx } = exactThreeWayStratifiedSplit(
    cached.rows,
    selectedIndices,
    0.8,
    0.1,
    0.1,
    randomSeed
  );

  // Compute global label & aspect lists deterministically
  const labelSet = new Set<string>();
  const aspectSet = new Set<string>();
  for (const i of selectedIndices) {
    labelSet.add(cached.rows[i].sentiment);
    aspectSet.add(cached.rows[i].aspect);
  }
  const labels = Array.from(labelSet).sort();
  const aspects = Array.from(aspectSet).sort();
  const labelToId: Record<string, number> = {};
  labels.forEach((l, i) => (labelToId[l] = i));
  const aspectVocab: Record<string, number> = {};
  aspects.forEach((a, i) => (aspectVocab[a] = i));

  // CRITICAL: ZERO DATA LEAKAGE — Fit vocabulary strictly on TRAIN split ONLY!
  const tokenFreq = new Map<string, number>();
  for (let i = 0; i < trainIdx.length; i++) {
    const txt = cached.rows[trainIdx[i]].processedText;
    let start = -1;
    for (let p = 0; p <= txt.length; p++) {
      const isSpace = p === txt.length || txt.charCodeAt(p) <= 32;
      if (!isSpace) {
        if (start === -1) start = p;
      } else if (start !== -1) {
        const tok = txt.slice(start, p);
        start = -1;
        tokenFreq.set(tok, (tokenFreq.get(tok) ?? 0) + 1);
      }
    }
  }

  const vocabulary: Record<string, number> = { '<PAD>': 0, '<UNK>': 1 };
  let nextVocabId = 2;
  for (const asp of aspects) {
    const aspToken = `__asp_${asp.toLowerCase().replace(/\s+/g, '_')}__`;
    if (vocabulary[aspToken] === undefined) {
      vocabulary[aspToken] = nextVocabId++;
    }
  }

  const maxWords = Math.max(100, config.maxWords || 5000);
  const sortedTokens = Array.from(tokenFreq.entries()).sort((a, b) => b[1] - a[1]);
  for (let i = 0; i < sortedTokens.length && nextVocabId < maxWords; i++) {
    const tok = sortedTokens[i][0];
    if (vocabulary[tok] === undefined) {
      vocabulary[tok] = nextVocabId++;
    }
  }
  const vocabSize = nextVocabId;
  tokenFreq.clear();

  // Encode splits into compact Int32Arrays
  const maxSeqLen = Math.max(4, config.maxSeqLen || 28);
  const encodeSplit = (indices: number[]) => {
    const seqFlat = new Int32Array(indices.length * maxSeqLen);
    const aspIds = new Int32Array(indices.length);
    const lblIds = new Int32Array(indices.length);
    for (let i = 0; i < indices.length; i++) {
      const row = cached!.rows[indices[i]];
      encodeTokenIds(row.processedText, row.aspect, vocabulary, maxSeqLen, seqFlat, i * maxSeqLen);
      aspIds[i] = aspectVocab[row.aspect] ?? 0;
      lblIds[i] = labelToId[row.sentiment] ?? 0;
    }
    return { seqFlat, aspIds, lblIds };
  };

  const trainEnc = encodeSplit(trainIdx);
  const valEnc = encodeSplit(valIdx);
  const testEnc = encodeSplit(testIdx);

  // Build dataset aspect base counts from full selected scope
  const aspectCountsMap = new Map<string, { total: number; counts: Record<string, number> }>();
  for (const a of aspects) {
    aspectCountsMap.set(a, { total: 0, counts: {} });
  }
  for (const i of selectedIndices) {
    const row = cached.rows[i];
    const entry = aspectCountsMap.get(row.aspect)!;
    entry.total++;
    entry.counts[row.sentiment] = (entry.counts[row.sentiment] ?? 0) + 1;
  }
  const datasetAspectBase = aspects.map((aspect) => {
    const e = aspectCountsMap.get(aspect)!;
    return {
      aspect,
      totalDatasetCount: e.total,
      datasetSentimentCounts: e.counts,
    };
  });

  // Keep up to 250 preview test items for Evaluation preview and up to 50,000 for Supabase model_predictions & test_predictions.json
  const previewLimit = Math.min(250, testIdx.length);
  const exportLimit = Math.min(50000, testIdx.length);
  const previewTestMeta = [];
  const exportTestMeta = [];
  for (let i = 0; i < exportLimit; i++) {
    const row = cached.rows[testIdx[i]];
    const item = {
      id: row.rowNumber || i + 1,
      review: row.comment || row.processedText,
      processedText: row.processedText,
      aspect: row.aspect,
      actualSentiment: row.sentiment,
    };
    if (i < previewLimit) {
      previewTestMeta.push(item);
    }
    exportTestMeta.push(item);
  }

  const splitSummary: TrainingSplitSummary = {
    totalDatasetRows: cached.totalDatasetRows,
    validRows: cached.rows.length,
    selectedRows: selectedIndices.length,
    loadedRows: cached.totalDatasetRows,
    trainSize: trainIdx.length,
    valSize: valIdx.length,
    testSize: testIdx.length,
    splitMode: '80_10_10',
    randomSeed,
    cacheHit,
    dataSource: cached.dataSource,
    skipped: cached.skipped,
    labelDistribution: cached.labelDistribution,
    aspectDistribution: cached.aspectDistribution,
  };

  return {
    labels,
    aspects,
    vocabulary,
    vocabSize,
    aspectVocab,
    maxSeqLen,
    trainSize: trainIdx.length,
    valSize: valIdx.length,
    testSize: testIdx.length,
    trainSeqFlat: trainEnc.seqFlat,
    trainAspectIds: trainEnc.aspIds,
    trainLabelIds: trainEnc.lblIds,
    valSeqFlat: valEnc.seqFlat,
    valAspectIds: valEnc.aspIds,
    valLabelIds: valEnc.lblIds,
    testSeqFlat: testEnc.seqFlat,
    testAspectIds: testEnc.aspIds,
    testLabelIds: testEnc.lblIds,
    datasetAspectBase,
    previewTestMeta,
    exportTestMeta,
    splitSummary,
  };
}
