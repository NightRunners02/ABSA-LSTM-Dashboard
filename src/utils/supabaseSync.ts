import {
  ClassificationPrediction,
  ColumnMapping,
  DatasetValidationReport,
  EpochMetric,
  EvaluationReport,
  OverviewSummary,
  PreprocessingSummary,
  ReviewRecord,
  SerializedTfModel,
  TrainedModelArtifact,
  TrainingSpeedPreset,
  TrainingStopReason,
} from '../types/absa';
import {
  isSupabaseConfigured,
  supabase,
  supabaseAnonKey,
  supabaseUrl,
} from './supabaseClient';
import {
  computeBlobSha256,
  TUS_CHUNK_SIZE_BYTES,
  uploadBlobViaTusResumable,
} from './tusUpload';
import { dataWorkerClient } from './workerClient';

export const DUPLICATE_DATASET_MESSAGE =
  'Dataset dengan nama tersebut sudah tersimpan di Supabase. Gunakan dataset yang tersedia agar tidak terjadi duplikasi.';

export class DuplicateDatasetError extends Error {
  existingDataset: SupabaseDatasetItem;
  constructor(existingDataset: SupabaseDatasetItem, message = DUPLICATE_DATASET_MESSAGE) {
    super(message);
    this.name = 'DuplicateDatasetError';
    this.existingDataset = existingDataset;
  }
}

export interface SupabaseSyncStatus {
  state: 'idle' | 'syncing' | 'saved' | 'error';
  datasetId: string | null;
  syncedRows: number;
  totalRows: number;
  uploadedBytes?: number;
  totalBytes?: number;
  uploadPercent?: number;
  message: string;
}

export interface SupabaseTrainingSaveStatus {
  state: 'idle' | 'saving' | 'saved' | 'error';
  runId: string | null;
  message: string;
}

export interface AbsaDatasetRowsStats {
  datasetId: string;
  datasetVersion: number;
  expectedTotalRows: number;
  actualRowCount: number;
  distinctRowCount: number;
  minId: number;
  maxId: number;
  minRowNumber: number;
  maxRowNumber: number;
  hasDuplicates: boolean;
  hasGaps: boolean;
  isComplete: boolean;
}

export interface SupabaseDatasetItem {
  id: string;
  legacyId: string | null;
  fileName: string;
  fileSizeBytes: number;
  detectedDelimiter: string;
  encoding?: string;
  checksumSha256?: string | null;
  uploadStatus?: string;
  totalRows: number;
  validRows: number;
  duplicateRowCount: number;
  missingRowCount: number;
  columns: string[];
  columnMapping?: Partial<ColumnMapping>;
  currentVersion: number;
  rowsSynced: number;
  storageBucket: string | null;
  storagePath: string | null;
  previewRows: ReviewRecord[];
  createdAt: string;
  updatedAt: string;
  sourceTable: 'datasets' | 'absa_datasets';
}

export interface SavedModelSummary {
  id: string;
  sessionId: string | null;
  datasetId: string | null;
  datasetVersion: number;
  datasetName: string;
  datasetDeletedAt: string | null;
  modelName: string;
  aspectConditioning: string;
  speedPreset?: TrainingSpeedPreset;
  stopReason?: TrainingStopReason;
  stopReasonMessage?: string;
  bestEpoch?: number;
  earlyStoppedEpoch?: number;
  trainSize: number;
  valSize: number;
  testSize: number;
  vocabSize: number;
  accuracy: number;
  macroF1: number;
  weightedF1: number;
  trainingDurationMs: number;
  epochsCompleted: number;
  hasWeights: boolean;
  predictionsCount?: number;
  predictionsStoragePath?: string | null;
  createdAt: string;
  sourceTable: 'trained_models' | 'absa_training_runs';
}

export class DatasetDeletionStageError extends Error {
  stage: 'inspection' | 'storage' | 'database' | 'verification';
  retryable: boolean;
  constructor(
    stage: 'inspection' | 'storage' | 'database' | 'verification',
    message: string,
    retryable = true
  ) {
    super(message);
    this.name = 'DatasetDeletionStageError';
    this.stage = stage;
    this.retryable = retryable;
  }
}

export interface DatasetDependencyInfo {
  datasetId: string;
  legacyId: string | null;
  fileName: string;
  modelsCount: number;
  sessionsCount: number;
  configsCount: number;
  rowsCount?: number;
  filesCount?: number;
  versionsCount?: number;
  metricsCount?: number;
  storageFiles: Array<{ bucket: string; path: string }>;
  modelStorageFiles: Array<{ bucket: string; path: string }>;
  affectedModels: Array<{
    id: string;
    modelName: string;
    datasetVersion: number;
    createdAt: string;
  }>;
}

export interface DeleteDatasetResult {
  deletedDatasetId: string;
  fileName: string;
  removedStorageCount: number;
  deletedModelsCount: number;
  deletedSessionsCount: number;
  deletedConfigsCount: number;
  deletedCounts?: Record<string, number>;
  verifiedClean?: boolean;
}

export interface DeleteModelResult {
  deletedModelId: string;
  modelName: string;
  removedStorageCount: number;
}

export interface LoadedModelBundle {
  summary: SavedModelSummary;
  artifact: TrainedModelArtifact;
  serializedModel: SerializedTfModel | null;
  predictions: ClassificationPrediction[];
  predictionsSource: 'database' | 'storage' | 'preview';
}

function toFiniteNumber(value: unknown, fallback = 0): number {
  const n = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function normalizePredictionsList(raw: unknown): ClassificationPrediction[] {
  if (!Array.isArray(raw)) return [];
  const out: ClassificationPrediction[] = [];
  for (let i = 0; i < raw.length; i++) {
    const item = raw[i] as Record<string, unknown> | null;
    if (!item || typeof item !== 'object') continue;
    const actualSentiment = String(item.actualSentiment ?? item.actual_sentiment ?? '');
    const predictedSentiment = String(item.predictedSentiment ?? item.predicted_sentiment ?? '');
    out.push({
      id: toFiniteNumber(item.id ?? item.row_number, i + 1),
      review: String(item.review ?? item.comment ?? ''),
      processedText: String(item.processedText ?? item.processed_text ?? ''),
      aspect: String(item.aspect ?? ''),
      actualSentiment,
      predictedSentiment,
      confidence: Math.max(0, Math.min(1, toFiniteNumber(item.confidence, 0))),
      isCorrect:
        typeof item.isCorrect === 'boolean'
          ? item.isCorrect
          : typeof item.is_correct === 'boolean'
            ? item.is_correct
            : actualSentiment !== '' && actualSentiment === predictedSentiment,
    });
  }
  return out;
}

function isMissingTableOrFnError(err: { code?: string; message?: string } | null | undefined): boolean {
  if (!err) return false;
  const code = err.code ?? '';
  const msg = err.message ?? '';
  return (
    code === 'PGRST205' ||
    code === 'PGRST202' ||
    code === '42P01' ||
    /relation .* does not exist|Could not find the (table|function)/i.test(msg)
  );
}

async function saveModelPredictionsToSupabase(params: {
  client: NonNullable<typeof supabase>;
  modelId: string;
  datasetId: string | null;
  predictions: ClassificationPrediction[];
  clearExisting: boolean;
  persistDbRows: boolean;
}): Promise<{ predictionsStoragePath: string | null; savedDbCount: number }> {
  const { client, modelId, datasetId, predictions, clearExisting, persistDbRows } = params;
  if (predictions.length === 0) {
    return { predictionsStoragePath: null, savedDbCount: 0 };
  }

  let predictionsStoragePath: string | null = null;
  try {
    const predPath = `${datasetId || 'local'}/${modelId}/test_predictions.json`;
    const predBlob = new Blob([JSON.stringify(predictions)], {
      type: 'application/json',
    });
    const { error: uploadErr } = await client.storage.from('absa-models').upload(predPath, predBlob, {
      contentType: 'application/json',
      upsert: true,
    });
    if (!uploadErr) {
      predictionsStoragePath = predPath;
    }
  } catch {
    // Non-fatal: continue saving directly to public.model_predictions
  }

  let savedDbCount = 0;
  if (persistDbRows) {
    let tableAvailable = true;
    if (clearExisting) {
      const { error: delErr } = await client
        .from('model_predictions')
        .delete()
        .eq('model_id', modelId);
      if (isMissingTableOrFnError(delErr)) {
        tableAvailable = false;
      }
    }

    if (tableAvailable) {
      const chunkSize = 500;
      let useRpc = true;
      for (let offset = 0; offset < predictions.length; offset += chunkSize) {
        const slice = predictions.slice(offset, offset + chunkSize);
        const rpcRows = slice.map((p, idx) => ({
          test_index: offset + idx,
          row_number: Math.max(1, Math.floor(toFiniteNumber(p.id, offset + idx + 1))),
          review: String(p.review ?? ''),
          processed_text: String(p.processedText ?? ''),
          aspect: String(p.aspect ?? ''),
          actual_sentiment: String(p.actualSentiment ?? ''),
          predicted_sentiment: String(p.predictedSentiment ?? ''),
          confidence: Math.max(0, Math.min(1, toFiniteNumber(p.confidence, 0))),
          is_correct: Boolean(
            typeof p.isCorrect === 'boolean'
              ? p.isCorrect
              : p.actualSentiment !== '' && p.actualSentiment === p.predictedSentiment
          ),
        }));

        let batchOk = false;
        let fatalStop = false;

        for (let attempt = 0; attempt < 3; attempt++) {
          if (attempt > 0) {
            await new Promise((r) => setTimeout(r, 400 * Math.pow(2, attempt - 1)));
          }

          if (useRpc) {
            const { error: rpcErr } = await client.rpc('upsert_model_predictions_batch', {
              p_model_id: modelId,
              p_dataset_id: datasetId,
              p_rows: rpcRows,
            });
            if (!rpcErr) {
              batchOk = true;
              break;
            }
            if (isMissingTableOrFnError(rpcErr)) {
              useRpc = false;
            } else if (rpcErr.code === '23503') {
              fatalStop = true;
              break;
            } else {
              continue;
            }
          }

          const restRows = rpcRows.map((r) => ({
            model_id: modelId,
            dataset_id: datasetId,
            ...r,
          }));
          const { error: restErr } = await client
            .from('model_predictions')
            .upsert(restRows, { onConflict: 'model_id,test_index' });

          if (!restErr) {
            batchOk = true;
            break;
          }
          if (isMissingTableOrFnError(restErr) || restErr.code === '23503') {
            fatalStop = true;
            break;
          }
        }

        if (fatalStop) break;
        if (batchOk) {
          savedDbCount += slice.length;
        }
      }
    }

    // Update trained_models summary metadata (silently skipped if columns not yet added)
    try {
      const updatePayload: Record<string, unknown> = {
        predictions_count: savedDbCount > 0 ? savedDbCount : predictions.length,
      };
      if (predictionsStoragePath) {
        updatePayload.predictions_storage_path = predictionsStoragePath;
      }
      await client.from('trained_models').update(updatePayload).eq('id', modelId);
    } catch {
      // Non-fatal on older schemas without predictions_count / predictions_storage_path
    }
  }

  return { predictionsStoragePath, savedDbCount };
}

async function fetchAllModelPredictionsFromSupabase(params: {
  client: NonNullable<typeof supabase>;
  modelId: string;
  datasetId: string | null;
  weightsStoragePath?: string | null;
  predictionsStoragePath?: string | null;
}): Promise<{ predictions: ClassificationPrediction[]; source: 'database' | 'storage' | 'preview' }> {
  const { client, modelId, datasetId, weightsStoragePath, predictionsStoragePath } = params;

  // Priority 1: Read ALL rows from public.model_predictions using keyset pagination (no 1,000-row cap)
  try {
    const dbRows: Array<Record<string, unknown> & { id: number; test_index: number }> = [];
    let lastId = 0;
    const pageSize = 1000;
    let dbFailed = false;

    while (true) {
      const { data, error } = await client
        .from('model_predictions')
        .select(
          'id, test_index, row_number, review, processed_text, aspect, actual_sentiment, predicted_sentiment, confidence, is_correct'
        )
        .eq('model_id', modelId)
        .gt('id', lastId)
        .order('id', { ascending: true })
        .limit(pageSize);

      if (error) {
        dbFailed = true;
        break;
      }
      if (!Array.isArray(data) || data.length === 0) break;

      for (let i = 0; i < data.length; i++) {
        dbRows.push(data[i] as Record<string, unknown> & { id: number; test_index: number });
      }
      const nextLastId = Number(data[data.length - 1].id ?? 0);
      if (nextLastId <= lastId || data.length < pageSize) break;
      lastId = nextLastId;
    }

    if (!dbFailed && dbRows.length > 0) {
      dbRows.sort((a, b) => Number(a.test_index ?? 0) - Number(b.test_index ?? 0));
      const normalized = normalizePredictionsList(dbRows);
      if (normalized.length > 0) {
        return { predictions: normalized, source: 'database' };
      }
    }
  } catch {
    // Fall through to Storage backup
  }

  // Priority 2: Download full test_predictions.json from Supabase Storage
  const candidatePredPaths = Array.from(
    new Set(
      [
        predictionsStoragePath || null,
        weightsStoragePath ? weightsStoragePath.replace(/[^/]+$/, 'test_predictions.json') : null,
        `${datasetId || 'local'}/${modelId}/test_predictions.json`,
        `local/${modelId}/test_predictions.json`,
      ].filter(Boolean) as string[]
    )
  );
  for (const predPath of candidatePredPaths) {
    try {
      const { data: predBlob, error: predErr } = await client.storage
        .from('absa-models')
        .download(predPath);
      if (!predErr && predBlob) {
        const normalized = normalizePredictionsList(JSON.parse(await predBlob.text()));
        if (normalized.length > 0) {
          return { predictions: normalized, source: 'storage' };
        }
      }
    } catch {
      // Try next candidate
    }
  }

  return { predictions: [], source: 'preview' };
}

function normalizeHistoryList(raw: unknown): EpochMetric[] {
  if (!Array.isArray(raw)) return [];
  return raw.map((entry, idx) => {
    const e = (entry && typeof entry === 'object' ? entry : {}) as Record<string, unknown>;
    return {
      epoch: toFiniteNumber(e.epoch, idx + 1),
      loss: toFiniteNumber(e.loss, 0),
      acc: toFiniteNumber(e.acc ?? e.accuracy, 0),
      valLoss: toFiniteNumber(e.valLoss ?? e.val_loss, 0),
      valAcc: toFiniteNumber(e.valAcc ?? e.val_acc ?? e.valAccuracy, 0),
      elapsedMs: toFiniteNumber(e.elapsedMs ?? e.elapsed_ms, 0),
    };
  });
}

function normalizeEvaluationReport(
  raw: unknown,
  fallback?: {
    accuracy?: number;
    macroPrecision?: number;
    macroRecall?: number;
    macroF1?: number;
    weightedPrecision?: number;
    weightedRecall?: number;
    weightedF1?: number;
    perClass?: unknown;
    labels?: unknown;
    confusionMatrix?: unknown;
    totalSamples?: number;
    correctCount?: number;
    incorrectCount?: number;
    aspectEvaluations?: unknown;
  }
): EvaluationReport {
  const ev = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const rawMacro = (ev.macroAvg && typeof ev.macroAvg === 'object'
    ? ev.macroAvg
    : {}) as Record<string, unknown>;
  const rawWeighted = (ev.weightedAvg && typeof ev.weightedAvg === 'object'
    ? ev.weightedAvg
    : {}) as Record<string, unknown>;
  const rawPerClass = Array.isArray(ev.perClass)
    ? ev.perClass
    : Array.isArray(fallback?.perClass)
      ? fallback.perClass
      : [];
  const rawAspects = Array.isArray(ev.aspectEvaluations)
    ? ev.aspectEvaluations
    : Array.isArray(fallback?.aspectEvaluations)
      ? fallback.aspectEvaluations
      : [];
  const rawCm = Array.isArray(ev.confusionMatrix)
    ? ev.confusionMatrix
    : Array.isArray(fallback?.confusionMatrix)
      ? fallback.confusionMatrix
      : [];
  const totalSamples = toFiniteNumber(ev.totalSamples ?? fallback?.totalSamples, 0);

  return {
    accuracy: toFiniteNumber(ev.accuracy ?? fallback?.accuracy, 0),
    macroAvg: {
      precision: toFiniteNumber(rawMacro.precision ?? fallback?.macroPrecision, 0),
      recall: toFiniteNumber(rawMacro.recall ?? fallback?.macroRecall, 0),
      f1Score: toFiniteNumber(rawMacro.f1Score ?? fallback?.macroF1, 0),
      support: toFiniteNumber(rawMacro.support ?? totalSamples, 0),
    },
    weightedAvg: {
      precision: toFiniteNumber(rawWeighted.precision ?? fallback?.weightedPrecision, 0),
      recall: toFiniteNumber(rawWeighted.recall ?? fallback?.weightedRecall, 0),
      f1Score: toFiniteNumber(rawWeighted.f1Score ?? fallback?.weightedF1, 0),
      support: toFiniteNumber(rawWeighted.support ?? totalSamples, 0),
    },
    perClass: rawPerClass.map((row) => {
      const r = (row && typeof row === 'object' ? row : {}) as Record<string, unknown>;
      return {
        label: String(r.label ?? ''),
        precision: toFiniteNumber(r.precision, 0),
        recall: toFiniteNumber(r.recall, 0),
        f1Score: toFiniteNumber(r.f1Score, 0),
        support: toFiniteNumber(r.support, 0),
      };
    }),
    labels: Array.isArray(ev.labels)
      ? ev.labels.map((l) => String(l))
      : Array.isArray(fallback?.labels)
        ? fallback.labels.map((l) => String(l))
        : [],
    confusionMatrix: rawCm.map((row) =>
      Array.isArray(row) ? row.map((v) => toFiniteNumber(v, 0)) : []
    ),
    totalSamples,
    correctCount: toFiniteNumber(ev.correctCount ?? fallback?.correctCount, 0),
    incorrectCount: toFiniteNumber(ev.incorrectCount ?? fallback?.incorrectCount, 0),
    actualTestCounts:
      ev.actualTestCounts && typeof ev.actualTestCounts === 'object'
        ? (ev.actualTestCounts as Record<string, number>)
        : {},
    predictedTestCounts:
      ev.predictedTestCounts && typeof ev.predictedTestCounts === 'object'
        ? (ev.predictedTestCounts as Record<string, number>)
        : {},
    aspectEvaluations: rawAspects.map((a) => {
      const item = (a && typeof a === 'object' ? a : {}) as Record<string, unknown>;
      return {
        aspect: String(item.aspect ?? ''),
        totalDatasetCount: toFiniteNumber(item.totalDatasetCount, 0),
        totalTestCount: toFiniteNumber(item.totalTestCount, 0),
        correctCount: toFiniteNumber(item.correctCount, 0),
        incorrectCount: toFiniteNumber(item.incorrectCount, 0),
        accuracy: toFiniteNumber(item.accuracy, 0),
        precision: toFiniteNumber(item.precision, 0),
        recall: toFiniteNumber(item.recall, 0),
        f1Score: toFiniteNumber(item.f1Score, 0),
        actualCounts:
          item.actualCounts && typeof item.actualCounts === 'object'
            ? (item.actualCounts as Record<string, number>)
            : {},
        predictedCounts:
          item.predictedCounts && typeof item.predictedCounts === 'object'
            ? (item.predictedCounts as Record<string, number>)
            : {},
        datasetSentimentCounts:
          item.datasetSentimentCounts && typeof item.datasetSentimentCounts === 'object'
            ? (item.datasetSentimentCounts as Record<string, number>)
            : {},
      };
    }),
    previewPredictions: normalizePredictionsList(ev.previewPredictions),
  };
}

function normalizeName(fileName: string): string {
  return fileName.trim().toLowerCase();
}

function sanitizeStorageKey(fileName: string): string {
  return fileName.replace(/[^a-zA-Z0-9._-]/g, '_');
}

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = '';
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

function base64ToArrayBuffer(base64: string): ArrayBuffer {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes.buffer;
}

export async function fetchAllSupabaseDatasets(): Promise<SupabaseDatasetItem[]> {
  if (!isSupabaseConfigured || !supabase) return [];
  const client = supabase;

  const [newRes, filesRes, legacyRes] = await Promise.all([
    client
      .from('datasets')
      .select(
        'id, file_name, file_size_bytes, detected_delimiter, encoding, checksum_sha256, upload_status, total_rows, valid_rows, duplicate_row_count, missing_row_count, columns, column_mapping, preview_rows, rows_synced, current_version, legacy_absa_dataset_id, created_at, updated_at'
      )
      .order('updated_at', { ascending: false })
      .limit(200),
    client
      .from('dataset_files')
      .select('dataset_id, version_number, storage_bucket, storage_path, upload_status')
      .order('version_number', { ascending: false })
      .limit(400),
    client
      .from('absa_datasets')
      .select(
        'id, file_name, file_size_bytes, detected_delimiter, total_rows, valid_rows, duplicate_row_count, missing_row_count, columns, preview_rows, rows_synced, created_at'
      )
      .order('created_at', { ascending: false })
      .limit(200),
  ]);

  let datasetsData = newRes.data as Array<Record<string, unknown>> | null;
  if (newRes.error && /encoding|checksum_sha256|upload_status/i.test(newRes.error.message)) {
    const fb = await client
      .from('datasets')
      .select(
        'id, file_name, file_size_bytes, detected_delimiter, total_rows, valid_rows, duplicate_row_count, missing_row_count, columns, column_mapping, preview_rows, rows_synced, current_version, legacy_absa_dataset_id, created_at, updated_at'
      )
      .order('updated_at', { ascending: false })
      .limit(200);
    datasetsData = fb.data as Array<Record<string, unknown>> | null;
  }

  let filesData = filesRes.data as Array<Record<string, unknown>> | null;
  if (filesRes.error && /upload_status/i.test(filesRes.error.message)) {
    const fbFiles = await client
      .from('dataset_files')
      .select('dataset_id, version_number, storage_bucket, storage_path')
      .order('version_number', { ascending: false })
      .limit(400);
    filesData = fbFiles.data as Array<Record<string, unknown>> | null;
  }

  const fileMap = new Map<string, { bucket: string; path: string }>();
  if (Array.isArray(filesData)) {
    for (const f of filesData) {
      const dsId = String(f.dataset_id || '');
      const fPath = String(f.storage_path || '');
      if (dsId && fPath && !fileMap.has(dsId)) {
        fileMap.set(dsId, {
          bucket: String(f.storage_bucket || 'absa-datasets'),
          path: fPath,
        });
      }
    }
  }

  const byNormalizedName = new Map<string, SupabaseDatasetItem>();
  const seenIds = new Set<string>();

  if (Array.isArray(datasetsData)) {
    for (const row of datasetsData) {
      const fileName = String(row.file_name || '');
      const key = normalizeName(fileName);
      const id = String(row.id || '');
      if (!key || !id || byNormalizedName.has(key) || seenIds.has(id)) continue;
      const fileRef = fileMap.get(id);
      const status = String(row.upload_status || 'completed');
      if (status === 'failed' && !fileRef?.path) continue;
      seenIds.add(id);
      byNormalizedName.set(key, {
        id,
        legacyId: (row.legacy_absa_dataset_id as string | null) || id,
        fileName,
        fileSizeBytes: Number(row.file_size_bytes ?? 0),
        detectedDelimiter: String(row.detected_delimiter || ','),
        encoding: String(row.encoding || 'UTF-8'),
        checksumSha256: (row.checksum_sha256 as string | null) ?? null,
        uploadStatus: status,
        totalRows: Number(row.total_rows ?? 0),
        validRows: Number(row.valid_rows ?? 0),
        duplicateRowCount: Number(row.duplicate_row_count ?? 0),
        missingRowCount: Number(row.missing_row_count ?? 0),
        columns: Array.isArray(row.columns) ? (row.columns as string[]) : [],
        columnMapping:
          row.column_mapping && typeof row.column_mapping === 'object'
            ? (row.column_mapping as Partial<ColumnMapping>)
            : undefined,
        currentVersion: Number(row.current_version ?? 1),
        rowsSynced: Number(row.rows_synced ?? 0),
        storageBucket: fileRef?.bucket ?? null,
        storagePath: fileRef?.path ?? null,
        previewRows: Array.isArray(row.preview_rows)
          ? (row.preview_rows as ReviewRecord[])
          : [],
        createdAt: String(row.created_at || ''),
        updatedAt: String(row.updated_at || row.created_at || ''),
        sourceTable: 'datasets',
      });
    }
  }

  if (!legacyRes.error && Array.isArray(legacyRes.data)) {
    for (const row of legacyRes.data) {
      const key = normalizeName(row.file_name || '');
      if (!key) continue;
      const existing = byNormalizedName.get(key);
      if (existing) {
        if (!existing.legacyId) {
          existing.legacyId = row.id;
        }
        continue;
      }
      if (!row.id || seenIds.has(row.id)) continue;
      seenIds.add(row.id);
      byNormalizedName.set(key, {
        id: row.id,
        legacyId: row.id,
        fileName: row.file_name,
        fileSizeBytes: Number(row.file_size_bytes ?? 0),
        detectedDelimiter: row.detected_delimiter || ',',
        encoding: 'UTF-8',
        uploadStatus: 'completed',
        totalRows: Number(row.total_rows ?? 0),
        validRows: Number(row.valid_rows ?? 0),
        duplicateRowCount: Number(row.duplicate_row_count ?? 0),
        missingRowCount: Number(row.missing_row_count ?? 0),
        columns: Array.isArray(row.columns) ? row.columns : [],
        currentVersion: 1,
        rowsSynced: Number(row.rows_synced ?? 0),
        storageBucket: null,
        storagePath: null,
        previewRows: Array.isArray(row.preview_rows)
          ? (row.preview_rows as ReviewRecord[])
          : [],
        createdAt: row.created_at,
        updatedAt: row.created_at,
        sourceTable: 'absa_datasets',
      });
    }
  }

  return Array.from(byNormalizedName.values()).sort(
    (a, b) => new Date(b.updatedAt).getTime() - new Date(a.updatedAt).getTime()
  );
}

export async function checkDatasetDuplicateByName(
  fileName: string,
  checksumSha256?: string | null
): Promise<SupabaseDatasetItem | null> {
  if (!isSupabaseConfigured || !supabase) return null;
  const target = normalizeName(fileName);
  if (!target && !checksumSha256) return null;

  const all = await fetchAllSupabaseDatasets();
  return (
    all.find(
      (d) =>
        (target && normalizeName(d.fileName) === target) ||
        (checksumSha256 && d.checksumSha256 && d.checksumSha256 === checksumSha256)
    ) ?? null
  );
}

export async function fetchAbsaDatasetRowsStats(
  datasetId: string,
  datasetVersion?: number
): Promise<AbsaDatasetRowsStats | null> {
  if (!isSupabaseConfigured || !supabase || !datasetId) return null;
  const client = supabase;

  const { data: rpcData, error: rpcErr } = await client.rpc('get_absa_dataset_rows_stats', {
    p_dataset_id: datasetId,
    p_dataset_version: datasetVersion ?? null,
  });

  if (!rpcErr && rpcData && typeof rpcData === 'object') {
    const r = rpcData as Record<string, unknown>;
    return {
      datasetId: String(r.dataset_id || datasetId),
      datasetVersion: Number(r.dataset_version ?? datasetVersion ?? 1),
      expectedTotalRows: Number(r.expected_total_rows ?? 0),
      actualRowCount: Number(r.actual_row_count ?? 0),
      distinctRowCount: Number(r.distinct_row_count ?? 0),
      minId: Number(r.min_id ?? 0),
      maxId: Number(r.max_id ?? 0),
      minRowNumber: Number(r.min_row_number ?? 0),
      maxRowNumber: Number(r.max_row_number ?? 0),
      hasDuplicates: Boolean(r.has_duplicates),
      hasGaps: Boolean(r.has_gaps),
      isComplete: Boolean(r.is_complete),
    };
  }

  // Fallback REST stats query (works before RPC migration is executed)
  const targetVer = datasetVersion ?? 1;
  let countQuery = await client
    .from('absa_dataset_rows')
    .select('id', { count: 'exact', head: true })
    .eq('dataset_id', datasetId)
    .eq('dataset_version', targetVer);

  let supportsVersion = true;
  if (countQuery.error && /dataset_version/i.test(countQuery.error.message)) {
    supportsVersion = false;
    countQuery = await client
      .from('absa_dataset_rows')
      .select('id', { count: 'exact', head: true })
      .eq('dataset_id', datasetId);
  }
  if (countQuery.error) return null;

  const actualRowCount = Number(countQuery.count ?? 0);
  if (actualRowCount === 0) {
    return {
      datasetId,
      datasetVersion: targetVer,
      expectedTotalRows: 0,
      actualRowCount: 0,
      distinctRowCount: 0,
      minId: 0,
      maxId: 0,
      minRowNumber: 0,
      maxRowNumber: 0,
      hasDuplicates: false,
      hasGaps: false,
      isComplete: false,
    };
  }

  const rowCol = supportsVersion ? 'row_number' : 'row_index';
  const buildBoundQuery = (asc: boolean) => {
    let q = client
      .from('absa_dataset_rows')
      .select(`id, ${rowCol}`)
      .eq('dataset_id', datasetId);
    if (supportsVersion) q = q.eq('dataset_version', targetVer);
    return q.order('id', { ascending: asc }).limit(1).maybeSingle();
  };

  const [firstRes, lastRes] = await Promise.all([buildBoundQuery(true), buildBoundQuery(false)]);
  let useLegacyRowIndex = false;
  if (firstRes.error && /row_number/i.test(firstRes.error.message)) {
    useLegacyRowIndex = true;
  }

  const minRowObj = (useLegacyRowIndex
    ? (
        await client
          .from('absa_dataset_rows')
          .select('id, row_index')
          .eq('dataset_id', datasetId)
          .order('id', { ascending: true })
          .limit(1)
          .maybeSingle()
      ).data
    : firstRes.data) as Record<string, unknown> | null;

  const maxRowObj = (useLegacyRowIndex
    ? (
        await client
          .from('absa_dataset_rows')
          .select('id, row_index')
          .eq('dataset_id', datasetId)
          .order('id', { ascending: false })
          .limit(1)
          .maybeSingle()
      ).data
    : lastRes.data) as Record<string, unknown> | null;

  const minId = Number(minRowObj?.id ?? 0);
  const maxId = Number(maxRowObj?.id ?? 0);
  const minRowNumber = Number(minRowObj?.row_number ?? minRowObj?.row_index ?? 0);
  const maxRowNumber = Number(maxRowObj?.row_number ?? maxRowObj?.row_index ?? 0);

  return {
    datasetId,
    datasetVersion: targetVer,
    expectedTotalRows: 0,
    actualRowCount,
    distinctRowCount: actualRowCount,
    minId,
    maxId,
    minRowNumber,
    maxRowNumber,
    hasDuplicates: false,
    hasGaps: minRowNumber !== 1 || maxRowNumber !== actualRowCount,
    isComplete: minRowNumber === 1 && maxRowNumber === actualRowCount,
  };
}

interface RawDbDatasetRow {
  id: number;
  row_number: number;
  comment: string;
  preprocess: string;
  sentiment: string;
  aspect: string;
}

async function fetchKeysetPageWithRetry(params: {
  client: NonNullable<typeof supabase>;
  datasetId: string;
  datasetVersion: number;
  lastId: number;
  maxId: number | null;
  limit: number;
  preferRpc: boolean;
  supportsVersion: boolean;
  rowColName: 'row_number' | 'row_index';
}): Promise<{
  rows: RawDbDatasetRow[];
  lastId: number;
  hasMore: boolean;
  usedRpc: boolean;
}> {
  const {
    client,
    datasetId,
    datasetVersion,
    lastId,
    maxId,
    limit,
    preferRpc,
    supportsVersion,
    rowColName,
  } = params;

  let lastErr: Error | null = null;

  for (let attempt = 0; attempt < 3; attempt++) {
    if (attempt > 0) {
      await new Promise((r) => setTimeout(r, 400 * Math.pow(2, attempt - 1)));
    }

    if (preferRpc) {
      const { data: rpcData, error: rpcErr } = await client.rpc(
        'fetch_absa_dataset_rows_json_page',
        {
          p_dataset_id: datasetId,
          p_dataset_version: datasetVersion,
          p_last_id: lastId,
          p_max_id: maxId,
          p_limit: limit,
        }
      );

      if (!rpcErr && rpcData && typeof rpcData === 'object') {
        const payload = rpcData as {
          rows?: Array<Record<string, unknown>>;
          last_id?: number;
          has_more?: boolean;
        };
        const rawRows = Array.isArray(payload.rows) ? payload.rows : [];
        const normalized: RawDbDatasetRow[] = rawRows.map((r) => ({
          id: Number(r.id ?? 0),
          row_number: Number(r.row_number ?? 0),
          comment: String(r.comment ?? ''),
          preprocess: String(r.preprocess ?? ''),
          sentiment: String(r.sentiment ?? ''),
          aspect: String(r.aspect ?? ''),
        }));
        const nextLastId =
          normalized.length > 0
            ? Number(payload.last_id ?? normalized[normalized.length - 1].id)
            : lastId;
        return {
          rows: normalized,
          lastId: nextLastId,
          hasMore: Boolean(payload.has_more) && normalized.length > 0,
          usedRpc: true,
        };
      }

      // If RPC isn't installed yet, fall straight through to REST keyset query
      if (rpcErr && rpcErr.code !== 'PGRST202' && !/Could not find the function/i.test(rpcErr.message)) {
        lastErr = new Error(rpcErr.message);
        continue;
      }
    }

    // Direct PostgREST ID keyset pagination (strictly <= 1000 rows per page, ZERO OFFSET)
    const restLimit = Math.min(1000, limit);
    let q = client
      .from('absa_dataset_rows')
      .select(`id, ${rowColName}, comment, preprocess, sentiment, aspect`)
      .eq('dataset_id', datasetId)
      .gt('id', lastId)
      .order('id', { ascending: true })
      .limit(restLimit);

    if (supportsVersion) q = q.eq('dataset_version', datasetVersion);
    if (maxId !== null) q = q.lte('id', maxId);

    const { data, error } = await q;
    if (!error && Array.isArray(data)) {
      const normalized: RawDbDatasetRow[] = (data as unknown as Array<Record<string, unknown>>).map(
        (r) => ({
          id: Number(r.id ?? 0),
          row_number: Number(r.row_number ?? r.row_index ?? 0),
          comment: String(r.comment ?? ''),
          preprocess: String(r.preprocess ?? ''),
          sentiment: String(r.sentiment ?? ''),
          aspect: String(r.aspect ?? ''),
        })
      );
      const nextLastId =
        normalized.length > 0 ? normalized[normalized.length - 1].id : lastId;
      return {
        rows: normalized,
        lastId: nextLastId,
        hasMore: normalized.length === restLimit,
        usedRpc: false,
      };
    }

    if (error) {
      lastErr = new Error(error.message);
    }
  }

  throw new Error(
    `Gagal membaca halaman keyset absa_dataset_rows: ${lastErr?.message ?? 'Kesalahan tidak diketahui'}`
  );
}

export async function loadRowsFromAbsaDatasetRowsKeyset(params: {
  dataset: SupabaseDatasetItem;
  targetVersion: number;
  stats: AbsaDatasetRowsStats;
  onProgress?: (phase: string, progress: number) => void;
}) {
  if (!isSupabaseConfigured || !supabase) {
    throw new Error('Konfigurasi Supabase belum tersedia.');
  }
  const client = supabase;
  const { dataset, targetVersion, stats, onProgress } = params;
  const rowDatasetId = stats.datasetId || dataset.id;
  const totalCount = stats.actualRowCount;

  const normalizedHeaders =
    dataset.columns.length >= 4
      ? dataset.columns
      : ['comment', 'preprocess', 'sentiment', 'aspect'];

  await dataWorkerClient.beginSupabaseStream({
    fileName: dataset.fileName,
    fileSizeBytes: dataset.fileSizeBytes,
    detectedDelimiter: dataset.detectedDelimiter || ',',
    headers: normalizedHeaders,
    expectedRows: Math.max(totalCount, stats.maxRowNumber),
    columnMapping: dataset.columnMapping,
  });

  // Probe once whether RPC / dataset_version / row_number are available
  let useRpc = true;
  let supportsVersion = true;
  let rowColName: 'row_number' | 'row_index' = 'row_number';

  const probeRpc = await client.rpc('fetch_absa_dataset_rows_json_page', {
    p_dataset_id: rowDatasetId,
    p_dataset_version: targetVersion,
    p_last_id: Math.max(0, stats.minId - 1),
    p_max_id: stats.maxId || null,
    p_limit: 1,
  });
  if (probeRpc.error) {
    useRpc = false;
    const probeVer = await client
      .from('absa_dataset_rows')
      .select('id, row_number')
      .eq('dataset_id', rowDatasetId)
      .eq('dataset_version', targetVersion)
      .limit(1);
    if (probeVer.error) {
      if (/dataset_version/i.test(probeVer.error.message)) supportsVersion = false;
      if (/row_number/i.test(probeVer.error.message)) rowColName = 'row_index';
    }
  }

  const pageLimit = useRpc ? 2500 : 1000;
  const minId = stats.minId;
  const maxId = stats.maxId;
  const idSpan = maxId >= minId ? maxId - minId + 1 : 0;

  // Split [minId..maxId] into up to 3 non-overlapping keyset partitions for high throughput on 197k+ rows
  const partitionCount =
    totalCount > 5000 && idSpan >= 3000 ? 3 : totalCount > 2000 && idSpan >= 2000 ? 2 : 1;

  const partitions: Array<{ startAfterId: number; maxId: number | null }> = [];
  if (partitionCount === 1 || minId <= 0 || maxId <= 0) {
    partitions.push({ startAfterId: Math.max(0, minId - 1), maxId: maxId > 0 ? maxId : null });
  } else {
    const step = Math.ceil(idSpan / partitionCount);
    for (let p = 0; p < partitionCount; p++) {
      const startAfterId = minId - 1 + p * step;
      const partMaxId = p === partitionCount - 1 ? maxId : Math.min(maxId, minId - 1 + (p + 1) * step);
      if (startAfterId < partMaxId) {
        partitions.push({ startAfterId, maxId: partMaxId });
      }
    }
  }

  const seenSize = Math.max(totalCount, stats.maxRowNumber) + 16;
  const seenFlags = seenSize <= 2_500_000 ? new Uint8Array(seenSize) : null;
  const seenFallback = seenFlags ? null : new Set<number>();
  let streamedCount = 0;
  let lastReportTs = performance.now();

  const runPartition = async (part: { startAfterId: number; maxId: number | null }) => {
    let cursor = part.startAfterId;
    while (part.maxId === null || cursor < part.maxId) {
      const res = await fetchKeysetPageWithRetry({
        client,
        datasetId: rowDatasetId,
        datasetVersion: targetVersion,
        lastId: cursor,
        maxId: part.maxId,
        limit: pageLimit,
        preferRpc: useRpc,
        supportsVersion,
        rowColName,
      });

      if (res.rows.length === 0) break;

      const uniqueChunk: RawDbDatasetRow[] = [];
      for (let i = 0; i < res.rows.length; i++) {
        const r = res.rows[i];
        const rn = r.row_number;
        if (rn > 0) {
          if (seenFlags) {
            if (rn < seenFlags.length) {
              if (seenFlags[rn] === 1) continue;
              seenFlags[rn] = 1;
            }
          } else if (seenFallback) {
            if (seenFallback.has(rn)) continue;
            seenFallback.add(rn);
          }
        }
        uniqueChunk.push(r);
      }

      if (uniqueChunk.length > 0) {
        await dataWorkerClient.pushSupabaseRowChunk(uniqueChunk);
        streamedCount += uniqueChunk.length;
      }

      const now = performance.now();
      if (now - lastReportTs >= 120 || !res.hasMore) {
        lastReportTs = now;
        const pct = Math.min(82, 12 + Math.round((streamedCount / Math.max(1, totalCount)) * 68));
        onProgress?.(
          `Membaca absa_dataset_rows v${targetVersion} (${Math.min(streamedCount, totalCount).toLocaleString('id-ID')} / ${totalCount.toLocaleString('id-ID')} baris)...`,
          pct
        );
      }

      if (res.lastId <= cursor || !res.hasMore) break;
      cursor = res.lastId;
    }
  };

  await Promise.all(partitions.map((part) => runPartition(part)));

  if (streamedCount < totalCount) {
    throw new Error(
      `Pembacaan absa_dataset_rows tidak lengkap (${streamedCount.toLocaleString('id-ID')} dari ${totalCount.toLocaleString('id-ID')} baris).`
    );
  }

  onProgress?.('Mengindeks & memvalidasi seluruh baris dataset di Web Worker...', 86);
  return dataWorkerClient.finalizeSupabaseStream(onProgress);
}

export async function loadDatasetFromSupabase(
  dataset: SupabaseDatasetItem,
  onProgress?: (phase: string, progress: number) => void,
  targetVersion?: number
) {
  if (!isSupabaseConfigured || !supabase) {
    throw new Error('Konfigurasi Supabase belum tersedia.');
  }
  const client = supabase;
  const effectiveVersion =
    typeof targetVersion === 'number' && targetVersion > 0
      ? targetVersion
      : dataset.currentVersion || 1;

  onProgress?.(
    `Memeriksa integritas baris "${dataset.fileName}" (v${effectiveVersion}) di absa_dataset_rows...`,
    5
  );

  // Priority 1: Check absa_dataset_rows for exact version completeness & read via ID keyset pagination
  const rowIdsToCheck = Array.from(new Set([dataset.id, dataset.legacyId].filter(Boolean) as string[]));
  let completeStats: AbsaDatasetRowsStats | null = null;
  let partialStats: AbsaDatasetRowsStats | null = null;

  for (const candidateId of rowIdsToCheck) {
    const st = await fetchAbsaDatasetRowsStats(candidateId, effectiveVersion).catch(() => null);
    if (!st || st.actualRowCount === 0) continue;
    const expected = st.expectedTotalRows || dataset.totalRows;
    if (expected === 0 || (st.actualRowCount >= expected && !st.hasGaps && !st.hasDuplicates)) {
      completeStats = st;
      break;
    }
    if (!partialStats || st.actualRowCount > partialStats.actualRowCount) {
      partialStats = st;
    }
  }

  if (completeStats) {
    return loadRowsFromAbsaDatasetRowsKeyset({
      dataset,
      targetVersion: effectiveVersion,
      stats: completeStats,
      onProgress,
    });
  }

  // Priority 2: Load original UTF-8 CSV directly from Supabase Storage for that exact version
  let targetBucket = dataset.storageBucket;
  let targetPath = dataset.storagePath;
  if (effectiveVersion !== dataset.currentVersion || !targetPath) {
    const { data: verFile } = await client
      .from('dataset_files')
      .select('storage_bucket, storage_path')
      .eq('dataset_id', dataset.id)
      .eq('version_number', effectiveVersion)
      .maybeSingle();

    if (verFile?.storage_path) {
      targetBucket = verFile.storage_bucket || 'absa-datasets';
      targetPath = verFile.storage_path;
    }
  }

  if (targetBucket && targetPath) {
    onProgress?.(
      `Mengunduh file CSV "${dataset.fileName}" (v${effectiveVersion}) dari Supabase Storage...`,
      8
    );

    let downloadedBlob: Blob | null = null;
    try {
      const { data: pubUrlData } = client.storage.from(targetBucket).getPublicUrl(targetPath);
      const downloadUrl = pubUrlData?.publicUrl;
      if (downloadUrl) {
        const res = await fetch(downloadUrl, {
          headers: supabaseAnonKey ? { apikey: supabaseAnonKey } : undefined,
        });
        if (res.ok && res.body) {
          const totalBytes =
            Number(res.headers.get('content-length') ?? '0') || dataset.fileSizeBytes || 0;
          const reader = res.body.getReader();
          const chunks: Uint8Array[] = [];
          let receivedBytes = 0;
          let lastTs = performance.now();

          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            if (value) {
              chunks.push(value);
              receivedBytes += value.byteLength;
              const now = performance.now();
              if (now - lastTs >= 120 && totalBytes > 0) {
                lastTs = now;
                const mbDone = (receivedBytes / (1024 * 1024)).toFixed(1);
                const mbTotal = (totalBytes / (1024 * 1024)).toFixed(1);
                const pct = Math.min(24, Math.max(8, Math.round((receivedBytes / totalBytes) * 16) + 8));
                onProgress?.(
                  `Mengunduh CSV "${dataset.fileName}" (${mbDone} / ${mbTotal} MB)...`,
                  pct
                );
              }
            }
          }
          downloadedBlob = new Blob(chunks as BlobPart[], { type: 'text/csv;charset=utf-8' });
        }
      }
    } catch {
      downloadedBlob = null;
    }

    if (!downloadedBlob || downloadedBlob.size === 0) {
      const { data: blob, error: dlErr } = await client.storage
        .from(targetBucket)
        .download(targetPath);
      if (!dlErr && blob && blob.size > 0) {
        downloadedBlob = blob;
      }
    }

    if (downloadedBlob && downloadedBlob.size > 0) {
      const file = new File([downloadedBlob], dataset.fileName, {
        type: 'text/csv;charset=utf-8',
      });
      return dataWorkerClient.parseCsv(file, 'auto', onProgress);
    }
  }

  // Priority 3: Partial absa_dataset_rows fallback if Storage file unavailable
  if (partialStats && partialStats.actualRowCount > 0) {
    return loadRowsFromAbsaDatasetRowsKeyset({
      dataset,
      targetVersion: effectiveVersion,
      stats: partialStats,
      onProgress,
    });
  }

  // Fallback to preview_rows if both absa_dataset_rows and Storage are empty
  const allRows: Array<{
    comment: string;
    preprocess: string;
    sentiment: string;
    aspect: string;
  }> = [];
  if (dataset.previewRows.length > 0) {
    for (const r of dataset.previewRows) {
      allRows.push({
        comment: r.comment,
        preprocess: r.preprocess,
        sentiment: r.sentiment,
        aspect: r.aspect,
      });
    }
  }

  if (allRows.length === 0) {
    throw new Error(
      `Dataset "${dataset.fileName}" tersimpan di katalog tetapi belum memiliki isi baris data di absa_dataset_rows maupun Storage.`
    );
  }

  onProgress?.('Mengindeks dataset di Web Worker...', 90);
  const normalizedHeaders =
    dataset.columns.length >= 4
      ? dataset.columns
      : ['comment', 'preprocess', 'sentiment', 'aspect'];

  return dataWorkerClient.loadSupabaseRows({
    fileName: dataset.fileName,
    fileSizeBytes: dataset.fileSizeBytes,
    detectedDelimiter: dataset.detectedDelimiter || ',',
    headers: normalizedHeaders,
    rows: allRows,
    columnMapping: dataset.columnMapping,
  });
}

function compactPreviewRows(rows?: ReviewRecord[]): ReviewRecord[] {
  if (!Array.isArray(rows) || rows.length === 0) return [];
  return rows.slice(0, 10).map((r) => ({
    ...r,
    comment: r.comment.length > 350 ? `${r.comment.slice(0, 350)}...` : r.comment,
    preprocess: r.preprocess.length > 350 ? `${r.preprocess.slice(0, 350)}...` : r.preprocess,
  }));
}

async function uploadCsvBlobToStorage(params: {
  client: NonNullable<typeof supabase>;
  bucket: string;
  targetPath: string;
  csvBlob: Blob;
  checksumSha256: string;
  upsert: boolean;
  signal?: AbortSignal;
  onUploadProgress?: (info: {
    uploadedBytes: number;
    totalBytes: number;
    percent: number;
    phase: string;
  }) => void;
}): Promise<void> {
  const {
    client,
    bucket,
    targetPath,
    csvBlob,
    checksumSha256,
    upsert,
    signal,
    onUploadProgress,
  } = params;

  const totalMb = (csvBlob.size / (1024 * 1024)).toFixed(2);

  // Use TUS Resumable Upload for large files (> 6 MB, e.g., 113.66 MB CSV)
  if (csvBlob.size > TUS_CHUNK_SIZE_BYTES && supabaseUrl && supabaseAnonKey) {
    onUploadProgress?.({
      uploadedBytes: 0,
      totalBytes: csvBlob.size,
      percent: 0,
      phase: `Memulai TUS Resumable Upload (${totalMb} MB)...`,
    });

    await uploadBlobViaTusResumable({
      supabaseUrl,
      supabaseAnonKey,
      bucket,
      objectPath: targetPath,
      blob: csvBlob,
      contentType: 'text/csv;charset=utf-8',
      checksumSha256,
      upsert,
      signal,
      onProgress: (p) => {
        const doneMb = (p.uploadedBytes / (1024 * 1024)).toFixed(2);
        onUploadProgress?.({
          uploadedBytes: p.uploadedBytes,
          totalBytes: p.totalBytes,
          percent: p.percent,
          phase:
            p.resumedFromBytes > 0 && p.uploadedBytes === p.resumedFromBytes
              ? `Melanjutkan upload TUS dari ${doneMb} / ${totalMb} MB (${p.percent}%)...`
              : `Mengunggah CSV ke Supabase Storage: ${doneMb} / ${totalMb} MB (${p.percent}% · Chunk ${p.chunkIndex}/${p.totalChunks})...`,
        });
      },
    });
    return;
  }

  // Standard upload with retry for smaller CSVs (<= 6 MB)
  let lastErr: Error | null = null;
  for (let attempt = 0; attempt < 3; attempt++) {
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
    if (attempt > 0) {
      await new Promise((resolve) => setTimeout(resolve, 600 * Math.pow(2, attempt - 1)));
    }
    const { error } = await client.storage.from(bucket).upload(targetPath, csvBlob, {
      contentType: 'text/csv;charset=utf-8',
      upsert,
    });
    if (!error) {
      onUploadProgress?.({
        uploadedBytes: csvBlob.size,
        totalBytes: csvBlob.size,
        percent: 100,
        phase: `File CSV (${totalMb} MB) berhasil diunggah ke Supabase Storage.`,
      });
      return;
    }
    lastErr = new Error(error.message);
  }
  throw new Error(
    `Gagal mengunggah file CSV ke Supabase Storage: ${lastErr?.message ?? 'Kesalahan tidak diketahui'}`
  );
}


export async function syncDatasetRowsToAbsaTable(params: {
  datasetId: string;
  datasetVersion: number;
  totalRows: number;
  signal?: AbortSignal;
  onProgress?: (syncedRows: number, totalRows: number) => void;
}): Promise<{ syncedRows: number; isValid: boolean }> {
  if (!isSupabaseConfigured || !supabase) {
    throw new Error('Konfigurasi Supabase belum tersedia.');
  }
  const client = supabase;
  const { datasetId, datasetVersion, totalRows, signal, onProgress } = params;

  if (totalRows <= 0) {
    return { syncedRows: 0, isValid: true };
  }

  // Check existing progress so interrupted uploads can resume without re-inserting committed rows
  let offset = 0;
  const existingStats = await fetchAbsaDatasetRowsStats(datasetId, datasetVersion).catch(() => null);
  if (existingStats) {
    if (
      existingStats.isComplete &&
      existingStats.actualRowCount === totalRows &&
      !existingStats.hasDuplicates &&
      !existingStats.hasGaps
    ) {
      onProgress?.(totalRows, totalRows);
      return { syncedRows: totalRows, isValid: true };
    }
    if (
      existingStats.actualRowCount > 0 &&
      !existingStats.hasGaps &&
      !existingStats.hasDuplicates &&
      existingStats.maxRowNumber > 0 &&
      existingStats.maxRowNumber < totalRows
    ) {
      offset = existingStats.maxRowNumber;
      onProgress?.(offset, totalRows);
    }
  }

  let batchSize = 500;
  let useRpc = true;
  let supportsVersion = true;
  let rowColName: 'row_number' | 'row_index' = 'row_number';

  while (offset < totalRows) {
    if (signal?.aborted) {
      throw new DOMException('Sinkronisasi dibatalkan.', 'AbortError');
    }

    const { rows } = await dataWorkerClient.getSyncBatch({
      offset,
      limit: batchSize,
    });
    if (rows.length === 0) break;

    let committed = false;
    let lastError: Error | null = null;

    for (let attempt = 0; attempt < 4; attempt++) {
      if (signal?.aborted) {
        throw new DOMException('Sinkronisasi dibatalkan.', 'AbortError');
      }
      if (attempt > 0) {
        await new Promise((resolve) => setTimeout(resolve, 600 * Math.pow(2, attempt - 1)));
      }

      if (useRpc) {
        const { error: rpcErr } = await client.rpc('upsert_absa_dataset_rows_batch', {
          p_dataset_id: datasetId,
          p_dataset_version: datasetVersion,
          p_rows: rows,
        });

        if (!rpcErr) {
          committed = true;
          break;
        }

        if (
          rpcErr.code === 'PGRST202' ||
          /Could not find the function/i.test(rpcErr.message)
        ) {
          useRpc = false;
        } else if (/statement timeout|canceling statement|57014|payload/i.test(rpcErr.message)) {
          lastError = new Error(rpcErr.message);
          batchSize = Math.max(100, Math.floor(batchSize / 2));
          break; // Re-slice smaller batch from current offset
        } else {
          lastError = new Error(rpcErr.message);
          continue;
        }
      }

      // Direct PostgREST upsert/insert fallback
      const mapped = rows.map((r) => {
        const base: Record<string, unknown> = {
          dataset_id: datasetId,
          comment: r.comment,
          preprocess: r.preprocess,
          sentiment: r.sentiment,
          aspect: r.aspect,
          is_duplicate: r.is_duplicate,
        };
        if (supportsVersion) base.dataset_version = datasetVersion;
        base[rowColName] = r.row_number;
        return base;
      });

      const conflictTarget = supportsVersion
        ? `dataset_id,dataset_version,${rowColName}`
        : `dataset_id,${rowColName}`;

      const upsertRes = await client
        .from('absa_dataset_rows')
        .upsert(mapped, { onConflict: conflictTarget, ignoreDuplicates: false });

      if (!upsertRes.error) {
        committed = true;
        break;
      }

      if (/dataset_version/i.test(upsertRes.error.message)) {
        supportsVersion = false;
        continue;
      }
      if (/row_number/i.test(upsertRes.error.message)) {
        rowColName = 'row_index';
        continue;
      }
      if (/no unique or exclusion constraint matching the ON CONFLICT/i.test(upsertRes.error.message)) {
        // Legacy table without unique constraint yet -> plain insert only if offset wasn't previously committed
        const insRes = await client.from('absa_dataset_rows').insert(mapped);
        if (!insRes.error) {
          committed = true;
          break;
        }
        lastError = new Error(insRes.error.message);
        continue;
      }
      if (/statement timeout|canceling statement|57014/i.test(upsertRes.error.message)) {
        lastError = new Error(upsertRes.error.message);
        batchSize = Math.max(100, Math.floor(batchSize / 2));
        break;
      }
      lastError = new Error(upsertRes.error.message);
    }

    if (!committed) {
      if (batchSize <= 100 || !lastError) {
        throw new Error(
          `Gagal menyinkronkan batch baris (${offset + 1}..${offset + rows.length}) ke absa_dataset_rows: ${
            lastError?.message ?? 'Kesalahan tidak diketahui'
          }. Jalankan ulang Save/Sinkron untuk melanjutkan dari baris ke-${offset + 1}.`
        );
      }
      // Retry loop from same offset with shrunk batchSize
      continue;
    }

    offset += rows.length;
    onProgress?.(Math.min(offset, totalRows), totalRows);
  }

  // Final strict row count validation before declaring complete
  const { data: valData, error: valErr } = await client.rpc(
    'validate_absa_dataset_rows_integrity',
    {
      p_dataset_id: datasetId,
      p_dataset_version: datasetVersion,
      p_expected_rows: totalRows,
    }
  );

  if (!valErr && valData && typeof valData === 'object') {
    const v = valData as Record<string, unknown>;
    const actualCount = Number(v.actual_row_count ?? 0);
    const isValid = Boolean(v.is_valid);
    if (!isValid) {
      throw new Error(
        `Validasi integritas absa_dataset_rows gagal: tersimpan ${actualCount.toLocaleString('id-ID')} dari ${totalRows.toLocaleString('id-ID')} baris (duplikat=${Boolean(v.has_duplicates)}, celah=${Boolean(v.has_gaps)}).`
      );
    }
    return { syncedRows: actualCount, isValid: true };
  }

  const finalStats = await fetchAbsaDatasetRowsStats(datasetId, datasetVersion);
  const actual = finalStats?.actualRowCount ?? offset;
  if (actual !== totalRows) {
    throw new Error(
      `Jumlah baris absa_dataset_rows (${actual.toLocaleString('id-ID')}) belum sesuai total CSV (${totalRows.toLocaleString('id-ID')}).`
    );
  }
  return { syncedRows: actual, isValid: true };
}

export async function syncActiveDatasetRowsToSupabase(params: {
  dataset: SupabaseDatasetItem;
  totalRows: number;
  signal?: AbortSignal;
  onProgress?: (syncedRows: number, totalRows: number) => void;
}): Promise<{ syncedRows: number; stats: AbsaDatasetRowsStats | null }> {
  if (!isSupabaseConfigured || !supabase) {
    throw new Error('Konfigurasi Supabase belum tersedia.');
  }
  const client = supabase;
  const { dataset, totalRows, signal, onProgress } = params;
  const targetVersion = dataset.currentVersion || 1;

  const { syncedRows } = await syncDatasetRowsToAbsaTable({
    datasetId: dataset.id,
    datasetVersion: targetVersion,
    totalRows,
    signal,
    onProgress,
  });

  await client
    .from('datasets')
    .update({
      rows_synced: syncedRows,
      upload_status: 'completed',
      updated_at: new Date().toISOString(),
    })
    .eq('id', dataset.id);

  if (dataset.legacyId) {
    await client
      .from('absa_datasets')
      .update({ rows_synced: syncedRows })
      .eq('id', dataset.legacyId);
  }

  const stats = await fetchAbsaDatasetRowsStats(dataset.id, targetVersion).catch(() => null);
  return { syncedRows, stats };
}

export async function saveDatasetToSupabase(params: {
  mode: 'create' | 'update';
  existingDataset?: SupabaseDatasetItem | null;
  report: DatasetValidationReport;
  overview: OverviewSummary;
  preprocessingSummary: PreprocessingSummary;
  columnMapping: ColumnMapping;
  previewRows?: ReviewRecord[];
  rawFile?: File | null;
  changeNote?: string;
  signal?: AbortSignal;
  onProgress?: (syncedRows: number, totalRows: number) => void;
  onUploadProgress?: (info: {
    uploadedBytes: number;
    totalBytes: number;
    percent: number;
    phase: string;
  }) => void;
}): Promise<{ dataset: SupabaseDatasetItem; syncedRows: number }> {
  if (!isSupabaseConfigured || !supabase) {
    throw new Error('Konfigurasi Supabase belum tersedia.');
  }
  const client = supabase;
  const {
    mode,
    existingDataset,
    report,
    overview,
    preprocessingSummary,
    columnMapping,
    previewRows,
    rawFile,
    changeNote,
    signal,
    onProgress,
    onUploadProgress,
  } = params;

  const missingRowCount =
    report.emptyRowCount +
    report.missingCommentCount +
    report.missingSentimentCount +
    report.missingAspectCount;

  // Obtain exact UTF-8 CSV Blob (original File if untouched, otherwise exact active worker CSV)
  let csvBlob: Blob;
  const isModifiedFromOriginal =
    report.originalTotalRows > 0 && report.totalRows !== report.originalTotalRows;

  if (rawFile && !isModifiedFromOriginal) {
    csvBlob = rawFile;
  } else {
    const exported = await dataWorkerClient.exportDatasetCsv();
    csvBlob = new Blob([exported.csvText], { type: 'text/csv;charset=utf-8' });
  }

  const fileSizeBytes = csvBlob.size || report.fileSizeBytes;
  onUploadProgress?.({
    uploadedBytes: 0,
    totalBytes: fileSizeBytes,
    percent: 2,
    phase: 'Menghitung checksum SHA-256 & memvalidasi duplikasi dataset...',
  });

  const checksumSha256 = await computeBlobSha256(csvBlob);

  // Enforce backend duplicate check (by normalized name OR SHA-256 checksum) before creating
  if (mode === 'create') {
    const duplicate = await checkDatasetDuplicateByName(report.fileName, checksumSha256);
    if (duplicate) {
      throw new DuplicateDatasetError(duplicate, DUPLICATE_DATASET_MESSAGE);
    }
  }

  const safePreview = compactPreviewRows(previewRows);
  const compactOverviewSummary = {
    totalReviews: overview.totalReviews,
    positiveCount: overview.positiveCount,
    negativeCount: overview.negativeCount,
    aspectSentimentCounts: overview.aspectSentimentCounts.slice(0, 25),
  };
  const nowIso = new Date().toISOString();

  if (mode === 'update' && existingDataset) {
    const nextVersion = (existingDataset.currentVersion || 1) + 1;
    const datasetId = existingDataset.id;
    const targetPath = `${datasetId}/v${nextVersion}_${sanitizeStorageKey(report.fileName)}`;

    // 1. Upload updated CSV file version cleanly via TUS Resumable Upload (keeps previous version intact!)
    await uploadCsvBlobToStorage({
      client,
      bucket: 'absa-datasets',
      targetPath,
      csvBlob,
      checksumSha256,
      upsert: true,
      signal,
      onUploadProgress,
    });

    // 2. Sync ALL structured rows under nextVersion into absa_dataset_rows BEFORE switching current_version
    const { syncedRows } = await syncDatasetRowsToAbsaTable({
      datasetId,
      datasetVersion: nextVersion,
      totalRows: report.totalRows,
      signal,
      onProgress,
    });

    const storageBucket = 'absa-datasets';
    const storagePath = targetPath;

    // 3. Record file & version metadata separately in PostgreSQL ONLY AFTER rows are validated
    const { error: fileErr } = await client.from('dataset_files').insert({
      dataset_id: datasetId,
      version_number: nextVersion,
      storage_bucket: storageBucket,
      storage_path: storagePath,
      file_name: report.fileName,
      file_size_bytes: fileSizeBytes,
      mime_type: 'text/csv',
      encoding: 'UTF-8',
      checksum_sha256: checksumSha256,
      upload_status: 'completed',
      upload_offset: fileSizeBytes,
      chunk_size_bytes: TUS_CHUNK_SIZE_BYTES,
    });
    if (fileErr && /upload_status|upload_offset|chunk_size_bytes/i.test(fileErr.message)) {
      await client.from('dataset_files').insert({
        dataset_id: datasetId,
        version_number: nextVersion,
        storage_bucket: storageBucket,
        storage_path: storagePath,
        file_name: report.fileName,
        file_size_bytes: fileSizeBytes,
        mime_type: 'text/csv',
        encoding: 'UTF-8',
        checksum_sha256: checksumSha256,
      });
    }

    const baseUpdatePayload = {
      file_size_bytes: fileSizeBytes,
      detected_delimiter: report.detectedDelimiter,
      total_rows: report.totalRows,
      valid_rows: report.validRows,
      duplicate_row_count: report.duplicateRowCount,
      missing_row_count: missingRowCount,
      columns: report.columns,
      column_mapping: columnMapping,
      unique_sentiments: report.uniqueSentiments.slice(0, 50),
      unique_aspects: report.uniqueAspects.slice(0, 100),
      sentiment_distribution: report.sentimentDistribution,
      aspect_distribution: report.aspectDistribution,
      overview_summary: compactOverviewSummary,
      preprocessing_summary: preprocessingSummary,
      preview_rows: safePreview,
      rows_synced: syncedRows,
      current_version: nextVersion,
      updated_at: nowIso,
    };

    let updRes = await client
      .from('datasets')
      .update({
        ...baseUpdatePayload,
        encoding: 'UTF-8',
        checksum_sha256: checksumSha256,
        upload_status: 'completed',
      })
      .eq('id', datasetId);

    if (updRes.error && /encoding|checksum_sha256|upload_status/i.test(updRes.error.message)) {
      updRes = await client.from('datasets').update(baseUpdatePayload).eq('id', datasetId);
    }

    if (updRes.error) {
      const { error: legUpdErr } = await client
        .from('absa_datasets')
        .update({
          file_size_bytes: fileSizeBytes,
          total_rows: report.totalRows,
          valid_rows: report.validRows,
          duplicate_row_count: report.duplicateRowCount,
          missing_row_count: missingRowCount,
          columns: report.columns,
          unique_sentiments: report.uniqueSentiments.slice(0, 50),
          unique_aspects: report.uniqueAspects.slice(0, 100),
          sentiment_distribution: report.sentimentDistribution,
          aspect_distribution: report.aspectDistribution,
          overview_summary: compactOverviewSummary,
          preprocessing_summary: preprocessingSummary,
          preview_rows: safePreview,
          rows_synced: syncedRows,
        })
        .eq('id', existingDataset.legacyId || datasetId);

      if (legUpdErr) {
        throw new Error(`Gagal memperbarui metadata dataset di Supabase: ${legUpdErr.message}`);
      }
    } else {
      await client.from('dataset_versions').insert({
        dataset_id: datasetId,
        version_number: nextVersion,
        file_name: report.fileName,
        file_size_bytes: fileSizeBytes,
        total_rows: report.totalRows,
        valid_rows: report.validRows,
        change_note: changeNote || `Pembaruan dataset versi ${nextVersion}`,
        columns: report.columns,
        column_mapping: columnMapping,
      });
    }

    onProgress?.(syncedRows, report.totalRows);
    return {
      dataset: {
        ...existingDataset,
        fileSizeBytes,
        encoding: 'UTF-8',
        checksumSha256,
        uploadStatus: 'completed',
        totalRows: report.totalRows,
        validRows: report.validRows,
        duplicateRowCount: report.duplicateRowCount,
        missingRowCount,
        columns: report.columns,
        columnMapping,
        currentVersion: nextVersion,
        rowsSynced: syncedRows,
        storageBucket,
        storagePath,
        previewRows: safePreview.length > 0 ? safePreview : existingDataset.previewRows,
        updatedAt: nowIso,
      },
      syncedRows,
    };
  }

  // CREATE MODE: Step 1 -> Create parent metadata with upload_status='uploading'
  const sharedId = crypto.randomUUID();
  const targetPath = `${sharedId}/v1_${sanitizeStorageKey(report.fileName)}`;

  const { error: legacyErr } = await client.from('absa_datasets').insert({
    id: sharedId,
    file_name: report.fileName,
    file_size_bytes: fileSizeBytes,
    detected_delimiter: report.detectedDelimiter,
    total_rows: report.totalRows,
    valid_rows: report.validRows,
    duplicate_row_count: report.duplicateRowCount,
    missing_row_count: missingRowCount,
    columns: report.columns,
    unique_sentiments: report.uniqueSentiments.slice(0, 50),
    unique_aspects: report.uniqueAspects.slice(0, 100),
    sentiment_distribution: report.sentimentDistribution,
    aspect_distribution: report.aspectDistribution,
    overview_summary: compactOverviewSummary,
    preprocessing_summary: preprocessingSummary,
    preview_rows: safePreview,
    rows_synced: 0,
  });

  if (legacyErr) {
    if (legacyErr.code === 'PGRST205') {
      throw new Error(
        'Tabel database belum tersedia di Supabase. Jalankan isi file supabase/schema.sql di Supabase SQL Editor terlebih dahulu.'
      );
    }
    throw new Error(legacyErr.message || 'Gagal menyimpan metadata dataset ke Supabase.');
  }

  let hasNormalizedDatasets = true;
  const baseDatasetInsert = {
    id: sharedId,
    file_name: report.fileName,
    file_size_bytes: fileSizeBytes,
    detected_delimiter: report.detectedDelimiter,
    total_rows: report.totalRows,
    valid_rows: report.validRows,
    duplicate_row_count: report.duplicateRowCount,
    missing_row_count: missingRowCount,
    columns: report.columns,
    column_mapping: columnMapping,
    unique_sentiments: report.uniqueSentiments.slice(0, 50),
    unique_aspects: report.uniqueAspects.slice(0, 100),
    sentiment_distribution: report.sentimentDistribution,
    aspect_distribution: report.aspectDistribution,
    overview_summary: compactOverviewSummary,
    preprocessing_summary: preprocessingSummary,
    preview_rows: safePreview,
    rows_synced: 0,
    current_version: 1,
    legacy_absa_dataset_id: sharedId,
    created_at: nowIso,
    updated_at: nowIso,
  };

  let newInsertRes = await client.from('datasets').insert({
    ...baseDatasetInsert,
    encoding: 'UTF-8',
    checksum_sha256: checksumSha256,
    upload_status: 'uploading',
  });

  if (
    newInsertRes.error &&
    /encoding|checksum_sha256|upload_status/i.test(newInsertRes.error.message)
  ) {
    newInsertRes = await client.from('datasets').insert(baseDatasetInsert);
  }

  if (newInsertRes.error) {
    if (newInsertRes.error.code === '23505') {
      await client.from('absa_datasets').delete().eq('id', sharedId);
      const existing = await checkDatasetDuplicateByName(report.fileName, checksumSha256);
      if (existing) {
        throw new DuplicateDatasetError(existing, DUPLICATE_DATASET_MESSAGE);
      }
      throw new Error(DUPLICATE_DATASET_MESSAGE);
    }
    hasNormalizedDatasets = false;
  }

  // Step 2: Upload raw CSV file directly to Supabase Storage via TUS Resumable Upload (> 6 MB)
  try {
    await uploadCsvBlobToStorage({
      client,
      bucket: 'absa-datasets',
      targetPath,
      csvBlob,
      checksumSha256,
      upsert: true,
      signal,
      onUploadProgress,
    });
  } catch (uploadErr) {
    if (hasNormalizedDatasets) {
      await client.from('datasets').delete().eq('id', sharedId);
    }
    await client.from('absa_datasets').delete().eq('id', sharedId);
    throw uploadErr;
  }

  const storageBucket = 'absa-datasets';
  const storagePath = targetPath;

  // Record dataset_files immediately so Storage artifact stays linked even if row sync needs resume
  if (hasNormalizedDatasets) {
    const fileInsertRes = await client.from('dataset_files').insert({
      dataset_id: sharedId,
      version_number: 1,
      storage_bucket: storageBucket,
      storage_path: storagePath,
      file_name: report.fileName,
      file_size_bytes: fileSizeBytes,
      mime_type: 'text/csv',
      encoding: 'UTF-8',
      checksum_sha256: checksumSha256,
      upload_status: 'completed',
      upload_offset: fileSizeBytes,
      chunk_size_bytes: TUS_CHUNK_SIZE_BYTES,
    });

    if (
      fileInsertRes.error &&
      /upload_status|upload_offset|chunk_size_bytes/i.test(fileInsertRes.error.message)
    ) {
      await client.from('dataset_files').insert({
        dataset_id: sharedId,
        version_number: 1,
        storage_bucket: storageBucket,
        storage_path: storagePath,
        file_name: report.fileName,
        file_size_bytes: fileSizeBytes,
        mime_type: 'text/csv',
        encoding: 'UTF-8',
        checksum_sha256: checksumSha256,
      });
    }

    await client.from('dataset_versions').insert({
      dataset_id: sharedId,
      version_number: 1,
      file_name: report.fileName,
      file_size_bytes: fileSizeBytes,
      total_rows: report.totalRows,
      valid_rows: report.validRows,
      change_note: changeNote || 'Unggahan awal dataset CSV',
      columns: report.columns,
      column_mapping: columnMapping,
    });
  }

  // Step 3: Batch upsert ALL rows into absa_dataset_rows & validate row count (resumable if interrupted)
  let syncedRows = 0;
  try {
    const syncRes = await syncDatasetRowsToAbsaTable({
      datasetId: sharedId,
      datasetVersion: 1,
      totalRows: report.totalRows,
      signal,
      onProgress,
    });
    syncedRows = syncRes.syncedRows;
  } catch (rowErr) {
    const partialStats = await fetchAbsaDatasetRowsStats(sharedId, 1).catch(() => null);
    const partialCount = partialStats?.actualRowCount ?? 0;
    if (hasNormalizedDatasets) {
      await client
        .from('datasets')
        .update({
          rows_synced: partialCount,
          upload_status: partialCount > 0 ? 'partial_rows' : 'storage_only',
        })
        .eq('id', sharedId);
    }
    await client
      .from('absa_datasets')
      .update({ rows_synced: partialCount })
      .eq('id', sharedId);
    throw rowErr;
  }

  if (hasNormalizedDatasets) {
    await client
      .from('datasets')
      .update({
        rows_synced: syncedRows,
        upload_status: 'completed',
      })
      .eq('id', sharedId);
  }

  await client
    .from('absa_datasets')
    .update({ rows_synced: syncedRows })
    .eq('id', sharedId);

  onProgress?.(syncedRows, report.totalRows);

  const savedItem: SupabaseDatasetItem = {
    id: sharedId,
    legacyId: sharedId,
    fileName: report.fileName,
    fileSizeBytes,
    detectedDelimiter: report.detectedDelimiter,
    encoding: 'UTF-8',
    checksumSha256,
    uploadStatus: 'completed',
    totalRows: report.totalRows,
    validRows: report.validRows,
    duplicateRowCount: report.duplicateRowCount,
    missingRowCount,
    columns: report.columns,
    columnMapping,
    currentVersion: 1,
    rowsSynced: syncedRows,
    storageBucket,
    storagePath,
    previewRows: safePreview,
    createdAt: nowIso,
    updatedAt: nowIso,
    sourceTable: hasNormalizedDatasets ? 'datasets' : 'absa_datasets',
  };

  return { dataset: savedItem, syncedRows };
}

export async function downloadActiveDatasetCsv(params: {
  activeDataset: SupabaseDatasetItem | null;
  report: DatasetValidationReport;
}): Promise<void> {
  const { activeDataset, report } = params;
  const isUnmodified =
    report.originalTotalRows > 0 && report.totalRows === report.originalTotalRows;

  let blob: Blob | null = null;

  if (
    isSupabaseConfigured &&
    supabase &&
    isUnmodified &&
    activeDataset?.storageBucket &&
    activeDataset?.storagePath
  ) {
    const { data, error } = await supabase.storage
      .from(activeDataset.storageBucket)
      .download(activeDataset.storagePath);
    if (!error && data && data.size > 0) {
      blob = data;
    }
  }

  if (!blob) {
    const { csvText } = await dataWorkerClient.exportDatasetCsv();
    blob = new Blob([csvText], { type: 'text/csv;charset=utf-8' });
  }

  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', report.fileName || 'dataset_absa.csv');
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

export async function fetchSavedModelsFromSupabase(): Promise<SavedModelSummary[]> {
  if (!isSupabaseConfigured || !supabase) return [];
  const client = supabase;

  const [modelsRes, metricsRes, legacyRunsRes] = await Promise.all([
    client
      .from('trained_models')
      .select(
        'id, session_id, dataset_id, dataset_version, dataset_name, dataset_deleted_at, model_name, aspect_conditioning, speed_preset, stop_reason, stop_reason_message, best_epoch, early_stopped_epoch, train_size, val_size, test_size, vocab_size, training_duration_ms, history, model_weights_storage_path, weights_base64, predictions_count, predictions_storage_path, created_at'
      )
      .order('created_at', { ascending: false })
      .limit(50),
    client
      .from('model_metrics')
      .select('model_id, accuracy, macro_f1, weighted_f1')
      .limit(100),
    client
      .from('absa_training_runs')
      .select(
        'id, dataset_id, dataset_name, dataset_deleted_at, model_name, aspect_conditioning, best_epoch, early_stopped_epoch, train_size, val_size, test_size, vocab_size, accuracy, macro_f1, weighted_f1, training_duration_ms, history, trained_at'
      )
      .order('trained_at', { ascending: false })
      .limit(50),
  ]);

  let modelsData = modelsRes.data as Array<Record<string, unknown>> | null;
  if (
    modelsRes.error &&
    /dataset_deleted_at|speed_preset|stop_reason|stop_reason_message|predictions_count|predictions_storage_path/i.test(
      modelsRes.error.message
    )
  ) {
    const fallback = await client
      .from('trained_models')
      .select(
        'id, session_id, dataset_id, dataset_version, dataset_name, model_name, aspect_conditioning, best_epoch, early_stopped_epoch, train_size, val_size, test_size, vocab_size, training_duration_ms, history, model_weights_storage_path, weights_base64, created_at'
      )
      .order('created_at', { ascending: false })
      .limit(50);
    modelsData = fallback.data as Array<Record<string, unknown>> | null;
  }

  let legacyData = legacyRunsRes.data as Array<Record<string, unknown>> | null;
  if (legacyRunsRes.error && /dataset_deleted_at/i.test(legacyRunsRes.error.message)) {
    const fallback = await client
      .from('absa_training_runs')
      .select(
        'id, dataset_id, dataset_name, model_name, aspect_conditioning, best_epoch, early_stopped_epoch, train_size, val_size, test_size, vocab_size, accuracy, macro_f1, weighted_f1, training_duration_ms, history, trained_at'
      )
      .order('trained_at', { ascending: false })
      .limit(50);
    legacyData = fallback.data as Array<Record<string, unknown>> | null;
  }

  const metricsMap = new Map<
    string,
    { accuracy: number; macro_f1: number; weighted_f1: number }
  >();
  if (!metricsRes.error && Array.isArray(metricsRes.data)) {
    for (const m of metricsRes.data) {
      metricsMap.set(m.model_id, {
        accuracy: Number(m.accuracy ?? 0),
        macro_f1: Number(m.macro_f1 ?? 0),
        weighted_f1: Number(m.weighted_f1 ?? 0),
      });
    }
  }

  const byId = new Map<string, SavedModelSummary>();

  if (Array.isArray(modelsData)) {
    for (const row of modelsData) {
      const id = String(row.id || '');
      const m = metricsMap.get(id);
      byId.set(id, {
        id,
        sessionId: (row.session_id as string | null) ?? null,
        datasetId: (row.dataset_id as string | null) ?? null,
        datasetVersion: Number(row.dataset_version ?? 1),
        datasetName: String(row.dataset_name || 'DF_PeduliLindungi_ABSA.csv'),
        datasetDeletedAt: (row.dataset_deleted_at as string | null) ?? null,
        modelName: String(row.model_name || 'ABSA-LSTM'),
        aspectConditioning: String(row.aspect_conditioning || 'dual_embedding'),
        speedPreset: (row.speed_preset as TrainingSpeedPreset | undefined) ?? 'faster',
        stopReason: (row.stop_reason as TrainingStopReason | undefined) ?? 'completed',
        stopReasonMessage: (row.stop_reason_message as string | undefined) ?? '',
        bestEpoch: row.best_epoch != null ? Number(row.best_epoch) : undefined,
        earlyStoppedEpoch:
          row.early_stopped_epoch != null ? Number(row.early_stopped_epoch) : undefined,
        trainSize: Number(row.train_size ?? 0),
        valSize: Number(row.val_size ?? 0),
        testSize: Number(row.test_size ?? 0),
        vocabSize: Number(row.vocab_size ?? 0),
        accuracy: m?.accuracy ?? 0,
        macroF1: m?.macro_f1 ?? 0,
        weightedF1: m?.weighted_f1 ?? 0,
        trainingDurationMs: Number(row.training_duration_ms ?? 0),
        epochsCompleted: Array.isArray(row.history) ? row.history.length : 0,
        hasWeights: Boolean(row.model_weights_storage_path || row.weights_base64),
        predictionsCount: row.predictions_count != null ? Number(row.predictions_count) : undefined,
        predictionsStoragePath: (row.predictions_storage_path as string | null) ?? null,
        createdAt: String(row.created_at || ''),
        sourceTable: 'trained_models',
      });
    }
  }

  if (Array.isArray(legacyData)) {
    for (const row of legacyData) {
      const id = String(row.id || '');
      if (byId.has(id)) continue;
      byId.set(id, {
        id,
        sessionId: id,
        datasetId: (row.dataset_id as string | null) ?? null,
        datasetVersion: 1,
        datasetName: String(row.dataset_name || 'DF_PeduliLindungi_ABSA.csv'),
        datasetDeletedAt: (row.dataset_deleted_at as string | null) ?? null,
        modelName: String(row.model_name || 'ABSA-LSTM'),
        aspectConditioning: String(row.aspect_conditioning || 'dual_embedding'),
        bestEpoch: row.best_epoch != null ? Number(row.best_epoch) : undefined,
        earlyStoppedEpoch:
          row.early_stopped_epoch != null ? Number(row.early_stopped_epoch) : undefined,
        trainSize: Number(row.train_size ?? 0),
        valSize: Number(row.val_size ?? 0),
        testSize: Number(row.test_size ?? 0),
        vocabSize: Number(row.vocab_size ?? 0),
        accuracy: Number(row.accuracy ?? 0),
        macroF1: Number(row.macro_f1 ?? 0),
        weightedF1: Number(row.weighted_f1 ?? 0),
        trainingDurationMs: Number(row.training_duration_ms ?? 0),
        epochsCompleted: Array.isArray(row.history) ? row.history.length : 0,
        hasWeights: false,
        createdAt: String(row.trained_at || ''),
        sourceTable: 'absa_training_runs',
      });
    }
  }

  return Array.from(byId.values()).sort(
    (a, b) => new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime()
  );
}

export async function checkModelNameExistsInSupabase(
  modelName: string
): Promise<SavedModelSummary | null> {
  const target = modelName.trim().toLowerCase();
  if (!target) return null;
  const list = await fetchSavedModelsFromSupabase();
  return list.find((m) => m.modelName.trim().toLowerCase() === target) ?? null;
}

export async function saveTrainedModelToSupabase(params: {
  artifact: TrainedModelArtifact;
  serializedModel?: SerializedTfModel | null;
  fullPredictions?: ClassificationPrediction[];
  datasetId: string | null;
  datasetVersion?: number;
  datasetName: string;
  modelName: string;
  overwriteExistingId?: string | null;
}): Promise<{ modelId: string; summary: SavedModelSummary }> {
  if (!isSupabaseConfigured || !supabase) {
    throw new Error('Konfigurasi Supabase belum tersedia.');
  }
  const client = supabase;
  const {
    artifact,
    serializedModel,
    fullPredictions,
    datasetId,
    datasetVersion = 1,
    datasetName,
    modelName,
    overwriteExistingId,
  } = params;

  const modelId = overwriteExistingId || crypto.randomUUID();
  const sessionId = crypto.randomUUID();
  const configId = crypto.randomUUID();
  const nowIso = artifact.trainedAt || new Date().toISOString();

  const normalizedFullPreds = normalizePredictionsList(
    fullPredictions && fullPredictions.length > 0
      ? fullPredictions
      : artifact.evaluation.previewPredictions
  );
  const enrichedEvaluation: EvaluationReport = {
    ...artifact.evaluation,
    previewPredictions:
      normalizedFullPreds.length > 0
        ? normalizedFullPreds.slice(0, 200)
        : normalizePredictionsList(artifact.evaluation.previewPredictions),
  };

  let weightsStoragePath: string | null = null;
  let weightsBase64: string | null = null;

  if (serializedModel && serializedModel.weightData.byteLength > 0) {
    const path = `${datasetId || 'local'}/${modelId}/weights.bin`;
    const weightBlob = new Blob([serializedModel.weightData], {
      type: 'application/octet-stream',
    });
    const { error: uploadErr } = await client.storage
      .from('absa-models')
      .upload(path, weightBlob, {
        contentType: 'application/octet-stream',
        upsert: true,
      });

    if (!uploadErr) {
      weightsStoragePath = path;
    } else if (serializedModel.weightData.byteLength <= 4 * 1024 * 1024) {
      weightsBase64 = arrayBufferToBase64(serializedModel.weightData);
    } else {
      throw new Error(
        `Gagal mengunggah bobot model (${(serializedModel.weightData.byteLength / (1024 * 1024)).toFixed(2)} MB) ke Supabase Storage: ${uploadErr.message}`
      );
    }
  }

  const speedPreset: TrainingSpeedPreset = artifact.config.speedPreset ?? 'faster';
  const stopReason: TrainingStopReason = artifact.stopReason ?? 'completed';
  const stopReasonMessage = artifact.stopReasonMessage ?? '';
  const earlyStoppingConfig = {
    enabled: artifact.config.earlyStopping,
    monitor: artifact.config.earlyStoppingMonitor,
    patience: artifact.config.earlyStoppingPatience,
    min_delta: artifact.config.earlyStoppingMinDelta,
    restore_best_weights: artifact.config.restoreBestWeights,
  };

  const legacyPayload = {
    id: modelId,
    dataset_id: datasetId,
    dataset_name: datasetName,
    model_name: modelName,
    aspect_conditioning: artifact.config.aspectConditioning,
    config: artifact.config,
    preprocessing_config: artifact.preprocessingConfig,
    labels: artifact.labels,
    aspects: artifact.aspects,
    train_size: artifact.trainSize,
    val_size: artifact.valSize,
    test_size: artifact.testSize,
    vocab_size: artifact.vocabSize,
    training_duration_ms: artifact.trainingDurationMs,
    accuracy: artifact.evaluation.accuracy,
    macro_f1: artifact.evaluation.macroAvg.f1Score,
    weighted_f1: artifact.evaluation.weightedAvg.f1Score,
    best_epoch: artifact.bestEpoch ?? null,
    early_stopped_epoch: artifact.earlyStoppedEpoch ?? null,
    history: artifact.history,
    evaluation: enrichedEvaluation,
    trained_at: nowIso,
  };

  if (overwriteExistingId) {
    const { error: legUpdErr } = await client
      .from('absa_training_runs')
      .update(legacyPayload)
      .eq('id', modelId);
    if (legUpdErr && legUpdErr.code !== 'PGRST205') {
      throw new Error(legUpdErr.message || 'Gagal memperbarui riwayat training di Supabase.');
    }
  } else {
    const { error: legErr } = await client.from('absa_training_runs').insert(legacyPayload);
    if (legErr) {
      if (legErr.code === 'PGRST205') {
        throw new Error(
          'Tabel model/training belum tersedia di Supabase. Jalankan isi file supabase/schema.sql di Supabase SQL Editor terlebih dahulu.'
        );
      }
      throw new Error(legErr.message || 'Gagal menyimpan riwayat training ke Supabase.');
    }
  }

  let cfgRes = await client.from('training_configurations').insert({
    id: configId,
    dataset_id: datasetId,
    dataset_version: datasetVersion,
    name: modelName,
    aspect_conditioning: artifact.config.aspectConditioning,
    speed_preset: speedPreset,
    early_stopping_config: earlyStoppingConfig,
    lstm_config: artifact.config,
    preprocessing_config: artifact.preprocessingConfig,
  });

  if (
    cfgRes.error &&
    /speed_preset|early_stopping_config/i.test(cfgRes.error.message)
  ) {
    cfgRes = await client.from('training_configurations').insert({
      id: configId,
      dataset_id: datasetId,
      dataset_version: datasetVersion,
      name: modelName,
      aspect_conditioning: artifact.config.aspectConditioning,
      lstm_config: artifact.config,
      preprocessing_config: artifact.preprocessingConfig,
    });
  }

  if (!cfgRes.error) {
    const baseSessionInsert = {
      id: sessionId,
      dataset_id: datasetId,
      dataset_version: datasetVersion,
      dataset_name: datasetName,
      configuration_id: configId,
      status: stopReason === 'manual_stopped' ? 'stopped' : 'completed',
      train_size: artifact.trainSize,
      val_size: artifact.valSize,
      test_size: artifact.testSize,
      vocab_size: artifact.vocabSize,
      epochs_planned: artifact.config.epochs,
      epochs_completed: artifact.history.length,
      best_epoch: artifact.bestEpoch ?? null,
      early_stopped_epoch: artifact.earlyStoppedEpoch ?? null,
      training_duration_ms: artifact.trainingDurationMs,
      history: artifact.history,
      started_at: nowIso,
      completed_at: nowIso,
    };

    const sessRes = await client.from('training_sessions').insert({
      ...baseSessionInsert,
      speed_preset: speedPreset,
      stop_reason: stopReason,
      stop_reason_message: stopReasonMessage,
      early_stopping_config: earlyStoppingConfig,
    });
    if (
      sessRes.error &&
      /speed_preset|stop_reason|early_stopping_config/i.test(sessRes.error.message)
    ) {
      await client.from('training_sessions').insert(baseSessionInsert);
    }

    const baseModelPayload = {
      id: modelId,
      session_id: sessionId,
      dataset_id: datasetId,
      dataset_version: datasetVersion,
      dataset_name: datasetName,
      model_name: modelName,
      aspect_conditioning: artifact.config.aspectConditioning,
      config: artifact.config,
      preprocessing_config: artifact.preprocessingConfig,
      vocabulary: artifact.vocabulary,
      aspect_vocab: artifact.aspectVocab,
      labels: artifact.labels,
      aspects: artifact.aspects,
      vocab_size: artifact.vocabSize,
      train_size: artifact.trainSize,
      val_size: artifact.valSize,
      test_size: artifact.testSize,
      training_duration_ms: artifact.trainingDurationMs,
      best_epoch: artifact.bestEpoch ?? null,
      early_stopped_epoch: artifact.earlyStoppedEpoch ?? null,
      history: artifact.history,
      model_topology: serializedModel?.modelTopology ?? null,
      weights_manifest: serializedModel?.weightSpecs ?? null,
      model_weights_storage_path: weightsStoragePath,
      weights_base64: weightsBase64,
      is_active: true,
    };

    const extendedModelPayload = {
      ...baseModelPayload,
      speed_preset: speedPreset,
      stop_reason: stopReason,
      stop_reason_message: stopReasonMessage,
      best_val_metric: artifact.bestValMetric ?? null,
    };

    if (overwriteExistingId) {
      let tmUpd = await client
        .from('trained_models')
        .update(extendedModelPayload)
        .eq('id', modelId);
      if (tmUpd.error && /speed_preset|stop_reason|best_val_metric/i.test(tmUpd.error.message)) {
        tmUpd = await client.from('trained_models').update(baseModelPayload).eq('id', modelId);
      }
      if (tmUpd.error && tmUpd.error.code !== 'PGRST205') {
        throw new Error(tmUpd.error.message || 'Gagal memperbarui metadata model di Supabase.');
      }
      const mmUpd = await client
        .from('model_metrics')
        .update({
          session_id: sessionId,
          dataset_id: datasetId,
          accuracy: artifact.evaluation.accuracy,
          macro_precision: artifact.evaluation.macroAvg.precision,
          macro_recall: artifact.evaluation.macroAvg.recall,
          macro_f1: artifact.evaluation.macroAvg.f1Score,
          weighted_precision: artifact.evaluation.weightedAvg.precision,
          weighted_recall: artifact.evaluation.weightedAvg.recall,
          weighted_f1: artifact.evaluation.weightedAvg.f1Score,
          total_samples: artifact.evaluation.totalSamples,
          correct_count: artifact.evaluation.correctCount,
          incorrect_count: artifact.evaluation.incorrectCount,
          per_class: artifact.evaluation.perClass,
          confusion_matrix: artifact.evaluation.confusionMatrix,
          aspect_evaluations: artifact.evaluation.aspectEvaluations,
          evaluation_payload: enrichedEvaluation,
        })
        .eq('model_id', modelId);
      if (mmUpd.error && mmUpd.error.code !== 'PGRST205') {
        throw new Error(mmUpd.error.message || 'Gagal memperbarui metrik model di Supabase.');
      }
    } else {
      let tmIns = await client.from('trained_models').insert(extendedModelPayload);
      if (tmIns.error && /speed_preset|stop_reason|best_val_metric/i.test(tmIns.error.message)) {
        tmIns = await client.from('trained_models').insert(baseModelPayload);
      }
      if (tmIns.error && tmIns.error.code !== 'PGRST205') {
        throw new Error(tmIns.error.message || 'Gagal menyimpan metadata model di Supabase.');
      }
      const mmIns = await client.from('model_metrics').insert({
        model_id: modelId,
        session_id: sessionId,
        dataset_id: datasetId,
        accuracy: artifact.evaluation.accuracy,
        macro_precision: artifact.evaluation.macroAvg.precision,
        macro_recall: artifact.evaluation.macroAvg.recall,
        macro_f1: artifact.evaluation.macroAvg.f1Score,
        weighted_precision: artifact.evaluation.weightedAvg.precision,
        weighted_recall: artifact.evaluation.weightedAvg.recall,
        weighted_f1: artifact.evaluation.weightedAvg.f1Score,
        total_samples: artifact.evaluation.totalSamples,
        correct_count: artifact.evaluation.correctCount,
        incorrect_count: artifact.evaluation.incorrectCount,
        per_class: artifact.evaluation.perClass,
        confusion_matrix: artifact.evaluation.confusionMatrix,
        aspect_evaluations: artifact.evaluation.aspectEvaluations,
        evaluation_payload: enrichedEvaluation,
      });
      if (mmIns.error && mmIns.error.code !== 'PGRST205') {
        throw new Error(mmIns.error.message || 'Gagal menyimpan metrik model di Supabase.');
      }
    }
  } else if (cfgRes.error && cfgRes.error.code !== 'PGRST205') {
    throw new Error(cfgRes.error.message || 'Gagal menyimpan konfigurasi training ke Supabase.');
  }

  const { predictionsStoragePath, savedDbCount } = await saveModelPredictionsToSupabase({
    client,
    modelId,
    datasetId,
    predictions: normalizedFullPreds,
    clearExisting: Boolean(overwriteExistingId),
    persistDbRows: !cfgRes.error,
  });

  return {
    modelId,
    summary: {
      id: modelId,
      sessionId,
      datasetId,
      datasetVersion,
      datasetName,
      modelName,
      aspectConditioning: artifact.config.aspectConditioning,
      speedPreset,
      stopReason,
      stopReasonMessage,
      bestEpoch: artifact.bestEpoch,
      earlyStoppedEpoch: artifact.earlyStoppedEpoch,
      trainSize: artifact.trainSize,
      valSize: artifact.valSize,
      testSize: artifact.testSize,
      vocabSize: artifact.vocabSize,
      accuracy: artifact.evaluation.accuracy,
      macroF1: artifact.evaluation.macroAvg.f1Score,
      weightedF1: artifact.evaluation.weightedAvg.f1Score,
      trainingDurationMs: artifact.trainingDurationMs,
      epochsCompleted: artifact.history.length,
      hasWeights: Boolean(weightsStoragePath || weightsBase64),
      predictionsCount: savedDbCount > 0 ? savedDbCount : normalizedFullPreds.length,
      predictionsStoragePath,
      createdAt: nowIso,
      datasetDeletedAt: null,
      sourceTable: cfgRes.error ? 'absa_training_runs' : 'trained_models',
    },
  };
}

export async function loadSavedModelFromSupabase(
  summary: SavedModelSummary
): Promise<LoadedModelBundle> {
  if (!isSupabaseConfigured || !supabase) {
    throw new Error('Konfigurasi Supabase belum tersedia.');
  }
  const client = supabase;

  if (summary.sourceTable === 'trained_models') {
    const [modelRes, metricRes] = await Promise.all([
      client.from('trained_models').select('*').eq('id', summary.id).single(),
      client
        .from('model_metrics')
        .select('*')
        .eq('model_id', summary.id)
        .order('created_at', { ascending: false })
        .limit(1)
        .maybeSingle(),
    ]);

    if (!modelRes.error && modelRes.data) {
      const m = modelRes.data;
      const metric = metricRes.data;

      let serializedModel: SerializedTfModel | null = null;
      if (m.model_topology && m.weights_manifest) {
        let weightBuffer: ArrayBuffer | null = null;
        if (m.model_weights_storage_path) {
          const { data: blob, error: dlErr } = await client.storage
            .from('absa-models')
            .download(m.model_weights_storage_path);
          if (!dlErr && blob) {
            weightBuffer = await blob.arrayBuffer();
          }
        } else if (m.weights_base64) {
          weightBuffer = base64ToArrayBuffer(m.weights_base64);
        }

        if (weightBuffer) {
          serializedModel = {
            modelTopology: m.model_topology,
            weightSpecs: m.weights_manifest,
            weightData: weightBuffer,
          };
        }
      }

      const evaluation: EvaluationReport = normalizeEvaluationReport(metric?.evaluation_payload, {
        accuracy: toFiniteNumber(metric?.accuracy ?? summary.accuracy, 0),
        macroPrecision: toFiniteNumber(metric?.macro_precision, 0),
        macroRecall: toFiniteNumber(metric?.macro_recall, 0),
        macroF1: toFiniteNumber(metric?.macro_f1 ?? summary.macroF1, 0),
        weightedPrecision: toFiniteNumber(metric?.weighted_precision, 0),
        weightedRecall: toFiniteNumber(metric?.weighted_recall, 0),
        weightedF1: toFiniteNumber(metric?.weighted_f1 ?? summary.weightedF1, 0),
        perClass: metric?.per_class,
        labels: m.labels,
        confusionMatrix: metric?.confusion_matrix,
        totalSamples: toFiniteNumber(metric?.total_samples ?? m.test_size, 0),
        correctCount: toFiniteNumber(metric?.correct_count, 0),
        incorrectCount: toFiniteNumber(metric?.incorrect_count, 0),
        aspectEvaluations: metric?.aspect_evaluations,
      });

      const history = normalizeHistoryList(m.history);

      // Priority 1: public.model_predictions (keyset pagination) -> Priority 2: Storage test_predictions.json -> Priority 3: evaluation.previewPredictions
      const predResult = await fetchAllModelPredictionsFromSupabase({
        client,
        modelId: summary.id,
        datasetId: (m.dataset_id as string | null) ?? null,
        weightsStoragePath:
          typeof m.model_weights_storage_path === 'string' ? m.model_weights_storage_path : null,
        predictionsStoragePath:
          typeof m.predictions_storage_path === 'string' ? m.predictions_storage_path : null,
      });
      const loadedPredictions =
        predResult.predictions.length > 0
          ? predResult.predictions
          : evaluation.previewPredictions;
      const predictionsSource: 'database' | 'storage' | 'preview' =
        predResult.predictions.length > 0 ? predResult.source : 'preview';

      const artifact: TrainedModelArtifact = {
        modelName: m.model_name,
        datasetId: m.dataset_id,
        datasetVersion: Number(m.dataset_version ?? 1),
        datasetName: m.dataset_name,
        datasetDeletedAt: m.dataset_deleted_at ?? null,
        config: m.config,
        preprocessingConfig: m.preprocessing_config,
        vocabulary: m.vocabulary && typeof m.vocabulary === 'object' ? m.vocabulary : {},
        vocabSize: Number(m.vocab_size ?? 0),
        aspectVocab: m.aspect_vocab && typeof m.aspect_vocab === 'object' ? m.aspect_vocab : {},
        labels: Array.isArray(m.labels) ? m.labels : [],
        aspects: Array.isArray(m.aspects) ? m.aspects : [],
        history,
        trainingDurationMs: Number(m.training_duration_ms ?? 0),
        trainSize: Number(m.train_size ?? 0),
        valSize: Number(m.val_size ?? 0),
        testSize: Number(m.test_size ?? 0),
        trainedAt: m.created_at,
        bestEpoch: m.best_epoch ?? undefined,
        earlyStoppedEpoch: m.early_stopped_epoch ?? undefined,
        lastEpoch: history.length,
        bestValMetric: m.best_val_metric != null ? Number(m.best_val_metric) : undefined,
        stopReason: (m.stop_reason as TrainingStopReason | undefined) ?? undefined,
        stopReasonMessage: (m.stop_reason_message as string | undefined) ?? undefined,
        evaluation,
      };

      return {
        summary,
        artifact,
        serializedModel,
        predictions: loadedPredictions,
        predictionsSource,
      };
    }
  }

  // Fallback to absa_training_runs
  const { data: leg, error: legErr } = await client
    .from('absa_training_runs')
    .select('*')
    .eq('id', summary.id)
    .single();

  if (legErr || !leg) {
    throw new Error(legErr?.message || 'Gagal memuat detail model dari Supabase.');
  }

  const legEvaluation = normalizeEvaluationReport(leg.evaluation, {
    accuracy: toFiniteNumber(leg.accuracy ?? summary.accuracy, 0),
    macroF1: toFiniteNumber(leg.macro_f1 ?? summary.macroF1, 0),
    weightedF1: toFiniteNumber(leg.weighted_f1 ?? summary.weightedF1, 0),
    labels: leg.labels,
    totalSamples: toFiniteNumber(leg.test_size, 0),
  });
  const legHistory = normalizeHistoryList(leg.history);

  const legPredResult = await fetchAllModelPredictionsFromSupabase({
    client,
    modelId: summary.id,
    datasetId: (leg.dataset_id as string | null) ?? null,
  });
  const legPredictions =
    legPredResult.predictions.length > 0
      ? legPredResult.predictions
      : legEvaluation.previewPredictions;
  const legPredictionsSource: 'database' | 'storage' | 'preview' =
    legPredResult.predictions.length > 0 ? legPredResult.source : 'preview';

  const artifact: TrainedModelArtifact = {
    modelName: leg.model_name,
    datasetId: leg.dataset_id,
    datasetVersion: 1,
    datasetName: leg.dataset_name,
    datasetDeletedAt: leg.dataset_deleted_at ?? null,
    config: leg.config,
    preprocessingConfig: leg.preprocessing_config,
    vocabulary: {},
    vocabSize: Number(leg.vocab_size ?? 0),
    aspectVocab: {},
    labels: Array.isArray(leg.labels) ? leg.labels : [],
    aspects: Array.isArray(leg.aspects) ? leg.aspects : [],
    history: legHistory,
    trainingDurationMs: Number(leg.training_duration_ms ?? 0),
    trainSize: Number(leg.train_size ?? 0),
    valSize: Number(leg.val_size ?? 0),
    testSize: Number(leg.test_size ?? 0),
    trainedAt: leg.trained_at,
    bestEpoch: leg.best_epoch ?? undefined,
    earlyStoppedEpoch: leg.early_stopped_epoch ?? undefined,
    lastEpoch: legHistory.length,
    evaluation: legEvaluation,
  };

  return {
    summary,
    artifact,
    serializedModel: null,
    predictions: legPredictions,
    predictionsSource: legPredictionsSource,
  };
}

async function listStoragePrefixRecursively(
  client: NonNullable<typeof supabase>,
  bucket: string,
  prefix: string,
  collected: Set<string>
): Promise<void> {
  if (!prefix) return;
  const { data: items, error } = await client.storage
    .from(bucket)
    .list(prefix, { limit: 1000 });
  if (error || !Array.isArray(items)) return;

  for (const item of items) {
    if (!item?.name) continue;
    const fullPath = `${prefix}/${item.name}`;
    if (item.id === null) {
      await listStoragePrefixRecursively(client, bucket, fullPath, collected);
    } else {
      collected.add(fullPath);
    }
  }
}

export async function inspectDatasetDependencies(
  dataset: SupabaseDatasetItem
): Promise<DatasetDependencyInfo> {
  if (!isSupabaseConfigured || !supabase) {
    return {
      datasetId: dataset.id,
      legacyId: dataset.legacyId,
      fileName: dataset.fileName,
      modelsCount: 0,
      sessionsCount: 0,
      configsCount: 0,
      rowsCount: 0,
      filesCount: 0,
      versionsCount: 0,
      metricsCount: 0,
      storageFiles:
        dataset.storageBucket && dataset.storagePath
          ? [{ bucket: dataset.storageBucket, path: dataset.storagePath }]
          : [],
      modelStorageFiles: [],
      affectedModels: [],
    };
  }

  const client = supabase;

  // Prefer upgraded server-side RPC when deployed (has rows_count & full FK chain)
  const { data: rpcData, error: rpcErr } = await client.rpc('inspect_dataset_dependencies', {
    p_dataset_id: dataset.id,
  });

  if (!rpcErr && rpcData && typeof rpcData === 'object' && 'rows_count' in rpcData) {
    const rawFiles = Array.isArray(rpcData.storage_files)
      ? (rpcData.storage_files as Array<{ bucket: string; path: string }>)
      : [];
    const rawModelFiles = Array.isArray(rpcData.model_storage_files)
      ? (rpcData.model_storage_files as Array<{ bucket: string; path: string }>)
      : [];
    const rawModels = Array.isArray(rpcData.affected_models)
      ? (rpcData.affected_models as Array<{
          id: string;
          model_name: string;
          dataset_version: number;
          created_at: string;
        }>)
      : [];

    return {
      datasetId: String(rpcData.dataset_id || dataset.id),
      legacyId: (rpcData.legacy_id as string | null) ?? dataset.legacyId,
      fileName: String(rpcData.file_name || dataset.fileName),
      modelsCount: Number(rpcData.models_count ?? 0),
      sessionsCount: Number(rpcData.sessions_count ?? 0),
      configsCount: Number(rpcData.configs_count ?? 0),
      rowsCount: Number(rpcData.rows_count ?? 0),
      filesCount: Number(rpcData.files_count ?? rawFiles.length),
      versionsCount: Number(rpcData.versions_count ?? 0),
      metricsCount: Number(rpcData.metrics_count ?? 0),
      storageFiles: rawFiles.map((f) => ({
        bucket: f.bucket || 'absa-datasets',
        path: f.path,
      })),
      modelStorageFiles: rawModelFiles.map((f) => ({
        bucket: f.bucket || 'absa-models',
        path: f.path,
      })),
      affectedModels: rawModels.map((m) => ({
        id: m.id,
        modelName: m.model_name || 'ABSA-LSTM',
        datasetVersion: Number(m.dataset_version ?? 1),
        createdAt: m.created_at,
      })),
    };
  }

  // Fallback direct REST inspection tracing FK chain strictly by ID
  const candidateIds = Array.from(
    new Set([dataset.id, dataset.legacyId].filter(Boolean) as string[])
  );
  const [filesRes, versionsRes, rowsRes, configsRes, sessionsRes, modelsRes, legacyRunsRes] =
    await Promise.all([
      client
        .from('dataset_files')
        .select('storage_bucket, storage_path')
        .in('dataset_id', candidateIds),
      client
        .from('dataset_versions')
        .select('id', { count: 'exact', head: true })
        .in('dataset_id', candidateIds),
      client
        .from('absa_dataset_rows')
        .select('id', { count: 'exact', head: true })
        .in('dataset_id', candidateIds),
      client
        .from('training_configurations')
        .select('id')
        .in('dataset_id', candidateIds),
      client
        .from('training_sessions')
        .select('id, configuration_id')
        .in('dataset_id', candidateIds),
      client
        .from('trained_models')
        .select('id, session_id, model_name, dataset_version, model_weights_storage_path, created_at')
        .in('dataset_id', candidateIds),
      client
        .from('absa_training_runs')
        .select('id, model_name, trained_at')
        .in('dataset_id', candidateIds),
    ]);

  const configIds = new Set<string>(
    (!configsRes.error && Array.isArray(configsRes.data) ? configsRes.data : [])
      .map((c) => String(c.id))
      .filter(Boolean)
  );

  // Follow config -> sessions chain if any session had null dataset_id
  const extraSessions =
    configIds.size > 0
      ? await client
          .from('training_sessions')
          .select('id')
          .in('configuration_id', Array.from(configIds))
      : { data: null, error: null };

  const sessionIds = new Set<string>(
    [
      ...(!sessionsRes.error && Array.isArray(sessionsRes.data) ? sessionsRes.data : []).map((s) =>
        String(s.id)
      ),
      ...(!extraSessions.error && Array.isArray(extraSessions.data)
        ? extraSessions.data
        : []
      ).map((s) => String(s.id)),
    ].filter(Boolean)
  );

  // Follow session -> models chain if any model had null dataset_id
  const extraModels =
    sessionIds.size > 0
      ? await client
          .from('trained_models')
          .select('id, model_name, dataset_version, model_weights_storage_path, created_at')
          .in('session_id', Array.from(sessionIds))
      : { data: null, error: null };

  const storageFiles: Array<{ bucket: string; path: string }> = [];
  if (!filesRes.error && Array.isArray(filesRes.data)) {
    for (const f of filesRes.data) {
      if (f.storage_path) {
        storageFiles.push({
          bucket: f.storage_bucket || 'absa-datasets',
          path: f.storage_path,
        });
      }
    }
  } else if (dataset.storageBucket && dataset.storagePath) {
    storageFiles.push({ bucket: dataset.storageBucket, path: dataset.storagePath });
  }

  const modelStorageFiles: Array<{ bucket: string; path: string }> = [];
  const affectedMap = new Map<
    string,
    { id: string; modelName: string; datasetVersion: number; createdAt: string }
  >();
  const allModels = [
    ...(!modelsRes.error && Array.isArray(modelsRes.data) ? modelsRes.data : []),
    ...(!extraModels.error && Array.isArray(extraModels.data) ? extraModels.data : []),
  ];
  for (const m of allModels) {
    const id = String(m.id || '');
    if (!id) continue;
    if (!affectedMap.has(id)) {
      affectedMap.set(id, {
        id,
        modelName: m.model_name || 'ABSA-LSTM',
        datasetVersion: Number(m.dataset_version ?? 1),
        createdAt: m.created_at,
      });
      if (m.model_weights_storage_path) {
        modelStorageFiles.push({
          bucket: 'absa-models',
          path: m.model_weights_storage_path,
        });
      }
    }
  }
  if (!legacyRunsRes.error && Array.isArray(legacyRunsRes.data)) {
    for (const r of legacyRunsRes.data) {
      if (!affectedMap.has(r.id)) {
        affectedMap.set(r.id, {
          id: r.id,
          modelName: r.model_name || 'ABSA-LSTM',
          datasetVersion: 1,
          createdAt: r.trained_at,
        });
      }
    }
  }

  return {
    datasetId: dataset.id,
    legacyId: dataset.legacyId,
    fileName: dataset.fileName,
    modelsCount: affectedMap.size,
    sessionsCount: sessionIds.size,
    configsCount: configIds.size,
    rowsCount: rowsRes.count ?? 0,
    filesCount: storageFiles.length,
    versionsCount: versionsRes.count ?? 0,
    storageFiles,
    modelStorageFiles,
    affectedModels: Array.from(affectedMap.values()),
  };
}

const UUID_REGEX =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

function isValidUuid(value: string | null | undefined): value is string {
  return Boolean(value && UUID_REGEX.test(value.trim()));
}

async function removeStoragePathsInChunks(
  client: NonNullable<typeof supabase>,
  bucket: string,
  paths: string[],
  chunkSize = 100,
  maxAttempts = 3
): Promise<number> {
  if (paths.length === 0) return 0;
  let removed = 0;

  for (let i = 0; i < paths.length; i += chunkSize) {
    const chunk = paths.slice(i, i + chunkSize);
    let lastErrorMessage = '';
    let chunkSuccess = false;

    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      const { error } = await client.storage.from(bucket).remove(chunk);
      if (!error || /not found/i.test(error.message)) {
        chunkSuccess = true;
        break;
      }
      lastErrorMessage = error.message;
      if (attempt < maxAttempts) {
        await new Promise((resolve) => setTimeout(resolve, 350 * attempt));
      }
    }

    if (!chunkSuccess) {
      throw new DatasetDeletionStageError(
        'storage',
        `Gagal menghapus file fisik dari Supabase Storage (${bucket}) setelah ${maxAttempts} percobaan: ${lastErrorMessage}. Data database tidak dihapus agar tidak terjadi inkonsistensi.`,
        true
      );
    }
    removed += chunk.length;
  }

  return removed;
}

async function deleteAbsaDatasetRowsInBatches(
  client: NonNullable<typeof supabase>,
  candidateIds: string[],
  batchSize = 8000
): Promise<number> {
  if (candidateIds.length === 0) return 0;
  let totalDeleted = 0;

  while (true) {
    const { data: idBatch, error: selectErr } = await client
      .from('absa_dataset_rows')
      .select('id')
      .in('dataset_id', candidateIds)
      .order('id', { ascending: true })
      .limit(batchSize);

    if (selectErr) {
      if (selectErr.code === 'PGRST205') return totalDeleted;
      throw new DatasetDeletionStageError(
        'database',
        `Gagal membaca batch baris absa_dataset_rows untuk dihapus: ${selectErr.message}`,
        true
      );
    }

    if (!idBatch || idBatch.length === 0) break;
    const ids = idBatch.map((r) => r.id);

    const { error: delErr } = await client
      .from('absa_dataset_rows')
      .delete()
      .in('id', ids);

    if (delErr) {
      if (delErr.code === 'PGRST205') return totalDeleted;
      throw new DatasetDeletionStageError(
        'database',
        `Gagal menghapus batch baris absa_dataset_rows: ${delErr.message}`,
        true
      );
    }

    totalDeleted += ids.length;
    if (ids.length < batchSize) break;
  }

  return totalDeleted;
}

async function resolveFullDatasetDeletionChain(
  client: NonNullable<typeof supabase>,
  dataset: SupabaseDatasetItem
) {
  const candidateIdSet = new Set<string>(
    [dataset.id, dataset.legacyId].filter((v): v is string => isValidUuid(v))
  );

  // Also check datasets rows whose legacy_absa_dataset_id matches any candidate ID
  const candidateIdsInitial = Array.from(candidateIdSet);
  if (candidateIdsInitial.length > 0) {
    const { data: linkedDatasets } = await client
      .from('datasets')
      .select('id, legacy_absa_dataset_id')
      .or(
        [
          ...candidateIdsInitial.map((id) => `id.eq.${id}`),
          ...candidateIdsInitial.map((id) => `legacy_absa_dataset_id.eq.${id}`),
        ].join(',')
      );
    if (Array.isArray(linkedDatasets)) {
      for (const row of linkedDatasets) {
        if (isValidUuid(row.id)) candidateIdSet.add(row.id);
        if (isValidUuid(row.legacy_absa_dataset_id)) {
          candidateIdSet.add(row.legacy_absa_dataset_id);
        }
      }
    }
  }

  const candidateIds = Array.from(candidateIdSet);
  if (candidateIds.length === 0) {
    throw new DatasetDeletionStageError(
      'inspection',
      'ID dataset tidak valid untuk penghapusan berantai.',
      false
    );
  }

  const [filesRes, versionsRes, configsRes, sessionsRes, modelsRes, runsRes] =
    await Promise.all([
      client
        .from('dataset_files')
        .select('storage_bucket, storage_path')
        .in('dataset_id', candidateIds),
      client
        .from('dataset_versions')
        .select('id')
        .in('dataset_id', candidateIds),
      client
        .from('training_configurations')
        .select('id')
        .in('dataset_id', candidateIds),
      client
        .from('training_sessions')
        .select('id, configuration_id')
        .in('dataset_id', candidateIds),
      client
        .from('trained_models')
        .select('id, session_id, model_weights_storage_path')
        .in('dataset_id', candidateIds),
      client
        .from('absa_training_runs')
        .select('id')
        .in('dataset_id', candidateIds),
    ]);

  const configIdSet = new Set<string>();
  if (Array.isArray(configsRes.data)) {
    for (const c of configsRes.data) if (isValidUuid(c.id)) configIdSet.add(c.id);
  }

  const sessionIdSet = new Set<string>();
  if (Array.isArray(sessionsRes.data)) {
    for (const s of sessionsRes.data) {
      if (isValidUuid(s.id)) sessionIdSet.add(s.id);
      if (isValidUuid(s.configuration_id)) configIdSet.add(s.configuration_id);
    }
  }

  const configIds = Array.from(configIdSet);
  if (configIds.length > 0) {
    const { data: extraSessions } = await client
      .from('training_sessions')
      .select('id')
      .in('configuration_id', configIds);
    if (Array.isArray(extraSessions)) {
      for (const s of extraSessions) {
        if (isValidUuid(s.id)) sessionIdSet.add(s.id);
      }
    }
  }

  const sessionIds = Array.from(sessionIdSet);
  const modelIdSet = new Set<string>();
  const modelStoragePaths: Array<{ bucket: string; path: string }> = [];

  const collectModels = (
    rows: Array<{ id?: string; model_weights_storage_path?: string | null }> | null | undefined
  ) => {
    if (!Array.isArray(rows)) return;
    for (const m of rows) {
      if (isValidUuid(m.id)) modelIdSet.add(m.id);
      if (m.model_weights_storage_path) {
        modelStoragePaths.push({
          bucket: 'absa-models',
          path: m.model_weights_storage_path,
        });
      }
    }
  };

  collectModels(modelsRes.data);
  if (sessionIds.length > 0) {
    const { data: extraModels } = await client
      .from('trained_models')
      .select('id, model_weights_storage_path')
      .in('session_id', sessionIds);
    collectModels(extraModels);
  }

  const runIds = Array.isArray(runsRes.data)
    ? runsRes.data.map((r) => String(r.id)).filter(isValidUuid)
    : [];
  const fileRows = Array.isArray(filesRes.data) ? filesRes.data : [];
  const versionIds = Array.isArray(versionsRes.data)
    ? versionsRes.data.map((v) => String(v.id)).filter(isValidUuid)
    : [];

  return {
    candidateIds,
    configIds,
    sessionIds,
    modelIds: Array.from(modelIdSet),
    runIds,
    versionIds,
    fileRows,
    modelStoragePaths,
  };
}

async function verifyZeroRemainingRecords(
  client: NonNullable<typeof supabase>,
  chain: {
    candidateIds: string[];
    configIds: string[];
    sessionIds: string[];
    modelIds: string[];
    runIds: string[];
  }
): Promise<void> {
  const safeCount = async (
    table: string,
    column: string,
    values: string[]
  ): Promise<number> => {
    if (values.length === 0) return 0;
    const { count, error } = await client
      .from(table)
      .select('id', { count: 'exact', head: true })
      .in(column, values);
    if (error && error.code !== 'PGRST205') {
      throw new DatasetDeletionStageError(
        'verification',
        `Gagal memverifikasi tabel ${table}: ${error.message}`,
        true
      );
    }
    return count ?? 0;
  };

  const [
    remMetricsByModel,
    remMetricsByDataset,
    remModels,
    remSessions,
    remConfigs,
    remRuns,
    remRows,
    remFiles,
    remVersions,
    remDatasets,
    remLegacyDatasets,
  ] = await Promise.all([
    safeCount('model_metrics', 'model_id', chain.modelIds),
    safeCount('model_metrics', 'dataset_id', chain.candidateIds),
    safeCount('trained_models', 'id', chain.modelIds),
    safeCount('training_sessions', 'id', chain.sessionIds),
    safeCount('training_configurations', 'id', chain.configIds),
    safeCount('absa_training_runs', 'id', chain.runIds),
    safeCount('absa_dataset_rows', 'dataset_id', chain.candidateIds),
    safeCount('dataset_files', 'dataset_id', chain.candidateIds),
    safeCount('dataset_versions', 'dataset_id', chain.candidateIds),
    safeCount('datasets', 'id', chain.candidateIds),
    safeCount('absa_datasets', 'id', chain.candidateIds),
  ]);

  const leftovers: Record<string, number> = {
    model_metrics: remMetricsByModel + remMetricsByDataset,
    trained_models: remModels,
    training_sessions: remSessions,
    training_configurations: remConfigs,
    absa_training_runs: remRuns,
    absa_dataset_rows: remRows,
    dataset_files: remFiles,
    dataset_versions: remVersions,
    datasets: remDatasets,
    absa_datasets: remLegacyDatasets,
  };

  const remainingEntries = Object.entries(leftovers).filter(([, c]) => c > 0);
  if (remainingEntries.length > 0) {
    const summary = remainingEntries.map(([t, c]) => `${t} (${c})`).join(', ');
    throw new DatasetDeletionStageError(
      'verification',
      `Verifikasi pasca-hapus mendeteksi sisa data pada: ${summary}. Tekan Coba Lagi untuk membersihkan sisa data.`,
      true
    );
  }
}

export async function deleteDatasetFromSupabase(params: {
  dataset: SupabaseDatasetItem;
  confirmWithModels: boolean;
}): Promise<DeleteDatasetResult> {
  if (!isSupabaseConfigured || !supabase) {
    throw new DatasetDeletionStageError(
      'inspection',
      'Konfigurasi Supabase belum tersedia.',
      false
    );
  }
  const client = supabase;
  const { dataset, confirmWithModels } = params;

  if (!isValidUuid(dataset.id)) {
    throw new DatasetDeletionStageError(
      'inspection',
      'ID dataset tidak valid untuk dihapus.',
      false
    );
  }

  // Stage 1: Inspect full FK chain & enforce confirmation if related models/sessions/configs exist
  let deps: DatasetDependencyInfo;
  let chain: Awaited<ReturnType<typeof resolveFullDatasetDeletionChain>>;
  try {
    [deps, chain] = await Promise.all([
      inspectDatasetDependencies(dataset),
      resolveFullDatasetDeletionChain(client, dataset),
    ]);
  } catch (err) {
    if (err instanceof DatasetDeletionStageError) throw err;
    throw new DatasetDeletionStageError(
      'inspection',
      err instanceof Error
        ? `Gagal memeriksa relasi dataset sebelum dihapus: ${err.message}`
        : 'Gagal memeriksa relasi dataset sebelum dihapus.',
      true
    );
  }

  const effectiveModelsCount = Math.max(deps.modelsCount, chain.modelIds.length, chain.runIds.length);
  const effectiveSessionsCount = Math.max(deps.sessionsCount, chain.sessionIds.length);
  const effectiveConfigsCount = Math.max(deps.configsCount, chain.configIds.length);

  if (
    (effectiveModelsCount > 0 || effectiveSessionsCount > 0 || effectiveConfigsCount > 0) &&
    !confirmWithModels
  ) {
    throw new DatasetDeletionStageError(
      'inspection',
      `Dataset "${dataset.fileName}" memiliki ${effectiveModelsCount} model dan ${effectiveSessionsCount} sesi training terkait yang akan ikut terhapus. Konfirmasi khusus diperlukan.`,
      false
    );
  }

  // Stage 2: Gather & remove EVERY physical file in Storage across BOTH absa-datasets AND absa-models BEFORE touching DB
  const bucketPaths = new Map<string, Set<string>>();
  const addStoragePath = (bucket: string | null | undefined, path: string | null | undefined) => {
    if (!path) return;
    const b = bucket || 'absa-datasets';
    if (!bucketPaths.has(b)) bucketPaths.set(b, new Set());
    bucketPaths.get(b)!.add(path);
  };

  for (const f of deps.storageFiles) addStoragePath(f.bucket || 'absa-datasets', f.path);
  for (const f of chain.fileRows) addStoragePath(f.storage_bucket || 'absa-datasets', f.storage_path);
  for (const mf of deps.modelStorageFiles) addStoragePath(mf.bucket || 'absa-models', mf.path);
  for (const mf of chain.modelStoragePaths) addStoragePath(mf.bucket, mf.path);
  addStoragePath(dataset.storageBucket, dataset.storagePath);

  const prefixes = chain.candidateIds;
  const csvPaths = new Set<string>();
  const modelPaths = new Set<string>();

  for (const prefix of prefixes) {
    await listStoragePrefixRecursively(client, 'absa-datasets', prefix, csvPaths);
    await listStoragePrefixRecursively(client, 'absa-models', prefix, modelPaths);
  }

  const allModelIds = Array.from(
    new Set([...deps.affectedModels.map((m) => m.id).filter(Boolean), ...chain.modelIds])
  );
  for (const modelId of allModelIds) {
    await listStoragePrefixRecursively(client, 'absa-models', `local/${modelId}`, modelPaths);
    for (const prefix of prefixes) {
      await listStoragePrefixRecursively(
        client,
        'absa-models',
        `${prefix}/${modelId}`,
        modelPaths
      );
    }
  }

  for (const p of csvPaths) addStoragePath('absa-datasets', p);
  for (const p of modelPaths) addStoragePath('absa-models', p);

  let removedStorageCount = 0;
  for (const [bucket, pathSet] of bucketPaths.entries()) {
    removedStorageCount += await removeStoragePathsInChunks(
      client,
      bucket,
      Array.from(pathSet),
      100,
      3
    );
  }

  // Stage 3: Execute centralized transactional RPC delete_dataset_completely when available
  const { data: rpcCompleteRes, error: rpcCompleteErr } = await client.rpc(
    'delete_dataset_completely',
    {
      p_dataset_id: dataset.id,
      p_confirm_with_models: confirmWithModels,
    }
  );

  if (!rpcCompleteErr && rpcCompleteRes && typeof rpcCompleteRes === 'object') {
    const { data: verifyRes, error: verifyErr } = await client.rpc(
      'verify_dataset_completely_deleted',
      { p_dataset_id: dataset.id }
    );
    if (
      !verifyErr &&
      verifyRes &&
      typeof verifyRes === 'object' &&
      (verifyRes.is_completely_clean === false ||
        verifyRes.is_clean === false ||
        Number(verifyRes.remaining_total ?? 0) > 0)
    ) {
      throw new DatasetDeletionStageError(
        'verification',
        'Verifikasi database mendeteksi sebagian data belum terhapus sepenuhnya. Silakan coba lagi.',
        true
      );
    }

    return {
      deletedDatasetId: String(rpcCompleteRes.deleted_dataset_id || dataset.id),
      fileName: String(rpcCompleteRes.file_name || dataset.fileName),
      removedStorageCount,
      deletedModelsCount: Number(rpcCompleteRes.deleted_models_count ?? effectiveModelsCount),
      deletedSessionsCount: Number(rpcCompleteRes.deleted_sessions_count ?? effectiveSessionsCount),
      deletedConfigsCount: Number(rpcCompleteRes.deleted_configs_count ?? effectiveConfigsCount),
      deletedCounts: (rpcCompleteRes.deleted_counts as Record<string, number>) ?? undefined,
      verifiedClean: true,
    };
  }

  // If the new centralized RPC returned an explicit server-side error (not just missing RPC PGRST202)
  if (
    rpcCompleteErr &&
    rpcCompleteErr.code !== 'PGRST202' &&
    !/Could not find the function/i.test(rpcCompleteErr.message || '')
  ) {
    throw new DatasetDeletionStageError(
      'database',
      `Gagal menghapus seluruh relasi database untuk dataset "${dataset.fileName}": ${rpcCompleteErr.message}`,
      true
    );
  }

  // Fallback ordered 10-table FK-chain child-to-parent REST cleanup (works even before schema.sql is re-run)
  const deleteByIn = async (table: string, column: string, values: string[]) => {
    if (values.length === 0) return;
    const { error } = await client.from(table).delete().in(column, values);
    if (error && error.code !== 'PGRST205') {
      throw new DatasetDeletionStageError(
        'database',
        `Gagal menghapus data pada tabel ${table}: ${error.message}`,
        true
      );
    }
  };

  // 1. model_metrics (child of trained_models, training_sessions, datasets)
  await deleteByIn('model_metrics', 'model_id', allModelIds);
  await deleteByIn('model_metrics', 'session_id', chain.sessionIds);
  await deleteByIn('model_metrics', 'dataset_id', chain.candidateIds);

  // 2. trained_models (child of training_sessions & datasets)
  await deleteByIn('trained_models', 'id', allModelIds);
  await deleteByIn('trained_models', 'session_id', chain.sessionIds);
  await deleteByIn('trained_models', 'dataset_id', chain.candidateIds);

  // 3. training_sessions (child of training_configurations & datasets)
  await deleteByIn('training_sessions', 'id', chain.sessionIds);
  await deleteByIn('training_sessions', 'configuration_id', chain.configIds);
  await deleteByIn('training_sessions', 'dataset_id', chain.candidateIds);

  // 4. training_configurations (child of datasets)
  await deleteByIn('training_configurations', 'id', chain.configIds);
  await deleteByIn('training_configurations', 'dataset_id', chain.candidateIds);

  // 5. absa_training_runs (legacy training history linked to dataset)
  await deleteByIn('absa_training_runs', 'id', chain.runIds);
  await deleteByIn('absa_training_runs', 'dataset_id', chain.candidateIds);

  // 6. absa_dataset_rows (deleted in safe batches to avoid statement timeout on 197k+ rows)
  const deletedRowsCount = await deleteAbsaDatasetRowsInBatches(client, chain.candidateIds);

  // 7. dataset_files & 8. dataset_versions
  await deleteByIn('dataset_files', 'dataset_id', chain.candidateIds);
  await deleteByIn('dataset_versions', 'dataset_id', chain.candidateIds);

  // 9. datasets & 10. absa_datasets (parents)
  await deleteByIn('datasets', 'id', chain.candidateIds);
  await deleteByIn('datasets', 'legacy_absa_dataset_id', chain.candidateIds);
  await deleteByIn('absa_datasets', 'id', chain.candidateIds);

  // Stage 4: Verify zero remaining records across all 10 tables
  await verifyZeroRemainingRecords(client, {
    candidateIds: chain.candidateIds,
    configIds: chain.configIds,
    sessionIds: chain.sessionIds,
    modelIds: allModelIds,
    runIds: chain.runIds,
  });

  return {
    deletedDatasetId: dataset.id,
    fileName: dataset.fileName,
    removedStorageCount,
    deletedModelsCount: effectiveModelsCount,
    deletedSessionsCount: effectiveSessionsCount,
    deletedConfigsCount: effectiveConfigsCount,
    deletedCounts: {
      model_metrics: allModelIds.length,
      trained_models: allModelIds.length,
      training_sessions: effectiveSessionsCount,
      training_configurations: effectiveConfigsCount,
      absa_training_runs: chain.runIds.length,
      absa_dataset_rows: deletedRowsCount,
      dataset_files: chain.fileRows.length,
      dataset_versions: chain.versionIds.length,
      datasets: 1,
      absa_datasets: 1,
    },
    verifiedClean: true,
  };
}

export async function deleteSavedModelFromSupabase(
  summary: SavedModelSummary
): Promise<DeleteModelResult> {
  if (!isSupabaseConfigured || !supabase) {
    throw new Error('Konfigurasi Supabase belum tersedia.');
  }
  const client = supabase;

  // Step 1: Collect physical artifact paths ONLY for this single model
  const artifactPaths = new Set<string>();
  let sessionId: string | null = summary.sessionId;
  let configId: string | null = null;
  let datasetPrefix = summary.datasetId || 'local';

  const { data: depData, error: depErr } = await client.rpc('inspect_model_dependencies', {
    p_model_id: summary.id,
  });

  if (!depErr && depData && typeof depData === 'object') {
    if (depData.dataset_id) datasetPrefix = String(depData.dataset_id);
    if (depData.session_id) sessionId = String(depData.session_id);
    if (depData.configuration_id) configId = String(depData.configuration_id);
    if (Array.isArray(depData.model_storage_files)) {
      for (const f of depData.model_storage_files as Array<{ path?: string }>) {
        if (f?.path) artifactPaths.add(f.path);
      }
    }
  } else {
    let tmRes = await client
      .from('trained_models')
      .select('session_id, dataset_id, model_weights_storage_path, predictions_storage_path')
      .eq('id', summary.id)
      .maybeSingle();
    if (tmRes.error && /predictions_storage_path/i.test(tmRes.error.message)) {
      tmRes = await client
        .from('trained_models')
        .select('session_id, dataset_id, model_weights_storage_path')
        .eq('id', summary.id)
        .maybeSingle();
    }
    const tmRow = tmRes.data as Record<string, unknown> | null;

    if (tmRow) {
      if (tmRow.dataset_id) datasetPrefix = String(tmRow.dataset_id);
      if (tmRow.session_id) sessionId = String(tmRow.session_id);
      if (tmRow.model_weights_storage_path) {
        artifactPaths.add(String(tmRow.model_weights_storage_path));
      }
      if (tmRow.predictions_storage_path) {
        artifactPaths.add(String(tmRow.predictions_storage_path));
      }
    }
    if (sessionId) {
      const { data: tsRow } = await client
        .from('training_sessions')
        .select('configuration_id')
        .eq('id', sessionId)
        .maybeSingle();
      if (tsRow?.configuration_id) {
        configId = String(tsRow.configuration_id);
      }
    }
  }

  await listStoragePrefixRecursively(
    client,
    'absa-models',
    `${datasetPrefix}/${summary.id}`,
    artifactPaths
  );
  await listStoragePrefixRecursively(
    client,
    'absa-models',
    `local/${summary.id}`,
    artifactPaths
  );

  // Step 2: Delete Storage artifacts FIRST; abort if Storage removal fails
  let removedStorageCount = 0;
  const paths = Array.from(artifactPaths);
  if (paths.length > 0) {
    const { error: rmErr } = await client.storage.from('absa-models').remove(paths);
    if (rmErr && !/not found/i.test(rmErr.message)) {
      throw new Error(
        `Gagal menghapus artefak model dari Supabase Storage: ${rmErr.message}. Metadata model tidak dihapus.`
      );
    }
    removedStorageCount = paths.length;
  }

  // Step 3: Execute delete_model_safely RPC (never touches datasets / absa_datasets!)
  const { data: rpcRes, error: rpcErr } = await client.rpc('delete_model_safely', {
    p_model_id: summary.id,
  });

  if (!rpcErr && rpcRes) {
    return {
      deletedModelId: String(rpcRes.deleted_model_id || summary.id),
      modelName: String(rpcRes.model_name || summary.modelName),
      removedStorageCount,
    };
  }

  // Fallback direct REST delete for single model without touching parent dataset
  const { error: mpErr } = await client
    .from('model_predictions')
    .delete()
    .eq('model_id', summary.id);
  if (mpErr && !isMissingTableOrFnError(mpErr)) {
    throw new Error(`Gagal menghapus hasil prediksi model: ${mpErr.message}`);
  }

  const { error: mmErr } = await client
    .from('model_metrics')
    .delete()
    .eq('model_id', summary.id);
  if (mmErr && mmErr.code !== 'PGRST205') {
    throw new Error(`Gagal menghapus metrik model: ${mmErr.message}`);
  }

  const { error: tmErr } = await client
    .from('trained_models')
    .delete()
    .eq('id', summary.id);
  if (tmErr && tmErr.code !== 'PGRST205') {
    throw new Error(`Gagal menghapus model dari trained_models: ${tmErr.message}`);
  }

  if (sessionId) {
    const { count: otherModels } = await client
      .from('trained_models')
      .select('id', { count: 'exact', head: true })
      .eq('session_id', sessionId);
    if ((otherModels ?? 0) === 0) {
      await client.from('training_sessions').delete().eq('id', sessionId);
    }
  }

  if (configId) {
    const { count: otherSessions } = await client
      .from('training_sessions')
      .select('id', { count: 'exact', head: true })
      .eq('configuration_id', configId);
    if ((otherSessions ?? 0) === 0) {
      await client.from('training_configurations').delete().eq('id', configId);
    }
  }

  const { error: runErr } = await client
    .from('absa_training_runs')
    .delete()
    .eq('id', summary.id);
  if (runErr && runErr.code !== 'PGRST205') {
    throw new Error(`Gagal menghapus riwayat training dari Supabase: ${runErr.message}`);
  }

  return {
    deletedModelId: summary.id,
    modelName: summary.modelName,
    removedStorageCount,
  };
}

export interface SupabaseRealtimeChangePayload {
  table:
    | 'datasets'
    | 'absa_datasets'
    | 'trained_models'
    | 'training_sessions'
    | 'absa_training_runs';
  eventType: 'INSERT' | 'UPDATE' | 'DELETE';
  oldId: string | null;
  newId: string | null;
}

export function subscribeToSupabaseDashboardChanges(
  onChange: (payload: SupabaseRealtimeChangePayload) => void
): () => void {
  if (!isSupabaseConfigured || !supabase) {
    return () => {};
  }
  const client = supabase;
  const channel = client
    .channel(`absa-dashboard-sync-${Date.now()}`)
    .on(
      'postgres_changes',
      { event: '*', schema: 'public', table: 'datasets' },
      (payload) =>
        onChange({
          table: 'datasets',
          eventType: payload.eventType,
          oldId: (payload.old as { id?: string } | null)?.id ?? null,
          newId: (payload.new as { id?: string } | null)?.id ?? null,
        })
    )
    .on(
      'postgres_changes',
      { event: '*', schema: 'public', table: 'absa_datasets' },
      (payload) =>
        onChange({
          table: 'absa_datasets',
          eventType: payload.eventType,
          oldId: (payload.old as { id?: string } | null)?.id ?? null,
          newId: (payload.new as { id?: string } | null)?.id ?? null,
        })
    )
    .on(
      'postgres_changes',
      { event: '*', schema: 'public', table: 'trained_models' },
      (payload) =>
        onChange({
          table: 'trained_models',
          eventType: payload.eventType,
          oldId: (payload.old as { id?: string } | null)?.id ?? null,
          newId: (payload.new as { id?: string } | null)?.id ?? null,
        })
    )
    .on(
      'postgres_changes',
      { event: '*', schema: 'public', table: 'training_sessions' },
      (payload) =>
        onChange({
          table: 'training_sessions',
          eventType: payload.eventType,
          oldId: (payload.old as { id?: string } | null)?.id ?? null,
          newId: (payload.new as { id?: string } | null)?.id ?? null,
        })
    )
    .on(
      'postgres_changes',
      { event: '*', schema: 'public', table: 'absa_training_runs' },
      (payload) =>
        onChange({
          table: 'absa_training_runs',
          eventType: payload.eventType,
          oldId: (payload.old as { id?: string } | null)?.id ?? null,
          newId: (payload.new as { id?: string } | null)?.id ?? null,
        })
    )
    .subscribe();

  return () => {
    void client.removeChannel(channel);
  };
}

