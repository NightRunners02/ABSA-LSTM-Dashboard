import {
  ClassificationPrediction,
  ColumnMapping,
  DatasetValidationReport,
  OverviewSummary,
  PreparedTrainingPayload,
  PreprocessingConfig,
  PreprocessingStages,
  PreprocessingSummary,
  ProcessedRowPreview,
  RawCsvMeta,
  ReviewRecord,
} from '../types/absa';

interface PendingRequest {
  resolve: (value: unknown) => void;
  reject: (reason?: unknown) => void;
  onProgress?: (phase: string, progress: number) => void;
}

class DataWorkerClient {
  private worker: Worker | null = null;
  private nextId = 1;
  private pending = new Map<number, PendingRequest>();

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL('../workers/dataWorker.ts', import.meta.url), {
        type: 'module',
      });
      this.worker.onmessage = (event: MessageEvent) => {
        const { id, type, payload, phase, progress, error } = event.data;
        const req = this.pending.get(id);
        if (!req) return;

        if (type === 'PROGRESS') {
          req.onProgress?.(phase, progress);
        } else if (type === 'RESULT') {
          this.pending.delete(id);
          req.resolve(payload);
        } else if (type === 'ERROR') {
          this.pending.delete(id);
          req.reject(new Error(error || 'Terjadi kesalahan pada worker pemrosesan data.'));
        }
      };
      this.worker.onerror = (err) => {
        console.error('Worker error:', err);
        for (const [, req] of this.pending.entries()) {
          req.reject(new Error('Worker pemrosesan data mengalami kegagalan.'));
        }
        this.pending.clear();
        this.worker?.terminate();
        this.worker = null;
      };
    }
    return this.worker;
  }

  private call<T>(
    message: Record<string, unknown>,
    onProgress?: (phase: string, progress: number) => void,
    transfer?: Transferable[]
  ): Promise<T> {
    const worker = this.ensureWorker();
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (v: unknown) => void,
        reject,
        onProgress,
      });
      if (transfer && transfer.length > 0) {
        worker.postMessage({ id, ...message }, transfer);
      } else {
        worker.postMessage({ id, ...message });
      }
    });
  }

  parseCsv(
    file: File,
    delimiter: 'auto' | ',' | ';' | '\t',
    onProgress?: (phase: string, progress: number) => void
  ): Promise<{
    meta: RawCsvMeta;
    mapping: ColumnMapping;
    report: DatasetValidationReport;
    overview: OverviewSummary;
    preprocessingSummary: PreprocessingSummary;
    initialPreviewRows?: ReviewRecord[];
  }> {
    return this.call({ type: 'PARSE_CSV', file, delimiter }, onProgress);
  }

  setMapping(mapping: ColumnMapping): Promise<{
    mapping: ColumnMapping;
    report: DatasetValidationReport;
    overview: OverviewSummary;
    preprocessingSummary: PreprocessingSummary;
    initialPreviewRows?: ReviewRecord[];
  }> {
    return this.call({ type: 'SET_MAPPING', mapping });
  }

  cleanMissing(): Promise<{
    report: DatasetValidationReport;
    overview: OverviewSummary;
    preprocessingSummary: PreprocessingSummary;
    initialPreviewRows?: ReviewRecord[];
  }> {
    return this.call({ type: 'CLEAN_MISSING' });
  }

  cleanDuplicates(): Promise<{
    report: DatasetValidationReport;
    overview: OverviewSummary;
    preprocessingSummary: PreprocessingSummary;
    initialPreviewRows?: ReviewRecord[];
  }> {
    return this.call({ type: 'CLEAN_DUPLICATES' });
  }

  excludeLabels(labels: string[]): Promise<{
    report: DatasetValidationReport;
    overview: OverviewSummary;
    preprocessingSummary: PreprocessingSummary;
    initialPreviewRows?: ReviewRecord[];
  }> {
    return this.call({ type: 'EXCLUDE_LABELS', labels });
  }

  resetDataset(): Promise<{
    report: DatasetValidationReport;
    overview: OverviewSummary;
    preprocessingSummary: PreprocessingSummary;
    initialPreviewRows?: ReviewRecord[];
  }> {
    return this.call({ type: 'RESET_DATASET' });
  }

  setPreprocessing(config: PreprocessingConfig): Promise<{
    preprocessingSummary: PreprocessingSummary;
  }> {
    return this.call({ type: 'SET_PREPROCESSING', config });
  }

  queryDatasetPage(params: {
    page: number;
    pageSize: number;
    search: string;
  }): Promise<{
    rows: ReviewRecord[];
    totalFiltered: number;
    page: number;
    totalPages: number;
  }> {
    return this.call({ type: 'QUERY_DATASET_PAGE', ...params });
  }

  queryPreprocessPage(params: {
    page: number;
    pageSize: number;
    inspectIndex: number;
  }): Promise<{
    rows: ProcessedRowPreview[];
    totalRows: number;
    page: number;
    totalPages: number;
    inspectSample: {
      index: number;
      record: ReviewRecord;
      stages: PreprocessingStages;
    } | null;
  }> {
    return this.call({ type: 'QUERY_PREPROCESS_PAGE', ...params });
  }

  getSyncBatch(params: { offset: number; limit: number }): Promise<{
    rows: Array<{
      row_number: number;
      comment: string;
      preprocess: string;
      sentiment: string;
      aspect: string;
      is_duplicate: boolean;
    }>;
    totalRows: number;
    nextOffset: number;
  }> {
    return this.call({ type: 'GET_SYNC_BATCH', ...params });
  }

  prepareTrainingData(params: {
    maxWords: number;
    maxSeqLen: number;
    testSplit: number;
    validationSplit: number;
    maxTrainSamples: number;
  }): Promise<PreparedTrainingPayload> {
    return this.call({ type: 'PREPARE_TRAINING_DATA', params });
  }

  setPredictions(predictions: ClassificationPrediction[]): Promise<{ count: number }> {
    return this.call({ type: 'SET_PREDICTIONS', predictions });
  }

  setPredictionArrays(params: {
    predLabelIds: Uint8Array;
    predConfidences: Float32Array;
  }): Promise<{ count: number }> {
    return this.call(
      {
        type: 'SET_PREDICTION_ARRAYS',
        predLabelIds: params.predLabelIds,
        predConfidences: params.predConfidences,
      },
      undefined,
      [params.predLabelIds.buffer, params.predConfidences.buffer]
    );
  }

  queryPredictionsPage(params: {
    page: number;
    pageSize: number;
    search: string;
    aspectFilter: string;
    sentimentFilter: string;
    statusFilter: 'ALL' | 'CORRECT' | 'INCORRECT';
  }): Promise<{
    rows: ClassificationPrediction[];
    totalFiltered: number;
    correctFiltered: number;
    totalAll: number;
    page: number;
    totalPages: number;
  }> {
    return this.call({ type: 'QUERY_PREDICTIONS_PAGE', ...params });
  }

  exportPredictionsCsv(params: {
    search: string;
    aspectFilter: string;
    sentimentFilter: string;
    statusFilter: 'ALL' | 'CORRECT' | 'INCORRECT';
  }): Promise<{ csvText: string; count: number }> {
    return this.call({ type: 'EXPORT_PREDICTIONS_CSV', ...params });
  }

  getAllPredictions(maxRows = 50000): Promise<{
    rows: ClassificationPrediction[];
    totalCount: number;
  }> {
    return this.call({ type: 'GET_ALL_PREDICTIONS', maxRows });
  }

  loadSupabaseRows(params: {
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
  }): Promise<{
    meta: RawCsvMeta;
    mapping: ColumnMapping;
    report: DatasetValidationReport;
    overview: OverviewSummary;
    preprocessingSummary: PreprocessingSummary;
    initialPreviewRows?: ReviewRecord[];
  }> {
    return this.call({ type: 'LOAD_SUPABASE_ROWS', ...params });
  }

  beginSupabaseStream(params: {
    fileName: string;
    fileSizeBytes?: number;
    detectedDelimiter?: string;
    headers?: string[];
    expectedRows?: number;
    columnMapping?: Partial<ColumnMapping>;
  }): Promise<{ ready: boolean }> {
    return this.call({ type: 'BEGIN_SUPABASE_STREAM', ...params });
  }

  pushSupabaseRowChunk(
    rows: Array<{
      row_number?: number;
      comment?: string;
      preprocess?: string;
      sentiment?: string;
      aspect?: string;
    }>
  ): Promise<{ loadedCount: number }> {
    return this.call({ type: 'PUSH_SUPABASE_ROW_CHUNK', rows });
  }

  finalizeSupabaseStream(
    onProgress?: (phase: string, progress: number) => void
  ): Promise<{
    meta: RawCsvMeta;
    mapping: ColumnMapping;
    report: DatasetValidationReport;
    overview: OverviewSummary;
    preprocessingSummary: PreprocessingSummary;
    initialPreviewRows?: ReviewRecord[];
  }> {
    return this.call({ type: 'FINALIZE_SUPABASE_STREAM' }, onProgress);
  }

  exportDatasetCsv(): Promise<{ csvText: string; rowCount: number; fileName: string }> {
    return this.call({ type: 'EXPORT_DATASET_CSV' });
  }

  clearPredictions(): Promise<{ cleared: boolean }> {
    return this.call({ type: 'CLEAR_PREDICTIONS' });
  }

  clearDataset(): Promise<{ cleared: boolean }> {
    return this.call({ type: 'CLEAR_DATASET' });
  }
}

export const dataWorkerClient = new DataWorkerClient();
