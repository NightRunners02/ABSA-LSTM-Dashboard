import type {
  ClassificationPrediction,
  EpochMetric,
  LstmConfig,
  PreprocessingConfig,
  TrainedModelArtifact,
  TrainingStopReason,
} from '../src/types/absa';

export type TrainingJobStatus =
  | 'queued'
  | 'loading_data'
  | 'preprocessing'
  | 'training'
  | 'evaluating'
  | 'saving'
  | 'completed'
  | 'cancelled'
  | 'failed';

export type TrainingBackendKind = 'node_sparse_lstm' | 'python_keras';

export interface SkippedRowsBreakdown {
  emptyCommentOrText: number;
  missingSentiment: number;
  missingAspect: number;
  emptyAfterPreprocessing: number;
  duplicateRowNumber: number;
  malformedOrFailed: number;
  totalSkipped: number;
}

export interface TrainingSplitSummary {
  totalDatasetRows: number;
  validRows: number;
  selectedRows: number;
  loadedRows: number;
  trainSize: number;
  valSize: number;
  testSize: number;
  splitMode: '80_10_10' | 'custom';
  randomSeed: number;
  cacheHit: boolean;
  dataSource: 'absa_dataset_rows' | 'storage_csv';
  skipped: SkippedRowsBreakdown;
  labelDistribution: Record<string, number>;
  aspectDistribution: Record<string, number>;
}

export interface TrainingJobSnapshot {
  jobId: string;
  datasetId: string | null;
  datasetVersion: number;
  datasetName: string;
  modelName: string | null;
  backend: TrainingBackendKind;
  status: TrainingJobStatus;
  phaseMessage: string;
  randomSeed: number;
  sampleScope: number;
  splitMode: '80_10_10' | 'custom';
  config: LstmConfig;
  preprocessingConfig: PreprocessingConfig;
  splitSummary: TrainingSplitSummary | null;
  progressPct: number;
  batchesLoaded: number;
  totalBatchesEstimate: number;
  currentEpoch: number;
  totalEpochs: number;
  currentBatch: number;
  totalBatches: number;
  latestLoss: number | null;
  latestAcc: number | null;
  latestValLoss: number | null;
  latestValAcc: number | null;
  bestEpoch: number | null;
  bestValMetric: number | null;
  earlyStoppedEpoch: number | null;
  stopReason: TrainingStopReason | null;
  stopReasonMessage: string | null;
  elapsedMs: number;
  etaMs: number | null;
  lastCheckpointEpoch: number | null;
  lastCheckpointAt: string | null;
  canResume: boolean;
  history: EpochMetric[];
  memoryRssMb: number;
  memoryFreeMb: number;
  savedModelId: string | null;
  errorMessage: string | null;
  startedAt: string | null;
  completedAt: string | null;
  createdAt: string;
  updatedAt: string;
}

export interface StartTrainingJobRequest {
  datasetId: string;
  datasetVersion: number;
  datasetName?: string;
  modelName?: string;
  sampleScope: number; // 0 = Full Dataset
  randomSeed?: number;
  config: LstmConfig;
  preprocessingConfig: PreprocessingConfig;
  preferredBackend?: 'auto' | TrainingBackendKind;
}

export interface TrainingBackendCapabilities {
  availableBackends: TrainingBackendKind[];
  activeDefaultBackend: TrainingBackendKind;
  pythonServiceConfigured: boolean;
  pythonServiceHealthy: boolean;
  pythonServiceMessage: string | null;
  supabaseConfigured: boolean;
  supabaseKeyMode: 'anon' | 'none';
  cpuCount: number;
  totalMemMb: number;
  freeMemMb: number;
  maxMemoryMb: number;
  checkpointDirWritable: boolean;
  nodeVersion: string;
  maxSafeFullDatasetRows: number;
}

export interface PreparedServerDataset {
  labels: string[];
  aspects: string[];
  vocabulary: Record<string, number>;
  vocabSize: number;
  aspectVocab: Record<string, number>;
  maxSeqLen: number;
  trainSize: number;
  valSize: number;
  testSize: number;
  trainSeqFlat: Int32Array;
  trainAspectIds: Int32Array;
  trainLabelIds: Int32Array;
  valSeqFlat: Int32Array;
  valAspectIds: Int32Array;
  valLabelIds: Int32Array;
  testSeqFlat: Int32Array;
  testAspectIds: Int32Array;
  testLabelIds: Int32Array;
  datasetAspectBase: Array<{
    aspect: string;
    totalDatasetCount: number;
    datasetSentimentCounts: Record<string, number>;
  }>;
  previewTestMeta: Array<{
    id: number;
    review: string;
    processedText: string;
    aspect: string;
    actualSentiment: string;
  }>;
  exportTestMeta?: Array<{
    id: number;
    review: string;
    processedText: string;
    aspect: string;
    actualSentiment: string;
  }>;
  splitSummary: TrainingSplitSummary;
}

export interface CompletedTrainingResult {
  jobId: string;
  modelId: string | null;
  artifact: TrainedModelArtifact;
  splitSummary: TrainingSplitSummary;
  hasWeights: boolean;
  predictions?: ClassificationPrediction[];
  predictionsStoragePath?: string | null;
}
