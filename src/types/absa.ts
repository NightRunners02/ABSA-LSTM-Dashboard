export interface ColumnMapping {
  comment: string;
  preprocess: string;
  sentiment: string;
  aspect: string;
}

export interface RawCsvMeta {
  fileName: string;
  fileSizeBytes: number;
  detectedDelimiter: string;
  headers: string[];
  malformedRowCount: number;
}

export interface ReviewRecord {
  id: number;
  comment: string;
  preprocess: string;
  sentiment: string;
  aspect: string;
  isDuplicate: boolean;
  missingFields: string[];
}

export interface DatasetValidationReport {
  fileName: string;
  fileSizeBytes: number;
  detectedDelimiter: string;
  totalRows: number;
  originalTotalRows: number;
  validRows: number;
  columns: string[];
  emptyRowCount: number;
  missingCommentCount: number;
  missingPreprocessCount: number;
  missingSentimentCount: number;
  missingAspectCount: number;
  duplicateRowCount: number;
  malformedRowCount: number;
  sentimentDistribution: Record<string, number>;
  aspectDistribution: Record<string, number>;
  uniqueSentiments: string[];
  uniqueAspects: string[];
  invalidOrRareLabels: string[];
}

export interface OverviewSummary {
  totalReviews: number;
  positiveCount: number;
  negativeCount: number;
  aspectSentimentCounts: Array<{
    aspect: string;
    total: number;
    counts: Record<string, number>;
  }>;
  recentReviews: ReviewRecord[];
}

export interface PreprocessingConfig {
  inputSource: 'prefer_preprocess' | 'raw_comment';
  caseFolding: boolean;
  cleaning: boolean;
  removeNumbers: boolean;
  normalization: boolean;
  stopwordRemoval: boolean;
  preserveNegations: boolean;
  stemming: boolean;
}

export interface PreprocessingStages {
  original: string;
  afterCaseFolding: string;
  afterCleaning: string;
  afterNormalization: string;
  afterStopwords: string;
  afterStemming: string;
  tokens: string[];
}

export interface PreprocessingSummary {
  totalRows: number;
  vocabSize: number;
  totalTokens: number;
  avgLength: number;
  fromPreprocess: number;
  fromComment: number;
  topVocab: Array<{ token: string; count: number }>;
}

export interface ProcessedRowPreview {
  id: number;
  originalComment: string;
  datasetPreprocess: string;
  finalText: string;
  tokenCount: number;
  usedSource: 'preprocess' | 'comment';
  sentiment: string;
  aspect: string;
}

export type OptimizerName = 'adam' | 'rmsprop' | 'sgd' | 'adamax';

export type TrainingSpeedPreset = 'super_fast' | 'faster' | 'standard' | 'custom';

export type TrainingStopReason = 'completed' | 'early_stopped' | 'manual_stopped';

export interface LstmConfig {
  speedPreset?: TrainingSpeedPreset;
  maxWords: number;
  maxSeqLen: number;
  embeddingDim: number;
  lstmUnits: number;
  dropout: number;
  learningRate: number;
  optimizer: OptimizerName;
  batchSize: number;
  epochs: number;
  testSplit: number;
  validationSplit: number;
  earlyStopping: boolean;
  earlyStoppingMonitor: 'val_loss' | 'val_acc';
  earlyStoppingPatience: number;
  earlyStoppingMinDelta: number;
  restoreBestWeights: boolean;
  useClassWeights: boolean;
  aspectConditioning: 'dual_embedding' | 'prefix_token';
  maxTrainSamples: number; // 0 = gunakan seluruh data siap pakai (Full Dataset)
  splitMode?: '80_10_10' | 'custom';
  randomSeed?: number;
}

export interface EpochMetric {
  epoch: number;
  loss: number;
  acc: number;
  valLoss: number;
  valAcc: number;
  elapsedMs: number;
}

export interface BatchProgress {
  epoch: number;
  totalEpochs: number;
  batch: number;
  totalBatches: number;
  loss: number;
  acc: number;
}

export interface ClassificationPrediction {
  id: number;
  review: string;
  processedText: string;
  aspect: string;
  actualSentiment: string;
  predictedSentiment: string;
  confidence: number;
  probabilities?: Record<string, number>;
  isCorrect: boolean;
}

export interface ClassMetrics {
  label: string;
  precision: number;
  recall: number;
  f1Score: number;
  support: number;
}

export interface AspectEvaluation {
  aspect: string;
  totalDatasetCount: number;
  totalTestCount: number;
  datasetSentimentCounts: Record<string, number>;
  actualCounts: Record<string, number>;
  predictedCounts: Record<string, number>;
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  correctCount: number;
  incorrectCount: number;
}

export interface EvaluationReport {
  accuracy: number;
  macroAvg: {
    precision: number;
    recall: number;
    f1Score: number;
    support: number;
  };
  weightedAvg: {
    precision: number;
    recall: number;
    f1Score: number;
    support: number;
  };
  perClass: ClassMetrics[];
  labels: string[];
  confusionMatrix: number[][];
  totalSamples: number;
  correctCount: number;
  incorrectCount: number;
  actualTestCounts: Record<string, number>;
  predictedTestCounts: Record<string, number>;
  aspectEvaluations: AspectEvaluation[];
  previewPredictions: ClassificationPrediction[];
}

export interface SerializedTfModel {
  modelTopology: unknown;
  weightSpecs: unknown[];
  weightData: ArrayBuffer;
}

export interface TrainedModelArtifact {
  modelName?: string;
  datasetId?: string | null;
  datasetVersion?: number;
  datasetName?: string;
  datasetDeletedAt?: string | null;
  config: LstmConfig;
  preprocessingConfig: PreprocessingConfig;
  vocabulary: Record<string, number>;
  vocabSize: number;
  aspectVocab: Record<string, number>;
  labels: string[];
  aspects: string[];
  history: EpochMetric[];
  trainingDurationMs: number;
  trainSize: number;
  valSize: number;
  testSize: number;
  trainedAt: string;
  earlyStoppedEpoch?: number;
  bestEpoch?: number;
  lastEpoch?: number;
  bestValMetric?: number;
  stopReason?: TrainingStopReason;
  stopReasonMessage?: string;
  backendUsed?: string;
  evaluation: EvaluationReport;
}

export interface PreviewTestMetaItem {
  id: number;
  review: string;
  processedText: string;
  aspect: string;
  actualSentiment: string;
}

export interface PreparedTrainingPayload {
  labels: string[];
  aspects: string[];
  vocabulary: Record<string, number>;
  vocabSize: number;
  aspectVocab: Record<string, number>;
  trainSize: number;
  valSize: number;
  testSize: number;
  maxSeqLen: number;
  trainSeqFlat: Int32Array;
  trainAspectIds: Int32Array;
  trainLabelIds: Int32Array;
  valSeqFlat: Int32Array;
  valAspectIds: Int32Array;
  valLabelIds: Int32Array;
  testSeqFlat: Int32Array;
  testAspectIds: Int32Array;
  testLabelIds: Int32Array;
  previewTestMeta: PreviewTestMetaItem[];
  datasetAspectBase: Array<{
    aspect: string;
    totalDatasetCount: number;
    datasetSentimentCounts: Record<string, number>;
  }>;
}

export type NavSection =
  | 'overview'
  | 'dataset'
  | 'preprocessing'
  | 'modeling'
  | 'evaluation'
  | 'aspect-analysis'
  | 'results'
  | 'simulation';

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

export interface CompletedTrainingResult {
  jobId: string;
  modelId: string | null;
  artifact: TrainedModelArtifact;
  splitSummary: TrainingSplitSummary;
  hasWeights: boolean;
  predictions?: ClassificationPrediction[];
  predictionsStoragePath?: string | null;
}
