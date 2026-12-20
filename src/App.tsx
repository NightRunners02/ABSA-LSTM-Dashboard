import React, { Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type * as tf from '@tensorflow/tfjs';
import {
  LayoutDashboard,
  Database,
  SlidersHorizontal,
  Cpu,
  BarChart3,
  Layers,
  Table2,
  Menu,
  X,
  Upload,
  Sun,
  Moon,
  RotateCcw,
  RefreshCw,
  Search,
  AlertTriangle,
  FileSpreadsheet,
  CheckCircle2,
  Trash2,
  Info,
} from 'lucide-react';
import { useTheme } from './context/ThemeContext';
import {
  BatchProgress,
  ColumnMapping,
  DatasetValidationReport,
  EpochMetric,
  LstmConfig,
  NavSection,
  OverviewSummary,
  PreprocessingConfig,
  PreprocessingSummary,
  RawCsvMeta,
  ReviewRecord,
  SerializedTfModel,
  TrainedModelArtifact,
  TrainingBackendCapabilities,
  TrainingJobSnapshot,
} from './types/absa';
import { dataWorkerClient } from './utils/workerClient';
import { trainWorkerClient } from './utils/trainWorkerClient';
import { deserializeTfModel, predictSingleReview } from './utils/absaModel';
import { formatBytes, formatNumber, formatPercent } from './utils/formatters';
import { buildPresetLstmConfig } from './utils/trainingPresets';
import {
  cancelBackendTrainingJob,
  fetchBackendTrainingResult,
  fetchTrainingCapabilities,
  getBackendTrainingJob,
  listBackendTrainingJobs,
  predictWithBackendJob,
  resumeBackendTrainingJob,
  startBackendTrainingJob,
  TrainingApiError,
} from './utils/trainingApi';
import { ErrorBoundary } from './components/ErrorBoundary';
import { OverviewDashboard } from './components/OverviewDashboard';
import { isSupabaseConfigured } from './utils/supabaseClient';
import {
  AbsaDatasetRowsStats,
  checkDatasetDuplicateByName,
  checkModelNameExistsInSupabase,
  DatasetDeletionStageError,
  DatasetDependencyInfo,
  deleteDatasetFromSupabase,
  deleteSavedModelFromSupabase,
  downloadActiveDatasetCsv,
  DUPLICATE_DATASET_MESSAGE,
  DuplicateDatasetError,
  fetchAbsaDatasetRowsStats,
  fetchAllSupabaseDatasets,
  fetchSavedModelsFromSupabase,
  inspectDatasetDependencies,
  loadDatasetFromSupabase,
  loadSavedModelFromSupabase,
  SavedModelSummary,
  saveDatasetToSupabase,
  saveTrainedModelToSupabase,
  subscribeToSupabaseDashboardChanges,
  SupabaseDatasetItem,
  SupabaseSyncStatus,
  SupabaseTrainingSaveStatus,
  syncActiveDatasetRowsToSupabase,
} from './utils/supabaseSync';

const loadDatasetView = () =>
  import('./components/DatasetView').then((m) => ({ default: m.DatasetView }));
const loadPreprocessingView = () =>
  import('./components/PreprocessingView').then((m) => ({ default: m.PreprocessingView }));
const loadModelingView = () =>
  import('./components/ModelingView').then((m) => ({ default: m.ModelingView }));
const loadEvaluationView = () =>
  import('./components/EvaluationView').then((m) => ({ default: m.EvaluationView }));
const loadAspectAnalysisView = () =>
  import('./components/AspectAnalysisView').then((m) => ({ default: m.AspectAnalysisView }));
const loadResultsTableView = () =>
  import('./components/ResultsTableView').then((m) => ({ default: m.ResultsTableView }));

const DatasetView = React.lazy(loadDatasetView);
const PreprocessingView = React.lazy(loadPreprocessingView);
const ModelingView = React.lazy(loadModelingView);
const EvaluationView = React.lazy(loadEvaluationView);
const AspectAnalysisView = React.lazy(loadAspectAnalysisView);
const ResultsTableView = React.lazy(loadResultsTableView);

const VIEW_PRELOADERS: Partial<Record<NavSection, () => Promise<unknown>>> = {
  overview: () => Promise.resolve(),
  dataset: loadDatasetView,
  preprocessing: loadPreprocessingView,
  modeling: loadModelingView,
  evaluation: loadEvaluationView,
  'aspect-analysis': loadAspectAnalysisView,
  results: loadResultsTableView,
};

function preloadView(section: NavSection): void {
  VIEW_PRELOADERS[section]?.().catch(() => {});
}

const ViewLoadingFallback: React.FC = () => (
  <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-8 flex items-center justify-center min-h-[240px]">
    <div className="flex items-center gap-3 text-xs text-slate-500 dark:text-slate-400">
      <div className="w-4 h-4 rounded-full border-2 border-blue-500 border-t-transparent animate-spin" />
      <span>Memuat tampilan...</span>
    </div>
  </div>
);

const EMPTY_STRINGS: string[] = [];

const NAV_ITEMS: Array<{
  id: NavSection;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: 'overview', label: 'Dashboard Utama', icon: LayoutDashboard },
  { id: 'dataset', label: 'Dataset Management', icon: Database },
  { id: 'preprocessing', label: 'Text Preprocessing', icon: SlidersHorizontal },
  { id: 'modeling', label: 'Pemodelan & Training', icon: Cpu },
  { id: 'evaluation', label: 'Evaluasi Model', icon: BarChart3 },
  { id: 'aspect-analysis', label: 'Analisis Aspek', icon: Layers },
  { id: 'results', label: 'Hasil Klasifikasi', icon: Table2 },
];

const DEFAULT_PREPROCESSING: PreprocessingConfig = {
  inputSource: 'prefer_preprocess',
  caseFolding: true,
  cleaning: true,
  removeNumbers: true,
  normalization: true,
  stopwordRemoval: true,
  preserveNegations: true,
  stemming: false,
};

const DEFAULT_LSTM_CONFIG: LstmConfig = buildPresetLstmConfig('faster', 0);

interface MainViewportProps {
  activeNav: NavSection;
  overviewSummary: OverviewSummary | null;
  datasetReport: DatasetValidationReport | null;
  preprocessingSummary: PreprocessingSummary | null;
  preprocessingConfig: PreprocessingConfig;
  csvMeta: RawCsvMeta | null;
  mapping: ColumnMapping;
  delimiterMode: 'auto' | ',' | ';' | '\t';
  isParsingCsv: boolean;
  isUpdatingPreprocess: boolean;
  loadingPhase: string;
  loadingProgress: number;
  parseError: string | null;
  initialPreviewRows: ReviewRecord[];
  lstmConfig: LstmConfig;
  isTraining: boolean;
  trainingPhase: string;
  batchProgress: BatchProgress | null;
  liveHistory: EpochMetric[];
  elapsedMs: number;
  trainError: string | null;
  trainedArtifact: TrainedModelArtifact | null;
  predictionsVersion: number;
  predictionsSource: 'worker' | 'database' | 'storage' | 'preview' | null;
  hasLiveTfModel: boolean;
  trainingRuns: TrainedModelArtifact[];
  supabaseSync: SupabaseSyncStatus;
  activeSupabaseDataset: SupabaseDatasetItem | null;
  dbRowStats: AbsaDatasetRowsStats | null;
  isSyncingDbRows: boolean;
  hasUnsavedDatasetChanges: boolean;
  isDownloadingCsv: boolean;
  supabaseSaveStatus: SupabaseTrainingSaveStatus;
  savedSupabaseModels: SavedModelSummary[];
  activeLoadedModelId: string | null;
  isLoadingSavedModel: boolean;
  modelWarningMessage: string | null;
  modelDatasetMismatch: {
    modelName: string;
    modelDatasetName: string;
    modelDatasetVersion: number;
    activeDatasetName: string;
    activeDatasetVersion: number;
    sourceDatasetAvailable: boolean;
    isDeletedSource: boolean;
  } | null;
  onSelectModelSourceDataset: () => void;
  onDismissModelWarning: () => void;
  onNavigate: (section: NavSection) => void;
  onUploadFile: (file: File, delim: 'auto' | ',' | ';' | '\t') => void;
  onChangeDelimiter: (delim: 'auto' | ',' | ';' | '\t') => void;
  onUpdateMapping: (nextMap: ColumnMapping) => void;
  onCleanMissingRows: () => void;
  onCleanDuplicates: () => void;
  onExcludeLabels: (labelsToExclude: string[]) => void;
  onResetDataset: () => void;
  onSaveDatasetToSupabase: () => void;
  onSyncDbRowsToSupabase: () => void;
  onDownloadCsv: () => void;
  onUpdatePreprocessing: (nextConfig: PreprocessingConfig) => void;
  onUpdateLstmConfig: (config: LstmConfig) => void;
  onStartTraining: () => void;
  onStopTraining: () => void;
  onSaveModelToSupabase: (modelName: string) => void;
  onLoadSavedModel: (summary: SavedModelSummary) => void;
  onDeleteSavedModel: (summary: SavedModelSummary) => void;
  deletingModelId: string | null;
  onRefreshSavedModels: () => void;
  onPredictSingleReview: (
    reviewText: string,
    aspect: string
  ) => Promise<{
    predictedSentiment: string;
    confidence: number;
    probabilities: Record<string, number>;
    processedText: string;
    tokens: string[];
  }>;
  goToOverview: () => void;
  goToDataset: () => void;
  goToPreprocessing: () => void;
  goToModeling: () => void;
  goToEvaluation: () => void;
  backendCapabilities: TrainingBackendCapabilities | null;
  activeBackendJob: TrainingJobSnapshot | null;
  recentBackendJobs: TrainingJobSnapshot[];
  onResumeBackendJob: (jobId: string) => void;
  onReconnectBackendJob: (job: TrainingJobSnapshot) => void;
  onRefreshBackendJobs: () => void;
}

const MainViewport: React.FC<MainViewportProps> = React.memo(({
  activeNav,
  overviewSummary,
  datasetReport,
  preprocessingSummary,
  preprocessingConfig,
  csvMeta,
  mapping,
  delimiterMode,
  isParsingCsv,
  isUpdatingPreprocess,
  loadingPhase,
  loadingProgress,
  parseError,
  initialPreviewRows,
  lstmConfig,
  isTraining,
  trainingPhase,
  batchProgress,
  liveHistory,
  elapsedMs,
  trainError,
  trainedArtifact,
  predictionsVersion,
  predictionsSource,
  hasLiveTfModel,
  trainingRuns,
  supabaseSync,
  activeSupabaseDataset,
  dbRowStats,
  isSyncingDbRows,
  hasUnsavedDatasetChanges,
  isDownloadingCsv,
  supabaseSaveStatus,
  savedSupabaseModels,
  activeLoadedModelId,
  isLoadingSavedModel,
  modelWarningMessage,
  modelDatasetMismatch,
  onSelectModelSourceDataset,
  onDismissModelWarning,
  onNavigate,
  onUploadFile,
  onChangeDelimiter,
  onUpdateMapping,
  onCleanMissingRows,
  onCleanDuplicates,
  onExcludeLabels,
  onResetDataset,
  onSaveDatasetToSupabase,
  onSyncDbRowsToSupabase,
  onDownloadCsv,
  onUpdatePreprocessing,
  onUpdateLstmConfig,
  onStartTraining,
  onStopTraining,
  onSaveModelToSupabase,
  onLoadSavedModel,
  onDeleteSavedModel,
  deletingModelId,
  onRefreshSavedModels,
  onPredictSingleReview,
  goToOverview,
  goToDataset,
  goToPreprocessing,
  goToModeling,
  goToEvaluation,
  backendCapabilities,
  activeBackendJob,
  recentBackendJobs,
  onResumeBackendJob,
  onReconnectBackendJob,
  onRefreshBackendJobs,
}) => {
  const totalRowsCount = datasetReport?.totalRows ?? 0;
  const uniqueSentiments = datasetReport?.uniqueSentiments ?? EMPTY_STRINGS;
  const uniqueAspects = datasetReport?.uniqueAspects ?? EMPTY_STRINGS;

  return (
    <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1440px] w-full mx-auto [contain:layout_style]">
      {activeNav !== 'modeling' && modelWarningMessage && (
        <div className="mb-5 bg-amber-50 dark:bg-amber-950/30 border border-amber-300 dark:border-amber-800/70 rounded-xl px-4 py-3 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-xs text-amber-800 dark:text-amber-300">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0 text-amber-600 dark:text-amber-400" />
            <span>{modelWarningMessage}</span>
          </div>
          <button
            type="button"
            onClick={onDismissModelWarning}
            className="text-xs font-medium underline shrink-0 self-end sm:self-center"
          >
            Tutup
          </button>
        </div>
      )}

      {activeNav !== 'modeling' && modelDatasetMismatch && (
        <div className="mb-5 bg-blue-50 dark:bg-blue-950/30 border border-blue-200 dark:border-blue-800/70 rounded-xl px-4 py-3 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-xs text-blue-800 dark:text-blue-200">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0 text-blue-600 dark:text-blue-400" />
            <span>
              Model aktif (<span className="font-mono">{modelDatasetMismatch.modelName}</span>) berasal dari{' '}
              <span className="font-mono">{modelDatasetMismatch.modelDatasetName}</span> (v
              {modelDatasetMismatch.modelDatasetVersion}), berbeda dengan dataset aktif ({modelDatasetMismatch.activeDatasetName}).
            </span>
          </div>
          {modelDatasetMismatch.sourceDatasetAvailable && (
            <button
              type="button"
              onClick={onSelectModelSourceDataset}
              className="px-3 py-1 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-[11px] font-medium whitespace-nowrap shrink-0 self-end sm:self-center"
            >
              Muat Dataset Sumber Model
            </button>
          )}
        </div>
      )}

      <ErrorBoundary onReset={goToOverview}>
        <Suspense fallback={<ViewLoadingFallback />}>
          {activeNav === 'overview' && (
            <OverviewDashboard
              overview={overviewSummary}
              report={datasetReport}
              artifact={trainedArtifact}
              onNavigate={onNavigate}
            />
          )}

          {activeNav === 'dataset' && (
            <DatasetView
              meta={csvMeta}
              report={datasetReport}
              mapping={mapping}
              delimiterMode={delimiterMode}
              isLoading={isParsingCsv}
              loadingPhase={loadingPhase}
              loadingProgress={loadingProgress}
              parseError={parseError}
              initialPreviewRows={initialPreviewRows}
              supabaseSync={supabaseSync}
              activeSupabaseDataset={activeSupabaseDataset}
              dbRowStats={dbRowStats}
              isSyncingDbRows={isSyncingDbRows}
              hasUnsavedDatasetChanges={hasUnsavedDatasetChanges}
              isDownloadingCsv={isDownloadingCsv}
              onUploadFile={onUploadFile}
              onChangeDelimiter={onChangeDelimiter}
              onUpdateMapping={onUpdateMapping}
              onCleanMissingRows={onCleanMissingRows}
              onCleanDuplicates={onCleanDuplicates}
              onExcludeLabels={onExcludeLabels}
              onResetDataset={onResetDataset}
              onSaveDatasetToSupabase={onSaveDatasetToSupabase}
              onSyncDbRowsToSupabase={onSyncDbRowsToSupabase}
              onDownloadCsv={onDownloadCsv}
              onProceedToPreprocessing={goToPreprocessing}
            />
          )}

          {activeNav === 'preprocessing' && (
            <PreprocessingView
              totalDatasetRows={totalRowsCount}
              summary={preprocessingSummary}
              config={preprocessingConfig}
              isBusy={isUpdatingPreprocess || isParsingCsv}
              onUpdateConfig={onUpdatePreprocessing}
              onGoToDataset={goToDataset}
              onProceedToModeling={goToModeling}
            />
          )}

          {activeNav === 'modeling' && (
            <ModelingView
              totalRowsCount={totalRowsCount}
              validRowsCount={datasetReport?.validRows ?? 0}
              activeDatasetId={activeSupabaseDataset?.id ?? null}
              activeDatasetName={datasetReport?.fileName}
              activeDatasetVersion={activeSupabaseDataset?.currentVersion ?? 1}
              uniqueSentiments={uniqueSentiments}
              uniqueAspects={uniqueAspects}
              config={lstmConfig}
              isTraining={isTraining}
              trainingPhase={trainingPhase}
              batchProgress={batchProgress}
              liveHistory={liveHistory}
              elapsedMs={elapsedMs}
              trainError={trainError}
              trainedArtifact={trainedArtifact}
              hasLiveTfModel={hasLiveTfModel}
              trainingRuns={trainingRuns}
              supabaseSaveStatus={supabaseSaveStatus}
              savedSupabaseModels={savedSupabaseModels}
              activeLoadedModelId={activeLoadedModelId}
              isLoadingSavedModel={isLoadingSavedModel}
              modelWarningMessage={modelWarningMessage}
              modelDatasetMismatch={modelDatasetMismatch}
              onSelectModelSourceDataset={onSelectModelSourceDataset}
              onDismissModelWarning={onDismissModelWarning}
              onUpdateConfig={onUpdateLstmConfig}
              onStartTraining={onStartTraining}
              onStopTraining={onStopTraining}
              onSaveModelToSupabase={onSaveModelToSupabase}
              onLoadSavedModel={onLoadSavedModel}
              onDeleteSavedModel={onDeleteSavedModel}
              deletingModelId={deletingModelId}
              onRefreshSavedModels={onRefreshSavedModels}
              onPredictSingleReview={onPredictSingleReview}
              onGoToDataset={goToDataset}
              onProceedToEvaluation={goToEvaluation}
              backendCapabilities={backendCapabilities}
              activeBackendJob={activeBackendJob}
              recentBackendJobs={recentBackendJobs}
              onResumeBackendJob={onResumeBackendJob}
              onReconnectBackendJob={onReconnectBackendJob}
              onRefreshBackendJobs={onRefreshBackendJobs}
            />
          )}

          {activeNav === 'evaluation' && (
            <EvaluationView
              artifact={trainedArtifact}
              hasDataset={totalRowsCount > 0}
              onGoToDataset={goToDataset}
              onGoToModeling={goToModeling}
            />
          )}

          {activeNav === 'aspect-analysis' && (
            <AspectAnalysisView
              overview={overviewSummary}
              uniqueSentiments={uniqueSentiments}
              uniqueAspects={uniqueAspects}
              artifact={trainedArtifact}
              onGoToDataset={goToDataset}
              onGoToModeling={goToModeling}
            />
          )}

          {activeNav === 'results' && (
            <ResultsTableView
              artifact={trainedArtifact}
              hasDataset={totalRowsCount > 0}
              predictionsVersion={predictionsVersion}
              predictionsSource={predictionsSource}
              onGoToDataset={goToDataset}
              onGoToModeling={goToModeling}
            />
          )}
        </Suspense>
      </ErrorBoundary>
    </main>
  );
});

export default function App() {
  const { isDark, toggleTheme } = useTheme();
  const [activeNav, setActiveNav] = useState<NavSection>('overview');
  const [pendingNav, setPendingNav] = useState<NavSection>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [initialPreviewRows, setInitialPreviewRows] = useState<ReviewRecord[]>([]);

  // Worker-backed lightweight state
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [delimiterMode, setDelimiterMode] = useState<'auto' | ',' | ';' | '\t'>('auto');
  const [csvMeta, setCsvMeta] = useState<RawCsvMeta | null>(null);
  const [mapping, setMapping] = useState<ColumnMapping>({
    comment: 'comment',
    preprocess: 'preprocess',
    sentiment: 'sentiment',
    aspect: 'aspect',
  });
  const [datasetReport, setDatasetReport] = useState<DatasetValidationReport | null>(null);
  const [overviewSummary, setOverviewSummary] = useState<OverviewSummary | null>(null);
  const [preprocessingSummary, setPreprocessingSummary] =
    useState<PreprocessingSummary | null>(null);

  const [isParsingCsv, setIsParsingCsv] = useState(false);
  const [loadingPhase, setLoadingPhase] = useState('');
  const [loadingProgress, setLoadingProgress] = useState(0);
  const [parseError, setParseError] = useState<string | null>(null);
  const [isUpdatingPreprocess, setIsUpdatingPreprocess] = useState(false);

  // Supabase dataset catalog & active linkage
  const [supabaseDatasets, setSupabaseDatasets] = useState<SupabaseDatasetItem[]>([]);
  const [isRefreshingDatasets, setIsRefreshingDatasets] = useState(false);
  const [datasetSearch, setDatasetSearch] = useState('');
  const [activeSupabaseDataset, setActiveSupabaseDataset] =
    useState<SupabaseDatasetItem | null>(null);
  const [dbRowStats, setDbRowStats] = useState<AbsaDatasetRowsStats | null>(null);
  const [isSyncingDbRows, setIsSyncingDbRows] = useState(false);
  const [hasUnsavedDatasetChanges, setHasUnsavedDatasetChanges] = useState(false);
  const [isDownloadingCsv, setIsDownloadingCsv] = useState(false);

  // Preprocessing config
  const [preprocessingConfig, setPreprocessingConfig] =
    useState<PreprocessingConfig>(DEFAULT_PREPROCESSING);

  // LSTM Modeling & Training state
  const [lstmConfig, setLstmConfig] = useState<LstmConfig>(DEFAULT_LSTM_CONFIG);
  const [isTraining, setIsTraining] = useState(false);
  const [trainingPhase, setTrainingPhase] = useState('');
  const [batchProgress, setBatchProgress] = useState<BatchProgress | null>(null);
  const [liveHistory, setLiveHistory] = useState<EpochMetric[]>([]);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [trainError, setTrainError] = useState<string | null>(null);
  const [trainedArtifact, setTrainedArtifact] = useState<TrainedModelArtifact | null>(null);
  const [predictionsVersion, setPredictionsVersion] = useState(0);
  const [predictionsSource, setPredictionsSource] = useState<
    'worker' | 'database' | 'storage' | 'preview' | null
  >(null);
  const [trainingRuns, setTrainingRuns] = useState<TrainedModelArtifact[]>([]);
  const [hasLiveTfModel, setHasLiveTfModel] = useState(false);
  const [backendCapabilities, setBackendCapabilities] = useState<TrainingBackendCapabilities | null>(null);
  const [activeBackendJob, setActiveBackendJob] = useState<TrainingJobSnapshot | null>(null);
  const [recentBackendJobs, setRecentBackendJobs] = useState<TrainingJobSnapshot[]>([]);
  const activeJobPollRef = useRef<number | null>(null);
  const activeBackendJobIdRef = useRef<string | null>(null);
  const completedJobIdsRef = useRef<Set<string>>(new Set());

  const [supabaseSync, setSupabaseSync] = useState<SupabaseSyncStatus>({
    state: 'idle',
    datasetId: null,
    syncedRows: 0,
    totalRows: 0,
    message: '',
  });
  const [supabaseSaveStatus, setSupabaseSaveStatus] = useState<SupabaseTrainingSaveStatus>({
    state: 'idle',
    runId: null,
    message: '',
  });
  const [savedSupabaseModels, setSavedSupabaseModels] = useState<SavedModelSummary[]>([]);
  const [activeLoadedModelId, setActiveLoadedModelId] = useState<string | null>(null);
  const [isLoadingSavedModel, setIsLoadingSavedModel] = useState(false);
  const [modelWarningMessage, setModelWarningMessage] = useState<string | null>(null);

  // Sidebar Hover & Tap Preview + Delete Dataset Confirmation Modal
  const [hoveredDatasetPreview, setHoveredDatasetPreview] = useState<{
    item: SupabaseDatasetItem;
    top: number;
    left: number;
  } | null>(null);
  const [mobilePreviewDatasetId, setMobilePreviewDatasetId] = useState<string | null>(null);
  const [deleteModalState, setDeleteModalState] = useState<{
    item: SupabaseDatasetItem;
    deps: DatasetDependencyInfo | null;
    isLoadingDeps: boolean;
    isDeleting: boolean;
    error: string | null;
    failedStage: 'inspection' | 'storage' | 'database' | 'verification' | null;
  } | null>(null);
  const [deleteNotification, setDeleteNotification] = useState<{
    title: string;
    detail: string;
  } | null>(null);
  const [deleteModelModalState, setDeleteModelModalState] = useState<{
    summary: SavedModelSummary;
    isDeleting: boolean;
    error: string | null;
  } | null>(null);

  // Confirmation & Alert Modals
  const [showResetConfirm, setShowResetConfirm] = useState(false);
  const [duplicateAlertDataset, setDuplicateAlertDataset] =
    useState<SupabaseDatasetItem | null>(null);
  const [showUpdateDatasetConfirm, setShowUpdateDatasetConfirm] = useState(false);
  const [overwriteModelModal, setOverwriteModelModal] = useState<{
    modelName: string;
    existing: SavedModelSummary;
  } | null>(null);

  const quickFileRef = useRef<HTMLInputElement | null>(null);
  const syncAbortRef = useRef<AbortController | null>(null);
  const liveTfModelRef = useRef<tf.LayersModel | null>(null);
  const serializedModelRef = useRef<SerializedTfModel | null>(null);
  const userUploadedManuallyRef = useRef(false);
  const isDeletingDatasetRef = useRef(false);

  const clearTrainingAndModelCache = useCallback(() => {
    if (liveTfModelRef.current) {
      try {
        liveTfModelRef.current.dispose();
      } catch {
        // ignore dispose errors
      }
      liveTfModelRef.current = null;
    }
    serializedModelRef.current = null;
    setHasLiveTfModel(false);
    setTrainedArtifact(null);
    setActiveLoadedModelId(null);
    setLiveHistory([]);
    setBatchProgress(null);
    setTrainError(null);
    setElapsedMs(0);
    setModelWarningMessage(null);
    setSupabaseSaveStatus({ state: 'idle', runId: null, message: '' });
  }, []);

  const applyDatasetLoadedPayload = useCallback(
    (
      res: {
        meta: RawCsvMeta;
        mapping: ColumnMapping;
        report: DatasetValidationReport;
        overview: OverviewSummary;
        preprocessingSummary: PreprocessingSummary;
        initialPreviewRows?: ReviewRecord[];
      },
      matchedSupabaseDataset: SupabaseDatasetItem | null,
      preserveLoadedModel = false
    ) => {
      setCsvMeta(res.meta);
      setMapping(res.mapping);
      setDatasetReport(res.report);
      setOverviewSummary(res.overview);
      setPreprocessingSummary(res.preprocessingSummary);
      setInitialPreviewRows(res.initialPreviewRows ?? []);
      setActiveSupabaseDataset(matchedSupabaseDataset);
      if (!matchedSupabaseDataset) {
        setDbRowStats(null);
      }
      setHasUnsavedDatasetChanges(matchedSupabaseDataset === null);

      setLstmConfig((prev) => {
        if (prev.speedPreset && prev.speedPreset !== 'custom') {
          return buildPresetLstmConfig(prev.speedPreset, res.report.validRows, prev);
        }
        return prev;
      });

      // When switching dataset manually, DO NOT clear an active loaded model from another dataset;
      // dataWorker already wipes predStore/pendingTestPositions to prevent stale cached predictions.
      if (!preserveLoadedModel) {
        setTrainError(null);
      }
    },
    []
  );

  const handleSelectSupabaseDataset = useCallback(
    async (
      item: SupabaseDatasetItem,
      options?: { preserveLoadedModel?: boolean; targetVersion?: number }
    ) => {
      syncAbortRef.current?.abort();
      userUploadedManuallyRef.current = true;
      setUploadedFile(null);
      setIsParsingCsv(true);
      setLoadingPhase(`Memuat dataset "${item.fileName}" dari Supabase...`);
      setLoadingProgress(8);
      setParseError(null);
      setDuplicateAlertDataset(null);
      setHoveredDatasetPreview(null);
      setMobilePreviewDatasetId(null);

      try {
        const res = await loadDatasetFromSupabase(
          item,
          (phase, progress) => {
            setLoadingPhase(phase);
            setLoadingProgress(progress);
          },
          options?.targetVersion
        );
        applyDatasetLoadedPayload(res, item, Boolean(options?.preserveLoadedModel));
        const effectiveVer = options?.targetVersion ?? item.currentVersion;
        const stats = await fetchAbsaDatasetRowsStats(item.id, effectiveVer).catch(() => null);
        setDbRowStats(stats);
        const verifiedRows = stats?.actualRowCount ?? item.rowsSynced ?? res.report.totalRows;
        setSupabaseSync({
          state: 'saved',
          datasetId: item.id,
          syncedRows: verifiedRows,
          totalRows: res.report.totalRows,
          message: `Dataset "${item.fileName}" (v${effectiveVer} · ${formatNumber(res.report.totalRows)} baris) dimuat langsung dari Supabase.`,
        });
        return true;
      } catch (err) {
        setParseError(
          err instanceof Error
            ? err.message
            : `Gagal memuat dataset "${item.fileName}" dari Supabase.`
        );
        return false;
      } finally {
        setIsParsingCsv(false);
        setLoadingPhase('');
        setLoadingProgress(0);
      }
    },
    [applyDatasetLoadedPayload]
  );

  const refreshSupabaseCatalog = useCallback(async () => {
    if (!isSupabaseConfigured) return;
    setIsRefreshingDatasets(true);
    try {
      const [datasets, models] = await Promise.all([
        fetchAllSupabaseDatasets(),
        fetchSavedModelsFromSupabase(),
      ]);
      setSupabaseDatasets(datasets);
      setSavedSupabaseModels(models);
      return { datasets, models };
    } finally {
      setIsRefreshingDatasets(false);
    }
  }, []);

  // Load saved datasets & models from Supabase on boot and auto-load primary saved dataset
  useEffect(() => {
    if (!isSupabaseConfigured) return;
    let cancelled = false;
    refreshSupabaseCatalog()
      .then(async (res) => {
        if (cancelled || !res) return;
        if (res.datasets.length > 0 && !userUploadedManuallyRef.current) {
          const preferred = res.datasets.find((d) => d.validRows > 0) ?? res.datasets[0];
          await handleSelectSupabaseDataset(preferred);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [refreshSupabaseCatalog, handleSelectSupabaseDataset]);

  // Auto-dismiss post-delete success notification after 7 seconds
  useEffect(() => {
    if (!deleteNotification) return;
    const timer = window.setTimeout(() => setDeleteNotification(null), 7000);
    return () => window.clearTimeout(timer);
  }, [deleteNotification]);

  // Supabase Realtime sync for datasets, saved models, and training sessions
  useEffect(() => {
    if (!isSupabaseConfigured) return;
    let debounceTimer: number | null = null;

    const unsubscribe = subscribeToSupabaseDashboardChanges((event) => {
      if (event.eventType === 'DELETE' && event.oldId) {
        if (event.table === 'datasets' || event.table === 'absa_datasets') {
          const oldId = event.oldId;
          setSupabaseDatasets((prev) =>
            prev.filter((d) => d.id !== oldId && d.legacyId !== oldId)
          );
          setSavedSupabaseModels((prev) => prev.filter((m) => m.datasetId !== oldId));
          setTrainingRuns((prev) => prev.filter((r) => r.datasetId !== oldId));

          if (
            activeSupabaseDataset &&
            (activeSupabaseDataset.id === oldId || activeSupabaseDataset.legacyId === oldId)
          ) {
            syncAbortRef.current?.abort();
            void dataWorkerClient.clearDataset().catch(() => {});
            setCsvMeta(null);
            setDatasetReport(null);
            setOverviewSummary(null);
            setPreprocessingSummary(null);
            setInitialPreviewRows([]);
            setActiveSupabaseDataset(null);
            setDbRowStats(null);
            setUploadedFile(null);
            setHasUnsavedDatasetChanges(false);
          }

          if (trainedArtifact?.datasetId === oldId) {
            void dataWorkerClient.clearPredictions().catch(() => {});
            clearTrainingAndModelCache();
          }
        } else if (
          (event.table === 'trained_models' || event.table === 'absa_training_runs') &&
          event.oldId
        ) {
          const deletedModelId = event.oldId;
          setSavedSupabaseModels((prev) => prev.filter((m) => m.id !== deletedModelId));
          if (activeLoadedModelId === deletedModelId) {
            void dataWorkerClient.clearPredictions().catch(() => {});
            clearTrainingAndModelCache();
          }
        }
      }

      if (debounceTimer !== null) {
        window.clearTimeout(debounceTimer);
      }
      debounceTimer = window.setTimeout(() => {
        refreshSupabaseCatalog().catch(() => {});
      }, 350);
    });

    return () => {
      if (debounceTimer !== null) window.clearTimeout(debounceTimer);
      unsubscribe();
    };
  }, [
    activeSupabaseDataset,
    activeLoadedModelId,
    trainedArtifact,
    clearTrainingAndModelCache,
    refreshSupabaseCatalog,
  ]);

  // Preload remaining tab chunks during browser idle time
  useEffect(() => {
    let cancelled = false;
    const prefetchAll = () => {
      if (cancelled) return;
      for (const item of NAV_ITEMS) {
        if (item.id !== 'overview') preloadView(item.id);
      }
    };
    const win = window as Window & {
      requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number;
      cancelIdleCallback?: (id: number) => void;
    };
    if (typeof win.requestIdleCallback === 'function') {
      const idleId = win.requestIdleCallback(prefetchAll, { timeout: 2500 });
      return () => {
        cancelled = true;
        win.cancelIdleCallback?.(idleId);
      };
    }
    const timer = window.setTimeout(prefetchAll, 1200);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, []);

  const handleUploadFile = useCallback(
    async (file: File, delim: 'auto' | ',' | ';' | '\t') => {
      syncAbortRef.current?.abort();
      userUploadedManuallyRef.current = true;
      setUploadedFile(file);
      setIsParsingCsv(true);
      setLoadingPhase('Memulai pembacaan file CSV...');
      setLoadingProgress(2);
      setParseError(null);

      try {
        const [res, duplicate] = await Promise.all([
          dataWorkerClient.parseCsv(file, delim, (phase, progress) => {
            setLoadingPhase(phase);
            setLoadingProgress(progress);
          }),
          checkDatasetDuplicateByName(file.name).catch(() => null),
        ]);

        applyDatasetLoadedPayload(res, null);

        if (duplicate) {
          setDuplicateAlertDataset(duplicate);
          setSupabaseSync({
            state: 'error',
            datasetId: duplicate.id,
            syncedRows: duplicate.rowsSynced,
            totalRows: res.report.totalRows,
            message: DUPLICATE_DATASET_MESSAGE,
          });
        } else {
          setSupabaseSync({
            state: 'idle',
            datasetId: null,
            syncedRows: 0,
            totalRows: res.report.totalRows,
            message: '',
          });
        }
      } catch (err) {
        setParseError(err instanceof Error ? err.message : 'Gagal membaca file CSV.');
      } finally {
        setIsParsingCsv(false);
        setLoadingPhase('');
        setLoadingProgress(0);
      }
    },
    [applyDatasetLoadedPayload]
  );

  const performSaveDatasetToSupabase = useCallback(
    async (mode: 'create' | 'update', targetDataset?: SupabaseDatasetItem | null) => {
      if (!datasetReport || !overviewSummary || !preprocessingSummary) return;

      syncAbortRef.current?.abort();
      const controller = new AbortController();
      syncAbortRef.current = controller;

      setSupabaseSync({
        state: 'syncing',
        datasetId: targetDataset?.id ?? null,
        syncedRows: 0,
        totalRows: datasetReport.totalRows,
        uploadedBytes: 0,
        totalBytes: uploadedFile?.size ?? datasetReport.fileSizeBytes,
        uploadPercent: 0,
        message:
          mode === 'update'
            ? `Memperbarui "${datasetReport.fileName}" di Supabase...`
            : `Mengunggah ${datasetReport.fileName} (${formatBytes(uploadedFile?.size ?? datasetReport.fileSizeBytes)}) ke Supabase Storage...`,
      });

      try {
        const { dataset, syncedRows } = await saveDatasetToSupabase({
          mode,
          existingDataset: targetDataset,
          report: datasetReport,
          overview: overviewSummary,
          preprocessingSummary,
          columnMapping: mapping,
          previewRows: initialPreviewRows,
          rawFile: uploadedFile,
          changeNote:
            mode === 'update'
              ? `Pembaruan dataset (${formatNumber(datasetReport.totalRows)} baris)`
              : 'Unggahan awal dataset CSV',
          signal: controller.signal,
          onUploadProgress: (progress) => {
            if (controller.signal.aborted) return;
            setSupabaseSync((prev) => ({
              ...prev,
              state: 'syncing',
              uploadedBytes: progress.uploadedBytes,
              totalBytes: progress.totalBytes,
              uploadPercent: progress.percent,
              message: progress.phase,
            }));
          },
          onProgress: (synced, total) => {
            if (controller.signal.aborted) return;
            setSupabaseSync((prev) => ({
              ...prev,
              state: synced >= total ? 'saved' : 'syncing',
              syncedRows: synced,
              totalRows: total,
              uploadedBytes: undefined,
              totalBytes: undefined,
              uploadPercent:
                total > 0 ? Math.min(100, Math.round((synced / total) * 100)) : prev.uploadPercent,
              message:
                synced >= total
                  ? `Dataset "${datasetReport.fileName}" (${formatNumber(total)} baris) tersimpan di Supabase.`
                  : `Menyinkronkan absa_dataset_rows (${formatNumber(synced)} / ${formatNumber(total)} baris)...`,
            }));
          },
        });

        if (controller.signal.aborted) return;
        setActiveSupabaseDataset(dataset);
        setHasUnsavedDatasetChanges(false);
        setDuplicateAlertDataset(null);
        setShowUpdateDatasetConfirm(false);
        const stats = await fetchAbsaDatasetRowsStats(dataset.id, dataset.currentVersion).catch(
          () => null
        );
        setDbRowStats(stats);
        setSupabaseSync({
          state: 'saved',
          datasetId: dataset.id,
          syncedRows,
          totalRows: datasetReport.totalRows,
          uploadedBytes: dataset.fileSizeBytes,
          totalBytes: dataset.fileSizeBytes,
          uploadPercent: 100,
          message: `Dataset "${dataset.fileName}" (v${dataset.currentVersion} · ${formatNumber(syncedRows)} baris) berhasil disimpan & terverifikasi di Supabase.`,
        });
        await refreshSupabaseCatalog();
      } catch (err) {
        if (controller.signal.aborted) return;
        if (err instanceof DuplicateDatasetError) {
          setDuplicateAlertDataset(err.existingDataset);
          setSupabaseSync({
            state: 'error',
            datasetId: err.existingDataset.id,
            syncedRows: err.existingDataset.rowsSynced,
            totalRows: datasetReport.totalRows,
            message: DUPLICATE_DATASET_MESSAGE,
          });
          return;
        }
        refreshSupabaseCatalog().catch(() => {});
        setSupabaseSync({
          state: 'error',
          datasetId: targetDataset?.id ?? null,
          syncedRows: 0,
          totalRows: datasetReport.totalRows,
          message:
            err instanceof Error
              ? `Gagal menyimpan dataset ke Supabase: ${err.message}`
              : 'Gagal menyimpan dataset ke Supabase.',
        });
      }
    },
    [
      datasetReport,
      overviewSummary,
      preprocessingSummary,
      mapping,
      initialPreviewRows,
      uploadedFile,
      refreshSupabaseCatalog,
    ]
  );

  const handleSaveDatasetClick = useCallback(async () => {
    if (!datasetReport || !isSupabaseConfigured) return;

    // If active dataset already belongs to Supabase -> confirm update (creates version)
    if (activeSupabaseDataset) {
      setShowUpdateDatasetConfirm(true);
      return;
    }

    // Check backend duplicate before creating
    const duplicate = await checkDatasetDuplicateByName(datasetReport.fileName).catch(
      () => null
    );
    if (duplicate) {
      setDuplicateAlertDataset(duplicate);
      setSupabaseSync({
        state: 'error',
        datasetId: duplicate.id,
        syncedRows: duplicate.rowsSynced,
        totalRows: datasetReport.totalRows,
        message: DUPLICATE_DATASET_MESSAGE,
      });
      return;
    }

    await performSaveDatasetToSupabase('create', null);
  }, [datasetReport, activeSupabaseDataset, performSaveDatasetToSupabase]);

  const handleSyncDbRowsToSupabase = useCallback(async () => {
    if (!activeSupabaseDataset || !datasetReport || isSyncingDbRows || isParsingCsv) return;

    syncAbortRef.current?.abort();
    const controller = new AbortController();
    syncAbortRef.current = controller;

    setIsSyncingDbRows(true);
    const startCount = dbRowStats?.actualRowCount ?? 0;
    setSupabaseSync({
      state: 'syncing',
      datasetId: activeSupabaseDataset.id,
      syncedRows: startCount,
      totalRows: datasetReport.totalRows,
      message:
        startCount > 0
          ? `Melanjutkan sinkronisasi baris absa_dataset_rows dari baris ke-${formatNumber(startCount + 1)}...`
          : `Menyinkronkan ${formatNumber(datasetReport.totalRows)} baris ke absa_dataset_rows (v${activeSupabaseDataset.currentVersion})...`,
    });

    try {
      const { syncedRows, stats } = await syncActiveDatasetRowsToSupabase({
        dataset: activeSupabaseDataset,
        totalRows: datasetReport.totalRows,
        signal: controller.signal,
        onProgress: (synced, total) => {
          if (controller.signal.aborted) return;
          setSupabaseSync({
            state: 'syncing',
            datasetId: activeSupabaseDataset.id,
            syncedRows: synced,
            totalRows: total,
            message: `Menyinkronkan absa_dataset_rows (v${activeSupabaseDataset.currentVersion}): ${formatNumber(synced)} / ${formatNumber(total)} baris...`,
          });
        },
      });

      if (controller.signal.aborted) return;
      if (stats) setDbRowStats(stats);
      setActiveSupabaseDataset((prev) =>
        prev
          ? {
              ...prev,
              rowsSynced: syncedRows,
              uploadStatus: 'completed',
            }
          : prev
      );
      setSupabaseSync({
        state: 'saved',
        datasetId: activeSupabaseDataset.id,
        syncedRows,
        totalRows: datasetReport.totalRows,
        message: `Seluruh ${formatNumber(syncedRows)} baris berhasil tersinkron & terverifikasi di absa_dataset_rows (v${activeSupabaseDataset.currentVersion}).`,
      });
      refreshSupabaseCatalog().catch(() => {});
    } catch (err) {
      if (controller.signal.aborted) return;
      const latestStats = await fetchAbsaDatasetRowsStats(
        activeSupabaseDataset.id,
        activeSupabaseDataset.currentVersion
      ).catch(() => null);
      if (latestStats) setDbRowStats(latestStats);
      setSupabaseSync({
        state: 'error',
        datasetId: activeSupabaseDataset.id,
        syncedRows: latestStats?.actualRowCount ?? startCount,
        totalRows: datasetReport.totalRows,
        message:
          err instanceof Error
            ? `Sinkronisasi absa_dataset_rows terhenti: ${err.message}`
            : 'Gagal menyinkronkan baris ke absa_dataset_rows.',
      });
    } finally {
      setIsSyncingDbRows(false);
    }
  }, [
    activeSupabaseDataset,
    datasetReport,
    isSyncingDbRows,
    isParsingCsv,
    dbRowStats?.actualRowCount,
    refreshSupabaseCatalog,
  ]);

  const handleDownloadCsv = useCallback(async () => {
    if (!datasetReport || isDownloadingCsv) return;
    setIsDownloadingCsv(true);
    try {
      await downloadActiveDatasetCsv({
        activeDataset: activeSupabaseDataset,
        report: datasetReport,
      });
    } catch (err) {
      setParseError(err instanceof Error ? err.message : 'Gagal mengunduh file CSV.');
    } finally {
      setIsDownloadingCsv(false);
    }
  }, [datasetReport, activeSupabaseDataset, isDownloadingCsv]);

  const handleChangeDelimiter = useCallback(
    async (delim: 'auto' | ',' | ';' | '\t') => {
      setDelimiterMode(delim);
      if (uploadedFile) {
        await handleUploadFile(uploadedFile, delim);
      }
    },
    [uploadedFile, handleUploadFile]
  );

  const handleUpdateMapping = useCallback(async (nextMap: ColumnMapping) => {
    setMapping(nextMap);
    setIsParsingCsv(true);
    setLoadingPhase('Memetakan ulang kolom dataset...');
    try {
      const res = await dataWorkerClient.setMapping(nextMap);
      setDatasetReport(res.report);
      setOverviewSummary(res.overview);
      setPreprocessingSummary(res.preprocessingSummary);
      if (res.initialPreviewRows) setInitialPreviewRows(res.initialPreviewRows);
      setHasUnsavedDatasetChanges(true);
    } catch (err) {
      setParseError(err instanceof Error ? err.message : 'Gagal memperbarui pemetaan kolom.');
    } finally {
      setIsParsingCsv(false);
      setLoadingPhase('');
    }
  }, []);

  const handleCleanMissingRows = useCallback(async () => {
    setIsParsingCsv(true);
    setLoadingPhase('Membersihkan baris tidak lengkap...');
    try {
      const res = await dataWorkerClient.cleanMissing();
      setDatasetReport(res.report);
      setOverviewSummary(res.overview);
      setPreprocessingSummary(res.preprocessingSummary);
      if (res.initialPreviewRows) setInitialPreviewRows(res.initialPreviewRows);
      setHasUnsavedDatasetChanges(true);
    } finally {
      setIsParsingCsv(false);
      setLoadingPhase('');
    }
  }, []);

  const handleCleanDuplicates = useCallback(async () => {
    setIsParsingCsv(true);
    setLoadingPhase('Menghapus baris duplikat...');
    try {
      const res = await dataWorkerClient.cleanDuplicates();
      setDatasetReport(res.report);
      setOverviewSummary(res.overview);
      setPreprocessingSummary(res.preprocessingSummary);
      if (res.initialPreviewRows) setInitialPreviewRows(res.initialPreviewRows);
      setHasUnsavedDatasetChanges(true);
    } finally {
      setIsParsingCsv(false);
      setLoadingPhase('');
    }
  }, []);

  const handleExcludeLabels = useCallback(async (labelsToExclude: string[]) => {
    setIsParsingCsv(true);
    setLoadingPhase('Menghapus label terpilih...');
    try {
      const res = await dataWorkerClient.excludeLabels(labelsToExclude);
      setDatasetReport(res.report);
      setOverviewSummary(res.overview);
      setPreprocessingSummary(res.preprocessingSummary);
      if (res.initialPreviewRows) setInitialPreviewRows(res.initialPreviewRows);
      setHasUnsavedDatasetChanges(true);
    } finally {
      setIsParsingCsv(false);
      setLoadingPhase('');
    }
  }, []);

  const handleResetDataset = useCallback(async () => {
    setIsParsingCsv(true);
    setLoadingPhase('Mengembalikan dataset asli...');
    try {
      const res = await dataWorkerClient.resetDataset();
      setDatasetReport(res.report);
      setOverviewSummary(res.overview);
      setPreprocessingSummary(res.preprocessingSummary);
      if (res.initialPreviewRows) setInitialPreviewRows(res.initialPreviewRows);
      setHasUnsavedDatasetChanges(false);
    } finally {
      setIsParsingCsv(false);
      setLoadingPhase('');
    }
  }, []);

  const handleUpdatePreprocessing = useCallback(
    async (nextConfig: PreprocessingConfig) => {
      setPreprocessingConfig(nextConfig);
      if (!datasetReport) return;
      setIsUpdatingPreprocess(true);
      try {
        const res = await dataWorkerClient.setPreprocessing(nextConfig);
        setPreprocessingSummary(res.preprocessingSummary);
      } catch (err) {
        console.error('Failed to update preprocessing:', err);
      } finally {
        setIsUpdatingPreprocess(false);
      }
    },
    [datasetReport]
  );

  // Header Reset Confirmation Action: restores local settings/session state, NEVER deletes Supabase data
  const handleConfirmDashboardReset = useCallback(async () => {
    setShowResetConfirm(false);
    setPreprocessingConfig(DEFAULT_PREPROCESSING);
    setLstmConfig(DEFAULT_LSTM_CONFIG);
    clearTrainingAndModelCache();
    setDatasetSearch('');
    setParseError(null);
    setActiveNav('overview');
    setPendingNav('overview');

    if (datasetReport) {
      try {
        const res = await dataWorkerClient.resetDataset();
        await dataWorkerClient.setPreprocessing(DEFAULT_PREPROCESSING);
        setDatasetReport(res.report);
        setOverviewSummary(res.overview);
        setInitialPreviewRows(res.initialPreviewRows ?? []);
        setHasUnsavedDatasetChanges(false);
      } catch {
        // ignore if no dataset loaded in worker
      }
    }
  }, [clearTrainingAndModelCache, datasetReport]);

  const stopPollingBackendJob = useCallback(() => {
    if (activeJobPollRef.current !== null) {
      window.clearInterval(activeJobPollRef.current);
      activeJobPollRef.current = null;
    }
  }, []);

  const refreshBackendJobs = useCallback(async () => {
    try {
      const jobs = await listBackendTrainingJobs(15);
      setRecentBackendJobs(jobs);
      return jobs;
    } catch {
      return [];
    }
  }, []);

  const isJobActiveStatus = (status: TrainingJobSnapshot['status']) =>
    status === 'queued' ||
    status === 'loading_data' ||
    status === 'preprocessing' ||
    status === 'training' ||
    status === 'evaluating' ||
    status === 'saving';

  const applyBackendSnapshotToUi = useCallback((job: TrainingJobSnapshot) => {
    setActiveBackendJob(job);
    activeBackendJobIdRef.current = job.jobId;
    setTrainingPhase(job.phaseMessage || 'Memproses di server...');
    setElapsedMs(job.elapsedMs || 0);
    setLiveHistory(job.history || []);
    if (job.status === 'training' && job.totalBatches > 0) {
      setBatchProgress({
        epoch: job.currentEpoch || 1,
        totalEpochs: job.totalEpochs || 1,
        batch: job.currentBatch || 0,
        totalBatches: job.totalBatches,
        loss: job.latestLoss ?? 0,
        acc: job.latestAcc ?? 0,
      });
    } else {
      setBatchProgress(null);
    }
  }, []);

  const pollBackendJob = useCallback(
    (jobId: string) => {
      stopPollingBackendJob();
      setIsTraining(true);
      setTrainError(null);
      activeBackendJobIdRef.current = jobId;

      const tick = async () => {
        try {
          const snap = await getBackendTrainingJob(jobId);
          applyBackendSnapshotToUi(snap);

          if (!isJobActiveStatus(snap.status)) {
            stopPollingBackendJob();
            setIsTraining(false);
            setBatchProgress(null);
            await refreshBackendJobs();

            if (snap.status === 'completed' && !completedJobIdsRef.current.has(jobId)) {
              completedJobIdsRef.current.add(jobId);
              try {
                const res = await fetchBackendTrainingResult(jobId);
                const predsToLoad =
                  Array.isArray(res.predictions) && res.predictions.length > 0
                    ? res.predictions
                    : res.artifact.evaluation?.previewPredictions ?? [];
                if (predsToLoad.length > 0) {
                  await dataWorkerClient.setPredictions(predsToLoad).catch(() => {});
                  setPredictionsVersion((v) => v + 1);
                  setPredictionsSource('database');
                }
                setTrainedArtifact(res.artifact);
                setTrainingRuns((prev) => [res.artifact, ...prev.filter((r) => r.trainedAt !== res.artifact.trainedAt)]);
                setHasLiveTfModel(res.hasWeights);
                if (res.modelId) {
                  setActiveLoadedModelId(res.modelId);
                  setSupabaseSaveStatus({
                    state: 'saved',
                    runId: res.modelId,
                    message: `Model "${res.artifact.modelName || 'ABSA-LSTM'}" & hasil klasifikasi testing selesai dilatih & tersimpan di Supabase.`,
                  });
                  refreshSupabaseCatalog().catch(() => {});
                } else {
                  setSupabaseSaveStatus({
                    state: snap.errorMessage ? 'error' : 'idle',
                    runId: null,
                    message: snap.errorMessage || '',
                  });
                }
              } catch (fetchErr) {
                setTrainError(
                  fetchErr instanceof Error
                    ? `Training selesai, gagal memuat hasil: ${fetchErr.message}`
                    : 'Training selesai, gagal memuat hasil dari server.'
                );
              }
            } else if (snap.status === 'failed') {
              setTrainError(snap.errorMessage || 'Pelatihan di server gagal.');
            }
          }
        } catch (err) {
          // Keep polling on transient network blip
          if (err instanceof TrainingApiError && err.status === 404) {
            stopPollingBackendJob();
            setIsTraining(false);
          }
        }
      };

      void tick();
      activeJobPollRef.current = window.setInterval(() => {
        void tick();
      }, 1000);
    },
    [applyBackendSnapshotToUi, refreshBackendJobs, refreshSupabaseCatalog, stopPollingBackendJob]
  );

  // Load backend capabilities & auto-reconnect to any active job on mount/refresh
  useEffect(() => {
    let mounted = true;
    fetchTrainingCapabilities()
      .then((caps) => {
        if (
          mounted &&
          caps &&
          Array.isArray(caps.availableBackends) &&
          typeof caps.freeMemMb === 'number' &&
          Number.isFinite(caps.freeMemMb) &&
          typeof caps.totalMemMb === 'number' &&
          Number.isFinite(caps.totalMemMb)
        ) {
          setBackendCapabilities(caps);
        }
      })
      .catch(() => {
        // Backend training API optional if running static preview (e.g., Vercel)
      });

    listBackendTrainingJobs(15)
      .then((jobs) => {
        if (!mounted) return;
        setRecentBackendJobs(jobs);
        const running = jobs.find((j) => isJobActiveStatus(j.status));
        if (running) {
          applyBackendSnapshotToUi(running);
          pollBackendJob(running.jobId);
        }
      })
      .catch(() => {});

    return () => {
      mounted = false;
      stopPollingBackendJob();
    };
  }, [applyBackendSnapshotToUi, pollBackendJob, stopPollingBackendJob]);

  const handleResumeBackendJob = useCallback(
    async (jobId: string) => {
      setTrainError(null);
      try {
        const snap = await resumeBackendTrainingJob(jobId);
        applyBackendSnapshotToUi(snap);
        pollBackendJob(snap.jobId);
      } catch (err) {
        setTrainError(
          err instanceof Error ? err.message : 'Gagal melanjutkan job dari checkpoint.'
        );
      }
    },
    [applyBackendSnapshotToUi, pollBackendJob]
  );

  const handleReconnectBackendJob = useCallback(
    async (job: TrainingJobSnapshot) => {
      applyBackendSnapshotToUi(job);
      if (isJobActiveStatus(job.status)) {
        pollBackendJob(job.jobId);
      } else if (job.status === 'completed') {
        try {
          const res = await fetchBackendTrainingResult(job.jobId);
          const predsToLoad =
            Array.isArray(res.predictions) && res.predictions.length > 0
              ? res.predictions
              : res.artifact.evaluation?.previewPredictions ?? [];
          if (predsToLoad.length > 0) {
            await dataWorkerClient.setPredictions(predsToLoad).catch(() => {});
            setPredictionsVersion((v) => v + 1);
            setPredictionsSource(res.predictions?.length ? 'database' : 'preview');
          }
          setTrainedArtifact(res.artifact);
          setHasLiveTfModel(res.hasWeights);
          if (res.modelId) setActiveLoadedModelId(res.modelId);
        } catch (err) {
          setTrainError(
            err instanceof Error ? err.message : 'Hasil job sudah tidak tersedia di server.'
          );
        }
      }
    },
    [applyBackendSnapshotToUi, pollBackendJob]
  );

  const handleStartTraining = useCallback(async () => {
    setTrainError(null);
    setLiveHistory([]);
    setBatchProgress(null);
    setElapsedMs(0);

    // Primary path: Offload ALL training to Backend Server when active dataset is stored in Supabase
    if (activeSupabaseDataset?.id && backendCapabilities) {
      setIsTraining(true);
      setTrainingPhase('Mengirim konfigurasi training ke backend server...');
      try {
        const datasetName =
          datasetReport?.fileName ?? activeSupabaseDataset.fileName ?? 'DF_PeduliLindungi_ABSA.csv';
        const snap = await startBackendTrainingJob({
          datasetId: activeSupabaseDataset.id,
          datasetVersion: activeSupabaseDataset.currentVersion ?? 1,
          datasetName,
          sampleScope: Math.max(0, Math.floor(lstmConfig.maxTrainSamples || 0)),
          randomSeed: lstmConfig.randomSeed ?? 42,
          config: lstmConfig,
          preprocessingConfig,
          preferredBackend: 'auto',
        });
        applyBackendSnapshotToUi(snap);
        pollBackendJob(snap.jobId);
        return;
      } catch (err) {
        if (err instanceof TrainingApiError && err.status === 409 && err.existingJobId) {
          // Duplicate active job — seamlessly attach to existing running job
          if (err.existingJob) applyBackendSnapshotToUi(err.existingJob);
          pollBackendJob(err.existingJobId);
          return;
        }
        setIsTraining(false);
        setTrainError(
          err instanceof Error ? err.message : 'Gagal memulai job training di server.'
        );
        return;
      }
    }

    // Secondary fallback for local-only unsaved CSV files (never recommended for >20k rows)
    setIsTraining(true);
    try {
      setTrainingPhase('Menyiapkan split & mengonversi sequence di Web Worker (dataset lokal)...');
      const prepared = await dataWorkerClient.prepareTrainingData({
        maxWords: lstmConfig.maxWords,
        maxSeqLen: lstmConfig.maxSeqLen,
        testSplit: lstmConfig.testSplit,
        validationSplit: lstmConfig.validationSplit,
        maxTrainSamples: lstmConfig.maxTrainSamples,
      });

      const { artifact, predLabelIds, predConfidences, serializedModel } =
        await trainWorkerClient.trainAndEvaluate({
          prepared,
          config: lstmConfig,
          preprocessingConfig,
          onPhaseChange: (phase) => setTrainingPhase(phase),
          onBatchProgress: (bp) => setBatchProgress(bp),
          onEpochEnd: (metric) => {
            setLiveHistory((prev) => [...prev, metric]);
            setElapsedMs(metric.elapsedMs);
          },
        });

      const datasetName =
        datasetReport?.fileName ?? uploadedFile?.name ?? 'DF_PeduliLindungi_ABSA.csv';
      const enrichedArtifact: TrainedModelArtifact = {
        ...artifact,
        datasetId: activeSupabaseDataset?.id ?? null,
        datasetVersion: activeSupabaseDataset?.currentVersion ?? 1,
        datasetName,
      };

      setTrainingPhase('Menyimpan indeks hasil klasifikasi ke Web Worker...');
      await dataWorkerClient.setPredictionArrays({ predLabelIds, predConfidences });
      setPredictionsVersion((v) => v + 1);
      setPredictionsSource('worker');

      let fullPredictionsForSave = enrichedArtifact.evaluation.previewPredictions ?? [];
      try {
        const extracted = await dataWorkerClient.getAllPredictions(100000);
        if (extracted.rows.length > 0) {
          fullPredictionsForSave = extracted.rows;
        }
      } catch {
        // Fallback to previewPredictions
      }

      if (liveTfModelRef.current) {
        try {
          liveTfModelRef.current.dispose();
        } catch {
          // ignore
        }
        liveTfModelRef.current = null;
      }
      serializedModelRef.current = serializedModel ?? null;
      if (serializedModel) {
        try {
          liveTfModelRef.current = await deserializeTfModel(serializedModel);
          setHasLiveTfModel(true);
        } catch {
          setHasLiveTfModel(false);
        }
      } else {
        setHasLiveTfModel(false);
      }

      setTrainedArtifact(enrichedArtifact);
      setTrainingRuns((prev) => [enrichedArtifact, ...prev]);
      setActiveLoadedModelId(null);

      if (isSupabaseConfigured) {
        const autoName = `ABSA_${datasetName.replace(/\.csv$/i, '')}_${new Date()
          .toISOString()
          .slice(11, 19)
          .replace(/:/g, '')}`;
        setSupabaseSaveStatus({
          state: 'saving',
          runId: null,
          message: 'Menyimpan riwayat training, metrik & hasil klasifikasi ke Supabase...',
        });
        saveTrainedModelToSupabase({
          artifact: enrichedArtifact,
          serializedModel: serializedModel ?? null,
          fullPredictions: fullPredictionsForSave,
          datasetId: activeSupabaseDataset?.id ?? null,
          datasetVersion: activeSupabaseDataset?.currentVersion ?? 1,
          datasetName,
          modelName: autoName,
        })
          .then(({ modelId, summary }) => {
            setActiveLoadedModelId(modelId);
            setTrainedArtifact((prev) => (prev ? { ...prev, modelName: autoName } : prev));
            setSupabaseSaveStatus({
              state: 'saved',
              runId: modelId,
              message: `Model "${autoName}", metrik evaluasi & ${formatNumber(fullPredictionsForSave.length)} hasil klasifikasi tersimpan di Supabase.`,
            });
            setSavedSupabaseModels((prev) => [
              summary,
              ...prev.filter((m) => m.id !== summary.id),
            ]);
          })
          .catch((saveErr) => {
            setSupabaseSaveStatus({
              state: 'error',
              runId: null,
              message:
                saveErr instanceof Error
                  ? `Model selesai dilatih. Gagal simpan ke Supabase: ${saveErr.message}`
                  : 'Model selesai dilatih, tetapi gagal menyimpan ke Supabase.',
            });
          });
      }
    } catch (err) {
      setTrainError(
        err instanceof Error ? err.message : 'Terjadi kesalahan saat melatih model LSTM.'
      );
    } finally {
      setIsTraining(false);
      setBatchProgress(null);
    }
  }, [
    activeSupabaseDataset,
    backendCapabilities,
    lstmConfig,
    preprocessingConfig,
    datasetReport?.fileName,
    uploadedFile?.name,
    applyBackendSnapshotToUi,
    pollBackendJob,
  ]);

  const handleStopTraining = useCallback(() => {
    if (activeBackendJobIdRef.current) {
      const jobId = activeBackendJobIdRef.current;
      setTrainingPhase('Mengirim permintaan penghentian ke backend server...');
      cancelBackendTrainingJob(jobId).catch(() => {});
      return;
    }
    trainWorkerClient.cancelTraining();
    setTrainingPhase('Menghentikan training setelah batch saat ini selesai...');
  }, []);

  const performSaveModel = useCallback(
    async (modelName: string, overwriteId?: string | null) => {
      if (!trainedArtifact || !isSupabaseConfigured) return;
      const datasetName =
        trainedArtifact.datasetName ||
        datasetReport?.fileName ||
        'DF_PeduliLindungi_ABSA.csv';
      setSupabaseSaveStatus({
        state: 'saving',
        runId: null,
        message: `Menyimpan model "${modelName}" ke Supabase...`,
      });
      try {
        let fullPredictions = trainedArtifact.evaluation.previewPredictions ?? [];
        try {
          const extracted = await dataWorkerClient.getAllPredictions(100000);
          if (extracted.rows.length > 0) {
            fullPredictions = extracted.rows;
          }
        } catch {
          // fallback to previewPredictions
        }
        const { modelId, summary } = await saveTrainedModelToSupabase({
          artifact: { ...trainedArtifact, modelName },
          serializedModel: serializedModelRef.current,
          fullPredictions,
          datasetId: trainedArtifact.datasetId ?? activeSupabaseDataset?.id ?? null,
          datasetVersion:
            trainedArtifact.datasetVersion ?? activeSupabaseDataset?.currentVersion ?? 1,
          datasetName,
          modelName,
          overwriteExistingId: overwriteId ?? null,
        });
        setActiveLoadedModelId(modelId);
        setTrainedArtifact((prev) => (prev ? { ...prev, modelName } : prev));
        setSupabaseSaveStatus({
          state: 'saved',
          runId: modelId,
          message: `Model "${modelName}" berhasil disimpan ke Supabase.`,
        });
        await refreshSupabaseCatalog();
        setOverwriteModelModal(null);
        // keep reference usage
        void summary;
      } catch (err) {
        setSupabaseSaveStatus({
          state: 'error',
          runId: null,
          message:
            err instanceof Error
              ? `Gagal menyimpan model: ${err.message}`
              : 'Gagal menyimpan model ke Supabase.',
        });
      }
    },
    [trainedArtifact, datasetReport?.fileName, activeSupabaseDataset, refreshSupabaseCatalog]
  );

  const handleSaveModelClick = useCallback(
    async (modelName: string) => {
      if (!trainedArtifact || !isSupabaseConfigured) return;
      const existing = await checkModelNameExistsInSupabase(modelName).catch(() => null);
      if (existing) {
        setOverwriteModelModal({ modelName, existing });
        return;
      }
      await performSaveModel(modelName, null);
    },
    [trainedArtifact, performSaveModel]
  );

  const handleLoadSavedModel = useCallback(
    async (summary: SavedModelSummary) => {
      setIsLoadingSavedModel(true);
      setTrainError(null);
      setModelWarningMessage(null);

      try {
        const bundle = await loadSavedModelFromSupabase(summary);
        if (liveTfModelRef.current) {
          try {
            liveTfModelRef.current.dispose();
          } catch {
            // ignore
          }
          liveTfModelRef.current = null;
        }

        serializedModelRef.current = bundle.serializedModel;
        if (bundle.serializedModel) {
          liveTfModelRef.current = await deserializeTfModel(bundle.serializedModel);
          setHasLiveTfModel(true);
        } else {
          setHasLiveTfModel(false);
        }

        // Restore exact preprocessing & hyperparameter config stored on the model
        if (bundle.artifact.preprocessingConfig) {
          setPreprocessingConfig(bundle.artifact.preprocessingConfig);
        }
        if (bundle.artifact.config) {
          setLstmConfig(bundle.artifact.config);
        }

        // Restore exact saved test predictions (model_predictions DB -> Storage JSON -> previewPredictions)
        const loadedPredictions =
          Array.isArray(bundle.predictions) && bundle.predictions.length > 0
            ? bundle.predictions
            : bundle.artifact.evaluation?.previewPredictions ?? [];
        const resolvedSource: 'database' | 'storage' | 'preview' =
          bundle.predictionsSource ?? 'preview';

        const evalTotal = Number(
          bundle.artifact.evaluation?.totalSamples ?? bundle.artifact.testSize ?? loadedPredictions.length
        );
        const evalCorrect = Number(bundle.artifact.evaluation?.correctCount ?? 0);
        const evalAccuracy =
          evalTotal > 0
            ? evalCorrect > 0
              ? evalCorrect / evalTotal
              : Number(bundle.artifact.evaluation?.accuracy ?? 0)
            : 0;
        const resolvedCorrect =
          evalCorrect > 0 ? evalCorrect : Math.round(evalTotal * evalAccuracy);
        const sourceLabel =
          resolvedSource === 'database'
            ? 'Supabase DB'
            : resolvedSource === 'storage'
              ? 'Supabase Storage'
              : 'pratinjau model lama';

        // Clear any previous worker prediction cache before loading the model's predictions
        await dataWorkerClient.clearPredictions().catch(() => {});
        if (loadedPredictions.length > 0) {
          await dataWorkerClient.setPredictions(loadedPredictions).catch(() => {});
        }
        setPredictionsVersion((v) => v + 1);
        setPredictionsSource(resolvedSource);

        setTrainedArtifact(bundle.artifact);
        setActiveLoadedModelId(summary.id);
        setLiveHistory(bundle.artifact.history ?? []);

        // Match & auto-select source dataset strictly by dataset_id (and version)
        const freshCatalog = await fetchAllSupabaseDatasets().catch(() => supabaseDatasets);
        if (Array.isArray(freshCatalog)) {
          setSupabaseDatasets(freshCatalog);
        }

        const matchedDataset = summary.datasetId
          ? freshCatalog.find(
              (d) => d.id === summary.datasetId || d.legacyId === summary.datasetId
            )
          : undefined;

        if (!matchedDataset || summary.datasetDeletedAt) {
          // Source dataset is missing or deleted -> keep model's saved classification results loaded!
          setModelWarningMessage(
            `Peringatan: Dataset sumber "${summary.datasetName}" (v${summary.datasetVersion}) yang digunakan saat training model "${summary.modelName}" sudah dihapus atau belum tersedia di Supabase. Metrik & hasil klasifikasi tersimpan model tetap ditampilkan.`
          );
          setSupabaseSaveStatus({
            state: 'saved',
            runId: summary.id,
            message: `Model "${summary.modelName}" dimuat · ${formatNumber(loadedPredictions.length)} dari ${formatNumber(evalTotal)} data uji (${formatNumber(resolvedCorrect)} benar / ${formatPercent(evalAccuracy)}) · sumber: ${sourceLabel}.`,
          });
          return;
        }

        const alreadySameDataset =
          activeSupabaseDataset &&
          (activeSupabaseDataset.id === matchedDataset.id ||
            activeSupabaseDataset.legacyId === matchedDataset.legacyId) &&
          activeSupabaseDataset.currentVersion === summary.datasetVersion;

        if (!alreadySameDataset) {
          const ok = await handleSelectSupabaseDataset(matchedDataset, {
            preserveLoadedModel: true,
            targetVersion: summary.datasetVersion,
          });
          if (!ok) {
            // Re-ensure loaded predictions stay available even if dataset failed to load
            if (loadedPredictions.length > 0) {
              await dataWorkerClient.setPredictions(loadedPredictions).catch(() => {});
              setPredictionsVersion((v) => v + 1);
              setPredictionsSource(resolvedSource);
            }
            setModelWarningMessage(
              `Gagal memuat dataset sumber "${matchedDataset.fileName}" (v${summary.datasetVersion}) untuk model "${summary.modelName}".`
            );
            return;
          }
        }

        // Sync restored preprocessing & saved test predictions to the freshly aligned worker dataset
        if (bundle.artifact.preprocessingConfig) {
          await dataWorkerClient
            .setPreprocessing(bundle.artifact.preprocessingConfig)
            .then((res) => setPreprocessingSummary(res.preprocessingSummary))
            .catch(() => {});
        }
        if (loadedPredictions.length > 0) {
          await dataWorkerClient.setPredictions(loadedPredictions).catch(() => {});
          setPredictionsVersion((v) => v + 1);
          setPredictionsSource(resolvedSource);
        }

        if (matchedDataset.currentVersion !== summary.datasetVersion && !matchedDataset.storagePath) {
          setModelWarningMessage(
            `Catatan: Model "${summary.modelName}" dilatih pada v${summary.datasetVersion}, sedangkan dataset saat ini di v${matchedDataset.currentVersion}.`
          );
        }

        setSupabaseSaveStatus({
          state: 'saved',
          runId: summary.id,
          message: `Model "${summary.modelName}" dimuat · ${formatNumber(loadedPredictions.length)} dari ${formatNumber(evalTotal)} data uji (${formatNumber(resolvedCorrect)} benar / ${formatPercent(evalAccuracy)}) · sumber: ${sourceLabel} · dataset "${matchedDataset.fileName}" (v${summary.datasetVersion}).`,
        });
      } catch (err) {
        setTrainError(
          err instanceof Error
            ? `Gagal memuat model dari Supabase: ${err.message}`
            : 'Gagal memuat model dari Supabase.'
        );
      } finally {
        setIsLoadingSavedModel(false);
      }
    },
    [supabaseDatasets, activeSupabaseDataset, handleSelectSupabaseDataset]
  );

  const handleRequestDeleteDataset = useCallback(
    async (item: SupabaseDatasetItem) => {
      if (isDeletingDatasetRef.current) return;
      setHoveredDatasetPreview(null);
      setDeleteModalState({
        item,
        deps: null,
        isLoadingDeps: true,
        isDeleting: false,
        error: null,
        failedStage: null,
      });

      try {
        const deps = await inspectDatasetDependencies(item);
        const matchingLocalRuns = trainingRuns.filter(
          (r) =>
            r.datasetId &&
            (r.datasetId === item.id || r.datasetId === item.legacyId)
        );
        const matchingCatalogModels = savedSupabaseModels.filter(
          (m) =>
            m.datasetId &&
            (m.datasetId === item.id || m.datasetId === item.legacyId)
        );
        const mergedDeps: DatasetDependencyInfo = {
          ...deps,
          modelsCount: Math.max(
            deps.modelsCount,
            matchingLocalRuns.length,
            matchingCatalogModels.length
          ),
        };
        setDeleteModalState((prev) =>
          prev && prev.item.id === item.id
            ? { ...prev, deps: mergedDeps, isLoadingDeps: false }
            : prev
        );
      } catch (err) {
        const failedStage =
          err instanceof DatasetDeletionStageError ? err.stage : 'inspection';
        setDeleteModalState((prev) =>
          prev && prev.item.id === item.id
            ? {
                ...prev,
                isLoadingDeps: false,
                failedStage,
                error:
                  err instanceof Error
                    ? err.message
                    : 'Gagal memeriksa keterkaitan dataset.',
              }
            : prev
        );
      }
    },
    [trainingRuns, savedSupabaseModels]
  );

  const handleConfirmDeleteDataset = useCallback(async () => {
    if (!deleteModalState || isDeletingDatasetRef.current) return;
    const { item, deps } = deleteModalState;

    isDeletingDatasetRef.current = true;
    setDeleteModalState((prev) =>
      prev ? { ...prev, isDeleting: true, error: null, failedStage: null } : prev
    );

    try {
      const res = await deleteDatasetFromSupabase({
        dataset: item,
        confirmWithModels: true,
      });

      const deletedDatasetIds = new Set(
        [item.id, item.legacyId].filter(Boolean) as string[]
      );
      const affectedModelIdSet = new Set(
        (deps?.affectedModels ?? []).map((m) => m.id).filter(Boolean)
      );

      // Remove deleted dataset and ALL dependent models/runs immediately (other datasets stay untouched)
      setSupabaseDatasets((prev) =>
        prev.filter((d) => d.id !== item.id && (!item.legacyId || d.legacyId !== item.legacyId))
      );
      setMobilePreviewDatasetId((prev) => (prev === item.id ? null : prev));
      setDuplicateAlertDataset((prev) => (prev && prev.id === item.id ? null : prev));
      setSavedSupabaseModels((prev) =>
        prev.filter(
          (m) =>
            !affectedModelIdSet.has(m.id) &&
            (!m.datasetId || !deletedDatasetIds.has(m.datasetId))
        )
      );
      setTrainingRuns((prev) =>
        prev.filter((r) => !r.datasetId || !deletedDatasetIds.has(r.datasetId))
      );

      // Clear active dataset from dashboard & worker if it was the deleted one
      const deletedWasActive =
        activeSupabaseDataset &&
        (activeSupabaseDataset.id === item.id ||
          (item.legacyId && activeSupabaseDataset.legacyId === item.legacyId));

      if (deletedWasActive) {
        syncAbortRef.current?.abort();
        await dataWorkerClient.clearDataset().catch(() => {});
        await dataWorkerClient.clearPredictions().catch(() => {});
        setCsvMeta(null);
        setDatasetReport(null);
        setOverviewSummary(null);
        setPreprocessingSummary(null);
        setInitialPreviewRows([]);
        setActiveSupabaseDataset(null);
        setDbRowStats(null);
        setUploadedFile(null);
        setHasUnsavedDatasetChanges(false);
        setSupabaseSync({
          state: 'idle',
          datasetId: null,
          syncedRows: 0,
          totalRows: 0,
          message: '',
        });
      }

      // If active/loaded model belonged to this deleted dataset, clear it and wipe predictions cache
      const activeModelMatchedInCatalog = activeLoadedModelId
        ? affectedModelIdSet.has(activeLoadedModelId) ||
          savedSupabaseModels.some(
            (m) =>
              m.id === activeLoadedModelId &&
              m.datasetId !== null &&
              deletedDatasetIds.has(m.datasetId)
          )
        : false;
      const activeArtifactBelongedToDeleted = Boolean(
        trainedArtifact?.datasetId && deletedDatasetIds.has(trainedArtifact.datasetId)
      );

      if (activeModelMatchedInCatalog || activeArtifactBelongedToDeleted) {
        await dataWorkerClient.clearPredictions().catch(() => {});
        clearTrainingAndModelCache();
      }

      // Refresh both Sidebar Dataset CSV and Saved Models catalog cleanly from Supabase
      await refreshSupabaseCatalog().catch(() => {});

      setDeleteModalState(null);
      setDeleteNotification({
        title: `Dataset "${res.fileName}" Berhasil Dihapus Permanen`,
        detail: `Dihapus menyeluruh: ${res.deletedModelsCount} model, ${res.deletedSessionsCount} sesi training, ${res.deletedConfigsCount} konfigurasi, dan ${res.removedStorageCount} file Storage Supabase.`,
      });
    } catch (err) {
      const failedStage =
        err instanceof DatasetDeletionStageError ? err.stage : 'database';
      setDeleteModalState((prev) =>
        prev
          ? {
              ...prev,
              isDeleting: false,
              failedStage,
              error:
                err instanceof Error
                  ? err.message
                  : 'Gagal menghapus dataset beserta seluruh data terkait dari Supabase.',
            }
          : prev
      );
    } finally {
      isDeletingDatasetRef.current = false;
    }
  }, [
    deleteModalState,
    activeSupabaseDataset,
    activeLoadedModelId,
    savedSupabaseModels,
    trainedArtifact,
    clearTrainingAndModelCache,
    refreshSupabaseCatalog,
  ]);

  const handleRequestDeleteModel = useCallback((summary: SavedModelSummary) => {
    setDeleteModelModalState({
      summary,
      isDeleting: false,
      error: null,
    });
  }, []);

  const handleConfirmDeleteModel = useCallback(async () => {
    if (!deleteModelModalState) return;
    const { summary } = deleteModelModalState;

    setDeleteModelModalState((prev) =>
      prev ? { ...prev, isDeleting: true, error: null } : prev
    );

    try {
      await deleteSavedModelFromSupabase(summary);

      // Remove ONLY this model/training run; source dataset stays untouched
      setSavedSupabaseModels((prev) => prev.filter((m) => m.id !== summary.id));
      setTrainingRuns((prev) =>
        prev.filter(
          (r) => !(r.modelName === summary.modelName && r.trainedAt === summary.createdAt)
        )
      );

      const isCurrentActiveModel =
        activeLoadedModelId === summary.id ||
        Boolean(
          trainedArtifact &&
            trainedArtifact.modelName === summary.modelName &&
            trainedArtifact.trainedAt === summary.createdAt
        );

      if (isCurrentActiveModel) {
        await dataWorkerClient.clearPredictions().catch(() => {});
        clearTrainingAndModelCache();
      }

      // Sync saved models list cleanly from Supabase
      fetchSavedModelsFromSupabase()
        .then((models) => setSavedSupabaseModels(models))
        .catch(() => {});

      setDeleteModelModalState(null);
    } catch (err) {
      setDeleteModelModalState((prev) =>
        prev
          ? {
              ...prev,
              isDeleting: false,
              error:
                err instanceof Error
                  ? err.message
                  : 'Gagal menghapus model dari Supabase.',
            }
          : prev
      );
    }
  }, [deleteModelModalState, activeLoadedModelId, trainedArtifact, clearTrainingAndModelCache]);

  const modelDatasetMismatch = useMemo(() => {
    if (!trainedArtifact || !datasetReport) return null;
    const artId = trainedArtifact.datasetId ?? null;
    const artName = (trainedArtifact.datasetName || '').trim().toLowerCase();
    const artVer = trainedArtifact.datasetVersion ?? 1;

    const activeId = activeSupabaseDataset?.id ?? null;
    const activeLegacyId = activeSupabaseDataset?.legacyId ?? null;
    const activeName = (activeSupabaseDataset?.fileName || datasetReport.fileName || '')
      .trim()
      .toLowerCase();
    const activeVer = activeSupabaseDataset?.currentVersion ?? 1;

    const idMatches =
      artId !== null &&
      activeSupabaseDataset !== null &&
      (artId === activeId || artId === activeLegacyId);

    const matchesDataset = artId
      ? idMatches
      : Boolean(artName && activeName && artName === activeName);

    const matchesVersion = !matchesDataset || artVer === activeVer;
    if (matchesDataset && matchesVersion) return null;

    const matchedSourceInCatalog = artId
      ? supabaseDatasets.find((d) => d.id === artId || d.legacyId === artId)
      : undefined;

    return {
      modelName: trainedArtifact.modelName || 'ABSA-LSTM',
      modelDatasetName: trainedArtifact.datasetName || 'Dataset Sebelumnya',
      modelDatasetVersion: artVer,
      activeDatasetName: activeSupabaseDataset?.fileName || datasetReport.fileName,
      activeDatasetVersion: activeVer,
      sourceDatasetAvailable: Boolean(matchedSourceInCatalog),
      isDeletedSource:
        Boolean(trainedArtifact.datasetDeletedAt) ||
        (artId !== null && !matchedSourceInCatalog),
    };
  }, [trainedArtifact, datasetReport, activeSupabaseDataset, supabaseDatasets]);

  const handleSelectModelSourceDataset = useCallback(() => {
    if (!trainedArtifact?.datasetId) return;
    const found = supabaseDatasets.find(
      (d) => d.id === trainedArtifact.datasetId || d.legacyId === trainedArtifact.datasetId
    );
    if (!found) {
      setModelWarningMessage(
        `Dataset sumber "${trainedArtifact.datasetName || ''}" sudah dihapus atau tidak tersedia di Supabase.`
      );
      return;
    }
    handleSelectSupabaseDataset(found, {
      preserveLoadedModel: true,
      targetVersion: trainedArtifact.datasetVersion,
    });
  }, [trainedArtifact, supabaseDatasets, handleSelectSupabaseDataset]);

  const handlePredictSingleReview = useCallback(
    async (reviewText: string, aspect: string) => {
      if (liveTfModelRef.current && trainedArtifact) {
        return predictSingleReview({
          model: liveTfModelRef.current,
          artifact: trainedArtifact,
          reviewText,
          aspect,
        });
      }
      if (activeBackendJobIdRef.current) {
        return predictWithBackendJob({
          jobId: activeBackendJobIdRef.current,
          reviewText,
          aspect,
        });
      }
      throw new Error('Bobot model aktif belum tersedia untuk prediksi.');
    },
    [trainedArtifact]
  );

  const filteredSidebarDatasets = useMemo(() => {
    const q = datasetSearch.trim().toLowerCase();
    if (!q) return supabaseDatasets;
    return supabaseDatasets.filter((d) => d.fileName.toLowerCase().includes(q));
  }, [supabaseDatasets, datasetSearch]);

  const activeNavLabel =
    NAV_ITEMS.find((item) => item.id === pendingNav)?.label ?? 'Dashboard';

  const navigateTo = useCallback((section: NavSection) => {
    preloadView(section);
    setMobileMenuOpen(false);
    setPendingNav(section);
    setActiveNav(section);
  }, []);

  const goToOverview = useCallback(() => navigateTo('overview'), [navigateTo]);
  const goToDataset = useCallback(() => navigateTo('dataset'), [navigateTo]);
  const goToPreprocessing = useCallback(() => navigateTo('preprocessing'), [navigateTo]);
  const goToModeling = useCallback(() => navigateTo('modeling'), [navigateTo]);
  const goToEvaluation = useCallback(() => navigateTo('evaluation'), [navigateTo]);

  const totalRowsCount = datasetReport?.totalRows ?? 0;

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-[#0B1120] text-slate-900 dark:text-slate-100 flex">
      {/* Mobile Sidebar Overlay */}
      <div
        className={`fixed inset-0 bg-slate-900/45 dark:bg-black/60 z-40 lg:hidden transition-opacity duration-150 ${
          mobileMenuOpen ? 'opacity-100 pointer-events-auto' : 'opacity-0 pointer-events-none'
        }`}
        aria-hidden={!mobileMenuOpen}
        onClick={() => setMobileMenuOpen(false)}
      />

      {/* Left Sidebar Navigation (280px) */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 w-[280px] bg-white dark:bg-[#0F172A] border-r border-slate-200 dark:border-slate-800/80 flex flex-col will-change-transform transition-transform duration-150 ease-out [contain:layout_style] lg:static lg:translate-x-0 ${
          mobileMenuOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="h-16 px-5 border-b border-slate-200 dark:border-slate-800/80 flex items-center justify-between shrink-0">
          <div className="font-semibold text-sm tracking-tight text-slate-900 dark:text-slate-100 whitespace-nowrap truncate">
            PeduliLindungi ABSA
          </div>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            className="lg:hidden p-1.5 rounded-lg text-slate-500 hover:text-slate-700 dark:text-slate-400 dark:hover:text-slate-200"
            aria-label="Tutup navigasi"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 flex flex-col overflow-y-auto">
          <nav className="px-3 py-3 space-y-1 shrink-0">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = pendingNav === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => navigateTo(item.id)}
                  onMouseEnter={() => preloadView(item.id)}
                  onFocus={() => preloadView(item.id)}
                  className={`w-full flex items-center gap-3 px-3 py-2 rounded-lg text-xs font-medium transition-colors whitespace-nowrap ${
                    isActive
                      ? 'bg-blue-50 dark:bg-blue-600/15 text-blue-600 dark:text-blue-400 border border-blue-200 dark:border-blue-500/30'
                      : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100 hover:bg-slate-100 dark:hover:bg-slate-800/50 border border-transparent'
                  }`}
                >
                  <Icon className="w-4 h-4 shrink-0" />
                  <span className="truncate">{item.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Dedicated Dataset CSV Section (Supabase Saved Catalog) */}
          <div className="px-3 pt-3 pb-4 border-t border-slate-200 dark:border-slate-800/80 flex-1 flex flex-col min-h-[200px]">
            <div className="flex items-center justify-between px-1 mb-2">
              <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-400">
                <FileSpreadsheet className="w-3.5 h-3.5 text-blue-600 dark:text-blue-400" />
                <span>Dataset CSV</span>
                <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                  {supabaseDatasets.length}
                </span>
              </div>
              <button
                type="button"
                disabled={isRefreshingDatasets}
                onClick={() => refreshSupabaseCatalog()}
                title="Refresh daftar dataset dari Supabase"
                aria-label="Refresh daftar dataset"
                className="p-1 rounded-md hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-500 dark:text-slate-400 disabled:opacity-40 transition-colors"
              >
                <RefreshCw
                  className={`w-3.5 h-3.5 ${isRefreshingDatasets ? 'animate-spin text-blue-500' : ''}`}
                />
              </button>
            </div>

            <div className="relative mb-2.5">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={datasetSearch}
                onChange={(e) => setDatasetSearch(e.target.value)}
                placeholder="Cari dataset CSV..."
                className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800 rounded-lg pl-8 pr-2.5 py-1.5 text-[11px] text-slate-800 dark:text-slate-200 placeholder:text-slate-400 focus:outline-none focus:ring-1 focus:ring-blue-500"
              />
            </div>

            <div className="space-y-1.5 overflow-y-auto max-h-64 pr-0.5">
              {filteredSidebarDatasets.length === 0 ? (
                <div className="text-[11px] text-slate-500 dark:text-slate-400 px-2 py-3 text-center border border-dashed border-slate-200 dark:border-slate-800 rounded-lg">
                  {isRefreshingDatasets
                    ? 'Memuat daftar dataset...'
                    : 'Belum ada dataset tersimpan di Supabase.'}
                </div>
              ) : (
                filteredSidebarDatasets.map((item) => {
                  const isActive = activeSupabaseDataset?.id === item.id;
                  const sameLocalName =
                    !isActive &&
                    datasetReport &&
                    datasetReport.fileName.trim().toLowerCase() ===
                      item.fileName.trim().toLowerCase();
                  const linkedToActiveModel =
                    trainedArtifact?.datasetId &&
                    (trainedArtifact.datasetId === item.id ||
                      trainedArtifact.datasetId === item.legacyId);
                  const isMobilePreviewOpen = mobilePreviewDatasetId === item.id;

                  return (
                    <div
                      key={item.id}
                      className={`rounded-lg border transition-colors ${
                        isActive
                          ? 'bg-blue-50 dark:bg-blue-600/15 border-blue-300 dark:border-blue-500/40'
                          : 'bg-slate-50/70 dark:bg-[#0B1120]/70 border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700'
                      }`}
                    >
                      <div className="flex items-stretch">
                        {/* Dataset Selection & Hover/Tap Preview Area (isolated from Delete Icon!) */}
                        <button
                          type="button"
                          disabled={isParsingCsv}
                          onMouseEnter={(e) => {
                            if (
                              typeof window !== 'undefined' &&
                              window.matchMedia('(hover: hover)').matches
                            ) {
                              const rect = e.currentTarget.getBoundingClientRect();
                              setHoveredDatasetPreview({
                                item,
                                top: Math.min(Math.max(12, rect.top - 8), window.innerHeight - 230),
                                left: Math.min(rect.right + 44, window.innerWidth - 310),
                              });
                            }
                          }}
                          onMouseLeave={() => setHoveredDatasetPreview(null)}
                          onClick={() => {
                            const isTouchOnly =
                              typeof window !== 'undefined' &&
                              window.matchMedia('(hover: none)').matches;
                            if (isTouchOnly && mobilePreviewDatasetId !== item.id) {
                              setMobilePreviewDatasetId(item.id);
                              return;
                            }
                            handleSelectSupabaseDataset(item);
                            setMobileMenuOpen(false);
                          }}
                          className="flex-1 min-w-0 text-left p-2.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 rounded-l-lg"
                        >
                          <div className="flex items-center justify-between gap-1.5">
                            <span
                              className={`text-xs font-medium truncate ${
                                isActive
                                  ? 'text-blue-700 dark:text-blue-300'
                                  : 'text-slate-800 dark:text-slate-200'
                              }`}
                              title={item.fileName}
                            >
                              {item.fileName}
                            </span>
                            {isActive && (
                              <span className="shrink-0 text-[10px] font-mono px-1.5 py-0.5 rounded bg-blue-600 text-white">
                                Aktif
                              </span>
                            )}
                          </div>
                          <div className="mt-1 flex items-center justify-between text-[10px] font-mono tabular-nums text-slate-500 dark:text-slate-400">
                            <span>
                              {formatNumber(item.totalRows)} baris · {formatBytes(item.fileSizeBytes)}
                            </span>
                            <span>v{item.currentVersion}</span>
                          </div>
                          <div className="mt-0.5 flex items-center justify-between text-[10px] text-slate-400 dark:text-slate-500">
                            <span>
                              {new Date(item.updatedAt || item.createdAt).toLocaleDateString('id-ID', {
                                day: '2-digit',
                                month: 'short',
                                year: 'numeric',
                              })}
                            </span>
                            {linkedToActiveModel ? (
                              <span className="text-emerald-600 dark:text-emerald-400 font-medium">
                                Dipakai Model
                              </span>
                            ) : sameLocalName ? (
                              <span className="text-amber-600 dark:text-amber-400 font-medium">
                                Tersedia di Supabase
                              </span>
                            ) : null}
                          </div>
                        </button>

                        {/* Action Column: Tap Preview Toggle (mobile) + Visible Delete Icon */}
                        <div
                          className="flex flex-col items-center justify-center border-l border-slate-200/80 dark:border-slate-800/80 px-1 gap-0.5 shrink-0"
                          onMouseEnter={() => setHoveredDatasetPreview(null)}
                        >
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              setHoveredDatasetPreview(null);
                              setMobilePreviewDatasetId((prev) =>
                                prev === item.id ? null : item.id
                              );
                            }}
                            title="Lihat preview info dataset"
                            aria-label={`Preview info dataset ${item.fileName}`}
                            className="lg:hidden p-1.5 rounded text-slate-400 hover:text-blue-600 dark:hover:text-blue-400 transition-colors"
                          >
                            <Info className="w-3.5 h-3.5" />
                          </button>
                          <button
                            type="button"
                            disabled={isParsingCsv || Boolean(deleteModalState?.isDeleting)}
                            onMouseEnter={() => setHoveredDatasetPreview(null)}
                            onClick={(e) => {
                              e.stopPropagation();
                              handleRequestDeleteDataset(item);
                            }}
                            title={`Hapus dataset ${item.fileName}`}
                            aria-label={`Hapus dataset ${item.fileName}`}
                            className="p-1.5 rounded text-slate-400 hover:text-rose-600 dark:hover:text-rose-400 hover:bg-rose-50 dark:hover:bg-rose-950/30 disabled:opacity-40 transition-colors"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </div>

                      {/* Expandable Tap Preview Panel (Mobile / Explicit Info Toggle) */}
                      {isMobilePreviewOpen && (
                        <div className="px-2.5 pb-2.5 pt-2 border-t border-slate-200/80 dark:border-slate-800/80 text-[11px] space-y-1 text-slate-600 dark:text-slate-300">
                          <div className="flex justify-between font-mono tabular-nums">
                            <span className="text-slate-400">Baris Valid:</span>
                            <span>
                              {formatNumber(item.validRows)} / {formatNumber(item.totalRows)}
                            </span>
                          </div>
                          <div className="flex justify-between font-mono tabular-nums">
                            <span className="text-slate-400">Ukuran:</span>
                            <span>{formatBytes(item.fileSizeBytes)}</span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-400">Status:</span>
                            <span className="text-emerald-600 dark:text-emerald-400 font-medium">
                              {item.storagePath ? 'Storage + DB' : 'Database'}
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() => {
                              handleSelectSupabaseDataset(item);
                              setMobileMenuOpen(false);
                            }}
                            className="mt-1.5 w-full py-1.5 rounded bg-blue-600 hover:bg-blue-500 text-white text-[11px] font-medium"
                          >
                            Muat Dataset ke Dashboard
                          </button>
                        </div>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </div>

        {/* Quiet Research Summary Footer inside Sidebar */}
        <div className="p-4 border-t border-slate-200 dark:border-slate-800/80 text-xs space-y-1.5 text-slate-500 dark:text-slate-400 shrink-0">
          <div className="font-medium text-slate-700 dark:text-slate-300">Ringkasan Sesi</div>
          <div className="flex justify-between font-mono tabular-nums gap-2">
            <span>Dataset:</span>
            <span className="text-slate-800 dark:text-slate-200 truncate">
              {datasetReport ? `${formatNumber(totalRowsCount)} baris` : 'Kosong'}
            </span>
          </div>
          <div className="flex justify-between font-mono tabular-nums gap-2">
            <span>Model:</span>
            <span className="text-slate-800 dark:text-slate-200 truncate">
              {trainedArtifact ? trainedArtifact.modelName || 'ABSA-LSTM' : '-'}
            </span>
          </div>
          <div className="flex justify-between font-mono tabular-nums">
            <span>Akurasi LSTM:</span>
            <span
              className={
                trainedArtifact
                  ? 'text-emerald-600 dark:text-emerald-400'
                  : 'text-slate-400 dark:text-slate-500'
              }
            >
              {trainedArtifact ? formatPercent(trainedArtifact.evaluation.accuracy, 1) : '-'}
            </span>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Bar */}
        <header className="h-16 px-4 sm:px-6 lg:px-8 border-b border-slate-200 dark:border-slate-800/80 bg-white dark:bg-[#0B1120] sticky top-0 z-30 flex items-center justify-between gap-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-2 rounded-lg border border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
              aria-label="Buka menu"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="flex items-center gap-2 text-xs sm:text-sm min-w-0">
              <span className="text-slate-500 hidden sm:inline whitespace-nowrap">
                Penelitian ABSA-LSTM
              </span>
              <span className="text-slate-300 dark:text-slate-600 hidden sm:inline" aria-hidden="true">
                /
              </span>
              <h1 className="font-semibold text-slate-900 dark:text-slate-100 truncate">
                {activeNavLabel}
              </h1>
            </div>
          </div>

          <div className="flex items-center gap-2 sm:gap-2.5 shrink-0">
            {datasetReport && (
              <div className="hidden md:flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400 font-mono tabular-nums whitespace-nowrap mr-1">
                <span>{formatNumber(totalRowsCount)} ulasan</span>
                <span aria-hidden="true">·</span>
                <span>{datasetReport.uniqueAspects.length} aspek</span>
                {trainedArtifact && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span className="text-emerald-600 dark:text-emerald-400">
                      Acc {formatPercent(trainedArtifact.evaluation.accuracy, 1)}
                    </span>
                  </>
                )}
              </div>
            )}

            {/* Theme Toggle Icon */}
            <button
              type="button"
              onClick={toggleTheme}
              title={isDark ? 'Ganti ke Mode Siang' : 'Ganti ke Mode Malam'}
              aria-label={isDark ? 'Ganti ke Mode Siang' : 'Ganti ke Mode Malam'}
              className="p-2 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#111827] hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-200 transition-colors shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
            >
              {isDark ? (
                <Sun className="w-4 h-4 text-amber-400" />
              ) : (
                <Moon className="w-4 h-4 text-slate-700" />
              )}
            </button>

            {/* Compact Reset Session Icon right next to Theme Toggle */}
            <button
              type="button"
              onClick={() => setShowResetConfirm(true)}
              title="Reset pengaturan sesi dashboard (tidak menghapus data Supabase)"
              aria-label="Reset pengaturan sesi"
              className="p-2 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#111827] hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-600 dark:text-slate-300 transition-colors shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
            >
              <RotateCcw className="w-4 h-4" />
            </button>

            <input
              ref={quickFileRef}
              type="file"
              accept=".csv,text/csv"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = '';
                if (file) {
                  handleUploadFile(file, delimiterMode);
                  navigateTo('dataset');
                }
              }}
            />

            <button
              type="button"
              disabled={isParsingCsv}
              onClick={() => quickFileRef.current?.click()}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white text-xs font-medium transition-colors whitespace-nowrap shrink-0"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>{datasetReport ? 'Unggah CSV Baru' : 'Unggah CSV'}</span>
            </button>
          </div>
        </header>

        <MainViewport
          activeNav={activeNav}
          overviewSummary={overviewSummary}
          datasetReport={datasetReport}
          preprocessingSummary={preprocessingSummary}
          preprocessingConfig={preprocessingConfig}
          csvMeta={csvMeta}
          mapping={mapping}
          delimiterMode={delimiterMode}
          isParsingCsv={isParsingCsv}
          isUpdatingPreprocess={isUpdatingPreprocess}
          loadingPhase={loadingPhase}
          loadingProgress={loadingProgress}
          parseError={parseError}
          initialPreviewRows={initialPreviewRows}
          lstmConfig={lstmConfig}
          isTraining={isTraining}
          trainingPhase={trainingPhase}
          batchProgress={batchProgress}
          liveHistory={liveHistory}
          elapsedMs={elapsedMs}
          trainError={trainError}
          trainedArtifact={trainedArtifact}
          predictionsVersion={predictionsVersion}
          predictionsSource={predictionsSource}
          hasLiveTfModel={hasLiveTfModel}
          trainingRuns={trainingRuns}
          supabaseSync={supabaseSync}
          activeSupabaseDataset={activeSupabaseDataset}
          dbRowStats={dbRowStats}
          isSyncingDbRows={isSyncingDbRows}
          hasUnsavedDatasetChanges={hasUnsavedDatasetChanges}
          isDownloadingCsv={isDownloadingCsv}
          supabaseSaveStatus={supabaseSaveStatus}
          savedSupabaseModels={savedSupabaseModels}
          activeLoadedModelId={activeLoadedModelId}
          isLoadingSavedModel={isLoadingSavedModel}
          modelWarningMessage={modelWarningMessage}
          modelDatasetMismatch={modelDatasetMismatch}
          onSelectModelSourceDataset={handleSelectModelSourceDataset}
          onDismissModelWarning={() => setModelWarningMessage(null)}
          onNavigate={navigateTo}
          onUploadFile={handleUploadFile}
          onChangeDelimiter={handleChangeDelimiter}
          onUpdateMapping={handleUpdateMapping}
          onCleanMissingRows={handleCleanMissingRows}
          onCleanDuplicates={handleCleanDuplicates}
          onExcludeLabels={handleExcludeLabels}
          onResetDataset={handleResetDataset}
          onSaveDatasetToSupabase={handleSaveDatasetClick}
          onSyncDbRowsToSupabase={handleSyncDbRowsToSupabase}
          onDownloadCsv={handleDownloadCsv}
          onUpdatePreprocessing={handleUpdatePreprocessing}
          onUpdateLstmConfig={setLstmConfig}
          onStartTraining={handleStartTraining}
          onStopTraining={handleStopTraining}
          onSaveModelToSupabase={handleSaveModelClick}
          onLoadSavedModel={handleLoadSavedModel}
          onDeleteSavedModel={handleRequestDeleteModel}
          deletingModelId={
            deleteModelModalState?.isDeleting ? deleteModelModalState.summary.id : null
          }
          onRefreshSavedModels={() => {
            refreshSupabaseCatalog().catch(() => {});
          }}
          onPredictSingleReview={handlePredictSingleReview}
          goToOverview={goToOverview}
          goToDataset={goToDataset}
          goToPreprocessing={goToPreprocessing}
          goToModeling={goToModeling}
          goToEvaluation={goToEvaluation}
          backendCapabilities={backendCapabilities}
          activeBackendJob={activeBackendJob}
          recentBackendJobs={recentBackendJobs}
          onResumeBackendJob={handleResumeBackendJob}
          onReconnectBackendJob={handleReconnectBackendJob}
          onRefreshBackendJobs={() => {
            refreshBackendJobs().catch(() => {});
          }}
        />
      </div>

      {/* Floating Desktop Hover Preview Card for Sidebar Dataset CSV */}
      {hoveredDatasetPreview && (
        <div
          style={{
            top: hoveredDatasetPreview.top,
            left: hoveredDatasetPreview.left,
          }}
          className="hidden lg:block fixed z-50 w-72 pointer-events-none bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-700 rounded-xl p-3.5 shadow-xl transition-all duration-150 ease-out"
          role="tooltip"
        >
          <div className="flex items-start justify-between gap-2 pb-2 border-b border-slate-100 dark:border-slate-800">
            <div className="min-w-0">
              <div className="text-xs font-semibold text-slate-900 dark:text-slate-100 truncate">
                {hoveredDatasetPreview.item.fileName}
              </div>
              <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400 mt-0.5">
                Versi v{hoveredDatasetPreview.item.currentVersion}
              </div>
            </div>
            <span
              className={`shrink-0 text-[10px] font-medium ${
                activeSupabaseDataset?.id === hoveredDatasetPreview.item.id
                  ? 'text-blue-600 dark:text-blue-400'
                  : 'text-emerald-600 dark:text-emerald-400'
              }`}
            >
              {activeSupabaseDataset?.id === hoveredDatasetPreview.item.id
                ? 'Aktif'
                : 'Tersimpan'}
            </span>
          </div>

          <div className="mt-2.5 space-y-1.5 text-[11px]">
            <div className="flex justify-between font-mono tabular-nums">
              <span className="text-slate-500 dark:text-slate-400">Jumlah Baris:</span>
              <span className="text-slate-800 dark:text-slate-200">
                {formatNumber(hoveredDatasetPreview.item.totalRows)} ({formatNumber(hoveredDatasetPreview.item.validRows)} valid)
              </span>
            </div>
            <div className="flex justify-between font-mono tabular-nums">
              <span className="text-slate-500 dark:text-slate-400">Ukuran File:</span>
              <span className="text-slate-800 dark:text-slate-200">
                {formatBytes(hoveredDatasetPreview.item.fileSizeBytes)}
              </span>
            </div>
            <div className="flex justify-between font-mono">
              <span className="text-slate-500 dark:text-slate-400">Tanggal Upload:</span>
              <span className="text-slate-800 dark:text-slate-200">
                {new Date(hoveredDatasetPreview.item.createdAt).toLocaleDateString('id-ID', {
                  day: '2-digit',
                  month: 'short',
                  year: 'numeric',
                })}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500 dark:text-slate-400">Status Penyimpanan:</span>
              <span className="text-slate-800 dark:text-slate-200">
                {hoveredDatasetPreview.item.storagePath
                  ? 'Storage CSV + DB'
                  : 'Metadata & Baris DB'}
              </span>
            </div>
            {hoveredDatasetPreview.item.columns.length > 0 && (
              <div className="pt-1 border-t border-slate-100 dark:border-slate-800 text-[10px] font-mono text-slate-500 dark:text-slate-400 truncate">
                Kolom: {hoveredDatasetPreview.item.columns.join(', ')}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Modal 1: Reset Confirmation Dialog */}
      {showResetConfirm && (
        <div
          className="fixed inset-0 z-50 bg-slate-900/50 dark:bg-black/70 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
        >
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl max-w-md w-full p-6 shadow-xl">
            <div className="flex items-start gap-3">
              <div className="p-2 rounded-lg bg-amber-50 dark:bg-amber-950/40 text-amber-600 dark:text-amber-400 shrink-0">
                <RotateCcw className="w-5 h-5" />
              </div>
              <div>
                <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                  Konfirmasi Reset Pengaturan Sesi
                </h3>
                <p className="text-xs text-slate-600 dark:text-slate-400 mt-1.5 leading-relaxed">
                  Tindakan ini akan mengembalikan pengaturan Text Preprocessing, Hyperparameter LSTM, pembersihan lokal, dan tampilan sesi aktif ke kondisi awal. Dataset dan model yang tersimpan di Supabase tidak akan dihapus.
                </p>
              </div>
            </div>
            <div className="mt-5 flex items-center justify-end gap-2.5">
              <button
                type="button"
                onClick={() => setShowResetConfirm(false)}
                className="px-4 py-2 rounded-lg border border-slate-300 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                Batal
              </button>
              <button
                type="button"
                onClick={handleConfirmDashboardReset}
                className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-medium"
              >
                Reset Pengaturan
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Modal 2: Duplicate CSV Alert */}
      {duplicateAlertDataset && (
        <div
          className="fixed inset-0 z-50 bg-slate-900/50 dark:bg-black/70 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
        >
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl max-w-lg w-full p-6 shadow-xl">
            <div className="flex items-start gap-3">
              <div className="p-2 rounded-lg bg-amber-50 dark:bg-amber-950/40 text-amber-600 dark:text-amber-400 shrink-0">
                <AlertTriangle className="w-5 h-5" />
              </div>
              <div className="min-w-0">
                <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                  Dataset Sudah Tersedia di Supabase
                </h3>
                <p className="text-xs font-medium text-amber-700 dark:text-amber-300 mt-1.5 leading-relaxed">
                  {DUPLICATE_DATASET_MESSAGE}
                </p>
                <div className="mt-3 p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800 text-xs space-y-1">
                  <div className="font-semibold text-slate-800 dark:text-slate-200 truncate">
                    {duplicateAlertDataset.fileName}
                  </div>
                  <div className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                    {formatNumber(duplicateAlertDataset.totalRows)} baris ·{' '}
                    {formatBytes(duplicateAlertDataset.fileSizeBytes)} · Versi{' '}
                    {duplicateAlertDataset.currentVersion}
                  </div>
                </div>
              </div>
            </div>

            <div className="mt-5 flex flex-wrap items-center justify-end gap-2.5">
              <button
                type="button"
                onClick={() => setDuplicateAlertDataset(null)}
                className="px-3.5 py-2 rounded-lg border border-slate-300 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                Tutup
              </button>
              <button
                type="button"
                onClick={() => {
                  const target = duplicateAlertDataset;
                  setDuplicateAlertDataset(null);
                  setActiveSupabaseDataset(target);
                  setShowUpdateDatasetConfirm(true);
                }}
                className="px-3.5 py-2 rounded-lg border border-amber-300 dark:border-amber-700/60 bg-amber-50 dark:bg-amber-950/30 text-xs font-medium text-amber-800 dark:text-amber-300 hover:bg-amber-100 dark:hover:bg-amber-950/50"
              >
                Perbarui Dataset Ini
              </button>
              <button
                type="button"
                onClick={() => handleSelectSupabaseDataset(duplicateAlertDataset)}
                className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-medium"
              >
                Buka Dataset Tersimpan
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Modal 3: Confirm Dataset Update (New Version without deleting training/models) */}
      {showUpdateDatasetConfirm && activeSupabaseDataset && (
        <div
          className="fixed inset-0 z-50 bg-slate-900/50 dark:bg-black/70 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
        >
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl max-w-md w-full p-6 shadow-xl">
            <div className="flex items-start gap-3">
              <div className="p-2 rounded-lg bg-blue-50 dark:bg-blue-950/40 text-blue-600 dark:text-blue-400 shrink-0">
                <CheckCircle2 className="w-5 h-5" />
              </div>
              <div>
                <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                  Konfirmasi Pembaruan Dataset
                </h3>
                <p className="text-xs text-slate-600 dark:text-slate-400 mt-1.5 leading-relaxed">
                  Dataset <span className="font-mono font-semibold">{activeSupabaseDataset.fileName}</span> akan diperbarui ke versi{' '}
                  <span className="font-mono">v{activeSupabaseDataset.currentVersion + 1}</span> tanpa membuat duplikasi. Riwayat training dan model LSTM yang sudah tersimpan tetap aman.
                </p>
              </div>
            </div>
            <div className="mt-5 flex items-center justify-end gap-2.5">
              <button
                type="button"
                onClick={() => setShowUpdateDatasetConfirm(false)}
                className="px-4 py-2 rounded-lg border border-slate-300 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                Batal
              </button>
              <button
                type="button"
                onClick={() => performSaveDatasetToSupabase('update', activeSupabaseDataset)}
                className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-medium"
              >
                Konfirmasi & Perbarui
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Modal 4: Confirm Overwrite Existing Model */}
      {overwriteModelModal && (
        <div
          className="fixed inset-0 z-50 bg-slate-900/50 dark:bg-black/70 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
        >
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl max-w-md w-full p-6 shadow-xl">
            <div className="flex items-start gap-3">
              <div className="p-2 rounded-lg bg-amber-50 dark:bg-amber-950/40 text-amber-600 dark:text-amber-400 shrink-0">
                <AlertTriangle className="w-5 h-5" />
              </div>
              <div>
                <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                  Konfirmasi Timpa Model Sebelumnya
                </h3>
                <p className="text-xs text-slate-600 dark:text-slate-400 mt-1.5 leading-relaxed">
                  Model bernama <span className="font-mono font-semibold">{overwriteModelModal.modelName}</span> sudah tersimpan di Supabase (Accuracy{' '}
                  {formatPercent(overwriteModelModal.existing.accuracy)}). Apakah Anda ingin menimpa model tersebut?
                </p>
              </div>
            </div>
            <div className="mt-5 flex items-center justify-end gap-2.5">
              <button
                type="button"
                onClick={() => setOverwriteModelModal(null)}
                className="px-4 py-2 rounded-lg border border-slate-300 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                Batal (Ganti Nama)
              </button>
              <button
                type="button"
                onClick={() =>
                  performSaveModel(
                    overwriteModelModal.modelName,
                    overwriteModelModal.existing.id
                  )
                }
                className="px-4 py-2 rounded-lg bg-amber-600 hover:bg-amber-500 text-white text-xs font-medium"
              >
                Timpa Model
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Modal 5: Confirm Cascade Dataset Deletion (Dataset + Related Models + Training + Storage) */}
      {deleteModalState && (
        <div
          className="fixed inset-0 z-50 bg-slate-900/55 dark:bg-black/75 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
        >
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl max-w-lg w-full p-6 shadow-xl">
            <div className="flex items-start gap-3">
              <div className="p-2 rounded-lg bg-rose-50 dark:bg-rose-950/40 text-rose-600 dark:text-rose-400 shrink-0">
                <Trash2 className="w-5 h-5" />
              </div>
              <div className="min-w-0 flex-1">
                <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                  Hapus Dataset Secara Permanen?
                </h3>
                <p className="text-xs text-slate-600 dark:text-slate-400 mt-1.5 leading-relaxed">
                  Menghapus dataset ini akan menghapus seluruh data terkait, termasuk baris dataset, riwayat training, model LSTM, konfigurasi, metrik evaluasi, dan file penyimpanannya dari Supabase. Tindakan ini tidak dapat dibatalkan.
                </p>

                <div className="mt-3 p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800 text-xs font-mono text-slate-600 dark:text-slate-400 space-y-1">
                  <div className="font-semibold text-slate-900 dark:text-slate-100 truncate">
                    {deleteModalState.item.fileName}
                  </div>
                  <div>
                    {formatNumber(deleteModalState.item.totalRows)} baris ·{' '}
                    {formatBytes(deleteModalState.item.fileSizeBytes)} · Versi v
                    {deleteModalState.item.currentVersion}
                  </div>
                  {deleteModalState.isLoadingDeps && (
                    <div className="text-blue-600 dark:text-blue-400">
                      Memeriksa keterkaitan tabel &amp; file Supabase Storage...
                    </div>
                  )}
                </div>

                {!deleteModalState.isLoadingDeps && deleteModalState.deps && (
                  <div className="mt-3 p-3.5 rounded-lg bg-rose-50 dark:bg-rose-950/30 border border-rose-300 dark:border-rose-800/70 text-xs text-rose-800 dark:text-rose-200 space-y-1.5">
                    <div className="flex items-start gap-2">
                      <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-600 dark:text-rose-400" />
                      <div>
                        <div className="font-semibold">
                          Rincian Data Yang Akan Dihapus Permanen
                        </div>
                        <p className="mt-0.5 text-[11px] leading-relaxed">
                          Baris dataset ({formatNumber(deleteModalState.deps.rowsCount ?? deleteModalState.item.totalRows)}), {deleteModalState.deps.modelsCount} model LSTM tersimpan, {deleteModalState.deps.sessionsCount} sesi training, {deleteModalState.deps.configsCount} konfigurasi, serta {deleteModalState.deps.storageFiles.length + deleteModalState.deps.modelStorageFiles.length} file di Supabase Storage. Dataset lain tetap aman.
                        </p>
                        {deleteModalState.deps.affectedModels.length > 0 && (
                          <div className="mt-1.5 text-[11px] font-mono">
                            Model terkait:{' '}
                            {deleteModalState.deps.affectedModels
                              .slice(0, 4)
                              .map((m) => m.modelName)
                              .join(', ')}
                            {deleteModalState.deps.affectedModels.length > 4
                              ? ` (+${deleteModalState.deps.affectedModels.length - 4} lainnya)`
                              : ''}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                )}

                {deleteModalState.error && (
                  <div className="mt-3 p-3 rounded-lg bg-rose-50 dark:bg-rose-950/40 border border-rose-300 dark:border-rose-800 text-xs text-rose-700 dark:text-rose-300 space-y-1">
                    {deleteModalState.failedStage && (
                      <div className="font-semibold uppercase tracking-wider text-[10px] text-rose-600 dark:text-rose-400">
                        Tahap Gagal:{' '}
                        {deleteModalState.failedStage === 'storage'
                          ? 'Supabase Storage'
                          : deleteModalState.failedStage === 'database'
                            ? 'Database Supabase'
                            : deleteModalState.failedStage === 'verification'
                              ? 'Verifikasi Sisa Data'
                              : 'Pemeriksaan Relasi'}
                      </div>
                    )}
                    <div>{deleteModalState.error}</div>
                  </div>
                )}
              </div>
            </div>

            <div className="mt-5 flex items-center justify-end gap-2.5">
              <button
                type="button"
                disabled={deleteModalState.isDeleting}
                onClick={() => setDeleteModalState(null)}
                className="px-4 py-2 rounded-lg border border-slate-300 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-45"
              >
                Batal
              </button>
              <button
                type="button"
                disabled={deleteModalState.isLoadingDeps || deleteModalState.isDeleting}
                onClick={handleConfirmDeleteDataset}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-rose-600 hover:bg-rose-500 disabled:opacity-45 text-white text-xs font-medium transition-colors"
              >
                {deleteModalState.isDeleting ? (
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Trash2 className="w-3.5 h-3.5" />
                )}
                <span>
                  {deleteModalState.isDeleting
                    ? 'Menghapus...'
                    : deleteModalState.error
                      ? 'Coba Lagi'
                      : 'Ya, Hapus Semua'}
                </span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Post-Delete Success Toast (shown ONLY after full deletion & verification succeed) */}
      {deleteNotification && (
        <div
          className="fixed bottom-5 right-5 z-50 max-w-md bg-white dark:bg-[#111827] border border-emerald-300 dark:border-emerald-700/70 rounded-xl p-4 shadow-xl flex items-start gap-3"
          role="status"
        >
          <div className="p-1.5 rounded-lg bg-emerald-50 dark:bg-emerald-950/50 text-emerald-600 dark:text-emerald-400 shrink-0">
            <CheckCircle2 className="w-4 h-4" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              {deleteNotification.title}
            </div>
            <p className="text-[11px] text-slate-600 dark:text-slate-400 mt-0.5 leading-relaxed">
              {deleteNotification.detail}
            </p>
          </div>
          <button
            type="button"
            onClick={() => setDeleteNotification(null)}
            aria-label="Tutup notifikasi"
            className="p-1 rounded text-slate-400 hover:text-slate-600 dark:hover:text-slate-200"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Modal 6: Confirm Single Model & Training History Deletion (Preserves Source Dataset) */}
      {deleteModelModalState && (
        <div
          className="fixed inset-0 z-50 bg-slate-900/55 dark:bg-black/75 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
        >
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl max-w-md w-full p-6 shadow-xl">
            <div className="flex items-start gap-3">
              <div className="p-2 rounded-lg bg-rose-50 dark:bg-rose-950/40 text-rose-600 dark:text-rose-400 shrink-0">
                <Trash2 className="w-5 h-5" />
              </div>
              <div className="min-w-0 flex-1">
                <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                  Konfirmasi Hapus Model &amp; Riwayat Training
                </h3>
                <p className="text-xs text-slate-600 dark:text-slate-400 mt-1.5 leading-relaxed">
                  Apakah Anda yakin ingin menghapus model{' '}
                  <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                    {deleteModelModalState.summary.modelName}
                  </span>{' '}
                  beserta file bobot dan metrik evaluasinya dari Supabase? Dataset sumber{' '}
                  <span className="font-mono">{deleteModelModalState.summary.datasetName}</span>{' '}
                  tidak akan dihapus.
                </p>

                <div className="mt-3 p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800 text-[11px] font-mono text-slate-600 dark:text-slate-400 space-y-1">
                  <div>
                    Dataset: {deleteModelModalState.summary.datasetName} (v
                    {deleteModelModalState.summary.datasetVersion})
                  </div>
                  <div>
                    Accuracy: {formatPercent(deleteModelModalState.summary.accuracy)} · Macro F1:{' '}
                    {formatPercent(deleteModelModalState.summary.macroF1)}
                  </div>
                </div>

                {deleteModelModalState.error && (
                  <div className="mt-3 p-2.5 rounded-lg bg-rose-50 dark:bg-rose-950/30 border border-rose-200 dark:border-rose-800/60 text-xs text-rose-700 dark:text-rose-300">
                    {deleteModelModalState.error}
                  </div>
                )}
              </div>
            </div>

            <div className="mt-5 flex items-center justify-end gap-2.5">
              <button
                type="button"
                disabled={deleteModelModalState.isDeleting}
                onClick={() => setDeleteModelModalState(null)}
                className="px-4 py-2 rounded-lg border border-slate-300 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-45"
              >
                Batal
              </button>
              <button
                type="button"
                disabled={deleteModelModalState.isDeleting}
                onClick={handleConfirmDeleteModel}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-rose-600 hover:bg-rose-500 disabled:opacity-45 text-white text-xs font-medium transition-colors"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>
                  {deleteModelModalState.isDeleting ? 'Menghapus...' : 'Ya, Hapus Model'}
                </span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
