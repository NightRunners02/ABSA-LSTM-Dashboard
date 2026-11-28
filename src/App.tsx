import React, { Suspense, useCallback, useEffect, useRef, useState } from 'react';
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
  TrainedModelArtifact,
} from './types/absa';
import { dataWorkerClient } from './utils/workerClient';
import { trainWorkerClient } from './utils/trainWorkerClient';
import { formatNumber, formatPercent } from './utils/formatters';
import { ErrorBoundary } from './components/ErrorBoundary';
import { OverviewDashboard } from './components/OverviewDashboard';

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

const DEFAULT_LSTM_CONFIG: LstmConfig = {
  maxWords: 5000,
  maxSeqLen: 28,
  embeddingDim: 32,
  lstmUnits: 32,
  dropout: 0.25,
  learningRate: 0.003,
  optimizer: 'adam',
  batchSize: 256,
  epochs: 8,
  testSplit: 0.2,
  validationSplit: 0.15,
  earlyStopping: true,
  earlyStoppingMonitor: 'val_loss',
  earlyStoppingPatience: 2,
  earlyStoppingMinDelta: 0.0005,
  restoreBestWeights: true,
  useClassWeights: true,
  aspectConditioning: 'dual_embedding',
  maxTrainSamples: 0,
};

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
  trainingRuns: TrainedModelArtifact[];
  onNavigate: (section: NavSection) => void;
  onUploadFile: (file: File, delim: 'auto' | ',' | ';' | '\t') => void;
  onChangeDelimiter: (delim: 'auto' | ',' | ';' | '\t') => void;
  onUpdateMapping: (nextMap: ColumnMapping) => void;
  onCleanMissingRows: () => void;
  onCleanDuplicates: () => void;
  onExcludeLabels: (labelsToExclude: string[]) => void;
  onResetDataset: () => void;
  onUpdatePreprocessing: (nextConfig: PreprocessingConfig) => void;
  onUpdateLstmConfig: (config: LstmConfig) => void;
  onStartTraining: () => void;
  onStopTraining: () => void;
  goToOverview: () => void;
  goToDataset: () => void;
  goToPreprocessing: () => void;
  goToModeling: () => void;
  goToEvaluation: () => void;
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
  trainingRuns,
  onNavigate,
  onUploadFile,
  onChangeDelimiter,
  onUpdateMapping,
  onCleanMissingRows,
  onCleanDuplicates,
  onExcludeLabels,
  onResetDataset,
  onUpdatePreprocessing,
  onUpdateLstmConfig,
  onStartTraining,
  onStopTraining,
  goToOverview,
  goToDataset,
  goToPreprocessing,
  goToModeling,
  goToEvaluation,
}) => {
  const totalRowsCount = datasetReport?.totalRows ?? 0;
  const uniqueSentiments = datasetReport?.uniqueSentiments ?? EMPTY_STRINGS;
  const uniqueAspects = datasetReport?.uniqueAspects ?? EMPTY_STRINGS;

  return (
    <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1440px] w-full mx-auto [contain:layout_style]">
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
              onUploadFile={onUploadFile}
              onChangeDelimiter={onChangeDelimiter}
              onUpdateMapping={onUpdateMapping}
              onCleanMissingRows={onCleanMissingRows}
              onCleanDuplicates={onCleanDuplicates}
              onExcludeLabels={onExcludeLabels}
              onResetDataset={onResetDataset}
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
              validRowsCount={datasetReport?.validRows ?? 0}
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
              trainingRuns={trainingRuns}
              onUpdateConfig={onUpdateLstmConfig}
              onStartTraining={onStartTraining}
              onStopTraining={onStopTraining}
              onGoToDataset={goToDataset}
              onProceedToEvaluation={goToEvaluation}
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

  // Worker-backed lightweight state (never stores 500k+ row arrays in React state!)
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
  const [trainingRuns, setTrainingRuns] = useState<TrainedModelArtifact[]>([]);

  const quickFileRef = useRef<HTMLInputElement | null>(null);

  // Preload remaining tab chunks gently during browser idle time so tab clicks are instant
  useEffect(() => {
    let cancelled = false;
    const prefetchAll = () => {
      if (cancelled) return;
      for (const item of NAV_ITEMS) {
        if (item.id !== 'overview') {
          preloadView(item.id);
        }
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
      setUploadedFile(file);
      setIsParsingCsv(true);
      setLoadingPhase('Memulai pembacaan file CSV...');
      setLoadingProgress(2);
      setParseError(null);

      try {
        const res = await dataWorkerClient.parseCsv(file, delim, (phase, progress) => {
          setLoadingPhase(phase);
          setLoadingProgress(progress);
        });

        setCsvMeta(res.meta);
        setMapping(res.mapping);
        setDatasetReport(res.report);
        setOverviewSummary(res.overview);
        setPreprocessingSummary(res.preprocessingSummary);
        if (res.initialPreviewRows) {
          setInitialPreviewRows(res.initialPreviewRows);
        }

        // Optimize batch size & stratified sample default automatically for massive datasets
        if (res.report.validRows > 50000) {
          setLstmConfig((prev) => ({
            ...prev,
            batchSize: prev.batchSize < 512 ? 512 : prev.batchSize,
            maxTrainSamples:
              res.report.validRows > 80000 && prev.maxTrainSamples === 0
                ? 50000
                : prev.maxTrainSamples,
          }));
        }

        setTrainedArtifact(null);
        setLiveHistory([]);
        setBatchProgress(null);
      } catch (err) {
        setParseError(err instanceof Error ? err.message : 'Gagal membaca file CSV.');
      } finally {
        setIsParsingCsv(false);
        setLoadingPhase('');
        setLoadingProgress(0);
      }
    },
    []
  );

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

  const handleStartTraining = useCallback(async () => {
    setIsTraining(true);
    setTrainError(null);
    setLiveHistory([]);
    setBatchProgress(null);
    setElapsedMs(0);

    try {
      setTrainingPhase('Menyiapkan split & mengonversi sequence di Web Worker...');
      const prepared = await dataWorkerClient.prepareTrainingData({
        maxWords: lstmConfig.maxWords,
        maxSeqLen: lstmConfig.maxSeqLen,
        testSplit: lstmConfig.testSplit,
        validationSplit: lstmConfig.validationSplit,
        maxTrainSamples: lstmConfig.maxTrainSamples,
      });

      const { artifact, predLabelIds, predConfidences } =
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

      setTrainingPhase('Menyimpan indeks hasil klasifikasi ke Web Worker...');
      await dataWorkerClient.setPredictionArrays({ predLabelIds, predConfidences });

      setTrainedArtifact(artifact);
      setTrainingRuns((prev) => [artifact, ...prev]);
    } catch (err) {
      setTrainError(
        err instanceof Error ? err.message : 'Terjadi kesalahan saat melatih model LSTM.'
      );
    } finally {
      setIsTraining(false);
      setBatchProgress(null);
    }
  }, [lstmConfig, preprocessingConfig]);

  const handleStopTraining = useCallback(() => {
    trainWorkerClient.cancelTraining();
    setTrainingPhase('Menghentikan training setelah batch saat ini selesai...');
  }, []);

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
      {/* Mobile Sidebar Overlay (kept mounted for lag-free GPU opacity transition) */}
      <div
        className={`fixed inset-0 bg-slate-900/45 dark:bg-black/60 z-40 lg:hidden transition-opacity duration-150 ${
          mobileMenuOpen ? 'opacity-100 pointer-events-auto' : 'opacity-0 pointer-events-none'
        }`}
        aria-hidden={!mobileMenuOpen}
        onClick={() => setMobileMenuOpen(false)}
      />

      {/* Left Sidebar Navigation (260px) */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 w-[260px] bg-white dark:bg-[#0F172A] border-r border-slate-200 dark:border-slate-800/80 flex flex-col will-change-transform transition-transform duration-150 ease-out [contain:layout_style] lg:static lg:translate-x-0 ${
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

        <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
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
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-xs font-medium transition-colors whitespace-nowrap ${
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

        {/* Quiet Research Summary Footer inside Sidebar */}
        <div className="p-4 border-t border-slate-200 dark:border-slate-800/80 text-xs space-y-1.5 text-slate-500 dark:text-slate-400">
          <div className="font-medium text-slate-700 dark:text-slate-300">Ringkasan Sesi</div>
          <div className="flex justify-between font-mono tabular-nums">
            <span>Dataset:</span>
            <span className="text-slate-800 dark:text-slate-200">
              {datasetReport ? `${formatNumber(totalRowsCount)} baris` : 'Kosong'}
            </span>
          </div>
          <div className="flex justify-between font-mono tabular-nums">
            <span>Aspek:</span>
            <span className="text-slate-800 dark:text-slate-200">
              {datasetReport ? datasetReport.uniqueAspects.length : 0}
            </span>
          </div>
          <div className="flex justify-between font-mono tabular-nums">
            <span>Akurasi LSTM:</span>
            <span className={trainedArtifact ? 'text-emerald-600 dark:text-emerald-400' : 'text-slate-400 dark:text-slate-500'}>
              {trainedArtifact ? formatPercent(trainedArtifact.evaluation.accuracy, 1) : '-'}
            </span>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Bar (3-zone contract) */}
        <header className="h-16 px-4 sm:px-6 lg:px-8 border-b border-slate-200 dark:border-slate-800/80 bg-white dark:bg-[#0B1120] sticky top-0 z-30 flex items-center justify-between gap-6">
          {/* Left: Breadcrumb */}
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
              <h1 className="font-semibold text-slate-900 dark:text-slate-100 truncate">{activeNavLabel}</h1>
            </div>
          </div>

          {/* Right: Quiet Metadata + Theme Icon + Primary Action */}
          <div className="flex items-center gap-2.5 sm:gap-3 shrink-0">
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
              <span>{datasetReport ? 'Ganti CSV' : 'Unggah CSV'}</span>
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
          trainingRuns={trainingRuns}
          onNavigate={navigateTo}
          onUploadFile={handleUploadFile}
          onChangeDelimiter={handleChangeDelimiter}
          onUpdateMapping={handleUpdateMapping}
          onCleanMissingRows={handleCleanMissingRows}
          onCleanDuplicates={handleCleanDuplicates}
          onExcludeLabels={handleExcludeLabels}
          onResetDataset={handleResetDataset}
          onUpdatePreprocessing={handleUpdatePreprocessing}
          onUpdateLstmConfig={setLstmConfig}
          onStartTraining={handleStartTraining}
          onStopTraining={handleStopTraining}
          goToOverview={goToOverview}
          goToDataset={goToDataset}
          goToPreprocessing={goToPreprocessing}
          goToModeling={goToModeling}
          goToEvaluation={goToEvaluation}
        />
      </div>
    </div>
  );
}
