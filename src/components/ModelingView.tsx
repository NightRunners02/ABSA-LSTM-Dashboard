import React, { useCallback, useMemo } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';
import {
  Play,
  Square,
  ArrowRight,
  AlertTriangle,
  CheckCircle2,
  Save,
  Download,
  RefreshCw,
  Sparkles,
  Trash2,
  Zap,
  Gauge,
  Layers as LayersIcon,
  Server,
  RotateCcw,
  Cpu,
  Clock,
} from 'lucide-react';
import {
  BatchProgress,
  EpochMetric,
  LstmConfig,
  OptimizerName,
  TrainedModelArtifact,
  TrainingBackendCapabilities,
  TrainingJobSnapshot,
  TrainingSpeedPreset,
  TrainingStopReason,
} from '../types/absa';
import {
  formatDuration,
  formatNumber,
  formatPercent,
  getSentimentTextClass,
} from '../utils/formatters';
import {
  TRAINING_SPEED_PRESETS,
  buildPresetLstmConfig,
  getSpeedPresetLabel,
  HYPERPARAMETER_TOOLTIPS,
} from '../utils/trainingPresets';
import { getChartTheme, useTheme } from '../context/ThemeContext';
import { EmptyStatePanel } from './EmptyStatePanel';
import { HyperparameterTooltip } from './HyperparameterTooltip';
import {
  SavedModelSummary,
  SupabaseTrainingSaveStatus,
} from '../utils/supabaseSync';

interface LivePredictionResult {
  predictedSentiment: string;
  confidence: number;
  probabilities: Record<string, number>;
  processedText: string;
  tokens: string[];
}

interface ModelDatasetMismatchInfo {
  modelName: string;
  modelDatasetName: string;
  modelDatasetVersion: number;
  activeDatasetName: string;
  activeDatasetVersion: number;
  sourceDatasetAvailable: boolean;
  isDeletedSource: boolean;
}

interface ModelingViewProps {
  totalRowsCount?: number;
  validRowsCount: number;
  activeDatasetId?: string | null;
  activeDatasetName?: string;
  activeDatasetVersion?: number;
  uniqueSentiments: string[];
  uniqueAspects: string[];
  config: LstmConfig;
  isTraining: boolean;
  trainingPhase: string;
  batchProgress: BatchProgress | null;
  liveHistory: EpochMetric[];
  elapsedMs: number;
  trainError: string | null;
  trainedArtifact: TrainedModelArtifact | null;
  hasLiveTfModel?: boolean;
  trainingRuns: TrainedModelArtifact[];
  supabaseSaveStatus?: SupabaseTrainingSaveStatus;
  savedSupabaseModels?: SavedModelSummary[];
  activeLoadedModelId?: string | null;
  isLoadingSavedModel?: boolean;
  modelWarningMessage?: string | null;
  modelDatasetMismatch?: ModelDatasetMismatchInfo | null;
  onSelectModelSourceDataset?: () => void;
  onDismissModelWarning?: () => void;
  onUpdateConfig: (config: LstmConfig) => void;
  onStartTraining: () => void;
  onStopTraining: () => void;
  onSaveModelToSupabase?: (modelName: string) => void;
  onLoadSavedModel?: (summary: SavedModelSummary) => void;
  onDeleteSavedModel?: (summary: SavedModelSummary) => void;
  deletingModelId?: string | null;
  onRefreshSavedModels?: () => void;
  onPredictSingleReview?: (reviewText: string, aspect: string) => Promise<LivePredictionResult>;
  onGoToDataset: () => void;
  onProceedToEvaluation: () => void;
  backendCapabilities?: TrainingBackendCapabilities | null;
  activeBackendJob?: TrainingJobSnapshot | null;
  recentBackendJobs?: TrainingJobSnapshot[];
  onResumeBackendJob?: (jobId: string) => void;
  onReconnectBackendJob?: (job: TrainingJobSnapshot) => void;
  onRefreshBackendJobs?: () => void;
}

type ChartThemeType = ReturnType<typeof getChartTheme>;

function getStopReasonBadge(
  stopReason?: TrainingStopReason,
  earlyStoppedEpoch?: number
): { label: string; className: string } {
  const effective: TrainingStopReason =
    stopReason ?? (earlyStoppedEpoch ? 'early_stopped' : 'completed');
  switch (effective) {
    case 'early_stopped':
      return {
        label: 'Dihentikan oleh Early Stopping',
        className:
          'bg-amber-50 dark:bg-amber-950/40 text-amber-700 dark:text-amber-300 border-amber-200 dark:border-amber-800/60',
      };
    case 'manual_stopped':
      return {
        label: 'Dihentikan Manual',
        className:
          'bg-rose-50 dark:bg-rose-950/40 text-rose-700 dark:text-rose-300 border-rose-200 dark:border-rose-800/60',
      };
    case 'completed':
    default:
      return {
        label: 'Selesai',
        className:
          'bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 border-emerald-200 dark:border-emerald-800/60',
      };
  }
}

const PIPELINE_STEPS = [
  'Dataset',
  'Text Preprocessing',
  'Tokenization',
  'Sequence Conversion',
  'Padding',
  'Label Encoding',
  'Train-Test Split',
  'Embedding',
  'LSTM',
  'Dropout',
  'Dense',
  'Softmax',
  'Sentiment Classification',
];

const PipelineStrip = React.memo<{
}>(() => (
  <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6 [contain:layout_style]">
    <div className="mb-4">
      <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
        Arsitektur Pemodelan ABSA-LSTM (Backend Server)
      </h2>
      <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
        Training berjalan di backend server dengan pembacaan Supabase keyset pagination, split 80/10/10 reproducible, checkpoint per epoch, dan dukungan opsional layanan Python TensorFlow/Keras.
      </p>
    </div>

    <div className="flex flex-wrap items-center gap-2 pt-2">
      {PIPELINE_STEPS.map((step, idx) => (
        <React.Fragment key={step}>
          <div className="px-2.5 py-1.5 rounded-md bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800 text-xs font-medium text-slate-800 dark:text-slate-200 whitespace-nowrap">
            {step}
          </div>
          {idx < PIPELINE_STEPS.length - 1 && (
            <span className="text-slate-400 dark:text-slate-600 text-xs" aria-hidden="true">
              →
            </span>
          )}
        </React.Fragment>
      ))}
    </div>
  </section>
));

const HyperparameterPanel = React.memo<{
  totalRowsCount: number;
  validRowsCount: number;
  activeDatasetName?: string;
  config: LstmConfig;
  isTraining: boolean;
  hasArtifact: boolean;
  trainError: string | null;
  onUpdateConfig: (config: LstmConfig) => void;
  onStartTraining: () => void;
  onStopTraining: () => void;
  onProceedToEvaluation: () => void;
}>(({
  totalRowsCount,
  validRowsCount,
  activeDatasetName,
  config,
  isTraining,
  hasArtifact,
  trainError,
  onUpdateConfig,
  onStartTraining,
  onStopTraining,
  onProceedToEvaluation,
}) => {
  const effectiveTotalRows =
    config.maxTrainSamples > 0
      ? Math.min(validRowsCount, config.maxTrainSamples)
      : validRowsCount;

  const isFixed801010 = (config.splitMode ?? '80_10_10') === '80_10_10';
  const estTestCount = isFixed801010
    ? Math.max(1, Math.round(effectiveTotalRows * 0.1))
    : Math.round(effectiveTotalRows * config.testSplit);
  const estValCount = isFixed801010
    ? Math.max(1, Math.round(effectiveTotalRows * 0.1))
    : Math.round((effectiveTotalRows - estTestCount) * config.validationSplit);
  const estTrainCount = Math.max(0, effectiveTotalRows - estValCount - estTestCount);

  const activePreset: TrainingSpeedPreset = config.speedPreset ?? 'faster';
  const activePresetLabel = getSpeedPresetLabel(activePreset);

  const updateField = useCallback(
    <K extends keyof LstmConfig>(key: K, value: LstmConfig[K]) => {
      onUpdateConfig({ ...config, [key]: value, speedPreset: 'custom' });
    },
    [config, onUpdateConfig]
  );

  const applyPreset = useCallback(
    (preset: Exclude<TrainingSpeedPreset, 'custom'>) => {
      onUpdateConfig(buildPresetLstmConfig(preset, validRowsCount, config));
    },
    [onUpdateConfig, validRowsCount, config]
  );

  const presetOrder: Array<Exclude<TrainingSpeedPreset, 'custom'>> = [
    'super_fast',
    'faster',
    'standard',
  ];

  return (
    <section className="xl:col-span-5 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6 [contain:layout_style]">
      <div className="flex flex-wrap items-start justify-between gap-2 mb-4">
        <div>
          <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100 mb-1">
            Konfigurasi Hyperparameter LSTM
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Pilih mode kecepatan training atau sesuaikan parameter jaringan dan Stop Val.
          </p>
        </div>
        <span
          className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11px] font-medium border ${
            activePreset === 'super_fast'
              ? 'bg-emerald-50 dark:bg-emerald-950/35 text-emerald-700 dark:text-emerald-300 border-emerald-200 dark:border-emerald-800/60'
              : activePreset === 'faster'
                ? 'bg-blue-50 dark:bg-blue-600/15 text-blue-700 dark:text-blue-300 border-blue-200 dark:border-blue-500/40'
                : activePreset === 'standard'
                  ? 'bg-slate-100 dark:bg-slate-800 text-slate-800 dark:text-slate-200 border-slate-300 dark:border-slate-700'
                  : 'bg-amber-50 dark:bg-amber-950/35 text-amber-700 dark:text-amber-300 border-amber-200 dark:border-amber-800/60'
          }`}
        >
          Mode: {activePresetLabel}
        </span>
      </div>

      {/* 3 Training Speed Preset Modes */}
      <div className="mb-5">
        <div className="text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-2">
          Mode Kecepatan Training (Hyperparameter &amp; Stop Val Terintegrasi)
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
          {presetOrder.map((presetId) => {
            const spec = TRAINING_SPEED_PRESETS[presetId];
            const isSelected = activePreset === presetId;
            const Icon =
              presetId === 'super_fast'
                ? Zap
                : presetId === 'faster'
                  ? Gauge
                  : LayersIcon;
            return (
              <button
                key={presetId}
                type="button"
                disabled={isTraining}
                onClick={() => applyPreset(presetId)}
                aria-pressed={isSelected}
                className={`text-left p-2.5 rounded-lg border transition-colors disabled:opacity-50 ${
                  isSelected
                    ? 'bg-blue-50/90 dark:bg-blue-600/15 border-blue-500 dark:border-blue-400 ring-1 ring-blue-500/30'
                    : 'bg-slate-50 dark:bg-[#0B1120] border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700'
                }`}
              >
                <div className="flex items-center justify-between gap-1.5">
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-900 dark:text-slate-100">
                    <Icon
                      className={`w-3.5 h-3.5 shrink-0 ${
                        isSelected
                          ? 'text-blue-600 dark:text-blue-400'
                          : 'text-slate-500 dark:text-slate-400'
                      }`}
                    />
                    <span>{spec.label}</span>
                  </span>
                  {isSelected && (
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-blue-600 text-white">
                      Aktif
                    </span>
                  )}
                </div>
                <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 leading-snug">
                  {spec.shortDesc}
                </p>
              </button>
            );
          })}
        </div>
        {activePreset === 'custom' && (
          <p className="text-[11px] text-amber-700 dark:text-amber-300 mt-1.5">
            Parameter dimodifikasi manual (Mode Kustom). Klik salah satu mode di atas untuk menerapkan preset penuh.
          </p>
        )}
      </div>

      <div className="grid grid-cols-2 gap-4">
        <div>
          <div className="flex items-center gap-1.5 mb-1.5">
            <label className="text-xs text-slate-700 dark:text-slate-300" htmlFor="max-words">
              Maximum Words
            </label>
            <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.maxWords} align="left" />
          </div>
          <input
            id="max-words"
            type="number"
            min={200}
            max={30000}
            step={250}
            disabled={isTraining}
            value={config.maxWords}
            onChange={(e) =>
              updateField('maxWords', Math.max(200, Number(e.target.value) || 2000))
            }
            className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs font-mono tabular-nums text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          />
        </div>

        <div>
          <div className="flex items-center gap-1.5 mb-1.5">
            <label className="text-xs text-slate-700 dark:text-slate-300" htmlFor="max-seq-len">
              Max Sequence Length
            </label>
            <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.maxSeqLen} align="right" />
          </div>
          <input
            id="max-seq-len"
            type="number"
            min={10}
            max={250}
            step={5}
            disabled={isTraining}
            value={config.maxSeqLen}
            onChange={(e) =>
              updateField('maxSeqLen', Math.max(10, Number(e.target.value) || 50))
            }
            className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs font-mono tabular-nums text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          />
        </div>

        <div>
          <div className="flex items-center gap-1.5 mb-1.5">
            <label className="text-xs text-slate-700 dark:text-slate-300" htmlFor="embedding-dim">
              Embedding Dimension
            </label>
            <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.embeddingDim} align="left" />
          </div>
          <select
            id="embedding-dim"
            disabled={isTraining}
            value={config.embeddingDim}
            onChange={(e) => updateField('embeddingDim', Number(e.target.value))}
            className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            {[16, 32, 64, 128, 256].map((v) => (
              <option key={v} value={v}>
                {v}
              </option>
            ))}
          </select>
        </div>

        <div>
          <div className="flex items-center gap-1.5 mb-1.5">
            <label className="text-xs text-slate-700 dark:text-slate-300" htmlFor="lstm-units">
              LSTM Units
            </label>
            <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.lstmUnits} align="right" />
          </div>
          <select
            id="lstm-units"
            disabled={isTraining}
            value={config.lstmUnits}
            onChange={(e) => updateField('lstmUnits', Number(e.target.value))}
            className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            {[16, 32, 64, 128].map((v) => (
              <option key={v} value={v}>
                {v}
              </option>
            ))}
          </select>
        </div>

        <div>
          <div className="flex items-center gap-1.5 mb-1.5">
            <label className="text-xs text-slate-700 dark:text-slate-300" htmlFor="dropout">
              Dropout Rate
            </label>
            <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.dropout} align="left" />
          </div>
          <input
            id="dropout"
            type="number"
            min={0}
            max={0.7}
            step={0.05}
            disabled={isTraining}
            value={config.dropout}
            onChange={(e) =>
              updateField(
                'dropout',
                Math.min(0.7, Math.max(0, Number(e.target.value) || 0))
              )
            }
            className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs font-mono tabular-nums text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          />
        </div>

        <div>
          <div className="flex items-center gap-1.5 mb-1.5">
            <label className="text-xs text-slate-700 dark:text-slate-300" htmlFor="learning-rate">
              Learning Rate
            </label>
            <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.learningRate} align="right" />
          </div>
          <select
            id="learning-rate"
            disabled={isTraining}
            value={config.learningRate}
            onChange={(e) => updateField('learningRate', Number(e.target.value))}
            className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            {[0.01, 0.005, 0.003, 0.001, 0.0005, 0.0001].map((v) => (
              <option key={v} value={v}>
                {v}
              </option>
            ))}
          </select>
        </div>

        <div>
          <div className="flex items-center gap-1.5 mb-1.5">
            <label className="text-xs text-slate-700 dark:text-slate-300" htmlFor="optimizer">
              Optimizer
            </label>
            <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.optimizer} align="left" />
          </div>
          <select
            id="optimizer"
            disabled={isTraining}
            value={config.optimizer}
            onChange={(e) => updateField('optimizer', e.target.value as OptimizerName)}
            className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            <option value="adam">Adam</option>
            <option value="rmsprop">RMSprop</option>
            <option value="adamax">Adamax</option>
            <option value="sgd">SGD</option>
          </select>
        </div>

        <div>
          <div className="flex items-center gap-1.5 mb-1.5">
            <label className="text-xs text-slate-700 dark:text-slate-300" htmlFor="batch-size">
              Batch Size
            </label>
            <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.batchSize} align="right" />
          </div>
          <select
            id="batch-size"
            disabled={isTraining}
            value={config.batchSize}
            onChange={(e) => updateField('batchSize', Number(e.target.value))}
            className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            {[32, 64, 128, 256, 512, 1024].map((v) => (
              <option key={v} value={v}>
                {v}
              </option>
            ))}
          </select>
        </div>

        <div>
          <div className="flex items-center gap-1.5 mb-1.5">
            <label className="text-xs text-slate-700 dark:text-slate-300" htmlFor="epochs">
              Maksimum Epoch
            </label>
            <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.epochs} align="left" />
          </div>
          <input
            id="epochs"
            type="number"
            min={1}
            max={100}
            step={1}
            disabled={isTraining}
            value={config.epochs}
            onChange={(e) =>
              updateField(
                'epochs',
                Math.min(100, Math.max(1, Number(e.target.value) || 8))
              )
            }
            className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs font-mono tabular-nums text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          />
        </div>

        <div>
          <div className="flex items-center gap-1.5 mb-1.5">
            <label className="text-xs text-slate-700 dark:text-slate-300" htmlFor="test-split">
              Train-Test Split
            </label>
            <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.testSplit} align="right" />
          </div>
          <select
            id="test-split"
            disabled={isTraining}
            value={config.testSplit}
            onChange={(e) => updateField('testSplit', Number(e.target.value))}
            className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            <option value={0.1}>90% Train / 10% Test</option>
            <option value={0.2}>80% Train / 20% Test</option>
            <option value={0.25}>75% Train / 25% Test</option>
            <option value={0.3}>70% Train / 30% Test</option>
          </select>
        </div>

        <div className="col-span-2">
          <div className="flex items-center gap-1.5 mb-1.5">
            <label className="text-xs text-slate-700 dark:text-slate-300" htmlFor="val-split">
              Validation Split (dari Train Pool)
            </label>
            <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.validationSplit} align="left" />
          </div>
          <select
            id="val-split"
            disabled={isTraining}
            value={config.validationSplit}
            onChange={(e) => updateField('validationSplit', Number(e.target.value))}
            className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            <option value={0.1}>10% Validation</option>
            <option value={0.15}>15% Validation (Direkomendasikan)</option>
            <option value={0.2}>20% Validation</option>
            <option value={0.25}>25% Validation</option>
          </select>
        </div>
      </div>

      {/* Stop Val (Early Stopping) Configuration */}
      <div className="mt-4 p-3.5 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800 space-y-3">
        <div className="flex items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-1.5">
              <label
                htmlFor="stop-val-enabled"
                className="text-xs font-semibold text-slate-900 dark:text-slate-100 cursor-pointer"
              >
                Stop Val (Early Stopping)
              </label>
              <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.earlyStopping} align="left" />
            </div>
            <div className="text-[11px] text-slate-500 dark:text-slate-400">
              Hentikan epoch otomatis saat metrik validasi berhenti membaik agar training cepat &amp; bebas overfitting.
            </div>
          </div>
          <input
            id="stop-val-enabled"
            type="checkbox"
            disabled={isTraining}
            checked={config.earlyStopping}
            onChange={(e) => updateField('earlyStopping', e.target.checked)}
            className="rounded border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900 text-blue-600 focus:ring-blue-500 cursor-pointer"
          />
        </div>

        {config.earlyStopping && (
          <div className="grid grid-cols-2 gap-3 pt-2 border-t border-slate-200 dark:border-slate-800">
            <div className="col-span-2">
              <div className="flex items-center gap-1.5 mb-1">
                <label className="text-[11px] text-slate-600 dark:text-slate-400" htmlFor="stop-val-monitor">
                  Monitor Metrik Validasi
                </label>
                <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.earlyStoppingMonitor} align="left" />
              </div>
              <select
                id="stop-val-monitor"
                disabled={isTraining}
                value={config.earlyStoppingMonitor}
                onChange={(e) =>
                  updateField('earlyStoppingMonitor', e.target.value as 'val_loss' | 'val_acc')
                }
                className="w-full bg-white dark:bg-[#111827] border border-slate-300 dark:border-slate-700 rounded-lg px-2.5 py-1.5 text-xs font-mono text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                <option value="val_loss">val_loss (Minimum)</option>
                <option value="val_acc">val_acc (Maksimum)</option>
              </select>
            </div>

            <div>
              <div className="flex items-center gap-1.5 mb-1">
                <label className="text-[11px] text-slate-600 dark:text-slate-400" htmlFor="stop-val-patience">
                  Patience (Epoch)
                </label>
                <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.earlyStoppingPatience} align="left" />
              </div>
              <input
                id="stop-val-patience"
                type="number"
                min={1}
                max={15}
                step={1}
                disabled={isTraining}
                value={config.earlyStoppingPatience}
                onChange={(e) =>
                  updateField(
                    'earlyStoppingPatience',
                    Math.min(15, Math.max(1, Number(e.target.value) || 2))
                  )
                }
                className="w-full bg-white dark:bg-[#111827] border border-slate-300 dark:border-slate-700 rounded-lg px-2.5 py-1.5 text-xs font-mono tabular-nums text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
              />
            </div>

            <div>
              <div className="flex items-center gap-1.5 mb-1">
                <label className="text-[11px] text-slate-600 dark:text-slate-400" htmlFor="stop-val-delta">
                  Min Delta
                </label>
                <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.earlyStoppingMinDelta} align="right" />
              </div>
              <select
                id="stop-val-delta"
                disabled={isTraining}
                value={config.earlyStoppingMinDelta}
                onChange={(e) => updateField('earlyStoppingMinDelta', Number(e.target.value))}
                className="w-full bg-white dark:bg-[#111827] border border-slate-300 dark:border-slate-700 rounded-lg px-2.5 py-1.5 text-xs font-mono text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                <option value={0.0001}>0.0001</option>
                <option value={0.0005}>0.0005</option>
                <option value={0.001}>0.001</option>
                <option value={0.002}>0.002</option>
                <option value={0.005}>0.005</option>
              </select>
            </div>

            <div className="col-span-2 flex items-center justify-between gap-2 text-[11px] text-slate-700 dark:text-slate-300 pt-0.5">
              <div className="flex items-center gap-1.5">
                <label htmlFor="restore-best-weights" className="cursor-pointer">
                  Pulihkan bobot terbaik (Restore Best Weights)
                </label>
                <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.restoreBestWeights} align="right" />
              </div>
              <input
                id="restore-best-weights"
                type="checkbox"
                disabled={isTraining}
                checked={config.restoreBestWeights}
                onChange={(e) => updateField('restoreBestWeights', e.target.checked)}
                className="rounded border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900 text-blue-600 focus:ring-blue-500 cursor-pointer"
              />
            </div>
          </div>
        )}
      </div>

      {/* Aspect Conditioning, Stratified Limit & Class Weighting */}
      <div className="mt-4 pt-4 border-t border-slate-200 dark:border-slate-800 space-y-3">
        <div>
          <div className="flex items-center gap-1.5 mb-1.5">
            <label className="text-xs text-slate-700 dark:text-slate-300" htmlFor="sample-scope">
              Cakupan Data untuk Pelatihan
            </label>
            <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.maxTrainSamples} align="left" />
          </div>
          <select
            id="sample-scope"
            disabled={isTraining}
            value={config.maxTrainSamples}
            onChange={(e) => updateField('maxTrainSamples', Number(e.target.value))}
            className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            <option value={1000}>
              1.000 baris {validRowsCount < 1000 ? `(akan memakai ${formatNumber(validRowsCount)} baris valid)` : '(Uji Cepat Pipeline)'}
            </option>
            <option value={5000}>
              5.000 baris {validRowsCount < 5000 ? `(akan memakai ${formatNumber(validRowsCount)} baris valid)` : '(Eksplorasi Awal)'}
            </option>
            <option value={10000}>
              10.000 baris {validRowsCount < 10000 ? `(akan memakai ${formatNumber(validRowsCount)} baris valid)` : '(Uji Menengah)'}
            </option>
            <option value={20000}>
              20.000 baris {validRowsCount < 20000 ? `(akan memakai ${formatNumber(validRowsCount)} baris valid)` : '(Target Validasi Utama)'}
            </option>
            <option value={50000}>
              50.000 baris {validRowsCount < 50000 ? `(akan memakai ${formatNumber(validRowsCount)} baris valid)` : '(Skala Besar)'}
            </option>
            <option value={100000}>
              100.000 baris {validRowsCount < 100000 ? `(akan memakai ${formatNumber(validRowsCount)} baris valid)` : '(Skala Tinggi)'}
            </option>
            <option value={0}>
              Seluruh data siap digunakan (Full Dataset · {formatNumber(validRowsCount)} baris)
            </option>
          </select>
          <div className="mt-1.5 flex items-center justify-between gap-2 text-[11px] text-slate-500 dark:text-slate-400">
            <span>Split tetap: <strong className="font-mono text-slate-700 dark:text-slate-300">80% Train / 10% Val / 10% Test</strong></span>
            <label className="inline-flex items-center gap-1.5">
              <span>Seed:</span>
              <input
                type="number"
                min={1}
                max={999999}
                disabled={isTraining}
                value={config.randomSeed ?? 42}
                onChange={(e) => {
                  const val = Math.max(1, Math.floor(Number(e.target.value) || 42));
                  onUpdateConfig({ ...config, randomSeed: val });
                }}
                className="w-16 bg-white dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded px-1.5 py-0.5 text-[11px] font-mono text-slate-900 dark:text-slate-100"
              />
            </label>
          </div>
        </div>

        <div>
          <div className="flex items-center gap-1.5 mb-1.5">
            <label className="text-xs text-slate-700 dark:text-slate-300" htmlFor="aspect-cond">
              Mekanisme Pengkondisian Aspek (ABSA)
            </label>
            <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.aspectConditioning} align="left" />
          </div>
          <select
            id="aspect-cond"
            disabled={isTraining}
            value={config.aspectConditioning}
            onChange={(e) =>
              updateField(
                'aspectConditioning',
                e.target.value as 'dual_embedding' | 'prefix_token'
              )
            }
            className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            <option value="dual_embedding">
              Dual-Input Aspect Embedding + Sequence Cue (Direkomendasikan)
            </option>
            <option value="prefix_token">
              Sequential Aspect Prefix Token LSTM
            </option>
          </select>
        </div>

        <div className="flex items-center justify-between gap-3 p-2.5 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
          <div>
            <div className="flex items-center gap-1.5">
              <label
                htmlFor="class-weights-enabled"
                className="text-xs font-medium text-slate-800 dark:text-slate-200 cursor-pointer"
              >
                Balanced Class Weights
              </label>
              <HyperparameterTooltip spec={HYPERPARAMETER_TOOLTIPS.useClassWeights} align="right" />
            </div>
            <div className="text-[11px] text-slate-500 dark:text-slate-400">
              Menyeimbangkan bobot loss apabila jumlah kelas sentimen tidak seimbang.
            </div>
          </div>
          <input
            id="class-weights-enabled"
            type="checkbox"
            disabled={isTraining}
            checked={config.useClassWeights}
            onChange={(e) => updateField('useClassWeights', e.target.checked)}
            className="rounded border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900 text-blue-600 focus:ring-blue-500 cursor-pointer"
          />
        </div>
      </div>

      {/* Ringkasan Konfigurasi Sebelum Training */}
      <div className="mt-4 p-3.5 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800 space-y-2.5">
        <div className="flex items-center justify-between gap-2 border-b border-slate-200 dark:border-slate-800 pb-2">
          <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
            Ringkasan Konfigurasi Sebelum Training
          </span>
          <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-blue-50 dark:bg-blue-600/15 text-blue-700 dark:text-blue-300 border border-blue-200 dark:border-blue-500/30">
            {activePresetLabel}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-[11px]">
          <div className="col-span-2 flex items-center justify-between gap-2">
            <span className="text-slate-500 dark:text-slate-400">Dataset Aktif</span>
            <span className="font-mono font-medium text-slate-900 dark:text-slate-100 truncate max-w-[230px]" title={activeDatasetName || 'Dataset Aktif'}>
              {activeDatasetName || 'Dataset Lokal'}
            </span>
          </div>
          <div className="col-span-2 flex items-center justify-between gap-2">
            <span className="text-slate-500 dark:text-slate-400">Total / Siap Pakai</span>
            <span className="font-mono tabular-nums text-slate-900 dark:text-slate-100">
              {formatNumber(totalRowsCount > 0 ? totalRowsCount : validRowsCount)} total · {formatNumber(validRowsCount)} siap pakai
            </span>
          </div>
          <div className="flex items-center justify-between gap-1">
            <span className="text-slate-500 dark:text-slate-400">Cakupan Sampel</span>
            <span className="font-mono tabular-nums text-slate-800 dark:text-slate-200">
              {config.maxTrainSamples > 0 ? formatNumber(effectiveTotalRows) : 'Semua'}
            </span>
          </div>
          <div className="flex items-center justify-between gap-1">
            <span className="text-slate-500 dark:text-slate-400">Maks Epoch</span>
            <span className="font-mono tabular-nums text-slate-800 dark:text-slate-200">
              {config.epochs}
            </span>
          </div>
          <div className="flex items-center justify-between gap-1">
            <span className="text-slate-500 dark:text-slate-400">Batch Size</span>
            <span className="font-mono tabular-nums text-slate-800 dark:text-slate-200">
              {config.batchSize}
            </span>
          </div>
          <div className="flex items-center justify-between gap-1">
            <span className="text-slate-500 dark:text-slate-400">Learning Rate</span>
            <span className="font-mono tabular-nums text-slate-800 dark:text-slate-200">
              {config.learningRate}
            </span>
          </div>
          <div className="flex items-center justify-between gap-1">
            <span className="text-slate-500 dark:text-slate-400">Optimizer</span>
            <span className="font-mono text-slate-800 dark:text-slate-200">
              {config.optimizer.toUpperCase()}
            </span>
          </div>
          <div className="flex items-center justify-between gap-1">
            <span className="text-slate-500 dark:text-slate-400">Dropout</span>
            <span className="font-mono tabular-nums text-slate-800 dark:text-slate-200">
              {config.dropout}
            </span>
          </div>
          <div className="flex items-center justify-between gap-1">
            <span className="text-slate-500 dark:text-slate-400">Val Split</span>
            <span className="font-mono tabular-nums text-slate-800 dark:text-slate-200">
              {Math.round(config.validationSplit * 100)}%
            </span>
          </div>
          <div className="flex items-center justify-between gap-1">
            <span className="text-slate-500 dark:text-slate-400">Early Stopping</span>
            <span
              className={`font-mono font-medium ${
                config.earlyStopping
                  ? 'text-emerald-600 dark:text-emerald-400'
                  : 'text-slate-500 dark:text-slate-400'
              }`}
            >
              {config.earlyStopping ? 'Aktif' : 'Nonaktif'}
            </span>
          </div>
          <div className="flex items-center justify-between gap-1">
            <span className="text-slate-500 dark:text-slate-400">Monitor Stop Val</span>
            <span className="font-mono text-slate-800 dark:text-slate-200">
              {config.earlyStopping ? config.earlyStoppingMonitor : '-'}
            </span>
          </div>
          <div className="flex items-center justify-between gap-1">
            <span className="text-slate-500 dark:text-slate-400">Patience / Delta</span>
            <span className="font-mono tabular-nums text-slate-800 dark:text-slate-200">
              {config.earlyStopping
                ? `${config.earlyStoppingPatience} ep · ${config.earlyStoppingMinDelta}`
                : '-'}
            </span>
          </div>
        </div>

        <div className="pt-2 border-t border-slate-200 dark:border-slate-800 text-[11px] flex items-center justify-between text-slate-600 dark:text-slate-400 font-mono tabular-nums">
          <span>Train: {formatNumber(estTrainCount)}</span>
          <span>·</span>
          <span>Val: {formatNumber(estValCount)}</span>
          <span>·</span>
          <span>Test: {formatNumber(estTestCount)}</span>
        </div>
      </div>

      {/* Train / Stop Action */}
      <div className="mt-5 flex items-center gap-3">
        {!isTraining ? (
          <button
            type="button"
            onClick={onStartTraining}
            className="flex-1 inline-flex items-center justify-center gap-2 py-2.5 px-4 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-medium transition-colors whitespace-nowrap"
          >
            <Play className="w-4 h-4" />
            <span>Train LSTM Model</span>
          </button>
        ) : (
          <button
            type="button"
            onClick={onStopTraining}
            className="flex-1 inline-flex items-center justify-center gap-2 py-2.5 px-4 rounded-lg bg-rose-600 hover:bg-rose-500 text-white text-sm font-medium transition-colors whitespace-nowrap"
          >
            <Square className="w-4 h-4" />
            <span>Hentikan Training</span>
          </button>
        )}

        {hasArtifact && !isTraining && (
          <button
            type="button"
            onClick={onProceedToEvaluation}
            className="inline-flex items-center gap-1.5 py-2.5 px-4 rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-800 dark:text-slate-200 text-sm font-medium transition-colors whitespace-nowrap shrink-0"
          >
            <span>Lihat Evaluasi</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        )}
      </div>

      {trainError && (
        <div className="mt-4 p-3 rounded-lg bg-rose-50 dark:bg-rose-950/40 border border-rose-300 dark:border-rose-800/60 flex items-start gap-2.5 text-xs text-rose-700 dark:text-rose-300">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-600 dark:text-rose-400" />
          <span>{trainError}</span>
        </div>
      )}
    </section>
  );
});

const LiveTrainingMonitor = React.memo<{
  isTraining: boolean;
  trainingPhase: string;
  batchProgress: BatchProgress | null;
  latestEpoch: EpochMetric | null;
  epochsTarget: number;
  elapsedMs: number;
  trainedArtifact: TrainedModelArtifact | null;
  supabaseSaveStatus?: SupabaseTrainingSaveStatus;
  activeBackendJob?: TrainingJobSnapshot | null;
  onResumeBackendJob?: (jobId: string) => void;
}>(({
  isTraining,
  trainingPhase,
  batchProgress,
  latestEpoch,
  epochsTarget,
  elapsedMs,
  trainedArtifact,
  supabaseSaveStatus,
  activeBackendJob,
  onResumeBackendJob,
}) => {
  let progressPct = 0;
  if (activeBackendJob && isTraining) {
    progressPct = Math.min(99, Math.max(1, Math.round(activeBackendJob.progressPct)));
  } else if (isTraining) {
    if (batchProgress && batchProgress.totalBatches > 0) {
      const completedEpochs = Math.max(0, batchProgress.epoch - 1);
      const frac = batchProgress.batch / batchProgress.totalBatches;
      progressPct = Math.min(
        99,
        Math.round(((completedEpochs + frac) / epochsTarget) * 100)
      );
    } else {
      progressPct = Math.min(
        99,
        Math.round(((latestEpoch?.epoch ?? 0) / epochsTarget) * 100)
      );
    }
  } else if (trainedArtifact) {
    progressPct = 100;
  }

  const stopBadge = trainedArtifact
    ? getStopReasonBadge(trainedArtifact.stopReason, trainedArtifact.earlyStoppedEpoch)
    : null;

  return (
    <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6 [contain:layout_style]">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Monitor Proses Training Model
            </h3>
            {!isTraining && stopBadge && (
              <span
                className={`text-[10px] font-mono px-2 py-0.5 rounded border ${stopBadge.className}`}
              >
                {stopBadge.label}
              </span>
            )}
            {!isTraining && trainedArtifact?.backendUsed && (
              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                Backend: {trainedArtifact.backendUsed.toUpperCase()}
              </span>
            )}
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            {isTraining
              ? trainingPhase
              : trainedArtifact
                ? trainedArtifact.stopReasonMessage
                  ? trainedArtifact.stopReasonMessage
                  : trainedArtifact.earlyStoppedEpoch
                    ? `Stop Val terpicu di Epoch ${trainedArtifact.earlyStoppedEpoch} (bobot terbaik dari Epoch ${trainedArtifact.bestEpoch ?? trainedArtifact.earlyStoppedEpoch}).`
                    : 'Pelatihan selesai. Konfigurasi dan riwayat training tersimpan untuk evaluasi.'
                : 'Tekan tombol Train LSTM Model untuk memulai pelatihan di browser.'}
          </p>
        </div>
        <div className="text-xs font-mono tabular-nums text-slate-700 dark:text-slate-300 shrink-0 text-right">
          {isTraining && batchProgress
            ? `Epoch ${batchProgress.epoch}/${batchProgress.totalEpochs} · Batch ${formatNumber(batchProgress.batch)}/${formatNumber(batchProgress.totalBatches)}`
            : `Epoch ${latestEpoch?.epoch ?? 0} / ${isTraining ? epochsTarget : trainedArtifact?.history.length ?? epochsTarget}`}
          {!isTraining && trainedArtifact?.bestEpoch && (
            <div className="text-[11px] text-slate-500 dark:text-slate-400">
              Best Epoch: {trainedArtifact.bestEpoch} · Last Epoch:{' '}
              {trainedArtifact.lastEpoch ?? trainedArtifact.history.length}
            </div>
          )}
        </div>
      </div>

      {/* Progress Bar */}
      <div className="w-full h-2 bg-slate-100 dark:bg-[#0B1120] rounded-full overflow-hidden border border-slate-200 dark:border-slate-800 mb-5">
        <div
          className={`h-full transition-[width] duration-150 ${
            isTraining ? 'bg-blue-500' : trainedArtifact ? 'bg-emerald-500' : 'bg-slate-300 dark:bg-slate-700'
          }`}
          style={{ width: `${progressPct}%` }}
        />
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
        <div className="p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
          <div className="text-[11px] text-slate-500 dark:text-slate-400">Training Accuracy</div>
          <div className="text-lg font-mono tabular-nums font-semibold text-emerald-600 dark:text-emerald-400 mt-1">
            {latestEpoch
              ? formatPercent(latestEpoch.acc)
              : isTraining && batchProgress
                ? formatPercent(batchProgress.acc)
                : '-'}
          </div>
        </div>
        <div className="p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
          <div className="text-[11px] text-slate-500 dark:text-slate-400">Validation Accuracy</div>
          <div className="text-lg font-mono tabular-nums font-semibold text-blue-600 dark:text-blue-400 mt-1">
            {latestEpoch ? formatPercent(latestEpoch.valAcc) : '-'}
          </div>
        </div>
        <div className="p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
          <div className="text-[11px] text-slate-500 dark:text-slate-400">Training Loss</div>
          <div className="text-lg font-mono tabular-nums font-semibold text-amber-600 dark:text-amber-400 mt-1">
            {latestEpoch && Number.isFinite(Number(latestEpoch.loss))
              ? Number(latestEpoch.loss).toFixed(4)
              : isTraining && batchProgress && Number.isFinite(Number(batchProgress.loss))
                ? Number(batchProgress.loss).toFixed(4)
                : '-'}
          </div>
        </div>
        <div className="p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
          <div className="text-[11px] text-slate-500 dark:text-slate-400">Validation Loss</div>
          <div className="text-lg font-mono tabular-nums font-semibold text-rose-600 dark:text-rose-400 mt-1">
            {latestEpoch && Number.isFinite(Number(latestEpoch.valLoss))
              ? Number(latestEpoch.valLoss).toFixed(4)
              : '-'}
          </div>
        </div>
        <div className="p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800 col-span-2 sm:col-span-1">
          <div className="text-[11px] text-slate-500 dark:text-slate-400">Training Duration</div>
          <div className="text-lg font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100 mt-1">
            {isTraining
              ? formatDuration(elapsedMs)
              : trainedArtifact
                ? formatDuration(trainedArtifact.trainingDurationMs)
                : '-'}
          </div>
        </div>
      </div>

      {/* Backend Execution Details (ETA, Checkpoint, Server RAM, Resume) */}
      {activeBackendJob && (
        <div className="mt-4 pt-3.5 border-t border-slate-200 dark:border-slate-800 space-y-2.5 text-[11px]">
          <div className="flex flex-wrap items-center justify-between gap-2 text-slate-600 dark:text-slate-400 font-mono">
            <span className="inline-flex items-center gap-1.5">
              <Server className="w-3.5 h-3.5 text-blue-600 dark:text-blue-400" />
              Job: {activeBackendJob.jobId.slice(0, 8)} · {activeBackendJob.backend}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <Clock className="w-3.5 h-3.5" />
              ETA: {isTraining && activeBackendJob.etaMs && activeBackendJob.etaMs > 0 ? formatDuration(activeBackendJob.etaMs) : '-'}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5" />
              RAM Server: {Number(activeBackendJob.memoryRssMb ?? 0).toFixed(0)} MB (bebas {Number(activeBackendJob.memoryFreeMb ?? 0).toFixed(0)} MB)
            </span>
            <span>
              Checkpoint: {activeBackendJob.lastCheckpointEpoch ? `Epoch ${activeBackendJob.lastCheckpointEpoch}` : 'Belum ada'}
            </span>
          </div>

          {!isTraining && activeBackendJob.canResume && onResumeBackendJob && (
            <div className="flex items-center justify-between gap-2 p-2.5 rounded-lg bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-800/60">
              <span className="text-amber-800 dark:text-amber-300">
                Checkpoint tersimpan di Epoch {activeBackendJob.lastCheckpointEpoch ?? 0}. Anda dapat melanjutkan training tanpa mengulang dari awal.
              </span>
              <button
                type="button"
                onClick={() => onResumeBackendJob(activeBackendJob.jobId)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-500 text-white font-medium whitespace-nowrap shrink-0"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Lanjutkan Checkpoint</span>
              </button>
            </div>
          )}

          {activeBackendJob.splitSummary && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1 font-mono text-[10px]">
              <div className="p-2 rounded bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
                <div className="text-slate-500">Total / Valid</div>
                <div className="text-slate-900 dark:text-slate-100 font-semibold mt-0.5">
                  {formatNumber(activeBackendJob.splitSummary.totalDatasetRows)} / {formatNumber(activeBackendJob.splitSummary.validRows)}
                </div>
              </div>
              <div className="p-2 rounded bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
                <div className="text-slate-500">Cakupan Dipilih</div>
                <div className="text-slate-900 dark:text-slate-100 font-semibold mt-0.5">
                  {formatNumber(activeBackendJob.splitSummary.selectedRows)} baris
                </div>
              </div>
              <div className="p-2 rounded bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
                <div className="text-slate-500">Train / Val / Test</div>
                <div className="text-slate-900 dark:text-slate-100 font-semibold mt-0.5">
                  {formatNumber(activeBackendJob.splitSummary.trainSize)} / {formatNumber(activeBackendJob.splitSummary.valSize)} / {formatNumber(activeBackendJob.splitSummary.testSize)}
                </div>
              </div>
              <div className="p-2 rounded bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
                <div className="text-slate-500">Dilewati (Skip)</div>
                <div className="text-slate-900 dark:text-slate-100 font-semibold mt-0.5">
                  {formatNumber(activeBackendJob.splitSummary.skipped.totalSkipped)} baris
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {supabaseSaveStatus && supabaseSaveStatus.state !== 'idle' && (
        <div
          className={`mt-4 px-3.5 py-2.5 rounded-lg border flex items-center gap-2 text-xs ${
            supabaseSaveStatus.state === 'saved'
              ? 'bg-emerald-50 dark:bg-emerald-950/30 border-emerald-200 dark:border-emerald-800/60 text-emerald-700 dark:text-emerald-300'
              : supabaseSaveStatus.state === 'error'
                ? 'bg-amber-50 dark:bg-amber-950/30 border-amber-200 dark:border-amber-800/60 text-amber-700 dark:text-amber-300'
                : 'bg-blue-50 dark:bg-blue-950/30 border-blue-200 dark:border-blue-800/60 text-blue-700 dark:text-blue-300'
          }`}
        >
          {supabaseSaveStatus.state === 'saved' ? (
            <CheckCircle2 className="w-3.5 h-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" />
          ) : supabaseSaveStatus.state === 'error' ? (
            <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
          ) : (
            <div className="w-3 h-3 rounded-full border-2 border-blue-600 border-t-transparent animate-spin shrink-0" />
          )}
          <span>{supabaseSaveStatus.message}</span>
        </div>
      )}
    </div>
  );
});

const LiveTrainingCharts = React.memo<{
  activeHistory: EpochMetric[];
  chart: ChartThemeType;
}>(({ activeHistory, chart }) => {
  const [chartsReady, setChartsReady] = React.useState(false);

  React.useEffect(() => {
    let rafId = 0;
    const timer = setTimeout(() => {
      rafId = requestAnimationFrame(() => setChartsReady(true));
    }, 50);
    return () => {
      clearTimeout(timer);
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, []);

  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
      <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5 [contain:layout_style]">
        <h4 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-3">
          Training vs Validation Accuracy
        </h4>
        <div className="h-56 w-full">
          {activeHistory.length > 0 ? (
            chartsReady ? (
              <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={300}>
                <LineChart data={activeHistory}>
                  <CartesianGrid strokeDasharray="3 3" stroke={chart.gridStroke} />
                  <XAxis dataKey="epoch" tick={{ fill: chart.tickFill, fontSize: 11 }} stroke={chart.axisStroke} />
                  <YAxis
                    domain={[0, 1]}
                    tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
                    tick={{ fill: chart.tickFill, fontSize: 11 }}
                    stroke={chart.axisStroke}
                  />
                  <Tooltip
                    formatter={(v) => formatPercent(Number(v ?? 0))}
                    contentStyle={chart.tooltipStyle}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px', color: chart.legendStyle.color }} />
                  <Line
                    type="monotone"
                    dataKey="acc"
                    name="Train Acc"
                    stroke="#10B981"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="valAcc"
                    name="Val Acc"
                    stroke="#3B82F6"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-400 bg-slate-50 dark:bg-[#0B1120] rounded-lg">
                Memuat kurva akurasi...
              </div>
            )
          ) : (
            <div className="h-full flex items-center justify-center text-xs text-slate-500">
              Kurva akurasi akan muncul saat epoch pertama selesai
            </div>
          )}
        </div>
      </div>

      <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5 [contain:layout_style]">
        <h4 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-3">
          Training vs Validation Loss
        </h4>
        <div className="h-56 w-full">
          {activeHistory.length > 0 ? (
            chartsReady ? (
              <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={300}>
                <LineChart data={activeHistory}>
                  <CartesianGrid strokeDasharray="3 3" stroke={chart.gridStroke} />
                  <XAxis dataKey="epoch" tick={{ fill: chart.tickFill, fontSize: 11 }} stroke={chart.axisStroke} />
                  <YAxis tick={{ fill: chart.tickFill, fontSize: 11 }} stroke={chart.axisStroke} />
                  <Tooltip
                    formatter={(v) => Number(v ?? 0).toFixed(4)}
                    contentStyle={chart.tooltipStyle}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px', color: chart.legendStyle.color }} />
                  <Line
                    type="monotone"
                    dataKey="loss"
                    name="Train Loss"
                    stroke="#F59E0B"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="valLoss"
                    name="Val Loss"
                    stroke="#F43F5E"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-400 bg-slate-50 dark:bg-[#0B1120] rounded-lg">
                Memuat kurva loss...
              </div>
            )
          ) : (
            <div className="h-full flex items-center justify-center text-xs text-slate-500">
              Kurva loss akan muncul saat epoch pertama selesai
            </div>
          )}
        </div>
      </div>
    </div>
  );
});

const TrainingRunsTable = React.memo<{ trainingRuns: TrainedModelArtifact[] }>(({ trainingRuns }) => {
  if (trainingRuns.length === 0) return null;
  return (
    <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl overflow-hidden [contain:layout_style] [content-visibility:auto] [contain-intrinsic-size:auto_240px]">
      <div className="p-5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
        <div>
          <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
            Riwayat Eksperimen Training Model
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            Perbandingan konfigurasi hyperparameter dan hasil evaluasi antar eksperimen untuk dokumentasi penelitian.
          </p>
        </div>
        <span className="text-xs font-mono text-slate-500 dark:text-slate-400">
          {trainingRuns.length} eksperimen tersimpan
        </span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0B1120]/70 text-xs font-medium text-slate-600 dark:text-slate-400">
              <th className="py-3 px-4">Run</th>
              <th className="py-3 px-4">Arsitektur & Hyperparameter</th>
              <th className="py-3 px-4 text-right">Split (Train/Val/Test)</th>
              <th className="py-3 px-4 text-right">Epoch</th>
              <th className="py-3 px-4 text-right">Durasi</th>
              <th className="py-3 px-4 text-right">Test Accuracy</th>
              <th className="py-3 px-4 text-right">Macro F1</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200 dark:divide-slate-800/70 text-xs">
            {trainingRuns.map((run, idx) => {
              const badge = getStopReasonBadge(run.stopReason, run.earlyStoppedEpoch);
              return (
                <tr key={`${run.trainedAt}-${idx}`} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                  <td className="py-3 px-4 font-mono text-slate-800 dark:text-slate-200 whitespace-nowrap">
                    <div className="inline-flex items-center gap-1.5">
                      {idx === 0 && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />}
                      <span>#{trainingRuns.length - idx}</span>
                    </div>
                    <div className="mt-1">
                      <span className={`inline-block text-[10px] px-1.5 py-0.5 rounded border ${badge.className}`}>
                        {badge.label}
                      </span>
                    </div>
                  </td>
                  <td className="py-3 px-4 font-mono text-slate-700 dark:text-slate-300">
                    <div>
                      <span className="font-semibold text-blue-600 dark:text-blue-400">
                        [{getSpeedPresetLabel(run.config.speedPreset)}]
                      </span>{' '}
                      Emb {run.config.embeddingDim} · LSTM {run.config.lstmUnits} · Drop{' '}
                      {run.config.dropout} · {run.config.optimizer.toUpperCase()} (lr{' '}
                      {run.config.learningRate}) · Batch {run.config.batchSize}
                    </div>
                    {run.config.earlyStopping && (
                      <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
                        StopVal({run.config.earlyStoppingMonitor}, p={run.config.earlyStoppingPatience}, delta={run.config.earlyStoppingMinDelta})
                      </div>
                    )}
                  </td>
                  <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-700 dark:text-slate-300">
                    {formatNumber(run.trainSize)} / {formatNumber(run.valSize)} /{' '}
                    {formatNumber(run.testSize)}
                  </td>
                  <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-700 dark:text-slate-300">
                    {run.lastEpoch ?? run.history.length}/{run.config.epochs}
                    {run.bestEpoch ? ` (best@${run.bestEpoch})` : ''}
                  </td>
                  <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-700 dark:text-slate-300">
                    {formatDuration(run.trainingDurationMs)}
                  </td>
                  <td className="py-3 px-4 font-mono tabular-nums text-right font-semibold text-emerald-600 dark:text-emerald-400">
                    {formatPercent(run.evaluation.accuracy)}
                  </td>
                  <td className="py-3 px-4 font-mono tabular-nums text-right font-semibold text-blue-600 dark:text-blue-400">
                    {formatPercent(run.evaluation.macroAvg.f1Score)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
});

export const ModelingView: React.FC<ModelingViewProps> = React.memo(({
  totalRowsCount = 0,
  validRowsCount,
  activeDatasetName,
  activeDatasetVersion = 1,
  uniqueSentiments,
  uniqueAspects,
  config,
  isTraining,
  trainingPhase,
  batchProgress,
  liveHistory,
  elapsedMs,
  trainError,
  trainedArtifact,
  hasLiveTfModel = false,
  trainingRuns,
  supabaseSaveStatus,
  savedSupabaseModels = [],
  activeLoadedModelId = null,
  isLoadingSavedModel = false,
  modelWarningMessage = null,
  modelDatasetMismatch = null,
  onSelectModelSourceDataset,
  onDismissModelWarning,
  onUpdateConfig,
  onStartTraining,
  onStopTraining,
  onSaveModelToSupabase,
  onLoadSavedModel,
  onDeleteSavedModel,
  deletingModelId = null,
  onRefreshSavedModels,
  onPredictSingleReview,
  onGoToDataset,
  onProceedToEvaluation,
  backendCapabilities = null,
  activeBackendJob = null,
  recentBackendJobs = [],
  onResumeBackendJob,
  onReconnectBackendJob,
  onRefreshBackendJobs,
}) => {
  const { isDark } = useTheme();
  const chart = useMemo(() => getChartTheme(isDark), [isDark]);

  const [modelNameInput, setModelNameInput] = React.useState('');
  const [simText, setSimText] = React.useState('');
  const [simAspect, setSimAspect] = React.useState('');
  const [simResult, setSimResult] = React.useState<LivePredictionResult | null>(null);
  const [simError, setSimError] = React.useState<string | null>(null);
  const [isSimulating, setIsSimulating] = React.useState(false);

  const predictionSectionRef = React.useRef<HTMLElement | null>(null);
  const predictionInputRef = React.useRef<HTMLInputElement | null>(null);

  const focusPredictionTester = React.useCallback(() => {
    predictionSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    setTimeout(() => {
      predictionInputRef.current?.focus();
    }, 220);
  }, []);

  React.useEffect(() => {
    setSimResult(null);
    setSimError(null);
    if (trainedArtifact) {
      const base = (trainedArtifact.datasetName || activeDatasetName || 'absa_dataset')
        .replace(/\.csv$/i, '')
        .replace(/[^a-zA-Z0-9_-]/g, '_');
      setModelNameInput(
        trainedArtifact.modelName ||
          `LSTM_${base}_${trainedArtifact.config.aspectConditioning === 'dual_embedding' ? 'Dual' : 'Prefix'}`
      );
      if (trainedArtifact.aspects.length > 0) {
        setSimAspect((prev) =>
          prev && trainedArtifact.aspects.includes(prev) ? prev : trainedArtifact.aspects[0]
        );
      }
    }
  }, [trainedArtifact, activeDatasetName]);

  const activeHistory = useMemo(
    () => (liveHistory.length > 0 ? liveHistory : trainedArtifact?.history ?? []),
    [liveHistory, trainedArtifact]
  );

  const latestEpoch =
    activeHistory.length > 0 ? activeHistory[activeHistory.length - 1] : null;

  const handleRunSimulation = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!onPredictSingleReview || !simText.trim() || !simAspect) return;
    setIsSimulating(true);
    setSimError(null);
    try {
      const res = await onPredictSingleReview(simText.trim(), simAspect);
      setSimResult(res);
    } catch (err) {
      setSimError(err instanceof Error ? err.message : 'Gagal menjalankan prediksi model.');
    } finally {
      setIsSimulating(false);
    }
  };

  if (validRowsCount === 0 && savedSupabaseModels.length === 0 && !trainedArtifact) {
    return (
      <EmptyStatePanel
        variant="no-dataset"
        title="Dataset Belum Siap Dilatih"
        description="Pilih dataset CSV dari sidebar Supabase atau unggah file CSV baru terlebih dahulu sebelum melatih model ABSA-LSTM."
        actionLabel="Buka Dataset Management"
        onAction={onGoToDataset}
      />
    );
  }

  return (
    <div className="space-y-6">
      <PipelineStrip />

      {/* Backend Capability Status Strip */}
      {backendCapabilities && (
        <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl px-5 py-3.5 flex flex-wrap items-center justify-between gap-3 text-xs">
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5 font-semibold text-slate-900 dark:text-slate-100">
              <Server className="w-4 h-4 text-blue-600 dark:text-blue-400" />
              Engine Training Aktif:
            </span>
            <span className="font-mono px-2 py-0.5 rounded bg-blue-50 dark:bg-blue-950/40 text-blue-700 dark:text-blue-300 border border-blue-200 dark:border-blue-800/60">
              {backendCapabilities.activeDefaultBackend === 'python_keras'
                ? 'Python TensorFlow/Keras'
                : 'Node Sparse ABSA-LSTM'}
            </span>
            {backendCapabilities.pythonServiceMessage && (
              <span className="text-[11px] text-slate-500 dark:text-slate-400">
                {backendCapabilities.pythonServiceMessage}
              </span>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-4 text-[11px] font-mono text-slate-600 dark:text-slate-400">
            <span>{backendCapabilities.cpuCount ?? 1} CPU</span>
            <span>RAM bebas {Number(backendCapabilities.freeMemMb ?? 0).toFixed(0)} / {Number(backendCapabilities.totalMemMb ?? 0).toFixed(0)} MB</span>
            <span>Supabase: {backendCapabilities.supabaseConfigured ? backendCapabilities.supabaseKeyMode : 'off'}</span>
          </div>
        </section>
      )}

      {/* Warning Banner: Missing / Deleted Source Dataset */}
      {modelWarningMessage && (
        <div className="bg-amber-50 dark:bg-amber-950/30 border border-amber-300 dark:border-amber-800/70 rounded-xl p-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div className="flex items-start gap-2.5 text-xs text-amber-800 dark:text-amber-300">
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
            <span>{modelWarningMessage}</span>
          </div>
          {onDismissModelWarning && (
            <button
              type="button"
              onClick={onDismissModelWarning}
              className="px-3 py-1.5 rounded-lg border border-amber-300 dark:border-amber-700 text-xs font-medium text-amber-800 dark:text-amber-200 hover:bg-amber-100 dark:hover:bg-amber-900/40 shrink-0 self-end sm:self-center"
            >
              Tutup
            </button>
          )}
        </div>
      )}

      {/* Mismatch Banner: Active Model belongs to a different Dataset or Version */}
      {modelDatasetMismatch && (
        <div className="bg-blue-50 dark:bg-blue-950/30 border border-blue-200 dark:border-blue-800/70 rounded-xl p-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div className="flex items-start gap-2.5 text-xs text-blue-800 dark:text-blue-200">
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-blue-600 dark:text-blue-400" />
            <div>
              <span className="font-semibold">Sinkronisasi Dataset & Model:</span>{' '}
              Model aktif (<span className="font-mono">{modelDatasetMismatch.modelName}</span>) dilatih pada dataset{' '}
              <span className="font-mono">{modelDatasetMismatch.modelDatasetName}</span> (v
              {modelDatasetMismatch.modelDatasetVersion}), berbeda dengan dataset aktif di dashboard saat ini (
              <span className="font-mono">{modelDatasetMismatch.activeDatasetName}</span> v
              {modelDatasetMismatch.activeDatasetVersion}).{' '}
              {modelDatasetMismatch.isDeletedSource
                ? 'Dataset sumber model telah dihapus dari Supabase.'
                : 'Anda tetap dapat memakai model aktif untuk prediksi atau melatih ulang pada dataset baru.'}
            </div>
          </div>
          {modelDatasetMismatch.sourceDatasetAvailable && onSelectModelSourceDataset && (
            <button
              type="button"
              onClick={onSelectModelSourceDataset}
              className="px-3.5 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-medium whitespace-nowrap shrink-0"
            >
              Muat Dataset Sumber Model
            </button>
          )}
        </div>
      )}

      {validRowsCount > 0 ? (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
          <HyperparameterPanel
            totalRowsCount={totalRowsCount}
            validRowsCount={validRowsCount}
            activeDatasetName={activeDatasetName}
            config={config}
            isTraining={isTraining}
            hasArtifact={Boolean(trainedArtifact)}
            trainError={trainError}
            onUpdateConfig={onUpdateConfig}
            onStartTraining={onStartTraining}
            onStopTraining={onStopTraining}
            onProceedToEvaluation={onProceedToEvaluation}
          />

          <section className="xl:col-span-7 space-y-6">
            <LiveTrainingMonitor
              isTraining={isTraining}
              trainingPhase={trainingPhase}
              batchProgress={batchProgress}
              latestEpoch={latestEpoch}
              epochsTarget={config.epochs}
              elapsedMs={elapsedMs}
              trainedArtifact={trainedArtifact}
              supabaseSaveStatus={supabaseSaveStatus}
              activeBackendJob={activeBackendJob}
              onResumeBackendJob={onResumeBackendJob}
            />

            <LiveTrainingCharts activeHistory={activeHistory} chart={chart} />
          </section>
        </div>
      ) : (
        <EmptyStatePanel
          variant="no-dataset"
          title="Dataset Aktif Belum Dipilih"
          description="Pilih dataset CSV dari sidebar kiri atau unggah CSV baru untuk melatih model baru. Anda juga tetap dapat membuka model tersimpan di bawah ini."
          actionLabel="Buka Dataset Management"
          onAction={onGoToDataset}
        />
      )}

      {/* Save Trained Model & Live Prediction Test */}
      {trainedArtifact && !isTraining && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
          {onSaveModelToSupabase && (
            <section className="xl:col-span-6 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5 [contain:layout_style]">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Simpan Model & Hasil Training (Supabase)
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
                Menyimpan bobot LSTM, tokenizer, vocabulary ({formatNumber(trainedArtifact.vocabSize)} kata), label encoder, konfigurasi, dan metrik evaluasi terkait dataset{' '}
                <span className="font-mono text-slate-700 dark:text-slate-300">
                  {trainedArtifact.datasetName || activeDatasetName || 'aktif'} (v{trainedArtifact.datasetVersion ?? activeDatasetVersion})
                </span>.
              </p>

              <div className="mt-4 flex flex-col sm:flex-row gap-2.5">
                <input
                  type="text"
                  value={modelNameInput}
                  onChange={(e) => setModelNameInput(e.target.value)}
                  placeholder="Nama model eksperimen..."
                  className="flex-1 bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
                <button
                  type="button"
                  disabled={
                    !modelNameInput.trim() || supabaseSaveStatus?.state === 'saving'
                  }
                  onClick={() => onSaveModelToSupabase(modelNameInput.trim())}
                  className="inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-45 text-white text-xs font-medium transition-colors whitespace-nowrap shrink-0"
                >
                  <Save className="w-3.5 h-3.5" />
                  <span>
                    {supabaseSaveStatus?.state === 'saving'
                      ? 'Menyimpan Model...'
                      : 'Save Model'}
                  </span>
                </button>
              </div>
            </section>
          )}

          {onPredictSingleReview && (
            <section
              ref={predictionSectionRef}
              className="xl:col-span-6 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5 [contain:layout_style]"
            >
              <div className="flex items-center justify-between gap-2 mb-1">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-1.5">
                  <Sparkles className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                  <span>Uji Model Aktif (Preprocessing + Tokenizer Konsisten)</span>
                </h3>
                <span
                  className={`text-[11px] font-mono px-2 py-0.5 rounded ${
                    hasLiveTfModel
                      ? 'bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300'
                      : 'bg-amber-50 dark:bg-amber-950/40 text-amber-700 dark:text-amber-300'
                  }`}
                >
                  {hasLiveTfModel ? 'Bobot LSTM Aktif' : 'Hanya Metrik (Tanpa Bobot)'}
                </span>
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400 mb-3">
                Uji klasifikasi langsung memakai vocabulary ({formatNumber(trainedArtifact.vocabSize)} kata), label encoder ({trainedArtifact.labels.join(', ')}), &amp; preprocessing yang tersimpan pada model{' '}
                <span className="font-mono text-slate-700 dark:text-slate-300">
                  {trainedArtifact.modelName || 'ABSA-LSTM'}
                </span>.
              </p>

              <form onSubmit={handleRunSimulation} className="space-y-2.5">
                <div className="flex flex-col sm:flex-row gap-2">
                  <input
                    ref={predictionInputRef}
                    type="text"
                    value={simText}
                    onChange={(e) => setSimText(e.target.value)}
                    disabled={!hasLiveTfModel || isSimulating}
                    placeholder="Contoh: Aplikasi sering error saat scan QR sertifikat..."
                    className="flex-1 bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:opacity-50"
                  />
                  <select
                    value={simAspect}
                    onChange={(e) => setSimAspect(e.target.value)}
                    disabled={!hasLiveTfModel || isSimulating}
                    className="bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500 sm:max-w-[160px] disabled:opacity-50"
                  >
                    {trainedArtifact.aspects.slice(0, 30).map((asp) => (
                      <option key={asp} value={asp}>
                        {asp}
                      </option>
                    ))}
                  </select>
                  <button
                    type="submit"
                    disabled={!hasLiveTfModel || !simText.trim() || !simAspect || isSimulating}
                    className="px-4 py-2 rounded-lg bg-slate-900 dark:bg-slate-100 text-white dark:text-slate-900 text-xs font-medium hover:opacity-90 disabled:opacity-40 whitespace-nowrap"
                  >
                    {isSimulating ? 'Memprediksi...' : 'Prediksi'}
                  </button>
                </div>

                {simError && (
                  <div className="text-xs text-rose-600 dark:text-rose-400">{simError}</div>
                )}

                {simResult && (
                  <div className="p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800 text-xs space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="text-slate-500 dark:text-slate-400">Hasil Sentimen:</span>
                      <span
                        className={`font-mono font-semibold ${getSentimentTextClass(
                          simResult.predictedSentiment
                        )}`}
                      >
                        {simResult.predictedSentiment} ({formatPercent(simResult.confidence, 1)})
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-500 dark:text-slate-400 font-mono truncate">
                      Preprocess: {simResult.processedText || '-'}
                    </div>
                  </div>
                )}
              </form>
            </section>
          )}
        </div>
      )}

      <TrainingRunsTable trainingRuns={trainingRuns} />

      {/* Recent Backend Training Jobs (Reconnect / Resume after refresh) */}
      {recentBackendJobs.length > 0 && (
        <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl overflow-hidden [contain:layout_style]">
          <div className="p-5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Antrian & Riwayat Job Training Server
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                Job tetap berjalan di server meskipun halaman di-refresh. Hubungkan kembali atau lanjutkan dari checkpoint kapan saja.
              </p>
            </div>
            {onRefreshBackendJobs && (
              <button
                type="button"
                onClick={onRefreshBackendJobs}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 text-xs text-slate-700 dark:text-slate-200"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                <span>Refresh</span>
              </button>
            )}
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0B1120]/70 font-medium text-slate-600 dark:text-slate-400">
                  <th className="py-2.5 px-4">Job / Backend</th>
                  <th className="py-2.5 px-4">Dataset</th>
                  <th className="py-2.5 px-4">Status</th>
                  <th className="py-2.5 px-4 text-right">Cakupan</th>
                  <th className="py-2.5 px-4 text-right">Epoch</th>
                  <th className="py-2.5 px-4 text-right">Aksi</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800/70">
                {recentBackendJobs.slice(0, 8).map((job) => (
                  <tr key={job.jobId} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                    <td className="py-2.5 px-4 font-mono">
                      <div className="font-semibold text-slate-900 dark:text-slate-100">
                        {job.jobId.slice(0, 8)}
                      </div>
                      <div className="text-[10px] text-slate-500">{job.backend}</div>
                    </td>
                    <td className="py-2.5 px-4">
                      <div className="font-medium text-slate-800 dark:text-slate-200 truncate max-w-[180px]">
                        {job.datasetName}
                      </div>
                      <div className="text-[10px] font-mono text-slate-500">v{job.datasetVersion} · seed {job.randomSeed}</div>
                    </td>
                    <td className="py-2.5 px-4 font-mono text-[11px]">{job.status}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">
                      {job.sampleScope > 0 ? formatNumber(job.sampleScope) : 'Full'}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">
                      {job.currentEpoch}/{job.totalEpochs}
                    </td>
                    <td className="py-2.5 px-4 text-right whitespace-nowrap space-x-2">
                      {job.canResume && onResumeBackendJob && job.status !== 'completed' && (
                        <button
                          type="button"
                          onClick={() => onResumeBackendJob(job.jobId)}
                          className="px-2.5 py-1 rounded bg-amber-600 hover:bg-amber-500 text-white text-[11px] font-medium"
                        >
                          Resume
                        </button>
                      )}
                      {onReconnectBackendJob && (
                        <button
                          type="button"
                          onClick={() => onReconnectBackendJob(job)}
                          className="px-2.5 py-1 rounded border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 text-[11px]"
                        >
                          Pantau
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Saved Models & Training Sessions from Supabase (view + reload) */}
      <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl overflow-hidden [contain:layout_style]">
        <div className="p-5 border-b border-slate-200 dark:border-slate-800 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Model & Riwayat Training Tersimpan (Supabase)
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Buka kembali model LSTM yang sudah dilatih beserta tokenizer, preprocessing, dan metrik evaluasinya.
            </p>
          </div>
          <div className="flex items-center gap-3 shrink-0">
            <span className="text-xs font-mono text-slate-500 dark:text-slate-400">
              {savedSupabaseModels.length} model tersimpan
            </span>
            {onRefreshSavedModels && (
              <button
                type="button"
                onClick={onRefreshSavedModels}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 text-xs text-slate-700 dark:text-slate-200 transition-colors"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                <span>Refresh</span>
              </button>
            )}
          </div>
        </div>

        {savedSupabaseModels.length === 0 ? (
          <div className="p-6 text-center text-xs text-slate-500 dark:text-slate-400">
            Belum ada model atau riwayat training tersimpan di Supabase.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0B1120]/70 font-medium text-slate-600 dark:text-slate-400">
                  <th className="py-3 px-4">Model</th>
                  <th className="py-3 px-4">Dataset & Versi</th>
                  <th className="py-3 px-4">Arsitektur</th>
                  <th className="py-3 px-4 text-right">Split (Train/Val/Test)</th>
                  <th className="py-3 px-4 text-right">Accuracy</th>
                  <th className="py-3 px-4 text-right">Macro F1</th>
                  <th className="py-3 px-4 text-right">Aksi</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800/70">
                {savedSupabaseModels.map((row) => {
                  const isActiveLoaded = activeLoadedModelId === row.id;
                  return (
                    <tr
                      key={row.id}
                      className={
                        isActiveLoaded
                          ? 'bg-blue-50/50 dark:bg-blue-950/20'
                          : 'hover:bg-slate-50 dark:hover:bg-slate-800/30'
                      }
                    >
                      <td className="py-3 px-4">
                        <div className="font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                          <span>{row.modelName}</span>
                          {isActiveLoaded && (
                            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-blue-600 text-white">
                              Aktif
                            </span>
                          )}
                        </div>
                        <div className="text-[11px] text-slate-500 dark:text-slate-400 font-mono mt-0.5">
                          {new Date(row.createdAt).toLocaleString('id-ID')} ·{' '}
                          {row.hasWeights ? 'Dengan Bobot LSTM' : 'Metrik & Config'}
                        </div>
                      </td>
                      <td className="py-3 px-4 text-slate-700 dark:text-slate-300">
                        <div className="font-medium">{row.datasetName}</div>
                        <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
                          v{row.datasetVersion} · Vocab {formatNumber(row.vocabSize)}
                        </div>
                        {(row.datasetDeletedAt || !row.datasetId) && (
                          <div className="text-[11px] text-amber-600 dark:text-amber-400 mt-0.5">
                            Dataset sumber tidak tersedia / dihapus
                          </div>
                        )}
                      </td>
                      <td className="py-3 px-4 font-mono text-slate-600 dark:text-slate-300">
                        <div>{row.aspectConditioning}</div>
                        <div className="text-[11px] text-slate-500 dark:text-slate-400">
                          {row.epochsCompleted} epoch · {formatDuration(row.trainingDurationMs)}
                          {row.speedPreset ? ` · ${getSpeedPresetLabel(row.speedPreset)}` : ''}
                        </div>
                        {row.stopReason && (
                          <div className="mt-1">
                            <span
                              className={`inline-block text-[10px] px-1.5 py-0.5 rounded border ${
                                getStopReasonBadge(row.stopReason, row.bestEpoch ?? undefined).className
                              }`}
                            >
                              {getStopReasonBadge(row.stopReason, row.bestEpoch ?? undefined).label}
                            </span>
                          </div>
                        )}
                      </td>
                      <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-700 dark:text-slate-300">
                        {formatNumber(row.trainSize)} / {formatNumber(row.valSize)} /{' '}
                        {formatNumber(row.testSize)}
                      </td>
                      <td className="py-3 px-4 font-mono tabular-nums text-right font-semibold text-emerald-600 dark:text-emerald-400">
                        {formatPercent(row.accuracy)}
                      </td>
                      <td className="py-3 px-4 font-mono tabular-nums text-right font-semibold text-blue-600 dark:text-blue-400">
                        {formatPercent(row.macroF1)}
                      </td>
                      <td className="py-3 px-4 text-right whitespace-nowrap">
                        <div className="inline-flex items-center justify-end gap-2">
                          {onLoadSavedModel && (
                            <button
                              type="button"
                              disabled={isLoadingSavedModel}
                              onClick={() => onLoadSavedModel(row)}
                              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium transition-colors disabled:opacity-45 ${
                                isActiveLoaded
                                  ? 'border-blue-300 dark:border-blue-500/40 bg-blue-50 dark:bg-blue-600/15 text-blue-700 dark:text-blue-300'
                                  : 'border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-800 dark:text-slate-200'
                              }`}
                            >
                              <Download className="w-3 h-3" />
                              <span>{isActiveLoaded ? 'Dimuat' : 'Muat Model'}</span>
                            </button>
                          )}
                          {isActiveLoaded && hasLiveTfModel && onPredictSingleReview && (
                            <button
                              type="button"
                              onClick={focusPredictionTester}
                              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 dark:bg-slate-100 text-white dark:text-slate-900 hover:opacity-90 text-xs font-medium transition-opacity"
                            >
                              <Sparkles className="w-3 h-3" />
                              <span>Gunakan untuk Prediksi</span>
                            </button>
                          )}
                          {onDeleteSavedModel && (
                            <button
                              type="button"
                              disabled={isLoadingSavedModel || deletingModelId === row.id}
                              onClick={() => onDeleteSavedModel(row)}
                              title={`Hapus model ${row.modelName}`}
                              aria-label={`Hapus model ${row.modelName}`}
                              className="p-1.5 rounded-lg border border-transparent text-slate-400 hover:text-rose-600 dark:hover:text-rose-400 hover:bg-rose-50 dark:hover:bg-rose-950/30 hover:border-rose-200 dark:hover:border-rose-800/50 disabled:opacity-40 transition-colors"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
});
