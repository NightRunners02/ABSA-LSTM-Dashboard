import React from 'react';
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
import { Play, Square, ArrowRight, AlertTriangle, CheckCircle2 } from 'lucide-react';
import {
  BatchProgress,
  EpochMetric,
  LstmConfig,
  OptimizerName,
  TrainedModelArtifact,
} from '../types/absa';
import { formatDuration, formatNumber, formatPercent } from '../utils/formatters';
import { getChartTheme, useTheme } from '../context/ThemeContext';
import { EmptyStatePanel } from './EmptyStatePanel';

interface ModelingViewProps {
  validRowsCount: number;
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
  trainingRuns: TrainedModelArtifact[];
  onUpdateConfig: (config: LstmConfig) => void;
  onStartTraining: () => void;
  onStopTraining: () => void;
  onGoToDataset: () => void;
  onProceedToEvaluation: () => void;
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

export const ModelingView: React.FC<ModelingViewProps> = React.memo(({
  validRowsCount,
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
  trainingRuns,
  onUpdateConfig,
  onStartTraining,
  onStopTraining,
  onGoToDataset,
  onProceedToEvaluation,
}) => {
  const { isDark } = useTheme();
  const chart = getChartTheme(isDark);

  if (validRowsCount === 0) {
    return (
      <EmptyStatePanel
        variant="no-dataset"
        title="Dataset Belum Siap Dilatih"
        description="Unggah dan validasi DF_PeduliLindungi_ABSA.csv terlebih dahulu sebelum mengonfigurasi arsitektur dan melatih model ABSA-LSTM."
        actionLabel="Buka Dataset Management"
        onAction={onGoToDataset}
      />
    );
  }

  const effectiveTotalRows =
    config.maxTrainSamples > 0
      ? Math.min(validRowsCount, config.maxTrainSamples)
      : validRowsCount;

  const activeHistory =
    liveHistory.length > 0 ? liveHistory : trainedArtifact?.history ?? [];
  const latestEpoch =
    activeHistory.length > 0 ? activeHistory[activeHistory.length - 1] : null;

  let progressPct = 0;
  if (isTraining) {
    if (batchProgress && batchProgress.totalBatches > 0) {
      const completedEpochs = Math.max(0, batchProgress.epoch - 1);
      const frac = batchProgress.batch / batchProgress.totalBatches;
      progressPct = Math.min(
        99,
        Math.round(((completedEpochs + frac) / config.epochs) * 100)
      );
    } else {
      progressPct = Math.min(
        99,
        Math.round(((latestEpoch?.epoch ?? 0) / config.epochs) * 100)
      );
    }
  } else if (trainedArtifact) {
    progressPct = 100;
  }

  const estTestCount = Math.round(effectiveTotalRows * config.testSplit);
  const estTrainPool = effectiveTotalRows - estTestCount;
  const estValCount = Math.round(estTrainPool * config.validationSplit);
  const estTrainCount = estTrainPool - estValCount;

  const updateField = <K extends keyof LstmConfig>(key: K, value: LstmConfig[K]) => {
    onUpdateConfig({ ...config, [key]: value });
  };

  return (
    <div className="space-y-6">
      {/* Architecture Pipeline Strip */}
      <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3 mb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Arsitektur Pemodelan ABSA-LSTM (TensorFlow.js)
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Model mempelajari konteks gabungan antara teks ulasan dan kategori aspek untuk mengklasifikasikan {uniqueSentiments.length} kelas sentimen aktual ({uniqueSentiments.join(', ')}).
            </p>
          </div>
          <div className="text-xs font-mono text-slate-700 dark:text-slate-300 shrink-0">
            {formatNumber(validRowsCount)} sampel valid · {uniqueAspects.length} aspek · {uniqueSentiments.length} kelas
          </div>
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

      {/* Hyperparameters + Live Training Panel */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        {/* Configuration Panel */}
        <section className="xl:col-span-5 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6">
          <div className="flex flex-wrap items-start justify-between gap-2 mb-4">
            <div>
              <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100 mb-1">
                Konfigurasi Hyperparameter LSTM
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Atur parameter tokenisasi, layer jaringan, pembagian data, dan Stop Val.
              </p>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={isTraining}
                onClick={() =>
                  onUpdateConfig({
                    ...config,
                    maxSeqLen: 28,
                    embeddingDim: 32,
                    lstmUnits: 32,
                    batchSize: validRowsCount > 50000 ? 512 : 256,
                    learningRate: 0.003,
                    epochs: 8,
                    earlyStopping: true,
                    earlyStoppingPatience: 2,
                    restoreBestWeights: true,
                  })
                }
                className="px-2.5 py-1 rounded-md text-[11px] font-medium bg-blue-50 dark:bg-blue-600/15 text-blue-600 dark:text-blue-400 border border-blue-200 dark:border-blue-500/30 hover:bg-blue-100 dark:hover:bg-blue-600/25 disabled:opacity-50"
              >
                Mode Cepat
              </button>
              <button
                type="button"
                disabled={isTraining}
                onClick={() =>
                  onUpdateConfig({
                    ...config,
                    maxSeqLen: 45,
                    embeddingDim: 64,
                    lstmUnits: 64,
                    batchSize: validRowsCount > 50000 ? 256 : 128,
                    learningRate: 0.001,
                    epochs: 12,
                    earlyStopping: true,
                    earlyStoppingPatience: 3,
                    restoreBestWeights: true,
                  })
                }
                className="px-2.5 py-1 rounded-md text-[11px] font-medium bg-slate-100 dark:bg-[#0B1120] text-slate-700 dark:text-slate-300 border border-slate-200 dark:border-slate-700 hover:bg-slate-200 dark:hover:bg-slate-800 disabled:opacity-50"
              >
                Standar
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-xs text-slate-700 dark:text-slate-300 mb-1.5" htmlFor="max-words">
                Maximum Words
              </label>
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
              <label className="block text-xs text-slate-700 dark:text-slate-300 mb-1.5" htmlFor="max-seq-len">
                Max Sequence Length
              </label>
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
              <label className="block text-xs text-slate-700 dark:text-slate-300 mb-1.5" htmlFor="embedding-dim">
                Embedding Dimension
              </label>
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
              <label className="block text-xs text-slate-700 dark:text-slate-300 mb-1.5" htmlFor="lstm-units">
                LSTM Units
              </label>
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
              <label className="block text-xs text-slate-700 dark:text-slate-300 mb-1.5" htmlFor="dropout">
                Dropout Rate
              </label>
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
              <label className="block text-xs text-slate-700 dark:text-slate-300 mb-1.5" htmlFor="learning-rate">
                Learning Rate
              </label>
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
              <label className="block text-xs text-slate-700 dark:text-slate-300 mb-1.5" htmlFor="optimizer">
                Optimizer
              </label>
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
              <label className="block text-xs text-slate-700 dark:text-slate-300 mb-1.5" htmlFor="batch-size">
                Batch Size
              </label>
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
              <label className="block text-xs text-slate-700 dark:text-slate-300 mb-1.5" htmlFor="epochs">
                Epoch
              </label>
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
              <label className="block text-xs text-slate-700 dark:text-slate-300 mb-1.5" htmlFor="test-split">
                Train-Test Split
              </label>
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
              <label className="block text-xs text-slate-700 dark:text-slate-300 mb-1.5" htmlFor="val-split">
                Validation Split (dari Train Pool)
              </label>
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
            <label className="flex items-center justify-between gap-3 cursor-pointer">
              <div>
                <div className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                  Stop Val (Early Stopping)
                </div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">
                  Hentikan epoch otomatis saat metrik validasi berhenti membaik agar training cepat & bebas overfitting.
                </div>
              </div>
              <input
                type="checkbox"
                disabled={isTraining}
                checked={config.earlyStopping}
                onChange={(e) => updateField('earlyStopping', e.target.checked)}
                className="rounded border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900 text-blue-600 focus:ring-blue-500"
              />
            </label>

            {config.earlyStopping && (
              <div className="grid grid-cols-2 gap-3 pt-2 border-t border-slate-200 dark:border-slate-800">
                <div className="col-span-2">
                  <label className="block text-[11px] text-slate-600 dark:text-slate-400 mb-1" htmlFor="stop-val-monitor">
                    Monitor Metrik Validasi
                  </label>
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
                  <label className="block text-[11px] text-slate-600 dark:text-slate-400 mb-1" htmlFor="stop-val-patience">
                    Patience (Epoch)
                  </label>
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
                  <label className="block text-[11px] text-slate-600 dark:text-slate-400 mb-1" htmlFor="stop-val-delta">
                    Min Delta
                  </label>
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
                    <option value={0.005}>0.005</option>
                  </select>
                </div>

                <label className="col-span-2 flex items-center justify-between gap-2 text-[11px] text-slate-700 dark:text-slate-300 cursor-pointer pt-0.5">
                  <span>Pulihkan bobot terbaik (Restore Best Weights)</span>
                  <input
                    type="checkbox"
                    disabled={isTraining}
                    checked={config.restoreBestWeights}
                    onChange={(e) => updateField('restoreBestWeights', e.target.checked)}
                    className="rounded border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900 text-blue-600 focus:ring-blue-500"
                  />
                </label>
              </div>
            )}
          </div>

          {/* Aspect Conditioning, Stratified Limit & Class Weighting */}
          <div className="mt-4 pt-4 border-t border-slate-200 dark:border-slate-800 space-y-3">
            <div>
              <label className="block text-xs text-slate-700 dark:text-slate-300 mb-1.5" htmlFor="sample-scope">
                Cakupan Data untuk Pelatihan
              </label>
              <select
                id="sample-scope"
                disabled={isTraining}
                value={config.maxTrainSamples}
                onChange={(e) => updateField('maxTrainSamples', Number(e.target.value))}
                className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                <option value={0}>
                  Seluruh Dataset Valid ({formatNumber(validRowsCount)} baris)
                </option>
                {validRowsCount > 500000 && (
                  <option value={500000}>Stratified Sample 500.000 baris</option>
                )}
                {validRowsCount > 300000 && (
                  <option value={300000}>Stratified Sample 300.000 baris</option>
                )}
                {validRowsCount > 200000 && (
                  <option value={200000}>Stratified Sample 200.000 baris</option>
                )}
                {validRowsCount > 100000 && (
                  <option value={100000}>Stratified Sample 100.000 baris</option>
                )}
                {validRowsCount > 50000 && (
                  <option value={50000}>Stratified Sample 50.000 baris (Cepat · Direkomendasikan)</option>
                )}
                {validRowsCount > 20000 && (
                  <option value={20000}>Stratified Sample 20.000 baris (Uji Kilat)</option>
                )}
              </select>
            </div>

            <div>
              <label className="block text-xs text-slate-700 dark:text-slate-300 mb-1.5" htmlFor="aspect-cond">
                Mekanisme Pengkondisian Aspek (ABSA)
              </label>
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

            <label className="flex items-center justify-between gap-3 p-2.5 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800 cursor-pointer">
              <div>
                <div className="text-xs font-medium text-slate-800 dark:text-slate-200">
                  Balanced Class Weights
                </div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">
                  Menyeimbangkan bobot loss apabila jumlah kelas sentimen tidak seimbang.
                </div>
              </div>
              <input
                type="checkbox"
                disabled={isTraining}
                checked={config.useClassWeights}
                onChange={(e) => updateField('useClassWeights', e.target.checked)}
                className="rounded border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900 text-blue-600 focus:ring-blue-500"
              />
            </label>
          </div>

          {/* Split Summary */}
          <div className="mt-4 p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800 text-xs flex items-center justify-between text-slate-600 dark:text-slate-400 font-mono tabular-nums">
            <span>Train: {formatNumber(estTrainCount)}</span>
            <span>·</span>
            <span>Val: {formatNumber(estValCount)}</span>
            <span>·</span>
            <span>Test: {formatNumber(estTestCount)}</span>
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

            {trainedArtifact && !isTraining && (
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

        {/* Live Training Progress & Charts */}
        <section className="xl:col-span-7 space-y-6">
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-4">
              <div>
                <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                  Monitor Proses Training Model
                </h3>
                <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                  {isTraining
                    ? trainingPhase
                    : trainedArtifact
                      ? trainedArtifact.earlyStoppedEpoch
                        ? `Stop Val terpicu di Epoch ${trainedArtifact.earlyStoppedEpoch} (bobot terbaik dari Epoch ${trainedArtifact.bestEpoch ?? trainedArtifact.earlyStoppedEpoch}).`
                        : 'Pelatihan selesai. Konfigurasi dan riwayat training tersimpan untuk evaluasi.'
                      : 'Tekan tombol Train LSTM Model untuk memulai pelatihan di browser.'}
                </p>
              </div>
              <div className="text-xs font-mono tabular-nums text-slate-700 dark:text-slate-300 shrink-0">
                {isTraining && batchProgress
                  ? `Epoch ${batchProgress.epoch}/${batchProgress.totalEpochs} · Batch ${formatNumber(batchProgress.batch)}/${formatNumber(batchProgress.totalBatches)}`
                  : `Epoch ${latestEpoch?.epoch ?? 0} / ${isTraining ? config.epochs : trainedArtifact?.history.length ?? config.epochs}`}
              </div>
            </div>

            {/* Progress Bar */}
            <div className="w-full h-2 bg-slate-100 dark:bg-[#0B1120] rounded-full overflow-hidden border border-slate-200 dark:border-slate-800 mb-5">
              <div
                className={`h-full transition-all duration-150 ${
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
                  {latestEpoch
                    ? latestEpoch.loss.toFixed(4)
                    : isTraining && batchProgress
                      ? batchProgress.loss.toFixed(4)
                      : '-'}
                </div>
              </div>
              <div className="p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
                <div className="text-[11px] text-slate-500 dark:text-slate-400">Validation Loss</div>
                <div className="text-lg font-mono tabular-nums font-semibold text-rose-600 dark:text-rose-400 mt-1">
                  {latestEpoch ? latestEpoch.valLoss.toFixed(4) : '-'}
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
          </div>

          {/* Live Charts */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5">
              <h4 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-3">
                Training vs Validation Accuracy
              </h4>
              <div className="h-56 w-full">
                {activeHistory.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={80}>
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
                  <div className="h-full flex items-center justify-center text-xs text-slate-500">
                    Kurva akurasi akan muncul saat epoch pertama selesai
                  </div>
                )}
              </div>
            </div>

            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5">
              <h4 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-3">
                Training vs Validation Loss
              </h4>
              <div className="h-56 w-full">
                {activeHistory.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={80}>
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
                  <div className="h-full flex items-center justify-center text-xs text-slate-500">
                    Kurva loss akan muncul saat epoch pertama selesai
                  </div>
                )}
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* Saved Training History Runs */}
      {trainingRuns.length > 0 && (
        <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl overflow-hidden">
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
                {trainingRuns.map((run, idx) => (
                  <tr key={run.trainedAt} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                    <td className="py-3 px-4 font-mono text-slate-800 dark:text-slate-200 whitespace-nowrap">
                      <span className="inline-flex items-center gap-1.5">
                        {idx === 0 && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />}
                        <span>#{trainingRuns.length - idx}</span>
                      </span>
                    </td>
                    <td className="py-3 px-4 font-mono text-slate-700 dark:text-slate-300">
                      Emb {run.config.embeddingDim} · LSTM {run.config.lstmUnits} · Drop{' '}
                      {run.config.dropout} · {run.config.optimizer.toUpperCase()} (lr{' '}
                      {run.config.learningRate}) · Batch {run.config.batchSize}
                      {run.config.earlyStopping
                        ? ` · StopVal(${run.config.earlyStoppingMonitor}, p=${run.config.earlyStoppingPatience})`
                        : ''}
                    </td>
                    <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-700 dark:text-slate-300">
                      {formatNumber(run.trainSize)} / {formatNumber(run.valSize)} /{' '}
                      {formatNumber(run.testSize)}
                    </td>
                    <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-700 dark:text-slate-300">
                      {run.history.length}
                      {run.earlyStoppedEpoch ? ` (stop@${run.earlyStoppedEpoch})` : ''}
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
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
});
