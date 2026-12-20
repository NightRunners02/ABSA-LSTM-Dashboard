import React from 'react';
import {
  PieChart,
  Pie,
  Cell,
  Tooltip,
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Legend,
} from 'recharts';
import { Download } from 'lucide-react';
import { TrainedModelArtifact } from '../types/absa';
import {
  formatDuration,
  formatNumber,
  formatPercent,
  getSentimentColor,
  getSentimentTextClass,
} from '../utils/formatters';
import { exportEvaluationSummaryJson } from '../utils/csvParser';
import { getChartTheme, useTheme } from '../context/ThemeContext';
import { EmptyStatePanel } from './EmptyStatePanel';

interface EvaluationViewProps {
  artifact: TrainedModelArtifact | null;
  hasDataset: boolean;
  onGoToDataset: () => void;
  onGoToModeling: () => void;
}

export const EvaluationView: React.FC<EvaluationViewProps> = React.memo(({
  artifact,
  hasDataset,
  onGoToDataset,
  onGoToModeling,
}) => {
  const { isDark } = useTheme();
  const chart = getChartTheme(isDark);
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

  if (!hasDataset && !artifact) {
    return (
      <EmptyStatePanel
        variant="no-dataset"
        title="Dataset Belum Tersedia"
        description="Unggah dataset DF_PeduliLindungi_ABSA.csv terlebih dahulu sebelum melakukan pelatihan dan evaluasi model."
        actionLabel="Buka Dataset Management"
        onAction={onGoToDataset}
      />
    );
  }

  if (!artifact) {
    return (
      <EmptyStatePanel
        variant="no-model"
        title="Model LSTM Belum Dilatih"
        description="Latih model ABSA-LSTM terlebih dahulu pada halaman Pemodelan & Training untuk menghasilkan metrik evaluasi aktual, Classification Report, dan Confusion Matrix."
        actionLabel="Buka Pemodelan & Training"
        onAction={onGoToModeling}
      />
    );
  }

  const { evaluation, history = [], config } = artifact;
  const safeNum = (v: unknown) => (Number.isFinite(Number(v)) ? Number(v) : 0);
  const labels = Array.isArray(evaluation?.labels) ? evaluation.labels : [];
  const confusionMatrix = Array.isArray(evaluation?.confusionMatrix) ? evaluation.confusionMatrix : [];
  const perClass = Array.isArray(evaluation?.perClass) ? evaluation.perClass : [];
  const macroAvg = evaluation?.macroAvg ?? { precision: 0, recall: 0, f1Score: 0, support: 0 };
  const weightedAvg = evaluation?.weightedAvg ?? { precision: 0, recall: 0, f1Score: 0, support: 0 };
  const optimizerName = String(config?.optimizer || 'adam').toUpperCase();
  const testSplitPct = Math.round(safeNum(config?.testSplit ?? 0.1) * 100);

  const actualCounts = evaluation?.actualTestCounts ?? {};
  const predCounts = evaluation?.predictedTestCounts ?? {};

  const actualPieData = labels.map((label) => {
    const color = getSentimentColor(label);
    return {
      name: label,
      value: actualCounts[label] ?? 0,
      color,
      fill: color,
    };
  });

  const predPieData = labels.map((label) => {
    const color = getSentimentColor(label);
    return {
      name: label,
      value: predCounts[label] ?? 0,
      color,
      fill: color,
    };
  });

  const correctnessPieData = [
    { name: 'Prediksi Benar', value: evaluation.correctCount, color: '#10B981', fill: '#10B981' },
    { name: 'Prediksi Salah', value: evaluation.incorrectCount, color: '#F43F5E', fill: '#F43F5E' },
  ];

  // Max value in confusion matrix for color intensity scaling
  const maxCmVal = Math.max(
    1,
    ...confusionMatrix.flatMap((row) => row)
  );

  const handleExportReport = () => {
    exportEvaluationSummaryJson({
      trainedAt: artifact.trainedAt,
      configuration: artifact.config,
      split: {
        train: artifact.trainSize,
        validation: artifact.valSize,
        test: artifact.testSize,
      },
      trainingDurationMs: artifact.trainingDurationMs,
      overallMetrics: {
        accuracy: evaluation.accuracy,
        macroAvg: evaluation.macroAvg,
        weightedAvg: evaluation.weightedAvg,
        correctCount: evaluation.correctCount,
        incorrectCount: evaluation.incorrectCount,
      },
      classificationReport: evaluation.perClass,
      confusionMatrix: {
        labels: evaluation.labels,
        matrix: evaluation.confusionMatrix,
      },
      aspectEvaluations: evaluation.aspectEvaluations,
      trainingHistory: artifact.history,
    });
  };

  return (
    <div className="space-y-6">
      {/* Top Action & Overall Metrics */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
            Evaluasi Model ABSA-LSTM pada Testing Dataset
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            Dihitung langsung dari {formatNumber(evaluation.totalSamples)} data uji tak terlihat ({formatDuration(artifact.trainingDurationMs)} durasi training · Optimizer {optimizerName} · {history.length} epoch).
          </p>
        </div>
        <button
          type="button"
          onClick={handleExportReport}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-transparent hover:bg-slate-100 dark:hover:bg-slate-800 text-xs font-medium text-slate-800 dark:text-slate-200 transition-colors whitespace-nowrap shrink-0"
        >
          <Download className="w-3.5 h-3.5" />
          <span>Export Laporan Evaluasi (JSON)</span>
        </button>
      </div>

      {/* Primary KPI Strip */}
      <section className="grid grid-cols-2 lg:grid-cols-5 gap-4">
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Overall Accuracy</div>
          <div className="text-2xl font-mono tabular-nums font-semibold text-emerald-600 dark:text-emerald-400 mt-1">
            {formatPercent(evaluation.accuracy)}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
            {formatNumber(evaluation.correctCount)} / {formatNumber(evaluation.totalSamples)} benar
          </div>
        </div>

        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Precision (Weighted)</div>
          <div className="text-2xl font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100 mt-1">
            {formatPercent(weightedAvg.precision)}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
            Macro: {formatPercent(macroAvg.precision)}
          </div>
        </div>

        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Recall (Weighted)</div>
          <div className="text-2xl font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100 mt-1">
            {formatPercent(weightedAvg.recall)}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
            Macro: {formatPercent(macroAvg.recall)}
          </div>
        </div>

        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">F1-Score (Weighted)</div>
          <div className="text-2xl font-mono tabular-nums font-semibold text-blue-600 dark:text-blue-400 mt-1">
            {formatPercent(weightedAvg.f1Score)}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
            Macro: {formatPercent(macroAvg.f1Score)}
          </div>
        </div>

        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-4 col-span-2 lg:col-span-1">
          <div className="text-xs text-slate-500 dark:text-slate-400">Total Test Samples</div>
          <div className="text-2xl font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100 mt-1">
            {formatNumber(evaluation.totalSamples)}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
            Split: {testSplitPct}% test
          </div>
        </div>
      </section>

      {/* Classification Report & Confusion Matrix */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        {/* Classification Report */}
        <section className="xl:col-span-7 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl overflow-hidden">
          <div className="p-5 border-b border-slate-200 dark:border-slate-800">
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Classification Report
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Metrik Precision, Recall, F1-Score, dan Support untuk setiap kelas sentimen beserta Macro & Weighted Average.
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0B1120]/70 text-xs font-medium text-slate-600 dark:text-slate-400">
                  <th className="py-3 px-4">Kelas / Rata-rata</th>
                  <th className="py-3 px-4 text-right">Precision</th>
                  <th className="py-3 px-4 text-right">Recall</th>
                  <th className="py-3 px-4 text-right">F1-Score</th>
                  <th className="py-3 px-4 text-right">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800/70 text-xs font-mono tabular-nums">
                {perClass.map((row) => (
                  <tr key={row.label} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                    <td className={`py-3 px-4 font-semibold ${getSentimentTextClass(row.label)}`}>
                      {row.label}
                    </td>
                    <td className="py-3 px-4 text-right text-slate-800 dark:text-slate-200">
                      {safeNum(row.precision).toFixed(4)}
                    </td>
                    <td className="py-3 px-4 text-right text-slate-800 dark:text-slate-200">
                      {safeNum(row.recall).toFixed(4)}
                    </td>
                    <td className="py-3 px-4 text-right text-slate-900 dark:text-slate-100 font-semibold">
                      {safeNum(row.f1Score).toFixed(4)}
                    </td>
                    <td className="py-3 px-4 text-right text-slate-500 dark:text-slate-400">
                      {formatNumber(row.support)}
                    </td>
                  </tr>
                ))}

                <tr className="bg-slate-50 dark:bg-[#0B1120]/40 border-t border-slate-300 dark:border-slate-700">
                  <td className="py-3 px-4 font-sans font-medium text-slate-800 dark:text-slate-300">
                    Accuracy
                  </td>
                  <td className="py-3 px-4 text-right text-slate-400 dark:text-slate-500">-</td>
                  <td className="py-3 px-4 text-right text-slate-400 dark:text-slate-500">-</td>
                  <td className="py-3 px-4 text-right text-emerald-600 dark:text-emerald-400 font-semibold">
                    {safeNum(evaluation.accuracy).toFixed(4)}
                  </td>
                  <td className="py-3 px-4 text-right text-slate-700 dark:text-slate-300">
                    {formatNumber(evaluation.totalSamples)}
                  </td>
                </tr>

                <tr className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                  <td className="py-3 px-4 font-sans font-medium text-slate-800 dark:text-slate-300">
                    Macro Average
                  </td>
                  <td className="py-3 px-4 text-right text-slate-800 dark:text-slate-200">
                    {safeNum(macroAvg.precision).toFixed(4)}
                  </td>
                  <td className="py-3 px-4 text-right text-slate-800 dark:text-slate-200">
                    {safeNum(macroAvg.recall).toFixed(4)}
                  </td>
                  <td className="py-3 px-4 text-right text-blue-600 dark:text-blue-400 font-semibold">
                    {safeNum(macroAvg.f1Score).toFixed(4)}
                  </td>
                  <td className="py-3 px-4 text-right text-slate-500 dark:text-slate-400">
                    {formatNumber(macroAvg.support)}
                  </td>
                </tr>

                <tr className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                  <td className="py-3 px-4 font-sans font-medium text-slate-800 dark:text-slate-300">
                    Weighted Average
                  </td>
                  <td className="py-3 px-4 text-right text-slate-800 dark:text-slate-200">
                    {safeNum(weightedAvg.precision).toFixed(4)}
                  </td>
                  <td className="py-3 px-4 text-right text-slate-800 dark:text-slate-200">
                    {safeNum(weightedAvg.recall).toFixed(4)}
                  </td>
                  <td className="py-3 px-4 text-right text-blue-600 dark:text-blue-400 font-semibold">
                    {safeNum(weightedAvg.f1Score).toFixed(4)}
                  </td>
                  <td className="py-3 px-4 text-right text-slate-500 dark:text-slate-400">
                    {formatNumber(weightedAvg.support)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        {/* Confusion Matrix */}
        <section className="xl:col-span-5 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6">
          <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100 mb-1">
            Confusion Matrix
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-5">
            Baris menunjukkan label aktual, kolom menunjukkan label hasil prediksi model LSTM.
          </p>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-xs">
              <thead>
                <tr>
                  <th className="p-2 text-left text-slate-500 font-normal">
                    Aktual \ Prediksi
                  </th>
                  {labels.map((predLabel) => (
                    <th
                      key={predLabel}
                      className={`p-2 text-center font-mono font-semibold ${getSentimentTextClass(predLabel)}`}
                    >
                      {predLabel}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {labels.map((actualLabel, rIdx) => {
                  const cmRow = Array.isArray(confusionMatrix[rIdx]) ? confusionMatrix[rIdx] : [];
                  const rowSum = cmRow.reduce((s, n) => s + safeNum(n), 0);
                  return (
                    <tr key={actualLabel}>
                      <td
                        className={`p-2 font-mono font-semibold ${getSentimentTextClass(actualLabel)}`}
                      >
                        {actualLabel}
                      </td>
                      {cmRow.map((val, cIdx) => {
                        const safeVal = safeNum(val);
                        const isDiag = rIdx === cIdx;
                        const intensity = safeVal / maxCmVal;
                        const pct = rowSum > 0 ? (safeVal / rowSum) * 100 : 0;
                        const bgStyle = isDiag
                          ? `rgba(16, 185, 129, ${0.12 + intensity * 0.42})`
                          : `rgba(244, 63, 94, ${safeVal === 0 ? 0.04 : 0.1 + intensity * 0.36})`;

                        return (
                          <td
                            key={`${rIdx}-${cIdx}`}
                            style={{ backgroundColor: bgStyle }}
                            className="p-3 border border-slate-200 dark:border-slate-800 text-center rounded-sm"
                          >
                            <div className="text-base font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100">
                              {formatNumber(safeVal)}
                            </div>
                            <div className="text-[11px] font-mono tabular-nums text-slate-700 dark:text-slate-300 mt-0.5">
                              {pct.toFixed(1)}%
                            </div>
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* 3 Pie Charts */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5 [contain:layout_style]">
          <h4 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-1">
            Distribusi Sentimen Aktual
          </h4>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-3">Proporsi label aktual pada data uji</p>
          <div className="h-56 w-full">
            {chartsReady ? (
              <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={300}>
                <PieChart>
                  <Pie
                    data={actualPieData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={45}
                    outerRadius={75}
                    paddingAngle={2}
                    stroke={chart.pieStroke}
                    strokeWidth={1.5}
                    isAnimationActive={false}
                  >
                    {actualPieData.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} stroke={chart.pieStroke} />
                    ))}
                  </Pie>
                  <Tooltip
                    formatter={(v) => [formatNumber(Number(v ?? 0)), 'Ulasan']}
                    contentStyle={chart.tooltipStyle}
                  />
                  <Legend wrapperStyle={chart.legendStyle} />
                </PieChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-400 bg-slate-50 dark:bg-[#0B1120] rounded-lg">
                Memuat grafik...
              </div>
            )}
          </div>
        </div>

        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5 [contain:layout_style]">
          <h4 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-1">
            Distribusi Sentimen Prediksi
          </h4>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-3">Proporsi hasil prediksi model LSTM</p>
          <div className="h-56 w-full">
            {chartsReady ? (
              <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={300}>
                <PieChart>
                  <Pie
                    data={predPieData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={45}
                    outerRadius={75}
                    paddingAngle={2}
                    stroke={chart.pieStroke}
                    strokeWidth={1.5}
                    isAnimationActive={false}
                  >
                    {predPieData.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} stroke={chart.pieStroke} />
                    ))}
                  </Pie>
                  <Tooltip
                    formatter={(v) => [formatNumber(Number(v ?? 0)), 'Prediksi']}
                    contentStyle={chart.tooltipStyle}
                  />
                  <Legend wrapperStyle={chart.legendStyle} />
                </PieChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-400 bg-slate-50 dark:bg-[#0B1120] rounded-lg">
                Memuat grafik...
              </div>
            )}
          </div>
        </div>

        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5 [contain:layout_style]">
          <h4 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-1">
            Perbandingan Prediksi Benar & Salah
          </h4>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-3">Ketepatan klasifikasi pada testing set</p>
          <div className="h-56 w-full">
            {chartsReady ? (
              <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={300}>
                <PieChart>
                  <Pie
                    data={correctnessPieData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={45}
                    outerRadius={75}
                    paddingAngle={2}
                    stroke={chart.pieStroke}
                    strokeWidth={1.5}
                    isAnimationActive={false}
                  >
                    {correctnessPieData.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} stroke={chart.pieStroke} />
                    ))}
                  </Pie>
                  <Tooltip
                    formatter={(v) => [formatNumber(Number(v ?? 0)), 'Sampel']}
                    contentStyle={chart.tooltipStyle}
                  />
                  <Legend wrapperStyle={chart.legendStyle} />
                </PieChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-400 bg-slate-50 dark:bg-[#0B1120] rounded-lg">
                Memuat grafik...
              </div>
            )}
          </div>
        </div>
      </section>

      {/* 2 Performance Line Charts */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6 [contain:layout_style]">
          <h4 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-1">
            Grafik Model Performance: Training Accuracy vs Validation Accuracy
          </h4>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
            Perkembangan akurasi pada setiap epoch selama pelatihan LSTM.
          </p>
          <div className="h-64 w-full">
            {chartsReady ? (
              <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={300}>
              <LineChart data={history}>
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
                <Legend wrapperStyle={chart.legendStyle} />
                <Line
                  type="monotone"
                  dataKey="acc"
                  name="Training Accuracy"
                  stroke="#10B981"
                  strokeWidth={2}
                  dot={{ r: 2 }}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="valAcc"
                  name="Validation Accuracy"
                  stroke="#3B82F6"
                  strokeWidth={2}
                  dot={{ r: 2 }}
                  isAnimationActive={false}
                />
              </LineChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-400 bg-slate-50 dark:bg-[#0B1120] rounded-lg">
                Memuat grafik akurasi...
              </div>
            )}
          </div>
        </div>

        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6 [contain:layout_style]">
          <h4 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-1">
            Grafik Model Performance: Training Loss vs Validation Loss
          </h4>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
            Penurunan nilai categorical cross-entropy loss pada setiap epoch.
          </p>
          <div className="h-64 w-full">
            {chartsReady ? (
              <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={300}>
                <LineChart data={history}>
                  <CartesianGrid strokeDasharray="3 3" stroke={chart.gridStroke} />
                  <XAxis dataKey="epoch" tick={{ fill: chart.tickFill, fontSize: 11 }} stroke={chart.axisStroke} />
                  <YAxis tick={{ fill: chart.tickFill, fontSize: 11 }} stroke={chart.axisStroke} />
                  <Tooltip
                    formatter={(v) => Number(v ?? 0).toFixed(4)}
                    contentStyle={chart.tooltipStyle}
                  />
                  <Legend wrapperStyle={chart.legendStyle} />
                  <Line
                    type="monotone"
                    dataKey="loss"
                    name="Training Loss"
                    stroke="#F59E0B"
                    strokeWidth={2}
                    dot={{ r: 2 }}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="valLoss"
                    name="Validation Loss"
                    stroke="#F43F5E"
                    strokeWidth={2}
                    dot={{ r: 2 }}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-400 bg-slate-50 dark:bg-[#0B1120] rounded-lg">
                Memuat grafik loss...
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
});
