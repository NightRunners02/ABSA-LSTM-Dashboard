import React, { useMemo } from 'react';
import {
  PieChart,
  Pie,
  Cell,
  Tooltip,
  Legend,
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  LineChart,
  Line,
} from 'recharts';
import { ArrowRight, Upload, Play } from 'lucide-react';
import {
  DatasetValidationReport,
  NavSection,
  OverviewSummary,
  TrainedModelArtifact,
} from '../types/absa';
import {
  formatDuration,
  formatNumber,
  formatPercent,
  getSentimentColor,
  getSentimentTextClass,
  isNeutralLabel,
} from '../utils/formatters';
import { getChartTheme, useTheme } from '../context/ThemeContext';

interface OverviewDashboardProps {
  overview: OverviewSummary | null;
  report: DatasetValidationReport | null;
  artifact: TrainedModelArtifact | null;
  onNavigate: (section: NavSection) => void;
}

export const OverviewDashboard: React.FC<OverviewDashboardProps> = React.memo(({
  overview,
  report,
  artifact,
  onNavigate,
}) => {
  const { isDark } = useTheme();
  const chart = useMemo(() => getChartTheme(isDark), [isDark]);
  const [chartsReady, setChartsReady] = React.useState(false);

  React.useEffect(() => {
    let rafId = 0;
    const timer = setTimeout(() => {
      rafId = requestAnimationFrame(() => setChartsReady(true));
    }, 60);
    return () => {
      clearTimeout(timer);
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, []);

  const topSentiments = useMemo(
    () => (report ? report.uniqueSentiments.slice(0, 8) : []),
    [report]
  );

  const sentimentPieData = useMemo(() => {
    if (!report) return [];
    return topSentiments.map((label) => {
      const color = getSentimentColor(label);
      return {
        name: label,
        value: report.sentimentDistribution[label] ?? 0,
        color,
        fill: color,
      };
    });
  }, [report, topSentiments]);

  const aspectStackedData = useMemo(() => {
    if (!report || !overview) return [];
    return overview.aspectSentimentCounts.slice(0, 10).map((item) => {
      const entry: Record<string, string | number> = {
        aspect: item.aspect,
        total: item.total,
      };
      for (const l of topSentiments) {
        entry[l] = item.counts[l] ?? 0;
      }
      return entry;
    });
  }, [overview, report, topSentiments]);

  const recentClassificationPreview = useMemo(
    () => (artifact ? artifact.evaluation.previewPredictions.slice(0, 6) : []),
    [artifact]
  );

  if (!report || !overview || overview.totalReviews === 0) {
    return (
      <div className="space-y-6">
        <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-8">
          <div className="max-w-3xl">
            <div className="text-xs font-mono text-blue-600 dark:text-blue-400 mb-2">
              Dashboard Penelitian Skripsi · Aspect-Based Sentiment Analysis (ABSA)
            </div>
            <h2 className="text-2xl font-semibold text-slate-900 dark:text-slate-100 leading-snug text-balance">
              Rancang Bangun Dashboard dan Analisis Sentimen Berbasis Aspek pada Ulasan Aplikasi Peduli Lindungi Menggunakan Metode Long Short-Term Memory (LSTM)
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-400 mt-3 leading-relaxed">
              Seluruh metrik, distribusi sentimen, performa model LSTM, dan hasil klasifikasi pada dashboard ini dihitung secara aktual dari dataset penelitian <span className="font-mono text-slate-800 dark:text-slate-200">DF_PeduliLindungi_ABSA.csv</span> langsung di browser menggunakan Web Worker, TensorFlow.js, dan PapaParse (mendukung 500.000+ baris data secara responsif).
            </p>
            <div className="mt-6 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => onNavigate('dataset')}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-medium transition-colors whitespace-nowrap"
              >
                <Upload className="w-4 h-4" />
                <span>Unggah DF_PeduliLindungi_ABSA.csv</span>
              </button>
            </div>
          </div>
        </section>

        <section className="grid grid-cols-2 lg:grid-cols-5 gap-4">
          {[
            { label: 'Total Reviews', sub: 'Menunggu dataset CSV' },
            { label: 'Positive Reviews', sub: 'Menunggu dataset CSV' },
            { label: 'Negative Reviews', sub: 'Menunggu dataset CSV' },
            { label: 'Total Aspects', sub: 'Menunggu dataset CSV' },
            { label: 'Model Accuracy', sub: 'Menunggu training LSTM' },
          ].map((kpi) => (
            <div
              key={kpi.label}
              className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5"
            >
              <div className="text-xs text-slate-500 dark:text-slate-400">{kpi.label}</div>
              <div className="text-2xl font-mono tabular-nums font-semibold text-slate-400 dark:text-slate-600 mt-2">
                —
              </div>
              <div className="text-[11px] text-slate-500 mt-1">{kpi.sub}</div>
            </div>
          ))}
        </section>

        <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-4">
            Alur Penelitian Sistem
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {[
              {
                step: '01. Dataset Management',
                desc: 'Unggah CSV hingga 500.000+ baris, validasi kolom, deteksi duplikat, dan pembersihan terkontrol.',
              },
              {
                step: '02. Text Preprocessing',
                desc: 'Case folding, cleaning, normalisasi kata baku, stopword removal, stemming, dan tokenisasi di worker.',
              },
              {
                step: '03. Training ABSA-LSTM',
                desc: 'Embedding, LSTM, Dropout, Dense Softmax terkondisi aspek dengan pemantauan loss & akurasi per epoch.',
              },
              {
                step: '04. Evaluasi & Bab IV',
                desc: 'Classification Report, Confusion Matrix, analisis per aspek, ekspor CSV hasil & simulasi ulasan.',
              },
            ].map((item) => (
              <div
                key={item.step}
                className="p-4 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800"
              >
                <div className="text-xs font-semibold text-slate-800 dark:text-slate-200">{item.step}</div>
                <p className="text-xs text-slate-600 dark:text-slate-400 mt-1.5 leading-relaxed">
                  {item.desc}
                </p>
              </div>
            ))}
          </div>
        </section>
      </div>
    );
  }

  const { totalReviews, positiveCount, negativeCount, recentReviews } = overview;
  const totalAspects = report.uniqueAspects.length;

  return (
    <div className="space-y-6">
      {/* KPI Row */}
      <section className="grid grid-cols-2 lg:grid-cols-5 gap-4">
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5">
          <div className="text-xs text-slate-500 dark:text-slate-400">Total Reviews</div>
          <div className="text-2xl font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100 mt-1.5">
            {formatNumber(totalReviews)}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1 truncate" title={report.fileName}>
            {report.fileName}
          </div>
        </div>

        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5">
          <div className="text-xs text-slate-500 dark:text-slate-400">Positive Reviews</div>
          <div className="text-2xl font-mono tabular-nums font-semibold text-blue-600 dark:text-blue-400 mt-1.5">
            {formatNumber(positiveCount)}
          </div>
          <div className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400 mt-1">
            {totalReviews > 0 ? formatPercent(positiveCount / totalReviews, 1) : '0%'} dari dataset
          </div>
        </div>

        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5">
          <div className="text-xs text-slate-500 dark:text-slate-400">Negative Reviews</div>
          <div className="text-2xl font-mono tabular-nums font-semibold text-red-600 dark:text-red-400 mt-1.5">
            {formatNumber(negativeCount)}
          </div>
          <div className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400 mt-1">
            {totalReviews > 0 ? formatPercent(negativeCount / totalReviews, 1) : '0%'} dari dataset
          </div>
        </div>

        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5">
          <div className="text-xs text-slate-500 dark:text-slate-400">Total Aspects</div>
          <div className="text-2xl font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100 mt-1.5">
            {formatNumber(totalAspects)}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1 truncate" title={report.uniqueAspects.join(', ')}>
            {report.uniqueAspects.slice(0, 3).join(', ')}
            {report.uniqueAspects.length > 3 ? '...' : ''}
          </div>
        </div>

        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5 col-span-2 lg:col-span-1">
          <div className="text-xs text-slate-500 dark:text-slate-400">Model Accuracy</div>
          {artifact ? (
            <>
              <div className="text-2xl font-mono tabular-nums font-semibold text-blue-600 dark:text-blue-400 mt-1.5">
                {formatPercent(artifact.evaluation.accuracy)}
              </div>
              <div className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400 mt-1">
                Macro F1: {formatPercent(artifact.evaluation.macroAvg.f1Score)}
              </div>
            </>
          ) : (
            <>
              <div className="text-lg font-medium text-amber-600 dark:text-amber-400 mt-1.5">
                Belum Dilatih
              </div>
              <button
                type="button"
                onClick={() => onNavigate('modeling')}
                className="mt-1 inline-flex items-center gap-1 text-xs text-blue-600 dark:text-blue-400 hover:text-blue-500 dark:hover:text-blue-300"
              >
                <Play className="w-3 h-3" />
                <span>Latih Model LSTM</span>
              </button>
            </>
          )}
        </div>
      </section>

      {/* Sentiment Distribution + Aspect Sentiment Analysis */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-4 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6 [contain:layout_style]">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-1">
            Sentiment Distribution
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
            Distribusi kelas sentimen aktual pada seluruh dataset ({formatNumber(totalReviews)} ulasan).
          </p>
          <div className="h-64 w-full">
            {chartsReady ? (
              <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={300}>
                <PieChart>
                  <Pie
                    data={sentimentPieData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={50}
                    outerRadius={82}
                    paddingAngle={2}
                    stroke={chart.pieStroke}
                    strokeWidth={1.5}
                    isAnimationActive={false}
                  >
                    {sentimentPieData.map((entry) => (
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
                Memuat distribusi sentimen...
              </div>
            )}
          </div>
        </section>

        <section className="lg:col-span-8 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6 [contain:layout_style]">
          <div className="flex items-center justify-between gap-2 mb-4">
            <div>
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Aspect Sentiment Analysis
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                Sebaran ulasan positif dan negatif berdasarkan kategori aspek aktual dataset.
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('aspect-analysis')}
              className="text-xs text-blue-600 dark:text-blue-400 hover:text-blue-500 dark:hover:text-blue-300 inline-flex items-center gap-1 whitespace-nowrap shrink-0"
            >
              <span>Detail Aspek</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="h-64 w-full">
            {chartsReady ? (
              <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={300}>
                <BarChart data={aspectStackedData} margin={{ top: 8, right: 12, left: 0, bottom: 12 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={chart.gridStroke} vertical={false} />
                  <XAxis
                    dataKey="aspect"
                    tick={{ fill: chart.tickFill, fontSize: 11 }}
                    stroke={chart.axisStroke}
                  />
                  <YAxis tick={{ fill: chart.tickFill, fontSize: 11 }} stroke={chart.axisStroke} />
                  <Tooltip contentStyle={chart.tooltipStyle} />
                  <Legend wrapperStyle={chart.legendStyle} />
                  {topSentiments.map((label) => (
                    <Bar
                      key={label}
                      dataKey={label}
                      stackId="a"
                      fill={getSentimentColor(label)}
                      stroke={!isDark && isNeutralLabel(label) ? '#94A3B8' : undefined}
                      strokeWidth={!isDark && isNeutralLabel(label) ? 1 : 0}
                      isAnimationActive={false}
                    />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-400 bg-slate-50 dark:bg-[#0B1120] rounded-lg">
                Memuat aspek sentimen...
              </div>
            )}
          </div>
        </section>
      </div>

      {/* Sentiment Overview Table + Model Performance */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-6 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl overflow-hidden [contain:layout_style] [content-visibility:auto] [contain-intrinsic-size:auto_300px]">
          <div className="p-5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Sentiment Overview per Aspect
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                Ringkasan proporsi sentimen dan akurasi model untuk setiap aspek.
              </p>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0B1120]/70 text-slate-600 dark:text-slate-400">
                  <th className="py-2.5 px-4">Aspek</th>
                  <th className="py-2.5 px-4 text-right">Ulasan</th>
                  {topSentiments.map((l) => (
                    <th key={l} className="py-2.5 px-4 text-right">
                      {l}
                    </th>
                  ))}
                  <th className="py-2.5 px-4 text-right">Akurasi LSTM</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800/70 font-mono tabular-nums">
                {aspectStackedData.map((row) => {
                  const aspName = String(row.aspect);
                  const evalRow = artifact?.evaluation.aspectEvaluations.find(
                    (e) => e.aspect === aspName
                  );
                  return (
                    <tr key={aspName} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                      <td className="py-2.5 px-4 font-sans font-medium text-slate-800 dark:text-slate-200">
                        {aspName}
                      </td>
                      <td className="py-2.5 px-4 text-right text-slate-700 dark:text-slate-300">
                        {formatNumber(Number(row.total))}
                      </td>
                      {topSentiments.map((l) => (
                        <td
                          key={l}
                          className={`py-2.5 px-4 text-right ${getSentimentTextClass(l)}`}
                        >
                          {formatNumber(Number(row[l] ?? 0))}
                        </td>
                      ))}
                      <td className="py-2.5 px-4 text-right text-blue-600 dark:text-blue-400 font-semibold">
                        {evalRow ? formatPercent(evalRow.accuracy, 1) : '-'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {overview.aspectSentimentCounts.length > 10 && (
            <div className="p-3 bg-slate-50 dark:bg-[#0B1120]/70 border-t border-slate-200 dark:border-slate-800 flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
              <span>
                Menampilkan 10 aspek teratas dari {overview.aspectSentimentCounts.length} aspek.
              </span>
              <button
                type="button"
                onClick={() => onNavigate('aspect-analysis')}
                className="text-blue-600 dark:text-blue-400 hover:underline font-medium inline-flex items-center gap-1"
              >
                <span>Lihat semua aspek</span>
                <ArrowRight className="w-3 h-3" />
              </button>
            </div>
          )}
        </section>

        <section className="lg:col-span-6 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6 [contain:layout_style]">
          <div className="flex items-center justify-between gap-2 mb-4">
            <div>
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Model Performance (ABSA-LSTM)
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                {artifact
                  ? `Akurasi & Loss pelatihan terakhir (${artifact.history.length} epoch · ${formatDuration(artifact.trainingDurationMs)})`
                  : 'Latih model LSTM untuk melihat kurva Training & Validation Accuracy'}
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate(artifact ? 'evaluation' : 'modeling')}
              className="text-xs text-blue-600 dark:text-blue-400 hover:text-blue-500 dark:hover:text-blue-300 inline-flex items-center gap-1 whitespace-nowrap shrink-0"
            >
              <span>{artifact ? 'Detail Evaluasi' : 'Mulai Training'}</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="h-60 w-full">
            {artifact && artifact.history.length > 0 ? (
              chartsReady ? (
                <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={300}>
                <LineChart data={artifact.history}>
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
                  Memuat kurva performa...
                </div>
              )
            ) : (
              <div className="h-full border border-dashed border-slate-300 dark:border-slate-800 rounded-lg flex flex-col items-center justify-center text-center p-4">
                <p className="text-xs text-slate-500 dark:text-slate-400 mb-3">
                  Model ABSA-LSTM belum dijalankan pada dataset ini.
                </p>
                <button
                  type="button"
                  onClick={() => onNavigate('modeling')}
                  className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-medium transition-colors"
                >
                  Konfigurasi & Train LSTM Model
                </button>
              </div>
            )}
          </div>
        </section>
      </div>

      {/* Classification Results Preview & Recent Reviews */}
      <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl overflow-hidden [contain:layout_style] [content-visibility:auto] [contain-intrinsic-size:auto_300px]">
        <div className="p-5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              {artifact
                ? 'Classification Results & Recent Reviews (Testing Set)'
                : 'Recent Reviews dari Dataset Aktual'}
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              {artifact
                ? 'Cuplikan hasil prediksi terbaru model ABSA-LSTM beserta skor confidence.'
                : 'Cuplikan ulasan aktual dari file CSV sebelum pelatihan model.'}
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate(artifact ? 'results' : 'dataset')}
            className="text-xs text-blue-600 dark:text-blue-400 hover:text-blue-500 dark:hover:text-blue-300 inline-flex items-center gap-1 whitespace-nowrap shrink-0"
          >
            <span>{artifact ? 'Semua Hasil Klasifikasi' : 'Lihat Semua Dataset'}</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="overflow-x-auto">
          {artifact ? (
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0B1120]/70 text-slate-600 dark:text-slate-400">
                  <th className="py-2.5 px-4 w-14">No</th>
                  <th className="py-2.5 px-4">Review</th>
                  <th className="py-2.5 px-4 w-36">Aspect</th>
                  <th className="py-2.5 px-4 w-28">Actual</th>
                  <th className="py-2.5 px-4 w-28">Predicted</th>
                  <th className="py-2.5 px-4 w-28 text-right">Confidence</th>
                  <th className="py-2.5 px-4 w-28">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800/70">
                {recentClassificationPreview.map((row, idx) => (
                  <tr key={`${row.id}-${idx}`} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                    <td className="py-2.5 px-4 font-mono tabular-nums text-slate-500 dark:text-slate-400">
                      {idx + 1}
                    </td>
                    <td className="py-2.5 px-4 text-slate-800 dark:text-slate-200 max-w-md">
                      <div className="line-clamp-1">{row.review}</div>
                    </td>
                    <td className="py-2.5 px-4 text-slate-700 dark:text-slate-300 whitespace-nowrap">
                      {row.aspect}
                    </td>
                    <td className={`py-2.5 px-4 font-mono ${getSentimentTextClass(row.actualSentiment)}`}>
                      {row.actualSentiment}
                    </td>
                    <td className={`py-2.5 px-4 font-mono ${getSentimentTextClass(row.predictedSentiment)}`}>
                      {row.predictedSentiment}
                    </td>
                    <td className="py-2.5 px-4 font-mono tabular-nums text-right text-slate-800 dark:text-slate-200">
                      {formatPercent(row.confidence, 1)}
                    </td>
                    <td className="py-2.5 px-4 font-medium whitespace-nowrap">
                      <span className={row.isCorrect ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'}>
                        {row.isCorrect ? 'Correct' : 'Incorrect'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0B1120]/70 text-slate-600 dark:text-slate-400">
                  <th className="py-2.5 px-4 w-14">No</th>
                  <th className="py-2.5 px-4">Review (comment)</th>
                  <th className="py-2.5 px-4 w-40">Aspect</th>
                  <th className="py-2.5 px-4 w-32">Sentiment</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800/70">
                {recentReviews.map((row, idx) => (
                  <tr key={row.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                    <td className="py-2.5 px-4 font-mono tabular-nums text-slate-500 dark:text-slate-400">
                      {idx + 1}
                    </td>
                    <td className="py-2.5 px-4 text-slate-800 dark:text-slate-200 max-w-xl">
                      <div className="line-clamp-1">{row.comment}</div>
                    </td>
                    <td className="py-2.5 px-4 text-slate-700 dark:text-slate-300 whitespace-nowrap">
                      {row.aspect}
                    </td>
                    <td className={`py-2.5 px-4 font-mono ${getSentimentTextClass(row.sentiment)}`}>
                      {row.sentiment}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>
    </div>
  );
});
