import React, { useMemo, useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
} from 'recharts';
import { AspectEvaluation, OverviewSummary, TrainedModelArtifact } from '../types/absa';
import {
  formatNumber,
  formatPercent,
  getSentimentColor,
  getSentimentTextClass,
  isNegativeLabel,
  isNeutralLabel,
  isPositiveLabel,
} from '../utils/formatters';
import { getChartTheme, useTheme } from '../context/ThemeContext';
import { EmptyStatePanel } from './EmptyStatePanel';

interface AspectAnalysisViewProps {
  overview: OverviewSummary | null;
  uniqueSentiments: string[];
  uniqueAspects: string[];
  artifact: TrainedModelArtifact | null;
  onGoToDataset: () => void;
  onGoToModeling: () => void;
}

const ASPECT_PIE_PALETTE = [
  '#3B82F6',
  '#10B981',
  '#F59E0B',
  '#6366F1',
  '#EC4899',
  '#14B8A6',
  '#8B5CF6',
  '#F97316',
];

type ChartThemeType = ReturnType<typeof getChartTheme>;

interface AspectStackedBarCardProps {
  stackedData: Array<Record<string, string | number>>;
  labels: string[];
  distributionSource: 'dataset' | 'predicted';
  hasArtifact: boolean;
  isDark: boolean;
  chart: ChartThemeType;
  chartsReady: boolean;
}

const AspectStackedBarCard = React.memo<AspectStackedBarCardProps>(({
  stackedData,
  labels,
  distributionSource,
  hasArtifact,
  isDark,
  chart,
  chartsReady,
}) => (
  <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6 [contain:layout_style]">
    <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-1">
      Stacked Bar Chart: Distribusi Sentimen per Aspek
    </h3>
    <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
      Perbandingan jumlah ulasan positif dan negatif untuk setiap aspek ({distributionSource === 'predicted' && hasArtifact ? 'Prediksi Testing Set' : 'Dataset Aktual'}).
    </p>
    <div className="h-72 w-full">
      {chartsReady ? (
        <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={300}>
          <BarChart data={stackedData} margin={{ top: 8, right: 12, left: 0, bottom: 20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={chart.gridStroke} vertical={false} />
            <XAxis
              dataKey="aspect"
              tick={{ fill: chart.tickFill, fontSize: 11 }}
              stroke={chart.axisStroke}
            />
            <YAxis tick={{ fill: chart.tickFill, fontSize: 11 }} stroke={chart.axisStroke} />
            <Tooltip contentStyle={chart.tooltipStyle} />
            <Legend wrapperStyle={chart.legendStyle} />
            {labels.map((label) => (
              <Bar
                key={label}
                dataKey={label}
                stackId="sentiment"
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
          Memuat grafik...
        </div>
      )}
    </div>
  </section>
));

interface AspectMetricBarCardProps {
  metricBarData: Array<{
    aspect: string;
    Accuracy: number;
    Precision: number;
    Recall: number;
    'F1-Score': number;
  }>;
  hasArtifact: boolean;
  chart: ChartThemeType;
  chartsReady: boolean;
}

const AspectMetricBarCard = React.memo<AspectMetricBarCardProps>(({
  metricBarData,
  hasArtifact,
  chart,
  chartsReady,
}) => (
  <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6 [contain:layout_style]">
    <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-1">
      Bar Chart: Perbandingan Metrik Evaluasi LSTM per Aspek
    </h3>
    <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
      Accuracy, Precision, Recall, dan F1-Score (%) untuk masing-masing kategori aspek.
    </p>
    <div className="h-72 w-full">
      {hasArtifact ? (
        chartsReady ? (
          <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={300}>
            <BarChart data={metricBarData} margin={{ top: 8, right: 12, left: 0, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={chart.gridStroke} vertical={false} />
              <XAxis
                dataKey="aspect"
                tick={{ fill: chart.tickFill, fontSize: 11 }}
                stroke={chart.axisStroke}
              />
              <YAxis
                domain={[0, 100]}
                tickFormatter={(v: number) => `${v}%`}
                tick={{ fill: chart.tickFill, fontSize: 11 }}
                stroke={chart.axisStroke}
              />
              <Tooltip
                formatter={(v) => `${Number(v ?? 0)}%`}
                contentStyle={chart.tooltipStyle}
              />
              <Legend wrapperStyle={chart.legendStyle} />
              <Bar dataKey="Accuracy" fill="#10B981" radius={[3, 3, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="Precision" fill="#3B82F6" radius={[3, 3, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="Recall" fill="#F59E0B" radius={[3, 3, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="F1-Score" fill="#8B5CF6" radius={[3, 3, 0, 0]} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
        ) : (
          <div className="h-full flex items-center justify-center text-xs text-slate-400 bg-slate-50 dark:bg-[#0B1120] rounded-lg">
            Memuat grafik...
          </div>
        )
      ) : (
        <div className="h-full flex items-center justify-center text-xs text-slate-500">
          Latih model ABSA-LSTM terlebih dahulu untuk menampilkan metrik evaluasi per aspek
        </div>
      )}
    </div>
  </section>
));

interface AspectSharePieCardProps {
  aspectSharePie: Array<{ name: string; value: number; color: string; fill: string }>;
  chart: ChartThemeType;
  chartsReady: boolean;
}

const AspectSharePieCard = React.memo<AspectSharePieCardProps>(({ aspectSharePie, chart, chartsReady }) => (
  <section className="xl:col-span-3 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5 [contain:layout_style]">
    <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-1">
      Pie Chart: Proporsi Aspek
    </h3>
    <p className="text-xs text-slate-500 dark:text-slate-400 mb-3">
      Distribusi jumlah ulasan antar aspek
    </p>
    <div className="h-60 w-full">
      {chartsReady ? (
        <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={300}>
          <PieChart>
            <Pie
              data={aspectSharePie}
              dataKey="value"
              nameKey="name"
              cx="50%"
              cy="50%"
              innerRadius={42}
              outerRadius={72}
              paddingAngle={2}
              stroke={chart.pieStroke}
              strokeWidth={1.5}
              isAnimationActive={false}
            >
              {aspectSharePie.map((e) => (
                <Cell key={e.name} fill={e.color} stroke={chart.pieStroke} />
              ))}
            </Pie>
            <Tooltip
              formatter={(v) => [formatNumber(Number(v ?? 0)), 'Ulasan']}
              contentStyle={chart.tooltipStyle}
            />
            <Legend wrapperStyle={{ fontSize: '11px', color: chart.legendStyle.color }} />
          </PieChart>
        </ResponsiveContainer>
      ) : (
        <div className="h-full flex items-center justify-center text-xs text-slate-400 bg-slate-50 dark:bg-[#0B1120] rounded-lg">
          Memuat grafik...
        </div>
      )}
    </div>
  </section>
));

interface SelectedAspectPieCardProps {
  activeAspectName: string;
  aspectNames: string[];
  onSelectAspect: (name: string) => void;
  selectedAspectSentimentPie: Array<{ name: string; value: number; color: string; fill: string }>;
  chart: ChartThemeType;
  chartsReady: boolean;
}

const SelectedAspectPieCard = React.memo<SelectedAspectPieCardProps>(({
  activeAspectName,
  aspectNames,
  onSelectAspect,
  selectedAspectSentimentPie,
  chart,
  chartsReady,
}) => (
  <section className="xl:col-span-3 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5 [contain:layout_style]">
    <div className="flex items-center justify-between gap-2 mb-3">
      <div>
        <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
          Sentimen per Aspek
        </h3>
        <p className="text-xs text-slate-500 dark:text-slate-400">Rincian aspek terpilih</p>
      </div>
      <select
        value={activeAspectName}
        onChange={(e) => onSelectAspect(e.target.value)}
        className="bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 dark:text-slate-200 focus:outline-none focus:ring-2 focus:ring-blue-500 max-w-[130px]"
      >
        {aspectNames.map((name) => (
          <option key={name} value={name}>
            {name}
          </option>
        ))}
      </select>
    </div>

    <div className="h-60 w-full">
      {chartsReady ? (
        <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={300}>
          <PieChart>
            <Pie
              data={selectedAspectSentimentPie}
              dataKey="value"
              nameKey="name"
              cx="50%"
              cy="50%"
              innerRadius={42}
              outerRadius={72}
              paddingAngle={2}
              stroke={chart.pieStroke}
              strokeWidth={2}
              isAnimationActive={false}
            >
              {selectedAspectSentimentPie.map((e) => (
                <Cell key={e.name} fill={e.fill} stroke={chart.pieStroke} />
              ))}
            </Pie>
            <Tooltip
              formatter={(v) => [formatNumber(Number(v ?? 0)), 'Ulasan']}
              contentStyle={chart.tooltipStyle}
            />
            <Legend wrapperStyle={{ fontSize: '11px', color: chart.legendStyle.color }} />
          </PieChart>
        </ResponsiveContainer>
      ) : (
        <div className="h-full flex items-center justify-center text-xs text-slate-400 bg-slate-50 dark:bg-[#0B1120] rounded-lg">
          Memuat grafik...
        </div>
      )}
    </div>
  </section>
));

export const AspectAnalysisView: React.FC<AspectAnalysisViewProps> = React.memo(({
  overview,
  uniqueSentiments,
  uniqueAspects,
  artifact,
  onGoToDataset,
  onGoToModeling,
}) => {
  const { isDark } = useTheme();
  const chart = useMemo(() => getChartTheme(isDark), [isDark]);
  const [selectedAspect, setSelectedAspect] = useState<string>('');
  const [distributionSource, setDistributionSource] = useState<'dataset' | 'predicted'>(
    'dataset'
  );
  const [chartsReady, setChartsReady] = useState(false);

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

  const aspectRows = useMemo<AspectEvaluation[]>(() => {
    if (artifact) {
      return artifact.evaluation.aspectEvaluations;
    }

    if (!overview) return [];

    return overview.aspectSentimentCounts.map((item) => ({
      aspect: item.aspect,
      totalDatasetCount: item.total,
      totalTestCount: 0,
      datasetSentimentCounts: item.counts,
      actualCounts: item.counts,
      predictedCounts: {},
      accuracy: 0,
      precision: 0,
      recall: 0,
      f1Score: 0,
      correctCount: 0,
      incorrectCount: 0,
    }));
  }, [artifact, overview]);

  const labels = useMemo(
    () => (artifact ? artifact.labels : uniqueSentiments).slice(0, 10),
    [artifact, uniqueSentiments]
  );

  const chartAspectRows = useMemo(() => aspectRows.slice(0, 15), [aspectRows]);
  const tableAspectRows = useMemo(() => aspectRows.slice(0, 30), [aspectRows]);

  const aspectNames = useMemo(() => tableAspectRows.map((r) => r.aspect), [tableAspectRows]);

  const activeAspectName = useMemo(
    () =>
      selectedAspect && aspectRows.some((a) => a.aspect === selectedAspect)
        ? selectedAspect
        : aspectRows[0]?.aspect ?? '',
    [selectedAspect, aspectRows]
  );

  const hasArtifact = Boolean(artifact);

  const stackedData = useMemo(
    () =>
      chartAspectRows.map((row) => {
        const counts =
          distributionSource === 'predicted' && hasArtifact
            ? row.predictedCounts
            : row.datasetSentimentCounts;
        const entry: Record<string, string | number> = { aspect: row.aspect };
        for (const label of labels) {
          entry[label] = counts[label] ?? 0;
        }
        return entry;
      }),
    [chartAspectRows, distributionSource, hasArtifact, labels]
  );

  const metricBarData = useMemo(
    () =>
      chartAspectRows.map((row) => ({
        aspect: row.aspect,
        Accuracy: Number((Number(row.accuracy ?? 0) * 100).toFixed(2)),
        Precision: Number((Number(row.precision ?? 0) * 100).toFixed(2)),
        Recall: Number((Number(row.recall ?? 0) * 100).toFixed(2)),
        'F1-Score': Number((Number(row.f1Score ?? 0) * 100).toFixed(2)),
      })),
    [chartAspectRows]
  );

  const aspectSharePie = useMemo(
    () =>
      chartAspectRows.map((row, i) => {
        const color = ASPECT_PIE_PALETTE[i % ASPECT_PIE_PALETTE.length];
        return {
          name: row.aspect,
          value: row.totalDatasetCount,
          color,
          fill: color,
        };
      }),
    [chartAspectRows]
  );

  const selectedAspectSentimentPie = useMemo(() => {
    const selectedRow = aspectRows.find((r) => r.aspect === activeAspectName);
    if (!selectedRow) return [];
    return labels.map((l) => {
      const sentimentColor = getSentimentColor(l);
      return {
        name: l,
        value:
          distributionSource === 'predicted' && hasArtifact
            ? selectedRow.predictedCounts[l] ?? 0
            : selectedRow.datasetSentimentCounts[l] ?? 0,
        color: sentimentColor,
        fill: sentimentColor,
      };
    });
  }, [aspectRows, activeAspectName, labels, distributionSource, hasArtifact]);

  const { posLabel, negLabel, neuLabels } = useMemo(() => {
    const pos = labels.find((l) => isPositiveLabel(l)) ?? labels[0];
    const neg = labels.find((l) => isNegativeLabel(l)) ?? labels[1] ?? labels[0];
    const neu = labels.filter((l) => l !== pos && l !== neg);
    return { posLabel: pos, negLabel: neg, neuLabels: neu };
  }, [labels]);

  if (!overview || overview.totalReviews === 0 || uniqueAspects.length === 0) {
    return (
      <EmptyStatePanel
        variant="no-dataset"
        title="Dataset Belum Tersedia"
        description="Unggah dataset DF_PeduliLindungi_ABSA.csv terlebih dahulu untuk menganalisis distribusi sentimen dan performa model pada setiap aspek."
        actionLabel="Buka Dataset Management"
        onAction={onGoToDataset}
      />
    );
  }

  return (
    <div className="space-y-6">
      {/* Header & Source Switch */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
            Analisis Sentimen Berbasis Aspek (ABSA)
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            {artifact
              ? `Evaluasi komprehensif pada ${aspectRows.length} aspek aktual dari dataset dan hasil prediksi model LSTM.`
              : `Distribusi ${aspectRows.length} aspek dari dataset aktual. Latih model LSTM untuk menghitung Accuracy, Precision, Recall, dan F1-Score tiap aspek.`}
          </p>
        </div>

        <div className="flex items-center gap-3 shrink-0">
          {artifact ? (
            <div className="flex items-center gap-1 p-1 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-lg">
              <button
                type="button"
                onClick={() => setDistributionSource('dataset')}
                className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors whitespace-nowrap ${
                  distributionSource === 'dataset'
                    ? 'bg-blue-600 text-white'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                Data Aktual
              </button>
              <button
                type="button"
                onClick={() => setDistributionSource('predicted')}
                className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors whitespace-nowrap ${
                  distributionSource === 'predicted'
                    ? 'bg-blue-600 text-white'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                Prediksi LSTM (Test)
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={onGoToModeling}
              className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-medium transition-colors whitespace-nowrap"
            >
              Latih Model untuk Metrik Evaluasi
            </button>
          )}
        </div>
      </div>

      {/* Summary Table per Aspect */}
      <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl overflow-hidden [contain:layout_style]">
        <div className="p-5 border-b border-slate-200 dark:border-slate-800">
          <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
            Rekapitulasi Sentimen & Performa Klasifikasi per Aspek
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            Seluruh angka dihitung dari dataset aktual dan hasil evaluasi model LSTM pada testing set.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0B1120]/70 text-xs font-medium text-slate-600 dark:text-slate-400">
                <th className="py-3 px-4">Aspek</th>
                <th className="py-3 px-4 text-right">Total Ulasan</th>
                {labels.map((l) => (
                  <th key={l} className="py-3 px-4 text-right">
                    {l} (Jumlah & %)
                  </th>
                ))}
                <th className="py-3 px-4 text-right">Sampel Uji</th>
                <th className="py-3 px-4 text-right">Accuracy</th>
                <th className="py-3 px-4 text-right">Precision</th>
                <th className="py-3 px-4 text-right">Recall</th>
                <th className="py-3 px-4 text-right">F1-Score</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800/70 text-xs font-mono tabular-nums">
              {tableAspectRows.map((row) => {
                const counts =
                  distributionSource === 'predicted' && artifact
                    ? row.predictedCounts
                    : row.datasetSentimentCounts;
                const denom =
                  distributionSource === 'predicted' && artifact
                    ? row.totalTestCount
                    : row.totalDatasetCount;

                return (
                  <tr key={row.aspect} className="hover:bg-slate-50 dark:hover:bg-slate-800/30 transition-colors">
                    <td className="py-3 px-4 font-sans font-semibold text-slate-900 dark:text-slate-100 whitespace-nowrap">
                      {row.aspect}
                    </td>
                    <td className="py-3 px-4 text-right text-slate-800 dark:text-slate-200">
                      {formatNumber(row.totalDatasetCount)}
                    </td>
                    {labels.map((l) => {
                      const c = counts[l] ?? 0;
                      const pct = denom > 0 ? (c / denom) * 100 : 0;
                      return (
                        <td key={l} className={`py-3 px-4 text-right ${getSentimentTextClass(l)}`}>
                          {formatNumber(c)} ({pct.toFixed(1)}%)
                        </td>
                      );
                    })}
                    <td className="py-3 px-4 text-right text-slate-500 dark:text-slate-400">
                      {artifact ? formatNumber(row.totalTestCount) : '-'}
                    </td>
                    <td className="py-3 px-4 text-right text-slate-900 dark:text-slate-100 font-semibold">
                      {artifact ? formatPercent(row.accuracy) : '-'}
                    </td>
                    <td className="py-3 px-4 text-right text-slate-800 dark:text-slate-200">
                      {artifact ? formatPercent(row.precision) : '-'}
                    </td>
                    <td className="py-3 px-4 text-right text-slate-800 dark:text-slate-200">
                      {artifact ? formatPercent(row.recall) : '-'}
                    </td>
                    <td className="py-3 px-4 text-right text-blue-600 dark:text-blue-400 font-semibold">
                      {artifact ? formatPercent(row.f1Score) : '-'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {aspectRows.length > 30 && (
          <div className="px-5 py-2.5 bg-slate-50 dark:bg-[#0B1120]/70 border-t border-slate-200 dark:border-slate-800 text-xs text-slate-500 dark:text-slate-400">
            Menampilkan 30 aspek teratas dari {formatNumber(aspectRows.length)} kategori aspek unik.
          </div>
        )}
      </section>

      {/* Stacked Bar Chart + Evaluation Bar Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <AspectStackedBarCard
          stackedData={stackedData}
          labels={labels}
          distributionSource={distributionSource}
          hasArtifact={hasArtifact}
          isDark={isDark}
          chart={chart}
          chartsReady={chartsReady}
        />

        <AspectMetricBarCard
          metricBarData={metricBarData}
          hasArtifact={hasArtifact}
          chart={chart}
          chartsReady={chartsReady}
        />
      </div>

      {/* Pie Charts + Heatmap */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <AspectSharePieCard aspectSharePie={aspectSharePie} chart={chart} chartsReady={chartsReady} />

        <SelectedAspectPieCard
          activeAspectName={activeAspectName}
          aspectNames={aspectNames}
          onSelectAspect={setSelectedAspect}
          selectedAspectSentimentPie={selectedAspectSentimentPie}
          chart={chart}
          chartsReady={chartsReady}
        />

        {/* Heatmap Matrix: Aspect x Polarity & Evaluation Metrics */}
        <section className="xl:col-span-6 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5 [contain:layout_style]">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-1">
            Heatmap Intensitas Sentimen & Performa Aspek
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
            Visualisasi matriks persentase polaritas sentimen dan skor evaluasi LSTM tiap aspek.
          </p>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-xs">
              <thead>
                <tr className="text-slate-600 dark:text-slate-400">
                  <th className="py-2 px-2 text-left font-medium">Aspek</th>
                  <th className="py-2 px-2 text-center font-medium">{posLabel} %</th>
                  {negLabel !== posLabel && (
                    <th className="py-2 px-2 text-center font-medium">{negLabel} %</th>
                  )}
                  {neuLabels.map((nl) => (
                    <th key={nl} className="py-2 px-2 text-center font-medium">{nl} %</th>
                  ))}
                  <th className="py-2 px-2 text-center font-medium">Accuracy</th>
                  <th className="py-2 px-2 text-center font-medium">Precision</th>
                  <th className="py-2 px-2 text-center font-medium">Recall</th>
                  <th className="py-2 px-2 text-center font-medium">F1-Score</th>
                </tr>
              </thead>
              <tbody>
                {tableAspectRows.map((row) => {
                  const counts = row.datasetSentimentCounts;
                  const total = Math.max(1, row.totalDatasetCount);
                  const posRatio = (counts[posLabel] ?? 0) / total;
                  const negRatio = (counts[negLabel] ?? 0) / total;

                  const cellBg = (ratio: number, rgb: string) =>
                    `rgba(${rgb}, ${0.08 + Math.min(1, Math.max(0, ratio)) * 0.45})`;

                  return (
                    <tr key={row.aspect} className="border-t border-slate-200 dark:border-slate-800/70">
                      <td className="py-2.5 px-2 font-medium text-slate-800 dark:text-slate-200 whitespace-nowrap">
                        {row.aspect}
                      </td>
                      <td
                        className="py-2.5 px-2 text-center font-mono tabular-nums text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-900"
                        style={{ backgroundColor: cellBg(posRatio, '59, 130, 246') }}
                      >
                        {(posRatio * 100).toFixed(1)}%
                      </td>
                      {negLabel !== posLabel && (
                        <td
                          className="py-2.5 px-2 text-center font-mono tabular-nums text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-900"
                          style={{ backgroundColor: cellBg(negRatio, '239, 68, 68') }}
                        >
                          {(negRatio * 100).toFixed(1)}%
                        </td>
                      )}
                      {neuLabels.map((nl) => {
                        const neuRatio = (counts[nl] ?? 0) / total;
                        return (
                          <td
                            key={nl}
                            className="py-2.5 px-2 text-center font-mono tabular-nums text-slate-900 dark:text-white border border-slate-200 dark:border-slate-900"
                            style={{
                              backgroundColor: isDark
                                ? `rgba(255, 255, 255, ${0.05 + Math.min(1, Math.max(0, neuRatio)) * 0.28})`
                                : `rgba(148, 163, 184, ${0.08 + Math.min(1, Math.max(0, neuRatio)) * 0.28})`,
                            }}
                          >
                            {(neuRatio * 100).toFixed(1)}%
                          </td>
                        );
                      })}
                      <td
                        className="py-2.5 px-2 text-center font-mono tabular-nums text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-900"
                        style={{
                          backgroundColor: artifact
                            ? cellBg(row.accuracy, '59, 130, 246')
                            : chart.emptyCellBg,
                        }}
                      >
                        {artifact ? formatPercent(row.accuracy, 1) : '-'}
                      </td>
                      <td
                        className="py-2.5 px-2 text-center font-mono tabular-nums text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-900"
                        style={{
                          backgroundColor: artifact
                            ? cellBg(row.precision, '59, 130, 246')
                            : chart.emptyCellBg,
                        }}
                      >
                        {artifact ? formatPercent(row.precision, 1) : '-'}
                      </td>
                      <td
                        className="py-2.5 px-2 text-center font-mono tabular-nums text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-900"
                        style={{
                          backgroundColor: artifact
                            ? cellBg(row.recall, '59, 130, 246')
                            : chart.emptyCellBg,
                        }}
                      >
                        {artifact ? formatPercent(row.recall, 1) : '-'}
                      </td>
                      <td
                        className="py-2.5 px-2 text-center font-mono tabular-nums text-slate-900 dark:text-slate-100 border border-slate-200 dark:border-slate-900"
                        style={{
                          backgroundColor: artifact
                            ? cellBg(row.f1Score, '139, 92, 246')
                            : chart.emptyCellBg,
                        }}
                      >
                        {artifact ? formatPercent(row.f1Score, 1) : '-'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
});
