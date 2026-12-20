import React, { useEffect, useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';
import { SlidersHorizontal, ArrowRight, ChevronLeft, ChevronRight } from 'lucide-react';
import {
  PreprocessingConfig,
  PreprocessingStages,
  PreprocessingSummary,
  ProcessedRowPreview,
  ReviewRecord,
} from '../types/absa';
import { formatNumber } from '../utils/formatters';
import { dataWorkerClient } from '../utils/workerClient';
import { getChartTheme, useTheme } from '../context/ThemeContext';
import { EmptyStatePanel } from './EmptyStatePanel';

interface PreprocessingViewProps {
  totalDatasetRows: number;
  summary: PreprocessingSummary | null;
  config: PreprocessingConfig;
  isBusy: boolean;
  onUpdateConfig: (config: PreprocessingConfig) => void;
  onGoToDataset: () => void;
  onProceedToModeling: () => void;
}

export const PreprocessingView: React.FC<PreprocessingViewProps> = React.memo(({
  totalDatasetRows,
  summary,
  config,
  isBusy,
  onUpdateConfig,
  onGoToDataset,
  onProceedToModeling,
}) => {
  const { isDark } = useTheme();
  const chart = getChartTheme(isDark);
  const [sampleIndex, setSampleIndex] = useState(0);
  const [tablePage, setTablePage] = useState(1);
  const [pageRows, setPageRows] = useState<ProcessedRowPreview[]>([]);
  const [totalPages, setTotalPages] = useState(1);
  const [inspected, setInspected] = useState<{
    index: number;
    record: ReviewRecord;
    stages: PreprocessingStages;
  } | null>(null);
  const [chartsReady, setChartsReady] = useState(false);
  const pageSize = 10;

  useEffect(() => {
    let rafId = 0;
    const timer = setTimeout(() => {
      rafId = requestAnimationFrame(() => setChartsReady(true));
    }, 50);
    return () => {
      clearTimeout(timer);
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, []);

  useEffect(() => {
    if (totalDatasetRows > 0 && sampleIndex >= totalDatasetRows) {
      setSampleIndex(totalDatasetRows - 1);
    } else if (totalDatasetRows === 0 && sampleIndex !== 0) {
      setSampleIndex(0);
    }
  }, [totalDatasetRows, sampleIndex]);

  useEffect(() => {
    if (totalDatasetRows === 0 || !summary) return;
    let cancelled = false;

    dataWorkerClient
      .queryPreprocessPage({
        page: tablePage,
        pageSize,
        inspectIndex: sampleIndex,
      })
      .then((res) => {
        if (cancelled) return;
        setPageRows(res.rows);
        setTotalPages(res.totalPages);
        if (res.page && res.page !== tablePage) {
          setTablePage(res.page);
        }
        setInspected(res.inspectSample);
      })
      .catch((err) => {
        console.error('Failed to query preprocess page:', err);
      });

    return () => {
      cancelled = true;
    };
  }, [totalDatasetRows, summary, tablePage, sampleIndex]);

  if (totalDatasetRows === 0 || !summary) {
    return (
      <EmptyStatePanel
        variant="no-dataset"
        title="Dataset Belum Tersedia"
        description="Unggah dataset DF_PeduliLindungi_ABSA.csv terlebih dahulu pada halaman Dataset Management untuk memulai tahapan preprocessing teks."
        actionLabel="Buka Dataset Management"
        onAction={onGoToDataset}
      />
    );
  }

  const toggleFlag = (key: keyof PreprocessingConfig) => {
    onUpdateConfig({ ...config, [key]: !config[key] });
  };

  return (
    <div className="space-y-6">
      {/* Configuration & Summary */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <section className="xl:col-span-5 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6">
          <div className="flex items-center justify-between gap-2 mb-1">
            <div className="flex items-center gap-2.5">
              <SlidersHorizontal className="w-4 h-4 text-blue-600 dark:text-blue-400" />
              <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Konfigurasi Pipeline Preprocessing
              </h2>
            </div>
            {isBusy && (
              <span className="text-[11px] font-mono text-blue-600 dark:text-blue-400">Memproses...</span>
            )}
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-5">
            Prioritaskan kolom <span className="font-mono text-slate-800 dark:text-slate-300">preprocess</span> bila tersedia dan valid, atau jalankan ulang seluruh tahap dari kolom <span className="font-mono text-slate-800 dark:text-slate-300">comment</span> di background worker.
          </p>

          <div className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-2">
                Sumber Teks Utama
              </label>
              <div className="grid grid-cols-2 gap-2 p-1 bg-slate-100 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800 rounded-lg">
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() =>
                    onUpdateConfig({ ...config, inputSource: 'prefer_preprocess' })
                  }
                  className={`py-2 px-3 rounded-md text-xs font-medium transition-colors whitespace-nowrap ${
                    config.inputSource === 'prefer_preprocess'
                      ? 'bg-blue-600 text-white'
                      : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                  }`}
                >
                  Kolom preprocess
                </button>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() =>
                    onUpdateConfig({ ...config, inputSource: 'raw_comment' })
                  }
                  className={`py-2 px-3 rounded-md text-xs font-medium transition-colors whitespace-nowrap ${
                    config.inputSource === 'raw_comment'
                      ? 'bg-blue-600 text-white'
                      : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                  }`}
                >
                  Kolom comment (Mentah)
                </button>
              </div>
            </div>

            <div className="space-y-2 pt-2 border-t border-slate-200 dark:border-slate-800">
              {(
                [
                  {
                    key: 'caseFolding',
                    title: 'Case Folding',
                    desc: 'Mengubah seluruh huruf menjadi huruf kecil (lowercase).',
                  },
                  {
                    key: 'cleaning',
                    title: 'Cleaning',
                    desc: 'Menghapus URL, mention, tagar, tanda baca, dan simbol khusus.',
                  },
                  {
                    key: 'removeNumbers',
                    title: 'Hapus Karakter Angka',
                    desc: 'Menghilangkan digit numerik dari teks ulasan.',
                  },
                  {
                    key: 'normalization',
                    title: 'Normalisasi Teks Indonesia',
                    desc: 'Mengubah kata tidak baku / singkatan (yg, gak, lemot, sertif) ke bentuk baku.',
                  },
                  {
                    key: 'stopwordRemoval',
                    title: 'Stopword Removal',
                    desc: 'Menghapus kata umum berfrekuensi tinggi yang tidak bermakna sentimen.',
                  },
                  {
                    key: 'preserveNegations',
                    title: 'Pertahankan Kata Negasi',
                    desc: 'Menjaga kata negasi (tidak, bukan, belum, gagal) agar polaritas tetap akurat.',
                  },
                  {
                    key: 'stemming',
                    title: 'Stemming Bahasa Indonesia',
                    desc: 'Mengembalikan kata berimbuhan ke bentuk kata dasar.',
                  },
                ] as const
              ).map((item) => (
                <label
                  key={item.key}
                  className="flex items-start justify-between gap-3 p-2.5 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800/80 cursor-pointer hover:border-slate-300 dark:hover:border-slate-700"
                >
                  <div>
                    <div className="text-xs font-medium text-slate-800 dark:text-slate-200">{item.title}</div>
                    <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">{item.desc}</div>
                  </div>
                  <input
                    type="checkbox"
                    disabled={isBusy}
                    checked={Boolean(config[item.key])}
                    onChange={() => toggleFlag(item.key)}
                    className="mt-0.5 rounded border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900 text-blue-600 focus:ring-blue-500"
                  />
                </label>
              ))}
            </div>
          </div>

          <div className="mt-5 pt-4 border-t border-slate-200 dark:border-slate-800 flex justify-end">
            <button
              type="button"
              onClick={onProceedToModeling}
              disabled={isBusy}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-40 text-white text-xs font-medium transition-colors whitespace-nowrap"
            >
              <span>Lanjut ke Pemodelan LSTM</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </section>

        {/* Corpus Stats & Top Vocabulary */}
        <section className="xl:col-span-7 space-y-6">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-4">
              <div className="text-xs text-slate-500 dark:text-slate-400">Ukuran Kosakata</div>
              <div className="text-2xl font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100 mt-1">
                {formatNumber(summary.vocabSize)}
              </div>
              <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">kata unik</div>
            </div>
            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-4">
              <div className="text-xs text-slate-500 dark:text-slate-400">Total Token</div>
              <div className="text-2xl font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100 mt-1">
                {formatNumber(summary.totalTokens)}
              </div>
              <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">seluruh korpus</div>
            </div>
            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-4">
              <div className="text-xs text-slate-500 dark:text-slate-400">Rata-rata Panjang</div>
              <div className="text-2xl font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100 mt-1">
                {Number(summary.avgLength ?? 0).toFixed(1)}
              </div>
              <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">token / ulasan</div>
            </div>
            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-4">
              <div className="text-xs text-slate-500 dark:text-slate-400">Sumber Input Aktif</div>
              <div className="text-sm font-mono tabular-nums font-semibold text-blue-600 dark:text-blue-400 mt-1.5">
                {formatNumber(summary.fromPreprocess)} / {formatNumber(summary.fromComment)}
              </div>
              <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">preprocess / comment</div>
            </div>
          </div>

          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6 [contain:layout_style]">
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100 mb-1">
              Frekuensi Token Teratas Setelah Preprocessing
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
              18 kata yang paling sering muncul pada korpus hasil tokenisasi aktual.
            </p>
            <div className="h-72 w-full">
              {chartsReady ? (
                <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={180} debounce={300}>
                  <BarChart
                    data={summary.topVocab.slice(0, 18)}
                    margin={{ top: 8, right: 12, left: 0, bottom: 28 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke={chart.gridStroke} vertical={false} />
                    <XAxis
                      dataKey="token"
                      tick={{ fill: chart.tickFill, fontSize: 11 }}
                      angle={-35}
                      textAnchor="end"
                      interval={0}
                      stroke={chart.axisStroke}
                    />
                    <YAxis tick={{ fill: chart.tickFill, fontSize: 11 }} stroke={chart.axisStroke} />
                    <Tooltip
                      formatter={(v) => [formatNumber(Number(v ?? 0)), 'Frekuensi']}
                      contentStyle={chart.tooltipStyle}
                    />
                    <Bar dataKey="count" name="Frekuensi" fill="#3B82F6" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              ) : (
                <div className="h-full flex items-center justify-center text-xs text-slate-400 bg-slate-50 dark:bg-[#0B1120] rounded-lg">
                  Memuat grafik token...
                </div>
              )}
            </div>
          </div>
        </section>
      </div>

      {/* Stage-by-stage Inspector */}
      {inspected && (
        <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6 [contain:layout_style] [content-visibility:auto] [contain-intrinsic-size:auto_340px]">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 mb-5">
            <div>
              <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Inspeksi Tahapan Preprocessing per Ulasan
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                Pilih indeks baris dataset untuk melihat transformasi teks pada setiap tahapan.
              </p>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => setSampleIndex((i) => Math.max(0, i - 1))}
                disabled={inspected.index === 0}
                className="p-2 rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-40 text-slate-700 dark:text-slate-300"
                aria-label="Sampel sebelumnya"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <span className="text-xs font-mono tabular-nums text-slate-700 dark:text-slate-300 px-2">
                Baris #{formatNumber(inspected.index + 1)} · {inspected.record.aspect} ·{' '}
                {inspected.record.sentiment}
              </span>
              <button
                type="button"
                onClick={() =>
                  setSampleIndex((i) => Math.min(totalDatasetRows - 1, i + 1))
                }
                disabled={inspected.index >= totalDatasetRows - 1}
                className="p-2 rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-40 text-slate-700 dark:text-slate-300"
                aria-label="Sampel berikutnya"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {[
              { label: '01. Teks Asli (comment)', value: inspected.record.comment },
              {
                label: '02. Input Terpilih & Case Folding',
                value: inspected.stages.afterCaseFolding,
              },
              { label: '03. Cleaning', value: inspected.stages.afterCleaning },
              { label: '04. Normalisasi Teks', value: inspected.stages.afterNormalization },
              { label: '05. Stopword Removal', value: inspected.stages.afterStopwords },
              {
                label: `06. Stemming & Tokenisasi (${inspected.stages.tokens.length} token)`,
                value: inspected.stages.tokens.join(' | '),
              },
            ].map((stage) => (
              <div
                key={stage.label}
                className="p-4 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800"
              >
                <div className="text-xs font-medium text-slate-500 dark:text-slate-400 mb-2">{stage.label}</div>
                <div className="text-xs font-mono text-slate-800 dark:text-slate-200 leading-relaxed break-words">
                  {stage.value || <span className="text-slate-400 dark:text-slate-600 italic">(kosong)</span>}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Side-by-Side Comparison Table */}
      <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl overflow-hidden [contain:layout_style] [content-visibility:auto] [contain-intrinsic-size:auto_380px]">
        <div className="p-5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-4">
          <div>
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Perbandingan Teks Asli vs Hasil Preprocessing
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Verifikasi kualitas teks bersih sebelum dikonversi menjadi sequence tensor LSTM.
            </p>
          </div>
          <span className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400">
            {formatNumber(summary.totalRows)} baris
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0B1120]/70 text-xs font-medium text-slate-600 dark:text-slate-400">
                <th className="py-3 px-4 w-16">No</th>
                <th className="py-3 px-4 min-w-[260px]">Teks Asli (comment)</th>
                <th className="py-3 px-4 min-w-[220px]">Kolom preprocess (Dataset)</th>
                <th className="py-3 px-4 min-w-[240px]">Hasil Pipeline & Token</th>
                <th className="py-3 px-4 w-28">Sumber</th>
                <th className="py-3 px-4 w-24 text-right">Token</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800/70 text-xs">
              {pageRows.map((row, i) => {
                const num = (tablePage - 1) * pageSize + i + 1;
                return (
                  <tr key={row.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/30 transition-colors">
                    <td className="py-3 px-4 font-mono tabular-nums text-slate-500 dark:text-slate-400">
                      {formatNumber(num)}
                    </td>
                    <td className="py-3 px-4 text-slate-700 dark:text-slate-300 max-w-sm">
                      <div className="line-clamp-2">{row.originalComment || '-'}</div>
                    </td>
                    <td className="py-3 px-4 text-slate-500 dark:text-slate-400 font-mono max-w-xs">
                      <div className="line-clamp-2">{row.datasetPreprocess || '-'}</div>
                    </td>
                    <td className="py-3 px-4 text-slate-900 dark:text-slate-100 font-mono max-w-sm">
                      <div className="line-clamp-2">{row.finalText || '-'}</div>
                    </td>
                    <td className="py-3 px-4 font-mono text-slate-500 dark:text-slate-400 whitespace-nowrap">
                      {row.usedSource}
                    </td>
                    <td className="py-3 px-4 font-mono tabular-nums text-right text-blue-600 dark:text-blue-400">
                      {row.tokenCount}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="px-5 py-3.5 border-t border-slate-200 dark:border-slate-800 flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
          <span className="font-mono tabular-nums">
            Halaman {formatNumber(tablePage)} dari {formatNumber(totalPages)}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setTablePage((p) => Math.max(1, p - 1))}
              disabled={tablePage <= 1}
              className="p-1.5 rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-40 text-slate-700 dark:text-slate-300"
              aria-label="Halaman sebelumnya"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={() => setTablePage((p) => Math.min(totalPages, p + 1))}
              disabled={tablePage >= totalPages}
              className="p-1.5 rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-40 text-slate-700 dark:text-slate-300"
              aria-label="Halaman berikutnya"
            >
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </section>
    </div>
  );
});
