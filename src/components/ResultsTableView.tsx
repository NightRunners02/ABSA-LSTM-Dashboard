import React, { useEffect, useState } from 'react';
import {
  Search,
  Download,
  ChevronLeft,
  ChevronRight,
  CheckCircle2,
  XCircle,
} from 'lucide-react';
import { ClassificationPrediction, TrainedModelArtifact } from '../types/absa';
import {
  formatNumber,
  formatPercent,
  getSentimentTextClass,
} from '../utils/formatters';
import { dataWorkerClient } from '../utils/workerClient';
import { EmptyStatePanel } from './EmptyStatePanel';

interface ResultsTableViewProps {
  artifact: TrainedModelArtifact | null;
  hasDataset: boolean;
  predictionsVersion?: number;
  predictionsSource?: 'worker' | 'database' | 'storage' | 'preview' | null;
  onGoToDataset: () => void;
  onGoToModeling: () => void;
}

interface PredictionRowProps {
  row: ClassificationPrediction;
  num: number;
}

const PredictionRow = React.memo<PredictionRowProps>(({ row, num }) => (
  <tr className="hover:bg-slate-50 dark:hover:bg-slate-800/30 transition-colors">
    <td className="py-3 px-4 font-mono tabular-nums text-slate-500 dark:text-slate-400">
      {formatNumber(num)}
    </td>
    <td className="py-3 px-4 text-slate-800 dark:text-slate-200 max-w-md">
      <div className="line-clamp-2">{row.review}</div>
    </td>
    <td className="py-3 px-4 text-slate-800 dark:text-slate-200 whitespace-nowrap">
      {row.aspect}
    </td>
    <td
      className={`py-3 px-4 font-mono font-medium whitespace-nowrap ${getSentimentTextClass(row.actualSentiment)}`}
    >
      {row.actualSentiment}
    </td>
    <td
      className={`py-3 px-4 font-mono font-medium whitespace-nowrap ${getSentimentTextClass(row.predictedSentiment)}`}
    >
      {row.predictedSentiment}
    </td>
    <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-800 dark:text-slate-200">
      {formatPercent(row.confidence, 2)}
    </td>
    <td className="py-3 px-4 whitespace-nowrap">
      {row.isCorrect ? (
        <span className="inline-flex items-center gap-1.5 text-emerald-600 dark:text-emerald-400 font-medium">
          <CheckCircle2 className="w-3.5 h-3.5" />
          <span>Correct</span>
        </span>
      ) : (
        <span className="inline-flex items-center gap-1.5 text-rose-600 dark:text-rose-400 font-medium">
          <XCircle className="w-3.5 h-3.5" />
          <span>Incorrect</span>
        </span>
      )}
    </td>
  </tr>
));

export const ResultsTableView: React.FC<ResultsTableViewProps> = React.memo(({
  artifact,
  hasDataset,
  predictionsVersion = 0,
  predictionsSource = null,
  onGoToDataset,
  onGoToModeling,
}) => {
  const [searchTerm, setSearchTerm] = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [aspectFilter, setAspectFilter] = useState('ALL');
  const [sentimentFilter, setSentimentFilter] = useState('ALL');
  const [statusFilter, setStatusFilter] = useState<'ALL' | 'CORRECT' | 'INCORRECT'>('ALL');
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);

  const [pagedRows, setPagedRows] = useState<ClassificationPrediction[]>([]);
  const [totalFiltered, setTotalFiltered] = useState(0);
  const [correctFiltered, setCorrectFiltered] = useState(0);
  const [totalAll, setTotalAll] = useState(0);
  const [totalPages, setTotalPages] = useState(1);
  const [isQuerying, setIsQuerying] = useState(false);
  const [isExporting, setIsExporting] = useState(false);
  const [usingFallbackPreview, setUsingFallbackPreview] = useState(false);

  const filterLocalPreview = (previewRows: ClassificationPrediction[]) => {
    const q = debouncedSearch.trim().toLowerCase();
    const filtered: ClassificationPrediction[] = [];
    let correct = 0;
    for (let i = 0; i < previewRows.length; i++) {
      const p = previewRows[i];
      if (aspectFilter !== 'ALL' && p.aspect !== aspectFilter) continue;
      if (
        sentimentFilter !== 'ALL' &&
        p.actualSentiment !== sentimentFilter &&
        p.predictedSentiment !== sentimentFilter
      ) {
        continue;
      }
      if (statusFilter === 'CORRECT' && !p.isCorrect) continue;
      if (statusFilter === 'INCORRECT' && p.isCorrect) continue;
      if (
        q &&
        !String(p.review || '').toLowerCase().includes(q) &&
        !String(p.processedText || '').toLowerCase().includes(q)
      ) {
        continue;
      }
      filtered.push(p);
      if (p.isCorrect) correct++;
    }
    return { filtered, correct };
  };

  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedSearch(searchTerm);
      setPage(1);
    }, 180);
    return () => clearTimeout(timer);
  }, [searchTerm]);

  useEffect(() => {
    if (!artifact) {
      setPagedRows([]);
      setTotalFiltered(0);
      setCorrectFiltered(0);
      setTotalAll(0);
      setTotalPages(1);
      setUsingFallbackPreview(false);
      return;
    }

    let cancelled = false;
    setIsQuerying(true);

    const previewRows = Array.isArray(artifact.evaluation?.previewPredictions)
      ? artifact.evaluation.previewPredictions
      : [];

    dataWorkerClient
      .queryPredictionsPage({
        page,
        pageSize,
        search: debouncedSearch,
        aspectFilter,
        sentimentFilter,
        statusFilter,
      })
      .then((res) => {
        if (cancelled) return;
        if (res.totalAll === 0 && previewRows.length > 0) {
          const { filtered, correct } = filterLocalPreview(previewRows);
          const tp = Math.max(1, Math.ceil(filtered.length / pageSize));
          const safePage = Math.min(Math.max(1, page), tp);
          const start = (safePage - 1) * pageSize;
          setPagedRows(filtered.slice(start, start + pageSize));
          setTotalFiltered(filtered.length);
          setCorrectFiltered(correct);
          setTotalAll(previewRows.length);
          setTotalPages(tp);
          setUsingFallbackPreview(true);
          if (safePage !== page) setPage(safePage);
          return;
        }
        setPagedRows(res.rows);
        setTotalFiltered(res.totalFiltered);
        setCorrectFiltered(res.correctFiltered);
        setTotalAll(res.totalAll);
        setTotalPages(res.totalPages);
        setUsingFallbackPreview(false);
        if (res.page !== page) {
          setPage(res.page);
        }
      })
      .catch((err) => {
        if (cancelled) return;
        console.error('Query predictions page failed:', err);
        if (previewRows.length > 0) {
          const { filtered, correct } = filterLocalPreview(previewRows);
          const tp = Math.max(1, Math.ceil(filtered.length / pageSize));
          const safePage = Math.min(Math.max(1, page), tp);
          const start = (safePage - 1) * pageSize;
          setPagedRows(filtered.slice(start, start + pageSize));
          setTotalFiltered(filtered.length);
          setCorrectFiltered(correct);
          setTotalAll(previewRows.length);
          setTotalPages(tp);
          setUsingFallbackPreview(true);
        }
      })
      .finally(() => {
        if (!cancelled) setIsQuerying(false);
      });

    return () => {
      cancelled = true;
    };
  }, [
    artifact,
    predictionsVersion,
    page,
    pageSize,
    debouncedSearch,
    aspectFilter,
    sentimentFilter,
    statusFilter,
  ]);

  const handleExportCsv = async () => {
    if (!artifact || totalFiltered === 0 || isExporting) return;
    setIsExporting(true);
    try {
      let csvText = '';
      if (usingFallbackPreview) {
        const previewRows = Array.isArray(artifact.evaluation?.previewPredictions)
          ? artifact.evaluation.previewPredictions
          : [];
        const { filtered } = filterLocalPreview(previewRows);
        const esc = (v: unknown) => `"${String(v ?? '').replace(/"/g, '""')}"`;
        const header = 'No,Review,Aspect,Actual_Sentiment,Predicted_Sentiment,Confidence,Status';
        const body = filtered.map((p, i) =>
          [
            i + 1,
            esc(p.review),
            esc(p.aspect),
            esc(p.actualSentiment),
            esc(p.predictedSentiment),
            Number(p.confidence ?? 0).toFixed(4),
            p.isCorrect ? 'Correct' : 'Incorrect',
          ].join(',')
        );
        csvText = '\uFEFF' + [header, ...body].join('\n');
      } else {
        const res = await dataWorkerClient.exportPredictionsCsv({
          search: debouncedSearch,
          aspectFilter,
          sentimentFilter,
          statusFilter,
        });
        csvText = res.csvText;
      }
      const blob = new Blob([csvText], { type: 'text/csv;charset=utf-8;' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.setAttribute('download', 'hasil_klasifikasi_absa_lstm.csv');
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(url);
    } catch (err) {
      console.error('Export predictions CSV failed:', err);
    } finally {
      setIsExporting(false);
    }
  };

  if (!hasDataset && !artifact) {
    return (
      <EmptyStatePanel
        variant="no-dataset"
        title="Dataset Belum Tersedia"
        description="Unggah dataset DF_PeduliLindungi_ABSA.csv terlebih dahulu pada menu Dataset Management."
        actionLabel="Buka Dataset Management"
        onAction={onGoToDataset}
      />
    );
  }

  if (!artifact) {
    return (
      <EmptyStatePanel
        variant="no-model"
        title="Hasil Klasifikasi Belum Tersedia"
        description="Latih model ABSA-LSTM terlebih dahulu atau muat model tersimpan dari Supabase agar hasil prediksi pada testing dataset dapat ditampilkan dan diekspor ke CSV."
        actionLabel="Buka Pemodelan & Training"
        onAction={onGoToModeling}
      />
    );
  }

  const safeAspects = Array.isArray(artifact.aspects) ? artifact.aspects : [];
  const safeLabels = Array.isArray(artifact.labels) ? artifact.labels : [];
  const reportedTestTotal = Number(artifact.evaluation?.totalSamples ?? artifact.testSize ?? 0);
  const officialAccuracyRaw = Number(artifact.evaluation?.accuracy ?? 0);
  const officialCorrect =
    Number(artifact.evaluation?.correctCount ?? 0) > 0
      ? Number(artifact.evaluation?.correctCount ?? 0)
      : reportedTestTotal > 0
        ? Math.round(reportedTestTotal * officialAccuracyRaw)
        : 0;
  const officialIncorrect =
    Number(artifact.evaluation?.incorrectCount ?? 0) > 0 || officialCorrect > 0
      ? Math.max(0, reportedTestTotal - officialCorrect)
      : 0;
  const officialAccuracy =
    reportedTestTotal > 0 ? officialCorrect / reportedTestTotal : officialAccuracyRaw;

  const isFiltered =
    debouncedSearch.trim() !== '' ||
    aspectFilter !== 'ALL' ||
    sentimentFilter !== 'ALL' ||
    statusFilter !== 'ALL';
  const storedCount = totalAll;
  const incorrectFiltered = Math.max(0, totalFiltered - correctFiltered);
  const isIncompleteLegacyModel = reportedTestTotal > storedCount && storedCount > 0;
  const sourceLabel =
    predictionsSource === 'database'
      ? 'Supabase DB'
      : predictionsSource === 'storage'
        ? 'Supabase Storage'
        : predictionsSource === 'worker'
          ? 'Sesi Training Aktif'
          : predictionsSource === 'preview' || usingFallbackPreview
            ? 'Pratinjau Model Lama'
            : null;

  return (
    <div className="space-y-5">
      {/* Filter & Export Toolbar */}
      <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-5 [contain:layout_style]">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 mb-4">
          <div>
            <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
              Tabel Hasil Klasifikasi Testing Dataset
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5 tabular-nums">
              {isIncompleteLegacyModel ? (
                <>
                  Total data uji model: {formatNumber(reportedTestTotal)} ·{' '}
                  {formatNumber(officialCorrect)} benar ({formatPercent(officialAccuracy)}) ·{' '}
                  {formatNumber(officialIncorrect)} salah
                  {' — '}
                  Menampilkan {formatNumber(totalFiltered)} dari {formatNumber(storedCount)} baris
                  tersimpan
                  {isFiltered
                    ? ` (${formatNumber(correctFiltered)} benar / ${formatNumber(incorrectFiltered)} salah)`
                    : ''}
                </>
              ) : (
                <>
                  Menampilkan {formatNumber(totalFiltered)} dari{' '}
                  {formatNumber(storedCount > 0 ? storedCount : reportedTestTotal)} data uji
                  {' · '}
                  {formatNumber(isFiltered ? correctFiltered : totalFiltered > 0 ? correctFiltered : officialCorrect)}{' '}
                  benar (
                  {formatPercent(
                    totalFiltered > 0 ? correctFiltered / totalFiltered : officialAccuracy
                  )}
                  )
                  {' · '}
                  {formatNumber(
                    isFiltered
                      ? incorrectFiltered
                      : totalFiltered > 0
                        ? incorrectFiltered
                        : officialIncorrect
                  )}{' '}
                  salah
                </>
              )}
              {sourceLabel && <span className="ml-2 text-slate-400 dark:text-slate-500">· {sourceLabel}</span>}
              {isQuerying && <span className="ml-2 text-blue-600 dark:text-blue-400">· Memfilter...</span>}
            </p>
            {isIncompleteLegacyModel && (
              <p className="text-[11px] text-amber-600 dark:text-amber-400 mt-1">
                Model lama ini baru menyimpan {formatNumber(storedCount)} baris pratinjau dari total{' '}
                {formatNumber(reportedTestTotal)} data uji. Latih ulang atau simpan ulang setelah
                menjalankan <span className="font-mono">supabase/schema.sql</span> terbaru agar
                seluruh {formatNumber(reportedTestTotal)} baris otomatis tersimpan ke tabel{' '}
                <span className="font-mono">model_predictions</span>.
              </p>
            )}
          </div>

          <button
            type="button"
            onClick={handleExportCsv}
            disabled={totalFiltered === 0 || isExporting}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-40 text-white text-xs font-medium transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            <span>
              {isExporting
                ? 'Menyiapkan CSV...'
                : `Export CSV (${formatNumber(totalFiltered)})`}
            </span>
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          <div className="relative lg:col-span-2">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Cari teks ulasan..."
              className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg pl-9 pr-3 py-2 text-xs text-slate-800 dark:text-slate-200 placeholder:text-slate-400 dark:placeholder:text-slate-500 focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>

          <select
            value={aspectFilter}
            onChange={(e) => {
              setAspectFilter(e.target.value);
              setPage(1);
            }}
            aria-label="Filter Aspek"
            className="bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-800 dark:text-slate-200 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            <option value="ALL">Semua Aspek ({safeAspects.length})</option>
            {safeAspects.map((asp) => (
              <option key={asp} value={asp}>
                {asp}
              </option>
            ))}
          </select>

          <select
            value={sentimentFilter}
            onChange={(e) => {
              setSentimentFilter(e.target.value);
              setPage(1);
            }}
            aria-label="Filter Sentimen"
            className="bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-800 dark:text-slate-200 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            <option value="ALL">Semua Sentimen</option>
            {safeLabels.map((lbl) => (
              <option key={lbl} value={lbl}>
                Sentimen: {lbl}
              </option>
            ))}
          </select>

          <select
            value={statusFilter}
            onChange={(e) => {
              setStatusFilter(e.target.value as 'ALL' | 'CORRECT' | 'INCORRECT');
              setPage(1);
            }}
            aria-label="Filter Status"
            className="bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-800 dark:text-slate-200 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            <option value="ALL">Semua Status</option>
            <option value="CORRECT">Benar (Correct)</option>
            <option value="INCORRECT">Salah (Incorrect)</option>
          </select>
        </div>
      </section>

      {/* Interactive Classification Results Table */}
      <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl overflow-hidden [contain:layout_style]">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0B1120]/70 text-xs font-medium text-slate-600 dark:text-slate-400">
                <th className="py-3 px-4 w-16">No</th>
                <th className="py-3 px-4 min-w-[300px]">Review</th>
                <th className="py-3 px-4 w-40">Aspect</th>
                <th className="py-3 px-4 w-36">Actual Sentiment</th>
                <th className="py-3 px-4 w-36">Predicted Sentiment</th>
                <th className="py-3 px-4 w-28 text-right">Confidence</th>
                <th className="py-3 px-4 w-32">Status</th>
              </tr>
            </thead>
            <tbody
              className={`divide-y divide-slate-200 dark:divide-slate-800/70 text-xs transition-opacity duration-100 ${
                isQuerying && pagedRows.length > 0 ? 'opacity-70' : 'opacity-100'
              }`}
            >
              {pagedRows.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-10 text-center text-slate-500 dark:text-slate-400">
                    {isQuerying
                      ? 'Memuat hasil klasifikasi...'
                      : 'Tidak ada hasil klasifikasi yang cocok dengan filter saat ini.'}
                  </td>
                </tr>
              ) : (
                pagedRows.map((row, idx) => (
                  <PredictionRow
                    key={`${row.id}-${idx}`}
                    row={row}
                    num={(page - 1) * pageSize + idx + 1}
                  />
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination Footer */}
        <div className="px-5 py-3.5 border-t border-slate-200 dark:border-slate-800 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 text-xs text-slate-500 dark:text-slate-400">
          <div className="flex items-center gap-3">
            <span className="font-mono tabular-nums">
              Halaman {formatNumber(page)} dari {formatNumber(totalPages)}
            </span>
            <select
              value={pageSize}
              onChange={(e) => {
                setPageSize(Number(e.target.value));
                setPage(1);
              }}
              aria-label="Baris per halaman"
              className="bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-md px-2 py-1 text-xs text-slate-700 dark:text-slate-300"
            >
              {[15, 20, 50, 100].map((n) => (
                <option key={n} value={n}>
                  {n} / halaman
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={page <= 1}
              className="p-1.5 rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-40 text-slate-700 dark:text-slate-300"
              aria-label="Halaman sebelumnya"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              disabled={page >= totalPages}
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
