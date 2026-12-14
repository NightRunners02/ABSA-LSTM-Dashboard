import React, { useEffect, useRef, useState } from 'react';
import {
  Upload,
  AlertTriangle,
  CheckCircle2,
  Trash2,
  RotateCcw,
  Search,
  ChevronLeft,
  ChevronRight,
  FileSpreadsheet,
  Save,
  Download,
  Database,
  RefreshCw,
} from 'lucide-react';
import {
  ColumnMapping,
  DatasetValidationReport,
  RawCsvMeta,
  ReviewRecord,
} from '../types/absa';
import { formatBytes, formatNumber, getSentimentTextClass } from '../utils/formatters';
import { dataWorkerClient } from '../utils/workerClient';
import {
  AbsaDatasetRowsStats,
  SupabaseDatasetItem,
  SupabaseSyncStatus,
} from '../utils/supabaseSync';

interface DatasetViewProps {
  meta: RawCsvMeta | null;
  report: DatasetValidationReport | null;
  mapping: ColumnMapping;
  delimiterMode: 'auto' | ',' | ';' | '\t';
  isLoading: boolean;
  loadingPhase: string;
  loadingProgress: number;
  parseError: string | null;
  initialPreviewRows?: ReviewRecord[];
  supabaseSync?: SupabaseSyncStatus;
  activeSupabaseDataset?: SupabaseDatasetItem | null;
  dbRowStats?: AbsaDatasetRowsStats | null;
  isSyncingDbRows?: boolean;
  hasUnsavedDatasetChanges?: boolean;
  isDownloadingCsv?: boolean;
  onUploadFile: (file: File, delimiter: 'auto' | ',' | ';' | '\t') => void;
  onChangeDelimiter: (delimiter: 'auto' | ',' | ';' | '\t') => void;
  onUpdateMapping: (mapping: ColumnMapping) => void;
  onCleanMissingRows: () => void;
  onCleanDuplicates: () => void;
  onExcludeLabels: (labelsToExclude: string[]) => void;
  onResetDataset: () => void;
  onSaveDatasetToSupabase?: () => void;
  onSyncDbRowsToSupabase?: () => void;
  onDownloadCsv?: () => void;
  onProceedToPreprocessing: () => void;
}

export const DatasetView: React.FC<DatasetViewProps> = React.memo(({
  meta,
  report,
  mapping,
  delimiterMode,
  isLoading,
  loadingPhase,
  loadingProgress,
  parseError,
  initialPreviewRows,
  supabaseSync,
  activeSupabaseDataset,
  dbRowStats,
  isSyncingDbRows = false,
  hasUnsavedDatasetChanges = false,
  isDownloadingCsv = false,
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
  onProceedToPreprocessing,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [searchTerm, setSearchTerm] = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [page, setPage] = useState(1);
  const [pageRows, setPageRows] = useState<ReviewRecord[]>(initialPreviewRows ?? []);
  const [totalFiltered, setTotalFiltered] = useState(report?.totalRows ?? 0);
  const [totalPages, setTotalPages] = useState(
    report ? Math.max(1, Math.ceil(report.totalRows / 15)) : 1
  );
  const [selectedLabelsToRemove, setSelectedLabelsToRemove] = useState<string[]>([]);
  const pageSize = 15;

  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedSearch(searchTerm);
      setPage(1);
    }, 180);
    return () => clearTimeout(timer);
  }, [searchTerm]);

  useEffect(() => {
    if (!report) {
      setPageRows([]);
      setTotalFiltered(0);
      setTotalPages(1);
      return;
    }

    // Instant zero-delay preview for initial load or page 1 without search
    if (page === 1 && !debouncedSearch && initialPreviewRows && initialPreviewRows.length > 0) {
      setPageRows(initialPreviewRows);
      setTotalFiltered(report.totalRows);
      setTotalPages(Math.max(1, Math.ceil(report.totalRows / pageSize)));
      return;
    }

    let cancelled = false;
    dataWorkerClient
      .queryDatasetPage({ page, pageSize, search: debouncedSearch })
      .then((res) => {
        if (cancelled) return;
        setPageRows(res.rows);
        setTotalFiltered(res.totalFiltered);
        setTotalPages(res.totalPages);
        if (res.page && res.page !== page) {
          setPage(res.page);
        }
      })
      .catch((err) => {
        console.error('Query dataset page failed:', err);
      });

    return () => {
      cancelled = true;
    };
  }, [report, page, debouncedSearch, initialPreviewRows]);

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    setPage(1);
    setSearchTerm('');
    setSelectedLabelsToRemove([]);
    onUploadFile(file, delimiterMode);
  };

  const toggleLabelToRemove = (label: string) => {
    setSelectedLabelsToRemove((prev) =>
      prev.includes(label) ? prev.filter((l) => l !== label) : [...prev, label]
    );
  };

  const hasChangesFromOriginal =
    report !== null &&
    report.originalTotalRows > 0 &&
    report.totalRows !== report.originalTotalRows;

  return (
    <div className="space-y-6">
      {/* Header & Upload Zone */}
      <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 mb-5">
          <div>
            <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
              Unggah & Validasi Dataset Penelitian
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
              Unggah file <span className="font-mono text-slate-800 dark:text-slate-300">DF_PeduliLindungi_ABSA.csv</span>.
              Pemrosesan berjalan di Web Worker secara streaming sehingga 500.000+ baris tetap lancar tanpa lag.
            </p>
          </div>
          <div className="flex items-center gap-3 shrink-0">
            <label className="text-xs text-slate-600 dark:text-slate-400 whitespace-nowrap" htmlFor="delimiter-select">
              Delimiter CSV
            </label>
            <select
              id="delimiter-select"
              value={delimiterMode}
              disabled={isLoading}
              onChange={(e) =>
                onChangeDelimiter(e.target.value as 'auto' | ',' | ';' | '\t')
              }
              className="bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 text-slate-800 dark:text-slate-200 text-xs rounded-lg px-3 py-2 focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              <option value="auto">Deteksi Otomatis</option>
              <option value=",">Koma (,)</option>
              <option value=";">Titik Koma (;)</option>
              <option value="\t">Tab (\t)</option>
            </select>
          </div>
        </div>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            if (!isLoading) setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
            if (!isLoading) handleFiles(e.dataTransfer.files);
          }}
          onClick={() => {
            if (!isLoading) fileInputRef.current?.click();
          }}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if ((e.key === 'Enter' || e.key === ' ') && !isLoading) {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          className={`border border-dashed rounded-xl p-8 text-center transition-colors ${
            isLoading ? 'cursor-wait opacity-90' : 'cursor-pointer'
          } ${
            isDragging
              ? 'border-blue-500 bg-blue-50 dark:bg-blue-500/10'
              : 'border-slate-300 dark:border-slate-700 hover:border-slate-400 dark:hover:border-slate-600 bg-slate-50 dark:bg-[#0B1120]/60'
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={(e) => {
              handleFiles(e.target.files);
              e.target.value = '';
            }}
          />
          <div className="w-11 h-11 rounded-lg bg-white dark:bg-slate-800/80 border border-slate-200 dark:border-slate-700/70 flex items-center justify-center mx-auto mb-3 text-blue-600 dark:text-blue-400">
            <Upload className="w-5 h-5" />
          </div>
          <p className="text-sm font-medium text-slate-800 dark:text-slate-200">
            {isLoading
              ? loadingPhase || 'Membaca dan memvalidasi dataset CSV...'
              : 'Klik untuk memilih file CSV atau seret file ke area ini'}
          </p>
          {isLoading ? (
            <div className="max-w-md mx-auto mt-4">
              <div className="w-full h-2 bg-slate-200 dark:bg-slate-800 rounded-full overflow-hidden">
                <div
                  className="h-full bg-blue-500 transition-[width] duration-150"
                  style={{ width: `${Math.max(4, loadingProgress)}%` }}
                />
              </div>
              <div className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400 mt-1.5">
                {loadingProgress}%
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1.5">
              Format didukung: CSV UTF-8 dengan kolom{' '}
              <span className="font-mono text-slate-700 dark:text-slate-300">comment, preprocess, sentiment, aspect</span>
            </p>
          )}
        </div>

        {parseError && (
          <div className="mt-4 p-3.5 rounded-lg bg-rose-50 dark:bg-rose-950/40 border border-rose-300 dark:border-rose-800/60 flex items-start gap-3 text-sm text-rose-700 dark:text-rose-300">
            <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0 text-rose-600 dark:text-rose-400" />
            <span>{parseError}</span>
          </div>
        )}

        {supabaseSync && supabaseSync.state !== 'idle' && (
          <div
            className={`mt-4 p-3.5 rounded-lg border text-xs space-y-2 ${
              supabaseSync.state === 'error'
                ? 'bg-amber-50 dark:bg-amber-950/30 border-amber-300 dark:border-amber-800/60 text-amber-800 dark:text-amber-300'
                : supabaseSync.state === 'saved'
                  ? 'bg-emerald-50 dark:bg-emerald-950/30 border-emerald-300 dark:border-emerald-800/60 text-emerald-800 dark:text-emerald-300'
                  : 'bg-blue-50 dark:bg-blue-950/30 border-blue-200 dark:border-blue-800/60 text-blue-800 dark:text-blue-300'
            }`}
          >
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2.5 min-w-0">
                {supabaseSync.state === 'saved' ? (
                  <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-600 dark:text-emerald-400" />
                ) : supabaseSync.state === 'error' ? (
                  <AlertTriangle className="w-4 h-4 shrink-0 text-amber-600 dark:text-amber-400" />
                ) : (
                  <div className="w-3.5 h-3.5 rounded-full border-2 border-blue-600 border-t-transparent animate-spin shrink-0" />
                )}
                <span className="truncate">{supabaseSync.message}</span>
              </div>
              {supabaseSync.state === 'syncing' && (
                <span className="font-mono tabular-nums shrink-0">
                  {supabaseSync.totalBytes && supabaseSync.totalBytes > 0
                    ? `${formatBytes(supabaseSync.uploadedBytes ?? 0)} / ${formatBytes(supabaseSync.totalBytes)} (${supabaseSync.uploadPercent ?? 0}%)`
                    : supabaseSync.totalRows > 0
                      ? `${formatNumber(supabaseSync.syncedRows)} / ${formatNumber(supabaseSync.totalRows)} baris`
                      : ''}
                </span>
              )}
            </div>
            {supabaseSync.state === 'syncing' &&
              (supabaseSync.totalBytes && supabaseSync.totalBytes > 0 ? (
                <div className="w-full h-1.5 bg-blue-100 dark:bg-blue-950/70 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-blue-600 dark:bg-blue-400 transition-[width] duration-150"
                    style={{
                      width: `${Math.min(100, Math.max(2, supabaseSync.uploadPercent ?? 2))}%`,
                    }}
                  />
                </div>
              ) : supabaseSync.totalRows > 0 ? (
                <div className="w-full h-1.5 bg-blue-100 dark:bg-blue-950/70 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-blue-600 dark:bg-blue-400 transition-[width] duration-150"
                    style={{
                      width: `${Math.min(
                        100,
                        Math.max(
                          2,
                          Math.round((supabaseSync.syncedRows / supabaseSync.totalRows) * 100)
                        )
                      )}%`,
                    }}
                  />
                </div>
              ) : null)}
          </div>
        )}
      </section>

      {meta && report && (
        <>
          {/* Supabase Storage & Export Action Bar */}
          <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
            <div className="flex items-start sm:items-center gap-3 min-w-0">
              <div className="p-2 rounded-lg bg-slate-100 dark:bg-slate-800 text-blue-600 dark:text-blue-400 shrink-0">
                <Database className="w-4 h-4" />
              </div>
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-sm font-semibold text-slate-900 dark:text-slate-100 truncate">
                    {report.fileName}
                  </span>
                  {activeSupabaseDataset ? (
                    <span className="inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-mono bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-800/60">
                      Supabase v{activeSupabaseDataset.currentVersion}
                      {hasUnsavedDatasetChanges ? ' · Perubahan lokal belum disimpan' : ''}
                    </span>
                  ) : (
                    <span className="inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-mono bg-amber-50 dark:bg-amber-950/40 text-amber-700 dark:text-amber-300 border border-amber-200 dark:border-amber-800/60">
                      Belum tersimpan di Supabase
                    </span>
                  )}
                </div>
                <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                  {formatNumber(report.totalRows)} baris · {formatBytes(report.fileSizeBytes)} · Encoding UTF-8
                </p>
                {activeSupabaseDataset && dbRowStats && (
                  <p className="text-[11px] font-mono mt-1 text-slate-600 dark:text-slate-300">
                    Tabel <span className="font-semibold">absa_dataset_rows</span> (v
                    {dbRowStats.datasetVersion}):{' '}
                    <span
                      className={
                        dbRowStats.actualRowCount >= report.totalRows &&
                        !dbRowStats.hasGaps &&
                        !dbRowStats.hasDuplicates
                          ? 'text-emerald-600 dark:text-emerald-400 font-semibold'
                          : 'text-amber-600 dark:text-amber-400 font-semibold'
                      }
                    >
                      {formatNumber(dbRowStats.actualRowCount)} / {formatNumber(report.totalRows)} baris
                    </span>
                    {dbRowStats.actualRowCount >= report.totalRows &&
                    !dbRowStats.hasGaps &&
                    !dbRowStats.hasDuplicates
                      ? ' · Terverifikasi Lengkap'
                      : dbRowStats.actualRowCount > 0
                        ? ' · Parsial (Siap Dilanjutkan)'
                        : ' · Belum Tersinkron ke Tabel Baris'}
                  </p>
                )}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2.5 shrink-0">
              {activeSupabaseDataset &&
                onSyncDbRowsToSupabase &&
                (!dbRowStats ||
                  dbRowStats.actualRowCount < report.totalRows ||
                  dbRowStats.hasGaps ||
                  dbRowStats.hasDuplicates) && (
                  <button
                    type="button"
                    disabled={isLoading || isSyncingDbRows || supabaseSync?.state === 'syncing'}
                    onClick={onSyncDbRowsToSupabase}
                    className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg border border-amber-300 dark:border-amber-700/60 bg-amber-50 dark:bg-amber-950/30 hover:bg-amber-100 dark:hover:bg-amber-950/50 disabled:opacity-45 text-amber-800 dark:text-amber-300 text-xs font-medium transition-colors whitespace-nowrap"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${isSyncingDbRows ? 'animate-spin' : ''}`} />
                    <span>
                      {isSyncingDbRows
                        ? 'Menyinkronkan Baris...'
                        : dbRowStats && dbRowStats.actualRowCount > 0
                          ? `Lanjutkan Sinkron Baris (${formatNumber(dbRowStats.actualRowCount)}/${formatNumber(report.totalRows)})`
                          : 'Sinkronkan ke absa_dataset_rows'}
                    </span>
                  </button>
                )}

              {onSaveDatasetToSupabase && (
                <button
                  type="button"
                  disabled={isLoading || isSyncingDbRows || supabaseSync?.state === 'syncing'}
                  onClick={onSaveDatasetToSupabase}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-45 text-white text-xs font-medium transition-colors whitespace-nowrap"
                >
                  <Save className="w-3.5 h-3.5" />
                  <span>
                    {supabaseSync?.state === 'syncing'
                      ? 'Menyimpan...'
                      : activeSupabaseDataset
                        ? 'Perbarui Dataset (Save)'
                        : 'Save Dataset'}
                  </span>
                </button>
              )}

              {onDownloadCsv && (
                <button
                  type="button"
                  disabled={isLoading || isDownloadingCsv}
                  onClick={onDownloadCsv}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-[#0B1120] hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-45 text-xs font-medium text-slate-800 dark:text-slate-200 transition-colors whitespace-nowrap"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>{isDownloadingCsv ? 'Menyiapkan UTF-8 CSV...' : 'Download CSV'}</span>
                </button>
              )}
            </div>
          </section>

          {/* Dataset Summary Metrics */}
          <section className="grid grid-cols-2 lg:grid-cols-5 gap-4">
            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-4">
              <div className="text-xs text-slate-500 dark:text-slate-400">Nama File & Ukuran</div>
              <div className="text-sm font-semibold text-slate-900 dark:text-slate-100 mt-1 truncate" title={report.fileName}>
                {report.fileName}
              </div>
              <div className="text-xs font-mono text-slate-500 dark:text-slate-400 mt-1">
                {formatBytes(report.fileSizeBytes)} · Delimiter{' '}
                {report.detectedDelimiter === '\t' ? 'TAB' : `"${report.detectedDelimiter}"`}
              </div>
            </div>

            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-4">
              <div className="text-xs text-slate-500 dark:text-slate-400">Total Baris Saat Ini</div>
              <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 dark:text-slate-100 mt-1">
                {formatNumber(report.totalRows)}
              </div>
              <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">
                {formatNumber(report.validRows)} baris siap pakai
              </div>
            </div>

            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-4">
              <div className="text-xs text-slate-500 dark:text-slate-400">Jumlah Kolom</div>
              <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 dark:text-slate-100 mt-1">
                {report.columns.length}
              </div>
              <div className="text-xs font-mono text-slate-500 dark:text-slate-400 mt-1 truncate" title={report.columns.join(', ')}>
                {report.columns.join(', ')}
              </div>
            </div>

            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-4">
              <div className="text-xs text-slate-500 dark:text-slate-400">Kelas Sentimen Aktual</div>
              <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 dark:text-slate-100 mt-1">
                {report.uniqueSentiments.length}
              </div>
              <div className="text-xs text-slate-500 dark:text-slate-400 mt-1 truncate">
                {report.uniqueSentiments.join(' · ') || 'Belum terpetakan'}
              </div>
            </div>

            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-4">
              <div className="text-xs text-slate-500 dark:text-slate-400">Kategori Aspek Aktual</div>
              <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 dark:text-slate-100 mt-1">
                {report.uniqueAspects.length}
              </div>
              <div className="text-xs text-slate-500 dark:text-slate-400 mt-1 truncate" title={report.uniqueAspects.join(', ')}>
                {report.uniqueAspects.join(' · ') || 'Belum terpetakan'}
              </div>
            </div>
          </section>

          {/* Column Mapping & Data Quality Audit */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
            {/* Column Mapping */}
            <section className="xl:col-span-5 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6">
              <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100 mb-1">
                Pemetaan Kolom Dataset
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 mb-5">
                Pastikan kolom CSV terpetakan dengan benar ke variabel penelitian ABSA.
              </p>

              <div className="space-y-4">
                {(
                  [
                    { key: 'comment', label: 'Kolom Ulasan Asli (comment)', required: true },
                    { key: 'preprocess', label: 'Kolom Preprocessing (preprocess)', required: false },
                    { key: 'sentiment', label: 'Kolom Label Sentimen (sentiment)', required: true },
                    { key: 'aspect', label: 'Kolom Kategori Aspek (aspect)', required: true },
                  ] as const
                ).map((item) => (
                  <div key={item.key}>
                    <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                      {item.label}
                      {item.required && <span className="text-rose-600 dark:text-rose-400 ml-1">*</span>}
                    </label>
                    <select
                      value={mapping[item.key]}
                      disabled={isLoading}
                      onChange={(e) => {
                        setPage(1);
                        onUpdateMapping({ ...mapping, [item.key]: e.target.value });
                      }}
                      className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 text-slate-800 dark:text-slate-200 text-sm rounded-lg px-3 py-2 focus:outline-none focus:ring-2 focus:ring-blue-500"
                    >
                      <option value="">-- Tidak Dipilih --</option>
                      {report.columns.map((col) => (
                        <option key={col} value={col}>
                          {col}
                        </option>
                      ))}
                    </select>
                  </div>
                ))}
              </div>

              <div className="mt-6 pt-5 border-t border-slate-200 dark:border-slate-800 flex items-center justify-between gap-3">
                <span className="text-xs text-slate-500 dark:text-slate-400">
                  Ditemukan {report.columns.length} kolom pada file CSV
                </span>
                <button
                  type="button"
                  onClick={onProceedToPreprocessing}
                  disabled={report.validRows === 0 || isLoading}
                  className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-40 text-white text-xs font-medium transition-colors whitespace-nowrap shrink-0"
                >
                  Lanjut ke Preprocessing
                </button>
              </div>
            </section>

            {/* Data Quality Audit & Cleaning */}
            <section className="xl:col-span-7 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6">
              <div className="flex items-center justify-between gap-4 mb-5">
                <div>
                  <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                    Audit Kualitas Data & Pembersihan Terkontrol
                  </h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                    Pembersihan dilakukan hanya atas persetujuan peneliti tanpa mengubah label sentimen secara otomatis.
                  </p>
                </div>
                {hasChangesFromOriginal && (
                  <button
                    type="button"
                    disabled={isLoading}
                    onClick={() => {
                      setSelectedLabelsToRemove([]);
                      onResetDataset();
                    }}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 text-xs text-slate-700 dark:text-slate-300 transition-colors whitespace-nowrap shrink-0"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    <span>Reset Data Asli</span>
                  </button>
                )}
              </div>

              {/* Quality Metrics Grid */}
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 mb-5">
                <div className="p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
                  <div className="text-xs text-slate-500 dark:text-slate-400">Baris Kosong / Tidak Lengkap</div>
                  <div className="text-lg font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100 mt-1">
                    {formatNumber(report.totalRows - report.validRows)}
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
                  <div className="text-xs text-slate-500 dark:text-slate-400">Data Duplikat</div>
                  <div className="text-lg font-mono tabular-nums font-semibold text-amber-600 dark:text-amber-400 mt-1">
                    {formatNumber(report.duplicateRowCount)}
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
                  <div className="text-xs text-slate-500 dark:text-slate-400">Pergeseran / Malformed</div>
                  <div className="text-lg font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100 mt-1">
                    {formatNumber(report.malformedRowCount)}
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
                  <div className="text-xs text-slate-500 dark:text-slate-400">Missing comment</div>
                  <div className="text-sm font-mono tabular-nums text-slate-800 dark:text-slate-200 mt-1">
                    {formatNumber(report.missingCommentCount)} baris
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
                  <div className="text-xs text-slate-500 dark:text-slate-400">Missing preprocess</div>
                  <div className="text-sm font-mono tabular-nums text-slate-800 dark:text-slate-200 mt-1">
                    {formatNumber(report.missingPreprocessCount)} baris
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
                  <div className="text-xs text-slate-500 dark:text-slate-400">Missing sentiment / aspect</div>
                  <div className="text-sm font-mono tabular-nums text-slate-800 dark:text-slate-200 mt-1">
                    {formatNumber(report.missingSentimentCount)} / {formatNumber(report.missingAspectCount)}
                  </div>
                </div>
              </div>

              {/* Action Buttons */}
              <div className="flex flex-wrap items-center gap-3 mb-5">
                <button
                  type="button"
                  onClick={onCleanMissingRows}
                  disabled={report.totalRows - report.validRows === 0 || isLoading}
                  className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 disabled:opacity-40 border border-slate-300 dark:border-slate-700 text-xs font-medium text-slate-800 dark:text-slate-200 transition-colors whitespace-nowrap"
                >
                  <Trash2 className="w-3.5 h-3.5 text-rose-600 dark:text-rose-400" />
                  <span>Hapus Baris Tidak Lengkap ({formatNumber(report.totalRows - report.validRows)})</span>
                </button>
                <button
                  type="button"
                  onClick={onCleanDuplicates}
                  disabled={report.duplicateRowCount === 0 || isLoading}
                  className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 disabled:opacity-40 border border-slate-300 dark:border-slate-700 text-xs font-medium text-slate-800 dark:text-slate-200 transition-colors whitespace-nowrap"
                >
                  <Trash2 className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400" />
                  <span>Hapus Duplikat ({formatNumber(report.duplicateRowCount)})</span>
                </button>
              </div>

              {/* Discovered Sentiment & Aspect Values */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-4 border-t border-slate-200 dark:border-slate-800">
                <div>
                  <div className="text-xs font-medium text-slate-700 dark:text-slate-300 mb-2">
                    Distribusi Label Sentimen Aktual
                  </div>
                  <div className="space-y-1.5 max-h-40 overflow-y-auto pr-1">
                    {report.uniqueSentiments.slice(0, 20).map((label) => {
                      const count = report.sentimentDistribution[label] ?? 0;
                      const isSuspicious = report.invalidOrRareLabels.includes(label);
                      const checked = selectedLabelsToRemove.includes(label);
                      return (
                        <label
                          key={label}
                          className="flex items-center justify-between gap-2 text-xs py-1 px-2 rounded bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800/80 cursor-pointer hover:border-slate-300 dark:hover:border-slate-700"
                        >
                          <div className="flex items-center gap-2 min-w-0">
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() => toggleLabelToRemove(label)}
                              className="rounded border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900 text-blue-600 focus:ring-blue-500"
                            />
                            <span className={`font-mono truncate ${getSentimentTextClass(label)}`}>
                              {label}
                            </span>
                            {isSuspicious && (
                              <span className="text-amber-600 dark:text-amber-400 text-[11px] shrink-0">
                                (anomali/jarang)
                              </span>
                            )}
                          </div>
                          <span className="font-mono tabular-nums text-slate-700 dark:text-slate-300 shrink-0">
                            {formatNumber(count)}
                          </span>
                        </label>
                      );
                    })}
                    {report.uniqueSentiments.length > 20 && (
                      <div className="text-[11px] text-slate-500 dark:text-slate-400 px-1 pt-1">
                        Menampilkan 20 dari {formatNumber(report.uniqueSentiments.length)} label unik.
                      </div>
                    )}
                  </div>
                  {selectedLabelsToRemove.length > 0 && (
                    <button
                      type="button"
                      disabled={isLoading}
                      onClick={() => {
                        onExcludeLabels(selectedLabelsToRemove);
                        setSelectedLabelsToRemove([]);
                      }}
                      className="mt-2 w-full py-1.5 px-3 rounded-lg bg-rose-50 dark:bg-rose-600/20 hover:bg-rose-100 dark:hover:bg-rose-600/30 border border-rose-300 dark:border-rose-700/60 text-xs text-rose-700 dark:text-rose-300 font-medium transition-colors"
                    >
                      Hapus Baris dengan Label Terpilih ({selectedLabelsToRemove.join(', ')})
                    </button>
                  )}
                </div>

                <div>
                  <div className="text-xs font-medium text-slate-700 dark:text-slate-300 mb-2">
                    Distribusi Kategori Aspek Aktual
                  </div>
                  <div className="space-y-1.5 max-h-40 overflow-y-auto pr-1">
                    {report.uniqueAspects.slice(0, 30).map((asp) => (
                      <div
                        key={asp}
                        className="flex items-center justify-between gap-2 text-xs py-1.5 px-2.5 rounded bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800/80"
                      >
                        <span className="text-slate-800 dark:text-slate-200 truncate">{asp}</span>
                        <span className="font-mono tabular-nums text-slate-500 dark:text-slate-400 shrink-0">
                          {formatNumber(report.aspectDistribution[asp] ?? 0)}
                        </span>
                      </div>
                    ))}
                    {report.uniqueAspects.length > 30 && (
                      <div className="text-[11px] text-slate-500 dark:text-slate-400 px-1 pt-1">
                        Menampilkan 30 dari {formatNumber(report.uniqueAspects.length)} aspek unik.
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </section>
          </div>

          {/* Dataset Preview Table */}
          <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl overflow-hidden [contain:layout_style] [content-visibility:auto] [contain-intrinsic-size:auto_420px]">
            <div className="p-5 border-b border-slate-200 dark:border-slate-800 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
              <div className="flex items-center gap-2.5">
                <FileSpreadsheet className="w-4 h-4 text-blue-600 dark:text-blue-400 shrink-0" />
                <div>
                  <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                    Pratinjau Dataset
                  </h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Menampilkan {formatNumber(totalFiltered)} dari {formatNumber(report.totalRows)} baris data
                  </p>
                </div>
              </div>

              <div className="relative w-full sm:w-72">
                <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  placeholder="Cari ulasan, aspek, atau sentimen..."
                  className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg pl-9 pr-3 py-2 text-xs text-slate-800 dark:text-slate-200 placeholder:text-slate-400 dark:placeholder:text-slate-500 focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#0B1120]/70 text-xs font-medium text-slate-600 dark:text-slate-400">
                    <th className="py-3 px-4 w-16">No</th>
                    <th className="py-3 px-4 min-w-[260px]">Comment (Ulasan Asli)</th>
                    <th className="py-3 px-4 min-w-[220px]">Preprocess</th>
                    <th className="py-3 px-4 w-36">Aspect</th>
                    <th className="py-3 px-4 w-28">Sentiment</th>
                    <th className="py-3 px-4 w-32">Validasi</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-800/70 text-xs">
                  {pageRows.map((row, idx) => {
                    const rowNum = (page - 1) * pageSize + idx + 1;
                    const isValid =
                      (row.comment.length > 0 || row.preprocess.length > 0) &&
                      row.sentiment.length > 0 &&
                      row.aspect.length > 0;
                    return (
                      <tr key={row.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/30 transition-colors">
                        <td className="py-3 px-4 font-mono tabular-nums text-slate-500 dark:text-slate-400">
                          {formatNumber(rowNum)}
                        </td>
                        <td className="py-3 px-4 text-slate-800 dark:text-slate-200 max-w-md">
                          <div className="line-clamp-2">{row.comment || <span className="text-slate-400 dark:text-slate-500 italic">kosong</span>}</div>
                        </td>
                        <td className="py-3 px-4 text-slate-600 dark:text-slate-400 font-mono max-w-sm">
                          <div className="line-clamp-2">{row.preprocess || <span className="text-slate-400 dark:text-slate-600 italic">kosong</span>}</div>
                        </td>
                        <td className="py-3 px-4 text-slate-800 dark:text-slate-200 whitespace-nowrap">
                          {row.aspect || <span className="text-rose-600 dark:text-rose-400">kosong</span>}
                        </td>
                        <td className={`py-3 px-4 font-mono font-medium whitespace-nowrap ${getSentimentTextClass(row.sentiment)}`}>
                          {row.sentiment || <span className="text-rose-600 dark:text-rose-400">kosong</span>}
                        </td>
                        <td className="py-3 px-4 whitespace-nowrap">
                          {isValid && !row.isDuplicate ? (
                            <span className="inline-flex items-center gap-1.5 text-emerald-600 dark:text-emerald-400">
                              <CheckCircle2 className="w-3.5 h-3.5" />
                              <span>Valid</span>
                            </span>
                          ) : row.isDuplicate ? (
                            <span className="inline-flex items-center gap-1.5 text-amber-600 dark:text-amber-400">
                              <AlertTriangle className="w-3.5 h-3.5" />
                              <span>Duplikat</span>
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1.5 text-rose-600 dark:text-rose-400">
                              <AlertTriangle className="w-3.5 h-3.5" />
                              <span>Tidak Lengkap</span>
                            </span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Pagination */}
            <div className="px-5 py-3.5 border-t border-slate-200 dark:border-slate-800 flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
              <span className="font-mono tabular-nums">
                Halaman {formatNumber(page)} dari {formatNumber(totalPages)}
              </span>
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
        </>
      )}
    </div>
  );
});
