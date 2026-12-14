import React, { useEffect, useState } from 'react';
import * as tf from '@tensorflow/tfjs';
import { Play, Sparkles } from 'lucide-react';
import { TrainedModelArtifact } from '../types/absa';
import { predictSingleReview } from '../utils/absaModel';
import {
  formatPercent,
  getSentimentColor,
  getSentimentTextClass,
  isNeutralLabel,
} from '../utils/formatters';
import { EmptyStatePanel } from './EmptyStatePanel';

interface SimulationViewProps {
  model: tf.LayersModel | null;
  artifact: TrainedModelArtifact | null;
  hasDataset: boolean;
  onGoToDataset: () => void;
  onGoToModeling: () => void;
}

export const SimulationView: React.FC<SimulationViewProps> = React.memo(({
  model,
  artifact,
  hasDataset,
  onGoToDataset,
  onGoToModeling,
}) => {
  const [reviewText, setReviewText] = useState('');
  const [selectedAspect, setSelectedAspect] = useState('');
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictionError, setPredictionError] = useState<string | null>(null);
  const [result, setResult] = useState<{
    aspect: string;
    predictedSentiment: string;
    confidence: number;
    probabilities: Record<string, number>;
    processedText: string;
    tokens: string[];
    sequence: number[];
  } | null>(null);

  useEffect(() => {
    setResult(null);
    setPredictionError(null);
  }, [artifact]);

  if (!hasDataset) {
    return (
      <EmptyStatePanel
        variant="no-dataset"
        title="Dataset Belum Tersedia"
        description="Unggah dataset DF_PeduliLindungi_ABSA.csv terlebih dahulu pada halaman Dataset Management."
        actionLabel="Buka Dataset Management"
        onAction={onGoToDataset}
      />
    );
  }

  if (!model || !artifact) {
    return (
      <EmptyStatePanel
        variant="no-model"
        title="Model LSTM Belum Dilatih"
        description="Simulasi prediksi menggunakan tokenizer, konfigurasi, dan bobot model LSTM hasil training terakhir. Latih model terlebih dahulu pada halaman Pemodelan & Training."
        actionLabel="Buka Pemodelan & Training"
        onAction={onGoToModeling}
      />
    );
  }

  const activeAspect =
    selectedAspect && artifact.aspects.includes(selectedAspect)
      ? selectedAspect
      : artifact.aspects[0] ?? '';

  const testSamples = artifact.evaluation.previewPredictions.slice(0, 6);

  const handlePredict = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!reviewText.trim()) {
      setPredictionError('Masukkan teks ulasan terlebih dahulu.');
      return;
    }
    setPredictionError(null);
    setIsPredicting(true);

    try {
      const out = await predictSingleReview({
        model,
        artifact,
        reviewText,
        aspect: activeAspect,
      });
      setResult({ ...out, aspect: activeAspect });
    } catch (err) {
      setPredictionError(
        err instanceof Error ? err.message : 'Gagal menjalankan inferensi LSTM.'
      );
    } finally {
      setIsPredicting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        {/* Input Form */}
        <section className="xl:col-span-6 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6">
          <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100 mb-1">
            Simulasi Prediksi Sentimen Berbasis Aspek
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-5">
            Uji ulasan baru menggunakan tokenizer ({artifact.vocabSize} kosakata), konfigurasi preprocessing, dan model ABSA-LSTM hasil pelatihan terakhir.
          </p>

          <form onSubmit={handlePredict} className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5" htmlFor="sim-aspect">
                Aspek yang Dianalisis
              </label>
              <select
                id="sim-aspect"
                value={activeAspect}
                onChange={(e) => setSelectedAspect(e.target.value)}
                className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg px-3 py-2.5 text-sm text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                {artifact.aspects.map((asp) => (
                  <option key={asp} value={asp}>
                    {asp}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5" htmlFor="sim-review">
                Teks Ulasan Aplikasi PeduliLindungi
              </label>
              <textarea
                id="sim-review"
                rows={5}
                value={reviewText}
                onChange={(e) => setReviewText(e.target.value)}
                placeholder="Ketik atau tempel teks ulasan pengguna untuk menguji prediksi sentimen pada aspek terpilih..."
                className="w-full bg-slate-50 dark:bg-[#0B1120] border border-slate-300 dark:border-slate-700 rounded-lg p-3 text-sm text-slate-900 dark:text-slate-100 placeholder:text-slate-400 dark:placeholder:text-slate-500 focus:outline-none focus:ring-2 focus:ring-blue-500 resize-y"
              />
            </div>

            {predictionError && (
              <div className="text-xs text-rose-600 dark:text-rose-400">{predictionError}</div>
            )}

            <button
              type="submit"
              disabled={isPredicting || !reviewText.trim()}
              className="w-full inline-flex items-center justify-center gap-2 py-2.5 px-4 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-40 text-white text-sm font-medium transition-colors whitespace-nowrap"
            >
              <Play className="w-4 h-4" />
              <span>{isPredicting ? 'Menghitung Inferensi...' : 'Prediksi Sentimen Aspek'}</span>
            </button>
          </form>

          {/* Real Samples from Testing Set */}
          {testSamples.length > 0 && (
            <div className="mt-6 pt-5 border-t border-slate-200 dark:border-slate-800">
              <div className="text-xs font-medium text-slate-700 dark:text-slate-300 mb-2.5">
                Ambil Sampel dari Testing Dataset Aktual
              </div>
              <div className="space-y-2 max-h-56 overflow-y-auto pr-1">
                {testSamples.map((sample, idx) => (
                  <button
                    key={`${sample.id}-${idx}`}
                    type="button"
                    onClick={() => {
                      setReviewText(sample.review);
                      setSelectedAspect(sample.aspect);
                    }}
                    className="w-full text-left p-2.5 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700 transition-colors"
                  >
                    <div className="flex items-center justify-between gap-2 text-[11px] font-mono text-slate-500 dark:text-slate-400 mb-1">
                      <span>{sample.aspect}</span>
                      <span className={getSentimentTextClass(sample.actualSentiment)}>
                        Aktual: {sample.actualSentiment}
                      </span>
                    </div>
                    <div className="text-xs text-slate-800 dark:text-slate-200 line-clamp-2">{sample.review}</div>
                  </button>
                ))}
              </div>
            </div>
          )}
        </section>

        {/* Prediction Output */}
        <section className="xl:col-span-6 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-6 flex flex-col justify-between">
          <div>
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100 mb-1">
              Hasil Inferensi Model ABSA-LSTM
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mb-5">
              Probabilitas softmax dan jejak tokenisasi untuk aspek yang dipilih.
            </p>

            {result ? (
              <div className="space-y-6">
                {/* Main Prediction Result */}
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                  <div className="p-4 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
                    <div className="text-xs text-slate-500 dark:text-slate-400">Aspek Dianalisis</div>
                    <div className="text-lg font-semibold text-slate-900 dark:text-slate-100 mt-1">
                      {result.aspect}
                    </div>
                  </div>
                  <div className="p-4 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
                    <div className="text-xs text-slate-500 dark:text-slate-400">Prediksi Sentimen</div>
                    <div
                      className={`text-2xl font-mono font-semibold mt-1 ${getSentimentTextClass(result.predictedSentiment)}`}
                    >
                      {result.predictedSentiment}
                    </div>
                  </div>
                  <div className="p-4 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800">
                    <div className="text-xs text-slate-500 dark:text-slate-400">Confidence Score</div>
                    <div className="text-2xl font-mono tabular-nums font-semibold text-blue-600 dark:text-blue-400 mt-1">
                      {formatPercent(result.confidence, 2)}
                    </div>
                  </div>
                </div>

                {/* Probability Breakdown per Class */}
                <div>
                  <h4 className="text-xs font-medium text-slate-700 dark:text-slate-300 mb-3">
                    Distribusi Probabilitas Kelas Sentimen (Softmax Output)
                  </h4>
                  <div className="space-y-3">
                    {artifact.labels.map((label) => {
                      const prob = result.probabilities[label] ?? 0;
                      const color = getSentimentColor(label);
                      const isNeutral = isNeutralLabel(label);
                      return (
                        <div key={label}>
                          <div className="flex items-center justify-between text-xs mb-1">
                            <span
                              className={`font-mono font-medium ${getSentimentTextClass(label)}`}
                            >
                              {label}
                            </span>
                            <span className="font-mono tabular-nums text-slate-800 dark:text-slate-200">
                              {formatPercent(prob, 2)}
                            </span>
                          </div>
                          <div className="w-full h-2.5 bg-slate-200 dark:bg-[#0B1120] rounded-full overflow-hidden border border-slate-300 dark:border-slate-800">
                            <div
                              className={`h-full transition-all duration-300 ${isNeutral ? 'border-r border-slate-400 dark:border-slate-600' : ''}`}
                              style={{
                                width: `${Math.max(1, prob * 100)}%`,
                                backgroundColor: color,
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Tokenization & Sequence Trace */}
                <div className="space-y-3 pt-4 border-t border-slate-200 dark:border-slate-800">
                  <div>
                    <div className="text-xs font-medium text-slate-500 dark:text-slate-400 mb-1">
                      Teks Setelah Preprocessing ({result.tokens.length} token)
                    </div>
                    <div className="p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800 text-xs font-mono text-slate-800 dark:text-slate-200 break-words">
                      {result.processedText || '(tidak ada token valid tersisa)'}
                    </div>
                  </div>

                  <div>
                    <div className="text-xs font-medium text-slate-500 dark:text-slate-400 mb-1">
                      Sequence Padded (Panjang {artifact.config.maxSeqLen}, diawali ID token aspek)
                    </div>
                    <div className="p-3 rounded-lg bg-slate-50 dark:bg-[#0B1120] border border-slate-200 dark:border-slate-800 text-[11px] font-mono tabular-nums text-slate-600 dark:text-slate-400 break-all">
                      [{result.sequence.slice(0, 24).join(', ')}
                      {result.sequence.length > 24 ? ', ...' : ''}]
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <div className="py-16 text-center border border-dashed border-slate-300 dark:border-slate-800 rounded-xl bg-slate-50 dark:bg-[#0B1120]/40">
                <Sparkles className="w-6 h-6 text-slate-400 dark:text-slate-500 mx-auto mb-2.5" />
                <p className="text-sm text-slate-700 dark:text-slate-300">Belum ada simulasi dijalankan</p>
                <p className="text-xs text-slate-500 mt-1 max-w-sm mx-auto">
                  Masukkan teks ulasan dan pilih aspek di sebelah kiri, lalu klik Prediksi Sentimen Aspek.
                </p>
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
});
