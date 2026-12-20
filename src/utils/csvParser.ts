import Papa from 'papaparse';
import { ClassificationPrediction, ColumnMapping } from '../types/absa';

function stripBom(text: string): string {
  return text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
}

export function detectHeaderDelimiter(sampleText: string): string {
  const clean = stripBom(sampleText);
  const lines = clean.split(/\r?\n/);
  const firstLine = lines.find((line) => line.trim().length > 0) ?? '';

  const candidates = [',', ';', '\t', '|'];
  let best = ',';
  let maxCount = -1;

  for (const delim of candidates) {
    let inQuotes = false;
    let count = 0;
    for (let i = 0; i < firstLine.length; i++) {
      const ch = firstLine[i];
      if (ch === '"') {
        inQuotes = !inQuotes;
      } else if (!inQuotes && ch === delim) {
        count++;
      }
    }
    if (count > maxCount) {
      maxCount = count;
      best = delim;
    }
  }

  return maxCount > 0 ? best : ',';
}

export function autoDetectColumnMapping(headers: string[]): ColumnMapping {
  const lowerMap = new Map<string, string>();
  headers.forEach((h) => lowerMap.set(h.trim().toLowerCase(), h));

  const findMatch = (candidates: string[], fallbackIndex: number): string => {
    for (const c of candidates) {
      if (lowerMap.has(c)) return lowerMap.get(c)!;
    }
    for (const [low, orig] of lowerMap.entries()) {
      if (candidates.some((c) => low.includes(c))) return orig;
    }
    return headers[fallbackIndex] ?? '';
  };

  return {
    comment: findMatch(['comment', 'review', 'ulasan', 'text', 'komentar', 'content'], 0),
    preprocess: findMatch(['preprocess', 'preprocessed', 'clean_text', 'cleaned', 'clean'], 1),
    sentiment: findMatch(['sentiment', 'sentimen', 'label', 'polarity', 'class'], 2),
    aspect: findMatch(['aspect', 'aspek', 'category', 'kategori', 'topik'], 3),
  };
}

export function exportPredictionsToCsv(
  predictions: ClassificationPrediction[],
  fileName = 'hasil_klasifikasi_absa_lstm.csv'
): void {
  const rows = predictions.map((p, index) => ({
    No: index + 1,
    Review: p.review,
    Aspect: p.aspect,
    Actual_Sentiment: p.actualSentiment,
    Predicted_Sentiment: p.predictedSentiment,
    Confidence: Number((Number.isFinite(Number(p.confidence)) ? Number(p.confidence) : 0).toFixed(4)),
    Status: p.isCorrect ? 'Correct' : 'Incorrect',
  }));

  const csv = Papa.unparse(rows, { quotes: true });
  const blob = new Blob(['\uFEFF' + csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', fileName);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

export function exportEvaluationSummaryJson(
  data: unknown,
  fileName = 'laporan_evaluasi_absa_lstm.json'
): void {
  const json = JSON.stringify(data, null, 2);
  const blob = new Blob([json], { type: 'application/json;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', fileName);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
