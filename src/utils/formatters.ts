export function safeNumber(value: unknown, fallback = 0): number {
  const n = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(n) ? n : fallback;
}

export function formatPercent(value: number, decimals = 2): string {
  return `${(safeNumber(value) * 100).toFixed(decimals)}%`;
}

export function formatNumber(value: number): string {
  return new Intl.NumberFormat('id-ID').format(safeNumber(value));
}

export function formatDuration(ms: number): string {
  const safeMs = Math.max(0, safeNumber(ms));
  if (safeMs < 1000) return `${Math.round(safeMs)} ms`;
  const sec = safeMs / 1000;
  if (sec < 60) return `${sec.toFixed(1)} dtk`;
  const min = Math.floor(sec / 60);
  const remSec = (sec % 60).toFixed(0).padStart(2, '0');
  return `${min}m ${remSec}s`;
}

export function formatBytes(bytes: number): string {
  const safeBytes = Math.max(0, safeNumber(bytes));
  if (safeBytes < 1024) return `${safeBytes} B`;
  if (safeBytes < 1024 * 1024) return `${(safeBytes / 1024).toFixed(1)} KB`;
  return `${(safeBytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function isPositiveLabel(label: string): boolean {
  const l = label.trim().toLowerCase();
  return (
    l === 'pos' ||
    l === 'positive' ||
    l === 'positif' ||
    l === '1' ||
    l === '+1' ||
    l.includes('positif') ||
    l.includes('positive')
  );
}

export function isNegativeLabel(label: string): boolean {
  const l = label.trim().toLowerCase();
  return (
    l === 'neg' ||
    l === 'negative' ||
    l === 'negatif' ||
    l === '0' ||
    l === '-1' ||
    l.includes('negatif') ||
    l.includes('negative')
  );
}

export function isNeutralLabel(label: string): boolean {
  const l = label.trim().toLowerCase();
  return (
    l === 'neu' ||
    l === 'neutral' ||
    l === 'netral' ||
    l === '2' ||
    l.includes('netral') ||
    l.includes('neutral')
  );
}

export function getSentimentColor(label: string): string {
  if (isPositiveLabel(label)) return '#3B82F6'; // Biru untuk positif
  if (isNegativeLabel(label)) return '#EF4444'; // Merah untuk negatif
  if (isNeutralLabel(label)) return '#FFFFFF'; // Putih untuk netral
  return '#FFFFFF'; // Putih untuk netral / lainnya
}

export function getSentimentTextClass(label: string): string {
  if (isPositiveLabel(label)) return 'text-blue-600 dark:text-blue-400';
  if (isNegativeLabel(label)) return 'text-red-600 dark:text-red-400';
  return 'text-slate-700 dark:text-white';
}

export function getSentimentDisplayName(label: string): string {
  const l = label.trim().toLowerCase();
  if (l === 'pos') return 'Positif (pos)';
  if (l === 'neg') return 'Negatif (neg)';
  if (l === 'neu' || l === 'neutral' || l === 'netral') return 'Netral';
  return label;
}
