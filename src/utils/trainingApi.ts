import type {
  LstmConfig,
  PreprocessingConfig,
  TrainingBackendCapabilities,
  TrainingJobSnapshot,
  CompletedTrainingResult,
} from '../types/absa';

export class TrainingApiError extends Error {
  public readonly status: number;
  public readonly existingJobId?: string;
  public readonly existingJob?: TrainingJobSnapshot;

  constructor(message: string, status: number, existingJobId?: string, existingJob?: TrainingJobSnapshot) {
    super(message);
    this.name = 'TrainingApiError';
    this.status = status;
    this.existingJobId = existingJobId;
    this.existingJob = existingJob;
  }
}

async function parseJsonSafe(res: Response): Promise<Record<string, unknown> | null> {
  const ct = (res.headers.get('content-type') || '').toLowerCase();
  if (!ct.includes('application/json')) {
    return null;
  }
  try {
    const parsed = await res.json();
    return parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

function isValidCapabilities(data: Record<string, unknown> | null): data is Record<string, unknown> & TrainingBackendCapabilities {
  return Boolean(
    data &&
      Array.isArray(data.availableBackends) &&
      typeof data.freeMemMb === 'number' &&
      Number.isFinite(data.freeMemMb) &&
      typeof data.totalMemMb === 'number' &&
      Number.isFinite(data.totalMemMb)
  );
}

export async function fetchTrainingCapabilities(): Promise<TrainingBackendCapabilities> {
  const res = await fetch('/api/training/capabilities', { method: 'GET' });
  const data = await parseJsonSafe(res);
  if (!res.ok) {
    throw new TrainingApiError(
      String(data?.error || 'Gagal membaca kapabilitas backend training.'),
      res.status
    );
  }
  if (!isValidCapabilities(data)) {
    throw new TrainingApiError(
      'Endpoint backend training tidak tersedia pada hosting statis ini.',
      404
    );
  }
  return data;
}

export async function listBackendTrainingJobs(limit = 20): Promise<TrainingJobSnapshot[]> {
  const res = await fetch(`/api/training/jobs?limit=${encodeURIComponent(String(limit))}`, {
    method: 'GET',
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) {
    throw new TrainingApiError(
      String(data?.error || 'Gagal mengambil daftar job training.'),
      res.status
    );
  }
  if (!data) {
    throw new TrainingApiError('Endpoint job training tidak tersedia.', 404);
  }
  return Array.isArray(data.jobs) ? (data.jobs as TrainingJobSnapshot[]) : [];
}

export async function startBackendTrainingJob(payload: {
  datasetId: string;
  datasetVersion: number;
  datasetName?: string;
  modelName?: string;
  sampleScope: number;
  randomSeed: number;
  config: LstmConfig;
  preprocessingConfig: PreprocessingConfig;
  preferredBackend?: 'auto' | 'node_sparse_lstm' | 'python_keras';
}): Promise<TrainingJobSnapshot> {
  const res = await fetch('/api/training/jobs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) {
    throw new TrainingApiError(
      String(data?.error || `Gagal memulai training di server (HTTP ${res.status}).`),
      res.status,
      typeof data?.existingJobId === 'string' ? data.existingJobId : undefined,
      data?.job as TrainingJobSnapshot | undefined
    );
  }
  if (!data || typeof data.jobId !== 'string') {
    throw new TrainingApiError('Backend training server tidak mengembalikan job yang valid.', 502);
  }
  return data as unknown as TrainingJobSnapshot;
}

export async function getBackendTrainingJob(jobId: string): Promise<TrainingJobSnapshot> {
  const res = await fetch(`/api/training/jobs/${encodeURIComponent(jobId)}`, { method: 'GET' });
  const data = await parseJsonSafe(res);
  if (!res.ok) {
    throw new TrainingApiError(
      String(data?.error || 'Gagal membaca status job training.'),
      res.status
    );
  }
  if (!data || typeof data.jobId !== 'string') {
    throw new TrainingApiError('Respons status job tidak valid.', 404);
  }
  return data as unknown as TrainingJobSnapshot;
}

export async function cancelBackendTrainingJob(jobId: string): Promise<TrainingJobSnapshot> {
  const res = await fetch(`/api/training/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST',
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) {
    throw new TrainingApiError(
      String(data?.error || 'Gagal membatalkan job training.'),
      res.status
    );
  }
  if (!data || typeof data.jobId !== 'string') {
    throw new TrainingApiError('Respons pembatalan job tidak valid.', 404);
  }
  return data as unknown as TrainingJobSnapshot;
}

export async function resumeBackendTrainingJob(jobId: string): Promise<TrainingJobSnapshot> {
  const res = await fetch(`/api/training/jobs/${encodeURIComponent(jobId)}/resume`, {
    method: 'POST',
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) {
    throw new TrainingApiError(
      String(data?.error || 'Gagal melanjutkan training dari checkpoint.'),
      res.status
    );
  }
  if (!data || typeof data.jobId !== 'string') {
    throw new TrainingApiError('Respons resume job tidak valid.', 404);
  }
  return data as unknown as TrainingJobSnapshot;
}

export async function fetchBackendTrainingResult(jobId: string): Promise<CompletedTrainingResult> {
  const res = await fetch(`/api/training/jobs/${encodeURIComponent(jobId)}/result`, {
    method: 'GET',
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) {
    throw new TrainingApiError(String(data?.error || 'Hasil training belum siap.'), res.status);
  }
  if (!data || !data.artifact) {
    throw new TrainingApiError('Hasil training tidak valid atau sudah tidak tersedia.', 404);
  }
  return data as unknown as CompletedTrainingResult;
}

export async function predictWithBackendJob(payload: {
  jobId: string;
  reviewText: string;
  aspect: string;
}): Promise<{
  predictedSentiment: string;
  confidence: number;
  probabilities: Record<string, number>;
  processedText: string;
  tokens: string[];
}> {
  const res = await fetch('/api/training/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) {
    throw new TrainingApiError(
      String(data?.error || 'Gagal menjalankan prediksi di server.'),
      res.status
    );
  }
  if (!data || typeof data.predictedSentiment !== 'string') {
    throw new TrainingApiError('Respons prediksi server tidak valid.', 502);
  }
  return data as {
    predictedSentiment: string;
    confidence: number;
    probabilities: Record<string, number>;
    processedText: string;
    tokens: string[];
  };
}
