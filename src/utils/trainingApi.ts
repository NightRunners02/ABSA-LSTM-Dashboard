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

async function parseJsonSafe(res: Response) {
  try {
    return await res.json();
  } catch {
    return {};
  }
}

export async function fetchTrainingCapabilities(): Promise<TrainingBackendCapabilities> {
  const res = await fetch('/api/training/capabilities', { method: 'GET' });
  const data = await parseJsonSafe(res);
  if (!res.ok) {
    throw new TrainingApiError(data?.error || 'Gagal membaca kapabilitas backend training.', res.status);
  }
  return data as TrainingBackendCapabilities;
}

export async function listBackendTrainingJobs(limit = 20): Promise<TrainingJobSnapshot[]> {
  const res = await fetch(`/api/training/jobs?limit=${encodeURIComponent(String(limit))}`, {
    method: 'GET',
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) {
    throw new TrainingApiError(data?.error || 'Gagal mengambil daftar job training.', res.status);
  }
  return Array.isArray(data?.jobs) ? (data.jobs as TrainingJobSnapshot[]) : [];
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
      data?.error || `Gagal memulai training di server (HTTP ${res.status}).`,
      res.status,
      data?.existingJobId,
      data?.job
    );
  }
  return data as TrainingJobSnapshot;
}

export async function getBackendTrainingJob(jobId: string): Promise<TrainingJobSnapshot> {
  const res = await fetch(`/api/training/jobs/${encodeURIComponent(jobId)}`, { method: 'GET' });
  const data = await parseJsonSafe(res);
  if (!res.ok) {
    throw new TrainingApiError(data?.error || 'Gagal membaca status job training.', res.status);
  }
  return data as TrainingJobSnapshot;
}

export async function cancelBackendTrainingJob(jobId: string): Promise<TrainingJobSnapshot> {
  const res = await fetch(`/api/training/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST',
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) {
    throw new TrainingApiError(data?.error || 'Gagal membatalkan job training.', res.status);
  }
  return data as TrainingJobSnapshot;
}

export async function resumeBackendTrainingJob(jobId: string): Promise<TrainingJobSnapshot> {
  const res = await fetch(`/api/training/jobs/${encodeURIComponent(jobId)}/resume`, {
    method: 'POST',
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) {
    throw new TrainingApiError(data?.error || 'Gagal melanjutkan training dari checkpoint.', res.status);
  }
  return data as TrainingJobSnapshot;
}

export async function fetchBackendTrainingResult(jobId: string): Promise<CompletedTrainingResult> {
  const res = await fetch(`/api/training/jobs/${encodeURIComponent(jobId)}/result`, {
    method: 'GET',
  });
  const data = await parseJsonSafe(res);
  if (!res.ok) {
    throw new TrainingApiError(data?.error || 'Hasil training belum siap.', res.status);
  }
  return data as CompletedTrainingResult;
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
    throw new TrainingApiError(data?.error || 'Gagal menjalankan prediksi di server.', res.status);
  }
  return data;
}
