import 'dotenv/config';
import fs from 'node:fs';
import path from 'node:path';
import express, { type Request, type Response } from 'express';
import { clearServerDatasetCache } from './server/supabaseLoader';
import { DuplicateJobError, trainingJobManager } from './server/trainingManager';
import type { StartTrainingJobRequest } from './server/types';

const PORT = Number(process.env.PORT || '3000');
const isProd = process.env.NODE_ENV === 'production';

function isValidJobId(id: string): boolean {
  return /^[0-9a-fA-F-]{8,64}$/.test(id);
}

function validateStartPayload(body: unknown): { ok: true; data: StartTrainingJobRequest } | { ok: false; error: string } {
  if (!body || typeof body !== 'object') {
    return { ok: false, error: 'Payload permintaan training tidak valid.' };
  }
  const b = body as Record<string, unknown>;
  const datasetId = typeof b.datasetId === 'string' ? b.datasetId.trim() : '';
  if (!datasetId || datasetId.length > 100) {
    return { ok: false, error: 'datasetId wajib diisi.' };
  }

  const datasetVersion = Number(b.datasetVersion ?? 1);
  if (!Number.isFinite(datasetVersion) || datasetVersion < 1 || datasetVersion > 10000) {
    return { ok: false, error: 'datasetVersion harus berupa bilangan positif.' };
  }

  const sampleScope = Number(b.sampleScope ?? 0);
  if (!Number.isFinite(sampleScope) || sampleScope < 0 || sampleScope > 5000000) {
    return { ok: false, error: 'sampleScope tidak valid.' };
  }

  const config = b.config as StartTrainingJobRequest['config'];
  if (!config || typeof config !== 'object') {
    return { ok: false, error: 'Konfigurasi LSTM (config) wajib diisi.' };
  }
  if (!Number.isFinite(config.epochs) || config.epochs < 1 || config.epochs > 200) {
    return { ok: false, error: 'Jumlah epoch harus di antara 1 sampai 200.' };
  }
  if (!Number.isFinite(config.batchSize) || config.batchSize < 8 || config.batchSize > 4096) {
    return { ok: false, error: 'Batch size harus di antara 8 sampai 4096.' };
  }
  if (!Number.isFinite(config.maxSeqLen) || config.maxSeqLen < 4 || config.maxSeqLen > 256) {
    return { ok: false, error: 'Max sequence length harus di antara 4 sampai 256.' };
  }
  if (!Number.isFinite(config.maxWords) || config.maxWords < 100 || config.maxWords > 100000) {
    return { ok: false, error: 'Max words harus di antara 100 sampai 100.000.' };
  }

  const preprocessingConfig = b.preprocessingConfig as StartTrainingJobRequest['preprocessingConfig'];
  if (!preprocessingConfig || typeof preprocessingConfig !== 'object') {
    return { ok: false, error: 'preprocessingConfig wajib diisi.' };
  }

  const randomSeedRaw = Number(b.randomSeed ?? 42);
  const randomSeed = Number.isInteger(randomSeedRaw) && randomSeedRaw > 0 && randomSeedRaw <= 2147483647
    ? randomSeedRaw
    : 42;

  const preferredBackend =
    b.preferredBackend === 'python_keras' || b.preferredBackend === 'node_sparse_lstm'
      ? b.preferredBackend
      : 'auto';

  return {
    ok: true,
    data: {
      datasetId,
      datasetVersion: Math.floor(datasetVersion),
      datasetName: typeof b.datasetName === 'string' ? b.datasetName.slice(0, 200) : undefined,
      modelName: typeof b.modelName === 'string' ? b.modelName.slice(0, 120) : undefined,
      sampleScope: Math.floor(sampleScope),
      randomSeed,
      config,
      preprocessingConfig,
      preferredBackend,
    },
  };
}

async function bootstrap() {
  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({ limit: '2mb' }));

  // --- Training API Routes ---
  app.get('/api/training/capabilities', async (_req: Request, res: Response) => {
    try {
      const caps = await trainingJobManager.getCapabilities();
      res.json(caps);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Gagal membaca kapabilitas backend training.',
      });
    }
  });

  app.get('/api/training/jobs', async (req: Request, res: Response) => {
    try {
      const rawLimit = Number(req.query.limit ?? 20);
      const limit = Number.isFinite(rawLimit) ? Math.min(100, Math.max(1, Math.floor(rawLimit))) : 20;
      const jobs = await trainingJobManager.listJobs(limit);
      res.json({ jobs });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Gagal memuat daftar job training.',
      });
    }
  });

  app.post('/api/training/jobs', async (req: Request, res: Response) => {
    const validated = validateStartPayload(req.body);
    if (!validated.ok) {
      res.status(400).json({ error: validated.error });
      return;
    }

    try {
      const snapshot = await trainingJobManager.startJob(validated.data);
      res.status(202).json(snapshot);
    } catch (err) {
      if (err instanceof DuplicateJobError) {
        res.status(409).json({
          error: err.message,
          existingJobId: err.existingJobId,
          job: err.existingJob,
        });
        return;
      }
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Gagal memulai job training di server.',
      });
    }
  });

  app.get('/api/training/jobs/:jobId', async (req: Request, res: Response) => {
    const jobId = String(req.params.jobId || '');
    if (!isValidJobId(jobId)) {
      res.status(400).json({ error: 'Format jobId tidak valid.' });
      return;
    }
    try {
      const job = await trainingJobManager.getJob(jobId);
      if (!job) {
        res.status(404).json({ error: 'Job training tidak ditemukan.' });
        return;
      }
      res.json(job);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Gagal mengambil status job.',
      });
    }
  });

  app.post('/api/training/jobs/:jobId/cancel', async (req: Request, res: Response) => {
    const jobId = String(req.params.jobId || '');
    if (!isValidJobId(jobId)) {
      res.status(400).json({ error: 'Format jobId tidak valid.' });
      return;
    }
    try {
      const job = await trainingJobManager.cancelJob(jobId);
      if (!job) {
        res.status(404).json({ error: 'Job training aktif tidak ditemukan.' });
        return;
      }
      res.json(job);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Gagal membatalkan job.',
      });
    }
  });

  app.post('/api/training/jobs/:jobId/resume', async (req: Request, res: Response) => {
    const jobId = String(req.params.jobId || '');
    if (!isValidJobId(jobId)) {
      res.status(400).json({ error: 'Format jobId tidak valid.' });
      return;
    }
    try {
      const job = await trainingJobManager.resumeJob(jobId);
      res.status(202).json(job);
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Gagal melanjutkan job dari checkpoint.',
      });
    }
  });

  app.get('/api/training/jobs/:jobId/result', async (req: Request, res: Response) => {
    const jobId = String(req.params.jobId || '');
    if (!isValidJobId(jobId)) {
      res.status(400).json({ error: 'Format jobId tidak valid.' });
      return;
    }
    try {
      const result = await trainingJobManager.getJobResult(jobId);
      if (!result) {
        res.status(404).json({ error: 'Hasil training belum tersedia atau telah kedaluwarsa.' });
        return;
      }
      res.json(result);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Gagal mengambil hasil training.',
      });
    }
  });

  app.post('/api/training/predict', async (req: Request, res: Response) => {
    const { jobId, reviewText, aspect } = (req.body ?? {}) as {
      jobId?: string;
      reviewText?: string;
      aspect?: string;
    };
    if (!jobId || !isValidJobId(jobId)) {
      res.status(400).json({ error: 'jobId tidak valid.' });
      return;
    }
    if (!reviewText || typeof reviewText !== 'string' || !reviewText.trim()) {
      res.status(400).json({ error: 'Teks ulasan wajib diisi.' });
      return;
    }
    if (!aspect || typeof aspect !== 'string' || !aspect.trim()) {
      res.status(400).json({ error: 'Aspek wajib diisi.' });
      return;
    }
    try {
      const pred = await trainingJobManager.predictWithActiveJobModel({
        jobId,
        reviewText: reviewText.slice(0, 4000),
        aspect: aspect.slice(0, 120),
      });
      res.json(pred);
    } catch (err) {
      res.status(404).json({
        error: err instanceof Error ? err.message : 'Model job tidak tersedia.',
      });
    }
  });

  app.post('/api/training/cache/clear', (req: Request, res: Response) => {
    const datasetId =
      req.body && typeof req.body.datasetId === 'string' ? req.body.datasetId : undefined;
    clearServerDatasetCache(datasetId);
    res.json({ ok: true });
  });

  // --- Frontend Serving (Vite middleware in dev, static dist in prod) ---
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(import.meta.dirname, 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get('*', (_req, res) => {
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[ABSA-LSTM Server] Berjalan di http://0.0.0.0:${PORT} (${isProd ? 'production' : 'dev'})`);
  });
}

bootstrap().catch((err) => {
  console.error('[ABSA-LSTM Server] Gagal startup:', err);
  process.exit(1);
});
