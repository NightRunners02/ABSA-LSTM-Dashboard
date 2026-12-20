import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type {
  ClassificationPrediction,
  EpochMetric,
  TrainedModelArtifact,
  TrainingSpeedPreset,
  TrainingStopReason,
} from '../src/types/absa';
import { buildEvaluationFromTypedArrays } from '../src/utils/metrics';
import { runPreprocessingPipeline } from './preprocessing';
import {
  computeBalancedClassWeights,
  createSeededRng,
  encodeTokenIds,
  SparseAbsaLstmModel,
} from './sparseAbsaLstm';
import {
  getMemorySnapshotMb,
  getServerSupabaseClient,
  loadAndPrepareServerDataset,
} from './supabaseLoader';
import type {
  CompletedTrainingResult,
  PreparedServerDataset,
  StartTrainingJobRequest,
  TrainingBackendCapabilities,
  TrainingBackendKind,
  TrainingJobSnapshot,
  TrainingJobStatus,
} from './types';

const ACTIVE_STATUSES = new Set<TrainingJobStatus>([
  'queued',
  'loading_data',
  'preprocessing',
  'training',
  'evaluating',
  'saving',
]);

interface InternalJobRecord {
  snapshot: TrainingJobSnapshot;
  request: StartTrainingJobRequest;
  signature: string;
  cancelRequested: boolean;
  checkpointFile: string;
  resultFile: string;
  cachedResult: CompletedTrainingResult | null;
  liveModel: SparseAbsaLstmModel | null;
  liveArtifact: TrainedModelArtifact | null;
  lastDbSyncAt: number;
}

export class DuplicateJobError extends Error {
  public readonly existingJobId: string;
  public readonly existingJob: TrainingJobSnapshot;
  constructor(existingJob: TrainingJobSnapshot) {
    super(`Job training yang identik sedang berjalan (ID: ${existingJob.jobId}).`);
    this.name = 'DuplicateJobError';
    this.existingJobId = existingJob.jobId;
    this.existingJob = existingJob;
  }
}

class TrainingJobManager {
  private readonly checkpointDir: string;
  private readonly jobs = new Map<string, InternalJobRecord>();
  private trainingJobsTableMissing = false;

  constructor() {
    this.checkpointDir = path.join(os.tmpdir(), 'absa-lstm-checkpoints');
    this.ensureDir();
  }

  private ensureDir(): boolean {
    try {
      fs.mkdirSync(this.checkpointDir, { recursive: true });
      fs.accessSync(this.checkpointDir, fs.constants.W_OK);
      return true;
    } catch {
      return false;
    }
  }

  public getCheckpointDir(): string {
    return this.checkpointDir;
  }

  public async getCapabilities(): Promise<TrainingBackendCapabilities> {
    const sb = getServerSupabaseClient();
    const mem = getMemorySnapshotMb();
    const maxMem = 3072;
    const availableBackends: TrainingBackendKind[] = ['node_sparse_lstm'];

    return {
      availableBackends,
      activeDefaultBackend: 'node_sparse_lstm',
      pythonServiceConfigured: false,
      pythonServiceHealthy: false,
      pythonServiceMessage: null,
      supabaseConfigured: Boolean(sb.client),
      supabaseKeyMode: sb.keyMode,
      cpuCount: Math.max(1, os.cpus().length),
      totalMemMb: mem.totalMb,
      freeMemMb: mem.freeMb,
      maxMemoryMb: maxMem,
      checkpointDirWritable: this.ensureDir(),
      nodeVersion: process.version,
      // Conservative estimate on 4GB RAM Node server for full sparse LSTM
      maxSafeFullDatasetRows: mem.totalMb >= 3500 ? 250000 : 120000,
    };
  }

  private computeSignature(req: StartTrainingJobRequest): string {
    const payload = {
      datasetId: req.datasetId,
      datasetVersion: req.datasetVersion,
      sampleScope: req.sampleScope,
      maxWords: req.config.maxWords,
      maxSeqLen: req.config.maxSeqLen,
      embeddingDim: req.config.embeddingDim,
      lstmUnits: req.config.lstmUnits,
      epochs: req.config.epochs,
      batchSize: req.config.batchSize,
      optimizer: req.config.optimizer,
      learningRate: req.config.learningRate,
      aspectConditioning: req.config.aspectConditioning,
      preprocessingConfig: req.preprocessingConfig,
    };
    return crypto.createHash('sha256').update(JSON.stringify(payload)).digest('hex').slice(0, 24);
  }

  public async listJobs(limit = 20): Promise<TrainingJobSnapshot[]> {
    const localList = Array.from(this.jobs.values()).map((r) => ({ ...r.snapshot }));

    // Merge recent persisted jobs from Supabase if table exists
    const { client } = getServerSupabaseClient();
    if (client && !this.trainingJobsTableMissing) {
      try {
        const { data, error } = await client
          .from('training_jobs')
          .select('*')
          .order('created_at', { ascending: false })
          .limit(limit);
        if (error) {
          if (error.code === 'PGRST205' || /relation .*training_jobs.* does not exist/i.test(error.message)) {
            this.trainingJobsTableMissing = true;
          }
        } else if (Array.isArray(data)) {
          const seen = new Set(localList.map((j) => j.jobId));
          for (const row of data) {
            if (!seen.has(row.id)) {
              localList.push(this.mapDbRowToSnapshot(row));
            }
          }
        }
      } catch {
        // Ignore transient read error
      }
    }

    localList.sort((a, b) => new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime());
    return localList.slice(0, limit);
  }

  public async getJob(jobId: string): Promise<TrainingJobSnapshot | null> {
    const local = this.jobs.get(jobId);
    if (local) {
      return { ...local.snapshot };
    }

    const { client } = getServerSupabaseClient();
    if (client && !this.trainingJobsTableMissing) {
      const { data, error } = await client
        .from('training_jobs')
        .select('*')
        .eq('id', jobId)
        .maybeSingle();
      if (!error && data) {
        return this.mapDbRowToSnapshot(data);
      }
    }

    return null;
  }

  public async startJob(req: StartTrainingJobRequest): Promise<TrainingJobSnapshot> {
    const signature = this.computeSignature(req);

    // Prevent duplicate identical active jobs
    for (const rec of this.jobs.values()) {
      if (rec.signature === signature && ACTIVE_STATUSES.has(rec.snapshot.status)) {
        throw new DuplicateJobError({ ...rec.snapshot });
      }
    }

    if (req.preferredBackend === 'python_keras') {
      throw new Error('Training berjalan menggunakan backend Node.js Sparse ABSA-LSTM.');
    }

    const nowIso = new Date().toISOString();
    const randomSeed = Number.isInteger(req.randomSeed) && (req.randomSeed as number) > 0
      ? (req.randomSeed as number)
      : 42;
    const jobId = crypto.randomUUID();
    const mem = getMemorySnapshotMb();

    const snapshot: TrainingJobSnapshot = {
      jobId,
      datasetId: req.datasetId,
      datasetVersion: req.datasetVersion || 1,
      datasetName: req.datasetName || 'Dataset Supabase',
      modelName: req.modelName || null,
      backend: 'node_sparse_lstm',
      status: 'queued',
      phaseMessage: 'Job diterima oleh server. Memulai pipeline...',
      randomSeed,
      sampleScope: Math.max(0, Math.floor(req.sampleScope || 0)),
      splitMode: '80_10_10',
      config: req.config,
      preprocessingConfig: req.preprocessingConfig,
      splitSummary: null,
      progressPct: 1,
      batchesLoaded: 0,
      totalBatchesEstimate: 0,
      currentEpoch: 0,
      totalEpochs: req.config.epochs,
      currentBatch: 0,
      totalBatches: 0,
      latestLoss: null,
      latestAcc: null,
      latestValLoss: null,
      latestValAcc: null,
      bestEpoch: null,
      bestValMetric: null,
      earlyStoppedEpoch: null,
      stopReason: null,
      stopReasonMessage: null,
      elapsedMs: 0,
      etaMs: null,
      lastCheckpointEpoch: null,
      lastCheckpointAt: null,
      canResume: false,
      history: [],
      memoryRssMb: mem.rssMb,
      memoryFreeMb: mem.freeMb,
      savedModelId: null,
      errorMessage: null,
      startedAt: nowIso,
      completedAt: null,
      createdAt: nowIso,
      updatedAt: nowIso,
    };

    const checkpointFile = path.join(this.checkpointDir, `${jobId}.ckpt`);
    const resultFile = path.join(this.checkpointDir, `${jobId}.result.json`);

    const record: InternalJobRecord = {
      snapshot,
      request: { ...req, randomSeed },
      signature,
      cancelRequested: false,
      checkpointFile,
      resultFile,
      cachedResult: null,
      liveModel: null,
      liveArtifact: null,
      lastDbSyncAt: 0,
    };

    this.jobs.set(jobId, record);
    await this.persistJobSnapshot(record, true);

    // Launch Node.js sparse ABSA-LSTM background worker loop asynchronously
    void this.runNodeTrainingJob(record, false);

    return { ...record.snapshot };
  }

  public async cancelJob(jobId: string): Promise<TrainingJobSnapshot | null> {
    const rec = this.jobs.get(jobId);
    if (!rec) return null;

    if (!ACTIVE_STATUSES.has(rec.snapshot.status)) {
      return { ...rec.snapshot };
    }

    rec.cancelRequested = true;
    rec.snapshot.phaseMessage = 'Menghentikan training setelah batch saat ini selesai...';
    rec.snapshot.updatedAt = new Date().toISOString();
    await this.persistJobSnapshot(rec, true);
    return { ...rec.snapshot };
  }

  public async resumeJob(jobId: string): Promise<TrainingJobSnapshot> {
    const rec = this.jobs.get(jobId);
    if (!rec) {
      throw new Error('Job tidak ditemukan di server atau sesi checkpoint telah kedaluwarsa.');
    }

    if (ACTIVE_STATUSES.has(rec.snapshot.status)) {
      return { ...rec.snapshot };
    }

    if (!fs.existsSync(rec.checkpointFile)) {
      throw new Error('File checkpoint tidak ditemukan untuk dilanjutkan.');
    }

    rec.cancelRequested = false;
    rec.snapshot.status = 'queued';
    rec.snapshot.errorMessage = null;
    rec.snapshot.completedAt = null;
    rec.snapshot.phaseMessage = `Melanjutkan training dari checkpoint Epoch ${rec.snapshot.lastCheckpointEpoch ?? 0}...`;
    rec.snapshot.updatedAt = new Date().toISOString();
    await this.persistJobSnapshot(rec, true);

    void this.runNodeTrainingJob(rec, true);
    return { ...rec.snapshot };
  }

  public async getJobResult(jobId: string): Promise<CompletedTrainingResult | null> {
    const rec = this.jobs.get(jobId);
    if (rec) {
      if (rec.cachedResult) return rec.cachedResult;
      if (fs.existsSync(rec.resultFile)) {
        try {
          const parsed = JSON.parse(fs.readFileSync(rec.resultFile, 'utf8')) as CompletedTrainingResult;
          rec.cachedResult = parsed;
          return parsed;
        } catch {
          return null;
        }
      }
    }
    return null;
  }

  public async predictWithActiveJobModel(params: {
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
    const rec = this.jobs.get(params.jobId);
    if (!rec || !rec.liveModel || !rec.liveArtifact) {
      throw new Error('Model job tidak tersedia di memori server.');
    }
    const stages = runPreprocessingPipeline(params.reviewText, rec.liveArtifact.preprocessingConfig);
    const seq = new Int32Array(rec.liveArtifact.config.maxSeqLen);
    encodeTokenIds(
      stages.afterStemming,
      params.aspect,
      rec.liveArtifact.vocabulary,
      rec.liveArtifact.config.maxSeqLen,
      seq,
      0
    );
    const aspId = rec.liveArtifact.aspectVocab[params.aspect] ?? 0;
    const probs = rec.liveModel.forwardOne(seq, 0, aspId, false);
    const probabilities: Record<string, number> = {};
    let bestIdx = 0;
    let bestP = -1;
    rec.liveArtifact.labels.forEach((lbl, idx) => {
      const p = Number(probs[idx] ?? 0);
      probabilities[lbl] = p;
      if (p > bestP) {
        bestP = p;
        bestIdx = idx;
      }
    });
    return {
      predictedSentiment: rec.liveArtifact.labels[bestIdx] ?? rec.liveArtifact.labels[0],
      confidence: Math.max(0, bestP),
      probabilities,
      processedText: stages.afterStemming,
      tokens: stages.tokens,
    };
  }

  private async runNodeTrainingJob(rec: InternalJobRecord, isResume: boolean) {
    const snap = rec.snapshot;
    const req = rec.request;
    const startWall = Date.now();
    const memInit = getMemorySnapshotMb();
    snap.memoryRssMb = memInit.rssMb;
    snap.memoryFreeMb = memInit.freeMb;

    const updateMemory = () => {
      const m = getMemorySnapshotMb();
      snap.memoryRssMb = m.rssMb;
      snap.memoryFreeMb = m.freeMb;
    };

    try {
      // Phase 1: Load dataset via keyset pagination + validate + stratified split 80/10/10
      snap.status = 'loading_data';
      snap.phaseMessage = `Memulai pembacaan dataset (v${req.datasetVersion}) dari Supabase...`;
      await this.persistJobSnapshot(rec, true);

      const prepared: PreparedServerDataset = await loadAndPrepareServerDataset({
        datasetId: req.datasetId,
        datasetVersion: req.datasetVersion || 1,
        sampleScope: snap.sampleScope,
        randomSeed: snap.randomSeed,
        config: req.config,
        preprocessingConfig: req.preprocessingConfig,
        cancelCheck: () => rec.cancelRequested,
        onProgress: (p) => {
          snap.status = p.phase;
          snap.phaseMessage = p.message;
          snap.batchesLoaded = p.batchesLoaded;
          snap.totalBatchesEstimate = p.totalBatchesEstimate;
          snap.progressPct = p.progressPct;
          snap.elapsedMs = Date.now() - startWall;
          updateMemory();
          void this.persistJobSnapshot(rec, false);
        },
      });

      snap.splitSummary = prepared.splitSummary;
      snap.batchesLoaded = Math.max(1, snap.batchesLoaded);
      snap.progressPct = 26;

      if (rec.cancelRequested) {
        throw new Error('JOB_CANCELLED');
      }

      // Phase 2: Initialize or resume SparseAbsaLstmModel
      let model: SparseAbsaLstmModel;
      let startEpoch = 0;
      let history: EpochMetric[] = [];
      let bestEpoch: number | null = null;
      let bestValMetric: number | null = null;
      let earlyStoppedEpoch: number | null = null;
      let waitCount = 0;
      let priorElapsedMs = 0;

      const monitorValAcc = req.config.earlyStoppingMonitor === 'val_acc';
      const minDelta = Math.max(0, req.config.earlyStoppingMinDelta ?? 0.0005);
      const patience = Math.max(1, req.config.earlyStoppingPatience ?? 2);

      if (isResume && fs.existsSync(rec.checkpointFile)) {
        const loaded = SparseAbsaLstmModel.loadCheckpoint(rec.checkpointFile);
        model = loaded.model;
        startEpoch = loaded.meta.epoch;
        history = loaded.meta.history.slice();
        bestEpoch = loaded.meta.bestEpoch;
        bestValMetric = loaded.meta.bestValMetric;
        earlyStoppedEpoch = loaded.meta.earlyStoppedEpoch;
        waitCount = loaded.meta.waitCount;
        priorElapsedMs = loaded.meta.elapsedMs;
        snap.history = history;
        snap.currentEpoch = startEpoch;
        snap.bestEpoch = bestEpoch;
        snap.bestValMetric = bestValMetric;
      } else {
        model = SparseAbsaLstmModel.fromLstmConfig({
          config: req.config,
          vocabSize: prepared.vocabSize,
          numAspects: prepared.aspects.length,
          numClasses: prepared.labels.length,
          seed: snap.randomSeed,
        });
      }

      let bestWeights = req.config.restoreBestWeights ? model.cloneWeights() : null;
      let bestMetricScore =
        bestValMetric !== null ? bestValMetric : monitorValAcc ? -Infinity : Infinity;

      const classWeights = computeBalancedClassWeights(
        prepared.trainLabelIds,
        prepared.labels.length,
        req.config.useClassWeights
      );

      const batchSize = Math.max(16, Math.min(req.config.batchSize || 128, prepared.trainSize));
      const totalBatchesPerEpoch = Math.max(1, Math.ceil(prepared.trainSize / batchSize));
      const totalEpochs = Math.max(1, req.config.epochs);

      snap.status = 'training';
      snap.totalEpochs = totalEpochs;
      snap.totalBatches = totalBatchesPerEpoch;
      snap.phaseMessage = `Melatih ABSA-LSTM (${prepared.trainSize.toLocaleString('id-ID')} train · ${prepared.valSize.toLocaleString('id-ID')} val · ${prepared.testSize.toLocaleString('id-ID')} test · vocab ${prepared.vocabSize.toLocaleString('id-ID')})...`;
      await this.persistJobSnapshot(rec, true);

      const order = new Int32Array(prepared.trainSize);
      for (let i = 0; i < prepared.trainSize; i++) order[i] = i;

      let trainPhaseStart = Date.now();
      let completedEpochDurations: number[] = [];

      for (let epoch = startEpoch; epoch < totalEpochs; epoch++) {
        if (rec.cancelRequested) break;

        const epochWallStart = Date.now();
        snap.currentEpoch = epoch + 1;
        snap.currentBatch = 0;

        // Deterministic per-epoch shuffle
        const rng = createSeededRng(snap.randomSeed + (epoch + 1) * 7919);
        for (let i = order.length - 1; i > 0; i--) {
          const j = Math.floor(rng() * (i + 1));
          const tmp = order[i];
          order[i] = order[j];
          order[j] = tmp;
        }

        let epochLossSum = 0;
        let epochCorrect = 0;
        let epochSamples = 0;
        let lastUiYield = Date.now();

        for (let b = 0; b < totalBatchesPerEpoch; b++) {
          if (rec.cancelRequested) break;

          const start = b * batchSize;
          const end = Math.min(prepared.trainSize, start + batchSize);
          const res = model.trainBatch({
            seqFlat: prepared.trainSeqFlat,
            aspectIds: prepared.trainAspectIds,
            labelIds: prepared.trainLabelIds,
            order,
            start,
            end,
            classWeights,
          });

          epochLossSum += res.lossSum;
          epochCorrect += res.correctCount;
          epochSamples += res.count;

          const now = Date.now();
          if (now - lastUiYield >= 45 || b === totalBatchesPerEpoch - 1) {
            lastUiYield = now;
            snap.currentBatch = b + 1;
            snap.latestLoss = epochLossSum / Math.max(1, epochSamples);
            snap.latestAcc = epochCorrect / Math.max(1, epochSamples);
            snap.elapsedMs = priorElapsedMs + (now - startWall);

            const epochFrac = (b + 1) / totalBatchesPerEpoch;
            const overallFrac = (epoch + epochFrac) / totalEpochs;
            snap.progressPct = Math.min(93, Math.round(26 + overallFrac * 67));

            // Compute honest ETA strictly from measured batch/epoch speed
            const curEpochElapsed = now - epochWallStart;
            if (completedEpochDurations.length > 0) {
              const avgEpMs =
                completedEpochDurations.reduce((a, c) => a + c, 0) /
                completedEpochDurations.length;
              const remEpochs = Math.max(0, totalEpochs - epoch - epochFrac);
              snap.etaMs = Math.round(avgEpMs * remEpochs);
            } else if (epochFrac > 0.08) {
              const estEpMs = curEpochElapsed / epochFrac;
              const remEpochs = Math.max(0, totalEpochs - epoch - epochFrac);
              snap.etaMs = Math.round(estEpMs * remEpochs);
            } else {
              snap.etaMs = null;
            }

            updateMemory();
            snap.phaseMessage = `Training Epoch ${epoch + 1}/${totalEpochs} · Batch ${b + 1}/${totalBatchesPerEpoch} · loss ${snap.latestLoss.toFixed(4)} · acc ${(snap.latestAcc * 100).toFixed(1)}%`;
            await this.persistJobSnapshot(rec, false);

            // Yield event loop so HTTP polling & cancel stay instantly responsive
            await new Promise<void>((resolve) => setImmediate(resolve));
          }
        }

        if (rec.cancelRequested) break;

        // Real validation evaluation at end of epoch
        const valEval = model.evaluateSplit({
          seqFlat: prepared.valSeqFlat,
          aspectIds: prepared.valAspectIds,
          labelIds: prepared.valLabelIds,
          rowCount: prepared.valSize,
          classWeights,
        });

        const trainLoss = epochLossSum / Math.max(1, epochSamples);
        const trainAcc = epochCorrect / Math.max(1, epochSamples);
        const totalElapsed = priorElapsedMs + (Date.now() - trainPhaseStart);
        completedEpochDurations.push(Date.now() - epochWallStart);

        const metric: EpochMetric = {
          epoch: epoch + 1,
          loss: trainLoss,
          acc: trainAcc,
          valLoss: valEval.loss,
          valAcc: valEval.acc,
          elapsedMs: totalElapsed,
        };
        history.push(metric);

        snap.history = history.slice();
        snap.latestLoss = trainLoss;
        snap.latestAcc = trainAcc;
        snap.latestValLoss = valEval.loss;
        snap.latestValAcc = valEval.acc;
        snap.elapsedMs = priorElapsedMs + (Date.now() - startWall);

        // Early stopping & best-weights check
        const curValMetric = monitorValAcc ? valEval.acc : valEval.loss;
        const improved = monitorValAcc
          ? curValMetric > bestMetricScore + minDelta
          : curValMetric < bestMetricScore - minDelta;

        if (improved || bestEpoch === null) {
          bestMetricScore = curValMetric;
          bestValMetric = curValMetric;
          bestEpoch = epoch + 1;
          waitCount = 0;
          if (req.config.restoreBestWeights) {
            bestWeights = model.cloneWeights();
          }
        } else if (req.config.earlyStopping) {
          waitCount++;
          if (waitCount >= patience) {
            earlyStoppedEpoch = epoch + 1;
          }
        }

        snap.bestEpoch = bestEpoch;
        snap.bestValMetric = bestValMetric;

        // Periodic checkpoint saved atomically EVERY epoch
        try {
          this.ensureDir();
          model.saveCheckpoint(rec.checkpointFile, {
            epoch: epoch + 1,
            bestEpoch,
            bestValMetric,
            earlyStoppedEpoch,
            waitCount,
            elapsedMs: snap.elapsedMs,
            history,
          });
          snap.lastCheckpointEpoch = epoch + 1;
          snap.lastCheckpointAt = new Date().toISOString();
          snap.canResume = true;
        } catch {
          // Non-fatal if disk checkpoint fails, training continues
        }

        updateMemory();
        await this.persistJobSnapshot(rec, true);

        if (earlyStoppedEpoch !== null) {
          snap.phaseMessage = `Early Stopping terpicu di Epoch ${earlyStoppedEpoch} (terbaik Epoch ${bestEpoch}).`;
          break;
        }
      }

      if (rec.cancelRequested && history.length === 0) {
        snap.status = 'cancelled';
        snap.stopReason = 'manual_stopped';
        snap.stopReasonMessage = 'Training dibatalkan sebelum Epoch 1 selesai.';
        snap.phaseMessage = snap.stopReasonMessage;
        snap.completedAt = new Date().toISOString();
        snap.etaMs = null;
        await this.persistJobSnapshot(rec, true);
        return;
      }

      if (rec.cancelRequested) {
        snap.status = 'cancelled';
        snap.stopReason = 'manual_stopped';
        snap.stopReasonMessage = `Training dihentikan manual di Epoch ${history.length}. Checkpoint tersimpan untuk dilanjutkan (Resume).`;
        snap.phaseMessage = snap.stopReasonMessage;
        snap.completedAt = new Date().toISOString();
        snap.etaMs = null;
        snap.canResume = fs.existsSync(rec.checkpointFile);
        await this.persistJobSnapshot(rec, true);
        return;
      }

      // Restore best weights before final test evaluation
      if (req.config.restoreBestWeights && bestWeights) {
        model.restoreWeights(bestWeights);
      }

      // Phase 3: Evaluate on untouched Test Split (10%)
      snap.status = 'evaluating';
      snap.progressPct = 95;
      snap.etaMs = null;
      snap.phaseMessage = `Mengevaluasi model pada ${prepared.testSize.toLocaleString('id-ID')} data uji (Testing)...`;
      await this.persistJobSnapshot(rec, true);

      const predLabelIds = new Uint8Array(prepared.testSize);
      const predConfidences = new Float32Array(prepared.testSize);
      model.evaluateSplit({
        seqFlat: prepared.testSeqFlat,
        aspectIds: prepared.testAspectIds,
        labelIds: prepared.testLabelIds,
        rowCount: prepared.testSize,
        outPredIds: predLabelIds,
        outConfidences: predConfidences,
      });

      const evaluation = buildEvaluationFromTypedArrays({
        actualLabelIds: prepared.testLabelIds,
        predLabelIds,
        aspectIds: prepared.testAspectIds,
        predConfidences,
        labels: prepared.labels,
        aspects: prepared.aspects,
        previewTestMeta: prepared.previewTestMeta,
        datasetAspectBase: prepared.datasetAspectBase,
      });

      const lastEpoch = history.length > 0 ? history[history.length - 1].epoch : 0;
      let stopReason: TrainingStopReason = 'completed';
      let stopReasonMessage = `Selesai penuh (${lastEpoch}/${totalEpochs} epoch) di backend server.`;
      if (earlyStoppedEpoch !== null) {
        stopReason = 'early_stopped';
        stopReasonMessage = `Early Stopping pada Epoch ${earlyStoppedEpoch} (bobot terbaik Epoch ${bestEpoch ?? earlyStoppedEpoch}).`;
      }

      const trainingDurationMs = priorElapsedMs + (Date.now() - startWall);
      const autoModelName =
        req.modelName?.trim() ||
        `ABSA_${(req.datasetName || 'Dataset').replace(/\.csv$/i, '')}_${new Date()
          .toISOString()
          .slice(11, 19)
          .replace(/:/g, '')}`;

      const artifact: TrainedModelArtifact = {
        modelName: autoModelName,
        datasetId: req.datasetId,
        datasetVersion: req.datasetVersion || 1,
        datasetName: req.datasetName || 'Dataset Supabase',
        config: { ...req.config, maxTrainSamples: snap.sampleScope },
        preprocessingConfig: req.preprocessingConfig,
        vocabulary: prepared.vocabulary,
        vocabSize: prepared.vocabSize,
        aspectVocab: prepared.aspectVocab,
        labels: prepared.labels,
        aspects: prepared.aspects,
        history,
        trainingDurationMs,
        trainSize: prepared.trainSize,
        valSize: prepared.valSize,
        testSize: prepared.testSize,
        trainedAt: new Date().toISOString(),
        earlyStoppedEpoch: earlyStoppedEpoch ?? undefined,
        bestEpoch: bestEpoch ?? undefined,
        lastEpoch,
        bestValMetric: bestValMetric ?? undefined,
        stopReason,
        stopReasonMessage,
        backendUsed: 'node_sparse_lstm',
        evaluation,
      };

      // Phase 4: Save TF.js-compatible weights & metadata to Supabase (NEVER deletes prior models on failure)
      snap.status = 'saving';
      snap.progressPct = 98;
      snap.phaseMessage = 'Menyimpan model, bobot TF.js, tokenizer & metrik evaluasi ke Supabase...';
      await this.persistJobSnapshot(rec, true);

      const testMetaSource = prepared.exportTestMeta ?? prepared.previewTestMeta;
      const fullTestPredictions: ClassificationPrediction[] = testMetaSource.map((meta, idx) => {
        const predId = predLabelIds[idx] ?? 0;
        const actualId = prepared.testLabelIds[idx] ?? 0;
        const predictedSentiment = prepared.labels[predId] ?? '';
        const actualSentiment = meta.actualSentiment || prepared.labels[actualId] || '';
        const rawConf = Number(predConfidences[idx] ?? 0);
        return {
          id: meta.id,
          review: meta.review,
          processedText: meta.processedText,
          aspect: meta.aspect,
          actualSentiment,
          predictedSentiment,
          confidence: Number.isFinite(rawConf) ? Math.max(0, rawConf) : 0,
          isCorrect: predictedSentiment === actualSentiment,
        };
      });

      let savedModelId: string | null = null;
      let predictionsStoragePath: string | null = null;
      const exported = model.exportTfjsArtifacts();

      try {
        const saved = await this.saveCompletedModelToSupabase({
          artifact,
          exported,
          datasetId: req.datasetId,
          datasetVersion: req.datasetVersion || 1,
          datasetName: req.datasetName || 'Dataset Supabase',
          modelName: autoModelName,
          fullTestPredictions,
        });
        savedModelId = saved.modelId;
        predictionsStoragePath = saved.predictionsStoragePath;
      } catch (saveErr) {
        snap.errorMessage = `Training selesai & metrik valid, namun gagal menyimpan ke Supabase: ${saveErr instanceof Error ? saveErr.message : 'Unknown error'}`;
      }

      const resultPayload: CompletedTrainingResult = {
        jobId: snap.jobId,
        modelId: savedModelId,
        artifact,
        splitSummary: prepared.splitSummary,
        hasWeights: exported.weightData.byteLength > 0,
        predictions: fullTestPredictions,
        predictionsStoragePath,
      };

      rec.cachedResult = resultPayload;
      rec.liveModel = model;
      rec.liveArtifact = artifact;

      try {
        this.ensureDir();
        fs.writeFileSync(rec.resultFile, JSON.stringify(resultPayload), 'utf8');
      } catch {
        // non-fatal
      }

      snap.status = 'completed';
      snap.progressPct = 100;
      snap.etaMs = 0;
      snap.elapsedMs = trainingDurationMs;
      snap.savedModelId = savedModelId;
      snap.modelName = autoModelName;
      snap.stopReason = stopReason;
      snap.stopReasonMessage = stopReasonMessage;
      snap.completedAt = new Date().toISOString();
      snap.canResume = false;
      snap.phaseMessage = savedModelId
        ? `Selesai · Accuracy ${(evaluation.accuracy * 100).toFixed(2)}% · Macro F1 ${(evaluation.macroAvg.f1Score * 100).toFixed(2)}% · Tersimpan di Supabase.`
        : `Selesai · Accuracy ${(evaluation.accuracy * 100).toFixed(2)}% · Macro F1 ${(evaluation.macroAvg.f1Score * 100).toFixed(2)}%.`;

      updateMemory();
      await this.persistJobSnapshot(rec, true);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Kesalahan tidak dikenal saat training.';
      if (msg === 'JOB_CANCELLED' || rec.cancelRequested) {
        snap.status = 'cancelled';
        snap.stopReason = 'manual_stopped';
        snap.stopReasonMessage = 'Training dibatalkan oleh pengguna.';
        snap.phaseMessage = snap.stopReasonMessage;
      } else {
        snap.status = 'failed';
        snap.errorMessage = msg;
        snap.phaseMessage = `Gagal: ${msg}`;
      }
      snap.canResume = fs.existsSync(rec.checkpointFile);
      snap.etaMs = null;
      snap.elapsedMs = Date.now() - startWall;
      snap.completedAt = new Date().toISOString();
      updateMemory();
      await this.persistJobSnapshot(rec, true);
    }
  }

  private async saveCompletedModelToSupabase(params: {
    artifact: TrainedModelArtifact;
    exported: ReturnType<SparseAbsaLstmModel['exportTfjsArtifacts']>;
    datasetId: string;
    datasetVersion: number;
    datasetName: string;
    modelName: string;
    fullTestPredictions?: ClassificationPrediction[];
  }): Promise<{ modelId: string | null; predictionsStoragePath: string | null }> {
    const { client } = getServerSupabaseClient();
    if (!client) return { modelId: null, predictionsStoragePath: null };

    const { artifact, exported, datasetId, datasetVersion, datasetName, modelName, fullTestPredictions } = params;
    const modelId = crypto.randomUUID();
    const sessionId = crypto.randomUUID();
    const configId = crypto.randomUUID();
    const nowIso = artifact.trainedAt || new Date().toISOString();

    let weightsStoragePath: string | null = null;
    let weightsBase64: string | null = null;
    let predictionsStoragePath: string | null = null;

    if (exported.weightData.byteLength > 0) {
      const storagePath = `${datasetId}/${modelId}/weights.bin`;
      const { error: uploadErr } = await client.storage
        .from('absa-models')
        .upload(storagePath, exported.weightData, {
          contentType: 'application/octet-stream',
          upsert: true,
        });
      if (!uploadErr) {
        weightsStoragePath = storagePath;
      } else if (exported.weightData.byteLength <= 4 * 1024 * 1024) {
        weightsBase64 = Buffer.from(exported.weightData).toString('base64');
      }
    }

    const predsToPersist =
      Array.isArray(fullTestPredictions) && fullTestPredictions.length > 0
        ? fullTestPredictions
        : artifact.evaluation.previewPredictions ?? [];
    if (predsToPersist.length > 0) {
      try {
        const predPath = `${datasetId}/${modelId}/test_predictions.json`;
        const predBuf = Buffer.from(JSON.stringify(predsToPersist), 'utf8');
        const { error: predErr } = await client.storage
          .from('absa-models')
          .upload(predPath, predBuf, {
            contentType: 'application/json',
            upsert: true,
          });
        if (!predErr) {
          predictionsStoragePath = predPath;
        }
      } catch {
        // Non-fatal: previewPredictions remain stored in model_metrics.evaluation_payload
      }
    }

    const speedPreset: TrainingSpeedPreset = artifact.config.speedPreset ?? 'faster';
    const stopReason: TrainingStopReason = artifact.stopReason ?? 'completed';
    const stopReasonMessage = artifact.stopReasonMessage ?? '';
    const earlyStoppingConfig = {
      enabled: artifact.config.earlyStopping,
      monitor: artifact.config.earlyStoppingMonitor,
      patience: artifact.config.earlyStoppingPatience,
      min_delta: artifact.config.earlyStoppingMinDelta,
      restore_best_weights: artifact.config.restoreBestWeights,
    };

    // Legacy table absa_training_runs references absa_datasets(id), not datasets(id).
    // Resolve legacy_absa_dataset_id when available and treat legacy insert as non-blocking.
    let legacyDatasetId: string | null = null;
    try {
      const { data: dsRow } = await client
        .from('datasets')
        .select('legacy_absa_dataset_id')
        .eq('id', datasetId)
        .maybeSingle();
      if (dsRow && typeof dsRow.legacy_absa_dataset_id === 'string') {
        legacyDatasetId = dsRow.legacy_absa_dataset_id;
      } else {
        const { data: legRow } = await client
          .from('absa_datasets')
          .select('id')
          .eq('id', datasetId)
          .maybeSingle();
        if (legRow) legacyDatasetId = datasetId;
      }
    } catch {
      legacyDatasetId = null;
    }

    try {
      await client.from('absa_training_runs').insert({
        id: modelId,
        dataset_id: legacyDatasetId,
        dataset_name: datasetName,
        model_name: modelName,
        aspect_conditioning: artifact.config.aspectConditioning,
        config: artifact.config,
        preprocessing_config: artifact.preprocessingConfig,
        labels: artifact.labels,
        aspects: artifact.aspects,
        train_size: artifact.trainSize,
        val_size: artifact.valSize,
        test_size: artifact.testSize,
        vocab_size: artifact.vocabSize,
        training_duration_ms: artifact.trainingDurationMs,
        accuracy: artifact.evaluation.accuracy,
        macro_f1: artifact.evaluation.macroAvg.f1Score,
        weighted_f1: artifact.evaluation.weightedAvg.f1Score,
        best_epoch: artifact.bestEpoch ?? null,
        early_stopped_epoch: artifact.earlyStoppedEpoch ?? null,
        history: artifact.history,
        evaluation: artifact.evaluation,
        trained_at: nowIso,
      });
    } catch {
      // Non-fatal: normalized tables below store the authoritative dataset_id FK
    }

    const cfgRes = await client.from('training_configurations').insert({
      id: configId,
      dataset_id: datasetId,
      dataset_version: datasetVersion,
      name: modelName,
      aspect_conditioning: artifact.config.aspectConditioning,
      speed_preset: speedPreset,
      early_stopping_config: earlyStoppingConfig,
      lstm_config: artifact.config,
      preprocessing_config: artifact.preprocessingConfig,
    });

    if (!cfgRes.error) {
      await client.from('training_sessions').insert({
        id: sessionId,
        dataset_id: datasetId,
        dataset_version: datasetVersion,
        dataset_name: datasetName,
        configuration_id: configId,
        status: stopReason === 'manual_stopped' ? 'stopped' : 'completed',
        train_size: artifact.trainSize,
        val_size: artifact.valSize,
        test_size: artifact.testSize,
        vocab_size: artifact.vocabSize,
        epochs_planned: artifact.config.epochs,
        epochs_completed: artifact.history.length,
        best_epoch: artifact.bestEpoch ?? null,
        early_stopped_epoch: artifact.earlyStoppedEpoch ?? null,
        training_duration_ms: artifact.trainingDurationMs,
        history: artifact.history,
        started_at: nowIso,
        completed_at: nowIso,
        speed_preset: speedPreset,
        stop_reason: stopReason,
        stop_reason_message: stopReasonMessage,
        early_stopping_config: earlyStoppingConfig,
      });

      await client.from('trained_models').insert({
        id: modelId,
        session_id: sessionId,
        dataset_id: datasetId,
        dataset_version: datasetVersion,
        dataset_name: datasetName,
        model_name: modelName,
        aspect_conditioning: artifact.config.aspectConditioning,
        config: artifact.config,
        preprocessing_config: artifact.preprocessingConfig,
        vocabulary: artifact.vocabulary,
        aspect_vocab: artifact.aspectVocab,
        labels: artifact.labels,
        aspects: artifact.aspects,
        vocab_size: artifact.vocabSize,
        train_size: artifact.trainSize,
        val_size: artifact.valSize,
        test_size: artifact.testSize,
        training_duration_ms: artifact.trainingDurationMs,
        best_epoch: artifact.bestEpoch ?? null,
        early_stopped_epoch: artifact.earlyStoppedEpoch ?? null,
        history: artifact.history,
        model_topology: exported.modelTopology,
        weights_manifest: exported.weightSpecs,
        model_weights_storage_path: weightsStoragePath,
        weights_base64: weightsBase64,
        is_active: true,
        speed_preset: speedPreset,
        stop_reason: stopReason,
        stop_reason_message: stopReasonMessage,
        best_val_metric: artifact.bestValMetric ?? null,
      });

      await client.from('model_metrics').insert({
        model_id: modelId,
        session_id: sessionId,
        dataset_id: datasetId,
        accuracy: artifact.evaluation.accuracy,
        macro_precision: artifact.evaluation.macroAvg.precision,
        macro_recall: artifact.evaluation.macroAvg.recall,
        macro_f1: artifact.evaluation.macroAvg.f1Score,
        weighted_precision: artifact.evaluation.weightedAvg.precision,
        weighted_recall: artifact.evaluation.weightedAvg.recall,
        weighted_f1: artifact.evaluation.weightedAvg.f1Score,
        total_samples: artifact.evaluation.totalSamples,
        correct_count: artifact.evaluation.correctCount,
        incorrect_count: artifact.evaluation.incorrectCount,
        per_class: artifact.evaluation.perClass,
        confusion_matrix: artifact.evaluation.confusionMatrix,
        aspect_evaluations: artifact.evaluation.aspectEvaluations,
        evaluation_payload: artifact.evaluation,
      });

      // Persist ALL test predictions into public.model_predictions (chunked, idempotent, safe on older schema)
      if (predsToPersist.length > 0) {
        let savedPredCount = 0;
        let useRpc = true;
        const chunkSize = 500;
        for (let offset = 0; offset < predsToPersist.length; offset += chunkSize) {
          const slice = predsToPersist.slice(offset, offset + chunkSize);
          const rpcRows = slice.map((p, idx) => ({
            test_index: offset + idx,
            row_number: Math.max(1, Math.floor(Number(p.id) || offset + idx + 1)),
            review: String(p.review ?? ''),
            processed_text: String(p.processedText ?? ''),
            aspect: String(p.aspect ?? ''),
            actual_sentiment: String(p.actualSentiment ?? ''),
            predicted_sentiment: String(p.predictedSentiment ?? ''),
            confidence: Number.isFinite(Number(p.confidence))
              ? Math.max(0, Math.min(1, Number(p.confidence)))
              : 0,
            is_correct: Boolean(
              typeof p.isCorrect === 'boolean'
                ? p.isCorrect
                : p.actualSentiment !== '' && p.actualSentiment === p.predictedSentiment
            ),
          }));

          let batchOk = false;
          let fatalStop = false;

          for (let attempt = 0; attempt < 3; attempt++) {
            if (attempt > 0) {
              await new Promise((r) => setTimeout(r, 400 * Math.pow(2, attempt - 1)));
            }
            if (useRpc) {
              const { error: rpcErr } = await client.rpc('upsert_model_predictions_batch', {
                p_model_id: modelId,
                p_dataset_id: datasetId,
                p_rows: rpcRows,
              });
              if (!rpcErr) {
                batchOk = true;
                break;
              }
              if (
                rpcErr.code === 'PGRST202' ||
                rpcErr.code === 'PGRST205' ||
                /Could not find the (function|table)/i.test(rpcErr.message)
              ) {
                useRpc = false;
              } else if (rpcErr.code === '23503') {
                fatalStop = true;
                break;
              } else {
                continue;
              }
            }

            const restRows = rpcRows.map((r) => ({
              model_id: modelId,
              dataset_id: datasetId,
              ...r,
            }));
            const { error: restErr } = await client
              .from('model_predictions')
              .upsert(restRows, { onConflict: 'model_id,test_index' });
            if (!restErr) {
              batchOk = true;
              break;
            }
            if (
              restErr.code === 'PGRST205' ||
              restErr.code === '42P01' ||
              restErr.code === '23503' ||
              /relation .*model_predictions.* does not exist/i.test(restErr.message)
            ) {
              fatalStop = true;
              break;
            }
          }

          if (fatalStop) break;
          if (batchOk) savedPredCount += slice.length;
        }

        try {
          const upd: Record<string, unknown> = {
            predictions_count: savedPredCount > 0 ? savedPredCount : predsToPersist.length,
          };
          if (predictionsStoragePath) {
            upd.predictions_storage_path = predictionsStoragePath;
          }
          await client.from('trained_models').update(upd).eq('id', modelId);
        } catch {
          // Non-fatal if predictions_count / predictions_storage_path not yet added
        }
      }
    }

    return { modelId, predictionsStoragePath };
  }

  private async persistJobSnapshot(rec: InternalJobRecord, force: boolean) {
    const now = Date.now();
    rec.snapshot.updatedAt = new Date(now).toISOString();
    if (!force && now - rec.lastDbSyncAt < 2000) return;
    rec.lastDbSyncAt = now;

    if (this.trainingJobsTableMissing) return;
    const { client } = getServerSupabaseClient();
    if (!client) return;

    const s = rec.snapshot;
    const payload = {
      id: s.jobId,
      dataset_id: s.datasetId,
      dataset_version: s.datasetVersion,
      dataset_name: s.datasetName,
      model_name: s.modelName,
      backend: s.backend,
      status: s.status,
      phase_message: s.phaseMessage,
      job_signature: rec.signature,
      random_seed: s.randomSeed,
      sample_scope: s.sampleScope,
      split_mode: s.splitMode,
      config: s.config,
      preprocessing_config: s.preprocessingConfig,
      total_dataset_rows: s.splitSummary?.totalDatasetRows ?? 0,
      valid_rows: s.splitSummary?.validRows ?? 0,
      selected_rows: s.splitSummary?.selectedRows ?? 0,
      loaded_rows: s.splitSummary?.loadedRows ?? 0,
      train_size: s.splitSummary?.trainSize ?? 0,
      val_size: s.splitSummary?.valSize ?? 0,
      test_size: s.splitSummary?.testSize ?? 0,
      skipped_breakdown: s.splitSummary?.skipped ?? {},
      progress_pct: s.progressPct,
      batches_loaded: s.batchesLoaded,
      total_batches_estimate: s.totalBatchesEstimate,
      current_epoch: s.currentEpoch,
      total_epochs: s.totalEpochs,
      current_batch: s.currentBatch,
      total_batches: s.totalBatches,
      latest_loss: s.latestLoss,
      latest_acc: s.latestAcc,
      latest_val_loss: s.latestValLoss,
      latest_val_acc: s.latestValAcc,
      best_epoch: s.bestEpoch,
      best_val_metric: s.bestValMetric,
      early_stopped_epoch: s.earlyStoppedEpoch,
      stop_reason: s.stopReason,
      stop_reason_message: s.stopReasonMessage,
      elapsed_ms: s.elapsedMs,
      eta_ms: s.etaMs,
      last_checkpoint_epoch: s.lastCheckpointEpoch,
      last_checkpoint_at: s.lastCheckpointAt,
      checkpoint_path: rec.checkpointFile,
      can_resume: s.canResume,
      history: s.history,
      memory_rss_mb: s.memoryRssMb,
      memory_free_mb: s.memoryFreeMb,
      saved_model_id: s.savedModelId,
      error_message: s.errorMessage,
      started_at: s.startedAt,
      completed_at: s.completedAt,
    };

    try {
      const { error } = await client.from('training_jobs').upsert(payload, { onConflict: 'id' });
      if (error && (error.code === 'PGRST205' || /relation .*training_jobs.* does not exist/i.test(error.message))) {
        this.trainingJobsTableMissing = true;
      }
    } catch {
      // Non-fatal: in-memory job monitoring continues cleanly
    }
  }

  private mapDbRowToSnapshot(row: Record<string, unknown>): TrainingJobSnapshot {
    const skipped = (row.skipped_breakdown as Record<string, number>) ?? {};
    const totalDatasetRows = Number(row.total_dataset_rows ?? 0);
    const trainSize = Number(row.train_size ?? 0);
    return {
      jobId: String(row.id),
      datasetId: row.dataset_id ? String(row.dataset_id) : null,
      datasetVersion: Number(row.dataset_version ?? 1),
      datasetName: String(row.dataset_name ?? ''),
      modelName: row.model_name ? String(row.model_name) : null,
      backend: (row.backend as TrainingBackendKind) ?? 'node_sparse_lstm',
      status: (row.status as TrainingJobStatus) ?? 'failed',
      phaseMessage: String(row.phase_message ?? ''),
      randomSeed: Number(row.random_seed ?? 42),
      sampleScope: Number(row.sample_scope ?? 0),
      splitMode: (row.split_mode as '80_10_10' | 'custom') ?? '80_10_10',
      config: (row.config as TrainingJobSnapshot['config']) ?? ({} as TrainingJobSnapshot['config']),
      preprocessingConfig:
        (row.preprocessing_config as TrainingJobSnapshot['preprocessingConfig']) ??
        ({} as TrainingJobSnapshot['preprocessingConfig']),
      splitSummary:
        totalDatasetRows > 0 || trainSize > 0
          ? {
              totalDatasetRows,
              validRows: Number(row.valid_rows ?? 0),
              selectedRows: Number(row.selected_rows ?? 0),
              loadedRows: Number(row.loaded_rows ?? 0),
              trainSize,
              valSize: Number(row.val_size ?? 0),
              testSize: Number(row.test_size ?? 0),
              splitMode: (row.split_mode as '80_10_10' | 'custom') ?? '80_10_10',
              randomSeed: Number(row.random_seed ?? 42),
              cacheHit: false,
              dataSource: 'absa_dataset_rows',
              skipped: {
                emptyCommentOrText: Number(skipped.emptyCommentOrText ?? 0),
                missingSentiment: Number(skipped.missingSentiment ?? 0),
                missingAspect: Number(skipped.missingAspect ?? 0),
                emptyAfterPreprocessing: Number(skipped.emptyAfterPreprocessing ?? 0),
                duplicateRowNumber: Number(skipped.duplicateRowNumber ?? 0),
                malformedOrFailed: Number(skipped.malformedOrFailed ?? 0),
                totalSkipped: Number(skipped.totalSkipped ?? 0),
              },
              labelDistribution: {},
              aspectDistribution: {},
            }
          : null,
      progressPct: Number(row.progress_pct ?? 0),
      batchesLoaded: Number(row.batches_loaded ?? 0),
      totalBatchesEstimate: Number(row.total_batches_estimate ?? 0),
      currentEpoch: Number(row.current_epoch ?? 0),
      totalEpochs: Number(row.total_epochs ?? 0),
      currentBatch: Number(row.current_batch ?? 0),
      totalBatches: Number(row.total_batches ?? 0),
      latestLoss: row.latest_loss !== null ? Number(row.latest_loss) : null,
      latestAcc: row.latest_acc !== null ? Number(row.latest_acc) : null,
      latestValLoss: row.latest_val_loss !== null ? Number(row.latest_val_loss) : null,
      latestValAcc: row.latest_val_acc !== null ? Number(row.latest_val_acc) : null,
      bestEpoch: row.best_epoch !== null ? Number(row.best_epoch) : null,
      bestValMetric: row.best_val_metric !== null ? Number(row.best_val_metric) : null,
      earlyStoppedEpoch: row.early_stopped_epoch !== null ? Number(row.early_stopped_epoch) : null,
      stopReason: (row.stop_reason as TrainingStopReason | null) ?? null,
      stopReasonMessage: row.stop_reason_message ? String(row.stop_reason_message) : null,
      elapsedMs: Number(row.elapsed_ms ?? 0),
      etaMs: row.eta_ms !== null ? Number(row.eta_ms) : null,
      lastCheckpointEpoch:
        row.last_checkpoint_epoch !== null ? Number(row.last_checkpoint_epoch) : null,
      lastCheckpointAt: row.last_checkpoint_at ? String(row.last_checkpoint_at) : null,
      canResume: Boolean(row.can_resume && row.checkpoint_path && fs.existsSync(String(row.checkpoint_path))),
      history: Array.isArray(row.history) ? (row.history as EpochMetric[]) : [],
      memoryRssMb: Number(row.memory_rss_mb ?? 0),
      memoryFreeMb: Number(row.memory_free_mb ?? 0),
      savedModelId: row.saved_model_id ? String(row.saved_model_id) : null,
      errorMessage: row.error_message ? String(row.error_message) : null,
      startedAt: row.started_at ? String(row.started_at) : null,
      completedAt: row.completed_at ? String(row.completed_at) : null,
      createdAt: String(row.created_at ?? new Date().toISOString()),
      updatedAt: String(row.updated_at ?? new Date().toISOString()),
    };
  }
}

export const trainingJobManager = new TrainingJobManager();
