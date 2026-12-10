import {
  BatchProgress,
  EpochMetric,
  LstmConfig,
  PreparedTrainingPayload,
  PreprocessingConfig,
  SerializedTfModel,
  TrainedModelArtifact,
} from '../types/absa';

function isSafariBrowser(): boolean {
  if (typeof navigator === 'undefined') return false;
  return /^((?!chrome|android).)*safari/i.test(navigator.userAgent);
}

function supportsWorkerOffscreenWebGL2(): boolean {
  if (typeof Worker === 'undefined' || typeof OffscreenCanvas === 'undefined') {
    return false;
  }
  if (isSafariBrowser()) return false;
  try {
    const canvas = new OffscreenCanvas(1, 1);
    return (
      canvas.getContext('webgl2', { failIfMajorPerformanceCaveat: true }) !== null
    );
  } catch {
    return false;
  }
}

function supportsMainThreadWebGL(): boolean {
  if (typeof document === 'undefined') return false;
  try {
    const canvas = document.createElement('canvas');
    return Boolean(
      canvas.getContext('webgl2', { failIfMajorPerformanceCaveat: true }) ||
        canvas.getContext('webgl', { failIfMajorPerformanceCaveat: true })
    );
  } catch {
    return false;
  }
}

class TrainWorkerClient {
  private worker: Worker | null = null;
  private activeCancelSignal: { cancelled: boolean } | null = null;
  private reqId = 1;

  cancelTraining(): void {
    if (this.activeCancelSignal) {
      this.activeCancelSignal.cancelled = true;
    }
    if (this.worker) {
      this.worker.postMessage({ type: 'CANCEL' });
    }
  }

  async trainAndEvaluate(params: {
    prepared: PreparedTrainingPayload;
    config: LstmConfig;
    preprocessingConfig: PreprocessingConfig;
    onEpochEnd?: (metric: EpochMetric) => void;
    onBatchProgress?: (progress: BatchProgress) => void;
    onPhaseChange?: (phase: string) => void;
  }): Promise<{
    artifact: TrainedModelArtifact;
    predLabelIds: Uint8Array;
    predConfidences: Float32Array;
    serializedModel?: SerializedTfModel;
  }> {
    const {
      prepared,
      config,
      preprocessingConfig,
      onEpochEnd,
      onBatchProgress,
      onPhaseChange,
    } = params;

    const canWorkerWebGL2 = supportsWorkerOffscreenWebGL2();
    const canMainWebGL = supportsMainThreadWebGL();
    const allowCpuFallback = !canMainWebGL;

    let activePrepared = prepared;

    if (typeof Worker !== 'undefined' && (canWorkerWebGL2 || allowCpuFallback)) {
      try {
        const result = await this.runInWorker({
          prepared: activePrepared,
          config,
          preprocessingConfig,
          allowCpuFallback,
          onEpochEnd,
          onBatchProgress,
          onPhaseChange,
          onFallbackPrepared: (restored) => {
            activePrepared = restored;
          },
        });
        if (result !== null) {
          return result;
        }
      } catch (err) {
        // Only fall back if worker failed before training (or if not cancelled)
        const msg = err instanceof Error ? err.message : String(err);
        if (!/FALLBACK_MAIN|worker/i.test(msg)) {
          throw err;
        }
      }
    }

    // Main-thread fallback (used on Safari / environments without OffscreenCanvas WebGL2)
    const cancelSignal = { cancelled: false };
    this.activeCancelSignal = cancelSignal;

    const { serializeTfModel, trainAndEvaluateFromPreparedPayload } = await import('./absaModel');
    const res = await trainAndEvaluateFromPreparedPayload({
      prepared: activePrepared,
      config,
      preprocessingConfig,
      isWorker: false,
      cancelSignal,
      onPhaseChange,
      onBatchProgress,
      onEpochEnd,
    });
    const serializedModel = await serializeTfModel(res.model);
    res.model.dispose();
    return {
      artifact: res.artifact,
      predLabelIds: res.predLabelIds,
      predConfidences: res.predConfidences,
      serializedModel,
    };
  }

  private runInWorker(params: {
    prepared: PreparedTrainingPayload;
    config: LstmConfig;
    preprocessingConfig: PreprocessingConfig;
    allowCpuFallback: boolean;
    onEpochEnd?: (metric: EpochMetric) => void;
    onBatchProgress?: (progress: BatchProgress) => void;
    onPhaseChange?: (phase: string) => void;
    onFallbackPrepared?: (prepared: PreparedTrainingPayload) => void;
  }): Promise<{
    artifact: TrainedModelArtifact;
    predLabelIds: Uint8Array;
    predConfidences: Float32Array;
    serializedModel?: SerializedTfModel;
  } | null> {
    const {
      prepared,
      config,
      preprocessingConfig,
      allowCpuFallback,
      onEpochEnd,
      onBatchProgress,
      onPhaseChange,
      onFallbackPrepared,
    } = params;

    if (!this.worker) {
      this.worker = new Worker(new URL('../workers/trainWorker.ts', import.meta.url), {
        type: 'module',
      });
    }

    const worker = this.worker;
    const id = this.reqId++;

    return new Promise((resolve, reject) => {
      const cleanup = () => {
        worker.onmessage = null;
        worker.onerror = null;
      };

      worker.onmessage = (event: MessageEvent) => {
        const msg = event.data;
        if (!msg || msg.id !== id) return;

        switch (msg.type) {
          case 'PHASE':
            onPhaseChange?.(msg.phase);
            break;
          case 'BATCH':
            onBatchProgress?.(msg.progress);
            break;
          case 'EPOCH':
            onEpochEnd?.(msg.metric);
            break;
          case 'FALLBACK_MAIN':
            if (msg.prepared) {
              onFallbackPrepared?.(msg.prepared);
            }
            cleanup();
            resolve(null);
            break;
          case 'RESULT':
            cleanup();
            resolve(msg.payload);
            break;
          case 'ERROR':
            cleanup();
            reject(new Error(msg.error || 'Terjadi kesalahan saat training di worker.'));
            break;
        }
      };

      worker.onerror = (err) => {
        cleanup();
        this.worker?.terminate();
        this.worker = null;
        reject(new Error(err.message || 'Worker training gagal.'));
      };

      const transferables: Transferable[] = [
        prepared.trainSeqFlat.buffer,
        prepared.trainAspectIds.buffer,
        prepared.trainLabelIds.buffer,
        prepared.valSeqFlat.buffer,
        prepared.valAspectIds.buffer,
        prepared.valLabelIds.buffer,
        prepared.testSeqFlat.buffer,
        prepared.testAspectIds.buffer,
        prepared.testLabelIds.buffer,
      ];

      worker.postMessage(
        {
          id,
          type: 'TRAIN',
          prepared,
          config,
          preprocessingConfig,
          allowCpuFallback,
        },
        transferables
      );
    });
  }
}

export const trainWorkerClient = new TrainWorkerClient();
