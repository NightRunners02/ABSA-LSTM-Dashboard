import * as tf from '@tensorflow/tfjs';
import {
  serializeTfModel,
  trainAndEvaluateFromPreparedPayload,
} from '../utils/absaModel';
import {
  LstmConfig,
  PreparedTrainingPayload,
  PreprocessingConfig,
} from '../types/absa';

const cancelSignal = { cancelled: false };

self.onmessage = async (event: MessageEvent) => {
  const msg = event.data;
  if (!msg) return;

  if (msg.type === 'CANCEL') {
    cancelSignal.cancelled = true;
    return;
  }

  if (msg.type === 'TRAIN') {
    const {
      id,
      prepared,
      config,
      preprocessingConfig,
      allowCpuFallback,
    } = msg as {
      id: number;
      prepared: PreparedTrainingPayload;
      config: LstmConfig;
      preprocessingConfig: PreprocessingConfig;
      allowCpuFallback: boolean;
    };

    cancelSignal.cancelled = false;

    try {
      let webglReady = false;
      try {
        await tf.setBackend('webgl');
        await tf.ready();
        webglReady = tf.getBackend() === 'webgl';
      } catch {
        webglReady = false;
      }

      if (!webglReady && !allowCpuFallback) {
        self.postMessage(
          {
            id,
            type: 'FALLBACK_MAIN',
            prepared,
          },
          {
            transfer: [
              prepared.trainSeqFlat.buffer,
              prepared.trainAspectIds.buffer,
              prepared.trainLabelIds.buffer,
              prepared.valSeqFlat.buffer,
              prepared.valAspectIds.buffer,
              prepared.valLabelIds.buffer,
              prepared.testSeqFlat.buffer,
              prepared.testAspectIds.buffer,
              prepared.testLabelIds.buffer,
            ],
          }
        );
        return;
      }

      const { model, artifact, predLabelIds, predConfidences } =
        await trainAndEvaluateFromPreparedPayload({
          prepared,
          config,
          preprocessingConfig,
          isWorker: true,
          cancelSignal,
          onPhaseChange: (phase) => {
            self.postMessage({ id, type: 'PHASE', phase });
          },
          onBatchProgress: (progress) => {
            self.postMessage({ id, type: 'BATCH', progress });
          },
          onEpochEnd: (metric) => {
            self.postMessage({ id, type: 'EPOCH', metric });
          },
        });

      const serializedModel = await serializeTfModel(model);

      // Dispose GPU model tensors after full test evaluation and weight capture
      model.dispose();

      self.postMessage(
        {
          id,
          type: 'RESULT',
          payload: {
            artifact,
            predLabelIds,
            predConfidences,
            serializedModel,
          },
        },
        {
          transfer: [
            predLabelIds.buffer,
            predConfidences.buffer,
            serializedModel.weightData,
          ],
        }
      );
    } catch (err) {
      self.postMessage({
        id,
        type: 'ERROR',
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
