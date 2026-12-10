import * as tf from '@tensorflow/tfjs';
import {
  BatchProgress,
  EpochMetric,
  LstmConfig,
  OptimizerName,
  PreparedTrainingPayload,
  PreprocessingConfig,
  SerializedTfModel,
  TrainedModelArtifact,
  TrainingStopReason,
} from '../types/absa';
import { buildEvaluationFromTypedArrays } from './metrics';
import { runPreprocessingPipeline } from './preprocessing';
import {
  computeSafeWebglTrainingPlan,
  getWebglCapabilityInfo,
  isWebglTextureOrContextError,
} from './webglGuard';

// Disable expensive debug tensor assertions for significantly faster TF.js training
let prodModeEnabled = false;
function ensureProdMode() {
  if (!prodModeEnabled) {
    tf.enableProdMode();
    prodModeEnabled = true;
  }
}

const PAD_TOKEN_ID = 0;
const UNK_TOKEN_ID = 1;

export function encodeTextWithAspect(
  tokens: string[],
  aspect: string,
  vocabulary: Record<string, number>,
  maxSeqLen: number
): number[] {
  const aspToken = `__asp_${aspect.toLowerCase().replace(/\s+/g, '_')}__`;
  const aspTokenId = vocabulary[aspToken] ?? UNK_TOKEN_ID;

  const seq: number[] = [aspTokenId];
  for (const tok of tokens) {
    if (seq.length >= maxSeqLen) break;
    seq.push(vocabulary[tok] ?? UNK_TOKEN_ID);
  }

  while (seq.length < maxSeqLen) {
    seq.push(PAD_TOKEN_ID);
  }

  return seq;
}

function createOptimizer(name: OptimizerName, lr: number): tf.Optimizer {
  switch (name) {
    case 'rmsprop':
      return tf.train.rmsprop(lr);
    case 'sgd':
      return tf.train.sgd(lr);
    case 'adamax':
      return tf.train.adamax(lr);
    case 'adam':
    default:
      return tf.train.adam(lr);
  }
}

export function buildAbsaLstmModel(
  config: LstmConfig,
  vocabSize: number,
  numAspects: number,
  numClasses: number
): tf.LayersModel {
  if (config.aspectConditioning === 'dual_embedding') {
    const textInput = tf.input({
      shape: [config.maxSeqLen],
      dtype: 'int32',
      name: 'text_sequence_input',
    });
    const aspectInput = tf.input({
      shape: [1],
      dtype: 'int32',
      name: 'aspect_id_input',
    });

    const textEmbedding = tf.layers
      .embedding({
        inputDim: vocabSize,
        outputDim: config.embeddingDim,
        inputLength: config.maxSeqLen,
        name: 'word_embedding',
      })
      .apply(textInput) as tf.SymbolicTensor;

    const lstmOut = tf.layers
      .lstm({
        units: config.lstmUnits,
        returnSequences: false,
        recurrentInitializer: 'glorotUniform',
        implementation: 2,
        name: 'lstm_layer',
      })
      .apply(textEmbedding) as tf.SymbolicTensor;

    const aspectEmbDim = Math.min(32, Math.max(8, Math.floor(config.embeddingDim / 2)));
    const aspectEmbedding = tf.layers
      .embedding({
        inputDim: Math.max(1, numAspects),
        outputDim: aspectEmbDim,
        inputLength: 1,
        name: 'aspect_embedding',
      })
      .apply(aspectInput) as tf.SymbolicTensor;

    const aspectFlat = tf.layers
      .flatten({ name: 'aspect_flatten' })
      .apply(aspectEmbedding) as tf.SymbolicTensor;

    const merged = tf.layers
      .concatenate({ name: 'aspect_text_fusion' })
      .apply([lstmOut, aspectFlat]) as tf.SymbolicTensor;

    const dropped1 = tf.layers
      .dropout({ rate: config.dropout, name: 'dropout_1' })
      .apply(merged) as tf.SymbolicTensor;

    const denseHidden = tf.layers
      .dense({
        units: Math.max(16, Math.floor(config.lstmUnits / 2)),
        activation: 'relu',
        name: 'dense_projection',
      })
      .apply(dropped1) as tf.SymbolicTensor;

    const dropped2 = tf.layers
      .dropout({ rate: Math.min(0.5, config.dropout * 0.5), name: 'dropout_2' })
      .apply(denseHidden) as tf.SymbolicTensor;

    const output = tf.layers
      .dense({
        units: numClasses,
        activation: 'softmax',
        name: 'sentiment_softmax',
      })
      .apply(dropped2) as tf.SymbolicTensor;

    const model = tf.model({
      inputs: [textInput, aspectInput],
      outputs: output,
      name: 'ABSA_Dual_LSTM',
    });

    model.compile({
      optimizer: createOptimizer(config.optimizer, config.learningRate),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    });

    return model;
  }

  const model = tf.sequential({ name: 'ABSA_Prefix_LSTM' });
  model.add(
    tf.layers.embedding({
      inputDim: vocabSize,
      outputDim: config.embeddingDim,
      inputLength: config.maxSeqLen,
      name: 'word_embedding',
    })
  );
  model.add(
    tf.layers.lstm({
      units: config.lstmUnits,
      returnSequences: false,
      recurrentInitializer: 'glorotUniform',
      implementation: 2,
      name: 'lstm_layer',
    })
  );
  model.add(tf.layers.dropout({ rate: config.dropout, name: 'dropout_1' }));
  model.add(
    tf.layers.dense({
      units: Math.max(16, Math.floor(config.lstmUnits / 2)),
      activation: 'relu',
      name: 'dense_projection',
    })
  );
  model.add(
    tf.layers.dense({
      units: numClasses,
      activation: 'softmax',
      name: 'sentiment_softmax',
    })
  );

  model.compile({
    optimizer: createOptimizer(config.optimizer, config.learningRate),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });

  return model;
}

/**
 * Streams compact CPU Int32Array mini-batches into TF.js tensors one batch at a time
 * so WebGL/CPU never allocates a full 130k-row tensor or exceeds GPU MAX_TEXTURE_SIZE.
 */
function createStreamingMiniBatchDataset(params: {
  seqFlat: Int32Array;
  aspectIds: Int32Array;
  labelIds: Int32Array;
  rowCount: number;
  maxSeqLen: number;
  numClasses: number;
  batchSize: number;
  aspectConditioning: 'dual_embedding' | 'prefix_token';
  shuffle: boolean;
  seedOffset?: number;
}): tf.data.Dataset<{ xs: tf.Tensor | tf.Tensor[]; ys: tf.Tensor }> {
  const {
    seqFlat,
    aspectIds,
    labelIds,
    rowCount,
    maxSeqLen,
    numClasses,
    batchSize,
    aspectConditioning,
    shuffle,
    seedOffset = 1337,
  } = params;

  let epochCounter = 0;

  return tf.data.generator(function* () {
    const order = new Int32Array(rowCount);
    for (let i = 0; i < rowCount; i++) order[i] = i;

    if (shuffle && rowCount > 1) {
      let s = (seedOffset + epochCounter * 7919) >>> 0;
      epochCounter++;
      for (let i = rowCount - 1; i > 0; i--) {
        s = (1664525 * s + 1013904223) >>> 0;
        const j = s % (i + 1);
        const tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
      }
    }

    for (let start = 0; start < rowCount; start += batchSize) {
      const end = Math.min(rowCount, start + batchSize);
      const count = end - start;

      const batchSeq = new Int32Array(count * maxSeqLen);
      const batchAsp = new Int32Array(count);
      const batchLbl = new Int32Array(count);

      for (let i = 0; i < count; i++) {
        const srcIdx = order[start + i];
        const srcOff = srcIdx * maxSeqLen;
        const dstOff = i * maxSeqLen;
        batchSeq.set(seqFlat.subarray(srcOff, srcOff + maxSeqLen), dstOff);
        batchAsp[i] = aspectIds[srcIdx];
        batchLbl[i] = labelIds[srcIdx];
      }

      const { xs, ys } = tf.tidy(() => {
        const textTensor = tf.tensor2d(batchSeq, [count, maxSeqLen], 'int32');
        const yTensor = tf.oneHot(tf.tensor1d(batchLbl, 'int32'), numClasses);
        if (aspectConditioning === 'dual_embedding') {
          const aspectTensor = tf.tensor2d(batchAsp, [count, 1], 'int32');
          return { xs: [textTensor, aspectTensor], ys: yTensor };
        }
        return { xs: textTensor, ys: yTensor };
      });

      yield { xs, ys };
    }
  });
}

export async function trainAndEvaluateFromPreparedPayload(params: {
  prepared: PreparedTrainingPayload;
  config: LstmConfig;
  preprocessingConfig: PreprocessingConfig;
  isWorker?: boolean;
  onEpochEnd?: (metric: EpochMetric) => void;
  onBatchProgress?: (progress: BatchProgress) => void;
  onPhaseChange?: (phase: string) => void;
  cancelSignal?: { cancelled: boolean };
}): Promise<{
  model: tf.LayersModel;
  artifact: TrainedModelArtifact;
  predLabelIds: Uint8Array;
  predConfidences: Float32Array;
}> {
  const {
    prepared,
    config,
    preprocessingConfig,
    isWorker = false,
    onEpochEnd,
    onBatchProgress,
    onPhaseChange,
    cancelSignal,
  } = params;

  const yieldToLoop = isWorker
    ? () => new Promise<void>((resolve) => setTimeout(resolve, 0))
    : () => tf.nextFrame();

  ensureProdMode();
  onPhaseChange?.('Memeriksa kapasitas WebGL & menyiapkan backend TensorFlow.js...');

  const {
    labels,
    aspects,
    vocabulary,
    vocabSize,
    aspectVocab,
    trainSize,
    valSize,
    testSize,
    maxSeqLen,
    trainSeqFlat,
    trainAspectIds,
    trainLabelIds,
    valSeqFlat,
    valAspectIds,
    valLabelIds,
    testSeqFlat,
    testAspectIds,
    testLabelIds,
    previewTestMeta,
    datasetAspectBase,
  } = prepared;

  const webglCap = getWebglCapabilityInfo();
  const safetyPlan = computeSafeWebglTrainingPlan({
    capability: webglCap,
    vocabSize,
    maxSeqLen,
    embeddingDim: config.embeddingDim,
    lstmUnits: config.lstmUnits,
    requestedBatchSize: config.batchSize,
    trainSize,
  });

  if (safetyPlan.preferCpuBackend) {
    try {
      await tf.setBackend('cpu');
      await tf.ready();
    } catch {
      await tf.ready();
    }
  } else {
    try {
      await tf.ready();
    } catch {
      await tf.setBackend('cpu');
      await tf.ready();
    }
  }

  let classWeight: Record<number, number> | undefined;
  if (config.useClassWeights) {
    const trainLabelCounts = new Array(labels.length).fill(0);
    for (let i = 0; i < trainLabelIds.length; i++) {
      const idx = trainLabelIds[i];
      if (idx < labels.length) trainLabelCounts[idx]++;
    }
    classWeight = {};
    for (let i = 0; i < labels.length; i++) {
      const count = Math.max(1, trainLabelCounts[i]);
      const rawWeight = trainSize / (labels.length * count);
      classWeight[i] = Math.min(4.0, Math.max(0.25, rawWeight));
    }
  }

  const history: EpochMetric[] = [];
  let trainStart = performance.now();
  let bestEpoch: number | undefined;
  let bestValMetric: number | undefined;
  let earlyStoppedEpoch: number | undefined;
  let wasManuallyCancelled = false;

  const getActiveBatchSize = () =>
    tf.getBackend() === 'webgl'
      ? safetyPlan.effectiveBatchSize
      : Math.max(16, Math.min(config.batchSize, trainSize));

  if (safetyPlan.reason) {
    onPhaseChange?.(safetyPlan.reason);
    await yieldToLoop();
  } else {
    onPhaseChange?.('Menginisialisasi arsitektur ABSA-LSTM...');
  }

  let model = buildAbsaLstmModel(config, vocabSize, aspects.length, labels.length);

  const runFitStreaming = async (targetModel: tf.LayersModel) => {
    const activeBatchSize = getActiveBatchSize();
    const totalBatches = Math.max(1, Math.ceil(trainSize / activeBatchSize));
    const evalBatch = Math.min(256, activeBatchSize);

    let currentEpoch = 0;
    let lastFrameYield = performance.now();

    const monitorValAcc = config.earlyStoppingMonitor === 'val_acc';
    const minDelta = Math.max(0, config.earlyStoppingMinDelta ?? 0.0005);
    const patience = Math.max(1, config.earlyStoppingPatience ?? 2);
    let bestMetric = monitorValAcc ? -Infinity : Infinity;
    let waitCount = 0;
    let bestWeights: tf.Tensor[] | null = null;
    bestEpoch = undefined;
    bestValMetric = undefined;
    earlyStoppedEpoch = undefined;
    wasManuallyCancelled = false;

    const disposeBestWeights = () => {
      if (bestWeights) {
        for (let i = 0; i < bestWeights.length; i++) {
          if (!bestWeights[i].isDisposed) bestWeights[i].dispose();
        }
        bestWeights = null;
      }
    };

    const trainDataset = createStreamingMiniBatchDataset({
      seqFlat: trainSeqFlat,
      aspectIds: trainAspectIds,
      labelIds: trainLabelIds,
      rowCount: trainSize,
      maxSeqLen,
      numClasses: labels.length,
      batchSize: activeBatchSize,
      aspectConditioning: config.aspectConditioning,
      shuffle: true,
    });

    const valDataset =
      valSize > 0
        ? createStreamingMiniBatchDataset({
            seqFlat: valSeqFlat,
            aspectIds: valAspectIds,
            labelIds: valLabelIds,
            rowCount: valSize,
            maxSeqLen,
            numClasses: labels.length,
            batchSize: evalBatch,
            aspectConditioning: config.aspectConditioning,
            shuffle: false,
          })
        : undefined;

    try {
      await targetModel.fitDataset(trainDataset, {
        epochs: config.epochs,
        validationData: valDataset,
        classWeight,
        callbacks: {
          onEpochBegin: async (epoch) => {
            currentEpoch = epoch + 1;
            if (cancelSignal?.cancelled) {
              wasManuallyCancelled = true;
              targetModel.stopTraining = true;
            }
            await yieldToLoop();
          },
          onBatchEnd: async (batch, logs) => {
            if (cancelSignal?.cancelled) {
              wasManuallyCancelled = true;
              targetModel.stopTraining = true;
              return;
            }
            const now = performance.now();
            if (now - lastFrameYield > 450) {
              lastFrameYield = now;
              onBatchProgress?.({
                epoch: currentEpoch,
                totalEpochs: config.epochs,
                batch: batch + 1,
                totalBatches,
                loss: Number(logs?.loss ?? 0),
                acc: Number(logs?.acc ?? logs?.accuracy ?? 0),
              });
              if (!isWorker) {
                await yieldToLoop();
              }
            }
          },
          onEpochEnd: async (epoch, logs) => {
            const acc = Number(logs?.acc ?? logs?.accuracy ?? 0);
            const valAcc = Number(logs?.val_acc ?? logs?.val_accuracy ?? 0);
            const loss = Number(logs?.loss ?? 0);
            const valLoss = Number(logs?.val_loss ?? 0);

            const metric: EpochMetric = {
              epoch: epoch + 1,
              loss,
              acc,
              valLoss,
              valAcc,
              elapsedMs: performance.now() - trainStart,
            };
            history.push(metric);
            onEpochEnd?.(metric);

            const currentVal = monitorValAcc ? valAcc : valLoss;
            const improved = monitorValAcc
              ? currentVal > bestMetric + minDelta
              : currentVal < bestMetric - minDelta;

            if (improved || bestEpoch === undefined) {
              bestMetric = currentVal;
              bestEpoch = epoch + 1;
              bestValMetric = currentVal;
              waitCount = 0;
              if (config.restoreBestWeights) {
                disposeBestWeights();
                bestWeights = targetModel.getWeights().map((w) => w.clone());
              }
            } else if (config.earlyStopping) {
              waitCount++;
              onPhaseChange?.(
                `Melatih LSTM · Stop Val patience ${waitCount}/${patience} (terbaik Epoch ${bestEpoch ?? 1})...`
              );
              if (waitCount >= patience && !wasManuallyCancelled) {
                earlyStoppedEpoch = epoch + 1;
                targetModel.stopTraining = true;
                onPhaseChange?.(
                  `Stop Val terpicu di Epoch ${earlyStoppedEpoch} (metrik terbaik di Epoch ${bestEpoch ?? earlyStoppedEpoch}).`
                );
              }
            }

            if (cancelSignal?.cancelled) {
              wasManuallyCancelled = true;
              targetModel.stopTraining = true;
            }
            await yieldToLoop();
          },
        },
      });

      if (wasManuallyCancelled && history.length === 0) {
        throw new Error('Pelatihan dihentikan secara manual sebelum Epoch 1 selesai.');
      }

      if (config.restoreBestWeights && bestWeights) {
        targetModel.setWeights(bestWeights);
      }
    } finally {
      disposeBestWeights();
    }
  };

  onPhaseChange?.(
    `Melatih model LSTM (${trainSize.toLocaleString('id-ID')} data latih · backend ${tf.getBackend().toUpperCase()} · batch ${getActiveBatchSize()})...`
  );

  try {
    await runFitStreaming(model);
  } catch (fitErr) {
    const isWebglErr =
      tf.getBackend() === 'webgl' && isWebglTextureOrContextError(fitErr);

    if (!isWebglErr) {
      model.dispose();
      throw fitErr;
    }

    model.dispose();
    history.length = 0;
    onPhaseChange?.(
      'Batas tekstur WebGL tercapai pada perangkat, otomatis beralih ke backend CPU agar stabil...'
    );
    await tf.setBackend('cpu');
    await tf.ready();
    model = buildAbsaLstmModel(config, vocabSize, aspects.length, labels.length);
    trainStart = performance.now();
    await runFitStreaming(model);
  }

  const trainingDurationMs = performance.now() - trainStart;

  onPhaseChange?.(
    `Mengevaluasi model pada ${testSize.toLocaleString('id-ID')} data uji...`
  );
  await yieldToLoop();

  const numClasses = labels.length;
  const predLabelIds = new Uint8Array(testSize);
  const predConfidences = new Float32Array(testSize);

  const runChunkedEvaluation = async (targetModel: tf.LayersModel) => {
    const chunkSize = tf.getBackend() === 'webgl' ? safetyPlan.evalChunkSize : 2048;
    const evalBatchSize = tf.getBackend() === 'webgl' ? safetyPlan.evalBatchSize : 256;

    for (let start = 0; start < testSize; start += chunkSize) {
      const end = Math.min(testSize, start + chunkSize);
      const count = end - start;

      const seqSlice = testSeqFlat.subarray(start * maxSeqLen, end * maxSeqLen);
      const aspSlice = testAspectIds.subarray(start, end);

      const textChunk = tf.tensor2d(seqSlice, [count, maxSeqLen], 'int32');
      const aspChunk =
        config.aspectConditioning === 'dual_embedding'
          ? tf.tensor2d(aspSlice, [count, 1], 'int32')
          : null;

      let predTensor: tf.Tensor | null = null;
      try {
        predTensor = targetModel.predict(
          aspChunk ? [textChunk, aspChunk] : textChunk,
          { batchSize: Math.min(evalBatchSize, count) }
        ) as tf.Tensor;
        const predData = (await predTensor.data()) as Float32Array;

        for (let localIdx = 0; localIdx < count; localIdx++) {
          const globalIdx = start + localIdx;
          const base = localIdx * numClasses;
          let bestIdx = 0;
          let bestProb = -1;
          for (let cIdx = 0; cIdx < numClasses; cIdx++) {
            const prob = predData[base + cIdx];
            if (prob > bestProb) {
              bestProb = prob;
              bestIdx = cIdx;
            }
          }
          predLabelIds[globalIdx] = bestIdx;
          predConfidences[globalIdx] = bestProb > 0 ? bestProb : 0;
        }
      } finally {
        if (predTensor && !predTensor.isDisposed) predTensor.dispose();
        if (!textChunk.isDisposed) textChunk.dispose();
        if (aspChunk && !aspChunk.isDisposed) aspChunk.dispose();
      }

      onPhaseChange?.(
        `Mengevaluasi data uji (${end.toLocaleString('id-ID')} / ${testSize.toLocaleString('id-ID')})...`
      );
      await yieldToLoop();
    }
  };

  try {
    await runChunkedEvaluation(model);
  } catch (evalErr) {
    if (tf.getBackend() === 'webgl' && isWebglTextureOrContextError(evalErr)) {
      onPhaseChange?.('Evaluasi WebGL gagal, melanjutkan evaluasi di backend CPU...');
      const savedTopologyAndWeights = await serializeTfModel(model);
      model.dispose();
      await tf.setBackend('cpu');
      await tf.ready();
      model = await deserializeTfModel(savedTopologyAndWeights);
      await runChunkedEvaluation(model);
    } else {
      throw evalErr;
    }
  }

  const evaluation = buildEvaluationFromTypedArrays({
    actualLabelIds: testLabelIds,
    predLabelIds,
    aspectIds: testAspectIds,
    predConfidences,
    labels,
    aspects,
    previewTestMeta,
    datasetAspectBase,
  });

  const lastEpoch = history.length > 0 ? history[history.length - 1].epoch : 0;
  let stopReason: TrainingStopReason = 'completed';
  let stopReasonMessage = `Selesai penuh (${lastEpoch}/${config.epochs} epoch).`;

  if (earlyStoppedEpoch !== undefined) {
    stopReason = 'early_stopped';
    stopReasonMessage = `Dihentikan oleh Early Stopping pada Epoch ${earlyStoppedEpoch} (bobot terbaik Epoch ${bestEpoch ?? earlyStoppedEpoch}).`;
  } else if (wasManuallyCancelled || cancelSignal?.cancelled) {
    stopReason = 'manual_stopped';
    stopReasonMessage = `Dihentikan Manual oleh pengguna pada Epoch ${lastEpoch}.`;
  }

  const artifact: TrainedModelArtifact = {
    config,
    preprocessingConfig,
    vocabulary,
    vocabSize,
    aspectVocab,
    labels,
    aspects,
    history,
    trainingDurationMs,
    trainSize,
    valSize,
    testSize,
    trainedAt: new Date().toISOString(),
    earlyStoppedEpoch,
    bestEpoch,
    lastEpoch,
    bestValMetric,
    stopReason,
    stopReasonMessage,
    backendUsed: tf.getBackend(),
    evaluation,
  };

  return { model, artifact, predLabelIds, predConfidences };
}

export async function predictSingleReview(params: {
  model: tf.LayersModel;
  artifact: TrainedModelArtifact;
  reviewText: string;
  aspect: string;
}): Promise<{
  predictedSentiment: string;
  confidence: number;
  probabilities: Record<string, number>;
  processedText: string;
  tokens: string[];
  sequence: number[];
}> {
  const { model, artifact, reviewText, aspect } = params;
  const stages = runPreprocessingPipeline(reviewText, artifact.preprocessingConfig);
  const sequence = encodeTextWithAspect(
    stages.tokens,
    aspect,
    artifact.vocabulary,
    artifact.config.maxSeqLen
  );

  const textTensor = tf.tensor2d([sequence], [1, artifact.config.maxSeqLen], 'int32');
  const aspectId = artifact.aspectVocab[aspect] ?? 0;
  const aspectTensor =
    artifact.config.aspectConditioning === 'dual_embedding'
      ? tf.tensor2d([[aspectId]], [1, 1], 'int32')
      : null;

  try {
    const input = aspectTensor ? [textTensor, aspectTensor] : textTensor;
    const out = model.predict(input) as tf.Tensor;
    const probs = ((await out.array()) as number[][])[0] ?? [];
    out.dispose();

    let bestIdx = 0;
    let bestProb = -1;
    const probabilities: Record<string, number> = {};

    artifact.labels.forEach((label, idx) => {
      const p = Number(probs[idx] ?? 0);
      probabilities[label] = p;
      if (p > bestProb) {
        bestProb = p;
        bestIdx = idx;
      }
    });

    return {
      predictedSentiment: artifact.labels[bestIdx] ?? artifact.labels[0],
      confidence: Math.max(0, bestProb),
      probabilities,
      processedText: stages.afterStemming,
      tokens: stages.tokens,
      sequence,
    };
  } finally {
    textTensor.dispose();
    aspectTensor?.dispose();
  }
}

export async function serializeTfModel(model: tf.LayersModel): Promise<SerializedTfModel> {
  let captured: SerializedTfModel | null = null;
  await model.save(
    tf.io.withSaveHandler(async (modelArtifacts) => {
      const rawWeightData = modelArtifacts.weightData;
      let weightBuffer: ArrayBuffer;
      if (Array.isArray(rawWeightData)) {
        const totalBytes = rawWeightData.reduce((sum, buf) => sum + buf.byteLength, 0);
        const merged = new Uint8Array(totalBytes);
        let offset = 0;
        for (const buf of rawWeightData) {
          merged.set(new Uint8Array(buf), offset);
          offset += buf.byteLength;
        }
        weightBuffer = merged.buffer;
      } else if (rawWeightData instanceof ArrayBuffer) {
        weightBuffer = rawWeightData.slice(0);
      } else {
        weightBuffer = new ArrayBuffer(0);
      }

      captured = {
        modelTopology: modelArtifacts.modelTopology ?? {},
        weightSpecs: (modelArtifacts.weightSpecs ?? []) as unknown[],
        weightData: weightBuffer,
      };

      return {
        modelArtifactsInfo: {
          dateSaved: new Date(),
          modelTopologyType: 'JSON',
        },
      };
    })
  );

  if (!captured) {
    throw new Error('Gagal mengekstrak bobot model LSTM.');
  }
  return captured;
}

export async function deserializeTfModel(
  serialized: SerializedTfModel
): Promise<tf.LayersModel> {
  await tf.ready();
  const modelArtifacts: tf.io.ModelArtifacts = {
    modelTopology: serialized.modelTopology as tf.io.ModelJSON['modelTopology'],
    weightSpecs: serialized.weightSpecs as tf.io.WeightsManifestEntry[],
    weightData: serialized.weightData,
  };
  return tf.loadLayersModel(tf.io.fromMemory(modelArtifacts));
}
