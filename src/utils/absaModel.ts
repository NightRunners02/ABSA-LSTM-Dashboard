import * as tf from '@tensorflow/tfjs';
import {
  BatchProgress,
  EpochMetric,
  LstmConfig,
  OptimizerName,
  PreparedTrainingPayload,
  PreprocessingConfig,
  TrainedModelArtifact,
} from '../types/absa';
import { buildEvaluationFromTypedArrays } from './metrics';
import { runPreprocessingPipeline } from './preprocessing';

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

function flatToTensors(
  seqFlat: Int32Array,
  aspectIds: Int32Array,
  labelIds: Int32Array,
  rows: number,
  maxSeqLen: number,
  numClasses: number,
  aspectConditioning: 'dual_embedding' | 'prefix_token'
): {
  inputs: tf.Tensor | tf.Tensor[];
  labels: tf.Tensor;
} {
  const textTensor = tf.tensor2d(seqFlat, [rows, maxSeqLen], 'int32');
  const yTensor = tf.tidy(() =>
    tf.oneHot(tf.tensor1d(labelIds, 'int32'), numClasses)
  );

  if (aspectConditioning === 'dual_embedding') {
    const aspectTensor = tf.tensor2d(aspectIds, [rows, 1], 'int32');
    return { inputs: [textTensor, aspectTensor], labels: yTensor };
  }

  return { inputs: textTensor, labels: yTensor };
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
  onPhaseChange?.('Menyiapkan backend TensorFlow.js...');
  try {
    await tf.ready();
  } catch {
    await tf.setBackend('cpu');
    await tf.ready();
  }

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

  onPhaseChange?.('Mengalokasikan tensor training & validasi...');
  await yieldToLoop();

  const trainTensors = flatToTensors(
    trainSeqFlat,
    trainAspectIds,
    trainLabelIds,
    trainSize,
    maxSeqLen,
    labels.length,
    config.aspectConditioning
  );
  const valTensors = flatToTensors(
    valSeqFlat,
    valAspectIds,
    valLabelIds,
    valSize,
    maxSeqLen,
    labels.length,
    config.aspectConditioning
  );

  onPhaseChange?.('Menginisialisasi arsitektur ABSA-LSTM...');
  let model = buildAbsaLstmModel(config, vocabSize, aspects.length, labels.length);

  const history: EpochMetric[] = [];
  const effectiveBatchSize = Math.min(config.batchSize, trainSize);
  const totalBatches = Math.max(1, Math.ceil(trainSize / effectiveBatchSize));
  let trainStart = performance.now();

  let bestEpoch: number | undefined;
  let bestValMetric: number | undefined;
  let earlyStoppedEpoch: number | undefined;

  onPhaseChange?.(`Melatih model LSTM (${trainSize.toLocaleString('id-ID')} data latih)...`);

  const runFit = async (targetModel: tf.LayersModel) => {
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

    const disposeBestWeights = () => {
      if (bestWeights) {
        for (let i = 0; i < bestWeights.length; i++) {
          if (!bestWeights[i].isDisposed) bestWeights[i].dispose();
        }
        bestWeights = null;
      }
    };

    try {
      await targetModel.fit(trainTensors.inputs, trainTensors.labels, {
        epochs: config.epochs,
        batchSize: effectiveBatchSize,
        shuffle: true,
        validationData: [valTensors.inputs, valTensors.labels],
        classWeight,
        callbacks: {
          onEpochBegin: async (epoch) => {
            currentEpoch = epoch + 1;
            await yieldToLoop();
          },
          onBatchEnd: async (batch, logs) => {
            if (cancelSignal?.cancelled) {
              targetModel.stopTraining = true;
              return;
            }
            const now = performance.now();
            if (now - lastFrameYield > 600) {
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

            if (config.earlyStopping) {
              const currentVal = monitorValAcc ? valAcc : valLoss;
              const improved = monitorValAcc
                ? currentVal > bestMetric + minDelta
                : currentVal < bestMetric - minDelta;

              if (improved) {
                bestMetric = currentVal;
                bestEpoch = epoch + 1;
                bestValMetric = currentVal;
                waitCount = 0;
                if (config.restoreBestWeights) {
                  disposeBestWeights();
                  bestWeights = targetModel.getWeights().map((w) => w.clone());
                }
              } else {
                waitCount++;
                onPhaseChange?.(
                  `Melatih LSTM · Stop Val patience ${waitCount}/${patience} (terbaik Epoch ${bestEpoch ?? 1})...`
                );
                if (waitCount >= patience) {
                  earlyStoppedEpoch = epoch + 1;
                  targetModel.stopTraining = true;
                  onPhaseChange?.(
                    `Stop Val terpicu di Epoch ${earlyStoppedEpoch} (metrik terbaik di Epoch ${bestEpoch ?? earlyStoppedEpoch}).`
                  );
                }
              }
            }

            if (cancelSignal?.cancelled) {
              targetModel.stopTraining = true;
            }
            await yieldToLoop();
          },
        },
      });

      if (config.earlyStopping && config.restoreBestWeights && bestWeights) {
        targetModel.setWeights(bestWeights);
      }
    } finally {
      disposeBestWeights();
    }
  };

  try {
    try {
      await runFit(model);
    } catch (fitErr) {
      const msg = fitErr instanceof Error ? fitErr.message : String(fitErr);
      const isWebglError =
        tf.getBackend() === 'webgl' && /webgl|shader|texture|context|gl/i.test(msg);

      if (!isWebglError) {
        model.dispose();
        throw fitErr;
      }

      model.dispose();
      history.length = 0;
      onPhaseChange?.('WebGL tidak didukung penuh, beralih ke backend CPU...');
      await tf.setBackend('cpu');
      await tf.ready();
      model = buildAbsaLstmModel(config, vocabSize, aspects.length, labels.length);
      trainStart = performance.now();
      await runFit(model);
    }

    const trainingDurationMs = performance.now() - trainStart;

    if (Array.isArray(trainTensors.inputs)) {
      trainTensors.inputs.forEach((t) => t.dispose());
    } else {
      trainTensors.inputs.dispose();
    }
    trainTensors.labels.dispose();
    if (Array.isArray(valTensors.inputs)) {
      valTensors.inputs.forEach((t) => t.dispose());
    } else {
      valTensors.inputs.dispose();
    }
    valTensors.labels.dispose();

    onPhaseChange?.(
      `Mengevaluasi model pada ${testSize.toLocaleString('id-ID')} data uji...`
    );
    await yieldToLoop();

    // Fast chunked prediction via flat Float32Array .data() -> compact TypedArrays
    const chunkSize = 4096;
    const numClasses = labels.length;
    const predLabelIds = new Uint8Array(testSize);
    const predConfidences = new Float32Array(testSize);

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

      const predTensor = model.predict(
        aspChunk ? [textChunk, aspChunk] : textChunk,
        { batchSize: Math.min(1024, count) }
      ) as tf.Tensor;
      const predData = (await predTensor.data()) as Float32Array;

      predTensor.dispose();
      textChunk.dispose();
      aspChunk?.dispose();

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

      onPhaseChange?.(
        `Mengevaluasi data uji (${end.toLocaleString('id-ID')} / ${testSize.toLocaleString('id-ID')})...`
      );
      await yieldToLoop();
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
      bestValMetric,
      evaluation,
    };

    return { model, artifact, predLabelIds, predConfidences };
  } catch (err) {
    if (Array.isArray(trainTensors.inputs)) {
      trainTensors.inputs.forEach((t) => {
        if (!t.isDisposed) t.dispose();
      });
    } else if (!trainTensors.inputs.isDisposed) {
      trainTensors.inputs.dispose();
    }
    if (!trainTensors.labels.isDisposed) trainTensors.labels.dispose();

    if (Array.isArray(valTensors.inputs)) {
      valTensors.inputs.forEach((t) => {
        if (!t.isDisposed) t.dispose();
      });
    } else if (!valTensors.inputs.isDisposed) {
      valTensors.inputs.dispose();
    }
    if (!valTensors.labels.isDisposed) valTensors.labels.dispose();

    throw err;
  }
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
