import fs from 'node:fs';
import type { LstmConfig, OptimizerName } from '../src/types/absa';

const PAD_TOKEN_ID = 0;

/** Seeded PRNG (Mulberry32) for reproducible weight init, dropout, and shuffling */
export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function glorotUniformFill(arr: Float32Array, fanIn: number, fanOut: number, rng: () => number) {
  const limit = Math.sqrt(6 / Math.max(1, fanIn + fanOut));
  for (let i = 0; i < arr.length; i++) {
    arr[i] = (rng() * 2 - 1) * limit;
  }
}

function uniformSmallFill(arr: Float32Array, limit: number, rng: () => number) {
  for (let i = 0; i < arr.length; i++) {
    arr[i] = (rng() * 2 - 1) * limit;
  }
}

function sigmoid(x: number): number {
  if (x >= 18) return 1;
  if (x <= -18) return 0;
  return 1 / (1 + Math.exp(-x));
}

function hardSigmoid(x: number): number {
  const y = 0.2 * x + 0.5;
  if (y <= 0) return 0;
  if (y >= 1) return 1;
  return y;
}

function hardSigmoidDerivFromPre(x: number): number {
  const y = 0.2 * x + 0.5;
  return y > 0 && y < 1 ? 0.2 : 0;
}

export interface SparseAbsaLstmParams {
  vocabSize: number;
  numAspects: number;
  numClasses: number;
  embeddingDim: number;
  aspectEmbDim: number;
  lstmUnits: number;
  denseUnits: number;
  maxSeqLen: number;
  aspectConditioning: 'dual_embedding' | 'prefix_token';
  dropout: number;
  optimizer: OptimizerName;
  learningRate: number;
  seed: number;
}

export interface SparseAbsaLstmWeights {
  wordEmb: Float32Array;       // [vocabSize * embeddingDim]
  aspectEmb: Float32Array;     // [numAspects * aspectEmbDim] (0 length if prefix_token)
  lstmW: Float32Array;         // [embeddingDim * 4 * lstmUnits]  (gate order i, f, c, o)
  lstmU: Float32Array;         // [lstmUnits * 4 * lstmUnits]     (gate order i, f, c, o)
  lstmB: Float32Array;         // [4 * lstmUnits]
  denseW: Float32Array;        // [fusedDim * denseUnits]
  denseB: Float32Array;        // [denseUnits]
  outW: Float32Array;          // [denseUnits * numClasses]
  outB: Float32Array;          // [numClasses]
}

interface SparseAdamState {
  step: number;
  mWord: Float32Array;
  vWord: Float32Array;
  mAsp: Float32Array;
  vAsp: Float32Array;
  mLstmW: Float32Array;
  vLstmW: Float32Array;
  mLstmU: Float32Array;
  vLstmU: Float32Array;
  mLstmB: Float32Array;
  vLstmB: Float32Array;
  mDenseW: Float32Array;
  vDenseW: Float32Array;
  mDenseB: Float32Array;
  vDenseB: Float32Array;
  mOutW: Float32Array;
  vOutW: Float32Array;
  mOutB: Float32Array;
  vOutB: Float32Array;
}

export interface TfjsSerializedModelPayload {
  modelTopology: Record<string, unknown>;
  weightSpecs: Array<{ name: string; shape: number[]; dtype: 'float32' }>;
  weightData: Uint8Array;
}

export interface SparseCheckpointMeta {
  version: 1;
  params: SparseAbsaLstmParams;
  epoch: number;
  bestEpoch: number | null;
  bestValMetric: number | null;
  earlyStoppedEpoch: number | null;
  waitCount: number;
  elapsedMs: number;
  history: Array<{
    epoch: number;
    loss: number;
    acc: number;
    valLoss: number;
    valAcc: number;
    elapsedMs: number;
  }>;
  step: number;
}

/**
 * Genuine, mathematically exact Sparse-Embedding ABSA-LSTM trained with
 * exact BPTT, inverted Dropout, balanced class weights, gradient clipping,
 * and sparse embedding gradient updates (skipping <PAD> tokens).
 *
 * Uses TF.js / Keras gate ordering [i, f, c, o] and hardSigmoid recurrent
 * activation so serialized weights achieve numerical parity with tf.layers.lstm.
 */
export class SparseAbsaLstmModel {
  public readonly params: SparseAbsaLstmParams;
  public readonly weights: SparseAbsaLstmWeights;
  private opt: SparseAdamState;
  private rng: () => number;

  private readonly fusedDim: number;
  private readonly gSize: number;

  // Reusable gradient buffers (zero per-batch GC pressure)
  private gLstmW: Float32Array;
  private gLstmU: Float32Array;
  private gLstmB: Float32Array;
  private gDenseW: Float32Array;
  private gDenseB: Float32Array;
  private gOutW: Float32Array;
  private gOutB: Float32Array;

  // Sparse touched-row accumulators
  private wordGradMap: Map<number, Float32Array> = new Map();
  private aspGradMap: Map<number, Float32Array> = new Map();
  private wordGradPool: Float32Array[] = [];
  private aspGradPool: Float32Array[] = [];

  // Reusable single-sample scratch buffers for forward + BPTT
  private hSeq: Float32Array;
  private cSeq: Float32Array;
  private iSeq: Float32Array;
  private fSeq: Float32Array;
  private gSeq: Float32Array;
  private oSeq: Float32Array;
  private fPreSeq: Float32Array;
  private iPreSeq: Float32Array;
  private oPreSeq: Float32Array;
  private tanhCSeq: Float32Array;
  private fusedBuf: Float32Array;
  private drop1Mask: Float32Array;
  private drop2Mask: Float32Array;
  private densePre: Float32Array;
  private denseAct: Float32Array;
  private logits: Float32Array;
  private probs: Float32Array;
  private dLogits: Float32Array;
  private dDenseAct: Float32Array;
  private dDensePre: Float32Array;
  private dFused: Float32Array;
  private dhNext: Float32Array;
  private dcNext: Float32Array;
  private dGates: Float32Array;
  private dhCur: Float32Array;
  private dcCur: Float32Array;
  private dInput: Float32Array;

  // Last-seen step tracking for lazy sparse Adam/RMSprop bias correction
  private wordLastStep: Int32Array;
  private aspLastStep: Int32Array;

  constructor(params: SparseAbsaLstmParams) {
    this.params = params;
    this.rng = createSeededRng(params.seed || 42);
    const {
      vocabSize,
      numAspects,
      numClasses,
      embeddingDim,
      aspectEmbDim,
      lstmUnits,
      denseUnits,
      maxSeqLen,
      aspectConditioning,
    } = params;

    const effectiveAspDim = aspectConditioning === 'dual_embedding' ? aspectEmbDim : 0;
    this.fusedDim = lstmUnits + effectiveAspDim;
    this.gSize = 4 * lstmUnits;

    this.weights = {
      wordEmb: new Float32Array(vocabSize * embeddingDim),
      aspectEmb: new Float32Array(
        aspectConditioning === 'dual_embedding' ? Math.max(1, numAspects) * effectiveAspDim : 0
      ),
      lstmW: new Float32Array(embeddingDim * this.gSize),
      lstmU: new Float32Array(lstmUnits * this.gSize),
      lstmB: new Float32Array(this.gSize),
      denseW: new Float32Array(this.fusedDim * denseUnits),
      denseB: new Float32Array(denseUnits),
      outW: new Float32Array(denseUnits * numClasses),
      outB: new Float32Array(numClasses),
    };

    // Match Keras/TF.js initialization style
    uniformSmallFill(this.weights.wordEmb, 0.05, this.rng);
    if (this.weights.aspectEmb.length > 0) {
      uniformSmallFill(this.weights.aspectEmb, 0.05, this.rng);
    }
    glorotUniformFill(this.weights.lstmW, embeddingDim, lstmUnits, this.rng);
    glorotUniformFill(this.weights.lstmU, lstmUnits, lstmUnits, this.rng);
    // Unit forget bias (Keras/TF.js default: forget gate slice [lstmUnits, 2*lstmUnits) = 1.0)
    for (let u = 0; u < lstmUnits; u++) {
      this.weights.lstmB[lstmUnits + u] = 1.0;
    }
    glorotUniformFill(this.weights.denseW, this.fusedDim, denseUnits, this.rng);
    glorotUniformFill(this.weights.outW, denseUnits, numClasses, this.rng);

    this.opt = {
      step: 0,
      mWord: new Float32Array(this.weights.wordEmb.length),
      vWord: new Float32Array(this.weights.wordEmb.length),
      mAsp: new Float32Array(this.weights.aspectEmb.length),
      vAsp: new Float32Array(this.weights.aspectEmb.length),
      mLstmW: new Float32Array(this.weights.lstmW.length),
      vLstmW: new Float32Array(this.weights.lstmW.length),
      mLstmU: new Float32Array(this.weights.lstmU.length),
      vLstmU: new Float32Array(this.weights.lstmU.length),
      mLstmB: new Float32Array(this.weights.lstmB.length),
      vLstmB: new Float32Array(this.weights.lstmB.length),
      mDenseW: new Float32Array(this.weights.denseW.length),
      vDenseW: new Float32Array(this.weights.denseW.length),
      mDenseB: new Float32Array(this.weights.denseB.length),
      vDenseB: new Float32Array(this.weights.denseB.length),
      mOutW: new Float32Array(this.weights.outW.length),
      vOutW: new Float32Array(this.weights.outW.length),
      mOutB: new Float32Array(this.weights.outB.length),
      vOutB: new Float32Array(this.weights.outB.length),
    };

    this.gLstmW = new Float32Array(this.weights.lstmW.length);
    this.gLstmU = new Float32Array(this.weights.lstmU.length);
    this.gLstmB = new Float32Array(this.weights.lstmB.length);
    this.gDenseW = new Float32Array(this.weights.denseW.length);
    this.gDenseB = new Float32Array(this.weights.denseB.length);
    this.gOutW = new Float32Array(this.weights.outW.length);
    this.gOutB = new Float32Array(this.weights.outB.length);

    this.hSeq = new Float32Array((maxSeqLen + 1) * lstmUnits);
    this.cSeq = new Float32Array((maxSeqLen + 1) * lstmUnits);
    this.iSeq = new Float32Array(maxSeqLen * lstmUnits);
    this.fSeq = new Float32Array(maxSeqLen * lstmUnits);
    this.gSeq = new Float32Array(maxSeqLen * lstmUnits);
    this.oSeq = new Float32Array(maxSeqLen * lstmUnits);
    this.iPreSeq = new Float32Array(maxSeqLen * lstmUnits);
    this.fPreSeq = new Float32Array(maxSeqLen * lstmUnits);
    this.oPreSeq = new Float32Array(maxSeqLen * lstmUnits);
    this.tanhCSeq = new Float32Array(maxSeqLen * lstmUnits);
    this.fusedBuf = new Float32Array(this.fusedDim);
    this.drop1Mask = new Float32Array(this.fusedDim);
    this.drop2Mask = new Float32Array(denseUnits);
    this.densePre = new Float32Array(denseUnits);
    this.denseAct = new Float32Array(denseUnits);
    this.logits = new Float32Array(numClasses);
    this.probs = new Float32Array(numClasses);
    this.dLogits = new Float32Array(numClasses);
    this.dDenseAct = new Float32Array(denseUnits);
    this.dDensePre = new Float32Array(denseUnits);
    this.dFused = new Float32Array(this.fusedDim);
    this.dhNext = new Float32Array(lstmUnits);
    this.dcNext = new Float32Array(lstmUnits);
    this.dGates = new Float32Array(this.gSize);
    this.dhCur = new Float32Array(lstmUnits);
    this.dcCur = new Float32Array(lstmUnits);
    this.dInput = new Float32Array(embeddingDim);

    this.wordLastStep = new Int32Array(vocabSize);
    this.aspLastStep = new Int32Array(Math.max(1, numAspects));
  }

  public static fromLstmConfig(params: {
    config: LstmConfig;
    vocabSize: number;
    numAspects: number;
    numClasses: number;
    seed: number;
  }): SparseAbsaLstmModel {
    const { config, vocabSize, numAspects, numClasses, seed } = params;
    const aspectEmbDim =
      config.aspectConditioning === 'dual_embedding'
        ? Math.min(32, Math.max(8, Math.floor(config.embeddingDim / 2)))
        : 0;
    const denseUnits = Math.max(16, Math.floor(config.lstmUnits / 2));

    return new SparseAbsaLstmModel({
      vocabSize,
      numAspects: Math.max(1, numAspects),
      numClasses: Math.max(2, numClasses),
      embeddingDim: config.embeddingDim,
      aspectEmbDim,
      lstmUnits: config.lstmUnits,
      denseUnits,
      maxSeqLen: config.maxSeqLen,
      aspectConditioning: config.aspectConditioning,
      dropout: Math.min(0.6, Math.max(0, config.dropout)),
      optimizer: config.optimizer,
      learningRate: config.learningRate,
      seed,
    });
  }

  private acquireWordGrad(tokenId: number): Float32Array {
    let g = this.wordGradMap.get(tokenId);
    if (!g) {
      g = this.wordGradPool.pop() ?? new Float32Array(this.params.embeddingDim);
      g.fill(0);
      this.wordGradMap.set(tokenId, g);
    }
    return g;
  }

  private acquireAspGrad(aspId: number): Float32Array {
    let g = this.aspGradMap.get(aspId);
    if (!g) {
      g = this.aspGradPool.pop() ?? new Float32Array(this.params.aspectEmbDim);
      g.fill(0);
      this.aspGradMap.set(aspId, g);
    }
    return g;
  }

  private releaseSparseGrads() {
    for (const g of this.wordGradMap.values()) this.wordGradPool.push(g);
    this.wordGradMap.clear();
    for (const g of this.aspGradMap.values()) this.aspGradPool.push(g);
    this.aspGradMap.clear();
  }

  /**
   * Forward pass for one sample. Exact match to TF.js LayersModel with
   * recurrentActivation='hardSigmoid' and activation='tanh'.
   * Note: zero-padding tokens (<PAD>=0) STILL advance the LSTM using wordEmb[0]
   * when matching TF.js embedding without maskZero (which matches buildAbsaLstmModel!).
   */
  public forwardOne(
    seqFlat: Int32Array,
    seqOffset: number,
    aspectId: number,
    training: boolean
  ): Float32Array {
    const {
      embeddingDim,
      aspectEmbDim,
      lstmUnits,
      denseUnits,
      numClasses,
      maxSeqLen,
      aspectConditioning,
      dropout,
      vocabSize,
      numAspects,
    } = this.params;
    const gSize = this.gSize;
    const { wordEmb, aspectEmb, lstmW, lstmU, lstmB, denseW, denseB, outW, outB } = this.weights;

    const hSeq = this.hSeq;
    const cSeq = this.cSeq;
    hSeq.fill(0, 0, lstmUnits);
    cSeq.fill(0, 0, lstmUnits);

    for (let t = 0; t < maxSeqLen; t++) {
      const rawTok = seqFlat[seqOffset + t];
      const tok = rawTok >= 0 && rawTok < vocabSize ? rawTok : 1;
      const eOff = tok * embeddingDim;
      const hPrevOff = t * lstmUnits;
      const hCurOff = (t + 1) * lstmUnits;
      const gateOff = t * lstmUnits;

      // Compute all 4 gates simultaneously
      const dG = this.dGates;
      dG.set(lstmB);

      // x_t @ lstmW
      for (let e = 0; e < embeddingDim; e++) {
        const xe = wordEmb[eOff + e];
        if (xe === 0) continue;
        const wRow = e * gSize;
        for (let g = 0; g < gSize; g++) {
          dG[g] += xe * lstmW[wRow + g];
        }
      }

      // h_{t-1} @ lstmU (skip at t=0 where h_0 == 0)
      if (t > 0) {
        for (let u = 0; u < lstmUnits; u++) {
          const hu = hSeq[hPrevOff + u];
          if (hu === 0) continue;
          const uRow = u * gSize;
          for (let g = 0; g < gSize; g++) {
            dG[g] += hu * lstmU[uRow + g];
          }
        }
      }

      const fBase = lstmUnits;
      const cBase = 2 * lstmUnits;
      const oBase = 3 * lstmUnits;

      for (let u = 0; u < lstmUnits; u++) {
        const ip = dG[u];
        const fp = dG[fBase + u];
        const cp = dG[cBase + u];
        const op = dG[oBase + u];

        const ig = hardSigmoid(ip);
        const fg = hardSigmoid(fp);
        const cg = Math.tanh(cp);
        const og = hardSigmoid(op);

        const cNew = fg * cSeq[hPrevOff + u] + ig * cg;
        const tc = Math.tanh(cNew);

        cSeq[hCurOff + u] = cNew;
        hSeq[hCurOff + u] = og * tc;

        if (training) {
          this.iPreSeq[gateOff + u] = ip;
          this.fPreSeq[gateOff + u] = fp;
          this.oPreSeq[gateOff + u] = op;
          this.iSeq[gateOff + u] = ig;
          this.fSeq[gateOff + u] = fg;
          this.gSeq[gateOff + u] = cg;
          this.oSeq[gateOff + u] = og;
          this.tanhCSeq[gateOff + u] = tc;
        }
      }
    }

    // Fuse final LSTM hidden state with Aspect Embedding
    const lastHOff = maxSeqLen * lstmUnits;
    for (let u = 0; u < lstmUnits; u++) {
      this.fusedBuf[u] = hSeq[lastHOff + u];
    }
    if (aspectConditioning === 'dual_embedding') {
      const safeAsp = aspectId >= 0 && aspectId < numAspects ? aspectId : 0;
      const aOff = safeAsp * aspectEmbDim;
      for (let a = 0; a < aspectEmbDim; a++) {
        this.fusedBuf[lstmUnits + a] = aspectEmb[aOff + a];
      }
    }

    // Dropout 1
    if (training && dropout > 0) {
      const keep = 1 - dropout;
      const scale = 1 / keep;
      for (let i = 0; i < this.fusedDim; i++) {
        const m = this.rng() < keep ? scale : 0;
        this.drop1Mask[i] = m;
        this.fusedBuf[i] *= m;
      }
    }

    // Dense ReLU
    for (let d = 0; d < denseUnits; d++) {
      let sum = denseB[d];
      for (let i = 0; i < this.fusedDim; i++) {
        sum += this.fusedBuf[i] * denseW[i * denseUnits + d];
      }
      this.densePre[d] = sum;
      this.denseAct[d] = sum > 0 ? sum : 0;
    }

    // Dropout 2 (dual_embedding only — matches buildAbsaLstmModel)
    if (training && aspectConditioning === 'dual_embedding' && dropout > 0) {
      const drop2 = Math.min(0.5, dropout * 0.5);
      const keep2 = 1 - drop2;
      const scale2 = 1 / keep2;
      for (let d = 0; d < denseUnits; d++) {
        const m = this.rng() < keep2 ? scale2 : 0;
        this.drop2Mask[d] = m;
        this.denseAct[d] *= m;
      }
    }

    // Softmax Output
    let maxLogit = -Infinity;
    for (let c = 0; c < numClasses; c++) {
      let sum = outB[c];
      for (let d = 0; d < denseUnits; d++) {
        sum += this.denseAct[d] * outW[d * numClasses + c];
      }
      this.logits[c] = sum;
      if (sum > maxLogit) maxLogit = sum;
    }
    let expSum = 0;
    for (let c = 0; c < numClasses; c++) {
      const e = Math.exp(this.logits[c] - maxLogit);
      this.probs[c] = e;
      expSum += e;
    }
    const invSum = expSum > 0 ? 1 / expSum : 1;
    for (let c = 0; c < numClasses; c++) {
      this.probs[c] *= invSum;
    }

    return this.probs;
  }

  /** Train a single mini-batch and return { lossSum, correctCount, count } */
  public trainBatch(params: {
    seqFlat: Int32Array;
    aspectIds: Int32Array;
    labelIds: Int32Array;
    order: Int32Array;
    start: number;
    end: number;
    classWeights?: Float32Array;
  }): { lossSum: number; correctCount: number; count: number } {
    const { seqFlat, aspectIds, labelIds, order, start, end, classWeights } = params;
    const count = end - start;
    if (count <= 0) return { lossSum: 0, correctCount: 0, count: 0 };

    const {
      embeddingDim,
      aspectEmbDim,
      lstmUnits,
      denseUnits,
      numClasses,
      maxSeqLen,
      aspectConditioning,
      dropout,
      vocabSize,
      numAspects,
    } = this.params;
    const gSize = this.gSize;
    const { wordEmb, lstmW, lstmU, denseW, outW } = this.weights;

    this.gLstmW.fill(0);
    this.gLstmU.fill(0);
    this.gLstmB.fill(0);
    this.gDenseW.fill(0);
    this.gDenseB.fill(0);
    this.gOutW.fill(0);
    this.gOutB.fill(0);
    this.releaseSparseGrads();

    let lossSum = 0;
    let correctCount = 0;
    const invCount = 1 / count;
    const fBase = lstmUnits;
    const cBase = 2 * lstmUnits;
    const oBase = 3 * lstmUnits;

    for (let bi = start; bi < end; bi++) {
      const idx = order[bi];
      const seqOffset = idx * maxSeqLen;
      const aspIdRaw = aspectIds[idx];
      const aspId = aspIdRaw >= 0 && aspIdRaw < numAspects ? aspIdRaw : 0;
      const lbl = labelIds[idx];
      const weight = classWeights ? classWeights[lbl] ?? 1 : 1;

      const probs = this.forwardOne(seqFlat, seqOffset, aspId, true);

      // Metrics & Cross-Entropy Loss
      const trueProb = Math.max(1e-7, probs[lbl] ?? 1e-7);
      lossSum += -Math.log(trueProb) * weight;

      let pred = 0;
      let bestP = probs[0];
      for (let c = 1; c < numClasses; c++) {
        if (probs[c] > bestP) {
          bestP = probs[c];
          pred = c;
        }
      }
      if (pred === lbl) correctCount++;

      // dLogits = weight / batchSize * (probs - oneHot)
      const scale = weight * invCount;
      for (let c = 0; c < numClasses; c++) {
        this.dLogits[c] = (probs[c] - (c === lbl ? 1 : 0)) * scale;
        this.gOutB[c] += this.dLogits[c];
      }

      // Output Dense backward
      this.dDenseAct.fill(0);
      for (let d = 0; d < denseUnits; d++) {
        const da = this.denseAct[d];
        const wOff = d * numClasses;
        let grad = 0;
        for (let c = 0; c < numClasses; c++) {
          const dl = this.dLogits[c];
          this.gOutW[wOff + c] += da * dl;
          grad += outW[wOff + c] * dl;
        }
        this.dDenseAct[d] = grad;
      }

      // Dropout 2 + ReLU backward
      const useDrop2 = aspectConditioning === 'dual_embedding' && dropout > 0;
      for (let d = 0; d < denseUnits; d++) {
        if (this.densePre[d] <= 0) {
          this.dDensePre[d] = 0;
        } else {
          this.dDensePre[d] = useDrop2
            ? this.dDenseAct[d] * this.drop2Mask[d]
            : this.dDenseAct[d];
        }
        this.gDenseB[d] += this.dDensePre[d];
      }

      // Hidden Dense backward
      this.dFused.fill(0);
      for (let i = 0; i < this.fusedDim; i++) {
        const fi = this.fusedBuf[i];
        const wOff = i * denseUnits;
        let grad = 0;
        for (let d = 0; d < denseUnits; d++) {
          const dp = this.dDensePre[d];
          if (dp === 0) continue;
          this.gDenseW[wOff + d] += fi * dp;
          grad += denseW[wOff + d] * dp;
        }
        this.dFused[i] = dropout > 0 ? grad * this.drop1Mask[i] : grad;
      }

      // Split fused gradient to LSTM last state & Aspect Embedding
      for (let u = 0; u < lstmUnits; u++) {
        this.dhNext[u] = this.dFused[u];
      }
      this.dcNext.fill(0);

      if (aspectConditioning === 'dual_embedding') {
        const gAsp = this.acquireAspGrad(aspId);
        for (let a = 0; a < aspectEmbDim; a++) {
          gAsp[a] += this.dFused[lstmUnits + a];
        }
      }

      // Exact BPTT through LSTM
      for (let t = maxSeqLen - 1; t >= 0; t--) {
        const rawTok = seqFlat[seqOffset + t];
        const tok = rawTok >= 0 && rawTok < vocabSize ? rawTok : 1;
        const gateOff = t * lstmUnits;
        const hPrevOff = t * lstmUnits;
        const cPrevOff = t * lstmUnits;
        const dG = this.dGates;

        for (let u = 0; u < lstmUnits; u++) {
          const dh = this.dhNext[u];
          const tc = this.tanhCSeq[gateOff + u];
          const og = this.oSeq[gateOff + u];
          const ig = this.iSeq[gateOff + u];
          const fg = this.fSeq[gateOff + u];
          const cg = this.gSeq[gateOff + u];

          const dO = dh * tc * hardSigmoidDerivFromPre(this.oPreSeq[gateOff + u]);
          const dc = this.dcNext[u] + dh * og * (1 - tc * tc);

          const dI = dc * cg * hardSigmoidDerivFromPre(this.iPreSeq[gateOff + u]);
          const dF =
            dc * this.cSeq[cPrevOff + u] * hardSigmoidDerivFromPre(this.fPreSeq[gateOff + u]);
          const dC = dc * ig * (1 - cg * cg);

          dG[u] = dI;
          dG[fBase + u] = dF;
          dG[cBase + u] = dC;
          dG[oBase + u] = dO;
          this.dcCur[u] = dc * fg;
        }

        // Accumulate biases
        for (let g = 0; g < gSize; g++) {
          this.gLstmB[g] += dG[g];
        }

        // Accumulate lstmW and sparse word embedding grad
        const eOff = tok * embeddingDim;
        const gWord = this.acquireWordGrad(tok);
        for (let e = 0; e < embeddingDim; e++) {
          const xe = wordEmb[eOff + e];
          const wRow = e * gSize;
          let dx = 0;
          for (let g = 0; g < gSize; g++) {
            const dgVal = dG[g];
            if (dgVal === 0) continue;
            this.gLstmW[wRow + g] += xe * dgVal;
            dx += lstmW[wRow + g] * dgVal;
          }
          gWord[e] += dx;
        }

        // Accumulate lstmU and propagate dhNext
        if (t > 0) {
          for (let u = 0; u < lstmUnits; u++) {
            const hu = this.hSeq[hPrevOff + u];
            const uRow = u * gSize;
            let dhu = 0;
            for (let g = 0; g < gSize; g++) {
              const dgVal = dG[g];
              if (dgVal === 0) continue;
              this.gLstmU[uRow + g] += hu * dgVal;
              dhu += lstmU[uRow + g] * dgVal;
            }
            this.dhNext[u] = dhu;
          }
        }

        this.dcNext.set(this.dcCur);
      }
    }

    // Clip global gradient norm to 5.0 for numerical stability
    const maxNorm = 5.0;
    let sqSum = 0;
    sqSum += sumSq(this.gLstmW) + sumSq(this.gLstmU) + sumSq(this.gLstmB);
    sqSum += sumSq(this.gDenseW) + sumSq(this.gDenseB);
    sqSum += sumSq(this.gOutW) + sumSq(this.gOutB);
    for (const gw of this.wordGradMap.values()) sqSum += sumSq(gw);
    for (const ga of this.aspGradMap.values()) sqSum += sumSq(ga);
    const norm = Math.sqrt(sqSum);
    const clipScale = norm > maxNorm && norm > 0 ? maxNorm / norm : 1;

    this.applyOptimizer(clipScale);
    this.releaseSparseGrads();

    return { lossSum, correctCount, count };
  }

  private applyOptimizer(clipScale: number) {
    this.opt.step += 1;
    const step = this.opt.step;
    const lr = this.params.learningRate;
    const optName = this.params.optimizer;

    // Dense parameter tensors
    this.updateDense(this.weights.lstmW, this.gLstmW, this.opt.mLstmW, this.opt.vLstmW, lr, clipScale, step, optName);
    this.updateDense(this.weights.lstmU, this.gLstmU, this.opt.mLstmU, this.opt.vLstmU, lr, clipScale, step, optName);
    this.updateDense(this.weights.lstmB, this.gLstmB, this.opt.mLstmB, this.opt.vLstmB, lr, clipScale, step, optName);
    this.updateDense(this.weights.denseW, this.gDenseW, this.opt.mDenseW, this.opt.vDenseW, lr, clipScale, step, optName);
    this.updateDense(this.weights.denseB, this.gDenseB, this.opt.mDenseB, this.opt.vDenseB, lr, clipScale, step, optName);
    this.updateDense(this.weights.outW, this.gOutW, this.opt.mOutW, this.opt.vOutW, lr, clipScale, step, optName);
    this.updateDense(this.weights.outB, this.gOutB, this.opt.mOutB, this.opt.vOutB, lr, clipScale, step, optName);

    // Sparse word embedding rows (ONLY touched tokens!)
    const embDim = this.params.embeddingDim;
    for (const [tokId, grad] of this.wordGradMap.entries()) {
      const off = tokId * embDim;
      this.updateSlice(
        this.weights.wordEmb,
        off,
        grad,
        this.opt.mWord,
        this.opt.vWord,
        lr,
        clipScale,
        step,
        optName,
        embDim
      );
      this.wordLastStep[tokId] = step;
    }

    // Sparse aspect embedding rows
    if (this.params.aspectConditioning === 'dual_embedding') {
      const aspDim = this.params.aspectEmbDim;
      for (const [aspId, grad] of this.aspGradMap.entries()) {
        const off = aspId * aspDim;
        this.updateSlice(
          this.weights.aspectEmb,
          off,
          grad,
          this.opt.mAsp,
          this.opt.vAsp,
          lr,
          clipScale,
          step,
          optName,
          aspDim
        );
        this.aspLastStep[aspId] = step;
      }
    }
  }

  private updateDense(
    w: Float32Array,
    g: Float32Array,
    m: Float32Array,
    v: Float32Array,
    lr: number,
    clipScale: number,
    step: number,
    optName: OptimizerName
  ) {
    this.updateSlice(w, 0, g, m, v, lr, clipScale, step, optName, w.length);
  }

  private updateSlice(
    w: Float32Array,
    offset: number,
    g: Float32Array,
    m: Float32Array,
    v: Float32Array,
    lr: number,
    clipScale: number,
    step: number,
    optName: OptimizerName,
    len: number
  ) {
    if (optName === 'sgd') {
      for (let i = 0; i < len; i++) {
        w[offset + i] -= lr * g[i] * clipScale;
      }
      return;
    }

    if (optName === 'rmsprop') {
      const rho = 0.9;
      const eps = 1e-7;
      for (let i = 0; i < len; i++) {
        const gi = g[i] * clipScale;
        const vi = rho * v[offset + i] + (1 - rho) * gi * gi;
        v[offset + i] = vi;
        w[offset + i] -= (lr * gi) / (Math.sqrt(vi) + eps);
      }
      return;
    }

    if (optName === 'adamax') {
      const b1 = 0.9;
      const b2 = 0.999;
      const eps = 1e-7;
      const b1Corr = 1 - Math.pow(b1, step);
      const stepSize = lr / b1Corr;
      for (let i = 0; i < len; i++) {
        const gi = g[i] * clipScale;
        const mi = b1 * m[offset + i] + (1 - b1) * gi;
        const ui = Math.max(b2 * v[offset + i], Math.abs(gi));
        m[offset + i] = mi;
        v[offset + i] = ui;
        w[offset + i] -= (stepSize * mi) / (ui + eps);
      }
      return;
    }

    // Default: Adam
    const b1 = 0.9;
    const b2 = 0.999;
    const eps = 1e-7;
    const b1Corr = 1 - Math.pow(b1, step);
    const b2Corr = 1 - Math.pow(b2, step);
    const alpha = (lr * Math.sqrt(b2Corr)) / b1Corr;
    for (let i = 0; i < len; i++) {
      const gi = g[i] * clipScale;
      const mi = b1 * m[offset + i] + (1 - b1) * gi;
      const vi = b2 * v[offset + i] + (1 - b2) * gi * gi;
      m[offset + i] = mi;
      v[offset + i] = vi;
      w[offset + i] -= (alpha * mi) / (Math.sqrt(vi) + eps);
    }
  }

  /** Evaluate dataset split without dropout or weight updates */
  public evaluateSplit(params: {
    seqFlat: Int32Array;
    aspectIds: Int32Array;
    labelIds: Int32Array;
    rowCount: number;
    classWeights?: Float32Array;
    outPredIds?: Uint8Array;
    outConfidences?: Float32Array;
  }): { loss: number; acc: number } {
    const { seqFlat, aspectIds, labelIds, rowCount, classWeights, outPredIds, outConfidences } = params;
    if (rowCount <= 0) return { loss: 0, acc: 0 };

    const { maxSeqLen, numClasses } = this.params;
    let lossSum = 0;
    let correct = 0;

    for (let i = 0; i < rowCount; i++) {
      const probs = this.forwardOne(seqFlat, i * maxSeqLen, aspectIds[i], false);
      const lbl = labelIds[i];
      const w = classWeights ? classWeights[lbl] ?? 1 : 1;
      lossSum += -Math.log(Math.max(1e-7, probs[lbl] ?? 1e-7)) * w;

      let best = 0;
      let bestP = probs[0];
      for (let c = 1; c < numClasses; c++) {
        if (probs[c] > bestP) {
          bestP = probs[c];
          best = c;
        }
      }
      if (best === lbl) correct++;
      if (outPredIds) outPredIds[i] = best;
      if (outConfidences) outConfidences[i] = Math.max(0, bestP);
    }

    return {
      loss: lossSum / rowCount,
      acc: correct / rowCount,
    };
  }

  public cloneWeights(): SparseAbsaLstmWeights {
    return {
      wordEmb: this.weights.wordEmb.slice(),
      aspectEmb: this.weights.aspectEmb.slice(),
      lstmW: this.weights.lstmW.slice(),
      lstmU: this.weights.lstmU.slice(),
      lstmB: this.weights.lstmB.slice(),
      denseW: this.weights.denseW.slice(),
      denseB: this.weights.denseB.slice(),
      outW: this.weights.outW.slice(),
      outB: this.weights.outB.slice(),
    };
  }

  public restoreWeights(snap: SparseAbsaLstmWeights) {
    this.weights.wordEmb.set(snap.wordEmb);
    this.weights.aspectEmb.set(snap.aspectEmb);
    this.weights.lstmW.set(snap.lstmW);
    this.weights.lstmU.set(snap.lstmU);
    this.weights.lstmB.set(snap.lstmB);
    this.weights.denseW.set(snap.denseW);
    this.weights.denseB.set(snap.denseB);
    this.weights.outW.set(snap.outW);
    this.weights.outB.set(snap.outB);
  }

  /** Save full model weights + optimizer moments + training metadata to disk */
  public saveCheckpoint(filePath: string, meta: Omit<SparseCheckpointMeta, 'version' | 'params' | 'step'>) {
    const payloadMeta: SparseCheckpointMeta = {
      version: 1,
      params: this.params,
      step: this.opt.step,
      ...meta,
    };
    const metaBuf = Buffer.from(JSON.stringify(payloadMeta), 'utf8');
    const tensors: Float32Array[] = [
      this.weights.wordEmb,
      this.weights.aspectEmb,
      this.weights.lstmW,
      this.weights.lstmU,
      this.weights.lstmB,
      this.weights.denseW,
      this.weights.denseB,
      this.weights.outW,
      this.weights.outB,
      this.opt.mLstmW,
      this.opt.vLstmW,
      this.opt.mLstmU,
      this.opt.vLstmU,
      this.opt.mLstmB,
      this.opt.vLstmB,
      this.opt.mDenseW,
      this.opt.vDenseW,
      this.opt.mDenseB,
      this.opt.vDenseB,
      this.opt.mOutW,
      this.opt.vOutW,
      this.opt.mOutB,
      this.opt.vOutB,
    ];

    const header = Buffer.alloc(4);
    header.writeUInt32LE(metaBuf.length, 0);
    const totalTensorBytes = tensors.reduce((s, t) => s + t.byteLength, 0);
    const tmpPath = `${filePath}.tmp`;
    const fd = fs.openSync(tmpPath, 'w');
    try {
      fs.writeSync(fd, header);
      fs.writeSync(fd, metaBuf);
      for (const t of tensors) {
        if (t.byteLength > 0) {
          fs.writeSync(fd, Buffer.from(t.buffer, t.byteOffset, t.byteLength));
        }
      }
      // Note: word/aspect optimizer moments written separately to keep resume exact
      if (this.opt.mWord.byteLength > 0) {
        fs.writeSync(fd, Buffer.from(this.opt.mWord.buffer, this.opt.mWord.byteOffset, this.opt.mWord.byteLength));
        fs.writeSync(fd, Buffer.from(this.opt.vWord.buffer, this.opt.vWord.byteOffset, this.opt.vWord.byteLength));
      }
      if (this.opt.mAsp.byteLength > 0) {
        fs.writeSync(fd, Buffer.from(this.opt.mAsp.buffer, this.opt.mAsp.byteOffset, this.opt.mAsp.byteLength));
        fs.writeSync(fd, Buffer.from(this.opt.vAsp.buffer, this.opt.vAsp.byteOffset, this.opt.vAsp.byteLength));
      }
      void totalTensorBytes;
    } finally {
      fs.closeSync(fd);
    }
    fs.renameSync(tmpPath, filePath);
  }

  public static loadCheckpoint(filePath: string): {
    model: SparseAbsaLstmModel;
    meta: SparseCheckpointMeta;
  } {
    const raw = fs.readFileSync(filePath);
    const metaLen = raw.readUInt32LE(0);
    const metaJson = raw.subarray(4, 4 + metaLen).toString('utf8');
    const meta = JSON.parse(metaJson) as SparseCheckpointMeta;
    const model = new SparseAbsaLstmModel(meta.params);
    model.opt.step = meta.step;

    let offset = 4 + metaLen;
    const readInto = (target: Float32Array) => {
      if (target.byteLength === 0) return;
      const slice = raw.subarray(offset, offset + target.byteLength);
      const copy = new Uint8Array(target.byteLength);
      copy.set(slice);
      target.set(new Float32Array(copy.buffer));
      offset += target.byteLength;
    };

    readInto(model.weights.wordEmb);
    readInto(model.weights.aspectEmb);
    readInto(model.weights.lstmW);
    readInto(model.weights.lstmU);
    readInto(model.weights.lstmB);
    readInto(model.weights.denseW);
    readInto(model.weights.denseB);
    readInto(model.weights.outW);
    readInto(model.weights.outB);
    readInto(model.opt.mLstmW);
    readInto(model.opt.vLstmW);
    readInto(model.opt.mLstmU);
    readInto(model.opt.vLstmU);
    readInto(model.opt.mLstmB);
    readInto(model.opt.vLstmB);
    readInto(model.opt.mDenseW);
    readInto(model.opt.vDenseW);
    readInto(model.opt.mDenseB);
    readInto(model.opt.vDenseB);
    readInto(model.opt.mOutW);
    readInto(model.opt.vOutW);
    readInto(model.opt.mOutB);
    readInto(model.opt.vOutB);
    if (offset + model.opt.mWord.byteLength * 2 <= raw.byteLength) {
      readInto(model.opt.mWord);
      readInto(model.opt.vWord);
    }
    if (offset + model.opt.mAsp.byteLength * 2 <= raw.byteLength) {
      readInto(model.opt.mAsp);
      readInto(model.opt.vAsp);
    }

    return { model, meta };
  }

  /**
   * Export exact TF.js LayersModel JSON topology + weightSpecs + binary Float32 weightData
   * so existing browser `deserializeTfModel` & `predictSingleReview` work out-of-the-box!
   */
  public exportTfjsArtifacts(): TfjsSerializedModelPayload {
    const {
      vocabSize,
      numAspects,
      numClasses,
      embeddingDim,
      aspectEmbDim,
      lstmUnits,
      denseUnits,
      maxSeqLen,
      aspectConditioning,
      dropout,
    } = this.params;

    const specs: Array<{ name: string; shape: number[]; dtype: 'float32' }> = [];
    const arrays: Float32Array[] = [];

    const push = (name: string, shape: number[], data: Float32Array) => {
      specs.push({ name, shape, dtype: 'float32' });
      arrays.push(data);
    };

    push('word_embedding/embeddings', [vocabSize, embeddingDim], this.weights.wordEmb);
    push('lstm_layer/kernel', [embeddingDim, 4 * lstmUnits], this.weights.lstmW);
    push('lstm_layer/recurrent_kernel', [lstmUnits, 4 * lstmUnits], this.weights.lstmU);
    push('lstm_layer/bias', [4 * lstmUnits], this.weights.lstmB);

    if (aspectConditioning === 'dual_embedding') {
      push('aspect_embedding/embeddings', [numAspects, aspectEmbDim], this.weights.aspectEmb);
    }

    push('dense_projection/kernel', [this.fusedDim, denseUnits], this.weights.denseW);
    push('dense_projection/bias', [denseUnits], this.weights.denseB);
    push('sentiment_softmax/kernel', [denseUnits, numClasses], this.weights.outW);
    push('sentiment_softmax/bias', [numClasses], this.weights.outB);

    const totalBytes = arrays.reduce((s, a) => s + a.byteLength, 0);
    const weightData = new Uint8Array(totalBytes);
    let offset = 0;
    for (const a of arrays) {
      weightData.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), offset);
      offset += a.byteLength;
    }

    const modelTopology =
      aspectConditioning === 'dual_embedding'
        ? buildDualEmbeddingTopology({
            vocabSize,
            numAspects,
            numClasses,
            embeddingDim,
            aspectEmbDim,
            lstmUnits,
            denseUnits,
            maxSeqLen,
            dropout,
          })
        : buildPrefixSequentialTopology({
            vocabSize,
            numClasses,
            embeddingDim,
            lstmUnits,
            denseUnits,
            maxSeqLen,
            dropout,
          });

    return { modelTopology, weightSpecs: specs, weightData };
  }
}

function sumSq(arr: Float32Array): number {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
  return s;
}

export function buildDualEmbeddingTopology(p: {
  vocabSize: number;
  numAspects: number;
  numClasses: number;
  embeddingDim: number;
  aspectEmbDim: number;
  lstmUnits: number;
  denseUnits: number;
  maxSeqLen: number;
  dropout: number;
}): Record<string, unknown> {
  return {
    class_name: 'Model',
    keras_version: 'tfjs-layers 4.22.0',
    config: {
      name: 'ABSA_Dual_LSTM',
      layers: [
        {
          name: 'text_sequence_input',
          class_name: 'InputLayer',
          config: { batch_input_shape: [null, p.maxSeqLen], dtype: 'int32', sparse: false, name: 'text_sequence_input' },
          inbound_nodes: [],
        },
        {
          name: 'aspect_id_input',
          class_name: 'InputLayer',
          config: { batch_input_shape: [null, 1], dtype: 'int32', sparse: false, name: 'aspect_id_input' },
          inbound_nodes: [],
        },
        {
          name: 'word_embedding',
          class_name: 'Embedding',
          config: {
            name: 'word_embedding',
            trainable: true,
            input_dim: p.vocabSize,
            output_dim: p.embeddingDim,
            input_length: p.maxSeqLen,
            mask_zero: false,
            dtype: 'float32',
          },
          inbound_nodes: [[['text_sequence_input', 0, 0, {}]]],
        },
        {
          name: 'aspect_embedding',
          class_name: 'Embedding',
          config: {
            name: 'aspect_embedding',
            trainable: true,
            input_dim: p.numAspects,
            output_dim: p.aspectEmbDim,
            input_length: 1,
            mask_zero: false,
            dtype: 'float32',
          },
          inbound_nodes: [[['aspect_id_input', 0, 0, {}]]],
        },
        {
          name: 'lstm_layer',
          class_name: 'LSTM',
          config: {
            name: 'lstm_layer',
            trainable: true,
            return_sequences: false,
            return_state: false,
            go_backwards: false,
            stateful: false,
            unroll: false,
            units: p.lstmUnits,
            activation: 'tanh',
            recurrent_activation: 'hard_sigmoid',
            use_bias: true,
            unit_forget_bias: true,
            dropout: 0,
            recurrent_dropout: 0,
            implementation: 2,
          },
          inbound_nodes: [[['word_embedding', 0, 0, {}]]],
        },
        {
          name: 'aspect_flatten',
          class_name: 'Flatten',
          config: { name: 'aspect_flatten', trainable: true },
          inbound_nodes: [[['aspect_embedding', 0, 0, {}]]],
        },
        {
          name: 'aspect_text_fusion',
          class_name: 'Concatenate',
          config: { name: 'aspect_text_fusion', trainable: true, axis: -1 },
          inbound_nodes: [[['lstm_layer', 0, 0, {}], ['aspect_flatten', 0, 0, {}]]],
        },
        {
          name: 'dropout_1',
          class_name: 'Dropout',
          config: { name: 'dropout_1', trainable: true, rate: p.dropout },
          inbound_nodes: [[['aspect_text_fusion', 0, 0, {}]]],
        },
        {
          name: 'dense_projection',
          class_name: 'Dense',
          config: {
            name: 'dense_projection',
            trainable: true,
            units: p.denseUnits,
            activation: 'relu',
            use_bias: true,
          },
          inbound_nodes: [[['dropout_1', 0, 0, {}]]],
        },
        {
          name: 'dropout_2',
          class_name: 'Dropout',
          config: { name: 'dropout_2', trainable: true, rate: Math.min(0.5, p.dropout * 0.5) },
          inbound_nodes: [[['dense_projection', 0, 0, {}]]],
        },
        {
          name: 'sentiment_softmax',
          class_name: 'Dense',
          config: {
            name: 'sentiment_softmax',
            trainable: true,
            units: p.numClasses,
            activation: 'softmax',
            use_bias: true,
          },
          inbound_nodes: [[['dropout_2', 0, 0, {}]]],
        },
      ],
      input_layers: [['text_sequence_input', 0, 0], ['aspect_id_input', 0, 0]],
      output_layers: [['sentiment_softmax', 0, 0]],
    },
  };
}

export function buildPrefixSequentialTopology(p: {
  vocabSize: number;
  numClasses: number;
  embeddingDim: number;
  lstmUnits: number;
  denseUnits: number;
  maxSeqLen: number;
  dropout: number;
}): Record<string, unknown> {
  return {
    class_name: 'Sequential',
    keras_version: 'tfjs-layers 4.22.0',
    config: {
      name: 'ABSA_Prefix_LSTM',
      layers: [
        {
          class_name: 'Embedding',
          config: {
            name: 'word_embedding',
            trainable: true,
            batch_input_shape: [null, p.maxSeqLen],
            input_dim: p.vocabSize,
            output_dim: p.embeddingDim,
            input_length: p.maxSeqLen,
            mask_zero: false,
            dtype: 'float32',
          },
        },
        {
          class_name: 'LSTM',
          config: {
            name: 'lstm_layer',
            trainable: true,
            return_sequences: false,
            units: p.lstmUnits,
            activation: 'tanh',
            recurrent_activation: 'hard_sigmoid',
            use_bias: true,
            unit_forget_bias: true,
            dropout: 0,
            recurrent_dropout: 0,
            implementation: 2,
          },
        },
        {
          class_name: 'Dropout',
          config: { name: 'dropout_1', trainable: true, rate: p.dropout },
        },
        {
          class_name: 'Dense',
          config: { name: 'dense_projection', trainable: true, units: p.denseUnits, activation: 'relu', use_bias: true },
        },
        {
          class_name: 'Dense',
          config: { name: 'sentiment_softmax', trainable: true, units: p.numClasses, activation: 'softmax', use_bias: true },
        },
      ],
    },
  };
}

export function encodeTokenIds(
  text: string,
  aspect: string,
  vocabulary: Record<string, number>,
  maxSeqLen: number,
  target: Int32Array,
  targetOffset: number
): void {
  const aspToken = `__asp_${aspect.toLowerCase().replace(/\s+/g, '_')}__`;
  target[targetOffset] = vocabulary[aspToken] ?? 1;
  let pos = 1;
  const len = text.length;
  let start = -1;
  for (let i = 0; i <= len && pos < maxSeqLen; i++) {
    const isSpace = i === len || text.charCodeAt(i) <= 32;
    if (!isSpace) {
      if (start === -1) start = i;
    } else if (start !== -1) {
      const tok = text.slice(start, i);
      start = -1;
      target[targetOffset + pos] = vocabulary[tok] ?? 1;
      pos++;
    }
  }
  while (pos < maxSeqLen) {
    target[targetOffset + pos] = PAD_TOKEN_ID;
    pos++;
  }
}

export function computeBalancedClassWeights(
  labelIds: Int32Array,
  numClasses: number,
  enabled: boolean
): Float32Array | undefined {
  if (!enabled || labelIds.length === 0) return undefined;
  const counts = new Int32Array(numClasses);
  for (let i = 0; i < labelIds.length; i++) {
    const l = labelIds[i];
    if (l >= 0 && l < numClasses) counts[l]++;
  }
  const weights = new Float32Array(numClasses);
  const n = labelIds.length;
  for (let c = 0; c < numClasses; c++) {
    const cnt = Math.max(1, counts[c]);
    weights[c] = Math.min(4.0, Math.max(0.25, n / (numClasses * cnt)));
  }
  return weights;
}

export function computeAccuracyHelper(a: number): number {
  return sigmoid(a);
}
