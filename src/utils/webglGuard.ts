export interface WebglCapabilityInfo {
  supported: boolean;
  isWebgl2: boolean;
  maxTextureSize: number;
  renderer: string;
}

export interface SafeTensorTrainingPlan {
  preferCpuBackend: boolean;
  effectiveBatchSize: number;
  evalChunkSize: number;
  evalBatchSize: number;
  adjustedFromRequestedBatch: boolean;
  estimatedPeakTexDim: number;
  maxTextureSize: number;
  reason?: string;
}

const DEFAULT_CONSERVATIVE_TEX_SIZE = 4096;
const SAFE_TEXEL_UTILIZATION = 0.35; // Keep peak WebGL texture budget <= 35% of maxTextureSize^2

export function getWebglCapabilityInfo(): WebglCapabilityInfo {
  try {
    let gl: WebGLRenderingContext | WebGL2RenderingContext | null = null;
    let isWebgl2 = false;

    if (typeof OffscreenCanvas !== 'undefined') {
      const off = new OffscreenCanvas(1, 1);
      gl = off.getContext('webgl2') as WebGL2RenderingContext | null;
      if (gl) {
        isWebgl2 = true;
      } else {
        gl = off.getContext('webgl') as WebGLRenderingContext | null;
      }
    } else if (typeof document !== 'undefined') {
      const canvas = document.createElement('canvas');
      gl =
        (canvas.getContext('webgl2') as WebGL2RenderingContext | null) ||
        (canvas.getContext('webgl') as WebGLRenderingContext | null);
      isWebgl2 = Boolean(
        typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext
      );
    }

    if (!gl) {
      return {
        supported: false,
        isWebgl2: false,
        maxTextureSize: DEFAULT_CONSERVATIVE_TEX_SIZE,
        renderer: 'unavailable',
      };
    }

    const rawMax = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || DEFAULT_CONSERVATIVE_TEX_SIZE;
    const maxTextureSize = Math.max(2048, Math.min(32768, rawMax));
    const renderer = String(gl.getParameter(gl.RENDERER) ?? 'webgl');

    return {
      supported: true,
      isWebgl2,
      maxTextureSize,
      renderer,
    };
  } catch {
    return {
      supported: false,
      isWebgl2: false,
      maxTextureSize: DEFAULT_CONSERVATIVE_TEX_SIZE,
      renderer: 'error',
    };
  }
}

/**
 * Estimates the peak WebGL 2D texture dimension created during Embedding backward
 * (UnsortedSegmentSum / GatherGrad creates [embeddingDim, vocabSize * ceil(sqrt(batch * seqLen))])
 * and LSTM gate intermediates, and returns a safe execution batch size or CPU fallback decision.
 */
export function computeSafeWebglTrainingPlan(params: {
  capability: WebglCapabilityInfo;
  vocabSize: number;
  maxSeqLen: number;
  embeddingDim: number;
  lstmUnits: number;
  requestedBatchSize: number;
  trainSize: number;
}): SafeTensorTrainingPlan {
  const {
    capability,
    vocabSize,
    maxSeqLen,
    embeddingDim,
    lstmUnits,
    requestedBatchSize,
    trainSize,
  } = params;

  const maxTex = capability.maxTextureSize;
  const maxTexelBudget = maxTex * maxTex * SAFE_TEXEL_UTILIZATION;

  const estimatePeakElements = (batch: number): number => {
    const inSize = Math.max(1, batch * maxSeqLen);
    // UnsortedSegmentSum worst-case intermediate shape during Gather gradient in TF.js WebGL
    const segmentSteps = Math.max(1, Math.ceil(Math.sqrt(inSize)));
    const embeddingBackpropElements = embeddingDim * vocabSize * segmentSteps;
    // LSTM intermediate unrolled gates [batch, seq, lstmUnits * 8]
    const lstmGateElements = batch * maxSeqLen * Math.max(16, lstmUnits) * 8;
    return Math.max(embeddingBackpropElements, lstmGateElements);
  };

  if (!capability.supported) {
    const batch = Math.max(16, Math.min(requestedBatchSize, trainSize));
    return {
      preferCpuBackend: true,
      effectiveBatchSize: batch,
      evalChunkSize: 1024,
      evalBatchSize: Math.min(256, batch),
      adjustedFromRequestedBatch: false,
      estimatedPeakTexDim: Math.ceil(Math.sqrt(estimatePeakElements(batch))),
      maxTextureSize: maxTex,
      reason: 'WebGL tidak tersedia pada browser/perangkat, menggunakan backend CPU.',
    };
  }

  let candidateBatch = Math.max(16, Math.min(requestedBatchSize, trainSize, 512));
  // Step down batch size if WebGL peak texture elements exceed safe GPU threshold
  while (
    candidateBatch > 16 &&
    (estimatePeakElements(candidateBatch) > maxTexelBudget ||
      candidateBatch * maxSeqLen > maxTex)
  ) {
    candidateBatch = Math.max(16, Math.floor(candidateBatch / 2));
  }

  const peakElems = estimatePeakElements(candidateBatch);
  const estTexDim = Math.ceil(Math.sqrt(peakElems));

  // If even batch=16 still exceeds hardware MAX_TEXTURE_SIZE, proactively route to CPU
  const preferCpuBackend = estTexDim >= maxTex * 0.85 || candidateBatch * maxSeqLen > maxTex;

  const evalChunkSize = Math.max(128, Math.min(2048, candidateBatch * 4));
  const evalBatchSize = Math.max(16, Math.min(256, candidateBatch));

  return {
    preferCpuBackend,
    effectiveBatchSize: candidateBatch,
    evalChunkSize,
    evalBatchSize,
    adjustedFromRequestedBatch: candidateBatch < Math.min(requestedBatchSize, trainSize),
    estimatedPeakTexDim: estTexDim,
    maxTextureSize: maxTex,
    reason: preferCpuBackend
      ? `Estimasi dimensi tekstur (${estTexDim}x${estTexDim}) mendekati batas GPU (${maxTex}x${maxTex}), beralih aman ke backend CPU.`
      : candidateBatch < Math.min(requestedBatchSize, trainSize)
        ? `Batch eksekusi GPU disesuaikan otomatis ke ${candidateBatch} agar dimensi tekstur WebGL tetap aman di bawah batas ${maxTex}px.`
        : undefined,
  };
}

export function isWebglTextureOrContextError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err ?? '');
  return /Requested texture size|texture size|webgl|shader|context|gl_|out of memory|framebuffer/i.test(
    msg
  );
}
