import {
  AspectEvaluation,
  ClassificationPrediction,
  ClassMetrics,
  EvaluationReport,
  PreviewTestMetaItem,
} from '../types/absa';

function safeDiv(num: number, den: number): number {
  return den === 0 ? 0 : num / den;
}

export function computeMetricsForSubset(
  predictions: ClassificationPrediction[],
  labels: string[]
): {
  accuracy: number;
  perClass: ClassMetrics[];
  macroAvg: { precision: number; recall: number; f1Score: number; support: number };
  weightedAvg: { precision: number; recall: number; f1Score: number; support: number };
  confusionMatrix: number[][];
  correctCount: number;
  incorrectCount: number;
} {
  const n = labels.length;
  const labelIndex = new Map<string, number>();
  labels.forEach((l, i) => labelIndex.set(l, i));

  const confusionMatrix: number[][] = Array.from({ length: n }, () =>
    Array.from({ length: n }, () => 0)
  );

  let correctCount = 0;
  for (let idx = 0; idx < predictions.length; idx++) {
    const pred = predictions[idx];
    const actualIdx = labelIndex.get(pred.actualSentiment);
    const predIdx = labelIndex.get(pred.predictedSentiment);
    if (actualIdx !== undefined && predIdx !== undefined) {
      confusionMatrix[actualIdx][predIdx] += 1;
    }
    if (pred.isCorrect) {
      correctCount += 1;
    }
  }

  return finalizeMetricsFromMatrix(confusionMatrix, labels, predictions.length, correctCount);
}

function finalizeMetricsFromMatrix(
  confusionMatrix: number[][],
  labels: string[],
  totalSamples: number,
  correctCount: number
): {
  accuracy: number;
  perClass: ClassMetrics[];
  macroAvg: { precision: number; recall: number; f1Score: number; support: number };
  weightedAvg: { precision: number; recall: number; f1Score: number; support: number };
  confusionMatrix: number[][];
  correctCount: number;
  incorrectCount: number;
} {
  const n = labels.length;
  const incorrectCount = totalSamples - correctCount;
  const accuracy = safeDiv(correctCount, totalSamples);

  const perClass: ClassMetrics[] = labels.map((label, c) => {
    const tp = confusionMatrix[c][c];
    let fp = 0;
    let fn = 0;
    let support = 0;

    for (let i = 0; i < n; i++) {
      support += confusionMatrix[c][i];
      if (i !== c) {
        fp += confusionMatrix[i][c];
        fn += confusionMatrix[c][i];
      }
    }

    const precision = safeDiv(tp, tp + fp);
    const recall = safeDiv(tp, tp + fn);
    const f1Score = safeDiv(2 * precision * recall, precision + recall);

    return {
      label,
      precision,
      recall,
      f1Score,
      support,
    };
  });

  const activeClasses = perClass.length;
  const macroAvg = {
    precision:
      activeClasses > 0
        ? perClass.reduce((sum, c) => sum + c.precision, 0) / activeClasses
        : 0,
    recall:
      activeClasses > 0
        ? perClass.reduce((sum, c) => sum + c.recall, 0) / activeClasses
        : 0,
    f1Score:
      activeClasses > 0
        ? perClass.reduce((sum, c) => sum + c.f1Score, 0) / activeClasses
        : 0,
    support: totalSamples,
  };

  const weightedAvg = {
    precision: safeDiv(
      perClass.reduce((sum, c) => sum + c.precision * c.support, 0),
      totalSamples
    ),
    recall: safeDiv(
      perClass.reduce((sum, c) => sum + c.recall * c.support, 0),
      totalSamples
    ),
    f1Score: safeDiv(
      perClass.reduce((sum, c) => sum + c.f1Score * c.support, 0),
      totalSamples
    ),
    support: totalSamples,
  };

  return {
    accuracy,
    perClass,
    macroAvg,
    weightedAvg,
    confusionMatrix,
    correctCount,
    incorrectCount,
  };
}

export function buildEvaluationFromTypedArrays(params: {
  actualLabelIds: Int32Array;
  predLabelIds: Uint8Array;
  aspectIds: Int32Array;
  predConfidences: Float32Array;
  labels: string[];
  aspects: string[];
  previewTestMeta: PreviewTestMetaItem[];
  datasetAspectBase: Array<{
    aspect: string;
    totalDatasetCount: number;
    datasetSentimentCounts: Record<string, number>;
  }>;
}): EvaluationReport {
  const {
    actualLabelIds,
    predLabelIds,
    aspectIds,
    predConfidences,
    labels,
    aspects,
    previewTestMeta,
    datasetAspectBase,
  } = params;

  const numClasses = labels.length;
  const numAspects = aspects.length;
  const totalSamples = actualLabelIds.length;

  const overallCm: number[][] = Array.from({ length: numClasses }, () =>
    new Array<number>(numClasses).fill(0)
  );
  const actualCountsArr = new Int32Array(numClasses);
  const predCountsArr = new Int32Array(numClasses);

  // Per-aspect flat confusion matrices: aspectIdx * numClasses * numClasses + a * numClasses + p
  const aspectCms = new Int32Array(numAspects * numClasses * numClasses);
  const aspectTestTotals = new Int32Array(numAspects);
  const aspectCorrects = new Int32Array(numAspects);
  const aspectActualCounts = new Int32Array(numAspects * numClasses);
  const aspectPredCounts = new Int32Array(numAspects * numClasses);

  let correctCount = 0;

  for (let i = 0; i < totalSamples; i++) {
    const a = actualLabelIds[i];
    const p = predLabelIds[i];
    const asp = aspectIds[i];

    if (a < numClasses && p < numClasses) {
      overallCm[a][p] += 1;
      actualCountsArr[a] += 1;
      predCountsArr[p] += 1;
      if (a === p) correctCount += 1;

      if (asp >= 0 && asp < numAspects) {
        aspectTestTotals[asp] += 1;
        if (a === p) aspectCorrects[asp] += 1;
        aspectActualCounts[asp * numClasses + a] += 1;
        aspectPredCounts[asp * numClasses + p] += 1;
        aspectCms[(asp * numClasses + a) * numClasses + p] += 1;
      }
    }
  }

  const overall = finalizeMetricsFromMatrix(overallCm, labels, totalSamples, correctCount);

  const baseMap = new Map(datasetAspectBase.map((b) => [b.aspect, b]));
  const aspectEvaluations: AspectEvaluation[] = aspects.map((aspect, aspIdx) => {
    const base = baseMap.get(aspect);
    const cm: number[][] = Array.from({ length: numClasses }, (_, r) => {
      const row = new Array<number>(numClasses);
      const offset = (aspIdx * numClasses + r) * numClasses;
      for (let c = 0; c < numClasses; c++) {
        row[c] = aspectCms[offset + c];
      }
      return row;
    });

    const aspTotal = aspectTestTotals[aspIdx];
    const aspCorrect = aspectCorrects[aspIdx];
    const subMetrics = finalizeMetricsFromMatrix(cm, labels, aspTotal, aspCorrect);

    const datasetSentimentCounts: Record<string, number> = {};
    const actualCounts: Record<string, number> = {};
    const predictedCounts: Record<string, number> = {};

    for (let c = 0; c < numClasses; c++) {
      const label = labels[c];
      datasetSentimentCounts[label] = base?.datasetSentimentCounts[label] ?? 0;
      actualCounts[label] = aspectActualCounts[aspIdx * numClasses + c];
      predictedCounts[label] = aspectPredCounts[aspIdx * numClasses + c];
    }

    return {
      aspect,
      totalDatasetCount: base?.totalDatasetCount ?? 0,
      totalTestCount: aspTotal,
      datasetSentimentCounts,
      actualCounts,
      predictedCounts,
      accuracy: subMetrics.accuracy,
      precision: subMetrics.weightedAvg.precision,
      recall: subMetrics.weightedAvg.recall,
      f1Score: subMetrics.weightedAvg.f1Score,
      correctCount: subMetrics.correctCount,
      incorrectCount: subMetrics.incorrectCount,
    };
  });

  const actualTestCounts: Record<string, number> = {};
  const predictedTestCounts: Record<string, number> = {};
  for (let c = 0; c < numClasses; c++) {
    actualTestCounts[labels[c]] = actualCountsArr[c];
    predictedTestCounts[labels[c]] = predCountsArr[c];
  }

  const previewPredictions: ClassificationPrediction[] = previewTestMeta.map((meta, idx) => {
    const predId = predLabelIds[idx] ?? 0;
    const predictedSentiment = labels[predId] ?? labels[0];
    return {
      id: meta.id,
      review: meta.review,
      processedText: meta.processedText,
      aspect: meta.aspect,
      actualSentiment: meta.actualSentiment,
      predictedSentiment,
      confidence: Math.max(0, Number(predConfidences[idx] ?? 0)),
      isCorrect: predictedSentiment === meta.actualSentiment,
    };
  });

  return {
    accuracy: overall.accuracy,
    macroAvg: overall.macroAvg,
    weightedAvg: overall.weightedAvg,
    perClass: overall.perClass,
    labels,
    confusionMatrix: overall.confusionMatrix,
    totalSamples,
    correctCount: overall.correctCount,
    incorrectCount: overall.incorrectCount,
    actualTestCounts,
    predictedTestCounts,
    aspectEvaluations,
    previewPredictions,
  };
}

export function buildFullEvaluationReport(
  predictions: ClassificationPrediction[],
  labels: string[],
  aspects: string[],
  datasetAspectBase: Array<{
    aspect: string;
    totalDatasetCount: number;
    datasetSentimentCounts: Record<string, number>;
  }>
): EvaluationReport {
  const overall = computeMetricsForSubset(predictions, labels);

  const baseMap = new Map(datasetAspectBase.map((b) => [b.aspect, b]));
  const predsByAspect = new Map<string, ClassificationPrediction[]>();
  for (const asp of aspects) predsByAspect.set(asp, []);
  for (let i = 0; i < predictions.length; i++) {
    const p = predictions[i];
    const list = predsByAspect.get(p.aspect);
    if (list) list.push(p);
  }

  const aspectEvaluations: AspectEvaluation[] = aspects.map((aspect) => {
    const base = baseMap.get(aspect);
    const aspectTestPreds = predsByAspect.get(aspect) ?? [];

    const datasetSentimentCounts: Record<string, number> = {};
    const actualCounts: Record<string, number> = {};
    const predictedCounts: Record<string, number> = {};

    for (const label of labels) {
      datasetSentimentCounts[label] = base?.datasetSentimentCounts[label] ?? 0;
      actualCounts[label] = 0;
      predictedCounts[label] = 0;
    }

    for (let i = 0; i < aspectTestPreds.length; i++) {
      const p = aspectTestPreds[i];
      actualCounts[p.actualSentiment] = (actualCounts[p.actualSentiment] ?? 0) + 1;
      predictedCounts[p.predictedSentiment] =
        (predictedCounts[p.predictedSentiment] ?? 0) + 1;
    }

    const subMetrics = computeMetricsForSubset(aspectTestPreds, labels);

    return {
      aspect,
      totalDatasetCount: base?.totalDatasetCount ?? 0,
      totalTestCount: aspectTestPreds.length,
      datasetSentimentCounts,
      actualCounts,
      predictedCounts,
      accuracy: subMetrics.accuracy,
      precision: subMetrics.weightedAvg.precision,
      recall: subMetrics.weightedAvg.recall,
      f1Score: subMetrics.weightedAvg.f1Score,
      correctCount: subMetrics.correctCount,
      incorrectCount: subMetrics.incorrectCount,
    };
  });

  const actualTestCounts: Record<string, number> = {};
  const predictedTestCounts: Record<string, number> = {};
  for (const label of labels) {
    actualTestCounts[label] = 0;
    predictedTestCounts[label] = 0;
  }
  for (let i = 0; i < predictions.length; i++) {
    const p = predictions[i];
    actualTestCounts[p.actualSentiment] = (actualTestCounts[p.actualSentiment] ?? 0) + 1;
    predictedTestCounts[p.predictedSentiment] =
      (predictedTestCounts[p.predictedSentiment] ?? 0) + 1;
  }

  return {
    accuracy: overall.accuracy,
    macroAvg: overall.macroAvg,
    weightedAvg: overall.weightedAvg,
    perClass: overall.perClass,
    labels,
    confusionMatrix: overall.confusionMatrix,
    totalSamples: predictions.length,
    correctCount: overall.correctCount,
    incorrectCount: overall.incorrectCount,
    actualTestCounts,
    predictedTestCounts,
    aspectEvaluations,
    previewPredictions: predictions.slice(0, 10),
  };
}
