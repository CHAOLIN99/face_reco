import { NMS_THRESHOLD, TOP_K } from './constants';
import type { BoundingBox, FaceDetection } from './types';

function iou(a: BoundingBox, b: BoundingBox): number {
  const ax2 = a.x + a.width;
  const ay2 = a.y + a.height;
  const bx2 = b.x + b.width;
  const by2 = b.y + b.height;

  const interX1 = Math.max(a.x, b.x);
  const interY1 = Math.max(a.y, b.y);
  const interX2 = Math.min(ax2, bx2);
  const interY2 = Math.min(ay2, by2);

  const interW = Math.max(0, interX2 - interX1);
  const interH = Math.max(0, interY2 - interY1);
  const interArea = interW * interH;
  if (interArea <= 0) {
    return 0;
  }

  const areaA = Math.max(0, a.width) * Math.max(0, a.height);
  const areaB = Math.max(0, b.width) * Math.max(0, b.height);
  const union = areaA + areaB - interArea;
  if (union <= 0) {
    return 0;
  }
  return interArea / union;
}

/**
 * Greedy score-sorted NMS matching OpenCV dnn::NMSBoxes in FaceDetectorYN:
 * sort by score, take the top-K candidates, then suppress overlaps
 * (score threshold already applied by caller).
 */
export function nms(
  detections: readonly FaceDetection[],
  nmsThreshold: number = NMS_THRESHOLD,
  topK: number = TOP_K,
): FaceDetection[] {
  if (detections.length === 0) {
    return [];
  }

  const sorted = [...detections].sort((a, b) => b.score - a.score);
  const candidates = sorted.slice(0, topK);
  const kept: FaceDetection[] = [];

  for (const candidate of candidates) {
    let overlaps = false;
    for (const existing of kept) {
      if (iou(candidate.box, existing.box) > nmsThreshold) {
        overlaps = true;
        break;
      }
    }
    if (!overlaps) {
      kept.push(candidate);
    }
  }

  return kept;
}

/** Re-filter raw candidates by score, then NMS — no model re-run. */
export function filterDetections(
  raw: readonly FaceDetection[],
  scoreThreshold: number,
  nmsThreshold: number = NMS_THRESHOLD,
  topK: number = TOP_K,
): FaceDetection[] {
  const scored = raw.filter((d) => d.score >= scoreThreshold);
  return nms(scored, nmsThreshold, topK);
}
