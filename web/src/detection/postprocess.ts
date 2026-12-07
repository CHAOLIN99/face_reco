import {
  NMS_THRESHOLD,
  SCORE_THRESHOLD_DEFAULT,
  SCORE_THRESHOLD_MIN,
  TOP_K,
} from './constants';
import { decodeYunet, type ModelOutputs } from './decode';
import { mapDetectionsToOriginal } from './letterbox';
import { filterDetections } from './nms';
import type { FaceDetection, LetterboxInfo } from './types';

export interface DetectResult {
  /** Candidates with score >= SCORE_THRESHOLD_MIN, in original image coords, before UI threshold/NMS. */
  raw: FaceDetection[];
  /** Filtered with the given score threshold + NMS. */
  faces: FaceDetection[];
  letterbox: LetterboxInfo;
}

/**
 * Shared post-inference path: decode YuNet heads → map to original coords → filter.
 * Used by the browser runtime and the Node integration test.
 */
export function detectionsFromOutputs(
  outputs: ModelOutputs,
  letterbox: LetterboxInfo,
  scoreThreshold: number = SCORE_THRESHOLD_DEFAULT,
): DetectResult {
  const inModelSpace = decodeYunet(
    outputs,
    letterbox.padWidth,
    letterbox.padHeight,
    SCORE_THRESHOLD_MIN,
  );
  const raw = mapDetectionsToOriginal(inModelSpace, letterbox);
  const faces = filterDetections(raw, scoreThreshold, NMS_THRESHOLD, TOP_K);
  return { raw, faces, letterbox };
}
