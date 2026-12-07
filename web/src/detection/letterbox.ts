import {
  MODEL_INPUT_HEIGHT,
  MODEL_INPUT_WIDTH,
} from './constants';
import type { FaceDetection, LetterboxInfo, Point } from './types';

/**
 * Compute letterbox params: scale to fit inside targetW×targetH, pad bottom/right.
 * Matches OpenCV FaceDetectorYN padding side (bottom/right) with aspect-preserving scale.
 */
export function computeLetterbox(
  originalWidth: number,
  originalHeight: number,
  targetWidth: number = MODEL_INPUT_WIDTH,
  targetHeight: number = MODEL_INPUT_HEIGHT,
): LetterboxInfo {
  if (originalWidth <= 0 || originalHeight <= 0) {
    throw new Error('Image dimensions must be positive');
  }
  const scale = Math.min(targetWidth / originalWidth, targetHeight / originalHeight);
  const contentWidth = Math.round(originalWidth * scale);
  const contentHeight = Math.round(originalHeight * scale);
  return {
    originalWidth,
    originalHeight,
    scale,
    contentWidth,
    contentHeight,
    padWidth: targetWidth,
    padHeight: targetHeight,
  };
}

/** Map using drawn content size so rounding of contentWidth/Height is respected. */
export function mapPointToOriginal(point: Point, info: LetterboxInfo): Point {
  return {
    x: (point.x * info.originalWidth) / info.contentWidth,
    y: (point.y * info.originalHeight) / info.contentHeight,
  };
}

export function mapDetectionsToOriginal(
  detections: readonly FaceDetection[],
  info: LetterboxInfo,
): FaceDetection[] {
  const scaleX = info.originalWidth / info.contentWidth;
  const scaleY = info.originalHeight / info.contentHeight;
  return detections.map((det) => ({
    score: det.score,
    box: {
      x: det.box.x * scaleX,
      y: det.box.y * scaleY,
      width: det.box.width * scaleX,
      height: det.box.height * scaleY,
    },
    landmarks: [
      mapPointToOriginal(det.landmarks[0], info),
      mapPointToOriginal(det.landmarks[1], info),
      mapPointToOriginal(det.landmarks[2], info),
      mapPointToOriginal(det.landmarks[3], info),
      mapPointToOriginal(det.landmarks[4], info),
    ],
  }));
}
