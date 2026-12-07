import {
  MODEL_INPUT_HEIGHT,
  MODEL_INPUT_WIDTH,
} from './constants';
import { computeLetterbox } from './letterbox';
import type { LetterboxInfo } from './types';

export interface PreprocessResult {
  /** NCHW float32, BGR, values in 0–255 (no mean/scale). */
  tensor: Float32Array;
  dims: [number, number, number, number];
  letterbox: LetterboxInfo;
}

/**
 * Letterbox an ImageBitmap into the fixed model input and build an NCHW BGR blob.
 * Draws the bitmap straight into the 640×640 canvas (no full-res pixel copy).
 * Padding is zeros on bottom/right (OpenCV FaceDetectorYN padWithDivisor convention).
 */
export function preprocessImageBitmap(
  image: ImageBitmap,
  targetWidth: number = MODEL_INPUT_WIDTH,
  targetHeight: number = MODEL_INPUT_HEIGHT,
): PreprocessResult {
  const letterbox = computeLetterbox(
    image.width,
    image.height,
    targetWidth,
    targetHeight,
  );

  const canvas = document.createElement('canvas');
  canvas.width = targetWidth;
  canvas.height = targetHeight;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Could not create canvas 2D context for preprocessing');
  }

  // Transparent PNG pixels composite onto this black fill and become opaque black.
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, targetWidth, targetHeight);
  ctx.drawImage(
    image,
    0,
    0,
    image.width,
    image.height,
    0,
    0,
    letterbox.contentWidth,
    letterbox.contentHeight,
  );

  const padded = ctx.getImageData(0, 0, targetWidth, targetHeight);
  const tensor = rgbaToNchwBgr(padded.data, targetWidth, targetHeight);

  return {
    tensor,
    dims: [1, 3, targetHeight, targetWidth],
    letterbox,
  };
}

/**
 * Pure conversion: RGBA Uint8ClampedArray → NCHW float32 BGR (0–255).
 */
export function rgbaToNchwBgr(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
): Float32Array {
  const plane = width * height;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i += 1) {
    const r = rgba[i * 4] ?? 0;
    const g = rgba[i * 4 + 1] ?? 0;
    const b = rgba[i * 4 + 2] ?? 0;
    out[i] = b;
    out[plane + i] = g;
    out[2 * plane + i] = r;
  }
  return out;
}
