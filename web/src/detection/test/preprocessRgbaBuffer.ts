import {
  MODEL_INPUT_HEIGHT,
  MODEL_INPUT_WIDTH,
} from '../constants';
import { computeLetterbox } from '../letterbox';
import { rgbaToNchwBgr, type PreprocessResult } from '../preprocess';

/**
 * Test helper: letterbox a flat RGBA buffer with nearest-neighbor scaling.
 * Not used by the browser runtime (which draws ImageBitmap via canvas).
 */
export function preprocessRgbaBuffer(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  targetWidth: number = MODEL_INPUT_WIDTH,
  targetHeight: number = MODEL_INPUT_HEIGHT,
): PreprocessResult {
  const letterbox = computeLetterbox(width, height, targetWidth, targetHeight);
  const padded = new Uint8ClampedArray(targetWidth * targetHeight * 4);

  for (let y = 0; y < letterbox.contentHeight; y += 1) {
    const srcY = Math.min(height - 1, Math.floor(y / letterbox.scale));
    for (let x = 0; x < letterbox.contentWidth; x += 1) {
      const srcX = Math.min(width - 1, Math.floor(x / letterbox.scale));
      const srcIdx = (srcY * width + srcX) * 4;
      const dstIdx = (y * targetWidth + x) * 4;
      padded[dstIdx] = rgba[srcIdx] ?? 0;
      padded[dstIdx + 1] = rgba[srcIdx + 1] ?? 0;
      padded[dstIdx + 2] = rgba[srcIdx + 2] ?? 0;
      padded[dstIdx + 3] = 255;
    }
  }

  return {
    tensor: rgbaToNchwBgr(padded, targetWidth, targetHeight),
    dims: [1, 3, targetHeight, targetWidth],
    letterbox,
  };
}
