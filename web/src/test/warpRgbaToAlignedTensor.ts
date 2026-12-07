import type { Point } from '../detection/types';
import {
  estimateSimilarityTransform,
  toCanvasAlignmentTransform,
  type SimilarityTransform2D,
} from '../recognition/align';
import { ALIGN_SIZE, ARCFACE_TEMPLATE } from '../recognition/constants';

const DEGENERATE_EPS = 1e-10;

/** Invert a similarity transform (always invertible when scale ≠ 0). */
function invertSimilarityTransform(
  t: SimilarityTransform2D,
): SimilarityTransform2D {
  const det = t.a * t.d - t.b * t.c;
  if (Math.abs(det) < DEGENERATE_EPS) {
    throw new Error('Cannot invert degenerate transform');
  }
  const invDet = 1 / det;
  const a = t.d * invDet;
  const b = -t.b * invDet;
  const c = -t.c * invDet;
  const d = t.a * invDet;
  return {
    a,
    b,
    c,
    d,
    e: -(a * t.e + c * t.f),
    f: -(b * t.e + d * t.f),
  };
}

/**
 * Warp an RGBA buffer into a 112×112 RGB embedding tensor using landmarks.
 * Values are (pixel/255 − 0.5)/0.5. Pure (no canvas) — for Node tests.
 * Uses the same half-pixel-adjusted forward transform as the browser canvas path;
 * samples at destination pixel centres via the inverse.
 */
export function warpRgbaToAlignedTensor(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  landmarks: readonly Point[],
): Float32Array {
  if (landmarks.length !== 5) {
    throw new Error('Expected 5 landmarks');
  }
  if (rgba.length < width * height * 4) {
    throw new Error('RGBA buffer shorter than width×height');
  }

  const forward = toCanvasAlignmentTransform(
    estimateSimilarityTransform(landmarks, ARCFACE_TEMPLATE),
  );
  const inv = invertSimilarityTransform(forward);
  const out = new Float32Array(1 * 3 * ALIGN_SIZE * ALIGN_SIZE);
  const plane = ALIGN_SIZE * ALIGN_SIZE;

  for (let yd = 0; yd < ALIGN_SIZE; yd += 1) {
    for (let xd = 0; xd < ALIGN_SIZE; xd += 1) {
      // Canvas pixel centre (xd+0.5, yd+0.5) under the adjusted forward map.
      const xs = inv.a * (xd + 0.5) + inv.c * (yd + 0.5) + inv.e;
      const ys = inv.b * (xd + 0.5) + inv.d * (yd + 0.5) + inv.f;
      const [r, g, b] = sampleBilinearRgb(rgba, width, height, xs, ys);
      const idx = yd * ALIGN_SIZE + xd;
      out[idx] = (r / 255 - 0.5) / 0.5;
      out[plane + idx] = (g / 255 - 0.5) / 0.5;
      out[2 * plane + idx] = (b / 255 - 0.5) / 0.5;
    }
  }
  return out;
}

function sampleBilinearRgb(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  x: number,
  y: number,
): [number, number, number] {
  if (x < 0 || y < 0 || x >= width - 1 || y >= height - 1) {
    // Clamp to edge for out-of-bounds (common for tight crops near borders).
    const cx = Math.min(Math.max(x, 0), width - 1);
    const cy = Math.min(Math.max(y, 0), height - 1);
    const ix = Math.round(cx);
    const iy = Math.round(cy);
    const i = (iy * width + ix) * 4;
    return [rgba[i] ?? 0, rgba[i + 1] ?? 0, rgba[i + 2] ?? 0];
  }

  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const x1 = x0 + 1;
  const y1 = y0 + 1;
  const dx = x - x0;
  const dy = y - y0;

  const i00 = (y0 * width + x0) * 4;
  const i01 = (y0 * width + x1) * 4;
  const i10 = (y1 * width + x0) * 4;
  const i11 = (y1 * width + x1) * 4;

  const r =
    (1 - dx) * (1 - dy) * (rgba[i00] ?? 0) +
    dx * (1 - dy) * (rgba[i01] ?? 0) +
    (1 - dx) * dy * (rgba[i10] ?? 0) +
    dx * dy * (rgba[i11] ?? 0);
  const g =
    (1 - dx) * (1 - dy) * (rgba[i00 + 1] ?? 0) +
    dx * (1 - dy) * (rgba[i01 + 1] ?? 0) +
    (1 - dx) * dy * (rgba[i10 + 1] ?? 0) +
    dx * dy * (rgba[i11 + 1] ?? 0);
  const b =
    (1 - dx) * (1 - dy) * (rgba[i00 + 2] ?? 0) +
    dx * (1 - dy) * (rgba[i01 + 2] ?? 0) +
    (1 - dx) * dy * (rgba[i10 + 2] ?? 0) +
    dx * dy * (rgba[i11 + 2] ?? 0);

  return [r, g, b];
}
