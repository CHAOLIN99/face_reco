import type { Point } from '../detection/types';
import { ALIGN_SIZE, ARCFACE_TEMPLATE } from './constants';

/** 2D similarity: x' = a·x + c·y + e, y' = b·x + d·y + f (no reflection). */
export interface SimilarityTransform2D {
  a: number;
  b: number;
  c: number;
  d: number;
  e: number;
  f: number;
}

const DEGENERATE_EPS = 1e-10;

/**
 * Umeyama least-squares similarity (rotation + uniform scale + translation).
 * Reflections are rejected via the SVD sign correction.
 */
export function estimateSimilarityTransform(
  src: readonly Point[],
  dst: readonly Point[],
): SimilarityTransform2D {
  if (src.length !== dst.length) {
    throw new Error('Source and destination landmark counts must match');
  }
  if (src.length < 2) {
    throw new Error('Need at least two landmark pairs');
  }

  const n = src.length;
  let mx = 0;
  let my = 0;
  let mxp = 0;
  let myp = 0;
  for (let i = 0; i < n; i += 1) {
    const s = src[i];
    const d = dst[i];
    if (!s || !d) {
      throw new Error('Missing landmark');
    }
    mx += s.x;
    my += s.y;
    mxp += d.x;
    myp += d.y;
  }
  mx /= n;
  my /= n;
  mxp /= n;
  myp /= n;

  let srcVar = 0;
  let c00 = 0;
  let c01 = 0;
  let c10 = 0;
  let c11 = 0;
  for (let i = 0; i < n; i += 1) {
    const s = src[i];
    const d = dst[i];
    if (!s || !d) {
      throw new Error('Missing landmark');
    }
    const x = s.x - mx;
    const y = s.y - my;
    const xp = d.x - mxp;
    const yp = d.y - myp;
    srcVar += x * x + y * y;
    c00 += xp * x;
    c01 += xp * y;
    c10 += yp * x;
    c11 += yp * y;
  }
  srcVar /= n;
  c00 /= n;
  c01 /= n;
  c10 /= n;
  c11 /= n;

  if (srcVar < DEGENERATE_EPS) {
    throw new Error('Degenerate landmarks: source variance too small');
  }

  const svd = svd2x2(c00, c01, c10, c11);
  const detU = svd.u00 * svd.u11 - svd.u01 * svd.u10;
  const detV = svd.v00 * svd.v11 - svd.v01 * svd.v10;
  const det = detU * detV;
  const m1 = det < 0 ? -1 : 1;

  // R = U * diag(1, m1) * V^T
  const r00 = svd.u00 * svd.v00 + svd.u01 * m1 * svd.v01;
  const r01 = svd.u00 * svd.v10 + svd.u01 * m1 * svd.v11;
  const r10 = svd.u10 * svd.v00 + svd.u11 * m1 * svd.v01;
  const r11 = svd.u10 * svd.v10 + svd.u11 * m1 * svd.v11;

  const scale = (svd.s0 + m1 * svd.s1) / srcVar;
  if (!Number.isFinite(scale) || Math.abs(scale) < DEGENERATE_EPS) {
    throw new Error('Degenerate landmarks: scale too small');
  }

  const e = mxp - scale * (r00 * mx + r01 * my);
  const f = myp - scale * (r10 * mx + r11 * my);

  return {
    a: scale * r00,
    b: scale * r10,
    c: scale * r01,
    d: scale * r11,
    e,
    f,
  };
}

/** Apply a similarity transform to a point. */
export function applySimilarityTransform(
  t: SimilarityTransform2D,
  p: Point,
): Point {
  return {
    x: t.a * p.x + t.c * p.y + t.e,
    y: t.b * p.x + t.d * p.y + t.f,
  };
}

/**
 * Adjust a forward similarity (src→dst) for HTML canvas setTransform so that
 * integer-pixel OpenCV warpAffine sampling matches canvas corner-based pixels.
 *
 * OpenCV treats integer coordinates as pixel centres; canvas treats (0,0) as the
 * top-left corner (centre at 0.5). Matching both source and destination centres:
 *   e' = e + 0.5 − 0.5·(a + c)
 *   f' = f + 0.5 − 0.5·(b + d)
 */
export function toCanvasAlignmentTransform(
  t: SimilarityTransform2D,
): SimilarityTransform2D {
  return {
    a: t.a,
    b: t.b,
    c: t.c,
    d: t.d,
    e: t.e + 0.5 - 0.5 * (t.a + t.c),
    f: t.f + 0.5 - 0.5 * (t.b + t.d),
  };
}

/**
 * Align a face from an ImageBitmap into a 112×112 embedding tensor.
 * Uses canvas setTransform + drawImage, then RGB normalisation.
 */
export function alignFaceFromImageBitmap(
  image: ImageBitmap,
  landmarks: readonly Point[],
): Float32Array {
  if (landmarks.length !== 5) {
    throw new Error('Expected 5 landmarks');
  }
  const transform = toCanvasAlignmentTransform(
    estimateSimilarityTransform(landmarks, ARCFACE_TEMPLATE),
  );

  const canvas = document.createElement('canvas');
  canvas.width = ALIGN_SIZE;
  canvas.height = ALIGN_SIZE;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Could not create canvas 2D context for face alignment');
  }

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.setTransform(
    transform.a,
    transform.b,
    transform.c,
    transform.d,
    transform.e,
    transform.f,
  );
  ctx.drawImage(image, 0, 0);

  // Reset before read; getImageData ignores the current transform for the
  // bitmap contents but some engines are picky about dirty regions.
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  const pixels = ctx.getImageData(0, 0, ALIGN_SIZE, ALIGN_SIZE);
  return rgbaAlignedToTensor(pixels.data);
}

/** Convert a 112×112 RGBA crop into the embedder NCHW RGB tensor. */
export function rgbaAlignedToTensor(
  rgba: Uint8ClampedArray | Uint8Array,
): Float32Array {
  const plane = ALIGN_SIZE * ALIGN_SIZE;
  if (rgba.length < plane * 4) {
    throw new Error('Aligned RGBA buffer is too short');
  }
  const out = new Float32Array(1 * 3 * plane);
  for (let i = 0; i < plane; i += 1) {
    const r = rgba[i * 4] ?? 0;
    const g = rgba[i * 4 + 1] ?? 0;
    const b = rgba[i * 4 + 2] ?? 0;
    out[i] = (r / 255 - 0.5) / 0.5;
    out[plane + i] = (g / 255 - 0.5) / 0.5;
    out[2 * plane + i] = (b / 255 - 0.5) / 0.5;
  }
  return out;
}

/** Analytic SVD for a 2×2 matrix [[m00,m01],[m10,m11]] = U S V^T. */
function svd2x2(
  m00: number,
  m01: number,
  m10: number,
  m11: number,
): {
  u00: number;
  u01: number;
  u10: number;
  u11: number;
  s0: number;
  s1: number;
  v00: number;
  v01: number;
  v10: number;
  v11: number;
} {
  // A^T A eigenvalues give singular values squared and V.
  const ata00 = m00 * m00 + m10 * m10;
  const ata01 = m00 * m01 + m10 * m11;
  const ata11 = m01 * m01 + m11 * m11;

  const trace = ata00 + ata11;
  const diff = ata00 - ata11;
  const disc = Math.sqrt(Math.max(diff * diff + 4 * ata01 * ata01, 0));
  const lambda0 = Math.max((trace + disc) / 2, 0);
  const lambda1 = Math.max((trace - disc) / 2, 0);

  let v00: number;
  let v01: number;
  let v10: number;
  let v11: number;
  if (Math.abs(ata01) > DEGENERATE_EPS) {
    v00 = lambda0 - ata11;
    v10 = ata01;
    const n0 = Math.hypot(v00, v10) || 1;
    v00 /= n0;
    v10 /= n0;
    v01 = lambda1 - ata11;
    v11 = ata01;
    const n1 = Math.hypot(v01, v11) || 1;
    v01 /= n1;
    v11 /= n1;
  } else {
    // Already diagonal in the A^T A basis.
    if (ata00 >= ata11) {
      v00 = 1;
      v10 = 0;
      v01 = 0;
      v11 = 1;
    } else {
      v00 = 0;
      v10 = 1;
      v01 = 1;
      v11 = 0;
    }
  }

  // Ensure V is a rotation (det ≥ 0) before U absorbs the sign via M later.
  if (v00 * v11 - v01 * v10 < 0) {
    v01 = -v01;
    v11 = -v11;
  }

  const s0 = Math.sqrt(lambda0);
  const s1 = Math.sqrt(lambda1);

  // U columns = A V / s
  let u00: number;
  let u10: number;
  let u01: number;
  let u11: number;
  if (s0 > DEGENERATE_EPS) {
    u00 = (m00 * v00 + m01 * v10) / s0;
    u10 = (m10 * v00 + m11 * v10) / s0;
  } else {
    u00 = 1;
    u10 = 0;
  }
  if (s1 > DEGENERATE_EPS) {
    u01 = (m00 * v01 + m01 * v11) / s1;
    u11 = (m10 * v01 + m11 * v11) / s1;
  } else {
    // Orthogonal complement of first U column.
    u01 = -u10;
    u11 = u00;
  }

  const uNorm0 = Math.hypot(u00, u10) || 1;
  u00 /= uNorm0;
  u10 /= uNorm0;
  const uNorm1 = Math.hypot(u01, u11) || 1;
  u01 /= uNorm1;
  u11 /= uNorm1;

  return { u00, u01, u10, u11, s0, s1, v00, v01, v10, v11 };
}
