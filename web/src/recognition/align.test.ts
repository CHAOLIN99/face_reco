import { describe, expect, it } from 'vitest';

import type { Point } from '../detection/types';
import {
  applySimilarityTransform,
  estimateSimilarityTransform,
  toCanvasAlignmentTransform,
} from './align';
import { ARCFACE_TEMPLATE } from './constants';

function rotateScaleTranslate(
  p: Point,
  angleRad: number,
  scale: number,
  tx: number,
  ty: number,
): Point {
  const c = Math.cos(angleRad);
  const s = Math.sin(angleRad);
  return {
    x: scale * (c * p.x - s * p.y) + tx,
    y: scale * (s * p.x + c * p.y) + ty,
  };
}

describe('estimateSimilarityTransform', () => {
  it('recovers a known rotation, scale, and translation', () => {
    const angle = Math.PI / 7;
    const scale = 1.35;
    const tx = 12.5;
    const ty = -8.25;
    const src = ARCFACE_TEMPLATE.map((p) =>
      rotateScaleTranslate(p, angle, scale, tx, ty),
    );

    // dest = template; src = transformed template → estimate maps src → dest
    // which is the inverse of the applied transform. Instead estimate src→applied
    // by using applied points as destination.
    const dst = src;
    const original = [...ARCFACE_TEMPLATE];
    const t = estimateSimilarityTransform(original, dst);

    const c = Math.cos(angle);
    const s = Math.sin(angle);
    expect(t.a).toBeCloseTo(scale * c, 10);
    expect(t.b).toBeCloseTo(scale * s, 10);
    expect(t.c).toBeCloseTo(scale * -s, 10);
    expect(t.d).toBeCloseTo(scale * c, 10);
    expect(t.e).toBeCloseTo(tx, 10);
    expect(t.f).toBeCloseTo(ty, 10);

    for (let i = 0; i < original.length; i += 1) {
      const p = original[i];
      const expected = dst[i];
      if (!p || !expected) {
        throw new Error('missing point');
      }
      const got = applySimilarityTransform(t, p);
      expect(got.x).toBeCloseTo(expected.x, 9);
      expect(got.y).toBeCloseTo(expected.y, 9);
    }
  });

  it('rejects coincident landmarks as degenerate', () => {
    const src: Point[] = [
      { x: 1, y: 1 },
      { x: 1, y: 1 },
      { x: 1, y: 1 },
      { x: 1, y: 1 },
      { x: 1, y: 1 },
    ];
    const dst = [...ARCFACE_TEMPLATE];
    expect(() => estimateSimilarityTransform(src, dst)).toThrow(/degenerate/i);
  });

  it('rejects mismatched landmark counts', () => {
    expect(() =>
      estimateSimilarityTransform(
        [{ x: 0, y: 0 }],
        [
          { x: 0, y: 0 },
          { x: 1, y: 1 },
        ],
      ),
    ).toThrow(/match/i);
  });

  it('does not fit a reflection for a mirrored landmark set (det > 0)', () => {
    // Mirror the template about x = 56 (midpoint of 112 crop).
    const mirrored = ARCFACE_TEMPLATE.map((p) => ({
      x: 112 - p.x,
      y: p.y,
    }));
    const t = estimateSimilarityTransform(mirrored, [...ARCFACE_TEMPLATE]);
    const det = t.a * t.d - t.b * t.c;
    expect(det).toBeGreaterThan(0);
  });
});

describe('toCanvasAlignmentTransform', () => {
  it('leaves identity and pure translation unchanged', () => {
    const identity = toCanvasAlignmentTransform({
      a: 1,
      b: 0,
      c: 0,
      d: 1,
      e: 0,
      f: 0,
    });
    expect(identity.e).toBeCloseTo(0, 12);
    expect(identity.f).toBeCloseTo(0, 12);

    const translated = toCanvasAlignmentTransform({
      a: 1,
      b: 0,
      c: 0,
      d: 1,
      e: 5,
      f: -3,
    });
    expect(translated.e).toBeCloseTo(5, 12);
    expect(translated.f).toBeCloseTo(-3, 12);
  });

  it('uses e += 0.5 - 0.5*(a+c) and f += 0.5 - 0.5*(b+d)', () => {
    // OpenCV centres vs canvas corners: both src and dst need ±0.5, which
    // collapses to e' = e + 0.5 − 0.5(a+c) (and likewise for f).
    const t = { a: 2, b: 0.5, c: -0.25, d: 1.5, e: 10, f: -4 };
    const canvas = toCanvasAlignmentTransform(t);
    expect(canvas.a).toBe(t.a);
    expect(canvas.b).toBe(t.b);
    expect(canvas.c).toBe(t.c);
    expect(canvas.d).toBe(t.d);
    expect(canvas.e).toBeCloseTo(t.e + 0.5 - 0.5 * (t.a + t.c), 12);
    expect(canvas.f).toBeCloseTo(t.f + 0.5 - 0.5 * (t.b + t.d), 12);
  });

  it('maps OpenCV integer centres to canvas corner centres for scale-2', () => {
    // OpenCV: src centre (0,0) → dst centre (0,0) under scale-2 about origin
    // would be wrong for scale about 0; use M = scale 2, translate 0.
    // OpenCV centre src (xs,ys)=(1,1) → dst (2,2).
    // Canvas centre src (1.5,1.5) under adjusted M should land at dst centre (2.5,2.5).
    const opencv = { a: 2, b: 0, c: 0, d: 2, e: 0, f: 0 };
    const canvas = toCanvasAlignmentTransform(opencv);
    const xs = 1;
    const ys = 1;
    const dstCx =
      canvas.a * (xs + 0.5) + canvas.c * (ys + 0.5) + canvas.e;
    const dstCy =
      canvas.b * (xs + 0.5) + canvas.d * (ys + 0.5) + canvas.f;
    const opencvDstX = opencv.a * xs + opencv.c * ys + opencv.e;
    const opencvDstY = opencv.b * xs + opencv.d * ys + opencv.f;
    expect(dstCx).toBeCloseTo(opencvDstX + 0.5, 12);
    expect(dstCy).toBeCloseTo(opencvDstY + 0.5, 12);
  });
});
