import { describe, expect, it } from 'vitest';

import { NMS_THRESHOLD, SCORE_THRESHOLD_MIN, TOP_K } from './constants';
import { filterDetections, nms } from './nms';
import type { FaceDetection } from './types';

function face(
  x: number,
  y: number,
  width: number,
  height: number,
  score: number,
): FaceDetection {
  return {
    box: { x, y, width, height },
    landmarks: [
      { x, y },
      { x, y },
      { x, y },
      { x, y },
      { x, y },
    ],
    score,
  };
}

describe('nms', () => {
  it('keeps non-overlapping boxes', () => {
    const input = [
      face(0, 0, 10, 10, 0.9),
      face(50, 50, 10, 10, 0.8),
    ];
    const out = nms(input, NMS_THRESHOLD, TOP_K);
    expect(out).toHaveLength(2);
  });

  it('suppresses the lower-scoring overlapping box', () => {
    const input = [
      face(0, 0, 10, 10, 0.95),
      face(1, 1, 10, 10, 0.7),
    ];
    const out = nms(input, NMS_THRESHOLD, TOP_K);
    expect(out).toHaveLength(1);
    expect(out[0]?.score).toBeCloseTo(0.95);
  });

  it('applies topK to candidates before suppression', () => {
    // A and B overlap; C and D do not overlap A.
    // OpenCV: take topK=2 candidates (A, B), then suppress → only A kept.
    // Old keep-cap behaviour would keep A then C (two kept results).
    const input = [
      face(0, 0, 10, 10, 0.9),
      face(1, 1, 10, 10, 0.85),
      face(50, 0, 10, 10, 0.8),
      face(100, 0, 10, 10, 0.7),
    ];
    const out = nms(input, NMS_THRESHOLD, 2);
    expect(out).toHaveLength(1);
    expect(out[0]?.score).toBeCloseTo(0.9);
  });

  it('limits non-overlapping candidates to topK', () => {
    const input = [
      face(0, 0, 5, 5, 0.9),
      face(20, 0, 5, 5, 0.8),
      face(40, 0, 5, 5, 0.7),
    ];
    const out = nms(input, NMS_THRESHOLD, 2);
    expect(out).toHaveLength(2);
    expect(out.map((f) => f.score)).toEqual([0.9, 0.8]);
  });
});

describe('filterDetections', () => {
  it('applies score threshold before NMS', () => {
    const input = [
      face(0, 0, 10, 10, 0.95),
      face(100, 100, 10, 10, 0.4),
    ];
    const out = filterDetections(input, SCORE_THRESHOLD_MIN, NMS_THRESHOLD, TOP_K);
    expect(out).toHaveLength(1);
    expect(out[0]?.score).toBeCloseTo(0.95);
  });
});
