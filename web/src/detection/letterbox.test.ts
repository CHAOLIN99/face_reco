import { describe, expect, it } from 'vitest';

import {
  computeLetterbox,
  mapDetectionsToOriginal,
  mapPointToOriginal,
} from './letterbox';
import type { FaceDetection } from './types';

describe('letterbox mapping', () => {
  it('preserves aspect ratio and pads to the target size', () => {
    const info = computeLetterbox(800, 400, 640, 640);
    expect(info.scale).toBeCloseTo(640 / 800, 6);
    expect(info.contentWidth).toBe(640);
    expect(info.contentHeight).toBe(320);
    expect(info.padWidth).toBe(640);
    expect(info.padHeight).toBe(640);
  });

  it('maps model-space points with content size when rounding matters', () => {
    // Independently computed: scale = min(640/1001, 640/333) = 640/1001
    const expectedScale = 640 / 1001;
    const expectedContentWidth = Math.round(1001 * expectedScale); // 640
    const expectedContentHeight = Math.round(333 * expectedScale); // 213

    const info = computeLetterbox(1001, 333, 640, 640);
    expect(info.scale).toBe(expectedScale);
    expect(info.contentWidth).toBe(expectedContentWidth);
    expect(info.contentHeight).toBe(expectedContentHeight);

    const modelPoint = { x: 160, y: 80 };
    const original = mapPointToOriginal(modelPoint, info);
    expect(original.x).toBeCloseTo(
      (160 * 1001) / expectedContentWidth,
      5,
    );
    expect(original.y).toBeCloseTo(
      (80 * 333) / expectedContentHeight,
      5,
    );
  });

  it('maps detection boxes and landmarks with contentWidth/Height', () => {
    const info = computeLetterbox(320, 640, 640, 640);
    const scaleX = info.originalWidth / info.contentWidth;
    const scaleY = info.originalHeight / info.contentHeight;
    const det: FaceDetection = {
      score: 0.9,
      box: { x: 10, y: 20, width: 30, height: 40 },
      landmarks: [
        { x: 12, y: 22 },
        { x: 28, y: 22 },
        { x: 20, y: 30 },
        { x: 14, y: 40 },
        { x: 26, y: 40 },
      ],
    };
    const [mapped] = mapDetectionsToOriginal([det], info);
    if (!mapped) throw new Error('expected mapped detection');
    expect(mapped.box.x).toBeCloseTo(10 * scaleX, 5);
    expect(mapped.box.width).toBeCloseTo(30 * scaleX, 5);
    expect(mapped.landmarks[2]?.x).toBeCloseTo(20 * scaleX, 5);
    expect(mapped.landmarks[2]?.y).toBeCloseTo(30 * scaleY, 5);
  });
});
