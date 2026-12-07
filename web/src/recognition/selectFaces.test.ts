import { describe, expect, it } from 'vitest';

import type { FaceDetection } from '../detection/types';
import { MIN_FACE_SIDE_PX } from './constants';
import {
  isFaceTooSmall,
  selectFacesForRecognition,
  TOO_SMALL_LABEL,
} from './selectFaces';

function face(
  width: number,
  height: number,
  score = 0.95,
  x = 0,
  y = 0,
): FaceDetection {
  return {
    box: { x, y, width, height },
    landmarks: [
      { x: x + width * 0.3, y: y + height * 0.35 },
      { x: x + width * 0.7, y: y + height * 0.35 },
      { x: x + width * 0.5, y: y + height * 0.55 },
      { x: x + width * 0.35, y: y + height * 0.75 },
      { x: x + width * 0.65, y: y + height * 0.75 },
    ],
    score,
  };
}

describe('selectFaces / min face height', () => {
  it(`treats box height below ${MIN_FACE_SIDE_PX}px as too small`, () => {
    expect(isFaceTooSmall(face(200, MIN_FACE_SIDE_PX - 1))).toBe(true);
    expect(isFaceTooSmall(face(200, MIN_FACE_SIDE_PX))).toBe(false);
    expect(isFaceTooSmall(face(10, MIN_FACE_SIDE_PX))).toBe(false);
  });

  it('exposes the shared too-small label for recognition UI', () => {
    expect(TOO_SMALL_LABEL).toBe('Too small to recognise');
  });

  it('caps recognition candidates at the largest faces', () => {
    const faces = [
      face(40, 40, 0.9, 0, 0),
      face(100, 100, 0.9, 10, 10),
      face(80, 80, 0.9, 20, 20),
    ];
    const selected = selectFacesForRecognition(faces, 2);
    expect(selected).toHaveLength(2);
    expect(selected[0]?.box.width).toBe(100);
    expect(selected[1]?.box.width).toBe(80);
  });
});
