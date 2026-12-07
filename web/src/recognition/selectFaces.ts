import type { FaceDetection } from '../detection/types';
import { MAX_RECOGNIZE_FACES, MIN_FACE_SIDE_PX } from './constants';

export const TOO_SMALL_LABEL = 'Too small to recognise';

function faceArea(face: FaceDetection): number {
  return Math.max(0, face.box.width) * Math.max(0, face.box.height);
}

export function faceKey(face: FaceDetection): string {
  return [
    face.box.x.toFixed(2),
    face.box.y.toFixed(2),
    face.box.width.toFixed(2),
    face.box.height.toFixed(2),
    face.score.toFixed(4),
  ].join(':');
}

/** Largest boxes first, capped at MAX_RECOGNIZE_FACES. */
export function selectFacesForRecognition(
  faces: readonly FaceDetection[],
  limit: number = MAX_RECOGNIZE_FACES,
): FaceDetection[] {
  return [...faces]
    .sort((a, b) => faceArea(b) - faceArea(a))
    .slice(0, limit);
}

/**
 * True when the face box height is below the shared enrollment/recognition
 * minimum (MIN_FACE_SIDE_PX) in original image pixels.
 */
export function isFaceTooSmall(face: FaceDetection): boolean {
  return face.box.height < MIN_FACE_SIDE_PX;
}
