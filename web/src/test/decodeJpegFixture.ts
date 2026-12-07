import { readFileSync } from 'node:fs';

import { decode as decodeJpeg } from 'jpeg-js';

/** Load a JPEG fixture into an RGBA buffer for Node integration tests. */
export function loadJpegRgba(absolutePath: string): {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
} {
  const jpegData = readFileSync(absolutePath);
  const decoded = decodeJpeg(jpegData, { useTArray: true });
  return {
    rgba: new Uint8ClampedArray(decoded.data),
    width: decoded.width,
    height: decoded.height,
  };
}
