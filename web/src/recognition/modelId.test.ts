import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vitest';

import { MODEL_ID } from './constants';

const modelsDir = join(
  dirname(fileURLToPath(import.meta.url)),
  '../../public/models',
);

function sha256File(path: string): string {
  const buf = readFileSync(path);
  return createHash('sha256').update(buf).digest('hex');
}

describe('MODEL_ID tied to shipped embedder', () => {
  it('equals SHA-256 of face_embedding_r18_hsface20k_distill_int8.onnx', () => {
    const path = join(
      modelsDir,
      'face_embedding_r18_hsface20k_distill_int8.onnx',
    );
    expect(sha256File(path)).toBe(MODEL_ID);
  });
});
