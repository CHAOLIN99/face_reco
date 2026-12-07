/** @vitest-environment node */
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import * as ort from 'onnxruntime-node';
import { describe, expect, it } from 'vitest';

import { loadJpegRgba } from '../test/decodeJpegFixture';
import {
  MODEL_INPUT_NAME,
  MODEL_PATH,
  SCORE_THRESHOLD_DEFAULT,
} from './constants';
import type { ModelOutputs } from './decode';
import { detectionsFromOutputs } from './postprocess';
import { preprocessRgbaBuffer } from './test/preprocessRgbaBuffer';
import type { TensorView } from './types';

const root = join(dirname(fileURLToPath(import.meta.url)), '../..');
const fixturesDir = join(root, 'src/test/fixtures');
const modelPath = join(root, 'public', MODEL_PATH);

function toView(tensor: ort.Tensor): TensorView {
  if (!(tensor.data instanceof Float32Array)) {
    throw new Error('expected float32');
  }
  return { data: tensor.data, dims: tensor.dims };
}

async function detectFixture(
  session: ort.InferenceSession,
  fileName: string,
): Promise<number> {
  const { rgba, width, height } = loadJpegRgba(join(fixturesDir, fileName));
  const { tensor, dims, letterbox } = preprocessRgbaBuffer(rgba, width, height);
  const input = new ort.Tensor('float32', tensor, dims);
  const result = await session.run({ [MODEL_INPUT_NAME]: input });

  function out(name: keyof ModelOutputs): TensorView {
    const value = result[name];
    if (!value || !(value instanceof ort.Tensor)) {
      throw new Error(`missing output ${name}`);
    }
    return toView(value);
  }

  const outputs: ModelOutputs = {
    cls_8: out('cls_8'),
    cls_16: out('cls_16'),
    cls_32: out('cls_32'),
    obj_8: out('obj_8'),
    obj_16: out('obj_16'),
    obj_32: out('obj_32'),
    bbox_8: out('bbox_8'),
    bbox_16: out('bbox_16'),
    bbox_32: out('bbox_32'),
    kps_8: out('kps_8'),
    kps_16: out('kps_16'),
    kps_32: out('kps_32'),
  };

  const { faces } = detectionsFromOutputs(
    outputs,
    letterbox,
    SCORE_THRESHOLD_DEFAULT,
  );
  return faces.length;
}

describe('YuNet synthetic fixtures (app preprocess/postprocess)', () => {
  it('detects exactly 1 face in synthetic_one_face.jpg', async () => {
    const session = await ort.InferenceSession.create(modelPath);
    await expect(detectFixture(session, 'synthetic_one_face.jpg')).resolves.toBe(
      1,
    );
  });

  it('detects exactly 3 faces in synthetic_three_faces.jpg', async () => {
    const session = await ort.InferenceSession.create(modelPath);
    await expect(
      detectFixture(session, 'synthetic_three_faces.jpg'),
    ).resolves.toBe(3);
  });
});
