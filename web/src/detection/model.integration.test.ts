/** @vitest-environment node */
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import * as ort from 'onnxruntime-node';
import { describe, expect, it } from 'vitest';

import {
  MODEL_INPUT_HEIGHT,
  MODEL_INPUT_NAME,
  MODEL_INPUT_WIDTH,
  MODEL_PATH,
  OUTPUT_NAMES,
  SCORE_THRESHOLD_DEFAULT,
} from './constants';
import type { ModelOutputs } from './decode';
import { detectionsFromOutputs } from './postprocess';
import { preprocessRgbaBuffer } from './test/preprocessRgbaBuffer';
import type { TensorView } from './types';

const root = join(dirname(fileURLToPath(import.meta.url)), '../..');
const modelPath = join(root, 'public', MODEL_PATH);

function toView(tensor: ort.Tensor): TensorView {
  if (!(tensor.data instanceof Float32Array)) {
    throw new Error('expected float32');
  }
  return { data: tensor.data, dims: tensor.dims };
}

describe('YuNet model integration (onnxruntime-node)', () => {
  it('exposes the expected input/output names and shapes', async () => {
    const session = await ort.InferenceSession.create(modelPath);
    expect(session.inputNames).toEqual([MODEL_INPUT_NAME]);
    expect(session.outputNames).toEqual([...OUTPUT_NAMES]);

    const inputMeta = session.inputMetadata[0];
    expect(inputMeta?.isTensor).toBe(true);
    if (!inputMeta || !inputMeta.isTensor) {
      throw new Error('expected tensor input metadata');
    }
    expect(inputMeta.shape).toEqual([
      1,
      3,
      MODEL_INPUT_HEIGHT,
      MODEL_INPUT_WIDTH,
    ]);

    const expectedCounts: Record<string, number> = {
      cls_8: 6400,
      cls_16: 1600,
      cls_32: 400,
      obj_8: 6400,
      obj_16: 1600,
      obj_32: 400,
      bbox_8: 6400,
      bbox_16: 1600,
      bbox_32: 400,
      kps_8: 6400,
      kps_16: 1600,
      kps_32: 400,
    };
    const lastDims: Record<string, number> = {
      cls_8: 1,
      cls_16: 1,
      cls_32: 1,
      obj_8: 1,
      obj_16: 1,
      obj_32: 1,
      bbox_8: 4,
      bbox_16: 4,
      bbox_32: 4,
      kps_8: 10,
      kps_16: 10,
      kps_32: 10,
    };

    for (const meta of session.outputMetadata) {
      expect(meta.isTensor).toBe(true);
      if (!meta.isTensor) {
        throw new Error(`expected tensor output metadata for ${meta.name}`);
      }
      const count = expectedCounts[meta.name];
      const last = lastDims[meta.name];
      expect(count).toBeDefined();
      expect(last).toBeDefined();
      expect(meta.shape).toEqual([1, count, last]);
    }
  });

  it('yields 0 faces on a uniform gray image', async () => {
    const session = await ort.InferenceSession.create(modelPath);
    const width = 320;
    const height = 240;
    const rgba = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < width * height; i += 1) {
      rgba[i * 4] = 128;
      rgba[i * 4 + 1] = 128;
      rgba[i * 4 + 2] = 128;
      rgba[i * 4 + 3] = 255;
    }

    const { tensor, dims, letterbox } = preprocessRgbaBuffer(
      rgba,
      width,
      height,
    );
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
    expect(faces).toHaveLength(0);
  });
});
