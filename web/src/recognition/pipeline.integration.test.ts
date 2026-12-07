/** @vitest-environment node */
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import * as ort from 'onnxruntime-node';
import { describe, expect, it } from 'vitest';

import {
  MODEL_INPUT_NAME as DETECT_INPUT_NAME,
  MODEL_PATH as DETECT_MODEL_PATH,
  SCORE_THRESHOLD_DEFAULT,
} from '../detection/constants';
import type { ModelOutputs } from '../detection/decode';
import { detectionsFromOutputs } from '../detection/postprocess';
import { preprocessRgbaBuffer } from '../detection/test/preprocessRgbaBuffer';
import type { FaceDetection, TensorView } from '../detection/types';
import { loadJpegRgba } from '../test/decodeJpegFixture';
import { warpRgbaToAlignedTensor } from '../test/warpRgbaToAlignedTensor';
import { rgbaAlignedToTensor } from './align';
import {
  ALIGN_SIZE,
  EMBEDDING_DIM,
  MODEL_INPUT_NAME,
  MODEL_OUTPUT_NAME,
  MODEL_PATH,
} from './constants';
import { cosineSimilarity, l2Normalize } from './match';

const root = join(dirname(fileURLToPath(import.meta.url)), '../..');
const fixturesDir = join(root, 'src/test/fixtures');
const detectModelPath = join(root, 'public', DETECT_MODEL_PATH);
const embedModelPath = join(root, 'public', MODEL_PATH);

function toView(tensor: ort.Tensor): TensorView {
  if (!(tensor.data instanceof Float32Array)) {
    throw new Error('expected float32');
  }
  return { data: tensor.data, dims: tensor.dims };
}

function horizontalFlipRgba(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(rgba.length);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const src = (y * width + x) * 4;
      const dst = (y * width + (width - 1 - x)) * 4;
      out[dst] = rgba[src] ?? 0;
      out[dst + 1] = rgba[src + 1] ?? 0;
      out[dst + 2] = rgba[src + 2] ?? 0;
      out[dst + 3] = rgba[src + 3] ?? 0;
    }
  }
  return out;
}

async function detectFacesInRgba(
  session: ort.InferenceSession,
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): Promise<FaceDetection[]> {
  const { tensor, dims, letterbox } = preprocessRgbaBuffer(rgba, width, height);
  const input = new ort.Tensor('float32', tensor, dims);
  const result = await session.run({ [DETECT_INPUT_NAME]: input });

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
  return faces;
}

async function embedTensor(
  session: ort.InferenceSession,
  tensor: Float32Array,
): Promise<Float32Array> {
  const input = new ort.Tensor('float32', tensor, [1, 3, ALIGN_SIZE, ALIGN_SIZE]);
  const result = await session.run({ [MODEL_INPUT_NAME]: input });
  const out = result[MODEL_OUTPUT_NAME];
  if (!out || !(out instanceof ort.Tensor) || !(out.data instanceof Float32Array)) {
    throw new Error('embedding missing');
  }
  expect(out.dims).toEqual([1, EMBEDDING_DIM]);
  return l2Normalize(out.data);
}

describe('detect → align → embed pipeline', () => {
  it('same identity (mirror) stays high; other identity stays low', async () => {
    const detectSession = await ort.InferenceSession.create(detectModelPath);
    const embedSession = await ort.InferenceSession.create(
      new Uint8Array(readFileSync(embedModelPath)),
    );

    const one = loadJpegRgba(join(fixturesDir, 'synthetic_one_face.jpg'));
    const faces = await detectFacesInRgba(
      detectSession,
      one.rgba,
      one.width,
      one.height,
    );
    expect(faces).toHaveLength(1);
    const face = faces[0];
    if (!face) {
      throw new Error('expected one face');
    }

    const tensorA = warpRgbaToAlignedTensor(
      one.rgba,
      one.width,
      one.height,
      face.landmarks,
    );
    const embA = await embedTensor(embedSession, tensorA);

    const flipped = horizontalFlipRgba(one.rgba, one.width, one.height);
    const facesFlip = await detectFacesInRgba(
      detectSession,
      flipped,
      one.width,
      one.height,
    );
    expect(facesFlip).toHaveLength(1);
    const faceFlip = facesFlip[0];
    if (!faceFlip) {
      throw new Error('expected one flipped face');
    }
    const tensorFlip = warpRgbaToAlignedTensor(
      flipped,
      one.width,
      one.height,
      faceFlip.landmarks,
    );
    const embFlip = await embedTensor(embedSession, tensorFlip);

    const mirrorCosine = cosineSimilarity(embA, embFlip);
    console.log(`pipeline mirror cosine: ${mirrorCosine.toFixed(6)}`);
    expect(mirrorCosine).toBeGreaterThan(0.8);

    const other = loadJpegRgba(join(fixturesDir, 'aligned_identity_b.jpg'));
    expect(other.width).toBe(ALIGN_SIZE);
    expect(other.height).toBe(ALIGN_SIZE);
    const embB = await embedTensor(
      embedSession,
      rgbaAlignedToTensor(other.rgba),
    );
    const otherCosine = cosineSimilarity(embA, embB);
    console.log(`pipeline other-identity cosine: ${otherCosine.toFixed(6)}`);
    expect(otherCosine).toBeLessThan(0.4);
  }, 180_000);
});
