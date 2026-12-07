/** @vitest-environment node */
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import * as ortNode from 'onnxruntime-node';
import { describe, expect, it } from 'vitest';

import { loadJpegRgba } from '../test/decodeJpegFixture';
import { rgbaAlignedToTensor } from './align';
import {
  ALIGN_SIZE,
  EMBEDDING_DIM,
  MODEL_INPUT_NAME,
  MODEL_OUTPUT_NAME,
  MODEL_PATH,
} from './constants';
import { cosineSimilarity } from './match';

const root = join(dirname(fileURLToPath(import.meta.url)), '../..');
const modelPath = join(root, 'public', MODEL_PATH);
const fixturePathA = join(root, 'src/test/fixtures/aligned_identity_a.jpg');
const fixturePathB = join(root, 'src/test/fixtures/aligned_identity_b.jpg');

/** WASM vs native ORT can differ by a few ulps on DequantizeLinear paths. */
const WEB_VS_NODE_MAX_ABS = 1e-3;
/** Same-identity flip must beat a different crop by a clear margin. */
const FLIP_VS_OTHER_MARGIN = 0.2;

type OrtWebModule = typeof import('onnxruntime-web/wasm');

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

async function loadOrtWebWasm(): Promise<OrtWebModule> {
  const require = createRequire(import.meta.url);
  const mjsPath = require.resolve(
    'onnxruntime-web/ort-wasm-simd-threaded.mjs',
  );
  const wasmPath = require.resolve(
    'onnxruntime-web/ort-wasm-simd-threaded.wasm',
  );
  // Extern-wasm build (not the inlined bundle) so wasmPaths work under Node.
  const ortEntry = join(dirname(mjsPath), 'ort.wasm.min.mjs');
  const ortWeb = (await import(pathToFileURL(ortEntry).href)) as OrtWebModule;
  ortWeb.env.wasm.numThreads = 1;
  ortWeb.env.wasm.wasmPaths = {
    mjs: pathToFileURL(mjsPath).href,
    wasm: pathToFileURL(wasmPath).href,
  };
  return ortWeb;
}

describe('HSFace300K embedder (onnxruntime-web WASM)', () => {
  it('runs one aligned fixture and matches onnxruntime-node', async () => {
    const { rgba, width, height } = loadJpegRgba(fixturePathA);
    expect(width).toBe(ALIGN_SIZE);
    expect(height).toBe(ALIGN_SIZE);
    const tensorData = rgbaAlignedToTensor(rgba);
    const dims: [number, number, number, number] = [
      1,
      3,
      ALIGN_SIZE,
      ALIGN_SIZE,
    ];
    const modelBytes = new Uint8Array(readFileSync(modelPath));

    const nodeSession = await ortNode.InferenceSession.create(modelBytes);
    const nodeInput = new ortNode.Tensor('float32', tensorData, dims);
    const nodeResult = await nodeSession.run({ [MODEL_INPUT_NAME]: nodeInput });
    const nodeOut = nodeResult[MODEL_OUTPUT_NAME];
    expect(nodeOut).toBeDefined();
    if (!(nodeOut instanceof ortNode.Tensor)) {
      throw new Error('node embedding missing');
    }
    expect(nodeOut.dims).toEqual([1, EMBEDDING_DIM]);
    if (!(nodeOut.data instanceof Float32Array)) {
      throw new Error('expected float32 embedding from node');
    }

    const ortWeb = await loadOrtWebWasm();
    const webSession = await ortWeb.InferenceSession.create(modelBytes, {
      executionProviders: ['wasm'],
    });
    const webInput = new ortWeb.Tensor('float32', tensorData.slice(), dims);
    const webResult = await webSession.run({ [MODEL_INPUT_NAME]: webInput });
    const webOut = webResult[MODEL_OUTPUT_NAME];
    expect(webOut).toBeDefined();
    if (!(webOut instanceof ortWeb.Tensor)) {
      throw new Error('web embedding missing');
    }
    expect(webOut.dims).toEqual([1, EMBEDDING_DIM]);
    if (!(webOut.data instanceof Float32Array)) {
      throw new Error('expected float32 embedding from web');
    }

    let maxAbs = 0;
    for (let i = 0; i < EMBEDDING_DIM; i += 1) {
      maxAbs = Math.max(
        maxAbs,
        Math.abs((webOut.data[i] ?? 0) - (nodeOut.data[i] ?? 0)),
      );
    }
    // Surfaced for export verification reports.
    console.log(`onnxruntime-web vs node max abs diff: ${maxAbs}`);
    expect(maxAbs).toBeLessThanOrEqual(WEB_VS_NODE_MAX_ABS);
  }, 120_000);

  it('flip(a) is closer to a than different-identity b', async () => {
    const a = loadJpegRgba(fixturePathA);
    const b = loadJpegRgba(fixturePathB);
    const flipA = horizontalFlipRgba(a.rgba, a.width, a.height);
    const modelBytes = new Uint8Array(readFileSync(modelPath));
    const session = await ortNode.InferenceSession.create(modelBytes);
    const dims: [number, number, number, number] = [
      1,
      3,
      ALIGN_SIZE,
      ALIGN_SIZE,
    ];

    async function embed(rgba: Uint8ClampedArray): Promise<Float32Array> {
      const input = new ortNode.Tensor(
        'float32',
        rgbaAlignedToTensor(rgba),
        dims,
      );
      const result = await session.run({ [MODEL_INPUT_NAME]: input });
      const out = result[MODEL_OUTPUT_NAME];
      if (!(out instanceof ortNode.Tensor) || !(out.data instanceof Float32Array)) {
        throw new Error('embedding missing');
      }
      return out.data;
    }

    const embA = await embed(a.rgba);
    const embFlip = await embed(flipA);
    const embB = await embed(b.rgba);
    const flipSim = cosineSimilarity(embA, embFlip);
    const otherSim = cosineSimilarity(embA, embB);
    console.log(
      `flip-vs-other: flip=${flipSim.toFixed(6)} other=${otherSim.toFixed(6)} margin=${(flipSim - otherSim).toFixed(6)}`,
    );
    expect(flipSim).toBeGreaterThan(otherSim + FLIP_VS_OTHER_MARGIN);
  }, 120_000);
});
