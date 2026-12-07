import * as ort from 'onnxruntime-web/wasm';

import ortWasmMjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import ortWasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';

import {
  MODEL_INPUT_HEIGHT,
  MODEL_INPUT_NAME,
  MODEL_INPUT_WIDTH,
  MODEL_PATH,
  OUTPUT_NAMES,
  SCORE_THRESHOLD_DEFAULT,
} from './constants';
import type { ModelOutputs } from './decode';
import { detectionsFromOutputs, type DetectResult } from './postprocess';
import { preprocessImageBitmap } from './preprocess';
import type { TensorView } from './types';

let sessionPromise: Promise<ort.InferenceSession> | null = null;

function assetUrl(relativePath: string): string {
  const base = import.meta.env.BASE_URL;
  const normalized = relativePath.replace(/^\//, '');
  return `${base}${normalized}`;
}

function configureOrt(): void {
  // Same-origin asset URLs from Vite `?url` imports of the installed package files.
  ort.env.wasm.wasmPaths = {
    mjs: ortWasmMjsUrl,
    wasm: ortWasmUrl,
  };
  ort.env.wasm.numThreads = 1;
}

async function getSession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      configureOrt();
      const modelUrl = assetUrl(MODEL_PATH);
      return ort.InferenceSession.create(modelUrl, {
        executionProviders: ['wasm'],
      });
    })();
  }
  try {
    return await sessionPromise;
  } catch (err) {
    sessionPromise = null;
    throw err;
  }
}

/** Eagerly load the model once (singleton). Safe to call multiple times. */
export async function loadDetector(): Promise<void> {
  await getSession();
}

function asFloat32(data: ort.Tensor['data']): Float32Array {
  if (data instanceof Float32Array) {
    return data;
  }
  throw new Error('Expected float32 model outputs');
}

function toView(tensor: ort.Tensor): TensorView {
  return { data: asFloat32(tensor.data), dims: tensor.dims };
}

function requireTensor(
  result: ort.InferenceSession.OnnxValueMapType,
  name: string,
): ort.Tensor {
  const value = result[name];
  if (!value || !(value instanceof ort.Tensor)) {
    throw new Error(`Missing or invalid model output: ${name}`);
  }
  return value;
}

function pickOutputs(result: ort.InferenceSession.OnnxValueMapType): ModelOutputs {
  const out = {} as Record<(typeof OUTPUT_NAMES)[number], TensorView>;
  for (const name of OUTPUT_NAMES) {
    out[name] = toView(requireTensor(result, name));
  }
  return out as ModelOutputs;
}

async function runOnTensor(
  tensorData: Float32Array,
  dims: [number, number, number, number],
  letterbox: DetectResult['letterbox'],
  scoreThreshold: number,
): Promise<DetectResult> {
  const session = await getSession();
  const input = new ort.Tensor('float32', tensorData, dims);
  const feeds: Record<string, ort.Tensor> = {
    [MODEL_INPUT_NAME]: input,
  };
  const result = await session.run(feeds);
  return detectionsFromOutputs(pickOutputs(result), letterbox, scoreThreshold);
}

export async function detectFaces(
  image: ImageBitmap,
  scoreThreshold: number = SCORE_THRESHOLD_DEFAULT,
): Promise<DetectResult> {
  const { tensor, dims, letterbox } = preprocessImageBitmap(
    image,
    MODEL_INPUT_WIDTH,
    MODEL_INPUT_HEIGHT,
  );
  return runOnTensor(tensor, dims, letterbox, scoreThreshold);
}
