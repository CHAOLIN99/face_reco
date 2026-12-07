import * as ort from 'onnxruntime-web/wasm';

import { assetUrl, configureOrt } from '../ortWasm';
import {
  ALIGN_SIZE,
  EMBEDDING_DIM,
  MODEL_INPUT_NAME,
  MODEL_OUTPUT_NAME,
  MODEL_PATH,
} from './constants';
import { l2Normalize } from './match';

let sessionPromise: Promise<ort.InferenceSession> | null = null;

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

/** Lazily load the embedding model once (singleton). Safe to call repeatedly. */
export async function loadEmbedder(): Promise<void> {
  await getSession();
}

function asFloat32(data: ort.Tensor['data']): Float32Array {
  if (data instanceof Float32Array) {
    return data;
  }
  throw new Error('Expected float32 embedding output');
}

function sliceEmbedding(
  data: Float32Array,
  batchIndex: number,
): Float32Array {
  const start = batchIndex * EMBEDDING_DIM;
  const end = start + EMBEDDING_DIM;
  if (end > data.length) {
    throw new Error('Embedding output shorter than expected');
  }
  return l2Normalize(data.subarray(start, end));
}

function assertAlignedTensor(tensor: Float32Array): void {
  const expected = 1 * 3 * ALIGN_SIZE * ALIGN_SIZE;
  if (tensor.length !== expected) {
    throw new Error(
      `Aligned tensor must have ${expected} floats, got ${tensor.length}`,
    );
  }
}

/**
 * Embed one or more aligned face tensors (each [1,3,112,112] float32 RGB).
 * Returns L2-normalised 512-D embeddings in the same order.
 */
export async function embedFaces(
  tensors: readonly Float32Array[],
): Promise<Float32Array[]> {
  if (tensors.length === 0) {
    return [];
  }
  for (const t of tensors) {
    assertAlignedTensor(t);
  }

  const batch = tensors.length;
  const plane = 3 * ALIGN_SIZE * ALIGN_SIZE;
  const packed = new Float32Array(batch * plane);
  for (let i = 0; i < batch; i += 1) {
    const src = tensors[i];
    if (!src) {
      throw new Error('Missing aligned tensor');
    }
    packed.set(src, i * plane);
  }

  const session = await getSession();
  const input = new ort.Tensor('float32', packed, [
    batch,
    3,
    ALIGN_SIZE,
    ALIGN_SIZE,
  ]);
  const result = await session.run({ [MODEL_INPUT_NAME]: input });
  const out = result[MODEL_OUTPUT_NAME];
  if (!out || !(out instanceof ort.Tensor)) {
    throw new Error(`Missing or invalid model output: ${MODEL_OUTPUT_NAME}`);
  }
  if (
    out.dims.length !== 2 ||
    out.dims[0] !== batch ||
    out.dims[1] !== EMBEDDING_DIM
  ) {
    throw new Error(
      `Unexpected embedding shape: [${out.dims.join(', ')}]`,
    );
  }

  const data = asFloat32(out.data);
  const embeddings: Float32Array[] = [];
  for (let i = 0; i < batch; i += 1) {
    embeddings.push(sliceEmbedding(data, i));
  }
  return embeddings;
}

/** Embed a single aligned face tensor. */
export async function embedFace(tensor: Float32Array): Promise<Float32Array> {
  const [first] = await embedFaces([tensor]);
  if (!first) {
    throw new Error('Embedder returned no embedding');
  }
  return first;
}
