import * as ort from 'onnxruntime-web/wasm';

import ortWasmMjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import ortWasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';

/** Resolve a public/ asset path against Vite's BASE_URL. */
export function assetUrl(relativePath: string): string {
  const base = import.meta.env.BASE_URL;
  const normalized = relativePath.replace(/^\//, '');
  return `${base}${normalized}`;
}

/** Same-origin WASM paths; single-threaded for predictable browser load. */
export function configureOrt(): void {
  ort.env.wasm.wasmPaths = {
    mjs: ortWasmMjsUrl,
    wasm: ortWasmUrl,
  };
  ort.env.wasm.numThreads = 1;
}
