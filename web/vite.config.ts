import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

export default defineConfig({
  base: '/face_reco/',
  plugins: [react()],
  resolve: {
    // onnxruntime-web/wasm defaults to the inlined WASM bundle; this condition
    // selects ort.wasm.min.mjs so we can load .mjs/.wasm via wasmPaths (?url).
    conditions: ['onnxruntime-web-use-extern-wasm', 'import', 'module', 'browser', 'default'],
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
  },
});
