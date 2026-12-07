# Face Studio (browser)

Detect and count faces in an image entirely in your browser with YuNet (ONNX) and `onnxruntime-web`.

## Privacy

Images are processed on this device and never uploaded. At runtime the page only loads assets from its own origin (app bundle, ONNX model, and onnxruntime WASM). No CDNs, fonts, or analytics.

## Commands

```bash
npm ci
npm run dev        # local Vite server
npm run lint
npm run typecheck
npm test
npm run build
npm run preview    # preview the production build
```

Vite `base` is `/face_reco/` for GitHub Pages at `https://chaolin99.github.io/face_reco/`.

## Model

YuNet `face_detection_yunet_2023mar.onnx` from [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT). See `public/models/README.md` for license text, SHA-256, and fetch date.

onnxruntime-web WASM/mjs files are imported from the installed package via Vite `?url` and served from this origin (`ort.env.wasm.wasmPaths`).
