# On-device ONNX models

## YuNet face detection model

- **File:** `face_detection_yunet_2023mar.onnx`
- **Source:** https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- **Download URL used:** https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
- **License:** the architecture code is MIT. The Hugging Face repos
  `BooBooWu/Vec2Face` (model and dataset) carry an "mit" license tag, and the
  GitHub repo `HaiyuWu/Vec2Face` has an MIT `LICENSE` that covers the code. No
  per-file license is stated for the weights. HSFace identities are generated
  from WebFace4M, whose terms this project does not address.
- **SHA-256 of `best.pt` (checkpoint):** `f944d27519ba7627b7d49a65fd962c82fa5e0aa8a7cc6fd85209d75a3065b9c3`
- **Not in git:** attached to the [v1.0 release](https://github.com/CHAOLIN99/face_reco/releases/tag/v1.0). `npm run dev`, `test` and `build` fetch it here first (`scripts/fetch-model.mjs`, hash-checked).
- **SHA-256 of shipped `.onnx`:** `223b1128b83d62141bdd76cd32599d9b4d5357811ed95add24a8ed904cbc6b8c`
- **Size:** 24,122,851 bytes (~23.0 MiB)
- **Date exported:** 2026-12-07

### Input / output

- **Input** `input`: float32 NCHW `[N,3,112,112]`, RGB face crop, values in
  `[-1, 1]` (`ToTensor` then `Normalize([0.5]*3,[0.5]*3)`). Dynamic batch `N`.
- **Output** `embedding`: float32 `[N,512]`. L2-normalise before cosine similarity.

### Checks

Export sanity (aligned crops, N=90): fp32 torch to ORT max abs diff 1.59e-06;
flip-retrieval fraction 1.0000. This is a wiring check, not an accuracy
measurement. LFW results and the 0.29 threshold are in
`docs/evaluation/students-2026-12.md`.
