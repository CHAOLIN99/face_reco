# On-device ONNX models

## YuNet face detection model

- **File:** `face_detection_yunet_2023mar.onnx`
- **Source:** https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- **Download URL used:** https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
- **License:** MIT

  Copyright (c) 2020 Shiqi Yu \<shiqi.yu@gmail.com\>

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software.

- **SHA-256:** `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- **Size:** 232,589 bytes
- **Date fetched:** 2026-12-06

## HSFace300K face embedding model (IResNet-50)

- **File:** `face_embedding_hsface300k_r50_int8.onnx`
- **Kind:** weight-only per-channel INT8 QDQ (activations remain fp32). Full
  static INT8 QDQ did not meet the cosine acceptance bar; fp16 met quality but
  was ~87 MB (>50 MB limit).
- **Source weights:** Hugging Face [`BooBooWu/Vec2Face`](https://huggingface.co/BooBooWu/Vec2Face)
  file `fr_weights/hsface300k.pth`
- **Pinned HF revision:** `2f27572ba82be5e4df0e9bf84fbd124ba30cec8a`
  (`export_embedder.py` looks up the current commit via the HF API and passes
  `revision=` to every `hf_hub_download`)
- **Architecture source:** [`HaiyuWu/SOTA-Face-Recognition-Train-and-Test`
  `model/iresnet.py`](https://github.com/HaiyuWu/SOTA-Face-Recognition-Train-and-Test/blob/b8c42fe982e24f31724d4a5dae573ff457f796cb/model/iresnet.py)
  (commit `b8c42fe982e24f31724d4a5dae573ff457f796cb`), built with
  `iresnet("50", mode="se")` (SE on the shortcut of the first block of each
  stage). License: MIT (`license.md` in that repo).
- **License:** MIT

  Copyright (c) 2024 Haiyu Wu

- **SHA-256 of source `.pth`:** `3c66ec70848cdc9a5d75a9fc4476cecc5789ce295c875f36a28300b742ddead7`
- **SHA-256 of shipped `.onnx`:** `16c8e34f1d37f4b37b4c445e0dc83d0bc70d3abce4831e19ae6c060788c69a4e`
- **Size:** 43,893,272 bytes (~41.9 MiB)
- **Date exported:** 2026-12-07

### Input / output

- **Input** `input`: float32 NCHW `[N,3,112,112]`, RGB face crop, values in
  `[-1, 1]` (`ToTensor` then `Normalize([0.5]*3,[0.5]*3)`). Dynamic batch `N`.
- **Output** `embedding`: float32 `[N,512]`. L2-normalise before cosine similarity.

### Export / quantise commands

```bash
python3.11 -m venv ~/venvs/face_reco_export
source ~/venvs/face_reco_export/bin/activate
pip install -r tools/requirements-export.txt
python tools/export_embedder.py --ship --write-fixtures
```

Weights and `asset/random-id.png` download into `~/face_reco_models/vec2face/`
(not the repo). fp32 ONNX stays there; only the accepted INT8 file is copied to
this directory.

### Acceptance (held-out aligned crops, N=45)

Cosine similarity between fp32 ONNX and the shipped weight-only INT8 embeddings
(after L2-normalise):

| Metric | Value |
|--------|-------|
| mean cosine | 0.999809 |
| min cosine | 0.999574 |
| nearest-neighbour agreement | 0.9778 |
| fp32 torch↔ORT max abs | 1.01e-05 |
| INT8 flip-retrieval fraction | 1.0000 |

Thresholds required: mean ≥ 0.99, min ≥ 0.98, file \< 50 MB, flip-retrieval ≥ 0.95.

The flip / mirror-image check is a **sanity check that the network is wired
correctly** (same-crop horizontal flip should beat other identities). It is
**not** an accuracy measurement or threshold calibration. Match-threshold
calibration is roadmap step 3.

Other candidates measured on the same held-out set:

| Candidate | Size | mean | min | NN agree |
|-----------|------|------|-----|----------|
| static INT8 QDQ (entropy) | 44.1 MB | 0.830 | 0.517 | 0.489 |
| weight-only INT8 QDQ (**shipped**) | 41.9 MiB | 0.9998 | 0.9996 | 0.978 |
| fp16 weights | 87.3 MB | 1.000 | 1.000 | 1.000 |
