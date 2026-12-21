# Face Studio

**Face recognition usually means uploading photos of people to someone's server.
Face Studio does detection and recognition entirely in your browser: photos never leave your device,
and people you enroll are stored only as embeddings, never as images.**

**▶ Try it: https://chaolin99.github.io/face_reco/**

![Face Studio browser app](docs/images/web-app.png)

## What I built

- **Shrank the model 45% at almost no accuracy cost.** I distilled an IResNet-50 teacher (43.9 MB)
  into an IResNet-18 student (24.1 MB, INT8 ONNX) small enough to load in a web page.
  10-fold LFW accuracy is 0.9785, against 0.9845 for the teacher.
- **Picked the threshold with care.** Cosine 0.29, calibrated on LFW, accepts 2 of 2,983 non-matching
  pairs and matches 95.9% of true pairs.
- **Trained and evaluated it end to end.** Multi-GPU ArcFace and distillation on Slurm, ROC and
  error-rate-calibrated evaluation, and 6 CI workflows (web, Python, training, app, Docker, agents).

**Limits:** LFW is mostly frontal, well-lit photos of public figures, so these numbers overstate
real-world accuracy, and a similarity score is not a probability. [More](docs/evaluation/lfw-2026-12.md#limitations).

| | |
|---|---|
| **Browser app** (`web/`) | React + TypeScript, `onnxruntime-web`. YuNet detector, IResNet-18 embedder distilled from an IResNet-50 teacher on synthetic faces (HSFace). Enrolled people are kept in your browser as embeddings, never photos. |
| **Training** (`training/`, `tools/`) | Knowledge distillation and multi-GPU ArcFace training on Slurm, INT8 ONNX export. |
| **Evaluation** (`evaluation/`, `docs/evaluation/`) | LFW verification with 10-fold accuracy, ROC and FAR-calibrated thresholds. |
| **Local server** (`app.py`, `face_rec.py`, `face_count.py`) | Flask UI, JSON API and CLI for face counting and dlib-based recognition against your own gallery. |

## Results (LFW view 2)

From [docs/evaluation/students-2026-12.md](docs/evaluation/students-2026-12.md). Same pipeline for all ONNX models; 29 of 7,701 images (42 of 6,000 pairs) have no detected centred face (dlib: 37 images, 49 pairs); the first accuracy row counts those pairs as wrong.

| | dlib (server) | Teacher IResNet-50 (INT8) | **IResNet-18 (INT8, shipped)** |
|---|---|---|---|
| 10-fold accuracy, failures as wrong | 0.9825 | 0.9845 | 0.9785 |
| 10-fold accuracy, failures excluded | 0.9906 | 0.9914 | 0.9854 |
| TAR @ FAR 1e-3 | 0.9168 | 0.9697 | 0.9610 |
| Model size | n/a | 43.9 MB | 24.1 MB |

The web default threshold, cosine 0.29, gives 2 false accepts of 2,983 mismatch pairs (TAR 0.959). LFW is mostly frontal, well-lit photos of public figures, so these numbers overstate real-world accuracy; a similarity score is not a probability. See the [limitations](docs/evaluation/lfw-2026-12.md#limitations).

## Browser app (public)

The `web/` folder holds a React + TypeScript version that runs entirely in your browser: faces are detected and recognised on your device and images are never uploaded. People you enrol are stored only in your browser, as face embeddings (no photos), until you delete them. The recognition model is an IResNet-18 distilled from the HSFace300K IResNet-50 teacher on HSFace20K (synthetic faces generated from WebFace4M identities); its default match threshold of 0.29 was calibrated on LFW (see [docs/evaluation/students-2026-12.md](docs/evaluation/students-2026-12.md)). It is published to https://chaolin99.github.io/face_reco/ whenever `web/` changes on `main`. See [web/README.md](web/README.md) to run it locally.

## How it fits together

```mermaid
flowchart LR
  subgraph Browser["Browser app (web/, GitHub Pages)"]
    I1[Image or webcam] --> Y[YuNet detector<br/>ONNX] --> A[5-point alignment<br/>112x112] --> E[IResNet-18 embedder<br/>ONNX] --> M{cosine >= 0.29?}
    G[(Enrolled people<br/>embeddings only, in this browser)] --> M
  end
  subgraph Server["Flask app (app.py, local or Docker)"]
    I2[Upload] --> D[dlib HOG/CNN<br/>face_rec.py] --> R[128-d dlib embedding] --> N{L2 <= 0.55?}
    K[(data/known_faces/<br/>cached embeddings)] --> N
    I2 --> C[face_count.py<br/>faces / people]
  end
```

Nothing in the browser path leaves the device. The server path sends uploads only to the Flask process you run.

## Local server

An older dlib-based toolkit with a Flask UI, JSON API and command-line scripts for counting faces and recognizing people against your own photo gallery, running only on your machine. Setup, API, CLI, deploying and troubleshooting: [docs/local-server.md](docs/local-server.md).

## Privacy

- The browser app processes images on your device and makes no requests to other origins; it stores embeddings in your browser, never photos.
- The local server's image processing runs **locally** in your Flask process on `127.0.0.1`.
- No image data is sent to any third-party face API.
- Training embeddings and the cache live entirely on disk under `data/` and `FACE_MODEL_CACHE`.

---

## Future work

- Step 5: a larger IResNet-50/100 trained on HSFace300K across several GPUs (`training/configs/iresnet*_hsface300k.yaml`, `training/slurm/train_ddp.sbatch`). The code and tests are merged; the cluster run and LFW evaluation have not been done, so no results are claimed.

## License / credits

Application code in this repository is original work, released under the [MIT license](LICENSE). Model weights in `web/public/models/` are derived from third-party models and datasets (YuNet, HSFace/WebFace4M) and follow those sources' terms, not MIT. Third-party libraries (`face_recognition`, OpenCV, Flask, dlib, etc.) retain their own licenses — see their respective projects for details.
