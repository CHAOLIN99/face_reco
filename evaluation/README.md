# LFW evaluation

Offline verification of the Face Studio recognisers on the Labeled Faces in the
Wild (LFW) *view 2* pairs protocol (“unrestricted, labeled outside data”).

LFW is used for **testing only**, never for training or fine-tuning.

## Environment

Use a Python 3.11 venv **outside** the repository:

```bash
python3.11 -m venv ~/venvs/face_reco_eval
source ~/venvs/face_reco_eval/bin/activate
pip install -r evaluation/requirements.txt
# Optional — model A (dlib). Needs cmake; compiles for a while:
# CMAKE=/opt/homebrew/bin/cmake pip install face_recognition==1.3.0 dlib==19.24.6
# face_recognition_models still imports pkg_resources; keep setuptools<70, e.g.:
# pip install 'setuptools==69.5.1'
```

Data (never commit; keep outside the repo), checksum-verified on every run:

| File | SHA-256 |
|------|---------|
| `~/face_reco_data/lfw/lfw.tgz` | `055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0` |
| `~/face_reco_data/lfw/pairs.txt` | `ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592` |

Write caches and JSON summaries outside the repo as well, e.g.
`~/face_reco_data/lfw/out/`.

## Commands

From the repository root (with the venv active):

```bash
# Unit tests (synthetic data only — no LFW files)
pytest evaluation/tests -q

# Model B — shipped web pipeline (YuNet + Umeyama + shipped R18 student ONNX)
python -m evaluation.run_lfw --model hsface \
  --data ~/face_reco_data/lfw \
  --out ~/face_reco_data/lfw/out

# Any 112×112 ArcFace-style embedder ONNX (e.g. a student) through the same
# YuNet/Umeyama path; writes embeddings_<label>.npz / lfw_summary_<label>.json
# and reports FAR/TAR at the shipped web threshold 0.29.
# The default embedder (no --embedder) is the shipped web model, the R18 student;
# evaluate the R50 teacher with --embedder <path outside repo> --label <name>.
python -m evaluation.run_lfw --model hsface \
  --embedder ~/face_reco_models/students/onnx/face_embedding_iresnet18_int8.onnx \
  --label r18_int8 --data ~/face_reco_data/lfw --out ~/face_reco_data/lfw_eval_students

# Model A — dlib / face_recognition (same calls as face_rec.py)
python -m evaluation.run_lfw --model dlib \
  --data ~/face_reco_data/lfw \
  --out ~/face_reco_data/lfw/out
```

Embeddings are cached under `--out` so re-runs skip re-encoding. The cache
records `PIPELINE_VERSION` (in `run_lfw.py`) plus the detector and embedder
SHA-256 (model B) or the dlib / face_recognition versions (model A); any
mismatch recomputes every embedding. Bump `PIPELINE_VERSION` whenever detection,
face choice, alignment or preprocessing changes. With `--skip-checksum` the
summary records the data hashes as `unverified`.

## Protocol choices

- **Face choice:** LFW labels the centred face. Take the detected box whose
  centre is closest to the image centre. If that box does not contain the image
  centre, the image is a failure ("centred face not detected") — a bystander is
  never used. Same rule for both models. Never silently take the first detection.
- **Failures:** Count failed images per model, split into no face detected,
  centred face not detected, and encoding failures. Report accuracy
  two ways: (1) failed pairs counted as wrong decisions, (2) failed pairs
  excluded (with the excluded count stated). Failures are never dropped silently.
- **10-fold accuracy:** For each fold, pick the threshold that maximises accuracy
  on the other 9 folds; apply it to the held-out fold. Report mean ± std and the
  chosen thresholds.
- **ROC:** On the valid pairs among all 6,000, report AUC and TAR at
  FAR = 1e-2 and 1e-3. FAR resolution is 1 / N, where N is the number of valid
  mismatch pairs (below 3,000 when images fail). The summary reports N, the
  allowed false accepts `floor(FAR × N)`, the actual false accepts at the
  threshold, and a one-sided 95% exact (Clopper-Pearson) upper bound on FAR.
  With N ≈ 3,000 that bound is ≈ 3 / N even at zero false accepts, so LFW
  cannot certify FAR much below 1e-3.
- **Web calibration (model B):** Cosine threshold where FAR on the valid LFW
  mismatch pairs is ≤ 1e-3 (lowest threshold meeting that budget), plus its TAR.
  Also report the threshold that maximises overall accuracy, and FAR/TAR at
  fixed operating points (cosine 0.30 and 0.40; L2 0.55 for model A).
- **Model A score:** L2 distance (lower is better), matching the Python app.
- **Model B score:** Cosine similarity on L2-normalised 512-d embeddings after
  YuNet run as in the browser (aspect-preserving letterbox into 640×640, content
  at top-left, black padding bottom/right; score 0.9, NMS 0.3; boxes and
  landmarks mapped back to the original image) → Umeyama alignment (no
  reflection) of the original image to the ArcFace 112×112 template → shipped R18 student INT8 ONNX (`web/public/models/face_embedding_r18_hsface20k_distill_int8.onnx`) with `(x/255−0.5)/0.5` RGB input.

## Limitations

- LFW is mostly frontal, well-lit news photos of public figures; reported numbers
  **overstate** real-world accuracy (pose, lighting, occlusion, camera quality).
- LFW is used for testing only — never for training.
- The web match threshold is calibrated on LFW **negatives only** (FAR target);
  it is not a probability and is not demographically stratified.
- Similarity is not a probability or proof of identity.
- No claims are made about equal performance across demographic groups.

See `docs/evaluation/` for dated run reports.
