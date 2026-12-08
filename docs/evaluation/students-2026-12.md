# Distilled students on LFW — 2026-12

Same protocol as [lfw-2026-12.md](lfw-2026-12.md) (LFW view 2, pipeline `2026-12-07.2-letterbox640-centred`,
YuNet letterbox-640, centred face, Umeyama align, cosine). Students are the INT8 ONNX exports (`quantize_weight_only_int8` in `tools/export_embedder.py`, called by `tools/export_student.py`) of the
HSFace-20k distillation runs (`training/configs/*_hsface20k.yaml`); teacher and dlib rows are copied from `~/face_reco_data/lfw_eval_v2`, not re-run.
Student preprocessing (RGB, (x/255-0.5)/0.5, NCHW) is identical to the teacher path and to `training/data.py`.
The teacher's 0.33 point comes from a separate run of the same ONNX through `--embedder` (`lfw_eval_students/`); its accuracy, AUC and TAR equal the step-3 numbers.
Aggregate numbers only; no LFW data in the repo.

| | dlib | Teacher R50 (HSFace300K, int8) | Student R18 (int8) | Student MobileFaceNet (int8) |
|---|---|---|---|---|
| Failed images / pairs | 37 / 49 | 29 / 42 | 29 / 42 | 29 / 42 |
| 10-fold acc, failures as wrong | 0.9825 | 0.9845 | 0.9785 | 0.9723 |
| 10-fold acc, failures excluded | 0.9906 | 0.9914 | 0.9854 | 0.9792 |
| AUC | 0.99926 | 0.99912 | 0.99842 | 0.99768 |
| TAR @ FAR 1e-3 | 0.9168 | 0.9697 | 0.9610 | 0.8911 |
| Threshold at FAR ≤ 1e-3 | 0.544 (L2) | 0.3226 | 0.2855 | 0.3247 |
| At 0.33: false accepts / 2983 | n/a | 2 (FAR 6.7e-4, 95% upper ≤ 2.1e-3), TAR 0.9667 | 1 (FAR 3.4e-4, 95% upper ≤ 1.6e-3), TAR 0.9274 | 2 (FAR 6.7e-4, 95% upper ≤ 2.1e-3), TAR 0.8830 |
| Model size (bytes) | n/a | 43,893,272 | 24,122,851 | 1,336,424 |

Notes:
- All three ONNX models see the same 29 failed images (detector-limited), so pair failures are equal.
- At FAR <= 1e-3 there are at most 2 false accepts of 2983 mismatch pairs; the 95% upper bound is about 2.1e-3 for every model.
- The R18 FAR<=1e-3 threshold (0.2855) is below the shipped 0.33, so 0.33 is conservative for R18 (TAR 0.927 vs 0.961). MobileFaceNet's (0.3247) is close to 0.33.
- Export checks (not LFW): fp32 torch vs ORT max abs diff 1.6e-6 (R18), 8.1e-8 (MFN); torch flip-identity retrieval 1.0000 for both on `~/face_reco_models/crops`.
- fp32 R18 was not evaluated.
- Update: the R18 INT8 student is now the shipped web embedder, with default match threshold 0.29 (2 false accepts of 2,983, TAR 0.959).
