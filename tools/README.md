# Model export tools

Offline helpers to turn the Vec2Face HSFace300K face-recognition checkpoint into a
small ONNX embedder for `onnxruntime-web`. Nothing here runs in the Flask app or
the browser build.

## Recreate the env

```bash
python3.12 -m venv ~/venvs/face_reco_export
source ~/venvs/face_reco_export/bin/activate
pip install -r tools/requirements-export.txt
```

Python 3.12 or 3.13 is required (numpy 2.5 and the pinned torch / onnxruntime wheels).
The default `python3` on some Macs is 3.14 and may not install this set.

## Rerun the export

`export_embedder.py --ship` (R50 teacher) is superseded by `tools/export_student.py` for the shipped model.

From the repo root, with the YuNet detector already at
`web/public/models/face_detection_yunet_2023mar.onnx`:

```bash
source ~/venvs/face_reco_export/bin/activate
python tools/export_embedder.py --ship --write-fixtures
```

Add `--skip-download` once `~/face_reco_models/vec2face/` already holds
`fr_weights/hsface300k.pth` and `asset/random-id.png`. Downloads are pinned to
Hugging Face revision `2f27572ba82be5e4df0e9bf84fbd124ba30cec8a` (looked up via
the HF API at download time). Before `torch.load`, the script asserts SHA-256
`3c66ec70848cdc9a5d75a9fc4476cecc5789ce295c875f36a28300b742ddead7` for
`hsface300k.pth` and
`77b71b6778c192f66310d9397d86e1a9495574b96e89cb7252b1e0c137b7f285` for
`random-id.png`.

The flip / mirror-image check in the export script is a **sanity check that the
network is wired correctly**, not an accuracy measurement or threshold
calibration.

## Where outputs go

| Path | Committed? |
|------|------------|
| `~/face_reco_models/vec2face/` (`.pth`, fp32 ONNX, reports) | No |
| `~/face_reco_models/crops/` (aligned 112×112 calib/held-out) | No |
| `web/public/models/face_embedding_r18_hsface20k_distill_int8.onnx` | Yes (shipped IResNet-18 student; see `tools/export_student.py`) |
| `web/src/test/fixtures/*` | Yes (≤4 synthetic images) |

`tools/iresnet.py` is vendored from
HaiyuWu/SOTA-Face-Recognition-Train-and-Test `model/iresnet.py` (commit
`b8c42fe`, MIT via `license.md`), used as `iresnet("50", mode="se")`.
