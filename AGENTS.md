# AGENTS.md: face_reco (Face Studio)

Instructions for coding agents (Claude Code reads this through the `CLAUDE.md` symlink). Keep it under 200 lines. Put only what the code does not already tell you.

## What is here

| Path | What | Checks |
|---|---|---|
| `app.py`, `face_rec.py`, `face_count.py`, `templates/`, `static/` | Flask UI + JSON API; dlib/`face_recognition` recognizer; OpenCV face/person counters | `pip install -r requirements.txt pytest && pytest tests -q` (+ ruff, vulture in `app.yml`) |
| `web/` | Public browser app: Vite + React 19 + TypeScript (strict), `onnxruntime-web`, YuNet detector + distilled IResNet-18 embedder, on-device only | `cd web && npm run lint && npm run typecheck && npm test && npm run build` |
| `evaluation/` | LFW evaluation of the pipelines | `pip install -r evaluation/requirements.txt && pytest evaluation/tests -q` |
| `training/` | Distillation / ArcFace training (BYU cluster, Slurm configs in `training/slurm`) | CPU torch, `pip install -r training/requirements-train.txt && pytest training/tests -q` |
| `tools/` | Export of teacher/student models to ONNX | none |
| `docs/evaluation/` | Recorded evaluation results; the source for any accuracy or threshold claim | n/a |

CI (`.github/workflows/`) runs each row's checks only when that folder changes. Python 3.11 in CI; 3.10+ supported. Deploy: `Dockerfile` / `Procfile` (gunicorn, 1 worker, 2 threads); `web/` deploys to GitHub Pages on push to `main`.

## Boundaries (stop and ask first)

- **Biometric data.** Face images, embeddings and names are sensitive. Never commit photos or datasets (`data/known_faces/` holds only a README). Never log images, embeddings or identity records. The browser app must make **no requests to other origins** and store only embeddings, never photos; check the network log when you touch asset loading.
- **Recognition behaviour.** Do not change thresholds (server `DEFAULT_MATCH_THRESHOLD` 0.55 L2 in `face_rec.py`, overridable by `FACE_REC_THRESHOLD`; web 0.29 cosine, calibrated on LFW), preprocessing, alignment, distance metrics or model weights unless the task says so. Any change needs a re-run of the evaluation and an updated doc in `docs/evaluation/`.
- **Evaluation integrity.** Never invent or round up accuracy, FAR/FRR or latency. Split by identity, not by image. Report dropped samples with counts and reasons.
- **Scope.** No new dependencies, services or frameworks without asking. No surveillance, face search on non-consenting people, or demographic inference features.
- **Git.** Do not commit, push, force-push or rewrite history unless asked. One roadmap step = one branch = one PR.

## Gotchas

- `face_count.py` (~58 KB), `face_rec.py` (~31 KB) and `app.py` (~22 KB) are large: `grep -n` first, then read line ranges.
- Models load once per gunicorn process and are shared by 2 threads. Do not reload per request; keep shared state thread-safe.
- Multiple faces: do not silently pick the first face. Handle no-face, multi-face and unreadable images explicitly.
- A similarity score is not a probability. Do not show it as "confidence %".
- Uploads are hostile: size limits, real content-type check, safe filenames, no path traversal.
- The 24 MB embedder is not in git: `web/scripts/fetch-model.mjs` downloads it from the v1.0 release (SHA-256 checked) before dev/test/build. A new model version goes into a new release plus a new hash in that script, never into git.

## Done means

1. The change is the smallest one that does the task; no unrelated refactors, dead code, debug output or comments that restate code.
2. The checks for every folder you touched were run, and you report the exact commands and results. Say "not run" when something was not run; never say "tests pass" for a suite you did not run.
3. Docs updated when commands, routes, config or user-visible behaviour change.
4. The PR uses the template: verification receipts, what was NOT checked, AI assistance.

## Gaps (known, not yet fixed)

- `tests/` covers the Flask routes' input validation and blank-image paths, not recognition accuracy on real faces (that is `evaluation/`).
- `/api/health` returns absolute server paths (`data_dir`, `model_cache`, eval dirs). Fine locally; trim before exposing a deployed server.
