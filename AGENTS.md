# AGENTS.md: face_reco (Face Studio)

Agent instructions (`CLAUDE.md` is a symlink to this file). Budget: 80 lines, checked in CI. Only what the code does not tell you.

## What is here

| Path | What | Checks (CI runs a row only when its files change) |
|---|---|---|
| `app.py`, `face_rec.py`, `face_count.py` | Flask UI + JSON API; dlib/`face_recognition` recognizer; OpenCV face/person counters | `pip install -r requirements.txt pytest && pytest tests -q` (+ ruff, vulture: `app.yml`) |
| `web/` | Public browser app: React + TypeScript, `onnxruntime-web`, YuNet + distilled IResNet-18, on-device only | `cd web && npm run lint && npm run typecheck && npm test && npm run build && npm run test:e2e` |
| `evaluation/` | LFW evaluation | `pip install -r evaluation/requirements.txt && pytest evaluation/tests -q` |
| `training/`, `tools/` | Distillation training (Slurm configs in `training/slurm`), ONNX export | CPU torch + `pip install -r training/requirements-train.txt && pytest training/tests -q` |
| `docs/evaluation/` | Recorded results: the only source for accuracy or threshold claims | n/a |

Python 3.12+ (CI 3.13; numpy 2.5 needs it). Server: `Dockerfile` / `Procfile` (gunicorn, 1 worker, 2 threads). `web/` deploys to GitHub Pages from `main`.

## Boundaries (stop and ask first)

- **Biometric data.** Never commit photos or datasets (`data/known_faces/` holds only a README); never log images, embeddings or identities. The browser app makes **no requests to other origins** (the smoke test fails on one) and stores embeddings, never photos.
- **Recognition behaviour.** Thresholds (server `DEFAULT_MATCH_THRESHOLD` 0.55 L2 in `face_rec.py`, `FACE_REC_THRESHOLD` overrides; web 0.29 cosine in `web/src/recognition/constants.ts`), preprocessing, alignment, metrics and weights change only when the task says so, with a re-run evaluation and an updated `docs/evaluation/` file.
- **Evaluation integrity.** Never invent or round up accuracy, FAR/FRR or latency. Split by identity, not image. Report dropped samples with counts and reasons.
- **Scope.** No new dependencies, services or frameworks without asking. No surveillance, non-consensual face search or demographic inference.

## Gotchas

- `face_count.py` (~58 KB), `face_rec.py` (~31 KB), `app.py` (~22 KB): `grep -n` first, then read line ranges.
- Models load once per gunicorn process and are shared by 2 threads: never reload per request; keep shared state thread-safe.
- Handle no-face, multi-face and unreadable images explicitly; never silently take the first face. A similarity score is not a probability: never show "confidence %".
- Uploads are hostile: keep the 16 MB limit, type check and path confinement (`_safe_path_under_project`); `tests/test_app.py` covers them.
- The 24 MB embedder is not in git: `web/scripts/fetch-model.mjs` fetches it from the v1.0 release (SHA-256 checked) before dev/test/build. A new model = a new release + a new hash in that script.
- LMDB: open through `training/data.open_lmdb_env` only (one shared handle per process; lmdb ≥ 2 refuses a second open). ONNX export keeps `dynamo=False` so graphs match the shipped model.
- `/api/health` returns absolute server paths; trim before exposing a deployed server.

## How to work

- Write the least code that does the task: no unrequested features, no abstractions for one-time code, no error handling for impossible cases. Search for an existing helper first; match the surrounding style. Comments explain why.
- Update docs when commands, routes, config or user-visible behaviour change.
- Commit and push only when asked; never force-push or rewrite history. One step = one branch = one PR, with the template: verification receipts, what was NOT checked, AI assistance.
- Run the checks for every folder you touched and report the exact commands and output; "not run" when not run.
