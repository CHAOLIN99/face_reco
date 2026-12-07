# Distillation training (BYU Slurm)

Train a small face-embedding **student** (IResNet-18 or MobileFaceNet) from the
frozen HSFace300K IResNet-50 **teacher**, then export ONNX for the web app.

**Data:** synthetic HSFace20K only (MIT). No real-face images are used or
committed. Scratch under `~/nobackup/autodelete/` **auto-deletes files unused
for 12 weeks** — copy `best.pt` to `~/face_reco/checkpoints/` (home is backed up).

Nothing in this package is tested on a GPU from the laptop; you run all cluster
commands yourself.

## Cluster command sequence

1. **Clone the repo on the cluster** (login node):

```bash
cd ~
git clone <your-fork-or-repo-url> face_reco
cd face_reco
# checkout this branch if needed
```

2. **Create the training venv** (once):

```bash
bash training/slurm/setup_env.sh
source ~/venvs/face_reco_train/bin/activate
```

3. **Fetch the teacher** (pinned HF revision + SHA-256 assert):

```bash
python training/fetch_teacher.py
# → ~/face_reco_models/vec2face/fr_weights/hsface300k.pth
```

4. **Confirm HSFace20K LMDB** (path below is the verified cluster location).
   This also builds the label cache once on the login node so training jobs
   reuse it instead of re-scanning ~1M records:

```bash
python training/inspect_lmdb.py \
  ~/nobackup/autodelete/face_reco/data/hsface/HSFaces/hsface20k.lmdb \
  --label-cache-dir ~/nobackup/autodelete/face_reco/cache
# → prints label cache path under the cache dir
```

5. **Submit the smoke job** (1 h, 1 GPU) to measure throughput:

```bash
cd ~/face_reco
sbatch training/slurm/smoke.sbatch
squeue -u "$USER"
# when done:
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ExitCode
tail -n 80 face_smoke-<jobid>.out
```

Use the printed `images_per_sec` to check the runtime notes in
`training/configs/*.yaml`.

6. **Submit full distill jobs** (default 1× L40S, 2 days):

```bash
sbatch --export=ALL,CONFIG=training/configs/iresnet18_hsface20k.yaml \
  training/slurm/distill.sbatch

sbatch --export=ALL,CONFIG=training/configs/mobilefacenet_hsface20k.yaml \
  training/slurm/distill.sbatch
```

For H200 instead of L40S, edit the `#SBATCH --gpus=` line in
`training/slurm/distill.sbatch` (comment shows `h200:1`).

7. **Monitor**:

```bash
squeue -u "$USER"
tail -f ~/nobackup/autodelete/face_reco/runs/iresnet18_hsface20k/slurm-*.out
# or the submit-dir face_distill-<jobid>.out
```

Walltime SIGUSR1 saves a checkpoint and requeues (`--requeue`). Training
resumes from the readable checkpoint with the highest stored `step`
(`last.pt` or `checkpoint_step_*.pt`).

8. **Outputs**

| What | Where |
|------|--------|
| Run dir (checkpoints, metrics.csv, logs) | `~/nobackup/autodelete/face_reco/runs/<name>/` |
| Backed-up `best.pt` + config + metrics | `~/face_reco/checkpoints/<name>/` (copied at job end) |
| Teacher weights | `~/face_reco_models/vec2face/fr_weights/hsface300k.pth` |

9. **Copy `best.pt` back to your Mac**:

```bash
scp <cluster>:~/face_reco/checkpoints/iresnet18_hsface20k/best.pt \
  ~/face_reco_models/students/iresnet18_best.pt
```

10. **Export ONNX locally** (does **not** ship to `web/` in this step):

```bash
source ~/venvs/face_reco_export/bin/activate   # or the train venv + onnxruntime
python tools/export_student.py \
  --checkpoint ~/face_reco_models/students/iresnet18_best.pt \
  --student iresnet18 \
  --lfw-report /path/to/step3_lfw_report.json
```

Shipping requires flip-identity ≥ 0.95 on local synthetic crops **and** an
existing step-3 LFW report path. This roadmap step still refuses to copy into
`web/public/models/`.

## Resource notes

- Login nodes kill CPU jobs longer than ~1 hour — use `sbatch`, not interactive
  long training on the login node.
- `--mem` and `--time` are required on ORC Slurm.
- L40S: 48 GB, 3-day max walltime. H200: 141 GB, 3-day max.
- Config defaults: R18 batch 256 / MFN batch 512, 20 epochs over ~1M images.
- Only msgpack is used to read LMDB records (never pickle).

## Local CPU tests

```bash
python3.11 -m venv ~/venvs/face_reco_train_local
source ~/venvs/face_reco_train_local/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r training/requirements-train.txt
pip install onnx onnxruntime   # for export unit test
pytest training/tests -q
```
