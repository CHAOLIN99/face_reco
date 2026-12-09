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

**Throughput check.** The job prints `GPU: <name> capability=X.Y precision=...`
at start, and every `log_every` steps a line like
`step=200 ... ips=850.3 data_wait_s=0.004 compute_s=0.290` (same columns in
`metrics.csv`):

- `ips` (`images_per_sec`): images trained per second since this process
  started, averaged (includes startup, so it climbs over the first few hundred
  steps). Walltime ≈ `(steps × batch_size) / (ips × 3600)` hours.
- `data_wait_s`: seconds the loop waited for the DataLoader before that step.
- `compute_s`: seconds for that step on the GPU (synchronized, only at log steps).
- `data_wait_s` comparable to or larger than `compute_s` ⇒ input-bound: check that
  `[stage_lmdb]` copied the LMDB to node-local disk, and raise `--cpus-per-task`
  (workers = min(`num_workers`, CPUs − 1)). `data_wait_s` near 0 ⇒ GPU-bound:
  a faster GPU or bf16 helps.

Both sbatch scripts copy the LMDB to `${TMPDIR:-/tmp}` first when there is
≥ 1.2× its size free (`[stage_lmdb]` lines), train from the copy, and delete it
at exit; otherwise they warn and read the network path. The label cache is keyed
by LMDB content, so the copy reuses the cache built on the network path.

**GPU choice.** A bare `--gpus=1` can land on a P100 (capability 6.0, no bf16:
fp16 + GradScaler, ~31 img/s for IResNet-18). Request a type
(`sinfo -o "%P %G" | sort -u` lists them):

| GPU | How | Notes |
|-----|-----|-------|
| L40S (m13l nodes) | default `--gpus=l40s:1` | 48 GB, bf16, 3-day max |
| H200 | `sbatch --gpus=h200:1 ...` | 141 GB, bf16, 3-day max |
| A100 (group) | `sbatch --partition=dw --qos=dw87 --gpus=a100:1 ...` | bf16, 3-day max per job (requeues itself and resumes) |

Command-line `sbatch` options override the `#SBATCH` lines. `--precision
{auto,bf16,fp16,fp32}` on `distill.py` overrides the automatic choice
(bf16 on capability ≥ 8.0, else fp16).

6. **Submit full distill jobs** (default 1× L40S, 2 days):

```bash
sbatch --export=ALL,CONFIG=training/configs/iresnet18_hsface20k.yaml \
  training/slurm/distill.sbatch

sbatch --export=ALL,CONFIG=training/configs/mobilefacenet_hsface20k.yaml \
  training/slurm/distill.sbatch
```

For H200 or the group A100 instead of L40S, pass the options from the GPU
table above before the script path. A run resumed on a different GPU keeps
its step and `best_metric`; `metrics.csv` from older code is upgraded to the new
columns in place.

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

## Step 5: big student on HSFace300K (multi-GPU, one node)

Trains IResNet-100 (or `iresnet50`) on HSFace300K (14,288,641 images, 299,877
identities) with `arcface_weight * ArcFace-CE + distill_weight * cosine
distillation`, aiming to beat the HSFace300K IResNet-50 teacher. **Judge "beat
the teacher" on LFW** (`python evaluation/run_lfw.py --embedder ...` on the
exported student vs the teacher), not on the held-out validation set: the
teacher was trained on all 300K identities, so the 2000 held-out ids are not
unseen for it and `val_*` metrics are only a training-progress signal. Configs:
`training/configs/iresnet100_hsface300k.yaml`, `iresnet50_hsface300k.yaml`
(step LR 0.1x at epochs 12/20/24, 26 epochs, RandomErasing, 2000 held-out ids).

**Run with** `training/slurm/train_ddp.sbatch` (partition `dw`, qos `dw87`,
4x A100, 3-day segments that requeue and resume; override with `sbatch --gpus=a100:8 ...`). Uses
`torchrun --standalone --nproc_per_node=<GPUs>`.

1. Build the label cache once (also done by the sbatch before training; it scans
   in parallel, `LABEL_SCAN_WORKERS` processes). The cache format is unchanged,
   so a cache already built with `inspect_lmdb.py` is reused:
   `python training/inspect_lmdb.py ~/nobackup/autodelete/face_reco/data/hsface300k/hsface300k.lmdb --label-cache-dir ~/nobackup/autodelete/face_reco/cache`
2. **Smoke** (read the numbers before the full run, which requeues every 3 days):
   `sbatch --time=01:00:00 --export=ALL,CONFIG=training/configs/iresnet100_hsface300k.yaml,MAX_STEPS=300 training/slurm/train_ddp.sbatch`.
   It prints `nvidia-smi` (A100 40 vs 80 GB), then a `[summary]` line:
   `images_per_sec_global` (all GPUs; `steady_...` skips the first 20 steps),
   `mean_data_wait_s` vs `mean_compute_s` (data wait near compute => input-bound:
   raise `--cpus-per-task` / `num_workers`), and `peak_gpu_mem_gb` (if close to
   the card, lower `batch_size`). Smoke writes to `<run>_smoke_<jobid>/` and
   never resumes or backs up.
3. **Full run**: same command without `MAX_STEPS`.
4. Expected compute: 26 epochs x ~14.2M images = ~370M images. The 7-day total budget
   (3-day segments, each requeued and resumed) needs >= ~610 images/s globally; measure it with the smoke and pick
   `iresnet50_hsface300k.yaml` if there is no margin.

Design notes:

- `batch_size` is **per GPU**; global batch = `batch_size x GPUs`. `lr` is never
  scaled implicitly (see the LR comment in the config). `steps_per_epoch` and the
  LR schedule count global steps.
- Sampler: all ranks shuffle the same `(seed, epoch)` permutation; rank r takes
  batch-sized blocks `k * world + r`. Shards are disjoint and cover the epoch's
  drop_last prefix. Mid-epoch resume skips `batches_done * batch_size` images per
  rank, so it continues exactly. Resuming with a different GPU count is refused.
- Rank 0 alone logs, writes `metrics.csv`, validates and saves checkpoints; all
  ranks load the checkpoint rank 0 picks, and wait at a barrier during
  validation. Flip/RandomErasing RNG is seeded `seed + rank`; on resume the saved
  RNG state is restored on rank 0 only (other ranks reseed `seed + rank`), so a
  resumed run is not bit-identical to an uninterrupted one (data order is).
- Stability: `grad_clip_norm` (default off; 5.0 in the hsface300k configs) clips
  after backward (after unscale under fp16). Every `sync_check_every` steps
  (default 50, same step on all ranks; every step in single-process runs) and
  before each checkpoint save, a non-finite loss on any rank makes all ranks
  exit with code 3 **without saving**, so `last.pt` / `checkpoint_step_*.pt`
  never hold bad weights. `dropout` (default 0.4) is configurable; the 300K
  configs use 0.0.
- The ArcFace head is replicated on each GPU (299,877 x 512 fp32 = ~614 MB, plus
  the same again as momentum). Its gradient is all-reduced every step together
  with the student's: ~0.9 GB per step, a few ms over NVLink but potentially
  100 ms+ over PCIe; the head's logits (batch x 300K) are computed in fp32.
- `distill_weight: 0` never loads the teacher (ArcFace-only); validation then
  reports no `val_mean_cosine`. `random_erasing: true` erases the student input
  only; the teacher sees the clean image.
- Preemption: the sbatch sends SIGUSR1 to the torchrun workers 15 minutes before
  walltime, and treats SIGTERM (preemption) the same way by forwarding it as
  SIGUSR1. Caveat: after SIGTERM Slurm only waits its grace time (often ~30 s,
  `KillWait`) before SIGKILL, and a checkpoint is ~2 GB, so a preemption may be
  killed before `last.pt` is written; resume then falls back to the last
  periodic `checkpoint_step_*.pt` (at most `checkpoint_every` steps old); every rank stops at the same step, rank 0 writes `last.pt` and a
  `REQUEUE` marker, and the job requeues and resumes. `checkpoint_every: 5000`
  writes at least every ~15-30 min.
- LMDB placement: `train_ddp.sbatch` reads the 52 GB LMDB **in place**
  (`STAGE_LMDB=0`, page cache). `STAGE_LMDB=1` copies it first;
  `STAGE_DIR=/dev/shm` stages elsewhere (counts against job memory, so raise
  `--mem`). `distill.sbatch` accepts the same two variables (default: stage).
- Local checks: `pytest training/tests -q` includes a 2-process gloo DDP test.
  `torchrun --nproc_per_node=2 training/distill.py --cpu ...` works on a laptop.

## Resource notes

- Login nodes kill CPU jobs longer than ~1 hour — use `sbatch`, not interactive
  long training on the login node.
- `--mem` and `--time` are required on ORC Slurm.
- L40S: 48 GB, 3-day max walltime. H200: 141 GB, 3-day max. Group A100 (`dw`): 3-day max per job (requeues itself and resumes).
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
