#!/usr/bin/env bash
#SBATCH --job-name=face_ddp
#SBATCH --partition=dw
#SBATCH --qos=dw87
#SBATCH --gpus=a100:4
## Override on the command line, e.g.  sbatch --gpus=a100:8 --cpus-per-task=96 ...
## (torchrun uses one process per GPU Slurm gave the job; set NPROC to force).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Multi-GPU (one node, DDP) distillation / ArcFace training.
#
#   Smoke (4 GPUs, ~300 steps, prints throughput, data_wait vs compute, peak GPU mem):
#     sbatch --time=01:00:00 --export=ALL,CONFIG=training/configs/iresnet100_hsface300k.yaml,MAX_STEPS=300 \
#         training/slurm/train_ddp.sbatch
#   Full run:
#     sbatch --export=ALL,CONFIG=training/configs/iresnet100_hsface300k.yaml \
#         training/slurm/train_ddp.sbatch
#
# Optional env: MAX_STEPS (smoke; uses a throwaway run dir, no resume, no backup copy),
#   STAGE_LMDB (default 0 = read the LMDB in place via the page cache; 1 = copy first),
#   STAGE_DIR (stage here instead of $TMPDIR, e.g. /dev/shm; counts against job memory),
#   NPROC (processes per node), LABEL_SCAN_WORKERS (label-cache scan processes).
#
# Preemption/walltime: SIGUSR1 (walltime warning) or SIGTERM (preemption) is forwarded
# as SIGUSR1 to the torchrun workers (not the launcher, which would die on it);
# every rank stops at the same step, rank 0 writes last.pt and a REQUEUE marker,
# then this script requeues the job. Resume needs the same GPU count.
set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${REPO_ROOT}"

if [[ -z "${CONFIG:-}" ]]; then
  echo "Set CONFIG to a training YAML, e.g. training/configs/iresnet100_hsface300k.yaml" >&2
  exit 2
fi

if command -v module >/dev/null 2>&1; then
  module load cuda || true
fi
# shellcheck source=/dev/null
source "${HOME}/venvs/face_reco_train/bin/activate"
# shellcheck source=training/slurm/stage_lmdb.sh
source training/slurm/stage_lmdb.sh
export STAGE_LMDB="${STAGE_LMDB:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export LABEL_SCAN_WORKERS="${LABEL_SCAN_WORKERS:-$(( ${SLURM_CPUS_PER_TASK:-16} > 32 ? 32 : ${SLURM_CPUS_PER_TASK:-16} ))}"

CONFIG_BASE="$(basename "${CONFIG}" .yaml)"
RUN_DIR="${HOME}/nobackup/autodelete/face_reco/runs/${CONFIG_BASE}"
BACKUP_DIR="${HOME}/face_reco/checkpoints/${CONFIG_BASE}"
SMOKE_ARGS=()
if [[ -n "${MAX_STEPS:-}" ]]; then
  RUN_DIR="${RUN_DIR}_smoke_${SLURM_JOB_ID:-$$}"
  SMOKE_ARGS=(--max-steps "${MAX_STEPS}")
fi
mkdir -p "${RUN_DIR}"
exec > >(tee -a "${RUN_DIR}/slurm-${SLURM_JOB_ID:-local}.out") 2>&1

if [[ -z "${NPROC:-}" ]]; then
  if [[ -n "${SLURM_GPUS_ON_NODE:-}" ]]; then
    NPROC="${SLURM_GPUS_ON_NODE}"
  elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    NPROC="$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | grep -c .)"
  else
    NPROC="$(nvidia-smi -L | wc -l)"
  fi
fi
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} config=${CONFIG} nproc=${NPROC} max_steps=${MAX_STEPS:-full}"
echo "run_dir=${RUN_DIR}"
nvidia-smi || true
# A100 40 GB vs 80 GB decides how far per-GPU batch can go:
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

read -r CFG_LMDB CFG_CACHE < <(python - "${CONFIG}" <<'PY'
import sys, os, yaml
c = yaml.safe_load(open(sys.argv[1]))
print(os.path.expanduser(c["lmdb_path"]), os.path.expanduser(c.get("label_cache_dir", "")))
PY
)
# Builds the label cache if missing (parallel scan), then training reuses it.
python training/inspect_lmdb.py "${CFG_LMDB}" ${CFG_CACHE:+--label-cache-dir "${CFG_CACHE}"}
stage_lmdb "${CFG_LMDB}"

rm -f "${RUN_DIR}/REQUEUE"
PYTHON_PID=""
requeue_handler() {
  echo "[slurm] USR1/TERM received; forwarding to torchrun workers (launcher pid=${PYTHON_PID})"
  if [[ -n "${PYTHON_PID}" ]]; then
    pkill -USR1 -P "${PYTHON_PID}" -f distill.py 2>/dev/null || true
    wait "${PYTHON_PID}" || true
  fi
  echo "[slurm] requeueing job ${SLURM_JOB_ID}"
  rm -f "${RUN_DIR}/REQUEUE"
  scontrol requeue "${SLURM_JOB_ID}" || true
  exit 0
}
trap requeue_handler USR1 TERM

torchrun --standalone --nproc_per_node="${NPROC}" training/distill.py \
  --config "${CONFIG}" \
  --lmdb-path "${LMDB_USE}" \
  --run-dir "${RUN_DIR}" \
  ${SMOKE_ARGS[@]+"${SMOKE_ARGS[@]}"} &
PYTHON_PID=$!
set +e
wait "${PYTHON_PID}"
code=$?
set -e

# torchrun reports any worker failure (incl. our exit 99) as its own exit 1,
# so the checkpoint-and-requeue request is signalled by a marker file.
if [[ -f "${RUN_DIR}/REQUEUE" ]]; then
  rm -f "${RUN_DIR}/REQUEUE"
  echo "Workers checkpointed for requeue; requeueing job ${SLURM_JOB_ID}"
  scontrol requeue "${SLURM_JOB_ID}" || true
  exit 0
fi

if [[ "${code}" -ne 0 ]]; then
  echo "Training failed with exit ${code}" >&2
  exit "${code}"
fi

if [[ -n "${MAX_STEPS:-}" ]]; then
  echo "Smoke done. Read the [summary] line above (images_per_sec_global, mean_data_wait_s, mean_compute_s, peak_gpu_mem_gb)."
  exit 0
fi

mkdir -p "${BACKUP_DIR}"
cp -f "${RUN_DIR}/best.pt" "${BACKUP_DIR}/" || true
cp -f "${RUN_DIR}/config.yaml" "${BACKUP_DIR}/" || true
cp -f "${RUN_DIR}/metrics.csv" "${BACKUP_DIR}/" || true
echo "Copied best.pt + config + metrics -> ${BACKUP_DIR}"
echo "WARNING: scratch under ~/nobackup/autodelete/ auto-deletes files unused for 12 weeks."
