#!/usr/bin/env bash
#SBATCH --job-name=face_smoke
# Same GPU type as distill.sbatch so the numbers size the real job. List GPU
# types with:  sinfo -o "%P %G" | sort -u   (alternative: --gpus=h200:1).
# Group A100 (7-day max):  sbatch --partition=dw --qos=dw87 --gpus=a100:1 training/slurm/smoke.sbatch
#SBATCH --gpus=l40s:1
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Smoke: inspect LMDB (builds label cache), 200 distill steps + val for both
# students, then resume each run to 260 steps to prove checkpoint continue.
# The LMDB is copied to node-local storage first (stage_lmdb.sh) and removed at exit.
# Submit from the repo root:
#   sbatch training/slurm/smoke.sbatch
set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${REPO_ROOT}"

if command -v module >/dev/null 2>&1; then
  module load cuda || true
fi
# shellcheck source=/dev/null
source "${HOME}/venvs/face_reco_train/bin/activate"
# shellcheck source=training/slurm/stage_lmdb.sh
source training/slurm/stage_lmdb.sh

LMDB="${HOME}/nobackup/autodelete/face_reco/data/hsface/HSFaces/hsface20k.lmdb"
TEACHER="${HOME}/face_reco_models/vec2face/fr_weights/hsface300k.pth"
CACHE_DIR="${HOME}/nobackup/autodelete/face_reco/cache"
SMOKE_ROOT="${HOME}/nobackup/autodelete/face_reco/runs/smoke_${SLURM_JOB_ID}"

echo "host=$(hostname) job=${SLURM_JOB_ID} gpus=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi || true
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"

echo "=== inspect_lmdb (builds label cache) ==="
python training/inspect_lmdb.py "${LMDB}" --label-cache-dir "${CACHE_DIR}"

echo "=== stage LMDB to node-local storage ==="
stage_lmdb "${LMDB}"

for STUDENT in iresnet18 mobilefacenet; do
  RUN_DIR="${SMOKE_ROOT}/${STUDENT}"
  mkdir -p "${RUN_DIR}"
  echo "=== distill ${STUDENT} max-steps=200 val-every-steps=200 → ${RUN_DIR} ==="
  python training/distill.py \
    --config "training/configs/${STUDENT}_hsface20k.yaml" \
    --lmdb-path "${LMDB_USE}" \
    --teacher-weights "${TEACHER}" \
    --label-cache-dir "${CACHE_DIR}" \
    --run-dir "${RUN_DIR}" \
    --student "${STUDENT}" \
    --max-steps 200 \
    --val-every-steps 200
  echo "Tail of metrics for ${STUDENT}:"
  tail -n 5 "${RUN_DIR}/metrics.csv" || true

  echo "=== resume ${STUDENT} max-steps=260 (expect resume at step=200) ==="
  python training/distill.py \
    --config "training/configs/${STUDENT}_hsface20k.yaml" \
    --lmdb-path "${LMDB_USE}" \
    --teacher-weights "${TEACHER}" \
    --label-cache-dir "${CACHE_DIR}" \
    --run-dir "${RUN_DIR}" \
    --student "${STUDENT}" \
    --max-steps 260 \
    --val-every-steps 260
  echo "Tail of metrics after resume for ${STUDENT}:"
  tail -n 5 "${RUN_DIR}/metrics.csv" || true
done

echo "Smoke complete. Throughput lines above size the real distill.sbatch job."
echo "Smoke run dir: ${SMOKE_ROOT}"
