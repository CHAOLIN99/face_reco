#!/usr/bin/env bash
#SBATCH --job-name=face_distill
#SBATCH --gpus=l40s:1
## Alternative for more VRAM:  #SBATCH --gpus=h200:1
## Group A100 (3-day max walltime; requeues and resumes), override on the command line:
##   sbatch --partition=dw --qos=dw87 --gpus=a100:1 --export=ALL,CONFIG=... training/slurm/distill.sbatch
## List GPU types: sinfo -o "%P %G" | sort -u
#SBATCH --time=2-00:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Full distillation job. Parameterised by CONFIG:
#   sbatch --export=ALL,CONFIG=training/configs/iresnet18_hsface20k.yaml \
#       training/slurm/distill.sbatch
#   sbatch --export=ALL,CONFIG=training/configs/mobilefacenet_hsface20k.yaml \
#       training/slurm/distill.sbatch
# Optional: STAGE_LMDB=0 (read LMDB in place), STAGE_DIR=/dev/shm (stage there).
set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${REPO_ROOT}"

if [[ -z "${CONFIG:-}" ]]; then
  echo "Set CONFIG to a training YAML, e.g. training/configs/iresnet18_hsface20k.yaml" >&2
  exit 2
fi

if command -v module >/dev/null 2>&1; then
  module load cuda || true
fi
# shellcheck source=/dev/null
source "${HOME}/venvs/face_reco_train/bin/activate"
# shellcheck source=training/slurm/stage_lmdb.sh
source training/slurm/stage_lmdb.sh

# Resolve run name from config filename for home backup copy.
CONFIG_BASE="$(basename "${CONFIG}" .yaml)"
RUN_DIR="${HOME}/nobackup/autodelete/face_reco/runs/${CONFIG_BASE}"
BACKUP_DIR="${HOME}/face_reco/checkpoints/${CONFIG_BASE}"
mkdir -p "${RUN_DIR}"
# Point Slurm stdout/stderr copies into the run dir as well.
exec > >(tee -a "${RUN_DIR}/slurm-${SLURM_JOB_ID}.out") 2>&1

echo "host=$(hostname) job=${SLURM_JOB_ID} config=${CONFIG}"
echo "run_dir=${RUN_DIR}"
nvidia-smi || true

# Config LMDB + label cache dir; build/migrate the label cache on the network
# path, then train from a node-local copy (same cache: keyed by content identity).
read -r CFG_LMDB CFG_CACHE < <(python - "${CONFIG}" <<'PY'
import sys, os, yaml
c = yaml.safe_load(open(sys.argv[1]))
print(os.path.expanduser(c["lmdb_path"]), os.path.expanduser(c.get("label_cache_dir", "")))
PY
)
python training/inspect_lmdb.py "${CFG_LMDB}" ${CFG_CACHE:+--label-cache-dir "${CFG_CACHE}"}
stage_lmdb "${CFG_LMDB}"

PYTHON_PID=""
requeue_handler() {
  echo "[slurm] USR1 received; forwarding to python pid=${PYTHON_PID}"
  if [[ -n "${PYTHON_PID}" ]]; then
    kill -USR1 "${PYTHON_PID}" 2>/dev/null || true
    wait "${PYTHON_PID}" || true
  fi
  echo "[slurm] requeueing job ${SLURM_JOB_ID}"
  scontrol requeue "${SLURM_JOB_ID}" || true
  exit 0
}
trap requeue_handler USR1

python training/distill.py \
  --config "${CONFIG}" \
  --lmdb-path "${LMDB_USE}" \
  --run-dir "${RUN_DIR}" &
PYTHON_PID=$!
set +e
wait "${PYTHON_PID}"
code=$?
set -e

if [[ "${code}" -eq 99 ]]; then
  echo "Training exited 99 (walltime checkpoint); requeueing"
  scontrol requeue "${SLURM_JOB_ID}" || true
  exit 0
fi

if [[ "${code}" -ne 0 ]]; then
  echo "Training failed with exit ${code}" >&2
  exit "${code}"
fi

# Home is backed up; scratch is not — copy best artifacts out of autodelete.
mkdir -p "${BACKUP_DIR}"
cp -f "${RUN_DIR}/best.pt" "${BACKUP_DIR}/" || true
cp -f "${RUN_DIR}/config.yaml" "${BACKUP_DIR}/" || true
cp -f "${RUN_DIR}/metrics.csv" "${BACKUP_DIR}/" || true
echo "Copied best.pt + config + metrics → ${BACKUP_DIR}"
echo "WARNING: scratch under ~/nobackup/autodelete/ auto-deletes files unused for 12 weeks."
