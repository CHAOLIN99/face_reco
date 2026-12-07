#!/usr/bin/env bash
# One-time setup on a BYU ORC login node: create the training venv.
# Usage: bash training/slurm/setup_env.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV="${HOME}/venvs/face_reco_train"

# CUDA toolkit module (provides nvcc / libcuda stubs some wheels expect).
if command -v module >/dev/null 2>&1; then
  module load cuda || true
  # Some partitions also need an explicit Python module; ignore if absent.
  module load python/3.11 || module load python3 || true
fi

PYTHON_BIN=""
for cand in python3.11 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    PYTHON_BIN="$cand"
    break
  fi
done
if [[ -z "${PYTHON_BIN}" ]]; then
  echo "No python3.11/python3 on PATH" >&2
  exit 1
fi

echo "Using interpreter: $(command -v "${PYTHON_BIN}") ($("${PYTHON_BIN}" --version))"
mkdir -p "$(dirname "${VENV}")"
"${PYTHON_BIN}" -m venv "${VENV}"
# shellcheck source=/dev/null
source "${VENV}/bin/activate"
python -m pip install --upgrade pip setuptools wheel

# Official CUDA 12.4 torch wheel (L40S / H200 drivers on ORC are CUDA-12.x).
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r "${REPO_ROOT}/training/requirements-train.txt"

python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_version", torch.version.cuda)
if torch.cuda.is_available():
    print("device0", torch.cuda.get_device_name(0))
PY

echo "Venv ready: ${VENV}"
echo "Activate with: source ${VENV}/bin/activate"
