#!/usr/bin/env bash
# One-time setup on a BYU ORC login node: create the training venv.
# Usage: bash training/slurm/setup_env.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV="${HOME}/venvs/face_reco_train"
MIN_PY_MAJOR=3
MIN_PY_MINOR=12

# CUDA toolkit module (provides nvcc / libcuda stubs some wheels expect).
if command -v module >/dev/null 2>&1; then
  module load cuda || true
fi

py_version_ok() {
  local bin="$1"
  "$bin" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)'
}

pick_python() {
  local cand
  for cand in python3.13 python3.12 python3; do
    if command -v "$cand" >/dev/null 2>&1 && py_version_ok "$cand"; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

PYTHON_BIN=""
if PYTHON_BIN="$(pick_python)"; then
  :
elif command -v module >/dev/null 2>&1; then
  echo "No Python >= ${MIN_PY_MAJOR}.${MIN_PY_MINOR} on PATH; trying module load python/3.13 or 3.12 ..." >&2
  if module load python/3.13 2>/dev/null || module load python/3.12 2>/dev/null; then
    if ! PYTHON_BIN="$(pick_python)"; then
      echo "module load succeeded but still no Python >= ${MIN_PY_MAJOR}.${MIN_PY_MINOR} on PATH" >&2
      echo "Try: module avail python" >&2
      exit 1
    fi
  else
    echo "Could not module load python/3.13 (or 3.12)." >&2
    echo "Inspect available modules with: module avail python" >&2
    echo "Need Python >= ${MIN_PY_MAJOR}.${MIN_PY_MINOR}; refusing to use an older system interpreter." >&2
    exit 1
  fi
else
  echo "No Python >= ${MIN_PY_MAJOR}.${MIN_PY_MINOR} on PATH and no module command." >&2
  echo "Install/load Python ${MIN_PY_MAJOR}.${MIN_PY_MINOR}+ and re-run." >&2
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
