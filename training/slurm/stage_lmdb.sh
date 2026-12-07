#!/usr/bin/env bash
# Sourced by smoke.sbatch / distill.sbatch. Defines stage_lmdb SRC:
# copies the LMDB (a single file, or a directory LMDB) to node-local storage
# (${TMPDIR:-/tmp}) when df shows >= 1.2x its size free, and exports LMDB_USE
# to the local copy; otherwise exports LMDB_USE=SRC with a warning.
# The copy is removed by an EXIT trap. The label cache is keyed by LMDB content,
# not path, so the copy reuses the cache built on SRC.

STAGE_DIR=""

_stage_lmdb_cleanup() {
  if [[ -n "${STAGE_DIR}" && -d "${STAGE_DIR}" ]]; then
    echo "[stage_lmdb] removing ${STAGE_DIR}"
    rm -rf -- "${STAGE_DIR}"
  fi
}

_stage_lmdb_size_kb() {
  if [[ -d "$1" ]]; then
    du -sk -- "$1" | awk '{print $1}'
  else
    local bytes
    bytes="$(stat -c %s -- "$1" 2>/dev/null || stat -f %z -- "$1")"
    echo $(( (bytes + 1023) / 1024 ))
  fi
}

stage_lmdb() {
  local src="$1"
  export LMDB_USE="${src}"
  if [[ ! -e "${src}" ]]; then
    echo "[stage_lmdb] WARNING: ${src} not found; using it as given" >&2
    return 0
  fi

  local base="${TMPDIR:-/tmp}"
  local need_kb free_kb
  need_kb="$(_stage_lmdb_size_kb "${src}")"
  free_kb="$(df -Pk -- "${base}" | awk 'NR==2 {print $4}')"
  if [[ -z "${free_kb}" ]] || (( free_kb * 10 < need_kb * 12 )); then
    echo "[stage_lmdb] WARNING: ${base} has ${free_kb:-?} KB free, need 1.2x ${need_kb} KB;" \
      "reading LMDB from network path ${src}" >&2
    return 0
  fi

  STAGE_DIR="$(mktemp -d "${base}/face_reco_lmdb.${SLURM_JOB_ID:-$$}.XXXXXX")"
  trap _stage_lmdb_cleanup EXIT
  trap 'exit 143' TERM
  local dest
  dest="${STAGE_DIR}/$(basename -- "${src}")"
  echo "[stage_lmdb] copying ${src} (${need_kb} KB) -> ${dest}"
  local t0=${SECONDS}
  if cp -r -- "${src}" "${dest}"; then
    echo "[stage_lmdb] copied in $(( SECONDS - t0 )) s; LMDB_USE=${dest}"
    export LMDB_USE="${dest}"
  else
    echo "[stage_lmdb] WARNING: copy failed; reading LMDB from network path ${src}" >&2
    _stage_lmdb_cleanup
    STAGE_DIR=""
  fi
}
