#!/usr/bin/env bash
# Usage: run.sh <out_dir> [train_ae.py args...]
# Holds ~/DDP_LOCK for the whole run and refuses to start if the GPU is busy.
set -euo pipefail
out=${1:?output dir}; shift
cd "$(dirname "$0")"
exec 9>"$HOME/DDP_LOCK"
flock -n 9 || { echo 'GPU lock is held'; exit 75; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then echo 'GPU occupied'; exit 75; fi
mkdir -p "$out"
trap 'code=$?; printf "%s\n" "$code" > "$out/exit_code.txt"' EXIT
export OMP_NUM_THREADS=4
"$HOME/miniforge3/envs/femtogpt-torch/bin/python" -u "${SCRIPT:-train_ae.py}" --out "$out" "$@" > "$out/train.log" 2>&1
