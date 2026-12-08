#!/usr/bin/env bash
# Usage: run_build.sh <log name> [build_corpus.py args...]
# Holds ~/DDP_LOCK for the whole build and refuses to start if the GPU is busy. Log and exit code go to ~/omniglotProject/logs.
set -euo pipefail
name=${1:?log name}; shift
cd "$(dirname "$0")"
exec 9>"$HOME/DDP_LOCK"
flock -n 9 || { echo 'GPU lock is held'; exit 75; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then echo 'GPU occupied'; exit 75; fi
logs="$HOME/omniglotProject/logs"; mkdir -p "$logs"
trap 'code=$?; printf "%s\n" "$code" > "$logs/$name.exit"' EXIT
export OMP_NUM_THREADS=8
"$HOME/miniforge3/envs/femtogpt-torch/bin/python" -u build_corpus.py "$@" > "$logs/$name.log" 2>&1
