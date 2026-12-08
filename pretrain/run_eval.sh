#!/usr/bin/env bash
# Usage: run_eval.sh <log name> [eval_omniglot.py args]
# Holds ~/DDP_LOCK for the whole run and refuses to start if the GPU is busy.
# Log: ~/omniglotProject/logs/<log name>.log, exit code: ~/omniglotProject/logs/<log name>.exit
set -uo pipefail
name=${1:?log name}; shift
cd "$(dirname "$0")"
mkdir -p "$HOME/omniglotProject/logs"; log=$HOME/omniglotProject/logs/$name; rm -f "$log.exit"
exec 9>"$HOME/DDP_LOCK"
flock -n 9 || { echo 'GPU lock is held'; exit 75; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then echo 'GPU occupied'; exit 75; fi
export OMP_NUM_THREADS=4
"$HOME/miniforge3/envs/femtogpt-torch/bin/python" -u eval_omniglot.py "$@" > "$log.log" 2>&1
code=$?; printf '%s\n' "$code" > "$log.exit"; exit "$code"
