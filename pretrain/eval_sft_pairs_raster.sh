#!/usr/bin/env bash
# Usage: eval_sft_pairs_raster.sh
# Waits for the Omniglot pair SFT run to finish, then scores its final weights on the official one-shot trials in
# raster position order (the single order it was trained on), one draw.
# Log: ~/omniglotProject/logs/eval_sft_pairs_raster.log, results: data/heldout/lm_eval/sketch50m_10b_sft_pairs_raster/.
set -uo pipefail
G=$HOME/omniglotProject/spark-gpt; L=$HOME/omniglotProject/logs
until [ -f "$G/logs/sketch50m_10b_sft_pairs_raster.exit" ]; do sleep 10; done
[ "$(cat "$G/logs/sketch50m_10b_sft_pairs_raster.exit")" = 0 ] || { echo "SFT failed" > "$L/eval_sft_pairs_raster.done"; exit 1; }
sleep 5
cd "$(dirname "$0")"
./run_eval.sh eval_sft_pairs_raster "$G/checkpoints/sketch50m_10b_sft_pairs_raster" ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --only-oneshot --orders raster || echo "eval failed"
echo finished > "$L/eval_sft_pairs_raster.done"
