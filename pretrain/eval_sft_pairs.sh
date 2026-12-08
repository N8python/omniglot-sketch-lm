#!/usr/bin/env bash
# Usage: eval_sft_pairs.sh
# Waits for the Omniglot pair SFT run to finish, then scores its final weights on the official one-shot trials with
# matched position orders (the format it was trained on), 32 draws.
# Log: ~/omniglotProject/logs/eval_sft_pairs.log, results: data/heldout/lm_eval/sketch50m_10b_sft_pairs/.
set -uo pipefail
G=$HOME/omniglotProject/spark-gpt; L=$HOME/omniglotProject/logs
until [ -f "$G/logs/sketch50m_10b_sft_pairs.exit" ]; do sleep 10; done
[ "$(cat "$G/logs/sketch50m_10b_sft_pairs.exit")" = 0 ] || { echo "SFT failed" > "$L/eval_sft_pairs.done"; exit 1; }
sleep 5
cd "$(dirname "$0")"
./run_eval.sh eval_sft_pairs "$G/checkpoints/sketch50m_10b_sft_pairs" ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --only-oneshot --orders matched --draws 32 || echo "eval failed"
echo finished > "$L/eval_sft_pairs.done"
