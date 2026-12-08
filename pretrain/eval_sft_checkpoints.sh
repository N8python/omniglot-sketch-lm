#!/usr/bin/env bash
# Usage: eval_sft_checkpoints.sh
# Waits for the Omniglot SFT run to finish, then scores each epoch's checkpoint on the official one-shot trials
# (forward likelihood is the headline; independent orders, 32 draws), one after another.
# Logs: ~/omniglotProject/logs/eval_sft_step<step>.log, results: data/heldout/lm_eval/sketch50m_10b_sft_omniglot/.
set -uo pipefail
G=$HOME/omniglotProject/spark-gpt; R=$G/checkpoints/sketch50m_10b_sft_omniglot; L=$HOME/omniglotProject/logs
until [ -f "$G/logs/sketch50m_10b_sft_omniglot.exit" ]; do sleep 10; done
[ "$(cat "$G/logs/sketch50m_10b_sft_omniglot.exit")" = 0 ] || { echo "SFT failed" > "$L/eval_sft.done"; exit 1; }
sleep 5
cd "$(dirname "$0")"
for step in 0000215 0000430 0000645; do
  ./run_eval.sh "eval_sft_step$step" "$R" ../fsq_ae/artifacts/masked_w4_aug_ft2_seed0 --only-oneshot --orders independent --draws 32 --checkpoint "ckpt_step$step.pt" || echo "step $step failed"
done
echo finished > "$L/eval_sft.done"
