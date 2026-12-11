#!/bin/bash
# Stage 3: the cross-attention model. Build its GPU inputs, train the untuned base runs (tag "final"),
# then run_attention_pipeline.py: tuning grid on 2025 -> selection -> seeds 3-5 -> 2025 eval ->
# retrain 2021-25 (5 seeds) -> 2026 eval (exploratory). Every training run is skipped if its output exists.
source "$(dirname "$0")/_common.sh"

run phase19b_attention_data phase19b_attention_data.py
for v in attn_full attn_no_neighbours attn_prior_only; do
  for s in 1 2 3 4 5; do
    if [ -f "outputs/phase19/tune/${v}_final_seed$s.npy" ]; then echo "skip $v final seed $s"; continue; fi
    run "phase19c_${v}_final_seed$s" phase19c_attention_tune.py --variant $v --epochs 6 --seed $s --tag final
  done
done
run run_attention_pipeline run_attention_pipeline.py      # progress: logs/pipeline_status.txt
echo "STAGE 3 DONE"
