#!/bin/bash
# Stage 5: H2/H3, scoring real bullpen decisions (called "H4" in the code).
#   2025: attn_full vs attn_gnn vs platoon-only, with K/FIP/RA9, season baselines and runs saved.
#   2026 (exploratory): attn_full (switch-hitter fix, position players dropped), then the GNN trained on
#   2021-25, and the same comparisons. Final run folders are listed in common.FINAL_RUNS.
# Resumable: finished H2 runs and trained seeds are skipped.
source "$(dirname "$0")/_common.sh"

score() {   # secondary measures, season baseline and runs saved for one H2 run folder
  run "$1_secondary" phase16b_h4_secondary.py --dir $1
  run "$1_season"    phase20b_h4_season_baseline.py $1
  run "$1_runs"      phase21a_runs_saved.py --h4 $1
}

# ---------------- 2025 (validation) ----------------
for spec in "attn_full tune_L2 phase22_full_2025" "attn_gnn gnn_L2 phase22_gnn_2025"; do
  set -- $spec
  if [ ! -f "outputs/$3/h4_results.json" ]; then
    run "$3_h4" phase20_h4_attention.py --season 2025 --rank matchup --panel-hands both --variant $1 --layers 2 --tag $2 --out $3
  fi
  score $3
done
run phase22_compare phase22_compare_decisions.py
run phase22b_2025 phase22b_platoon_baseline.py --models phase22_full_2025 phase22_gnn_2025 --out phase22_platoon_2025
score phase22_platoon_2025
for m in full gnn; do
  run "phase22_compare_platoon_$m" phase22_compare_decisions.py --a phase22_platoon_2025 --b phase22_${m}_2025 --name _platoon_vs_$m
done

# ---------------- 2026 (exploratory), attention model ----------------
if [ ! -f outputs/phase20d/h4_results.json ]; then
  run phase20d_h4 phase20_h4_attention.py --rank matchup --panel-hands both
fi
score phase20d
if [ ! -f outputs/phase20d_sw/h4_results.json ]; then      # re-predict switch-hitter rows only
  run phase20d_sw phase20_h4_attention.py --rank matchup --panel-hands both --patch phase20d --out phase20d_sw
fi
run phase20d_sw_nopp phase20e_drop_position_players.py phase20d_sw
score phase20d_sw_nopp
run phase22b_2026 phase22b_platoon_baseline.py --models phase20d_sw_nopp --out phase22_platoon_2026
score phase22_platoon_2026

# ---------------- 2026 (exploratory), GNN trained on 2021-25 ----------------
for s in 1 2 3 4 5; do
  if [ -f "outputs/phase19/test2026/attn_gnn_test2026_seed$s.npy" ]; then echo "skip gnn 2026 seed $s"; continue; fi
  run "gnn_test2026_seed$s" phase19c_attention_tune.py --variant attn_gnn --layers 2 --tag test2026 --seed $s \
      --train 2021 2022 2023 2024 2025 --val 2026 --exploratory-2026
done
run gnn_eval_2026 phase19e_eval.py --year 2026 --variant attn_gnn --tag test2026 --vs attn_full:test2026
if [ ! -f outputs/phase22_gnn_2026/h4_results.json ]; then
  run phase22_gnn_2026_h4 phase20_h4_attention.py --rank matchup --panel-hands both --fix-switch --variant attn_gnn \
      --layers 2 --out phase22_gnn_2026
fi
run phase22_gnn_2026_nopp phase20e_drop_position_players.py phase22_gnn_2026
D=phase22_gnn_2026_nopp
score $D
run phase22_compare_2026 phase22_compare_decisions.py --a phase20d_sw_nopp --b $D
run phase22c_2026        phase22c_gnn_robustness.py --full phase20d_sw_nopp --gnn $D --season 2026
run phase22b_2026_both   phase22b_platoon_baseline.py --models phase20d_sw_nopp $D --out phase22_platoon_2026
echo "STAGE 5 DONE"
