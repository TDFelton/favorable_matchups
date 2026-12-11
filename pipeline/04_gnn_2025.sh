#!/bin/bash
# Stage 4: the arsenal GNN on 2025 (validation): 5 seeds with attn_full's settings, H1 comparison, then the
# small GNN tune (1 or 3 GNN layers, no edge features, 3x graph learning rate), each scored on 2025 decisions.
source "$(dirname "$0")/_common.sh"

# --- GNN, 5 seeds, trained 2021-24, validated 2025 ---
run gnn_smoke phase19c_attention_tune.py --variant attn_gnn --layers 2 --epochs 1 --max-batches 50 --tag smoke
for s in 1 2 3 4 5; do
  if [ -f "outputs/phase19/tune/attn_gnn_gnn_L2_seed$s.npy" ]; then echo "skip gnn seed $s"; continue; fi
  run "gnn_L2_seed$s" phase19c_attention_tune.py --variant attn_gnn --layers 2 --tag gnn_L2 --seed $s
done
run gnn_eval_2025 phase19e_eval.py --year 2025 --variant attn_gnn --tag gnn_L2 --vs attn_full:tune_L2

# --- small GNN tune, scored on 2025 bullpen decisions ---
score() {   # $1 name  $2 tag  $3.. extra architecture flags
  local name=$1 tag=$2; shift 2
  local D=phase24_$name
  if [ ! -f "outputs/$D/h4_results.json" ]; then
    run "${D}_h4" phase20_h4_attention.py --season 2025 --rank matchup --panel-hands both --variant attn_gnn --layers 2 \
        --tag $tag --seeds 1 2 --out $D "$@"
  fi
  run "${D}_secondary" phase16b_h4_secondary.py --dir $D
  run "${D}_season"    phase20b_h4_season_baseline.py $D
  if [ "$name" != base ]; then
    run "${D}_vs_base" phase22c_gnn_robustness.py --full phase24_base --gnn $D --season 2025
  fi
}
score base gnn_L2
for spec in "g1 gnnt_g1 --gnn-layers 1" "g3 gnnt_g3 --gnn-layers 3" "noedge gnnt_noedge --gnn-no-edges" "lr3 gnnt_lr3 --gnn-lr-mult 3"; do
  set -- $spec
  name=$1; tag=$2; shift 2
  arch=""; train_extra=""
  case $name in
    lr3) train_extra="$*" ;;                      # learning rate: training only, same architecture
    *)   arch="$*"; train_extra="$*" ;;
  esac
  for s in 1 2; do
    if [ -f "outputs/phase19/tune/attn_gnn_${tag}_seed$s.pt" ]; then echo "skip $name seed $s"; continue; fi
    run "gnn_tune_${tag}_seed$s" phase19c_attention_tune.py --variant attn_gnn --layers 2 --tag $tag --seed $s \
        --skip-epoch-eval $train_extra
  done
  score $name $tag $arch
done
run phase24_summary phase24_gnn_tune_summary.py
echo "STAGE 4 DONE"
