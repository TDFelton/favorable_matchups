#!/bin/bash
# Every stage in order. Each stage can also be run on its own; finished training runs are skipped on rerun.
set -e
D="$(dirname "$0")"
bash "$D/01_data.sh"
bash "$D/02_cnn.sh"
bash "$D/03_attention.sh"
bash "$D/04_gnn_2025.sh"
bash "$D/05_decisions.sh"
echo "ALL STAGES DONE"
