#!/bin/bash
# Stage 2: the batter-map CNN baseline. Tune on 2025, then 5 seeds x 3 variants for 2025 and 2026,
# the H1 test for each season, and the CNN's 2026 bullpen-decision run (stage 5 checks its pools against it).
# Set SKIP_TUNE=1 to skip the tuning grid: phase14 has the chosen settings built in.
source "$(dirname "$0")/_common.sh"

if [ "${SKIP_TUNE:-0}" != 1 ]; then
  run phase13_tune_reg phase13_matchup_cnn.py --residual --lr 1e-4 --k 25 --dropout 0.3 0.5 \
      --noise 0 0.1 0.3 --weight-decay 1e-4 1e-3 --epochs 20 --tag _reg
fi
run phase14_2025 phase14_final.py --train 2021 2022 2023 2024 --test 2025
run phase14_2026 phase14_final.py --train 2021 2022 2023 2024 2025 --test 2026 --confirm-2026
run phase15_2025 phase15_evaluate.py --test 2025
run phase15_2026 phase15_evaluate.py --test 2026
run phase16_h4   phase16_h4.py
echo "STAGE 2 DONE"
