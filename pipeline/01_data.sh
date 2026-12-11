#!/bin/bash
# Stage 1: download and build every model input (data/raw -> data/interim -> data/model).
# Needs internet (Baseball Savant via pybaseball, MLB Stats API). Downloads are cached and skipped on rerun.
source "$(dirname "$0")/_common.sh"

run phase0_download        phase0_download.py            # Statcast pitches 2019-2026 + MLB schedules
run phase0b_external       phase0b_external_pulls.py     # pitcher positions, Savant xstats, arm angle, heights
run phase2_target          phase2_target.py              # PA rows + xwOBA target (data/interim/pa_<y>)
run phase3_filters         phase3_filters.py             # model PAs (data/interim/pa_model_<y>)
run phase5c_zone_reference phase5c_zone_reference.py     # one 2026-format strike zone per batter
run phase5b_zones          phase5b_zones.py              # 29-zone layout (phase8 reads its league table)
run phase6b_suspended      phase6b_suspended_games.py    # re-date resumed suspended games (MLB game feeds)
run phase6_workload        phase6_workload.py            # outings table for workload features
run phase8_pipeline        phase8_pipeline.py            # leakage-safe pitch and PA feature tables
run phase10_batter_maps    phase10_batter_maps.py        # shrunk batter maps + daily similar batters
run phase11_pitcher_inputs phase11_pitcher_inputs.py     # pitcher-side CNN inputs
run phase12_baselines      phase12_baselines.py          # league / platoon / shrunk xwOBA / log5 baselines
echo "STAGE 1 DONE"
