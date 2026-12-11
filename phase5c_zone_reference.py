"""
Phase 5c -- One 2026-format strike zone per batter, for every season (decided by Thomas 2026-11-26)
===================================================================================================

Decision: rescale all seasons' map coordinates to the 2026 zone format; keep the recorded
ball/strike calls unchanged. Run this BEFORE phase5b_zones.py.

Finding (Phase 7 follow-up): in 2026 Statcast's sz_top / sz_bot are fixed per batter and equal
53.5% / 27.0% of the batter's height (mean ratios 0.535 / 0.270 vs MLB listed height,
SD 0.002 / 0.001). This matches the ABS zone definition.

Reference zone per batter (feet):
  * batted in 2026 -> his 2026 median sz_top / sz_bot (based on ABS-measured height)
  * otherwise      -> 0.535 * listed height and 0.270 * listed height (MLB Stats API `height`,
                      pulled by phase0b_external_pulls.py into data/external/batter_heights.csv)
The rulebook ball-radius margin (1.45 in) is added later, exactly as in phase5b_zones.py.

Output: data/interim/batter_zone_2026format.csv
"""

import pandas as pd

from common import EXT, INTERIM, load_season

TOP_RATIO, BOT_RATIO = 0.535, 0.270

heights = pd.read_csv(EXT / "batter_heights.csv").set_index("player_id")

# Actual 2026 zone: one fixed value per batter, so the median is that value
pitches_2026 = load_season(2026, ["batter", "game_type", "sz_top", "sz_bot"])
actual = pitches_2026.groupby("batter").agg(
    top_2026=("sz_top", lambda s: s.astype(float).median()),
    bot_2026=("sz_bot", lambda s: s.astype(float).median()))

ref = heights[["height_in"]].join(actual, how="left")
ref["top_formula"] = TOP_RATIO * ref.height_in / 12
ref["bot_formula"] = BOT_RATIO * ref.height_in / 12
ref["source"] = ref.top_2026.notna().map({True: "2026 actual", False: "height formula"})
ref["sz_top_ref"] = ref.top_2026.fillna(ref.top_formula)
ref["sz_bot_ref"] = ref.bot_2026.fillna(ref.bot_formula)
ref.to_csv(INTERIM / "batter_zone_2026format.csv")

# How well does the height formula reproduce the real 2026 zone? (inches)
batted_2026 = ref.dropna(subset=["top_2026"])
err_top = (batted_2026.top_formula - batted_2026.top_2026).abs() * 12
err_bot = (batted_2026.bot_formula - batted_2026.bot_2026).abs() * 12
print("batters:", len(ref), "|", ref.source.value_counts().to_dict())
print(f"formula vs actual 2026 zone (inches): "
      f"top median {err_top.median():.2f}, p95 {err_top.quantile(.95):.2f}, max {err_top.max():.2f}"
      f" | bottom median {err_bot.median():.2f}, p95 {err_bot.quantile(.95):.2f}, "
      f"max {err_bot.max():.2f}")
print(f"mean reference zone height: {((ref.sz_top_ref - ref.sz_bot_ref) * 12).mean():.2f} in")
