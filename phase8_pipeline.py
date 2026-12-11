"""
Phase 8 -- Data pipeline: leakage-safe pitch table and PA feature table (DATA 442 final project)
===============================================================================================

First step of the build order (CLAUDE_NN.md Section 3). Builds the two tables every later step
reads. Nothing here is learned or tuned; it only applies the definitions already settled in
data_check_report.md ("Decisions made by Thomas").

Chronological order ("strictly before the PA", decided 2026-11-26: PA-level cutoff)
----------------------------------------------------------------------------------
Every PA gets a global sequence number `pa_seq` (2019-2026), ordered by
    actual date -> scheduled game start (UTC) -> game_pk -> at_bat_number
where the actual date re-dates the resumed part of suspended games (phase6b). Later steps use
    pitches with pa_seq < this PA's pa_seq
as "everything known before this PA", including earlier PAs in the same game.

A. Pitch table  data/model/pitches_<year>.parquet  (2019-2026, game types R/F/D/L/W, every pitch)
   * keys: game_pk, at_bat_number, pitch_number, pa_seq, actual_date, season, batter, pitcher
   * location: u, v (zone-thirds of the rulebook zone, LHB mirrored, batter's 2026-format zone)
     and `zone29` (common.assign_zone; missing if the pitch has no location)
   * map channels (decided): swing, whiff (foul tip = whiff), contact, bip, xwoba_contact
   * `map_eligible`: the batter-map pitch rule of phase5b_zones.py (no position-player pitchers,
     no intentional-walk PAs, no bunt attempts, no automatic balls/strikes, no pitchouts,
     location and Statcast zone present)
   * pitch shape for the autoencoder, NOT mirrored for left-handed pitchers (decided 2026-11-26):
     release_speed, release_spin_rate, spin_axis, pfx_x, pfx_z, release_pos_x, release_pos_z,
     release_extension, arm_angle (+ p_throws, and pitch_type for reference only)
   * `arm_angle_filled`: arm_angle, or if it is missing the pitcher's mean observed arm angle over
     the prior season + this season strictly before the PA (decided 2026-11-26);
     `arm_angle_imputed` marks the filled pitches. Pitches with no earlier arm angle stay missing.
   * `shape_eligible`: all thrown pitches except those by flagged position players
     (decided 2026-11-26: not only pitches from model PAs). Automatic balls/strikes are not
     thrown pitches and have no shape data, so they are excluded too.
   * `in_model_pa`: the pitch belongs to a PA in pa_model_<year>
   * `pitch_group`: Statcast pitch_type folded into 8 families (PITCH_GROUP below; decided
     2026-11-26, replacing the learned VAE groups); missing for UN / unlabelled pitches

B. PA feature table  data/model/pa_features_<year>.parquet  (2020-2026)
   * every column of data/interim/pa_model_<year>.parquet (target = estimated xwOBA)
   * pa_seq, actual_date
   * relief flag + workload features from data/interim/outings.parquet (phase6), joined on
     (pitcher, game_pk, actual date). They count EARLIER outings only.
   * arm_angle_feat: mean pitch-level arm_angle of the pitcher over the prior season plus this
     season strictly before the PA (decided 2026-11-25); arm_angle_window_n = pitches in it.
     PAs with no arm angle in that window are dropped (decided 2026-11-25).
   2019 is not written: it has no arm angle and is used only for 2020's prior-season maps.

Checks (outputs/phase8/): row reconciliation, workload join coverage, 2025 zone counts against
phase5b's zone29_league_2025.csv, and a brute-force leakage test of the arm-angle feature.
"""

import numpy as np
import pandas as pd

from common import (HALF_W_IN, INTERIM, R_BALL_IN, ROOT, SEASONS, SWING, ZONES, assign_zone,
                    game_start_times, in_intentional_walk_pa, is_bunt_pitch, load_season, out_dir,
                    position_players)

# Pitch groups = Statcast pitch_type families (decided by Thomas 2026-11-26, replacing the
# unsupervised VAE groups -- see the report). 8 groups, NOT split by pitcher hand. Rare labels are
# folded into the nearest family; UN (unknown) and missing labels get no group.
PITCH_GROUP = {"FF": "four_seam", "FA": "four_seam",
               "SI": "sinker",
               "FC": "cutter",
               "SL": "slider",
               "ST": "sweeper",
               "CU": "curveball", "KC": "curveball", "SV": "curveball", "CS": "curveball",
               "EP": "curveball",
               "CH": "changeup", "SC": "changeup", "KN": "changeup",
               "FS": "splitter", "FO": "splitter"}
PITCH_GROUPS = ["four_seam", "sinker", "cutter", "slider", "sweeper", "curveball", "changeup",
                "splitter"]

MODEL = ROOT / "data" / "model"
MODEL.mkdir(parents=True, exist_ok=True)
OUT = out_dir("phase8")
PA_KEY = ["game_pk", "at_bat_number"]
FEATURE_SEASONS = range(2020, 2027)

WHIFF = {"swinging_strike", "swinging_strike_blocked", "foul_tip"}      # foul tip = whiff
CONTACT = {"foul", "hit_into_play"}
AUTOMATIC = ["automatic_ball", "automatic_strike"]                       # no pitch was thrown
NO_REAL_PITCH = AUTOMATIC + ["pitchout", "foul_pitchout", "swinging_pitchout"]
SHAPE = ["release_speed", "release_spin_rate", "spin_axis", "pfx_x", "pfx_z", "release_pos_x",
         "release_pos_z", "release_extension", "arm_angle"]
WORKLOAD = (["relief"] + [f"pitches_{n}d" for n in [1, 2, 3, 5, 7]]
            + [f"outings_{n}d" for n in [1, 2, 3, 5, 7]]
            + ["days_since_last_capped", "first_outing_of_season"])
RAW_COLS = (["game_type", "game_date", "game_pk", "at_bat_number", "pitch_number", "batter",
             "pitcher", "stand", "p_throws", "events", "description", "des", "pitch_type",
             "plate_x", "plate_z", "sz_top", "sz_bot", "estimated_woba_using_speedangle"]
            + SHAPE)

R_FT = R_BALL_IN / 12                         # ball radius in feet
THIRD_W_IN = 2 * HALF_W_IN / 3                # width of one zone-third, inches
ZONE_REF = pd.read_csv(INTERIM / "batter_zone_2026format.csv",
                       index_col="player_id")[["sz_top_ref", "sz_bot_ref"]]
SUSP_DATES = pd.read_csv(INTERIM / "suspended_pa_dates.csv")[PA_KEY + ["actual_date"]]


# ---------------------------------------------------------------------------
# Step 1: global chronological order of every PA (2019-2026)
# ---------------------------------------------------------------------------
def pa_order() -> pd.DataFrame:
    """One row per PA: actual date, game start and its global sequence number pa_seq."""
    frames = []
    for year in SEASONS:
        pitches = load_season(year, ["game_type", "game_pk", "game_date", "at_bat_number"])
        pas = pitches.drop_duplicates(PA_KEY)[PA_KEY + ["game_date"]].copy()
        pas["season"] = year
        frames.append(pas)
    pas = pd.concat(frames, ignore_index=True)

    # Re-date the resumed part of suspended games (Statcast keeps the original date)
    pas = pas.merge(SUSP_DATES, on=PA_KEY, how="left")
    pas["actual_date"] = pd.to_datetime(pas["actual_date"].fillna(pas["game_date"].str[:10]))
    pas["game_start"] = pas["game_pk"].map(game_start_times())
    assert pas["game_start"].notna().all(), "game missing from the schedule"

    pas = pas.sort_values(["actual_date", "game_start", "game_pk", "at_bat_number"])
    pas["pa_seq"] = np.arange(len(pas), dtype=np.int64)
    return pas[PA_KEY + ["season", "actual_date", "pa_seq"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 2: the pitch table, one season at a time
# ---------------------------------------------------------------------------
def build_pitches(year: int, order: pd.DataFrame, model_pas: pd.DataFrame) -> pd.DataFrame:
    df = load_season(year, RAW_COLS)
    df = df.merge(order[PA_KEY + ["actual_date", "pa_seq"]], on=PA_KEY, how="left")
    df["season"] = year
    pos_players = position_players(year)

    # --- location: batter's 2026-format rulebook zone, LHB mirrored (phase5b definitions) ---
    df = df.join(ZONE_REF, on="batter")
    assert df["sz_top_ref"].notna().all(), "batter missing from batter_zone_2026format.csv"
    lo = df["sz_bot_ref"] - R_FT
    hi = df["sz_top_ref"] + R_FT
    sign = np.where(df["stand"].eq("L"), -1.0, 1.0)
    df["u"] = df["plate_x"].astype(float) * 12 * sign / THIRD_W_IN
    df["v"] = 3 * (df["plate_z"].astype(float) - lo) / (hi - lo)
    has_location = df[["u", "v"]].notna().all(axis=1).to_numpy()
    zone = assign_zone(df["u"].to_numpy(), df["v"].to_numpy())
    zone[~has_location] = None                     # assign_zone would call a NaN pitch W_high
    df["zone29"] = pd.Series(zone, index=df.index, dtype="string")

    # --- which pitches feed the batter maps (same rule as phase5b_zones.py) ---
    by_position_player = df["pitcher"].isin(pos_players)
    not_a_real_pitch = df["description"].isin(NO_REAL_PITCH) | df["pitch_type"].eq("PO")
    no_location = df[["plate_x", "plate_z", "sz_top", "sz_bot"]].isna().any(axis=1)
    bad_zone = ~(df["sz_top"].astype(float) > df["sz_bot"].astype(float))
    excluded = (by_position_player | in_intentional_walk_pa(df) | is_bunt_pitch(df)
                | not_a_real_pitch | no_location | bad_zone)
    df["map_eligible"] = ~excluded.fillna(True).astype(bool)

    # --- map channels ---
    xwoba = df["estimated_woba_using_speedangle"].astype(float)
    df["swing"] = df["description"].isin(SWING)
    df["whiff"] = df["description"].isin(WHIFF)
    df["contact"] = df["description"].isin(CONTACT)
    df["bip"] = df["description"].eq("hit_into_play") & xwoba.notna()
    df["xwoba_contact"] = xwoba.where(df["bip"])                   # damage on contact

    # --- pitch group from the Statcast label (8 families; missing / UN -> no group) ---
    df["pitch_group"] = df["pitch_type"].map(PITCH_GROUP).astype("string")

    # --- pitch shape (raw, not mirrored): pitcher-side inputs and the VAE comparison ---
    for col in SHAPE:
        df[col] = df[col].astype(float)
    thrown = ~df["description"].isin(AUTOMATIC)
    df["shape_eligible"] = (thrown & ~by_position_player).astype(bool)

    # --- does this pitch belong to a PA the model predicts? ---
    df["in_model_pa"] = df.set_index(PA_KEY).index.isin(pd.MultiIndex.from_frame(model_pas))

    columns = (["game_pk", "at_bat_number", "pitch_number", "pa_seq", "actual_date", "season",
                "game_type", "batter", "pitcher", "stand", "p_throws", "description",
                "u", "v", "zone29", "map_eligible", "swing", "whiff", "contact", "bip",
                "xwoba_contact", "pitch_type", "pitch_group"] + SHAPE + ["shape_eligible", "in_model_pa"])
    return df[columns].sort_values(["pa_seq", "pitch_number"]).reset_index(drop=True)


def arm_angle_by_pa(pitches: pd.DataFrame) -> pd.DataFrame:
    """Per (pitcher, PA): sum and count of non-missing arm_angle over the pitches he threw."""
    has_arm = pitches["arm_angle"].notna()
    per_pa = pitches.assign(arm=pitches["arm_angle"].where(has_arm, 0.0), arm_n=has_arm) \
                    .groupby(["pitcher", "season", "pa_seq"], as_index=False) \
                    .agg(arm_sum=("arm", "sum"), arm_n=("arm_n", "sum"))
    return per_pa


# ---------------------------------------------------------------------------
# Step 3: arm-angle feature = prior season + season-to-date (strictly before the PA)
# ---------------------------------------------------------------------------
def arm_angle_feature(per_pa: pd.DataFrame) -> pd.DataFrame:
    per_pa = per_pa.sort_values(["pitcher", "pa_seq"]).reset_index(drop=True)
    by_pitcher_season = per_pa.groupby(["pitcher", "season"])

    # Season-to-date: running total of EARLIER PAs this season (exclusive cumulative sum)
    per_pa["std_sum"] = by_pitcher_season["arm_sum"].cumsum() - per_pa["arm_sum"]
    per_pa["std_n"] = by_pitcher_season["arm_n"].cumsum() - per_pa["arm_n"]

    # Prior season: the pitcher's full-season totals from season - 1
    totals = by_pitcher_season[["arm_sum", "arm_n"]].sum().reset_index()
    totals["season"] += 1
    totals = totals.rename(columns={"arm_sum": "prior_sum", "arm_n": "prior_n"})
    per_pa = per_pa.merge(totals, on=["pitcher", "season"], how="left")
    per_pa[["prior_sum", "prior_n"]] = per_pa[["prior_sum", "prior_n"]].fillna(0)

    window_n = per_pa["prior_n"] + per_pa["std_n"]
    per_pa["arm_angle_window_n"] = window_n.astype(int)
    per_pa["arm_angle_feat"] = ((per_pa["prior_sum"] + per_pa["std_sum"])
                                / window_n.where(window_n > 0))
    return per_pa[["pitcher", "pa_seq", "arm_angle_feat", "arm_angle_window_n"]]


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
order = pa_order()
print(f"{len(order):,} PAs ordered (2019-2026)", flush=True)
model = {y: pd.read_parquet(INTERIM / f"pa_model_{y}.parquet") for y in SEASONS}

per_pa_frames, recon, group_rows, zone_2025 = [], [], [], None
for y in SEASONS:
    pitches = build_pitches(y, order, model[y][PA_KEY])
    pitches.to_parquet(MODEL / f"pitches_{y}.parquet", index=False)
    per_pa_frames.append(arm_angle_by_pa(pitches))
    if y == 2025:
        zone_2025 = pitches[pitches["map_eligible"]]
    group_rows.append(pitches.loc[pitches["map_eligible"], "pitch_group"].fillna("<none>")
                      .value_counts(normalize=True).mul(100).round(3).rename(y))
    recon.append({"season": y, "pitches": len(pitches),
                  "missing_pa_seq": int(pitches["pa_seq"].isna().sum()),
                  "with_location": int(pitches["zone29"].notna().sum()),
                  "map_eligible": int(pitches["map_eligible"].sum()),
                  "map_eligible_no_group": int((pitches["map_eligible"]
                                                & pitches["pitch_group"].isna()).sum()),
                  "shape_eligible": int(pitches["shape_eligible"].sum()),
                  "shape_eligible_all_9_shape_cols": int(pitches.loc[pitches["shape_eligible"], SHAPE]
                                                         .notna().all(axis=1).sum()),
                  "shape_eligible_no_arm_angle": int((pitches["shape_eligible"]
                                                      & pitches["arm_angle"].isna()).sum()),
                  "in_model_pa": int(pitches["in_model_pa"].sum()),
                  "model_PAs": len(model[y]),
                  "model_PAs_found_in_pitches": int(pitches.loc[pitches["in_model_pa"], PA_KEY]
                                                    .drop_duplicates().shape[0])})
    print(f"{y}: {len(pitches):,} pitches written", flush=True)
    del pitches

arm = arm_angle_feature(pd.concat(per_pa_frames, ignore_index=True))

# ---------------------------------------------------------------------------
# Step 4: fill missing pitch-level arm angle from the pitcher's earlier pitches
# (Thomas 2026-11-26: "constructed with previous pitches, try that before dropping").
# Same window as the PA feature: prior season + this season strictly before the PA, built
# from OBSERVED arm angles only (filled values never feed later fills).
# ---------------------------------------------------------------------------
fill_rows = []
for y in SEASONS:
    pitches = pd.read_parquet(MODEL / f"pitches_{y}.parquet")
    window_mean = pitches[["pitcher", "pa_seq"]].merge(arm, on=["pitcher", "pa_seq"],
                                                       how="left")["arm_angle_feat"].to_numpy()
    observed = pitches["arm_angle"].notna()
    pitches.insert(pitches.columns.get_loc("arm_angle") + 1, "arm_angle_filled",
                   pitches["arm_angle"].fillna(pd.Series(window_mean, index=pitches.index)))
    pitches.insert(pitches.columns.get_loc("arm_angle_filled") + 1, "arm_angle_imputed",
                   ~observed & pitches["arm_angle_filled"].notna())
    pitches.to_parquet(MODEL / f"pitches_{y}.parquet", index=False)

    shape_ok = pitches["shape_eligible"]
    filled_shape = SHAPE[:-1] + ["arm_angle_filled"]
    fill_rows.append({"season": y,
                      "shape_eligible": int(shape_ok.sum()),
                      "arm_angle_observed": int((shape_ok & observed).sum()),
                      "arm_angle_imputed": int((shape_ok & pitches["arm_angle_imputed"]).sum()),
                      "arm_angle_still_missing": int((shape_ok & pitches["arm_angle_filled"].isna()).sum()),
                      "complete_shape_before_fill": int(pitches.loc[shape_ok, SHAPE].notna().all(axis=1).sum()),
                      "complete_shape_after_fill": int(pitches.loc[shape_ok, filled_shape].notna().all(axis=1).sum())})
    del pitches
arm_fill = pd.DataFrame(fill_rows)
arm_fill["complete_after_fill_pct"] = (arm_fill.complete_shape_after_fill / arm_fill.shape_eligible
                                       * 100).round(2)
arm_fill.to_csv(OUT / "arm_angle_fill.csv", index=False)

outings =pd.read_parquet(INTERIM / "outings.parquet",
                          columns=["pitcher", "game_pk", "game_date"] + WORKLOAD) \
            .rename(columns={"game_date": "actual_date"})

pa_rows = []
for y in FEATURE_SEASONS:
    pa = model[y].merge(order[PA_KEY + ["actual_date", "pa_seq"]], on=PA_KEY, how="left")
    pa = pa.merge(outings, on=["pitcher", "game_pk", "actual_date"], how="left")
    pa = pa.merge(arm, on=["pitcher", "pa_seq"], how="left")
    no_workload = int(pa["relief"].isna().sum())
    no_arm = pa["arm_angle_feat"].isna()
    features = pa[~no_arm].sort_values("pa_seq").reset_index(drop=True)
    features["relief"] = features["relief"].astype(bool)
    features.to_parquet(MODEL / f"pa_features_{y}.parquet", index=False)
    pa_rows.append({"season": y, "model_PAs": len(pa), "missing_pa_seq": int(pa["pa_seq"].isna().sum()),
                    "missing_workload": no_workload,
                    "dropped_no_arm_angle": int(no_arm.sum()),
                    "dropped_pct": round(no_arm.mean() * 100, 2),
                    "dropped_relief": int((no_arm & pa["relief"].fillna(False).astype(bool)).sum()),
                    "written": len(features),
                    "relief_PAs_written": int(features["relief"].sum()),
                    "median_arm_window_n": float(features["arm_angle_window_n"].median())})
    print(f"{y}: {len(features):,} PA feature rows written", flush=True)

# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
recon = pd.DataFrame(recon)
pa_summary = pd.DataFrame(pa_rows)
recon.to_csv(OUT / "pitch_table_reconciliation.csv", index=False)
group_shares = pd.concat(group_rows, axis=1).reindex(PITCH_GROUPS + ["<none>"]).fillna(0)
group_shares.to_csv(OUT / "pitch_group_shares.csv")
pa_summary.to_csv(OUT / "pa_features_summary.csv", index=False)

# 1. Zone counts and channels in 2025 must equal phase5b's league table exactly
ours = zone_2025.groupby("zone29").agg(pitches=("swing", "size"), swing_rate=("swing", "mean"),
                                       whiffs=("whiff", "sum"), swings=("swing", "sum"),
                                       bip=("bip", "sum")).reindex(ZONES)
ours["swing_rate"] = (ours.swing_rate * 100).round(1)
ours["whiff_per_swing"] = (ours.whiffs / ours.swings * 100).round(1)
phase5b = pd.read_csv(ROOT / "outputs" / "phase5" / "zone29_league_2025.csv", index_col=0)
zone_match = {col: bool((ours[col].values == phase5b[col].values).all())
              for col in ["pitches", "swing_rate", "whiff_per_swing", "bip"]}

# 2. Leakage test: recompute arm_angle_feat by brute force for 200 random PAs, using only the
#    pitcher's pitches from the prior season and from earlier PAs this season
rng = np.random.default_rng(442)
sample = pd.concat([pd.read_parquet(MODEL / f"pa_features_{y}.parquet",
                                    columns=["pitcher", "season", "pa_seq", "arm_angle_feat"])
                    for y in FEATURE_SEASONS], ignore_index=True)
sample = sample.iloc[rng.choice(len(sample), 200, replace=False)]
pitcher_arm = {}
for y in sorted(set(sample.season) | set(sample.season - 1)):
    p = pd.read_parquet(MODEL / f"pitches_{y}.parquet", columns=["pitcher", "season", "pa_seq",
                                                                 "arm_angle"])
    pitcher_arm[y] = p[p.pitcher.isin(sample.pitcher) & p.arm_angle.notna()]
leak_diffs = []
for row in sample.itertuples():
    prior = pitcher_arm[row.season - 1]
    current = pitcher_arm[row.season]
    window = pd.concat([prior.loc[prior.pitcher == row.pitcher, "arm_angle"],
                        current.loc[(current.pitcher == row.pitcher)
                                    & (current.pa_seq < row.pa_seq), "arm_angle"]])
    leak_diffs.append(abs(window.mean() - row.arm_angle_feat))
leak = {"PAs_tested": len(leak_diffs), "max_abs_diff": float(np.max(leak_diffs)),
        "all_match_1e-9": bool(np.max(leak_diffs) < 1e-9)}

checks = {"zone29_2025_matches_phase5b": zone_match, "arm_angle_leakage_test": leak,
          "pa_seq_unique": bool(order["pa_seq"].is_unique)}
pd.Series({"zone_match_" + k: v for k, v in zone_match.items()}
          | {"leak_" + k: v for k, v in leak.items()}).to_csv(OUT / "pipeline_checks.csv")

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print("\n=== pitch table ===\n", recon.to_string(index=False))
print("\n=== pitch group share of map-eligible pitches (%) ===\n", group_shares.to_string())
print("\n=== pitch-level arm angle fill (shape-eligible pitches) ===\n",
      arm_fill.to_string(index=False))
print("\n=== PA feature table ===\n", pa_summary.to_string(index=False))
print("\n=== checks ===\n", checks)
