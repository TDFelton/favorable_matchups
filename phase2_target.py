"""
Phase 2 -- Target construction sanity check (DATA 442 final project, data check)
================================================================================

1. Build PA-level rows = the final pitch of each plate appearance
   (highest pitch_number within (game_pk, at_bat_number)); spring training removed.
2. Event-by-event table: for every `events` value, how often each target ingredient is filled
   (estimated_woba_using_speedangle, woba_value, woba_denom, launch_speed/angle) and which values
   woba_value / woba_denom take.
3. Construct the ORIGINAL spec target (option A in the report):
       contact (description == 'hit_into_play')  -> estimated_woba_using_speedangle
       non-contact (K, BB, HBP, ...)             -> woba_value
   PAs with woba_denom != 1 are not part of the wOBA denominator (reported, not silently dropped).
   NOTE: Thomas chose option B on 2026-11-25 (estimated_woba_using_speedangle on EVERY PA).
   phase3_filters.py overwrites `target` with that and drops `target_source` / `in_denom`;
   the option-A columns stay here because the Phase 2 comparison tables are built from them.
4. Compare with Savant's published season numbers (regular season), for every batter and for
   10 named batters: PA count, BIP count, actual wOBA (validates the denominator logic) and xwOBA
   (validates the target). Two variants for balls in play with no xwOBA:
       (a) drop those PAs,  (b) use their woba_value instead.

Outputs: outputs/phase2/*.csv, data/interim/pa_<year>.parquet (PA-level rows, all seasons).
"""

import numpy as np
import pandas as pd

from common import EXT, INTERIM, SEASONS, load_season, out_dir

OUT = out_dir("phase2")
INTERIM.mkdir(parents=True, exist_ok=True)
COMPARE_SEASON = 2025          # validation year
COLS = ["game_pk", "game_date", "game_type", "at_bat_number", "pitch_number", "batter", "pitcher",
        "stand", "p_throws", "inning", "inning_topbot", "events", "description", "bb_type", "des",
        "estimated_woba_using_speedangle", "woba_value", "woba_denom", "launch_speed",
        "launch_angle"]


def build_pa(year: int) -> tuple[pd.DataFrame, dict]:
    """Return PA-level rows (last pitch of each PA) plus structural checks for this season."""
    df = load_season(year, COLS)
    by_pa = df.groupby(["game_pk", "at_bat_number"])
    is_last = df["pitch_number"] == by_pa["pitch_number"].transform("max")
    n_events = df["events"].notna().groupby([df["game_pk"], df["at_bat_number"]]).sum()
    checks = {
        "season": year,
        "PAs": int(is_last.sum()),
        "PAs_with_0_event_rows": int((n_events == 0).sum()),
        "PAs_with_2plus_event_rows": int((n_events > 1).sum()),
        "event_rows_not_on_last_pitch": int((df["events"].notna() & ~is_last).sum()),
        "batter_changes_within_PA": int((by_pa["batter"].nunique() > 1).sum()),
        "pitcher_changes_within_PA": int((by_pa["pitcher"].nunique() > 1).sum()),
    }
    pa = df[is_last].copy()
    pa["season"] = year
    pa["is_contact"] = pa["description"].eq("hit_into_play")
    return pa, checks


def add_target(pa: pd.DataFrame) -> pd.DataFrame:
    """Option-A target (see docstring), plus flags describing where it came from."""
    xwoba = pa["estimated_woba_using_speedangle"].astype("Float64")
    woba_value = pa["woba_value"].astype("Float64")
    pa["target"] = np.where(pa["is_contact"], xwoba, woba_value)
    pa["target"] = pd.to_numeric(pa["target"], errors="coerce")
    pa["target_source"] = np.select(
        [pa["is_contact"] & xwoba.notna(),
         pa["is_contact"] & xwoba.isna(),
         ~pa["is_contact"] & woba_value.notna()],
        ["xwoba_contact", "contact_missing_xwoba", "woba_value"], default="no_value")
    pa["in_denom"] = pa["woba_denom"].astype("Float64").eq(1).fillna(False).astype(bool)
    return pa


# ---------------------------------------------------------------------------
# 1-3. PA rows, structure checks, target
# ---------------------------------------------------------------------------
all_pa, checks = [], []
for y in SEASONS:
    pa, season_checks = build_pa(y)
    pa = add_target(pa)
    pa.drop(columns=["des"]).to_parquet(INTERIM / f"pa_{y}.parquet", index=False)
    all_pa.append(pa)
    checks.append(season_checks)
    print(f"{y}: {len(pa):,} PAs", flush=True)
pa = pd.concat(all_pa, ignore_index=True)
checks = pd.DataFrame(checks)
checks.to_csv(OUT / "pa_structure_checks.csv", index=False)


def top_values(s):
    """The 4 most common values of a column, as 'value:count; ...' (for the event table)."""
    counts = s.astype("Float64").round(3).value_counts(dropna=False).head(4)
    return "; ".join(f"{'NA' if pd.isna(k) else k}:{v}" for k, v in counts.items())


def pct_filled(s):
    return round(s.notna().mean() * 100, 1)


# Event-by-event table (all seasons pooled; per-season counts saved too)
events = pa.assign(events=pa["events"].fillna("<NA>"))
event_tbl = events.groupby("events").agg(
    PAs=("target", "size"),
    pct_contact=("is_contact", lambda s: round(s.mean() * 100, 1)),
    pct_xwoba_filled=("estimated_woba_using_speedangle", pct_filled),
    pct_woba_value_filled=("woba_value", pct_filled),
    pct_launch_speed_filled=("launch_speed", pct_filled),
    woba_value_values=("woba_value", top_values),
    woba_denom_values=("woba_denom", top_values),
    mean_target=("target", lambda s: round(s.mean(), 3)),
).sort_values("PAs", ascending=False)
event_tbl.to_csv(OUT / "event_table.csv")
events.pivot_table(index="events", columns="season", values="target", aggfunc="size",
                   fill_value=0).to_csv(OUT / "event_counts_by_season.csv")

# Does estimated_woba ever appear on non-contact PAs (e.g. K/BB)? Which events?
noncontact_xwoba = events[~events["is_contact"] & events["estimated_woba_using_speedangle"].notna()]
source = pa.pivot_table(index="target_source", columns="season", values="target", aggfunc="size",
                        fill_value=0)
source.to_csv(OUT / "target_source_by_season.csv")

# woba_value by season for the main events (the linear weights change every season)
MAIN_EVENTS = ["walk", "hit_by_pitch", "single", "double", "triple", "home_run", "strikeout"]
weights = pa[pa["events"].isin(MAIN_EVENTS)].pivot_table(
    index="events", columns="season", values="woba_value",
    aggfunc=lambda s: sorted(s.dropna().round(3).unique())[:3])
weights.to_csv(OUT / "woba_weights_by_season.csv")

# ---------------------------------------------------------------------------
# 4. Comparison with Savant (regular season only, like the leaderboard)
# ---------------------------------------------------------------------------
savant = pd.read_csv(EXT / f"savant_xstats_batter_{COMPARE_SEASON}.csv")
regular = pa[(pa["season"] == COMPARE_SEASON) & (pa["game_type"] == "R")]
in_denom = regular[regular["in_denom"]]
missing_xwoba = in_denom["target_source"] == "contact_missing_xwoba"
ours = pd.DataFrame({
    "our_pa": regular.groupby("batter").size(),
    "our_bip": regular[regular["is_contact"]].groupby("batter").size(),
    "our_denom": in_denom.groupby("batter").size(),
    "our_woba": (in_denom.groupby("batter")["woba_value"].sum().astype(float)
                 / in_denom.groupby("batter").size()),
    # (a) drop contact PAs with missing xwOBA from numerator AND denominator
    "our_xwoba_a": in_denom[~missing_xwoba].groupby("batter")["target"].mean(),
    # (b) use woba_value for contact PAs missing xwOBA
    "our_xwoba_b": in_denom.assign(t=in_denom["target"].fillna(in_denom["woba_value"].astype(float)))
                           .groupby("batter")["t"].mean(),
    "n_missing_xwoba": in_denom[missing_xwoba].groupby("batter").size(),
}).fillna({"our_bip": 0, "n_missing_xwoba": 0})

# Line up Savant's leaderboard with our numbers; differences are ours minus Savant
comparison = savant.rename(columns={"player_id": "batter", "last_name, first_name": "name"}) \
                   .merge(ours, left_on="batter", right_index=True, how="left")
comparison["diff_pa"] = comparison["our_pa"] - comparison["pa"]
comparison["diff_bip"] = comparison["our_bip"] - comparison["bip"]
comparison["diff_woba"] = (comparison["our_woba"] - comparison["woba"]).round(4)
comparison["diff_xwoba_a"] = (comparison["our_xwoba_a"] - comparison["est_woba"]).round(4)
comparison["diff_xwoba_b"] = (comparison["our_xwoba_b"] - comparison["est_woba"]).round(4)
comparison.to_csv(OUT / f"savant_comparison_{COMPARE_SEASON}.csv", index=False)


def summarize(col, sub):
    x = sub[col].dropna()
    return {"metric": col, "batters": len(x), "mean": round(x.mean(), 4),
            "median_abs": round(x.abs().median(), 4),
            "p95_abs": round(x.abs().quantile(.95), 4),
            "max_abs": round(x.abs().max(), 4),
            # Column name kept for the existing CSV; the tolerance is 0.0015 (Savant rounds
            # xwOBA to 3 decimals, so a difference of 0.0015 is still "equal after rounding")
            "share_within_0.001": round((x.abs() <= 0.0015).mean(), 3)}


groups = {"all batters": comparison, "PA >= 300": comparison[comparison["pa"] >= 300]}
DIFF_COLS = ["diff_pa", "diff_bip", "diff_woba", "diff_xwoba_a", "diff_xwoba_b"]
summary = pd.DataFrame([{"group": name, **summarize(col, sub)}
                        for name, sub in groups.items() for col in DIFF_COLS])
summary.to_csv(OUT / f"savant_comparison_summary_{COMPARE_SEASON}.csv", index=False)

# 10 named batters: spread evenly across the xwOBA range among regulars (deterministic pick)
regulars = comparison[comparison["pa"] >= 400].sort_values("est_woba", ascending=False) \
                                              .reset_index(drop=True)
picked = regulars.iloc[np.linspace(0, len(regulars) - 1, 10).round().astype(int)]
ten = picked[["name", "batter", "pa", "our_pa", "bip", "our_bip", "woba", "our_woba", "est_woba",
              "our_xwoba_a", "our_xwoba_b", "n_missing_xwoba", "diff_xwoba_a", "diff_xwoba_b"]]
ten.to_csv(OUT / f"savant_comparison_10_batters_{COMPARE_SEASON}.csv", index=False)

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 60)
print("\n=== PA structure checks ===\n", checks.to_string(index=False))
print("\n=== event table (all seasons) ===\n", event_tbl.to_string())
print("\n=== non-contact PAs that DO have estimated_woba: by event ===\n",
      noncontact_xwoba["events"].value_counts().to_string())
print("\n=== target source by season ===\n", source)
print("\n=== woba weights by season ===\n", weights.to_string())
print(f"\n=== Savant comparison {COMPARE_SEASON} (ours - Savant) ===\n",
      summary.to_string(index=False))
print("\n=== 10 batters ===\n", ten.round(3).to_string(index=False))
