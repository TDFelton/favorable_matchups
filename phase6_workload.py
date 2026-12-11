"""
Phase 6 -- Workload feature feasibility (DATA 442 final project, data check)
============================================================================

Builds one row per OUTING (pitcher x game x actual date) for 2019-2026 and the workload features
from the spec (CLAUDE_NN.md Section 3): pitches thrown and number of outings in the last
1/2/3/5/7 days, plus days since last outing. Reports their distributions across RELIEF
appearances and data quirks. Run phase6b_suspended_games.py first.

Definitions used here (all flagged in the report):
  * Pitches counted: every Statcast row of game type R/F/D/L/W EXCEPT automatic_ball /
    automatic_strike (intentional walks and pitch-clock violations -- no pitch was thrown).
  * Outing date: Statcast game_date. Chronological order within a day: schedule start time.
  * "Last N days" window for an outing on date D = all EARLIER outings by the same pitcher on dates
    D-N .. D-1, plus an earlier game the same day (doubleheader). The current outing is excluded.
  * Days since last outing = D - date of the pitcher's previous outing (0 = earlier game same day).
    If the previous outing was in an earlier season it is reported separately ("first outing of
    season"). Model-ready column `days_since_last_capped` = min(days, 30), set to 30 with flag
    `first_outing_of_season` when there is no earlier outing that season (decided 2026-11-26).
  * Suspended games: pitches in the resumed part are re-dated to the resumption date using the MLB
    live feed (phase6b_suspended_games.py; decided 2026-11-26). Earlier same-day game counts toward
    "last 1 day" (confirmed 2026-11-26).
  * Relief appearance = pitcher is not the first pitcher his team used in that game (approved).

Checks: pitch totals vs raw rows, doubleheaders, suspended games (Statcast dates all pitches of a
suspended game to its ORIGINAL date), agreement with Statcast's own pitcher_days_since_prev_game.

Outputs: outputs/phase6/*.csv, outputs/phase6/workload_distributions.png, data/interim/outings.parquet
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (BLUE, GRID, INTERIM, SEASONS, apply_style, game_start_times, load_season,
                    out_dir, schedule_games, style_bar_axes)

OUT = out_dir("phase6")
WINDOWS = [1, 2, 3, 5, 7]
DAYS_CAP = 30            # decided 2026-11-26: cap days-since-last-outing, plus a first-outing flag

# ---------------------------------------------------------------------------
# Schedule: start times + suspended games
# ---------------------------------------------------------------------------
starts = game_start_times()
suspended_listings = pd.DataFrame([(game["gamePk"], listed_date)
                                   for _, listed_date, game in schedule_games()
                                   if game.get("resumeDate") or game.get("resumedFrom")],
                                  columns=["game_pk", "listed_date"])
susp_span = suspended_listings.groupby("game_pk")["listed_date"].agg(["min", "max"])
susp_span["days_to_finish"] = (pd.to_datetime(susp_span["max"])
                               - pd.to_datetime(susp_span["min"])).dt.days
SUSPENDED = set(susp_span.index)
SUSP_DATES = pd.read_csv(INTERIM / "suspended_pa_dates.csv")[["game_pk", "at_bat_number",
                                                             "actual_date"]]

# ---------------------------------------------------------------------------
# Outings
# ---------------------------------------------------------------------------
frames, checks = [], []
for y in SEASONS:
    raw = load_season(y, ["game_type", "game_pk", "game_date", "at_bat_number", "pitch_number",
                          "pitcher", "inning_topbot", "description",
                          "pitcher_days_since_prev_game"])
    raw = raw.sort_values(["game_pk", "at_bat_number", "pitch_number"])

    # Suspended games (decided 2026-11-26): re-date the resumed part with the MLB live feed.
    # An outing is keyed by (pitcher, game, actual date), so a pitcher who worked both before and
    # after a suspension gets two outings on two dates.
    raw = raw.merge(SUSP_DATES, on=["game_pk", "at_bat_number"], how="left")
    statcast_date = raw["game_date"].astype(str).str[:10]
    raw["redated"] = raw["actual_date"].notna() & (raw["actual_date"] != statcast_date)
    raw["game_date"] = pd.to_datetime(raw["actual_date"].fillna(statcast_date))

    # Automatic balls/strikes are rows with no pitch thrown
    raw["thrown"] = ~raw["description"].isin(["automatic_ball", "automatic_strike"])

    # One row per outing
    outings = raw.groupby(["pitcher", "game_pk", "game_date"]).agg(
        game_type=("game_type", "first"),
        redated=("redated", "any"),
        side=("inning_topbot", "first"),
        pitches=("thrown", "sum"),
        rows=("thrown", "size"),
        batters=("at_bat_number", "nunique"),
        sc_days_since=("pitcher_days_since_prev_game", "first"),
        sides=("inning_topbot", "nunique"),
    ).reset_index()

    # Relief = not the first pitcher his team used in this game
    starter = raw.groupby(["game_pk", "inning_topbot"])["pitcher"].first().rename("starter")
    starters = starter.reset_index().rename(columns={"inning_topbot": "side"})
    outings = outings.merge(starters, on=["game_pk", "side"], how="left")
    outings["relief"] = outings["pitcher"] != outings["starter"]
    outings["season"] = y

    checks.append({"season": y, "raw_rows": len(raw), "rows_in_outings": int(outings["rows"].sum()),
                   "automatic_rows_excluded": int((~raw["thrown"]).sum()),
                   "outings": len(outings), "relief_outings": int(outings["relief"].sum()),
                   "outings_pitching_for_both_sides": int((outings["sides"] > 1).sum()),
                   "outings_in_suspended_games": int(outings["game_pk"].isin(SUSPENDED).sum()),
                   "rows_redated": int(raw["redated"].sum()),
                   "outings_redated": int(outings["redated"].sum())})
    frames.append(outings)

out = pd.concat(frames, ignore_index=True)
out["start"] = out["game_pk"].map(starts)
out = out.sort_values(["pitcher", "game_date", "start", "game_pk"]).reset_index(drop=True)

# Doubleheader check: pitchers with 2 outings on one date
same_day = out.groupby(["pitcher", "game_date"]).size()
dh = {"pitcher_days_with_2_outings": int((same_day == 2).sum()),
      "with_3plus": int((same_day >= 3).sum())}

# ---------------------------------------------------------------------------
# Workload features (per pitcher, numpy over his outings in chronological order)
# ---------------------------------------------------------------------------
feat = {f"pitches_{n}d": np.zeros(len(out), dtype=int) for n in WINDOWS}
feat.update({f"outings_{n}d": np.zeros(len(out), dtype=int) for n in WINDOWS})
days_since = np.full(len(out), np.nan)
prev_season = np.zeros(len(out), dtype=bool)
day_number = out["game_date"].values.astype("datetime64[D]").astype(np.int64)
pitches = out["pitches"].values
season = out["season"].values
for idx in out.groupby("pitcher").indices.values():   # row positions, already chronological
    days, n_pitches = day_number[idx], pitches[idx]
    cum_pitches = np.concatenate([[0], np.cumsum(n_pitches)])
    position = np.arange(len(idx))
    for n in WINDOWS:
        # First earlier outing with date >= D - n. Everything from there up to (not including)
        # the current outing is in the window, so the counts are differences of positions.
        first_in_window = np.searchsorted(days, days - n, side="left")
        feat[f"pitches_{n}d"][idx] = cum_pitches[position] - cum_pitches[first_in_window]
        feat[f"outings_{n}d"][idx] = position - first_in_window
    if len(idx) > 1:
        days_since[idx[1:]] = days[1:] - days[:-1]
        prev_season[idx[1:]] = season[idx[1:]] != season[idx[:-1]]
for name, values in feat.items():
    out[name] = values
out["days_since_last"] = days_since
out["prev_outing_prior_season"] = prev_season
out["first_outing_in_data"] = np.isnan(days_since)

# Model-ready version (decided 2026-11-26): flag + cap at DAYS_CAP
out["first_outing_of_season"] = out["prev_outing_prior_season"] | out["first_outing_in_data"]
capped = np.minimum(out["days_since_last"].fillna(DAYS_CAP), DAYS_CAP)
out["days_since_last_capped"] = np.where(out["first_outing_of_season"], DAYS_CAP, capped).astype(int)
out.drop(columns=["rows", "sides"]).to_parquet(INTERIM / "outings.parquet", index=False)


def same_season_days_since(sub):
    """days_since_last where the previous outing was earlier the same season."""
    return sub.loc[~sub.prev_outing_prior_season & sub["days_since_last"].notna(), "days_since_last"]


# ---------------------------------------------------------------------------
# Cross-check with Statcast pitcher_days_since_prev_game (same-season, both present)
# ---------------------------------------------------------------------------
compared = out[~out.prev_outing_prior_season & out.days_since_last.notna()
               & out.sc_days_since.notna()]
diff = compared["days_since_last"] - compared["sc_days_since"].astype(float)
xcheck = {"outings_compared": len(compared),
          "exact_match_pct": round((diff == 0).mean() * 100, 2),
          "ours_larger_pct": round((diff > 0).mean() * 100, 2),
          "ours_smaller_pct": round((diff < 0).mean() * 100, 2),
          "statcast_null_pct_of_outings": round(out["sc_days_since"].isna().mean() * 100, 2)}
mismatches = compared[diff != 0].assign(diff=diff[diff != 0])
if len(mismatches):
    # Are the disagreements explained by suspended games or doubleheaders?
    in_suspended = mismatches["game_pk"].isin(SUSPENDED)
    on_dh_day = mismatches.set_index(["pitcher", "game_date"]).index.isin(same_day[same_day > 1].index)
    xcheck["mismatch_in_suspended_or_dh_pct"] = round((in_suspended | on_dh_day).mean() * 100, 1)
else:
    xcheck["mismatch_in_suspended_or_dh_pct"] = 0
mismatches.head(200).to_csv(OUT / "days_since_mismatches_sample.csv", index=False)

# ---------------------------------------------------------------------------
# Distributions across relief appearances
# ---------------------------------------------------------------------------
FEATS = [f"pitches_{n}d" for n in WINDOWS] + [f"outings_{n}d" for n in WINDOWS] + ["days_since_last"]
rel = out[out.relief]
groups = {"2020-2024 (train)": rel[rel.season.between(2020, 2024)],
          "2025 (validate)": rel[rel.season == 2025],
          "2026 (test)": rel[rel.season == 2026]}
rows = []
for group, sub in groups.items():
    for f in FEATS:
        s = sub[f] if f != "days_since_last" else same_season_days_since(sub)
        q = s.quantile([.1, .25, .5, .75, .9, .99])
        rows.append({"group": group, "feature": f, "n": len(s), "mean": round(s.mean(), 2),
                     "pct_zero": round((s == 0).mean() * 100, 1),
                     "p10": q[.1], "p25": q[.25], "median": q[.5], "p75": q[.75], "p90": q[.9],
                     "p99": q[.99], "max": s.max()})
dist = pd.DataFrame(rows)
dist.to_csv(OUT / "workload_distributions.csv", index=False)

# How common are back-to-backs etc. among 2025 relief outings?
r25 = groups["2025 (validate)"]
b2b = {"relief_outings_2025": len(r25),
       "pitched_yesterday_pct": round((r25.outings_1d >= 1).mean() * 100, 1),
       "pitched_2_of_last_2_days_pct": round((r25.outings_2d >= 2).mean() * 100, 1),
       "3+_outings_last_3_days_pct": round((r25.outings_3d >= 3).mean() * 100, 1),
       "first_outing_of_season_pct": round(r25.first_outing_of_season.mean() * 100, 1)}

# Suspended-game exposure: relief outings whose own date or 7-day window has a suspended game
sus_out = out[out.game_pk.isin(SUSPENDED)]
relief_by_pitcher = dict(tuple(rel.groupby("pitcher")))
exposed = 0
for pitcher, games in sus_out.groupby("pitcher"):
    sub = relief_by_pitcher.get(pitcher, rel.iloc[:0])
    for game_date in games.game_date:
        exposed += int(((sub.game_date - game_date).dt.days.between(0, 7)).sum())
sus = {"suspended_games": len(SUSPENDED), "outings_in_them": len(sus_out),
       "relief_outings_with_a_suspended_game_in_own_or_7day_window": exposed,
       "share_of_relief_outings_pct": round(exposed / len(rel) * 100, 3),
       "median_days_original_to_completion": float(susp_span["days_to_finish"].median()),
       "max_days_original_to_completion": int(susp_span["days_to_finish"].max())}

# ---------------------------------------------------------------------------
# Figure: small multiples, single series (dataviz: one hue, recessive grid, no legend)
# ---------------------------------------------------------------------------
apply_style(font_size=9)
panels = [("pitches_1d", "Pitches, last 1 day", 60, 5),
          ("pitches_3d", "Pitches, last 3 days", 100, 5),
          ("pitches_7d", "Pitches, last 7 days", 150, 10),
          ("outings_3d", "Outings, last 3 days", 4, 1),
          ("outings_7d", "Outings, last 7 days", 6, 1),
          ("days_since_last", "Days since last outing", 15, 1)]     # (feature, title, cap, bin)
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
for ax, (f, title, cap, step) in zip(axes.ravel(), panels):
    s = r25[f] if f != "days_since_last" else same_season_days_since(r25)
    s = s.clip(upper=cap)
    if step == 1:
        # Integer feature: one bar per value
        pct = s.value_counts(normalize=True).reindex(range(0, cap + 1), fill_value=0) * 100
        ax.bar(pct.index, pct.values, width=0.8, color=BLUE, zorder=2)
        ticks = list(range(0, cap, 1 if cap <= 6 else 2)) + [cap]       # always label the cap bar
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) if t < cap else f"{cap}+" for t in ticks])
    else:
        # Pitch counts: bins of `step` pitches
        counts, edges = np.histogram(s, bins=np.arange(0, cap + step + 1, step))
        ax.bar(edges[:-1], counts / counts.sum() * 100, width=step * 0.9, align="edge",
               color=BLUE, zorder=2)
        ax.set_xticks(edges[::2])
        ax.set_xticklabels([str(int(t)) if t < cap else f"{cap}+" for t in edges[::2]])
    zero = (s == 0).mean() * 100
    ax.set_title(f"{title}   (zero: {zero:.0f}%)", loc="left", fontsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    style_bar_axes(ax)
for ax in axes[:, 0]:
    ax.set_ylabel("Share of relief outings (%)")
fig.suptitle("Workload features across 2025 relief outings", x=0.01, ha="left", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "workload_distributions.png", dpi=150)

checks = pd.DataFrame(checks)
checks.to_csv(OUT / "outing_checks.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 100)
print("=== outing checks ===\n", checks.to_string(index=False))
print("\ndoubleheaders:", dh)
print("\nStatcast days-since cross-check:", xcheck)
print("\nsuspended games:", sus)
print("\nback-to-backs etc. (2025 relief):", b2b)
print("\n=== distributions (relief outings) ===\n", dist.to_string(index=False))
