"""
Phase 22c -- Is the GNN's edge over attn_full in picking matchups robust? (2025; 2026 exploratory)
==============================================================================

Paired game-cluster bootstrap (1,000, default_rng(442)) of the difference in the H4 xwOBA advantage of
agreeing (GNN - attn_full), for the 5-seed mean and for each seed pair, against two baselines: log5 and the
reliever's own season AFTER the game.
Criterion for 2026, FIXED BEFORE the GNN was scored there (Thomas approved the run, 2026-12-03): the GNN beats
attn_full if the 5-seed-mean ("rank_value") difference against the season-after baseline has a 95% CI above 0.
2026 is spent, so the result is exploratory and is reported either way.

  python phase22c_gnn_robustness.py                                                    (2025)
  python phase22c_gnn_robustness.py --full phase20d_sw_nopp --gnn phase22_gnn_2026_nopp --season 2026
Output: printed (logs/phase22c.log, logs/phase22c_2026.log). phase24_gnn_tune_summary.py parses the
"season-after rank_value ..." line, so keep the print format.
(Rewritten for readability 2026-12-06; same computation and random draws as before.)
"""
import argparse

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import MODEL, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--full", default="phase22_full_2025")
ap.add_argument("--gnn", default="phase22_gnn_2025")
ap.add_argument("--season", type=int, default=2025)
args = ap.parse_args()
RUN_DIRS = {"full": ROOT / "outputs" / args.full, "gnn": ROOT / "outputs" / args.gnn}

# ---- the season's PAs and each reliever's results on the days after each entry ----------------------
entries = pd.read_csv(RUN_DIRS["full"] / "h4_entries.csv", parse_dates=["actual_date"])
pa = pd.read_parquet(MODEL / f"pa_features_{args.season}.parquet", columns=["pitcher", "actual_date", "target"])
target = pa.target.to_numpy()
log5 = pd.read_parquet(MODEL / f"pa_baselines_{args.season}.parquet", columns=["log5"]).log5.to_numpy()

by_day = pa.assign(n=1.).groupby(["pitcher", "actual_date"])[["target", "n"]].sum().sort_index()
through_day = by_day.groupby(level=0).cumsum()                 # (xwOBA sum, PAs) up to and including the day
season_total = by_day.groupby(level=0).sum()
entry_day = pd.MultiIndex.from_arrays([entries.pitcher, entries.actual_date])
after = season_total.reindex(entries.pitcher).to_numpy() - through_day.reindex(entry_day).to_numpy()
with np.errstate(all="ignore"):
    after_mean = np.where(after[:, 1] > 0, after[:, 0] / after[:, 1], np.nan)   # his xwOBA on later days

# ---- candidate scores: 5-seed mean plus the per-seed columns present in BOTH runs ---------------------
seed_cols = [c for c in pq.ParquetFile(RUN_DIRS["full"] / "h4_candidates.parquet").schema.names
             if c.startswith("rank_s")]
seed_cols = [c for c in seed_cols if c in pq.ParquetFile(RUN_DIRS["gnn"] / "h4_candidates.parquet").schema.names]
cand = {m: pd.read_parquet(RUN_DIRS[m] / "h4_candidates.parquet",
                           columns=["entry", "candidate", "row", "rank_value"] + seed_cols) for m in RUN_DIRS}
key_cols = ["entry", "candidate", "row"]
assert (cand["full"][key_cols].to_numpy() == cand["gnn"][key_cols].to_numpy()).all()

# PAs actually faced by the chosen reliever, and their residuals against the two baselines
full = cand["full"]
chosen = full.candidate.to_numpy() == entries.pitcher.to_numpy()[full.entry]
pa_entry = full.entry.to_numpy()[chosen]
pa_row = full.row.to_numpy()[chosen]
resid_vs_log5 = target[pa_row] - log5[pa_row]
resid_vs_after = target[pa_row] - after_mean[pa_entry]
games, game_idx = np.unique(entries.game_pk.to_numpy()[pa_entry], return_inverse=True)
n_games = len(games)


def agree_label(model, col):
    """+1 agree (chosen reliever scored better than the pool median; lower score = better for the pitcher),
    -1 disagree, 0 tie or unscored; one value per entry."""
    score = cand[model].groupby(["entry", "candidate"])[col].mean().reset_index(name="s")
    pool_median = score.groupby("entry").s.median()
    chosen_score = score[score.candidate.to_numpy() == entries.pitcher.to_numpy()[score.entry]].set_index("entry").s
    all_entries = range(len(entries))
    return np.sign(pool_median.reindex(all_entries) - chosen_score.reindex(all_entries)).fillna(0).to_numpy()


def per_game_sums(label, resid):
    """Per game: residual sum and PA count for agree PAs, then for disagree PAs (PAs with a residual only)."""
    has_resid = ~np.isnan(resid)
    agree = (label[pa_entry] > 0) & has_resid
    disagree = (label[pa_entry] < 0) & has_resid
    r = np.nan_to_num(resid)
    return np.column_stack([np.bincount(game_idx, x, minlength=n_games)
                            for x in (r * agree, agree, r * disagree, disagree)])


def advantage(sums):
    """Mean disagree residual minus mean agree residual (positive = agreeing was better for the pitcher)."""
    return sums[2] / sums[3] - sums[0] / sums[1]


rng = np.random.default_rng(442)
resamples = [rng.integers(0, n_games, n_games) for _ in range(1000)]
for baseline, resid in (("log5", resid_vs_log5), ("season-after", resid_vs_after)):
    for col in ["rank_value"] + seed_cols:
        full_sums = per_game_sums(agree_label("full", col), resid)
        gnn_sums = per_game_sums(agree_label("gnn", col), resid)
        draws = [advantage(gnn_sums[b].sum(0)) - advantage(full_sums[b].sum(0)) for b in resamples]
        full_adv, gnn_adv = advantage(full_sums.sum(0)), advantage(gnn_sums.sum(0))
        print(baseline, col, "full %.4f gnn %.4f diff %.4f [%.4f, %.4f]"
              % (full_adv, gnn_adv, gnn_adv - full_adv, *np.percentile(draws, [2.5, 97.5])))
