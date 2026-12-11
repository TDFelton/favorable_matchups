"""
Phase 20e -- Re-score a saved matchup H4 run without position players in the bullpen pools
=========================================================================================

Found 2026-12-02: the 14-day candidate pools (phase16 section 1, copied into phase20) contain position
players who pitched in blowouts. They break the Phase 3 rule (common.position_players) and are not real
bullpen options. This script removes them from a saved run (h4_candidates.parquet), recomputes the pool
medians, agree / disagree labels and the xwOBA result exactly as phase20 section 5, and writes a new
directory <src>_nopp that phase16b / phase20b / phase21a can read. No model is re-run.

  python phase20e_drop_position_players.py phase20c phase20d
Outputs: outputs/<src>_nopp/{h4_candidates.parquet, h4_entries.csv, h4_results.json}
"""

import json
import sys

import numpy as np
import pandas as pd

from common import ROOT, out_dir, position_players

for src in sys.argv[1:]:
    S, OUT = ROOT / "outputs" / src, out_dir(src + "_nopp")
    old = json.loads((S / "h4_results.json").read_text())
    season = old.get("season", 2026)
    pp = position_players(season)
    entries = pd.read_csv(S / "h4_entries.csv", parse_dates=["actual_date"])
    cand = pd.read_parquet(S / "h4_candidates.parquet")

    # sanity: with everyone kept, the saved labels must be reproduced
    def label(c):
        score = c.groupby(["entry", "candidate"])["rank_value"].mean().rename("score").reset_index()
        e = entries.drop(columns=["chosen_score", "pool_median", "scored_pool", "label"]).copy()
        e["chosen_score"] = score[score.candidate == e.pitcher.to_numpy()[score.entry]].set_index("entry")["score"]
        e["pool_median"] = score.groupby("entry")["score"].median()
        e["scored_pool"] = score.groupby("entry").size()
        e["label"] = np.select([e.chosen_score < e.pool_median, e.chosen_score > e.pool_median],
                               ["agree", "disagree"], "median")
        e.loc[e.scored_pool.fillna(0) < 2, "label"] = "too_small"
        e.loc[e.chosen_score.isna(), "label"] = "unscored"
        return e, score

    same, score_all = label(cand)
    assert (same.label == entries.label).all(), "could not reproduce the saved labels"
    keep = ~cand.candidate.isin(pp)
    new, _ = label(cand[keep])
    best = score_all.loc[score_all.groupby("entry")["score"].idxmin()]

    # xwOBA vs log5 (phase20 section 5): the chosen reliever's PAs, residual = target - log5
    target = pd.read_parquet(ROOT / "data" / "model" / f"pa_features_{season}.parquet", columns=["target"]).target.to_numpy()
    log5 = pd.read_parquet(ROOT / "data" / "model" / f"pa_baselines_{season}.parquet", columns=["log5"]).log5.to_numpy()

    def advantage(e):
        ch = cand[cand.candidate.to_numpy() == e.pitcher.to_numpy()[cand.entry]]
        lab = e.label.to_numpy()[ch.entry]
        m = np.isin(lab, ["agree", "disagree"])
        rows, agree = ch.row.to_numpy()[m], lab[m] == "agree"
        res = target[rows] - log5[rows]
        games, gi = np.unique(e.game_pk.to_numpy()[ch.entry.to_numpy()[m]], return_inverse=True)
        sa, na = np.bincount(gi, res * agree, minlength=len(games)), np.bincount(gi, agree, minlength=len(games))
        sd, nd = np.bincount(gi, res * ~agree, minlength=len(games)), np.bincount(gi, ~agree, minlength=len(games))
        rng = np.random.default_rng(442)
        d = [sd[s].sum() / nd[s].sum() - sa[s].sum() / na[s].sum()
             for s in (rng.integers(0, len(games), len(games)) for _ in range(1000))]
        return float(res[~agree].mean() - res[agree].mean()), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

    check, _ = advantage(entries)
    assert abs(check - old["advantage_of_agreeing_xwoba_per_PA"]) < 1e-9, (check, old["advantage_of_agreeing_xwoba_per_PA"])
    point, ci = advantage(new)
    res = {**{k: old[k] for k in ("model", "layers", "exploratory", "rank")}, "season": season, "source": src,
           "position_players_removed": int(cand[~keep].candidate.nunique()),
           "chosen_relievers_flagged": int(new.pitcher.isin(pp).sum()),
           "share_entries_with_one_in_pool": float(cand[~keep].entry.nunique() / cand.entry.nunique()),
           "share_entries_where_one_ranked_best_before": float(best.candidate.isin(pp).mean()),
           "labels_changed": float((new.label != entries.label).mean()),
           "agree_entries": int((new.label == "agree").sum()), "disagree_entries": int((new.label == "disagree").sum()),
           "advantage_of_agreeing_xwoba_per_PA": point, "ci_95": ci,
           "before_fix": [old["advantage_of_agreeing_xwoba_per_PA"]] + old["ci_95"]}
    cand[keep].to_parquet(OUT / "h4_candidates.parquet", index=False)
    new.to_csv(OUT / "h4_entries.csv", index=False)
    (OUT / "h4_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
