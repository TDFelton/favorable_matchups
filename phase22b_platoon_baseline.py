"""
Phase 22b -- Platoon-only baseline for the matchup H4 (approved by Thomas, 2026-12-02)
====================================================================================

The matchup score now contains the platoon edge, and neither log5 nor the season averages know
handedness. So: how much of the model's result is just "bring in the same-handed pitcher"?

Baseline score (no neural net), lower = better for the pitcher, same form as the model's score:
    d * (same_hand - 0.5)     d = mean(xwOBA - log5 | same hand) - mean(... | opposite hand),
                              all PAs of the model's training seasons (2021 .. SEASON-1)
(-0.5 = the reference panel with both hands in equal parts.) same_hand uses the batter's side against
THAT candidate; phase20 has already turned switch hitters around (fix of 2026-12-02).

  1. Writes outputs/<out>/ in the format of phase20, so phase16b / phase20b / phase21a / phase22 score the
     baseline exactly like the models. Many entries tie at the pool median (the score has few distinct
     values); by the H4 definition those are excluded ("median"), so it labels fewer entries.
  2. Does the model add anything beyond handedness? On the chosen relievers' PAs:
        (xwOBA - log5) ~ a + b1 * platoon_w + b2 * (model_w - platoon_w) + b3 * model pool mean
     _w = score minus the mean over the candidates in the same pool for the same batter PA. Only this
     part can change WHO is picked; the pool mean (mostly the batter's own correction) is the same for every
     candidate and gets its own coefficient. b2 > 0 = the model's non-platoon part of the choice
     predicts outcomes. b = 1 would be perfect scaling.
     Game-cluster bootstrap (1,000, default_rng(442)). One fit per model run in --models.
     (A platoon size per pitcher hand would give the same b2: within a pool, with each pitcher's own average
     removed, handedness is one number. Checked 2026-12-02.)

  python phase22b_platoon_baseline.py --models phase22_full_2025 phase22_gnn_2025 --out phase22_platoon_2025
Outputs: outputs/<out>/{h4_candidates.parquet, h4_entries.csv, h4_results.json, beyond_platoon.json}
"""

import argparse
import json

import numpy as np
import pandas as pd

from common import ROOT, out_dir

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True, help="matchup H4 runs; the first one supplies the pools")
ap.add_argument("--out", required=True)
args = ap.parse_args()
OUT, MODEL_DIR = out_dir(args.out), ROOT / "data" / "model"
src = json.loads((ROOT / "outputs" / args.models[0] / "h4_results.json").read_text())
SEASON = src["season"]


def season_residuals(y):
    f = pd.read_parquet(MODEL_DIR / f"pa_features_{y}.parquet", columns=["stand", "p_throws", "target"])
    f["res"] = f.target - pd.read_parquet(MODEL_DIR / f"pa_baselines_{y}.parquet", columns=["log5"]).log5.to_numpy()
    return f


# --- the platoon effect, from earlier seasons only ---------------------------------------------------
tr = pd.concat([season_residuals(y) for y in range(2021, SEASON)])
same = (tr.stand == tr.p_throws).to_numpy()
D = float(tr.res[same].mean() - tr.res[~same].mean())
print(f"platoon effect {2021}-{SEASON - 1}: {D:.5f} xwOBA (same - opposite hand)")

cand = pd.read_parquet(ROOT / "outputs" / args.models[0] / "h4_candidates.parquet")
entries = pd.read_csv(ROOT / "outputs" / args.models[0] / "h4_entries.csv", parse_dates=["actual_date"])
platoon = D * ((cand.hand_R == cand.stand_R).to_numpy() - 0.5)
now = season_residuals(SEASON)

# --- 1. the baseline as an H4 run -------------------------------------------------------------------
c = cand.copy()
c["rank_value"] = platoon
for s in range(1, 6):
    c[f"rank_s{s}"] = platoon
score = c.groupby(["entry", "candidate"])["rank_value"].mean().round(10).rename("score").reset_index()   # exact ties
e = entries.drop(columns=["chosen_score", "pool_median", "scored_pool", "label"]).copy()
e["chosen_score"] = score[score.candidate == e.pitcher.to_numpy()[score.entry]].set_index("entry")["score"]
e["pool_median"] = score.groupby("entry")["score"].median().round(10)
e["scored_pool"] = score.groupby("entry").size()
e["label"] = np.select([e.chosen_score < e.pool_median, e.chosen_score > e.pool_median], ["agree", "disagree"], "median")
e.loc[e.scored_pool.fillna(0) < 2, "label"] = "too_small"
e.loc[e.chosen_score.isna(), "label"] = "unscored"

is_chosen = cand.candidate.to_numpy() == e.pitcher.to_numpy()[cand.entry]
row = cand.row.to_numpy()[is_chosen]
res = now.res.to_numpy()[row]
game = e.game_pk.to_numpy()[cand.entry.to_numpy()[is_chosen]]
games, gi = np.unique(game, return_inverse=True)
G = len(games)
lab = e.label.to_numpy()[cand.entry.to_numpy()[is_chosen]]
A, Dg = (lab == "agree").astype(float), (lab == "disagree").astype(float)
sums = np.column_stack([np.bincount(gi, v, minlength=G) for v in (res * A, A, res * Dg, Dg)])


def adv(t):
    return t[2] / t[3] - t[0] / t[1]


rng = np.random.default_rng(442)
draws = [adv(sums[rng.integers(0, G, G)].sum(0)) for _ in range(1000)]
results = {"model": "platoon only (no neural net)", "season": SEASON, "exploratory": SEASON == 2026, "rank": "matchup",
           "platoon_effect_xwoba": D, "effect_seasons": [2021, SEASON - 1],
           "labels": e.label.value_counts().to_dict(),
           "advantage_of_agreeing_xwoba_per_PA": float(adv(sums.sum(0))),
           "ci_95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
           "chosen_form_xwoba_by_label": None,
           "note": "runs saved: use the uncalibrated number (the calibration slope belongs to attn_full)"}
c.to_parquet(OUT / "h4_candidates.parquet", index=False)
e.to_csv(OUT / "h4_entries.csv", index=False)
(OUT / "h4_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results, indent=2))

# --- 2. what the model adds beyond handedness ---------------------------------------------------------
beyond = {"season": SEASON, "exploratory": SEASON == 2026, "PAs": int(len(res)), "models": {}}
key = cand[["entry", "candidate", "row"]].to_numpy()
for m in args.models:
    mc = pd.read_parquet(ROOT / "outputs" / m / "h4_candidates.parquet", columns=["entry", "candidate", "row", "rank_value"])
    assert (mc[["entry", "candidate", "row"]].to_numpy() == key).all(), f"{m}: different candidate rows"
    pool = [cand.entry.to_numpy(), cand.row.to_numpy()]
    mean_p = pd.Series(platoon).groupby(pool).transform("mean").to_numpy()
    mean_m = mc.rank_value.groupby(pool).transform("mean").to_numpy()
    p = (platoon - mean_p)[is_chosen]
    mw = (mc.rank_value.to_numpy() - mean_m)[is_chosen]
    X = np.column_stack([np.ones(len(p)), p, mw - p, mean_m[is_chosen]])
    XX = np.stack([np.bincount(gi, X[:, i] * X[:, j], minlength=G) for i in range(4) for j in range(4)], 1)
    Xy = np.stack([np.bincount(gi, X[:, i] * res, minlength=G) for i in range(4)], 1)

    def fit(s):
        return np.linalg.solve(XX[s].sum(0).reshape(4, 4), Xy[s].sum(0))

    point = fit(np.arange(G))
    rng = np.random.default_rng(442)
    d = np.array([fit(rng.integers(0, G, G)) for _ in range(1000)])
    beyond["models"][m] = {
        n: {"slope": float(point[i]), "ci_95": np.percentile(d[:, i], [2.5, 97.5]).tolist()}
        for i, n in [(1, "platoon_score"), (2, "model_beyond_platoon"), (3, "pool_mean_not_a_choice")]}
    beyond["models"][m]["sd_platoon_score_within_pool"] = float(X[:, 1].std())
    beyond["models"][m]["sd_model_beyond_platoon_within_pool"] = float(X[:, 2].std())
    beyond["models"][m]["corr_within_pool"] = float(np.corrcoef(mw, p)[0, 1])
(OUT / "beyond_platoon.json").write_text(json.dumps(beyond, indent=2), encoding="utf-8")
print(json.dumps(beyond, indent=2))
