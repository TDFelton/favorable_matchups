"""
Phase 12 -- Baseline inputs and predictions (DATA 442 final project)
===================================================================

Leakage-safe per-PA numbers for the baselines in analysis_plan.md / matchup_cnn_design.md:
  * league_mean      : mean target of the PRIOR season (the constant baseline)
  * hand_mean        : mean target for this batter-stand x pitcher-hand pair over prior season +
                       this season strictly before the PA (the handedness baseline)
  * batter_xwoba     : batter's mean target over prior season + this season before the PA,
                       shrunk toward league_mean with pseudo-count m_batter
  * pitcher_xwoba    : same for the pitcher (m_pitcher)
  * log5             : odds-ratio combination of batter_xwoba, pitcher_xwoba and league_mean
                       (treats xwOBA as a rate in [0, 1]; all three means are well inside it)
m_batter / m_pitcher are estimated by method of moments on 2021-2024 batter- and pitcher-seasons
(normal model: within-player variance / between-player variance of true means), as for the maps.
The no-maps ablation of the CNN uses batter_xwoba as its single batter rating.

Output: data/model/pa_baselines_<year>.parquet (rows aligned with pa_features_<year>), 2021-2026
        outputs/phase12/baseline_m.json
"""

import json

import numpy as np
import pandas as pd

from common import ROOT, out_dir

MODEL_DIR = ROOT / "data" / "model"
OUT = out_dir("phase12")
COLS = ["batter", "pitcher", "stand", "p_throws", "pa_seq", "target"]
pa = {y: pd.read_parquet(MODEL_DIR / f"pa_features_{y}.parquet", columns=COLS) for y in range(2020, 2027)}


def normal_m(df, who):
    """Method-of-moments pseudo-count for player mean xwOBA (player-season units)."""
    g = df.groupby(["season", who])["target"].agg(["size", "sum", lambda s: (s ** 2).sum()])
    g.columns = ["n", "x", "x2"]
    n, x, x2 = g.n.values.astype(float), g.x.values, g.x2.values
    total, players = n.sum(), len(n)
    sigma2 = (x2.sum() - (x ** 2 / n).sum()) / (total - players)
    mean = x.sum() / total
    tau2 = ((x ** 2 / n).sum() - total * mean ** 2 - sigma2 * (players - 1)) / (total - (n ** 2).sum() / total)
    return float(sigma2 / tau2), float(sigma2), float(tau2)


train = pd.concat([pa[y].assign(season=y) for y in range(2021, 2025)])
m_batter, s2_b, t2_b = normal_m(train, "batter")
m_pitcher, s2_p, t2_p = normal_m(train, "pitcher")
info = {"m_batter": m_batter, "m_pitcher": m_pitcher, "within_var_batter": s2_b, "between_var_batter": t2_b,
        "within_var_pitcher": s2_p, "between_var_pitcher": t2_p}
(OUT / "baseline_m.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print(info)


def window_mean(both, keys):
    """Exclusive running sum / count of target over prior season + this season before the PA."""
    both = both.sort_values("pa_seq")
    grouped = both.groupby(keys)["target"]
    both["w_sum"] = grouped.cumsum() - both["target"]
    both["w_n"] = grouped.cumcount()
    return both


for y in range(2021, 2027):
    prev = pa[y - 1].assign(cur=False)
    cur = pa[y].assign(cur=True).reset_index().rename(columns={"index": "row"})
    league = float(prev["target"].mean())
    both = pd.concat([prev, cur], ignore_index=True)

    out = pd.DataFrame({"row": cur["row"]}).set_index("row")
    out["league_mean"] = league
    for who, m in [("batter", m_batter), ("pitcher", m_pitcher)]:
        w = window_mean(both.copy(), [who])
        w = w[w["cur"]].set_index("row")
        out[f"{who}_xwoba"] = (w["w_sum"] + m * league) / (w["w_n"] + m)
        out[f"{who}_window_pas"] = w["w_n"]
    w = window_mean(both.copy(), ["stand", "p_throws"])
    w = w[w["cur"]].set_index("row")
    out["hand_mean"] = np.where(w["w_n"] > 0, w["w_sum"] / w["w_n"].clip(lower=1), league)

    b, p, l = out["batter_xwoba"], out["pitcher_xwoba"], league
    odds = (b * p / l) / ((1 - b) * (1 - p) / (1 - l))
    out["log5"] = odds / (1 + odds)
    out = out.sort_index()
    assert len(out) == len(cur) and out.notna().all().all()
    out.reset_index(drop=True).to_parquet(MODEL_DIR / f"pa_baselines_{y}.parquet", index=False)
    mse = {c: float(((out[c].values - cur.sort_values("row")["target"].values) ** 2).mean())
           for c in ["league_mean", "hand_mean", "batter_xwoba", "pitcher_xwoba", "log5"]}
    print(y, {k: round(v, 5) for k, v in mse.items()}, flush=True)
