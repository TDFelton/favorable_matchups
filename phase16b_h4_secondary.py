"""
Phase 16b -- H4 secondary measures: K rate, FIP, and an ERA-style run rate (requested by Thomas)
==============================================================================================

For the agree / disagree relief entries of phase16_h4.py (2026), compare the chosen relievers'
ACTUAL results with what their OWN records predicted ("improvement over player averages"):

  expected counts per entry = the pitcher's per-PA rates over prior season + 2026 before that day,
  shrunk toward the prior-season league rate with the phase12 pitcher pseudo-count (m_pitcher),
  times the number of PAs he actually faced.

Measures (pooled over each group's PAs):
  * K rate        = strikeouts / PA                         (higher is better for the pitcher)
  * FIP - constant = (13 HR + 3 (BB + HBP) - 2 K) / IP     (FanGraphs library formula; the
                    constant only rescales to ERA and cancels in agree - disagree)
  * RA9 (ERA-style) = 9 x runs scored during his PAs / IP. NOT official ERA: Statcast does not
                    say which runs are earned, and runs are counted when they score during his
                    PAs (inherited runners included; runners he leaves on base who score later
                    are not).
  IP = outs / 3, outs per PA from the PA's event (strikeout 1, double plays 2, triple play 3, ...).
  SIERA is not computed: its published formula could not be retrieved (FanGraphs article 403).

Advantage of agreeing = (actual - expected) for disagree minus agree (FIP, RA9: positive means
agree did better), or agree minus disagree for K rate. 95% CI: game-cluster bootstrap (1,000).
Outputs: outputs/phase16/h4_secondary.json
"""

import json

import argparse

import numpy as np
import pandas as pd

from common import ROOT, out_dir

MODEL_DIR = ROOT / "data" / "model"
# --dir: which H4 run to score (phase16 = the CNN; phase20 = the attention model, added 2026-11-27)
_ap = argparse.ArgumentParser()
_ap.add_argument("--dir", default="phase16")
OUT = out_dir(_ap.parse_args().dir)
OUTS = {"field_out": 1, "strikeout": 1, "force_out": 1, "grounded_into_double_play": 2, "sac_fly": 1,
        "fielders_choice_out": 1, "double_play": 2, "strikeout_double_play": 2, "sac_fly_double_play": 2,
        "triple_play": 3}
STATS = ["K", "BBHBP", "HR", "outs", "runs"]


def season_pas(season):
    """Model PAs with K / BB+HBP / HR / outs / runs scored during the PA."""
    pa = pd.read_parquet(MODEL_DIR / f"pa_features_{season}.parquet",
                         columns=["pitcher", "game_pk", "at_bat_number", "actual_date", "events"])
    raw = pd.read_parquet(ROOT / "data" / "raw" / f"statcast_{season}.parquet",
                          columns=["game_pk", "at_bat_number", "pitch_number", "bat_score", "post_bat_score"])
    raw = raw.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    runs = raw.groupby(["game_pk", "at_bat_number"]).agg(start=("bat_score", "first"),
                                                         end=("post_bat_score", "last"))
    pa = pa.join((runs["end"] - runs["start"]).rename("runs").astype(float), on=["game_pk", "at_bat_number"])
    ev = pa["events"]
    pa["K"] = ev.isin(["strikeout", "strikeout_double_play"]).astype(float)
    pa["BBHBP"] = ev.isin(["walk", "hit_by_pitch"]).astype(float)
    pa["HR"] = ev.eq("home_run").astype(float)
    pa["outs"] = ev.map(OUTS).fillna(0).astype(float)
    return pa


# season of the H4 run (h4_results.json "season", added 2026-12-02; older runs: 2026)
_rj = OUT / "h4_results.json"
SEASON = json.loads(_rj.read_text()).get("season", 2026) if _rj.exists() else 2026
prev, cur = season_pas(SEASON - 1), season_pas(SEASON)
league = prev[STATS].mean()                                   # prior-season league per-PA rates
m = json.loads((ROOT / "outputs" / "phase12" / "baseline_m.json").read_text())["m_pitcher"]

entries = pd.read_csv(OUT / "h4_entries.csv", parse_dates=["actual_date"])
entries = entries[entries.label.isin(["agree", "disagree"])]
prev_by_p = dict(tuple(prev.groupby("pitcher")))
cur_by_p = dict(tuple(cur.groupby("pitcher")))

rows = []
for e in entries.itertuples():
    mine = cur_by_p[e.pitcher]
    faced = mine[(mine.game_pk == e.game_pk) & (mine.actual_date == e.actual_date)]
    window = pd.concat([prev_by_p.get(e.pitcher, prev.iloc[:0]), mine[mine.actual_date < e.actual_date]])
    rate = (window[STATS].sum() + m * league) / (len(window) + m)
    rows.append({"game_pk": e.game_pk, "agree": e.label == "agree", "PAs": len(faced),
                 **{f"act_{s}": faced[s].sum() for s in STATS},
                 **{f"exp_{s}": rate[s] * len(faced) for s in STATS}})
per_entry = pd.DataFrame(rows)


def measures(df):
    """Actual - expected for K rate, FIP (without constant) and RA9, pooled over df."""
    out = {}
    for kind in ("act", "exp"):
        s = df[[f"{kind}_{x}" for x in STATS]].sum()
        ip = s[f"{kind}_outs"] / 3
        out[kind] = {"K_rate": s[f"{kind}_K"] / df.PAs.sum(),
                     "FIP_minus_constant": (13 * s[f"{kind}_HR"] + 3 * s[f"{kind}_BBHBP"] - 2 * s[f"{kind}_K"]) / ip,
                     "RA9": 9 * s[f"{kind}_runs"] / ip}
    return {k: out["act"][k] - out["exp"][k] for k in out["act"]}, out


def advantage(df):
    a, _ = measures(df[df.agree])
    d, _ = measures(df[~df.agree])
    return {"K_rate": a["K_rate"] - d["K_rate"],                       # agree better if > 0
            "FIP_minus_constant": d["FIP_minus_constant"] - a["FIP_minus_constant"],
            "RA9": d["RA9"] - a["RA9"]}


point = advantage(per_entry)

# Game-cluster bootstrap on per-game sums (same statistic, without re-concatenating rows)
cols = ["PAs"] + [f"{k}_{s}" for k in ("act", "exp") for s in STATS]
sums = {g: per_entry[per_entry.agree == (g == "agree")].groupby("game_pk")[cols].sum()
        for g in ("agree", "disagree")}
games = np.array(sorted(per_entry.game_pk.unique()))
arrays = {g: sums[g].reindex(games, fill_value=0).to_numpy() for g in sums}
rng = np.random.default_rng(442)
draws = []
for _ in range(1000):
    idx = rng.integers(0, len(games), len(games))
    sampled = []
    for g in ("agree", "disagree"):
        frame = pd.DataFrame([arrays[g][idx].sum(axis=0)], columns=cols)
        frame["agree"] = g == "agree"
        sampled.append(frame)
    draws.append(advantage(pd.concat(sampled, ignore_index=True)))
draws = pd.DataFrame(draws)
results = {"entries": {"agree": int(per_entry.agree.sum()), "disagree": int((~per_entry.agree).sum())},
           "PAs": {"agree": int(per_entry[per_entry.agree].PAs.sum()), "disagree": int(per_entry[~per_entry.agree].PAs.sum())},
           "by_group": {g: measures(per_entry[per_entry.agree == (g == "agree")])[1] for g in ["agree", "disagree"]},
           "advantage_of_agreeing": {k: {"point": float(v), "ci_95": [float(draws[k].quantile(.025)), float(draws[k].quantile(.975))]}
                                     for k, v in point.items()},
           "notes": "RA9 is an ERA-style run rate, not official ERA (see docstring). SIERA not computed (formula unverifiable)."}
(OUT / "h4_secondary.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
print(json.dumps(results, indent=2, default=float))
