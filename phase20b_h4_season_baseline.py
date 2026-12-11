"""
Phase 20b -- H4 against each pitcher's SAME-SEASON average (Thomas, 2026-11-28; exploratory)
===========================================================================================

phase16b / phase20 judged each relief outing against the pitcher's record BEFORE that day
(prior season + season to date, shrunk toward the league). Both agree and disagree groups came in
worse than that baseline in 2026. Thomas: compare with the pitcher's own season average instead.

Expectation per outing = the pitcher's 2026 per-PA rates x the PAs he faced in that outing, with
  * loo  (primary): his 2026 season EXCLUDING this outing (the outing is not part of its own
    baseline; otherwise every residual is pulled toward 0, most for low-volume relievers)
  * full (check):   his full 2026 season, this outing included (Thomas's literal wording)
  * after (diagnostic): his 2026 PAs on LATER days only (excludes the form the choice was based on)
  * before (diagnostic): his 2026 PAs on EARLIER days only
  * month (Thomas, 2026-12-06): his PAs in the SAME calendar month, excluding this outing (tracks role changes,
    fatigue and slumps within the season; includes days before the outing)
No shrinkage. Outings whose pitcher has no other 2026 PAs drop out of the loo version.

Measures, pooled per group as in phase16b: xwOBA per PA, K rate, FIP minus constant
((13 HR + 3 (BB + HBP) - 2 K) / IP), RA9 (ERA-style, runs scored during his PAs; not official ERA).
Advantage of agreeing: positive = agree did better (K rate: agree - disagree; the others:
disagree - agree). 95% CI: game-cluster bootstrap, 1,000 resamples, default_rng(442).
Labels from phase16 (CNN) and phase20 (attention); both are scored.

Outputs: outputs/<dir>/h4_season_baseline.json for dir in phase16, phase20
"""

import json

import numpy as np
import pandas as pd

from common import ROOT, out_dir

MODEL_DIR = ROOT / "data" / "model"
OUTS = {"field_out": 1, "strikeout": 1, "force_out": 1, "grounded_into_double_play": 2, "sac_fly": 1,
        "fielders_choice_out": 1, "double_play": 2, "strikeout_double_play": 2, "sac_fly_double_play": 2,
        "triple_play": 3}
STATS = ["xw", "K", "BBHBP", "HR", "outs", "runs"]


def season_pas(season):
    """Model PAs with xwOBA / K / BB+HBP / HR / outs / runs scored during the PA (as phase16b)."""
    pa = pd.read_parquet(MODEL_DIR / f"pa_features_{season}.parquet",
                         columns=["pitcher", "game_pk", "at_bat_number", "actual_date", "events", "target"])
    raw = pd.read_parquet(ROOT / "data" / "raw" / f"statcast_{season}.parquet",
                          columns=["game_pk", "at_bat_number", "pitch_number", "bat_score", "post_bat_score"])
    raw = raw.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    runs = raw.groupby(["game_pk", "at_bat_number"]).agg(start=("bat_score", "first"), end=("post_bat_score", "last"))
    pa = pa.join((runs["end"] - runs["start"]).rename("runs").astype(float), on=["game_pk", "at_bat_number"])
    ev = pa["events"]
    pa["xw"] = pa["target"].astype(float)
    pa["K"] = ev.isin(["strikeout", "strikeout_double_play"]).astype(float)
    pa["BBHBP"] = ev.isin(["walk", "hit_by_pitch"]).astype(float)
    pa["HR"] = ev.eq("home_run").astype(float)
    pa["outs"] = ev.map(OUTS).fillna(0).astype(float)
    return pa


import sys
DIRS = sys.argv[1:] or ["phase20", "phase16"]
# season of the H4 run (h4_results.json "season", added 2026-12-02 for the 2025 model comparison);
# all dirs of one call must share it
_seasons = {json.loads((ROOT / "outputs" / d / "h4_results.json").read_text()).get("season", 2026)
            if (ROOT / "outputs" / d / "h4_results.json").exists() else 2026 for d in DIRS}
assert len(_seasons) == 1, f"dirs from different seasons: {_seasons}"
SEASON = _seasons.pop()
cur = season_pas(SEASON)
season_tot = cur.groupby("pitcher")[STATS].sum()
season_n = cur.groupby("pitcher").size()
outing = cur.groupby(["pitcher", "game_pk", "actual_date"])
out_tot, out_n = outing[STATS].sum(), outing.size()
# Per pitcher-day cumulative totals (2026): "before" = dates < the outing's day, "after" = dates > it
_day = cur.assign(n=1.0).groupby(["pitcher", "actual_date"])[STATS + ["n"]].sum().sort_index()
_cum = _day.groupby(level=0).cumsum()                      # through that day, inclusive
_through = _cum.reindex(pd.MultiIndex.from_frame(cur[["pitcher", "actual_date"]].drop_duplicates()))
cur["month"] = pd.to_datetime(cur.actual_date).dt.month
month_tot = cur.groupby(["pitcher", "month"])[STATS].sum()
month_n = cur.groupby(["pitcher", "month"]).size()


def measures(s, n):
    ip = s["outs"] / 3
    return {"xwOBA": s["xw"] / n, "K_rate": s["K"] / n,
            "FIP_minus_constant": (13 * s["HR"] + 3 * s["BBHBP"] - 2 * s["K"]) / ip, "RA9": 9 * s["runs"] / ip}



def resid(df, g):
    """actual - expected per measure for one group, from summed counts."""
    sub = df[df.agree == g]
    act = measures(sub[[f"act_{s}" for s in STATS]].sum().set_axis(STATS), sub.PAs.sum())
    exp = measures(sub[[f"exp_{s}" for s in STATS]].sum().set_axis(STATS), sub.PAs.sum())
    return {k: act[k] - exp[k] for k in act}, act, exp


# dirs to score: command-line arguments (e.g. phase20c), default the two original H4 runs
for d in DIRS:
    e = pd.read_csv(ROOT / "outputs" / d / "h4_entries.csv", parse_dates=["actual_date"])
    e = e[e.label.isin(["agree", "disagree"])]
    key = list(zip(e.pitcher, e.game_pk, e.actual_date))
    act = out_tot.reindex(key).to_numpy()
    n_out = out_n.reindex(key).to_numpy().astype(float)
    tot = season_tot.reindex(e.pitcher).to_numpy()
    n_tot = season_n.reindex(e.pitcher).to_numpy().astype(float)
    assert not np.isnan(act).any() and not np.isnan(tot).any()
    res = {"dir": d, "model": {"phase20": "attention (attn_full, 2 layers), ranked by prediction", "phase20c": "attention, ranked by matchup advantage", "phase16": "CNN (full)"}.get(d, d), "season": SEASON,
           "exploratory": SEASON == 2026}
    through = _cum.reindex(pd.MultiIndex.from_arrays([e.pitcher, e.actual_date]))
    day_tot = _day.reindex(pd.MultiIndex.from_arrays([e.pitcher, e.actual_date]))
    th, th_n = through[STATS].to_numpy(), through["n"].to_numpy()
    dy, dy_n = day_tot[STATS].to_numpy(), day_tot["n"].to_numpy()
    mkey = pd.MultiIndex.from_arrays([e.pitcher, pd.to_datetime(e.actual_date).dt.month])
    m_tot, m_n = month_tot.reindex(mkey).to_numpy(), month_n.reindex(mkey).to_numpy().astype(float)
    for version in ["loo", "full", "after", "before", "month"]:
        if version == "month":         # same calendar month, this outing excluded
            base, base_n = m_tot - act, m_n - n_out
        elif version == "loo":
            base, base_n = tot - act, n_tot - n_out
        elif version == "full":
            base, base_n = tot, n_tot
        elif version == "after":       # rest of season only: excludes everything the choice could see
            base, base_n = tot - th, n_tot - th_n
        else:                          # season to date only (2026, before the day)
            base, base_n = th - dy, th_n - dy_n
        ok = base_n > 0
        rate = base[ok] / base_n[ok, None]
        df = pd.DataFrame({"game_pk": e.game_pk.to_numpy()[ok], "agree": (e.label == "agree").to_numpy()[ok],
                           "PAs": n_out[ok]})
        for i, s in enumerate(STATS):
            df[f"act_{s}"] = act[ok, i]
            df[f"exp_{s}"] = rate[:, i] * n_out[ok]
        ra, act_a, exp_a = resid(df, True)
        rd, act_d, exp_d = resid(df, False)
        # advantage on residuals: agree better if its (actual - expected) is better than disagree's
        point ={"xwOBA": rd["xwOBA"] - ra["xwOBA"], "K_rate": ra["K_rate"] - rd["K_rate"],
                 "FIP_minus_constant": rd["FIP_minus_constant"] - ra["FIP_minus_constant"], "RA9": rd["RA9"] - ra["RA9"]}
        cols = ["PAs"] + [f"{k}_{s}" for k in ("act", "exp") for s in STATS]
        games = np.array(sorted(df.game_pk.unique()))
        arr = {g: df[df.agree == g].groupby("game_pk")[cols].sum().reindex(games, fill_value=0).to_numpy() for g in (True, False)}
        rng = np.random.default_rng(442)
        draws = []
        for _ in range(1000):
            idx = rng.integers(0, len(games), len(games))
            frame = pd.DataFrame([arr[True][idx].sum(0), arr[False][idx].sum(0)], columns=cols)
            frame["agree"] = [True, False]
            a_, _, _ = resid(frame, True)
            d_, _, _ = resid(frame, False)
            draws.append({"xwOBA": d_["xwOBA"] - a_["xwOBA"], "K_rate": a_["K_rate"] - d_["K_rate"],
                          "FIP_minus_constant": d_["FIP_minus_constant"] - a_["FIP_minus_constant"],
                          "RA9": d_["RA9"] - a_["RA9"]})
        draws = pd.DataFrame(draws)
        res[version] = {
            "entries": {"agree": int(df.agree.sum()), "disagree": int((~df.agree).sum()),
                        "dropped_no_other_PAs": int((~ok).sum())},
            "agree": {"actual": act_a, "expected": exp_a}, "disagree": {"actual": act_d, "expected": exp_d},
            "advantage_of_agreeing": {k: {"point": float(v), "ci_95": [float(draws[k].quantile(.025)),
                                                                      float(draws[k].quantile(.975))]}
                                      for k, v in point.items()}}
    (out_dir(d) / "h4_season_baseline.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))
