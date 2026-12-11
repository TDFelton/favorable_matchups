"""
Phase 21a -- Runs a team could have saved with matchup-based reliever choices (2026, EXPLORATORY)
=================================================================================================

Approved 2026-12-02 (Thomas: "Calibrated, rested pool"). For every relief entry of the matchup H4
(outputs/phase20c), compare the reliever actually used with the best AVAILABLE reliever by
matchup advantage (phase20 --rank matchup: correction over log5 minus the pitcher's mean correction
vs a 50-batter same-hand panel), over the batters the actual reliever faced.

  available  = in the team's 14-day pool (phase16), did NOT pitch the day before (pitches_1d == 0),
               and had not already pitched earlier in this game; the actual reliever always counts.
  gap        = advantage(actual) - min advantage(available), xwOBA per PA (>= 0), x PAs faced
  calibrated = gap x slope of r = actual - log5 on the two-way-demeaned matchup correction
               (phase19e, attn_full tune_L2, 2025 validation, relief PAs: 1.10 [0.87, 1.33]).
               The slope is > 1, so calibration scales UP; slope 1 (uncalibrated) is also reported.
  runs       = xwOBA x (runs per unit xwOBA), the OLS slope of runs scored during a PA on the PA's
               xwOBA target, estimated on 2025 PAs (not the test season).

Caveats (in the output): each entry is optimised on its own (greedy; using a pitcher now also
removes him later), the pool is a 14-day usage window (not the official active roster), and the
2026 test is spent, so everything here is EXPLORATORY.

Run in WSL (Smart App Control blocks the Windows env):
  python phase21a_runs_saved.py
Outputs: outputs/phase21/runs_saved.json, runs_by_team.csv, entry_gaps.csv, runs_by_team.png
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import BLUE, INK2, ROOT, apply_style, out_dir, style_bar_axes

MODEL_DIR = ROOT / "data" / "model"
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--h4", default="phase20c", help="phase20c = same-hand panel (platoon removed); phase20d = both hands")
H4_NAME = _ap.parse_args().h4
H4 = ROOT / "outputs" / H4_NAME
SFX = "" if H4_NAME == "phase20c" else "_" + H4_NAME
OUT = out_dir("phase21")
SEEDS = [1, 2, 3, 4, 5]

# --- calibration slope (2025 validation; phase19e matchup_signal.csv) --------------------------
sig = pd.read_csv(ROOT / "outputs" / "phase19" / "eval_attn_full_tune_L2_2025" / "matchup_signal.csv")
cal = sig[(sig.variant == "attn_full") & (sig.call == "c_interaction") & (sig.subset == "relief")].iloc[0]
SLOPE, SLOPE_LO, SLOPE_HI = float(cal.slope), float(cal.ci_lo), float(cal.ci_hi)


# --- runs per PA (copied from phase16b_h4_secondary.season_pas: score change during the PA) ----
def runs_per_pa(season):
    pa = pd.read_parquet(MODEL_DIR / f"pa_features_{season}.parquet",
                         columns=["game_pk", "at_bat_number", "pitcher", "pa_seq", "target"])
    raw = pd.read_parquet(ROOT / "data" / "raw" / f"statcast_{season}.parquet",
                          columns=["game_pk", "at_bat_number", "pitch_number", "bat_score", "post_bat_score"])
    raw = raw.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    r = raw.groupby(["game_pk", "at_bat_number"]).agg(start=("bat_score", "first"), end=("post_bat_score", "last"))
    return pa.join((r["end"] - r["start"]).rename("runs").astype(float), on=["game_pk", "at_bat_number"])


# season of the H4 run (added 2026-12-02: 2025 = model comparison on the validation season)
SEASON = json.loads((H4 / "h4_results.json").read_text()).get("season", 2026)
p25 = runs_per_pa(SEASON - 1).dropna(subset=["runs"])     # runs factor from the season BEFORE
x, y = p25.target.to_numpy(), p25.runs.to_numpy()
RUNS_PER_XWOBA = float(np.cov(x, y)[0, 1] / x.var(ddof=1))
print(f"runs per unit xwOBA ({SEASON - 1} OLS, {len(x):,} PAs): {RUNS_PER_XWOBA:.3f}; calibration slope {SLOPE:.3f}", flush=True)

# --- candidates and availability -------------------------------------------------------------
entries = pd.read_csv(H4 / "h4_entries.csv", parse_dates=["actual_date"])
cand = pd.read_parquet(H4 / "h4_candidates.parquet")
pa26 = runs_per_pa(SEASON)                                  # (name kept from the 2026 version)
first_in_game = pa26.groupby(["game_pk", "pitcher"]).pa_seq.min()

cand["game_pk"] = entries.game_pk.to_numpy()[cand.entry]
cand["first_seq"] = entries.first_seq.to_numpy()[cand.entry]
cand["actual"] = cand.candidate.to_numpy() == entries.pitcher.to_numpy()[cand.entry]
already = first_in_game.reindex(pd.MultiIndex.from_frame(cand[["game_pk", "candidate"]])).to_numpy()
cand["used_earlier"] = ~np.isnan(already) & (already < cand.first_seq.to_numpy())
cand["rested"] = cand.pitches_1d.to_numpy() == 0
cand["available"] = cand.actual | (cand.rested & ~cand.used_earlier)

cols = ["rank_value", "pred"] + [f"rank_s{s}" for s in SEEDS]
per = cand.groupby(["entry", "candidate"]).agg(**{c: (c, "mean") for c in cols}, PAs=("row", "size"),
                                                actual=("actual", "first"), available=("available", "first"))
per = per.reset_index()
use = entries.label.isin(["agree", "disagree"]).to_numpy()            # scored entries (H4 definition)
per = per[use[per.entry] & per.available]


def entry_gaps(col):
    """Per entry: matchup-advantage gap (actual - best available) x PAs, and the best pitcher."""
    act = per[per.actual].set_index("entry")
    best = per.loc[per.groupby("entry")[col].idxmin()].set_index("entry")
    return act, best, (act[col] - best[col]) * act.PAs


act, best, gap = entry_gaps("rank_value")
g = pd.DataFrame({"entry": act.index, "team": entries.team.to_numpy()[act.index],
                  "game_pk": entries.game_pk.to_numpy()[act.index], "PAs": act.PAs.to_numpy(),
                  "label": entries.label.to_numpy()[act.index],
                  "actual": entries.pitcher.to_numpy()[act.index], "best": best.candidate.to_numpy(),
                  "pool_available": per.groupby("entry").size().reindex(act.index).to_numpy(),
                  "gap_xwoba_total": gap.to_numpy(),
                  # what the switch costs/gains in the model's FULL prediction (pitcher quality included)
                  "full_pred_diff_total": ((act.pred - best.pred) * act.PAs).to_numpy()})
g["runs_saved"] = g.gap_xwoba_total * SLOPE * RUNS_PER_XWOBA
g.to_csv(OUT / f"entry_gaps{SFX}.csv", index=False)

seed_runs = [float(entry_gaps(f"rank_s{s}")[2].sum() * SLOPE * RUNS_PER_XWOBA) for s in SEEDS]

# games per team: games with at least one scored relief entry (approximation, stated)
games = g.groupby("team").game_pk.nunique()
team = g.groupby("team").agg(entries=("entry", "size"), switched=("gap_xwoba_total", lambda s: int((s > 0).sum())),
                             PAs=("PAs", "sum"), gap_xwoba=("gap_xwoba_total", "sum"), runs_saved=("runs_saved", "sum"))
team["games"] = games
team["runs_per_162"] = team.runs_saved / team.games * 162
team = team.sort_values("runs_saved", ascending=False)
team.round(3).to_csv(OUT / f"runs_by_team{SFX}.csv")

# --- 2026 check: does the advantage of the actual reliever show up in his outcomes? ----------------
ch = cand[cand.actual & use[cand.entry]]
log5_26 = pd.read_parquet(MODEL_DIR / f"pa_baselines_{SEASON}.parquet", columns=["log5"]).log5.to_numpy()
r = pa26.target.to_numpy()[ch.row] - log5_26[ch.row]           # r = actual - log5 (PA's real log5)
xv = ch.rank_value.to_numpy() - ch.rank_value.mean()
gm, gi = np.unique(ch.game_pk.to_numpy(), return_inverse=True)
sxy, sxx = np.bincount(gi, xv * r, minlength=len(gm)), np.bincount(gi, xv * xv, minlength=len(gm))
rng = np.random.default_rng(442)
draws = [sxy[s].sum() / sxx[s].sum() for s in (rng.integers(0, len(gm), len(gm)) for _ in range(1000))]

tot = float(g.runs_saved.sum())
res = {
    "exploratory": SEASON == 2026, "season": SEASON,
    "runs_per_unit_xwoba_2025": RUNS_PER_XWOBA, "runs_factor_season": SEASON - 1,
    "calibration_slope_2025_relief": [SLOPE, SLOPE_LO, SLOPE_HI],
    "entries_scored": int(len(g)), "PAs": int(g.PAs.sum()), "teams": int(len(team)),
    "share_entries_where_a_better_matchup_was_available": float((g.gap_xwoba_total > 0).mean()),
    "mean_available_pool": float(g.pool_available.mean()),
    "xwoba_gap_per_PA_mean": float(g.gap_xwoba_total.sum() / g.PAs.sum()),
    "runs_saved_total_all_teams": {"calibrated": tot, "uncalibrated": tot / SLOPE,
                                   "slope_ci": [tot / SLOPE * SLOPE_LO, tot / SLOPE * SLOPE_HI],
                                   "per_seed_scores": seed_runs},
    "runs_saved_per_team_mean": float(team.runs_saved.mean()),
    "runs_saved_per_team_per_162_mean": float(team.runs_per_162.mean()),
    "runs_saved_per_team_per_162_range": [float(team.runs_per_162.min()), float(team.runs_per_162.max())],
    "full_prediction_change_of_switch_xwoba_per_PA": float(g.full_pred_diff_total.sum() / g.PAs.sum()),
    "check_2026_slope_actual_residual_on_advantage_chosen": {
        "slope": float(sxy.sum() / sxx.sum()), "ci_95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        "n_PAs": int(len(ch))},
    "caveats": ["greedy per entry (a pitcher used now is unavailable later)", "pool = 14-day usage window",
                "availability: pitched yesterday or earlier in this game = unavailable",
                "2026 is spent: exploratory"],
}
(OUT / f"runs_saved{SFX}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "caveats"}, indent=2))
print(team.round(2).head(10).to_string())

# --- figure: runs saved per 162 games by team -------------------------------------------------
apply_style()
fig, ax = plt.subplots(figsize=(6.5, 6.5))
t = team.sort_values("runs_per_162")
ax.barh(t.index, t.runs_per_162, color=BLUE, height=0.7)
ax.set_xlabel("Runs saved per 162 games (model, calibrated)")
ax.set_title(f"Matchup-based reliever choice: estimated runs saved by team, {SEASON}" + (" (exploratory)" if SEASON == 2026 else ""), loc="left", fontsize=9)
style_bar_axes(ax)
ax.xaxis.grid(True, color="#e7e7e7")
ax.set_axisbelow(True)
ax.tick_params(axis="y", labelsize=7, colors=INK2)
fig.tight_layout()
fig.savefig(OUT / f"runs_by_team{SFX}.png", dpi=200)
