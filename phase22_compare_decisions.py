"""
Phase 22 -- Which model picks better matchups? attn_gnn vs attn_full on 2025 (validation season)
================================================================================================

Thomas, 2026-12-02: "the val error isn't the end all be all it's how well the model performs on
predicting the best matchups, that can be measured with FIP, xwoba etc"; "The GNN should pick up new
patterns the attention model was missing". Both models trained 2021-24 (5 seeds each), each run
through the same matchup H4 on 2025 (phase20_h4_attention.py --season 2025 --rank matchup
--panel-hands both), then phase16b / phase20b / phase21a on each run.

This script lines the two runs up:
  1. summary per model: agree-vs-disagree advantage (xwOBA vs log5; xwOBA, K rate, FIP, RA9 vs the
     season-after baseline), runs saved, form check
  2. head-to-head on the SAME entries: where the models label the actual reliever differently
     (one "agree", the other "disagree"), whose call was right? For each such entry, the reliever's
     actual - expected (expected = his 2025 per-PA rates on LATER days, the fairest baseline of
     phase20b) for xwOBA, K rate and runs per PA. "GNN right" = the GNN-agree / full-disagree
     entries did better than the full-agree / GNN-disagree entries. Game-cluster bootstrap (1,000,
     default_rng(442)).

  python phase22_compare_decisions.py --a phase22_full_2025 --b phase22_gnn_2025
Outputs: outputs/phase22/compare_2025.json
"""

import argparse
import json

import numpy as np
import pandas as pd

from common import ROOT, out_dir

ap = argparse.ArgumentParser()
ap.add_argument("--a", default="phase22_full_2025", help="H4 dir of model A (comparison: attn_full)")
ap.add_argument("--b", default="phase22_gnn_2025", help="H4 dir of model B (attn_gnn)")
ap.add_argument("--name", default="", help="suffix of the output file (e.g. _platoon_vs_gnn)")
args = ap.parse_args()
OUT = out_dir("phase22")
MODEL_DIR = ROOT / "data" / "model"
OUTS = {"field_out": 1, "strikeout": 1, "force_out": 1, "grounded_into_double_play": 2, "sac_fly": 1,
        "fielders_choice_out": 1, "double_play": 2, "strikeout_double_play": 2, "sac_fly_double_play": 2,
        "triple_play": 3}


def load(d):
    p = ROOT / "outputs" / d
    r = json.loads((p / "h4_results.json").read_text())
    s = {"h4": r, "entries": pd.read_csv(p / "h4_entries.csv", parse_dates=["actual_date"])}
    for f in ("h4_secondary.json", "h4_season_baseline.json"):
        s[f] = json.loads((p / f).read_text()) if (p / f).exists() else None
    rs = ROOT / "outputs" / "phase21" / f"runs_saved_{d}.json"
    s["runs"] = json.loads(rs.read_text()) if rs.exists() else None
    return s


A, B = load(args.a), load(args.b)
SEASON = A["h4"]["season"]
assert SEASON == B["h4"]["season"]
ea, eb = A["entries"], B["entries"]
assert len(ea) == len(eb) and (ea.pitcher.values == eb.pitcher.values).all() and (ea.game_pk.values == eb.game_pk.values).all()


def summary(s):
    out = {"model": s["h4"]["model"], "agree_vs_disagree_xwoba_vs_log5": [s["h4"]["advantage_of_agreeing_xwoba_per_PA"]] + s["h4"]["ci_95"],
           "form_by_label": s["h4"].get("chosen_form_xwoba_by_label")}
    if s["h4_season_baseline.json"]:
        after = s["h4_season_baseline.json"]["after"]
        k = [x for x in after if x.startswith("advantage")][0]
        out["vs_season_after"] = {m: [v["point"]] + v["ci_95"] for m, v in after[k].items()}
    if s["runs"]:
        out["runs_saved_uncalibrated"] = s["runs"]["runs_saved_total_all_teams"]["uncalibrated"]
        out["runs_per_team_per_162"] = s["runs"]["runs_saved_per_team_per_162_mean"]
    return out


# --- head-to-head on disagreements ---------------------------------------------------------------------
pa = pd.read_parquet(MODEL_DIR / f"pa_features_{SEASON}.parquet",
                     columns=["pitcher", "game_pk", "at_bat_number", "actual_date", "events", "target"])
raw = pd.read_parquet(ROOT / "data" / "raw" / f"statcast_{SEASON}.parquet",
                      columns=["game_pk", "at_bat_number", "pitch_number", "bat_score", "post_bat_score"])
raw = raw.sort_values(["game_pk", "at_bat_number", "pitch_number"])
rr = raw.groupby(["game_pk", "at_bat_number"]).agg(start=("bat_score", "first"), end=("post_bat_score", "last"))
pa = pa.join((rr["end"] - rr["start"]).rename("runs").astype(float), on=["game_pk", "at_bat_number"])
pa["K"] = pa.events.isin(["strikeout", "strikeout_double_play"]).astype(float)
pa["actual_date"] = pd.to_datetime(pa.actual_date)
ST = ["target", "K", "runs"]
# per pitcher-day totals; "after" = the pitcher's PAs on later days (phase20b's fairest baseline)
day = pa.assign(n=1.0).groupby(["pitcher", "actual_date"])[ST + ["n"]].sum().sort_index()
cum = day.groupby(level=0).cumsum()
tot = day.groupby(level=0).sum()
outing = pa.groupby(["pitcher", "game_pk", "actual_date"])[ST].sum()
out_n = pa.groupby(["pitcher", "game_pk", "actual_date"]).size()

lab = pd.DataFrame({"pitcher": ea.pitcher, "game_pk": ea.game_pk, "date": ea.actual_date, "a": ea.label, "b": eb.label})
lab = lab[lab.a.isin(["agree", "disagree"]) & lab.b.isin(["agree", "disagree"])]
key = list(zip(lab.pitcher, lab.game_pk, lab.date))
act, n = outing.reindex(key).to_numpy(), out_n.reindex(key).to_numpy().astype(float)
thr = cum.reindex(pd.MultiIndex.from_arrays([lab.pitcher, lab.date]))
tt = tot.reindex(lab.pitcher)
after_tot = tt[ST].to_numpy() - thr[ST].to_numpy()
after_n = tt["n"].to_numpy() - thr["n"].to_numpy()
ok = after_n > 0
exp = after_tot / np.where(ok, after_n, 1)[:, None] * n[:, None]
lab = lab.assign(PAs=n, **{f"act_{s}": act[:, i] for i, s in enumerate(ST)}, **{f"exp_{s}": exp[:, i] for i, s in enumerate(ST)})[ok]
lab["group"] = np.select([(lab.a == "agree") & (lab.b == "agree"), (lab.a == "disagree") & (lab.b == "disagree"),
                          (lab.b == "agree") & (lab.a == "disagree")], ["both_agree", "both_disagree", "only_B_agrees"],
                         "only_A_agrees")


def rates(df):
    s = df[[c for c in df if c.startswith(("act_", "exp_"))]].sum()
    return {k: (s[f"act_{k}"] - s[f"exp_{k}"]) / df.PAs.sum() for k in ST}


games = np.array(sorted(lab.game_pk.unique()))
gidx = {g: i for i, g in enumerate(games)}
cols = ["PAs"] + [f"{k}_{s}" for k in ("act", "exp") for s in ST]
arr = {g: lab[lab.group == g].groupby("game_pk")[cols].sum().reindex(games, fill_value=0).to_numpy()
       for g in ["only_A_agrees", "only_B_agrees"]}


def edge(sa, sb):
    """B right minus A right: (A-only-agree residual) - (B-only-agree residual) for xwOBA and runs
    (lower is better for the pitcher), the reverse for K rate. Positive = B's calls were better."""
    ra = {s: (sa[1 + i] - sa[4 + i]) / sa[0] for i, s in enumerate(ST)}
    rb = {s: (sb[1 + i] - sb[4 + i]) / sb[0] for i, s in enumerate(ST)}
    return {"xwOBA": ra["target"] - rb["target"], "K_rate": rb["K"] - ra["K"], "runs_per_PA": ra["runs"] - rb["runs"]}


point = edge(arr["only_A_agrees"].sum(0), arr["only_B_agrees"].sum(0))
rng = np.random.default_rng(442)
draws = []
for _ in range(1000):
    s = rng.integers(0, len(games), len(games))
    draws.append(edge(arr["only_A_agrees"][s].sum(0), arr["only_B_agrees"][s].sum(0)))
draws = pd.DataFrame(draws)
h2h = {m: {"point": float(point[m]), "ci_95": [float(draws[m].quantile(.025)), float(draws[m].quantile(.975))]} for m in point}

res = {"season": SEASON, "exploratory": SEASON == 2026, "A": args.a, "B": args.b,
       "summary": {"A": summary(A), "B": summary(B)},
       "label_agreement_A_B": float((lab.a == lab.b).mean()),
       "entries_by_group": lab.group.value_counts().to_dict(),
       "residual_vs_season_after_by_group": {g: rates(lab[lab.group == g]) for g in lab.group.unique()},
       "head_to_head_B_minus_A": h2h,
       "note": "head_to_head: entries where exactly one model 'agrees' with the actual choice; positive = B's "
               "(the GNN's) calls were right more often (its agree entries beat their season-after baseline by more)"}
(OUT / f"compare_{SEASON}{args.name}.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
print(json.dumps(res, indent=2, default=float))
