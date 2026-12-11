"""
Phase 19e -- Evaluate the SELECTED attention model on 2025 (validation) or 2026 (EXPLORATORY test)
==================================================================================================

Same methods as phase15 / phase18 (copied): paired per-PA squared-error difference, 1,000 game-
cluster resamples from default_rng(442), % of the comparator's MSE (positive = better); matchup
slope of r = actual - log5 on the two-way-demeaned correction (phase17).

Primary comparison (criterion fixed 2026-11-26): selected model vs no_maps, CI excludes 0.
2026: the CNN's one-time test was already run on 2026, so every 2026 number here is EXPLORATORY.

  python phase19e_eval.py --year 2025 --variant attn_no_neighbours --tag final
  python phase19e_eval.py --year 2026 --variant attn_no_neighbours --tag test2026

Outputs: outputs/phase19/eval_<variant>_<tag>_<year>/comparisons.csv, seeds.csv, matchup_signal.csv, results.json
"""

import argparse
import json

import numpy as np
import pandas as pd

from common import ROOT, out_dir

ap = argparse.ArgumentParser()
ap.add_argument("--year", type=int, required=True)
ap.add_argument("--variant", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--vs", help="extra attention comparator as variant:tag (same year), e.g. attn_full:tune_L2")
args = ap.parse_args()
YEAR, SEL = args.year, args.variant
SEEDS = [1, 2, 3, 4, 5]
ATT_DIR = ROOT / "outputs" / "phase19" / ("tune" if YEAR == 2025 else f"test{YEAR}")
CNN_DIR = ROOT / "outputs" / "phase14" / f"test{YEAR}"
OUT = out_dir(f"phase19/eval_{SEL}_{args.tag}_{YEAR}")

pa = pd.read_parquet(ROOT / "data" / "model" / f"pa_features_{YEAR}.parquet",
                     columns=["game_pk", "batter", "pitcher", "relief", "target"])
y = pa["target"].to_numpy(np.float64)
paths = {SEL: [ATT_DIR / f"{SEL}_{args.tag}_seed{s}.npy" for s in SEEDS],
         "full": [CNN_DIR / f"pred_full_seed{s}.npy" for s in SEEDS],
         "no_maps": [CNN_DIR / f"pred_no_maps_seed{s}.npy" for s in SEEDS]}
if YEAR == 2025 and SEL != "attn_prior_only":
    paths["attn_prior_only"] = [ATT_DIR / f"attn_prior_only_final_seed{s}.npy" for s in SEEDS]
VS = None
if args.vs:
    vv, vt = args.vs.split(":")
    VS = f"{vv}@{vt}"
    paths[VS] = [ATT_DIR / f"{vv}_{vt}_seed{s}.npy" for s in SEEDS]
for v, ps in paths.items():
    assert all(p.exists() for p in ps), f"missing predictions for {v}"
per_seed = {v: [np.load(p).astype(np.float64) for p in ps] for v, ps in paths.items()}
preds = {v: np.mean(ps, axis=0) for v, ps in per_seed.items()}
preds["log5"] = pd.read_parquet(ROOT / "data" / "model" / f"pa_baselines_{YEAR}.parquet")["log5"].to_numpy(np.float64)
assert all(len(p) == len(y) for p in preds.values())
relief = pa["relief"].to_numpy(bool)

games, game_idx = np.unique(pa["game_pk"].to_numpy(), return_inverse=True)
rng = np.random.default_rng(442)
RESAMPLES = [rng.integers(0, len(games), len(games)) for _ in range(1000)]


def paired_gain(model, comparator, mask=None):
    mask = np.ones(len(y), bool) if mask is None else mask
    d = ((preds[comparator] - y) ** 2 - (preds[model] - y) ** 2) * mask
    base_se = ((preds[comparator] - y) ** 2) * mask
    d_g = np.bincount(game_idx, d, minlength=len(games))
    b_g = np.bincount(game_idx, base_se, minlength=len(games))
    draws = np.array([d_g[s].sum() / b_g[s].sum() * 100 for s in RESAMPLES])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return d.sum() / base_se.sum() * 100, lo, hi


plan = [(SEL, "no_maps", "all PAs", None, "PRIMARY (criterion)"),
        (SEL, "no_maps", "relief PAs", relief, "secondary"),
        (SEL, "full", "all PAs", None, "vs CNN"),
        (SEL, "full", "relief PAs", relief, "vs CNN"),
        (SEL, "log5", "all PAs", None, "secondary"),
        ("full", "no_maps", "all PAs", None, "reference")]
if VS:
    plan.insert(1, (SEL, VS, "all PAs", None, "vs the log5-offset model"))
if "attn_prior_only" in preds:
    plan.append((SEL, "attn_prior_only", "all PAs", None, "value of raw history"))
rows = []
for model, comp, subset, mask, role in plan:
    pt, lo, hi = paired_gain(model, comp, mask)
    rows.append({"role": role, "model": model, "comparator": comp, "subset": subset, "gain_pct": pt,
                 "ci_lo": lo, "ci_hi": hi, "ci_excludes_0": bool(lo > 0 or hi < 0)})
comparisons = pd.DataFrame(rows)
comparisons.to_csv(OUT / "comparisons.csv", index=False)

l5 = ((preds["log5"] - y) ** 2).mean()
seeds = pd.DataFrame([{"seed": s, **{f"{v}_gain_vs_log5_pct": (l5 - ((per_seed[v][i] - y) ** 2).mean()) / l5 * 100
                                     for v in per_seed}} for i, s in enumerate(SEEDS)])
seeds.to_csv(OUT / "seeds.csv", index=False)

sig = []
for v in [SEL, "full", "no_maps"]:
    df = pd.DataFrame({"b": pa.batter, "p": pa.pitcher, "r": y - preds["log5"], "c": preds[v] - preds["log5"]})
    x = df.c - df.c.mean()
    for _ in range(10):
        x = x - x.groupby(df.b).transform("mean")
        x = x - x.groupby(df.p).transform("mean")
    df["c_interaction"] = x
    for name in ["c", "c_interaction"]:
        for subset, m in [("all", np.ones(len(df), bool)), ("relief", relief)]:
            xv, yv = df[name].to_numpy() * m, df.r.to_numpy() * m
            xm = xv.sum() / m.sum()
            sxy = np.bincount(game_idx, (xv - xm * m) * yv, minlength=len(games))
            sxx = np.bincount(game_idx, (xv - xm * m) ** 2, minlength=len(games))
            draws = [sxy[s].sum() / sxx[s].sum() for s in RESAMPLES]
            sig.append({"variant": v, "call": name, "subset": subset, "slope": sxy.sum() / sxx.sum(),
                        "ci_lo": np.percentile(draws, 2.5), "ci_hi": np.percentile(draws, 97.5),
                        "sd_of_call": df[name][m].std()})
signal = pd.DataFrame(sig)
signal.to_csv(OUT / "matchup_signal.csv", index=False)

res = {"year": YEAR, "exploratory": YEAR == 2026, "selected": SEL, "tag": args.tag, "PAs": len(y),
       "adds_value_vs_no_maps": bool(comparisons.iloc[0].ci_lo > 0),
       "comparisons": comparisons.round(4).to_dict("records"), "matchup_signal": signal.round(4).to_dict("records")}
(OUT / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
pd.set_option("display.width", 220)
print(comparisons.round(4).to_string(index=False), "\n\n", seeds.round(4).to_string(index=False),
      "\n\n", signal.round(4).to_string(index=False), "\n\nadds value vs no_maps:", res["adds_value_vs_no_maps"])
