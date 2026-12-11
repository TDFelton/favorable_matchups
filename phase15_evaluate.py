"""
Phase 15 -- Hypothesis tests H1 and H2, calibration (DATA 442 final project)
===========================================================================

Implements the pre-registered tests of analysis_plan.md on one test season (2025 = validation
version, 2026 = the real test). Inputs: phase14 predictions (5 seeds per variant).

  * Predictions per variant = the mean over the 5 seeds; per-seed results are reported too, so a
    difference can be compared with the seed-to-seed spread.
  * Every comparison is PAIRED (same PAs) and uses a CLUSTER BOOTSTRAP BY GAME: 1,000 resamples of
    games, percentile 95% CI of the per-PA difference in squared error, shown as % of the
    comparator's MSE (positive = the CNN is better).
  * H1: full CNN vs log5, vs handedness averages, vs the no-maps network (all PAs), and the gain
    over log5 by prior-meeting bin (0 / 1-2 / 3-5 / 6+ earlier model PAs between the pair since
    2019, as in Phase 4); supported if CIs exclude 0 and the 0-prior gain >= the 6+ gain.
  * H2: full vs no-workload on relief PAs.
  * Calibration of the full model: mean predicted vs mean actual xwOBA in prediction deciles, and
    the MC-dropout 90% range (uncertainty in the EXPECTED xwOBA, so it is judged on binned means).

Outputs: outputs/phase15/test<year>/comparisons.csv, by_prior_bin.csv, calibration.csv,
         seeds.csv, results.json, gain_by_prior_bin.png, calibration.png
Run with the `nn` env:  python phase15_evaluate.py --test 2025
"""

import argparse
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import BLUE, GRID, INK, INK2, ORANGE, ROOT, apply_style, out_dir, style_bar_axes

MODEL_DIR = ROOT / "data" / "model"
parser = argparse.ArgumentParser()
parser.add_argument("--test", type=int, required=True)
parser.add_argument("--boot", type=int, default=1000)
args = parser.parse_args()
PRED_DIR = ROOT / "outputs" / "phase14" / f"test{args.test}"
OUT = out_dir(f"phase15/test{args.test}")
BINS, LABELS = [-1, 0, 2, 5, np.inf], ["0", "1-2", "3-5", "6+"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
pa = pd.read_parquet(MODEL_DIR / f"pa_features_{args.test}.parquet",
                     columns=["game_pk", "batter", "pitcher", "pa_seq", "relief", "target"])
base = pd.read_parquet(MODEL_DIR / f"pa_baselines_{args.test}.parquet")
y = pa["target"].to_numpy(np.float64)
seeds = sorted(int(p.stem.split("seed")[1]) for p in PRED_DIR.glob("pred_full_seed*.npy"))
preds = {v: np.mean([np.load(PRED_DIR / f"pred_{v}_seed{s}.npy") for s in seeds], axis=0).astype(np.float64)
         for v in ["full", "no_maps", "no_workload"]}
preds["log5"], preds["hand_mean"] = base["log5"].to_numpy(), base["hand_mean"].to_numpy()
preds["league_mean"] = base["league_mean"].to_numpy()


def prior_meetings() -> np.ndarray:
    """Earlier model PAs between the same batter and pitcher, 2019 on (Phase 4 definition)."""
    frames = []
    for season in range(2019, args.test + 1):
        model_pas = pd.read_parquet(ROOT / "data" / "interim" / f"pa_model_{season}.parquet",
                                    columns=["game_pk", "at_bat_number", "batter", "pitcher"])
        order = pd.read_parquet(MODEL_DIR / f"pitches_{season}.parquet",
                                columns=["game_pk", "at_bat_number", "pa_seq"]).drop_duplicates()
        frames.append(model_pas.merge(order, on=["game_pk", "at_bat_number"]))
    allpa = pd.concat(frames).sort_values("pa_seq")
    allpa["prior"] = allpa.groupby(["batter", "pitcher"]).cumcount()
    return pa[["pa_seq"]].merge(allpa[["pa_seq", "prior"]], on="pa_seq", how="left")["prior"].to_numpy()


pa["prior"] = prior_meetings()
assert pa["prior"].notna().all()
pa["prior_bin"] = pd.cut(pa["prior"], BINS, labels=LABELS)

# ---------------------------------------------------------------------------
# Paired game-cluster bootstrap
# ---------------------------------------------------------------------------
games, game_idx = np.unique(pa["game_pk"].to_numpy(), return_inverse=True)
rng = np.random.default_rng(442)
RESAMPLES = [rng.integers(0, len(games), len(games)) for _ in range(args.boot)]


def paired_gain(model, comparator, mask=None):
    """Mean per-PA gain in squared error (comparator - model) as % of the comparator's MSE, with a
    game-cluster bootstrap CI. Returns point, CI and the bootstrap draws (for differences)."""
    mask = np.ones(len(y), bool) if mask is None else mask
    d = ((preds[comparator] - y) ** 2 - (preds[model] - y) ** 2) * mask
    base_se = ((preds[comparator] - y) ** 2) * mask
    d_g = np.bincount(game_idx, d, minlength=len(games))
    b_g = np.bincount(game_idx, base_se, minlength=len(games))
    draws = np.array([d_g[s].sum() / b_g[s].sum() * 100 for s in RESAMPLES])
    point = d.sum() / base_se.sum() * 100
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, lo, hi, draws


rows, draws_by = [], {}
relief = pa["relief"].to_numpy(bool)
for model, comparator, subset, mask, hyp in [
        ("full", "log5", "all PAs", None, "H1"),
        ("full", "hand_mean", "all PAs", None, "H1"),
        ("full", "no_maps", "all PAs", None, "H1"),
        ("full", "log5", "relief PAs", relief, "H1 (relief)"),
        ("full", "no_workload", "relief PAs", relief, "H2"),
        ("full", "no_workload", "all PAs", None, "H2 (all PAs, secondary)"),
        ("full", "league_mean", "all PAs", None, "reference")]:
    point, lo, hi, draws = paired_gain(model, comparator, mask)
    rows.append({"hypothesis": hyp, "model": model, "comparator": comparator, "subset": subset,
                 "gain_pct": point, "ci_lo": lo, "ci_hi": hi, "ci_excludes_0": bool(lo > 0 or hi < 0)})
comparisons = pd.DataFrame(rows)
comparisons.to_csv(OUT / "comparisons.csv", index=False)

# H1 subgroup: gain over log5 by prior-meeting bin, and 0-prior minus 6+ difference
bin_rows = []
for label in LABELS:
    mask = (pa["prior_bin"] == label).to_numpy()
    point, lo, hi, draws_by[label] = paired_gain("full", "log5", mask)
    bin_rows.append({"prior_bin": label, "PAs": int(mask.sum()), "gain_pct": point, "ci_lo": lo, "ci_hi": hi})
by_bin = pd.DataFrame(bin_rows)
diff = draws_by["0"] - draws_by["6+"]
h1_subgroup = {"gain_0_minus_6plus_pct": float(by_bin.gain_pct.iloc[0] - by_bin.gain_pct.iloc[-1]),
               "ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}
by_bin.to_csv(OUT / "by_prior_bin.csv", index=False)

# Seed spread: per-seed gain over log5 and over each ablation
seed_rows = []
for s in seeds:
    p = {v: np.load(PRED_DIR / f"pred_{v}_seed{s}.npy").astype(np.float64) for v in ["full", "no_maps", "no_workload"]}
    mse = {v: ((p[v] - y) ** 2).mean() for v in p}
    l5 = ((preds["log5"] - y) ** 2).mean()
    seed_rows.append({"seed": s, **{f"{v}_gain_vs_log5_pct": (l5 - m) / l5 * 100 for v, m in mse.items()},
                      "full_vs_no_maps_pct": (mse["no_maps"] - mse["full"]) / mse["no_maps"] * 100,
                      "full_vs_no_workload_relief_pct":
                          (((p["no_workload"] - y) ** 2)[relief].mean() - ((p["full"] - y) ** 2)[relief].mean())
                          / ((p["no_workload"] - y) ** 2)[relief].mean() * 100})
seeds_df = pd.DataFrame(seed_rows)
seeds_df.to_csv(OUT / "seeds.csv", index=False)

# ---------------------------------------------------------------------------
# Calibration (full model, seed-averaged) and MC-dropout ranges
# ---------------------------------------------------------------------------
mc = [np.load(PRED_DIR / f"mc_full_seed{s}.npz") for s in seeds]
p05 = np.mean([m["p05"] for m in mc], axis=0)
p95 = np.mean([m["p95"] for m in mc], axis=0)
decile = pd.qcut(preds["full"], 10, labels=False)
calib = pd.DataFrame({"decile": decile, "pred": preds["full"], "actual": y, "p05": p05, "p95": p95,
                      "log5": preds["log5"]}).groupby("decile").agg(
    PAs=("pred", "size"), mean_pred=("pred", "mean"), mean_actual=("actual", "mean"),
    mean_log5=("log5", "mean"), mean_p05=("p05", "mean"), mean_p95=("p95", "mean"),
    se_actual=("actual", lambda s: s.std() / np.sqrt(len(s))))
calib["actual_inside_mc_range"] = (calib.mean_actual >= calib.mean_p05) & (calib.mean_actual <= calib.mean_p95)
calib.to_csv(OUT / "calibration.csv")

results = {"test_season": args.test, "seeds": seeds, "PAs": len(pa),
           "comparisons": comparisons.round(4).to_dict("records"),
           "by_prior_bin": by_bin.round(4).to_dict("records"), "h1_subgroup_0_vs_6plus": h1_subgroup,
           "seed_spread_sd": seeds_df.drop(columns="seed").std().round(4).to_dict(),
           "mc_range_mean_width": float((p95 - p05).mean()),
           "calibration_deciles_inside_mc_range": int(calib.actual_inside_mc_range.sum())}
(OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

# ---------------------------------------------------------------------------
# Figures (dataviz: one series slot 1, recessive grid, CI whiskers, direct labels)
# ---------------------------------------------------------------------------
apply_style(font_size=9)
fig, ax = plt.subplots(figsize=(6.5, 3.8))
x = np.arange(len(LABELS))
ax.bar(x, by_bin.gain_pct, color=BLUE, width=0.6, zorder=2)
ax.errorbar(x, by_bin.gain_pct, yerr=[by_bin.gain_pct - by_bin.ci_lo, by_bin.ci_hi - by_bin.gain_pct],
            fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
for xi, (g, hi_, n) in enumerate(zip(by_bin.gain_pct, by_bin.ci_hi, by_bin.PAs)):
    ax.annotate(f"{g:.2f}%\n{n:,} PAs", (xi, hi_), xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=8, color=INK2)
ax.margins(y=0.2)
ax.axhline(0, color=INK2, linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels([f"{l} prior" for l in LABELS])
ax.set_ylabel("MSE gain over log5 (%)")
ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
style_bar_axes(ax)
ax.set_title(f"CNN gain over log5 by earlier meetings of the pair, {args.test} (95% game-bootstrap CI)",
             loc="left", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "gain_by_prior_bin.png", dpi=150)

fig, ax = plt.subplots(figsize=(5.2, 4.6))
lims = [calib[["mean_pred", "mean_actual"]].min().min() - 0.01, calib[["mean_pred", "mean_actual"]].max().max() + 0.01]
ax.plot(lims, lims, color=GRID, linewidth=1, zorder=1)
ax.errorbar(calib.mean_pred, calib.mean_actual, yerr=1.96 * calib.se_actual, fmt="o", color=BLUE,
            ecolor=BLUE, markersize=4, capsize=2, label="CNN deciles (actual ± 95% CI)", zorder=3)
ax.hlines(calib.mean_actual, calib.mean_p05, calib.mean_p95, color=ORANGE, linewidth=2, alpha=0.6,
          label="MC-dropout 90% range (mean)", zorder=2)
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel("Mean predicted xwOBA")
ax.set_ylabel("Mean actual xwOBA")
ax.grid(color=GRID, linewidth=0.8, zorder=0)
style_bar_axes(ax)
ax.legend(frameon=False, loc="upper left", fontsize=8)
ax.set_title(f"Calibration by prediction decile, {args.test}", loc="left", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "calibration.png", dpi=150)

pd.set_option("display.width", 220)
print(comparisons.round(4).to_string(index=False))
print("\n", by_bin.round(4).to_string(index=False), "\n0-prior minus 6+:", h1_subgroup)
print("\nseed spread (sd):", results["seed_spread_sd"])
print("\n", calib.round(4).to_string())
