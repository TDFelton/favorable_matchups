"""
Phase 9b -- Screen the number of pitch groups K (DATA 442 final project, build step 2)
=====================================================================================

The VAE (phase9_pitch_vae.py) maps every pitch to a latent mean. Pitch groups are clusters of
those latent means. K is tuned by Thomas on 2025 validation performance, but each K requires
rebuilding the batter maps and retraining the matchup network, so this script screens
K = 4..24 cheaply first, for both methods (decided 2026-11-26: k-means preferred, try both):

  * k-means            -- hard, round clusters (sklearn KMeans)
  * Gaussian mixture   -- elliptical clusters with full covariances (sklearn GaussianMixture)

Diagnostics per K (all on 2021-2024 = training pitches only):
  * inertia (k-means) and BIC (mixture): fit vs number of groups; look for an elbow / minimum
  * silhouette: how well separated the clusters are (-1..1, higher = cleaner), on a subsample
  * stability: fit twice on two different random subsamples with different seeds, label a common
    held-out set with both, adjusted Rand index (1 = identical grouping). Unstable K = arbitrary
  * smallest group's share of pitches: tiny groups give empty batter maps
  * DIAGNOSTIC ONLY: adjusted mutual information with Statcast pitch_type x pitcher hand
    (labels never used for fitting) -- do the groups line up with real pitch families?

Run with the `nn` env. Outputs: outputs/phase9/cluster_screen.csv, cluster_screen.png
"""

import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import BLUE, GRID, ORANGE, ROOT, apply_style, out_dir, style_bar_axes

MODEL_DIR = ROOT / "data" / "model"
OUT = out_dir("phase9")
TRAIN_SEASONS = range(2021, 2025)
K_VALUES = list(range(4, 25))
FIT_N = 300_000            # pitches per fit (random subsample of the training seasons)
EVAL_N = 100_000           # common held-out pitches for stability / AMI / group shares
SIL_N = 20_000             # silhouette is O(n^2), so a smaller subsample
SEED = 442

latent = pd.concat([pd.read_parquet(MODEL_DIR / f"pitch_latent_{y}.parquet")
                    for y in TRAIN_SEASONS], ignore_index=True)
Z_COLS = [c for c in latent.columns if c.startswith("z") and c[1:].isdigit()]
# Drop latent dimensions the VAE did not use (almost no spread): they carry no information
spread = latent[Z_COLS].std()
Z_COLS = [c for c in Z_COLS if spread[c] > 0.05]
print(f"{len(latent):,} training pitches; latent dims used: {Z_COLS} (spread {spread.round(3).to_dict()})")

rng = np.random.default_rng(SEED)
order = rng.permutation(len(latent))
fit_a = latent.iloc[order[:FIT_N]]
fit_b = latent.iloc[order[FIT_N:2 * FIT_N]]
held = latent.iloc[order[2 * FIT_N:2 * FIT_N + EVAL_N]]
sil_idx = np.arange(SIL_N)                                   # first SIL_N held-out pitches
reference = (held["pitch_type"].fillna("NA") + "_" + held["p_throws"]).to_numpy()


def make_model(method, k, seed):
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=4, random_state=seed)
    return GaussianMixture(n_components=k, covariance_type="full", n_init=2, reg_covar=1e-4,
                           random_state=seed)


rows = []
for method in ["kmeans", "gmm"]:
    for k in K_VALUES:
        start = time.time()
        model_a = make_model(method, k, SEED).fit(fit_a[Z_COLS].to_numpy())
        model_b = make_model(method, k, SEED + 1).fit(fit_b[Z_COLS].to_numpy())
        labels_a = model_a.predict(held[Z_COLS].to_numpy())
        labels_b = model_b.predict(held[Z_COLS].to_numpy())
        shares = np.bincount(labels_a, minlength=k) / len(labels_a)
        row = {"method": method, "K": k,
               "silhouette": silhouette_score(held[Z_COLS].to_numpy()[sil_idx], labels_a[sil_idx]),
               "stability_ari": adjusted_rand_score(labels_a, labels_b),
               "smallest_group_pct": shares.min() * 100,
               "largest_group_pct": shares.max() * 100,
               "ami_pitch_type_x_hand_diagnostic": adjusted_mutual_info_score(reference, labels_a)}
        if method == "kmeans":
            row["inertia_per_pitch"] = model_a.inertia_ / FIT_N
        else:
            row["bic_per_pitch"] = model_a.bic(fit_a[Z_COLS].to_numpy()) / FIT_N
        rows.append(row)
        print(f"{method} K={k:2d}: sil {row['silhouette']:.3f} | stab {row['stability_ari']:.3f} | "
              f"min {row['smallest_group_pct']:.2f}% | AMI {row['ami_pitch_type_x_hand_diagnostic']:.3f}"
              f" | {time.time() - start:.0f}s", flush=True)

screen = pd.DataFrame(rows).round(4)
screen.to_csv(OUT / "cluster_screen.csv", index=False)

# ---------------------------------------------------------------------------
# Figure: one small multiple per diagnostic, both methods (dataviz: slots 1 & 2, legend once)
# ---------------------------------------------------------------------------
apply_style(font_size=9)
panels = [("silhouette", "Silhouette (higher = cleaner)"),
          ("stability_ari", "Stability across resamples (ARI)"),
          ("smallest_group_pct", "Smallest group (% of pitches)"),
          ("ami_pitch_type_x_hand_diagnostic", "Match to Statcast type x hand (AMI)"),
          ("inertia_per_pitch", "k-means inertia per pitch"),
          ("bic_per_pitch", "Mixture BIC per pitch (lower = better)")]
COLORS = {"kmeans": BLUE, "gmm": ORANGE}
NAMES = {"kmeans": "k-means", "gmm": "Gaussian mixture"}
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
for ax, (col, title) in zip(axes.ravel(), panels):
    for method in ["kmeans", "gmm"]:
        sub = screen[screen.method == method].dropna(subset=[col])
        if len(sub):
            ax.plot(sub.K, sub[col], color=COLORS[method], linewidth=2, marker="o", markersize=3,
                    label=NAMES[method])
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xticks(range(4, 25, 4))
    ax.set_xlabel("K (number of pitch groups)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    style_bar_axes(ax)
axes[0, 0].legend(frameon=False)
fig.suptitle("Screening the number of pitch groups (2021-2024 training pitches)", x=0.01,
             ha="left", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "cluster_screen.png", dpi=150)
print("\n", screen.to_string(index=False))
