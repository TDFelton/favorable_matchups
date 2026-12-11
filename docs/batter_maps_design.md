# Shrunk batter maps: design (2026-11-26)

**Status:** all 4 decisions approved by Thomas on 2026-11-26. Daily refresh was confirmed after clarifying that it is about rebuilding leakage-safe historical features for each 2021–2026 PA, not live updating.

Spec (CLAUDE_NN.md Section 3): each batter has plate-discipline maps by **pitch group × location**. Each cell holds **swing rate, whiff rate, and damage on contact (xwOBA on contact)**, over the window **prior season + season-to-date (strictly before the PA)**. Every cell gets **Bayesian shrinkage toward the k nearest-neighbour batters**, with **no sample-size input channel**. Neighbours and group averages use only data from before the PA.

Settled since then: 8 pitch groups (Statcast families), 29 zones, LHB mirrored, the 2026-format zone, foul tip = whiff, a PA-level cutoff (`pa_seq`), and training on 2021–24.

## 1. What goes in a cell

For batter *b*, pitch group *g*, zone *z*, counted over map-eligible pitches in his window:

| Count | Definition |
|---|---|
| n | pitches seen |
| s | swings |
| w | whiffs (swinging strike, blocked, foul tip) |
| c | balls in play with xwOBA |
| x | sum of xwOBA over those balls in play |

The map is 8 × 29 = 232 cells × 3 channels = **696 numbers per batter per PA**.

## 2. The shrinkage formula (empirical Bayes)

Each channel is pulled toward a **prior** for that cell. The pull is strong when the batter has little data in the cell and weak when he has a lot:

```
swing rate   = (s + m_swing · P_swing) / (n + m_swing)
whiff rate   = (w + m_whiff · P_whiff) / (s + m_whiff)        ← per swing
damage       = (x + m_dmg   · P_dmg)   / (c + m_dmg)          ← per ball in play
```

- `P` is the prior rate for that batter's cell, built from his nearest neighbours (section 3).
- `m` is the prior's weight, measured in "pseudo-pitches" (pseudo-swings, pseudo-balls in play). With m = 50 and a batter who has seen 10 pitches in the cell, the result is 10/60 his own data and 50/60 the prior. At 500 pitches it is 500/550 his own.

**Why this form.** It is the posterior mean of a beta-binomial model, a standard way to estimate rates from small samples. For damage, a continuous value, it is the matching normal–normal posterior mean. Because the prior already reflects how much data the batter has, the network does **not** need a sample-size input, as the spec requires.

**How m is set: from the data, not tuned by hand.** For each channel × pitch group × area (strike zone / chase ring / waste), estimate on 2021–24:
- how much the true rates differ between batters (τ²);
- how much of the observed spread is just small-sample noise.

Then m = p(1 − p)/τ² − 1 for the rates (method of moments), and the analogous variance ratio for damage. That gives 3 channels × 8 groups × 3 areas = **72 values**, fixed before 2025 is seen. A cell type where batters truly differ a lot gets a small m and trusts the batter's own data sooner.

**Amendment (approved 2026-11-26):** damage m in the chase ring and waste cells is estimated pooled over the 8 groups, because balls in play there are too rare per group. Waste comes out prior-only (m = 5000).

## 3. The prior P: k nearest-neighbour batters

```
P(b, cell) = (Σ_neighbours count + m_league · L(cell)) / (Σ_neighbours n + m_league)
```

- **The neighbours' counts are pooled.** We add up the neighbours' swings and pitches in the cell, rather than averaging their noisy rates.
- **The pool is lightly smoothed toward the league rate** L(cell), using the same m. A cell almost no one sees (say, splitters in a corner of the waste area) then falls back to the league instead of to zero.
- **The league rate L** is computed over the same kind of window (prior season + season-to-date).

**Who is a neighbour.** Neighbours are found on a **coarse profile** of each batter, because his 696-cell map is too noisy to compare. The profile is 8 groups × 3 areas × 3 channels = **72 numbers**, each first shrunk toward the league with the same formula, then standardized.
- Distance is Euclidean, and k is **tuned by Thomas on 2025** (spec). Suggested candidates: 10, 25, 50.
- A rookie with no data has a profile at the league average, so his neighbours are "league-typical" batters. That is a sensible default that sharpens as he plays.

**Refresh rate.**
- Neighbours and priors are recomputed **daily**, from data before that day: about 1,100 days × about 800 batters, which is fast.
- The batter's **own counts are exact to the PA** (the `pa_seq` cutoff, decision 1A).
- So the prior can be up to one day stale. That is still leakage-safe, since it only ever uses earlier data.

## 4. Leakage safety and checks

- **Own counts** = cumulative counts at this PA minus cumulative counts at the start of the prior season. Cumulative sums are taken in `pa_seq` order, and the current PA's pitches are excluded.
- **Brute-force check**, like the arm-angle test: for about 200 random PAs, recompute the raw counts and the final shrunk values from scratch using only earlier pitches.
- **Sanity checks:**
  - shrunk maps sit between the batter's raw rate and the prior;
  - league-average batters stay near the league map;
  - known extreme batters (high-chase, high-whiff) stand out in the expected cells.

## 5. Output and size

- `data/model/batter_maps_<year>.npy` (float16, one 8 × 29 × 3 map per model PA, aligned to `pa_features_<year>` row order).
- 2021–26 is about 1.09 M PAs × 696 values × 2 bytes ≈ **1.5 GB on disk**, loaded one season at a time.
- Plus `batter_neighbours_<year>.parquet` (batter, day, neighbour ids), for the report and debugging.

## Decisions for Thomas

1. Approve the beta-binomial / normal shrinkage with **m estimated from the data** (72 values), rather than tuning m.
2. Approve the **pooled-neighbour prior, smoothed toward the league**.
3. Approve the **72-number coarse profile** for finding neighbours, with k ∈ {10, 25, 50} to tune on 2025.
4. Approve **daily** neighbour refresh (own counts stay exact to the PA).
