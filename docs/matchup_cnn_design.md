# Matchup CNN: design (2026-11-26)

**Status:** all four decisions approved by Thomas on 2026-11-26.

Approved: the matchup network is a **CNN** (Thomas, 2026-11-26). This file proposes the details.
Target: the PA's `target` (estimated xwOBA, strikeout = 0). Loss: MSE. One prediction per PA.
Code style: class notebooks `08.0_pytorch_nn_template` (training loop), `09.1_Images_CNNs` / `10.1_CNN_classification` / `11.1_CNN_regression` (conv layers, CNN regression), cited in the code.

## 1. Why a CNN fits

The 9 strike-zone cells plus the 16 chase-ring cells are exactly a **5 × 5 grid**. Neighbouring cells are neighbouring locations, so a 3 × 3 convolution learns patterns like "chases low and away" the way an image CNN learns edges. The 4 waste cells are not on the grid, so they go in as plain numbers.

## 2. Inputs (all built from data strictly before the PA)

| Block | Shape | Source |
|---|---|---|
| **Batter map grid** | 24 × 5 × 5 (8 groups × swing / whiff / damage) | `batter_maps_k<k>` (phase10) |
| Batter waste cells | 96 (8 groups × 4 waste × 3) | same |
| **Pitcher location grid** | 8 × 5 × 5: the share of all his pitches that are group *g* landing in cell *z*, against batters of **the current batter's hand** | new (phase11), shrunk like the batter maps (§3) |
| Pitcher waste cells | 32 (8 groups × 4) | same |
| Pitcher arsenal | 8 usage shares + 8 groups × 9 average shape (velocity, spin, sin/cos spin axis, pfx_x, pfx_z, release x/z, extension) | new (phase11), prior season + season-to-date |
| Arm angle, hands | arm_angle_feat; pitcher hand; batter stand; same-side flag | phase8 |
| Workload | 12 (pitches and outings in the last 1/2/3/5/7 days, days since last outing (capped), first outing of season) | phase8 |

**Notes on these inputs:**
- Pitcher location maps use the same batter-relative frame as the batter maps (mirrored for left-handed batters, negative = inside), so channel *g*, cell *z* means the same spot for both.
- For groups a pitcher doesn't throw: usage = 0, and the average shape falls back to the league mean for that group. Usage 0 tells the network to ignore it.
- All numeric inputs are standardized with 2021–24 means and SDs.

## 3. Pitcher location shrinkage (same method as batters)

A pitcher's share of group-*g* pitches landing in cell *z* = (his count + m · league share) / (his group-*g* pitches + m).
- The league shares are computed per group and per batter hand.
- m is estimated by method of moments on 2021–24 pitcher-seasons, per group × area, exactly as for the batter maps.
- This is a direct extension of the approved batter method, with no new kind of choice.

## 4. Architecture: early fusion

The batter grid (24 channels) and the pitcher location grid (8 channels) are **stacked into one 32 × 5 × 5 input**. The convolutions then see, in the same cell, "this pitcher throws sliders here" next to "this batter chases sliders here". That interaction is the reason for the model.

```
grid  [B, 32, 5, 5] -> Conv 3x3 (32->64) -> ReLU -> Conv 3x3 (64->64) -> ReLU -> flatten 1600 -> Linear 128
waste [B, 128]      -> Linear 32
arsenal [B, 81]     -> Linear 32          (usage 8 + shape 72 + arm angle 1)
hands + workload [B, 15] -> Linear 16
concat [B, 208] -> Linear 128 -> ReLU -> Dropout(p) -> Linear 64 -> ReLU -> Dropout(p) -> Linear 1
```

- Padding = 1 keeps the 5 × 5 size. There's no pooling, because the grid is already tiny and every cell matters.
- That's about 280k parameters, small for about 720k training PAs.
- **MC dropout:** at prediction time, keep dropout on and run T = 50 forward passes. Their mean is the estimate, and the 5th–95th percentiles are the range.

## 5. Training and tuning

- **Optimizer:** Adam, learning rate 1e-3, batch 1024, up to 30 epochs. Keep the weights from the epoch with the best 2025 validation loss (as in the VAE).
- **Tuned by Thomas on 2025** (spec): **k** ∈ {10, 25, 50} (batter-map neighbours) and **dropout p** ∈ {0.1, 0.2, 0.3}. That's 9 runs of a few minutes each on the GPU.
- **Final model:** retrain on 2021–25 with the chosen k and p for the best epoch count, 5 seeds, then predict 2026 **once**.

## 6. Baselines and ablations (from the spec and `analysis_plan.md`)

| Model | What it is |
|---|---|
| League mean | A constant prediction, used as a floor |
| Handedness averages | League mean xwOBA by batter stand × pitcher hand, over the same window |
| log5 | Combines the batter's and pitcher's shrunk season-to-date xwOBA with the league mean (odds-ratio form) |
| **No maps** | Same CNN without the batter grid or waste cells. To be fair, the batter is given his shrunk overall xwOBA as one number, so the test is "maps vs a single batter rating", not "maps vs nothing" |
| **No workload** | Same CNN without the 12 workload inputs |

## Decisions for Thomas

1. **Pitcher-side inputs** as in §2. In particular, should pitcher location maps be **split by the current batter's hand**? (Pitchers attack lefties and righties differently. It costs data, but shrinkage covers that.)
2. **Early fusion**: batter and pitcher grids stacked into one CNN.
3. **Tuning grid**: k ∈ {10, 25, 50} × dropout ∈ {0.1, 0.2, 0.3}, with everything else fixed as above.
4. **"No maps" ablation** gets the batter's overall shrunk xwOBA as a single number, for a fair comparison.
