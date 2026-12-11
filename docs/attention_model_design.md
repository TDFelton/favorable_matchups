# Option A: pitch-history attention model (design for approval, 2026-11-26)

## 0. What is already settled (Thomas, 2026-11-26)
- Predict the **PA** (expected xwOBA, residual over log5), **no count** input.
- **Pitcher:** his **512 most recent pitches** to batters of this handedness (prior season + this season before the PA), raw shape and location. Fewer than 512: use all, mask the rest.
- **Batter:** attention over his **1,500 most recent pitches** (prior season + this season before the PA) **plus 512 pitches seen by his kNN neighbours**, flagged "neighbour", **plus one shrunk-prior token** (his existing k = 25 map values).
- Each history pitch carries its outcomes: **swing, whiff, contact, called strike, xwOBA on contact** (balls in play only).
- **Loss:** PA loss + auxiliary per-pitch loss on the pitches actually thrown in the PA (labels only, never inputs).
- **Test on 2025, fixed now:** the model adds value iff it beats **no_maps** with a 95% game-bootstrap CI excluding 0. Any 2026 result is exploratory.
- Measured cost (RTX 5060, flash attention, one layer, 512 x 2,013): 3.4 min/epoch for the attention core; expect ~10-15 min/epoch for the whole model.

## 1. Network
1. **Pitch encoder** (one shared MLP, applied to every pitch: pitcher's and batter's):
   velocity, spin rate, spin axis (sin, cos), horizontal and vertical movement, release x and z, extension, arm angle, location (u, v), pitch group (8 one-hot), pitcher hand = batter hand flag.
   - Horizontal movement and release x are **mirrored like u** (batter-relative: + = toward the batter's inside), so "a sweeper breaking away from this batter" looks the same from either hand. Verify the u convention in phase8 before building.
2. **History item** = pitch encoding + outcome embedding (swing, whiff, contact, called strike, xwOBA on contact with a "no ball in play" mask) + **own / neighbour flag** + **recency** (log days before the PA).
3. **Prior token** = MLP over his shrunk map (8 x 29 x 3 = 696 numbers) -> one item, always present (the fallback when the history is thin; also what a rookie with no history gets).
4. **Cross-attention:** queries = the pitcher's 512 pitch encodings; keys / values = the 2,013 history items + the prior token. 4 heads, width 64; 1 or 2 layers (tuned on 2025).
   Reading: each of the pitcher's pitches asks "how has this batter (or batters like him) done on pitches like me?"
5. **Per-pitch head** (the auxiliary loss): from a query's attended output -> swing, whiff, contact, called-strike logits and xwOBA on contact. Trained on the **actual pitches of the PA** run as extra queries.
6. **PA head:** masked mean over the pitcher's 512 attended outputs + hands + workload -> dense layers with dropout -> correction added to log5.
7. **Loss:** PA MSE + lambda x (binary cross-entropy for the 4 flags + masked MSE for xwOBA on contact). lambda tuned on 2025.

Class notebooks to mimic and cite: 08.0 (training loop, NoisyLinear), 10.1 / 13.1 (classification heads), 11.1 (CNN regression), plus the attention notebook if one exists (to check).

## 2. Variants (all trained 2021-24, compared on 2025 with the phase15 bootstrap)
- **attn_full:** own + neighbour history + prior token. **Primary.**
- **attn_prior_only:** the prior token only (same network, no raw history). This is the "simpler maps version" with the identical architecture, so the difference isolates the value of the raw history.
- **attn_no_neighbours:** own history + prior token (does the neighbour sample help?).
Plus the existing no_maps / full CNN predictions for reference.

## 3. Data assembly (GPU, no per-PA copies)
- **Pitch table:** all map- and shape-eligible pitches 2020-2025 (~4.3M x ~30 values, fp16, ~0.3 GB on the GPU).
- **Own history:** table sorted by (batter, pa_seq), so a batter's last 1,500 pitches before a PA are one contiguous slice: store (start, end) per PA.
- **Pitcher arsenal:** sorted by (pitcher, batter hand, pa_seq): last 512 before the PA, also a slice.
- **Neighbour sample:** from `batter_neighbours_<year>.parquet` (daily, built before that day): the 25 nearest neighbours' window pitches **before the PA's day**; each is a slice in the batter-sorted table, so 512 are drawn on the fly per batch (new draw each epoch = augmentation; fixed seed when predicting).
- **Leakage:** every history pitch has a smaller pa_seq than the PA (own and pitcher) or an earlier day (neighbours); asserted in code.

## 4. Points for approval
1. Neighbour sample drawn **uniformly over the 25 nearest neighbours' pitches**, redrawn each epoch.
2. **Both pitcher hands in the batter's history**, with a same-hand flag, so attention can choose (vs only same-hand pitches, which halves the history for many batters).
3. Movement and release mirrored **batter-relative** (as u is).
4. **Recency** as an input on each history pitch.
5. The three variants in section 2, with attn_prior_only as the "simpler version".
6. Tuning on 2025 (Thomas): lambda, 1 vs 2 layers, lr, epochs; then 5 seeds at the chosen settings.

## 5. Not used any more
The 13-location grid and the shape bins from `phase19a_bin_density.py` are not inputs here (location and shape enter as continuous values). The density results stay in the report as the reason raw history needs shrinkage (the neighbour sample and the prior token).
