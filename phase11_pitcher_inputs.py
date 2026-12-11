"""
Phase 11 -- Pitcher-side inputs for the matchup CNN (DATA 442 final project, build step 4)
=========================================================================================

Design approved by Thomas 2026-11-26 (matchup_cnn_design.md, sections 2-3). For every model PA
(2021-2026), from the pitcher's pitches over prior season + this season strictly before the PA
(pa_seq cutoff, exact):

  * location grid vs THE CURRENT BATTER'S HAND: for each pitch group g and zone z, the share of
    all his pitches (vs batters of that hand) that are group g landing in z:
        value[g, z] = usage[g | hand] * location share[z | g, hand]
        location share = (his count in z + m * league share) / (his group-g pitches + m)
    League shares (per hand x group x zone) come from the PRIOR season, so they never use later
    data. m is estimated by method of moments on 2021-2024 pitcher-seasons, per group x area
    (zone / chase / waste), exactly like the batter maps, and applied to every zone of the area.
    Coordinates are batter-relative (mirrored for LHB), matching the batter maps.
  * arsenal: overall usage share per group (8) and average shape per group (8 x 9: velocity,
    spin rate, sin/cos spin axis, pfx_x, pfx_z, release x/z, extension). A group he has not
    thrown gets the prior-season league average shape (usage 0 tells the network to ignore it).

Pitches: location uses map_eligible pitches with a pitch group; usage and shape use
shape_eligible pitches with a group and all 8 raw shape values present.

Output: data/model/pitcher_inputs_<year>.npz, rows aligned with pa_features_<year>.parquet:
    grid (n, 8, 5, 5) float16, waste (n, 8, 4) float16, usage (n, 8), shape (n, 8, 9) float32,
    window_pitches (n,)   -- plus outputs/phase11/location_m.csv, pitcher_checks.json
Run with the `nn` env.
"""

import json
import time

import numpy as np
import pandas as pd

from common import ROOT, ZONES, out_dir, zone_grid_index

MODEL_DIR = ROOT / "data" / "model"
OUT = out_dir("phase11")
GROUPS = ["four_seam", "sinker", "cutter", "slider", "sweeper", "curveball", "changeup", "splitter"]
SEASONS = range(2021, 2027)
M_SEASONS = range(2021, 2025)
N_G, N_Z = len(GROUPS), len(ZONES)
HANDS = ["L", "R"]                                   # batter stand
SHAPE_RAW = ["release_speed", "release_spin_rate", "spin_axis", "pfx_x", "pfx_z",
             "release_pos_x", "release_pos_z", "release_extension"]
SHAPE = ["release_speed", "release_spin_rate", "spin_axis_sin", "spin_axis_cos", "pfx_x", "pfx_z",
         "release_pos_x", "release_pos_z", "release_extension"]
ZONE_AREA = np.array([{"Z": 0, "C": 1, "W": 2}[z[0]] for z in ZONES])
GRID_ZONE, WASTE_ZONE = zone_grid_index()


def load(season: int):
    """Location pitches and shape pitches of one season."""
    df = pd.read_parquet(MODEL_DIR / f"pitches_{season}.parquet",
                         columns=["pitcher", "pa_seq", "stand", "pitch_group", "zone29", "map_eligible",
                                  "shape_eligible"] + SHAPE_RAW)
    df = df[df["pitch_group"].notna()].copy()
    df["pitcher"] = df["pitcher"].astype(np.int64)
    df["g"] = df["pitch_group"].map({g: i for i, g in enumerate(GROUPS)}).astype(int)

    loc = df[df["map_eligible"]].copy()
    loc["h"] = (loc["stand"] == "R").astype(int)
    loc["z"] = loc["zone29"].map({z: i for i, z in enumerate(ZONES)}).astype(int)

    shp = df[df["shape_eligible"]].dropna(subset=SHAPE_RAW).copy()
    angle = np.deg2rad(shp["spin_axis"])
    shp["spin_axis_sin"], shp["spin_axis_cos"] = np.sin(angle), np.cos(angle)
    return loc[["pitcher", "pa_seq", "h", "g", "z"]], shp[["pitcher", "pa_seq", "g"] + SHAPE]


data = {y: load(y) for y in range(2020, 2027)}
print("loaded:", {y: (len(l), len(s)) for y, (l, s) in data.items()}, flush=True)


# ---------------------------------------------------------------------------
# m for location shares: method of moments per group x area (pitcher-seasons 2021-2024)
# ---------------------------------------------------------------------------
def rate_m(trials, successes):
    keep = trials > 0
    n_i, y_i = trials[keep].astype(float), successes[keep].astype(float)
    total = n_i.sum()
    p = y_i.sum() / total
    spread = (y_i ** 2 / n_i).sum() - total * p ** 2
    tau2 = (spread - p * (1 - p) * (keep.sum() - 1)) / (total - (n_i ** 2).sum() / total)
    return float(np.clip(p * (1 - p) / tau2 - 1, 1, 5000)) if tau2 > 0 else 5000.0


m_rows = []
loc_train = pd.concat([data[y][0].assign(season=y) for y in M_SEASONS])
loc_train["area"] = ZONE_AREA[loc_train["z"]]
per_group = loc_train.groupby(["season", "pitcher", "g"]).size().rename("n")
for a in range(3):
    in_area = loc_train[loc_train.area == a].groupby(["season", "pitcher", "g"]).size().rename("y")
    t = pd.concat([per_group, in_area], axis=1).fillna(0).reset_index()
    for g in range(N_G):
        tg = t[t.g == g]
        m_rows.append({"group": GROUPS[g], "area": ["zone", "chase", "waste"][a],
                       "m": rate_m(tg.n.values, tg.y.values), "pitcher_seasons": len(tg)})
m_loc = pd.DataFrame(m_rows)
m_loc.to_csv(OUT / "location_m.csv", index=False)
print("\n=== location m ===\n", m_loc.pivot(index="group", columns="area", values="m")
      .reindex(GROUPS).round(0).to_string(), flush=True)
M_GZ = np.array([[m_loc.set_index(["group", "area"]).loc[(GROUPS[g], ["zone", "chase", "waste"][ZONE_AREA[z]]), "m"]
                  for z in range(N_Z)] for g in range(N_G)])          # (8, 29)


# ---------------------------------------------------------------------------
# Per-PA inputs
# ---------------------------------------------------------------------------
def counts_by_pa(loc, shp):
    """Per pitcher: sorted PA list and cumulative counts after each PA (exclusive lookup later)."""
    out = {}
    loc_groups = loc.groupby("pitcher").indices
    shp_groups = shp.groupby("pitcher").indices
    loc_pa, loc_h, loc_g, loc_z = (loc[c].values for c in ["pa_seq", "h", "g", "z"])
    shp_pa, shp_g, shp_x = shp["pa_seq"].values, shp["g"].values, shp[SHAPE].values
    for p in set(loc_groups) | set(shp_groups):
        li = loc_groups.get(p, np.array([], dtype=int))
        si = shp_groups.get(p, np.array([], dtype=int))
        pa_list = np.unique(np.concatenate([loc_pa[li], shp_pa[si]]))
        loc_inc = np.zeros((len(pa_list), 2, N_G, N_Z))
        np.add.at(loc_inc, (np.searchsorted(pa_list, loc_pa[li]), loc_h[li], loc_g[li], loc_z[li]), 1)
        n_inc = np.zeros((len(pa_list), N_G))
        sum_inc = np.zeros((len(pa_list), N_G, len(SHAPE)))
        rows = np.searchsorted(pa_list, shp_pa[si])
        np.add.at(n_inc, (rows, shp_g[si]), 1)
        np.add.at(sum_inc, (rows, shp_g[si]), shp_x[si])
        cum = lambda a: np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)])
        out[p] = (pa_list, cum(loc_inc), cum(n_inc), cum(sum_inc))
    return out


def season_totals(loc, shp):
    """Per pitcher full-season totals (used as the prior-season part of the window)."""
    tot = {}
    for p, idx in loc.groupby("pitcher").indices.items():
        a = np.zeros((2, N_G, N_Z))
        np.add.at(a, (loc["h"].values[idx], loc["g"].values[idx], loc["z"].values[idx]), 1)
        tot.setdefault(p, [np.zeros((2, N_G, N_Z)), np.zeros(N_G), np.zeros((N_G, len(SHAPE)))])[0] += a
    for p, idx in shp.groupby("pitcher").indices.items():
        entry = tot.setdefault(p, [np.zeros((2, N_G, N_Z)), np.zeros(N_G), np.zeros((N_G, len(SHAPE)))])
        np.add.at(entry[1], shp["g"].values[idx], 1)
        np.add.at(entry[2], shp["g"].values[idx], shp[SHAPE].values[idx])
    return tot


def build_inputs(loc_counts, n_shape, sum_shape, hand, league_share, league_usage_hand,
                 league_usage, league_shape):
    """One PA's inputs from the pitcher's window counts (see the docstring formulas)."""
    vs_hand = loc_counts[hand]                                   # (8, 29)
    n_group = vs_hand.sum(axis=1)                                # (8,)
    total = n_group.sum()
    usage_hand = n_group / total if total > 0 else league_usage_hand[hand]
    share = (vs_hand + M_GZ * league_share[hand]) / (n_group[:, None] + M_GZ)
    # m differs by area (zone / chase / waste), so the shrunk shares of a group no longer add up
    # to exactly 1: rescale them so each group's location distribution sums to 1
    share = share / np.maximum(share.sum(axis=1, keepdims=True), 1e-12)
    value = usage_hand[:, None] * share                          # (8, 29)
    usage = n_shape / n_shape.sum() if n_shape.sum() > 0 else league_usage
    shape = np.where(n_shape[:, None] > 0, sum_shape / np.maximum(n_shape, 1)[:, None], league_shape)
    return value[:, GRID_ZONE], value[:, WASTE_ZONE], usage, shape, total


checks = {}
for season in SEASONS:
    start = time.time()
    pas = pd.read_parquet(MODEL_DIR / f"pa_features_{season}.parquet",
                          columns=["pitcher", "pa_seq", "stand"])
    pas["pitcher"] = pas["pitcher"].astype(np.int64)
    loc_prev, shp_prev = data[season - 1]
    loc_cur, shp_cur = data[season]

    # Prior-season league references (never later data)
    lc = np.zeros((2, N_G, N_Z))
    np.add.at(lc, (loc_prev.h.values, loc_prev.g.values, loc_prev.z.values), 1)
    league_share = lc / np.maximum(lc.sum(axis=2, keepdims=True), 1)
    league_usage_hand = lc.sum(axis=2) / lc.sum(axis=(1, 2))[:, None]
    league_usage = np.bincount(shp_prev.g.values, minlength=N_G) / len(shp_prev)
    league_shape = shp_prev.groupby("g")[SHAPE].mean().reindex(range(N_G)).values

    prior_tot = season_totals(loc_prev, shp_prev)
    cur = counts_by_pa(loc_cur, shp_cur)
    zero = [np.zeros((2, N_G, N_Z)), np.zeros(N_G), np.zeros((N_G, len(SHAPE)))]

    n = len(pas)
    grid = np.zeros((n, N_G, 5, 5), dtype=np.float16)
    waste = np.zeros((n, N_G, 4), dtype=np.float16)
    usage = np.zeros((n, N_G), dtype=np.float32)
    shape = np.zeros((n, N_G, len(SHAPE)), dtype=np.float32)
    window_pitches = np.zeros(n, dtype=np.int32)
    hands = (pas["stand"].values == "R").astype(int)
    for p, rows in pas.groupby("pitcher").indices.items():
        base = prior_tot.get(p, zero)
        if p in cur:
            pa_list, c_loc, c_n, c_sum = cur[p]
            before = np.searchsorted(pa_list, pas["pa_seq"].values[rows], side="left")
        for j, row in enumerate(rows):
            if p in cur:
                b = before[j]
                loc_counts, n_s, s_s = base[0] + c_loc[b], base[1] + c_n[b], base[2] + c_sum[b]
            else:
                loc_counts, n_s, s_s = base
            g_, w_, u_, sh_, tot = build_inputs(loc_counts, n_s, s_s, hands[row], league_share,
                                                league_usage_hand, league_usage, league_shape)
            grid[row], waste[row], usage[row], shape[row] = g_, w_, u_, sh_
            window_pitches[row] = tot
    np.savez(MODEL_DIR / f"pitcher_inputs_{season}.npz", grid=grid, waste=waste, usage=usage,
             shape=shape, window_pitches=window_pitches)
    checks[season] = {"PAs": n, "nan": int(np.isnan(grid.astype(np.float32)).sum()
                                           + np.isnan(shape).sum()),
                      "grid_plus_waste_sums_to_1_max_err":
                          float(np.abs(grid.astype(np.float32).sum(axis=(1, 2, 3))
                                       + waste.astype(np.float32).sum(axis=(1, 2)) - 1).max()),
                      "PAs_with_no_window_pitches_vs_hand": int((window_pitches == 0).sum()),
                      "median_window_pitches_vs_hand": float(np.median(window_pitches))}
    print(f"{season}: {n:,} PAs ({time.time() - start:.0f}s) {checks[season]}", flush=True)
    if season == 2025:
        saved_2025 = (pas, grid, usage, shape, league_share, league_usage_hand, league_usage,
                      league_shape)

# ---------------------------------------------------------------------------
# Brute-force leakage check on 2025: recompute 30 PAs from the raw pitch rows
# ---------------------------------------------------------------------------
pas, grid, usage, shape, ls, luh, lu, lsh = saved_2025
loc_prev, shp_prev = data[2024]
loc_cur, shp_cur = data[2025]
rng = np.random.default_rng(442)
worst = 0.0
for row in rng.choice(len(pas), 30, replace=False):
    p, q, hand = pas.pitcher.iloc[row], pas.pa_seq.iloc[row], int(pas.stand.iloc[row] == "R")
    lw = pd.concat([loc_prev[loc_prev.pitcher == p], loc_cur[(loc_cur.pitcher == p) & (loc_cur.pa_seq < q)]])
    sw = pd.concat([shp_prev[shp_prev.pitcher == p], shp_cur[(shp_cur.pitcher == p) & (shp_cur.pa_seq < q)]])
    lcnt = np.zeros((2, N_G, N_Z))
    np.add.at(lcnt, (lw.h.values, lw.g.values, lw.z.values), 1)
    n_s = np.bincount(sw.g.values, minlength=N_G).astype(float)
    s_s = np.zeros((N_G, len(SHAPE)))
    np.add.at(s_s, sw.g.values, sw[SHAPE].values)
    g_, _, u_, sh_, _ = build_inputs(lcnt, n_s, s_s, hand, ls, luh, lu, lsh)
    worst = max(worst, float(np.abs(g_ - grid[row].astype(np.float64)).max()),
                float(np.abs(u_ - usage[row]).max()),
                float((np.abs(sh_ - shape[row]) / np.maximum(np.abs(sh_), 1)).max()))
checks["leakage_test_2025"] = {"PAs_tested": 30, "max_diff": worst, "pass": bool(worst < 2e-3)}
(OUT / "pitcher_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
print("\n=== leakage test ===\n", checks["leakage_test_2025"])
