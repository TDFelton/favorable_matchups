"""
Phase 10 -- Shrunk batter maps (DATA 442 final project, build step 3)
====================================================================

Design approved by Thomas 2026-11-26: batter_maps_design.md. In short, for every model PA
(2021-2026) and its batter, a map of 8 pitch groups x 29 zones x 3 channels:
    swing rate      = (s + m * P_swing) / (n + m)        per pitch
    whiff rate      = (w + m * P_whiff) / (s + m)        per swing
    damage          = (x + m * P_dmg)   / (c + m)        xwOBA per ball in play
  * n, s, w, c, x = the batter's own pitches / swings / whiffs / balls in play / summed xwOBA in
    the cell over prior season + this season strictly before the PA (pa_seq cutoff, exact)
  * P = prior for the cell: the k nearest-neighbour batters' POOLED counts, smoothed toward the
    league rate with the same m. Neighbours, priors and league rates are rebuilt DAILY from
    data before that day (approved). k in {10, 25, 50} (tuned by Thomas on 2025).
  * neighbours are found on a 72-number profile (8 groups x 3 areas x 3 channels), each value
    shrunk toward the league, standardized; Euclidean distance; self excluded. Candidate
    neighbours need >= MIN_NEIGHBOUR_PITCHES pitches in their window (so a neighbour carries data).
  * m (pseudo-counts) is ESTIMATED from 2021-2024 batter-seasons by method of moments, one value
    per channel x pitch group x area, and used for every cell of that class. Exception (approved
    2026-11-26): damage in the chase ring and waste cells is estimated pooled over the 8 groups,
    because balls in play there are too rare per group (waste: no detectable batter differences,
    so prior only).

Pitches used: map_eligible (phase8 / phase5b rule) with a pitch group.

Outputs: data/model/batter_maps_k<k>_<year>.npy  float16 (n_PA, 8, 29, 3), rows aligned with
             data/model/pa_features_<year>.parquet; channels = swing, whiff, damage
         data/model/batter_neighbours_<year>.parquet  (day, batter, 50 nearest neighbours)
         outputs/phase10/shrinkage_m.csv, map_checks.json
Run with the `nn` env (numpy / pandas only).
"""

import json
import time

import numpy as np
import pandas as pd

from common import ROOT, ZONES, out_dir

MODEL_DIR = ROOT / "data" / "model"
OUT = out_dir("phase10")
GROUPS = ["four_seam", "sinker", "cutter", "slider", "sweeper", "curveball", "changeup", "splitter"]
AREAS = ["zone", "chase", "waste"]
MAP_SEASONS = range(2021, 2027)
M_SEASONS = range(2021, 2025)                    # m is estimated on training seasons only
K_VALUES = [10, 25, 50]
K_MAX = max(K_VALUES)
MIN_NEIGHBOUR_PITCHES = 200
N_GROUPS, N_ZONES = len(GROUPS), len(ZONES)
N_CELLS = N_GROUPS * N_ZONES                     # 232
N, S, W, C, X = range(5)                         # count slots: pitches, swings, whiffs, BIP, xwOBA sum

# cell -> (group, area); zones are ordered Z1..Z9, 16 chase-ring cells, 4 waste cells
ZONE_AREA = np.array([AREAS.index({"Z": "zone", "C": "chase", "W": "waste"}[z[0]]) for z in ZONES])
CELL_GROUP = np.repeat(np.arange(N_GROUPS), N_ZONES)
CELL_AREA = np.tile(ZONE_AREA, N_GROUPS)
AREA_ONEHOT = np.eye(3)[ZONE_AREA]               # (29, 3): sums zones into areas


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_map_pitches(season: int) -> pd.DataFrame:
    """Map-eligible pitches with a pitch group: batter, timing, cell and the 5 counts (+ xwOBA^2)."""
    df = pd.read_parquet(MODEL_DIR / f"pitches_{season}.parquet",
                         columns=["batter", "pa_seq", "actual_date", "pitch_group", "zone29",
                                  "map_eligible", "swing", "whiff", "bip", "xwoba_contact"])
    df = df[df["map_eligible"] & df["pitch_group"].notna()].copy()
    df["batter"] = df["batter"].astype(np.int64)
    df["cell"] = (df["pitch_group"].map({g: i for i, g in enumerate(GROUPS)}).astype(int) * N_ZONES
                  + df["zone29"].map({z: i for i, z in enumerate(ZONES)}).astype(int))
    df["xw"] = df["xwoba_contact"].fillna(0.0)
    df["xw2"] = df["xw"] ** 2
    df["season"] = season
    return df[["batter", "pa_seq", "actual_date", "season", "cell", "swing", "whiff", "bip", "xw",
               "xw2"]]


def stats_matrix(df: pd.DataFrame) -> np.ndarray:
    """(n_pitches, 5) counts per pitch: [1, swing, whiff, bip, xwOBA if bip]."""
    return np.column_stack([np.ones(len(df)), df["swing"], df["whiff"], df["bip"], df["xw"]]
                           ).astype(np.float64)


pitches = {y: load_map_pitches(y) for y in range(2020, 2027)}
print("map pitches loaded:", {y: len(p) for y, p in pitches.items()}, flush=True)


# ---------------------------------------------------------------------------
# Step 1: estimate m by method of moments (batter-season units, 2021-2024)
# ---------------------------------------------------------------------------
def estimate_m() -> pd.DataFrame:
    """One pseudo-count per channel x group x area.

    Rates (beta-binomial): with trials n_i and successes y_i per batter-season,
        S    = sum n_i (p_i - p)^2                (observed spread, weighted)
        tau2 = (S - p(1-p)(B-1)) / (N - sum n_i^2 / N)   (spread of TRUE rates)
        m    = p(1-p) / tau2 - 1
    Damage (normal): sigma2 = pooled within-batter variance of xwOBA on contact,
        tau2 = (sum c_i (xbar_i - xbar)^2 - sigma2 (B-1)) / (N - sum c_i^2 / N),  m = sigma2 / tau2
    If tau2 <= 0 (no detectable real difference between batters), m is capped at 5000.
    """
    frames = [pitches[y] for y in M_SEASONS]
    df = pd.concat(frames, ignore_index=True)
    df["group"] = CELL_GROUP[df["cell"]]
    df["area"] = CELL_AREA[df["cell"]]
    totals = df.groupby(["season", "batter", "group", "area"]).agg(
        n=("swing", "size"), s=("swing", "sum"), w=("whiff", "sum"), c=("bip", "sum"),
        x=("xw", "sum"), x2=("xw2", "sum")).reset_index()

    def rate_m(trials, successes):
        keep = trials > 0
        n_i, y_i = trials[keep].astype(float), successes[keep].astype(float)
        total = n_i.sum()
        p = y_i.sum() / total
        spread = (y_i ** 2 / n_i).sum() - total * p ** 2
        tau2 = (spread - p * (1 - p) * (keep.sum() - 1)) / (total - (n_i ** 2).sum() / total)
        return (p * (1 - p) / tau2 - 1 if tau2 > 0 else 5000.0), p, tau2

    def damage_m(c_i, x_i, x2_i):
        keep = c_i > 0
        c_i, x_i, x2_i = c_i[keep].astype(float), x_i[keep], x2_i[keep]
        total = c_i.sum()
        sigma2 = (x2_i.sum() - (x_i ** 2 / c_i).sum()) / (total - keep.sum())
        mean = x_i.sum() / total
        spread = (x_i ** 2 / c_i).sum() - total * mean ** 2
        tau2 = (spread - sigma2 * (keep.sum() - 1)) / (total - (c_i ** 2).sum() / total)
        return (sigma2 / tau2 if tau2 > 0 else 5000.0), mean, tau2

    # Damage in the chase ring and waste cells: balls in play there are too rare per batter-season
    # (about 1-2 per group) for a per-group estimate, so one m is estimated per AREA, pooled over
    # all 8 groups (approved by Thomas 2026-11-26). Waste comes out with no detectable
    # between-batter difference even pooled -> capped (prior only).
    pooled_damage = {}
    area_totals = totals.groupby(["season", "batter", "area"])[["c", "x", "x2"]].sum().reset_index()
    for a in (1, 2):
        t = area_totals[area_totals.area == a]
        pooled_damage[a] = damage_m(t.c.values, t.x.values, t.x2.values)

    rows = []
    for (g, a), t in totals.groupby(["group", "area"]):
        for channel, (m, mean, tau2) in {"swing": rate_m(t.n.values, t.s.values),
                                         "whiff": rate_m(t.s.values, t.w.values),
                                         "damage": (pooled_damage[a] if a in pooled_damage else
                                                    damage_m(t.c.values, t.x.values, t.x2.values))
                                         }.items():
            rows.append({"channel": channel, "group": GROUPS[g], "area": AREAS[a],
                         "m": float(np.clip(m, 1.0, 5000.0)), "league_mean": mean,
                         "tau2": tau2, "batter_seasons": int((t.n > 0).sum()),
                         "estimate": ("pooled over groups" if channel == "damage" and a in pooled_damage
                                      else "per group")})
    return pd.DataFrame(rows)


m_table = estimate_m()
m_table.to_csv(OUT / "shrinkage_m.csv", index=False)
print("\n=== m (pseudo-counts) ===\n",
      m_table.pivot_table(index=["group"], columns=["channel", "area"], values="m").round(0)
      .reindex(GROUPS).to_string(), flush=True)

# m for every cell, per channel: (3, 232)
M_CELL = np.zeros((3, N_CELLS))
for ci, channel in enumerate(["swing", "whiff", "damage"]):
    lookup = m_table[m_table.channel == channel].set_index(["group", "area"])["m"]
    M_CELL[ci] = [lookup[(GROUPS[g], AREAS[a])] for g, a in zip(CELL_GROUP, CELL_AREA)]
M_COARSE = M_CELL.reshape(3, N_GROUPS, N_ZONES)[:, :, [0, 9, 25]]   # one zone per area -> (3, 8, 3)


# ---------------------------------------------------------------------------
# Shrinkage helpers
# ---------------------------------------------------------------------------
def safe_div(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=np.float64), where=b > 0)


def league_rates(counts):
    """League rates per cell (or coarse cell) from summed counts [..., 5] -> [..., 3]."""
    return np.stack([safe_div(counts[..., S], counts[..., N]),
                     safe_div(counts[..., W], counts[..., S]),
                     safe_div(counts[..., X], counts[..., C])], axis=-1)


def shrink(counts, prior, m):
    """counts [..., 5], prior rates [..., 3], m [3, ...cells] -> shrunk rates [..., 3]."""
    return np.stack([(counts[..., S] + m[0] * prior[..., 0]) / (counts[..., N] + m[0]),
                     (counts[..., W] + m[1] * prior[..., 1]) / (counts[..., S] + m[1]),
                     (counts[..., X] + m[2] * prior[..., 2]) / (counts[..., C] + m[2])], axis=-1)


def coarse(counts):
    """(B, 232, 5) -> (B, 8, 3, 5): sum the 29 zones of each group into 3 areas."""
    b = counts.shape[0]
    return np.einsum("bgzk,za->bgak", counts.reshape(b, N_GROUPS, N_ZONES, 5), AREA_ONEHOT)


def neighbours_and_priors(window, query_rows):
    """Daily step: profiles, k nearest neighbours, and pooled-neighbour priors.

    window: (B, 232, 5) counts of every batter in his window before today.
    query_rows: indices of batters who bat today.
    Returns neighbour indices (n_q, K_MAX) and priors {k: (n_q, 232, 3)}.
    """
    league = window.sum(axis=0)                                       # (232, 5)
    league_cell = league_rates(league)                                # (232, 3)
    win_coarse = coarse(window)                                       # (B, 8, 3, 5)
    league_coarse = league_rates(win_coarse.sum(axis=0))              # (8, 3, 3)
    m_coarse = M_COARSE.transpose(1, 2, 0)                            # (8, 3, 3 channels)
    profile = np.stack([(win_coarse[..., S] + m_coarse[..., 0] * league_coarse[..., 0])
                        / (win_coarse[..., N] + m_coarse[..., 0]),
                        (win_coarse[..., W] + m_coarse[..., 1] * league_coarse[..., 1])
                        / (win_coarse[..., S] + m_coarse[..., 1]),
                        (win_coarse[..., X] + m_coarse[..., 2] * league_coarse[..., 2])
                        / (win_coarse[..., C] + m_coarse[..., 2])], axis=-1).reshape(len(window), -1)

    candidates = np.flatnonzero(window[:, :, N].sum(axis=1) >= MIN_NEIGHBOUR_PITCHES)
    mean, sd = profile[candidates].mean(axis=0), profile[candidates].std(axis=0)
    z = (profile - mean) / np.where(sd > 0, sd, 1.0)
    dist = ((z[query_rows, None, :] - z[None, candidates, :]) ** 2).sum(axis=2)
    dist[candidates[None, :] == np.asarray(query_rows)[:, None]] = np.inf      # never yourself
    nearest = candidates[np.argsort(dist, axis=1, kind="stable")[:, :K_MAX]]   # (n_q, 50)

    pooled = np.cumsum(window[nearest].astype(np.float64), axis=1)            # (n_q, 50, 232, 5)
    priors = {k: shrink(pooled[:, k - 1], np.broadcast_to(league_cell, pooled[:, 0].shape[:-1] + (3,)),
                        M_CELL) for k in K_VALUES}
    return nearest, priors


# ---------------------------------------------------------------------------
# Step 2: maps, season by season
# ---------------------------------------------------------------------------
checks = {"m_capped_classes": int((m_table.m >= 5000).sum())}
for season in MAP_SEASONS:
    start = time.time()
    pas = pd.read_parquet(MODEL_DIR / f"pa_features_{season}.parquet",
                          columns=["batter", "pa_seq", "actual_date"])
    pas["batter"] = pas["batter"].astype(np.int64)
    prev, cur = pitches[season - 1], pitches[season]
    batters = np.union1d(np.union1d(prev.batter.unique(), cur.batter.unique()), pas.batter.unique())
    bidx = {b: i for i, b in enumerate(batters)}

    # Prior-season totals per batter
    prior_season = np.zeros((len(batters), N_CELLS, 5))
    np.add.at(prior_season, (prev.batter.map(bidx).values, prev.cell.values), stats_matrix(prev))

    # --- own counts, exact to the PA: prior season + this season with pa_seq < PA ---
    own = np.zeros((len(pas), N_CELLS, 5), dtype=np.float32)
    cur_sorted = cur.sort_values(["batter", "pa_seq"])
    cur_stats = stats_matrix(cur_sorted)
    cur_groups = cur_sorted.groupby("batter").indices
    for b, rows in pas.groupby("batter").indices.items():
        base = prior_season[bidx[b]]
        if b not in cur_groups:
            own[rows] = base
            continue
        pos = cur_groups[b]
        pa_list, inverse = np.unique(cur_sorted["pa_seq"].values[pos], return_inverse=True)
        increments = np.zeros((len(pa_list), N_CELLS, 5))
        np.add.at(increments, (inverse, cur_sorted["cell"].values[pos]), cur_stats[pos])
        cumulative = np.concatenate([np.zeros((1, N_CELLS, 5)), np.cumsum(increments, axis=0)])
        before = np.searchsorted(pa_list, pas["pa_seq"].values[rows], side="left")
        own[rows] = base + cumulative[before]

    # --- daily neighbours / priors, then the shrunk maps ---
    maps = {k: np.zeros((len(pas), N_GROUPS, N_ZONES, 3), dtype=np.float16) for k in K_VALUES}
    window = prior_season.copy()
    cur_by_day = cur.groupby("actual_date").indices
    pa_by_day = pas.groupby("actual_date").indices
    cur_batter_idx = cur.batter.map(bidx).values
    cur_all_stats = stats_matrix(cur)
    neighbour_rows = []
    for day in sorted(set(cur_by_day) | set(pa_by_day)):
        if day in pa_by_day:
            rows = pa_by_day[day]
            day_batters = np.unique(pas["batter"].values[rows])
            query = np.array([bidx[b] for b in day_batters])
            nearest, priors = neighbours_and_priors(window, query)
            where = {b: i for i, b in enumerate(day_batters)}
            q_of_row = np.array([where[b] for b in pas["batter"].values[rows]])
            for k in K_VALUES:
                shrunk = shrink(own[rows].astype(np.float64), priors[k][q_of_row], M_CELL)
                maps[k][rows] = shrunk.reshape(len(rows), N_GROUPS, N_ZONES, 3)
            neighbour_rows.append(pd.DataFrame({"day": day, "batter": day_batters,
                                                "neighbours": list(batters[nearest])}))
        if day in cur_by_day:                       # today's pitches enter tomorrow's window
            p = cur_by_day[day]
            np.add.at(window, (cur_batter_idx[p], cur.cell.values[p]), cur_all_stats[p])

    for k in K_VALUES:
        np.save(MODEL_DIR / f"batter_maps_k{k}_{season}.npy", maps[k])
    pd.concat(neighbour_rows, ignore_index=True).to_parquet(
        MODEL_DIR / f"batter_neighbours_{season}.parquet", index=False)

    m25 = maps[25].astype(np.float32)
    checks[season] = {"PAs": len(pas), "nan": int(np.isnan(m25).sum()),
                      "swing_range": [float(m25[..., 0].min()), float(m25[..., 0].max())],
                      "whiff_range": [float(m25[..., 1].min()), float(m25[..., 1].max())],
                      "damage_range": [float(m25[..., 2].min()), float(m25[..., 2].max())],
                      "median_own_pitches": float(np.median(own[..., N].sum(axis=1)))}
    print(f"{season}: {len(pas):,} PA maps written ({time.time() - start:.0f}s)", flush=True)
    if season == 2025:
        own_2025, pas_2025, batters_2025 = own, pas, batters
        prior_2025, maps_2025 = prior_season, maps[25]

# ---------------------------------------------------------------------------
# Step 3: brute-force leakage check on 2025 (recompute from scratch, no incremental state)
# ---------------------------------------------------------------------------
rng = np.random.default_rng(442)
sample = rng.choice(len(pas_2025), 40, replace=False)
prev, cur = pitches[2024], pitches[2025]
max_own_diff, max_map_diff = 0.0, 0.0
bidx = {b: i for i, b in enumerate(batters_2025)}
for row in sample:
    batter, pa_seq, day = pas_2025.iloc[row][["batter", "pa_seq", "actual_date"]]
    # Own counts from scratch: prior season + this season's earlier PAs only
    mine = pd.concat([prev[prev.batter == batter], cur[(cur.batter == batter) & (cur.pa_seq < pa_seq)]])
    own_scratch = np.zeros((N_CELLS, 5))
    np.add.at(own_scratch, mine.cell.values, stats_matrix(mine))
    # own counts are stored as float32, so compare relative to the size of the count
    relative = np.abs(own_scratch - own_2025[row]) / np.maximum(np.abs(own_scratch), 1.0)
    max_own_diff = max(max_own_diff, float(relative.max()))
    # Window of every batter from scratch: prior season + this season before today
    before_today = pd.concat([prev, cur[cur.actual_date < day]])
    window = np.zeros((len(batters_2025), N_CELLS, 5))
    np.add.at(window, (before_today.batter.map(bidx).values, before_today.cell.values),
              stats_matrix(before_today))
    _, priors = neighbours_and_priors(window, np.array([bidx[batter]]))
    map_scratch = shrink(own_scratch[None], priors[25], M_CELL).reshape(N_GROUPS, N_ZONES, 3)
    max_map_diff = max(max_map_diff, float(np.abs(map_scratch - maps_2025[row].astype(np.float64)).max()))
checks["leakage_test_2025"] = {"PAs_tested": len(sample),
                               "max_relative_diff_own_counts": max_own_diff,
                               "max_abs_diff_map_k25": max_map_diff,
                               # float32 counts: ~1e-7 relative; float16 maps: ~1e-3 absolute
                               "pass": bool(max_own_diff < 1e-5 and max_map_diff < 2e-3)}
(OUT / "map_checks.json").write_text(json.dumps(checks, indent=2, default=str), encoding="utf-8")
print("\n=== checks ===\n", json.dumps(checks, indent=2, default=str))
