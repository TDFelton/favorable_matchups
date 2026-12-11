"""
Phase 16 -- H4: do teams' reliever choices that agree with the model work out better?
====================================================================================

Pre-registered in analysis_plan.md (rules approved by Thomas 2026-11-26):
  * relief entry  = a 2026 relief outing (pitcher, game, actual date) with >= 1 model PA
  * candidate pool = relievers with a relief appearance for that team in the 14 days before the
    game, minus pitchers who already pitched in this game before the entry; the chosen reliever is
    always included
  * each candidate is scored by the FROZEN 2026 models (phase14: full CNN, 5 seeds, trained
    2021-25) against the batters the chosen reliever actually faced: mean predicted xwOBA
    (lower = better for the pitching team)
  * agree    = the chosen reliever's score is below the pool median (model's top half)
    disagree = above the median; exactly at the median = excluded
  * outcome  = actual xwOBA minus the log5 expectation from the batter's and pitcher's own records
    (phase12, PA-exact), per PA of the chosen reliever. Primary: agree minus disagree, with a
    game-cluster bootstrap CI. (FIP / SIERA secondary measures: separate step.)

To compare candidates fairly, EVERY candidate (chosen or not) is described as of the START of the
game day, from data before that date only: location grid vs the batter's hand, usage and shape
(phase11 formulas), arm angle (phase8 definition), workload (phase6 definitions, earlier
same-day games not counted), and his shrunk xwOBA for log5 (phase12). The batter side is the
PA's own (phase10 maps, k = 25). Standardization uses the 2021-25 training rows, as in phase14.

This uses only 2026 test-year predictions from models frozen before 2026 was seen, so it does
not tune anything. Outputs: outputs/phase16/h4_entries.csv, h4_results.json
Run with the `nn` env.
"""

import json

import numpy as np
import pandas as pd
import torch

from common import ROOT, ZONES, out_dir, zone_grid_index
from matchup_model import WORKLOAD, assemble, build_model, device, load_season

MODEL_DIR = ROOT / "data" / "model"
OUT = out_dir("phase16")
SEASON, PREV, POOL_DAYS, K = 2026, 2025, 14, 25
GROUPS = ["four_seam", "sinker", "cutter", "slider", "sweeper", "curveball", "changeup", "splitter"]
SHAPE_RAW = ["release_speed", "release_spin_rate", "spin_axis", "pfx_x", "pfx_z", "release_pos_x",
             "release_pos_z", "release_extension"]
SHAPE = ["release_speed", "release_spin_rate", "spin_axis_sin", "spin_axis_cos", "pfx_x", "pfx_z",
         "release_pos_x", "release_pos_z", "release_extension"]
N_G, N_Z = len(GROUPS), len(ZONES)
GRID_ZONE, WASTE_ZONE = zone_grid_index()
ZONE_AREA = np.array([{"Z": "zone", "C": "chase", "W": "waste"}[z[0]] for z in ZONES])
SEEDS = [1, 2, 3, 4, 5]
# Plain-integer lookups (pandas 3 string columns would otherwise map to Arrow arrays)
GROUP_ID = {g: i for i, g in enumerate(GROUPS)}
ZONE_ID = {z: i for i, z in enumerate(ZONES)}

# ---------------------------------------------------------------------------
# 1. Relief entries, teams and candidate pools
# ---------------------------------------------------------------------------
pa = pd.read_parquet(MODEL_DIR / f"pa_features_{SEASON}.parquet",
                     columns=["batter", "pitcher", "game_pk", "actual_date", "pa_seq", "stand", "target",
                              "relief"]).reset_index().rename(columns={"index": "row"})
base = pd.read_parquet(MODEL_DIR / f"pa_baselines_{SEASON}.parquet")
pa["log5"], pa["batter_xwoba"] = base["log5"].values, base["batter_xwoba"].values
outings = pd.read_parquet(ROOT / "data" / "interim" / "outings.parquet",
                          columns=["pitcher", "game_pk", "game_date", "side", "relief", "season", "pitches"]
                          + [c for c in WORKLOAD if c != "first_outing_of_season"])
outings = outings.rename(columns={"game_date": "actual_date"})
teams = pd.read_parquet(ROOT / "data" / "raw" / f"statcast_{SEASON}.parquet",
                        columns=["game_pk", "home_team", "away_team"]).drop_duplicates("game_pk")
o26 = outings[outings.season == SEASON].merge(teams, on="game_pk")
o26["team"] = np.where(o26.side == "Top", o26.home_team, o26.away_team)   # Top: home team pitches

# First PA of each pitcher in each game (to know who already pitched before an entry)
pitch_order = pd.read_parquet(MODEL_DIR / f"pitches_{SEASON}.parquet", columns=["pitcher", "game_pk", "pa_seq"])
first_seq = pitch_order.groupby(["pitcher", "game_pk"])["pa_seq"].min().rename("first_seq").reset_index()
o26 = o26.merge(first_seq, on=["pitcher", "game_pk"], how="left")

relief_pa = pa[pa.relief].merge(o26[o26.relief][["pitcher", "game_pk", "actual_date", "team", "first_seq"]],
                                on=["pitcher", "game_pk", "actual_date"])
entries = relief_pa.groupby(["pitcher", "game_pk", "actual_date"]).agg(
    team=("team", "first"), first_seq=("first_seq", "first"), rows=("row", list)).reset_index()
print(f"{len(entries):,} relief entries with model PAs in {SEASON}", flush=True)

relief_out = o26[o26.relief][["pitcher", "team", "actual_date"]]
pools = []
for e in entries.itertuples():
    recent = relief_out[(relief_out.team == e.team)
                        & (relief_out.actual_date >= e.actual_date - pd.Timedelta(days=POOL_DAYS))
                        & (relief_out.actual_date < e.actual_date)]
    already = o26[(o26.game_pk == e.game_pk) & (o26.team == e.team) & (o26.first_seq < e.first_seq)].pitcher
    pool = set(recent.pitcher) - set(already)
    pool.add(e.pitcher)
    pools.append(sorted(pool))
entries["pool"] = pools
entries["pool_size"] = entries["pool"].str.len()
entries = entries[entries.pool_size >= 2].reset_index(drop=True)
print(f"entries with a pool of >= 2: {len(entries):,}; median pool size {entries.pool_size.median():.0f}", flush=True)

# ---------------------------------------------------------------------------
# 2. Every candidate's state at the start of the game day (data before that date only)
# ---------------------------------------------------------------------------
def load_pitches(season):
    df = pd.read_parquet(MODEL_DIR / f"pitches_{season}.parquet",
                         columns=["pitcher", "actual_date", "stand", "p_throws", "pitch_group", "zone29",
                                  "map_eligible", "shape_eligible", "arm_angle"] + SHAPE_RAW)
    return df


p_prev, p_cur = load_pitches(PREV), load_pitches(SEASON)
hand_of = pd.concat([p_prev, p_cur]).groupby("pitcher")["p_throws"].agg(lambda s: s.mode().iloc[0])

# League references from the prior season (as in phase11)
loc_prev = p_prev[p_prev.map_eligible & p_prev.pitch_group.notna()]
lc = np.zeros((2, N_G, N_Z))
np.add.at(lc, ((loc_prev.stand == "R").to_numpy(dtype=int), loc_prev.pitch_group.map(GROUP_ID).to_numpy(dtype=int),
               loc_prev.zone29.map(ZONE_ID).to_numpy(dtype=int)), 1)
league_share = lc / np.maximum(lc.sum(axis=2, keepdims=True), 1)
league_usage_hand = lc.sum(axis=2) / lc.sum(axis=(1, 2))[:, None]
shp_prev = p_prev[p_prev.shape_eligible & p_prev.pitch_group.notna()].dropna(subset=SHAPE_RAW)
league_usage = np.bincount(shp_prev.pitch_group.map(GROUP_ID).to_numpy(dtype=int), minlength=N_G) / len(shp_prev)
ang = np.deg2rad(shp_prev.spin_axis)
league_shape = (shp_prev.assign(spin_axis_sin=np.sin(ang), spin_axis_cos=np.cos(ang))
                .groupby(shp_prev.pitch_group.map(GROUP_ID).to_numpy(dtype=int))[SHAPE].mean().reindex(range(N_G)).values)
m_loc = pd.read_csv(ROOT / "outputs" / "phase11" / "location_m.csv").set_index(["group", "area"])["m"]
M_GZ = np.array([[m_loc[(g, ZONE_AREA[z])] for z in range(N_Z)] for g in GROUPS])
m_pitcher = json.loads((ROOT / "outputs" / "phase12" / "baseline_m.json").read_text())["m_pitcher"]
pa_prev = pd.read_parquet(MODEL_DIR / f"pa_features_{PREV}.parquet", columns=["pitcher", "target"])
league_mean = float(pa_prev.target.mean())


prev_by_p = dict(tuple(p_prev.groupby("pitcher")))
cur_by_p = dict(tuple(p_cur.groupby("pitcher")))
pa_cur_by_p = dict(tuple(pa[["pitcher", "actual_date", "target"]].groupby("pitcher")))
pa_prev_by_p = dict(tuple(pa_prev.groupby("pitcher")))
out_by_p = dict(tuple(outings.groupby("pitcher")))
EMPTY = p_cur.iloc[:0]


def candidate_state(pitcher, day):
    """Pitcher-side inputs at the start of `day` (both batter hands)."""
    w = pd.concat([prev_by_p.get(pitcher, EMPTY),
                   cur_by_p.get(pitcher, EMPTY).loc[lambda d: d.actual_date < day]])
    loc = w[w.map_eligible & w.pitch_group.notna()]
    counts = np.zeros((2, N_G, N_Z))
    np.add.at(counts, ((loc.stand == "R").to_numpy(dtype=int), loc.pitch_group.map(GROUP_ID).to_numpy(dtype=int),
                       loc.zone29.map(ZONE_ID).to_numpy(dtype=int)), 1)
    shp = w[w.shape_eligible & w.pitch_group.notna()].dropna(subset=SHAPE_RAW)
    g = shp.pitch_group.map(GROUP_ID).to_numpy(dtype=int)
    n_shape = np.bincount(g, minlength=N_G).astype(float)
    a = np.deg2rad(shp.spin_axis.to_numpy(dtype=float))
    raw = shp[SHAPE_RAW].to_numpy(dtype=float)
    x = np.column_stack([raw[:, 0], raw[:, 1], np.sin(a), np.cos(a), raw[:, 3:]])
    sums = np.zeros((N_G, len(SHAPE)))
    np.add.at(sums, g, x)
    usage = n_shape / n_shape.sum() if n_shape.sum() > 0 else league_usage
    shape = np.where(n_shape[:, None] > 0, sums / np.maximum(n_shape, 1)[:, None], league_shape)
    arm = w.arm_angle.dropna()
    grids = {}
    for hand in (0, 1):
        vs = counts[hand]
        n_group = vs.sum(axis=1)
        usage_hand = n_group / n_group.sum() if n_group.sum() > 0 else league_usage_hand[hand]
        share = (vs + M_GZ * league_share[hand]) / (n_group[:, None] + M_GZ)
        share = share / np.maximum(share.sum(axis=1, keepdims=True), 1e-12)
        value = usage_hand[:, None] * share
        grids[hand] = (value[:, GRID_ZONE], value[:, WASTE_ZONE])
    # Shrunk xwOBA for log5 (phase12): prior season + this season before the day
    t = pd.concat([pa_prev_by_p.get(pitcher, pa_prev.iloc[:0]).target,
                   pa_cur_by_p.get(pitcher, pa.iloc[:0][["pitcher", "actual_date", "target"]])
                   .loc[lambda d: d.actual_date < day].target])
    xwoba = (t.sum() + m_pitcher * league_mean) / (len(t) + m_pitcher)
    # Workload before the day (phase6 windows; earlier same-day games not counted here)
    o = out_by_p.get(pitcher, outings.iloc[:0])
    o_before = o[o.actual_date < day]
    workload = []
    for n in [1, 2, 3, 5, 7]:
        recent = o_before[o_before.actual_date >= day - pd.Timedelta(days=n)]
        workload.append(recent.pitches.sum())
    for n in [1, 2, 3, 5, 7]:
        workload.append(int((o_before.actual_date >= day - pd.Timedelta(days=n)).sum()))
    this_season = o_before[o_before.season == SEASON]
    first = len(this_season) == 0
    days_since = 30 if first else min((day - this_season.actual_date.max()).days, 30)
    workload += [days_since, float(first)]
    return {"grids": grids, "usage": usage, "shape": shape,
            "arm": float(arm.mean()) if len(arm) else np.nan, "xwoba": xwoba,
            "workload": np.array(workload, dtype=np.float32), "hand_R": float(hand_of.get(pitcher, "R") == "R")}


pairs = sorted({(c, e.actual_date) for e in entries.itertuples() for c in e.pool})
print(f"computing {len(pairs):,} candidate-day states", flush=True)
states = {}
for i, (c, day) in enumerate(pairs):
    states[(c, day)] = candidate_state(c, day)
    if (i + 1) % 10000 == 0:
        print(f"  {i + 1:,}/{len(pairs):,}", flush=True)

# ---------------------------------------------------------------------------
# 3. Model inputs for every (entry, candidate, batter PA) and predictions
# ---------------------------------------------------------------------------
maps = np.load(MODEL_DIR / f"batter_maps_k{K}_{SEASON}.npy")
n_rows = sum(len(e.rows) * len(e.pool) for e in entries.itertuples())
grid = np.zeros((n_rows, 32, 5, 5), np.float32)
waste = np.zeros((n_rows, 128), np.float32)
arsenal = np.zeros((n_rows, 81), np.float32)
context = np.zeros((n_rows, 15), np.float32)
offset = np.zeros(n_rows, np.float32)
index = []                                          # (entry, candidate, pa row)
r = 0
for ei, e in enumerate(entries.itertuples()):
    for c in e.pool:
        s = states[(c, e.actual_date)]
        if np.isnan(s["arm"]):
            continue
        for row in e.rows:
            stand_R = int(pa.at[row, "stand"] == "R")
            bmap = maps[row].astype(np.float32)                                     # (8, 29, 3)
            grid[r, :24] = bmap[:, GRID_ZONE, :].transpose(0, 3, 1, 2).reshape(24, 5, 5)
            grid[r, 24:] = s["grids"][stand_R][0]
            waste[r, :96] = bmap[:, WASTE_ZONE, :].reshape(-1)
            waste[r, 96:] = s["grids"][stand_R][1].reshape(-1)
            arsenal[r] = np.concatenate([s["usage"], s["shape"].reshape(-1), [s["arm"]]])
            context[r] = np.concatenate([[s["hand_R"], stand_R, float(s["hand_R"] == stand_R)], s["workload"]])
            b, p_, l = pa.at[row, "batter_xwoba"], s["xwoba"], league_mean
            odds = (b * p_ / l) / ((1 - b) * (1 - p_) / (1 - l))
            offset[r] = odds / (1 + odds)
            index.append((ei, c, row))
            r += 1
grid, waste, arsenal, context, offset = grid[:r], waste[:r], arsenal[:r], context[:r], offset[:r]
index = pd.DataFrame(index, columns=["entry", "candidate", "row"])
print(f"{r:,} candidate x batter rows", flush=True)

# Standardization with the 2021-25 training rows (as in phase14)
train_np = assemble([load_season(y, K) for y in range(2021, 2026)], "full", True)
for key, arr, axes in [("grid", grid, (0, 2, 3)), ("waste", waste, (0,)), ("arsenal", arsenal, (0,)),
                       ("context", context, (0,))]:
    mean = train_np[key].mean(axis=axes, keepdims=True)
    sd = train_np[key].std(axis=axes, keepdims=True)
    arr -= mean[0] if key != "grid" else mean[0]
    arr /= np.where(sd > 0, sd, 1.0)[0]
template = {k: train_np[k][:2] for k in ["grid", "waste", "arsenal", "context"]}
del train_np

preds = np.zeros(r)
with torch.no_grad():
    for seed in SEEDS:
        model = build_model(template, 0.5, True).to(device)
        model.load_state_dict(torch.load(ROOT / "models" / "final_test2026" / f"full_seed{seed}.pt"))
        model.eval()
        out = []
        for i in range(0, r, 16384):
            sl = slice(i, i + 16384)
            out.append(model(*(torch.tensor(a[sl], device=device) for a in (grid, waste, arsenal, context))).cpu().numpy())
        preds += (np.concatenate(out) + offset) / len(SEEDS)
index["pred"] = preds

# Sanity check: the chosen reliever's day-start prediction vs his PA-exact phase14 prediction
exact = np.mean([np.load(ROOT / "outputs" / "phase14" / "test2026" / f"pred_full_seed{s}.npy") for s in SEEDS], axis=0)
chosen_rows = index[index.candidate == entries.loc[index.entry, "pitcher"].values]
corr = float(np.corrcoef(chosen_rows.pred, exact[chosen_rows.row])[0, 1])

# ---------------------------------------------------------------------------
# 4. Agree / disagree and the outcome
# ---------------------------------------------------------------------------
score = index.groupby(["entry", "candidate"])["pred"].mean().rename("score").reset_index()
med = score.groupby("entry")["score"].median().rename("pool_median")
chosen_score = score[score.candidate == entries.loc[score.entry, "pitcher"].values].set_index("entry")["score"]
entries["chosen_score"] = chosen_score
entries["pool_median"] = med
entries["scored_pool"] = score.groupby("entry").size()
entries["label"] = np.select([entries.chosen_score < entries.pool_median, entries.chosen_score > entries.pool_median],
                             ["agree", "disagree"], "median")
entries.loc[entries.scored_pool < 2, "label"] = "too_small"
entries.loc[entries.chosen_score.isna(), "label"] = "unscored"      # chosen reliever had no arm angle yet

rows = entries.explode("rows").rename(columns={"rows": "row"})
rows["row"] = rows["row"].astype(int)
rows["residual"] = pa.loc[rows.row, "target"].values - pa.loc[rows.row, "log5"].values
rows["game_pk"] = rows["game_pk"].astype(np.int64)
use = rows[rows.label.isin(["agree", "disagree"])]
agree = use.label.eq("agree").to_numpy()
res = use.residual.to_numpy()
games, gidx = np.unique(use.game_pk.to_numpy(), return_inverse=True)
sa = np.bincount(gidx, res * agree, minlength=len(games)); na = np.bincount(gidx, agree, minlength=len(games))
sd_ = np.bincount(gidx, res * ~agree, minlength=len(games)); nd = np.bincount(gidx, ~agree, minlength=len(games))
rng = np.random.default_rng(442)
draws = []
for _ in range(1000):
    s = rng.integers(0, len(games), len(games))
    draws.append(sd_[s].sum() / nd[s].sum() - sa[s].sum() / na[s].sum())
point = res[~agree].mean() - res[agree].mean()
results = {
    "entries": int(len(entries)), "agree_entries": int((entries.label == "agree").sum()),
    "disagree_entries": int((entries.label == "disagree").sum()),
    "excluded": entries.label.value_counts().drop(["agree", "disagree"], errors="ignore").to_dict(),
    "agree_PAs": int(agree.sum()), "disagree_PAs": int((~agree).sum()),
    "mean_residual_agree": float(res[agree].mean()), "mean_residual_disagree": float(res[~agree].mean()),
    "advantage_of_agreeing_xwoba_per_PA": float(point),
    "ci_95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
    "sanity_corr_dayStart_vs_PAexact_chosen": corr,
    "median_pool_size": float(entries.scored_pool.median()),
}
entries.drop(columns=["rows", "pool"]).to_csv(OUT / "h4_entries.csv", index=False)
(OUT / "h4_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results, indent=2))
