"""
Phase 20 -- H4 with the attention model (Thomas, 2026-11-27; EXPLORATORY, 2026)
===============================================================================

Same question and rules as phase16_h4.py (pre-registered for the CNN): do teams' reliever choices
that AGREE with the model (chosen reliever in the model's top half of the available pool) beat the
chosen pitchers' own expectations, and do DISAGREE choices fall short? Only the scoring model changes:
the selected attention model of run_attention_pipeline.py (trained 2021-25, 5 seeds).

Copied from phase16_h4.py unchanged: relief entries, the 14-day candidate pools, candidates
without an arm angle skipped (so the pools match the CNN's H4; asserted), each candidate's
start-of-day shrunk xwOBA for log5 and his start-of-day workload, agree / disagree at the pool
median, outcome = actual xwOBA - log5 per PA, game-cluster bootstrap.
New: a candidate's ARSENAL is his last <= 512 pitches to batters of this hand BEFORE THE GAME DAY
(the attention model's pitcher input); the batter side is the PA's own (history slices, prior
token), exactly as in training.

Sanity check (also the --check mode, which stops before any H4 outcome is looked at): for the chosen
relievers, day-start prediction vs the PA-exact prediction of the same model (correlation ~1).
Secondary measures (K rate, FIP, RA9): run `phase16b_h4_secondary.py --dir phase20` afterwards.

  python phase20_h4_attention.py                    # selected model (outputs/phase19/selection.json)
  python phase20_h4_attention.py --check --weights outputs/phase19/tune/X.pt --variant V --layers 1

--rank matchup (Thomas, 2026-12-01): rank candidates by MATCHUP ADVANTAGE, not by predicted xwOBA, so a
reliever is not favoured just for being good or in form. advantage(c, b) = the model's correction
over log5 for candidate c vs batter b, minus c's average correction vs a PANEL of typical batters of
b's hand (the --panel most frequent batters of that hand in the prior season, each described as of
his last PA before the game day). Pitcher quality and form cancel (c is compared with himself); the
batter's level is the same for every candidate. Lower = better for the pitcher. Outputs: phase20c.

Outputs: outputs/phase20/h4_entries.csv, h4_results.json (phase20c for --rank matchup)
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch

from attention_model import WORKLOAD, AttnData, PitchHistoryAttention, device
from common import position_players, ROOT, out_dir

ap = argparse.ArgumentParser()
ap.add_argument("--check", action="store_true")
ap.add_argument("--weights", nargs="+")
ap.add_argument("--variant")
ap.add_argument("--layers", type=int, default=1)
ap.add_argument("--rank", choices=["pred", "matchup"], default="pred")
ap.add_argument("--panel", type=int, default=50)
# same: panel of the batter's hand (platoon removed); both: panel/2 RHB + panel/2 LHB, so the
# pitcher's platoon edge stays in the score (Thomas, 2026-12-02: "(a) yes absolutely")
ap.add_argument("--panel-hands", choices=["same", "both"], default="same")
# Decision-quality evaluation on the VALIDATION season (Thomas, 2026-12-02: judge models on how well
# they pick matchups, not on loss alone): --season 2025 scores with the models trained 2021-24
# (outputs/phase19/tune/<variant>_<tag>_seed<s>.pt) and writes to --out.
ap.add_argument("--season", type=int, default=2026, choices=[2025, 2026])
ap.add_argument("--tag", help="weights tag for --season 2025 (e.g. tune_L2, gnn_L2)")
ap.add_argument("--out", help="output folder under outputs/ (default phase20 / phase20c / phase20d)")
ap.add_argument("--patch", default=None, help="2026 only: saved run to start from; re-predicts just the "
                "switch-hitter rows that had an impossible batter side")
ap.add_argument("--fix-switch", action="store_true", help="2026: full run with the switch-hitter fix (always on for 2025)")
# GNN tune (2026-12-05): architecture of the tuned attn_gnn, and a 2-seed scoring option for 2025
ap.add_argument("--gnn-layers", type=int, default=2)
ap.add_argument("--gnn-no-edges", action="store_true")
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="--season 2025 only")
args = ap.parse_args()
if args.check:
    VARIANT, LAYERS, WEIGHTS = args.variant, args.layers, [ROOT / w for w in args.weights]
else:
    sel = json.loads((ROOT / "outputs" / "phase19" / "selection.json").read_text())
    VARIANT = args.variant or sel["variant"]
    LAYERS = int(sel["args"][sel["args"].index("--layers") + 1]) if "--layers" in sel["args"] else 1
    if args.variant:
        LAYERS = args.layers
    if args.season == 2026:
        WEIGHTS = [ROOT / "outputs" / "phase19" / "test2026" / f"{VARIANT}_test2026_seed{s}.pt" for s in range(1, 6)]
    else:
        WEIGHTS = [ROOT / "outputs" / "phase19" / "tune" / f"{VARIANT}_{args.tag}_seed{s}.pt" for s in args.seeds]
assert all(w.exists() for w in WEIGHTS), WEIGHTS
MODEL_DIR = ROOT / "data" / "model"
OUT = out_dir(args.out or ("phase20" if args.rank == "pred" else ("phase20c" if args.panel_hands == "same" else "phase20d")))
SEASON, POOL_DAYS, K = args.season, 14, 25
PREV = SEASON - 1
TRAIN_YEARS = list(range(2021, SEASON))          # the scoring models' training seasons
KEY, N_ARS = np.int64(10_000_000), 512
DAY0 = pd.Timestamp("2019-01-01")

# ---------------------------------------------------------------------------
# 1. Relief entries and candidate pools (copied from phase16_h4.py, section 1)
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
o26["team"] = np.where(o26.side == "Top", o26.home_team, o26.away_team)
pitch_order = pd.read_parquet(MODEL_DIR / f"pitches_{SEASON}.parquet", columns=["pitcher", "game_pk", "pa_seq"])
first_seq = pitch_order.groupby(["pitcher", "game_pk"])["pa_seq"].min().rename("first_seq").reset_index()
o26 = o26.merge(first_seq, on=["pitcher", "game_pk"], how="left")
relief_pa = pa[pa.relief].merge(o26[o26.relief][["pitcher", "game_pk", "actual_date", "team", "first_seq"]],
                                on=["pitcher", "game_pk", "actual_date"])
entries = relief_pa.groupby(["pitcher", "game_pk", "actual_date"]).agg(
    team=("team", "first"), first_seq=("first_seq", "first"), rows=("row", list)).reset_index()
relief_out = o26[o26.relief][["pitcher", "team", "actual_date"]]
# 2026-12-02 fix: position players are not bullpen options (Phase 3 rule). The 2026 pools must match the CNN's
# H4, so they keep them here; phase20e re-scores those runs without them.
not_pitchers = position_players(SEASON) if SEASON != 2026 else set()
pools = []
for e in entries.itertuples():
    recent = relief_out[(relief_out.team == e.team)
                        & (relief_out.actual_date >= e.actual_date - pd.Timedelta(days=POOL_DAYS))
                        & (relief_out.actual_date < e.actual_date)]
    already = o26[(o26.game_pk == e.game_pk) & (o26.team == e.team) & (o26.first_seq < e.first_seq)].pitcher
    pool = set(recent.pitcher) - set(already) - not_pitchers
    pool.add(e.pitcher)
    pools.append(sorted(pool))
entries["pool"] = pools
entries["pool_size"] = entries["pool"].str.len()
entries = entries[entries.pool_size >= 2].reset_index(drop=True)
print(f"{len(entries):,} entries with a pool of >= 2", flush=True)

# ---------------------------------------------------------------------------
# 2. Candidate state at the start of the day: arm-angle skip rule, shrunk xwOBA, workload, hand
#    (copied from phase16_h4.py candidate_state; grids / usage / shape not needed here)
# ---------------------------------------------------------------------------
cols = ["pitcher", "actual_date", "p_throws", "arm_angle"]
p_prev = pd.read_parquet(MODEL_DIR / f"pitches_{PREV}.parquet", columns=cols)
p_cur = pd.read_parquet(MODEL_DIR / f"pitches_{SEASON}.parquet", columns=cols)
hand_of = pd.concat([p_prev, p_cur]).groupby("pitcher")["p_throws"].agg(lambda s: s.mode().iloc[0])
m_pitcher = json.loads((ROOT / "outputs" / "phase12" / "baseline_m.json").read_text())["m_pitcher"]
pa_prev = pd.read_parquet(MODEL_DIR / f"pa_features_{PREV}.parquet", columns=["pitcher", "target"])
league_mean = float(pa_prev.target.mean())
prev_by_p, cur_by_p = dict(tuple(p_prev.groupby("pitcher"))), dict(tuple(p_cur.groupby("pitcher")))
pa_cur_by_p = dict(tuple(pa[["pitcher", "actual_date", "target"]].groupby("pitcher")))
pa_prev_by_p = dict(tuple(pa_prev.groupby("pitcher")))
out_by_p = dict(tuple(outings.groupby("pitcher")))
EMPTY = p_cur.iloc[:0]


def candidate_state(pitcher, day):
    w = pd.concat([prev_by_p.get(pitcher, EMPTY), cur_by_p.get(pitcher, EMPTY).loc[lambda d: d.actual_date < day]])
    arm = w.arm_angle.dropna()
    t = pd.concat([pa_prev_by_p.get(pitcher, pa_prev.iloc[:0]).target,
                   pa_cur_by_p.get(pitcher, pa.iloc[:0][["pitcher", "actual_date", "target"]])
                   .loc[lambda d: d.actual_date < day].target])
    xwoba = (t.sum() + m_pitcher * league_mean) / (len(t) + m_pitcher)
    o = out_by_p.get(pitcher, outings.iloc[:0])
    o_before = o[o.actual_date < day]
    workload = [o_before[o_before.actual_date >= day - pd.Timedelta(days=n)].pitches.sum() for n in [1, 2, 3, 5, 7]]
    workload += [int((o_before.actual_date >= day - pd.Timedelta(days=n)).sum()) for n in [1, 2, 3, 5, 7]]
    this_season = o_before[o_before.season == SEASON]
    first = len(this_season) == 0
    days_since = 30 if first else min((day - this_season.actual_date.max()).days, 30)
    workload += [days_since, float(first)]
    return {"arm_ok": len(arm) > 0, "xwoba": xwoba, "workload": np.array(workload, np.float32),
            "hand_R": float(hand_of.get(pitcher, "R") == "R")}


pairs = sorted({(c, e.actual_date) for e in entries.itertuples() for c in e.pool})
print(f"computing {len(pairs):,} candidate-day states", flush=True)
states = {pc: candidate_state(*pc) for pc in pairs}

# ---------------------------------------------------------------------------
# 3. Candidate rows: arsenal slices before the game day, log5 offset, hands, workload
# ---------------------------------------------------------------------------
t = np.load(ROOT / "data" / "model" / "attn" / "pitch_table.npz")
# batter hand per (PA, pitcher): a switch hitter can change sides when a reliever enters mid-PA
_hand = pd.concat([pd.read_parquet(MODEL_DIR / f"pitches_{y}.parquet", columns=["pa_seq", "pitcher", "stand"])
                   for y in range(2020, 2027)])
# PAs where the batter's hand changes against the SAME pitcher: dropped from candidate arsenals
# (Thomas, 2026-11-27)
_n = _hand.groupby(["pa_seq", "pitcher"]).stand.nunique()
MIXED = set(_n[_n > 1].index)
stand_of = _hand.drop_duplicates(["pa_seq", "pitcher"]).set_index(["pa_seq", "pitcher"]).stand.eq("R")
del _hand, _n
perm = t["perm_pitcher"]
tab_seq = t["pa_seq"].astype(np.int64)
stand_R = stand_of.reindex(pd.MultiIndex.from_arrays([tab_seq, t["pitcher"].astype(np.int64)])).to_numpy(dtype=np.int64)          # every table pitch has its PA's hand
# Own arsenal order for candidates (64 of 4.6M table rows have a batter hand that changes inside a
# PA, so the stored perm_pitcher order cannot be reproduced from a per-(PA, pitcher) lookup)
keep = ~pd.MultiIndex.from_arrays([tab_seq, t["pitcher"].astype(np.int64)]).isin(list(MIXED))
print(f"dropped from candidate arsenals: {len(MIXED)} (PA, pitcher) pairs, {int((~keep).sum())} pitches", flush=True)
rows_kept = np.where(keep)[0]
perm = rows_kept[np.lexsort((tab_seq[rows_kept], stand_R[rows_kept], t["pitcher"].astype(np.int64)[rows_kept]))]
key_p = ((t["pitcher"].astype(np.int64) * 2 + stand_R) * KEY + tab_seq)[perm]
assert np.all(np.diff(key_p) >= 0)
win = np.int64(pd.read_parquet(MODEL_DIR / f"pitches_{PREV}.parquet", columns=["pa_seq"]).pa_seq.min())
day_first = pd.Series(tab_seq, index=t["day"]).groupby(level=0).min()

rows = []
for ei, e in enumerate(entries.itertuples()):
    dayn = (e.actual_date - DAY0).days
    cut = int(day_first.loc[dayn:].iloc[0])                     # first pa_seq of the game day
    for c in e.pool:
        s = states[(c, e.actual_date)]
        if not s["arm_ok"]:
            continue                                          # phase16 skip rule (no arm angle yet)
        for row in e.rows:
            sr = int(pa.at[row, "stand"] == "R")
            k0 = (np.int64(c) * 2 + sr) * KEY
            hi = int(np.searchsorted(key_p, k0 + cut, "left"))
            lo = max(int(np.searchsorted(key_p, k0 + win, "left")), hi - N_ARS)
            b, p_, l = pa.at[row, "batter_xwoba"], s["xwoba"], league_mean
            odds = (b * p_ / l) / ((1 - b) * (1 - p_) / (1 - l))
            rows.append((ei, c, row, lo, hi, s["hand_R"], sr, odds / (1 + odds), *s["workload"]))
cand = pd.DataFrame(rows, columns=["entry", "candidate", "row", "ars_lo", "ars_hi", "hand_R", "stand_R", "log5"]
                    + WORKLOAD)
print(f"{len(cand):,} candidate x batter rows", flush=True)
# Switch hitters (2026-12-02 fix): the PA's own batter side was used for every candidate, so a switch
# hitter facing a candidate of the other throwing hand was scored as a same-hand matchup that cannot
# happen. Such rows take the other side: the candidate's arsenal against that side, and the batter's
# inputs (history, neighbours, maps) from his last PA on that side strictly before the game day.
# No earlier PA on that side -> row left unchanged (counted). Not applied to plain 2026 runs, so the old
# results stay reproducible (use --patch or --fix-switch).
cand["src_row"], cand["src_season"], cand["flipped"] = cand.row, SEASON, False
if SEASON != 2026 or args.patch or args.fix_switch:
    sides = pd.concat([pd.read_parquet(MODEL_DIR / f"pa_features_{y}.parquet",
                                       columns=["batter", "stand", "p_throws", "actual_date"])
                       .assign(season=y).reset_index(names="row") for y in (PREV, SEASON)])
    g_ = sides.assign(r=sides.stand.eq("R")).groupby(["batter", "p_throws"]).r.mean().unstack()
    switch = g_.index[(g_.L > 0.5) & (g_.R < 0.5)]             # right vs LHP, left vs RHP
    sides = sides[sides.batter.isin(switch)]
    sides["stand_R"] = sides.stand.eq("R").astype(int)
    sides["date"] = pd.to_datetime(sides.actual_date)
    cb_ = pa.batter.to_numpy()[cand.row]
    bad = (np.isin(cb_, switch) & (cand.hand_R == cand.stand_R).to_numpy()
           & (cand.candidate.to_numpy() != entries.pitcher.to_numpy()[cand.entry]))
    q = pd.DataFrame({"i": np.where(bad)[0], "batter": cb_[bad], "stand_R": 1 - cand.stand_R.to_numpy()[bad].astype(int),
                      "date": pd.to_datetime(entries.actual_date.to_numpy()[cand.entry.to_numpy()[bad]])})
    q["batter"], q["date"] = q.batter.astype(sides.batter.dtype), q.date.astype(sides.date.dtype)
    q["stand_R"] = q.stand_R.astype(sides.stand_R.dtype)
    q = pd.merge_asof(q.sort_values("date"),
                      sides.sort_values(["date", "season", "row"])[["date", "batter", "stand_R", "season", "row"]],
                      on="date", by=["batter", "stand_R"], allow_exact_matches=False)
    n_bad, q = len(q), q.dropna(subset=["row"])
    i_ = q.i.to_numpy()
    side_, season_, row_ = cand.stand_R.to_numpy().copy(), cand.src_season.to_numpy().copy(), cand.src_row.to_numpy().copy()
    lo_, hi_, fl_ = cand.ars_lo.to_numpy().copy(), cand.ars_hi.to_numpy().copy(), np.zeros(len(cand), bool)
    side_[i_], season_[i_], row_[i_], fl_[i_] = q.stand_R, q.season.astype(int), q.row.astype(int), True
    cut_ = day_first.index.to_numpy().searchsorted((q.date - DAY0).dt.days.to_numpy())
    cut_ = day_first.to_numpy()[cut_]
    k0_ = (cand.candidate.to_numpy()[i_].astype(np.int64) * 2 + side_[i_]) * KEY
    hi_[i_] = np.searchsorted(key_p, k0_ + cut_, "left")
    lo_[i_] = np.maximum(np.searchsorted(key_p, k0_ + win, "left"), hi_[i_] - N_ARS)
    cand["stand_R"], cand["src_season"], cand["src_row"], cand["flipped"] = side_, season_, row_, fl_
    cand["ars_lo"], cand["ars_hi"] = lo_, hi_
    print(f"switch hitters: {n_bad:,} impossible same-hand rows ({n_bad / len(cand):.2%}); {len(q):,} flipped, "
          f"{n_bad - len(q):,} without an earlier PA on that side left unchanged", flush=True)
# slice ends belong to the right pitcher and batter hand
chk = cand[cand.ars_hi > cand.ars_lo].sample(min(5000, len(cand)), random_state=0)
assert (t["pitcher"][perm[chk.ars_hi - 1]] == chk.candidate).all()
assert (stand_R[perm[chk.ars_hi - 1]] == chk.stand_R).all()

if args.rank == "matchup":
    # Panel of typical batters per hand: most frequent in the prior season (fixed for the whole test)
    p_prev = pd.read_parquet(MODEL_DIR / f"pa_features_{PREV}.parquet", columns=["batter", "stand", "actual_date"])
    bx = {PREV: pd.read_parquet(MODEL_DIR / f"pa_baselines_{PREV}.parquet").batter_xwoba.to_numpy(),
          SEASON: pa.batter_xwoba.to_numpy()}
    n_per_hand = args.panel if args.panel_hands == "same" else args.panel // 2
    panel = {h: p_prev[p_prev.stand == h].batter.value_counts().head(n_per_hand).index.to_numpy() for h in "RL"}
    hist = []
    for season, df in [(PREV, p_prev), (SEASON, pa[["batter", "stand", "actual_date"]])]:
        for h in "RL":
            m = ((df.stand == h) & df.batter.isin(panel[h])).to_numpy()
            hist.append(pd.DataFrame({"hand": h, "season": season, "row": np.where(m)[0],
                                      "batter": df.batter.to_numpy()[m], "date": pd.to_datetime(df.actual_date.to_numpy()[m])}))
    hist = pd.concat(hist).sort_values(["date", "season", "row"]).reset_index(drop=True)
    cand["hand"] = np.where(cand.stand_R == 1, "R", "L")
    cand["date"] = entries.actual_date.to_numpy()[cand.entry.to_numpy()]
    keys = cand.drop_duplicates(["candidate", "date", "hand"])[["candidate", "date", "hand", "hand_R", "stand_R"]]
    if args.panel_hands == "both":                     # every (candidate, date) gets panel rows of BOTH hands
        kd = cand.drop_duplicates(["candidate", "date"])[["candidate", "date", "hand_R"]]
        keys = pd.concat([kd.assign(hand=h, stand_R=int(h == "R")) for h in "RL"], ignore_index=True)
        keys = keys[["candidate", "date", "hand", "hand_R", "stand_R"]]
    cache = {}
    for date, h in keys[["date", "hand"]].drop_duplicates().itertuples(index=False):
        # each panel batter's LAST PA of this hand strictly before the game day (no look-ahead)
        cache[(date, h)] = hist[(hist.hand == h) & (hist.date < date)].groupby("batter").tail(1)[["season", "row"]].to_numpy()
    prow = []
    for k in keys.itertuples(index=False):
        st = states[(k.candidate, k.date)]
        dayn = (k.date - DAY0).days
        cut = int(day_first.loc[dayn:].iloc[0])
        k0 = (np.int64(k.candidate) * 2 + k.stand_R) * KEY
        hi = int(np.searchsorted(key_p, k0 + cut, "left"))
        lo = max(int(np.searchsorted(key_p, k0 + win, "left")), hi - N_ARS)
        sr = cache[(k.date, k.hand)]
        b = np.array([bx[a][r] for a, r in sr])
        odds = (b * st["xwoba"] / league_mean) / ((1 - b) * (1 - st["xwoba"]) / (1 - league_mean))
        n_ = len(sr)
        prow.append(pd.DataFrame({"candidate": k.candidate, "date": k.date, "hand": k.hand, "season": sr[:, 0],
                                  "row": sr[:, 1], "ars_lo": lo, "ars_hi": hi, "hand_R": k.hand_R, "stand_R": k.stand_R,
                                  "log5": odds / (1 + odds), **{w_: np.repeat(v_, n_) for w_, v_ in zip(WORKLOAD, st["workload"])}}))
    prow = pd.concat(prow, ignore_index=True)
    n_panel = prow.groupby(["candidate", "date", "hand"]).size()
    print(f"panel rows: {len(prow):,}; panel batters available per key: min {n_panel.min()}, median {n_panel.median():.0f}", flush=True)

# ---------------------------------------------------------------------------
# 4. Predictions (seed mean), sanity check vs PA-exact
# ---------------------------------------------------------------------------
data = AttnData(TRAIN_YEARS, [PREV, SEASON] if args.rank == "matchup" else [SEASON])
del data.seasons["train"]
torch.cuda.empty_cache()
s26 = data.seasons[SEASON]
wl = pd.concat([pd.read_parquet(MODEL_DIR / f"pa_features_{y}.parquet", columns=WORKLOAD) for y in TRAIN_YEARS])
wl = wl.to_numpy(np.float32)
wl_mu, wl_sd = wl.mean(0, dtype=np.float64), np.maximum(wl.std(0, dtype=np.float64), 1e-6)   # as AttnData
del wl


PERM_STORED, PERM_H4 = data.perm_p, torch.tensor(perm.astype(np.int64), device=device)


def predict_rows(model, c, exact=False, batch=1024, sd=None):
    """Prediction for candidate rows c (DataFrame). exact=True: the PA's own pitcher inputs instead
    (stored slices -> stored order); candidates use this script's arsenal order."""
    data.perm_p = PERM_STORED if exact else PERM_H4
    sd = s26 if sd is None else sd
    out = []
    gen = torch.Generator(device=device).manual_seed(0)
    for i in range(0, len(c), batch):
        cb = c.iloc[i:i + batch]
        r = torch.tensor(cb.row.to_numpy(), device=device)
        fake = {k: sd[k][r] for k in ["own_lo", "own_hi", "nb_lo", "nb_hi", "pa_day", "maps", "target",
                                       "hands", "workload", "log5", "ars_lo", "ars_hi"]}
        fake["aux_hi"] = fake["own_hi"]                       # no auxiliary pitches when predicting
        if not exact:
            fake["ars_lo"] = torch.tensor(cb.ars_lo.to_numpy(), device=device)
            fake["ars_hi"] = torch.tensor(cb.ars_hi.to_numpy(), device=device)
            h = np.column_stack([cb.hand_R, cb.stand_R, cb.hand_R == cb.stand_R]).astype(np.float16)
            fake["hands"] = torch.tensor(h, device=device)
            w = ((cb[WORKLOAD].to_numpy(np.float32) - wl_mu) / wl_sd).astype(np.float16)
            fake["workload"] = torch.tensor(w, device=device)
            fake["log5"] = torch.tensor(cb.log5.to_numpy(np.float32), device=device)
        x = data.gather(fake, torch.arange(len(cb), device=device), VARIANT, gen)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            out.append((x["log5"] + model(x)[0].float()).cpu().numpy())
    return np.concatenate(out)


def predict_cand(model, c):
    """Candidate rows; batter inputs come from src_row of src_season (the PA itself unless flipped)."""
    out = np.zeros(len(c))
    for season in np.unique(c.src_season):
        m = (c.src_season == season).to_numpy()
        out[m] = predict_rows(model, c[m].assign(row=c.src_row[m]), sd=data.seasons[season])
    return out


chosen = cand[cand.candidate.to_numpy() == entries.pitcher.to_numpy()[cand.entry.to_numpy()]]
pred, exact = np.zeros(len(cand)), np.zeros(len(chosen))
pred_panel = np.zeros(len(prow)) if args.rank == "matchup" else None
seed_pred, seed_ref = {}, {}
REFKEY = ["candidate", "date", "hand"] if args.panel_hands == "same" else ["candidate", "date"]                     # per-seed values, saved for phase21 (seed spread)
for si, w in enumerate(WEIGHTS, 1):
    model = PitchHistoryAttention(num_layers=LAYERS, gnn=VARIANT == "attn_gnn", gnn_layers=args.gnn_layers,
                                  gnn_edges=not args.gnn_no_edges).to(device)
    model.load_state_dict(torch.load(w, map_location=device))
    model.eval()
    ck = OUT / f"ckpt_seed{si}.npz"                 # per-seed checkpoint: a restart skips finished seeds
    if not args.check and ck.exists() and np.load(ck)["n"] == len(cand):
        z = np.load(ck)
        exact += z["exact"] / len(WEIGHTS)
        seed_pred[si] = z["pred"]
        pred += seed_pred[si] / len(WEIGHTS)
        if args.rank == "matchup":
            pp = z["pp"]
            pred_panel += pp / len(WEIGHTS)
            seed_ref[si] = prow.assign(corr=pp - prow.log5.to_numpy()).groupby(REFKEY)["corr"].mean()
        print("loaded checkpoint", ck.name, flush=True)
        continue
    if args.patch and not args.check:               # saved predictions, only the flipped rows re-predicted
        z = np.load(ROOT / "outputs" / args.patch / f"ckpt_seed{si}.npz")
        assert z["n"] == len(cand) and len(z["pp"]) == len(prow)
        new_, fl = z["pred"].copy(), cand.flipped.to_numpy()
        new_[fl] = predict_cand(model, cand[fl])
        np.savez(ck, n=len(cand), exact=z["exact"], pred=new_, pp=z["pp"])
        exact += z["exact"] / len(WEIGHTS)
        seed_pred[si], pp = new_, z["pp"]
        pred += new_ / len(WEIGHTS)
        pred_panel += pp / len(WEIGHTS)
        seed_ref[si] = prow.assign(corr=pp - prow.log5.to_numpy()).groupby(REFKEY)["corr"].mean()
        print("patched with", w.name, flush=True)
        continue
    ex_ = predict_rows(model, chosen, exact=True)
    exact += ex_ / len(WEIGHTS)
    if not args.check:
        seed_pred[si] = predict_cand(model, cand)
        pred += seed_pred[si] / len(WEIGHTS)
        pp = np.zeros(len(prow) if args.rank == "matchup" else 0)
        if args.rank == "matchup":
            for season in (PREV, SEASON):
                m = (prow.season == season).to_numpy()
                pp[m] = predict_rows(model, prow[m], sd=data.seasons[season])
            pred_panel += pp / len(WEIGHTS)
        np.savez(ck, n=len(cand), exact=ex_, pred=seed_pred[si], pp=pp)
        if args.rank == "matchup":
            seed_ref[si] = prow.assign(corr=pp - prow.log5.to_numpy()).groupby(REFKEY)["corr"].mean()
    else:
        pred_chosen = predict_rows(model, chosen)
        if cand.flipped.any():
            s_ = cand[cand.flipped].sample(min(2000, int(cand.flipped.sum())), random_state=0)
            f_ = predict_cand(model, s_)
            print("CHECK flipped rows: n", len(s_), "finite", np.isfinite(f_).all(), "mean pred - log5", (f_ - s_.log5).mean())
    print("scored with", w.name, flush=True)
if args.check:
    print("CHECK corr(day-start, PA-exact) for chosen relievers:", np.corrcoef(pred_chosen, exact)[0, 1],
          "| mean abs diff", np.abs(pred_chosen - exact).mean())
    raise SystemExit(0)
cand["pred"] = pred
corr = float(np.corrcoef(cand.loc[chosen.index, "pred"], exact)[0, 1])
if args.rank == "matchup":
    # correction over log5, minus the candidate's average correction vs the panel (same hand, same day)
    prow["corr"] = pred_panel - prow.log5.to_numpy()
    # (--panel-hands both: mean over both hands' panels, so the platoon edge stays in the score)
    ref = prow.groupby(REFKEY)["corr"].mean()
    mi = pd.MultiIndex.from_frame(cand[REFKEY])
    cand["rank_value"] = (cand.pred - cand.log5).to_numpy() - ref.reindex(mi).to_numpy()
    assert cand.rank_value.notna().all()
    # candidate table for phase21 (runs saved, drivers, demo): one row per candidate x batter PA
    ct = cand.copy()                               # ars_lo / ars_hi index into h4_perm.npy
    np.save(OUT / "h4_perm.npy", perm)
    prow.drop(columns=["corr"]).to_parquet(OUT / "h4_panel_rows.parquet", index=False)
    for si in seed_pred:
        ct[f"pred_s{si}"] = seed_pred[si]
        ct[f"rank_s{si}"] = (seed_pred[si] - cand.log5.to_numpy()) - seed_ref[si].reindex(mi).to_numpy()
    ct["ref"] = ref.reindex(mi).to_numpy()
    ct.to_parquet(OUT / "h4_candidates.parquet", index=False)
else:
    cand["rank_value"] = cand.pred

# ---------------------------------------------------------------------------
# 5. Agree / disagree and the xwOBA outcome (copied from phase16_h4.py, section 4)
# ---------------------------------------------------------------------------
score = cand.groupby(["entry", "candidate"])["rank_value"].mean().rename("score").reset_index()
med = score.groupby("entry")["score"].median().rename("pool_median")
chosen_score = score[score.candidate == entries.loc[score.entry, "pitcher"].values].set_index("entry")["score"]
entries["chosen_score"], entries["pool_median"] = chosen_score, med
entries["scored_pool"] = score.groupby("entry").size()
entries["label"] = np.select([entries.chosen_score < entries.pool_median, entries.chosen_score > entries.pool_median],
                             ["agree", "disagree"], "median")
entries.loc[entries.scored_pool < 2, "label"] = "too_small"
entries.loc[entries.chosen_score.isna(), "label"] = "unscored"
if SEASON == 2026:                                 # the CNN's H4 exists for 2026 only
    cnn = pd.read_csv(ROOT / "outputs" / "phase16" / "h4_entries.csv")
    assert len(cnn) == len(entries) and (cnn.pitcher.values == entries.pitcher.values).all() \
        and (cnn.scored_pool.values == entries.scored_pool.values).all(), "pools differ from the CNN's H4"

r_ = entries.explode("rows").rename(columns={"rows": "row"})
r_["row"] = r_["row"].astype(int)
r_["residual"] = pa.loc[r_.row, "target"].values - pa.loc[r_.row, "log5"].values
r_["game_pk"] = r_["game_pk"].astype(np.int64)
use = r_[r_.label.isin(["agree", "disagree"])]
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
both = entries.set_index(["pitcher", "game_pk"]).label
results = {
    "model": VARIANT, "layers": LAYERS, "exploratory": SEASON == 2026, "season": SEASON,
    "weights": [w.name for w in WEIGHTS], "panel_hands": args.panel_hands,
    "entries": int(len(entries)), "agree_entries": int((entries.label == "agree").sum()),
    "disagree_entries": int((entries.label == "disagree").sum()),
    "excluded": entries.label.value_counts().drop(["agree", "disagree"], errors="ignore").to_dict(),
    "agree_PAs": int(agree.sum()), "disagree_PAs": int((~agree).sum()),
    "mean_residual_agree": float(res[agree].mean()), "mean_residual_disagree": float(res[~agree].mean()),
    "advantage_of_agreeing_xwoba_per_PA": float(res[~agree].mean() - res[agree].mean()),
    "ci_95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
    "sanity_corr_dayStart_vs_PAexact_chosen": corr,
    "rank": args.rank, "switch_hitter_rows_flipped": int(cand.flipped.sum()),
    # form check: chosen pitcher's shrunk xwOBA to date (lower = better form), by label
    "chosen_form_xwoba_by_label": entries.assign(form=[states[(p_, d_)]["xwoba"] for p_, d_ in
                                                       zip(entries.pitcher, entries.actual_date)])
                                         .groupby("label").form.mean().round(4).to_dict(),
}
if SEASON == 2026:
    agree_cnn = cnn.set_index(["pitcher", "game_pk"]).label
    results["label_agreement_with_CNN_H4"] = float((agree_cnn.reindex(both.index) == both).mean())
if args.rank == "matchup" and SEASON == 2026:
    raw = pd.read_csv(ROOT / "outputs" / "phase20" / "h4_entries.csv").set_index(["pitcher", "game_pk"]).label
    results["label_agreement_with_raw_ranking"] = float((raw.reindex(both.index) == both).mean())
entries.drop(columns=["rows", "pool"]).to_csv(OUT / "h4_entries.csv", index=False)
(OUT / "h4_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results, indent=2))
