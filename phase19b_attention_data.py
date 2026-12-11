"""
Phase 19b -- Data for the pitch-history attention model (Option A; attention_model_design.md)
============================================================================================

Builds, once, everything the attention model gathers on the GPU. No per-PA copies of pitches:
every PA stores only SLICES into one pitch table, so the model can gather its inputs per batch.

1. Pitch table (2020-2025; map- and shape-eligible pitches with a pitch group, as in phase10),
   sorted by (batter, pa_seq, pitch_number) = "batter order". Per pitch:
     * 12 continuous shape / location values, all BATTER-RELATIVE (mirrored like u for left-handed
       batters, phase8: u = plate_x * (-1 for LHB), so - = inside for both hands):
       velocity, spin rate, sin / cos of spin axis (mirrored: 360 - axis), horizontal movement
       (pfx_x * sign, inches), vertical movement (pfx_z, inches), release x (* sign), release z,
       extension, arm angle (phase8 filled value), u, v
     * pitch group (0-7), same-hand flag (pitcher hand = batter hand)
     * outcomes (history only): swing, whiff, contact, called strike, ball in play,
       xwOBA on contact (0 when not a ball in play or missing; mask = bip with a value)
     * day number (days since 2019-01-01), batter, pitcher, pa_seq
   Plus `perm_pitcher`: the same pitches sorted by (pitcher, batter hand, pa_seq) for arsenals.
   Raw values are stored; standardization (training-season mean / SD) happens at train time.

2. Per-PA slices, one file per season 2021-2025, rows aligned with pa_features_<year>.parquet:
     * own history   [own_lo, own_hi): the batter's last <= 1,500 pitches with smaller pa_seq,
                                       from the start of the prior season (batter-map window)
     * PA's pitches  [own_hi, aux_hi): the pitches of this PA (auxiliary-loss labels only)
     * arsenal       [ars_lo, ars_hi) in perm_pitcher: the pitcher's last <= 512 pitches to
                                       batters of this hand, smaller pa_seq, same window
     * neighbours    nb_lo / nb_hi (n, 25): each of the 25 nearest neighbours (phase10 daily file,
                                       nearest first, built from data before that day) -> his
                                       window pitches BEFORE THE PA'S DAY
   Leakage is asserted for every PA (not sampled).

Outputs: data/model/attn/pitch_table.npz, data/model/attn/index_<year>.npz,
         outputs/phase19/attention_data_checks.json
Run with the `nn` env (numpy / pandas only).
"""

import json

import numpy as np
import pandas as pd

from common import ROOT, out_dir

M = ROOT / "data" / "model"
ATTN = M / "attn"
ATTN.mkdir(exist_ok=True)
OUT = out_dir("phase19")
TABLE_YEARS = range(2020, 2027)          # 2026 added 2026-11-27 for the EXPLORATORY 2026 test (Thomas)
PA_YEARS = range(2021, 2027)
N_OWN, N_ARSENAL, K_NEIGHBOURS = 1500, 512, 25
GROUPS = ["four_seam", "sinker", "cutter", "slider", "sweeper", "curveball", "changeup", "splitter"]
DAY0 = pd.Timestamp("2019-01-01")
KEY = np.int64(10_000_000)               # composite sort key: id * KEY + pa_seq (pa_seq < 1e7)
CONT = ["speed", "spin", "axis_sin", "axis_cos", "hb", "ivb", "rel_x", "rel_z", "ext", "arm_angle", "u", "v"]
OUTCOMES = ["swing", "whiff", "contact", "called", "bip", "xwoba_contact"]
checks = {}

# ---------------------------------------------------------------------------
# 1. Pitch table
# ---------------------------------------------------------------------------
cols = ["pa_seq", "pitch_number", "actual_date", "season", "batter", "pitcher", "stand", "p_throws",
        "description", "u", "v", "map_eligible", "shape_eligible", "pitch_group", "swing", "whiff",
        "contact", "bip", "xwoba_contact", "release_speed", "release_spin_rate", "spin_axis", "pfx_x",
        "pfx_z", "release_pos_x", "release_pos_z", "release_extension", "arm_angle_filled"]
frames, season_start = [], {}
for y in TABLE_YEARS:
    d = pd.read_parquet(M / f"pitches_{y}.parquet", columns=cols)
    season_start[y] = int(d.pa_seq.min())
    n0 = len(d)
    d = d[d.map_eligible & d.shape_eligible & d.pitch_group.notna()]
    sign = np.where(d.stand.eq("L"), -1.0, 1.0)
    axis = np.where(sign < 0, 360.0 - d.spin_axis.astype(float), d.spin_axis.astype(float))
    t = pd.DataFrame({
        "speed": d.release_speed.astype(float), "spin": d.release_spin_rate.astype(float),
        "axis_sin": np.sin(np.radians(axis)), "axis_cos": np.cos(np.radians(axis)),
        "hb": d.pfx_x.astype(float) * 12 * sign, "ivb": d.pfx_z.astype(float) * 12,
        "rel_x": d.release_pos_x.astype(float) * sign, "rel_z": d.release_pos_z.astype(float),
        "ext": d.release_extension.astype(float), "arm_angle": d.arm_angle_filled.astype(float),
        "u": d.u.astype(float), "v": d.v.astype(float),
        "group": d.pitch_group.map({g: i for i, g in enumerate(GROUPS)}).to_numpy(dtype=float),
        "same_hand": d.p_throws.eq(d.stand).to_numpy(dtype=float),
        "swing": d.swing.to_numpy(dtype=float), "whiff": d.whiff.to_numpy(dtype=float),
        "contact": d.contact.to_numpy(dtype=float),
        "called": d.description.eq("called_strike").to_numpy(dtype=float),
        "bip": d.bip.to_numpy(dtype=float), "xwoba_contact": d.xwoba_contact.to_numpy(dtype=float),
        "day": (pd.to_datetime(d.actual_date) - DAY0).dt.days.to_numpy(),
        "stand_R": d.stand.eq("R").to_numpy(dtype=int),
        "batter": d.batter.to_numpy(), "pitcher": d.pitcher.to_numpy(),
        "pa_seq": d.pa_seq.to_numpy(), "pitch_number": d.pitch_number.to_numpy()})
    bad = t[CONT + ["group"]].isna().any(axis=1)
    checks[f"table_{y}"] = {"pitches": n0, "eligible": len(d), "dropped_missing_shape": int(bad.sum())}
    frames.append(t[~bad.to_numpy()])
    print(y, checks[f"table_{y}"], flush=True)
tab = pd.concat(frames, ignore_index=True).sort_values(["batter", "pa_seq", "pitch_number"],
                                                        kind="stable").reset_index(drop=True)
assert tab.group.between(0, 7).all()
xmask = (tab.bip == 1) & tab.xwoba_contact.notna()
checks["bip_without_xwoba"] = int(((tab.bip == 1) & tab.xwoba_contact.isna()).sum())
tab["xwoba_contact"] = tab.xwoba_contact.where(xmask, 0.0)

# Sign check of the batter-relative frame: a same-hand sinker runs IN to the batter (hb < 0) and
# a same-hand sweeper breaks AWAY (hb > 0), for both batter hands
sc = tab.assign(g=np.array(GROUPS)[tab.group.astype(int)]).query("same_hand == 1 and g in ['sinker', 'sweeper']")
checks["hb_sign_check_in"] = sc.groupby(["g", "stand_R"]).hb.median().round(1).unstack().to_dict()
print("median batter-relative HB (same hand):", checks["hb_sign_check_in"], flush=True)
med = sc.groupby(["g", "stand_R"]).hb.median()
assert (med.loc["sinker"] < 0).all() and (med.loc["sweeper"] > 0).all(), "mirroring is wrong"

key_b = tab.batter.to_numpy(np.int64) * KEY + tab.pa_seq.to_numpy(np.int64)
perm_p = np.lexsort((tab.pitch_number.to_numpy(), tab.pa_seq.to_numpy(), tab.stand_R.to_numpy(),
                     tab.pitcher.to_numpy()))
key_p = ((tab.pitcher.to_numpy(np.int64) * 2 + tab.stand_R.to_numpy(np.int64)) * KEY
         + tab.pa_seq.to_numpy(np.int64))[perm_p]
assert np.all(np.diff(key_b) >= 0) and np.all(np.diff(key_p) >= 0)

np.savez(ATTN / "pitch_table.npz",
         cont=tab[CONT].to_numpy(np.float32), cont_names=np.array(CONT),
         group=tab.group.to_numpy(np.int8), same_hand=tab.same_hand.to_numpy(np.int8),
         outcomes=tab[OUTCOMES].to_numpy(np.float32), outcome_names=np.array(OUTCOMES),
         xwoba_mask=xmask.to_numpy(np.int8), day=tab.day.to_numpy(np.int16),
         batter=tab.batter.to_numpy(np.int32), pitcher=tab.pitcher.to_numpy(np.int32),
         pa_seq=tab.pa_seq.to_numpy(np.int32), season=(DAY0 + pd.to_timedelta(tab.day, "D")).dt.year.to_numpy(np.int16),
         perm_pitcher=perm_p.astype(np.int32))
checks["table_rows"] = len(tab)
print("pitch table:", len(tab), "rows", flush=True)

# First pa_seq on or after each day (for "before the PA's day" cut-offs of neighbours)
day_first = tab.groupby("day").pa_seq.min().sort_index()
days_sorted, first_seq = day_first.index.to_numpy(), day_first.to_numpy(np.int64)

# ---------------------------------------------------------------------------
# 2. Per-PA slices
# ---------------------------------------------------------------------------
day_arr, pa_seq_arr = tab.day.to_numpy(), tab.pa_seq.to_numpy()
bat_arr, pit_arr, standr_arr = tab.batter.to_numpy(), tab.pitcher.to_numpy(), tab.stand_R.to_numpy()
for y in PA_YEARS:
    pa = pd.read_parquet(M / f"pa_features_{y}.parquet", columns=["pa_seq", "batter", "pitcher", "stand", "actual_date"])
    n = len(pa)
    seq = pa.pa_seq.to_numpy(np.int64)
    bat = pa.batter.to_numpy(np.int64)
    pday = (pd.to_datetime(pa.actual_date) - DAY0).dt.days.to_numpy()
    win = np.int64(season_start[y - 1])

    own_hi = np.searchsorted(key_b, bat * KEY + seq, "left")
    aux_hi = np.searchsorted(key_b, bat * KEY + seq, "right")
    own_lo = np.maximum(np.searchsorted(key_b, bat * KEY + win, "left"), own_hi - N_OWN)

    pk = (pa.pitcher.to_numpy(np.int64) * 2 + pa.stand.eq("R").to_numpy(np.int64)) * KEY
    ars_hi = np.searchsorted(key_p, pk + seq, "left")
    ars_lo = np.maximum(np.searchsorted(key_p, pk + win, "left"), ars_hi - N_ARSENAL)

    nb = pd.read_parquet(M / f"batter_neighbours_{y}.parquet")
    nb["dayn"] = (pd.to_datetime(nb.day) - DAY0).dt.days
    look = pa[["batter"]].assign(dayn=pday).merge(nb[["dayn", "batter", "neighbours"]], on=["dayn", "batter"], how="left")
    missing_nb = int(look.neighbours.isna().sum())
    nb_ids = np.array([list(x)[:K_NEIGHBOURS] for x in look.neighbours], dtype=np.int64)   # fails if missing
    cut = first_seq[np.searchsorted(days_sorted, pday, "left")]                          # first pa_seq of the PA's day
    nb_lo = np.searchsorted(key_b, nb_ids * KEY + win, "left")
    nb_hi = np.searchsorted(key_b, nb_ids * KEY + cut[:, None], "left")

    # --- leakage and alignment checks, every PA ---
    has_own = own_hi > own_lo
    assert (bat_arr[own_hi[has_own] - 1] == bat[has_own]).all() and (pa_seq_arr[own_hi[has_own] - 1] < seq[has_own]).all()
    assert (bat_arr[own_lo[has_own]] == bat[has_own]).all() and (pa_seq_arr[own_lo[has_own]] >= win).all()
    has_aux = aux_hi > own_hi
    assert (pa_seq_arr[own_hi[has_aux]] == seq[has_aux]).all() and (pa_seq_arr[aux_hi[has_aux] - 1] == seq[has_aux]).all()
    has_ars = ars_hi > ars_lo
    last = perm_p[ars_hi[has_ars] - 1]
    assert (pit_arr[last] == pa.pitcher.to_numpy()[has_ars]).all() and (pa_seq_arr[last] < seq[has_ars]).all()
    assert (standr_arr[last] == pa.stand.eq("R").to_numpy()[has_ars]).all()
    has_nb = nb_hi > nb_lo
    assert (day_arr[nb_hi[has_nb] - 1] < np.broadcast_to(pday[:, None], nb_hi.shape)[has_nb]).all()
    assert (bat_arr[nb_hi[has_nb] - 1] == nb_ids[has_nb]).all()
    assert not (nb_ids == bat[:, None]).any(), "a batter is his own neighbour"

    np.savez(ATTN / f"index_{y}.npz", own_lo=own_lo.astype(np.int32), own_hi=own_hi.astype(np.int32),
             aux_hi=aux_hi.astype(np.int32), ars_lo=ars_lo.astype(np.int32), ars_hi=ars_hi.astype(np.int32),
             nb_lo=nb_lo.astype(np.int32), nb_hi=nb_hi.astype(np.int32), pa_day=pday.astype(np.int16))
    own_n, ars_n, nb_n, aux_n = own_hi - own_lo, ars_hi - ars_lo, (nb_hi - nb_lo).sum(1), aux_hi - own_hi
    q = lambda x: {f"p{p}": float(np.percentile(x, p)) for p in (5, 25, 50, 75)}
    checks[f"index_{y}"] = {"PAs": n, "missing_neighbour_rows": missing_nb,
                            "own_history": {**q(own_n), "share_full_1500": float((own_n == N_OWN).mean()),
                                            "share_empty": float((own_n == 0).mean())},
                            "arsenal": {**q(ars_n), "share_full_512": float((ars_n == N_ARSENAL).mean()),
                                        "share_empty": float((ars_n == 0).mean())},
                            "neighbour_pool": {**q(nb_n), "share_under_512": float((nb_n < 512).mean())},
                            "pa_pitches": {**q(aux_n), "max": int(aux_n.max()), "share_over_12": float((aux_n > 12).mean()),
                                           "share_zero": float((aux_n == 0).mean())}}
    print(y, json.dumps(checks[f"index_{y}"]), flush=True)

(OUT / "attention_data_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
print("done")
