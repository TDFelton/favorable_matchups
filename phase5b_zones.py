"""
Phase 5b -- 29-zone location layout: definition, checks, density (DATA 442 final project)
=========================================================================================

Layout decided by Thomas (2026-11-26): 29 location zones
    9 strike-zone cells (3 x 3)  +  16 chase-ring cells (corners are their own cells)  +  4 waste
The layout itself (`assign_zone`, `ZONES`) lives in common.py so every script uses one copy.

Other decisions (all 2026-11-26):
  * horizontal location mirrored for left-handed batters, so "inside" is always toward the batter
  * foul tips count as whiffs
  * pitches outside the chase ring go to waste cells ("add waste"); a pitch beyond a corner goes
    to the direction it misses the ring by MORE
  * rulebook zone edge (any part of the ball touching)
  * every season uses the batter's 2026-FORMAT zone (phase5c_zone_reference.py); ball/strike
    calls are left exactly as recorded

Rulebook zone: plate half-width 8.5 in + ball radius 1.45 in = 9.95 in; vertical edges
sz_bot - r and sz_top + r with r = 1.45 in. On Statcast's own 2025 zone this matches Statcast's
`zone` 1-9 on 99.9% of 2025 pitches (ball-centre edges: 91.1%).

Coordinates, in zone-thirds of the RULEBOOK zone (one unit = one third of it in that direction):
    u = mirrored plate_x / (2 * 9.95 in / 3)    strike zone u in [-1.5, 1.5]; negative = INSIDE
    v = 3 * (plate_z - (sz_bot - r)) / ((sz_top + r) - (sz_bot - r))   strike zone v in [0, 3]
    mirroring: Statcast plate_x is from the catcher's view; a right-handed batter stands on the
    negative-x side, so for RHB inside = negative plate_x; for LHB we flip the sign.

Cells:
    Z1..Z9   strike zone, rows top->bottom, columns in->away
    Chase ring = one zone-third band around the zone (u in [-2.5, 2.5], v in [-1, 4], not in zone),
    i.e. the outer ring of a 5 x 5 grid, 16 cells:
        CT_cin, CT_in, CT_mid, CT_away, CT_caway   top row (c = corner)
        CB_cin, CB_in, CB_mid, CB_away, CB_caway   bottom row
        CI_hi, CI_mid, CI_lo                       inside column (zone rows)
        CA_hi, CA_mid, CA_lo                       away column
    Waste (outside the chase ring): W_high, W_low, W_in, W_away

Outputs: outputs/phase5/zone29_*.csv and outputs/phase5/zone29_layout_league_2025.png
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from common import (BLUES, HALF_W_IN, INK, INTERIM, RAW, R_BALL_IN, SWING, ZONES, apply_style,
                    assign_zone, in_intentional_walk_pa, is_bunt_pitch, load_season, out_dir,
                    position_players, style_map_axes, zone_rects)

OUT = out_dir("phase5")
EVAL = {2021: ["2021-04-15", "2021-06-15", "2021-09-01"],
        2025: ["2025-04-15", "2025-06-15", "2025-09-01"]}
WHIFF = {"swinging_strike", "swinging_strike_blocked", "foul_tip"}       # foul tip = whiff (decided)
CONTACT = {"foul", "hit_into_play"}
NO_REAL_PITCH = ["automatic_ball", "automatic_strike", "pitchout", "foul_pitchout",
                 "swinging_pitchout"]
LOCATION_COLS = ["plate_x", "plate_z", "sz_top", "sz_bot"]
R_FT = R_BALL_IN / 12                         # ball radius in feet (Statcast heights are in feet)
THIRD_W_IN = 2 * HALF_W_IN / 3                # width of one zone-third, inches
MEAN_ZONE_HEIGHT_IN = 19.31                   # mean 2026-format zone height (phase5c output);
                                              # only used for the figure's aspect ratio

ZONE_REF = pd.read_csv(INTERIM / "batter_zone_2026format.csv",
                       index_col="player_id")[["sz_top_ref", "sz_bot_ref"]]


def load(year: int) -> pd.DataFrame:
    """Map-eligible pitches for one season, with (u, v), the zone label and the map channels."""
    df = load_season(year, ["game_type", "game_date", "game_pk", "at_bat_number", "batter",
                            "pitcher", "stand", "events", "description", "des", "pitch_type",
                            "plate_x", "plate_z", "sz_top", "sz_bot", "zone",
                            "estimated_woba_using_speedangle"])

    # Pitches left out of the maps. Unlike phase5, a rule that is missing (NA) drops the pitch.
    by_position_player = df["pitcher"].isin(position_players(year))
    not_a_real_pitch = df["description"].isin(NO_REAL_PITCH) | df["pitch_type"].eq("PO")
    no_location = df[LOCATION_COLS].isna().any(axis=1)
    bad_zone = ~(df["sz_top"].astype(float) > df["sz_bot"].astype(float))
    drop = (by_position_player | in_intentional_walk_pa(df) | is_bunt_pitch(df)
            | not_a_real_pitch | no_location | bad_zone)
    df = df[~drop.fillna(True)].copy()

    # Every season uses the batter's 2026-format zone (rulebook edge = zone +/- ball radius)
    df = df.join(ZONE_REF, on="batter")
    assert df["sz_top_ref"].notna().all(), "batter missing from batter_zone_2026format.csv"
    lo = df["sz_bot_ref"] - R_FT
    hi = df["sz_top_ref"] + R_FT
    sign = np.where(df["stand"].eq("L"), -1.0, 1.0)                   # mirror LHB
    df["u"] = df["plate_x"].astype(float) * 12 * sign / THIRD_W_IN
    df["v"] = 3 * (df["plate_z"].astype(float) - lo) / (hi - lo)
    # Column name kept from the 25-zone draft (it is the zone29_league_2025.csv header);
    # it holds the 29-zone labels
    df["z25"] = assign_zone(df["u"].values, df["v"].values)

    # The same pitch under Statcast's own (season-specific) zone, kept only for the `zone` check
    lo_sc = df["sz_bot"].astype(float) - R_FT
    hi_sc = df["sz_top"].astype(float) + R_FT
    plate_z = df["plate_z"].astype(float)
    df["in_zone_statcast_sz"] = ((df["plate_x"].astype(float).abs() * 12 <= HALF_W_IN)
                                 & (plate_z >= lo_sc) & (plate_z <= hi_sc))

    # Map channels
    df["season"] = year
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["swing"] = df["description"].isin(SWING)
    df["whiff"] = df["description"].isin(WHIFF)
    df["contact"] = df["description"].isin(CONTACT)
    df["bip"] = df["description"].eq("hit_into_play") & df["estimated_woba_using_speedangle"].notna()
    return df


years = sorted({y for s in EVAL for y in (s - 1, s)})
data = {y: load(y) for y in years}

# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
d25 = data[2025]

# Mirroring check: hit-by-pitch must be inside for every batter after mirroring
raw25 = pd.read_parquet(RAW / "statcast_2025.parquet",
                        columns=["game_type", "description", "stand", "plate_x"])
hbp = raw25[(raw25.game_type != "S") & raw25.description.eq("hit_by_pitch")].dropna(subset=["plate_x"])
hbp_check = hbp.assign(mirrored=hbp.plate_x.astype(float) * np.where(hbp.stand.eq("L"), -1, 1)) \
               .groupby("stand").agg(
                   n=("plate_x", "size"),
                   raw_plate_x_median=("plate_x", lambda s: round(float(s.astype(float).median()), 2)),
                   mirrored_median=("mirrored", lambda s: round(float(s.median()), 2)),
                   pct_inside_after_mirror=("mirrored", lambda s: round(float((s < 0).mean() * 100), 1)))

# Edge-convention check on Statcast's own 2025 zone (rulebook edge) -- should stay ~99.9%
statcast_in_zone = d25["zone"].astype(float).between(1, 9)
agree = round(float((statcast_in_zone == d25["in_zone_statcast_sz"]).mean() * 100), 2)

# How many 2025 pitches change in/out of zone under the 2026-format zone?
our_in_zone = d25["z25"].str.startswith("Z")
flip = {"in_2025_zone_but_out_of_2026_format":
            round(float((d25.in_zone_statcast_sz & ~our_in_zone).mean() * 100), 2),
        "out_of_2025_zone_but_in_2026_format":
            round(float((~d25.in_zone_statcast_sz & our_in_zone).mean() * 100), 2)}

# Cell-by-cell check against Statcast's zone 1..9 (catcher's view, 1 = top-left from the catcher).
# For RHB the catcher's-view left is inside, so Statcast 1..9 should equal our Z1..Z9 when both
# use Statcast's own zone (so no mirroring and no 2026-format zone here).
rhb = d25[d25.stand.eq("R") & statcast_in_zone & d25.in_zone_statcast_sz]
top_ft, bot_ft = rhb["sz_top"].astype(float), rhb["sz_bot"].astype(float)
u_sc = rhb["plate_x"].astype(float).values * 12 / THIRD_W_IN
v_sc = (3 * (rhb["plate_z"].astype(float) - (bot_ft - R_FT)) / ((top_ft - bot_ft) + 2 * R_FT)).values
rhb = rhb.assign(z_sc=assign_zone(u_sc, v_sc))
rhb = rhb[rhb.z_sc.str.startswith("Z")]
cell_agree_rhb = round(float((rhb["zone"].astype(int).astype(str) == rhb["z_sc"].str[1:]).mean()
                             * 100), 2)

# League table by zone, 2025
summary = d25.groupby("z25").agg(pitches=("swing", "size"), swing_rate=("swing", "mean"),
                                 whiffs=("whiff", "sum"), swings=("swing", "sum"),
                                 bip=("bip", "sum")).reindex(ZONES)
summary["share_pct"] = (summary.pitches / summary.pitches.sum() * 100).round(2)
summary["swing_rate"] = (summary.swing_rate * 100).round(1)
summary["whiff_per_swing"] = (summary.whiffs / summary.swings * 100).round(1)
summary = summary[["share_pct", "pitches", "swing_rate", "whiff_per_swing", "bip"]]
summary.to_csv(OUT / "zone29_league_2025.csv")

# ---------------------------------------------------------------------------
# Density per batter-zone, prior season + season-to-date
# ---------------------------------------------------------------------------
AREAS = [("all 29", ""), ("strike zone (9)", "Z"), ("chase ring (16)", "C"), ("waste (4)", "W")]
allp = pd.concat(data.values(), ignore_index=True)
pa_model = {y: pd.read_parquet(INTERIM / f"pa_model_{y}.parquet", columns=["batter", "game_date"])
            for y in EVAL}
rows = []
for season, dates in EVAL.items():
    for d in dates:
        D = pd.Timestamp(d)
        win = allp[(allp.season == season - 1) | ((allp.season == season) & (allp.game_date < D))]
        pm = pa_model[season]
        batters = np.sort(pm.loc[pd.to_datetime(pm.game_date) >= D, "batter"].unique())
        win = win[win.batter.isin(batters)]
        counts = win.groupby(["batter", "z25"]).agg(pitches=("swing", "size"),
                                                    swings=("swing", "sum"),
                                                    contacts=("contact", "sum"),
                                                    bip=("bip", "sum"))
        every_cell = pd.MultiIndex.from_product([batters, ZONES], names=["batter", "z25"])
        full = counts.reindex(every_cell, fill_value=0)               # include empty cells as 0
        zone_labels = full.index.get_level_values("z25")
        for m in ["pitches", "swings", "contacts", "bip"]:
            values = full[m].values.astype(float)
            for area, prefix in AREAS:
                sel = zone_labels.str.startswith(prefix) if prefix else np.ones(len(full), bool)
                x = values[sel]
                rows.append({"season": season, "date": d, "metric": m, "area": area,
                             "batters": len(batters),
                             "median_per_cell": float(np.median(x)),
                             "mean_per_cell": round(float(x.mean()), 1),
                             "pct_cells_0": round(float((x == 0).mean() * 100), 1),
                             "pct_cells_ge10": round(float((x >= 10).mean() * 100), 1),
                             "pct_cells_ge30": round(float((x >= 30).mean() * 100), 1)})
dens = pd.DataFrame(rows)
dens.to_csv(OUT / "zone29_density.csv", index=False)

# ---------------------------------------------------------------------------
# Figure: the 29-zone layout drawn to scale with league swing rate (dataviz: sequential blue,
# ink text, thin white cell gaps). Waste cells are drawn as bands; they extend to infinity.
# ---------------------------------------------------------------------------
cmap = LinearSegmentedColormap.from_list("ref_blue", BLUES)
apply_style(font_size=9)
fig, axes = plt.subplots(1, 2, figsize=(12, 6.2))
panels = [("swing_rate", "League swing rate by zone, 2025 (%)", "{:.0f}%"),
          ("share_pct", "Share of all pitches by zone, 2025 (%)", "{:.1f}%")]
for ax, (col, title, fmt) in zip(axes, panels):
    vals = summary[col]
    norm = plt.Normalize(vals.min(), vals.max())
    for zone, (x0, y0, w, h) in zone_rects().items():
        ax.add_patch(Rectangle((x0, y0), w, h, facecolor=cmap(norm(vals[zone])),
                               edgecolor="#ffffff", linewidth=2))
        ax.text(x0 + w / 2, y0 + h / 2, f"{zone}\n" + fmt.format(vals[zone]), ha="center",
                va="center", fontsize=7.5, color="#ffffff" if norm(vals[zone]) > 0.55 else INK)
    ax.add_patch(Rectangle((-1.5, 0), 3, 3, fill=False, edgecolor=INK, linewidth=1.6))
    ax.set_xlim(-3.6, 3.6)
    ax.set_ylim(-2.1, 5.1)
    # One unit = one zone-third in each direction, so scale the axes to real inches
    ax.set_aspect(THIRD_W_IN / ((MEAN_ZONE_HEIGHT_IN + 2 * R_BALL_IN) / 3))
    ax.set_xticks([-2.5, -1.5, 0, 1.5, 2.5])
    ax.set_xticklabels(["", "inside", "", "away", ""])
    ax.set_yticks([0, 3])
    ax.set_yticklabels(["zone\nbottom", "zone\ntop"])
    style_map_axes(ax)
    ax.set_title(title, loc="left", fontsize=10)
fig.suptitle("29-zone layout (batter's view, LHB mirrored, rulebook edge, 2026-format zone): "
             "9 strike zone, 16 chase ring, 4 waste. "
             "Waste cells drawn as bands; they extend to infinity.", x=0.01, ha="left", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "zone29_layout_league_2025.png", dpi=150)

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
print("=== mirroring check: hit-by-pitch location ===\n", hbp_check)
print(f"\nin-zone agreement with Statcast `zone` 1-9: {agree}% of pitches; "
      f"cell-by-cell agreement for RHB in-zone pitches: {cell_agree_rhb}%  "
      f"(both on Statcast's own 2025 zone)")
print("2025 pitches whose in/out-of-zone status changes under the 2026-format zone:", flip)
print("\n=== league 2025 by zone ===\n", summary)
print("\n=== density, Jun 15 and Apr 15 ===\n",
      dens[dens.date.isin(["2021-04-15", "2025-04-15", "2025-06-15", "2025-09-01"])]
      .to_string(index=False))
