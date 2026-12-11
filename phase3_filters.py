"""
Phase 3 -- Filters (DATA 442 final project, data check)
=======================================================

Counts, by season, how many PAs each filter removes -- standalone and in sequence -- and
writes the final PA table the model will use. Filters (CLAUDE_NN.md Section 3 + decisions):

  Phase 2 drops (decided 2026-11-25):
    - not a completed PA: events == 'truncated_pa' or no event on the last pitch
    - catcher's interference (events == 'catcher_interf')
    - contact PA with no estimated_woba_using_speedangle
  Phase 3 filters:
    - intentional walk: events == 'intent_walk'
        (verified on 2025: matches "intentionally walks" in `des` 595/595, no mismatches)
    - bunt: the PA-ending pitch is a bunt, i.e. any of
        events in {sac_bunt, sac_bunt_double_play}
        description in {foul_bunt, missed_bunt, bunt_foul_tip}   (bunt strikeouts)
        description == 'hit_into_play' and 'bunt' in `des`        (bunt hits / bunt outs)
      (PA level, so it also checks `events`; the pitch-level bunt rule in common.is_bunt_pitch
      does not need to.)
    - position player pitching (decided 2026-11-25), per pitcher-season:
        season mean release_speed < 75 mph  OR  MLB API primaryPosition not in {P, TWP},
        EXCEPT pitchers whose most common pitch_type that season is KN (knuckleball) -- the
        exception overrides only the velocity flag, never the API flag.
    - pitcher batting (decided 2026-11-25: drop): batter pitched in MLB that season, is not a
        flagged position player that season, and is not Ohtani (two-way; kept in both roles)
    - non-contact PA with no estimated_woba (decided 2026-11-25: drop)

Target (decided 2026-11-25, option B): estimated_woba_using_speedangle on every remaining PA.

Outputs: outputs/phase3/*.csv, data/interim/pa_model_<year>.parquet
"""

import pandas as pd

from common import BUNT_DESC, EXT, INTERIM, OHTANI, SEASONS, load_season, out_dir

OUT = out_dir("phase3")
PA_KEY = ["game_pk", "at_bat_number", "pitch_number"]

people = pd.read_csv(EXT / "pitcher_people.csv").set_index("player_id")
api_pitchers = set(people.index[people["primary_pos_abbr"] == "P"])     # for the edge-case table


def position_player_seasons(raw: pd.DataFrame, year: int) -> pd.DataFrame:
    """One row per pitcher-season with the inputs to the position-player rule and the verdict."""
    g = raw.groupby("pitcher").agg(
        pitches=("release_speed", "size"),
        games=("game_pk", "nunique"),
        mean_velo=("release_speed", lambda s: s.astype(float).mean()),
        top_pitch=("pitch_type", lambda s: s.mode().iloc[0] if s.notna().any() else pd.NA),
        name=("player_name", "first"),
    )
    g["api_pos"] = people.reindex(g.index)["primary_pos_abbr"].values
    g["flag_velo"] = g["mean_velo"] < 75
    g["flag_api"] = ~g["api_pos"].isin(["P", "TWP"])
    g["knuckleballer"] = g["top_pitch"].eq("KN").fillna(False).astype(bool)
    # The KN exception only overrides the VELOCITY flag (it exists to protect real knuckleballers
    # like Steven Wright, API = P). Position players whose lobs get labelled KN (e.g. Luke Maile
    # 2021) are still caught by the API flag. Clarified 2026-11-25 after the first run showed
    # 3 such cases.
    g["position_player"] = g["flag_api"] | (g["flag_velo"].fillna(False) & ~g["knuckleballer"])
    g["season"] = year
    return g.reset_index()


def filter_flags(pa: pd.DataFrame, pps: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per filter rule (True = this rule removes the PA).

    The column order is the order of the sequential waterfall.
    """
    events, description = pa["events"], pa["description"]
    des = pa["des"].fillna("").str.lower()
    xwoba = pa["estimated_woba_using_speedangle"]
    pos_players = set(pps.loc[pps["position_player"], "pitcher"])
    # "Real pitcher this season" = pitched in MLB this season, not flagged as a position player
    # this season, and not Ohtani (two-way: kept in both roles)
    real_pitchers = set(pps.loc[~pps["position_player"], "pitcher"]) - {OHTANI}

    flags = pd.DataFrame(index=pa.index)
    flags["not_completed_pa"] = events.isna() | events.eq("truncated_pa")
    flags["catcher_interf"] = events.eq("catcher_interf")
    flags["intent_walk"] = events.eq("intent_walk")
    flags["bunt"] = (events.isin(["sac_bunt", "sac_bunt_double_play"])
                     | description.isin(BUNT_DESC)
                     | (description.eq("hit_into_play") & des.str.contains("bunt")))
    flags["position_player_pitching"] = pa["pitcher"].isin(pos_players)
    flags["pitcher_batting"] = pa["batter"].isin(real_pitchers)
    # Contact PA missing xwOBA -- counted only among PAs that survive the rules above
    flags["contact_missing_xwoba"] = pa["is_contact"] & xwoba.isna()
    flags["noncontact_missing_target"] = ~pa["is_contact"] & xwoba.isna()
    return flags.fillna(False).astype(bool)


waterfall, standalone, pp_all, edge = [], [], [], []
for y in SEASONS:
    raw = load_season(y, ["game_type", "game_pk", "at_bat_number", "pitch_number", "pitcher",
                          "player_name", "release_speed", "pitch_type", "des"])
    pps = position_player_seasons(raw, y)
    pp_all.append(pps)

    # PA table from Phase 2 + the des text of the last pitch (needed for bunt detection)
    pa = pd.read_parquet(INTERIM / f"pa_{y}.parquet")
    pa = pa.merge(raw[PA_KEY + ["des"]], on=PA_KEY, how="left")
    flags = filter_flags(pa, pps)

    # Standalone counts: each rule on its own
    standalone.append({"season": y, "PAs": len(pa), **{c: int(flags[c].sum()) for c in flags}})

    # Sequential waterfall: each rule only counts PAs that survived the rules before it
    keep = pd.Series(True, index=pa.index)
    row = {"season": y, "start": len(pa)}
    for rule in flags.columns:
        row[f"-{rule}"] = int((keep & flags[rule]).sum())
        keep &= ~flags[rule]
    row["final"] = int(keep.sum())
    row["final_pct_of_start"] = round(keep.mean() * 100, 2)
    # Sanity check (0 by construction): does any final PA still lack a target?
    row["final_missing_target"] = int(pa.loc[keep, "estimated_woba_using_speedangle"].isna().sum())
    waterfall.append(row)

    # Final model table, with the option-B target
    final = pa[keep].copy()
    final["target"] = final["estimated_woba_using_speedangle"].astype(float)
    final.drop(columns=["des", "target_source", "in_denom"]) \
         .to_parquet(INTERIM / f"pa_model_{y}.parquet", index=False)

    # ---- edge cases ----
    velo = pps["flag_velo"].fillna(False)
    by_velo_only = set(pps.loc[velo & ~pps.flag_api & pps.position_player, "pitcher"])
    by_api_only = set(pps.loc[~velo & pps.flag_api & pps.position_player, "pitcher"])
    edge.append({
        "season": y,
        "final_PAs_with_pitcher_batting": int(final["batter"].isin(api_pitchers).sum()),
        "final_PAs_ohtani_pitching": int(final["pitcher"].eq(OHTANI).sum()),
        "final_PAs_ohtani_batting": int(final["batter"].eq(OHTANI).sum()),
        "PAs_vs_position_players_by_velo_only": int(pa["pitcher"].isin(by_velo_only).sum()),
        "PAs_vs_position_players_by_api_only": int(pa["pitcher"].isin(by_api_only).sum()),
        "knuckleball_exceptions": "; ".join(pps.loc[pps.knuckleballer & velo & ~pps.flag_api,
                                                    "name"]),
    })
    print(f"{y}: start {len(pa):,} -> final {keep.sum():,}", flush=True)

waterfall, standalone, edge = pd.DataFrame(waterfall), pd.DataFrame(standalone), pd.DataFrame(edge)
pp_all = pd.concat(pp_all, ignore_index=True)
waterfall.to_csv(OUT / "filter_waterfall.csv", index=False)
standalone.to_csv(OUT / "filter_standalone_counts.csv", index=False)
edge.to_csv(OUT / "edge_cases.csv", index=False)
# flag_velo is written with its missing values, so the fill above is local only
pp_all.to_csv(OUT / "pitcher_seasons_position_rule.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 80)
print("\n=== sequential waterfall ===\n", waterfall.T.to_string())
print("\n=== standalone counts ===\n", standalone.T.to_string())
print("\n=== edge cases ===\n", edge.T.to_string())

flagged = pp_all[pp_all.position_player]
velo = flagged.flag_velo.fillna(False)
print("\n=== position-player seasons flagged:", len(flagged),
      "| by reason: velo only", int((velo & ~flagged.flag_api).sum()),
      "| api only", int((~velo & flagged.flag_api).sum()),
      "| both", int((velo & flagged.flag_api).sum()))
SHOW = ["season", "name", "api_pos", "games", "pitches", "mean_velo", "top_pitch"]
print("flagged with the most pitches:\n",
      flagged.sort_values("pitches", ascending=False).head(8)[SHOW].round(1).to_string(index=False))
print("\nflagged by velocity only (API says P/TWP):\n",
      flagged[velo & ~flagged.flag_api][SHOW].round(1).to_string(index=False))
