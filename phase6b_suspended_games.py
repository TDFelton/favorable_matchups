"""
Phase 6b -- Re-date the resumed part of suspended games (decided by Thomas 2026-11-26)
======================================================================================

Statcast dates every pitch of a suspended game to the ORIGINAL date. For workload features we need
the date each pitch was actually thrown. Source: MLB live game feed
    https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live
which gives, per plate appearance, `about.startTime` (UTC) and `about.atBatIndex` (0-based), and in
gameData.datetime the `resumeDateTime` (UTC) and `resumeDate` (local official date of resumption).

Rule: a PA belongs to the resumption date if startTime >= resumeDateTime - 2 h, else to the
original date. Verified by matching each feed PA (atBatIndex + 1) to Statcast at_bat_number on the
batter and pitcher ids.

Run this BEFORE phase6_workload.py (which reads its output).
Feeds cached in data/external/game_feeds/<game_pk>.json (never re-downloaded).
Output: data/interim/suspended_pa_dates.csv  (game_pk, at_bat_number, actual_date, part)
        outputs/phase6/suspended_games_split.csv
"""

import json
import time

import pandas as pd

from common import EXT, INTERIM, RAW, get_with_retry, out_dir, schedule_games

FEEDS = EXT / "game_feeds"
FEEDS.mkdir(parents=True, exist_ok=True)
OUT = INTERIM / "suspended_pa_dates.csv"
REPORT_DIR = out_dir("phase6")


def live_feed(game_pk: int) -> dict:
    """The MLB live feed for one game (cached; retries with backoff for the flaky Wi-Fi)."""
    path = FEEDS / f"{game_pk}.json"
    if not path.exists():
        response = get_with_retry(f"https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live",
                                  tries=6, timeout=60, wait=lambda k: 15 * k, label=f"{game_pk}: ")
        path.write_bytes(response.content)
        time.sleep(0.5)
    return json.loads(path.read_text(encoding="utf-8"))


# Suspended games = schedule listings with resumeDate / resumedFrom
suspended = {game["gamePk"]: year for year, _, game in schedule_games()
             if game.get("resumeDate") or game.get("resumedFrom")}
print(f"{len(suspended)} suspended games")

statcast = {}                   # season -> Statcast PA columns (read each season once)
rows, report = [], []
for game_pk, year in sorted(suspended.items()):
    feed = live_feed(game_pk)
    times = feed["gameData"]["datetime"]
    original_date, resume_date = times.get("originalDate"), times.get("resumeDate")
    cutoff = pd.Timestamp(times.get("resumeDateTime")) - pd.Timedelta(hours=2)

    # One row per PA in the feed: when it started, and who batted / pitched
    plays = pd.DataFrame([{
        "game_pk": game_pk,
        "at_bat_number": play["about"]["atBatIndex"] + 1,
        "start": pd.Timestamp(play["about"]["startTime"]),
        "feed_batter": play["matchup"]["batter"]["id"],
        "feed_pitcher": play["matchup"]["pitcher"]["id"],
    } for play in feed["liveData"]["plays"]["allPlays"]])
    plays["part"] = (plays["start"] >= cutoff).map({True: "resumed", False: "original"})
    plays["actual_date"] = plays["part"].map({"resumed": resume_date, "original": original_date})

    # Match to Statcast PAs (last pitch of each PA) and check the ids agree
    if year not in statcast:
        statcast[year] = pd.read_parquet(RAW / f"statcast_{year}.parquet",
                                         columns=["game_pk", "at_bat_number", "batter", "pitcher",
                                                  "game_date"])
    sc = statcast[year]
    sc = sc[sc.game_pk == game_pk].drop_duplicates("at_bat_number", keep="last")
    merged = sc.merge(plays, on=["game_pk", "at_bat_number"], how="left")
    ids_match = (merged.batter == merged.feed_batter) & (merged.pitcher == merged.feed_pitcher)
    report.append({"game_pk": game_pk, "original": original_date, "resumed": resume_date,
                   "statcast_date": str(sc.game_date.iloc[0])[:10],
                   "statcast_PAs": len(sc), "feed_PAs": len(plays),
                   "PAs_original": int((merged.part == "original").sum()),
                   "PAs_resumed": int((merged.part == "resumed").sum()),
                   "id_match_pct": round(ids_match.mean() * 100, 1),
                   "pitchers_in_both_parts": int(merged.groupby("pitcher").part.nunique().gt(1).sum())})
    rows.append(merged[["game_pk", "at_bat_number", "actual_date", "part"]])

pd.concat(rows).to_csv(OUT, index=False)
report = pd.DataFrame(report)
report.to_csv(REPORT_DIR / "suspended_games_split.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 50)
print(report.to_string(index=False))
print("\nall PAs matched on batter+pitcher:", bool((report.id_match_pct == 100).all()),
      "| statcast date == original date for all:",
      bool((report.statcast_date == report.original).all()))
