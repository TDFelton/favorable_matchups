"""
Phase 0 -- Environment and download (DATA 442 final project, data check)
=========================================================================

What this script does
---------------------
1. For each season 2019-2026, fetches the official MLB schedule from the MLB Stats API
   (regular season R + postseason F/D/L/W) and saves it as JSON. The schedule is the
   ground truth for "which games were played", which is how we detect missing data.
2. Downloads Statcast pitch-by-pitch data with `pybaseball.statcast(day, day)` for every
   date that appears on that schedule. Each day is cached as its own parquet file in
   data/raw/_days/, so an interrupted download can resume without re-pulling anything.
3. Combines the days into ONE parquet per season: data/raw/statcast_<year>.parquet.
   (Per CLAUDE_NN.md rule 7: a season already combined is never re-downloaded. The per-day
   cache was deleted on 2026-11-26 once every season file existed.)
4. Writes logs:
     logs/phase0_days.csv     -- rows per day (to catch days that hit Savant's row cap)
     logs/phase0_seasons.csv  -- rows, games, game_type counts per season
     logs/phase0_games_reconcile.csv -- per-game: on schedule? in Statcast? pitch count

Nothing is filtered here. Spring training (game_type 'S') rows that Savant returns on these
dates are KEPT in the raw files so Phase 1 can count and then remove them.

Run:
    python phase0_download.py
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

import pybaseball
import pybaseball.datasources.statcast as statcast_ds

from common import LOGS, RAW, SCHED, SEASONS

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
GAME_TYPES = "R,F,D,L,W"                     # regular season + all postseason rounds
PLAYED_STATES = {"Final", "Completed Early", "Game Over"}   # schedule statuses = "game happened"
N_WORKERS = 2                                # parallel day requests (lowered from 4 after
                                             # connection errors on 2025-11-25)
MAX_RETRIES = 6
HTTP_TIMEOUT = 180                           # seconds; pybaseball itself uses timeout=None
SAVANT_ROW_CAP = 25_000                      # a single Savant CSV export is capped; flag days near it

DAYS = RAW / "_days"                         # per-day cache (resume support), created on demand
for path in (RAW, SCHED, LOGS):
    path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Shim: give pybaseball's HTTP call a timeout.
# pybaseball 2.2.7 calls requests.get(url, timeout=None), which can hang forever on a bad
# connection. We swap the `requests` object that module sees for a tiny wrapper that forces a
# finite timeout. Nothing else changes.
# ---------------------------------------------------------------------------
class _RequestsWithTimeout:
    def __getattr__(self, name):
        return getattr(requests, name)

    @staticmethod
    def get(url, *args, **kwargs):
        kwargs["timeout"] = HTTP_TIMEOUT
        return requests.get(url, *args, **kwargs)


statcast_ds.requests = _RequestsWithTimeout()


# ---------------------------------------------------------------------------
# Step 1: official schedule (ground truth for which games were played)
# ---------------------------------------------------------------------------
def get_schedule(year: int) -> pd.DataFrame:
    """Return one row per (gamePk, schedule date) for the season. Cached as JSON."""
    path = SCHED / f"schedule_{year}.json"
    if not path.exists():
        response = requests.get("https://statsapi.mlb.com/api/v1/schedule",
                                params={"sportId": 1, "season": year, "gameType": GAME_TYPES},
                                timeout=HTTP_TIMEOUT)
        response.raise_for_status()
        path.write_text(response.text, encoding="utf-8")

    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for day in data["dates"]:
        for game in day["games"]:
            rows.append({
                "game_pk": game["gamePk"],
                "sched_date": day["date"],                     # date this listing appears under
                "official_date": game.get("officialDate"),
                "game_type": game["gameType"],
                "status": game["status"]["detailedState"],
                "double_header": game.get("doubleHeader"),
                "game_number": game.get("gameNumber"),
                "resumed_from": game.get("resumedFrom"),       # suspended game resumed on this date
                "rescheduled_from": game.get("rescheduledFrom"),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 2: one day of Statcast, cached to parquet
# ---------------------------------------------------------------------------
def fetch_day(day: str, year: int) -> dict:
    """Download one day via pybaseball.statcast and cache it. Returns a log record."""
    out = DAYS / str(year) / f"{day}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():                                           # cached: never re-download
        n_rows = pd.read_parquet(out, columns=["game_pk"]).shape[0]
        return {"date": day, "rows": n_rows, "status": "cached", "attempts": 0, "error": ""}

    last_err = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = pybaseball.statcast(start_dt=day, end_dt=day, verbose=False, parallel=False)
            if df is None or df.empty:                         # off day: write an empty marker file
                df = pd.DataFrame({"game_pk": pd.Series([], dtype="Int64")})
            df.to_parquet(out, index=False)
            return {"date": day, "rows": len(df), "status": "downloaded",
                    "attempts": attempt, "error": ""}
        except Exception as e:                                 # network error, Savant error page, ...
            msg = f"{type(e).__name__}: {e}"
            # Long tracebacks: keep the start and the end (the root cause is usually at the end)
            last_err = msg[:120] + " ... " + msg[-200:] if len(msg) > 320 else msg
            time.sleep(15 * attempt)                           # back off: 15s, 30s, ... 90s
    return {"date": day, "rows": -1, "status": "FAILED", "attempts": MAX_RETRIES, "error": last_err}


# ---------------------------------------------------------------------------
# Step 3: combine cached days into one season file
# ---------------------------------------------------------------------------
def combine_season(year: int, days: list[str]) -> pd.DataFrame:
    frames = []
    for day in days:
        df = pd.read_parquet(DAYS / str(year) / f"{day}.parquet")    # all columns: this IS the raw file
        if len(df):
            frames.append(df)
    season = pd.concat(frames, ignore_index=True)

    # Days can disagree on dtype when a column is entirely null on some day (e.g. Int64 vs
    # Float64). Re-infer once on the full season so the parquet schema is clean.
    season = season.convert_dtypes(convert_string=False)
    for col in season.columns[season.dtypes == object]:            # leftover mixed-type columns
        season[col] = season[col].astype("string")

    season = season.sort_values(["game_date", "game_pk", "at_bat_number", "pitch_number"])
    return season.reset_index(drop=True)


def download_season(year: int, days: list[str], t_start: float) -> list[dict]:
    """Fetch every day in parallel (cached days are skipped); return one log record per day."""
    results = []
    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(fetch_day, day, year): day for day in days}
        for i, future in enumerate(as_completed(futures), 1):
            record = future.result()
            record["season"] = year
            results.append(record)
            if record["status"] == "FAILED":
                print(f"  FAILED {record['date']}: {record['error']}", flush=True)
            if i % 25 == 0 or i == len(days):
                print(f"  {year}: {i}/{len(days)} days done "
                      f"({time.time() - t_start:.0f}s elapsed)", flush=True)
    return results


def reconcile(year: int, sched: pd.DataFrame, season: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Per-game comparison of the schedule with Statcast, plus a one-row season summary."""
    played = sched[sched["status"].isin(PLAYED_STATES)].drop_duplicates("game_pk")
    statcast_games = season.groupby("game_pk").agg(pitches=("game_type", "size"),
                                                   sc_game_type=("game_type", "first"),
                                                   sc_first_date=("game_date", "min"),
                                                   sc_last_date=("game_date", "max")).reset_index()

    recon = played[["game_pk", "official_date", "game_type", "status"]].merge(
        statcast_games, on="game_pk", how="outer", indicator=True)
    recon["season"] = year
    recon["where"] = recon["_merge"].map({"both": "both", "left_only": "schedule_only",
                                          "right_only": "statcast_only"})
    recon = recon.drop(columns="_merge")

    # Spring-training games are not on the schedule we pulled, so leave them out of the counts
    non_spring = recon[recon["sc_game_type"].fillna("") != "S"]
    game_type_counts = season["game_type"].value_counts().to_dict()
    summary = {
        "season": year,
        "rows_total": len(season),
        "rows_excl_spring": int((season["game_type"] != "S").sum()),
        "first_date": str(season["game_date"].min())[:10],
        "last_date": str(season["game_date"].max())[:10],
        "statcast_games_excl_spring": int((statcast_games["sc_game_type"] != "S").sum()),
        "schedule_games_played": len(played),
        "games_missing_from_statcast": int((non_spring["where"] == "schedule_only").sum()),
        "non_spring_games_not_on_schedule": int((non_spring["where"] == "statcast_only").sum()),
        "games_under_100_pitches": int(((non_spring["where"] == "both")
                                        & (non_spring["pitches"] < 100)).sum()),
        **{f"gt_{k}": v for k, v in sorted(game_type_counts.items())},
    }
    return recon, summary


def main():
    day_logs, season_logs, recon_frames = [], [], []
    t_start = time.time()

    for year in SEASONS:
        out_season = RAW / f"statcast_{year}.parquet"
        sched = get_schedule(year)
        days = sorted(sched["sched_date"].unique())
        print(f"\n=== {year}: {len(days)} schedule dates ({days[0]} .. {days[-1]}), "
              f"{sched['game_pk'].nunique()} unique gamePks on schedule", flush=True)

        if out_season.exists():
            print(f"{year}: season file already cached -> skipping download", flush=True)
        else:
            results = download_season(year, days, t_start)
            day_logs.extend(results)
            failed = [r for r in results if r["status"] == "FAILED"]
            if failed:
                print(f"{year}: {len(failed)} day(s) FAILED -> season file NOT written; "
                      f"rerun to retry", flush=True)
                continue
            season = combine_season(year, days)
            season.to_parquet(out_season, index=False)
            print(f"{year}: wrote {out_season.name}  rows={len(season):,}", flush=True)

        # Season summary + reconciliation against the schedule
        season = pd.read_parquet(out_season, columns=["game_pk", "game_date", "game_type"])
        recon, summary = reconcile(year, sched, season)
        recon_frames.append(recon)
        season_logs.append(summary)
        print(f"{year}: summary {summary}", flush=True)

    # Write logs (day logs are appended so resumed runs keep their history)
    if day_logs:
        day_log = pd.DataFrame(day_logs)
        day_log_path = LOGS / "phase0_days.csv"
        day_log.to_csv(day_log_path, mode="a", header=not day_log_path.exists(), index=False)
        near_cap = day_log[day_log["rows"] >= 0.8 * SAVANT_ROW_CAP]
        print(f"\nMax rows in a single day: {day_log['rows'].max():,}  "
              f"(days >= 80% of cap: {len(near_cap)})")
    pd.DataFrame(season_logs).to_csv(LOGS / "phase0_seasons.csv", index=False)
    if recon_frames:
        pd.concat(recon_frames, ignore_index=True).to_csv(LOGS / "phase0_games_reconcile.csv",
                                                          index=False)
    print(f"\nDone in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
