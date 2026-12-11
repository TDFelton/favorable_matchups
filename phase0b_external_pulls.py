"""
Phase 0b -- External (non-Statcast-pitch) data pulls
====================================================

Pulls the supporting datasets the data check needs, all cached to data/external/:

1. pitcher_people.csv
   MLB Stats API /api/v1/people for every pitcher ID in the 2019-2026 Statcast files
   (spring training excluded). Keeps primaryPosition (code/abbreviation/type) and pitchHand.
   CAUTION: primaryPosition is the player's CURRENT primary position, not per season.

2. savant_xstats_batter_<year>.csv  (2019-2026)
   Savant expected-statistics leaderboard (batters), minimum 1 PA, via
   pybaseball.statcast_batter_expected_stats. Used in Phase 2 to check our xwOBA target.

3. savant_arm_angle_<year>.csv  (2020-2026; arm angle does not exist before 2020-07-23)
   Savant pitcher arm angle leaderboard, CSV export, min=1.
   Verified on 2020: this leaderboard is the per-pitcher mean of the pitch-level
   `arm_angle` column (regular season only), so it is a cross-check, not new information.

4. batter_heights.csv
   MLB listed height for every batter in the 2019-2026 Statcast files (game types R/F/D/L/W).
   Used by phase5c_zone_reference.py for batters who did not bat in 2026.
   (Pulled by hand on 2026-11-26 and moved into this script afterwards; the ID set and the
   height parsing were checked against the cached file.)

Every file is skipped if it already exists (never re-download).
"""

import io
import re
import time

import pandas as pd
from pybaseball import statcast_batter_expected_stats

from common import EXT, KEEP_TYPES, RAW, SEASONS, get_with_retry

EXT.mkdir(parents=True, exist_ok=True)
TIMEOUT = 120
PEOPLE_URL = "https://statsapi.mlb.com/api/v1/people"


def statcast_ids(column: str, keep_types_only: bool) -> list[int]:
    """Sorted unique ids in one Statcast column across 2019-2026, spring training excluded.

    keep_types_only=False keeps every game type except "S" (how the pitcher list was built);
    True keeps only R/F/D/L/W (how the batter-height list was built). Both are kept as pulled.
    """
    ids = set()
    for year in SEASONS:
        df = pd.read_parquet(RAW / f"statcast_{year}.parquet", columns=[column, "game_type"])
        if keep_types_only:
            keep = df["game_type"].isin(KEEP_TYPES)
        else:
            keep = df["game_type"] != "S"
        ids |= set(df.loc[keep, column].dropna().astype(int))
    return sorted(ids)


def people_records(ids: list[int]) -> list[dict]:
    """MLB API person records, 100 ids per request (the API takes a comma-separated list)."""
    records = []
    for i in range(0, len(ids), 100):
        batch = ids[i:i + 100]
        response = get_with_retry(PEOPLE_URL, params={"personIds": ",".join(map(str, batch))},
                                  timeout=TIMEOUT)
        records += response.json().get("people", [])
        time.sleep(0.3)
    return records


# ---------------------------------------------------------------------------
# 1. Pitcher primary positions (MLB Stats API)
# ---------------------------------------------------------------------------
def pull_pitcher_people():
    out = EXT / "pitcher_people.csv"
    if out.exists():
        print(f"[people] cached: {out.name}")
        return
    ids = statcast_ids("pitcher", keep_types_only=False)
    print(f"[people] {len(ids)} unique pitcher IDs (2019-2026, excl. spring)")

    rows = []
    for person in people_records(ids):
        position = person.get("primaryPosition", {}) or {}
        rows.append({
            "player_id": person["id"],
            "full_name": person.get("fullName"),
            "primary_pos_code": position.get("code"),
            "primary_pos_abbr": position.get("abbreviation"),
            "primary_pos_type": position.get("type"),
            "pitch_hand": (person.get("pitchHand") or {}).get("code"),
            "bat_side": (person.get("batSide") or {}).get("code"),
            "mlb_debut": person.get("mlbDebutDate"),
        })
    people = pd.DataFrame(rows)
    missing = sorted(set(ids) - set(people["player_id"]))
    people.to_csv(out, index=False)
    print(f"[people] wrote {out.name}: {len(people)} rows; "
          f"IDs not returned by API: {len(missing)} {missing[:10]}")


# ---------------------------------------------------------------------------
# 2. Savant expected stats (batters)
# ---------------------------------------------------------------------------
def pull_xstats():
    for year in SEASONS:
        out = EXT / f"savant_xstats_batter_{year}.csv"
        if out.exists():
            print(f"[xstats] cached: {out.name}")
            continue
        for k in range(1, 6):                       # pybaseball call, so retry by hand
            try:
                df = statcast_batter_expected_stats(year, minPA=1)
                break
            except Exception as e:
                if k == 5:
                    raise
                print(f"   retry {k} after {type(e).__name__}", flush=True)
                time.sleep(10 * k)
        df.to_csv(out, index=False)
        min_pa = df["pa"].min() if "pa" in df else "?"
        print(f"[xstats] wrote {out.name}: {len(df)} batters, min pa={min_pa}")
        time.sleep(1)


# ---------------------------------------------------------------------------
# 3. Savant pitcher arm angle leaderboard
# ---------------------------------------------------------------------------
def pull_arm_angles():
    for year in range(2020, 2027):
        out = EXT / f"savant_arm_angle_{year}.csv"
        if out.exists():
            print(f"[arm] cached: {out.name}")
            continue
        response = get_with_retry("https://baseballsavant.mlb.com/leaderboard/pitcher-arm-angles",
                                  params={"season": year, "min": 1, "csv": "true"},
                                  timeout=TIMEOUT)
        df = pd.read_csv(io.StringIO(response.content.decode("utf-8-sig")))
        if df.empty or "ball_angle" not in df.columns:
            raise RuntimeError(f"arm angle {year}: unexpected response "
                               f"({len(response.content)} bytes)")
        df.to_csv(out, index=False)
        print(f"[arm] wrote {out.name}: {len(df)} rows, {df['pitcher'].nunique()} pitchers, "
              f"n_pitches sum={df['n_pitches'].sum():,}")
        time.sleep(1)


# ---------------------------------------------------------------------------
# 4. Batter listed heights (MLB Stats API)
# ---------------------------------------------------------------------------
def height_to_inches(height_str):
    """MLB API height such as 6' 2" -> 74. Returns None if the field is missing."""
    match = re.match(r"(\d+)' (\d+)\"", height_str or "")
    return int(match.group(1)) * 12 + int(match.group(2)) if match else None


def pull_batter_heights():
    out = EXT / "batter_heights.csv"
    if out.exists():
        print(f"[heights] cached: {out.name}")
        return
    ids = statcast_ids("batter", keep_types_only=True)
    print(f"[heights] {len(ids)} unique batter IDs (2019-2026, R/F/D/L/W)")
    rows = [{"player_id": person["id"],
             "height_str": person.get("height"),
             "height_in": height_to_inches(person.get("height"))}
            for person in people_records(ids)]
    heights = pd.DataFrame(rows)
    heights.to_csv(out, index=False)
    print(f"[heights] wrote {out.name}: {len(heights)} rows, "
          f"missing height: {heights['height_in'].isna().sum()}")


if __name__ == "__main__":
    pull_pitcher_people()
    pull_xstats()
    pull_arm_angles()
    pull_batter_heights()
