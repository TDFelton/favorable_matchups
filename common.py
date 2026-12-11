"""
Shared definitions for the phase scripts (DATA 442 final project, bullpen matchup model)
========================================================================================

Only things that are IDENTICAL in every script that uses them live here:
  * project paths and the season range
  * the game types we keep, and the pitch-description sets used by more than one script
  * small loaders (one season of Statcast, the position-player list, the MLB schedule)
  * the 29-zone location layout (`assign_zone`) and its drawing rectangles
  * an HTTP GET with retries (the Wi-Fi here is flaky)
  * figure style constants (dataviz skill: reference palette, ink text, recessive grid) and the report
    figure helpers (report_style, clean_axes, zero_line, ci_dot, save_fig)
  * FINAL_RUNS (which outputs/ folder holds each final decision run) and player_name()

Rules that DIFFER on purpose between scripts are left in those scripts, with a comment saying why
(e.g. whiff/contact sets in phase5 vs phase5b, the pitch-exclusion filter in phase5/5b/7).
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"                 # one Statcast parquet per season
EXT = ROOT / "data" / "external"            # MLB API / Savant pulls
INTERIM = ROOT / "data" / "interim"         # cleaned tables built by the phase scripts
MODEL = ROOT / "data" / "model"             # model inputs (pitches_<y>, pa_features_<y>, pa_baselines_<y>)
SCHED = ROOT / "data" / "schedule"          # MLB schedules (ground truth for games played)
LOGS = ROOT / "logs"


def out_dir(phase: str) -> Path:
    """Return outputs/<phase>/, creating it if needed."""
    path = ROOT / "outputs" / phase
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Seasons, game types and pitch descriptions
# ---------------------------------------------------------------------------
SEASONS = range(2019, 2027)                 # 2019 (prior-season maps only) through 2026 (test)
KEEP_TYPES = ["R", "F", "D", "L", "W"]      # regular season + postseason rounds (no spring training)
OHTANI = 660271                             # the only two-way player; kept as pitcher AND batter

# A swing = any pitch the batter offered at (foul tips included)
SWING = {"swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play"}
# A take that the umpire called (ball or strike)
TAKE_CALLS = {"called_strike", "ball", "blocked_ball"}
# Bunt attempts that are visible from `description` alone (bunted balls in play need `des`)
BUNT_DESC = {"foul_bunt", "missed_bunt", "bunt_foul_tip"}


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def load_season(year: int, columns: list[str]) -> pd.DataFrame:
    """One season of raw Statcast (only `columns`), spring training removed."""
    df = pd.read_parquet(RAW / f"statcast_{year}.parquet", columns=columns)
    return df[df["game_type"].isin(KEEP_TYPES)]


def position_players(year: int) -> set:
    """Pitcher ids flagged as position players pitching in `year` (Phase 3 rule)."""
    rule = pd.read_csv(ROOT / "outputs" / "phase3" / "pitcher_seasons_position_rule.csv")
    flagged = (rule["season"] == year) & rule["position_player"]
    return set(rule.loc[flagged, "pitcher"])


def in_intentional_walk_pa(df: pd.DataFrame) -> np.ndarray:
    """Boolean array: is this pitch part of a PA that ended in an intentional walk?"""
    ibb_pas = df.loc[df["events"].eq("intent_walk"), ["game_pk", "at_bat_number"]]
    pa_keys = df.set_index(["game_pk", "at_bat_number"]).index
    return pa_keys.isin(pd.MultiIndex.from_frame(ibb_pas))


def is_bunt_pitch(df: pd.DataFrame) -> pd.Series:
    """Pitch-level bunt attempt: a bunt description, or a ball in play whose `des` says bunt."""
    bunted_in_play = (df["description"].eq("hit_into_play")
                      & df["des"].fillna("").str.lower().str.contains("bunt"))
    return df["description"].isin(BUNT_DESC) | bunted_in_play


def schedule_games(seasons=SEASONS):
    """Yield (season, listed_date, game) for every game listing in the cached MLB schedules.

    A suspended game is listed twice: on its original date and on its resumption date.
    """
    for year in seasons:
        data = json.loads((SCHED / f"schedule_{year}.json").read_text(encoding="utf-8"))
        for day in data["dates"]:
            for game in day["games"]:
                yield year, day["date"], game


def game_start_times() -> pd.Series:
    """First scheduled start time (UTC) per game_pk; used to order doubleheaders."""
    starts = pd.DataFrame([(game["gamePk"], game["gameDate"]) for _, _, game in schedule_games()],
                          columns=["game_pk", "start"])
    starts["start"] = pd.to_datetime(starts["start"], utc=True)
    # Suspended games are listed twice; the earlier (original) start is the one we want
    return starts.groupby("game_pk")["start"].min()


# ---------------------------------------------------------------------------
# HTTP with retries
# ---------------------------------------------------------------------------
def get_with_retry(url, params=None, tries=5, timeout=60, wait=lambda k: 10 * k, label=""):
    """requests.get with a finite timeout; on failure wait `wait(k)` seconds and try again."""
    import requests            # imported here so the `nn` model env does not need it
    for k in range(1, tries + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response
        except Exception as e:
            if k == tries:
                raise
            print(f"  {label}retry {k} after {type(e).__name__}", flush=True)
            time.sleep(wait(k))


# ---------------------------------------------------------------------------
# The 29-zone location layout (decided by Thomas 2026-11-26)
# ---------------------------------------------------------------------------
# Coordinates (u, v) are in "zone-thirds" of the rulebook zone:
#   u: horizontal, mirrored for LHB so negative = INSIDE; strike zone is u in [-1.5, 1.5]
#   v: vertical, 0 = rulebook bottom, 3 = rulebook top
R_BALL_IN = 1.45                            # baseball radius, inches
HALF_W_IN = 8.5 + R_BALL_IN                 # rulebook zone half-width: plate half-width + ball radius
ZONES = ([f"Z{i}" for i in range(1, 10)]
         + ["CT_cin", "CT_in", "CT_mid", "CT_away", "CT_caway",
            "CI_hi", "CI_mid", "CI_lo", "CA_hi", "CA_mid", "CA_lo",
            "CB_cin", "CB_in", "CB_mid", "CB_away", "CB_caway"]
         + ["W_high", "W_in", "W_away", "W_low"])

_STRIKE_LABELS = np.array([f"Z{i}" for i in range(1, 10)], dtype=object)
_RING_COLS = np.array(["cin", "in", "mid", "away", "caway"], dtype=object)   # c = corner
_RING_ROWS = np.array(["hi", "mid", "lo"], dtype=object)
_WASTE = np.array(["W_high", "W_low", "W_in", "W_away"], dtype=object)


def assign_zone(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Map (u, v) in zone-thirds to one of the 29 zone labels.

    Strike zone (9):  Z1..Z9, rows top -> bottom, columns inside -> away
    Chase ring (16):  the outer ring of a 5 x 5 grid one zone-third wide (corners are own cells)
    Waste (4):        outside the ring; a pitch beyond a corner goes to the direction it
                      misses the ring by MORE (confirmed by Thomas 2026-11-26)
    """
    labels = np.empty(len(u), dtype=object)

    # Which third of the zone, horizontally (in / mid / away) and vertically (top / mid / bottom)
    col3 = np.select([u < -0.5, u <= 0.5], [0, 1], 2)
    row3 = np.select([v > 2, v >= 1], [0, 1], 2)

    # Strike zone
    in_zone = (np.abs(u) <= 1.5) & (v >= 0) & (v <= 3)
    labels[in_zone] = _STRIKE_LABELS[row3 * 3 + col3][in_zone]

    # Chase ring: top row, bottom row, inside column, away column
    in_ring = (np.abs(u) <= 2.5) & (v >= -1) & (v <= 4) & ~in_zone
    ring_top = in_ring & (v > 3)
    ring_bottom = in_ring & (v < 0)
    ring_inside = in_ring & ~ring_top & ~ring_bottom & (u < 0)
    ring_away = in_ring & ~ring_top & ~ring_bottom & (u > 0)
    col5 = np.select([u < -1.5, u < -0.5, u <= 0.5, u <= 1.5], [0, 1, 2, 3], 4)
    labels[ring_top] = ("CT_" + _RING_COLS[col5])[ring_top]
    labels[ring_bottom] = ("CB_" + _RING_COLS[col5])[ring_bottom]
    labels[ring_inside] = ("CI_" + _RING_ROWS[row3])[ring_inside]
    labels[ring_away] = ("CA_" + _RING_ROWS[row3])[ring_away]

    # Waste: how far past the ring the pitch is in each direction (high, low, in, away)
    waste = ~in_zone & ~in_ring
    exceedance = np.vstack([v - 4, -1 - v, -u - 2.5, u - 2.5])
    labels[waste] = _WASTE[np.argmax(exceedance, axis=0)][waste]
    return labels


def zone_grid_index():
    """Where each of the 29 zones sits for the CNN.

    The 9 strike-zone cells + 16 chase-ring cells form a 5 x 5 grid (row 0 = top, column 0 =
    inside). Returns (grid_zone, waste_zone): grid_zone[r, c] = index into ZONES for that grid
    cell, and waste_zone = indices of the 4 waste zones (W_high, W_in, W_away, W_low).
    """
    grid = np.empty((5, 5), dtype=int)
    for r in range(3):
        for c in range(3):
            grid[r + 1, c + 1] = ZONES.index(f"Z{r * 3 + c + 1}")
    for c, name in enumerate(_RING_COLS):
        grid[0, c] = ZONES.index(f"CT_{name}")
        grid[4, c] = ZONES.index(f"CB_{name}")
    for r, name in enumerate(_RING_ROWS):
        grid[r + 1, 0] = ZONES.index(f"CI_{name}")
        grid[r + 1, 4] = ZONES.index(f"CA_{name}")
    waste = np.array([ZONES.index(w) for w in ["W_high", "W_in", "W_away", "W_low"]])
    return grid, waste


def zone_rects() -> dict:
    """(u0, v0, width, height) of each zone for drawing; waste cells are drawn as finite bands."""
    rects = {}
    for r, v0 in enumerate([2, 1, 0]):
        for c, u0 in enumerate([-1.5, -0.5, 0.5]):
            rects[f"Z{r * 3 + c + 1}"] = (u0, v0, 1.0, 1)
    for c, name in enumerate(_RING_COLS):
        rects[f"CT_{name}"] = (-2.5 + c, 3, 1, 1)
        rects[f"CB_{name}"] = (-2.5 + c, -1, 1, 1)
    for r, name in enumerate(_RING_ROWS):
        rects[f"CI_{name}"] = (-2.5, 2 - r, 1, 1)
        rects[f"CA_{name}"] = (1.5, 2 - r, 1, 1)
    rects.update({"W_high": (-3.5, 4, 7, 1), "W_low": (-3.5, -2, 7, 1),
                  "W_in": (-3.5, -1, 1, 5), "W_away": (2.5, -1, 1, 5)})
    return rects


# ---------------------------------------------------------------------------
# Figure style (dataviz skill)
# ---------------------------------------------------------------------------
INK, INK2 = "#191919", "#666666"            # primary / secondary text
GRID, BASE = "#e7e7e7", "#c2c2c2"           # recessive gridlines / axis baseline
BLUE, ORANGE = "#257de0", "#f47230"         # reference palette slots 1 and 2
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # sequential


def apply_style(font_size: int = 9) -> None:
    """Shared matplotlib settings: sans-serif font, ink-colored text and ticks."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
                         "font.size": font_size,
                         "text.color": INK,
                         "axes.labelcolor": INK2,
                         "xtick.color": INK2,
                         "ytick.color": INK2})


def style_bar_axes(ax) -> None:
    """Bar/line charts: keep only a light baseline, no tick marks."""
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.tick_params(length=0)


def style_map_axes(ax) -> None:
    """Zone maps / heatmaps: no spines, no tick marks."""
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)


# ---------------------------------------------------------------------------
# Report figures (phase23, phase25): one colour per model across the whole report
# ---------------------------------------------------------------------------
AQUA = "#00b894"                            # reference palette slot 3 (platoon-only score)
CNN_GREY, LOG5_GREY = "#4d4d4d", "#a6a6a6"  # neutral greys keep the aqua slot for the platoon score
MODEL_COLORS = {"attention": BLUE, "graph network": ORANGE, "platoon only": AQUA,
                "CNN (maps)": CNN_GREY, "log5": LOG5_GREY}


def report_style(font_size: int = 9) -> None:
    """apply_style plus the report's figure settings (300 dpi, tight bbox, bold left titles)."""
    import matplotlib.pyplot as plt
    apply_style(font_size)
    plt.rcParams.update({"axes.edgecolor": BASE, "axes.linewidth": 0.8, "axes.grid": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False,
                         "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.titlecolor": INK})


def clean_axes(ax, grid="x") -> None:
    """Drop top/right spines and tick marks; optional light grid on one axis ("x", "y", "both" or None)."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
        ax.set_axisbelow(True)


def zero_line(ax, axis="x") -> None:
    """A thin reference line at 0 (vertical for axis="x", horizontal for axis="y")."""
    (ax.axvline if axis == "x" else ax.axhline)(0, color=INK2, lw=0.8, zorder=1)


def ci_dot(ax, pos, point, lo, hi, color, hollow=False, size=6, horizontal=True) -> None:
    """Point estimate with a 95% CI bar; hollow marker for the secondary series."""
    if horizontal:
        ax.plot([lo, hi], [pos, pos], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(point, pos, "o", ms=size, mfc="white" if hollow else color, mec=color, mew=1.6, zorder=3)
    else:
        ax.plot([pos, pos], [lo, hi], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(pos, point, "o", ms=size, mfc="white" if hollow else color, mec=color, mew=1.6, zorder=3)


def save_fig(fig, out: Path, name: str, strip_titles: bool = False) -> None:
    """Save <out>/<name>.png and close the figure. strip_titles (report rule, 2026-12-06: the caption carries
    the message): drop the figure title, drop the axes title of a single-panel figure, and keep the panel
    titles of multi-panel figures on one line."""
    import matplotlib.pyplot as plt
    if strip_titles:
        if getattr(fig, "_suptitle", None) is not None:
            fig._suptitle.set_text("")
        panels = [a for a in fig.axes if a.get_visible() and a.has_data()]
        for ax in panels:
            for loc in ("left", "center", "right"):
                text = ax.get_title(loc=loc)
                ax.set_title("" if len(panels) == 1 else text.replace("\n", " "), loc=loc)
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print("saved", name, flush=True)


# ---------------------------------------------------------------------------
# The final H4 (decision) runs the report uses: outputs/<dir>/ for each season and scorer.
# 2026 runs carry the position-player (_nopp) and switch-hitter (_sw) fixes; 2025 runs have both at source.
# ---------------------------------------------------------------------------
FINAL_RUNS = {
    (2025, "attention"): "phase22_full_2025", (2025, "graph network"): "phase22_gnn_2025",
    (2025, "platoon only"): "phase22_platoon_2025",
    (2026, "attention"): "phase20d_sw_nopp", (2026, "graph network"): "phase22_gnn_2026_nopp",
    (2026, "platoon only"): "phase22_platoon_2026",
}


def player_name(pid: int):
    """Full name for an MLBAM id: pitcher_people.csv first, then pybaseball's cached Chadwick register
    (no download). Returns None when neither has the id."""
    people = pd.read_csv(EXT / "pitcher_people.csv", index_col="player_id")
    if pid in people.index:
        return people.full_name[pid]
    cache = sorted((Path.home() / ".pybaseball" / "cache").glob("chadwick_register*.parquet"))
    if not cache:                           # WSL: the cache lives in the Windows home folder
        cache = sorted(Path("/mnt/c/Users").glob("*/.pybaseball/cache/chadwick_register*.parquet"))
    if not cache:
        return None
    reg = pd.read_parquet(cache[-1], columns=["key_mlbam", "name_first", "name_last"]).set_index("key_mlbam")
    if pid not in reg.index:
        return None
    return f"{reg.name_first[pid].title()} {reg.name_last[pid].title()}"
