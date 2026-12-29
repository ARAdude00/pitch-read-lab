from pathlib import Path
import numpy as np
import pandas as pd

FULL_LEAGUE_LABEL = "All MLB (Full League)"
FULL_LEAGUE_CODE = "ALL_MLB"

# Verified MLBAM IDs included where confirmed to skip slow registry lookups
PRESET_PITCHERS = {
    "Logan Gilbert": ("gilbert", "logan", 669302),
    "George Kirby": ("kirby", "george", 669923),
    "Bryan Woo": ("woo", "bryan", 693433),
    "Luis Castillo": ("castillo", "luis", None),
    "Bryce Miller": ("miller", "bryce", None),
    "Tarik Skubal": ("skubal", "tarik", 669373),
    "Paul Skenes": ("skenes", "paul", None),
    "Garrett Crochet": ("crochet", "garrett", None),
    "Look Up Any MLB Pitcher...": None,
}

# Baseball Savant official team codes (Athletics transitioned OAK -> ATH after 2024)
MLB_TEAMS = {
    "Seattle Mariners (SEA)": "SEA",
    "Arizona Diamondbacks (AZ)": "AZ",
    "Athletics (ATH)": "ATH",
    "Atlanta Braves (ATL)": "ATL",
    "Baltimore Orioles (BAL)": "BAL",
    "Boston Red Sox (BOS)": "BOS",
    "Chicago Cubs (CHC)": "CHC",
    "Chicago White Sox (CWS)": "CWS",
    "Cincinnati Reds (CIN)": "CIN",
    "Cleveland Guardians (CLE)": "CLE",
    "Colorado Rockies (COL)": "COL",
    "Detroit Tigers (DET)": "DET",
    "Houston Astros (HOU)": "HOU",
    "Kansas City Royals (KC)": "KC",
    "Los Angeles Angels (LAA)": "LAA",
    "Los Angeles Dodgers (LAD)": "LAD",
    "Miami Marlins (MIA)": "MIA",
    "Milwaukee Brewers (MIL)": "MIL",
    "Minnesota Twins (MIN)": "MIN",
    "New York Mets (NYM)": "NYM",
    "New York Yankees (NYY)": "NYY",
    "Philadelphia Phillies (PHI)": "PHI",
    "Pittsburgh Pirates (PIT)": "PIT",
    "San Diego Padres (SD)": "SD",
    "San Francisco Giants (SF)": "SF",
    "St. Louis Cardinals (STL)": "STL",
    "Tampa Bay Rays (TB)": "TB",
    "Texas Rangers (TEX)": "TEX",
    "Toronto Blue Jays (TOR)": "TOR",
    "Washington Nationals (WSH)": "WSH",
}

TEAM_DROPDOWN_OPTIONS = {
    FULL_LEAGUE_LABEL: FULL_LEAGUE_CODE,
    **MLB_TEAMS,
}
TEAM_CODE_TO_LABEL = {v: k for k, v in MLB_TEAMS.items()}

SEASON_RANGES = {
    "2026 Season": ("2026-03-20", "2026-10-05", [2026]),
    "2025–2026 (2 Seasons)": ("2025-03-20", "2026-10-05", [2025, 2026]),
    "2024–2026 (3 Seasons)": ("2024-03-20", "2026-10-05", [2024, 2025, 2026]),
}

ALL_COUNTS = [
    "0-0", "0-1", "0-2",
    "1-0", "1-1", "1-2",
    "2-0", "2-1", "2-2",
    "3-0", "3-1", "3-2",
]

COUNT_GROUPS = [
    "All Counts",
    "First Pitch (0-0)",
    "Pitcher Ahead",
    "Even",
    "Hitter Ahead",
    "Two Strikes",
    "Full (3-2)",
]

CANONICAL_PITCH_COLS = {
    "4-Seam Fastball": "pc_4seam",
    "Sinker": "pc_sinker",
    "Cutter": "pc_cutter",
    "Slider": "pc_slider",
    "Sweeper": "pc_sweeper",
    "Slurve": "pc_slurve",
    "Curveball": "pc_curveball",
    "Knuckle Curve": "pc_knuckle_curve",
    "Changeup": "pc_changeup",
    "Split-Finger": "pc_splitter",
    "Other": "pc_other",
}
PITCH_COL_TO_NAME = {v: k for k, v in CANONICAL_PITCH_COLS.items()}

HIT_EVENTS = {"single", "double", "triple", "home_run"}
BB_EVENTS = {"walk", "intent_walk"}
HBP_EVENTS = {"hit_by_pitch"}
K_EVENTS = {"strikeout", "strikeout_double_play"}
SF_EVENTS = {"sac_fly", "sac_fly_double_play"}
SH_EVENTS = {"sac_bunt", "sac_bunt_double_play"}
CI_EVENTS = {"catcher_interf"}
ERR_EVENTS = {"field_error"}
BIP_OUT_EVENTS = {
    "field_out",
    "force_out",
    "grounded_into_double_play",
    "double_play",
    "triple_play",
    "fielders_choice",
    "fielders_choice_out",
}
PA_EVENTS = (
    HIT_EVENTS
    | BB_EVENTS
    | HBP_EVENTS
    | K_EVENTS
    | SF_EVENTS
    | SH_EVENTS
    | CI_EVENTS
    | ERR_EVENTS
    | BIP_OUT_EVENTS
)

SWING_DESCS = {
    "swinging_strike",
    "swinging_strike_blocked",
    "foul",
    "foul_tip",
    "hit_into_play",
    "foul_bunt",
    "missed_bunt",
}
WHIFF_DESCS = {
    "swinging_strike",
    "swinging_strike_blocked",
    "foul_tip",
    "missed_bunt",
}

SAVANT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}

# Only load the Statcast columns actually needed by enrich_statcast_df and views (~70% RAM reduction)
SAVANT_STATCAST_COLS = {
    "game_date",
    "game_year",
    "game_type",
    "game_pk",
    "at_bat_number",
    "pitch_number",
    "pitch_name",
    "pitch_type",
    "player_name",
    "pitcher",
    "batter",
    "stand",
    "p_throws",
    "balls",
    "strikes",
    "outs_when_up",
    "on_1b",
    "on_2b",
    "on_3b",
    "inning",
    "inning_topbot",
    "home_team",
    "away_team",
    "description",
    "events",
    "delta_run_exp",
    "plate_x",
    "plate_z",
    "sz_top",
    "sz_bot",
    "launch_speed",
    "launch_angle",
    "estimated_ba_using_speedangle",
    "estimated_woba_using_speedangle",
    "estimated_slg_using_speedangle",
    "woba_value",
    "woba_denom",
    "hit_distance_sc",
    "launch_speed_angle",
    "bb_type",
}

LEAGUE_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "league"

LEAGUE_PARQUET_FILES = {
    "count_outcomes": "league_count_outcomes.parquet",
    "sequencing": "league_sequencing.parquet",
    "location_sample": "league_location_sample.parquet",
    "team_staff_summary": "league_team_staff_summary.parquet",
    "pitcher_leaderboard": "league_pitcher_leaderboard.parquet",
}

OPTIONAL_LEAGUE_PARQUET_FILES = {
    "team_count_pitch": "league_team_count_pitch.parquet",
}

MLB_DIVISIONS: dict[str, list[str]] = {
    "AL West": ["ATH", "HOU", "LAA", "SEA", "TEX"],
    "AL Central": ["CWS", "CLE", "DET", "KC", "MIN"],
    "AL East": ["BAL", "BOS", "NYY", "TB", "TOR"],
    "NL West": ["AZ", "COL", "LAD", "SD", "SF"],
    "NL Central": ["CHC", "CIN", "MIL", "PIT", "STL"],
    "NL East": ["ATL", "MIA", "NYM", "PHI", "WSH"],
}

TEAM_TO_DIVISION: dict[str, str] = {
    team: div for div, teams in MLB_DIVISIONS.items() for team in teams
}

PITCH_SHORT_CODES: dict[str, str] = {
    "4-Seam Fastball": "FF",
    "Sinker": "SI",
    "Cutter": "FC",
    "Slider": "SL",
    "Sweeper": "ST",
    "Slurve": "SV",
    "Curveball": "CU",
    "Knuckle Curve": "KC",
    "Changeup": "CH",
    "Split-Finger": "FS",
    "Other": "OTH",
}

PITCH_TILE_LABELS: dict[str, str] = {
    "4-Seam Fastball": "4-SEAM",
    "Sinker": "SINKER",
    "Cutter": "CUTTER",
    "Slider": "SLIDER",
    "Sweeper": "SWEEPER",
    "Slurve": "SLURVE",
    "Curveball": "CURVE",
    "Knuckle Curve": "K-CURVE",
    "Changeup": "CHANGEUP",
    "Split-Finger": "SPLITTER",
    "Other": "OTHER",
}

COUNT_LEVERAGE_ROWS: dict[str, list[str]] = {
    "0-0": ["0-0"],
    "Ahead": ["0-1", "0-2", "1-2"],
    "Even": ["1-1", "2-2"],
    "Behind": ["1-0", "2-0", "2-1", "3-0", "3-1"],
    "3-2": ["3-2"],
}

COUNT_PILL_TO_COUNTS: dict[str, list[str]] = {
    "All": ALL_COUNTS,
    "0-0": ["0-0"],
    "Ahead": ["0-1", "0-2", "1-2"],
    "Even": ["1-1", "2-2"],
    "Behind": ["1-0", "2-0", "2-1", "3-0", "3-1"],
    "2-Strike": ["0-2", "1-2", "2-2", "3-2"],
    "3-Ball": ["3-0", "3-1", "3-2"],
}


def normalize_team_code(code: str) -> str:
    """Normalize franchise relocation codes (Athletics OAK -> ATH)."""
    s = str(code).strip().upper()
    if s == "OAK":
        return "ATH"
    return s


def normalize_role_code(val: str) -> str:
    """Normalize role labels to compact 'SP' or 'RP'."""
    s = str(val).strip().lower()
    if s in ("sp", "starter", "starter (sp)", "starters (sp)"):
        return "SP"
    return "RP"


def role_filter_to_code(staff_role_filter: str | None) -> str | None:
    """Convert sidebar role filter label into 'SP', 'RP', or None."""
    if not staff_role_filter or staff_role_filter == "All Staff":
        return None
    s = str(staff_role_filter).strip().lower()
    if "starter" in s or s == "sp":
        return "SP"
    if "reliever" in s or s == "rp":
        return "RP"
    return None


def hand_filter_to_code(staff_hand_filter: str | None) -> str | None:
    """Convert sidebar pitcher-hand filter label into 'R', 'L', or None."""
    if not staff_hand_filter or staff_hand_filter == "All":
        return None
    s = str(staff_hand_filter).strip().upper()
    if s.startswith("R"):
        return "R"
    if s.startswith("L"):
        return "L"
    return None


def filter_df_by_role_and_hand(
    df: pd.DataFrame,
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
) -> pd.DataFrame:
    """Filter live or pre-aggregated DataFrames by role and handedness safely."""
    out = df
    rc = role_filter_to_code(staff_role_filter)
    if rc is not None and not out.empty:
        if "role_code" in out.columns:
            out = out[out["role_code"] == rc]
        elif "staff_role" in out.columns:
            valid = {"SP", "Starter (SP)", "Starters (SP)"} if rc == "SP" else {"RP", "Reliever (RP)", "Relievers (RP)"}
            out = out[out["staff_role"].isin(valid)]

    hc = hand_filter_to_code(staff_hand_filter)
    if hc is not None and not out.empty and "p_throws" in out.columns:
        out = out[out["p_throws"] == hc]
    return out


def bucket_result(desc: str) -> str:
    if desc in WHIFF_DESCS:
        return "Whiff"
    if desc == "called_strike":
        return "Called Strike"
    if desc in ("foul", "foul_bunt"):
        return "Foul"
    if desc in ("ball", "blocked_ball", "pitchout", "hit_by_pitch"):
        return "Ball"
    return "Other"


def pitch_family(pitch_name: str) -> str:
    name = str(pitch_name).lower()
    if any(k in name for k in ("fastball", "sinker", "cutter")):
        return "Fastball"
    if any(k in name for k in ("slider", "sweeper", "curve", "slurve", "knuckle")):
        return "Breaking"
    if any(k in name for k in ("split", "change", "fork", "screw")):
        return "Offspeed"
    return "Other"


def canonical_pitch_name(name: str) -> str:
    raw = str(name).strip()
    low = raw.lower()
    mapping = {
        "4-seam fastball": "4-Seam Fastball",
        "4-seamer": "4-Seam Fastball",
        "ff": "4-Seam Fastball",
        "sinker": "Sinker",
        "si": "Sinker",
        "cutter": "Cutter",
        "fc": "Cutter",
        "slider": "Slider",
        "sl": "Slider",
        "sweeper": "Sweeper",
        "st": "Sweeper",
        "slurve": "Slurve",
        "sv": "Slurve",
        "curveball": "Curveball",
        "cu": "Curveball",
        "knuckle curve": "Knuckle Curve",
        "kc": "Knuckle Curve",
        "changeup": "Changeup",
        "ch": "Changeup",
        "split-finger": "Split-Finger",
        "splitter": "Split-Finger",
        "fs": "Split-Finger",
    }
    return mapping.get(low, raw)


def pitch_name_to_col(pitch_name: str) -> str:
    """Map canonical pitch name to compact additive pitch-count column name."""
    return CANONICAL_PITCH_COLS.get(pitch_name, "pc_other")


def count_group(balls: int, strikes: int) -> str:
    if balls == 0 and strikes == 0:
        return "First Pitch (0-0)"
    if balls == 3 and strikes == 2:
        return "Full (3-2)"
    if strikes == 2:
        return "Two Strikes"
    if balls > strikes:
        return "Hitter Ahead"
    if strikes > balls:
        return "Pitcher Ahead"
    return "Even"


def assign_base_bucket(on_1b: pd.Series, on_2b: pd.Series, on_3b: pd.Series) -> np.ndarray:
    """Partition base states into 3 mutually exclusive buckets: Empty, Runners (1B only), RISP (2B/3B)."""
    risp = on_2b.notna() | on_3b.notna()
    first_only = on_1b.notna() & (~risp)
    return np.select([risp, first_only], ["RISP", "Runners"], default="Empty")


def ui_runners_to_buckets(runners: str) -> list[str]:
    """Map UI base-state filter labels to disjoint base_bucket values."""
    if runners == "Bases Empty":
        return ["Empty"]
    if runners == "Runners On":
        return ["Runners", "RISP"]
    if runners in ("RISP (2nd/3rd)", "RISP (2nd)", "RISP (2nd & 3rd)", "Bases Loaded"):
        return ["RISP"]
    if runners == "1st Only":
        return ["Runners"]
    return ["Empty", "Runners", "RISP"]


def apply_base_filter(sub: pd.DataFrame, runners: str) -> pd.DataFrame:
    """Filter by base state on DataFrames with on_1b/on_2b/on_3b, base_bucket, or r1/r2/r3."""
    if runners in ("Any", "All", None) or sub.empty:
        return sub
    if "base_bucket" in sub.columns:
        buckets = ui_runners_to_buckets(runners)
        return sub[sub["base_bucket"].isin(buckets)]
    if {"on_1b", "on_2b", "on_3b"}.issubset(sub.columns):
        if runners == "Bases Empty":
            return sub[sub["on_1b"].isna() & sub["on_2b"].isna() & sub["on_3b"].isna()]
        if runners == "Runners On":
            return sub[sub["on_1b"].notna() | sub["on_2b"].notna() | sub["on_3b"].notna()]
        if runners == "RISP (2nd/3rd)":
            return sub[sub["on_2b"].notna() | sub["on_3b"].notna()]
        if runners == "1st Only":
            return sub[sub["on_1b"].notna() & sub["on_2b"].isna() & sub["on_3b"].isna()]
        if runners in ("RISP (2nd)", "RISP (2nd & 3rd)", "Bases Loaded"):
            return sub[sub["on_2b"].notna() | sub["on_3b"].notna()]
    if {"r1", "r2", "r3"}.issubset(sub.columns):
        if runners == "Bases Empty":
            return sub[(sub["r1"] == 0) & (sub["r2"] == 0) & (sub["r3"] == 0)]
        if runners == "Runners On":
            return sub[(sub["r1"] == 1) | (sub["r2"] == 1) | (sub["r3"] == 1)]
        if runners in ("RISP (2nd/3rd)", "RISP (2nd)", "RISP (2nd & 3rd)", "Bases Loaded"):
            return sub[(sub["r2"] == 1) | (sub["r3"] == 1)]
        if runners == "1st Only":
            return sub[(sub["r1"] == 1) & (sub["r2"] == 0) & (sub["r3"] == 0)]
    return sub


def fmt_avg(val) -> str:
    if val is None or pd.isna(val):
        return "---"
    return f"{val:.3f}".lstrip("0") if 0 <= val < 1.0 else f"{val:.3f}"


def fmt_pct(val) -> str:
    if val is None or pd.isna(val):
        return "---"
    return f"{val * 100:.1f}%"


def fmt_pct_already100(val) -> str:
    if val is None or pd.isna(val):
        return "---"
    return f"{val:.1f}%"


def fmt_num(val, suffix: str = "", decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "---"
    return f"{val:.{decimals}f}{suffix}"


def fmt_signed(val, suffix: str = "", decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "---"
    return f"{val:+.{decimals}f}{suffix}"


def fmt_delta_vs_mlb(
    val,
    mlb_val,
    kind: str = "pct",
    suffix: str = "",
    decimals: int = 1,
    higher_is_better: bool = True,
    bench_label: str = "MLB Avg",
) -> tuple[str | None, str]:
    """Return (delta_text, streamlit_delta_color) comparing val against a benchmark value."""
    if val is None or mlb_val is None or pd.isna(val) or pd.isna(mlb_val):
        return None, "off"

    diff = float(val) - float(mlb_val)
    color = "normal" if higher_is_better else "inverse"

    if kind == "pct":
        pp = diff * 100.0
        eps = 0.05 if decimals == 1 else 0.005
        if abs(pp) < eps:
            return f"0.{'0' * decimals}% vs. {bench_label} ({mlb_val * 100:.{decimals}f}%)", "off"
        return f"{pp:+.{decimals}f}% vs. {bench_label} ({mlb_val * 100:.{decimals}f}%)", color

    if kind == "pct100":
        eps = 0.05 if decimals == 1 else 0.005
        if abs(diff) < eps:
            return f"0.{'0' * decimals}% vs. {bench_label} ({mlb_val:.{decimals}f}%)", "off"
        return f"{diff:+.{decimals}f}% vs. {bench_label} ({mlb_val:.{decimals}f}%)", color

    if kind == "avg":
        if abs(diff) < 0.0005:
            return f"0.000 vs. {bench_label} ({fmt_avg(mlb_val)})", "off"
        return f"{diff:+.3f} vs. {bench_label} ({fmt_avg(mlb_val)})", color

    eps = 0.05 if decimals == 1 else 0.005
    if abs(diff) < eps:
        return f"0.{'0' * decimals}{suffix} vs. {bench_label} ({mlb_val:.{decimals}f})", "off"
    return f"{diff:+.{decimals}f}{suffix} vs. {bench_label} ({mlb_val:.{decimals}f})", color


def format_player_name(raw_name: str) -> str:
    s = str(raw_name).strip().strip('"')
    if "," in s:
        parts = [p.strip() for p in s.split(",", 1)]
        return f"{parts[1]} {parts[0]}".strip()
    return s
