"""Lightweight 30-team MLB Stats API, Baseball Savant Statcast, Parquet enrichment, style twins & matchup engine."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st

from src.constants import MLB_DIVISIONS, SAVANT_HEADERS, TEAM_TO_DIVISION, canonical_pitch_name, normalize_team_code
from src.data_loaders import _release_memory, fetch_savant_csv
from src.metrics import _compute_seq_row_metrics

MLB_API_BASE = "https://statsapi.mlb.com/api/v1"
SAVANT_BASE = "https://baseballsavant.mlb.com/leaderboard"

MLB_TEAM_META_FALLBACK: list[dict[str, Any]] = [
    {"team_id": 108, "team_code": "LAA", "team_name": "Los Angeles Angels", "short_name": "Angels", "league": "AL", "division": "AL West", "venue_name": "Angel Stadium"},
    {"team_id": 109, "team_code": "AZ", "team_name": "Arizona Diamondbacks", "short_name": "D-backs", "league": "NL", "division": "NL West", "venue_name": "Chase Field"},
    {"team_id": 110, "team_code": "BAL", "team_name": "Baltimore Orioles", "short_name": "Orioles", "league": "AL", "division": "AL East", "venue_name": "Oriole Park at Camden Yards"},
    {"team_id": 111, "team_code": "BOS", "team_name": "Boston Red Sox", "short_name": "Red Sox", "league": "AL", "division": "AL East", "venue_name": "Fenway Park"},
    {"team_id": 112, "team_code": "CHC", "team_name": "Chicago Cubs", "short_name": "Cubs", "league": "NL", "division": "NL Central", "venue_name": "Wrigley Field"},
    {"team_id": 113, "team_code": "CIN", "team_name": "Cincinnati Reds", "short_name": "Reds", "league": "NL", "division": "NL Central", "venue_name": "Great American Ball Park"},
    {"team_id": 114, "team_code": "CLE", "team_name": "Cleveland Guardians", "short_name": "Guardians", "league": "AL", "division": "AL Central", "venue_name": "Progressive Field"},
    {"team_id": 115, "team_code": "COL", "team_name": "Colorado Rockies", "short_name": "Rockies", "league": "NL", "division": "NL West", "venue_name": "Coors Field"},
    {"team_id": 116, "team_code": "DET", "team_name": "Detroit Tigers", "short_name": "Tigers", "league": "AL", "division": "AL Central", "venue_name": "Comerica Park"},
    {"team_id": 117, "team_code": "HOU", "team_name": "Houston Astros", "short_name": "Astros", "league": "AL", "division": "AL West", "venue_name": "Daikin Park"},
    {"team_id": 118, "team_code": "KC", "team_name": "Kansas City Royals", "short_name": "Royals", "league": "AL", "division": "AL Central", "venue_name": "Kauffman Stadium"},
    {"team_id": 119, "team_code": "LAD", "team_name": "Los Angeles Dodgers", "short_name": "Dodgers", "league": "NL", "division": "NL West", "venue_name": "Dodger Stadium"},
    {"team_id": 120, "team_code": "WSH", "team_name": "Washington Nationals", "short_name": "Nationals", "league": "NL", "division": "NL East", "venue_name": "Nationals Park"},
    {"team_id": 121, "team_name": "New York Mets", "team_code": "NYM", "short_name": "Mets", "league": "NL", "division": "NL East", "venue_name": "Citi Field"},
    {"team_id": 133, "team_code": "ATH", "team_name": "Athletics", "short_name": "Athletics", "league": "AL", "division": "AL West", "venue_name": "Sutter Health Park"},
    {"team_id": 134, "team_code": "PIT", "team_name": "Pittsburgh Pirates", "short_name": "Pirates", "league": "NL", "division": "NL Central", "venue_name": "PNC Park"},
    {"team_id": 135, "team_code": "SD", "team_name": "San Diego Padres", "short_name": "Padres", "league": "NL", "division": "NL West", "venue_name": "Petco Park"},
    {"team_id": 136, "team_code": "SEA", "team_name": "Seattle Mariners", "short_name": "Mariners", "league": "AL", "division": "AL West", "venue_name": "T-Mobile Park"},
    {"team_id": 137, "team_code": "SF", "team_name": "San Francisco Giants", "short_name": "Giants", "league": "NL", "division": "NL West", "venue_name": "Oracle Park"},
    {"team_id": 138, "team_code": "STL", "team_name": "St. Louis Cardinals", "short_name": "Cardinals", "league": "NL", "division": "NL Central", "venue_name": "Busch Stadium"},
    {"team_id": 139, "team_code": "TB", "team_name": "Tampa Bay Rays", "short_name": "Rays", "league": "AL", "division": "AL East", "venue_name": "Tropicana Field"},
    {"team_id": 140, "team_code": "TEX", "team_name": "Texas Rangers", "short_name": "Rangers", "league": "AL", "division": "AL West", "venue_name": "Globe Life Field"},
    {"team_id": 141, "team_code": "TOR", "team_name": "Toronto Blue Jays", "short_name": "Blue Jays", "league": "AL", "division": "AL East", "venue_name": "Rogers Centre"},
    {"team_id": 142, "team_code": "MIN", "team_name": "Minnesota Twins", "short_name": "Twins", "league": "AL", "division": "AL Central", "venue_name": "Target Field"},
    {"team_id": 143, "team_code": "PHI", "team_name": "Philadelphia Phillies", "short_name": "Phillies", "league": "NL", "division": "NL East", "venue_name": "Citizens Bank Park"},
    {"team_id": 144, "team_code": "ATL", "team_name": "Atlanta Braves", "short_name": "Braves", "league": "NL", "division": "NL East", "venue_name": "Truist Park"},
    {"team_id": 145, "team_code": "CWS", "team_name": "Chicago White Sox", "short_name": "White Sox", "league": "AL", "division": "AL Central", "venue_name": "Rate Field"},
    {"team_id": 146, "team_code": "MIA", "team_name": "Miami Marlins", "short_name": "Marlins", "league": "NL", "division": "NL East", "venue_name": "loanDepot park"},
    {"team_id": 147, "team_code": "NYY", "team_name": "New York Yankees", "short_name": "Yankees", "league": "AL", "division": "AL East", "venue_name": "Yankee Stadium"},
    {"team_id": 158, "team_code": "MIL", "team_name": "Milwaukee Brewers", "short_name": "Brewers", "league": "NL", "division": "NL Central", "venue_name": "American Family Field"},
]

TEAM_ID_TO_CODE: dict[int, str] = {int(r["team_id"]): str(r["team_code"]) for r in MLB_TEAM_META_FALLBACK}
TEAM_CODE_TO_META: dict[str, dict[str, Any]] = {str(r["team_code"]): dict(r) for r in MLB_TEAM_META_FALLBACK}
ALL_TEAM_CODES: list[str] = sorted(TEAM_CODE_TO_META.keys())

_ABBREV_ALIASES: dict[str, str] = {
    "OAK": "ATH",
    "ARI": "AZ",
    "CHW": "CWS",
    "KCR": "KC",
    "SDP": "SD",
    "SFG": "SF",
    "TBR": "TB",
    "WAS": "WSH",
    "FLA": "MIA",
}

_DIVISION_SHORT_MAP: dict[str, str] = {
    "American League West": "AL West",
    "American League Central": "AL Central",
    "American League East": "AL East",
    "National League West": "NL West",
    "National League Central": "NL Central",
    "National League East": "NL East",
}

# Authoritative metric metadata: directionality, formatting, split scope, and tooltip key
METRIC_SPECS_PITCHING: dict[str, dict[str, Any]] = {
    "ERA": {"higher_is_better": False, "kind": "era", "group": "Traditional", "split_aware": True},
    "WHIP": {"higher_is_better": False, "kind": "era", "group": "Traditional", "split_aware": True},
    "K/9": {"higher_is_better": True, "kind": "num1", "group": "Traditional", "split_aware": True},
    "BB/9": {"higher_is_better": False, "kind": "num1", "group": "Traditional", "split_aware": True},
    "HR/9": {"higher_is_better": False, "kind": "num2", "group": "Traditional", "split_aware": True},
    "K%": {"higher_is_better": True, "kind": "pct100", "group": "Traditional", "split_aware": True},
    "BB%": {"higher_is_better": False, "kind": "pct100", "group": "Traditional", "split_aware": True},
    "K-BB%": {"higher_is_better": True, "kind": "pct100", "group": "Traditional", "split_aware": True},
    "Opp BA": {"higher_is_better": False, "kind": "avg", "group": "Traditional", "split_aware": True},
    "Opp OBP": {"higher_is_better": False, "kind": "avg", "group": "Traditional", "split_aware": True},
    "Opp SLG": {"higher_is_better": False, "kind": "avg", "group": "Traditional", "split_aware": True},
    "Opp OPS": {"higher_is_better": False, "kind": "avg", "group": "Traditional", "split_aware": True},
    "Opp ISO": {"higher_is_better": False, "kind": "avg", "group": "Traditional", "split_aware": True},
    "RA/G": {"higher_is_better": False, "kind": "num2", "group": "Traditional", "split_aware": True},
    "xERA": {"higher_is_better": False, "kind": "era", "group": "Newer", "split_aware": False},
    "xwOBA": {"higher_is_better": False, "kind": "avg", "group": "Newer", "split_aware": False},
    "wOBA": {"higher_is_better": False, "kind": "avg", "group": "Newer", "split_aware": False},
    "xBA": {"higher_is_better": False, "kind": "avg", "group": "Newer", "split_aware": False},
    "xSLG": {"higher_is_better": False, "kind": "avg", "group": "Newer", "split_aware": False},
    "Avg EV": {"higher_is_better": False, "kind": "num1", "group": "Newer", "split_aware": False},
    "Avg LA": {"higher_is_better": False, "kind": "num1", "group": "Newer", "split_aware": False},
    "Hard-Hit%": {"higher_is_better": False, "kind": "pct100", "group": "Newer", "split_aware": False},
    "Barrel%": {"higher_is_better": False, "kind": "pct100", "group": "Newer", "split_aware": False},
    "Sweet-Spot%": {"higher_is_better": False, "kind": "pct100", "group": "Newer", "split_aware": False},
    "Strike%": {"higher_is_better": True, "kind": "pct100", "group": "Newer", "split_aware": True},
    "CSW%": {"higher_is_better": True, "kind": "pct100", "group": "Newer", "split_aware": True},
    "Whiff%": {"higher_is_better": True, "kind": "pct100", "group": "Newer", "split_aware": True},
    "In-Play%": {"higher_is_better": False, "kind": "pct100", "group": "Newer", "split_aware": True},
    "RV/100": {"higher_is_better": True, "kind": "rv", "group": "Newer", "split_aware": True},
    "xRV/100": {"higher_is_better": True, "kind": "rv", "group": "Newer", "split_aware": True},
}

METRIC_SPECS_HITTING: dict[str, dict[str, Any]] = {
    "R/G": {"higher_is_better": True, "kind": "num2", "group": "Traditional", "split_aware": True},
    "BA": {"higher_is_better": True, "kind": "avg", "group": "Traditional", "split_aware": True},
    "OBP": {"higher_is_better": True, "kind": "avg", "group": "Traditional", "split_aware": True},
    "SLG": {"higher_is_better": True, "kind": "avg", "group": "Traditional", "split_aware": True},
    "OPS": {"higher_is_better": True, "kind": "avg", "group": "Traditional", "split_aware": True},
    "ISO": {"higher_is_better": True, "kind": "avg", "group": "Traditional", "split_aware": True},
    "K%": {"higher_is_better": False, "kind": "pct100", "group": "Traditional", "split_aware": True},
    "BB%": {"higher_is_better": True, "kind": "pct100", "group": "Traditional", "split_aware": True},
    "HR": {"higher_is_better": True, "kind": "int", "group": "Traditional", "split_aware": True},
    "SB": {"higher_is_better": True, "kind": "int", "group": "Traditional", "split_aware": True},
    "xwOBA": {"higher_is_better": True, "kind": "avg", "group": "Newer", "split_aware": False},
    "wOBA": {"higher_is_better": True, "kind": "avg", "group": "Newer", "split_aware": False},
    "xBA": {"higher_is_better": True, "kind": "avg", "group": "Newer", "split_aware": False},
    "xSLG": {"higher_is_better": True, "kind": "avg", "group": "Newer", "split_aware": False},
    "Avg EV": {"higher_is_better": True, "kind": "num1", "group": "Newer", "split_aware": False},
    "Avg LA": {"higher_is_better": True, "kind": "num1", "group": "Newer", "split_aware": False},
    "Hard-Hit%": {"higher_is_better": True, "kind": "pct100", "group": "Newer", "split_aware": False},
    "Barrel%": {"higher_is_better": True, "kind": "pct100", "group": "Newer", "split_aware": False},
    "Sweet-Spot%": {"higher_is_better": True, "kind": "pct100", "group": "Newer", "split_aware": False},
    "Chase%": {"higher_is_better": False, "kind": "pct100", "group": "Newer", "split_aware": False},
    "Whiff%": {"higher_is_better": False, "kind": "pct100", "group": "Newer", "split_aware": False},
}


def normalize_mlb_team_abbrev(raw: Any) -> str:
    """Normalize team IDs or multi-source abbreviations (OAK -> ATH, ARI -> AZ, etc.)."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    if isinstance(raw, (int, np.integer)):
        return TEAM_ID_TO_CODE.get(int(raw), str(raw))
    s = str(raw).strip().upper()
    if s.isdigit():
        return TEAM_ID_TO_CODE.get(int(s), s)
    if s in _ABBREV_ALIASES:
        return _ABBREV_ALIASES[s]
    return normalize_team_code(s)


def parse_ip_to_outs(ip_val: Any) -> int:
    """Convert baseball innings notation ('1441.1' -> 4324, '867.2' -> 2603) to exact integer outs."""
    if ip_val is None or (isinstance(ip_val, float) and np.isnan(ip_val)):
        return 0
    s = str(ip_val).strip()
    if not s:
        return 0
    try:
        if "." in s:
            whole_s, frac_s = s.split(".", 1)
            whole = int(whole_s) if whole_s else 0
            frac_digit = int(frac_s[0]) if frac_s and frac_s[0].isdigit() else 0
            frac_outs = min(2, max(0, frac_digit))
            return whole * 3 + frac_outs
        return int(float(s)) * 3
    except (TypeError, ValueError):
        return 0


def format_outs_as_ip(outs: int | float | None) -> str:
    """Format integer outs back into baseball IP notation (4324 -> '1441.1')."""
    if outs is None or pd.isna(outs):
        return "---"
    o = int(round(float(outs)))
    return f"{o // 3}.{o % 3}"


def _to_float(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip()
    if not s or s in ("-.--", "---", "N/A", "null"):
        return np.nan
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


def _to_int_num(val: Any) -> int:
    v = _to_float(val)
    if np.isnan(v):
        return 0
    return int(round(v))


def _fetch_json(url: str, timeout: int = 15) -> dict | None:
    try:
        resp = requests.get(url, headers=SAVANT_HEADERS, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, dict) else None
    except Exception:
        return None


@st.cache_data(ttl=86400, max_entries=6, show_spinner=False)
def load_mlb_teams_metadata(years_tuple: tuple[int, ...]) -> tuple[pd.DataFrame, list[str]]:
    """Load 30-team names, abbreviations, leagues, divisions, and home venues with static fallback."""
    warnings: list[str] = []
    meta_by_code: dict[str, dict[str, Any]] = {k: dict(v) for k, v in TEAM_CODE_TO_META.items()}
    yr = max(years_tuple) if years_tuple else 2026
    data = _fetch_json(f"{MLB_API_BASE}/teams?sportId=1&season={yr}", timeout=12)
    if data and data.get("teams"):
        for t in data["teams"]:
            tid = t.get("id")
            code = normalize_mlb_team_abbrev(t.get("abbreviation") or tid)
            if not code or code not in meta_by_code:
                code = normalize_mlb_team_abbrev(tid)
            if not code or code not in meta_by_code:
                continue
            lg_name = str((t.get("league") or {}).get("name", ""))
            lg_code = "AL" if "American" in lg_name else ("NL" if "National" in lg_name else meta_by_code[code]["league"])
            div_raw = str((t.get("division") or {}).get("name", ""))
            div_short = _DIVISION_SHORT_MAP.get(div_raw, TEAM_TO_DIVISION.get(code, meta_by_code[code]["division"]))
            venue_name = str((t.get("venue") or {}).get("name", "")).strip() or meta_by_code[code]["venue_name"]
            meta_by_code[code].update({
                "team_id": int(tid) if tid is not None else meta_by_code[code]["team_id"],
                "team_name": str(t.get("name") or meta_by_code[code]["team_name"]),
                "short_name": str(t.get("teamName") or meta_by_code[code]["short_name"]),
                "league": lg_code,
                "division": div_short,
                "venue_name": venue_name,
            })
    else:
        warnings.append(f"MLB team metadata API unavailable for {yr}; using built-in 30-team club/venue list.")
    meta_df = pd.DataFrame(sorted(meta_by_code.values(), key=lambda r: r["team_code"]))
    return meta_df, warnings


def _extract_pitching_counting_row(split_item: dict, season: int, split_code: str) -> dict | None:
    team_obj = split_item.get("team") or {}
    raw_id = team_obj.get("id")
    code = normalize_mlb_team_abbrev(team_obj.get("abbreviation") or raw_id)
    if code not in TEAM_CODE_TO_META:
        code = normalize_mlb_team_abbrev(raw_id)
    if code not in TEAM_CODE_TO_META:
        return None
    s = split_item.get("stat") or {}
    outs = _to_int_num(s.get("outs"))
    if outs <= 0:
        outs = _to_int_num(s.get("outsPitched"))
    if outs <= 0:
        outs = parse_ip_to_outs(s.get("inningsPitched"))
    h = _to_int_num(s.get("hits"))
    doubles = _to_int_num(s.get("doubles"))
    triples = _to_int_num(s.get("triples"))
    hr = _to_int_num(s.get("homeRuns"))
    bb = _to_int_num(s.get("baseOnBalls"))
    hbp = _to_int_num(s.get("hitByPitch"))
    if hbp == 0:
        hbp = _to_int_num(s.get("hitBatsmen"))
    so = _to_int_num(s.get("strikeOuts"))
    ab = _to_int_num(s.get("atBats"))
    sf = _to_int_num(s.get("sacFlies"))
    sh = _to_int_num(s.get("sacBunts"))
    bf = _to_int_num(s.get("battersFaced"))
    pa = bf if bf > 0 else (ab + bb + hbp + sf + sh)
    tb = _to_int_num(s.get("totalBases"))
    if tb <= 0 and h > 0:
        singles = max(0, h - doubles - triples - hr)
        tb = singles + 2 * doubles + 3 * triples + 4 * hr
    r_raw = s.get("runs")
    has_runs = r_raw is not None and not np.isnan(_to_float(r_raw))
    return {
        "season": int(season),
        "team_code": code,
        "split_code": str(split_code),
        "g": _to_int_num(s.get("gamesPlayed")),
        "gs": _to_int_num(s.get("gamesStarted")),
        "outs": outs,
        "er": _to_int_num(s.get("earnedRuns")),
        "r": _to_int_num(r_raw) if has_runs else 0,
        "has_runs": has_runs,
        "h": h,
        "doubles": doubles,
        "triples": triples,
        "hr": hr,
        "bb": bb,
        "hbp": hbp,
        "so": so,
        "ab": ab,
        "pa": pa,
        "sf": sf,
        "tb": tb,
        "pitches": _to_int_num(s.get("numberOfPitches")),
        "strikes": _to_int_num(s.get("strikes")),
    }


def _extract_hitting_counting_row(split_item: dict, season: int, split_code: str) -> dict | None:
    team_obj = split_item.get("team") or {}
    raw_id = team_obj.get("id")
    code = normalize_mlb_team_abbrev(team_obj.get("abbreviation") or raw_id)
    if code not in TEAM_CODE_TO_META:
        code = normalize_mlb_team_abbrev(raw_id)
    if code not in TEAM_CODE_TO_META:
        return None
    s = split_item.get("stat") or {}
    h = _to_int_num(s.get("hits"))
    doubles = _to_int_num(s.get("doubles"))
    triples = _to_int_num(s.get("triples"))
    hr = _to_int_num(s.get("homeRuns"))
    bb = _to_int_num(s.get("baseOnBalls"))
    hbp = _to_int_num(s.get("hitByPitch"))
    so = _to_int_num(s.get("strikeOuts"))
    ab = _to_int_num(s.get("atBats"))
    sf = _to_int_num(s.get("sacFlies"))
    sh = _to_int_num(s.get("sacBunts"))
    pa_raw = _to_int_num(s.get("plateAppearances"))
    pa = pa_raw if pa_raw > 0 else (ab + bb + hbp + sf + sh)
    tb = _to_int_num(s.get("totalBases"))
    if tb <= 0 and h > 0:
        singles = max(0, h - doubles - triples - hr)
        tb = singles + 2 * doubles + 3 * triples + 4 * hr
    r_raw = s.get("runs")
    has_runs = r_raw is not None and not np.isnan(_to_float(r_raw))
    return {
        "season": int(season),
        "team_code": code,
        "split_code": str(split_code),
        "g": _to_int_num(s.get("gamesPlayed")),
        "pa": pa,
        "ab": ab,
        "r": _to_int_num(r_raw) if has_runs else 0,
        "has_runs": has_runs,
        "h": h,
        "doubles": doubles,
        "triples": triples,
        "hr": hr,
        "rbi": _to_int_num(s.get("rbi")),
        "bb": bb,
        "hbp": hbp,
        "so": so,
        "sf": sf,
        "tb": tb,
        "sb": _to_int_num(s.get("stolenBases")),
    }


def _recompute_pitching_rates_from_counts(r: dict[str, Any]) -> dict[str, Any]:
    outs = float(r.get("outs", 0.0) or 0.0)
    er = float(r.get("er", 0.0) or 0.0)
    runs = float(r.get("r", 0.0) or 0.0)
    has_runs = bool(r.get("has_runs", True))
    h = float(r.get("h", 0.0) or 0.0)
    hr = float(r.get("hr", 0.0) or 0.0)
    bb = float(r.get("bb", 0.0) or 0.0)
    hbp = float(r.get("hbp", 0.0) or 0.0)
    so = float(r.get("so", 0.0) or 0.0)
    ab = float(r.get("ab", 0.0) or 0.0)
    pa = float(r.get("pa", 0.0) or 0.0)
    sf = float(r.get("sf", 0.0) or 0.0)
    tb = float(r.get("tb", 0.0) or 0.0)
    g = float(r.get("g", 0.0) or 0.0)
    pitches = float(r.get("pitches", 0.0) or 0.0)
    strikes = float(r.get("strikes", 0.0) or 0.0)

    obp_den = ab + bb + hbp + sf
    opp_ba = (h / ab) if ab > 0 else np.nan
    opp_obp = ((h + bb + hbp) / obp_den) if obp_den > 0 else np.nan
    opp_slg = (tb / ab) if ab > 0 else np.nan
    opp_ops = (opp_obp + opp_slg) if (pd.notna(opp_obp) and pd.notna(opp_slg)) else np.nan
    opp_iso = (opp_slg - opp_ba) if (pd.notna(opp_slg) and pd.notna(opp_ba)) else np.nan
    k_pct = (100.0 * so / pa) if pa > 0 else np.nan
    bb_pct = (100.0 * bb / pa) if pa > 0 else np.nan
    k_bb_pct = (k_pct - bb_pct) if (pd.notna(k_pct) and pd.notna(bb_pct)) else np.nan

    return {
        "G": int(round(g)),
        "Outs": int(round(outs)),
        "IP": (outs / 3.0) if outs > 0 else np.nan,
        "IP_str": format_outs_as_ip(outs) if outs > 0 else "---",
        "ER": int(round(er)),
        "R": int(round(runs)) if has_runs else np.nan,
        "H": int(round(h)),
        "HR": int(round(hr)),
        "BB": int(round(bb)),
        "SO": int(round(so)),
        "PA": int(round(pa)),
        "AB": int(round(ab)),
        "ERA": (27.0 * er / outs) if outs > 0 else np.nan,
        "WHIP": (3.0 * (bb + h) / outs) if outs > 0 else np.nan,
        "K/9": (27.0 * so / outs) if outs > 0 else np.nan,
        "BB/9": (27.0 * bb / outs) if outs > 0 else np.nan,
        "HR/9": (27.0 * hr / outs) if outs > 0 else np.nan,
        "K%": k_pct,
        "BB%": bb_pct,
        "K-BB%": k_bb_pct,
        "Opp BA": opp_ba,
        "Opp OBP": opp_obp,
        "Opp SLG": opp_slg,
        "Opp OPS": opp_ops,
        "Opp ISO": opp_iso,
        "RA/G": (runs / g) if (has_runs and g > 0) else np.nan,
        "MLB_Strike%": (100.0 * strikes / pitches) if (pitches > 0 and strikes > 0) else np.nan,
    }


def _recompute_hitting_rates_from_counts(r: dict[str, Any]) -> dict[str, Any]:
    g = float(r.get("g", 0.0) or 0.0)
    pa = float(r.get("pa", 0.0) or 0.0)
    ab = float(r.get("ab", 0.0) or 0.0)
    runs = float(r.get("r", 0.0) or 0.0)
    has_runs = bool(r.get("has_runs", True))
    h = float(r.get("h", 0.0) or 0.0)
    doubles = float(r.get("doubles", 0.0) or 0.0)
    triples = float(r.get("triples", 0.0) or 0.0)
    hr = float(r.get("hr", 0.0) or 0.0)
    rbi = float(r.get("rbi", 0.0) or 0.0)
    bb = float(r.get("bb", 0.0) or 0.0)
    hbp = float(r.get("hbp", 0.0) or 0.0)
    so = float(r.get("so", 0.0) or 0.0)
    sf = float(r.get("sf", 0.0) or 0.0)
    tb = float(r.get("tb", 0.0) or 0.0)
    sb = float(r.get("sb", 0.0) or 0.0)

    obp_den = ab + bb + hbp + sf
    ba = (h / ab) if ab > 0 else np.nan
    obp = ((h + bb + hbp) / obp_den) if obp_den > 0 else np.nan
    slg = (tb / ab) if ab > 0 else np.nan
    ops = (obp + slg) if (pd.notna(obp) and pd.notna(slg)) else np.nan
    iso = (slg - ba) if (pd.notna(slg) and pd.notna(ba)) else np.nan

    return {
        "G": int(round(g)),
        "PA": int(round(pa)),
        "AB": int(round(ab)),
        "R": int(round(runs)) if has_runs else np.nan,
        "H": int(round(h)),
        "2B": int(round(doubles)),
        "3B": int(round(triples)),
        "HR": int(round(hr)),
        "RBI": int(round(rbi)),
        "BB": int(round(bb)),
        "SO": int(round(so)),
        "SB": int(round(sb)),
        "R/G": (runs / g) if (has_runs and g > 0) else np.nan,
        "BA": ba,
        "OBP": obp,
        "SLG": slg,
        "OPS": ops,
        "ISO": iso,
        "K%": (100.0 * so / pa) if pa > 0 else np.nan,
        "BB%": (100.0 * bb / pa) if pa > 0 else np.nan,
    }


def aggregate_pitching_counting_stats(raw_df: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    """Sum pitching counting stats across seasons (OAK -> ATH) before recomputing rates per split."""
    if raw_df is None or raw_df.empty:
        return {}, {}
    work = raw_df.copy()
    work["team_code"] = work["team_code"].map(normalize_mlb_team_abbrev)
    work = work[work["team_code"].isin(TEAM_CODE_TO_META)]
    if "has_runs" not in work.columns:
        work["has_runs"] = True
    sum_cols = ["g", "gs", "outs", "er", "r", "h", "doubles", "triples", "hr", "bb", "hbp", "so", "ab", "pa", "sf", "tb", "pitches", "strikes"]
    for c in sum_cols:
        if c not in work.columns:
            work[c] = 0
        work[c] = pd.to_numeric(work[c], errors="coerce").fillna(0)
    work["has_runs"] = work["has_runs"].astype(bool)

    by_split: dict[str, pd.DataFrame] = {}
    mlb_avg: dict[str, dict[str, Any]] = {}
    for split_code, grp in work.groupby("split_code"):
        agg_spec = {c: (c, "sum") for c in sum_cols}
        agg_spec["has_runs"] = ("has_runs", "all")
        summed = grp.groupby("team_code", as_index=False).agg(**agg_spec)
        rows = []
        for _, row in summed.iterrows():
            rows.append({"team_code": row["team_code"], **_recompute_pitching_rates_from_counts(row.to_dict())})
        df_split = pd.DataFrame(rows).sort_values("team_code").reset_index(drop=True)
        by_split[str(split_code)] = df_split

        n_teams = max(1, len(summed))
        tot_dict = {c: float(summed[c].sum()) for c in sum_cols}
        tot_dict["has_runs"] = bool(summed["has_runs"].all())
        avg_row = _recompute_pitching_rates_from_counts(tot_dict)
        for cnt_k in ("G", "Outs", "ER", "H", "HR", "BB", "SO", "PA", "AB"):
            avg_row[cnt_k] = int(round(avg_row[cnt_k] / n_teams))
        if pd.notna(avg_row.get("R")):
            avg_row["R"] = int(round(avg_row["R"] / n_teams))
        if pd.notna(avg_row.get("IP")):
            avg_row["IP"] = avg_row["IP"] / n_teams
            avg_row["IP_str"] = format_outs_as_ip(avg_row["Outs"])
        mlb_avg[str(split_code)] = {"team_code": "MLB_AVG", **avg_row}
    return by_split, mlb_avg


def aggregate_hitting_counting_stats(raw_df: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    """Sum hitting counting stats across seasons (OAK -> ATH) before recomputing rates per split."""
    if raw_df is None or raw_df.empty:
        return {}, {}
    work = raw_df.copy()
    work["team_code"] = work["team_code"].map(normalize_mlb_team_abbrev)
    work = work[work["team_code"].isin(TEAM_CODE_TO_META)]
    if "has_runs" not in work.columns:
        work["has_runs"] = True
    sum_cols = ["g", "pa", "ab", "r", "h", "doubles", "triples", "hr", "rbi", "bb", "hbp", "so", "sf", "tb", "sb"]
    for c in sum_cols:
        if c not in work.columns:
            work[c] = 0
        work[c] = pd.to_numeric(work[c], errors="coerce").fillna(0)
    work["has_runs"] = work["has_runs"].astype(bool)

    by_split: dict[str, pd.DataFrame] = {}
    mlb_avg: dict[str, dict[str, Any]] = {}
    for split_code, grp in work.groupby("split_code"):
        agg_spec = {c: (c, "sum") for c in sum_cols}
        agg_spec["has_runs"] = ("has_runs", "all")
        summed = grp.groupby("team_code", as_index=False).agg(**agg_spec)
        rows = []
        for _, row in summed.iterrows():
            rows.append({"team_code": row["team_code"], **_recompute_hitting_rates_from_counts(row.to_dict())})
        df_split = pd.DataFrame(rows).sort_values("team_code").reset_index(drop=True)
        by_split[str(split_code)] = df_split

        n_teams = max(1, len(summed))
        tot_dict = {c: float(summed[c].sum()) for c in sum_cols}
        tot_dict["has_runs"] = bool(summed["has_runs"].all())
        avg_row = _recompute_hitting_rates_from_counts(tot_dict)
        for cnt_k in ("G", "PA", "AB", "H", "2B", "3B", "HR", "RBI", "BB", "SO", "SB"):
            avg_row[cnt_k] = int(round(avg_row[cnt_k] / n_teams))
        if pd.notna(avg_row.get("R")):
            avg_row["R"] = int(round(avg_row["R"] / n_teams))
        mlb_avg[str(split_code)] = {"team_code": "MLB_AVG", **avg_row}
    return by_split, mlb_avg


@st.cache_data(ttl=86400, max_entries=6, show_spinner=False)
def load_mlb_traditional_team_stats(years_tuple: tuple[int, ...]) -> dict[str, Any]:
    """Fetch season + split team pitching/hitting stats from MLB Stats API across years_tuple."""
    warnings: list[str] = []
    p_rows: list[dict] = []
    h_rows: list[dict] = []

    tasks: list[tuple[str, int, str]] = []
    for yr in years_tuple:
        tasks.append(("p_season", yr, f"{MLB_API_BASE}/teams/stats?stats=season&group=pitching&season={yr}&sportId=1&limit=100"))
        tasks.append(("h_season", yr, f"{MLB_API_BASE}/teams/stats?stats=season&group=hitting&season={yr}&sportId=1&limit=100"))
        tasks.append(("p_splits", yr, f"{MLB_API_BASE}/teams/stats?stats=statSplits&group=pitching&season={yr}&sportId=1&sitCodes=h,a,vr,vl,sp,rp&limit=1000"))
        tasks.append(("h_splits", yr, f"{MLB_API_BASE}/teams/stats?stats=statSplits&group=hitting&season={yr}&sportId=1&sitCodes=h,a,vr,vl&limit=1000"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        fut_map = {pool.submit(_fetch_json, url, 15): (kind, yr) for kind, yr, url in tasks}
        for fut in as_completed(fut_map):
            kind, yr = fut_map[fut]
            payload = fut.result()
            if not payload or not payload.get("stats"):
                warnings.append(f"MLB Stats API {kind} ({yr}) timed out or returned empty.")
                continue
            splits = payload["stats"][0].get("splits") or []
            if not splits:
                warnings.append(f"MLB Stats API {kind} ({yr}) returned 0 split rows.")
                continue
            for item in splits:
                if kind == "p_season":
                    row = _extract_pitching_counting_row(item, yr, "all")
                    if row:
                        p_rows.append(row)
                elif kind == "h_season":
                    row = _extract_hitting_counting_row(item, yr, "all")
                    if row:
                        h_rows.append(row)
                elif kind == "p_splits":
                    scode = str((item.get("split") or {}).get("code", "")).strip().lower()
                    if scode in {"h", "a", "vr", "vl", "sp", "rp"}:
                        row = _extract_pitching_counting_row(item, yr, scode)
                        if row:
                            p_rows.append(row)
                elif kind == "h_splits":
                    scode = str((item.get("split") or {}).get("code", "")).strip().lower()
                    if scode in {"h", "a", "vr", "vl"}:
                        row = _extract_hitting_counting_row(item, yr, scode)
                        if row:
                            h_rows.append(row)

    p_raw = pd.DataFrame(p_rows)
    h_raw = pd.DataFrame(h_rows)
    p_splits, p_mlb_avg = aggregate_pitching_counting_stats(p_raw)
    h_splits, h_mlb_avg = aggregate_hitting_counting_stats(h_raw)
    return {
        "pitching_splits": p_splits,
        "pitching_mlb_avg": p_mlb_avg,
        "hitting_splits": h_splits,
        "hitting_mlb_avg": h_mlb_avg,
        "warnings": warnings,
    }


def _interpolate_xera_from_xwoba(
    xwoba_vals: pd.Series,
    curve_df: pd.DataFrame | None = None,
) -> pd.Series:
    """Convert team xwOBA allowed to Savant xERA using season pitcher curve (or power-law fallback)."""
    x_in = pd.to_numeric(xwoba_vals, errors="coerce")
    if curve_df is not None and not curve_df.empty and {"est_woba", "xera"}.issubset(curve_df.columns):
        c = curve_df[["est_woba", "xera"]].apply(pd.to_numeric, errors="coerce").dropna()
        c = c[(c["est_woba"] > 0.15) & (c["xera"] >= 0.0) & (c["xera"] <= 15.0)]
        if len(c) >= 15:
            c_grp = c.groupby("est_woba", as_index=False)["xera"].mean().sort_values("est_woba")
            xs = c_grp["est_woba"].to_numpy(dtype=float)
            ys = c_grp["xera"].to_numpy(dtype=float)
            out = np.where(x_in.notna(), np.interp(x_in.fillna(xs.mean()).to_numpy(dtype=float), xs, ys), np.nan)
            return pd.Series(out, index=xwoba_vals.index, dtype=float)
    # Deterministic Savant-calibrated fallback (53.1 * xwOBA^2.20 matches 2024–2026 within ~0.18)
    out_fb = np.where(x_in.notna() & (x_in > 0), 53.1 * np.power(x_in.clip(lower=0.10), 2.20), np.nan)
    return pd.Series(out_fb, index=xwoba_vals.index, dtype=float)


def _fetch_savant_statcast_side_year(side: str, yr: int) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    warns: list[str] = []
    team_type = "pitcher-team" if side == "pitcher" else "batter-team"
    url_ex = f"{SAVANT_BASE}/expected_statistics?type={team_type}&year={yr}&position=&team=&min=q&csv=true"
    df_ex = fetch_savant_csv(url_ex, timeout=18, max_retries=2)
    if df_ex.empty:
        warns.append(f"Baseball Savant expected_statistics ({team_type}, {yr}) unavailable.")
    else:
        df_ex["season"] = yr
        if side == "pitcher" and "xera" not in df_ex.columns and "est_woba" in df_ex.columns:
            url_curve = f"{SAVANT_BASE}/expected_statistics?type=pitcher&year={yr}&position=&team=&min=50&csv=true"
            curve_df = fetch_savant_csv(url_curve, timeout=15, usecols={"est_woba", "xera"}, max_retries=2)
            df_ex["xera"] = _interpolate_xera_from_xwoba(df_ex["est_woba"], curve_df)
            del curve_df

    url_sc = f"{SAVANT_BASE}/statcast?type={team_type}&year={yr}&position=&team=&min=q&csv=true"
    df_sc = fetch_savant_csv(url_sc, timeout=18, max_retries=2)
    if df_sc.empty:
        warns.append(f"Baseball Savant statcast ({team_type}, {yr}) unavailable.")
    else:
        df_sc["season"] = yr
    return df_ex, df_sc, warns


def _aggregate_savant_expected_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame()
    raw = pd.concat(frames, ignore_index=True)
    id_col = "team_id" if "team_id" in raw.columns else ("team" if "team" in raw.columns else None)
    if id_col is None:
        return pd.DataFrame()
    raw["team_code"] = raw[id_col].map(normalize_mlb_team_abbrev)
    raw = raw[raw["team_code"].isin(TEAM_CODE_TO_META)].copy()
    if raw.empty:
        return pd.DataFrame()

    raw["pa"] = pd.to_numeric(raw.get("pa"), errors="coerce").fillna(0.0)
    raw["bip"] = pd.to_numeric(raw.get("bip"), errors="coerce").fillna(0.0)
    metric_cols = {
        "est_ba": "xBA",
        "est_slg": "xSLG",
        "woba": "wOBA",
        "est_woba": "xwOBA",
        "xera": "xERA",
    }
    agg_spec: dict[str, tuple[str, str]] = {"_pa": ("pa", "sum"), "_bip": ("bip", "sum")}
    present_out: list[str] = []
    for src_c, dst_c in metric_cols.items():
        if src_c not in raw.columns:
            continue
        vals = pd.to_numeric(raw[src_c], errors="coerce")
        w = np.where(vals.notna(), raw["pa"], 0.0)
        raw[f"_ws_{dst_c}"] = vals.fillna(0.0) * w
        raw[f"_wp_{dst_c}"] = w
        agg_spec[f"_ws_{dst_c}"] = (f"_ws_{dst_c}", "sum")
        agg_spec[f"_wp_{dst_c}"] = (f"_wp_{dst_c}", "sum")
        present_out.append(dst_c)

    grouped = raw.groupby("team_code", as_index=False).agg(**agg_spec)
    out = pd.DataFrame({"team_code": grouped["team_code"], "_sav_pa": grouped["_pa"], "_sav_bip": grouped["_bip"]})
    for dst_c in present_out:
        wp = grouped[f"_wp_{dst_c}"]
        out[dst_c] = np.where(wp > 0, grouped[f"_ws_{dst_c}"] / wp, np.nan)
    return out


def _aggregate_savant_contact_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame()
    raw = pd.concat(frames, ignore_index=True)
    id_col = "team_id" if "team_id" in raw.columns else ("team" if "team" in raw.columns else None)
    if id_col is None:
        return pd.DataFrame()
    raw["team_code"] = raw[id_col].map(normalize_mlb_team_abbrev)
    raw = raw[raw["team_code"].isin(TEAM_CODE_TO_META)].copy()
    if raw.empty:
        return pd.DataFrame()

    raw["attempts"] = pd.to_numeric(raw.get("attempts"), errors="coerce").fillna(0.0)
    has_hh_cnt = "ev95plus" in raw.columns
    has_brl_cnt = "barrels" in raw.columns
    raw["ev95plus"] = pd.to_numeric(raw.get("ev95plus"), errors="coerce").fillna(0.0) if has_hh_cnt else 0.0
    raw["barrels"] = pd.to_numeric(raw.get("barrels"), errors="coerce").fillna(0.0) if has_brl_cnt else 0.0

    rate_cols = {
        "avg_hit_speed": "Avg EV",
        "avg_hit_angle": "Avg LA",
        "anglesweetspotpercent": "Sweet-Spot%",
        "ev95percent": "Hard-Hit%",
        "brl_percent": "Barrel%",
    }
    agg_spec: dict[str, tuple[str, str]] = {"_att": ("attempts", "sum"), "_hh": ("ev95plus", "sum"), "_brl": ("barrels", "sum")}
    for src_c, dst_c in rate_cols.items():
        if src_c not in raw.columns:
            continue
        vals = pd.to_numeric(raw[src_c], errors="coerce")
        w = np.where(vals.notna(), raw["attempts"], 0.0)
        raw[f"_ws_{dst_c}"] = vals.fillna(0.0) * w
        raw[f"_wp_{dst_c}"] = w
        agg_spec[f"_ws_{dst_c}"] = (f"_ws_{dst_c}", "sum")
        agg_spec[f"_wp_{dst_c}"] = (f"_wp_{dst_c}", "sum")

    grouped = raw.groupby("team_code", as_index=False).agg(**agg_spec)
    out = pd.DataFrame({"team_code": grouped["team_code"], "_sav_att": grouped["_att"]})
    for src_c, dst_c in rate_cols.items():
        if f"_ws_{dst_c}" in grouped.columns:
            wp = grouped[f"_wp_{dst_c}"]
            out[dst_c] = np.where(wp > 0, grouped[f"_ws_{dst_c}"] / wp, np.nan)
    if has_hh_cnt and (grouped["_att"] > 0).any():
        out["Hard-Hit%"] = np.where(grouped["_att"] > 0, 100.0 * grouped["_hh"] / grouped["_att"], out.get("Hard-Hit%", np.nan))
    if has_brl_cnt and (grouped["_att"] > 0).any():
        out["Barrel%"] = np.where(grouped["_att"] > 0, 100.0 * grouped["_brl"] / grouped["_att"], out.get("Barrel%", np.nan))
    return out


@st.cache_data(ttl=86400, max_entries=6, show_spinner=False)
def load_savant_team_statcast(years_tuple: tuple[int, ...]) -> dict[str, Any]:
    """Fetch and weight Savant team expected_statistics and statcast CSVs across years_tuple."""
    warnings: list[str] = []
    p_ex_f, p_sc_f, h_ex_f, h_sc_f = [], [], [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_fetch_savant_statcast_side_year, side, yr): (side, yr) for yr in years_tuple for side in ("pitcher", "batter")}
        for fut in as_completed(futs):
            side, _ = futs[fut]
            df_ex, df_sc, ws = fut.result()
            warnings.extend(ws)
            if side == "pitcher":
                if not df_ex.empty:
                    p_ex_f.append(df_ex)
                if not df_sc.empty:
                    p_sc_f.append(df_sc)
            else:
                if not df_ex.empty:
                    h_ex_f.append(df_ex)
                if not df_sc.empty:
                    h_sc_f.append(df_sc)

    p_ex = _aggregate_savant_expected_frames(p_ex_f)
    p_sc = _aggregate_savant_contact_frames(p_sc_f)
    h_ex = _aggregate_savant_expected_frames(h_ex_f)
    h_sc = _aggregate_savant_contact_frames(h_sc_f)
    del p_ex_f, p_sc_f, h_ex_f, h_sc_f

    def _merge_ex_sc(ex_df: pd.DataFrame, sc_df: pd.DataFrame) -> pd.DataFrame:
        if ex_df.empty:
            return sc_df
        if sc_df.empty:
            return ex_df
        return ex_df.merge(sc_df, on="team_code", how="outer")

    out = {
        "pitching": _merge_ex_sc(p_ex, p_sc),
        "hitting": _merge_ex_sc(h_ex, h_sc),
        "warnings": warnings,
    }
    _release_memory()
    return out


def normalize_arsenal_rv_sign(df: pd.DataFrame, side: str) -> pd.Series:
    """Enforce RV/100 sign convention: pitcher + = runs saved; hitter + = runs created."""
    rv_vals = pd.to_numeric(df.get("run_value_per_100"), errors="coerce")
    if rv_vals is None or rv_vals.dropna().empty:
        return pd.Series(0.0, index=df.index, dtype=float)
    sign = 1.0
    if "woba" in df.columns and "pitches" in df.columns:
        chk = pd.DataFrame({
            "rv": rv_vals,
            "woba": pd.to_numeric(df["woba"], errors="coerce"),
            "pitches": pd.to_numeric(df["pitches"], errors="coerce"),
        }).dropna()
        chk = chk[chk["pitches"] >= 50]
        if len(chk) >= 20:
            corr = chk["rv"].corr(chk["woba"])
            if pd.notna(corr):
                if side == "pitcher" and corr > 0:
                    sign = -1.0
                elif side == "batter" and corr < 0:
                    sign = -1.0
    return rv_vals * sign


def _aggregate_arsenal_frames(frames: list[pd.DataFrame], side: str) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame()
    raw = pd.concat(frames, ignore_index=True)
    if raw.empty:
        return pd.DataFrame()

    team_col = next((c for c in ("team_id", "team_name_alt", "team") if c in raw.columns), None)
    pitch_col = "pitch_name" if "pitch_name" in raw.columns else ("pitch_type" if "pitch_type" in raw.columns else None)
    if team_col is None or pitch_col is None:
        return pd.DataFrame()

    raw["team_code"] = raw[team_col].map(normalize_mlb_team_abbrev)
    raw = raw[raw["team_code"].isin(TEAM_CODE_TO_META)].copy()
    if raw.empty:
        return pd.DataFrame()

    raw["pitch_name"] = raw[pitch_col].fillna("Other").apply(canonical_pitch_name)
    raw["pitches"] = pd.to_numeric(raw.get("pitches"), errors="coerce").fillna(0.0)
    raw["pa"] = pd.to_numeric(raw.get("pa"), errors="coerce").fillna(0.0)
    rv100_norm = normalize_arsenal_rv_sign(raw, side=side)
    raw["signed_rv"] = rv100_norm.fillna(0.0) * (raw["pitches"] / 100.0)

    for c_src in ("whiff_percent", "ba", "slg", "woba", "est_woba", "hard_hit_percent"):
        raw[c_src] = pd.to_numeric(raw.get(c_src), errors="coerce") if c_src in raw.columns else np.nan
    for c_p in ("whiff_percent", "hard_hit_percent"):
        if raw[c_p].notna().any() and raw[c_p].median() <= 1.0:
            raw[c_p] = raw[c_p] * 100.0

    raw["_wh_num"] = raw["whiff_percent"].fillna(0.0) * raw["pitches"]
    raw["_wh_den"] = np.where(raw["whiff_percent"].notna(), raw["pitches"], 0.0)
    raw["_hh_num"] = raw["hard_hit_percent"].fillna(0.0) * raw["pitches"]
    raw["_hh_den"] = np.where(raw["hard_hit_percent"].notna(), raw["pitches"], 0.0)
    for c_pa in ("ba", "slg", "woba", "est_woba"):
        raw[f"_{c_pa}_num"] = raw[c_pa].fillna(0.0) * raw["pa"]
        raw[f"_{c_pa}_den"] = np.where(raw[c_pa].notna(), raw["pa"], 0.0)

    grp = raw.groupby(["team_code", "pitch_name"], as_index=False).agg(
        Pitches=("pitches", "sum"),
        PA=("pa", "sum"),
        signed_rv=("signed_rv", "sum"),
        _wh_num=("_wh_num", "sum"),
        _wh_den=("_wh_den", "sum"),
        _hh_num=("_hh_num", "sum"),
        _hh_den=("_hh_den", "sum"),
        _ba_num=("_ba_num", "sum"),
        _ba_den=("_ba_den", "sum"),
        _slg_num=("_slg_num", "sum"),
        _slg_den=("_slg_den", "sum"),
        _woba_num=("_woba_num", "sum"),
        _woba_den=("_woba_den", "sum"),
        _est_woba_num=("_est_woba_num", "sum"),
        _est_woba_den=("_est_woba_den", "sum"),
    )
    team_totals = grp.groupby("team_code")["Pitches"].transform("sum")
    out = pd.DataFrame({
        "team_code": grp["team_code"],
        "pitch_name": grp["pitch_name"],
        "Pitches": grp["Pitches"].round().astype(int),
        "PA": grp["PA"].round().astype(int),
        "Usage%": np.where(team_totals > 0, 100.0 * grp["Pitches"] / team_totals, 0.0),
        "RV/100": np.where(grp["Pitches"] > 0, 100.0 * grp["signed_rv"] / grp["Pitches"], np.nan),
        "Whiff%": np.where(grp["_wh_den"] > 0, grp["_wh_num"] / grp["_wh_den"], np.nan),
        "Hard-Hit%": np.where(grp["_hh_den"] > 0, grp["_hh_num"] / grp["_hh_den"], np.nan),
        "BA": np.where(grp["_ba_den"] > 0, grp["_ba_num"] / grp["_ba_den"], np.nan),
        "SLG": np.where(grp["_slg_den"] > 0, grp["_slg_num"] / grp["_slg_den"], np.nan),
        "wOBA": np.where(grp["_woba_den"] > 0, grp["_woba_num"] / grp["_woba_den"], np.nan),
        "xwOBA": np.where(grp["_est_woba_den"] > 0, grp["_est_woba_num"] / grp["_est_woba_den"], np.nan),
    })
    out["is_small_sample"] = out["Pitches"] < 50
    return out.sort_values(["team_code", "Pitches"], ascending=[True, False]).reset_index(drop=True)


@st.cache_data(ttl=86400, max_entries=6, show_spinner=False)
def load_savant_team_arsenal(years_tuple: tuple[int, ...]) -> dict[str, Any]:
    """Fetch team pitch-arsenal stats and hitting Chase%/Whiff% across years_tuple."""
    warnings: list[str] = []
    pit_frames: list[pd.DataFrame] = []
    bat_frames: list[pd.DataFrame] = []
    disc_rows: list[dict] = []

    use_cols_ars = {
        "player_id", "team_id", "team_name_alt", "team", "pitch_type", "pitch_name",
        "run_value_per_100", "pitches", "pa", "ba", "slg", "woba", "est_woba",
        "whiff_percent", "hard_hit_percent",
    }

    for yr in years_tuple:
        pid_team_map: dict[int, tuple[str, float]] = {}
        for side in ("pitcher", "batter"):
            url_team = f"{SAVANT_BASE}/pitch-arsenal-stats?type={side}-team&pitchType=&year={yr}&team=&min=0&csv=true"
            df_a = fetch_savant_csv(url_team, timeout=16, usecols=use_cols_ars, max_retries=2)
            if df_a.empty:
                # Verified Savant behavior: type={side}-team returns 0 rows; aggregate player rows by team_name_alt
                url_pl = f"{SAVANT_BASE}/pitch-arsenal-stats?type={side}&pitchType=&year={yr}&team=&min=0&csv=true"
                df_a = fetch_savant_csv(url_pl, timeout=22, usecols=use_cols_ars, max_retries=2)
            if df_a.empty:
                warnings.append(f"Baseball Savant pitch-arsenal-stats ({side}, {yr}) unavailable.")
                continue
            if side == "batter" and {"player_id", "team_name_alt", "pitches"}.issubset(df_a.columns):
                tmp_pid = pd.to_numeric(df_a["player_id"], errors="coerce")
                tmp_p = pd.to_numeric(df_a["pitches"], errors="coerce").fillna(0.0)
                tmp_tm = df_a["team_name_alt"].map(normalize_mlb_team_abbrev)
                for pid_v, tm_v, p_v in zip(tmp_pid, tmp_tm, tmp_p):
                    if pd.isna(pid_v) or tm_v not in TEAM_CODE_TO_META:
                        continue
                    pi = int(pid_v)
                    prev = pid_team_map.get(pi)
                    if prev is None or p_v > prev[1]:
                        pid_team_map[pi] = (tm_v, float(p_v))
            if side == "pitcher":
                pit_frames.append(df_a)
            else:
                bat_frames.append(df_a)

        # Optional PA-weighted team Chase% (oz_swing_percent) & Whiff% from Savant custom batter leaderboard
        if pid_team_map:
            url_cust = (
                f"{SAVANT_BASE}/custom?year={yr}&type=batter&filter=&min=1"
                f"&selections=pa,oz_swing_percent,z_swing_percent,whiff_percent&chart=false&csv=true"
            )
            df_c = fetch_savant_csv(
                url_cust, timeout=16, usecols={"player_id", "pa", "oz_swing_percent", "whiff_percent"}, max_retries=2
            )
            if not df_c.empty and {"player_id", "pa"}.issubset(df_c.columns):
                pids = pd.to_numeric(df_c["player_id"], errors="coerce")
                pas = pd.to_numeric(df_c["pa"], errors="coerce").fillna(0.0)
                ozs = pd.to_numeric(df_c.get("oz_swing_percent"), errors="coerce")
                whs = pd.to_numeric(df_c.get("whiff_percent"), errors="coerce")
                for pid_v, pa_v, oz_v, wh_v in zip(pids, pas, ozs, whs):
                    if pd.isna(pid_v) or pa_v <= 0:
                        continue
                    t_info = pid_team_map.get(int(pid_v))
                    if not t_info:
                        continue
                    disc_rows.append({
                        "team_code": t_info[0],
                        "pa": float(pa_v),
                        "oz_num": float(oz_v) * float(pa_v) if pd.notna(oz_v) else 0.0,
                        "oz_den": float(pa_v) if pd.notna(oz_v) else 0.0,
                        "wh_num": float(wh_v) * float(pa_v) if pd.notna(wh_v) else 0.0,
                        "wh_den": float(pa_v) if pd.notna(wh_v) else 0.0,
                    })
                del df_c

    pit_ars = _aggregate_arsenal_frames(pit_frames, side="pitcher")
    bat_ars = _aggregate_arsenal_frames(bat_frames, side="batter")
    del pit_frames, bat_frames

    bat_disc = pd.DataFrame()
    if disc_rows:
        d_raw = pd.DataFrame(disc_rows).groupby("team_code", as_index=False).sum()
        bat_disc = pd.DataFrame({
            "team_code": d_raw["team_code"],
            "Chase%": np.where(d_raw["oz_den"] > 0, d_raw["oz_num"] / d_raw["oz_den"], np.nan),
            "Whiff%": np.where(d_raw["wh_den"] > 0, d_raw["wh_num"] / d_raw["wh_den"], np.nan),
        })
        if (bat_disc["Chase%"].dropna().median() if bat_disc["Chase%"].notna().any() else 50.0) <= 1.0:
            bat_disc["Chase%"] = bat_disc["Chase%"] * 100.0
        if (bat_disc["Whiff%"].dropna().median() if bat_disc["Whiff%"].notna().any() else 50.0) <= 1.0:
            bat_disc["Whiff%"] = bat_disc["Whiff%"] * 100.0

    # Derive batting overall Whiff% fallback directly from bat_ars if custom endpoint failed
    if (bat_disc.empty or bat_disc["Whiff%"].isna().all()) and not bat_ars.empty:
        bw = bat_ars.assign(_w=bat_ars["Whiff%"].fillna(0.0) * bat_ars["Pitches"], _d=np.where(bat_ars["Whiff%"].notna(), bat_ars["Pitches"], 0.0))
        b_grp = bw.groupby("team_code", as_index=False).agg(_w=("_w", "sum"), _d=("_d", "sum"))
        wh_fb = pd.DataFrame({
            "team_code": b_grp["team_code"],
            "Chase%": np.nan,
            "Whiff%": np.where(b_grp["_d"] > 0, b_grp["_w"] / b_grp["_d"], np.nan),
        })
        bat_disc = wh_fb

    _release_memory()
    return {
        "pitching_arsenal": pit_ars,
        "hitting_arsenal": bat_ars,
        "hitting_discipline": bat_disc,
        "warnings": warnings,
    }


def extract_parquet_pitching_enrichment(league_bundle: dict | None) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    """Aggregate pitch-level Strike%, CSW%, Whiff%, In-Play%, RV/100, xRV/100 for all 30 teams from team_staff_summary."""
    if not league_bundle or not league_bundle.get("has_data", False):
        return {}, {}
    src = league_bundle.get("team_staff_summary", pd.DataFrame())
    if src is None or src.empty or "pitching_team" not in src.columns:
        return {}, {}

    work = src.copy()
    work["team_code"] = work["pitching_team"].astype(str).map(normalize_mlb_team_abbrev)
    work = work[work["team_code"].isin(TEAM_CODE_TO_META)].copy()
    if work.empty:
        return {}, {}

    candidate_cols = [
        "pitches", "takes", "called_strikes", "balls_thrown", "swings", "whiffs", "fouls", "csw",
        "pa", "ab", "hits", "tb", "outs", "k", "bb", "hbp", "hr", "sf", "bip",
        "ev_sum", "ev_n", "hard_hit_n", "barrel_n", "barrel_n_valid",
        "xba_sum", "xba_n", "woba_sum", "woba_denom", "xwoba_sum", "xwoba_denom",
        "rv_sum", "rv_n", "xrv_sum", "xrv_n",
    ]
    sum_cols = [c for c in candidate_cols if c in work.columns]

    role_s = work["staff_role"].astype(str).str.upper() if "staff_role" in work.columns else pd.Series("", index=work.index)
    stand_s = work["stand"].astype(str).str.upper() if "stand" in work.columns else pd.Series("", index=work.index)

    slices: dict[str, pd.DataFrame] = {
        "all": work,
        "sp": work[role_s.str.contains("SP")],
        "rp": work[role_s.str.contains("RP")],
        "vr": work[stand_s == "R"],
        "vl": work[stand_s == "L"],
    }

    enrich_by_split: dict[str, pd.DataFrame] = {}
    mlb_avg_by_split: dict[str, dict[str, Any]] = {}

    def _to_enrich_row(code: str, m: dict[str, Any]) -> dict[str, Any]:
        return {
            "team_code": code,
            "pq_Strike%": (m["Strike%"] * 100.0) if pd.notna(m.get("Strike%")) else np.nan,
            "pq_CSW%": (m["CSW%"] * 100.0) if pd.notna(m.get("CSW%")) else np.nan,
            "pq_Whiff%": (m["Whiff%"] * 100.0) if pd.notna(m.get("Whiff%")) else np.nan,
            "pq_In-Play%": (m["In-Play%"] * 100.0) if pd.notna(m.get("In-Play%")) else np.nan,
            "pq_RV/100": m.get("RV/100", np.nan),
            "pq_xRV/100": m.get("xRV/100", np.nan),
            "pq_xwOBA": m.get("xwOBA", np.nan),
            "pq_wOBA": m.get("wOBA", np.nan),
            "pq_xBA": m.get("xBA", np.nan),
            "pq_Avg EV": m.get("Avg_EV", np.nan),
            "pq_Hard-Hit%": (m["HardHit%"] * 100.0) if pd.notna(m.get("HardHit%")) else np.nan,
            "pq_Barrel%": (m["Barrel%"] * 100.0) if pd.notna(m.get("Barrel%")) else np.nan,
            "pq_PA": int(m.get("PA", 0)),
            "pq_AB": int(m.get("AB", 0)),
            "pq_Hits": int(m.get("Hits", 0)),
            "pq_TB": int(m.get("TB", 0)),
            "pq_Outs": int(m.get("Outs", 0)),
            "pq_K": int(m.get("K", 0)),
            "pq_BB": int(m.get("BB", 0)),
            "pq_HBP": int(m.get("HBP", 0)),
            "pq_HR": int(m.get("HR", 0)),
            "pq_SF": int(m.get("SF", 0)),
            "pq_Pitches": int(m.get("Pitches", 0)),
        }

    for scode, sdf in slices.items():
        if sdf.empty:
            continue
        grp = sdf.groupby("team_code", as_index=False, observed=True)[sum_cols].sum()
        rows = [_to_enrich_row(str(r["team_code"]), _compute_seq_row_metrics(r)) for _, r in grp.iterrows()]
        enrich_by_split[scode] = pd.DataFrame(rows).sort_values("team_code").reset_index(drop=True)
        tot = {c: sdf[c].sum() for c in sum_cols}
        mlb_avg_by_split[scode] = _to_enrich_row("MLB_AVG", _compute_seq_row_metrics(tot))
    return enrich_by_split, mlb_avg_by_split


def build_parquet_pitching_split_fallback(
    pq_enrich_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build traditional-compatible pitching split stats from Parquet enrichment if MLB API omits SP/RP."""
    if pq_enrich_df is None or pq_enrich_df.empty:
        return pd.DataFrame(), {}
    rows = []
    tot = {"outs": 0, "h": 0, "bb": 0, "hbp": 0, "so": 0, "hr": 0, "ab": 0, "pa": 0, "sf": 0, "tb": 0}
    for _, r in pq_enrich_df.iterrows():
        outs = int(r.get("pq_Outs", 0))
        h = int(r.get("pq_Hits", 0))
        bb = int(r.get("pq_BB", 0))
        hbp = int(r.get("pq_HBP", 0))
        so = int(r.get("pq_K", 0))
        hr = int(r.get("pq_HR", 0))
        ab = int(r.get("pq_AB", 0))
        pa = int(r.get("pq_PA", 0))
        sf = int(r.get("pq_SF", 0))
        tb = int(r.get("pq_TB", 0))
        for k, v in (("outs", outs), ("h", h), ("bb", bb), ("hbp", hbp), ("so", so), ("hr", hr), ("ab", ab), ("pa", pa), ("sf", sf), ("tb", tb)):
            tot[k] += v
        rec = _recompute_pitching_rates_from_counts({
            "outs": outs, "er": 0, "r": 0, "has_runs": False, "h": h, "hr": hr,
            "bb": bb, "hbp": hbp, "so": so, "ab": ab, "pa": pa, "sf": sf, "tb": tb, "g": 0,
        })
        rec["ERA"] = np.nan  # Earned runs unavailable in pitch-level Parquet
        rec["ER"] = np.nan
        rec["team_code"] = str(r["team_code"])
        rows.append(rec)
    n_t = max(1, len(rows))
    avg_rec = _recompute_pitching_rates_from_counts({**tot, "er": 0, "r": 0, "has_runs": False, "g": 0})
    avg_rec["ERA"] = np.nan
    avg_rec["ER"] = np.nan
    avg_rec["Outs"] = int(round(avg_rec["Outs"] / n_t))
    avg_rec["IP"] = (avg_rec["IP"] / n_t) if pd.notna(avg_rec.get("IP")) else np.nan
    avg_rec["team_code"] = "MLB_AVG"
    return pd.DataFrame(rows).sort_values("team_code").reset_index(drop=True), avg_rec


def _zscore_df(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    z = pd.DataFrame(index=df.index)
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce")
        med = float(s.median()) if s.notna().any() else 0.0
        s_fill = s.fillna(med)
        sd = float(s_fill.std(ddof=0))
        z[c] = (s_fill - float(s_fill.mean())) / sd if sd > 1e-9 else 0.0
    return z


def compute_team_styles(team_df: pd.DataFrame, side: str) -> pd.DataFrame:
    """Assign dugout style badges and pairwise Euclidean Closest Style Twins across all clubs."""
    if team_df is None or team_df.empty:
        return pd.DataFrame()
    out = team_df.copy().reset_index(drop=True)

    if side == "pitching":
        candidates = ["K%", "BB%", "CSW%", "Whiff%", "Hard-Hit%", "Barrel%"]
        if "CSW%" not in out.columns or out["CSW%"].notna().sum() < 5:
            candidates = ["K%", "BB%", "Strike%", "Whiff%", "Hard-Hit%", "Barrel%"]
    else:
        candidates = ["K%", "BB%", "Chase%", "Barrel%", "Hard-Hit%", "xwOBA"]
        if "Chase%" not in out.columns or out["Chase%"].notna().sum() < 5:
            candidates = ["K%", "BB%", "Whiff%", "Barrel%", "Hard-Hit%", "xwOBA"]

    feats = [c for c in candidates if c in out.columns and pd.to_numeric(out[c], errors="coerce").notna().sum() >= 3]
    if len(feats) < 2:
        out["style_badge"] = "Balanced Staff" if side == "pitching" else "Balanced Offense"
        out["twin_1"] = ""
        out["twin_1_dist"] = np.nan
        out["twin_2"] = ""
        out["twin_2_dist"] = np.nan
        out["style_twins_label"] = "---"
        return out

    z = _zscore_df(out, feats)

    def _zv(idx_i: int, col_name: str) -> float:
        return float(z.at[idx_i, col_name]) if col_name in z.columns else 0.0

    badges: list[str] = []
    for i in range(len(out)):
        if side == "pitching":
            k_z = _zv(i, "K%")
            bb_z = _zv(i, "BB%")
            cmd_z = _zv(i, "CSW%") if "CSW%" in z.columns else _zv(i, "Strike%")
            wh_z = _zv(i, "Whiff%")
            hh_z = _zv(i, "Hard-Hit%")
            br_z = _zv(i, "Barrel%")
            scores = {
                "Strike-Zone Dominators": 0.9 * k_z + 1.1 * cmd_z - 0.9 * bb_z,
                "Bat-Missers": 1.1 * k_z + 1.2 * wh_z,
                "Weak-Contact Staff": -1.2 * hh_z - 1.1 * br_z,
                "Walk-Heavy Power Arms": 1.1 * bb_z + 0.8 * k_z + 0.6 * wh_z,
                "Pitch-to-Contact Staff": -1.0 * k_z - 0.8 * wh_z - 0.6 * bb_z,
            }
            best_lbl, best_s = max(scores.items(), key=lambda kv: kv[1])
            badges.append(best_lbl if best_s >= 0.45 else "Balanced Staff")
        else:
            k_z = _zv(i, "K%")
            bb_z = _zv(i, "BB%")
            ch_z = _zv(i, "Chase%") if "Chase%" in z.columns else _zv(i, "Whiff%")
            br_z = _zv(i, "Barrel%")
            hh_z = _zv(i, "Hard-Hit%")
            xw_z = _zv(i, "xwOBA")
            scores = {
                "Patient Power": 1.0 * bb_z + 1.0 * br_z + 0.6 * hh_z - 0.6 * ch_z,
                "Free-Swinging Sluggers": 1.0 * k_z + 0.8 * ch_z + 0.9 * br_z + 0.6 * hh_z,
                "Contact Pests": -1.2 * k_z - 0.6 * br_z - 0.5 * hh_z,
                "Disciplined Lineup": 1.1 * bb_z - 1.0 * ch_z + 0.4 * xw_z - 0.4 * k_z,
            }
            best_lbl, best_s = max(scores.items(), key=lambda kv: kv[1])
            badges.append(best_lbl if best_s >= 0.45 else "Balanced Offense")

    out["style_badge"] = badges

    # Pairwise standardized Euclidean distance matrix (symmetric, strictly excluding self)
    mat = z[feats].to_numpy(dtype=float)
    codes = out["team_code"].astype(str).tolist()
    n = len(codes)
    diff = mat[:, None, :] - mat[None, :, :]
    dist_mat = np.sqrt(np.sum(diff * diff, axis=2))

    twin_1_list, twin_1_d, twin_2_list, twin_2_d, twins_lbl = [], [], [], [], []
    for i in range(n):
        candidates_d = [(dist_mat[i, j], codes[j]) for j in range(n) if j != i and codes[j] != codes[i]]
        candidates_d.sort(key=lambda x: (x[0], x[1]))
        t1_d, t1_c = candidates_d[0] if len(candidates_d) >= 1 else (np.nan, "")
        t2_d, t2_c = candidates_d[1] if len(candidates_d) >= 2 else (np.nan, "")
        twin_1_list.append(t1_c)
        twin_1_d.append(round(float(t1_d), 3) if pd.notna(t1_d) else np.nan)
        twin_2_list.append(t2_c)
        twin_2_d.append(round(float(t2_d), 3) if pd.notna(t2_d) else np.nan)
        twins_lbl.append(f"{t1_c} & {t2_c}" if (t1_c and t2_c) else (t1_c or "---"))

    out["twin_1"] = twin_1_list
    out["twin_1_dist"] = twin_1_d
    out["twin_2"] = twin_2_list
    out["twin_2_dist"] = twin_2_d
    out["style_twins_label"] = twins_lbl
    return out


def compute_style_distance_matrix(team_df: pd.DataFrame, side: str) -> pd.DataFrame:
    """Return full symmetric standardized Euclidean distance matrix indexed/columned by team_code."""
    if team_df is None or team_df.empty:
        return pd.DataFrame()
    work = team_df.reset_index(drop=True)
    if side == "pitching":
        candidates = ["K%", "BB%", "CSW%", "Whiff%", "Hard-Hit%", "Barrel%"]
        if "CSW%" not in work.columns or work["CSW%"].notna().sum() < 5:
            candidates = ["K%", "BB%", "Strike%", "Whiff%", "Hard-Hit%", "Barrel%"]
    else:
        candidates = ["K%", "BB%", "Chase%", "Barrel%", "Hard-Hit%", "xwOBA"]
        if "Chase%" not in work.columns or work["Chase%"].notna().sum() < 5:
            candidates = ["K%", "BB%", "Whiff%", "Barrel%", "Hard-Hit%", "xwOBA"]
    feats = [c for c in candidates if c in work.columns and pd.to_numeric(work[c], errors="coerce").notna().sum() >= 3]
    if not feats:
        return pd.DataFrame()
    z = _zscore_df(work, feats)
    mat = z[feats].to_numpy(dtype=float)
    diff = mat[:, None, :] - mat[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=2))
    codes = work["team_code"].astype(str).tolist()
    return pd.DataFrame(dmat, index=codes, columns=codes)


def rank_teams_for_metric(df: pd.DataFrame, metric: str, higher_is_better: bool) -> pd.Series:
    """Compute 1st–30th MLB rank (1 = best) respecting lower-vs-higher directionality."""
    if df.empty or metric not in df.columns:
        return pd.Series(np.nan, index=df.index)
    vals = pd.to_numeric(df[metric], errors="coerce")
    return vals.rank(ascending=(not higher_is_better), method="min")


def compute_mlb_percentiles(df: pd.DataFrame, metric_specs: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Compute 1–100 MLB percentile columns (100 = best in MLB, 1 = worst) for each metric."""
    out = pd.DataFrame({"team_code": df["team_code"].values}, index=df.index)
    for m, spec in metric_specs.items():
        if m not in df.columns:
            continue
        vals = pd.to_numeric(df[m], errors="coerce")
        valid_n = int(vals.notna().sum())
        if valid_n <= 1:
            out[m] = np.nan
            continue
        # Rank ascending=True if higher_is_better so best team gets valid_n -> percentile 100
        ranks = vals.rank(ascending=bool(spec["higher_is_better"]), method="average")
        pcts = 1.0 + 99.0 * (ranks - 1.0) / (valid_n - 1.0)
        out[m] = pcts.round(1)
    return out


def compute_luck_gap_df(df: pd.DataFrame, side: str) -> pd.DataFrame:
    """Compute Actual vs. Expected luck/defense tax table sorted from most unlucky to luckiest."""
    if df is None or df.empty:
        return pd.DataFrame()
    if side == "pitching":
        actual_c, exp_c = "ERA", "xERA"
        thresh = 0.05
    else:
        actual_c, exp_c = "wOBA", "xwOBA"
        thresh = 0.004
    if actual_c not in df.columns or exp_c not in df.columns:
        return pd.DataFrame()
    work = df.copy()
    work["actual"] = pd.to_numeric(work[actual_c], errors="coerce")
    work["expected"] = pd.to_numeric(work[exp_c], errors="coerce")
    work = work.dropna(subset=["actual", "expected"]).copy()
    if work.empty:
        return pd.DataFrame()
    work["gap"] = work["actual"] - work["expected"]
    if side == "pitching":
        # Positive ERA - xERA => actual runs worse than expected => Unlucky / Defense Tax
        work["bucket"] = np.select(
            [work["gap"] > thresh, work["gap"] < -thresh],
            ["Unlucky / Defense Tax", "Overperforming / Lucky"],
            default="Aligned",
        )
        work = work.sort_values("gap", ascending=False).reset_index(drop=True)
    else:
        # Negative wOBA - xwOBA => actual hitting worse than expected => Unlucky / BABIP Tax
        work["bucket"] = np.select(
            [work["gap"] < -thresh, work["gap"] > thresh],
            ["Unlucky / BABIP Tax", "Overperforming / Lucky"],
            default="Aligned",
        )
        work = work.sort_values("gap", ascending=True).reset_index(drop=True)
    work["actual_col"] = actual_c
    work["expected_col"] = exp_c
    return work


def _merge_pitching_frame(
    base_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    sav_df: pd.DataFrame,
    pq_df: pd.DataFrame,
    styles_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    df = meta_df[["team_code", "team_name", "short_name", "league", "division", "venue_name"]].merge(
        base_df, on="team_code", how="left"
    )
    if sav_df is not None and not sav_df.empty:
        sav_cols = [c for c in ("team_code", "xERA", "xwOBA", "wOBA", "xBA", "xSLG", "Avg EV", "Avg LA", "Hard-Hit%", "Barrel%", "Sweet-Spot%") if c in sav_df.columns]
        df = df.merge(sav_df[sav_cols], on="team_code", how="left")
    if pq_df is not None and not pq_df.empty:
        pq_map = {
            "pq_Strike%": "Strike%",
            "pq_CSW%": "CSW%",
            "pq_Whiff%": "Whiff%",
            "pq_In-Play%": "In-Play%",
            "pq_RV/100": "RV/100",
            "pq_xRV/100": "xRV/100",
        }
        pq_keep = ["team_code"] + [k for k in pq_map if k in pq_df.columns] + [c for c in ("pq_xwOBA", "pq_wOBA", "pq_xBA", "pq_Avg EV", "pq_Hard-Hit%", "pq_Barrel%") if c in pq_df.columns]
        df = df.merge(pq_df[pq_keep], on="team_code", how="left")
        for src_k, dst_k in pq_map.items():
            if src_k in df.columns:
                df[dst_k] = df[src_k]
                df = df.drop(columns=[src_k])
        # Fill missing Savant contact metrics cleanly from Parquet if Savant timed out
        for fb_k, dst_k in (("pq_xwOBA", "xwOBA"), ("pq_wOBA", "wOBA"), ("pq_xBA", "xBA"), ("pq_Avg EV", "Avg EV"), ("pq_Hard-Hit%", "Hard-Hit%"), ("pq_Barrel%", "Barrel%")):
            if fb_k in df.columns:
                if dst_k in df.columns:
                    df[dst_k] = df[dst_k].fillna(df[fb_k])
                else:
                    df[dst_k] = df[fb_k]
                df = df.drop(columns=[fb_k])
    if "Strike%" not in df.columns and "MLB_Strike%" in df.columns:
        df["Strike%"] = df["MLB_Strike%"]
    elif "Strike%" in df.columns and "MLB_Strike%" in df.columns:
        df["Strike%"] = df["Strike%"].fillna(df["MLB_Strike%"])
    if styles_df is not None and not styles_df.empty:
        st_cols = [c for c in ("team_code", "style_badge", "twin_1", "twin_1_dist", "twin_2", "twin_2_dist", "style_twins_label") if c in styles_df.columns]
        df = df.merge(styles_df[st_cols], on="team_code", how="left")
    return df.sort_values("team_code").reset_index(drop=True)


def _merge_hitting_frame(
    base_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    sav_df: pd.DataFrame,
    disc_df: pd.DataFrame,
    styles_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    df = meta_df[["team_code", "team_name", "short_name", "league", "division", "venue_name"]].merge(
        base_df, on="team_code", how="left"
    )
    if sav_df is not None and not sav_df.empty:
        sav_cols = [c for c in ("team_code", "xwOBA", "wOBA", "xBA", "xSLG", "Avg EV", "Avg LA", "Hard-Hit%", "Barrel%", "Sweet-Spot%") if c in sav_df.columns]
        df = df.merge(sav_df[sav_cols], on="team_code", how="left")
    if disc_df is not None and not disc_df.empty:
        disc_cols = [c for c in ("team_code", "Chase%", "Whiff%") if c in disc_df.columns]
        df = df.merge(disc_df[disc_cols], on="team_code", how="left")
    if styles_df is not None and not styles_df.empty:
        st_cols = [c for c in ("team_code", "style_badge", "twin_1", "twin_1_dist", "twin_2", "twin_2_dist", "style_twins_label") if c in styles_df.columns]
        df = df.merge(styles_df[st_cols], on="team_code", how="left")
    return df.sort_values("team_code").reset_index(drop=True)


def _build_mlb_avg_dict(df: pd.DataFrame, base_mlb: dict[str, Any] | None, metric_specs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    avg: dict[str, Any] = dict(base_mlb or {})
    avg["team_code"] = "MLB_AVG"
    avg["team_name"] = "MLB Average"
    avg["short_name"] = "MLB Avg"
    avg["style_badge"] = "League Baseline"
    for m in metric_specs:
        if m not in avg or pd.isna(avg.get(m)):
            if m in df.columns and pd.to_numeric(df[m], errors="coerce").notna().any():
                avg[m] = float(pd.to_numeric(df[m], errors="coerce").mean())
    return avg


def _blend_compound_splits(
    primary_df: pd.DataFrame,
    secondary_df: pd.DataFrame,
    all_df: pd.DataFrame,
    metric_specs: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Adjust primary split by secondary/overall ratio when MLB Stats API lacks compound splits."""
    if primary_df.empty:
        return all_df.copy()
    if secondary_df.empty or all_df.empty:
        return primary_df.copy()
    out = primary_df.copy().set_index("team_code")
    sec = secondary_df.set_index("team_code")
    ov = all_df.set_index("team_code")
    for m, spec in metric_specs.items():
        if not spec.get("split_aware", False):
            continue
        if m not in out.columns or m not in sec.columns or m not in ov.columns:
            continue
        if m in ("K-BB%", "Opp ISO", "ISO", "Opp OPS", "OPS"):
            continue  # Recomputed cleanly after components
        p_s = pd.to_numeric(out[m], errors="coerce")
        s_s = pd.to_numeric(sec[m].reindex(out.index), errors="coerce")
        o_s = pd.to_numeric(ov[m].reindex(out.index), errors="coerce")
        if spec["kind"] in ("rv",):
            out[m] = p_s + (s_s - o_s).fillna(0.0)
        else:
            ratio = np.where((o_s.notna()) & (o_s.abs() > 1e-6) & (s_s.notna()), s_s / o_s, 1.0)
            ratio = np.clip(ratio, 0.55, 1.65)
            out[m] = np.where(p_s.notna(), p_s * ratio, p_s)
    # Recompute derived sums/differences cleanly
    if {"Opp OBP", "Opp SLG"}.issubset(out.columns):
        out["Opp OPS"] = out["Opp OBP"] + out["Opp SLG"]
    if {"Opp SLG", "Opp BA"}.issubset(out.columns):
        out["Opp ISO"] = out["Opp SLG"] - out["Opp BA"]
    if {"OBP", "SLG"}.issubset(out.columns):
        out["OPS"] = out["OBP"] + out["SLG"]
    if {"SLG", "BA"}.issubset(out.columns):
        out["ISO"] = out["SLG"] - out["BA"]
    if {"K%", "BB%"}.issubset(out.columns):
        out["K-BB%"] = out["K%"] - out["BB%"]
    return out.reset_index()


def resolve_split_table(
    bundle: dict[str, Any],
    side: str,
    role: str = "All",
    platoon: str = "Overall",
    location: str = "All",
) -> tuple[pd.DataFrame, dict[str, Any], bool, str]:
    """Return (df_30, mlb_avg_dict, is_compound_blend, active_split_label) for the active split selection."""
    is_pit = side == "pitching"
    splits_map = bundle["pitching_tables"] if is_pit else bundle["hitting_tables"]
    avg_map = bundle["pitching_mlb_avg"] if is_pit else bundle["hitting_mlb_avg"]
    specs = METRIC_SPECS_PITCHING if is_pit else METRIC_SPECS_HITTING

    loc_code = {"Home": "h", "Road": "a"}.get(location, "all")
    if is_pit:
        role_code = {"SP": "sp", "Starters (SP)": "sp", "RP": "rp", "Relievers (RP)": "rp", "Bullpen (RP)": "rp"}.get(role, "all")
        primary_code = role_code
        label_parts = []
        if role_code != "all":
            label_parts.append("Starters (SP)" if role_code == "sp" else "Relievers (RP)")
        if loc_code != "all":
            label_parts.append("Home" if loc_code == "h" else "Road")
    else:
        plat_code = {"vs. RHP": "vr", "vs. LHP": "vl"}.get(platoon, "all")
        primary_code = plat_code
        label_parts = []
        if plat_code != "all":
            label_parts.append("vs. RHP" if plat_code == "vr" else "vs. LHP")
        if loc_code != "all":
            label_parts.append("Home" if loc_code == "h" else "Road")

    active_label = " • ".join(label_parts) if label_parts else "Overall Season"
    all_df = splits_map.get("all", pd.DataFrame())
    all_avg = avg_map.get("all", {})

    if primary_code == "all" and loc_code == "all":
        return all_df.copy(), dict(all_avg), False, active_label
    if primary_code != "all" and loc_code == "all":
        df_r = splits_map.get(primary_code, all_df)
        avg_r = avg_map.get(primary_code, all_avg)
        return df_r.copy(), dict(avg_r), False, active_label
    if primary_code == "all" and loc_code != "all":
        df_r = splits_map.get(loc_code, all_df)
        avg_r = avg_map.get(loc_code, all_avg)
        return df_r.copy(), dict(avg_r), False, active_label

    # Compound split (both Role/Platoon AND Home/Road active) -> multiplicative ratio blend
    df_p = splits_map.get(primary_code, all_df)
    df_l = splits_map.get(loc_code, all_df)
    blended = _blend_compound_splits(df_p, df_l, all_df, specs)
    avg_blend = _build_mlb_avg_dict(blended, avg_map.get(primary_code, all_avg), specs)
    return blended, avg_blend, True, active_label


def build_team_stats_bundle(
    years_tuple: tuple[int, ...],
    league_bundle: dict | None = None,
) -> dict[str, Any]:
    """Assemble unified 30-team pitching/hitting dataset, splits, Statcast, arsenal, styles & twins."""
    meta_df, w_meta = load_mlb_teams_metadata(years_tuple)
    mlb_trad = load_mlb_traditional_team_stats(years_tuple)
    sav_sc = load_savant_team_statcast(years_tuple)
    sav_ars = load_savant_team_arsenal(years_tuple)
    pq_enrich, pq_mlb_avg = extract_parquet_pitching_enrichment(league_bundle)

    raw_warnings = w_meta + mlb_trad["warnings"] + sav_sc["warnings"] + sav_ars["warnings"]

    p_splits_raw = dict(mlb_trad["pitching_splits"])
    p_avg_raw = dict(mlb_trad["pitching_mlb_avg"])
    h_splits_raw = dict(mlb_trad["hitting_splits"])
    h_avg_raw = dict(mlb_trad["hitting_mlb_avg"])

    # Verify SP/RP split availability; fall back to data/league/*.parquet when absent
    for role_code in ("sp", "rp"):
        has_role = role_code in p_splits_raw and len(p_splits_raw[role_code]) >= 20
        if not has_role and role_code in pq_enrich:
            fb_df, fb_avg = build_parquet_pitching_split_fallback(pq_enrich[role_code])
            if not fb_df.empty:
                p_splits_raw[role_code] = fb_df
                p_avg_raw[role_code] = fb_avg
                raw_warnings.append(f"MLB Stats API '{role_code.upper()}' split absent; using data/league Parquet fallback (ERA excluded).")

    if "all" not in p_splits_raw and "all" in pq_enrich:
        fb_df, fb_avg = build_parquet_pitching_split_fallback(pq_enrich["all"])
        if not fb_df.empty:
            p_splits_raw["all"] = fb_df
            p_avg_raw["all"] = fb_avg
            raw_warnings.append("MLB Stats API overall pitching stats unavailable; using data/league Parquet fallback.")

    # Build base overall frames first so style badges & closest twins are anchored on full-season true talent
    base_p_all = p_splits_raw.get("all", pd.DataFrame({"team_code": meta_df["team_code"]}))
    p_all_merged = _merge_pitching_frame(base_p_all, meta_df, sav_sc["pitching"], pq_enrich.get("all", pd.DataFrame()))
    p_styles = compute_team_styles(p_all_merged, side="pitching")

    base_h_all = h_splits_raw.get("all", pd.DataFrame({"team_code": meta_df["team_code"]}))
    h_all_merged = _merge_hitting_frame(base_h_all, meta_df, sav_sc["hitting"], sav_ars["hitting_discipline"])
    h_styles = compute_team_styles(h_all_merged, side="hitting")

    pitching_tables: dict[str, pd.DataFrame] = {}
    pitching_mlb_avg: dict[str, dict[str, Any]] = {}
    for scode in ("all", "sp", "rp", "h", "a", "vr", "vl"):
        if scode not in p_splits_raw and scode != "all":
            continue
        b_df = p_splits_raw.get(scode, base_p_all)
        pq_s = pq_enrich.get(scode, pq_enrich.get("all", pd.DataFrame())) if scode in ("all", "sp", "rp", "vr", "vl") else pd.DataFrame()
        merged = _merge_pitching_frame(b_df, meta_df, sav_sc["pitching"], pq_s, styles_df=p_styles)
        pitching_tables[scode] = merged
        base_avg = dict(p_avg_raw.get(scode, {}))
        if scode in pq_mlb_avg:
            for src_k, dst_k in (
                ("pq_Strike%", "Strike%"), ("pq_CSW%", "CSW%"), ("pq_Whiff%", "Whiff%"),
                ("pq_In-Play%", "In-Play%"), ("pq_RV/100", "RV/100"), ("pq_xRV/100", "xRV/100"),
            ):
                if pd.notna(pq_mlb_avg[scode].get(src_k)):
                    base_avg[dst_k] = pq_mlb_avg[scode][src_k]
        pitching_mlb_avg[scode] = _build_mlb_avg_dict(merged, base_avg, METRIC_SPECS_PITCHING)

    hitting_tables: dict[str, pd.DataFrame] = {}
    hitting_mlb_avg: dict[str, dict[str, Any]] = {}
    for scode in ("all", "vr", "vl", "h", "a"):
        if scode not in h_splits_raw and scode != "all":
            continue
        b_df = h_splits_raw.get(scode, base_h_all)
        merged = _merge_hitting_frame(b_df, meta_df, sav_sc["hitting"], sav_ars["hitting_discipline"], styles_df=h_styles)
        hitting_tables[scode] = merged
        hitting_mlb_avg[scode] = _build_mlb_avg_dict(merged, h_avg_raw.get(scode, {}), METRIC_SPECS_HITTING)

    dedup_warnings = list(dict.fromkeys(raw_warnings))
    return {
        "years": tuple(years_tuple),
        "meta": meta_df,
        "pitching_tables": pitching_tables,
        "pitching_mlb_avg": pitching_mlb_avg,
        "hitting_tables": hitting_tables,
        "hitting_mlb_avg": hitting_mlb_avg,
        "pitching_arsenal": sav_ars["pitching_arsenal"],
        "hitting_arsenal": sav_ars["hitting_arsenal"],
        "pitching_styles": p_styles[["team_code", "style_badge", "twin_1", "twin_1_dist", "twin_2", "twin_2_dist", "style_twins_label"]],
        "hitting_styles": h_styles[["team_code", "style_badge", "twin_1", "twin_1_dist", "twin_2", "twin_2_dist", "style_twins_label"]],
        "warnings": dedup_warnings,
    }


def compute_pitch_type_clash(
    pitching_team: str,
    hitting_team: str,
    pitching_arsenal: pd.DataFrame | None,
    hitting_arsenal: pd.DataFrame | None,
    min_sample_pitches: int = 50,
) -> pd.DataFrame:
    """Join pitching staff arsenal vs. opposing lineup performance by pitch type and score Matchup Edge."""
    if pitching_arsenal is None or pitching_arsenal.empty:
        return pd.DataFrame()
    p_sub = pitching_arsenal[pitching_arsenal["team_code"] == normalize_mlb_team_abbrev(pitching_team)].copy()
    if p_sub.empty:
        return pd.DataFrame()

    p_sub = p_sub.rename(columns={
        "Pitches": "Pitcher Pitches",
        "Usage%": "Pitcher Usage%",
        "RV/100": "Pitcher RV/100",
        "Whiff%": "Pitcher Whiff%",
        "wOBA": "Pitcher wOBA",
        "BA": "Pitcher BA",
        "SLG": "Pitcher SLG",
    })

    if hitting_arsenal is not None and not hitting_arsenal.empty:
        h_sub = hitting_arsenal[hitting_arsenal["team_code"] == normalize_mlb_team_abbrev(hitting_team)].copy()
        h_sub = h_sub.rename(columns={
            "Pitches": "Hitter Pitches",
            "RV/100": "Hitter RV/100",
            "Whiff%": "Hitter Whiff%",
            "wOBA": "Hitter wOBA",
            "BA": "Hitter BA",
            "SLG": "Hitter SLG",
        })
        keep_h = ["pitch_name", "Hitter Pitches", "Hitter RV/100", "Hitter Whiff%", "Hitter wOBA", "Hitter BA", "Hitter SLG"]
        merged = p_sub.merge(h_sub[[c for c in keep_h if c in h_sub.columns]], on="pitch_name", how="left")
    else:
        merged = p_sub.copy()
        for c in ("Hitter Pitches", "Hitter RV/100", "Hitter Whiff%", "Hitter wOBA", "Hitter BA", "Hitter SLG"):
            merged[c] = np.nan

    merged["Hitter Pitches"] = pd.to_numeric(merged["Hitter Pitches"], errors="coerce").fillna(0).astype(int)
    merged["Pitcher Pitches"] = pd.to_numeric(merged["Pitcher Pitches"], errors="coerce").fillna(0).astype(int)
    merged["is_small_sample"] = (merged["Pitcher Pitches"] < min_sample_pitches) | (
        (merged["Hitter Pitches"] > 0) & (merged["Hitter Pitches"] < min_sample_pitches)
    ) | (merged["Hitter Pitches"] == 0)

    p_rv = pd.to_numeric(merged["Pitcher RV/100"], errors="coerce").fillna(0.0)
    h_rv = pd.to_numeric(merged["Hitter RV/100"], errors="coerce").fillna(0.0)
    p_wh = pd.to_numeric(merged["Pitcher Whiff%"], errors="coerce").fillna(24.5)
    h_wh = pd.to_numeric(merged["Hitter Whiff%"], errors="coerce").fillna(24.5)
    # Positive Matchup Edge = Attack Pitch (good for pitcher); Negative = Danger Pitch (good for hitter)
    merged["Matchup Edge"] = 0.55 * p_rv - 0.55 * h_rv + 0.02 * ((p_wh - 24.5) + (h_wh - 24.5))

    qual = merged[~merged["is_small_sample"]].sort_values("Matchup Edge", ascending=False)
    best_attack_name = qual.iloc[0]["pitch_name"] if not qual.empty and qual.iloc[0]["Matchup Edge"] > 0.1 else None
    danger_name = qual.iloc[-1]["pitch_name"] if not qual.empty and qual.iloc[-1]["Matchup Edge"] < -0.1 else None

    verdicts = []
    labels = []
    for _, r in merged.iterrows():
        pname = str(r["pitch_name"])
        if r["is_small_sample"]:
            verdicts.append("Small Sample (*)")
            labels.append(f"{pname} *")
        elif best_attack_name and pname == best_attack_name:
            verdicts.append("🎯 Best Attack")
            labels.append(pname)
        elif danger_name and pname == danger_name:
            verdicts.append("⚠️ Danger Pitch")
            labels.append(pname)
        elif r["Matchup Edge"] >= 0.35:
            verdicts.append("✅ Pitcher Edge")
            labels.append(pname)
        elif r["Matchup Edge"] <= -0.35:
            verdicts.append("⚠️ Danger Pitch")
            labels.append(pname)
        else:
            verdicts.append("⚖️ Neutral")
            labels.append(pname)

    merged["Call / Verdict"] = verdicts
    merged["Pitch Label"] = labels
    return merged.sort_values(["is_small_sample", "Matchup Edge"], ascending=[True, False]).reset_index(drop=True)


def generate_dugout_series_brief(
    pitching_team: str,
    hitting_team: str,
    p_row: dict[str, Any],
    h_row: dict[str, Any],
    p_ranks: dict[str, float],
    h_ranks: dict[str, float],
    p_mlb_avg: dict[str, Any],
    h_mlb_avg: dict[str, Any],
    clash_df: pd.DataFrame,
    p_splits_ctx: dict[str, dict[str, Any]] | None = None,
    h_splits_ctx: dict[str, dict[str, Any]] | None = None,
    venue_label: str = "",
) -> dict[str, Any]:
    """Generate structured Dugout Series Brief with style badges, twins, and 4 rule-based bullets."""
    p_code = normalize_mlb_team_abbrev(pitching_team)
    h_code = normalize_mlb_team_abbrev(hitting_team)
    p_badge = str(p_row.get("style_badge") or "Balanced Staff")
    h_badge = str(h_row.get("style_badge") or "Balanced Offense")
    p_twins = str(p_row.get("style_twins_label") or "---")
    h_twins = str(h_row.get("style_twins_label") or "---")

    bullets: list[dict[str, str]] = []

    # 1. #1 Attack Pitch & 2. Danger Pitch to Avoid (exclude <50 pitch samples when qualified options exist)
    if clash_df is not None and not clash_df.empty:
        qual = clash_df[~clash_df["is_small_sample"]]
        pool = qual if not qual.empty else clash_df
        qual_note = "" if not qual.empty else " (small sample*)"
        top = pool.sort_values("Matchup Edge", ascending=False).iloc[0]
        p_rv = _to_float(top.get("Pitcher RV/100"))
        h_rv = _to_float(top.get("Hitter RV/100"))
        h_wh = _to_float(top.get("Hitter Whiff%"))
        wh_txt = f", {h_wh:.1f}% whiff vs. pitch" if pd.notna(h_wh) else ""
        bullets.append({
            "tag": "#1 Attack Pitch",
            "text": (
                f"Lean on **{top['pitch_name']}{qual_note}** (`{top['Matchup Edge']:+.2f}` edge): "
                f"{p_code} posts `{p_rv:+.2f}` RV/100 (`{top['Pitcher Usage%']:.1f}%` usage) vs. "
                f"{h_code}'s `{h_rv:+.2f}` RV/100{wh_txt}."
            ),
        })

        worst = pool.sort_values("Matchup Edge", ascending=True).iloc[0]
        w_prv = _to_float(worst.get("Pitcher RV/100"))
        w_hrv = _to_float(worst.get("Hitter RV/100"))
        w_wo = _to_float(worst.get("Hitter wOBA"))
        wo_txt = f" ({w_wo:.3f} wOBA)" if pd.notna(w_wo) else ""
        bullets.append({
            "tag": "Danger Pitch to Avoid",
            "text": (
                f"Watch **{worst['pitch_name']}{qual_note}** (`{worst['Matchup Edge']:+.2f}` edge): "
                f"{h_code} hits it at `{w_hrv:+.2f}` RV/100{wo_txt} while {p_code} carries `{w_prv:+.2f}` RV/100."
            ),
        })
    else:
        bullets.append({
            "tag": "#1 Attack Pitch",
            "text": f"Pitch-type arsenal CSVs are unavailable for {p_code} vs. {h_code}; rely on traditional/contact levers below until Savant reconnects.",
        })
        bullets.append({
            "tag": "Danger Pitch to Avoid",
            "text": f"Arsenal-level clash is temporarily offline — monitor {h_code}'s `{_fmt_opt_num(h_row.get('Barrel%'), '%', 1)}` Barrel% and `{_fmt_opt_num(h_row.get('Hard-Hit%'), '%', 1)}` Hard-Hit%.",
        })

    # 3. Plate-Discipline / Split Lever
    p_k = _to_float(p_row.get("K%"))
    h_k = _to_float(h_row.get("K%"))
    p_bb = _to_float(p_row.get("BB%"))
    h_bb = _to_float(h_row.get("BB%"))
    h_ch = _to_float(h_row.get("Chase%"))
    p_st = _to_float(p_row.get("Strike%"))
    levers = []
    if pd.notna(h_ch) and h_ch >= 30.0:
        levers.append(f"{h_code} chases at `{h_ch:.1f}%` — expand off the plate once ahead")
    elif pd.notna(h_ch) and h_ch <= 26.0:
        levers.append(f"{h_code} is selective (`{h_ch:.1f}%` Chase%) — pound strikes early")
    if pd.notna(p_k) and pd.notna(h_k):
        k_diff = p_k - h_k
        if abs(k_diff) >= 1.5:
            if p_k > 23.0 and h_k > 23.0:
                levers.append(f"big punchout spot ({p_code} `{p_k:.1f}%` K vs. {h_code} `{h_k:.1f}%` K)")
            else:
                levers.append(f"K-rate matchup: {p_code} `{p_k:.1f}%` vs. {h_code} `{h_k:.1f}%`")
    if pd.notna(p_bb) and pd.notna(h_bb) and (p_bb >= 8.8 or h_bb >= 9.2):
        levers.append(f"free-pass watch ({p_code} `{p_bb:.1f}%` BB vs. {h_code} `{h_bb:.1f}%` BB)")
    if pd.notna(p_st) and not levers:
        levers.append(f"{p_code} pounds the zone at `{p_st:.1f}%` Strike%")

    split_notes = []
    if p_splits_ctx and "sp" in p_splits_ctx and "rp" in p_splits_ctx:
        sp_era = _to_float(p_splits_ctx["sp"].get("ERA"))
        rp_era = _to_float(p_splits_ctx["rp"].get("ERA"))
        if pd.notna(sp_era) and pd.notna(rp_era) and abs(sp_era - rp_era) >= 0.40:
            better = "bullpen" if rp_era < sp_era else "rotation"
            split_notes.append(f"{p_code}'s {better} leads by `{abs(sp_era - rp_era):.2f}` ERA (SP `{sp_era:.2f}` vs. RP `{rp_era:.2f}`)")
    if h_splits_ctx and "vr" in h_splits_ctx and "vl" in h_splits_ctx:
        vr_ops = _to_float(h_splits_ctx["vr"].get("OPS"))
        vl_ops = _to_float(h_splits_ctx["vl"].get("OPS"))
        if pd.notna(vr_ops) and pd.notna(vl_ops) and abs(vr_ops - vl_ops) >= 0.040:
            tougher = "LHP" if vl_ops > vr_ops else "RHP"
            split_notes.append(f"{h_code} spikes vs. {tougher} (`{vl_ops:.3f}` vs. LHP / `{vr_ops:.3f}` vs. RHP OPS)")

    all_levers = "; ".join(levers + split_notes) if (levers or split_notes) else f"Balanced discipline battle ({p_code} `{_fmt_opt_num(p_st, '%', 1)}` Strike%)."
    bullets.append({"tag": "Plate-Discipline / Split Lever", "text": all_levers[0].upper() + all_levers[1:] + "." if not all_levers.endswith(".") else all_levers[0].upper() + all_levers[1:]})

    # 4. Luck / Regression Alert
    alerts = []
    p_era = _to_float(p_row.get("ERA"))
    p_xera = _to_float(p_row.get("xERA"))
    if pd.notna(p_era) and pd.notna(p_xera):
        pgap = p_era - p_xera
        if abs(pgap) >= 0.25:
            desc = "worse than xERA — underlying contact suppression is stronger than surface results" if pgap > 0 else "better than xERA — some regression risk vs. hard contact"
            alerts.append(f"{p_code}'s ERA sits `{pgap:+.2f}` {desc} (`{p_era:.2f}` vs. `{p_xera:.2f}`)")
    h_wo = _to_float(h_row.get("wOBA"))
    h_xwo = _to_float(h_row.get("xwOBA"))
    if pd.notna(h_wo) and pd.notna(h_xwo):
        hgap = h_wo - h_xwo
        if abs(hgap) >= 0.012:
            desc = "above xwOBA — running slightly hot on balls in play" if hgap > 0 else "below xwOBA — hitting the ball harder than surface results show"
            alerts.append(f"{h_code}'s wOBA sits `{hgap:+.3f}` {desc} (`{h_wo:.3f}` vs. `{h_xwo:.3f}`)")
    bullets.append({
        "tag": "Luck / Regression Alert",
        "text": "; ".join(alerts) + "." if alerts else f"Both {p_code} (`ERA` vs. `xERA`) and {h_code} (`wOBA` vs. `xwOBA`) are tracking closely with their Statcast contact quality.",
    })

    return {
        "pitching_code": p_code,
        "hitting_code": h_code,
        "pitching_badge": p_badge,
        "hitting_badge": h_badge,
        "pitching_twins": p_twins,
        "hitting_twins": h_twins,
        "venue_label": venue_label,
        "bullets": bullets,
    }


def _fmt_opt_num(val: Any, suffix: str = "", decimals: int = 1) -> str:
    v = _to_float(val)
    if np.isnan(v):
        return "---"
    return f"{v:.{decimals}f}{suffix}"
