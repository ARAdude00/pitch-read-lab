"""Tab 6: Finviz-style dark-mode Command Center heat wall, Overall Strike% strip, BA defaults, and multi-pitcher comparison."""

from __future__ import annotations

import html
import inspect
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.constants import (
    ALL_COUNTS,
    COUNT_LEVERAGE_ROWS,
    COUNT_PILL_TO_COUNTS,
    MLB_DIVISIONS,
    PITCH_SHORT_CODES,
    PITCH_TILE_LABELS,
    TEAM_TO_DIVISION,
    apply_base_filter,
    count_group,
    fmt_avg,
    fmt_num,
    fmt_pct,
    fmt_signed,
    pitch_family,
)
from src.data_loaders import build_mlb_pitcher_catalog, load_pitcher_data
from src.glossary import (
    STAT_TOOLTIP_CUE,
    col_tip,
    open_dugout_translator_dialog,
    render_stat_key_popover,
)
from src.metrics import (
    _compute_seq_row_metrics,
    compute_count_strike_baseline_and_deltas,
    compute_pitch_filter_usage_from_pc,
    filter_league_df,
    reaggregate_count_outcomes,
    reaggregate_leaderboard_table,
    summarize_pitch_group,
)
from src.outcome_story import (
    LOW_SAMPLE_BIP,
    LOW_SAMPLE_PITCHES,
    TAB2_DRILL_VIEWS,
    build_outcome_story_figure,
    build_pitch_story_table,
    build_pitch_table_column_config,
    render_view_switcher,
)

COMMAND_LENSES = ["Count × Pitch", "Compare Pitchers", "Players", "30 Teams"]

_LENS_DISPLAY_LABELS = {
    "Count × Pitch": "Counts (0-0 to 3-2)",
    "Compare Pitchers": "Compare Pitchers (2–4)",
    "Players": "Players",
    "30 Teams": "30 Teams",
}

COUNT_BREAKDOWN_OPTIONS = ["All Pitches (Count Totals)", "By Pitch Type"]

# Default index 0 is BA; advanced metrics selectable via Color / Grade By picker.
COMMAND_HERO_METRICS = [
    "BA",
    "xRV/100",
    "xwOBA",
    "xwOBAcon",
    "Strike%",
    "CSW%",
    "Whiff%",
    "In-Play%",
]

COMMAND_SORT_OPTIONS = ["Count Order", "Best → Worst", "Usage %", "Volume (n)"]

COMMAND_COUNT_PILLS = ["All", "0-0", "Ahead", "Even", "Behind", "2-Strike", "3-Ball"]

PITCH_FILTER_GROUPS = ["All Pitches", "Fastballs", "Breaking", "Offspeed"]

_CANONICAL_METRIC_SPECS: dict[str, dict[str, Any]] = {
    "BA": {
        "key": "BA", "kind": "avg", "higher_is_better": False,
        "center": 0.243, "span": 0.075, "diff_span": 0.065, "needs_bip": True,
    },
    "xRV/100": {
        "key": "xRV/100", "kind": "rv", "higher_is_better": True,
        "center": 0.0, "span": 2.5, "diff_span": 2.5, "needs_bip": False,
    },
    "RV/100": {
        "key": "RV/100", "kind": "rv", "higher_is_better": True,
        "center": 0.0, "span": 2.5, "diff_span": 2.5, "needs_bip": False,
    },
    "xwOBA": {
        "key": "xwOBA", "kind": "avg", "higher_is_better": False,
        "center": 0.312, "span": 0.065, "diff_span": 0.055, "needs_bip": True,
    },
    "xwOBAcon": {
        "key": "xwOBAcon", "kind": "avg", "higher_is_better": False,
        "center": 0.365, "span": 0.080, "diff_span": 0.065, "needs_bip": True,
    },
    "Strike%": {
        "key": "Strike%", "kind": "pct", "higher_is_better": True,
        "center": 0.636, "span": 0.080, "diff_span": 0.070, "needs_bip": False,
    },
    "CSW%": {
        "key": "CSW%", "kind": "pct", "higher_is_better": True,
        "center": 0.280, "span": 0.080, "diff_span": 0.070, "needs_bip": False,
    },
    "Whiff%": {
        "key": "Whiff/Swing%", "kind": "pct", "higher_is_better": True,
        "center": 0.245, "span": 0.120, "diff_span": 0.100, "needs_bip": False,
    },
    "In-Play%": {
        "key": "In-Play%", "kind": "pct", "higher_is_better": False,
        "center": 0.175, "span": 0.080, "diff_span": 0.070, "needs_bip": False,
    },
    "Swing%": {
        "key": "Swing%", "kind": "pct", "higher_is_better": True,
        "center": 0.470, "span": 0.160, "diff_span": 0.100, "needs_bip": False,
    },
    "Avg EV": {
        "key": "Avg_EV", "kind": "ev", "higher_is_better": False,
        "center": 88.5, "span": 3.5, "diff_span": 3.0, "needs_bip": True,
    },
    "Usage %": {
        "key": "Usage%", "kind": "pct100", "higher_is_better": True,
        "center": 20.0, "span": 20.0, "diff_span": 15.0, "needs_bip": False,
    },
}

# Backward-compatible aliases so existing callers/tests resolve seamlessly
COMMAND_METRIC_SPECS: dict[str, dict[str, Any]] = {
    **_CANONICAL_METRIC_SPECS,
    "BA (Default)": _CANONICAL_METRIC_SPECS["BA"],
    "xRV / 100": _CANONICAL_METRIC_SPECS["xRV/100"],
    "RV / 100": _CANONICAL_METRIC_SPECS["RV/100"],
    "Whiff/Swing%": _CANONICAL_METRIC_SPECS["Whiff%"],
}

_LOW_SAMPLE_METRICS = {"BA", "BA (Default)", "xwOBA", "xwOBAcon", "Avg EV"}

_BENCH_COLS = [
    "xRV/100", "RV/100", "BA", "xwOBA", "xwOBAcon", "Whiff/Swing%",
    "CSW%", "In-Play%", "Swing%", "Strike%", "Avg_EV", "Usage%",
]

_NEUTRAL_RGB = (45, 51, 66)   # #2d3342
_GREEN_RGB = (24, 126, 68)    # Finviz emerald green (high contrast w/ white text)
_RED_RGB = (166, 34, 42)      # Finviz crimson red (high contrast w/ white text)
_NEUTRAL_HEX = "#2d3342"
_NEUTRAL_BORDER = "#384052"

_COUNT_GRP_FALLBACK_MAP = {
    "All": "All Counts",
    "0-0": "First Pitch (0-0)",
    "Ahead": "Pitcher Ahead",
    "Even": "Even",
    "Behind": "Hitter Ahead",
    "2-Strike": "Two Strikes",
    "3-Ball": "Full (3-2)",
}

_EXACT_COUNT_TO_GRP = {
    c: count_group(int(c.split("-")[0]), int(c.split("-")[1]))
    for c in ALL_COUNTS
}

_COUNT_ORDER_INDEX = {c: i for i, c in enumerate(ALL_COUNTS)}
_LEV_ORDER_INDEX = {k: i for i, k in enumerate(COUNT_LEVERAGE_ROWS)}
_DIV_ORDER_INDEX = {k: i for i, k in enumerate(MLB_DIVISIONS)}


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _lerp_rgb(
    a: tuple[int, int, int],
    b: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    t_c = max(0.0, min(1.0, float(t)))
    return (
        int(round(a[0] + (b[0] - a[0]) * t_c)),
        int(round(a[1] + (b[1] - a[1]) * t_c)),
        int(round(a[2] + (b[2] - a[2]) * t_c)),
    )


def _brighten_rgb(rgb: tuple[int, int, int], amt: int = 24) -> str:
    return _rgb_to_hex((min(255, rgb[0] + amt), min(255, rgb[1] + amt), min(255, rgb[2] + amt)))


def _safe_float(val) -> float:
    if val is None or pd.isna(val):
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _safe_int(val, default: int = 0) -> int:
    if val is None or pd.isna(val):
        return default
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def _get_spec(hero_metric: str) -> dict[str, Any]:
    return COMMAND_METRIC_SPECS.get(hero_metric, COMMAND_METRIC_SPECS["BA"])


def _get_metric_val(row_or_dict: pd.Series | dict, key: str) -> float:
    if key == "Whiff/Swing%":
        v = _safe_float(row_or_dict.get("Whiff/Swing%"))
        if np.isnan(v):
            v = _safe_float(row_or_dict.get("Whiff%"))
        return v
    return _safe_float(row_or_dict.get(key))


def _metric_display_label(hero_metric: str) -> str:
    if hero_metric == "BA":
        return "BA (Default)"
    return hero_metric


def is_low_sample_tile(pitches: int, bip: int, hero_metric: str) -> bool:
    """Return True if a tile fails small-sample thresholds for the active metric."""
    if int(pitches or 0) < LOW_SAMPLE_PITCHES:
        return True
    if hero_metric in _LOW_SAMPLE_METRICS and int(bip or 0) < LOW_SAMPLE_BIP:
        return True
    return False


def compute_finviz_tile_color(
    val,
    hero_metric: str,
    bench_val=None,
    use_bench_diff: bool = False,
    pitches: int = 0,
    bip: int = 0,
) -> dict[str, Any]:
    """Compute dark-mode diverging Green <-> Slate <-> Red tile styling honoring polarity & small samples."""
    low_sample = is_low_sample_tile(pitches, bip, hero_metric)
    num = _safe_float(val)
    b_num = _safe_float(bench_val)
    if low_sample or np.isnan(num):
        return {
            "bg_hex": _NEUTRAL_HEX,
            "border_hex": _NEUTRAL_BORDER,
            "norm_score": 0.0,
            "is_low_sample": bool(low_sample),
        }

    spec = _get_spec(hero_metric)
    higher_is_better = bool(spec["higher_is_better"])
    if use_bench_diff and not np.isnan(b_num):
        raw_delta = num - b_num
        span = float(spec["diff_span"])
    else:
        raw_delta = num - float(spec["center"])
        span = float(spec["span"])

    signed = raw_delta if higher_is_better else -raw_delta
    norm = float(np.clip(signed / max(span, 1e-6), -1.0, 1.0))

    if abs(norm) < 0.04:
        rgb = _NEUTRAL_RGB
        border = _NEUTRAL_BORDER
    elif norm > 0:
        rgb = _lerp_rgb(_NEUTRAL_RGB, _GREEN_RGB, 0.22 + 0.78 * norm)
        border = _brighten_rgb(rgb, 26)
    else:
        rgb = _lerp_rgb(_NEUTRAL_RGB, _RED_RGB, 0.22 + 0.78 * abs(norm))
        border = _brighten_rgb(rgb, 26)

    return {
        "bg_hex": _rgb_to_hex(rgb),
        "border_hex": border,
        "norm_score": norm,
        "is_low_sample": False,
    }


def _fmt_hero_val(val, kind: str, signed_diff: bool = False) -> str:
    num = _safe_float(val)
    if np.isnan(num):
        return "---"
    if kind == "rv":
        return f"{num:+.2f}"
    if kind == "avg":
        if signed_diff:
            sign = "+" if num >= 0 else "-"
            body = f"{abs(num):.3f}".lstrip("0") if abs(num) < 1.0 else f"{abs(num):.3f}"
            return f"{sign}{body}" if abs(num) >= 0.0005 else ".000"
        return fmt_avg(num)
    if kind == "pct":
        return f"{num * 100.0:+.1f}%" if signed_diff else f"{num * 100.0:.1f}%"
    if kind == "pct100":
        return f"{num:+.1f}%" if signed_diff else f"{num:.1f}%"
    if kind == "ev":
        return f"{num:+.1f}" if signed_diff else f"{num:.1f}"
    return f"{num:.2f}"


def _fmt_short_diff(val, bench_val, kind: str) -> tuple[str, str]:
    num = _safe_float(val)
    b_num = _safe_float(bench_val)
    if np.isnan(num) or np.isnan(b_num):
        return "---", "flat"
    diff = num - b_num
    if kind == "rv":
        txt = f"{diff:+.2f}"
    elif kind == "avg":
        if abs(diff) < 0.0005:
            txt = ".000"
        else:
            sign = "+" if diff > 0 else "-"
            body = f"{abs(diff):.3f}".lstrip("0") if abs(diff) < 1.0 else f"{abs(diff):.3f}"
            txt = f"{sign}{body}"
    elif kind == "pct":
        pp = diff * 100.0
        txt = f"{pp:+.1f}pp" if abs(pp) >= 0.05 else "0.0pp"
    elif kind == "pct100":
        txt = f"{diff:+.1f}"
    else:
        txt = f"{diff:+.1f}"
    return txt, ("up" if diff > 0 else ("down" if diff < 0 else "flat"))


def _matches_pitch_filter(pitch_name: str, pitch_filter: str) -> bool:
    if not pitch_filter or pitch_filter == "All Pitches":
        return True
    if pitch_filter == "Fastballs":
        return pitch_family(pitch_name) == "Fastball"
    if pitch_filter == "Breaking":
        return pitch_family(pitch_name) == "Breaking"
    if pitch_filter == "Offspeed":
        return pitch_family(pitch_name) == "Offspeed"
    return str(pitch_name) == str(pitch_filter)


def _short_pitch_label(pitch_name: str) -> str:
    if str(pitch_name) in ("ALL PITCHES", "All Pitches (Baseline)", "⚾ All Pitches (Baseline)"):
        return "ALL PITCHES"
    return PITCH_TILE_LABELS.get(str(pitch_name), str(pitch_name).upper()[:9])


def _compact_player_label(name: str) -> str:
    parts = str(name).strip().split()
    if len(parts) >= 2:
        first_init = parts[0][0].upper() if parts[0] else ""
        last = " ".join(parts[1:]).upper()
        return f"{first_init}. {last}"[:12]
    return str(name).upper()[:12]


def _resolve_count_grp_for_fallback(count_pill: str, exact_count: str) -> tuple[str, bool]:
    """Map exact count or pill to count_grp for summary Parquet fallback; return (count_grp, is_approx)."""
    if exact_count and exact_count != "All":
        mapped = _EXACT_COUNT_TO_GRP.get(exact_count, "All Counts")
        is_approx = exact_count not in ("0-0", "3-2")
        return mapped, is_approx
    mapped = _COUNT_GRP_FALLBACK_MAP.get(count_pill, "All Counts")
    is_approx = count_pill in ("2-Strike", "3-Ball")
    return mapped, is_approx


def _pitch_filter_options(pitch_list: list[str]) -> list[str]:
    clean = sorted({str(p) for p in pitch_list if pd.notna(p) and str(p)})
    return PITCH_FILTER_GROUPS + clean


def _ensure_strike_pct(stats: dict) -> dict:
    if not stats:
        return stats
    out = dict(stats)
    p_n = _safe_float(out.get("Pitches"))
    cs_n = _safe_float(out.get("CalledStrikes"))
    sw_n = _safe_float(out.get("Swings"))
    if not np.isnan(p_n) and p_n > 0 and not np.isnan(cs_n) and not np.isnan(sw_n):
        out["Strike%"] = (cs_n + sw_n) / p_n
    elif np.isnan(_safe_float(out.get("Strike%"))):
        cs_p = _safe_float(out.get("CS%"))
        sw_p = _safe_float(out.get("Swing%"))
        b_p = _safe_float(out.get("Ball%"))
        if not np.isnan(cs_p) and not np.isnan(sw_p):
            out["Strike%"] = cs_p + sw_p
        elif not np.isnan(b_p):
            out["Strike%"] = 1.0 - b_p
    return out


def compute_command_benchmark_summary(
    bundle: dict | None,
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
    batter_hand: str = "All",
    runners: str = "Any",
    allowed_counts: list[str] | set[str] | None = None,
    pitch_filter: str = "All Pitches",
) -> dict:
    """Aggregate an aligned benchmark summary (MLB Avg or Specific Team) from pre-aggregated Parquet tables."""
    if not bundle or not bundle.get("has_data", False):
        return {}

    seq_tbl = bundle.get("sequencing", pd.DataFrame())
    co_tbl = bundle.get("count_outcomes", pd.DataFrame())
    sum_tbl = bundle.get("team_staff_summary", pd.DataFrame())

    if seq_tbl is not None and not seq_tbl.empty:
        sub = filter_league_df(
            seq_tbl,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=batter_hand,
            runners=runners,
        )
        if allowed_counts is not None:
            sub = sub[sub["count_str"].astype(str).isin(allowed_counts)]
        if pitch_filter != "All Pitches" and not sub.empty:
            sub = sub[sub["pitch_name"].astype(str).map(lambda p: _matches_pitch_filter(p, pitch_filter))]
        if sub.empty:
            return {}
        sum_cols = [
            c for c in (
                "pitches", "takes", "called_strikes", "balls_thrown", "swings", "whiffs",
                "fouls", "csw", "pa", "ab", "hits", "tb", "outs", "k", "bb", "hbp", "hr", "sf", "bip",
                "ev_sum", "ev_n", "la_sum", "la_n", "hard_hit_n",
                "barrel_n", "barrel_n_valid", "xba_sum", "xba_n",
                "woba_sum", "woba_denom", "xwoba_sum", "xwoba_denom",
                "xwobacon_sum", "xwobacon_n", "rv_sum", "rv_n", "xrv_sum", "xrv_n",
                "gb_n", "ld_n", "fb_n", "bb_type_n",
            ) if c in sub.columns
        ]
        tot = {c: sub[c].sum() for c in sum_cols}
        if "ev_max" in sub.columns:
            tot["ev_max"] = sub["ev_max"].max()
        return _ensure_strike_pct(_compute_seq_row_metrics(tot))

    if co_tbl is not None and not co_tbl.empty:
        sub = filter_league_df(
            co_tbl,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=batter_hand,
            runners=runners,
        )
        if allowed_counts is not None:
            sub = sub[sub["count_str"].astype(str).isin(allowed_counts)]
        if pitch_filter != "All Pitches" and not sub.empty:
            sub = sub[sub["pitch_name"].astype(str).map(lambda p: _matches_pitch_filter(p, pitch_filter))]
        if sub.empty:
            return {}
        return _ensure_strike_pct(reaggregate_count_outcomes(sub))

    if sum_tbl is not None and not sum_tbl.empty:
        cnt_grp = "All Counts"
        if allowed_counts is not None and len(allowed_counts) < len(ALL_COUNTS):
            grps = {_EXACT_COUNT_TO_GRP.get(str(c), "All Counts") for c in allowed_counts}
            if len(grps) == 1:
                cnt_grp = next(iter(grps))
        sub = filter_league_df(
            sum_tbl,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=batter_hand,
            count_grp=cnt_grp,
        )
        if sub.empty:
            return {}
        agg = reaggregate_leaderboard_table(sub.assign(_all="BENCH"), entity_col="_all", min_pitches=1)
        if agg.empty:
            return {}
        return _ensure_strike_pct(agg.iloc[0].to_dict())

    return {}


def compute_command_entity_summary(
    df: pd.DataFrame | None,
    league_bundle: dict,
    is_full_league: bool,
    batter_hand: str = "All",
    runners: str = "Any",
    allowed_counts: list[str] | set[str] | None = None,
    pitch_filter: str = "All Pitches",
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
) -> dict:
    """Compute overall KPI summary for the active pitcher, team staff, or league slice."""
    if is_full_league:
        return compute_command_benchmark_summary(
            league_bundle,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=batter_hand,
            runners=runners,
            allowed_counts=allowed_counts,
            pitch_filter=pitch_filter,
        )
    if df is None or df.empty:
        return {}
    work = df
    if batter_hand != "All":
        work = work[work["stand"] == batter_hand]
    work = apply_base_filter(work, runners)
    if allowed_counts is not None:
        work = work[work["count_str"].astype(str).isin(allowed_counts)]
    if pitch_filter != "All Pitches" and not work.empty:
        work = work[work["pitch_name"].astype(str).map(lambda p: _matches_pitch_filter(p, pitch_filter))]
    if work.empty:
        return {}
    return _ensure_strike_pct(summarize_pitch_group(work))


def _delta_span_html(val, bench_val, kind: str, higher_is_better: bool, ref_name: str, show_bench_val: bool = True) -> str:
    v = _safe_float(val)
    bv = _safe_float(bench_val)
    if np.isnan(v) or np.isnan(bv):
        return ""
    diff = v - bv
    if kind == "pct":
        pp = diff * 100.0
        eps = 0.05
        d_txt = f"{pp:+.1f} pp" if abs(pp) >= eps else "0.0 pp"
        b_txt = f" {bv * 100.0:.1f}%" if show_bench_val else ""
    elif kind == "avg":
        eps = 0.0005
        if abs(diff) < eps:
            d_txt = ".000"
        else:
            sign = "+" if diff > 0 else "-"
            body = f"{abs(diff):.3f}".lstrip("0") if abs(diff) < 1.0 else f"{abs(diff):.3f}"
            d_txt = f"{sign}{body}"
        b_txt = f" {fmt_avg(bv)}" if show_bench_val else ""
    else:
        eps = 0.01
        d_txt = f"{diff:+.2f}" if abs(diff) >= eps else "0.00"
        b_txt = f" {bv:+.2f}" if show_bench_val else ""

    if abs(diff) < eps:
        cls = "cb-d-flat"
    else:
        good = (diff > 0) if higher_is_better else (diff < 0)
        cls = "cb-d-good" if good else "cb-d-bad"
    return f'<span class="{cls}">{html.escape(d_txt)} vs. {html.escape(ref_name)}{html.escape(b_txt)}</span>'


def build_command_kpi_strip_html(
    entity_title: str,
    entity_stats: dict,
    mlb_stats: dict | None = None,
    bench_stats: dict | None = None,
    bench_label: str = "MLB Avg",
    compare_enabled: bool = False,
    is_self_cmp: bool = False,
) -> str:
    """Build flush-left dark-mode KPI strip highlighting Overall Strike% vs. MLB Avg baseline."""
    if not entity_stats or _safe_int(entity_stats.get("Pitches")) <= 0:
        return ""

    e_p = _safe_int(entity_stats.get("Pitches"))
    st_pct = _safe_float(entity_stats.get("Strike%"))
    cs_pct = _safe_float(entity_stats.get("CS%"))
    sw_pct = _safe_float(entity_stats.get("Swing%"))
    ball_pct = _safe_float(entity_stats.get("Ball%"))
    ba_v = _safe_float(entity_stats.get("BA"))
    xwo_v = _safe_float(entity_stats.get("xwOBA"))
    csw_v = _safe_float(entity_stats.get("CSW%"))
    wh_v = _get_metric_val(entity_stats, "Whiff/Swing%")
    xrv_v = _safe_float(entity_stats.get("xRV/100"))

    mlb_strike_ok = bool(mlb_stats and not np.isnan(_safe_float(mlb_stats.get("Strike%"))))
    bench_ok = bool(compare_enabled and bench_stats and not is_self_cmp)

    # Lead card: explicit Overall Strike% + MLB Avg baseline & signed pp delta (never force mental CS+Swing math)
    strike_deltas = []
    if mlb_strike_ok and not np.isnan(st_pct) and (not is_self_cmp or bench_label != "MLB Avg"):
        strike_deltas.append(
            _delta_span_html(st_pct, mlb_stats.get("Strike%"), "pct", True, "MLB Avg", show_bench_val=True)
        )
    if bench_ok and bench_label != "MLB Avg":
        strike_deltas.append(
            _delta_span_html(st_pct, bench_stats.get("Strike%"), "pct", True, bench_label, show_bench_val=True)
        )
    strike_delta_line = " • ".join(d for d in strike_deltas if d)
    if not strike_delta_line:
        strike_delta_line = f'<span class="cb-d-flat">CS {fmt_pct(cs_pct)} + Sw {fmt_pct(sw_pct)} (Ball {fmt_pct(ball_pct)})</span>'

    cs_sw_sub = f'<div class="cb-ks-s">CS {fmt_pct(cs_pct)} + Sw {fmt_pct(sw_pct)} • 1−Ball {fmt_pct(ball_pct)}</div>'
    ba_d = _delta_span_html(ba_v, bench_stats.get("BA"), "avg", False, bench_label) if bench_ok else ""
    xwo_d = _delta_span_html(xwo_v, bench_stats.get("xwOBA"), "avg", False, bench_label) if bench_ok else ""
    csw_d = _delta_span_html(csw_v, bench_stats.get("CSW%"), "pct", True, bench_label) if bench_ok else ""
    xrv_d = _delta_span_html(xrv_v, bench_stats.get("xRV/100"), "rv", True, bench_label) if bench_ok else ""

    xwocon_txt = fmt_avg(entity_stats.get("xwOBAcon"))
    rv_txt = fmt_signed(entity_stats.get("RV/100"), "", 2)
    ba_sub = ba_d if ba_d else f'<span class="cb-d-flat">{e_p:,} pitches</span>'
    xwo_sub = xwo_d if xwo_d else f'<span class="cb-d-flat">xwOBAcon {html.escape(xwocon_txt)}</span>'
    csw_sub = csw_d if csw_d else f'<span class="cb-d-flat">Whiff {html.escape(fmt_pct(wh_v))}</span>'
    xrv_sub = xrv_d if xrv_d else f'<span class="cb-d-flat">RV {html.escape(rv_txt)}</span>'

    title_esc = html.escape(str(entity_title))
    cards = [
        (
            '<div class="cb-ks-card cb-ks-lead">'
            '<div class="cb-ks-l">Overall Strike%</div>'
            f'<div class="cb-ks-v">{html.escape(fmt_pct(st_pct))}</div>'
            f'<div class="cb-ks-d">{strike_delta_line}</div>'
            f'{cs_sw_sub}'
            '</div>'
        ),
        (
            '<div class="cb-ks-card">'
            '<div class="cb-ks-l">BA Allowed</div>'
            f'<div class="cb-ks-v">{html.escape(fmt_avg(ba_v))}</div>'
            f'<div class="cb-ks-d">{ba_sub}</div>'
            '</div>'
        ),
        (
            '<div class="cb-ks-card">'
            '<div class="cb-ks-l">xwOBA Allowed</div>'
            f'<div class="cb-ks-v">{html.escape(fmt_avg(xwo_v))}</div>'
            f'<div class="cb-ks-d">{xwo_sub}</div>'
            '</div>'
        ),
        (
            '<div class="cb-ks-card">'
            '<div class="cb-ks-l">CSW% / Whiff%</div>'
            f'<div class="cb-ks-v">{html.escape(fmt_pct(csw_v))}</div>'
            f'<div class="cb-ks-d">{csw_sub}</div>'
            '</div>'
        ),
        (
            '<div class="cb-ks-card">'
            '<div class="cb-ks-l">xRV / 100</div>'
            f'<div class="cb-ks-v">{html.escape(fmt_signed(xrv_v, "", 2))}</div>'
            f'<div class="cb-ks-d">{xrv_sub}</div>'
            '</div>'
        ),
    ]
    return (
        '<div class="cb-kpi-strip">'
        f'<div class="cb-ks-hdr"><span>{title_esc}</span><span class="cb-ks-n">{e_p:,} pitches</span></div>'
        f'<div class="cb-ks-grid">{"".join(cards)}</div>'
        '</div>'
    )


def _aggregate_counts_bucket_totals(
    df: pd.DataFrame | None,
    seq_df: pd.DataFrame | None,
    co_df: pd.DataFrame | None,
    is_full_league: bool,
    batter_hand: str,
    runners: str,
    pitch_filter: str,
    staff_role_filter: str | None,
    staff_hand_filter: str | None,
    group_by_leverage: bool,
) -> pd.DataFrame:
    """Compute All Pitches count-level totals across all 12 counts (or 5 leverage buckets)."""
    cnt_to_lev = {c: lev for lev, clist in COUNT_LEVERAGE_ROWS.items() for c in clist}
    expected_buckets = list(COUNT_LEVERAGE_ROWS.keys()) if group_by_leverage else list(ALL_COUNTS)
    primary_map: dict[str, tuple[str, str, float]] = {}

    if is_full_league:
        src_tbl = seq_df if (seq_df is not None and not seq_df.empty) else co_df
        use_seq = seq_df is not None and not seq_df.empty
        if src_tbl is None or src_tbl.empty:
            return pd.DataFrame()
        filt = filter_league_df(
            src_tbl,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=batter_hand,
            runners=runners,
        )
        if pitch_filter != "All Pitches" and not filt.empty:
            filt = filt[filt["pitch_name"].astype(str).map(lambda p: _matches_pitch_filter(p, pitch_filter))]
        if filt.empty:
            return pd.DataFrame()

        cnt_s = filt["count_str"].astype(str)
        bucket_s = cnt_s.map(cnt_to_lev) if group_by_leverage else cnt_s
        valid_mask = bucket_s.isin(expected_buckets)
        if not bool(valid_mask.any()):
            return pd.DataFrame()

        sub_v = filt.loc[valid_mask]
        bkt_v = bucket_s.loc[valid_mask]

        # Primary pitch inside each count bucket
        bp = sub_v.groupby([bkt_v.rename("_bucket"), sub_v["pitch_name"]], observed=True)["pitches"].sum().reset_index()
        b_tots = bp.groupby("_bucket", observed=True)["pitches"].sum().to_dict()
        if not bp.empty:
            top_idx = bp.groupby("_bucket", observed=True)["pitches"].idxmax()
            for _, tr in bp.loc[top_idx].iterrows():
                b_k = str(tr["_bucket"])
                pn = str(tr["pitch_name"])
                tot_b = float(b_tots.get(b_k, 1.0) or 1.0)
                pct = float(tr["pitches"]) / tot_b * 100.0
                short = PITCH_SHORT_CODES.get(pn, pn[:2].upper())
                primary_map[b_k] = (pn, f"{short} {pct:.0f}%", pct)

        candidate_sum_cols = [
            "pitches", "takes", "called_strikes", "balls_thrown", "balls_n",
            "swings", "whiffs", "fouls", "csw", "in_zone_n",
            "pa", "ab", "hits", "tb", "outs", "k", "bb", "hbp", "hr", "sf", "bip",
            "ev_sum", "ev_n", "la_sum", "la_n", "hard_hit_n",
            "barrel_n", "barrel_n_valid", "xba_sum", "xba_n",
            "woba_sum", "woba_denom", "xwoba_sum", "xwoba_denom",
            "xwobacon_sum", "xwobacon_n", "rv_sum", "rv_n", "xrv_sum", "xrv_n",
            "gb_n", "ld_n", "fb_n", "bb_type_n",
        ]
        agg_spec: dict = {c: (c, "sum") for c in candidate_sum_cols if c in sub_v.columns}
        if "ev_max" in sub_v.columns:
            agg_spec["ev_max"] = ("ev_max", "max")
        grouped = sub_v.groupby(bkt_v.rename("_bucket"), observed=True).agg(**agg_spec).reset_index()

        rows_by_bkt: dict[str, dict] = {}
        for _, g_row in grouped.iterrows():
            bkt = str(g_row["_bucket"])
            st_d = _compute_seq_row_metrics(g_row) if use_seq else reaggregate_count_outcomes(pd.DataFrame([g_row.to_dict()]))
            st_d = _ensure_strike_pct(st_d)
            rows_by_bkt[bkt] = st_d
    else:
        if df is None or df.empty:
            return pd.DataFrame()
        work = df
        if batter_hand != "All":
            work = work[work["stand"] == batter_hand]
        work = apply_base_filter(work, runners)
        if pitch_filter != "All Pitches" and not work.empty:
            work = work[work["pitch_name"].astype(str).map(lambda p: _matches_pitch_filter(p, pitch_filter))]
        if work.empty:
            return pd.DataFrame()

        cnt_s = work["count_str"].astype(str)
        bucket_s = cnt_s.map(cnt_to_lev) if group_by_leverage else cnt_s
        valid_mask = bucket_s.isin(expected_buckets)
        if not bool(valid_mask.any()):
            return pd.DataFrame()

        sub_v = work.loc[valid_mask]
        bkt_v = bucket_s.loc[valid_mask]
        rows_by_bkt = {}
        for bkt, grp in sub_v.groupby(bkt_v, observed=True):
            bkt_s = str(bkt)
            st_d = _ensure_strike_pct(summarize_pitch_group(grp))
            rows_by_bkt[bkt_s] = st_d
            vc = grp["pitch_name"].astype(str).value_counts()
            if not vc.empty:
                pn = str(vc.index[0])
                pct = float(vc.iloc[0]) / max(1, len(grp)) * 100.0
                short = PITCH_SHORT_CODES.get(pn, pn[:2].upper())
                primary_map[bkt_s] = (pn, f"{short} {pct:.0f}%", pct)

    total_p = sum(_safe_int(r.get("Pitches")) for r in rows_by_bkt.values())
    rows: list[dict] = []
    for bkt in expected_buckets:
        if bkt in rows_by_bkt:
            st_d = dict(rows_by_bkt[bkt])
            p_n = _safe_int(st_d.get("Pitches"))
        else:
            st_d = summarize_pitch_group(pd.DataFrame())
            p_n = 0
        top_p, top_tag, _ = primary_map.get(bkt, ("---", "", 0.0))
        st_d.update({
            "CountBucket": bkt,
            "Pitch Type": top_p,
            "Primary Pitch Tag": top_tag,
            "BadgeText": top_tag,
            "Usage%": (p_n / total_p * 100.0) if total_p > 0 else 0.0,
            "BucketTotal": p_n,
            "Count_Baseline_Strike%": _safe_float(st_d.get("Strike%")),
            "Strike%_vs_Count_Avg_pp": 0.0 if p_n > 0 else np.nan,
            "IsBaselineRow": True,
        })
        rows.append(st_d)
    return pd.DataFrame(rows)


def _attach_bench_cols(
    tiles: pd.DataFrame,
    bench_df: pd.DataFrame,
    join_keys: list[str],
    prefix: str = "_bench_",
) -> pd.DataFrame:
    if tiles.empty or bench_df is None or bench_df.empty:
        return tiles
    keep = join_keys + [c for c in _BENCH_COLS if c in bench_df.columns]
    b_sub = bench_df[keep].copy()
    rename_map = {c: f"{prefix}{c}" for c in keep if c not in join_keys}
    b_sub = b_sub.rename(columns=rename_map)
    return tiles.merge(b_sub, on=join_keys, how="left")


def build_count_totals_tiles(
    df: pd.DataFrame,
    league_bundle: dict,
    bench_bundle: dict,
    is_full_league: bool,
    batter_hand: str = "All",
    runners: str = "Any",
    count_pill: str = "All",
    pitch_filter: str = "All Pitches",
    row_mode: str = "Rows = Pitch Type",
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
    compare_enabled: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Build a clean 12-tile (0-0..3-2) or 5-leverage All Pitches count overview."""
    notes: list[str] = []
    group_by_lev = row_mode == "Rows = Count Leverage"
    totals_df = _aggregate_counts_bucket_totals(
        df=df,
        seq_df=league_bundle.get("sequencing", pd.DataFrame()),
        co_df=league_bundle.get("count_outcomes", pd.DataFrame()),
        is_full_league=is_full_league,
        batter_hand=batter_hand,
        runners=runners,
        pitch_filter=pitch_filter,
        staff_role_filter=staff_role_filter,
        staff_hand_filter=staff_hand_filter,
        group_by_leverage=group_by_lev,
    )
    if totals_df.empty:
        return pd.DataFrame(), notes

    show_bench = (
        compare_enabled
        and bench_bundle.get("has_data", False)
        and not bench_bundle.get("is_self_cmp", False)
    )
    if show_bench:
        b_totals = _aggregate_counts_bucket_totals(
            df=pd.DataFrame(),
            seq_df=bench_bundle.get("sequencing", pd.DataFrame()),
            co_df=bench_bundle.get("count_outcomes", pd.DataFrame()),
            is_full_league=True,
            batter_hand=batter_hand,
            runners=runners,
            pitch_filter=pitch_filter,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            group_by_leverage=group_by_lev,
        )
        totals_df = _attach_bench_cols(totals_df, b_totals, ["CountBucket"])

    allowed_counts = set(COUNT_PILL_TO_COUNTS.get(count_pill, ALL_COUNTS))
    if group_by_lev:
        if count_pill != "All":
            allowed_levs = [
                lev for lev, clist in COUNT_LEVERAGE_ROWS.items()
                if any(c in allowed_counts for c in clist)
            ]
            totals_df = totals_df[totals_df["CountBucket"].isin(allowed_levs)].copy()
    else:
        totals_df = totals_df[totals_df["CountBucket"].isin(allowed_counts)].copy()

    if totals_df.empty:
        return pd.DataFrame(), notes

    out = totals_df.copy()
    out["TileID"] = out["CountBucket"].astype(str)
    out["TileLabel"] = out["CountBucket"].astype(str)
    out["ShortCode"] = out["CountBucket"].astype(str)
    out["FullLabel"] = out["CountBucket"].astype(str) + " Count (All Pitches)"
    if group_by_lev:
        out["RowGroup"] = "LEVERAGE"
        out["RowOrder"] = 0
        out["EntityOrder"] = out["CountBucket"].map(lambda x: _LEV_ORDER_INDEX.get(str(x), 99))
        out["CountOrder"] = out["EntityOrder"]
    elif count_pill == "All":
        out["RowGroup"] = out["CountBucket"].map(
            lambda c: "1 BALL" if str(c).startswith("1-") else f"{str(c).split('-')[0]} BALLS"
        )
        out["RowOrder"] = out["CountBucket"].map(lambda c: int(str(c).split("-")[0]))
        out["EntityOrder"] = out["CountBucket"].map(lambda c: int(str(c).split("-")[1]))
        out["CountOrder"] = out["CountBucket"].map(lambda c: _COUNT_ORDER_INDEX.get(str(c), 99))
    else:
        out["RowGroup"] = "FILTERED"
        out["RowOrder"] = 0
        out["EntityOrder"] = out["CountBucket"].map(lambda c: _COUNT_ORDER_INDEX.get(str(c), 99))
        out["CountOrder"] = out["EntityOrder"]
    out["IsPrimaryInCount"] = False
    return out.reset_index(drop=True), notes


def _build_count_pitch_source_stats(
    df: pd.DataFrame,
    seq_df: pd.DataFrame,
    co_df: pd.DataFrame,
    is_full_league: bool,
    batter_hand: str,
    runners: str,
    staff_role_filter: str | None,
    staff_hand_filter: str | None,
    group_by_leverage: bool,
) -> pd.DataFrame:
    """Compute unified per-(count_bucket, pitch_name) stats table with Usage% and Strike% vs. Count Avg."""
    if is_full_league:
        src_tbl = seq_df if (seq_df is not None and not seq_df.empty) else co_df
        use_seq = seq_df is not None and not seq_df.empty
        if src_tbl is None or src_tbl.empty:
            return pd.DataFrame()
        filt = filter_league_df(
            src_tbl,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=batter_hand,
            runners=runners,
        )
        if filt.empty:
            return pd.DataFrame()

        cnt_s = filt["count_str"].astype(str)
        if group_by_leverage:
            cnt_to_lev = {c: lev for lev, clist in COUNT_LEVERAGE_ROWS.items() for c in clist}
            bucket_s = cnt_s.map(cnt_to_lev)
            valid_mask = bucket_s.notna()
        else:
            bucket_s = cnt_s
            valid_mask = bucket_s.isin(ALL_COUNTS)
        if not bool(valid_mask.any()):
            return pd.DataFrame()

        sub_v = filt.loc[valid_mask]
        bkt_v = bucket_s.loc[valid_mask]
        candidate_sum_cols = [
            "pitches", "takes", "called_strikes", "balls_thrown", "balls_n",
            "swings", "whiffs", "fouls", "csw", "in_zone_n",
            "pa", "ab", "hits", "tb", "outs", "k", "bb", "hbp", "hr", "sf", "bip",
            "ev_sum", "ev_n", "la_sum", "la_n", "hard_hit_n",
            "barrel_n", "barrel_n_valid", "xba_sum", "xba_n",
            "woba_sum", "woba_denom", "xwoba_sum", "xwoba_denom",
            "xwobacon_sum", "xwobacon_n", "rv_sum", "rv_n", "xrv_sum", "xrv_n",
            "gb_n", "ld_n", "fb_n", "bb_type_n",
        ]
        agg_spec: dict = {c: (c, "sum") for c in candidate_sum_cols if c in sub_v.columns}
        if "ev_max" in sub_v.columns:
            agg_spec["ev_max"] = ("ev_max", "max")

        grouped = sub_v.groupby([bkt_v.rename("_bucket"), sub_v["pitch_name"]], observed=True).agg(**agg_spec).reset_index()
        if grouped.empty:
            return pd.DataFrame()
        bucket_totals = grouped.groupby("_bucket", observed=True)["pitches"].sum().to_dict()
        rows = []
        for _, g_row in grouped.iterrows():
            bkt = str(g_row["_bucket"])
            p_name = str(g_row["pitch_name"])
            st_d = _compute_seq_row_metrics(g_row) if use_seq else reaggregate_count_outcomes(pd.DataFrame([g_row.to_dict()]))
            st_d = _ensure_strike_pct(st_d)
            p_n = _safe_int(st_d.get("Pitches"))
            if p_n <= 0:
                continue
            tot_b = float(bucket_totals.get(bkt, p_n))
            st_d["CountBucket"] = bkt
            st_d["Pitch Type"] = p_name
            st_d["Usage%"] = (p_n / tot_b * 100.0) if tot_b > 0 else 0.0
            st_d["BucketTotal"] = int(tot_b)
            rows.append(st_d)
        out = pd.DataFrame(rows)
    else:
        if df is None or df.empty:
            return pd.DataFrame()
        work = df
        if batter_hand != "All":
            work = work[work["stand"] == batter_hand]
        work = apply_base_filter(work, runners)
        if work.empty:
            return pd.DataFrame()
        cnt_s = work["count_str"].astype(str)
        if group_by_leverage:
            cnt_to_lev = {c: lev for lev, clist in COUNT_LEVERAGE_ROWS.items() for c in clist}
            bucket_s = cnt_s.map(cnt_to_lev)
            valid_mask = bucket_s.notna()
        else:
            bucket_s = cnt_s
            valid_mask = bucket_s.isin(ALL_COUNTS)
        if not bool(valid_mask.any()):
            return pd.DataFrame()

        sub_v = work.loc[valid_mask]
        bkt_v = bucket_s.loc[valid_mask]
        bucket_totals = bkt_v.value_counts().to_dict()
        rows = []
        for (bkt, p_name), grp in sub_v.groupby([bkt_v, sub_v["pitch_name"]], observed=True):
            p_n = len(grp)
            if p_n <= 0:
                continue
            st_d = _ensure_strike_pct(summarize_pitch_group(grp))
            tot_b = float(bucket_totals.get(bkt, p_n))
            st_d["CountBucket"] = str(bkt)
            st_d["Pitch Type"] = str(p_name)
            st_d["Usage%"] = (p_n / tot_b * 100.0) if tot_b > 0 else 0.0
            st_d["BucketTotal"] = int(tot_b)
            rows.append(st_d)
        out = pd.DataFrame(rows)

    if out.empty:
        return out

    # Attach exact per-count All Pitches Strike% baseline & Strike% vs. Count Avg delta to every pitch row
    enriched_parts: list[pd.DataFrame] = []
    for _, b_grp in out.groupby("CountBucket", observed=True):
        _, e_grp = compute_count_strike_baseline_and_deltas(b_grp)
        enriched_parts.append(e_grp)
    out = pd.concat(enriched_parts, ignore_index=True)

    # Flag #1 primary pitch inside every count / leverage bucket
    idx_top = out.groupby("CountBucket")["Usage%"].idxmax()
    out["IsPrimaryInCount"] = False
    out.loc[idx_top, "IsPrimaryInCount"] = True
    return out


def build_count_pitch_tiles(
    df: pd.DataFrame,
    league_bundle: dict,
    bench_bundle: dict,
    is_full_league: bool,
    batter_hand: str = "All",
    runners: str = "Any",
    count_pill: str = "All",
    pitch_filter: str = "All Pitches",
    row_mode: str = "Rows = Pitch Type",
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
    compare_enabled: bool = False,
    include_baseline_row: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Build normalized Command Center tiles for Count x Pitch breakdown with Strike% vs. Count Avg."""
    notes: list[str] = []
    group_by_lev = row_mode == "Rows = Count Leverage"
    stats_df = _build_count_pitch_source_stats(
        df=df,
        seq_df=league_bundle.get("sequencing", pd.DataFrame()),
        co_df=league_bundle.get("count_outcomes", pd.DataFrame()),
        is_full_league=is_full_league,
        batter_hand=batter_hand,
        runners=runners,
        staff_role_filter=staff_role_filter,
        staff_hand_filter=staff_hand_filter,
        group_by_leverage=group_by_lev,
    )
    if stats_df.empty:
        return pd.DataFrame(), notes

    show_bench = (
        compare_enabled
        and bench_bundle.get("has_data", False)
        and not bench_bundle.get("is_self_cmp", False)
    )
    if show_bench:
        b_stats = _build_count_pitch_source_stats(
            df=pd.DataFrame(),
            seq_df=bench_bundle.get("sequencing", pd.DataFrame()),
            co_df=bench_bundle.get("count_outcomes", pd.DataFrame()),
            is_full_league=True,
            batter_hand=batter_hand,
            runners=runners,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            group_by_leverage=group_by_lev,
        )
        stats_df = _attach_bench_cols(stats_df, b_stats, ["CountBucket", "Pitch Type"])

    allowed_counts = set(COUNT_PILL_TO_COUNTS.get(count_pill, ALL_COUNTS))
    if group_by_lev:
        if count_pill != "All":
            allowed_levs = [
                lev for lev, clist in COUNT_LEVERAGE_ROWS.items()
                if any(c in allowed_counts for c in clist)
            ]
            stats_df = stats_df[stats_df["CountBucket"].isin(allowed_levs)]
    else:
        stats_df = stats_df[stats_df["CountBucket"].isin(allowed_counts)]

    stats_df = stats_df[stats_df["Pitch Type"].map(lambda p: _matches_pitch_filter(p, pitch_filter))].copy()
    if stats_df.empty:
        return pd.DataFrame(), notes

    if pitch_filter == "All Pitches":
        p_tot = stats_df.groupby("Pitch Type")["Pitches"].sum()
        min_p_row = max(50, int(p_tot.sum() * 0.004)) if is_full_league else max(5, int(p_tot.sum() * 0.008))
        keep_p = p_tot[p_tot >= min_p_row].index.tolist()
        if keep_p:
            stats_df = stats_df[stats_df["Pitch Type"].isin(keep_p)].copy()

    pitch_totals = stats_df.groupby("Pitch Type")["Pitches"].sum().sort_values(ascending=False)
    pitch_rank = {p: i for i, p in enumerate(pitch_totals.index)}

    out = stats_df.copy()
    out["IsBaselineRow"] = False
    out["TileID"] = out["Pitch Type"].astype(str) + " | " + out["CountBucket"].astype(str)
    out["FullLabel"] = out["Pitch Type"].astype(str) + " — " + out["CountBucket"].astype(str)
    if group_by_lev:
        out["RowGroup"] = out["CountBucket"].astype(str)
        out["RowOrder"] = out["CountBucket"].map(lambda x: _LEV_ORDER_INDEX.get(str(x), 99))
        out["TileLabel"] = out["Pitch Type"].map(_short_pitch_label)
        out["ShortCode"] = out["Pitch Type"].map(lambda p: PITCH_SHORT_CODES.get(str(p), str(p)[:3].upper()))
        out["EntityOrder"] = out["Pitch Type"].map(lambda p: pitch_rank.get(str(p), 99))
        out["BadgeText"] = np.where(out["IsPrimaryInCount"], "#1", "")
    else:
        out["RowGroup"] = out["Pitch Type"].astype(str)
        out["RowOrder"] = out["Pitch Type"].map(lambda p: pitch_rank.get(str(p), 99))
        out["TileLabel"] = out["CountBucket"].astype(str)
        out["ShortCode"] = out["CountBucket"].astype(str)
        out["EntityOrder"] = out["CountBucket"].map(lambda c: _COUNT_ORDER_INDEX.get(str(c), 99))
        out["BadgeText"] = np.where(out["IsPrimaryInCount"], "#1", "")
    out["CountOrder"] = out["CountBucket"].map(
        lambda x: _LEV_ORDER_INDEX.get(str(x), 99) if group_by_lev else _COUNT_ORDER_INDEX.get(str(x), 99)
    )

    if include_baseline_row and not group_by_lev:
        base_df = _aggregate_counts_bucket_totals(
            df=df,
            seq_df=league_bundle.get("sequencing", pd.DataFrame()),
            co_df=league_bundle.get("count_outcomes", pd.DataFrame()),
            is_full_league=is_full_league,
            batter_hand=batter_hand,
            runners=runners,
            pitch_filter=pitch_filter,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            group_by_leverage=False,
        )
        if not base_df.empty:
            base_df = base_df[base_df["CountBucket"].isin(allowed_counts)].copy()
            if show_bench:
                b_base = _aggregate_counts_bucket_totals(
                    df=pd.DataFrame(),
                    seq_df=bench_bundle.get("sequencing", pd.DataFrame()),
                    co_df=bench_bundle.get("count_outcomes", pd.DataFrame()),
                    is_full_league=True,
                    batter_hand=batter_hand,
                    runners=runners,
                    pitch_filter=pitch_filter,
                    staff_role_filter=staff_role_filter,
                    staff_hand_filter=staff_hand_filter,
                    group_by_leverage=False,
                )
                base_df = _attach_bench_cols(base_df, b_base, ["CountBucket"])
            base_df["Pitch Type"] = "All Pitches (Baseline)"
            base_df["Usage%"] = 100.0
            base_df["RowGroup"] = "ALL PITCHES"
            base_df["RowOrder"] = -1
            base_df["TileID"] = "All Pitches | " + base_df["CountBucket"].astype(str)
            base_df["TileLabel"] = base_df["CountBucket"].astype(str)
            base_df["ShortCode"] = base_df["CountBucket"].astype(str)
            base_df["FullLabel"] = "All Pitches (Baseline) — " + base_df["CountBucket"].astype(str)
            base_df["EntityOrder"] = base_df["CountBucket"].map(lambda c: _COUNT_ORDER_INDEX.get(str(c), 99))
            base_df["CountOrder"] = base_df["EntityOrder"]
            base_df["BadgeText"] = "BASE"
            base_df["IsPrimaryInCount"] = False
            base_df["IsBaselineRow"] = True
            base_df["Strike%_vs_Count_Avg_pp"] = 0.0
            out = pd.concat([base_df, out], ignore_index=True)

    return out.reset_index(drop=True), notes


def _compute_bench_scalar_from_summary(
    bench_bundle: dict,
    staff_role_filter: str | None,
    staff_hand_filter: str | None,
    batter_hand: str,
    count_grp: str,
    compare_enabled: bool,
) -> dict[str, float]:
    if not compare_enabled or not bench_bundle.get("has_data", False):
        return {}
    tbl = bench_bundle.get("team_staff_summary", pd.DataFrame())
    if tbl is None or tbl.empty:
        return {}
    b_slice = filter_league_df(
        tbl,
        staff_role_filter=staff_role_filter,
        staff_hand_filter=staff_hand_filter,
        batter_hand=batter_hand,
        count_grp=count_grp,
    )
    if b_slice.empty:
        return {}
    agg = reaggregate_leaderboard_table(b_slice.assign(_all="BENCH"), entity_col="_all", min_pitches=1)
    if agg.empty:
        return {}
    row = _ensure_strike_pct(agg.iloc[0].to_dict())
    return {k: _safe_float(row.get(k)) for k in _BENCH_COLS if k != "Usage%"}


def _apply_bench_dict(tiles: pd.DataFrame, bench_map: dict[str, float]) -> pd.DataFrame:
    if tiles.empty or not bench_map:
        return tiles
    out = tiles.copy()
    for k, v in bench_map.items():
        if not np.isnan(v):
            out[f"_bench_{k}"] = v
    return out


def build_players_tiles(
    df: pd.DataFrame,
    league_bundle: dict,
    bench_bundle: dict,
    scope_mode: str,
    is_full_league: bool,
    batter_hand: str = "All",
    runners: str = "Any",
    count_pill: str = "All",
    exact_count: str = "All",
    pitch_filter: str = "All Pitches",
    row_mode: str = "Rows = Role",
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
    compare_enabled: bool = False,
    min_pitches: int | None = None,
    max_tiles: int = 60,
) -> tuple[pd.DataFrame, list[str]]:
    """Build normalized Command Center tiles for the Players lens (Team roster or MLB qualified pitchers)."""
    notes: list[str] = []
    use_team_live = (scope_mode == "Team Pitching Staff") and (not is_full_league) and (df is not None) and (not df.empty)
    allowed_counts = (
        [exact_count] if (exact_count and exact_count != "All") else COUNT_PILL_TO_COUNTS.get(count_pill, ALL_COUNTS)
    )
    fallback_grp, is_approx_cnt = _resolve_count_grp_for_fallback(count_pill, exact_count)

    if use_team_live:
        eff_min = 25 if min_pitches is None else int(min_pitches)
        work = df
        if batter_hand != "All":
            work = work[work["stand"] == batter_hand]
        work = apply_base_filter(work, runners)
        if exact_count != "All" or count_pill != "All":
            work = work[work["count_str"].astype(str).isin(allowed_counts)]
        if work.empty:
            return pd.DataFrame(), notes

        rows = []
        for (pid, pname), p_grp in work.groupby(["pitcher", "pitcher_name"], observed=True):
            tot_p = len(p_grp)
            if tot_p <= 0:
                continue
            vc_all = p_grp["pitch_name"].astype(str).value_counts()
            top_p = vc_all.index[0]
            top_pct = vc_all.iloc[0] / tot_p * 100.0
            top_short = PITCH_SHORT_CODES.get(top_p, top_p[:2].upper())
            role_mode = str(p_grp["role_code"].mode().iloc[0]) if ("role_code" in p_grp.columns and not p_grp["role_code"].mode().empty) else "RP"
            hand_mode = str(p_grp["p_throws"].mode().iloc[0]) if ("p_throws" in p_grp.columns and not p_grp["p_throws"].mode().empty) else "R"

            if pitch_filter != "All Pitches":
                m_grp = p_grp[p_grp["pitch_name"].astype(str).map(lambda p: _matches_pitch_filter(p, pitch_filter))]
                if m_grp.empty:
                    continue
                filt_n = len(m_grp)
                usage_pct = filt_n / tot_p * 100.0
                target_grp = m_grp
            else:
                filt_n = tot_p
                usage_pct = 100.0
                target_grp = p_grp

            if filt_n < eff_min:
                continue
            pg = _ensure_strike_pct(summarize_pitch_group(target_grp))
            pg.update({
                "TileID": f"{pname} ({role_mode})",
                "TileLabel": _compact_player_label(pname),
                "FullLabel": f"{pname} ({role_mode}, {hand_mode}HP)",
                "Role": role_mode,
                "Throws": hand_mode,
                "Pitch Type": top_p,
                "Primary Pitch Tag": f"{top_short} {top_pct:.0f}%",
                "BadgeText": f"{top_short} {top_pct:.0f}%",
                "Usage%": usage_pct,
                "RowGroup": role_mode if row_mode == "Rows = Role" else "ALL PLAYERS",
                "RowOrder": (0 if role_mode == "SP" else 1) if row_mode == "Rows = Role" else 0,
                "EntityOrder": 0,
                "CountOrder": 0,
                "IsPrimaryInCount": False,
                "IsBaselineRow": False,
                "PitcherID": int(pid),
            })
            rows.append(pg)
        out = pd.DataFrame(rows)
    else:
        pit_tbl = league_bundle.get("pitcher_leaderboard", pd.DataFrame())
        if pit_tbl is not None and not pit_tbl.empty:
            eff_min = 200 if min_pitches is None else int(min_pitches)
            filt = filter_league_df(
                pit_tbl,
                staff_role_filter=staff_role_filter,
                staff_hand_filter=staff_hand_filter,
                batter_hand=batter_hand,
                count_grp=fallback_grp,
            )
            lb = reaggregate_leaderboard_table(filt, entity_col="pitcher", min_pitches=eff_min)
            if is_approx_cnt or (runners != "Any") or (pitch_filter != "All Pitches"):
                parts = []
                if is_approx_cnt:
                    parts.append(f"count mapped to **{fallback_grp}**")
                if runners != "Any":
                    parts.append("Base State isn't segmented in `league_pitcher_leaderboard.parquet`")
                if pitch_filter != "All Pitches":
                    parts.append(f"Usage % reflects **{pitch_filter}** from `pc_*` columns (outcome stats reflect full-mix totals)")
                notes.append("MLB Player Leaderboard note: " + "; ".join(parts) + ".")
            if lb.empty:
                return pd.DataFrame(), notes
            out = lb.copy()
            if pitch_filter != "All Pitches":
                out["Usage%"] = out.apply(lambda r: compute_pitch_filter_usage_from_pc(r, pitch_filter)[0], axis=1)
                out = out[out["Usage%"].fillna(0) > 0].copy()
            else:
                out["Usage%"] = 100.0
            if out.empty:
                return pd.DataFrame(), notes
            out["Role"] = out["Role"].astype(str)
            out["TileID"] = out["Pitcher"].astype(str) + " (" + out["Team"].astype(str) + ")"
            out["TileLabel"] = out["Pitcher"].astype(str).map(_compact_player_label)
            out["FullLabel"] = out["Pitcher"].astype(str) + " — " + out["Team"].astype(str) + " (" + out["Role"].astype(str) + ")"
            out["BadgeText"] = out["Primary Pitch Tag"].astype(str)
            out["Pitch Type"] = out["Primary Pitch"].astype(str)
            out["RowGroup"] = np.where(row_mode == "Rows = Role", out["Role"].astype(str), "ALL PLAYERS")
            out["RowOrder"] = np.where(row_mode == "Rows = Role", np.where(out["Role"] == "SP", 0, 1), 0)
            out["EntityOrder"] = 0
            out["CountOrder"] = 0
            out["IsPrimaryInCount"] = False
            out["IsBaselineRow"] = False
            if max_tiles and len(out) > max_tiles:
                out = out.sort_values("Pitches", ascending=False).head(max_tiles).copy()
        elif df is not None and not df.empty:
            rows = []
            for pname, p_grp in df.groupby("pitcher_name", observed=True):
                pg = _ensure_strike_pct(summarize_pitch_group(p_grp))
                role_m = str(p_grp["role_code"].mode().iloc[0]) if "role_code" in p_grp.columns else "RP"
                pg.update({
                    "TileID": str(pname),
                    "TileLabel": _compact_player_label(str(pname)),
                    "FullLabel": str(pname),
                    "Role": role_m,
                    "Usage%": 100.0,
                    "BadgeText": "",
                    "RowGroup": role_m if row_mode == "Rows = Role" else "ALL PLAYERS",
                    "RowOrder": (0 if role_m == "SP" else 1) if row_mode == "Rows = Role" else 0,
                    "EntityOrder": 0,
                    "CountOrder": 0,
                    "IsPrimaryInCount": False,
                    "IsBaselineRow": False,
                })
                rows.append(pg)
            out = pd.DataFrame(rows)
        else:
            return pd.DataFrame(), notes

    if not out.empty and compare_enabled:
        b_map = _compute_bench_scalar_from_summary(
            bench_bundle=bench_bundle,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=batter_hand,
            count_grp="All Counts" if use_team_live and exact_count == "All" and count_pill == "All" else fallback_grp,
            compare_enabled=compare_enabled,
        )
        out = _apply_bench_dict(out, b_map)

    return out.reset_index(drop=True), notes


def build_teams_tiles(
    df: pd.DataFrame,
    league_bundle: dict,
    bench_bundle: dict,
    batter_hand: str = "All",
    runners: str = "Any",
    count_pill: str = "All",
    exact_count: str = "All",
    pitch_filter: str = "All Pitches",
    row_mode: str = "Rows = MLB Division",
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
    compare_enabled: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Build normalized Command Center tiles for the 30 MLB Teams lens with explicit Strike% & Parquet fallbacks."""
    notes: list[str] = []
    allowed_counts = (
        [exact_count] if (exact_count and exact_count != "All") else COUNT_PILL_TO_COUNTS.get(count_pill, ALL_COUNTS)
    )
    tcp_tbl = league_bundle.get("team_count_pitch", pd.DataFrame())
    team_sum_tbl = league_bundle.get("team_staff_summary", pd.DataFrame())
    fallback_grp, is_approx_cnt = _resolve_count_grp_for_fallback(count_pill, exact_count)

    if tcp_tbl is not None and not tcp_tbl.empty:
        filt = filter_league_df(
            tcp_tbl,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=batter_hand,
            runners=runners,
        )
        if exact_count != "All" or count_pill != "All":
            filt = filt[filt["count_str"].astype(str).isin(allowed_counts)]
        if filt.empty:
            return pd.DataFrame(), notes

        rows = []
        for team_code, t_grp in filt.groupby("pitching_team", observed=True):
            tot_p = int(t_grp["pitches"].sum())
            if tot_p <= 0:
                continue
            by_p = t_grp.groupby("pitch_name", observed=True)["pitches"].sum().sort_values(ascending=False)
            top_p = str(by_p.index[0])
            top_pct = float(by_p.iloc[0]) / tot_p * 100.0
            top_short = PITCH_SHORT_CODES.get(top_p, top_p[:2].upper())

            if pitch_filter != "All Pitches":
                m_grp = t_grp[t_grp["pitch_name"].astype(str).map(lambda p: _matches_pitch_filter(p, pitch_filter))]
                if m_grp.empty:
                    continue
                filt_n = int(m_grp["pitches"].sum())
                usage_pct = filt_n / tot_p * 100.0
                target_grp = m_grp
            else:
                usage_pct = 100.0
                target_grp = t_grp

            st_d = _ensure_strike_pct(reaggregate_count_outcomes(target_grp))
            div = TEAM_TO_DIVISION.get(str(team_code), "Other")
            st_d.update({
                "Team": str(team_code),
                "Division": div,
                "TileID": str(team_code),
                "TileLabel": str(team_code),
                "FullLabel": f"{team_code} ({div})",
                "Pitch Type": top_p,
                "Primary Pitch Tag": f"{top_short} {top_pct:.0f}%",
                "BadgeText": f"{top_short} {top_pct:.0f}%",
                "Usage%": usage_pct,
                "RowGroup": div if row_mode == "Rows = MLB Division" else "ALL 30 TEAMS",
                "RowOrder": _DIV_ORDER_INDEX.get(div, 99) if row_mode == "Rows = MLB Division" else 0,
                "EntityOrder": 0,
                "CountOrder": 0,
                "IsPrimaryInCount": False,
                "IsBaselineRow": False,
            })
            rows.append(st_d)
        out = pd.DataFrame(rows)
    elif team_sum_tbl is not None and not team_sum_tbl.empty:
        filt = filter_league_df(
            team_sum_tbl,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=batter_hand,
            count_grp=fallback_grp,
        )
        lb = reaggregate_leaderboard_table(filt, entity_col="pitching_team", min_pitches=1)
        if is_approx_cnt or (exact_count != "All" and exact_count not in ("0-0", "3-2")) or (runners != "Any") or (pitch_filter != "All Pitches"):
            notes.append(
                f"Showing **count-group fallback ({fallback_grp})** from `league_team_staff_summary.parquet` "
                "(optional `league_team_count_pitch.parquet` not built yet — run `python scripts/build_league_baselines.py` to unlock exact team × count × pitch splits)."
            )
        if lb.empty:
            return pd.DataFrame(), notes
        out = lb.copy()
        if pitch_filter != "All Pitches":
            out["Usage%"] = out.apply(lambda r: compute_pitch_filter_usage_from_pc(r, pitch_filter)[0], axis=1)
            out = out[out["Usage%"].fillna(0) > 0].copy()
        else:
            out["Usage%"] = 100.0
        if out.empty:
            return pd.DataFrame(), notes
        out["Division"] = out["Team"].astype(str).map(lambda c: TEAM_TO_DIVISION.get(c, "Other"))
        out["TileID"] = out["Team"].astype(str)
        out["TileLabel"] = out["Team"].astype(str)
        out["FullLabel"] = out["Team"].astype(str) + " (" + out["Division"].astype(str) + ")"
        out["BadgeText"] = out["Primary Pitch Tag"].astype(str)
        out["Pitch Type"] = out["Primary Pitch"].astype(str)
        out["RowGroup"] = np.where(row_mode == "Rows = MLB Division", out["Division"].astype(str), "ALL 30 TEAMS")
        out["RowOrder"] = np.where(row_mode == "Rows = MLB Division", out["Division"].map(lambda d: _DIV_ORDER_INDEX.get(d, 99)), 0)
        out["EntityOrder"] = 0
        out["CountOrder"] = 0
        out["IsPrimaryInCount"] = False
        out["IsBaselineRow"] = False
    elif df is not None and not df.empty and "pitching_team" in df.columns:
        rows = []
        for team_code, t_grp in df.groupby("pitching_team", observed=True):
            pg = _ensure_strike_pct(summarize_pitch_group(t_grp))
            div = TEAM_TO_DIVISION.get(str(team_code), "Other")
            pg.update({
                "Team": str(team_code),
                "Division": div,
                "TileID": str(team_code),
                "TileLabel": str(team_code),
                "FullLabel": f"{team_code} ({div})",
                "BadgeText": "",
                "Usage%": 100.0,
                "RowGroup": div if row_mode == "Rows = MLB Division" else "ALL 30 TEAMS",
                "RowOrder": _DIV_ORDER_INDEX.get(div, 99) if row_mode == "Rows = MLB Division" else 0,
                "EntityOrder": 0,
                "CountOrder": 0,
                "IsPrimaryInCount": False,
                "IsBaselineRow": False,
            })
            rows.append(pg)
        out = pd.DataFrame(rows)
    else:
        return pd.DataFrame(), notes

    if not out.empty and compare_enabled:
        b_map = _compute_bench_scalar_from_summary(
            bench_bundle=bench_bundle,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=batter_hand,
            count_grp=fallback_grp,
            compare_enabled=compare_enabled,
        )
        out = _apply_bench_dict(out, b_map)

    return out.reset_index(drop=True), notes


def build_multi_pitcher_count_tiles(
    pitcher_entries: list[dict[str, Any]],
    bench_bundle: dict,
    batter_hand: str = "All",
    runners: str = "Any",
    count_pill: str = "All",
    pitch_filter: str = "All Pitches",
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
    compare_enabled: bool = False,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Build side-by-side 12-count comparison panels and aligned table rows for 2 to 4 pitchers."""
    allowed_counts = COUNT_PILL_TO_COUNTS.get(count_pill, ALL_COUNTS)
    show_bench = bool(compare_enabled and bench_bundle and bench_bundle.get("has_data", False))

    bench_by_count_df = pd.DataFrame()
    bench_overall: dict = {}
    if show_bench:
        bench_by_count_df = _aggregate_counts_bucket_totals(
            df=pd.DataFrame(),
            seq_df=bench_bundle.get("sequencing", pd.DataFrame()),
            co_df=bench_bundle.get("count_outcomes", pd.DataFrame()),
            is_full_league=True,
            batter_hand=batter_hand,
            runners=runners,
            pitch_filter=pitch_filter,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            group_by_leverage=False,
        )
        bench_overall = compute_command_benchmark_summary(
            bench_bundle,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=batter_hand,
            runners=runners,
            allowed_counts=allowed_counts,
            pitch_filter=pitch_filter,
        )

    panels: list[dict[str, Any]] = []
    for entry in pitcher_entries[:4]:
        p_df = entry.get("df", pd.DataFrame())
        c_df = _aggregate_counts_bucket_totals(
            df=p_df,
            seq_df=pd.DataFrame(),
            co_df=pd.DataFrame(),
            is_full_league=False,
            batter_hand=batter_hand,
            runners=runners,
            pitch_filter=pitch_filter,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            group_by_leverage=False,
        )
        if c_df.empty:
            empty_rows = []
            for cnt in ALL_COUNTS:
                st_e = summarize_pitch_group(pd.DataFrame())
                st_e.update({
                    "CountBucket": cnt,
                    "Pitch Type": "---",
                    "Primary Pitch Tag": "",
                    "BadgeText": "",
                    "Usage%": 0.0,
                    "BucketTotal": 0,
                    "IsBaselineRow": True,
                })
                empty_rows.append(st_e)
            c_df = pd.DataFrame(empty_rows)
        if not bench_by_count_df.empty:
            c_df = _attach_bench_cols(c_df, bench_by_count_df, ["CountBucket"])

        c_df = c_df[c_df["CountBucket"].isin(allowed_counts)].copy()
        c_df["CountOrder"] = c_df["CountBucket"].map(lambda c: _COUNT_ORDER_INDEX.get(str(c), 99))
        c_df = c_df.sort_values("CountOrder").reset_index(drop=True)

        overall_p = compute_command_entity_summary(
            df=p_df,
            league_bundle={},
            is_full_league=False,
            batter_hand=batter_hand,
            runners=runners,
            allowed_counts=allowed_counts,
            pitch_filter=pitch_filter,
        )
        panels.append({
            "label": str(entry.get("label", "Pitcher")),
            "short_name": str(entry.get("short_name", entry.get("label", "Pitcher"))),
            "meta": str(entry.get("meta", "")),
            "overall": overall_p,
            "bench_overall": bench_overall,
            "counts_df": c_df,
        })

    # Build aligned summary comparison DataFrame (one column per pitcher + bench)
    table_rows: list[dict[str, Any]] = []
    bench_map_by_cnt = (
        bench_by_count_df.set_index("CountBucket").to_dict(orient="index")
        if not bench_by_count_df.empty
        else {}
    )
    for cnt in list(allowed_counts) + ["ALL COUNTS"]:
        row_obj: dict[str, Any] = {"Count": cnt}
        for p_info in panels:
            p_lbl = p_info["short_name"]
            if cnt == "ALL COUNTS":
                row_obj[p_lbl] = p_info["overall"]
            else:
                match = p_info["counts_df"][p_info["counts_df"]["CountBucket"] == cnt]
                row_obj[p_lbl] = match.iloc[0].to_dict() if not match.empty else {}
        row_obj["_bench"] = bench_overall if cnt == "ALL COUNTS" else bench_map_by_cnt.get(cnt, {})
        table_rows.append(row_obj)

    return panels, pd.DataFrame(table_rows)


def sort_command_tiles(
    tiles_df: pd.DataFrame,
    sort_order: str,
    hero_metric: str,
    lens: str,
) -> pd.DataFrame:
    """Sort Command Center tiles by Count Order, Best->Worst (honoring polarity), Usage %, or Volume (n)."""
    if tiles_df is None or tiles_df.empty:
        return pd.DataFrame()
    work = tiles_df.copy()
    spec = _get_spec(hero_metric)
    m_key = spec["key"]
    if m_key not in work.columns and m_key == "Whiff/Swing%" and "Whiff%" in work.columns:
        m_key = "Whiff%"

    if sort_order == "Best → Worst":
        work["_is_low"] = [
            is_low_sample_tile(_safe_int(p), _safe_int(b), hero_metric)
            for p, b in zip(work["Pitches"], work.get("BIP", pd.Series(0, index=work.index)))
        ]
        asc = not bool(spec["higher_is_better"])
        work = work.sort_values(
            ["_is_low", m_key, "Pitches"],
            ascending=[True, asc, False],
            na_position="last",
        ).drop(columns=["_is_low"])
    elif sort_order == "Usage %":
        work = work.sort_values(["Usage%", "Pitches"], ascending=[False, False], na_position="last")
    elif sort_order == "Volume (n)":
        work = work.sort_values(["Pitches", "Usage%"], ascending=[False, False], na_position="last")
    else:  # "Count Order"
        if lens == "Count × Pitch":
            work = work.sort_values(["CountOrder", "EntityOrder", "Pitches"], ascending=[True, True, False])
        else:
            work = work.sort_values(["TileLabel", "Pitches"], ascending=[True, False])

    return work.reset_index(drop=True)


def _secondary_pair(row: pd.Series, hero_metric: str, use_bench_diff: bool, bench_label: str) -> tuple[str, str, str, str]:
    """Return (line1_text, line1_dir, line2_text, line2_dir) explicitly surfacing Strike% & deltas."""
    spec = _get_spec(hero_metric)
    m_key = spec["key"]
    st_val = _safe_float(row.get("Strike%"))
    ip_val = _safe_float(row.get("In-Play%"))
    ba_val = _safe_float(row.get("BA"))
    cnt_delta_pp = _safe_float(row.get("Strike%_vs_Count_Avg_pp"))
    is_base = bool(row.get("IsBaselineRow", False))

    if hero_metric == "Strike%":
        if (not is_base) and (not np.isnan(cnt_delta_pp)):
            l1 = f"Δc {cnt_delta_pp:+.1f}pp"
            l1_d = "up" if cnt_delta_pp > 0.05 else ("down" if cnt_delta_pp < -0.05 else "flat")
        else:
            l1 = f"CS {_safe_float(row.get('CS%')) * 100:.0f}%" if not np.isnan(_safe_float(row.get("CS%"))) else "CS ---"
            l1_d = "flat"
    else:
        l1 = f"Str {st_val * 100:.1f}%" if not np.isnan(st_val) else "Str ---"
        l1_d = "up" if (not np.isnan(st_val) and st_val >= 0.636) else "down"

    if use_bench_diff and f"_bench_{m_key}" in row.index and pd.notna(row.get(f"_bench_{m_key}")):
        diff_txt, raw_d = _fmt_short_diff(_get_metric_val(row, m_key), row.get(f"_bench_{m_key}"), spec["kind"])
        l2 = f"Δ{diff_txt}"
        good_dir = raw_d if spec["higher_is_better"] else ("up" if raw_d == "down" else ("down" if raw_d == "up" else "flat"))
        return l1, l1_d, l2, good_dir

    if hero_metric in ("BA", "BA (Default)"):
        l2 = f"IP {ip_val * 100:.1f}%" if not np.isnan(ip_val) else "IP ---"
        l2_d = "down" if (not np.isnan(ip_val) and ip_val > 0.175) else "up"
    else:
        l2 = f"BA {fmt_avg(ba_val)}"
        l2_d = "up" if (not np.isnan(ba_val) and ba_val <= 0.243) else "down"
    return l1, l1_d, l2, l2_d


def _dir_glyph(direction: str) -> str:
    if direction == "up":
        return '<span class="cb-up">▲</span>'
    if direction == "down":
        return '<span class="cb-dn">▼</span>'
    return '<span class="cb-fl">•</span>'


def _build_tooltip_html(row: pd.Series, hero_metric: str, use_bench_diff: bool, bench_label: str) -> str:
    title = html.escape(str(row.get("FullLabel", row.get("TileID", ""))))
    p_n = _safe_int(row.get("Pitches"))
    bip_n = _safe_int(row.get("BIP"))
    spec = _get_spec(hero_metric)
    m_key = spec["key"]
    low_note = " • <b>* Low sample</b>" if is_low_sample_tile(p_n, bip_n, hero_metric) else ""

    st_val = _safe_float(row.get("Strike%"))
    cnt_delta_pp = _safe_float(row.get("Strike%_vs_Count_Avg_pp"))
    is_base = bool(row.get("IsBaselineRow", False))

    lines = [
        f'<div class="cb-tt-hdr">{title}{low_note}</div>',
        f'<div class="cb-tt-row"><span>Pitches</span><b>{p_n:,}</b><span>Thrown %</span><b>{fmt_num(row.get("Usage%"), "%", 1)}</b></div>',
        f'<div class="cb-tt-row"><span>Overall Strike%</span><b>{fmt_pct(st_val)}</b><span>Ball%</span><b>{fmt_pct(row.get("Ball%"))}</b></div>',
        f'<div class="cb-tt-row"><span>CS%</span><b>{fmt_pct(row.get("CS%"))}</b><span>Swing%</span><b>{fmt_pct(row.get("Swing%"))}</b></div>',
        f'<div class="cb-tt-row"><span>Whiff/Swing%</span><b>{fmt_pct(_get_metric_val(row, "Whiff/Swing%"))}</b><span>CSW%</span><b>{fmt_pct(row.get("CSW%"))}</b></div>',
        f'<div class="cb-tt-row"><span>In-Play%</span><b>{fmt_pct(row.get("In-Play%"))}</b><span>BIP</span><b>{bip_n:,}</b></div>',
        f'<div class="cb-tt-row"><span>BA</span><b>{fmt_avg(row.get("BA"))}</b><span>xwOBA</span><b>{fmt_avg(row.get("xwOBA"))}</b></div>',
        f'<div class="cb-tt-row"><span>xwOBAcon</span><b>{fmt_avg(row.get("xwOBAcon"))}</b><span>Avg EV</span><b>{fmt_num(row.get("Avg_EV"), " mph", 1)}</b></div>',
        f'<div class="cb-tt-row"><span>RV/100</span><b>{fmt_signed(row.get("RV/100"), "", 2)}</b><span>xRV/100</span><b>{fmt_signed(row.get("xRV/100"), "", 2)}</b></div>',
    ]
    if (not is_base) and (not np.isnan(cnt_delta_pp)):
        lines.append(
            f'<div class="cb-tt-bench">Strike% vs. Count Avg: <b>{cnt_delta_pp:+.1f} pp</b> (base {fmt_pct(row.get("Count_Baseline_Strike%"))})</div>'
        )
    if "_bench_Strike%" in row.index and pd.notna(row.get("_bench_Strike%")):
        st_diff, _ = _fmt_short_diff(st_val, row.get("_bench_Strike%"), "pct")
        lines.append(
            f'<div class="cb-tt-bench">Strike% vs. {html.escape(bench_label)}: <b>{html.escape(st_diff)}</b> (bench {html.escape(fmt_pct(row.get("_bench_Strike%")))})</div>'
        )
    if use_bench_diff and f"_bench_{m_key}" in row.index and pd.notna(row.get(f"_bench_{m_key}")) and m_key != "Strike%":
        diff_txt, _ = _fmt_short_diff(_get_metric_val(row, m_key), row.get(f"_bench_{m_key}"), spec["kind"])
        b_fmt = _fmt_hero_val(row.get(f"_bench_{m_key}"), spec["kind"])
        lines.append(
            f'<div class="cb-tt-bench">{html.escape(hero_metric)} vs. {html.escape(bench_label)}: <b>{html.escape(diff_txt)}</b> (bench {html.escape(b_fmt)})</div>'
        )
    return "".join(lines)


def _command_board_css() -> str:
    # Keep every line flush-left (zero 4-space indentation) to prevent CommonMark code-block parsing in Streamlit.
    return (
        "<style>"
        ".cb-kpi-strip{background:#161922;border:1px solid #262b38;border-radius:8px;padding:8px 10px;margin:4px 0 8px 0;font-family:Inter,system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums;color:#f1f5f9;}"
        ".cb-ks-hdr{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:11px;font-weight:700;color:#cbd5e1;margin-bottom:6px;text-transform:uppercase;letter-spacing:0.04em;}"
        ".cb-ks-n{color:#94a3b8;font-weight:600;text-transform:none;letter-spacing:0;}"
        ".cb-ks-grid{display:grid;grid-template-columns:1.55fr 1fr 1fr 1fr 1fr;gap:6px;}"
        ".cb-ks-card{background:#1e2330;border:1px solid #2d3548;border-radius:6px;padding:6px 9px;min-width:0;}"
        ".cb-ks-lead{border-color:#3b82f6;background:linear-gradient(135deg,#1d2638 0%,#1a2233 100%);}"
        ".cb-ks-l{font-size:9.5px;color:#94a3b8;font-weight:600;text-transform:uppercase;letter-spacing:0.03em;}"
        ".cb-ks-v{font-size:18px;font-weight:800;color:#ffffff;line-height:1.15;margin:1px 0;}"
        ".cb-ks-lead .cb-ks-v{font-size:21px;}"
        ".cb-ks-d{font-size:10px;line-height:1.25;white-space:normal;}"
        ".cb-ks-s{font-size:9px;color:#94a3b8;margin-top:2px;}"
        ".cb-d-good{color:#86efac;font-weight:700;}"
        ".cb-d-bad{color:#fca5a5;font-weight:700;}"
        ".cb-d-flat{color:#cbd5e1;}"
        ".cb-wall{background:#161922;border:1px solid #262b38;border-radius:8px;padding:7px;font-family:Inter,system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums;color:#f1f5f9;margin-top:4px;margin-bottom:8px;overflow:visible;}"
        ".cb-row{display:flex;align-items:stretch;gap:4px;margin-bottom:4px;}"
        ".cb-row:last-child{margin-bottom:0;}"
        ".cb-sec{width:24px;min-width:24px;background:#1e2330;border:1px solid #262b38;border-radius:4px;display:flex;align-items:center;justify-content:center;writing-mode:vertical-rl;transform:rotate(180deg);font-size:9px;font-weight:700;letter-spacing:0.05em;text-transform:uppercase;color:#cbd5e1;padding:3px 1px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}"
        ".cb-sec-base{background:#1e3a5f;border-color:#3b82f6;color:#e0f2fe;}"
        ".cb-grid{flex:1;min-width:0;display:grid;gap:4px;}"
        ".cb-grid-3{grid-template-columns:repeat(3,minmax(0,1fr));}"
        ".cb-grid-5{grid-template-columns:repeat(5,minmax(0,1fr));}"
        ".cb-grid-12{grid-template-columns:repeat(12,minmax(0,1fr));}"
        ".cb-grid-card{grid-template-columns:repeat(auto-fill,minmax(132px,1fr));}"
        ".cb-tile{position:relative;border-radius:4px;border:1px solid #262b38;padding:4px 5px;min-height:68px;display:flex;flex-direction:column;justify-content:space-between;cursor:default;transition:transform 0.08s ease,box-shadow 0.08s ease;overflow:visible;}"
        ".cb-grid-3 .cb-tile{min-height:76px;padding:6px 8px;}"
        ".cb-tile:hover{z-index:30;box-shadow:0 0 0 1px #f8fafc;}"
        ".cb-tile.cb-sel{box-shadow:0 0 0 2px #facc15;}"
        ".cb-top{display:flex;justify-content:space-between;align-items:flex-start;gap:2px;line-height:1.05;}"
        ".cb-lbl{font-size:9.2px;font-weight:700;color:#e2e8f0;letter-spacing:0.01em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%;}"
        ".cb-grid-3 .cb-lbl{font-size:11.5px;}"
        ".cb-hero{font-size:13.5px;font-weight:800;color:#ffffff;line-height:1.08;margin:2px 0 3px 0;white-space:nowrap;letter-spacing:-0.02em;}"
        ".cb-grid-3 .cb-hero{font-size:20px;}"
        ".cb-grid-5 .cb-hero,.cb-grid-card .cb-hero{font-size:16.5px;}"
        ".cb-bot{display:flex;justify-content:space-between;align-items:flex-end;gap:2px;font-size:7.1px;letter-spacing:-0.02em;line-height:1.22;color:#e2e8f0;overflow:hidden;}"
        ".cb-grid-3 .cb-bot{font-size:10px;letter-spacing:0;}"
        ".cb-grid-5 .cb-bot,.cb-grid-card .cb-bot{font-size:9px;letter-spacing:0;}"
        ".cb-bl{display:flex;flex-direction:column;gap:0px;min-width:0;white-space:nowrap;}"
        ".cb-br{display:flex;flex-direction:column;align-items:flex-end;gap:0px;text-align:right;white-space:nowrap;}"
        ".cb-bl > span,.cb-br > span{white-space:nowrap;display:block;}"
        ".cb-badge{display:inline-block;background:#d69e2e;color:#111827;font-size:7.2px;font-weight:800;padding:0px 3px;border-radius:3px;line-height:1.25;letter-spacing:0.01em;white-space:nowrap;flex-shrink:0;}"
        ".cb-badge-base{background:#3b82f6;color:#f8fafc;}"
        ".cb-grid-3 .cb-badge{font-size:8.5px;padding:1px 4px;}"
        ".cb-up{display:inline;color:#86efac;font-size:6.8px;margin-left:1px;}"
        ".cb-dn{display:inline;color:#fca5a5;font-size:6.8px;margin-left:1px;}"
        ".cb-fl{display:inline;color:#cbd5e1;font-size:6.8px;margin-left:1px;}"
        ".cb-grid-3 .cb-up,.cb-grid-3 .cb-dn,.cb-grid-5 .cb-up,.cb-grid-5 .cb-dn,.cb-grid-card .cb-up,.cb-grid-card .cb-dn{font-size:8px;}"
        ".cb-tt{display:none;position:absolute;bottom:calc(100% + 5px);left:50%;transform:translateX(-50%);width:236px;background:#0f131b;border:1px solid #475569;border-radius:6px;padding:6px 8px;color:#f1f5f9;font-size:9.8px;line-height:1.28;box-shadow:0 8px 24px rgba(0,0,0,0.65);z-index:100;pointer-events:none;}"
        ".cb-tile:hover .cb-tt{display:block;}"
        ".cb-tt-below{bottom:auto;top:calc(100% + 5px);}"
        ".cb-tt-left{left:0;transform:none;}"
        ".cb-tt-right{left:auto;right:0;transform:none;}"
        ".cb-tt-hdr{font-weight:800;color:#f8fafc;border-bottom:1px solid #334155;padding-bottom:2px;margin-bottom:3px;font-size:10.5px;}"
        ".cb-tt-row{display:grid;grid-template-columns:1fr auto 1fr auto;gap:2px 6px;font-variant-numeric:tabular-nums;}"
        ".cb-tt-row span{color:#94a3b8;}"
        ".cb-tt-row b{color:#f8fafc;font-weight:700;text-align:right;}"
        ".cb-tt-bench{margin-top:2px;padding-top:2px;border-top:1px solid #334155;color:#fde68a;font-size:9.4px;}"
        ".cb-legend{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;font-size:10px;color:#94a3b8;padding:4px 2px 0 2px;}"
        ".cb-grad{display:inline-block;width:90px;height:8px;border-radius:3px;background:linear-gradient(90deg,#a6222a 0%,#2d3342 50%,#187e44 100%);vertical-align:middle;margin:0 4px;border:1px solid #384052;}"
        ".cb-drill{background:#161922;border:1px solid #262b38;border-radius:8px;padding:10px 12px;color:#f1f5f9;margin-top:6px;}"
        ".cb-drill-hdr{font-size:13.5px;font-weight:800;color:#f8fafc;margin-bottom:6px;}"
        ".cb-drill-kpis{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:6px;margin-top:6px;}"
        ".cb-kpi{background:#1e2330;border:1px solid #262b38;border-radius:5px;padding:5px 7px;}"
        ".cb-kpi-l{font-size:9.5px;color:#94a3b8;}"
        ".cb-kpi-v{font-size:13.5px;font-weight:800;color:#f8fafc;font-variant-numeric:tabular-nums;}"
        ".cb-kpi-d{font-size:9.5px;color:#cbd5e1;font-variant-numeric:tabular-nums;}"
        ".cb-cmp-grid{display:grid;gap:8px;margin-top:4px;}"
        ".cb-cmp-grid-2{grid-template-columns:repeat(2,minmax(0,1fr));}"
        ".cb-cmp-grid-3{grid-template-columns:repeat(3,minmax(0,1fr));}"
        ".cb-cmp-grid-4{grid-template-columns:repeat(4,minmax(0,1fr));}"
        ".cb-cmp-panel{background:#11141c;border:1px solid #2d3548;border-radius:7px;padding:7px;min-width:0;}"
        ".cb-cmp-hdr{border-bottom:1px solid #262b38;padding-bottom:5px;margin-bottom:6px;}"
        ".cb-cmp-name{font-size:12.5px;font-weight:800;color:#ffffff;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}"
        ".cb-cmp-meta{font-size:9.5px;color:#94a3b8;margin-top:1px;}"
        ".cb-cmp-stat{font-size:10px;color:#e2e8f0;margin-top:3px;line-height:1.3;}"
        ".cb-cmp-matrix{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:3px;}"
        ".cb-cmp-cell{min-height:58px !important;padding:4px 4px !important;}"
        ".cb-cmp-cell .cb-hero{font-size:12.5px;margin:1px 0 2px 0;}"
        ".cb-cmp-cell .cb-bot{font-size:7.6px;letter-spacing:-0.01em;}"
        "@media (max-width:1180px){.cb-ks-grid{grid-template-columns:repeat(3,minmax(0,1fr));}.cb-grid-12{grid-template-columns:repeat(6,minmax(0,1fr));}.cb-cmp-grid-4,.cb-cmp-grid-3{grid-template-columns:repeat(2,minmax(0,1fr));}.cb-bot{font-size:8.4px;letter-spacing:0;}.cb-drill-kpis{grid-template-columns:repeat(3,minmax(0,1fr));}}"
        "@media (max-width:639px){.cb-ks-grid{grid-template-columns:repeat(2,minmax(0,1fr));}.cb-grid-12{grid-template-columns:repeat(3,minmax(0,1fr));}.cb-grid-3{grid-template-columns:repeat(3,minmax(0,1fr));}.cb-grid-5{grid-template-columns:repeat(2,minmax(0,1fr));}.cb-grid-card{grid-template-columns:repeat(2,minmax(0,1fr));}.cb-cmp-grid-2,.cb-cmp-grid-3,.cb-cmp-grid-4{grid-template-columns:1fr;}.cb-bot{font-size:8.2px;letter-spacing:0;}.cb-drill-kpis{grid-template-columns:repeat(2,minmax(0,1fr));}.cb-hero{font-size:13.5px;}}"
        "</style>"
    )


def render_command_board_html(
    tiles_df: pd.DataFrame,
    lens: str,
    row_mode: str,
    hero_metric: str,
    sort_order: str,
    use_bench_diff: bool,
    bench_label: str,
    selected_tile_id: str | None = None,
    count_breakdown: str = "By Pitch Type",
) -> str:
    """Build flush-left Finviz dark-mode heat-tile HTML (zero 4-space indentation)."""
    if tiles_df.empty:
        return ""
    spec = _get_spec(hero_metric)
    m_key = spec["key"]

    is_totals_grid = (lens == "Count × Pitch") and (count_breakdown == "All Pitches (Count Totals)") and (row_mode == "Rows = Pitch Type")
    is_12_grid = (lens == "Count × Pitch") and (not is_totals_grid) and (row_mode == "Rows = Pitch Type")
    is_5_grid = ((lens == "30 Teams") and (row_mode == "Rows = MLB Division")) or (
        (lens == "Count × Pitch") and (count_breakdown == "All Pitches (Count Totals)") and (row_mode == "Rows = Count Leverage")
    )
    if is_totals_grid:
        grid_cls = "cb-grid cb-grid-3"
    elif is_12_grid:
        grid_cls = "cb-grid cb-grid-12"
    elif is_5_grid:
        grid_cls = "cb-grid cb-grid-5"
    else:
        grid_cls = "cb-grid cb-grid-card"

    row_groups = (
        tiles_df[["RowGroup", "RowOrder"]]
        .drop_duplicates()
        .sort_values("RowOrder")["RowGroup"]
        .tolist()
    )

    wall_parts = ['<div class="cb-wall">']
    for r_idx, rg in enumerate(row_groups):
        sub = tiles_df[tiles_df["RowGroup"] == rg]
        sub = sort_command_tiles(sub, sort_order=sort_order, hero_metric=hero_metric, lens=lens)
        n_cols = len(sub)
        if str(rg) == "ALL PITCHES":
            sec_lbl = "ALL PITCHES"
            sec_cls = "cb-sec cb-sec-base"
        elif is_12_grid:
            sec_lbl = html.escape(_short_pitch_label(rg))
            sec_cls = "cb-sec"
        else:
            sec_lbl = html.escape(str(rg))
            sec_cls = "cb-sec"

        wall_parts.append(f'<div class="cb-row"><div class="{sec_cls}" title="{html.escape(str(rg))}">{sec_lbl}</div><div class="{grid_cls}">')

        for c_idx, (_, row) in enumerate(sub.iterrows()):
            tid = str(row["TileID"])
            p_n = _safe_int(row.get("Pitches"))
            bip_n = _safe_int(row.get("BIP"))
            val = _get_metric_val(row, m_key)
            b_val = row.get(f"_bench_{m_key}") if f"_bench_{m_key}" in row.index else None
            c_info = compute_finviz_tile_color(
                val=val,
                hero_metric=hero_metric,
                bench_val=b_val,
                use_bench_diff=use_bench_diff,
                pitches=p_n,
                bip=bip_n,
            )
            low_mark = "*" if (c_info["is_low_sample"] and p_n > 0) else ""
            hero_txt = _fmt_hero_val(val, spec["kind"])
            if low_mark and hero_txt != "---":
                hero_txt = f"{hero_txt}*"
            u_val = _safe_float(row.get("Usage%"))
            u_txt = f"U {u_val:.1f}%" if (not np.isnan(u_val) and p_n > 0) else "U ---"
            badge_raw = str(row.get("BadgeText", "") or "")
            badge_cls = "cb-badge cb-badge-base" if badge_raw == "BASE" else "cb-badge"
            badge_html = f'<span class="{badge_cls}">{html.escape(badge_raw)}</span>' if badge_raw else ""

            l1_txt, l1_dir, l2_txt, l2_dir = _secondary_pair(row, hero_metric, use_bench_diff, bench_label)
            tt_cls = "cb-tt"
            if r_idx == 0:
                tt_cls += " cb-tt-below"
            if c_idx <= 0 or (is_12_grid and c_idx <= 1):
                tt_cls += " cb-tt-left"
            elif c_idx >= max(1, n_cols - (2 if is_12_grid else 1)):
                tt_cls += " cb-tt-right"

            sel_cls = " cb-sel" if (selected_tile_id and tid == selected_tile_id) else ""
            tt_html = _build_tooltip_html(row, hero_metric, use_bench_diff, bench_label)
            tile_lbl = html.escape(str(row.get("TileLabel", tid)))

            wall_parts.append(
                f'<div class="cb-tile{sel_cls}" style="background:{c_info["bg_hex"]};border-color:{c_info["border_hex"]};">'
                f'<div class="cb-top"><span class="cb-lbl">{tile_lbl}{low_mark}</span>{badge_html}</div>'
                f'<div class="cb-hero">{html.escape(hero_txt)}</div>'
                f'<div class="cb-bot">'
                f'<div class="cb-bl"><span>{html.escape(u_txt)}</span><span>n {p_n:,}</span></div>'
                f'<div class="cb-br"><span>{html.escape(l1_txt)}{_dir_glyph(l1_dir)}</span><span>{html.escape(l2_txt)}{_dir_glyph(l2_dir)}</span></div>'
                f'</div>'
                f'<div class="{tt_cls}">{tt_html}</div>'
                f'</div>'
            )

        wall_parts.append("</div></div>")

    polarity_note = "Higher = Better" if spec["higher_is_better"] else "Lower = Better"
    center_lbl = f"vs. {html.escape(bench_label)}" if use_bench_diff else f"MLB ~{_fmt_hero_val(spec['center'], spec['kind'])}"
    wall_parts.append(
        '<div class="cb-legend">'
        f'<span>Color Scale: Hitter-Fav <span class="cb-grad"></span> Pitcher-Fav ({html.escape(_metric_display_label(hero_metric))} • {polarity_note} • {center_lbl})</span>'
        f'<span>Slate <b>*</b> = Low sample (&lt;{LOW_SAMPLE_PITCHES} pitches'
        f'{" or &lt;" + str(LOW_SAMPLE_BIP) + " BIP" if hero_metric in _LOW_SAMPLE_METRICS else ""}) • Hover any tile for full funnel &amp; Strike% vs. Count Avg</span>'
        '</div>'
        '</div>'
    )
    return "\n".join(wall_parts)


def render_multi_pitcher_comparison_html(
    panels: list[dict[str, Any]],
    hero_metric: str,
    use_bench_diff: bool,
    bench_label: str,
) -> str:
    """Build flush-left side-by-side 12-count comparison HTML for 2 to 4 pitchers."""
    if not panels:
        return ""
    n_p = max(2, min(4, len(panels)))
    spec = _get_spec(hero_metric)
    m_key = spec["key"]

    parts = [f'<div class="cb-wall"><div class="cb-cmp-grid cb-cmp-grid-{n_p}">']
    for p_idx, p_info in enumerate(panels):
        ov = p_info.get("overall", {}) or {}
        b_ov = p_info.get("bench_overall", {}) or {}
        ov_val = _get_metric_val(ov, m_key)
        ov_st = _safe_float(ov.get("Strike%"))
        ov_n = _safe_int(ov.get("Pitches"))

        hdr_d = (
            _delta_span_html(ov_val, b_ov.get(m_key), spec["kind"], bool(spec["higher_is_better"]), bench_label)
            if (use_bench_diff and b_ov)
            else ""
        )
        st_d = (
            _delta_span_html(ov_st, b_ov.get("Strike%"), "pct", True, bench_label)
            if (use_bench_diff and b_ov)
            else ""
        )

        parts.append(
            '<div class="cb-cmp-panel">'
            '<div class="cb-cmp-hdr">'
            f'<div class="cb-cmp-name" title="{html.escape(p_info["label"])}">{html.escape(p_info["short_name"])}</div>'
            f'<div class="cb-cmp-meta">{html.escape(p_info["meta"])} • {ov_n:,} pitches</div>'
            f'<div class="cb-cmp-stat"><b>{html.escape(hero_metric)}: {html.escape(_fmt_hero_val(ov_val, spec["kind"]))}</b>{" " + hdr_d if hdr_d else ""}</div>'
            f'<div class="cb-cmp-stat">Strike%: <b>{html.escape(fmt_pct(ov_st))}</b>{" " + st_d if st_d else ""}</div>'
            '</div>'
            '<div class="cb-cmp-matrix">'
        )

        c_df = p_info.get("counts_df", pd.DataFrame())
        n_cells = len(c_df)
        for c_idx, (_, row) in enumerate(c_df.iterrows()):
            cnt_lbl = str(row.get("CountBucket", ""))
            p_n = _safe_int(row.get("Pitches"))
            bip_n = _safe_int(row.get("BIP"))
            val = _get_metric_val(row, m_key)
            b_val = row.get(f"_bench_{m_key}") if f"_bench_{m_key}" in row.index else None
            c_info = compute_finviz_tile_color(
                val=val,
                hero_metric=hero_metric,
                bench_val=b_val,
                use_bench_diff=use_bench_diff,
                pitches=p_n,
                bip=bip_n,
            )
            low_mark = "*" if (c_info["is_low_sample"] and p_n > 0) else ""
            hero_txt = _fmt_hero_val(val, spec["kind"]) if p_n > 0 else "---"
            if low_mark and hero_txt != "---":
                hero_txt = f"{hero_txt}*"
            st_v = _safe_float(row.get("Strike%"))
            st_txt = f"S {st_v * 100:.0f}%" if (p_n > 0 and not np.isnan(st_v)) else "S ---"
            if use_bench_diff and b_val is not None and pd.notna(b_val) and p_n > 0:
                d_txt, _ = _fmt_short_diff(val, b_val, spec["kind"])
                sub_r = f"Δ{d_txt}"
            else:
                sub_r = st_txt

            tt_cls = "cb-tt"
            if c_idx < 3:
                tt_cls += " cb-tt-below"
            if p_idx == 0 and (c_idx % 3 == 0):
                tt_cls += " cb-tt-left"
            elif p_idx == n_p - 1 or (c_idx % 3 == 2):
                tt_cls += " cb-tt-right"

            tt_row = row.copy()
            tt_row["FullLabel"] = f"{p_info['short_name']} — {cnt_lbl} Count"
            tt_html = _build_tooltip_html(tt_row, hero_metric, use_bench_diff, bench_label)
            parts.append(
                f'<div class="cb-tile cb-cmp-cell" style="background:{c_info["bg_hex"]};border-color:{c_info["border_hex"]};">'
                f'<div class="cb-top"><span class="cb-lbl">{html.escape(cnt_lbl)}{low_mark}</span></div>'
                f'<div class="cb-hero">{html.escape(hero_txt)}</div>'
                f'<div class="cb-bot"><div class="cb-bl"><span>n {p_n:,}</span></div><div class="cb-br"><span>{html.escape(sub_r)}</span></div></div>'
                f'<div class="{tt_cls}">{tt_html}</div>'
                '</div>'
            )

        parts.append('</div></div>')

    polarity_note = "Higher = Better" if spec["higher_is_better"] else "Lower = Better"
    center_lbl = f"vs. {html.escape(bench_label)}" if use_bench_diff else f"MLB ~{_fmt_hero_val(spec['center'], spec['kind'])}"
    parts.append(
        '</div>'
        '<div class="cb-legend">'
        f'<span>Color Scale: Hitter-Fav <span class="cb-grad"></span> Pitcher-Fav ({html.escape(_metric_display_label(hero_metric))} • {polarity_note} • {center_lbl})</span>'
        '<span>Side-by-side 12-count alignment (0-0 → 3-2) • Hover any count cell for full funnel &amp; Strike% vs. benchmark</span>'
        '</div></div>'
    )
    return "\n".join(parts)


def build_ranked_bar_figure(
    tiles_df: pd.DataFrame,
    hero_metric: str,
    use_bench_diff: bool = False,
    bench_label: str = "MLB Avg",
) -> go.Figure:
    """Build Finviz-style horizontal diverging bar chart ranking all visible tiles best->worst."""
    spec = _get_spec(hero_metric)
    m_key = spec["key"]
    higher_is_better = bool(spec["higher_is_better"])
    fig = go.Figure()

    if tiles_df is None or tiles_df.empty:
        fig.update_layout(height=220, paper_bgcolor="#161922", plot_bgcolor="#161922")
        return fig

    work = tiles_df.copy()
    val_col = m_key if m_key in work.columns else ("Whiff%" if (m_key == "Whiff/Swing%" and "Whiff%" in work.columns) else m_key)
    b_col = f"_bench_{m_key}"
    has_bench = use_bench_diff and (b_col in work.columns) and work[b_col].notna().any()

    if has_bench:
        work["_plot_val"] = pd.to_numeric(work[val_col], errors="coerce") - pd.to_numeric(work[b_col], errors="coerce")
        center = 0.0
        span = float(spec["diff_span"])
        x_title = f"{hero_metric} Diff vs. {bench_label} (Right = Pitcher-Favorable)"
    else:
        work["_plot_val"] = pd.to_numeric(work[val_col], errors="coerce")
        center = 0.0 if spec["kind"] == "rv" else float(spec["center"])
        span = float(spec["span"])
        x_title = f"{hero_metric} (Center: {_fmt_hero_val(center, spec['kind'])} • Right = Pitcher-Favorable)"

    work = work.dropna(subset=["_plot_val"]).copy()
    if work.empty:
        fig.update_layout(height=220, paper_bgcolor="#161922", plot_bgcolor="#161922")
        return fig

    work["_good_score"] = (work["_plot_val"] - center) * (1.0 if higher_is_better else -1.0)
    work = work.sort_values("_good_score", ascending=False).reset_index(drop=True)

    if len(work) > 60:
        work = pd.concat([work.head(30), work.tail(30)], ignore_index=True)

    colors = []
    texts = []
    for _, r in work.iterrows():
        c_info = compute_finviz_tile_color(
            val=_get_metric_val(r, m_key),
            hero_metric=hero_metric,
            bench_val=r.get(b_col) if has_bench else None,
            use_bench_diff=has_bench,
            pitches=_safe_int(r.get("Pitches")),
            bip=_safe_int(r.get("BIP")),
        )
        colors.append(c_info["bg_hex"])
        txt_val = _fmt_hero_val(r["_plot_val"], spec["kind"], signed_diff=has_bench)
        texts.append(f"{txt_val}*" if c_info["is_low_sample"] else txt_val)

    y_labels = work["TileID"].astype(str).tolist()
    x_vals = work["_plot_val"].astype(float).tolist()
    bases = [center] * len(work)
    lengths = [float(v) - center for v in x_vals]

    max_dev = max(span, float(np.nanmax(np.abs(lengths))) * 1.18 if lengths else span)
    x_range = [center - max_dev, center + max_dev] if higher_is_better else [center + max_dev, center - max_dev]

    fig.add_trace(
        go.Bar(
            y=y_labels,
            x=lengths,
            base=bases,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#262b38", width=0.6)),
            text=texts,
            textposition="outside",
            textfont=dict(color="#e2e8f0", size=10),
            customdata=np.column_stack([
                work["TileID"].astype(str).values,
                work["Pitches"].astype(int).values,
                work["Usage%"].fillna(0.0).values,
                np.array(texts, dtype=object),
            ]),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                f"{hero_metric}: <b>%{{customdata[3]}}</b><br>"
                "Pitches: %{customdata[1]:,} | Thrown %: %{customdata[2]:.1f}%<br>"
                "<i>Click bar to drill down below</i>"
                "<extra></extra>"
            ),
            cliponaxis=False,
        )
    )
    fig.add_vline(x=center, line_width=1.4, line_dash="dash", line_color="#94a3b8")

    n_bars = len(work)
    fig_h = max(290, min(920, 86 + n_bars * 22))
    fig.update_layout(
        height=fig_h,
        paper_bgcolor="#161922",
        plot_bgcolor="#161922",
        font=dict(color="#e2e8f0", family="Inter, system-ui, sans-serif"),
        title=dict(
            text=f"Ranked Performance Strip — {hero_metric} (Best → Worst • Click Any Bar to Drill Down)",
            x=0.0,
            font=dict(size=13, color="#f8fafc"),
        ),
        margin=dict(l=12, r=58, t=42, b=38),
        xaxis=dict(
            range=x_range,
            title=dict(text=x_title, font=dict(size=11, color="#cbd5e1")),
            gridcolor="rgba(148,163,184,0.16)",
            zeroline=False,
            fixedrange=True,
        ),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(size=10.5, color="#e2e8f0"),
            fixedrange=True,
        ),
        hoverlabel=dict(bgcolor="#0f131b", bordercolor="#475569", font=dict(color="#f8fafc", size=11)),
        showlegend=False,
    )
    return fig


def _render_drill_down_card(
    row: pd.Series,
    hero_metric: str,
    use_bench_diff: bool,
    bench_label: str,
    pitch_breakdown_df: pd.DataFrame | None = None,
    bench_pitch_breakdown_df: pd.DataFrame | None = None,
    count_label: str | None = None,
) -> None:
    title = html.escape(str(row.get("FullLabel", row.get("TileID", ""))))
    p_n = _safe_int(row.get("Pitches"))
    spec = _get_spec(hero_metric)
    st_val = _safe_float(row.get("Strike%"))
    cnt_delta_pp = _safe_float(row.get("Strike%_vs_Count_Avg_pp"))
    is_base = bool(row.get("IsBaselineRow", False))

    story_row = {
        "Pitch Type": str(row.get("TileLabel", row.get("TileID", ""))),
        "Pitches": p_n,
        "CalledStrikes": _safe_int(row.get("CalledStrikes")),
        "Whiffs": _safe_int(row.get("Whiffs")),
        "Fouls": row.get("Fouls"),
        "BIP": _safe_int(row.get("BIP")),
        "HardHit_N": row.get("HardHit_N"),
        "Has_HardHit": bool(row.get("Has_HardHit", False)),
        "BallsThrown": row.get("BallsThrown"),
        "Swings": row.get("Swings"),
        "Whiff/Swing%": _get_metric_val(row, "Whiff/Swing%"),
        "Whiff%": _get_metric_val(row, "Whiff/Swing%"),
        "BA": row.get("BA"),
        "Avg_EV": row.get("Avg_EV"),
        "HardHit%": row.get("HardHit%"),
    }
    fig_story, degraded = build_outcome_story_figure(
        pd.DataFrame([story_row]),
        title=f"100-Pitch Outcome Story — {row.get('TileID', '')} (n={p_n:,})",
    )
    fig_story.update_layout(
        height=175,
        paper_bgcolor="#161922",
        plot_bgcolor="#161922",
        font=dict(color="#e2e8f0"),
        title=dict(font=dict(color="#f8fafc", size=12.5)),
        legend=dict(font=dict(color="#cbd5e1", size=10)),
        margin=dict(l=8, r=14, t=58, b=36),
    )

    strike_sub = f"CS {fmt_pct(row.get('CS%'))} + Sw {fmt_pct(row.get('Swing%'))}"
    if (not is_base) and (not np.isnan(cnt_delta_pp)):
        strike_sub = f"{cnt_delta_pp:+.1f} pp vs. Count Avg"
    elif "_bench_Strike%" in row.index and pd.notna(row.get("_bench_Strike%")):
        sd_txt, _ = _fmt_short_diff(st_val, row.get("_bench_Strike%"), "pct")
        strike_sub = f"{sd_txt} vs. {bench_label}"

    kpis = [
        ("Pitches", f"{p_n:,}", f"U {fmt_num(row.get('Usage%'), '%', 1)}"),
        ("Overall Strike%", fmt_pct(st_val), strike_sub),
        ("Swing% / Whiff", fmt_pct(row.get("Swing%")), f"W/Sw {fmt_pct(_get_metric_val(row, 'Whiff/Swing%'))}"),
        ("CSW% / In-Play%", fmt_pct(row.get("CSW%")), f"IP% {fmt_pct(row.get('In-Play%'))}"),
        ("BA / xwOBA", fmt_avg(row.get("BA")), f"xwOBA {fmt_avg(row.get('xwOBA'))} | c {fmt_avg(row.get('xwOBAcon'))}"),
        ("xRV / RV / EV", fmt_signed(row.get("xRV/100"), "", 2), f"RV {fmt_signed(row.get('RV/100'), '', 2)} | {fmt_num(row.get('Avg_EV'), ' mph', 1)}"),
    ]
    kpi_html = "".join(
        f'<div class="cb-kpi"><div class="cb-kpi-l">{html.escape(l)}</div>'
        f'<div class="cb-kpi-v">{html.escape(v)}</div>'
        f'<div class="cb-kpi-d">{html.escape(d)}</div></div>'
        for l, v, d in kpis
    )

    bench_line = ""
    m_key = spec["key"]
    if use_bench_diff and f"_bench_{m_key}" in row.index and pd.notna(row.get(f"_bench_{m_key}")):
        diff_txt, _ = _fmt_short_diff(_get_metric_val(row, m_key), row.get(f"_bench_{m_key}"), spec["kind"])
        bench_line = f' • <span style="color:#fde68a;">{html.escape(hero_metric)} vs. {html.escape(bench_label)}: {html.escape(diff_txt)}</span>'

    st.markdown(
        f'<div class="cb-drill">'
        f'<div class="cb-drill-hdr">Drill-Down: {title}{bench_line}</div>'
        f'<div class="cb-drill-kpis">{kpi_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if p_n > 0:
        st.plotly_chart(fig_story, width="stretch", config={"displayModeBar": False}, key="cb_drill_story_chart")
        if degraded:
            st.caption("Note: 95+ mph hard-hit split is unavailable in this pre-aggregated source, so all balls in play are combined.")

    # On-demand per-pitch breakdown with All Pitches (Baseline) row & Strike% vs. Count Avg inside selected count
    if pitch_breakdown_df is not None and not pitch_breakdown_df.empty:
        st.markdown(f"**Pitch-Type Breakdown Inside `{count_label or row.get('TileID', '')}` (with All Pitches Strike% Baseline)**")
        dv_c, _ = st.columns([3.0, 1.0])
        with dv_c:
            drill_view = render_view_switcher(TAB2_DRILL_VIEWS, key="cb_drill_tbl_view")
        use_d = bool(use_bench_diff and bench_pitch_breakdown_df is not None and not bench_pitch_breakdown_df.empty)
        d_tbl, d_styled, _ = build_pitch_story_table(
            by_pitch_df=pitch_breakdown_df,
            view_name=drill_view,
            bench_by_pitch_df=bench_pitch_breakdown_df if use_d else None,
            show_diff=use_d,
            count_str=count_label if (count_label in ALL_COUNTS) else None,
            overall_baseline=row.to_dict(),
            bench_overall=None,
            include_baseline_row=True,
        )
        st.dataframe(
            d_styled,
            width="stretch",
            hide_index=True,
            column_config=build_pitch_table_column_config(d_tbl.columns, show_diff=use_d),
        )


def _render_count_filter_pills(options: list[str], key: str) -> str:
    """Render single-select wrapping Count Filter pills so all 7 options fit cleanly on mobile and desktop."""
    if hasattr(st, "pills"):
        kwargs: dict[str, Any] = {
            "options": options,
            "selection_mode": "single",
            "default": options[0],
            "key": key,
        }
        try:
            params = inspect.signature(st.pills).parameters
            if "wrap" in params:
                kwargs["wrap"] = True
            if "required" in params:
                kwargs["required"] = True
        except (TypeError, ValueError):
            pass
        val = st.pills("Count Filter", **kwargs)
        return val if val in options else options[0]
    val = st.radio("Count Filter", options=options, index=0, horizontal=True, key=key)
    return val if val in options else options[0]


def _render_compare_pitchers_section(
    df: pd.DataFrame,
    team_df: pd.DataFrame | None,
    entity_label: str,
    scope_mode: str,
    is_full_league: bool,
    league_bundle: dict,
    bench_bundle: dict,
    hero_metric: str,
    use_bench_diff: bool,
    bench_label: str,
    count_pill: str,
    pitch_filter: str,
    batter_hand: str,
    runners: str,
    staff_role_filter: str | None,
    staff_hand_filter: str | None,
    start_dt: str | None,
    end_dt: str | None,
) -> None:
    """Render side-by-side 2-to-4 pitcher 12-count comparison (loaded staff + cached MLB pitcher loader)."""
    if not start_dt or not end_dt:
        start_dt, end_dt = "2026-03-20", "2026-10-05"

    option_meta: dict[str, dict[str, Any]] = {}
    default_labels: list[str] = []

    # 1) Loaded team staff pitchers (zero extra downloads)
    if team_df is not None and not team_df.empty and "pitcher" in team_df.columns:
        vc_arms = team_df.groupby(["pitcher", "pitcher_name"], observed=True).size().sort_values(ascending=False)
        for (pid, pname), cnt_p in vc_arms.items():
            sub_a = team_df[team_df["pitcher"] == pid]
            role_m = str(sub_a["role_code"].mode().iloc[0]) if ("role_code" in sub_a.columns and not sub_a["role_code"].mode().empty) else "RP"
            hand_m = str(sub_a["p_throws"].mode().iloc[0]) if ("p_throws" in sub_a.columns and not sub_a["p_throws"].mode().empty) else "R"
            lbl = f"{pname} [Loaded Staff • {role_m}, {hand_m}HP • {int(cnt_p):,}p]"
            option_meta[lbl] = {
                "source": "team_df",
                "mlbam_id": int(pid),
                "name": str(pname),
                "short_name": _compact_player_label(str(pname)),
                "meta": f"Staff • {role_m}, {hand_m}HP",
            }
            if len(default_labels) < 3:
                default_labels.append(lbl)
    elif scope_mode == "Individual Pitcher" and df is not None and not df.empty:
        pid_0 = int(df["pitcher"].iloc[0]) if "pitcher" in df.columns else None
        lbl_0 = f"{entity_label} [Loaded • {len(df):,}p]"
        option_meta[lbl_0] = {
            "source": "active_df",
            "mlbam_id": pid_0,
            "name": entity_label,
            "short_name": _compact_player_label(entity_label),
            "meta": "Loaded Pitcher",
        }
        default_labels.append(lbl_0)

    # 2) Any MLB pitcher from league Parquet catalog + presets (cached with max_entries=5)
    catalog = build_mlb_pitcher_catalog(league_bundle)
    loaded_ids = {m["mlbam_id"] for m in option_meta.values() if m.get("mlbam_id") is not None}
    for item in catalog:
        if item["mlbam_id"] is not None and item["mlbam_id"] in loaded_ids:
            continue
        lbl = item["option_label"]
        if lbl in option_meta:
            continue
        option_meta[lbl] = {
            "source": "mlb_loader",
            "mlbam_id": item["mlbam_id"],
            "name": item["name"],
            "first_name": item["first_name"],
            "last_name": item["last_name"],
            "short_name": _compact_player_label(item["name"]),
            "meta": f"{item['team']} • {item['role']}, {item['throws']}HP",
        }
        if len(default_labels) < 2:
            default_labels.append(lbl)

    all_opts = list(option_meta.keys())
    selected_opts = st.multiselect(
        "Compare Pitchers (pick 2 to 4 — loaded staff arms are instant; MLB picks cache up to 5 arms):",
        options=all_opts,
        default=default_labels[: min(3 if team_df is not None else 2, len(default_labels))],
        max_selections=4,
        key="cb_cmp_pitchers",
    )

    extra_entry = None
    with st.expander("➕ Look Up Any Other MLB Pitcher (Optional)", expanded=False):
        lc1, lc2, lc3 = st.columns([1.2, 1.2, 0.8])
        ext_first = lc1.text_input("First Name", value="", key="cb_cmp_ext_first")
        ext_last = lc2.text_input("Last Name", value="", key="cb_cmp_ext_last")
        use_ext = lc3.checkbox("Include", value=False, key="cb_cmp_ext_use")
        if use_ext and ext_first.strip() and ext_last.strip():
            ext_name = f"{ext_first.strip().title()} {ext_last.strip().title()}"
            extra_entry = {
                "source": "mlb_lookup",
                "mlbam_id": None,
                "name": ext_name,
                "first_name": ext_first.strip().lower(),
                "last_name": ext_last.strip().lower(),
                "short_name": _compact_player_label(ext_name),
                "meta": "MLB Lookup",
            }

    chosen_metas = [option_meta[k] for k in selected_opts]
    if extra_entry is not None and len(chosen_metas) < 4:
        chosen_metas.append(extra_entry)

    if len(chosen_metas) < 2:
        st.info("Select **2 to 4 pitchers** above to compare their 12-count grids side-by-side.")
        return

    pitcher_entries: list[dict[str, Any]] = []
    for meta in chosen_metas:
        src = meta["source"]
        if src == "team_df" and team_df is not None:
            p_df = team_df[team_df["pitcher"] == meta["mlbam_id"]]
        elif src == "active_df":
            p_df = df
        else:
            p_df = load_pitcher_data(
                meta["last_name"].lower(),
                meta["first_name"].lower(),
                start_dt,
                end_dt,
                known_id=meta.get("mlbam_id"),
            )
            if p_df is None or p_df.empty:
                st.warning(f"No Statcast pitches found for **{meta['name']}** in `{start_dt}` → `{end_dt}`.")
                continue
        pitcher_entries.append({
            "label": meta["name"],
            "short_name": meta["short_name"],
            "meta": meta["meta"],
            "df": p_df,
        })

    if len(pitcher_entries) < 2:
        st.warning("Need at least 2 pitchers with Statcast data in this Data Window to render the side-by-side comparison.")
        return

    panels, cmp_tbl_raw = build_multi_pitcher_count_tiles(
        pitcher_entries=pitcher_entries,
        bench_bundle=bench_bundle,
        batter_hand=batter_hand,
        runners=runners,
        count_pill=count_pill,
        pitch_filter=pitch_filter,
        staff_role_filter=staff_role_filter,
        staff_hand_filter=staff_hand_filter,
        compare_enabled=use_bench_diff,
    )
    cmp_html = render_multi_pitcher_comparison_html(
        panels=panels,
        hero_metric=hero_metric,
        use_bench_diff=use_bench_diff,
        bench_label=bench_label,
    )
    st.markdown(cmp_html, unsafe_allow_html=True)

    # Companion 12-count side-by-side comparison table
    spec = _get_spec(hero_metric)
    m_key = spec["key"]
    higher_is_better = bool(spec["higher_is_better"])
    tbl_rows = []
    for _, r in cmp_tbl_raw.iterrows():
        cnt_lbl = str(r["Count"])
        out_r: dict[str, Any] = {"Count": cnt_lbl}
        candidates: list[tuple[str, float, bool]] = []
        for p_info in panels:
            p_col = p_info["short_name"]
            st_dict = r.get(p_col, {}) or {}
            p_n = _safe_int(st_dict.get("Pitches"))
            bip_n = _safe_int(st_dict.get("BIP"))
            v = _get_metric_val(st_dict, m_key)
            low_s = is_low_sample_tile(p_n, bip_n, hero_metric) if p_n > 0 else True
            val_txt = _fmt_hero_val(v, spec["kind"]) if p_n > 0 else "---"
            if low_s and val_txt != "---":
                val_txt += "*"
            st_str = fmt_pct(st_dict.get("Strike%")) if p_n > 0 else "---"
            out_r[p_col] = f"{val_txt} (Str {st_str}, n={p_n:,})" if p_n > 0 else "---"
            if not np.isnan(v) and p_n > 0:
                candidates.append((p_col, v, low_s))
        b_dict = r.get("_bench", {}) or {}
        if use_bench_diff and b_dict:
            out_r[bench_label] = f"{_fmt_hero_val(_get_metric_val(b_dict, m_key), spec['kind'])} (Str {fmt_pct(b_dict.get('Strike%'))})"
        qual_cands = [c for c in candidates if not c[2]]
        pool = qual_cands if qual_cands else candidates
        if pool:
            best_c = max(pool, key=lambda x: x[1]) if higher_is_better else min(pool, key=lambda x: x[1])
            out_r["Best in Count"] = best_c[0]
        else:
            out_r["Best in Count"] = "---"
        tbl_rows.append(out_r)

    st.markdown(f"**12-Count Side-by-Side Table — {_metric_display_label(hero_metric)} & Overall Strike%**")
    st.dataframe(pd.DataFrame(tbl_rows), width="stretch", hide_index=True)
    st.caption(STAT_TOOLTIP_CUE)


def render_command_board_tab(
    df: pd.DataFrame,
    entity_label: str,
    season_label: str,
    scope_mode: str,
    is_full_league: bool,
    pitch_list: list[str],
    league_bundle: dict,
    bench_bundle: dict,
    compare_enabled: bool,
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
    team_df: pd.DataFrame | None = None,
    start_dt: str | None = None,
    end_dt: str | None = None,
) -> None:
    st.subheader(f"🟩 Command Center — {entity_label} ({season_label})")
    st.caption("Finviz-style dark-mode heat wall starting with **12-count totals (`0-0` → `3-2`)**, **BA default grading**, and explicit **Overall Strike% vs. MLB Avg**.")
    st.markdown(_command_board_css(), unsafe_allow_html=True)

    bench_label = bench_bundle.get("bench_label", "MLB Avg")

    # --- Top Control Strip: Row 1 ---
    r1c1, r1c2, r1c3, r1c4 = st.columns([1.35, 1.25, 1.10, 1.15])
    lens = r1c1.selectbox(
        "Board Lens",
        COMMAND_LENSES,
        index=0,
        key="cb_lens",
        format_func=lambda x: _LENS_DISPLAY_LABELS.get(x, x),
    )
    hero_metric = r1c2.selectbox(
        "Color / Grade By",
        COMMAND_HERO_METRICS,
        index=0,
        key="cb_hero_metric",
        format_func=_metric_display_label,
        help=col_tip(st.session_state.get("cb_hero_metric", "BA")),
    )
    sort_order = r1c3.selectbox(
        "Sort Order",
        COMMAND_SORT_OPTIONS,
        index=0,
        key="cb_sort_order",
        disabled=(lens == "Compare Pitchers"),
    )

    bench_available = (
        compare_enabled
        and bench_bundle.get("has_data", False)
        and not (lens == "Count × Pitch" and bench_bundle.get("is_self_cmp", False))
    )
    use_bench_diff = r1c4.toggle(
        f"vs. {bench_label}",
        value=True,
        key="cb_show_bench",
        disabled=not bench_available,
        help="Grade green/red tiles and deltas against the active sidebar benchmark (defaults to MLB count average).",
    )
    use_bench_diff = bool(use_bench_diff and bench_available)

    # --- Top Control Strip: Row 2 ---
    count_breakdown = COUNT_BREAKDOWN_OPTIONS[0]
    if lens == "Count × Pitch":
        r2c1, r2c2, r2c3, r2c4 = st.columns([1.95, 1.45, 0.95, 0.90])
        with r2c1:
            count_pill = _render_count_filter_pills(COMMAND_COUNT_PILLS, key="cb_count_pill")
        count_breakdown = r2c2.radio(
            "Breakdown",
            COUNT_BREAKDOWN_OPTIONS,
            index=0,
            horizontal=True,
            key="cb_count_breakdown",
        )
        pitch_filter = r2c3.selectbox("Pitch Filter", _pitch_filter_options(pitch_list), index=0, key="cb_pitch_filter")
        batter_hand = r2c4.selectbox("Batter Hand", ["All", "R", "L"], index=0, key="cb_hand")
        exact_count = "All"
        runners = "Any"
    elif lens == "Compare Pitchers":
        r2c1, r2c2, r2c3, r2c4 = st.columns([2.45, 1.05, 0.80, 0.95])
        with r2c1:
            count_pill = _render_count_filter_pills(COMMAND_COUNT_PILLS, key="cb_count_pill")
        pitch_filter = r2c2.selectbox("Pitch Filter", _pitch_filter_options(pitch_list), index=0, key="cb_pitch_filter")
        batter_hand = r2c3.selectbox("Hand", ["All", "R", "L"], index=0, key="cb_hand")
        runners = r2c4.selectbox("Base State", ["Any", "Bases Empty", "Runners On", "RISP (2nd/3rd)"], index=0, key="cb_bases")
        exact_count = "All"
    else:
        r2c1, r2c2, r2c3, r2c4, r2c5 = st.columns([2.55, 0.82, 1.05, 0.68, 0.95])
        with r2c1:
            count_pill = _render_count_filter_pills(COMMAND_COUNT_PILLS, key="cb_count_pill")
        exact_count = r2c2.selectbox("Exact Count", ["All"] + ALL_COUNTS, index=0, key="cb_exact_count")
        pitch_filter = r2c3.selectbox("Pitch Filter", _pitch_filter_options(pitch_list), index=0, key="cb_pitch_filter")
        batter_hand = r2c4.selectbox("Hand", ["All", "R", "L"], index=0, key="cb_hand")
        runners = r2c5.selectbox("Base State", ["Any", "Bases Empty", "Runners On", "RISP (2nd/3rd)"], index=0, key="cb_bases")

    stat_key_cols = [
        "Overall Strike%", "Strike% vs. Count Avg", "BA (Default)", "xRV/100",
        "xwOBA", "xwOBAcon", "Strike%", "CSW%", "Whiff%", "In-Play%",
        "Take%", "CS%", "Pitches", "BIP", "Best in Count",
    ]
    if lens == "Count × Pitch":
        base_c1, base_c2, base_c3, base_c4 = st.columns([1.1, 1.6, 1.15, 0.85])
        runners = base_c1.selectbox("Base State", ["Any", "Bases Empty", "Runners On", "RISP (2nd/3rd)"], index=0, key="cb_bases")
        row_mode = base_c2.radio("Row Grouping", ["Rows = Pitch Type", "Rows = Count Leverage"], horizontal=True, key=f"cb_row_mode_{lens}")
        with base_c3:
            if st.button("📖 Dugout Stat Translator", key="cb_open_translator"):
                open_dugout_translator_dialog()
        with base_c4:
            render_stat_key_popover(stat_key_cols)
        min_p_players = None
    elif lens == "Compare Pitchers":
        row_mode = "Rows = Pitch Type"
        min_p_players = None
        bc1, bc2 = st.columns([3.8, 0.9])
        bc1.caption("Pick 2 to 4 arms below to compare across all 12 counts using the active **Color / Grade By** metric and **Overall Strike%**.")
        with bc2:
            render_stat_key_popover(stat_key_cols)
    else:
        row_opts = ["Rows = Role", "All Ranked"] if lens == "Players" else ["Rows = MLB Division", "All 30 Ranked"]
        row_c1, row_c2, row_c3 = st.columns([2.0, 1.45, 0.85])
        row_mode = row_c1.radio("Row Grouping", row_opts, horizontal=True, key=f"cb_row_mode_{lens}")
        min_p_players = None
        if lens == "Players":
            def_min = 200 if (is_full_league or scope_mode == "Individual Pitcher") else 25
            max_min = 1000 if (is_full_league or scope_mode == "Individual Pitcher") else 300
            min_p_players = row_c2.slider("Min Pitches (Players)", min_value=10, max_value=max_min, value=def_min, step=15, key="cb_min_p_players")
        else:
            with row_c2:
                if st.button("📖 Dugout Stat Translator", key="cb_open_translator"):
                    open_dugout_translator_dialog()
        with row_c3:
            render_stat_key_popover(stat_key_cols)

    # --- Prominent Overall Strike% vs. MLB Avg Top KPI Strip ---
    active_counts = (
        [exact_count] if (exact_count and exact_count != "All") else COUNT_PILL_TO_COUNTS.get(count_pill, ALL_COUNTS)
    )
    mlb_stats = compute_command_benchmark_summary(
        league_bundle,
        staff_role_filter=staff_role_filter,
        staff_hand_filter=staff_hand_filter,
        batter_hand=batter_hand,
        runners=runners,
        allowed_counts=active_counts,
        pitch_filter=pitch_filter,
    )
    bench_stats = mlb_stats if not bench_bundle.get("is_team_benchmark", False) else compute_command_benchmark_summary(
        bench_bundle,
        staff_role_filter=staff_role_filter,
        staff_hand_filter=staff_hand_filter,
        batter_hand=batter_hand,
        runners=runners,
        allowed_counts=active_counts,
        pitch_filter=pitch_filter,
    )
    if lens != "Compare Pitchers":
        strip_is_mlb = (lens == "30 Teams") or is_full_league
        strip_stats = mlb_stats if strip_is_mlb else compute_command_entity_summary(
            df=df,
            league_bundle=league_bundle,
            is_full_league=is_full_league,
            batter_hand=batter_hand,
            runners=runners,
            allowed_counts=active_counts,
            pitch_filter=pitch_filter,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
        )
        strip_title = "All 30 MLB Teams — League Baseline" if lens == "30 Teams" else entity_label
        strip_html = build_command_kpi_strip_html(
            entity_title=strip_title,
            entity_stats=strip_stats,
            mlb_stats=mlb_stats,
            bench_stats=bench_stats,
            bench_label=bench_label,
            compare_enabled=use_bench_diff,
            is_self_cmp=(strip_is_mlb and not bench_bundle.get("is_team_benchmark", False)) or bench_bundle.get("is_self_cmp", False),
        )
        if strip_html:
            st.markdown(strip_html, unsafe_allow_html=True)

    # --- Compare Pitchers Lens ---
    if lens == "Compare Pitchers":
        _render_compare_pitchers_section(
            df=df,
            team_df=team_df,
            entity_label=entity_label,
            scope_mode=scope_mode,
            is_full_league=is_full_league,
            league_bundle=league_bundle,
            bench_bundle=bench_bundle,
            hero_metric=hero_metric,
            use_bench_diff=use_bench_diff,
            bench_label=bench_label,
            count_pill=count_pill,
            pitch_filter=pitch_filter,
            batter_hand=batter_hand,
            runners=runners,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            start_dt=start_dt,
            end_dt=end_dt,
        )
        return

    # --- Build Normalized Tiles for Active Lens ---
    if lens == "Count × Pitch":
        if count_breakdown == "All Pitches (Count Totals)":
            tiles_df, notes = build_count_totals_tiles(
                df=df,
                league_bundle=league_bundle,
                bench_bundle=bench_bundle,
                is_full_league=is_full_league,
                batter_hand=batter_hand,
                runners=runners,
                count_pill=count_pill,
                pitch_filter=pitch_filter,
                row_mode=row_mode,
                staff_role_filter=staff_role_filter,
                staff_hand_filter=staff_hand_filter,
                compare_enabled=use_bench_diff,
            )
        else:
            tiles_df, notes = build_count_pitch_tiles(
                df=df,
                league_bundle=league_bundle,
                bench_bundle=bench_bundle,
                is_full_league=is_full_league,
                batter_hand=batter_hand,
                runners=runners,
                count_pill=count_pill,
                pitch_filter=pitch_filter,
                row_mode=row_mode,
                staff_role_filter=staff_role_filter,
                staff_hand_filter=staff_hand_filter,
                compare_enabled=use_bench_diff,
                include_baseline_row=True,
            )
    elif lens == "Players":
        tiles_df, notes = build_players_tiles(
            df=df,
            league_bundle=league_bundle,
            bench_bundle=bench_bundle,
            scope_mode=scope_mode,
            is_full_league=is_full_league,
            batter_hand=batter_hand,
            runners=runners,
            count_pill=count_pill,
            exact_count=exact_count,
            pitch_filter=pitch_filter,
            row_mode=row_mode,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            compare_enabled=use_bench_diff,
            min_pitches=min_p_players,
        )
    else:
        tiles_df, notes = build_teams_tiles(
            df=df,
            league_bundle=league_bundle,
            bench_bundle=bench_bundle,
            batter_hand=batter_hand,
            runners=runners,
            count_pill=count_pill,
            exact_count=exact_count,
            pitch_filter=pitch_filter,
            row_mode=row_mode,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            compare_enabled=use_bench_diff,
        )

    for note in notes:
        st.caption(f"ℹ️ {note}")

    if tiles_df.empty:
        st.info("No tiles matched those filters. Try widening the Count Filter, Pitch Filter, or Min Pitches slider.")
        return

    tiles_sorted = sort_command_tiles(tiles_df, sort_order=sort_order, hero_metric=hero_metric, lens=lens)
    tile_ids = tiles_sorted["TileID"].astype(str).tolist()

    if st.session_state.get("cb_drill_tile") not in tile_ids:
        st.session_state["cb_drill_tile"] = tile_ids[0]

    wall_html = render_command_board_html(
        tiles_df=tiles_sorted,
        lens=lens,
        row_mode=row_mode,
        hero_metric=hero_metric,
        sort_order=sort_order,
        use_bench_diff=use_bench_diff,
        bench_label=bench_label,
        selected_tile_id=st.session_state.get("cb_drill_tile"),
        count_breakdown=count_breakdown,
    )
    st.markdown(wall_html, unsafe_allow_html=True)

    bar_fig = build_ranked_bar_figure(
        tiles_df=tiles_sorted,
        hero_metric=hero_metric,
        use_bench_diff=use_bench_diff,
        bench_label=bench_label,
    )
    chart_event = st.plotly_chart(
        bar_fig,
        width="stretch",
        on_select="rerun",
        selection_mode="points",
        config={"displayModeBar": False},
        key="cb_ranked_bar_chart",
    )

    clicked_id = None
    if chart_event is not None:
        sel_obj = chart_event.get("selection") if isinstance(chart_event, dict) else getattr(chart_event, "selection", None)
        if sel_obj:
            pts = sel_obj.get("points") if isinstance(sel_obj, dict) else getattr(sel_obj, "points", None)
            if pts:
                pt0 = pts[0]
                cd = pt0.get("customdata") if isinstance(pt0, dict) else None
                if cd and len(cd) > 0 and str(cd[0]) in tile_ids:
                    clicked_id = str(cd[0])
                elif isinstance(pt0, dict) and str(pt0.get("y", "")) in tile_ids:
                    clicked_id = str(pt0["y"])

    if clicked_id and clicked_id != st.session_state.get("_cb_last_chart_click"):
        st.session_state["_cb_last_chart_click"] = clicked_id
        st.session_state["cb_drill_tile"] = clicked_id
    elif not clicked_id:
        st.session_state["_cb_last_chart_click"] = None

    selected_id = st.selectbox(
        "Inspect Tile (click any bar above or choose here):",
        tile_ids,
        key="cb_drill_tile",
    )
    sel_row = tiles_sorted[tiles_sorted["TileID"] == selected_id].iloc[0]

    # When inspecting a count tile in All Pitches mode, attach per-pitch breakdown + benchmark for Strike% vs. Count Avg
    drill_pitch_df = None
    drill_bench_df = None
    if lens == "Count × Pitch" and count_breakdown == "All Pitches (Count Totals)":
        all_cp = _build_count_pitch_source_stats(
            df=df,
            seq_df=league_bundle.get("sequencing", pd.DataFrame()),
            co_df=league_bundle.get("count_outcomes", pd.DataFrame()),
            is_full_league=is_full_league,
            batter_hand=batter_hand,
            runners=runners,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            group_by_leverage=(row_mode == "Rows = Count Leverage"),
        )
        if not all_cp.empty:
            drill_pitch_df = all_cp[all_cp["CountBucket"] == selected_id].copy()
        if use_bench_diff and bench_bundle.get("has_data", False):
            all_b_cp = _build_count_pitch_source_stats(
                df=pd.DataFrame(),
                seq_df=bench_bundle.get("sequencing", pd.DataFrame()),
                co_df=bench_bundle.get("count_outcomes", pd.DataFrame()),
                is_full_league=True,
                batter_hand=batter_hand,
                runners=runners,
                staff_role_filter=staff_role_filter,
                staff_hand_filter=staff_hand_filter,
                group_by_leverage=(row_mode == "Rows = Count Leverage"),
            )
            if not all_b_cp.empty:
                drill_bench_df = all_b_cp[all_b_cp["CountBucket"] == selected_id].copy()

    _render_drill_down_card(
        row=sel_row,
        hero_metric=hero_metric,
        use_bench_diff=use_bench_diff,
        bench_label=bench_label,
        pitch_breakdown_df=drill_pitch_df,
        bench_pitch_breakdown_df=drill_bench_df,
        count_label=selected_id if (lens == "Count × Pitch" and count_breakdown == "All Pitches (Count Totals)") else None,
    )
