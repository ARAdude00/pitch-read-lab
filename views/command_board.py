"""Tab 6: Finviz-style dark-mode interactive Command Board heat-tile wall & ranked bar strip."""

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
    CANONICAL_PITCH_COLS,
    COUNT_LEVERAGE_ROWS,
    COUNT_PILL_TO_COUNTS,
    MLB_DIVISIONS,
    PITCH_SHORT_CODES,
    PITCH_TILE_LABELS,
    TEAM_TO_DIVISION,
    apply_base_filter,
    count_group,
    filter_df_by_role_and_hand,
    fmt_avg,
    fmt_num,
    fmt_pct,
    fmt_signed,
    pitch_family,
)
from src.glossary import (
    col_tip,
    open_dugout_translator_dialog,
    render_stat_key_popover,
)
from src.metrics import (
    _compute_seq_row_metrics,
    compute_pitch_filter_usage_from_pc,
    filter_league_df,
    reaggregate_count_outcomes,
    reaggregate_leaderboard_table,
    summarize_pitch_group,
)
from src.outcome_story import (
    LOW_SAMPLE_BIP,
    LOW_SAMPLE_PITCHES,
    build_outcome_story_figure,
)

COMMAND_LENSES = ["Count × Pitch", "Players", "30 Teams"]

COMMAND_HERO_METRICS = [
    "xRV / 100",
    "RV / 100",
    "BA",
    "xwOBAcon",
    "Whiff/Swing%",
    "CSW%",
    "In-Play%",
    "Swing%",
    "Strike%",
    "Avg EV",
    "Usage %",
]

COMMAND_SORT_OPTIONS = ["Best → Worst", "Usage %", "Volume (n)", "Count Order"]

COMMAND_COUNT_PILLS = ["All", "0-0", "Ahead", "Even", "Behind", "2-Strike", "3-Ball"]

PITCH_FILTER_GROUPS = ["All Pitches", "Fastballs", "Breaking", "Offspeed"]

# Metric metadata: (source_key, fmt_kind, higher_is_better, default_center, span, needs_bip)
COMMAND_METRIC_SPECS: dict[str, dict[str, Any]] = {
    "xRV / 100": {
        "key": "xRV/100", "kind": "rv", "higher_is_better": True,
        "center": 0.0, "span": 2.5, "diff_span": 2.5, "needs_bip": False,
    },
    "RV / 100": {
        "key": "RV/100", "kind": "rv", "higher_is_better": True,
        "center": 0.0, "span": 2.5, "diff_span": 2.5, "needs_bip": False,
    },
    "BA": {
        "key": "BA", "kind": "avg", "higher_is_better": False,
        "center": 0.243, "span": 0.075, "diff_span": 0.065, "needs_bip": True,
    },
    "xwOBAcon": {
        "key": "xwOBAcon", "kind": "avg", "higher_is_better": False,
        "center": 0.365, "span": 0.080, "diff_span": 0.065, "needs_bip": True,
    },
    "Whiff/Swing%": {
        "key": "Whiff/Swing%", "kind": "pct", "higher_is_better": True,
        "center": 0.245, "span": 0.120, "diff_span": 0.100, "needs_bip": False,
    },
    "CSW%": {
        "key": "CSW%", "kind": "pct", "higher_is_better": True,
        "center": 0.280, "span": 0.080, "diff_span": 0.070, "needs_bip": False,
    },
    "In-Play%": {
        "key": "In-Play%", "kind": "pct", "higher_is_better": False,
        "center": 0.175, "span": 0.080, "diff_span": 0.070, "needs_bip": False,
    },
    "Swing%": {
        "key": "Swing%", "kind": "pct", "higher_is_better": True,
        "center": 0.470, "span": 0.160, "diff_span": 0.100, "needs_bip": False,
    },
    "Strike%": {
        "key": "Strike%", "kind": "pct", "higher_is_better": True,
        "center": 0.640, "span": 0.080, "diff_span": 0.070, "needs_bip": False,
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

_LOW_SAMPLE_METRICS = {"BA", "xwOBAcon", "Avg EV"}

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


def is_low_sample_tile(pitches: int, bip: int, hero_metric: str) -> bool:
    """Return True if a tile fails small-sample thresholds for the active Hero Metric."""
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

    spec = COMMAND_METRIC_SPECS[hero_metric]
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
        txt = f"{diff * 100.0:+.1f}"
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
    """Compute unified per-(count_bucket, pitch_name) stats table with true count-level Usage% and #1 pitch flag."""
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
            if use_seq:
                st_d = _compute_seq_row_metrics(g_row)
            else:
                st_d = reaggregate_count_outcomes(pd.DataFrame([g_row.to_dict()]))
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
            st_d = summarize_pitch_group(grp)
            tot_b = float(bucket_totals.get(bkt, p_n))
            st_d["CountBucket"] = str(bkt)
            st_d["Pitch Type"] = str(p_name)
            st_d["Usage%"] = (p_n / tot_b * 100.0) if tot_b > 0 else 0.0
            st_d["BucketTotal"] = int(tot_b)
            rows.append(st_d)
        out = pd.DataFrame(rows)

    if out.empty:
        return out

    # Flag #1 primary pitch inside every count / leverage bucket
    idx_top = out.groupby("CountBucket")["Usage%"].idxmax()
    out["IsPrimaryInCount"] = False
    out.loc[idx_top, "IsPrimaryInCount"] = True
    return out


def _attach_bench_cols(
    tiles: pd.DataFrame,
    bench_df: pd.DataFrame,
    join_keys: list[str],
) -> pd.DataFrame:
    if tiles.empty or bench_df is None or bench_df.empty:
        return tiles
    bench_cols = [
        "xRV/100", "RV/100", "BA", "xwOBAcon", "Whiff/Swing%", "CSW%",
        "In-Play%", "Swing%", "Strike%", "Avg_EV", "Usage%",
    ]
    keep = join_keys + [c for c in bench_cols if c in bench_df.columns]
    b_sub = bench_df[keep].copy()
    rename_map = {c: f"_bench_{c}" for c in keep if c not in join_keys}
    b_sub = b_sub.rename(columns=rename_map)
    return tiles.merge(b_sub, on=join_keys, how="left")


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
) -> tuple[pd.DataFrame, list[str]]:
    """Build normalized Command Board tiles for the Count x Pitch lens."""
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

    # Attach aligned benchmark stats (MLB Avg or Specific MLB Team) before filtering
    show_bench = (
        compare_enabled
        and bench_bundle.get("has_data", False)
        and not bench_bundle.get("is_self_cmp", False)
    )
    if show_bench:
        b_seq = bench_bundle.get("sequencing", pd.DataFrame())
        b_co = bench_bundle.get("count_outcomes", pd.DataFrame())
        b_stats = _build_count_pitch_source_stats(
            df=pd.DataFrame(),
            seq_df=b_seq,
            co_df=b_co,
            is_full_league=True,
            batter_hand=batter_hand,
            runners=runners,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            group_by_leverage=group_by_lev,
        )
        stats_df = _attach_bench_cols(stats_df, b_stats, ["CountBucket", "Pitch Type"])

    # Apply Count Pill filter (in leverage mode, keep buckets overlapping active counts)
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

    # Apply Pitch Filter
    stats_df = stats_df[stats_df["Pitch Type"].map(lambda p: _matches_pitch_filter(p, pitch_filter))].copy()
    if stats_df.empty:
        return pd.DataFrame(), notes

    # Keep pitch types meaningful enough to render cleanly (avoid single-pitch / <0.4% league noise rows)
    if pitch_filter == "All Pitches":
        p_tot = stats_df.groupby("Pitch Type")["Pitches"].sum()
        min_p_row = max(50, int(p_tot.sum() * 0.004)) if is_full_league else max(5, int(p_tot.sum() * 0.008))
        keep_p = p_tot[p_tot >= min_p_row].index.tolist()
        if keep_p:
            stats_df = stats_df[stats_df["Pitch Type"].isin(keep_p)].copy()

    pitch_totals = stats_df.groupby("Pitch Type")["Pitches"].sum().sort_values(ascending=False)
    pitch_rank = {p: i for i, p in enumerate(pitch_totals.index)}

    out = stats_df.copy()
    out["TileID"] = out["Pitch Type"].astype(str) + " | " + out["CountBucket"].astype(str)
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
    row = agg.iloc[0].to_dict()
    return {
        k: _safe_float(row.get(k))
        for k in (
            "xRV/100", "RV/100", "BA", "xwOBAcon", "Whiff/Swing%",
            "CSW%", "In-Play%", "Swing%", "Strike%", "Avg_EV",
        )
    }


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
    """Build normalized Command Board tiles for the Players lens (Team roster or MLB qualified pitchers)."""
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
            pg = summarize_pitch_group(target_grp)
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
                u_vals = out.apply(lambda r: compute_pitch_filter_usage_from_pc(r, pitch_filter)[0], axis=1)
                out["Usage%"] = u_vals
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
            if max_tiles and len(out) > max_tiles:
                out = out.sort_values("Pitches", ascending=False).head(max_tiles).copy()
        elif df is not None and not df.empty:
            # Offline fallback directly from pitch-level df
            rows = []
            for pname, p_grp in df.groupby("pitcher_name", observed=True):
                pg = summarize_pitch_group(p_grp)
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
    """Build normalized Command Board tiles for the 30 MLB Teams lens with graceful Parquet fallback."""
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
                filt_n = tot_p
                usage_pct = 100.0
                target_grp = t_grp

            st_d = reaggregate_count_outcomes(target_grp)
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
    elif df is not None and not df.empty and "pitching_team" in df.columns:
        rows = []
        for team_code, t_grp in df.groupby("pitching_team", observed=True):
            pg = summarize_pitch_group(t_grp)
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


def sort_command_tiles(
    tiles_df: pd.DataFrame,
    sort_order: str,
    hero_metric: str,
    lens: str,
) -> pd.DataFrame:
    """Sort Command Board tiles by Best->Worst (honoring polarity), Usage %, Volume (n), or Count Order."""
    if tiles_df is None or tiles_df.empty:
        return pd.DataFrame()
    work = tiles_df.copy()
    spec = COMMAND_METRIC_SPECS[hero_metric]
    m_key = spec["key"]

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
    """Return (line1_text, line1_dir, line2_text, line2_dir) for tile bottom-right readout."""
    spec = COMMAND_METRIC_SPECS[hero_metric]
    m_key = spec["key"]
    w_val = _safe_float(row.get("Whiff/Swing%"))
    ip_val = _safe_float(row.get("In-Play%"))
    ba_val = _safe_float(row.get("BA"))

    if hero_metric == "Whiff/Swing%":
        l1 = f"IP {ip_val * 100:.0f}%" if not np.isnan(ip_val) else "IP ---"
        l1_d = "down" if (not np.isnan(ip_val) and ip_val > 0.175) else "up"
    else:
        l1 = f"W {w_val * 100:.1f}%" if not np.isnan(w_val) else "W ---"
        l1_d = "up" if (not np.isnan(w_val) and w_val >= 0.245) else "down"

    if use_bench_diff and f"_bench_{m_key}" in row.index and pd.notna(row.get(f"_bench_{m_key}")):
        diff_txt, raw_d = _fmt_short_diff(row.get(m_key), row.get(f"_bench_{m_key}"), spec["kind"])
        l2 = f"Δ{diff_txt}"
        good_dir = raw_d if spec["higher_is_better"] else ("up" if raw_d == "down" else ("down" if raw_d == "up" else "flat"))
        return l1, l1_d, l2, good_dir

    if hero_metric == "BA":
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
    spec = COMMAND_METRIC_SPECS[hero_metric]
    m_key = spec["key"]
    low_note = " • <b>* Low sample</b>" if is_low_sample_tile(p_n, bip_n, hero_metric) else ""

    lines = [
        f'<div class="cb-tt-hdr">{title}{low_note}</div>',
        f'<div class="cb-tt-row"><span>Pitches</span><b>{p_n:,}</b><span>Thrown %</span><b>{fmt_num(row.get("Usage%"), "%", 1)}</b></div>',
        f'<div class="cb-tt-row"><span>Take%</span><b>{fmt_pct(row.get("Take%"))}</b><span>CS%</span><b>{fmt_pct(row.get("CS%"))}</b></div>',
        f'<div class="cb-tt-row"><span>Swing%</span><b>{fmt_pct(row.get("Swing%"))}</b><span>Whiff/Swing%</span><b>{fmt_pct(row.get("Whiff/Swing%"))}</b></div>',
        f'<div class="cb-tt-row"><span>In-Play%</span><b>{fmt_pct(row.get("In-Play%"))}</b><span>CSW%</span><b>{fmt_pct(row.get("CSW%"))}</b></div>',
        f'<div class="cb-tt-row"><span>BA</span><b>{fmt_avg(row.get("BA"))}</b><span>xwOBAcon</span><b>{fmt_avg(row.get("xwOBAcon"))}</b></div>',
        f'<div class="cb-tt-row"><span>Avg EV</span><b>{fmt_num(row.get("Avg_EV"), " mph", 1)}</b><span>BIP</span><b>{bip_n:,}</b></div>',
        f'<div class="cb-tt-row"><span>RV/100</span><b>{fmt_signed(row.get("RV/100"), "", 2)}</b><span>xRV/100</span><b>{fmt_signed(row.get("xRV/100"), "", 2)}</b></div>',
    ]
    if use_bench_diff and f"_bench_{m_key}" in row.index and pd.notna(row.get(f"_bench_{m_key}")):
        diff_txt, _ = _fmt_short_diff(row.get(m_key), row.get(f"_bench_{m_key}"), spec["kind"])
        b_fmt = _fmt_hero_val(row.get(f"_bench_{m_key}"), spec["kind"])
        lines.append(
            f'<div class="cb-tt-bench">vs. {html.escape(bench_label)}: <b>{html.escape(diff_txt)}</b> (bench {html.escape(b_fmt)})</div>'
        )
    return "".join(lines)


def _command_board_css() -> str:
    # Keep lines flush-left (zero 4-space indentation) to avoid Markdown code-block parsing in Streamlit!
    return (
        "<style>"
        ".cb-wall{background:#161922;border:1px solid #262b38;border-radius:8px;padding:7px;font-family:Inter,system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums;color:#f1f5f9;margin-top:4px;margin-bottom:8px;overflow:visible;}"
        ".cb-row{display:flex;align-items:stretch;gap:4px;margin-bottom:4px;}"
        ".cb-row:last-child{margin-bottom:0;}"
        ".cb-sec{width:20px;min-width:20px;background:#1e2330;border:1px solid #262b38;border-radius:4px;display:flex;align-items:center;justify-content:center;writing-mode:vertical-rl;transform:rotate(180deg);font-size:9.5px;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:#cbd5e1;padding:3px 1px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}"
        ".cb-grid{flex:1;min-width:0;display:grid;gap:3px;}"
        ".cb-grid-12{grid-template-columns:repeat(12,minmax(0,1fr));}"
        ".cb-grid-5{grid-template-columns:repeat(5,minmax(0,1fr));}"
        ".cb-grid-card{grid-template-columns:repeat(auto-fill,minmax(126px,1fr));}"
        ".cb-tile{position:relative;border-radius:4px;border:1px solid #262b38;padding:4px 4px;min-height:66px;display:flex;flex-direction:column;justify-content:space-between;cursor:default;transition:transform 0.08s ease,box-shadow 0.08s ease;overflow:visible;}"
        ".cb-tile:hover{z-index:30;box-shadow:0 0 0 1px #f8fafc;}"
        ".cb-tile.cb-sel{box-shadow:0 0 0 2px #facc15;}"
        ".cb-top{display:flex;justify-content:space-between;align-items:flex-start;gap:2px;line-height:1.05;}"
        ".cb-lbl{font-size:9.2px;font-weight:700;color:#e2e8f0;letter-spacing:0.01em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%;}"
        ".cb-hero{font-size:13.5px;font-weight:800;color:#ffffff;line-height:1.08;margin:2px 0 3px 0;white-space:nowrap;letter-spacing:-0.02em;}"
        ".cb-grid-5 .cb-hero,.cb-grid-card .cb-hero{font-size:16.5px;}"
        ".cb-bot{display:flex;justify-content:space-between;align-items:flex-end;gap:2px;font-size:7.1px;letter-spacing:-0.02em;line-height:1.22;color:#e2e8f0;overflow:hidden;}"
        ".cb-grid-5 .cb-bot,.cb-grid-card .cb-bot{font-size:9.2px;letter-spacing:0;}"
        ".cb-bl{display:flex;flex-direction:column;gap:0px;min-width:0;white-space:nowrap;}"
        ".cb-br{display:flex;flex-direction:column;align-items:flex-end;gap:0px;text-align:right;white-space:nowrap;}"
        ".cb-bl > span,.cb-br > span{white-space:nowrap;display:block;}"
        ".cb-badge{display:inline-block;background:#d69e2e;color:#111827;font-size:7.2px;font-weight:800;padding:0px 3px;border-radius:3px;line-height:1.25;letter-spacing:0.01em;white-space:nowrap;flex-shrink:0;}"
        ".cb-up{display:inline;color:#86efac;font-size:6.8px;margin-left:1px;}"
        ".cb-dn{display:inline;color:#fca5a5;font-size:6.8px;margin-left:1px;}"
        ".cb-fl{display:inline;color:#cbd5e1;font-size:6.8px;margin-left:1px;}"
        ".cb-grid-5 .cb-up,.cb-grid-5 .cb-dn,.cb-grid-card .cb-up,.cb-grid-card .cb-dn{font-size:8px;}"
        ".cb-tt{display:none;position:absolute;bottom:calc(100% + 5px);left:50%;transform:translateX(-50%);width:222px;background:#0f131b;border:1px solid #475569;border-radius:6px;padding:6px 7px;color:#f1f5f9;font-size:9.8px;line-height:1.28;box-shadow:0 8px 24px rgba(0,0,0,0.65);z-index:100;pointer-events:none;}"
        ".cb-tile:hover .cb-tt{display:block;}"
        ".cb-tt-below{bottom:auto;top:calc(100% + 5px);}"
        ".cb-tt-left{left:0;transform:none;}"
        ".cb-tt-right{left:auto;right:0;transform:none;}"
        ".cb-tt-hdr{font-weight:800;color:#f8fafc;border-bottom:1px solid #334155;padding-bottom:2px;margin-bottom:3px;font-size:10.5px;}"
        ".cb-tt-row{display:grid;grid-template-columns:1fr auto 1fr auto;gap:2px 6px;font-variant-numeric:tabular-nums;}"
        ".cb-tt-row span{color:#94a3b8;}"
        ".cb-tt-row b{color:#f8fafc;font-weight:700;text-align:right;}"
        ".cb-tt-bench{margin-top:3px;padding-top:2px;border-top:1px solid #334155;color:#fde68a;font-size:9.5px;}"
        ".cb-legend{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;font-size:10px;color:#94a3b8;padding:4px 2px 0 2px;}"
        ".cb-grad{display:inline-block;width:90px;height:8px;border-radius:3px;background:linear-gradient(90deg,#a6222a 0%,#2d3342 50%,#187e44 100%);vertical-align:middle;margin:0 4px;border:1px solid #384052;}"
        ".cb-drill{background:#161922;border:1px solid #262b38;border-radius:8px;padding:10px 12px;color:#f1f5f9;margin-top:6px;}"
        ".cb-drill-hdr{font-size:13.5px;font-weight:800;color:#f8fafc;margin-bottom:6px;}"
        ".cb-drill-kpis{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:6px;margin-top:6px;}"
        ".cb-kpi{background:#1e2330;border:1px solid #262b38;border-radius:5px;padding:5px 7px;}"
        ".cb-kpi-l{font-size:9.5px;color:#94a3b8;}"
        ".cb-kpi-v{font-size:13.5px;font-weight:800;color:#f8fafc;font-variant-numeric:tabular-nums;}"
        ".cb-kpi-d{font-size:9.5px;color:#cbd5e1;font-variant-numeric:tabular-nums;}"
        "@media (max-width:1180px){.cb-grid-12{grid-template-columns:repeat(6,minmax(0,1fr));}.cb-bot{font-size:8.4px;letter-spacing:0;}.cb-drill-kpis{grid-template-columns:repeat(3,minmax(0,1fr));}}"
        "@media (max-width:639px){.cb-grid-12{grid-template-columns:repeat(3,minmax(0,1fr));}.cb-grid-5{grid-template-columns:repeat(2,minmax(0,1fr));}.cb-grid-card{grid-template-columns:repeat(2,minmax(0,1fr));}.cb-bot{font-size:8.4px;letter-spacing:0;}.cb-drill-kpis{grid-template-columns:repeat(2,minmax(0,1fr));}.cb-hero{font-size:13.5px;}}"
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
) -> str:
    """Build flush-left Finviz dark-mode heat-tile HTML (safe from CommonMark code-block parsing)."""
    if tiles_df.empty:
        return ""
    spec = COMMAND_METRIC_SPECS[hero_metric]
    m_key = spec["key"]

    is_12_grid = (lens == "Count × Pitch") and (row_mode == "Rows = Pitch Type")
    is_5_grid = (lens == "30 Teams") and (row_mode == "Rows = MLB Division")
    grid_cls = "cb-grid cb-grid-12" if is_12_grid else ("cb-grid cb-grid-5" if is_5_grid else "cb-grid cb-grid-card")

    # Group rows in canonical sector order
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
        sec_lbl = html.escape(_short_pitch_label(rg) if (lens == "Count × Pitch" and row_mode == "Rows = Pitch Type") else str(rg))
        wall_parts.append(f'<div class="cb-row"><div class="cb-sec" title="{html.escape(str(rg))}">{sec_lbl}</div><div class="{grid_cls}">')

        for c_idx, (_, row) in enumerate(sub.iterrows()):
            tid = str(row["TileID"])
            p_n = _safe_int(row.get("Pitches"))
            bip_n = _safe_int(row.get("BIP"))
            val = row.get(m_key)
            b_val = row.get(f"_bench_{m_key}") if f"_bench_{m_key}" in row.index else None
            c_info = compute_finviz_tile_color(
                val=val,
                hero_metric=hero_metric,
                bench_val=b_val,
                use_bench_diff=use_bench_diff,
                pitches=p_n,
                bip=bip_n,
            )
            low_mark = "*" if c_info["is_low_sample"] else ""
            hero_txt = _fmt_hero_val(val, spec["kind"])
            if low_mark and hero_txt != "---":
                hero_txt = f"{hero_txt}*"
            u_val = _safe_float(row.get("Usage%"))
            u_txt = f"U {u_val:.1f}%" if not np.isnan(u_val) else "U ---"
            badge_raw = str(row.get("BadgeText", "") or "")
            badge_html = f'<span class="cb-badge">{html.escape(badge_raw)}</span>' if badge_raw else ""

            l1_txt, l1_dir, l2_txt, l2_dir = _secondary_pair(row, hero_metric, use_bench_diff, bench_label)
            tt_cls = "cb-tt"
            if r_idx == 0:
                tt_cls += " cb-tt-below"
            if c_idx <= 1:
                tt_cls += " cb-tt-left"
            elif c_idx >= max(2, n_cols - 2):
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
        f'<span>Color Scale: Hitter-Fav <span class="cb-grad"></span> Pitcher-Fav ({html.escape(hero_metric)} • {polarity_note} • {center_lbl})</span>'
        f'<span>Amber <span class="cb-badge">#1</span> = Primary Pitch • Slate <b>*</b> = Low sample (&lt;{LOW_SAMPLE_PITCHES} pitches'
        f'{" or &lt;" + str(LOW_SAMPLE_BIP) + " BIP" if hero_metric in _LOW_SAMPLE_METRICS else ""}) • Hover any tile for full funnel</span>'
        '</div>'
        '</div>'
    )
    return "\n".join(wall_parts)


def build_ranked_bar_figure(
    tiles_df: pd.DataFrame,
    hero_metric: str,
    use_bench_diff: bool = False,
    bench_label: str = "MLB Avg",
) -> go.Figure:
    """Build Finviz-style horizontal diverging bar chart ranking all visible tiles best->worst."""
    spec = COMMAND_METRIC_SPECS[hero_metric]
    m_key = spec["key"]
    higher_is_better = bool(spec["higher_is_better"])
    fig = go.Figure()

    if tiles_df is None or tiles_df.empty:
        fig.update_layout(height=220, paper_bgcolor="#161922", plot_bgcolor="#161922")
        return fig

    work = tiles_df.copy()
    b_col = f"_bench_{m_key}"
    has_bench = use_bench_diff and (b_col in work.columns) and work[b_col].notna().any()

    if has_bench:
        work["_plot_val"] = pd.to_numeric(work[m_key], errors="coerce") - pd.to_numeric(work[b_col], errors="coerce")
        center = 0.0
        span = float(spec["diff_span"])
        x_title = f"{hero_metric} Diff vs. {bench_label} (Right = Pitcher-Favorable)"
    else:
        work["_plot_val"] = pd.to_numeric(work[m_key], errors="coerce")
        center = 0.0 if spec["kind"] == "rv" else float(spec["center"])
        span = float(spec["span"])
        x_title = f"{hero_metric} (Center: {_fmt_hero_val(center, spec['kind'])} • Right = Pitcher-Favorable)"

    work = work.dropna(subset=["_plot_val"]).copy()
    if work.empty:
        fig.update_layout(height=220, paper_bgcolor="#161922", plot_bgcolor="#161922")
        return fig

    # Best->worst ranking (top row = best for pitcher)
    work["_good_score"] = (work["_plot_val"] - center) * (1.0 if higher_is_better else -1.0)
    work = work.sort_values("_good_score", ascending=False).reset_index(drop=True)

    # Cap display neatly if > 60 bars while preserving best & worst extremes
    if len(work) > 60:
        work = pd.concat([work.head(30), work.tail(30)], ignore_index=True)

    colors = []
    texts = []
    for _, r in work.iterrows():
        c_info = compute_finviz_tile_color(
            val=r.get(m_key),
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
) -> None:
    title = html.escape(str(row.get("FullLabel", row.get("TileID", ""))))
    p_n = _safe_int(row.get("Pitches"))
    bip_n = _safe_int(row.get("BIP"))
    spec = COMMAND_METRIC_SPECS[hero_metric]

    # Single-row DataFrame matching outcome_story schema
    story_row = {
        "Pitch Type": str(row.get("TileLabel", row.get("TileID", ""))),
        "Pitches": p_n,
        "CalledStrikes": _safe_int(row.get("CalledStrikes")),
        "Whiffs": _safe_int(row.get("Whiffs")),
        "Fouls": row.get("Fouls"),
        "BIP": bip_n,
        "HardHit_N": row.get("HardHit_N"),
        "Has_HardHit": bool(row.get("Has_HardHit", False)),
        "BallsThrown": row.get("BallsThrown"),
        "Swings": row.get("Swings"),
        "Whiff/Swing%": row.get("Whiff/Swing%"),
        "Whiff%": row.get("Whiff%"),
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

    kpis = [
        ("Pitches", f"{p_n:,}", f"U {fmt_num(row.get('Usage%'), '%', 1)}"),
        ("Take% / CS%", fmt_pct(row.get("Take%")), f"CS% {fmt_pct(row.get('CS%'))}"),
        ("Swing% / Whiff", fmt_pct(row.get("Swing%")), f"W/Sw {fmt_pct(row.get('Whiff/Swing%'))}"),
        ("CSW% / In-Play%", fmt_pct(row.get("CSW%")), f"IP% {fmt_pct(row.get('In-Play%'))}"),
        ("BA / xwOBAcon", fmt_avg(row.get("BA")), f"xwOBAc {fmt_avg(row.get('xwOBAcon'))}"),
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
        diff_txt, _ = _fmt_short_diff(row.get(m_key), row.get(f"_bench_{m_key}"), spec["kind"])
        bench_line = f' • <span style="color:#fde68a;">{html.escape(hero_metric)} vs. {html.escape(bench_label)}: {html.escape(diff_txt)}</span>'

    st.markdown(
        f'<div class="cb-drill">'
        f'<div class="cb-drill-hdr">Drill-Down: {title}{bench_line}</div>'
        f'<div class="cb-drill-kpis">{kpi_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(fig_story, width="stretch", config={"displayModeBar": False}, key="cb_drill_story_chart")
    if degraded:
        st.caption("Note: 95+ mph hard-hit split is unavailable in this pre-aggregated source, so all balls in play are combined.")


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
) -> None:
    st.subheader(f"🟩 Command Board — {entity_label} ({season_label})")
    st.caption("Finviz-style dark-mode heat wall uniting **Counts, Pitch Selection (Usage %), and Outcomes**.")
    st.markdown(_command_board_css(), unsafe_allow_html=True)

    bench_label = bench_bundle.get("bench_label", "MLB Avg")

    # --- Top Control Strip: Row 1 ---
    r1c1, r1c2, r1c3, r1c4 = st.columns([1.35, 1.25, 1.10, 1.20])
    lens = r1c1.selectbox("Board Lens", COMMAND_LENSES, index=0, key="cb_lens")
    hero_metric = r1c2.selectbox(
        "Hero / Color Metric",
        COMMAND_HERO_METRICS,
        index=0,
        key="cb_hero_metric",
        help=col_tip(st.session_state.get("cb_hero_metric", "xRV / 100")),
    )
    sort_order = r1c3.selectbox("Sort Order", COMMAND_SORT_OPTIONS, index=0, key="cb_sort_order")

    bench_available = (
        compare_enabled
        and bench_bundle.get("has_data", False)
        and not (lens == "Count × Pitch" and bench_bundle.get("is_self_cmp", False))
    )
    use_bench_diff = r1c4.toggle(
        f"Show vs. {bench_label}",
        value=False,
        key="cb_show_bench",
        disabled=not bench_available,
        help="Color tiles and show line-2 signed delta vs. the active sidebar benchmark.",
    )
    use_bench_diff = bool(use_bench_diff and bench_available)

    # --- Top Control Strip: Row 2 ---
    stat_key_cols = [
        "xRV / 100", "RV / 100", "BA", "xwOBAcon", "Whiff/Swing%",
        "CSW%", "In-Play%", "Swing%", "Strike%", "Avg EV",
        "Usage %", "Take%", "CS%", "Pitches", "BIP",
        "Weak BIP", "Hard BIP", "Count Leverage", "MLB Division", "Top Pitch",
    ]
    row_opts = (
        ["Rows = Pitch Type", "Rows = Count Leverage"]
        if lens == "Count × Pitch"
        else (["Rows = Role", "All Ranked"] if lens == "Players" else ["Rows = MLB Division", "All 30 Ranked"])
    )
    if lens == "Count × Pitch":
        r2c1, r2c2, r2c3, r2c4 = st.columns([2.85, 1.05, 0.95, 0.90])
        with r2c1:
            count_pill = _render_count_filter_pills(COMMAND_COUNT_PILLS, key="cb_count_pill")
        exact_count = "All"
        pitch_filter = r2c2.selectbox("Pitch Filter", _pitch_filter_options(pitch_list), index=0, key="cb_pitch_filter")
        batter_hand = r2c3.selectbox("Batter Hand", ["All", "R", "L"], index=0, key="cb_hand")
        runners = r2c4.selectbox("Base State", ["Any", "Bases Empty", "Runners On", "RISP (2nd/3rd)"], index=0, key="cb_bases")
    else:
        r2c1, r2c2, r2c3, r2c4, r2c5 = st.columns([2.70, 0.82, 1.05, 0.68, 0.95])
        with r2c1:
            count_pill = _render_count_filter_pills(COMMAND_COUNT_PILLS, key="cb_count_pill")
        exact_count = r2c2.selectbox("Exact Count", ["All"] + ALL_COUNTS, index=0, key="cb_exact_count")
        pitch_filter = r2c3.selectbox("Pitch Filter", _pitch_filter_options(pitch_list), index=0, key="cb_pitch_filter")
        batter_hand = r2c4.selectbox("Hand", ["All", "R", "L"], index=0, key="cb_hand")
        runners = r2c5.selectbox("Base State", ["Any", "Bases Empty", "Runners On", "RISP (2nd/3rd)"], index=0, key="cb_bases")

    row_c1, row_c2, row_c3 = st.columns([2.0, 1.45, 0.85])
    row_mode = row_c1.radio("Row Grouping", row_opts, horizontal=True, key=f"cb_row_mode_{lens}")
    min_p_players = None
    if lens == "Players":
        def_min = 200 if (is_full_league or scope_mode == "Individual Pitcher") else 25
        max_min = 1000 if (is_full_league or scope_mode == "Individual Pitcher") else 300
        min_p_players = row_c2.slider("Min Pitches (Players)", min_value=10, max_value=max_min, value=def_min, step=15, key="cb_min_p_players")
    else:
        with row_c2:
            if st.button("📖 Open Dugout Stat Translator", key="cb_open_translator"):
                open_dugout_translator_dialog()
    with row_c3:
        render_stat_key_popover(stat_key_cols)

    # Build normalized tiles for the active lens
    if lens == "Count × Pitch":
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

    # Keep synchronized selected tile valid
    if st.session_state.get("cb_drill_tile") not in tile_ids:
        st.session_state["cb_drill_tile"] = tile_ids[0]

    # Render Finviz dark-mode heat-tile wall
    wall_html = render_command_board_html(
        tiles_df=tiles_sorted,
        lens=lens,
        row_mode=row_mode,
        hero_metric=hero_metric,
        sort_order=sort_order,
        use_bench_diff=use_bench_diff,
        bench_label=bench_label,
        selected_tile_id=st.session_state.get("cb_drill_tile"),
    )
    st.markdown(wall_html, unsafe_allow_html=True)

    # Companion Ranked Diverging Bar Chart with click selection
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

    # Sync Plotly bar click -> selected drill-down tile (without clobbering manual dropdown changes)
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
    _render_drill_down_card(
        row=sel_row,
        hero_metric=hero_metric,
        use_bench_diff=use_bench_diff,
        bench_label=bench_label,
    )
