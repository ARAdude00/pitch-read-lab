"""Tab 7: 🏟️ Team Stats & Matchups — 30-team league charts & head-to-head dugout matchup suite."""

from __future__ import annotations

import html
import inspect
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.constants import MLB_DIVISIONS, MLB_TEAMS, TEAM_CODE_TO_LABEL, fmt_avg
from src.glossary import STAT_TOOLTIP_CUE, build_column_config, col_tip, render_stat_key_popover
from src.team_stats import (
    ALL_TEAM_CODES,
    METRIC_SPECS_HITTING,
    METRIC_SPECS_PITCHING,
    TEAM_CODE_TO_META,
    build_team_stats_bundle,
    compute_luck_gap_df,
    compute_mlb_percentiles,
    compute_pitch_type_clash,
    generate_dugout_series_brief,
    normalize_mlb_team_abbrev,
    rank_teams_for_metric,
    resolve_split_table,
)

SUB_VIEWS = ["📊 30-Team League Charts", "⚔️ Team Matchup (Pitchers vs. Hitters)"]

PITCHING_BAR_METRICS = [
    "ERA", "xERA", "WHIP", "K%", "BB%", "K-BB%", "K/9", "BB/9", "HR/9",
    "Opp OPS", "Opp BA", "xwOBA", "Avg EV", "Hard-Hit%", "Barrel%", "Sweet-Spot%",
    "Strike%", "CSW%", "Whiff%", "In-Play%", "xRV/100", "RV/100", "RA/G",
]

HITTING_BAR_METRICS = [
    "R/G", "OPS", "BA", "OBP", "SLG", "ISO", "xwOBA", "wOBA", "xSLG",
    "K%", "BB%", "Chase%", "Whiff%", "Avg EV", "Hard-Hit%", "Barrel%", "Sweet-Spot%",
    "HR", "SB",
]

PITCHING_SCATTER_PRESETS = {
    "ERA vs. xERA": ("xERA", "ERA"),
    "CSW% vs. Hard-Hit%": ("CSW%", "Hard-Hit%"),
    "K% vs. BB%": ("BB%", "K%"),
    "Custom X / Y": None,
}

HITTING_SCATTER_PRESETS = {
    "OPS vs. xwOBA": ("xwOBA", "OPS"),
    "Barrel% vs. Whiff%": ("Whiff%", "Barrel%"),
    "Avg EV vs. Hard-Hit%": ("Avg EV", "Hard-Hit%"),
    "Custom X / Y": None,
}

DIVISION_FILTER_OPTIONS = ["All MLB", "AL", "NL"] + list(MLB_DIVISIONS.keys())

MIRRORED_METRICS = [
    ("BA", "Opp BA", "BA", True),
    ("OBP", "Opp OBP", "OBP", True),
    ("SLG", "Opp SLG", "SLG", True),
    ("OPS", "Opp OPS", "OPS", True),
    ("K%", "K%", "K%", False),
    ("BB%", "BB%", "BB%", True),
    ("xwOBA", "xwOBA", "xwOBA", True),
    ("Avg EV", "Avg EV", "Avg EV", True),
    ("Hard-Hit%", "Hard-Hit%", "Hard-Hit%", True),
    ("Barrel%", "Barrel%", "Barrel%", True),
    ("Whiff%", "Whiff%", "Whiff%", False),
]


def _tab7_css() -> str:
    # Strictly flush-left lines (no 4-space indentation) to prevent CommonMark code-block parsing.
    return (
        "<style>"
        "[data-testid='stPills'] div[role='radiogroup'],"
        "[data-testid='stPills'] div[role='group'],"
        "[data-testid='stSegmentedControl'] div[role='radiogroup'],"
        "[data-testid='stButtonGroup'] > div{"
        "flex-wrap:wrap !important;gap:4px !important;row-gap:5px !important;max-width:100% !important;}"
        "[data-testid='stPills'] button,[data-testid='stButtonGroup'] button{"
        "white-space:nowrap !important;font-size:12px !important;padding:3px 9px !important;}"
        ".ts-card{background:#161922;border:1px solid #2d3548;border-radius:9px;padding:12px 14px;color:#f1f5f9;"
        "font-family:Inter,system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums;margin:6px 0 10px 0;min-width:0;}"
        ".ts-hdr-row{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;}"
        ".ts-title{font-size:15px;font-weight:800;color:#ffffff;letter-spacing:-0.01em;}"
        ".ts-sub{font-size:11.5px;color:#94a3b8;}"
        ".ts-badges{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin-bottom:10px;}"
        ".ts-team-box{background:#1e2330;border:1px solid #334155;border-radius:7px;padding:8px 10px;min-width:0;overflow-wrap:break-word;}"
        ".ts-team-box-p{border-left:3px solid #38bdf8;}"
        ".ts-team-box-h{border-left:3px solid #f59e0b;}"
        ".ts-team-name{font-size:13px;font-weight:800;color:#ffffff;}"
        ".ts-badge-pill{display:inline-block;margin-top:3px;background:#0f172a;border:1px solid #475569;color:#e2e8f0;"
        "border-radius:999px;padding:2px 8px;font-size:10.5px;font-weight:700;}"
        ".ts-twins{font-size:11px;color:#cbd5e1;margin-top:4px;line-height:1.3;}"
        ".ts-bullets{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px;}"
        ".ts-bullet{background:#11141c;border:1px solid #262b38;border-radius:6px;padding:7px 10px;font-size:12px;"
        "line-height:1.38;color:#e2e8f0;min-width:0;overflow-wrap:break-word;}"
        ".ts-bullet-tag{font-size:10.5px;font-weight:800;text-transform:uppercase;letter-spacing:0.04em;"
        "color:#93c5fd;margin-bottom:2px;}"
        ".ts-kpi-split{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin:6px 0 10px 0;}"
        ".ts-kpi-panel{background:#161922;border:1px solid #2d3548;border-radius:8px;padding:9px 10px;min-width:0;}"
        ".ts-kpi-panel-p{border-top:3px solid #38bdf8;}"
        ".ts-kpi-panel-h{border-top:3px solid #f59e0b;}"
        ".ts-kpi-hdr{font-size:12px;font-weight:800;color:#f8fafc;margin-bottom:6px;}"
        ".ts-kpi-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:5px;}"
        ".ts-kpi-box{background:#1e2330;border:1px solid #262b38;border-radius:5px;padding:5px 6px;min-width:0;}"
        ".ts-kpi-l{font-size:9.5px;color:#94a3b8;font-weight:600;text-transform:uppercase;}"
        ".ts-kpi-v{font-size:15px;font-weight:800;color:#ffffff;line-height:1.15;}"
        ".ts-kpi-r{font-size:9.5px;color:#7dd3fc;font-weight:700;}"
        ".ts-kpi-r-h{color:#fcd34d;}"
        ".ts-park-banner{background:#1e293b;border:1px solid #334155;border-radius:6px;padding:6px 10px;"
        "font-size:12px;color:#e2e8f0;margin:4px 0 8px 0;overflow-wrap:break-word;}"
        "@media (max-width:900px){.ts-kpi-split{grid-template-columns:1fr;}.ts-bullets{grid-template-columns:1fr;}}"
        "@media (max-width:639px){.ts-badges{grid-template-columns:1fr;}.ts-kpi-grid{grid-template-columns:repeat(2,minmax(0,1fr));}"
        ".ts-title{font-size:14px;}.ts-kpi-v{font-size:14px;}}"
        "</style>"
    )


def _md_inline_to_html(text: str) -> str:
    """Safely escape text and convert simple **bold** and `code` markdown tokens to HTML."""
    esc = html.escape(str(text))
    esc = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", esc)
    esc = re.sub(r"`([^`]+)`", r"<code style='background:#1e293b;padding:0 3px;border-radius:3px;color:#f8fafc;'>\1</code>", esc)
    return esc


def _render_wrapping_pills(
    label: str,
    options: list[str],
    key: str,
    default: str | None = None,
    label_visibility: str = "visible",
) -> str:
    """Render single-select wrapping st.pills safe on 390x844 mobile and 1280px desktop."""
    dflt = default if default in options else options[0]
    if hasattr(st, "pills"):
        kwargs: dict[str, Any] = {
            "options": options,
            "selection_mode": "single",
            "default": dflt,
            "key": key,
            "label_visibility": label_visibility,
        }
        try:
            params = inspect.signature(st.pills).parameters
            if "wrap" in params:
                kwargs["wrap"] = True
            if "required" in params:
                kwargs["required"] = True
        except (TypeError, ValueError):
            pass
        val = st.pills(label, **kwargs)
        return val if val in options else dflt
    val = st.radio(label, options=options, index=options.index(dflt), horizontal=True, key=key, label_visibility=label_visibility)
    return val if val in options else dflt


def _render_compact_segmented(
    label: str,
    options: list[str],
    key: str,
    default: str | None = None,
    label_visibility: str = "visible",
) -> str:
    """Render compact st.segmented_control (2–3 short options) with non-None guard."""
    dflt = default if default in options else options[0]
    if hasattr(st, "segmented_control"):
        kwargs: dict[str, Any] = {
            "options": options,
            "default": dflt,
            "key": key,
            "label_visibility": label_visibility,
        }
        try:
            params = inspect.signature(st.segmented_control).parameters
            if "required" in params:
                kwargs["required"] = True
        except (TypeError, ValueError):
            pass
        val = st.segmented_control(label, **kwargs)
        return val if val in options else dflt
    val = st.radio(label, options=options, index=options.index(dflt), horizontal=True, key=key, label_visibility=label_visibility)
    return val if val in options else dflt


def _fmt_metric_val(val: Any, kind: str) -> str:
    if val is None or pd.isna(val):
        return "---"
    v = float(val)
    if kind == "avg":
        return fmt_avg(v)
    if kind == "era":
        return f"{v:.2f}"
    if kind == "num2":
        return f"{v:.2f}"
    if kind == "num1":
        return f"{v:.1f}"
    if kind == "pct100":
        return f"{v:.1f}%"
    if kind == "rv":
        return f"{v:+.2f}"
    if kind == "int":
        return f"{int(round(v)):,}"
    return f"{v:.2f}"


def _ordinal_rank(val: Any) -> str:
    if val is None or pd.isna(val):
        return "---"
    r = int(round(float(val)))
    if 10 <= (r % 100) <= 20:
        sfx = "th"
    else:
        sfx = {1: "st", 2: "nd", 3: "rd"}.get(r % 10, "th")
    return f"{r}{sfx}"


def _filter_by_division(df: pd.DataFrame, div_filter: str) -> pd.DataFrame:
    if df.empty or div_filter == "All MLB":
        return df
    if div_filter == "AL":
        return df[df["league"] == "AL"]
    if div_filter == "NL":
        return df[df["league"] == "NL"]
    return df[df["division"] == div_filter]


def _build_ranked_bar_fig(
    df: pd.DataFrame,
    metric: str,
    specs: dict[str, dict[str, Any]],
    mlb_avg_val: float | None,
    highlight_codes: list[str],
    side_label: str,
) -> go.Figure:
    spec = specs[metric]
    hib = bool(spec["higher_is_better"])
    kind = spec["kind"]
    work = df.copy()
    work["_v"] = pd.to_numeric(work[metric], errors="coerce")
    work = work.dropna(subset=["_v"]).copy()
    if work.empty:
        fig = go.Figure()
        fig.update_layout(height=240, paper_bgcolor="#161922", plot_bgcolor="#161922", font=dict(color="#e2e8f0"))
        return fig

    work["_rank"] = rank_teams_for_metric(work, metric, hib)
    work = work.sort_values("_v", ascending=(not hib)).reset_index(drop=True)
    y_lbls = [f"#{int(r['_rank'])} {r['team_code']}" for _, r in work.iterrows()]

    hl_set = set(highlight_codes)
    colors = []
    borders = []
    for code in work["team_code"]:
        if code in hl_set:
            colors.append("#f59e0b")
            borders.append("#fef08a")
        else:
            colors.append("#38bdf8" if side_label == "Pitching" else "#22c55e")
            borders.append("#1e293b")

    hover_txts = []
    text_lbls = []
    for _, r in work.iterrows():
        v_str = _fmt_metric_val(r["_v"], kind)
        text_lbls.append(v_str)
        delta_str = ""
        if mlb_avg_val is not None and pd.notna(mlb_avg_val):
            diff = float(r["_v"]) - float(mlb_avg_val)
            d_fmt = _fmt_metric_val(abs(diff), kind).replace("+", "")
            sign = "+" if diff >= 0 else "−"
            delta_str = f"<br>vs. MLB Avg: {sign}{d_fmt}"
        badge = str(r.get("style_badge") or "---")
        hover_txts.append(
            f"<b>{r['team_name']} ({r['team_code']})</b><br>"
            f"MLB Rank: <b>{_ordinal_rank(r['_rank'])}</b><br>"
            f"{metric}: <b>{v_str}</b>{delta_str}<br>"
            f"Style: {badge}"
        )

    fig = go.Figure(
        go.Bar(
            y=y_lbls,
            x=work["_v"],
            orientation="h",
            marker=dict(color=colors, line=dict(color=borders, width=1.1)),
            text=text_lbls,
            textposition="outside",
            textfont=dict(color="#f1f5f9", size=10),
            hovertext=hover_txts,
            hovertemplate="%{hovertext}<extra></extra>",
            cliponaxis=False,
        )
    )

    if mlb_avg_val is not None and pd.notna(mlb_avg_val):
        fig.add_vline(
            x=float(mlb_avg_val),
            line_dash="dash",
            line_color="#ef4444",
            line_width=1.8,
            annotation_text=f"MLB Avg: {_fmt_metric_val(mlb_avg_val, kind)}",
            annotation_position="top",
            annotation_font=dict(color="#fca5a5", size=10.5),
        )

    min_x = float(work["_v"].min())
    max_x = float(work["_v"].max())
    if mlb_avg_val is not None and pd.notna(mlb_avg_val):
        min_x = min(min_x, float(mlb_avg_val))
        max_x = max(max_x, float(mlb_avg_val))
    pad = max((max_x - min_x) * 0.16, 0.01)
    if kind in ("rv",):
        x_rng = [min_x - pad, max_x + pad]
    else:
        x_rng = [max(0.0, min_x - pad * 0.65) if min_x >= 0 else (min_x - pad), max_x + pad]

    dir_note = "Higher = Better" if hib else "Lower = Better"
    fig_h = max(320, min(780, 92 + len(work) * 21))
    fig.update_layout(
        template="plotly_dark",
        height=fig_h,
        paper_bgcolor="#161922",
        plot_bgcolor="#161922",
        font=dict(color="#e2e8f0", family="Inter, system-ui, sans-serif"),
        title=dict(
            text=f"{side_label} Rankings — {metric} ({dir_note} • #1 Best at Top)",
            x=0.0,
            font=dict(size=13.5, color="#f8fafc"),
        ),
        margin=dict(l=12, r=58, t=50, b=40),
        xaxis=dict(
            range=x_rng,
            tickfont=dict(size=10.5, color="#cbd5e1"),
            gridcolor="rgba(148,163,184,0.18)",
            zeroline=(kind == "rv"),
            zerolinecolor="rgba(148,163,184,0.45)",
            fixedrange=True,
        ),
        yaxis=dict(autorange="reversed", tickfont=dict(size=10.5, color="#f1f5f9"), fixedrange=True),
        hoverlabel=dict(bgcolor="#0f131b", bordercolor="#475569", font=dict(color="#f8fafc", size=11)),
        showlegend=False,
    )
    return fig


def _build_quadrant_scatter_fig(
    df: pd.DataFrame,
    x_metric: str,
    y_metric: str,
    specs: dict[str, dict[str, Any]],
    mlb_avg: dict[str, Any],
    highlight_codes: list[str],
    side_label: str,
) -> go.Figure:
    work = df.copy()
    work["_x"] = pd.to_numeric(work.get(x_metric), errors="coerce")
    work["_y"] = pd.to_numeric(work.get(y_metric), errors="coerce")
    work = work.dropna(subset=["_x", "_y"]).copy()
    fig = go.Figure()
    if work.empty:
        fig.update_layout(height=300, paper_bgcolor="#161922", plot_bgcolor="#161922", font=dict(color="#e2e8f0"))
        return fig

    x_spec, y_spec = specs[x_metric], specs[y_metric]
    x_avg = float(mlb_avg[x_metric]) if pd.notna(mlb_avg.get(x_metric)) else float(work["_x"].mean())
    y_avg = float(mlb_avg[y_metric]) if pd.notna(mlb_avg.get(y_metric)) else float(work["_y"].mean())
    hl_set = set(highlight_codes)

    normal = work[~work["team_code"].isin(hl_set)]
    hl = work[work["team_code"].isin(hl_set)]

    def _trace(sub: pd.DataFrame, name: str, color: str, size: int, line_w: float) -> go.Scatter:
        hovers = [
            f"<b>{r['team_name']} ({r['team_code']})</b><br>"
            f"{x_metric}: <b>{_fmt_metric_val(r['_x'], x_spec['kind'])}</b><br>"
            f"{y_metric}: <b>{_fmt_metric_val(r['_y'], y_spec['kind'])}</b><br>"
            f"Style: {r.get('style_badge', '---')}"
            for _, r in sub.iterrows()
        ]
        return go.Scatter(
            x=sub["_x"],
            y=sub["_y"],
            mode="markers+text",
            name=name,
            text=sub["team_code"],
            textposition="top center",
            textfont=dict(size=10 if size < 14 else 11, color="#f8fafc"),
            marker=dict(size=size, color=color, line=dict(color="#0f172a", width=line_w), opacity=0.92),
            hovertext=hovers,
            hovertemplate="%{hovertext}<extra></extra>",
        )

    if not normal.empty:
        fig.add_trace(_trace(normal, "MLB Teams", "#38bdf8" if side_label == "Pitching" else "#22c55e", 11, 1.0))
    if not hl.empty:
        fig.add_trace(_trace(hl, "Highlighted", "#f59e0b", 15, 1.8))

    fig.add_vline(x=x_avg, line_dash="dash", line_color="rgba(239,68,68,0.75)", line_width=1.4)
    fig.add_hline(y=y_avg, line_dash="dash", line_color="rgba(239,68,68,0.75)", line_width=1.4)

    x_dir = "Higher=Better" if x_spec["higher_is_better"] else "Lower=Better"
    y_dir = "Higher=Better" if y_spec["higher_is_better"] else "Lower=Better"
    fig.update_layout(
        template="plotly_dark",
        height=470,
        paper_bgcolor="#161922",
        plot_bgcolor="#11141c",
        font=dict(color="#e2e8f0", family="Inter, system-ui, sans-serif"),
        title=dict(
            text=f"{side_label} Quadrant: {y_metric} vs. {x_metric} (Red Crosshairs = MLB Avg)",
            x=0.0,
            font=dict(size=13.5, color="#f8fafc"),
        ),
        margin=dict(l=22, r=20, t=54, b=50),
        xaxis=dict(
            title=dict(text=f"{x_metric} ({x_dir})", font=dict(size=11.5, color="#cbd5e1")),
            tickfont=dict(size=10.5, color="#cbd5e1"),
            gridcolor="rgba(148,163,184,0.16)",
            fixedrange=True,
        ),
        yaxis=dict(
            title=dict(text=f"{y_metric} ({y_dir})", font=dict(size=11.5, color="#cbd5e1")),
            tickfont=dict(size=10.5, color="#cbd5e1"),
            gridcolor="rgba(148,163,184,0.16)",
            fixedrange=True,
        ),
        hoverlabel=dict(bgcolor="#0f131b", bordercolor="#475569", font=dict(color="#f8fafc", size=11)),
        legend=dict(orientation="h", y=1.08, x=0.0, font=dict(size=10.5, color="#e2e8f0")),
    )
    return fig


def _build_luck_dumbbell_fig(
    luck_df: pd.DataFrame,
    side: str,
    highlight_codes: list[str],
) -> go.Figure:
    fig = go.Figure()
    if luck_df.empty:
        fig.update_layout(height=280, paper_bgcolor="#161922", plot_bgcolor="#161922", font=dict(color="#e2e8f0"))
        return fig

    is_pit = side == "pitching"
    act_lbl = "ERA" if is_pit else "wOBA"
    exp_lbl = "xERA" if is_pit else "xwOBA"
    hl_set = set(highlight_codes)
    y_vals = [f"<b>{r['team_code']}</b>" if r["team_code"] in hl_set else r["team_code"] for _, r in luck_df.iterrows()]

    for i, r in luck_df.iterrows():
        bkt = r["bucket"]
        if "Unlucky" in bkt:
            seg_c = "#f97316"
        elif "Lucky" in bkt:
            seg_c = "#22c55e"
        else:
            seg_c = "#64748b"
        w = 3.6 if r["team_code"] in hl_set else 2.1
        fig.add_trace(
            go.Scatter(
                x=[r["expected"], r["actual"]],
                y=[y_vals[i], y_vals[i]],
                mode="lines",
                line=dict(color=seg_c, width=w),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fmt_s = (lambda v: f"{v:.2f}") if is_pit else fmt_avg
    gap_fmt = (lambda v: f"{v:+.2f}") if is_pit else (lambda v: f"{v:+.3f}")

    fig.add_trace(
        go.Scatter(
            x=luck_df["expected"],
            y=y_vals,
            mode="markers",
            name=f"Expected ({exp_lbl})",
            marker=dict(size=9, color="#38bdf8", line=dict(color="#0f172a", width=1.0)),
            hovertext=[
                f"<b>{r['team_name']} ({r['team_code']})</b><br>{exp_lbl}: <b>{fmt_s(r['expected'])}</b> | {act_lbl}: <b>{fmt_s(r['actual'])}</b><br>"
                f"Gap ({act_lbl} − {exp_lbl}): <b>{gap_fmt(r['gap'])}</b><br>{r['bucket']}"
                for _, r in luck_df.iterrows()
            ],
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=luck_df["actual"],
            y=y_vals,
            mode="markers",
            name=f"Actual ({act_lbl})",
            marker=dict(size=9, color="#f59e0b", symbol="diamond", line=dict(color="#0f172a", width=1.0)),
            hovertext=[
                f"<b>{r['team_name']} ({r['team_code']})</b><br>{act_lbl}: <b>{fmt_s(r['actual'])}</b> | {exp_lbl}: <b>{fmt_s(r['expected'])}</b><br>"
                f"Gap ({act_lbl} − {exp_lbl}): <b>{gap_fmt(r['gap'])}</b><br>{r['bucket']}"
                for _, r in luck_df.iterrows()
            ],
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )

    subtitle = (
        "Orange Line = Unlucky / Defense Tax (ERA worse than xERA) • Green = Overperforming / Lucky"
        if is_pit
        else "Orange Line = Unlucky / BABIP Tax (wOBA below xwOBA) • Green = Overperforming / Lucky"
    )
    fig.update_layout(
        template="plotly_dark",
        height=max(420, min(800, 100 + len(luck_df) * 20)),
        paper_bgcolor="#161922",
        plot_bgcolor="#11141c",
        font=dict(color="#e2e8f0", family="Inter, system-ui, sans-serif"),
        title=dict(
            text=f"True Talent vs. Luck / Defense Tax — {act_lbl} vs. {exp_lbl}<br><sup>{subtitle}</sup>",
            x=0.0,
            font=dict(size=13, color="#f8fafc"),
        ),
        margin=dict(l=12, r=20, t=62, b=46),
        xaxis=dict(
            title=dict(text=f"{act_lbl} / {exp_lbl}", font=dict(size=11.5, color="#cbd5e1")),
            tickfont=dict(size=10.5, color="#cbd5e1"),
            gridcolor="rgba(148,163,184,0.16)",
            fixedrange=True,
        ),
        yaxis=dict(autorange="reversed", tickfont=dict(size=10.5, color="#f1f5f9"), fixedrange=True),
        legend=dict(orientation="h", y=1.06, x=0.0, font=dict(size=10.5, color="#e2e8f0")),
        hoverlabel=dict(bgcolor="#0f131b", bordercolor="#475569", font=dict(color="#f8fafc", size=11)),
    )
    return fig


def _build_table_view(
    df: pd.DataFrame,
    mlb_avg: dict[str, Any],
    side: str,
    table_view: str,
    sort_metric: str,
    specs: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict]:
    hib = bool(specs[sort_metric]["higher_is_better"])
    ranked = df.copy()
    ranked["Rank"] = rank_teams_for_metric(ranked, sort_metric, hib)
    ranked = ranked.sort_values(["Rank", "team_code"], na_position="last").reset_index(drop=True)

    if side == "pitching":
        trad_cols = ["Rank", "Team", "Style Badge", "G", "IP", "ERA", "WHIP", "K%", "BB%", "K-BB%", "K/9", "HR/9", "Opp OPS", "RA/G"]
        new_cols = ["Rank", "Team", "Style Badge", "ERA", "xERA", "ERA - xERA", "xwOBA", "Avg EV", "Hard-Hit%", "Barrel%", "Strike%", "CSW%", "Whiff%", "xRV/100"]
        all_cols = ["Rank", "Team", "Style Badge", "G", "IP", "ERA", "xERA", "ERA - xERA", "WHIP", "K%", "BB%", "K-BB%", "K/9", "BB/9", "HR/9", "Opp BA", "Opp OBP", "Opp SLG", "Opp OPS", "RA/G", "xwOBA", "wOBA", "xSLG", "Avg EV", "Avg LA", "Hard-Hit%", "Barrel%", "Sweet-Spot%", "Strike%", "CSW%", "Whiff%", "In-Play%", "xRV/100", "RV/100"]
    else:
        trad_cols = ["Rank", "Team", "Style Badge", "G", "R/G", "BA", "OBP", "SLG", "OPS", "ISO", "HR", "SB", "K%", "BB%"]
        new_cols = ["Rank", "Team", "Style Badge", "wOBA", "xwOBA", "wOBA - xwOBA", "xSLG", "Avg EV", "Avg LA", "Hard-Hit%", "Barrel%", "Sweet-Spot%", "Chase%", "Whiff%"]
        all_cols = ["Rank", "Team", "Style Badge", "G", "R", "R/G", "BA", "OBP", "SLG", "OPS", "ISO", "HR", "RBI", "SB", "K%", "BB%", "wOBA", "xwOBA", "wOBA - xwOBA", "xBA", "xSLG", "Avg EV", "Avg LA", "Hard-Hit%", "Barrel%", "Sweet-Spot%", "Chase%", "Whiff%"]

    target_cols = trad_cols if table_view == "Traditional" else (new_cols if table_view == "Newer (Statcast)" else all_cols)

    def _enrich_gap_cols(src: pd.DataFrame) -> pd.DataFrame:
        w = src.copy()
        w["Team"] = w["team_code"]
        w["Style Badge"] = w.get("style_badge", "---")
        if side == "pitching" and {"ERA", "xERA"}.issubset(w.columns):
            w["ERA - xERA"] = pd.to_numeric(w["ERA"], errors="coerce") - pd.to_numeric(w["xERA"], errors="coerce")
        if side == "hitting" and {"wOBA", "xwOBA"}.issubset(w.columns):
            w["wOBA - xwOBA"] = pd.to_numeric(w["wOBA"], errors="coerce") - pd.to_numeric(w["xwOBA"], errors="coerce")
        return w

    w_teams = _enrich_gap_cols(ranked)
    avg_dict = dict(mlb_avg)
    avg_dict["Rank"] = np.nan
    avg_dict["team_code"] = "⚾ MLB AVG"
    avg_dict["style_badge"] = "League Baseline"
    w_avg = _enrich_gap_cols(pd.DataFrame([avg_dict]))

    cols_present = [c for c in target_cols if c in w_teams.columns]
    disp = pd.concat([w_avg.reindex(columns=cols_present), w_teams.reindex(columns=cols_present)], ignore_index=True)

    # Numeric column formatting preserves native click-to-sort in Streamlit dataframes
    overrides: dict[str, Any] = {
        "Rank": st.column_config.NumberColumn("Rank", format="%.0f", width="small", help=col_tip("Rank")),
        "Team": st.column_config.TextColumn("Team", width="small", help=col_tip("Team")),
        "Style Badge": st.column_config.TextColumn("Style Badge", width="medium", help=col_tip("Style Badge")),
    }
    fmt_map = {
        "G": "%.0f", "R": "%.0f", "HR": "%.0f", "RBI": "%.0f", "SB": "%.0f",
        "IP": "%.1f", "ERA": "%.2f", "xERA": "%.2f", "WHIP": "%.2f",
        "ERA - xERA": "%+.2f", "wOBA - xwOBA": "%+.3f",
        "K/9": "%.1f", "BB/9": "%.1f", "HR/9": "%.2f", "RA/G": "%.2f", "R/G": "%.2f",
        "K%": "%.1f%%", "BB%": "%.1f%%", "K-BB%": "%+.1f%%",
        "Hard-Hit%": "%.1f%%", "Barrel%": "%.1f%%", "Sweet-Spot%": "%.1f%%",
        "Strike%": "%.1f%%", "CSW%": "%.1f%%", "Whiff%": "%.1f%%", "In-Play%": "%.1f%%", "Chase%": "%.1f%%",
        "Opp BA": "%.3f", "Opp OBP": "%.3f", "Opp SLG": "%.3f", "Opp OPS": "%.3f", "Opp ISO": "%.3f",
        "BA": "%.3f", "OBP": "%.3f", "SLG": "%.3f", "OPS": "%.3f", "ISO": "%.3f",
        "wOBA": "%.3f", "xwOBA": "%.3f", "xBA": "%.3f", "xSLG": "%.3f",
        "Avg EV": "%.1f", "Avg LA": "%.1f°", "xRV/100": "%+.2f", "RV/100": "%+.2f",
    }
    for c in cols_present:
        if c in fmt_map:
            overrides[c] = st.column_config.NumberColumn(c, format=fmt_map[c], help=col_tip(c))
    col_cfg = build_column_config(cols_present, overrides=overrides)
    return disp, col_cfg


def _build_mirrored_percentile_fig(
    p_code: str,
    h_code: str,
    p_row: dict[str, Any],
    h_row: dict[str, Any],
    p_pcts: dict[str, float],
    h_pcts: dict[str, float],
    p_ranks: dict[str, float],
    h_ranks: dict[str, float],
) -> go.Figure:
    labels, p_vals, h_vals, p_hovers, h_hovers = [], [], [], [], []
    p_colors, h_colors = [], []
    for display_lbl, p_col, h_col, _ in MIRRORED_METRICS:
        pp = p_pcts.get(p_col, np.nan)
        hp = h_pcts.get(h_col, np.nan)
        if pd.isna(pp) and pd.isna(hp):
            continue
        p_kind = METRIC_SPECS_PITCHING.get(p_col, {}).get("kind", "num2")
        h_kind = METRIC_SPECS_HITTING.get(h_col, {}).get("kind", "num2")
        pp_f = float(pp) if pd.notna(pp) else 0.0
        hp_f = float(hp) if pd.notna(hp) else 0.0
        if pp_f >= hp_f + 4.0:
            p_colors.append("#38bdf8")
            h_colors.append("rgba(245, 158, 11, 0.38)")
            edge_txt = f"{p_code} Pitching Edge (+{pp_f - hp_f:.0f} pct pts)"
        elif hp_f >= pp_f + 4.0:
            p_colors.append("rgba(56, 189, 248, 0.38)")
            h_colors.append("#f59e0b")
            edge_txt = f"{h_code} Hitting Edge (+{hp_f - pp_f:.0f} pct pts)"
        else:
            p_colors.append("#38bdf8")
            h_colors.append("#f59e0b")
            edge_txt = "Even / Toss-Up"
        labels.append(display_lbl)
        # Pitching extends LEFT (-100..0), Hitting extends RIGHT (0..+100)
        p_vals.append(-pp_f)
        h_vals.append(hp_f)
        p_hovers.append(
            f"<b>{p_code} Pitching — {p_col}</b><br>"
            f"Value: <b>{_fmt_metric_val(p_row.get(p_col), p_kind)}</b><br>"
            f"MLB Rank: <b>{_ordinal_rank(p_ranks.get(p_col))}</b> ({pp_f:.0f}th pct)<br>"
            f"Matchup Edge: <b>{edge_txt}</b>"
        )
        h_hovers.append(
            f"<b>{h_code} Hitting — {h_col}</b><br>"
            f"Value: <b>{_fmt_metric_val(h_row.get(h_col), h_kind)}</b><br>"
            f"MLB Rank: <b>{_ordinal_rank(h_ranks.get(h_col))}</b> ({hp_f:.0f}th pct)<br>"
            f"Matchup Edge: <b>{edge_txt}</b>"
        )

    fig = go.Figure()
    if not labels:
        fig.update_layout(height=240, paper_bgcolor="#161922", plot_bgcolor="#161922", font=dict(color="#e2e8f0"))
        return fig

    fig.add_trace(
        go.Bar(
            y=labels,
            x=p_vals,
            orientation="h",
            name=f"{p_code} Pitching (MLB %tile)",
            marker=dict(color=p_colors, line=dict(color="#0f172a", width=0.8)),
            text=[f"{abs(v):.0f}" for v in p_vals],
            textposition="inside",
            textfont=dict(color="#0f172a", size=10, family="Inter, sans-serif"),
            hovertext=p_hovers,
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=labels,
            x=h_vals,
            orientation="h",
            name=f"{h_code} Hitting (MLB %tile)",
            marker=dict(color=h_colors, line=dict(color="#0f172a", width=0.8)),
            text=[f"{v:.0f}" for v in h_vals],
            textposition="inside",
            textfont=dict(color="#0f172a", size=10, family="Inter, sans-serif"),
            hovertext=h_hovers,
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#94a3b8", line_width=1.4)
    fig.update_layout(
        template="plotly_dark",
        height=max(330, 80 + len(labels) * 28),
        barmode="overlay",
        paper_bgcolor="#161922",
        plot_bgcolor="#11141c",
        font=dict(color="#e2e8f0", family="Inter, system-ui, sans-serif"),
        title=dict(
            text=f"Mirrored MLB Percentile Advantage — {p_code} Pitching vs. {h_code} Hitting",
            x=0.0,
            font=dict(size=13.5, color="#f8fafc"),
        ),
        margin=dict(l=12, r=16, t=58, b=46),
        xaxis=dict(
            range=[-108, 108],
            tickvals=[-100, -75, -50, -25, 0, 25, 50, 75, 100],
            ticktext=["100th", "75th", "50th", "25th", "0", "25th", "50th", "75th", "100th"],
            tickfont=dict(size=10.5, color="#cbd5e1"),
            title=dict(text=f"← {p_code} Pitching Edge | {h_code} Hitting Edge →", font=dict(size=11.5, color="#cbd5e1")),
            gridcolor="rgba(148,163,184,0.16)",
            fixedrange=True,
        ),
        yaxis=dict(autorange="reversed", tickfont=dict(size=10.5, color="#f8fafc"), fixedrange=True),
        legend=dict(orientation="h", y=1.08, x=0.0, font=dict(size=10.5, color="#e2e8f0")),
        hoverlabel=dict(bgcolor="#0f131b", bordercolor="#475569", font=dict(color="#f8fafc", size=11)),
    )
    return fig


def _build_clash_bar_fig(clash_df: pd.DataFrame, p_code: str, h_code: str) -> go.Figure:
    fig = go.Figure()
    if clash_df.empty:
        fig.update_layout(height=220, paper_bgcolor="#161922", plot_bgcolor="#161922", font=dict(color="#e2e8f0"))
        return fig
    work = clash_df.sort_values(["is_small_sample", "Matchup Edge"], ascending=[True, False]).reset_index(drop=True)
    colors = []
    for _, r in work.iterrows():
        if r["is_small_sample"]:
            colors.append("#475569")
        elif r["Matchup Edge"] >= 0.35:
            colors.append("#22c55e")
        elif r["Matchup Edge"] <= -0.35:
            colors.append("#ef4444")
        else:
            colors.append("#38bdf8")
    hovers = [
        f"<b>{r['Pitch Label']}</b> ({r['Call / Verdict']})<br>"
        f"Matchup Edge: <b>{r['Matchup Edge']:+.2f}</b><br>"
        f"{p_code} Usage: {r['Pitcher Usage%']:.1f}% | P RV/100: {r['Pitcher RV/100']:+.2f} | P Whiff%: {_fmt_metric_val(r.get('Pitcher Whiff%'), 'pct100')}<br>"
        f"{h_code} vs Pitch RV/100: {_fmt_metric_val(r.get('Hitter RV/100'), 'rv')} | H Whiff%: {_fmt_metric_val(r.get('Hitter Whiff%'), 'pct100')}<br>"
        f"Pitches: {p_code} {int(r['Pitcher Pitches']):,} | {h_code} {int(r['Hitter Pitches']):,}"
        for _, r in work.iterrows()
    ]
    fig.add_trace(
        go.Bar(
            y=work["Pitch Label"],
            x=work["Matchup Edge"],
            orientation="h",
            marker=dict(color=colors, line=dict(color="#0f172a", width=0.8)),
            text=[f"{v:+.2f}" for v in work["Matchup Edge"]],
            textposition="outside",
            textfont=dict(color="#f1f5f9", size=10),
            hovertext=hovers,
            hovertemplate="%{hovertext}<extra></extra>",
            cliponaxis=False,
        )
    )
    max_abs = max(1.0, float(work["Matchup Edge"].abs().max()) * 1.28)
    fig.add_vline(x=0.0, line_color="#94a3b8", line_width=1.4)
    fig.update_layout(
        template="plotly_dark",
        height=max(260, 76 + len(work) * 30),
        paper_bgcolor="#161922",
        plot_bgcolor="#11141c",
        font=dict(color="#e2e8f0", family="Inter, system-ui, sans-serif"),
        title=dict(
            text=f"Pitch-Type Clash Edge — {p_code} Pitching vs. {h_code} Hitting (+ = Attack | − = Danger)",
            x=0.0,
            font=dict(size=13, color="#f8fafc"),
        ),
        margin=dict(l=12, r=44, t=48, b=42),
        xaxis=dict(
            range=[-max_abs, max_abs],
            title=dict(text="Net Matchup Edge (+ Pitcher Attack / − Hitter Danger)", font=dict(size=11.5, color="#cbd5e1")),
            tickfont=dict(size=10.5, color="#cbd5e1"),
            gridcolor="rgba(148,163,184,0.16)",
            fixedrange=True,
        ),
        yaxis=dict(autorange="reversed", tickfont=dict(size=10.5, color="#f8fafc"), fixedrange=True),
        hoverlabel=dict(bgcolor="#0f131b", bordercolor="#475569", font=dict(color="#f8fafc", size=11)),
        showlegend=False,
    )
    return fig


def _render_league_charts_subview(bundle: dict[str, Any], default_team_code: str, season_label: str) -> None:
    side_lbl = _render_compact_segmented("Side", ["Team Pitching", "Team Hitting"], key="ts_lg_side", default="Team Pitching")
    is_pit = side_lbl == "Team Pitching"
    side = "pitching" if is_pit else "hitting"
    specs = METRIC_SPECS_PITCHING if is_pit else METRIC_SPECS_HITTING

    c_r1a, c_r1b = st.columns([1.2, 1.0])
    with c_r1a:
        if is_pit:
            role_sel = _render_wrapping_pills("Pitching Role", ["All", "SP", "RP"], key="ts_lg_role", default="All")
            plat_sel = "Overall"
        else:
            role_sel = "All"
            plat_sel = _render_wrapping_pills("Hitting Platoon", ["Overall", "vs. RHP", "vs. LHP"], key="ts_lg_plat", default="Overall")
    with c_r1b:
        loc_sel = _render_wrapping_pills("Location", ["All", "Home", "Road"], key="ts_lg_loc", default="All")

    c_r2a, c_r2b, c_r2c = st.columns([1.9, 1.3, 0.7])
    with c_r2a:
        div_filter = _render_wrapping_pills("Division / League", DIVISION_FILTER_OPTIONS, key="ts_lg_div", default="All MLB")
    with c_r2b:
        hl_default = [default_team_code] if default_team_code in ALL_TEAM_CODES else ["SEA"]
        hl_teams = st.multiselect(
            "Highlight / Isolate Teams",
            options=ALL_TEAM_CODES,
            default=hl_default,
            key="ts_lg_hl_teams",
        )
    with c_r2c:
        isolate_only = st.toggle("Isolate Only", value=False, key="ts_lg_isolate", help="Show only the selected teams above in charts and table.")

    full_df, mlb_avg, is_blend, split_label = resolve_split_table(bundle, side=side, role=role_sel, platoon=plat_sel, location=loc_sel)
    if full_df.empty:
        st.warning("No team data available for this selection.")
        return

    non_overall = split_label != "Overall Season"
    if non_overall:
        blend_note = " *(compound split estimated via multiplicative role/platoon × home/road ratio)*" if is_blend else ""
        st.info(
            f"**Active Split: {split_label}**{blend_note} — Traditional MLB Stats API rates"
            f"{' and Parquet SP/RP pitch metrics (`Strike%`, `CSW%`, `Whiff%`, `In-Play%`, `xRV/100`)' if is_pit else ''} "
            f"reflect the active split; Savant team Statcast CSV metrics (`xERA`, `xwOBA`, `Avg EV`, `Hard-Hit%`, `Barrel%`, `Sweet-Spot%`, `Chase%`) remain **full-season context**."
        )

    disp_df = _filter_by_division(full_df, div_filter)
    if isolate_only and hl_teams:
        disp_df = disp_df[disp_df["team_code"].isin(hl_teams)]
    if disp_df.empty:
        st.warning("No teams match the current division / isolation filters. Reset one filter above.")
        return

    # --- Chart 1: Sortable 30-Team Ranked Bar Chart ---
    st.markdown(f"#### 1. Ranked MLB Bar Chart — {side_lbl} ({split_label} • {season_label})")
    bar_options = [m for m in (PITCHING_BAR_METRICS if is_pit else HITTING_BAR_METRICS) if m in disp_df.columns and pd.to_numeric(disp_df[m], errors="coerce").notna().any()]
    if not bar_options:
        st.warning("No numeric metrics available to chart.")
        return
    bar_metric = _render_wrapping_pills("Chart Metric", bar_options, key=f"ts_bar_m_{side}", default=bar_options[0])
    fig_bar = _build_ranked_bar_fig(
        disp_df,
        metric=bar_metric,
        specs=specs,
        mlb_avg_val=mlb_avg.get(bar_metric),
        highlight_codes=hl_teams,
        side_label="Pitching" if is_pit else "Hitting",
    )
    st.plotly_chart(fig_bar, theme=None, width="stretch", config={"displayModeBar": False}, key=f"ts_bar_chart_{side}")

    # --- Chart 2: Quadrant Scatter vs. Luck/Defense Tax Dumbbell ---
    st.markdown("#### 2. Process vs. Results & True Talent Check")
    c2_mode = _render_compact_segmented(
        "Chart 2 View",
        ["🎯 Process vs. Results Quadrant", "⚖️ True Talent vs. Luck / Defense Tax"],
        key=f"ts_c2_mode_{side}",
        default="🎯 Process vs. Results Quadrant",
        label_visibility="collapsed",
    )
    if c2_mode == "🎯 Process vs. Results Quadrant":
        presets = PITCHING_SCATTER_PRESETS if is_pit else HITTING_SCATTER_PRESETS
        preset_sel = _render_wrapping_pills("Quadrant Preset", list(presets.keys()), key=f"ts_sc_preset_{side}", default=list(presets.keys())[0])
        if presets[preset_sel] is not None:
            x_m, y_m = presets[preset_sel]
            if x_m not in bar_options or y_m not in bar_options:
                x_m = bar_options[min(1, len(bar_options) - 1)]
                y_m = bar_options[0]
        else:
            sc_c1, sc_c2 = st.columns(2)
            x_m = sc_c1.selectbox("X-Axis Metric", bar_options, index=min(1, len(bar_options) - 1), key=f"ts_sc_x_{side}")
            y_m = sc_c2.selectbox("Y-Axis Metric", bar_options, index=0, key=f"ts_sc_y_{side}")
        fig_sc = _build_quadrant_scatter_fig(
            disp_df, x_metric=x_m, y_metric=y_m, specs=specs, mlb_avg=mlb_avg,
            highlight_codes=hl_teams, side_label="Pitching" if is_pit else "Hitting",
        )
        st.plotly_chart(fig_sc, theme=None, width="stretch", config={"displayModeBar": False}, key=f"ts_quad_chart_{side}")
    else:
        luck_df = compute_luck_gap_df(disp_df, side=side)
        if luck_df.empty:
            st.info("Actual vs. Expected Statcast columns (`ERA`/`xERA` or `wOBA`/`xwOBA`) are unavailable for this split.")
        else:
            fig_db = _build_luck_dumbbell_fig(luck_df, side=side, highlight_codes=hl_teams)
            st.plotly_chart(fig_db, theme=None, width="stretch", config={"displayModeBar": False}, key=f"ts_luck_chart_{side}")

    # --- Sortable 30-Team Table ---
    st.markdown(f"#### 3. Sortable 30-Team Table — {side_lbl} ({split_label})")
    tc1, tc2 = st.columns([2.2, 0.9])
    with tc1:
        tbl_view = _render_compact_segmented("Table View", ["Traditional", "Newer (Statcast)", "All"], key=f"ts_tbl_view_{side}", default="Traditional", label_visibility="collapsed")
    disp_tbl, col_cfg = _build_table_view(disp_df, mlb_avg, side=side, table_view=tbl_view, sort_metric=bar_metric, specs=specs)
    with tc2:
        render_stat_key_popover(disp_tbl.columns)

    def _hl_mlb_avg_row(row: pd.Series) -> list[str]:
        if str(row.get("Team", "")) == "⚾ MLB AVG":
            return ["background-color: rgba(56, 189, 248, 0.16); font-weight: 700;" for _ in row]
        return ["" for _ in row]

    styled_tbl = disp_tbl.style.apply(_hl_mlb_avg_row, axis=1).format(na_rep="")
    st.caption(STAT_TOOLTIP_CUE)
    st.dataframe(
        styled_tbl,
        width="stretch",
        hide_index=True,
        height=540,
        column_config=col_cfg,
    )


def _render_matchup_subview(bundle: dict[str, Any], default_team_code: str, season_label: str) -> None:
    team_codes = sorted(ALL_TEAM_CODES)
    p_default = default_team_code if default_team_code in team_codes else "SEA"
    h_default = "ATH" if p_default != "ATH" else "SEA"

    if "ts_mu_p_team" not in st.session_state:
        st.session_state["ts_mu_p_team"] = p_default
    if "ts_mu_h_team" not in st.session_state:
        st.session_state["ts_mu_h_team"] = h_default

    def _swap_matchup_sides() -> None:
        st.session_state["ts_mu_p_team"], st.session_state["ts_mu_h_team"] = (
            st.session_state["ts_mu_h_team"],
            st.session_state["ts_mu_p_team"],
        )

    def _team_fmt(code: str) -> str:
        return TEAM_CODE_TO_LABEL.get(code, code)

    mc1, mc2, mc3 = st.columns([1.45, 0.42, 1.45])
    p_code = mc1.selectbox("Pitching Team", team_codes, format_func=_team_fmt, key="ts_mu_p_team")
    mc2.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
    mc2.button("🔄 Swap", on_click=_swap_matchup_sides, width="stretch", key="ts_mu_swap_btn")
    h_code = mc3.selectbox("Hitting Team", team_codes, format_func=_team_fmt, key="ts_mu_h_team")

    sp1, sp2, sp3 = st.columns([1.0, 1.0, 1.6])
    with sp1:
        p_role = _render_wrapping_pills("Pitching Role", ["All Staff", "Starters (SP)", "Bullpen (RP)"], key="ts_mu_role", default="All Staff")
    with sp2:
        h_plat = _render_wrapping_pills("Hitting Platoon", ["Overall", "vs. RHP", "vs. LHP"], key="ts_mu_plat", default="Overall")
    with sp3:
        venue_mode = _render_wrapping_pills(
            "Venue / Location",
            [
                "Overall",
                "At Pitching Team's Park",
                "At Hitting Team's Park",
            ],
            key="ts_mu_venue",
            default="Overall",
        )

    p_meta = TEAM_CODE_TO_META.get(p_code, {})
    h_meta = TEAM_CODE_TO_META.get(h_code, {})
    meta_df = bundle.get("meta", pd.DataFrame())
    if not meta_df.empty:
        pm = meta_df[meta_df["team_code"] == p_code]
        hm = meta_df[meta_df["team_code"] == h_code]
        if not pm.empty:
            p_meta = pm.iloc[0].to_dict()
        if not hm.empty:
            h_meta = hm.iloc[0].to_dict()

    if venue_mode == "At Pitching Team's Park":
        p_loc, h_loc = "Home", "Road"
        venue_label = f"{p_meta.get('venue_name', p_code + ' Park')} ({p_code} Home vs. {h_code} Road)"
    elif venue_mode == "At Hitting Team's Park":
        p_loc, h_loc = "Road", "Home"
        venue_label = f"{h_meta.get('venue_name', h_code + ' Park')} ({p_code} Road vs. {h_code} Home)"
    else:
        p_loc, h_loc = "All", "All"
        venue_label = f"Neutral / Full Splits ({p_meta.get('venue_name', '')} & {h_meta.get('venue_name', '')} context)"

    p_df, p_mlb_avg, p_blend, p_split_lbl = resolve_split_table(bundle, side="pitching", role=p_role, location=p_loc)
    h_df, h_mlb_avg, h_blend, h_split_lbl = resolve_split_table(bundle, side="hitting", platoon=h_plat, location=h_loc)
    if p_df.empty or h_df.empty:
        st.warning("Unable to load pitching/hitting matchup tables for this window.")
        return

    p_match = p_df[p_df["team_code"] == p_code]
    h_match = h_df[h_df["team_code"] == h_code]
    if p_match.empty or h_match.empty:
        st.warning("Selected team data is unavailable.")
        return
    p_row = p_match.iloc[0].to_dict()
    h_row = h_match.iloc[0].to_dict()

    # Compute 1st–30th MLB ranks & 1–100 percentiles on active split tables
    p_ranks = {m: float(rank_teams_for_metric(p_df, m, bool(s["higher_is_better"])).loc[p_match.index[0]]) for m, s in METRIC_SPECS_PITCHING.items() if m in p_df.columns}
    h_ranks = {m: float(rank_teams_for_metric(h_df, m, bool(s["higher_is_better"])).loc[h_match.index[0]]) for m, s in METRIC_SPECS_HITTING.items() if m in h_df.columns}
    p_pcts_df = compute_mlb_percentiles(p_df, METRIC_SPECS_PITCHING)
    h_pcts_df = compute_mlb_percentiles(h_df, METRIC_SPECS_HITTING)
    p_pcts = p_pcts_df[p_pcts_df["team_code"] == p_code].iloc[0].to_dict()
    h_pcts = h_pcts_df[h_pcts_df["team_code"] == h_code].iloc[0].to_dict()

    # Venue context banner when Home/Road park split active
    p_home_era = bundle["pitching_tables"].get("h", pd.DataFrame()).query("team_code == @p_code")["ERA"].iloc[0] if "h" in bundle["pitching_tables"] and not bundle["pitching_tables"]["h"].query("team_code == @p_code").empty else np.nan
    p_road_era = bundle["pitching_tables"].get("a", pd.DataFrame()).query("team_code == @p_code")["ERA"].iloc[0] if "a" in bundle["pitching_tables"] and not bundle["pitching_tables"]["a"].query("team_code == @p_code").empty else np.nan
    h_home_ops = bundle["hitting_tables"].get("h", pd.DataFrame()).query("team_code == @h_code")["OPS"].iloc[0] if "h" in bundle["hitting_tables"] and not bundle["hitting_tables"]["h"].query("team_code == @h_code").empty else np.nan
    h_road_ops = bundle["hitting_tables"].get("a", pd.DataFrame()).query("team_code == @h_code")["OPS"].iloc[0] if "a" in bundle["hitting_tables"] and not bundle["hitting_tables"]["a"].query("team_code == @h_code").empty else np.nan
    blend_tag = " • Compound splits blended multiplicatively" if (p_blend or h_blend) else ""
    st.markdown(
        f'<div class="ts-park-banner"><b>🏟️ Venue Context:</b> {html.escape(venue_label)} '
        f'| {p_code} Home/Road ERA: <b>{_fmt_metric_val(p_home_era, "era")} / {_fmt_metric_val(p_road_era, "era")}</b> '
        f'| {h_code} Home/Road OPS: <b>{_fmt_metric_val(h_home_ops, "avg")} / {_fmt_metric_val(h_road_ops, "avg")}</b>{html.escape(blend_tag)}</div>',
        unsafe_allow_html=True,
    )

    # Pitch-Type Clash & Auto-Generated Dugout Series Brief
    clash_df = compute_pitch_type_clash(p_code, h_code, bundle.get("pitching_arsenal"), bundle.get("hitting_arsenal"))
    p_splits_ctx = {
        sc: bundle["pitching_tables"][sc].query("team_code == @p_code").iloc[0].to_dict()
        for sc in ("sp", "rp")
        if sc in bundle["pitching_tables"] and not bundle["pitching_tables"][sc].query("team_code == @p_code").empty
    }
    h_splits_ctx = {
        sc: bundle["hitting_tables"][sc].query("team_code == @h_code").iloc[0].to_dict()
        for sc in ("vr", "vl")
        if sc in bundle["hitting_tables"] and not bundle["hitting_tables"][sc].query("team_code == @h_code").empty
    }
    brief = generate_dugout_series_brief(
        pitching_team=p_code, hitting_team=h_code, p_row=p_row, h_row=h_row,
        p_ranks=p_ranks, h_ranks=h_ranks, p_mlb_avg=p_mlb_avg, h_mlb_avg=h_mlb_avg,
        clash_df=clash_df, p_splits_ctx=p_splits_ctx, h_splits_ctx=h_splits_ctx,
        venue_label=venue_label,
    )

    bullet_html = "".join(
        f'<div class="ts-bullet"><div class="ts-bullet-tag">{html.escape(b["tag"])}</div>{_md_inline_to_html(b["text"])}</div>'
        for b in brief["bullets"]
    )
    st.markdown(
        f'<div class="ts-card">'
        f'<div class="ts-hdr-row"><span class="ts-title">📋 Dugout Series Brief — {p_code} Pitching vs. {h_code} Hitting</span>'
        f'<span class="ts-sub">{html.escape(season_label)} • P: {html.escape(p_split_lbl)} | H: {html.escape(h_split_lbl)}</span></div>'
        f'<div class="ts-badges">'
        f'<div class="ts-team-box ts-team-box-p"><div class="ts-team-name">⚾ {html.escape(str(p_meta.get("team_name", p_code)))} Pitching ({p_code})</div>'
        f'<span class="ts-badge-pill">{html.escape(brief["pitching_badge"])}</span>'
        f'<div class="ts-twins">Closest Style Twins: <b>{html.escape(brief["pitching_twins"])}</b></div></div>'
        f'<div class="ts-team-box ts-team-box-h"><div class="ts-team-name">🏏 {html.escape(str(h_meta.get("team_name", h_code)))} Offense ({h_code})</div>'
        f'<span class="ts-badge-pill">{html.escape(brief["hitting_badge"])}</span>'
        f'<div class="ts-twins">{h_code}\'s offense grades closest to <b>{html.escape(brief["hitting_twins"])}</b></div></div>'
        f'</div>'
        f'<div class="ts-bullets">{bullet_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # 2. Headline Matchup KPIs & Mirrored Percentile Advantage Chart
    p_kpi_specs = [
        ("ERA", "era"), ("WHIP", "era"), ("Opp OPS", "avg"), ("K%", "pct100"),
        ("xERA", "era"), ("xwOBA", "avg"), ("Hard-Hit%", "pct100"), ("CSW%", "pct100"),
    ]
    h_rg_label = "R/G"
    h_rg_val = h_row.get("R/G")
    h_rg_rank = h_ranks.get("R/G")
    if pd.isna(h_rg_val):
        fb_code = {"Home": "h", "Road": "a"}.get(h_loc, "all")
        fb_lbl = {"h": "Home", "a": "Road"}.get(fb_code, "Season")
        fb_tbl = bundle["hitting_tables"].get(fb_code, pd.DataFrame())
        if fb_tbl.empty and fb_code != "all":
            fb_tbl = bundle["hitting_tables"].get("all", pd.DataFrame())
            fb_lbl = "Season"
        if not fb_tbl.empty and "R/G" in fb_tbl.columns:
            fb_match = fb_tbl[fb_tbl["team_code"] == h_code]
            if not fb_match.empty and pd.notna(fb_match["R/G"].iloc[0]):
                h_rg_val = fb_match["R/G"].iloc[0]
                h_rg_rank = float(rank_teams_for_metric(fb_tbl, "R/G", True).loc[fb_match.index[0]])
                h_rg_label = f"R/G ({fb_lbl})"

    h_kpi_specs = [
        (h_rg_label, h_rg_val, h_rg_rank, "num2"),
        ("BA", h_row.get("BA"), h_ranks.get("BA"), "avg"),
        ("OPS", h_row.get("OPS"), h_ranks.get("OPS"), "avg"),
        ("K%", h_row.get("K%"), h_ranks.get("K%"), "pct100"),
        ("xwOBA", h_row.get("xwOBA"), h_ranks.get("xwOBA"), "avg"),
        ("Hard-Hit%", h_row.get("Hard-Hit%"), h_ranks.get("Hard-Hit%"), "pct100"),
        ("Barrel%", h_row.get("Barrel%"), h_ranks.get("Barrel%"), "pct100"),
        ("Chase%", h_row.get("Chase%"), h_ranks.get("Chase%"), "pct100"),
    ]
    p_boxes = "".join(
        f'<div class="ts-kpi-box"><div class="ts-kpi-l">{html.escape(m if m != "xwOBA" else "xwOBA Allow")}</div>'
        f'<div class="ts-kpi-v">{html.escape(_fmt_metric_val(p_row.get(m), knd))}</div>'
        f'<div class="ts-kpi-r">{html.escape(_ordinal_rank(p_ranks.get(m)))} MLB</div></div>'
        for m, knd in p_kpi_specs
    )
    h_boxes = "".join(
        f'<div class="ts-kpi-box"><div class="ts-kpi-l">{html.escape(lbl)}</div>'
        f'<div class="ts-kpi-v">{html.escape(_fmt_metric_val(val, knd))}</div>'
        f'<div class="ts-kpi-r ts-kpi-r-h">{html.escape(_ordinal_rank(rnk))} MLB</div></div>'
        for lbl, val, rnk, knd in h_kpi_specs
    )
    st.markdown(
        f'<div class="ts-kpi-split">'
        f'<div class="ts-kpi-panel ts-kpi-panel-p"><div class="ts-kpi-hdr">⚾ {p_code} Pitching KPIs ({html.escape(p_split_lbl)})</div><div class="ts-kpi-grid">{p_boxes}</div></div>'
        f'<div class="ts-kpi-panel ts-kpi-panel-h"><div class="ts-kpi-hdr">🏏 {h_code} Hitting KPIs ({html.escape(h_split_lbl)})</div><div class="ts-kpi-grid">{h_boxes}</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    fig_mir = _build_mirrored_percentile_fig(p_code, h_code, p_row, h_row, p_pcts, h_pcts, p_ranks, h_ranks)
    st.plotly_chart(fig_mir, theme=None, width="stretch", config={"displayModeBar": False}, key="ts_mu_mirrored_chart")

    # 3. Pitch-Type Clash Chart & Table
    st.markdown(f"#### Pitch-Type Clash — {p_code} Arsenal vs. {h_code} Lineup")
    if clash_df.empty:
        st.info("Baseball Savant pitch-arsenal CSV data is currently unavailable for this matchup. All other KPIs and league charts remain active.")
    else:
        fig_cl = _build_clash_bar_fig(clash_df, p_code, h_code)
        st.plotly_chart(fig_cl, theme=None, width="stretch", config={"displayModeBar": False}, key="ts_mu_clash_chart")

        disp_cl = pd.DataFrame({
            "Pitch Type": clash_df["Pitch Label"],
            "Call / Verdict": clash_df["Call / Verdict"],
            "Matchup Edge": clash_df["Matchup Edge"],
            "Pitcher Usage%": clash_df["Pitcher Usage%"],
            "Pitcher RV/100": clash_df["Pitcher RV/100"],
            "Pitcher Whiff%": clash_df["Pitcher Whiff%"],
            "Hitter RV/100": clash_df["Hitter RV/100"],
            "Hitter Whiff%": clash_df["Hitter Whiff%"],
            "Hitter wOBA": clash_df["Hitter wOBA"],
            "Pitches": clash_df["Pitcher Pitches"],
            "Hitter Pitches": clash_df["Hitter Pitches"],
        })
        cl_cfg = build_column_config(
            disp_cl.columns,
            overrides={
                "Pitch Type": st.column_config.TextColumn("Pitch Type", width="medium", help=col_tip("Pitch Type")),
                "Call / Verdict": st.column_config.TextColumn("Call / Verdict", width="small", help=col_tip("Call / Verdict")),
                "Matchup Edge": st.column_config.NumberColumn("Matchup Edge", format="%+.2f", help=col_tip("Matchup Edge")),
                "Pitcher Usage%": st.column_config.NumberColumn("Pitcher Usage%", format="%.1f%%", help=col_tip("Pitcher Usage%")),
                "Pitcher RV/100": st.column_config.NumberColumn("Pitcher RV/100", format="%+.2f", help=col_tip("Pitcher RV/100")),
                "Pitcher Whiff%": st.column_config.NumberColumn("Pitcher Whiff%", format="%.1f%%", help=col_tip("Pitcher Whiff%")),
                "Hitter RV/100": st.column_config.NumberColumn("Hitter RV/100", format="%+.2f", help=col_tip("Hitter RV/100")),
                "Hitter Whiff%": st.column_config.NumberColumn("Hitter Whiff%", format="%.1f%%", help=col_tip("Hitter Whiff%")),
                "Hitter wOBA": st.column_config.NumberColumn("Hitter wOBA", format="%.3f", help=col_tip("Hitter wOBA")),
                "Pitches": st.column_config.NumberColumn("Pitches", format="%d", help=col_tip("Pitches")),
                "Hitter Pitches": st.column_config.NumberColumn("Hitter Pitches", format="%d", help=col_tip("Hitter Pitches")),
            },
        )
        def _style_clash_row(row: pd.Series) -> list[str]:
            verdict = str(row.get("Call / Verdict", ""))
            if verdict == "Small Sample (*)":
                css = "color: #94a3b8; font-style: italic; background-color: rgba(100, 116, 139, 0.12);"
            elif verdict in ("🎯 Best Attack", "✅ Pitcher Edge"):
                css = "background-color: rgba(34, 197, 94, 0.12);"
            elif verdict == "⚠️ Danger Pitch":
                css = "background-color: rgba(239, 68, 68, 0.12);"
            else:
                css = ""
            return [css for _ in row]

        styled_cl = disp_cl.style.apply(_style_clash_row, axis=1).format(na_rep="")
        c_cue, c_pop = st.columns([3.0, 0.9])
        c_cue.caption(f"{STAT_TOOLTIP_CUE} • `*` = small sample (< 50 pitches)")
        with c_pop:
            render_stat_key_popover(disp_cl.columns)
        st.dataframe(styled_cl, width="stretch", hide_index=True, column_config=cl_cfg)

    # Optional multi-team benchmark comparison
    with st.expander("➕ Compare Against Multiple Teams (Optional)", expanded=False):
        cmp_mode = _render_compact_segmented(
            "Benchmark Direction",
            [f"{p_code} Pitching vs. Offenses", f"{h_code} Offense vs. Pitching Staffs"],
            key="ts_mu_multi_mode",
            default=f"{p_code} Pitching vs. Offenses",
        )
        cmp_targets = st.multiselect(
            "Select 2–6 Opponent Clubs:",
            options=team_codes,
            default=[c for c in [h_code, "HOU", "LAD", "TEX"] if c in team_codes][:4],
            max_selections=6,
            key="ts_mu_multi_teams",
        )
        if cmp_targets:
            if cmp_mode.startswith(p_code):
                sub_h = h_df[h_df["team_code"].isin(cmp_targets)].copy()
                rows_cmp = [{
                    "Team": f"⚾ {p_code} (Pitching)",
                    "Style Badge": p_row.get("style_badge", "---"),
                    "ERA / R/G": p_row.get("ERA"),
                    "OPS": p_row.get("Opp OPS"),
                    "xwOBA": p_row.get("xwOBA"),
                    "K%": p_row.get("K%"),
                    "BB%": p_row.get("BB%"),
                    "Hard-Hit%": p_row.get("Hard-Hit%"),
                }]
                for _, r in sub_h.iterrows():
                    rows_cmp.append({
                        "Team": f"🏏 {r['team_code']} (Offense)",
                        "Style Badge": r.get("style_badge", "---"),
                        "ERA / R/G": r.get("R/G"),
                        "OPS": r.get("OPS"),
                        "xwOBA": r.get("xwOBA"),
                        "K%": r.get("K%"),
                        "BB%": r.get("BB%"),
                        "Hard-Hit%": r.get("Hard-Hit%"),
                    })
                st.dataframe(pd.DataFrame(rows_cmp), width="stretch", hide_index=True)
            else:
                sub_p = p_df[p_df["team_code"].isin(cmp_targets)].copy()
                rows_cmp = [{
                    "Team": f"🏏 {h_code} (Offense)",
                    "Style Badge": h_row.get("style_badge", "---"),
                    "R/G / ERA": h_row.get("R/G"),
                    "OPS": h_row.get("OPS"),
                    "xwOBA": h_row.get("xwOBA"),
                    "K%": h_row.get("K%"),
                    "BB%": h_row.get("BB%"),
                    "Hard-Hit%": h_row.get("Hard-Hit%"),
                }]
                for _, r in sub_p.iterrows():
                    rows_cmp.append({
                        "Team": f"⚾ {r['team_code']} (Pitching)",
                        "Style Badge": r.get("style_badge", "---"),
                        "R/G / ERA": r.get("ERA"),
                        "OPS": r.get("Opp OPS"),
                        "xwOBA": r.get("xwOBA"),
                        "K%": r.get("K%"),
                        "BB%": r.get("BB%"),
                        "Hard-Hit%": r.get("Hard-Hit%"),
                    })
                st.dataframe(pd.DataFrame(rows_cmp), width="stretch", hide_index=True)


def render_team_stats_tab(
    season_label: str,
    years_list: list[int],
    league_bundle: dict | None = None,
    active_team_code: str = "SEA",
) -> None:
    """Render Tab 7: 🏟️ Team Stats & Matchups."""
    st.markdown(_tab7_css(), unsafe_allow_html=True)
    st.subheader(f"🏟️ Team Stats & Matchups ({season_label})")
    st.caption(
        "Compare all 30 MLB pitching staffs & lineups across traditional splits, Statcast contact quality, "
        "luck/defense tax gaps, style twins, and head-to-head pitch-type matchups."
    )

    default_code = normalize_mlb_team_abbrev(active_team_code) if active_team_code else "SEA"
    if default_code not in MLB_TEAMS.values():
        default_code = "SEA"

    with st.spinner("Loading 30-team MLB Stats API & Baseball Savant data (cached 24h)..."):
        bundle = build_team_stats_bundle(tuple(years_list), league_bundle=league_bundle)

    if bundle.get("warnings"):
        warn_md = "\n".join(f"- {w}" for w in bundle["warnings"][:5])
        st.warning(f"**Partial Data Notice (showing all available sections):**\n{warn_md}")

    sub_view = _render_compact_segmented("Sub-View", SUB_VIEWS, key="ts_subview", default=SUB_VIEWS[0], label_visibility="collapsed")
    if sub_view == SUB_VIEWS[0]:
        _render_league_charts_subview(bundle, default_team_code=default_code, season_label=season_label)
    else:
        _render_matchup_subview(bundle, default_team_code=default_code, season_label=season_label)
