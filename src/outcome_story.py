"""Interactive 100-Pitch Outcome Story (Plotly) and focused 3-view pitch breakdown tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.constants import fmt_avg, fmt_num, fmt_pct, fmt_signed
from src.glossary import build_column_config, col_tip
from src.metrics import compute_count_strike_baseline_and_deltas

TAB1_VIEWS = [
    "Pitch Story",
    "100% Pitch Breakdown",
    "Contact Quality (When Hit)",
]

TAB2_DRILL_VIEWS = [
    "Pitch Story",
    "100% Pitch Breakdown",
    "Contact Quality (When Hit)",
    "PA-Ending Totals",
]

# Mutually exclusive outcome buckets ordered best-for-pitcher -> worst-for-pitcher
OUTCOME_BUCKETS = [
    ("called_strike", "Called Strike", "Called Strike", "#2b6cb0", "#ffffff", False),
    ("whiff", "Whiff", "Whiff", "#2f855a", "#ffffff", False),
    ("foul", "Foul", "Foul", "#a0aec0", "#1a202c", False),
    ("weak_contact", "Weak Contact (<95 mph / untracked)", "Weak Contact (BIP < 95 mph or untracked BIP)", "#4fd1c5", "#1a202c", True),
    ("hard_contact", "Hard Contact (95+ mph)", "Hard Contact (BIP 95+ mph)", "#e53e3e", "#ffffff", True),
    ("ball_hbp", "Ball / HBP", "Ball / HBP", "#ed8936", "#1a202c", False),
]

LOW_SAMPLE_PITCHES = 15
LOW_SAMPLE_BIP = 10


def _to_int(val, default: int = 0) -> int:
    if val is None or pd.isna(val):
        return default
    return int(round(float(val)))


def _fmt_diff_pp(val, bench_val, already_pct100: bool = False) -> str:
    if val is None or bench_val is None or pd.isna(val) or pd.isna(bench_val):
        return ""
    diff = (float(val) - float(bench_val)) * (1.0 if already_pct100 else 100.0)
    if abs(diff) < 0.05:
        diff = 0.0
    return f" ({diff:+.1f} pp)"


def _fmt_diff_avg(val, bench_val) -> str:
    if val is None or bench_val is None or pd.isna(val) or pd.isna(bench_val):
        return ""
    diff = float(val) - float(bench_val)
    if abs(diff) < 0.0005:
        return " (.000)"
    sign = "+" if diff > 0 else "-"
    abs_d = abs(diff)
    body = f"{abs_d:.3f}".lstrip("0") if abs_d < 1.0 else f"{abs_d:.3f}"
    return f" ({sign}{body})"


def _fmt_diff_num(val, bench_val, decimals: int = 1) -> str:
    if val is None or bench_val is None or pd.isna(val) or pd.isna(bench_val):
        return ""
    diff = float(val) - float(bench_val)
    eps = 0.5 * (10 ** (-decimals))
    if abs(diff) < eps:
        diff = 0.0
    return f" ({diff:+.{decimals}f})"


def _fmt_pct_cell(val, bench_val=None, show_diff: bool = False, already_pct100: bool = False) -> str:
    if val is None or pd.isna(val):
        return "---"
    base = f"{float(val):.1f}%" if already_pct100 else fmt_pct(val)
    if show_diff and bench_val is not None and pd.notna(bench_val):
        return f"{base}{_fmt_diff_pp(val, bench_val, already_pct100=already_pct100)}"
    return base


def _fmt_avg_cell(val, bench_val=None, show_diff: bool = False) -> str:
    if val is None or pd.isna(val):
        return "---"
    base = fmt_avg(val)
    if show_diff and bench_val is not None and pd.notna(bench_val):
        return f"{base}{_fmt_diff_avg(val, bench_val)}"
    return base


def _fmt_ev_cell(val, bench_val=None, show_diff: bool = False) -> str:
    if val is None or pd.isna(val):
        return "---"
    base = fmt_num(val, " mph", decimals=1)
    if show_diff and bench_val is not None and pd.notna(bench_val):
        return f"{base}{_fmt_diff_num(val, bench_val, decimals=1)}"
    return base


def _fmt_rv_cell(val, bench_val=None, show_diff: bool = False) -> str:
    if val is None or pd.isna(val):
        return "---"
    base = fmt_signed(val, decimals=2)
    if show_diff and bench_val is not None and pd.notna(bench_val):
        return f"{base}{_fmt_diff_num(val, bench_val, decimals=2)}"
    return base


def compute_outcome_story_buckets(by_pitch_df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Build mutually exclusive 6-bucket pitch outcome percentages summing to 100% per pitch type."""
    if by_pitch_df is None or by_pitch_df.empty:
        return pd.DataFrame(), False

    work = by_pitch_df.copy()
    work = work[pd.to_numeric(work["Pitches"], errors="coerce").fillna(0) > 0]
    if work.empty:
        return pd.DataFrame(), False

    work = work.sort_values("Pitches", ascending=False).reset_index(drop=True)

    # Detect whether 95+ mph hard-hit split is present across rows (absent in count_outcomes-only Parquet fallback)
    if "Has_HardHit" in work.columns:
        has_hh_split = bool(work["Has_HardHit"].fillna(False).all())
    elif "HardHit_N" in work.columns:
        has_hh_split = bool(work["HardHit_N"].notna().all())
    else:
        has_hh_split = False

    degraded_hard_hit = not has_hh_split
    rows = []

    for _, r in work.iterrows():
        p_name = str(r["Pitch Type"])
        total = _to_int(r["Pitches"])
        cs_n = max(0, _to_int(r.get("CalledStrikes")))
        wh_n = max(0, _to_int(r.get("Whiffs")))
        bip_n = max(0, _to_int(r.get("BIP")))

        if pd.notna(r.get("Fouls")):
            fl_n = max(0, _to_int(r.get("Fouls")))
        else:
            sw_n = max(0, _to_int(r.get("Swings")))
            fl_n = max(0, sw_n - wh_n - bip_n)

        if has_hh_split:
            hh_n = min(bip_n, max(0, _to_int(r.get("HardHit_N"))))
            wk_n = max(0, bip_n - hh_n)
        else:
            hh_n = 0
            wk_n = bip_n

        if pd.notna(r.get("BallsThrown")):
            ball_n = max(0, _to_int(r.get("BallsThrown")))
        else:
            ball_n = max(0, total - (cs_n + wh_n + fl_n + wk_n + hh_n))

        # Reconcile any residual rounding/missing-event difference so the 6 buckets partition 100% of pitches
        non_ball = cs_n + wh_n + fl_n + wk_n + hh_n
        bucket_sum = non_ball + ball_n
        if bucket_sum != total:
            if non_ball <= total:
                ball_n = total - non_ball
            else:
                # Cap proportionally only on malformed upstream rows
                ball_n = 0
                excess = non_ball - total
                for key_val in ("fl_n", "cs_n", "wh_n", "wk_n", "hh_n"):
                    if excess <= 0:
                        break
                    cur = locals()[key_val]
                    cut = min(cur, excess)
                    if key_val == "fl_n":
                        fl_n -= cut
                    elif key_val == "cs_n":
                        cs_n -= cut
                    elif key_val == "wh_n":
                        wh_n -= cut
                    elif key_val == "wk_n":
                        wk_n -= cut
                    elif key_val == "hh_n":
                        hh_n -= cut
                    excess -= cut

        strike_pct = ((cs_n + wh_n + fl_n + wk_n + hh_n) / total) if total > 0 else np.nan
        sw_n_eff = r.get("Swings")
        swing_pct = (float(sw_n_eff) / total) if (pd.notna(sw_n_eff) and total > 0) else ((wh_n + fl_n + bip_n) / total if total > 0 else np.nan)
        whiff_swing = r.get("Whiff/Swing%", r.get("Whiff%", np.nan))
        in_play_pct = (bip_n / total) if total > 0 else np.nan

        rows.append({
            "Pitch Type": p_name,
            "Pitches": total,
            "YLabel": f"{p_name}  (n={total:,})",
            "called_strike_n": cs_n,
            "whiff_n": wh_n,
            "foul_n": fl_n,
            "weak_contact_n": wk_n,
            "hard_contact_n": hh_n,
            "ball_hbp_n": ball_n,
            "called_strike_pct": cs_n / total * 100.0,
            "whiff_pct": wh_n / total * 100.0,
            "foul_pct": fl_n / total * 100.0,
            "weak_contact_pct": wk_n / total * 100.0,
            "hard_contact_pct": hh_n / total * 100.0,
            "ball_hbp_pct": ball_n / total * 100.0,
            "Strike%_str": fmt_pct(strike_pct),
            "Swing%_str": fmt_pct(swing_pct),
            "WhiffSwing%_str": fmt_pct(whiff_swing),
            "InPlay%_str": fmt_pct(in_play_pct),
            "BA_str": fmt_avg(r.get("BA")),
            "AvgEV_str": fmt_num(r.get("Avg_EV"), " mph", decimals=1),
            "HardHit%_str": fmt_pct(r.get("HardHit%")),
        })

    return pd.DataFrame(rows), degraded_hard_hit


def build_outcome_story_figure(
    by_pitch_df: pd.DataFrame,
    title: str = "100-Pitch Outcome Story (Every Pitch Accounted For)",
) -> tuple[go.Figure, bool]:
    """Create a horizontal 100% stacked Plotly bar chart splitting pitches into 6 outcome buckets."""
    story_df, degraded_hard_hit = compute_outcome_story_buckets(by_pitch_df)
    fig = go.Figure()

    if story_df.empty:
        fig.update_layout(
            height=200,
            title=title,
            annotations=[dict(text="No pitches match the active filters.", showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")],
        )
        return fig, degraded_hard_hit

    y_labels = story_df["YLabel"].tolist()

    for key, legend_lbl, full_lbl, color, text_color, is_bip in OUTCOME_BUCKETS:
        if degraded_hard_hit and key == "hard_contact":
            continue

        cur_legend = "In-Play Contact (BIP)" if (degraded_hard_hit and key == "weak_contact") else legend_lbl
        cur_full = (
            "In-Play Contact (BIP — 95+ mph split unavailable)"
            if (degraded_hard_hit and key == "weak_contact")
            else full_lbl
        )

        pcts = story_df[f"{key}_pct"].values
        counts = story_df[f"{key}_n"].values
        inside_txt = [f"{p:.0f}%" if p >= 6.5 else "" for p in pcts]

        customdata = np.column_stack([
            story_df["Pitch Type"].values,
            np.full(len(story_df), cur_full, dtype=object),
            counts,
            story_df["Pitches"].values,
            pcts,
            story_df["Strike%_str"].values,
            story_df["Swing%_str"].values,
            story_df["WhiffSwing%_str"].values,
            story_df["InPlay%_str"].values,
            story_df["BA_str"].values,
            story_df["AvgEV_str"].values,
            story_df["HardHit%_str"].values,
        ])

        if is_bip:
            hovertemplate = (
                "<b>%{customdata[0]}</b> — %{customdata[1]}<br>"
                "<b>%{customdata[2]:,} of %{customdata[3]:,} pitches — %{customdata[4]:.1f}%</b><br>"
                "Strike% (CS + Whiff + Foul + BIP): %{customdata[5]}<br>"
                "Swing%: %{customdata[6]} | Whiff/Swing%: %{customdata[7]} | In-Play%: %{customdata[8]}<br>"
                "When Hit — BA: %{customdata[9]} | Avg EV: %{customdata[10]} | Hard-Hit%: %{customdata[11]}"
                "<extra></extra>"
            )
        else:
            hovertemplate = (
                "<b>%{customdata[0]}</b> — %{customdata[1]}<br>"
                "<b>%{customdata[2]:,} of %{customdata[3]:,} pitches — %{customdata[4]:.1f}%</b><br>"
                "Strike% (CS + Whiff + Foul + BIP): %{customdata[5]}<br>"
                "Swing%: %{customdata[6]} | Whiff/Swing%: %{customdata[7]} | In-Play%: %{customdata[8]}"
                "<extra></extra>"
            )

        fig.add_trace(
            go.Bar(
                name=cur_legend,
                y=y_labels,
                x=pcts,
                orientation="h",
                marker=dict(color=color, line=dict(color="rgba(255,255,255,0.65)", width=0.8)),
                text=inside_txt,
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color=text_color, size=11, family="sans-serif"),
                customdata=customdata,
                hovertemplate=hovertemplate,
            )
        )

    n_rows = len(story_df)
    fig_h = max(235, 92 + 40 * n_rows)

    fig.update_layout(
        barmode="stack",
        height=fig_h,
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=14)),
        margin=dict(l=12, r=18, t=72, b=42),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="closest",
        hoverlabel=dict(bgcolor="#1a202c", bordercolor="#4a5568", font=dict(color="#ffffff", size=12)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(size=11),
            traceorder="normal",
        ),
        xaxis=dict(
            range=[0, 100],
            ticksuffix="%",
            title=dict(text="Share of All Pitches Thrown (Best → Worst for Pitcher)", font=dict(size=12)),
            fixedrange=True,
            showgrid=True,
            gridcolor="rgba(160,174,192,0.22)",
        ),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(size=12),
            fixedrange=True,
        ),
    )
    return fig, degraded_hard_hit


def render_view_switcher(views: list[str], key: str) -> str:
    """Render a compact segmented pill switcher with safe non-None fallback."""
    if hasattr(st, "segmented_control"):
        val = st.segmented_control(
            "Table View",
            options=views,
            default=views[0],
            required=True,
            key=key,
            label_visibility="collapsed",
        )
        return val if val in views else views[0]
    val = st.radio(
        "Table View",
        options=views,
        index=0,
        horizontal=True,
        key=key,
        label_visibility="collapsed",
    )
    return val if val in views else views[0]


def _style_value_cell(val, bench_val, kind: str, higher_is_better: bool) -> str:
    if val is None or pd.isna(val):
        return ""
    if bench_val is not None and pd.notna(bench_val):
        diff = float(val) - float(bench_val)
        if kind == "pct":
            diff_scaled = diff * 100.0
            lo, hi = 4.0, 9.0
        elif kind == "avg":
            diff_scaled = diff
            lo, hi = 0.025, 0.060
        elif kind == "ev":
            diff_scaled = diff
            lo, hi = 1.5, 3.5
        else:
            diff_scaled = diff
            lo, hi = 0.75, 2.0
        good = diff_scaled if higher_is_better else -diff_scaled
        if good >= hi:
            return "background-color: rgba(47, 133, 90, 0.24); font-weight: 600;"
        if good >= lo:
            return "background-color: rgba(47, 133, 90, 0.12);"
        if good <= -hi:
            return "background-color: rgba(229, 62, 62, 0.24); font-weight: 600;"
        if good <= -lo:
            return "background-color: rgba(229, 62, 62, 0.12);"
        return ""

    # No active benchmark: subtle absolute pitching scale tints on high-signal columns
    v = float(val)
    if kind == "rv":
        if v >= 1.5:
            return "background-color: rgba(47, 133, 90, 0.20); font-weight: 600;"
        if v <= -1.5:
            return "background-color: rgba(229, 62, 62, 0.20); font-weight: 600;"
    return ""


def _fmt_count_avg_pp(delta_pp, is_baseline: bool = False) -> str:
    if is_baseline:
        return "Baseline"
    if delta_pp is None or pd.isna(delta_pp):
        return "---"
    val = float(delta_pp)
    if abs(val) < 0.05:
        return "0.0 pp"
    return f"{val:+.1f} pp"


def _style_count_avg_pp_cell(delta_pp) -> str:
    if delta_pp is None or pd.isna(delta_pp):
        return ""
    val = float(delta_pp)
    if val >= 8.0:
        return "background-color: rgba(47, 133, 90, 0.24); font-weight: 600;"
    if val >= 4.0:
        return "background-color: rgba(47, 133, 90, 0.12);"
    if val <= -8.0:
        return "background-color: rgba(229, 62, 62, 0.24); font-weight: 600;"
    if val <= -4.0:
        return "background-color: rgba(229, 62, 62, 0.12);"
    return ""


def build_pitch_story_table(
    by_pitch_df: pd.DataFrame,
    view_name: str,
    bench_by_pitch_df: pd.DataFrame | None = None,
    show_diff: bool = False,
    count_str: str | None = None,
    overall_baseline: dict | None = None,
    bench_overall: dict | None = None,
    include_baseline_row: bool = False,
) -> tuple[pd.DataFrame, object, dict]:
    """Build one of the focused pitch breakdown views with inline benchmark diffs, Strike% baseline, and small-sample guardrails."""
    empty_meta = {
        "has_low_sample": False,
        "omitted_k_note": False,
        "low_sample_pitches": LOW_SAMPLE_PITCHES,
        "low_sample_bip": LOW_SAMPLE_BIP,
        "baseline_strike_pct": np.nan,
    }
    if by_pitch_df is None or by_pitch_df.empty:
        empty_df = pd.DataFrame()
        return empty_df, empty_df.style, empty_meta

    sorted_df = by_pitch_df.sort_values("Pitches", ascending=False).reset_index(drop=True)
    baseline_dict, work = compute_count_strike_baseline_and_deltas(sorted_df, overall_baseline)
    show_baseline_row = bool(include_baseline_row or (overall_baseline is not None))

    bench_map: dict[str, dict] = {}
    if show_diff and bench_by_pitch_df is not None and not bench_by_pitch_df.empty:
        bench_map = bench_by_pitch_df.set_index("Pitch Type").to_dict(orient="index")

    include_k = (count_str is None) or str(count_str).endswith("-2")
    omitted_k_note = (view_name == "PA-Ending Totals") and (not include_k)

    display_rows: list[dict] = []
    style_rows: list[dict[str, str]] = []
    baseline_row_indices: set[int] = set()
    has_low_sample = False

    def _ref(m_ref: dict | None, key: str):
        return m_ref.get(key) if m_ref else None

    entries: list[tuple[bool, dict | pd.Series]] = []
    if show_baseline_row:
        entries.append((True, baseline_dict))
    for _, row_s in work.iterrows():
        entries.append((False, row_s))

    for is_baseline, r in entries:
        p_name = str(r.get("Pitch Type", ""))
        pitches_n = _to_int(r.get("Pitches"))
        bip_n = _to_int(r.get("BIP"))
        m_ref = bench_overall if is_baseline else bench_map.get(p_name)

        low_pitch = (not is_baseline) and (pitches_n < LOW_SAMPLE_PITCHES)
        low_bip = (not is_baseline) and (bip_n < LOW_SAMPLE_BIP)
        mark_row = (not is_baseline) and (low_pitch or (view_name == "Contact Quality (When Hit)" and low_bip))
        if (not is_baseline) and (low_pitch or (view_name in ("Pitch Story", "Contact Quality (When Hit)", "PA-Ending Totals") and low_bip)):
            has_low_sample = True

        p_label = p_name if is_baseline else (f"{p_name} *" if mark_row else p_name)
        use_diff = show_diff and (m_ref is not None)

        usage_val = 100.0 if is_baseline else r.get("Usage%")
        bench_usage = None if is_baseline else _ref(m_ref, "Usage%")

        ba_val = r.get("BA")
        bench_ba = _ref(m_ref, "BA")
        ba_cell = _fmt_avg_cell(ba_val, bench_ba, show_diff=use_diff)
        if (not is_baseline) and (not low_pitch) and low_bip and ba_cell != "---" and view_name in ("Pitch Story", "PA-Ending Totals"):
            ba_cell = f"{ba_cell}*"

        delta_pp = 0.0 if is_baseline else r.get("Strike%_vs_Count_Avg_pp")
        styles: dict[str, str] = {}

        if view_name == "Pitch Story":
            row_out = {
                "Pitch Type": p_label,
                "Pitches": pitches_n,
                "Thrown %": _fmt_pct_cell(usage_val, bench_usage, show_diff=(use_diff and not is_baseline), already_pct100=True),
                "Strike%": _fmt_pct_cell(r.get("Strike%"), _ref(m_ref, "Strike%"), show_diff=use_diff),
                "Strike% vs. Count Avg": _fmt_count_avg_pp(delta_pp, is_baseline=is_baseline),
                "Swing%": _fmt_pct_cell(r.get("Swing%"), _ref(m_ref, "Swing%"), show_diff=use_diff),
                "Whiff/Swing%": _fmt_pct_cell(r.get("Whiff/Swing%", r.get("Whiff%")), _ref(m_ref, "Whiff/Swing%") if _ref(m_ref, "Whiff/Swing%") is not None else _ref(m_ref, "Whiff%"), show_diff=use_diff),
                "In-Play%": _fmt_pct_cell(r.get("In-Play%"), _ref(m_ref, "In-Play%"), show_diff=use_diff),
                "BA": ba_cell,
                "Runs Saved / 100": _fmt_rv_cell(r.get("RV/100"), _ref(m_ref, "RV/100"), show_diff=use_diff),
                "xRV / 100": _fmt_rv_cell(r.get("xRV/100"), _ref(m_ref, "xRV/100"), show_diff=use_diff),
            }
            if (not is_baseline) and (not low_pitch):
                wh_v = r.get("Whiff/Swing%", r.get("Whiff%"))
                wh_b = _ref(m_ref, "Whiff/Swing%") if _ref(m_ref, "Whiff/Swing%") is not None else _ref(m_ref, "Whiff%")
                styles["Strike% vs. Count Avg"] = _style_count_avg_pp_cell(delta_pp)
                styles["Whiff/Swing%"] = _style_value_cell(wh_v, wh_b if use_diff else None, "pct", True)
                styles["Runs Saved / 100"] = _style_value_cell(r.get("RV/100"), _ref(m_ref, "RV/100") if use_diff else None, "rv", True)
                styles["xRV / 100"] = _style_value_cell(r.get("xRV/100"), _ref(m_ref, "xRV/100") if use_diff else None, "rv", True)
                if not low_bip:
                    styles["BA"] = _style_value_cell(ba_val, bench_ba if use_diff else None, "avg", False)

        elif view_name == "100% Pitch Breakdown":
            wh_all = r.get("Whiff% (All)")
            if pd.isna(wh_all) and pitches_n > 0:
                wh_all = _to_int(r.get("Whiffs")) / pitches_n
            cs_val = r.get("Called Strike%", r.get("CS%"))
            b_cs = _ref(m_ref, "Called Strike%") if _ref(m_ref, "Called Strike%") is not None else _ref(m_ref, "CS%")
            row_out = {
                "Pitch Type": p_label,
                "Pitches": pitches_n,
                "Ball%": _fmt_pct_cell(r.get("Ball%"), _ref(m_ref, "Ball%"), show_diff=use_diff),
                "Strike%": _fmt_pct_cell(r.get("Strike%"), _ref(m_ref, "Strike%"), show_diff=use_diff),
                "Strike% vs. Count Avg": _fmt_count_avg_pp(delta_pp, is_baseline=is_baseline),
                "Called Strike%": _fmt_pct_cell(cs_val, b_cs, show_diff=use_diff),
                "Whiff% (All)": _fmt_pct_cell(wh_all, _ref(m_ref, "Whiff% (All)"), show_diff=use_diff),
                "Foul%": _fmt_pct_cell(r.get("Foul%"), _ref(m_ref, "Foul%"), show_diff=use_diff),
                "In-Play%": _fmt_pct_cell(r.get("In-Play%"), _ref(m_ref, "In-Play%"), show_diff=use_diff),
                "CSW%": _fmt_pct_cell(r.get("CSW%"), _ref(m_ref, "CSW%"), show_diff=use_diff),
            }
            if (not is_baseline) and (not low_pitch):
                styles["Strike% vs. Count Avg"] = _style_count_avg_pp_cell(delta_pp)
                styles["CSW%"] = _style_value_cell(r.get("CSW%"), _ref(m_ref, "CSW%") if use_diff else None, "pct", True)

        elif view_name == "Contact Quality (When Hit)":
            ab_n = _to_int(r.get("AB"))
            hits_n = _to_int(r.get("Hits"))
            row_out = {
                "Pitch Type": p_label,
                "Pitches": pitches_n,
                "BIP": bip_n,
                "In-Play%": _fmt_pct_cell(r.get("In-Play%"), _ref(m_ref, "In-Play%"), show_diff=use_diff),
                "BA": _fmt_avg_cell(ba_val, bench_ba, show_diff=use_diff),
                "H / AB": f"{hits_n}/{ab_n}" if ab_n > 0 else "0/0",
                "Avg EV": _fmt_ev_cell(r.get("Avg_EV"), _ref(m_ref, "Avg_EV"), show_diff=use_diff),
                "Hard-Hit%": _fmt_pct_cell(r.get("HardHit%"), _ref(m_ref, "HardHit%"), show_diff=use_diff),
                "Barrel%": _fmt_pct_cell(r.get("Barrel%"), _ref(m_ref, "Barrel%"), show_diff=use_diff),
                "BIP xBA": _fmt_avg_cell(r.get("BIP_xBA", r.get("xBA")), _ref(m_ref, "BIP_xBA"), show_diff=use_diff),
                "GB%": _fmt_pct_cell(r.get("GB%"), _ref(m_ref, "GB%"), show_diff=use_diff),
            }
            if (not is_baseline) and (not low_pitch) and (not low_bip):
                styles["BA"] = _style_value_cell(ba_val, bench_ba if use_diff else None, "avg", False)
                styles["Avg EV"] = _style_value_cell(r.get("Avg_EV"), _ref(m_ref, "Avg_EV") if use_diff else None, "ev", False)
                styles["Hard-Hit%"] = _style_value_cell(r.get("HardHit%"), _ref(m_ref, "HardHit%") if use_diff else None, "pct", False)
                styles["Barrel%"] = _style_value_cell(r.get("Barrel%"), _ref(m_ref, "Barrel%") if use_diff else None, "pct", False)
                styles["BIP xBA"] = _style_value_cell(r.get("BIP_xBA", r.get("xBA")), _ref(m_ref, "BIP_xBA") if use_diff else None, "avg", False)

        else:  # "PA-Ending Totals"
            row_out = {
                "Pitch Type": p_label,
                "Pitches": pitches_n,
                "Ended PAs": _to_int(r.get("PA")),
                "Outs": _to_int(r.get("Outs")),
            }
            if include_k:
                row_out["K"] = _to_int(r.get("K"))
            row_out["Hits"] = _to_int(r.get("Hits"))
            row_out["BB+HBP"] = _to_int(r.get("BB")) + _to_int(r.get("HBP"))
            row_out["HR"] = _to_int(r.get("HR"))
            row_out["BA"] = ba_cell
            row_out["xwOBA"] = _fmt_avg_cell(r.get("xwOBA"), _ref(m_ref, "xwOBA"), show_diff=use_diff)
            if (not is_baseline) and (not low_pitch) and (not low_bip):
                styles["BA"] = _style_value_cell(ba_val, bench_ba if use_diff else None, "avg", False)

        if is_baseline:
            baseline_row_indices.add(len(display_rows))
        display_rows.append(row_out)
        style_rows.append(styles)

    display_df = pd.DataFrame(display_rows)

    def _apply_row_styles(data: pd.DataFrame) -> pd.DataFrame:
        css = pd.DataFrame("", index=data.index, columns=data.columns)
        for i, row_css in enumerate(style_rows):
            if i in baseline_row_indices:
                css.iloc[i, :] = "background-color: rgba(76, 120, 168, 0.18); font-weight: 700;"
                continue
            for col, style_str in row_css.items():
                if col in css.columns and style_str:
                    css.at[data.index[i], col] = style_str
        return css

    styled_df = display_df.style.apply(_apply_row_styles, axis=None)
    meta = {
        "has_low_sample": has_low_sample,
        "omitted_k_note": omitted_k_note,
        "low_sample_pitches": LOW_SAMPLE_PITCHES,
        "low_sample_bip": LOW_SAMPLE_BIP,
        "baseline_strike_pct": baseline_dict.get("Strike%"),
    }
    return display_df, styled_df, meta


_COL_WIDTHS_DIFF_OFF: dict[str, int] = {
    "Pitch Type": 134,
    "Pitches": 58,
    "BIP": 48,
    "H / AB": 58,
    "Ended PAs": 76,
    "Outs": 54,
    "K": 46,
    "Hits": 50,
    "BB+HBP": 66,
    "HR": 46,
    "Thrown %": 72,
    "Strike%": 68,
    "Strike% vs. Count Avg": 88,
    "Swing%": 68,
    "Whiff/Swing%": 86,
    "In-Play%": 70,
    "Ball%": 66,
    "Called Strike%": 92,
    "Whiff% (All)": 84,
    "Foul%": 64,
    "CSW%": 66,
    "Hard-Hit%": 80,
    "Barrel%": 72,
    "GB%": 64,
    "BA": 62,
    "BIP xBA": 68,
    "xwOBA": 68,
    "Avg EV": 82,
    "Runs Saved / 100": 106,
    "xRV / 100": 78,
}

_COL_WIDTHS_DIFF_ON: dict[str, int] = {
    "Pitch Type": 120,
    "Pitches": 52,
    "BIP": 44,
    "H / AB": 52,
    "Ended PAs": 74,
    "Outs": 52,
    "K": 44,
    "Hits": 48,
    "BB+HBP": 64,
    "HR": 44,
    "Thrown %": 102,
    "Strike%": 104,
    "Strike% vs. Count Avg": 90,
    "Swing%": 104,
    "Whiff/Swing%": 106,
    "In-Play%": 102,
    "Ball%": 104,
    "Called Strike%": 106,
    "Whiff% (All)": 104,
    "Foul%": 102,
    "CSW%": 104,
    "BA": 84,
    "BIP xBA": 84,
    "xwOBA": 86,
    "Avg EV": 112,
    "Hard-Hit%": 115,
    "Barrel%": 106,
    "GB%": 114,
    "Runs Saved / 100": 104,
    "xRV / 100": 98,
}


def build_pitch_table_column_config(columns, show_diff: bool = False) -> dict:
    """Build column_config with compact pixel widths + hover tooltips so all views fit 1280px cleanly."""
    width_map = _COL_WIDTHS_DIFF_ON if show_diff else _COL_WIDTHS_DIFF_OFF
    overrides = {}
    for col in columns:
        col_str = str(col)
        if col_str in width_map:
            overrides[col_str] = st.column_config.Column(
                col_str,
                width=width_map[col_str],
                help=col_tip(col_str),
            )
    return build_column_config(columns, overrides=overrides)
